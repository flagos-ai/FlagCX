/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Platform Traits - Compile-time dispatch for platform-level capabilities.
 *
 * PlatformTraits<P> provides:
 *   - Intrin: SIMT intrinsics and explicit platform fence mappings
 *             (lane, activemask, syncwarp, popc, threadfence*, ...)
 *             Platforms may additionally provide an optimized coopCopyBytes;
 *             the unified IR has a global-memory byte-copy baseline.
 *   - Atomic: Scoped atomic operations (load, store, fetchAdd, ...)
 *   - CoopOps: Single-device operations parameterized by a Coop group
 *   - Clock: Device-side time source and elapsed-time conversion
 * Non-NVIDIA specializations may declare empty CoopOps/Clock types until the
 * corresponding operations are implemented; an empty type is not a capability.
 *
 * Each platform (NVIDIA, DU, ...) provides a specialization.
 * CommTraits<D> pulls in platform capabilities via using-aliases.
 ************************************************************************/

#ifndef FLAGCX_PLATFORM_TRAITS_H_
#define FLAGCX_PLATFORM_TRAITS_H_

#include "device_utils.h"
#include "flagcx_device_enums.h"
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_PPU_ADAPTOR)
#include <type_traits>
#endif

// Primary template — each platform provides a specialization
template <typename Platform>
struct PlatformTraits;

// DefaultBackend control/completion RMW width.  This is a compile-time
// platform property, not a communicator capability: existing platforms keep
// the original 64-bit domain unless their platform header specializes it.
template <typename Platform>
struct PlatformCompletionWord {
  using type = uint64_t;
};

// Common CoopAny — vtable-based type erasure, platform-independent.
// Each PlatformTraits<P> aliases CoopAny = PlatformCoop.
struct PlatformCoop {
  struct Storage {
    alignas(alignof(void *)) char space[16];
  };
  struct VTable {
    int (*threadRank)(void const *);
    int (*size)(void const *);
    void (*sync)(void *);
  };

  template <typename Impl>
  FLAGCX_DEVICE_INLINE_DECORATOR static int threadRank_fn(void const *o) {
    return static_cast<Impl const *>(o)->threadRank();
  }
  template <typename Impl>
  FLAGCX_DEVICE_INLINE_DECORATOR static int size_fn(void const *o) {
    return static_cast<Impl const *>(o)->size();
  }
  template <typename Impl>
  FLAGCX_DEVICE_INLINE_DECORATOR static void sync_fn(void *o) {
    static_cast<Impl *>(o)->sync();
  }

  template <typename Impl>
  FLAGCX_DEVICE_INLINE_DECORATOR static VTable const *get_vtable() {
    static_assert(sizeof(Impl) <= sizeof(Storage), "Coop type too large");
    static_assert(alignof(Impl) <= alignof(Storage),
                  "Coop alignment too large");
    static constexpr VTable v = {&threadRank_fn<Impl>, &size_fn<Impl>,
                                 &sync_fn<Impl>};
    return &v;
  }

  Storage storage;
  VTable const *vtable;

  // Default ctor: single-thread no-op
  FLAGCX_DEVICE_INLINE_DECORATOR PlatformCoop()
      : storage{}, vtable(noop_vtable()) {}
  PlatformCoop(PlatformCoop const &) = default;

  // Convert from any Coop type with threadRank()/size()/sync()
  template <typename Impl>
  FLAGCX_DEVICE_INLINE_DECORATOR PlatformCoop(Impl impl) {
    char const *src = reinterpret_cast<char const *>(&impl);
    for (unsigned i = 0; i < sizeof(Impl); ++i)
      storage.space[i] = src[i];
    vtable = get_vtable<Impl>();
  }

  FLAGCX_DEVICE_INLINE_DECORATOR int threadRank() const {
    return vtable->threadRank(&storage);
  }
  FLAGCX_DEVICE_INLINE_DECORATOR int size() const {
    return vtable->size(&storage);
  }
  FLAGCX_DEVICE_INLINE_DECORATOR void sync() { vtable->sync(&storage); }

private:
  static FLAGCX_DEVICE_INLINE_DECORATOR int noop_rank(void const *) {
    return 0;
  }
  static FLAGCX_DEVICE_INLINE_DECORATOR int noop_size(void const *) {
    return 1;
  }
  static FLAGCX_DEVICE_INLINE_DECORATOR void noop_sync(void *) {}
  static FLAGCX_DEVICE_INLINE_DECORATOR VTable const *noop_vtable() {
    static constexpr VTable v = {&noop_rank, &noop_size, &noop_sync};
    return &v;
  }
};

namespace flagcxCoopDetail {
// Prefer the common spelling. Some backends and external groups still expose
// only getLmask(), including when accessed through the public Lanes wrapper.
template <typename Coop>
FLAGCX_DEVICE_INLINE_DECORATOR auto readMask(const Coop &coop, int)
    -> decltype(coop.laneMask()) {
  return coop.laneMask();
}

template <typename Coop>
FLAGCX_DEVICE_INLINE_DECORATOR auto readMask(const Coop &coop, long)
    -> decltype(coop.getLmask()) {
  return coop.getLmask();
}

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_PPU_ADAPTOR)
template <typename Intrin, typename T>
FLAGCX_DEVICE_INLINE_DECORATOR T shuffleValue(flagcxLaneMask_t mask, T value,
                                              int sourceLane) {
  uint32_t words[2] = {0, 0};
  static_assert(sizeof(T) <= sizeof(words),
                "shuffle payload exceeds two words");
  __builtin_memcpy(words, &value, sizeof(T));
  words[0] = Intrin::shuffle(mask, words[0], sourceLane);
  if (sizeof(T) > 4)
    words[1] = Intrin::shuffle(mask, words[1], sourceLane);
  __builtin_memcpy(&value, words, sizeof(T));
  return value;
}

// Thread and Warp are aliases of Tile<1> and Tile<simtWidth>. Only groups
// with a known contiguous layout can compute the source without a mask scan.
template <int N>
struct Tile {
  template <typename Intrin, typename Coop>
  static FLAGCX_DEVICE_INLINE_DECORATOR flagcxLaneMask_t
  maskOf(const Coop &coop) {
    return N == Intrin::simtWidth ? Intrin::fullMask() : coop.laneMask();
  }

  template <typename Intrin, typename Coop>
  static FLAGCX_DEVICE_INLINE_DECORATOR int first(const Coop &coop) {
    return N == Intrin::simtWidth ? 0 : Intrin::lane() - coop.threadRank();
  }

  template <typename Intrin, typename Coop, typename T>
  static FLAGCX_DEVICE_INLINE_DECORATOR T broadcast(const Coop &coop, T value,
                                                    int root) {
    if (root < 0 || root >= N)
      FLAGCX_DEVICE_TRAP();
    if (N == 1)
      return value;
    return shuffleValue<Intrin>(maskOf<Intrin>(coop), value,
                                first<Intrin>(coop) + root);
  }

  template <typename Intrin, typename Coop, typename T, typename RedOp>
  static FLAGCX_DEVICE_INLINE_DECORATOR T reduce(const Coop &coop, T value,
                                                 RedOp &op) {
    if (N == 1)
      return value;
    const flagcxLaneMask_t mask = maskOf<Intrin>(coop);
    const int base = first<Intrin>(coop);
    T result = shuffleValue<Intrin>(mask, value, base);
    for (int rank = 1; rank < N; ++rank)
      result = op(result, shuffleValue<Intrin>(mask, value, base + rank));
    return result;
  }
};

struct Masked {
  // Consume set bits in physical lane order. A reduction keeps the cursor
  // across roots so it scans the mask just once, even for sparse groups.
  static FLAGCX_DEVICE_INLINE_DECORATOR int next(uint32_t mask, int &lane) {
    while (lane < 32) {
      const int source = lane++;
      if (mask & (uint32_t{1} << source))
        return source;
    }
    FLAGCX_DEVICE_TRAP();
    return 0;
  }

  template <typename Intrin, typename Coop>
  static FLAGCX_DEVICE_INLINE_DECORATOR uint32_t maskOf(const Coop &coop) {
    const flagcxLaneMask_t mask = flagcxCoopDetail::readMask(coop, 0);
    Intrin::validateMask(mask);
    return static_cast<uint32_t>(mask);
  }

  template <typename Intrin, typename Coop, typename T>
  static FLAGCX_DEVICE_INLINE_DECORATOR T broadcast(Coop &coop, T value,
                                                    int root) {
    if (root < 0 || root >= coop.size())
      FLAGCX_DEVICE_TRAP();
    const uint32_t mask = maskOf<Intrin>(coop);
    int lane = 0;
    for (int rank = 0; rank < root; ++rank)
      next(mask, lane);
    return shuffleValue<Intrin>(mask, value, next(mask, lane));
  }

  template <typename Intrin, typename Coop, typename T, typename RedOp>
  static FLAGCX_DEVICE_INLINE_DECORATOR T reduce(Coop &coop, T value,
                                                 RedOp &op) {
    const int count = coop.size();
    if (count <= 0)
      FLAGCX_DEVICE_TRAP();
    const uint32_t mask = maskOf<Intrin>(coop);
    int lane = 0;
    T result = shuffleValue<Intrin>(mask, value, next(mask, lane));
    for (int rank = 1; rank < count; ++rank)
      result = op(result, shuffleValue<Intrin>(mask, value, next(mask, lane)));
    return result;
  }
};

// Block, Span and erased groups have no register exchange contract.
struct Unsupported {
  template <typename Intrin, typename Coop, typename T>
  static FLAGCX_DEVICE_INLINE_DECORATOR T broadcast(const Coop &, T value,
                                                    int) {
    FLAGCX_DEVICE_TRAP();
    return value;
  }

  template <typename Intrin, typename Coop, typename T, typename RedOp>
  static FLAGCX_DEVICE_INLINE_DECORATOR T reduce(const Coop &, T value,
                                                 RedOp &) {
    FLAGCX_DEVICE_TRAP();
    return value;
  }
};

// Unevaluated only. Explicit group semantics take precedence over the legacy
// contract for external groups with size() and either mask accessor.
template <typename Coop>
FLAGCX_DEVICE_DECORATOR auto select(const Coop *, int) ->
    typename Coop::FlagcxExchange;
template <typename Coop>
FLAGCX_DEVICE_DECORATOR auto select(const Coop *coop, long)
    -> decltype(void(flagcxCoopDetail::readMask(*coop, 0)), Masked{});
FLAGCX_DEVICE_DECORATOR Unsupported select(const void *, long);

template <typename Coop>
using Exchange = decltype(flagcxCoopDetail::select(
    static_cast<const typename std::remove_reference<Coop>::type *>(nullptr),
    0));

// Preserve the payload check formerly inherited from broadcast, including
// host-only compilation. Rejected groups never instantiate a value exchange.
template <typename Coop, typename T>
FLAGCX_DEVICE_INLINE_DECORATOR void checkReduction() {
  static_assert(std::is_same<Exchange<Coop>, Unsupported>::value ||
                    (std::is_trivially_copyable<T>::value && sizeof(T) <= 8),
                "reduce supports trivially copyable values up to 8 bytes");
}
#endif
} // namespace flagcxCoopDetail

// Include platform specializations
#if defined(USE_NVIDIA_ADAPTOR)
#include "nvidia_platform_traits.h"
#elif defined(USE_PPU_ADAPTOR)
#include "ppu_platform_traits.h"
#elif defined(USE_DU_ADAPTOR)
#include "du_platform_traits.h"
#elif defined(USE_KUNLUNXIN_ADAPTOR)
#include "kunlunxin_platform_traits.h"
#elif defined(USE_ILUVATAR_ADAPTOR)
#include "iluvatar_platform_traits.h"
#elif defined(USE_ENFLAME_ADAPTOR)
#include "enflame_platform_traits.h"
#elif defined(USE_MUSA_ADAPTOR)
#include "musa_platform_traits.h"
#elif defined(USE_METAX_ADAPTOR)
#include "metax_platform_traits.h"
#elif defined(USE_ASCEND_ADAPTOR)
#include "ascend_platform_traits.h"
#else
#include "default_platform_traits.h"
#endif

#endif // FLAGCX_PLATFORM_TRAITS_H_
