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

#include "atomic_traits.h"
#include "device_utils.h"
#include "flagcx_device_enums.h"
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_PPU_ADAPTOR)
#include <cassert>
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

// Some backends and external groups still expose only getLmask().
template <typename Coop>
FLAGCX_DEVICE_INLINE_FUNC auto platformLaneMask(const Coop &coop, int)
    -> decltype(coop.laneMask()) {
  return coop.laneMask();
}

template <typename Coop>
FLAGCX_DEVICE_INLINE_FUNC auto platformLaneMask(const Coop &coop, long)
    -> decltype(coop.getLmask()) {
  return coop.getLmask();
}

// Zero denotes a contiguous group without a lane mask (block or span).
// Keep it distinct from the public mask query, which is not defined for
// those groups. Type-erased coops preserve the concrete group's mask.
template <typename Coop>
FLAGCX_DEVICE_INLINE_FUNC auto platformGroupMask(const Coop *group, int)
    -> decltype(platformLaneMask(*group, 0)) {
  return platformLaneMask(*group, 0);
}

template <typename Coop>
FLAGCX_DEVICE_INLINE_FUNC auto platformGroupMask(const Coop *group, long)
    -> decltype(group->memberMask()) {
  return group->memberMask();
}

static FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t
platformGroupMask(const void *, long) {
  return 0;
}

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
    flagcxLaneMask_t (*memberMask)(void const *);
  };

  template <typename Impl>
  FLAGCX_DEVICE_INLINE_FUNC static int threadRank_fn(void const *o) {
    return static_cast<Impl const *>(o)->threadRank();
  }
  template <typename Impl>
  FLAGCX_DEVICE_INLINE_FUNC static int size_fn(void const *o) {
    return static_cast<Impl const *>(o)->size();
  }
  template <typename Impl>
  FLAGCX_DEVICE_INLINE_FUNC static void sync_fn(void *o) {
    static_cast<Impl *>(o)->sync();
  }

  template <typename Impl>
  FLAGCX_DEVICE_INLINE_FUNC static flagcxLaneMask_t mask_fn(void const *o) {
    return platformGroupMask(static_cast<Impl const *>(o), 0);
  }

  template <typename Impl>
  FLAGCX_DEVICE_INLINE_FUNC static VTable const *get_vtable() {
    static_assert(sizeof(Impl) <= sizeof(Storage), "Coop type too large");
    static_assert(alignof(Impl) <= alignof(Storage),
                  "Coop alignment too large");
    static constexpr VTable v = {&threadRank_fn<Impl>, &size_fn<Impl>,
                                 &sync_fn<Impl>, &mask_fn<Impl>};
    return &v;
  }

  Storage storage;
  VTable const *vtable;

  // Default ctor: single-thread no-op
  FLAGCX_DEVICE_INLINE_FUNC PlatformCoop() : storage{}, vtable(noop_vtable()) {}
  PlatformCoop(PlatformCoop const &) = default;

  // Convert from any Coop type with threadRank()/size()/sync()
  template <typename Impl>
  FLAGCX_DEVICE_INLINE_FUNC PlatformCoop(Impl impl) {
    char const *src = reinterpret_cast<char const *>(&impl);
    for (unsigned i = 0; i < sizeof(Impl); ++i)
      storage.space[i] = src[i];
    vtable = get_vtable<Impl>();
  }

  FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
    return vtable->threadRank(&storage);
  }
  FLAGCX_DEVICE_INLINE_FUNC int size() const { return vtable->size(&storage); }
  FLAGCX_DEVICE_INLINE_FUNC void sync() { vtable->sync(&storage); }
  FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t memberMask() const {
    return vtable->memberMask ? vtable->memberMask(&storage) : 0;
  }

private:
  static FLAGCX_DEVICE_INLINE_FUNC int noop_rank(void const *) { return 0; }
  static FLAGCX_DEVICE_INLINE_FUNC int noop_size(void const *) { return 1; }
  static FLAGCX_DEVICE_INLINE_FUNC void noop_sync(void *) {}
  static FLAGCX_DEVICE_INLINE_FUNC VTable const *noop_vtable() {
    static constexpr VTable v = {&noop_rank, &noop_size, &noop_sync, nullptr};
    return &v;
  }
};

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_PPU_ADAPTOR)
// A tail warp can contain fewer physical lanes than the SIMT width.
// Divergence at the point of construction does not change that geometry.
template <typename Intrin>
FLAGCX_DEVICE_INLINE_FUNC void platformValidateLanes(flagcxLaneMask_t mask) {
  Intrin::validateMask(mask);
  const int first = FLAGCX_THREAD_IDX_X - Intrin::lane();
  const int remaining = FLAGCX_BLOCK_DIM_X - first;
  if (remaining <= 0 ||
      (remaining < Intrin::simtWidth && (mask >> remaining) != 0))
    FLAGCX_DEVICE_TRAP();
}

// Check the original integers before narrowing to the native span fields.
// CUDA maps IDs 0..14 to barriers 1..15. PCCL 2.2.3 indexes its 15 broadcast
// slots directly by ID, so both platforms use the same logical range.
template <typename Intrin>
FLAGCX_DEVICE_INLINE_FUNC int platformSpanId(int first, int count, int id) {
  const int tiles = FLAGCX_BLOCK_DIM_X / Intrin::simtWidth;
  constexpr int lastId = 14;
  if (id < 0 || id > lastId || first < 0 || first >= tiles || count <= 0 ||
      count > tiles - first)
    FLAGCX_DEVICE_TRAP();
  return id;
}
#endif

// A common global base; lane l owns uint32 words l + j * warpSize, j = 0..3.
struct WarpStriped4x32 {};

// Only exact, contiguous tile types specialize this width. Other groups
// must use their actual mask, even if they inherit from a tile.
template <typename Coop>
struct PlatformTileWidth {
  static constexpr int value = 0;
};

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_PPU_ADAPTOR)
template <typename Intrin>
struct PlatformCoopOps {
private:
  template <typename T>
  static FLAGCX_DEVICE_INLINE_FUNC T shuffleValue(flagcxLaneMask_t mask,
                                                  T value, int source) {
    uint32_t words[2] = {0, 0};
    static_assert(sizeof(T) <= sizeof(words),
                  "shuffle payload exceeds two words");
    __builtin_memcpy(words, &value, sizeof(T));
    words[0] = Intrin::shuffle(mask, words[0], source);
    if (sizeof(T) > 4)
      words[1] = Intrin::shuffle(mask, words[1], source);
    __builtin_memcpy(&value, words, sizeof(T));
    return value;
  }

  // A tile starts at an aligned lane. For sparse groups, advance one cursor
  // through the mask so a reduction never rescans earlier members.
  template <typename Coop>
  struct Sources {
    static constexpr int width = PlatformTileWidth<Coop>::value;
    flagcxLaneMask_t mask;
    int lane;

    FLAGCX_DEVICE_INLINE_FUNC explicit Sources(const Coop &coop)
        : mask(width == Intrin::simtWidth ? Intrin::fullMask()
                                          : platformLaneMask(coop, 0)),
          lane(width && width < Intrin::simtWidth ? Intrin::lane() & -width
                                                  : 0) {
      Intrin::validateMask(mask);
    }

    FLAGCX_DEVICE_INLINE_FUNC int next() {
      if (width)
        return lane++;
      while (lane < Intrin::simtWidth) {
        const int source = lane++;
        if (mask & (flagcxLaneMask_t{1} << source))
          return source;
      }
      FLAGCX_DEVICE_TRAP();
      return 0;
    }

    FLAGCX_DEVICE_INLINE_FUNC int at(int rank) {
      if (width)
        return lane + rank;
      for (int i = 0; i < rank; ++i)
        next();
      return next();
    }
  };

  static FLAGCX_DEVICE_INLINE_FUNC void reject() {
#if defined(__CUDA_ARCH__) || defined(FLAGCX_PPU_DEVICE_COMPILE)
    FLAGCX_DEVICE_TRAP();
#else
    assert(false && "unsupported host CoopOps operation");
#endif
  }

public:
  // A group without a mask (Block, Span, Any) only matches the void pointer
  // overloads. Neither a shuffle nor a reduction operator is required there.
  template <typename Coop, typename T>
  static FLAGCX_DEVICE_INLINE_FUNC auto broadcast(Coop *coop, T value, int root)
      -> decltype(void(platformLaneMask(*coop, 0)), T(value)) {
#if defined(__CUDA_ARCH__) || defined(FLAGCX_PPU_DEVICE_COMPILE)
    if (root < 0 || root >= coop->size())
      reject();
    if (PlatformTileWidth<Coop>::value == 1)
      return value;
    Sources<Coop> sources(*coop);
    return shuffleValue(sources.mask, value, sources.at(root));
#else
    (void)root;
    reject();
    return value;
#endif
  }

  template <typename Coop, typename T, typename RedOp>
  static FLAGCX_DEVICE_INLINE_FUNC auto reduce(Coop *coop, T value, RedOp &op)
      -> decltype(void(platformLaneMask(*coop, 0)), T(value)) {
    static_assert(std::is_trivially_copyable<T>::value && sizeof(T) <= 8,
                  "reduce supports trivially copyable values up to 8 bytes");
#if defined(__CUDA_ARCH__) || defined(FLAGCX_PPU_DEVICE_COMPILE)
    if (PlatformTileWidth<Coop>::value == 1)
      return value;
    const int count = coop->size();
    if (count <= 0)
      reject();
    Sources<Coop> sources(*coop);
    T result = shuffleValue(sources.mask, value, sources.next());
    for (int rank = 1; rank < count; ++rank)
      result = op(result, shuffleValue(sources.mask, value, sources.next()));
    return result;
#else
    (void)op;
    reject();
    return value;
#endif
  }

  template <typename T>
  static FLAGCX_DEVICE_INLINE_FUNC T broadcast(const void *, T value, int) {
    reject();
    return value;
  }

  template <typename T, typename RedOp>
  static FLAGCX_DEVICE_INLINE_FUNC T reduce(const void *, T value, RedOp &) {
    reject();
    return value;
  }
};
#endif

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
