/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * KunlunXin/XPU platform traits for the common FlagCX Device API.
 ************************************************************************/

#ifndef FLAGCX_KUNLUNXIN_PLATFORM_TRAITS_H_
#define FLAGCX_KUNLUNXIN_PLATFORM_TRAITS_H_

#include <cstddef>

#if defined(__xpu__)
// XTDK ships no usable non-allocating placement new: in both compilation passes
// `::new (p) T(...)` fails with "no matching 'operator new' function for
// non-allocating placement new expression", and #include <new> does not help --
// libstdc++'s inline definition is never a candidate under this driver. A
// __device__-qualified declaration is (an unqualified one still is not), so
// declare it here and let the shared device code keep the ordinary spelling.
__device__ inline void *operator new(std::size_t, void *place) noexcept {
  return place;
}
__device__ inline void operator delete(void *, void *) noexcept {}
#endif

struct KunlunxinPlatform {};

template <>
struct PlatformTraits<KunlunxinPlatform> {
  struct CoopOps {};
  struct Clock {};
  struct Intrin {
    static constexpr int simtWidth = FLAGCX_SIMT_WIDTH;

    FLAGCX_DEVICE_INLINE_FUNC static flagcxLaneMask_t fullMask() {
      int n = FLAGCX_BLOCK_DIM_X;
      return n >= 64 ? ~flagcxLaneMask_t{0} : ((flagcxLaneMask_t{1} << n) - 1);
    }

    FLAGCX_DEVICE_INLINE_FUNC static void validateMask(flagcxLaneMask_t mask) {
      if ((mask & ~fullMask()) != 0)
        __builtin_trap();
    }

    FLAGCX_DEVICE_INLINE_FUNC static int lane() { return FLAGCX_THREAD_IDX_X; }

    FLAGCX_DEVICE_INLINE_FUNC static flagcxLaneMask_t lanemaskLt() {
      int id = FLAGCX_THREAD_IDX_X;
      if (id <= 0)
        return 0;
      if (id >= 64)
        return ~flagcxLaneMask_t{0};
      return (flagcxLaneMask_t{1} << id) - 1;
    }

    FLAGCX_DEVICE_INLINE_FUNC static flagcxLaneMask_t activemask() {
      // XTDK does not provide a reliable divergent-control-flow active mask.
      // Callers such as flagcxCoopCoalesced must fail explicitly instead of
      // manufacturing a full mask that can deadlock at a cluster barrier.
      __builtin_trap();
      return 0;
    }

    // XSHMEM exposes cluster synchronization, but no partial-core named
    // barrier. Never silently weaken a requested subgroup barrier.
    FLAGCX_DEVICE_INLINE_FUNC static void
    syncwarp(flagcxLaneMask_t mask = fullMask()) {
      validateMask(mask);
      flagcxLaneMask_t active = fullMask();
      if ((mask & active) == active)
        FLAGCX_DEVICE_SYNC_THREADS();
      else if (popc(mask & active) > 1)
        __builtin_trap();
    }

    FLAGCX_DEVICE_INLINE_FUNC static int popc(flagcxLaneMask_t x) {
      validateMask(x);
      return __builtin_popcountll(x);
    }

    FLAGCX_DEVICE_INLINE_FUNC static void namedBarrierSync(int, int n) {
      if (n == FLAGCX_BLOCK_DIM_X)
        FLAGCX_DEVICE_SYNC_THREADS();
      else if (n != 1)
        __builtin_trap();
    }

    FLAGCX_DEVICE_INLINE_FUNC static void spinBackoff(int) {}

    FLAGCX_DEVICE_INLINE_FUNC static void threadfenceSystem() {
      FLAGCX_DEVICE_THREAD_FENCE();
    }

    // xpu3 has a single fence instruction; there is no weaker device-scope
    // form to map this onto, so it is the same mfence.
    FLAGCX_DEVICE_INLINE_FUNC static void threadfenceDevice() {
      FLAGCX_DEVICE_THREAD_FENCE();
    }

    // Interleaved stores from different cores can leave stale words in peer
    // memory on P800. Give each core one contiguous range, with the first
    // remainder cores taking one extra element.
    template <typename DstPtr, typename SrcPtr>
    FLAGCX_DEVICE_INLINE_FUNC static void
    coopCopyContiguous(DstPtr dst, SrcPtr src, size_t count, size_t rank,
                       size_t size) {
      const size_t chunk = count / size;
      const size_t remainder = count % size;
      const size_t begin = rank * chunk + (rank < remainder ? rank : remainder);
      const size_t end = begin + chunk + (rank < remainder);
      for (size_t i = begin; i < end; ++i)
        dst[i] = src[i];
    }

    template <typename DstPtr, typename SrcPtr>
    FLAGCX_DEVICE_INLINE_FUNC static void
    coopCopyUnaligned(DstPtr dst, SrcPtr src, size_t bytes, int rank, int) {
      // Even contiguous byte stores from multiple cores can lose data on
      // P800. Use one writer and leave group completion to the caller.
      if (rank != 0)
        return;
      auto db = FLAGCX_DEVICE_GLOBAL_PTR_CAST(char, dst);
      auto sb = FLAGCX_DEVICE_GLOBAL_PTR_CAST(const char, src);
      coopCopyContiguous(db, sb, bytes, 0, 1);
    }

    // Callers with unaligned views use coopCopyUnaligned directly. The xpu3
    // device pass cannot cast a global pointer to an integer to check it here.
    template <typename DstPtr, typename SrcPtr>
    FLAGCX_DEVICE_INLINE_FUNC static void
    coopCopyBytes(DstPtr dst, SrcPtr src, size_t bytes, int rank, int size) {
      if ((bytes & 3u) == 0) {
        auto dw = FLAGCX_DEVICE_GLOBAL_PTR_CAST(uint32_t, dst);
        auto sw = FLAGCX_DEVICE_GLOBAL_PTR_CAST(const uint32_t, src);
        coopCopyContiguous(dw, sw, bytes / 4, rank, size);
        return;
      }
      coopCopyUnaligned(dst, src, bytes, rank, size);
    }
  };

  // P800 has no atomic read-modify-write on global memory, and the pointers
  // reaching these entry points are device-memory pointers (address space 1 on
  // the xpu3 device pass), which the __atomic_* builtins cannot take at all.
  //
  // Aligned 64-bit loads and stores are single instructions and are what the
  // single-writer signal/counter schemes already rely on, so they are provided.
  // Every read-modify-write traps instead of emulating atomicity: a
  // load-modify-store pair would look like it worked and silently lose
  // increments. XSHMEM uses exclusively owned signal and counter slots.
  struct Atomic {
    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    FLAGCX_DEVICE_INLINE_FUNC static T load(FLAGCX_DEVICE_GLOBAL_PTR T *ptr,
                                            flagcxDeviceMemoryOrder_t order) {
      static_assert(flagcxAtomic::validScope(Scope), "invalid atomic scope");
      if (!flagcxAtomic::validOrder(AtomicOp::Load, order))
        __builtin_trap();
      T value = *(volatile FLAGCX_DEVICE_GLOBAL_PTR T *)ptr;
      FLAGCX_DEVICE_THREAD_FENCE();
      return value;
    }

    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    FLAGCX_DEVICE_INLINE_FUNC static void
    store(FLAGCX_DEVICE_GLOBAL_PTR T *ptr, const T &value,
          flagcxDeviceMemoryOrder_t order) {
      static_assert(flagcxAtomic::validScope(Scope), "invalid atomic scope");
      if (!flagcxAtomic::validOrder(AtomicOp::Store, order))
        __builtin_trap();
      FLAGCX_DEVICE_THREAD_FENCE();
      *(volatile FLAGCX_DEVICE_GLOBAL_PTR T *)ptr = value;
    }

    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    FLAGCX_DEVICE_INLINE_FUNC static T fetchAdd(FLAGCX_DEVICE_GLOBAL_PTR T *,
                                                const T &,
                                                flagcxDeviceMemoryOrder_t) {
      __builtin_trap();
      return T();
    }

    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    FLAGCX_DEVICE_INLINE_FUNC static T fetchSub(FLAGCX_DEVICE_GLOBAL_PTR T *,
                                                const T &,
                                                flagcxDeviceMemoryOrder_t) {
      __builtin_trap();
      return T();
    }

    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    FLAGCX_DEVICE_INLINE_FUNC static T fetchOr(FLAGCX_DEVICE_GLOBAL_PTR T *,
                                               const T &,
                                               flagcxDeviceMemoryOrder_t) {
      __builtin_trap();
      return T();
    }

    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    FLAGCX_DEVICE_INLINE_FUNC static T fetchAnd(FLAGCX_DEVICE_GLOBAL_PTR T *,
                                                const T &,
                                                flagcxDeviceMemoryOrder_t) {
      __builtin_trap();
      return T();
    }

    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    FLAGCX_DEVICE_INLINE_FUNC static T exchange(FLAGCX_DEVICE_GLOBAL_PTR T *,
                                                const T &,
                                                flagcxDeviceMemoryOrder_t) {
      __builtin_trap();
      return T();
    }

    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    FLAGCX_DEVICE_INLINE_FUNC static bool
    compareExchange(FLAGCX_DEVICE_GLOBAL_PTR T *, T &, const T &,
                    flagcxDeviceMemoryOrder_t) {
      __builtin_trap();
      return false;
    }
  };

  struct CoopBlock {
    FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
      return FLAGCX_THREAD_IDX_X;
    }
    FLAGCX_DEVICE_INLINE_FUNC int size() const { return FLAGCX_BLOCK_DIM_X; }
    FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t laneMask() const {
      return Intrin::fullMask();
    }
    FLAGCX_DEVICE_INLINE_FUNC void sync() const {
      FLAGCX_DEVICE_SYNC_THREADS();
    }
  };

  template <int N>
  struct CoopTile {
    static_assert(N > 0, "A Coop tile needs at least one core");
    FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
      return FLAGCX_THREAD_IDX_X % N;
    }
    FLAGCX_DEVICE_INLINE_FUNC int size() const { return N; }
    FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t laneMask() const {
      int base = (FLAGCX_THREAD_IDX_X / N) * N;
      flagcxLaneMask_t bits =
          N >= 64 ? ~flagcxLaneMask_t{0} : ((flagcxLaneMask_t{1} << N) - 1);
      return base >= 64 ? 0ull : (bits << base) & Intrin::fullMask();
    }
    FLAGCX_DEVICE_INLINE_FUNC void sync() const {
      if (N == FLAGCX_BLOCK_DIM_X)
        FLAGCX_DEVICE_SYNC_THREADS();
      else if (N > 1)
        __builtin_trap();
    }
  };

  using CoopThread = CoopTile<1>;
  using CoopWarp = CoopTile<FLAGCX_SIMT_WIDTH>;

  struct CoopTileSpan {
    int first;
    int count;
    int barrierId;

    FLAGCX_DEVICE_INLINE_FUNC CoopTileSpan(int t0, int nTiles, int id)
        : first(t0), count(nTiles), barrierId(id) {
      const int tiles = FLAGCX_BLOCK_DIM_X / FLAGCX_SIMT_WIDTH;
      if (first < 0 || first >= tiles || count <= 0 || count > tiles - first)
        __builtin_trap();
    }
    FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
      return FLAGCX_THREAD_IDX_X - first * FLAGCX_SIMT_WIDTH;
    }
    FLAGCX_DEVICE_INLINE_FUNC int size() const {
      return count * FLAGCX_SIMT_WIDTH;
    }
    FLAGCX_DEVICE_INLINE_FUNC void sync() const {
      // this-> : xpu-clang drops const on member calls from const members of
      // classes nested in templates (here CoopTileSpan lives inside
      // PlatformTraits<KunlunxinPlatform>).
      if (first == 0 && this->size() == FLAGCX_BLOCK_DIM_X)
        FLAGCX_DEVICE_SYNC_THREADS();
      else if (this->size() > 1)
        __builtin_trap();
    }
  };

  struct CoopLanes {
    flagcxLaneMask_t mask;

    FLAGCX_DEVICE_INLINE_FUNC explicit CoopLanes(
        flagcxLaneMask_t m = Intrin::fullMask())
        : mask(m) {
      Intrin::validateMask(mask);
      const unsigned core = FLAGCX_THREAD_IDX_X;
      if (core >= 64 || !(mask & (flagcxLaneMask_t{1} << core)))
        __builtin_trap();
    }
    FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
      return Intrin::popc(mask & Intrin::lanemaskLt());
    }
    FLAGCX_DEVICE_INLINE_FUNC int size() const { return Intrin::popc(mask); }
    FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t laneMask() const { return mask; }
    FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t getLmask() const {
      return this->laneMask();
    }
    FLAGCX_DEVICE_INLINE_FUNC void sync() const { Intrin::syncwarp(mask); }
  };

  // Type-erased cooperative group.
  //
  // The shared PlatformCoop erases the type behind a vtable of function
  // pointers. That cannot work on xpu3: the vtable is constant-memory data and
  // the pointer to it is held in a generic pointer, which is 32-bit on the
  // device pass, so any call that survives inlining jumps through a truncated
  // address and the kernel faults (XPUERR_KEXCEPTION). Every XPU coop type is
  // fully described by (threadRank, size, how to synchronize), and all of them
  // synchronize the same way — the whole cluster or nothing, since P800 has no
  // partial-core barrier — so resolve those three properties at construction
  // and dispatch with a switch.
  struct CoopAny {
    enum SyncKind : int {
      SyncNone = 0,        // single core: nothing to synchronize
      SyncCluster = 1,     // group spans the cluster: sync_cluster()
      SyncUnsupported = 2, // proper subset of the cluster: no such barrier
    };

    int _rank;
    int _size;
    int _sync;

    FLAGCX_DEVICE_INLINE_FUNC CoopAny() : _rank(0), _size(1), _sync(SyncNone) {}
    CoopAny(CoopAny const &) = default;

    template <typename Impl>
    FLAGCX_DEVICE_INLINE_FUNC CoopAny(Impl impl)
        : _rank(impl.threadRank()), _size(impl.size()),
          _sync(_size == FLAGCX_BLOCK_DIM_X && _rank == FLAGCX_THREAD_IDX_X
                    ? SyncCluster
                    : (_size == 1 && _rank == 0 ? SyncNone : SyncUnsupported)) {
    }

    FLAGCX_DEVICE_INLINE_FUNC int threadRank() const { return _rank; }
    FLAGCX_DEVICE_INLINE_FUNC int size() const { return _size; }
    FLAGCX_DEVICE_INLINE_FUNC void sync() const {
      if (_sync == SyncCluster)
        FLAGCX_DEVICE_SYNC_THREADS();
      else if (_sync == SyncUnsupported)
        __builtin_trap();
    }
  };
};

#endif // FLAGCX_KUNLUNXIN_PLATFORM_TRAITS_H_
