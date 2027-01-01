/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 * Copyright (c) 2015-2025, NVIDIA CORPORATION. All rights reserved.
 *
 * PPU platform traits — HGGC intrinsics and scoped hggc::atomic_ref.
 *
 * Provides PlatformTraits<PpuPlatform> with:
 *   - Intrin: lane(), activemask(), syncwarp(), popc(), spinBackoff(), ...
 *   - Atomic: load(), store(), fetchAdd(), compareExchange(), ...
 *   - CoopOps: per-thread and cooperative single-device memory operations
 *   - Clock: device cycle counter with explicit-rate nanosecond conversion
 *
 * Both HGGC device and host-compiler paths belong to PPU;
 * no NVIDIA platform implementation or PTX memory helper is included.
 ************************************************************************/

#ifndef FLAGCX_PPU_PLATFORM_TRAITS_H_
#define FLAGCX_PPU_PLATFORM_TRAITS_H_

#include <cassert>
#include <cstddef>
#include <cstdint>
#if defined(FLAGCX_PPU_DEVICE_COMPILE)
#include <hggc/atomic>
#endif
#include <type_traits>

#include "atomic_ops.h"

struct PpuPlatform {};

template <>
struct PlatformTraits<PpuPlatform> {
  struct CoopOps;
  struct Clock;

  // ==============================================================
  // Intrin — HGGC SIMT intrinsics
  // ==============================================================
  struct Intrin {
    static constexpr int simtWidth = FLAGCX_SIMT_WIDTH;
    static FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr flagcxLaneMask_t
    fullMask() {
      return 0xffffffffull;
    }

    static FLAGCX_DEVICE_INLINE_FUNC uint32_t shuffle(flagcxLaneMask_t mask,
                                                      uint32_t word,
                                                      int sourceLane) {
#if defined(FLAGCX_PPU_DEVICE_COMPILE)
      validateMask(mask);
      return __shfl_sync(static_cast<uint32_t>(mask), word, sourceLane);
#else
      (void)mask;
      (void)sourceLane;
      assert(false && "shuffle() called on host");
      return word;
#endif
    }

#if defined(FLAGCX_PPU_DEVICE_COMPILE)
    static FLAGCX_DEVICE_INLINE_FUNC int lane() {
      return static_cast<int>(__ppu_read_laneid());
    }

    static FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t lanemaskLt() {
      return static_cast<flagcxLaneMask_t>(__ppu_read_lanemask_lt());
    }

    static FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t activemask() {
      return static_cast<flagcxLaneMask_t>(__activemask());
    }

    static FLAGCX_DEVICE_INLINE_FUNC void validateMask(flagcxLaneMask_t mask) {
      if ((mask & ~fullMask()) != 0)
        FLAGCX_DEVICE_TRAP();
    }

    static FLAGCX_DEVICE_INLINE_FUNC void
    syncwarp(flagcxLaneMask_t mask = fullMask()) {
      validateMask(mask);
      __syncwarp(static_cast<uint32_t>(mask));
    }

    static FLAGCX_DEVICE_INLINE_FUNC int popc(flagcxLaneMask_t x) {
      validateMask(x);
      return __popc(static_cast<uint32_t>(x));
    }

    static FLAGCX_DEVICE_INLINE_FUNC void namedBarrierSync(int id,
                                                           int nThreads) {
      __barrier_sync_count(id, nThreads);
    }

    static FLAGCX_DEVICE_INLINE_FUNC void spinBackoff(int iter) {
      const uint64_t delay = uint64_t{1} << (iter < 10 ? iter : 10);
      const uint64_t start = clock64();
      while (clock64() - start < delay) {
      }
    }

    // System-level fence: ensures stores are visible across all system agents
    // (including other processes via IPC). Uses the HGGC system fence.
    static FLAGCX_DEVICE_INLINE_FUNC void threadfenceSystem() {
      __threadfence_system();
    }

    // Device-level fence: ordering within this GPU only. Uses the HGGC device
    // fence.
    static FLAGCX_DEVICE_INLINE_FUNC void threadfenceDevice() {
      __threadfence();
    }

    // Internal strided byte-copy core shared by the legacy and new entries.
    //
    // Cascades from 16B vectors (int4) down to byte level. Ordering is supplied
    // by the caller's scoped fence/atomic operations, not by the copy width.
    template <typename DstPtr, typename SrcPtr>
    static FLAGCX_DEVICE_INLINE_FUNC void
    copyBytesStridedImpl(DstPtr dstIn, SrcPtr srcIn, size_t bytes, int rank,
                         int size) {
      void *dst = (void *)dstIn;
      const void *src = (const void *)srcIn;

      if (((uintptr_t)dst % 16 == 0) && ((uintptr_t)src % 16 == 0)) {
        int4 *d = (int4 *)dst;
        const int4 *s = (const int4 *)src;
        size_t nelems = bytes / 16;
        for (size_t i = (size_t)rank; i < nelems; i += (size_t)size)
          d[i] = s[i];
        bytes -= nelems * 16;
        if (bytes == 0)
          return;
        dst = (void *)(d + nelems);
        src = (const void *)(s + nelems);
      }

      if (((uintptr_t)dst % 8 == 0) && ((uintptr_t)src % 8 == 0)) {
        uint64_t *d = (uint64_t *)dst;
        const uint64_t *s = (const uint64_t *)src;
        size_t nelems = bytes / 8;
        for (size_t i = (size_t)rank; i < nelems; i += (size_t)size)
          d[i] = s[i];
        bytes -= nelems * 8;
        if (bytes == 0)
          return;
        dst = (void *)(d + nelems);
        src = (const void *)(s + nelems);
      }

      if (((uintptr_t)dst % 4 == 0) && ((uintptr_t)src % 4 == 0)) {
        uint32_t *d = (uint32_t *)dst;
        const uint32_t *s = (const uint32_t *)src;
        size_t nelems = bytes / 4;
        for (size_t i = (size_t)rank; i < nelems; i += (size_t)size)
          d[i] = s[i];
        bytes -= nelems * 4;
        if (bytes == 0)
          return;
        dst = (void *)(d + nelems);
        src = (const void *)(s + nelems);
      }

      if (((uintptr_t)dst % 2 == 0) && ((uintptr_t)src % 2 == 0)) {
        uint16_t *d = (uint16_t *)dst;
        const uint16_t *s = (const uint16_t *)src;
        size_t nelems = bytes / 2;
        for (size_t i = (size_t)rank; i < nelems; i += (size_t)size)
          d[i] = s[i];
        bytes -= nelems * 2;
        if (bytes == 0)
          return;
        dst = (void *)(d + nelems);
        src = (const void *)(s + nelems);
      }

      unsigned char *d = (unsigned char *)dst;
      const unsigned char *s = (const unsigned char *)src;
      for (size_t i = (size_t)rank; i < bytes; i += (size_t)size)
        d[i] = s[i];
    }

    template <typename DstPtr, typename SrcPtr>
    FLAGCX_DEVICE_API_DEPRECATED("use CoopOps::copy for cooperative copies")
    static FLAGCX_DEVICE_INLINE_FUNC
        void coopCopyBytes(DstPtr dst, SrcPtr src, size_t bytes, int rank,
                           int size) {
      copyBytesStridedImpl(dst, src, bytes, rank, size);
    }

    // One issuing thread copies the entire byte range.  coopCopyBytes above
    // retains its legacy rank/size partitioning and tail behavior.
    template <typename DstPtr, typename SrcPtr>
    static FLAGCX_DEVICE_INLINE_FUNC void copyBytes(DstPtr dst, SrcPtr src,
                                                    size_t bytes) {
      copyBytesStridedImpl(dst, src, bytes, 0, 1);
    }

#else
    // Host-compiler stubs (allow template instantiation, never called at
    // runtime)
    static inline int lane() {
      assert(false && "lane() called on host");
      return 0;
    }
    static inline flagcxLaneMask_t lanemaskLt() {
      assert(false && "lanemaskLt() called on host");
      return 0;
    }
    static inline flagcxLaneMask_t activemask() {
      assert(false && "activemask() called on host");
      return 1;
    }
    static inline void validateMask(flagcxLaneMask_t mask) {
      assert((mask & ~fullMask()) == 0 && "lane mask exceeds PPU SIMT width");
    }
    static inline void syncwarp(flagcxLaneMask_t mask = fullMask()) {
      (void)mask;
      assert(false && "syncwarp() called on host");
    }
    static inline int popc(flagcxLaneMask_t x) {
      (void)x;
      assert(false && "popc() called on host");
      return 0;
    }
    static inline void namedBarrierSync(int id, int nThreads) {
      (void)id;
      (void)nThreads;
      assert(false && "namedBarrierSync() called on host");
    }
    static inline void spinBackoff(int iter) {
      (void)iter;
      assert(false && "spinBackoff() called on host");
    }
    static inline void threadfenceSystem() {
      assert(false && "threadfenceSystem() called on host");
    }
    static inline void threadfenceDevice() {
      assert(false && "threadfenceDevice() called on host");
    }
    template <typename DstPtr, typename SrcPtr>
    static inline void copyBytesStridedImpl(DstPtr, SrcPtr, size_t, int, int) {
      assert(false && "copyBytesStridedImpl() called on host");
    }
    template <typename DstPtr, typename SrcPtr>
    FLAGCX_DEVICE_API_DEPRECATED("use CoopOps::copy for cooperative copies")
    static inline void coopCopyBytes(DstPtr dst, SrcPtr src, size_t bytes,
                                     int rank, int size) {
      copyBytesStridedImpl(dst, src, bytes, rank, size);
    }
    template <typename DstPtr, typename SrcPtr>
    static inline void copyBytes(DstPtr, SrcPtr, size_t) {
      assert(false && "copyBytes() called on host");
    }
#endif // __CUDACC__

    static constexpr size_t bulkGranularity = 512;

    static FLAGCX_DEVICE_INLINE_FUNC bool warpUniform(uint64_t value) {
#if defined(FLAGCX_PPU_DEVICE_COMPILE) && defined(__HGGC_ARCH__)
      const uint32_t lo = shuffle(fullMask(), uint32_t(value), 0);
      const uint32_t hi = shuffle(fullMask(), uint32_t(value >> 32), 0);
      return __all_sync(static_cast<uint32_t>(fullMask()),
                        value == (uint64_t(hi) << 32 | lo));
#else
      (void)value;
      return false;
#endif
    }

    // One full warp, one common 512B-aligned base. Word j of lane l is
    // word 32*j+l in memory. No implicit signal, fence or completion.
    // Receive selects a local slot written by a peer, after an acquire.
    template <bool Receive = false>
    static FLAGCX_DEVICE_INLINE_FUNC Bulk16 bulkLoad(const void *base) {
#if defined(FLAGCX_PPU_DEVICE_COMPILE) && defined(__HGGC_ARCH__)
      const uint4 v = Receive ? __ppu_global_ldcv_bulk_b32x4(base)
                              : __ppu_global_ldcg_bulk_b32x4(base);
      return Bulk16{{ v.x, v.y, v.z, v.w }};
#else
      (void)base;
#if defined(FLAGCX_PPU_DEVICE_COMPILE)
      FLAGCX_DEVICE_TRAP();
#else
      assert(false && "bulkLoad() called outside HGGC device pass");
#endif
      return Bulk16{{0, 0, 0, 0}};
#endif
    }

    static FLAGCX_DEVICE_INLINE_FUNC void bulkStore(void *base, Bulk16 data) {
#if defined(FLAGCX_PPU_DEVICE_COMPILE) && defined(__HGGC_ARCH__)
      __ppu_global_stcg_bulk_b32x4(base,
                                   make_uint4(data.words[0], data.words[1],
                                              data.words[2], data.words[3]));
#else
      (void)base;
      (void)data;
#if defined(FLAGCX_PPU_DEVICE_COMPILE)
      FLAGCX_DEVICE_TRAP();
#else
      assert(false && "bulkStore() called outside HGGC device pass");
#endif
#endif
    }

    static FLAGCX_DEVICE_INLINE_FUNC void remoteBulkStore(void *peerBase,
                                                          Bulk16 data) {
#if defined(FLAGCX_PPU_DEVICE_COMPILE) && defined(__HGGC_ARCH__)
      const uint4 v = make_uint4(data.words[0], data.words[1], data.words[2],
                                 data.words[3]);
#if __HGGC_ARCH__ < 150
      __ppu_remote_store_bulk_ncp_b32x4(peerBase, v);
#else
      __ppu_remote_store_bulk_ncp_b32x4(peerBase, v, 0);
#endif
#else
      (void)peerBase;
      (void)data;
#if defined(FLAGCX_PPU_DEVICE_COMPILE)
      FLAGCX_DEVICE_TRAP();
#else
      assert(false && "remoteBulkStore() called outside HGGC device pass");
#endif
#endif
    }

    // One full warp copies 512B between 512B-aligned global addresses.
    // Receive bypasses L1 on load (peer-written local slot); Remote emits
    // the cross-device NCP bulk store.
    template <bool Receive = false, bool Remote = false>
    static FLAGCX_DEVICE_INLINE_FUNC void bulkCopy(void *dst, const void *src) {
      bulkStoreSelect(dst, bulkLoad<Receive>(src),
                      std::integral_constant<bool, Remote>{});
    }

  private:
    static FLAGCX_DEVICE_INLINE_FUNC void
    bulkStoreSelect(void *dst, Bulk16 data, std::false_type) {
      bulkStore(dst, data);
    }

    static FLAGCX_DEVICE_INLINE_FUNC void
    bulkStoreSelect(void *dst, Bulk16 data, std::true_type) {
      remoteBulkStore(dst, data);
    }

  public:
    template <typename T, typename Shape, flagcxDeviceMemorySpace_t Space,
              flagcxDeviceMemoryOrder_t Order = flagcxDeviceMemoryOrderWeak,
              flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem,
              flagcxDeviceMemoryAccessKind_t Kind =
                  flagcxDeviceMemoryAccessKindNormal,
              flagcxDeviceLoadIntent_t Intent = flagcxDeviceLoadIntentOrdinary,
              flagcxDeviceCacheHint_t CacheHint = flagcxDeviceCacheHintNone>
    static FLAGCX_DEVICE_INLINE_FUNC T load(const T *src) {
      static_assert(std::is_trivially_copyable<T>::value,
                    "PPU load requires a trivially copyable value");
      static_assert(Space >= flagcxDeviceMemoryLocal &&
                        Space <= flagcxDeviceMemoryGlobal,
                    "invalid PPU memory space");
      static_assert(Kind == flagcxDeviceMemoryAccessKindNormal &&
                        CacheHint == flagcxDeviceCacheHintNone &&
                        Intent == flagcxDeviceLoadIntentOrdinary,
                    "PPU load has no verified MMIO, cache-hint or "
                    "immutable-load contract");
      static_assert(Order == flagcxDeviceMemoryOrderWeak,
                    "use PPU Atomic::load for ordered accesses");
      (void)sizeof(Shape);
      (void)Scope;
      return *src;
    }

    template <typename T, typename Shape, flagcxDeviceMemorySpace_t Space,
              flagcxDeviceMemoryOrder_t Order = flagcxDeviceMemoryOrderWeak,
              flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem,
              flagcxDeviceMemoryAccessKind_t Kind =
                  flagcxDeviceMemoryAccessKindNormal,
              flagcxDeviceCacheHint_t CacheHint = flagcxDeviceCacheHintNone>
    static FLAGCX_DEVICE_INLINE_FUNC void store(T *dst, T value) {
      static_assert(std::is_trivially_copyable<T>::value,
                    "PPU store requires a trivially copyable value");
      static_assert(Space >= flagcxDeviceMemoryLocal &&
                        Space <= flagcxDeviceMemoryGlobal,
                    "invalid PPU memory space");
      static_assert(Kind == flagcxDeviceMemoryAccessKindNormal &&
                        CacheHint == flagcxDeviceCacheHintNone,
                    "PPU store has no verified MMIO or cache-hint contract");
      static_assert(Order == flagcxDeviceMemoryOrderWeak,
                    "use PPU Atomic::store for ordered accesses");
      (void)sizeof(Shape);
      (void)Scope;
      *dst = value;
    }

    template <
        typename T, typename SrcShape, typename DstShape,
        flagcxDeviceMemorySpace_t SrcSpace, flagcxDeviceMemorySpace_t DstSpace,
        flagcxDeviceMemoryOrder_t SrcOrder = flagcxDeviceMemoryOrderWeak,
        flagcxDeviceMemoryOrder_t DstOrder = flagcxDeviceMemoryOrderWeak,
        flagcxDeviceScope_t SrcScope = flagcxDeviceScopeSystem,
        flagcxDeviceScope_t DstScope = flagcxDeviceScopeSystem,
        flagcxDeviceMemoryAccessKind_t SrcKind =
            flagcxDeviceMemoryAccessKindNormal,
        flagcxDeviceMemoryAccessKind_t DstKind =
            flagcxDeviceMemoryAccessKindNormal,
        flagcxDeviceLoadIntent_t SrcIntent = flagcxDeviceLoadIntentOrdinary,
        flagcxDeviceCacheHint_t SrcCacheHint = flagcxDeviceCacheHintNone,
        flagcxDeviceCacheHint_t DstCacheHint = flagcxDeviceCacheHintNone>
    static FLAGCX_DEVICE_INLINE_FUNC void copy(T *dst, const T *src) {
      T value = load<T, SrcShape, SrcSpace, SrcOrder, SrcScope, SrcKind,
                     SrcIntent, SrcCacheHint>(src);
      store<T, DstShape, DstSpace, DstOrder, DstScope, DstKind, DstCacheHint>(
          dst, value);
    }

    template <typename T>
    static FLAGCX_HOST_DEVICE_INLINE_FUNC T byteSwap(T value) {
      static_assert(std::is_integral<T>::value && std::is_unsigned<T>::value &&
                        !std::is_same<T, bool>::value &&
                        (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 ||
                         sizeof(T) == 8),
                    "byteSwap requires an unsigned 8/16/32/64-bit integer");
      T result = 0;
      for (unsigned i = 0; i < sizeof(T); ++i) {
        result = static_cast<T>((result << 8) | (value & T{0xff}));
        value = static_cast<T>(value >> 8);
      }
      return result;
    }

    template <typename T,
              flagcxDeviceFunnelShiftMode_t Mode = flagcxDeviceFunnelShiftWrap>
    static FLAGCX_HOST_DEVICE_INLINE_FUNC T funnelShiftRight(T lo, T hi,
                                                             unsigned shift) {
      static_assert(std::is_integral<T>::value && std::is_unsigned<T>::value &&
                        (sizeof(T) == 4 || sizeof(T) == 8),
                    "funnelShiftRight requires an unsigned 32/64-bit integer");
      static_assert(Mode == flagcxDeviceFunnelShiftWrap ||
                        Mode == flagcxDeviceFunnelShiftClamp,
                    "invalid funnel shift mode");
      constexpr unsigned bits = sizeof(T) * 8;
      const unsigned amount = Mode == flagcxDeviceFunnelShiftWrap
                                  ? shift % bits
                                  : (shift < bits ? shift : bits);
      if (amount == 0)
        return lo;
      if (amount == bits)
        return hi;
      return static_cast<T>((lo >> amount) | (hi << (bits - amount)));
    }
  };

  // ==============================================================
  // Atomic — HGGC scoped operations
  // ==============================================================
#if defined(FLAGCX_PPU_DEVICE_COMPILE)
  struct AtomicNative : flagcxAtomic::RefDefaults {
    static FLAGCX_DEVICE_INLINE_FUNC hggc::memory_order
    toNativeOrder(flagcxDeviceMemoryOrder_t o) {
      switch (o) {
        case flagcxDeviceMemoryOrderRelaxed:
          return hggc::memory_order_relaxed;
        case flagcxDeviceMemoryOrderAcquire:
          return hggc::memory_order_acquire;
        case flagcxDeviceMemoryOrderRelease:
          return hggc::memory_order_release;
        case flagcxDeviceMemoryOrderAcqRel:
          return hggc::memory_order_acq_rel;
        case flagcxDeviceMemoryOrderSeqCst:
          return hggc::memory_order_seq_cst;
        default:
          FLAGCX_DEVICE_TRAP();
          return hggc::memory_order_relaxed;
      }
    }

    static FLAGCX_DEVICE_INLINE_FUNC hggc::thread_scope
    toNativeScope(flagcxDeviceScope_t s) {
      switch (s) {
        case flagcxDeviceScopeSystem:
          return hggc::thread_scope_system;
        case flagcxDeviceScopeDevice:
          return hggc::thread_scope_device;
        case flagcxDeviceScopeBlock:
          return hggc::thread_scope_block;
        case flagcxDeviceScopeThread:
          return hggc::thread_scope_thread;
        default:
          FLAGCX_DEVICE_TRAP();
      }
    }
    // HGGC has no native bitwise RMW on some system memory paths.
    static constexpr bool systemBitwiseCAS = true;
    // Scope dispatch helper
    template <typename T, flagcxDeviceScope_t Scope>
    struct ScopeHelper;

    template <typename T>
    struct ScopeHelper<T, flagcxDeviceScopeSystem> {
      using atomic_ref_t = hggc::atomic_ref<T, hggc::thread_scope_system>;
    };

    template <typename T>
    struct ScopeHelper<T, flagcxDeviceScopeDevice> {
      using atomic_ref_t = hggc::atomic_ref<T, hggc::thread_scope_device>;
    };

    template <typename T>
    struct ScopeHelper<T, flagcxDeviceScopeBlock> {
      using atomic_ref_t = hggc::atomic_ref<T, hggc::thread_scope_block>;
    };

    template <typename T>
    struct ScopeHelper<T, flagcxDeviceScopeThread> {
      using atomic_ref_t = hggc::atomic_ref<T, hggc::thread_scope_thread>;
    };
    template <typename T, flagcxDeviceScope_t Scope>
    using Ref = typename ScopeHelper<T, Scope>::atomic_ref_t;
  };
  using Atomic = flagcxAtomic::RefOps<PpuPlatform, AtomicNative>;
#else
  struct Atomic {
    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    static T load(T *, flagcxDeviceMemoryOrder_t) {
      FLAGCX_DEVICE_TRAP();
    }
    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    static void store(T *, const T &, flagcxDeviceMemoryOrder_t) {
      FLAGCX_DEVICE_TRAP();
    }
    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    static T fetchAdd(T *, const T &, flagcxDeviceMemoryOrder_t) {
      FLAGCX_DEVICE_TRAP();
    }
    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    static T fetchSub(T *, const T &, flagcxDeviceMemoryOrder_t) {
      FLAGCX_DEVICE_TRAP();
    }
    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    static T fetchOr(T *, const T &, flagcxDeviceMemoryOrder_t) {
      FLAGCX_DEVICE_TRAP();
    }
    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    static T fetchAnd(T *, const T &, flagcxDeviceMemoryOrder_t) {
      FLAGCX_DEVICE_TRAP();
    }
    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    static T fetchMax(T *, const T &, flagcxDeviceMemoryOrder_t) {
      FLAGCX_DEVICE_TRAP();
    }
    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    static T exchange(T *, const T &, flagcxDeviceMemoryOrder_t) {
      FLAGCX_DEVICE_TRAP();
    }
    template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
    static bool compareExchange(T *, T &, const T &,
                                flagcxDeviceMemoryOrder_t) {
      FLAGCX_DEVICE_TRAP();
    }
  };
#endif

  // ==============================================================
  // Coop — SIMT cooperative groups
  // ==============================================================

  struct CoopBlock {
    FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
      return FLAGCX_THREAD_IDX_X;
    }
    FLAGCX_DEVICE_INLINE_FUNC int size() const { return FLAGCX_BLOCK_DIM_X; }
    FLAGCX_DEVICE_INLINE_FUNC void sync() { FLAGCX_DEVICE_SYNC_THREADS(); }
  };

  template <int N>
  struct CoopTile {
    static_assert(N > 0 && (N & (N - 1)) == 0 && N <= Intrin::simtWidth,
                  "N must be power of 2 and <= simtWidth");
    FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
      return Intrin::lane() % N;
    }
    FLAGCX_DEVICE_INLINE_FUNC int size() const { return N; }
    FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t laneMask() const {
      return (Intrin::fullMask() >> (Intrin::simtWidth - N))
             << (Intrin::lane() & -N);
    }
    FLAGCX_DEVICE_INLINE_FUNC void sync() {
      if (N > 1)
        Intrin::syncwarp(laneMask());
    }
  };

  using CoopThread = CoopTile<1>;
  using CoopWarp = CoopTile<Intrin::simtWidth>;

  struct CoopTileSpan {
    uint32_t t0 : 8, nTiles : 8, id : 8;
    FLAGCX_DEVICE_INLINE_FUNC CoopTileSpan(int t0, int nTiles, int id)
        : t0(t0), nTiles(nTiles), id(platformSpanId<Intrin>(t0, nTiles, id)) {}
    FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
      return FLAGCX_THREAD_IDX_X - Intrin::simtWidth * t0;
    }
    FLAGCX_DEVICE_INLINE_FUNC int size() const {
      return Intrin::simtWidth * nTiles;
    }
    FLAGCX_DEVICE_INLINE_FUNC void sync() {
      Intrin::namedBarrierSync(1 + id, Intrin::simtWidth * nTiles);
    }
  };

  struct CoopLanes {
    flagcxLaneMask_t lmask;
    FLAGCX_DEVICE_INLINE_FUNC
    CoopLanes(flagcxLaneMask_t lmask = Intrin::fullMask()) : lmask(lmask) {
      platformValidateLanes<Intrin>(lmask);
    }
    FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
      return Intrin::popc(lmask & Intrin::lanemaskLt());
    }
    FLAGCX_DEVICE_INLINE_FUNC int size() const { return Intrin::popc(lmask); }
    FLAGCX_DEVICE_INLINE_FUNC void sync() { Intrin::syncwarp(lmask); }
    FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t laneMask() const {
      return lmask;
    }
    FLAGCX_DEVICE_API_DEPRECATED("use laneMask()")
    FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t getLmask() const {
      return laneMask();
    }
  };

  // Keep only group parameters: device function-pointer tables require
  // relocation and indirect calls. Resolve rank/size on the calling thread,
  // as the concrete groups do, rather than caching the constructor's rank.
  struct CoopAny {
    FLAGCX_DEVICE_INLINE_FUNC CoopAny()
        : kind_(Thread), groupSize_(1), mask_(0), firstTile_(0), barrierId_(0) {
    }
    CoopAny(CoopAny const &) = default;
    CoopAny &operator=(CoopAny const &) = default;

    FLAGCX_DEVICE_INLINE_FUNC explicit CoopAny(CoopBlock)
        : kind_(Block), groupSize_(0), mask_(0), firstTile_(0), barrierId_(0) {}

    template <int N>
    FLAGCX_DEVICE_INLINE_FUNC explicit CoopAny(CoopTile<N>)
        : kind_(N == 1 ? Thread : Tile), groupSize_(N), mask_(0), firstTile_(0),
          barrierId_(0) {}

    FLAGCX_DEVICE_INLINE_FUNC explicit CoopAny(CoopTileSpan group)
        : kind_(TileSpan), groupSize_(Intrin::simtWidth * group.nTiles),
          mask_(0), firstTile_(group.t0), barrierId_(1 + group.id) {}

    FLAGCX_DEVICE_INLINE_FUNC explicit CoopAny(CoopLanes group)
        : kind_(Lanes), groupSize_(0), mask_(group.laneMask()), firstTile_(0),
          barrierId_(0) {}

    FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
      switch (kind_) {
        case Thread:
          return 0;
        case Tile:
          return Intrin::lane() % groupSize_;
        case Block:
          return FLAGCX_THREAD_IDX_X;
        case TileSpan:
          return FLAGCX_THREAD_IDX_X - Intrin::simtWidth * firstTile_;
        case Lanes:
          return Intrin::popc(mask_ & Intrin::lanemaskLt());
      }
      FLAGCX_DEVICE_TRAP();
      return 0;
    }

    FLAGCX_DEVICE_INLINE_FUNC int size() const {
      switch (kind_) {
        case Thread:
          return 1;
        case Tile:
        case TileSpan:
          return groupSize_;
        case Block:
          return FLAGCX_BLOCK_DIM_X;
        case Lanes:
          return Intrin::popc(mask_);
      }
      FLAGCX_DEVICE_TRAP();
      return 0;
    }

    FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t memberMask() const {
      if (kind_ == Lanes)
        return mask_;
      if (kind_ == Tile)
        return (Intrin::fullMask() >> (Intrin::simtWidth - groupSize_))
               << (Intrin::lane() & -groupSize_);
      return 0;
    }

    FLAGCX_DEVICE_INLINE_FUNC void sync() const {
      switch (kind_) {
        case Thread:
          return;
        case Tile:
          Intrin::syncwarp(memberMask());
          return;
        case Block:
          FLAGCX_DEVICE_SYNC_THREADS();
          return;
        case TileSpan:
          Intrin::namedBarrierSync(barrierId_, groupSize_);
          return;
        case Lanes:
          Intrin::syncwarp(mask_);
          return;
      }
      FLAGCX_DEVICE_TRAP();
    }

  private:
    enum Kind : uint32_t { Thread, Tile, Block, TileSpan, Lanes };
    Kind kind_;
    int groupSize_;
    flagcxLaneMask_t mask_;
    int firstTile_;
    int barrierId_;
  };
};

template <int N>
struct PlatformTileWidth<PlatformTraits<PpuPlatform>::CoopTile<N>> {
  static constexpr int value = N;
};

static_assert(sizeof(PlatformTraits<PpuPlatform>::CoopAny) == 24 &&
                  alignof(PlatformTraits<PpuPlatform>::CoopAny) == 8,
              "PPU CoopAny must retain its opaque IR layout");
static_assert(sizeof(PlatformTraits<PpuPlatform>::CoopAny) ==
                      sizeof(PlatformCoop) &&
                  alignof(PlatformTraits<PpuPlatform>::CoopAny) ==
                      alignof(PlatformCoop),
              "PPU CoopAny must preserve the common CoopAny size/alignment");

// HGGC clock64() reports cycles. Callers supply the device clock rate (kHz)
// explicitly for nanosecond conversion; never interpret PPU ticks as ns.
struct PlatformTraits<PpuPlatform>::Clock {
  using tick_t = uint64_t;
  static FLAGCX_DEVICE_INLINE_FUNC tick_t now() {
#if defined(FLAGCX_PPU_DEVICE_COMPILE)
    return clock64();
#else
    FLAGCX_DEVICE_TRAP();
#endif
  }
  static FLAGCX_HOST_DEVICE_INLINE_FUNC tick_t elapsedTicks(tick_t start,
                                                            tick_t end) {
    return end - start;
  }
  static FLAGCX_HOST_DEVICE_INLINE_FUNC tick_t
  elapsedNs(tick_t start, tick_t end, uint32_t clockRateKHz) {
    if (clockRateKHz == 0)
      FLAGCX_DEVICE_TRAP();
    const tick_t ticks = elapsedTicks(start, end);
    return (ticks / clockRateKHz) * 1000000ull +
           (ticks % clockRateKHz) * 1000000ull / clockRateKHz;
  }
  static tick_t elapsedNs(tick_t, tick_t) = delete;
};

struct PlatformTraits<PpuPlatform>::CoopOps {
  using Platform = PlatformTraits<PpuPlatform>;

  // MMIO additionally requires a caller-verified mapped I/O address and
  // access permissions; no enum can establish pointer provenance by itself.

  // One batch belongs to one issuing thread. It does not represent a Coop-wide
  // completion event and cannot be used to wait for storeAsync.
  struct AsyncCopyBatch {
    bool issued = false;
    bool committed = false;
  };

  // Shapes retain the public interface; the SDK baseline uses typed values.
  // Each caller performs its own load/store, including for Local addresses.
  template <
      typename T, typename Shape, flagcxDeviceMemorySpace_t Space,
      flagcxDeviceMemoryOrder_t Order = flagcxDeviceMemoryOrderWeak,
      flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem,
      flagcxDeviceMemoryAccessKind_t Kind = flagcxDeviceMemoryAccessKindNormal,
      flagcxDeviceLoadIntent_t Intent = flagcxDeviceLoadIntentOrdinary,
      flagcxDeviceCacheHint_t CacheHint = flagcxDeviceCacheHintNone,
      typename Coop>
  static FLAGCX_DEVICE_INLINE_FUNC T load(Coop coop, const T *src) {
    (void)coop;
    return Platform::Intrin::template load<T, Shape, Space, Order, Scope, Kind,
                                           Intent, CacheHint>(src);
  }

  template <
      typename T, typename Shape, flagcxDeviceMemorySpace_t Space,
      flagcxDeviceMemoryOrder_t Order = flagcxDeviceMemoryOrderWeak,
      flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem,
      flagcxDeviceMemoryAccessKind_t Kind = flagcxDeviceMemoryAccessKindNormal,
      flagcxDeviceCacheHint_t CacheHint = flagcxDeviceCacheHintNone,
      typename Coop>
  static FLAGCX_DEVICE_INLINE_FUNC void store(Coop coop, T *dst, T value) {
    (void)coop;
    Platform::Intrin::template store<T, Shape, Space, Order, Scope, Kind,
                                     CacheHint>(dst, value);
  }

  // For callers that guarantee a full warp and one common 512B-aligned
  // global base per operand before entering the loop.
  struct AlignedWarp512 {};

  template <bool Receive = false>
  static FLAGCX_DEVICE_INLINE_FUNC Bulk16 load(Platform::CoopWarp,
                                               const void *base,
                                               AlignedWarp512) {
    return Platform::Intrin::template bulkLoad<Receive>(base);
  }

  template <bool Remote = false>
  static FLAGCX_DEVICE_INLINE_FUNC void store(Platform::CoopWarp, void *base,
                                              Bulk16 value, AlignedWarp512) {
    if (Remote)
      return Platform::Intrin::remoteBulkStore(base, value);
    return Platform::Intrin::bulkStore(base, value);
  }

  template <bool Receive, bool Remote>
  static FLAGCX_DEVICE_INLINE_FUNC void copy(Platform::CoopWarp, void *dst,
                                             const void *src, AlignedWarp512) {
    Platform::Intrin::template bulkCopy<Receive, Remote>(dst, src);
  }

  static FLAGCX_DEVICE_INLINE_FUNC void
  copyBlockBytes(Platform::CoopBlock block, void *dstIn, const void *srcIn,
                 size_t bytes, bool peerDst) {
    using Intrin = Platform::Intrin;
    constexpr size_t chunk = Intrin::bulkGranularity;
    constexpr int width = Intrin::simtWidth;
    const int rank = block.threadRank(), size = block.size();
    auto *dst = static_cast<unsigned char *>(dstIn);
    auto *src = static_cast<const unsigned char *>(srcIn);
    if (bytes >= chunk && size % width == 0 && canUseBulk(dst) &&
        canUseBulk(src) && Intrin::warpUniform(bytes)) {
      // The whole block receives one range. Each warp owns disjoint tiles.
      const size_t tiles = bytes / chunk;
      for (size_t i = rank / width; i < tiles; i += size / width) {
        if (peerDst)
          copy<false, true>(Platform::CoopWarp{}, dst + i * chunk,
                            src + i * chunk, AlignedWarp512{});
        else
          copy<false, false>(Platform::CoopWarp{}, dst + i * chunk,
                             src + i * chunk, AlignedWarp512{});
      }
      dst += tiles * chunk;
      src += tiles * chunk;
      bytes %= chunk;
    }
    if (bytes)
      Intrin::copyBytesStridedImpl(dst, src, bytes, rank, size);
  }

  // Opt in to a shared base and a striped register layout, never reinterpret
  // ordinary per-thread pointers as a collective access.
  template <bool Receive = false, typename Coop>
  static FLAGCX_DEVICE_INLINE_FUNC Bulk16 load(Coop coop, const void *base,
                                               WarpStriped4x32) {
    static_assert(PlatformTileWidth<Coop>::value == Platform::Intrin::simtWidth,
                  "striped global load requires CoopWarp");
    if (canUseBulk(base))
      return Platform::Intrin::template bulkLoad<Receive>(base);
    Bulk16 value;
    auto src = static_cast<const unsigned char *>(base);
    for (int j = 0; j < 4; ++j) {
      const auto *word = src + (j * coop.size() + coop.threadRank()) * 4;
      if (Receive) {
        auto *dst = reinterpret_cast<unsigned char *>(&value.words[j]);
        for (int k = 0; k < 4; ++k)
          dst[k] = static_cast<const volatile unsigned char *>(word)[k];
      } else {
        __builtin_memcpy(&value.words[j], word, 4);
      }
    }
    return value;
  }

  template <bool Remote = false, typename Coop>
  static FLAGCX_DEVICE_INLINE_FUNC void store(Coop coop, void *base,
                                              Bulk16 value, WarpStriped4x32) {
    static_assert(PlatformTileWidth<Coop>::value == Platform::Intrin::simtWidth,
                  "striped global store requires CoopWarp");
    if (canUseBulk(base)) {
      if (Remote)
        return Platform::Intrin::remoteBulkStore(base, value);
      return Platform::Intrin::bulkStore(base, value);
    }
    auto dst = static_cast<unsigned char *>(base);
    for (int j = 0; j < 4; ++j)
      __builtin_memcpy(dst + (j * coop.size() + coop.threadRank()) * 4,
                       &value.words[j], 4);
  }

  // Cooperative byte copy between the selected address spaces.
  // For a full warp copying Global -> Global with 512B-aligned addresses,
  // 512B chunks use Intrin::bulkCopy and any tail or unaligned range falls
  // back to copyBytesStridedImpl.
  template <flagcxDeviceMemorySpace_t SrcSpace,
            flagcxDeviceMemorySpace_t DstSpace, bool Receive = false,
            bool Remote = false, typename Coop>
  static FLAGCX_DEVICE_INLINE_FUNC void
  copyBytes(Coop coop, void *dstIn, const void *srcIn, size_t bytes) {
    static_assert(SrcSpace >= flagcxDeviceMemoryLocal &&
                      SrcSpace <= flagcxDeviceMemoryGlobal &&
                      DstSpace >= flagcxDeviceMemoryLocal &&
                      DstSpace <= flagcxDeviceMemoryGlobal,
                  "invalid PPU memory space");
    static_assert((SrcSpace != flagcxDeviceMemoryLocal &&
                   DstSpace != flagcxDeviceMemoryLocal) ||
                      std::is_same<Coop, Platform::CoopThread>::value,
                  "Local cooperative copy requires CoopThread");
    static_assert(
        (!Receive && !Remote) ||
            (SrcSpace == flagcxDeviceMemoryGlobal &&
             DstSpace == flagcxDeviceMemoryGlobal &&
             PlatformTileWidth<Coop>::value == Platform::Intrin::simtWidth),
        "PPU Receive/Remote bulk copy requires CoopWarp and Global memory");
    constexpr bool kUseWarpBulk =
        SrcSpace == flagcxDeviceMemoryGlobal &&
        DstSpace == flagcxDeviceMemoryGlobal &&
        PlatformTileWidth<Coop>::value == Platform::Intrin::simtWidth;
    copyBytesDispatch<Receive, Remote>(coop, dstIn, srcIn, bytes, kUseWarpBulk);
  }

  // Count is a number of T values. Full-warp Global -> Global copies use the
  // 512B bulk path when aligned; all other cases copy strided elements via
  // Intrin::copy.
  template <typename T, typename SrcShape, typename DstShape,
            flagcxDeviceMemorySpace_t SrcSpace,
            flagcxDeviceMemorySpace_t DstSpace,
            flagcxDeviceMemoryOrder_t SrcOrder = flagcxDeviceMemoryOrderWeak,
            flagcxDeviceMemoryOrder_t DstOrder = flagcxDeviceMemoryOrderWeak,
            flagcxDeviceScope_t SrcScope = flagcxDeviceScopeSystem,
            flagcxDeviceScope_t DstScope = flagcxDeviceScopeSystem,
            flagcxDeviceMemoryAccessKind_t SrcKind =
                flagcxDeviceMemoryAccessKindNormal,
            flagcxDeviceMemoryAccessKind_t DstKind =
                flagcxDeviceMemoryAccessKindNormal,
            flagcxDeviceLoadIntent_t SrcIntent = flagcxDeviceLoadIntentOrdinary,
            flagcxDeviceCacheHint_t SrcCacheHint = flagcxDeviceCacheHintNone,
            flagcxDeviceCacheHint_t DstCacheHint = flagcxDeviceCacheHintNone,
            typename Coop, typename Count>
  static FLAGCX_DEVICE_INLINE_FUNC void copy(Coop coop, T *dst, const T *src,
                                             Count count) {
    static_assert(std::is_trivially_copyable<T>::value,
                  "PPU copy requires a trivially copyable value");
    static_assert(std::is_integral<Count>::value, "count must be integral");
    static_assert(SrcSpace >= flagcxDeviceMemoryLocal &&
                      SrcSpace <= flagcxDeviceMemoryGlobal &&
                      DstSpace >= flagcxDeviceMemoryLocal &&
                      DstSpace <= flagcxDeviceMemoryGlobal,
                  "invalid PPU memory space");
    static_assert(SrcKind == flagcxDeviceMemoryAccessKindNormal &&
                      DstKind == flagcxDeviceMemoryAccessKindNormal &&
                      SrcCacheHint == flagcxDeviceCacheHintNone &&
                      DstCacheHint == flagcxDeviceCacheHintNone &&
                      SrcIntent == flagcxDeviceLoadIntentOrdinary,
                  "PPU copy has no verified MMIO, cache-hint or "
                  "immutable-load contract");
    static_assert(SrcOrder == flagcxDeviceMemoryOrderWeak &&
                      DstOrder == flagcxDeviceMemoryOrderWeak,
                  "use PPU Atomic ops for ordered accesses");
    static_assert((SrcSpace != flagcxDeviceMemoryLocal &&
                   DstSpace != flagcxDeviceMemoryLocal) ||
                      std::is_same<Coop, Platform::CoopThread>::value,
                  "Local cooperative copy requires CoopThread");
    (void)sizeof(SrcShape);
    (void)sizeof(DstShape);
    (void)SrcScope;
    (void)DstScope;
    if (negativeCount(count, typename std::is_signed<Count>::type()))
      reject();
    const size_t n = static_cast<size_t>(count);
    if (n > SIZE_MAX / sizeof(T))
      reject();
    constexpr bool kUseWarpBulk =
        SrcSpace == flagcxDeviceMemoryGlobal &&
        DstSpace == flagcxDeviceMemoryGlobal &&
        PlatformTileWidth<Coop>::value == Platform::Intrin::simtWidth;
    typedCopyDispatch<T, SrcShape, DstShape, SrcSpace, DstSpace, SrcOrder,
                      DstOrder, SrcScope, DstScope, SrcKind, DstKind, SrcIntent,
                      SrcCacheHint, DstCacheHint>(
        coop, dst, src, n, std::integral_constant<bool, kUseWarpBulk>{});
  }

  // Element-count convenience form with explicit address spaces. Full-warp
  // Global -> Global copies dispatch to the 512B bulk path when aligned.
  template <flagcxDeviceMemorySpace_t SrcSpace,
            flagcxDeviceMemorySpace_t DstSpace, bool Receive = false,
            bool Remote = false, typename Coop, typename DstPtr,
            typename SrcPtr, typename Count>
  static FLAGCX_DEVICE_INLINE_FUNC void copy(Coop coop, DstPtr dst, SrcPtr src,
                                             Count count) {
    copyBytes<SrcSpace, DstSpace, Receive, Remote>(
        coop, dst, src, copySize<DstPtr, SrcPtr>(count));
  }

  // Preserve the existing arbitrary-size byte-copy form for callers that do
  // not specify address spaces. Without a runtime address-space query, PPU
  // cannot assume pointers are Global here, so this stays on strided copy.
  template <typename Coop, typename DstPtr, typename SrcPtr, typename Count>
  static FLAGCX_DEVICE_INLINE_FUNC void copy(Coop coop, DstPtr dst, SrcPtr src,
                                             Count count) {
    const size_t bytes = copySize<DstPtr, SrcPtr>(count);
    if (coop.size() <= 0 || coop.threadRank() < 0 ||
        coop.threadRank() >= coop.size())
      reject();
    if (bytes == 0)
      return;
    Platform::Intrin::copyBytesStridedImpl(dst, src, bytes, coop.threadRank(),
                                           coop.size());
  }

  template <typename Coop, typename T>
  static FLAGCX_DEVICE_INLINE_FUNC T broadcast(Coop coop, T value, int root) {
    static_assert(std::is_trivially_copyable<T>::value && sizeof(T) <= 8,
                  "broadcast supports trivially copyable values up to 8 bytes");
    return PlatformCoopOps<Platform::Intrin>::broadcast(&coop, value, root);
  }

  template <typename Coop, typename T, typename RedOp>
  static FLAGCX_DEVICE_INLINE_FUNC T reduce(Coop coop, T value, RedOp op) {
    return PlatformCoopOps<Platform::Intrin>::reduce(&coop, value, op);
  }

  template <typename Coop>
  static FLAGCX_DEVICE_INLINE_FUNC void
  fence(Coop coop, flagcxDeviceMemoryOrder_t order, flagcxDeviceScope_t scope) {
    (void)coop;
    if (scope < flagcxDeviceScopeSystem || scope > flagcxDeviceScopeThread)
      reject();
    if (order == flagcxDeviceMemoryOrderRelaxed)
      return;
    if (order < flagcxDeviceMemoryOrderAcquire ||
        order > flagcxDeviceMemoryOrderSeqCst)
      reject();
#if defined(FLAGCX_PPU_DEVICE_COMPILE)
    switch (scope) {
      case flagcxDeviceScopeSystem:
        Platform::Intrin::threadfenceSystem();
        return;
      case flagcxDeviceScopeDevice:
        Platform::Intrin::threadfenceDevice();
        return;
      case flagcxDeviceScopeBlock:
        __threadfence_block();
        return;
      case flagcxDeviceScopeThread:
        asm volatile("" ::: "memory");
        return;
      default:
        reject();
    }
#else
    reject();
#endif
  }

  // The SDK baseline does not establish NVIDIA bulk-group or MMIO semantics.
  // Keep unsupported APIs explicit instead of substituting synchronous copies.
  template <typename Coop, typename DstPtr, typename SrcPtr, typename Count,
            flagcxDeviceMemorySpace_t DstSpace = flagcxDeviceMemoryGlobal,
            flagcxDeviceMemorySpace_t SrcSpace = flagcxDeviceMemoryScratchpad>
  static FLAGCX_DEVICE_INLINE_FUNC void copyAsync(Coop, AsyncCopyBatch &,
                                                  DstPtr, SrcPtr, Count) {
    static_assert(sizeof(Coop) == 0, "PPU asynchronous copy is not supported");
  }
  template <typename Coop>
  static FLAGCX_DEVICE_INLINE_FUNC void commitAsync(Coop, AsyncCopyBatch &) {
    static_assert(sizeof(Coop) == 0, "PPU asynchronous copy is not supported");
  }
  template <typename Coop>
  static FLAGCX_DEVICE_INLINE_FUNC void waitAsync(Coop, AsyncCopyBatch &) {
    static_assert(sizeof(Coop) == 0, "PPU asynchronous copy is not supported");
  }
  template <
      typename Coop, typename Ptr, typename T,
      flagcxDeviceMemorySpace_t Space = flagcxDeviceMemoryGlobal,
      flagcxDeviceMemoryAccessKind_t Kind = flagcxDeviceMemoryAccessKindNormal,
      flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem, typename Order>
  static FLAGCX_DEVICE_INLINE_FUNC void storeAsync(Coop, Ptr, T, Order) {
    static_assert(sizeof(Coop) == 0, "PPU asynchronous store is not supported");
  }

private:
  template <typename DstPtr, typename SrcPtr, typename Count>
  static FLAGCX_DEVICE_INLINE_FUNC size_t copySize(Count count) {
    static_assert(std::is_pointer<DstPtr>::value &&
                      std::is_pointer<SrcPtr>::value,
                  "copy requires typed source and destination pointers");
    using Dst = typename std::remove_cv<
        typename std::remove_pointer<DstPtr>::type>::type;
    using Src = typename std::remove_cv<
        typename std::remove_pointer<SrcPtr>::type>::type;
    static_assert(std::is_same<Dst, Src>::value &&
                      std::is_trivially_copyable<Dst>::value,
                  "copy requires equal, trivially copyable element types");
    static_assert(std::is_integral<Count>::value, "count must be integral");
    static_assert(
        !std::is_const<typename std::remove_pointer<DstPtr>::type>::value &&
            !std::is_volatile<
                typename std::remove_pointer<DstPtr>::type>::value &&
            !std::is_volatile<
                typename std::remove_pointer<SrcPtr>::type>::value,
        "copy requires non-const, non-volatile destination and source");
    if (negativeCount(count, typename std::is_signed<Count>::type()))
      reject();
    const size_t n = static_cast<size_t>(count);
    if (n > SIZE_MAX / sizeof(Dst))
      reject();
    return n * sizeof(Dst);
  }

  static FLAGCX_DEVICE_INLINE_FUNC bool canUseBulk(const void *base) {
#if defined(FLAGCX_PPU_DEVICE_COMPILE) && defined(__HGGC_ARCH__)
    using Intrin = Platform::Intrin;
    uintptr_t addr = reinterpret_cast<uintptr_t>(base);
    return Intrin::activemask() == Intrin::fullMask() &&
           Intrin::warpUniform(addr) && (addr % Intrin::bulkGranularity == 0);
#else
    (void)base;
    return false;
#endif
  }

  template <bool Receive, bool Remote, typename Coop>
  static FLAGCX_DEVICE_INLINE_FUNC void
  copyBytesDispatch(Coop coop, void *dstIn, const void *srcIn, size_t bytes,
                    bool warpGlobal) {
    if (coop.size() <= 0 || coop.threadRank() < 0 ||
        coop.threadRank() >= coop.size())
      reject();
    if (bytes == 0)
      return;
    auto dst = static_cast<unsigned char *>(dstIn);
    auto src = static_cast<const unsigned char *>(srcIn);
    constexpr size_t chunk = Platform::Intrin::bulkGranularity;
    if (warpGlobal && bytes >= chunk && canUseBulk(dst) && canUseBulk(src) &&
        Platform::Intrin::warpUniform(bytes)) {
      do {
        Platform::Intrin::template bulkCopy<Receive, Remote>(dst, src);
        bytes -= chunk;
        dst += chunk;
        src += chunk;
      } while (bytes >= chunk);
    }
    if (!bytes)
      return;
    int rank = coop.threadRank(), size = coop.size();
    if (warpGlobal) {
      const auto active = Platform::Intrin::activemask();
      rank = Platform::Intrin::popc(active & Platform::Intrin::lanemaskLt());
      size = Platform::Intrin::popc(active);
    }
    if (Receive) {
      for (size_t i = rank; i < bytes; i += size)
        dst[i] = static_cast<const volatile unsigned char *>(src)[i];
    } else {
      Platform::Intrin::copyBytesStridedImpl(dst, src, bytes, rank, size);
    }
  }

  template <
      typename T, typename SrcShape, typename DstShape,
      flagcxDeviceMemorySpace_t SrcSpace, flagcxDeviceMemorySpace_t DstSpace,
      flagcxDeviceMemoryOrder_t SrcOrder, flagcxDeviceMemoryOrder_t DstOrder,
      flagcxDeviceScope_t SrcScope, flagcxDeviceScope_t DstScope,
      flagcxDeviceMemoryAccessKind_t SrcKind,
      flagcxDeviceMemoryAccessKind_t DstKind,
      flagcxDeviceLoadIntent_t SrcIntent, flagcxDeviceCacheHint_t SrcCacheHint,
      flagcxDeviceCacheHint_t DstCacheHint, typename Coop>
  static FLAGCX_DEVICE_INLINE_FUNC void
  typedCopyDispatch(Coop coop, T *dst, const T *src, size_t n,
                    std::false_type) {
    if (coop.size() <= 0 || coop.threadRank() < 0 ||
        coop.threadRank() >= coop.size())
      reject();
    if (n == 0)
      return;
    const size_t step = static_cast<size_t>(coop.size());
    for (size_t i = static_cast<size_t>(coop.threadRank()); i < n;) {
      Platform::Intrin::template copy<T, SrcShape, DstShape, SrcSpace, DstSpace,
                                      SrcOrder, DstOrder, SrcScope, DstScope,
                                      SrcKind, DstKind, SrcIntent, SrcCacheHint,
                                      DstCacheHint>(dst + i, src + i);
      if (n - i <= step)
        break;
      i += step;
    }
  }

  template <
      typename T, typename SrcShape, typename DstShape,
      flagcxDeviceMemorySpace_t SrcSpace, flagcxDeviceMemorySpace_t DstSpace,
      flagcxDeviceMemoryOrder_t SrcOrder, flagcxDeviceMemoryOrder_t DstOrder,
      flagcxDeviceScope_t SrcScope, flagcxDeviceScope_t DstScope,
      flagcxDeviceMemoryAccessKind_t SrcKind,
      flagcxDeviceMemoryAccessKind_t DstKind,
      flagcxDeviceLoadIntent_t SrcIntent, flagcxDeviceCacheHint_t SrcCacheHint,
      flagcxDeviceCacheHint_t DstCacheHint, typename Coop>
  static FLAGCX_DEVICE_INLINE_FUNC void
  typedCopyDispatch(Coop coop, T *dst, const T *src, size_t n, std::true_type) {
    copyBytes<SrcSpace, DstSpace>(coop, dst, src, n * sizeof(T));
  }

  static FLAGCX_DEVICE_INLINE_FUNC void reject() {
#if defined(FLAGCX_PPU_DEVICE_COMPILE)
    FLAGCX_DEVICE_TRAP();
#else
    assert(false && "unsupported PPU CoopOps operation");
#endif
  }

  template <typename Count>
  static FLAGCX_HOST_DEVICE_INLINE_FUNC bool negativeCount(Count count,
                                                           std::true_type) {
    return count < 0;
  }

  template <typename Count>
  static FLAGCX_HOST_DEVICE_INLINE_FUNC bool negativeCount(Count,
                                                           std::false_type) {
    return false;
  }
};

#endif // FLAGCX_PPU_PLATFORM_TRAITS_H_
