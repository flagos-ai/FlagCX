/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 * Copyright (c) 2015-2025, NVIDIA CORPORATION. All rights reserved.
 *
 * NCCL Vendor Device Traits — wraps NCCL device API types.
 * Extracted from nvidia_comm_traits.h for modular backend selection.
 *
 * Included when FLAGCX_COMM_TRAITS_CCL is defined.
 ************************************************************************/

#ifndef FLAGCX_NCCL_COMM_TRAITS_H_
#define FLAGCX_NCCL_COMM_TRAITS_H_

#include <stdio.h>
#include <utility>

#include "nccl.h"
#ifndef __CUDACC__
#include "flagcx.h"
#include "nvidia_adaptor.h"
#include "sym_heap.h"
#endif

// ============================================================
// NVIDIA Vendor Backend (NCCL device API)
// ============================================================
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 29, 0)

#include "nccl_device.h"

struct NcclBackend {};

template <>
struct CommTraits<NcclBackend> {
  // Platform capabilities (via using, not inheritance)
  using Intrin = PlatformTraits<NvidiaPlatform>::Intrin;
  using Atomic = PlatformTraits<NvidiaPlatform>::Atomic;
  using CoopOps = PlatformTraits<NvidiaPlatform>::CoopOps;
  using Clock = PlatformTraits<NvidiaPlatform>::Clock;

  // ---- Team: wraps ncclTeam_t ----
  // Exposes nRanks/rank/stride for direct field access (used by flagcxTeam)
  struct Team {
    int nRanks, rank, stride;

    FLAGCX_HOST_DEVICE_INLINE_FUNC Team() : nRanks(0), rank(0), stride(0) {}
    FLAGCX_HOST_DEVICE_INLINE_FUNC Team(int nr, int r, int s)
        : nRanks(nr), rank(r), stride(s) {}

    // Implicit conversion to ncclTeam_t for NCCL API calls
    FLAGCX_HOST_DEVICE_INLINE_FUNC operator ncclTeam_t() const {
      ncclTeam_t t;
      t.nRanks = nRanks;
      t.rank = rank;
      t.stride = stride;
      return t;
    }
  };

  // ---- Multimem: wraps ncclMultimemHandle_t ----
  struct Multimem {
    ncclMultimemHandle_t _impl;

    FLAGCX_HOST_DEVICE_INLINE_FUNC Multimem() : _impl() {}

    // Implicit conversion for NCCL API calls
    FLAGCX_HOST_DEVICE_INLINE_FUNC operator ncclMultimemHandle_t() const {
      return _impl;
    }
  };

  // ---- Window: wraps ncclWindow_t ----
  struct Window {
    ncclWindow_t _impl;
    size_t _viewOffset;
    size_t _viewSize;
    void *_rawPtr;

    FLAGCX_HOST_DEVICE_INLINE_FUNC Window()
        : _impl(nullptr), _viewOffset(0), _viewSize(0), _rawPtr(nullptr) {}

#if FLAGCX_CHECK_DEVICE_CC
    FLAGCX_DEVICE_INLINE_FUNC bool validRange(size_t offset, size_t bytes,
                                              int) const {
      return flagcxValidViewRange(offset, bytes, _viewOffset, _viewSize);
    }

    FLAGCX_DEVICE_INLINE_FUNC void *
    getPeerPointer(size_t offset, const Team &team, int peer) const {
      if (!flagcxValidTeamPeer(team, peer) || !hasAccess() ||
          !validRange(offset, 1, 0))
        return nullptr;
      return ncclGetPeerPointer(_impl, _viewOffset + offset, (ncclTeam_t)team,
                                peer);
    }

    // NCCL window mappings support all declared access contracts.
    FLAGCX_DEVICE_INLINE_FUNC void *
    getPeerPointer(size_t offset, const Team &team, int peer,
                   flagcxDeviceMemoryAccessIntent_t access) const {
      return flagcxValidAccessIntent(access)
                 ? getPeerPointer(offset, team, peer)
                 : nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC void *getLocalPointer(size_t offset) const {
      if (!validRange(offset, 1, 0))
        return nullptr;
      if (!hasAccess())
        return flagcxOffsetPointer(_rawPtr, offset);
      return ncclGetLocalPointer(_impl, _viewOffset + offset);
    }

    FLAGCX_DEVICE_INLINE_FUNC void *getIntraPointer(size_t offset,
                                                    int peer) const {
      if (peer < 0 || !hasAccess() || !validRange(offset, 1, 0))
        return nullptr;
      return ncclGetLsaPointer(_impl, _viewOffset + offset, peer);
    }

    FLAGCX_DEVICE_INLINE_FUNC void *
    getIntraPointer(size_t offset, int peer,
                    flagcxDeviceMemoryAccessIntent_t access) const {
      return flagcxValidAccessIntent(access) ? getIntraPointer(offset, peer)
                                             : nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC void *
    getMulticastPointer(size_t offset, const Multimem &mm) const {
      if (!hasAccess() || !validRange(offset, 1, 0))
        return nullptr;
      return ncclGetMultimemPointer(_impl, _viewOffset + offset, mm._impl);
    }
#endif // FLAGCX_CHECK_DEVICE_CC

    FLAGCX_HOST_DEVICE_INLINE_FUNC bool hasAccess() const {
      return _impl != nullptr;
    }
    FLAGCX_HOST_DEVICE_INLINE_FUNC void *getRawPtr() const { return _rawPtr; }
    FLAGCX_HOST_DEVICE_INLINE_FUNC void **getDevPeerPtrs() const {
      return nullptr;
    }
    FLAGCX_HOST_DEVICE_INLINE_FUNC int getMrIndex() const { return -1; }

    FLAGCX_HOST_DEVICE_INLINE_FUNC bool operator==(const Window &o) const {
      return _impl == o._impl && _viewOffset == o._viewOffset;
    }
    FLAGCX_HOST_DEVICE_INLINE_FUNC bool operator!=(const Window &o) const {
      return !(*this == o);
    }
  };

  // ---- Comm: wraps ncclDevComm ----
  struct Comm {
    ncclDevComm _impl;

    FLAGCX_HOST_DEVICE_INLINE_FUNC Comm() : _impl() {}

    // Implicit conversion to ncclDevComm for NCCL API calls
    FLAGCX_HOST_DEVICE_INLINE_FUNC operator const ncclDevComm &() const {
      return _impl;
    }

    FLAGCX_DEVICE_INLINE_FUNC int getIntraRank() const { return _impl.lsaRank; }
    FLAGCX_DEVICE_INLINE_FUNC int getIntraSize() const { return _impl.lsaSize; }
    FLAGCX_DEVICE_INLINE_FUNC int getRank() const { return _impl.rank; }
    FLAGCX_DEVICE_INLINE_FUNC int getSize() const { return _impl.nRanks; }
    FLAGCX_DEVICE_INLINE_FUNC void *getFifoBuffer(int /*contextId*/) const {
      return nullptr;
    }
    FLAGCX_DEVICE_INLINE_FUNC Multimem getMulticastHandle() const {
      Multimem mm;
      mm._impl = _impl.lsaMultimem;
      return mm;
    }

    // P2P signal support — NCCL GIN does not expose P2P signal path
    FLAGCX_DEVICE_INLINE_FUNC bool p2pSignalSupport(int /*peer*/) const {
      return false;
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t *getSignalPeerPtr(int /*peer*/) const {
      return nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC bool usesDirectP2pSignals() const {
      return false;
    }

    FLAGCX_DEVICE_INLINE_FUNC bool isOneSidedTransportReady() const {
      return _impl.ginConnectionCount > 0;
    }

    FLAGCX_DEVICE_INLINE_FUNC bool supportsDirectCounterAccess() const {
      return false;
    }

    // No-op: vendor Comm is populated via devComm pointer cast
    template <typename DI>
    static FLAGCX_HOST_DEVICE_INLINE_FUNC void
    populateFromInternal(Comm &, const DI &) {}
  };

#if FLAGCX_CHECK_DEVICE_CC
  // These groups carry no per-instance state. Keep one implementation of
  // rank, lane mask and synchronization across Default, NVSHMEM and NCCL.
  using CoopBlock = PlatformTraits<NvidiaPlatform>::CoopBlock;
  template <int N>
  using CoopTile = PlatformTraits<NvidiaPlatform>::CoopTile<N>;
  using CoopThread = PlatformTraits<NvidiaPlatform>::CoopThread;
  using CoopWarp = PlatformTraits<NvidiaPlatform>::CoopWarp;

  FLAGCX_DEVICE_INLINE_FUNC static ncclCoopCta toNccl(CoopBlock) {
    static_assert(std::is_empty<ncclCoopCta>::value &&
                      sizeof(CoopBlock) == sizeof(ncclCoopCta) &&
                      alignof(CoopBlock) == alignof(ncclCoopCta),
                  "NCCL CTA requires a stateful wrapper");
    return {};
  }
  template <int N>
  FLAGCX_DEVICE_INLINE_FUNC static ncclCoopTile<N> toNccl(CoopTile<N>) {
    static_assert(std::is_empty<ncclCoopTile<N>>::value &&
                      sizeof(CoopTile<N>) == sizeof(ncclCoopTile<N>) &&
                      alignof(CoopTile<N>) == alignof(ncclCoopTile<N>),
                  "NCCL tile requires a stateful wrapper");
    return {};
  }

  // ---- CoopTileSpan: wraps ncclCoopWarpSpan ----
  struct CoopTileSpan {
    ncclCoopWarpSpan _impl;

    FLAGCX_DEVICE_INLINE_FUNC CoopTileSpan(int t0, int nTiles, int id)
        : _impl(t0, nTiles, platformSpanId<Intrin>(t0, nTiles, id)) {}

    FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
      return _impl.thread_rank();
    }
    FLAGCX_DEVICE_INLINE_FUNC int size() const { return _impl.size(); }
    FLAGCX_DEVICE_INLINE_FUNC void sync() { _impl.sync(); }
  };

  // ---- CoopLanes: wraps ncclCoopLanes ----
  struct CoopLanes {
    ncclCoopLanes _impl;

    FLAGCX_DEVICE_INLINE_FUNC static uint32_t
    nativeMask(flagcxLaneMask_t lmask) {
      platformValidateLanes<Intrin>(lmask);
      return static_cast<uint32_t>(lmask);
    }

    FLAGCX_DEVICE_INLINE_FUNC
    CoopLanes(flagcxLaneMask_t lmask = Intrin::fullMask())
        : _impl{nativeMask(lmask)} {}

    FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
      return _impl.thread_rank();
    }
    FLAGCX_DEVICE_INLINE_FUNC int size() const { return _impl.size(); }
    FLAGCX_DEVICE_INLINE_FUNC void sync() { _impl.sync(); }
    FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t laneMask() const {
      return static_cast<flagcxLaneMask_t>(_impl.lmask);
    }
    FLAGCX_DEVICE_API_DEPRECATED("use laneMask()")
    FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t getLmask() const {
      return laneMask();
    }
  };

  // NCCL no longer exports its erased group. Keep the existing inline
  // storage and vtable layout, with FlagCX owning the erased operation.
  using CoopAny = PlatformTraits<NvidiaPlatform>::CoopAny;
  static_assert(sizeof(CoopAny) == 16 + sizeof(void *) &&
                    alignof(CoopAny) == alignof(void *),
                "NCCL opaque Coop layout changed");

  // GIN borrows its caller's group. A barrier borrows its own _coop member
  // for the whole session, including the native session's destructor.
  struct CoopAnyRef {
    CoopAny *group;

    FLAGCX_DEVICE_INLINE_FUNC int thread_rank() const {
      return group->threadRank();
    }
    FLAGCX_DEVICE_INLINE_FUNC int size() const { return group->size(); }
    FLAGCX_DEVICE_INLINE_FUNC int num_threads() const { return size(); }
    FLAGCX_DEVICE_INLINE_FUNC void sync() { group->sync(); }
  };
#endif // FLAGCX_CHECK_DEVICE_CC

  // ---- Barrier handles ----
  struct IntraBarrierHandle {
    ncclLsaBarrierHandle _impl;
  };
  struct InterBarrierHandle {
    ncclGinBarrierHandle _impl;
  };

#if FLAGCX_CHECK_DEVICE_CC
  // ---- Barrier alias: delegates to standalone Barrier<Backend, Tag>
  // ----
  template <typename Tag, typename Coop>
  using Barrier = ::Barrier<NcclBackend, Tag, Coop>;

  // Stateful groups must retain their native mask, span or erased state.
  FLAGCX_DEVICE_INLINE_FUNC static ncclCoopWarpSpan &
  toNccl(CoopTileSpan &group) {
    return group._impl;
  }
  FLAGCX_DEVICE_INLINE_FUNC static ncclCoopLanes &toNccl(CoopLanes &group) {
    return group._impl;
  }
  FLAGCX_DEVICE_INLINE_FUNC static CoopAnyRef toNccl(CoopAny &group) {
    return {&group};
  }

  // Public groups wrap a backend group. Keep references tied to the owner.
  template <typename Coop>
  FLAGCX_DEVICE_INLINE_FUNC static auto toNccl(Coop &group)
      -> decltype(toNccl(group._base)) {
    return toNccl(group._base);
  }

  template <typename Coop>
  using NativeCoop =
      typename std::decay<decltype(toNccl(std::declval<Coop &>()))>::type;

  // ---- Action type conversion helpers (flagcx -> NCCL) ----
  FLAGCX_DEVICE_INLINE_FUNC static ncclGin_None toNccl(flagcxDevNet_None) {
    return {};
  }
  FLAGCX_DEVICE_INLINE_FUNC static ncclGin_SignalInc
  toNccl(flagcxDevNet_SignalInc a) {
    return {a.signal};
  }
  FLAGCX_DEVICE_INLINE_FUNC static ncclGin_SignalAdd
  toNccl(flagcxDevNet_SignalAdd a) {
    return {a.signal, a.value};
  }
  FLAGCX_DEVICE_INLINE_FUNC static ncclGin_CounterInc
  toNccl(flagcxDevNet_CounterInc a) {
    return {a.counter};
  }
  FLAGCX_DEVICE_INLINE_FUNC static ncclGin_DescriptorSmem
  toNccl(flagcxDevNet_DescriptorSmem a) {
    return {(ncclGinDescriptorSmem *)a.smem._impl};
  }

  // ---- Net: wraps ncclGin for one-sided operations ----
  struct Net {
    using Completion = PutCompletion<CompletionMechanism::Vendor,
                                     CompletionMechanism::Vendor, false>;
    Comm _dc;
    ncclGin _gin;
    int _contextId;
    flagcxDevNetResourceSharingMode_t _sharingMode;

    FLAGCX_DEVICE_INLINE_FUNC
    Net(const Comm &dc, int contextIndex,
        flagcxDevNetResourceSharingMode_t sharingMode =
            flagcxDevNetResourceSharingDevice)
        : _dc(dc), _gin(dc, contextIndex), _contextId(contextIndex),
          _sharingMode(sharingMode) {
      if (!flagcxDevNetResourceSharingModeValid(sharingMode))
        FLAGCX_DEVICE_TRAP();
      // Keep the native default protection, which also safely covers the
      // narrower Block/Thread promises on SDKs without sharing controls.
    }

    FLAGCX_DEVICE_INLINE_FUNC bool isIntraPeer(int peer) const {
      int intraBase = _dc.getRank() - _dc.getIntraRank();
      return peer >= intraBase && peer < intraBase + _dc.getIntraSize();
    }

    FLAGCX_DEVICE_INLINE_FUNC flagcxDevNetResourceSharingMode_t
    getResourceSharingMode() const {
      return _sharingMode;
    }

    FLAGCX_DEVICE_INLINE_FUNC bool supportsGet(const Team &, int) const {
      return false;
    }

    FLAGCX_DEVICE_INLINE_FUNC bool canSignal(int) const {
      return isValid() && _dc.isOneSidedTransportReady();
    }

    FLAGCX_DEVICE_INLINE_FUNC bool isValid() const { return true; }

    FLAGCX_DEVICE_INLINE_FUNC int getContextId() const { return _contextId; }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t *
    getSignalPtr(flagcxDevSignal_t /*signal*/) const {
      return nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t *
    getPeerSignalPtr(int /*localPeer*/, flagcxDevSignal_t /*signal*/) const {
      return nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t *
    getCounterPtr(flagcxDevCounter_t /*counter*/) const {
      return nullptr;
    }

    // --- One-sided: put (raw Window) ---
    template <typename RA, typename LA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_FUNC void
    put(Team team, int peer, Window dst, size_t dstOff, Window src,
        size_t srcOff, size_t bytes, RA ra, LA la, Coop coop, Desc desc,
        flagcxDeviceScope_t ar, flagcxDeviceScope_t es) const {
      if (!dst.hasAccess() || !src.hasAccess() ||
          !dst.validRange(dstOff, bytes, 0) ||
          !src.validRange(srcOff, bytes, 0))
        return flagcxRejectDeviceOperation();
      _gin.put((ncclTeam_t)team, peer, dst._impl, dst._viewOffset + dstOff,
               src._impl, src._viewOffset + srcOff, bytes, toNccl(ra),
               toNccl(la), toNccl(coop), toNccl(desc),
               Atomic::toNativeScope(ar), Atomic::toNativeScope(es));
    }

    // --- One-sided: putValue ---
    template <typename T, typename RA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_FUNC void
    putValue(Team team, int peer, Window dst, size_t dstOff, T value, RA ra,
             Coop coop, Desc desc, flagcxDeviceScope_t ar,
             flagcxDeviceScope_t es) const {
      if (!dst.hasAccess() || !dst.validRange(dstOff, sizeof(T), 0))
        return flagcxRejectDeviceOperation();
      _gin.putValue((ncclTeam_t)team, peer, dst._impl, dst._viewOffset + dstOff,
                    value, toNccl(ra), toNccl(coop), toNccl(desc),
                    Atomic::toNativeScope(ar), Atomic::toNativeScope(es));
    }

    // --- One-sided: signal ---
    template <typename RA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_FUNC void signal(Team team, int peer, RA ra, Coop coop,
                                          Desc desc, flagcxDeviceScope_t ar,
                                          flagcxDeviceScope_t es) const {
      _gin.signal((ncclTeam_t)team, peer, toNccl(ra), toNccl(coop),
                  toNccl(desc), Atomic::toNativeScope(ar),
                  Atomic::toNativeScope(es));
    }

    // --- One-sided: flush ---
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    flush(Coop coop, flagcxDeviceMemoryOrder_t order) const {
      _gin.flush(toNccl(coop), Atomic::toNativeOrder(order));
    }

    // --- One-sided: waitSignal ---
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignal(Coop coop, flagcxDevSignal_t signal, uint64_t least, int bits,
               flagcxDeviceMemoryOrder_t order) const {
      _gin.waitSignal(toNccl(coop), signal, least, bits,
                      Atomic::toNativeOrder(order));
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignalMeetShadow(Coop coop, flagcxDevSignal_t signal, int bits,
                         flagcxDeviceMemoryOrder_t order) const {
      _gin.waitSignalMeetShadow(toNccl(coop), signal, bits,
                                Atomic::toNativeOrder(order));
    }

    // NCCL broadcasts the result with overloads for concrete groups only.
    template <typename Uint>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignalFollowShadow(CoopAny, flagcxDevSignal_t, Uint, Uint *, Uint *,
                           int, flagcxDeviceMemoryOrder_t) const = delete;

    template <typename Coop, typename Uint>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignalFollowShadow(Coop coop, flagcxDevSignal_t signal, Uint leastDelta,
                           Uint *before, Uint *delta, int bits,
                           flagcxDeviceMemoryOrder_t order) const {
      _gin.waitSignalFollowShadow(toNccl(coop), signal, leastDelta, before,
                                  delta, bits, Atomic::toNativeOrder(order));
    }

    // --- Shadow manipulation ---
    FLAGCX_DEVICE_INLINE_FUNC uint64_t *
    getSignalShadowPtr(flagcxDevSignal_t signal) const {
      return _gin.getSignalShadowPtr(signal);
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    increaseSignalShadow(flagcxDevSignal_t signal, uint64_t delta) const {
      _gin.increaseSignalShadow(signal, delta);
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t
    readSignal(flagcxDevSignal_t signal, int bits,
               flagcxDeviceMemoryOrder_t order) const {
      return _gin.readSignal(signal, bits, Atomic::toNativeOrder(order));
    }

    FLAGCX_DEVICE_INLINE_FUNC void resetSignal(flagcxDevSignal_t signal) const {
      _gin.resetSignal(signal);
    }

    // --- Counter ---
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitCounter(Coop coop, flagcxDevCounter_t counter, uint64_t least, int bits,
                flagcxDeviceMemoryOrder_t order) const {
      _gin.waitCounter(toNccl(coop), counter, least, bits,
                       Atomic::toNativeOrder(order));
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t
    readCounter(flagcxDevCounter_t counter, int bits,
                flagcxDeviceMemoryOrder_t order) const {
      return _gin.readCounter(counter, bits, Atomic::toNativeOrder(order));
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    resetCounter(flagcxDevCounter_t counter) const {
      _gin.resetCounter(counter);
    }

    // --- Two-sided stubs (never called on vendor, exist for compilation) ---
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t send(Coop, Window, size_t, size_t,
                                                  flagcxDataType_t, int) const {
      return flagcxInternalError;
    }
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t recv(Coop, Window, size_t, size_t,
                                                  flagcxDataType_t, int) const {
      return flagcxInternalError;
    }
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t term(Coop) const {
      return flagcxInternalError;
    }
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t wait(Coop) const {
      return flagcxInternalError;
    }

    // There is no GIN read on this backend. Direct mapped reads are
    // resolved before entering Net.
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void get(Team, int, Window, size_t, Window,
                                       size_t, size_t, Coop) const {
      flagcxRejectDeviceOperation();
    }
  };
#endif // FLAGCX_CHECK_DEVICE_CC
};

// Put/Get entered NCCL's GIN fence API after 2.30.4. Older supported NCCL
// releases only define Relaxed, so keep their existing build and reject a
// strong fence instead of referring to missing enum members.
#if defined(FLAGCX_DEVICE_COMPILE) && FLAGCX_CHECK_DEVICE_CC
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 30, 7)
// File scope is required for CUDA __constant__ storage.
FLAGCX_MAYBE_UNUSED static FLAGCX_CONSTANT_MEMORY ncclGinFenceLevel
    flagcxDevNetFenceLevelMap[] = {
        ncclGinFenceLevel::Relaxed, ncclGinFenceLevel::Put,
        ncclGinFenceLevel::Get,
        static_cast<ncclGinFenceLevel>(
            static_cast<uint32_t>(ncclGinFenceLevel::Put) |
            static_cast<uint32_t>(ncclGinFenceLevel::Get))};
static_assert(sizeof(flagcxDevNetFenceLevelMap) /
                      sizeof(flagcxDevNetFenceLevelMap[0]) ==
                  static_cast<int>(flagcxDevNetFenceLevel::Put |
                                   flagcxDevNetFenceLevel::Get) +
                      1,
              "flagcxDevNetFenceLevelMap must cover all "
              "flagcxDevNetFenceLevel values");

FLAGCX_DEVICE_INLINE_FUNC ncclGinFenceLevel
flagcxToNcclGinFenceLevel(flagcxDevNetFenceLevel fence) {
  if (!flagcxDevNetFenceValid(fence))
    FLAGCX_DEVICE_TRAP();
  return flagcxDevNetFenceLevelMap[static_cast<uint32_t>(fence)];
}
#else
FLAGCX_DEVICE_INLINE_FUNC ncclGinFenceLevel
flagcxToNcclGinFenceLevel(flagcxDevNetFenceLevel fence) {
  if (fence != flagcxDevNetFenceLevel::Relaxed)
    FLAGCX_DEVICE_TRAP();
  return ncclGinFenceLevel::Relaxed;
}
#endif
#endif

// ============================================================
// Barrier specializations for NcclBackend
// ============================================================
#if FLAGCX_CHECK_DEVICE_CC

// ---- Barrier<NcclBackend, flagcxTeamTagIntra, Coop> ----
template <typename Coop>
struct Barrier<NcclBackend, flagcxTeamTagIntra, Coop> {
  using Traits = CommTraits<NcclBackend>;
  using NativeCoop = typename Traits::template NativeCoop<Coop>;
  using LsaSession = ncclLsaBarrierSession<NativeCoop>;
  static_assert(sizeof(LsaSession) ==
                        sizeof(ncclLsaBarrierSession<ncclCoopCta>) &&
                    alignof(LsaSession) ==
                        alignof(ncclLsaBarrierSession<ncclCoopCta>),
                "NCCL LsaSession exceeds the legacy barrier ABI");
  // Native sessions are non-copyable and may reference _coop.
  Barrier(const Barrier &) = delete;
  Barrier &operator=(const Barrier &) = delete;

  using Atomic = PlatformTraits<NvidiaPlatform>::Atomic;
  using Comm = CommTraits<NcclBackend>::Comm;
  using Team = CommTraits<NcclBackend>::Team;
  using Multimem = CommTraits<NcclBackend>::Multimem;

  Coop _coop;
  alignas(LsaSession) char _implStorage[sizeof(LsaSession)];
  bool _active;

  // Default ctor — inactive
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier() : _coop(), _active(false) {}

  // Active ctor
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, const Comm &dc, Team team, uint32_t index,
          bool multimem = false, const Multimem &mm = {})
      : _coop(coop), _active(true) {
    new (_implStorage)
        LsaSession(Traits::toNccl(_coop), dc, ncclTeamLsa(dc),
                   dc._impl.lsaBarrier, index, multimem, mm._impl);
  }

  FLAGCX_DEVICE_INLINE_FUNC
  ~Barrier() {
    if (_active)
      reinterpret_cast<LsaSession *>(_implStorage)->~LsaSession();
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  arrive(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    reinterpret_cast<LsaSession *>(_implStorage)
        ->arrive(Traits::toNccl(_coop), Atomic::toNativeOrder(order));
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  wait(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    reinterpret_cast<LsaSession *>(_implStorage)
        ->wait(Traits::toNccl(_coop), Atomic::toNativeOrder(order));
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    reinterpret_cast<LsaSession *>(_implStorage)
        ->sync(Traits::toNccl(_coop), Atomic::toNativeOrder(order));
  }
};

// ---- Barrier<NcclBackend, flagcxTeamTagInter, Coop> ----
template <typename Coop>
struct Barrier<NcclBackend, flagcxTeamTagInter, Coop> {
  using Traits = CommTraits<NcclBackend>;
  using NativeCoop = typename Traits::template NativeCoop<Coop>;
  using GinSession = ncclGinBarrierSession<NativeCoop>;
  static_assert(sizeof(GinSession) ==
                        sizeof(ncclGinBarrierSession<ncclCoopCta>) &&
                    alignof(GinSession) ==
                        alignof(ncclGinBarrierSession<ncclCoopCta>),
                "NCCL GinSession exceeds the legacy barrier ABI");
  // Native sessions are non-copyable and may reference _coop.
  Barrier(const Barrier &) = delete;
  Barrier &operator=(const Barrier &) = delete;

  using Atomic = PlatformTraits<NvidiaPlatform>::Atomic;
  using Comm = CommTraits<NcclBackend>::Comm;
  using Team = CommTraits<NcclBackend>::Team;
  using Net = CommTraits<NcclBackend>::Net;

  Coop _coop;
  alignas(GinSession) char _implStorage[sizeof(GinSession)];
  int _nInterPeers;

  FLAGCX_DEVICE_INLINE_FUNC
  Barrier() : _coop(), _nInterPeers(0) {}

  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, const Net &net, const Comm &dc, Team team, uint32_t index,
          int nInterPeers)
      : _coop(coop), _nInterPeers(nInterPeers) {
    if (_nInterPeers > 0)
      new (_implStorage) GinSession(Traits::toNccl(_coop), net._gin, team,
                                    net._gin.comm.railGinBarrier, index);
  }

  FLAGCX_DEVICE_INLINE_FUNC
  ~Barrier() {
    if (_nInterPeers > 0)
      reinterpret_cast<GinSession *>(_implStorage)->~GinSession();
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    if (_nInterPeers > 0) {
      reinterpret_cast<GinSession *>(_implStorage)
          ->sync(Traits::toNccl(_coop), Atomic::toNativeOrder(order),
                 flagcxToNcclGinFenceLevel(fence));
    } else if (fence != flagcxDevNetFenceLevel::Relaxed)
      FLAGCX_DEVICE_TRAP();
  }
};

// ---- Barrier<NcclBackend, flagcxTeamTagWorld, Coop> ----
// World: wraps ncclBarrierSession. Intra: wraps ncclLsaBarrierSession.
// Uses placement new for the union of both types.
template <typename Coop>
struct Barrier<NcclBackend, flagcxTeamTagWorld, Coop> {
  using Traits = CommTraits<NcclBackend>;
  using NativeCoop = typename Traits::template NativeCoop<Coop>;
  using WorldSession = ncclBarrierSession<NativeCoop>;
  static_assert(sizeof(WorldSession) ==
                        sizeof(ncclBarrierSession<ncclCoopCta>) &&
                    alignof(WorldSession) ==
                        alignof(ncclBarrierSession<ncclCoopCta>),
                "NCCL WorldSession exceeds the legacy barrier ABI");
  using LsaSession = ncclLsaBarrierSession<NativeCoop>;
  static_assert(sizeof(LsaSession) ==
                        sizeof(ncclLsaBarrierSession<ncclCoopCta>) &&
                    alignof(LsaSession) ==
                        alignof(ncclLsaBarrierSession<ncclCoopCta>),
                "NCCL LsaSession exceeds the legacy barrier ABI");
  // Native sessions are non-copyable and may reference _coop.
  Barrier(const Barrier &) = delete;
  Barrier &operator=(const Barrier &) = delete;

  using Atomic = PlatformTraits<NvidiaPlatform>::Atomic;
  using Comm = CommTraits<NcclBackend>::Comm;
  using Net = CommTraits<NcclBackend>::Net;

  // Storage large enough for the larger of the two session types
  static constexpr size_t kWorldSize = sizeof(WorldSession);
  static constexpr size_t kIntraSize = sizeof(LsaSession);
  static constexpr size_t kMaxSize =
      (kWorldSize > kIntraSize) ? kWorldSize : kIntraSize;
  static constexpr size_t kWorldAlign = alignof(WorldSession);
  static constexpr size_t kIntraAlign = alignof(LsaSession);
  static constexpr size_t kMaxAlign =
      (kWorldAlign > kIntraAlign) ? kWorldAlign : kIntraAlign;

  Coop _coop;
  alignas(kMaxAlign) char _implStorage[kMaxSize];
  bool _intraOnly;

  // World barrier (intra + inter)
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, flagcxTeamTagWorld, const Net &net, const Comm &dc,
          uint32_t index, bool multimem, int)
      : _coop(coop), _intraOnly(false) {
    new (_implStorage) WorldSession(Traits::toNccl(_coop), ncclTeamTagWorld(),
                                    net._gin, index, multimem);
  }

  // Intra-only barrier
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, flagcxTeamTagIntra, const Net &, const Comm &dc,
          uint32_t index, bool multimem, int)
      : _coop(coop), _intraOnly(true) {
    new (_implStorage) LsaSession(Traits::toNccl(_coop), dc, ncclTeamLsa(dc),
                                  dc._impl.lsaBarrier, index, multimem);
  }

  // Inter-only barrier (ncclTeamTagRail)
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, flagcxTeamTagInter, const Net &net, const Comm &,
          uint32_t index, bool, int)
      : _coop(coop), _intraOnly(false) {
    new (_implStorage)
        WorldSession(Traits::toNccl(_coop), ncclTeamTagRail(), net._gin, index);
  }

  FLAGCX_DEVICE_INLINE_FUNC
  ~Barrier() {
    if (_intraOnly)
      reinterpret_cast<LsaSession *>(_implStorage)->~LsaSession();
    else
      reinterpret_cast<WorldSession *>(_implStorage)->~WorldSession();
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    if (_intraOnly) {
      if (fence != flagcxDevNetFenceLevel::Relaxed)
        FLAGCX_DEVICE_TRAP();
      reinterpret_cast<LsaSession *>(_implStorage)
          ->sync(Traits::toNccl(_coop), Atomic::toNativeOrder(order));
    } else {
      reinterpret_cast<WorldSession *>(_implStorage)
          ->sync(Traits::toNccl(_coop), Atomic::toNativeOrder(order),
                 flagcxToNcclGinFenceLevel(fence));
    }
  }
};
#endif // FLAGCX_CHECK_DEVICE_CC

#define FLAGCX_DEVICE_API_VENDOR 1
using DeviceAPI = CommTraits<NcclBackend>;

#else
#error "DEVICE_API_BACKEND=ccl requires NCCL >= 2.29"
#endif // NCCL version check

#endif // FLAGCX_NCCL_COMM_TRAITS_H_
