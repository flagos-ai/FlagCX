/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 * Copyright (c) 2015-2025, NVIDIA CORPORATION. All rights reserved.
 *
 * PCCL Device Traits — adapts the PPU native device API.
 * Derived from the original vendor traits, preserving the common contract
 * of the unified IR:
 *   Team   -> pcclTeam_t
 *   Window -> pcclWindow_t
 *   Comm   -> pcclDevComm
 *   Net    -> pcclGin (one-sided GIN transport)
 *   Coop*  -> pcclCoop*
 *   Barrier-> pcclLsaBarrierSession / pcclGinBarrierSession /
 *             pcclBarrierSession
 *
 * Included when FLAGCX_COMM_TRAITS_CCL is defined.
 ************************************************************************/

#ifndef FLAGCX_PPU_PCCL_COMM_TRAITS_H_
#define FLAGCX_PPU_PCCL_COMM_TRAITS_H_

#include <stdio.h>
#include <utility>

#include "device_utils.h"

// ============================================================
// PPU Vendor Backend (pccl device API)
// ============================================================
#if !defined(FLAGCX_FORCE_DEFAULT_PATH)

#include "pccl_device.h"

#ifndef __HGGCCC__
#include "flagcx.h"
#include "ppu_adaptor.h"
#include "sym_heap.h"
#endif

struct PpuPcclBackend {};

template <>
struct CommTraits<PpuPcclBackend> {
  // Platform capabilities (via using, not inheritance)
  using Intrin = PlatformTraits<PpuPlatform>::Intrin;
  using Atomic = PlatformTraits<PpuPlatform>::Atomic;
  using CoopOps = PlatformTraits<PpuPlatform>::CoopOps;
  using Clock = PlatformTraits<PpuPlatform>::Clock;

  // ---- Team: wraps pcclTeam_t ----
  // Exposes nRanks/rank/stride for direct field access (used by flagcxTeam)
  struct Team {
    int nRanks, rank, stride;

    FLAGCX_HOST_DEVICE_INLINE Team() : nRanks(0), rank(0), stride(0) {}
    FLAGCX_HOST_DEVICE_INLINE Team(int nr, int r, int s)
        : nRanks(nr), rank(r), stride(s) {}

    // Implicit conversion to pcclTeam_t for pccl API calls
    FLAGCX_HOST_DEVICE_INLINE operator pcclTeam_t() const {
      pcclTeam_t t;
      t.nRanks = nRanks;
      t.rank = rank;
      t.stride = stride;
      return t;
    }
  };

  // ---- Multimem: placeholder ----
  struct Multimem {};

  // ---- Window: wraps pcclWindow_t ----
  struct Window {
    pcclWindow_t _impl;
    size_t _viewOffset;
    void *_rawPtr;

    FLAGCX_HOST_DEVICE_INLINE Window()
        : _impl(nullptr), _viewOffset(0), _rawPtr(nullptr) {}

#if FLAGCX_CHECK_DEVICE_CC
    FLAGCX_DEVICE_INLINE_DECORATOR void *
    getPeerPointer(size_t offset, const Team &team, int peer) const {
      return pcclGetPeerPointer(_impl, _viewOffset + offset, (pcclTeam_t)team, peer);
    }

    // pccl windows support all declared access contracts.
    FLAGCX_DEVICE_INLINE_DECORATOR void *
    getPeerPointer(size_t offset, const Team &team, int peer,
                   flagcxDevPeerAccess_t access) const {
      switch (access) {
        case flagcxDevPeerAccessReadWrite:
        case flagcxDevPeerAccessWriteOnly:
        case flagcxDevPeerAccessReadOnly:
          return getPeerPointer(offset, team, peer);
        default:
          return nullptr;
      }
    }

    FLAGCX_DEVICE_INLINE_DECORATOR void *getLocalPointer(size_t offset) const {
      return pcclGetLocalPointer(_impl, _viewOffset + offset);
    }

    FLAGCX_DEVICE_INLINE_DECORATOR void *getIntraPointer(size_t offset,
                                                         int peer) const {
      return pcclGetLsaPointer(_impl, _viewOffset + offset, peer);
    }

    FLAGCX_DEVICE_INLINE_DECORATOR void *
    getIntraPointer(size_t offset, int peer,
                    flagcxDevPeerAccess_t access) const {
      switch (access) {
        case flagcxDevPeerAccessReadWrite:
        case flagcxDevPeerAccessWriteOnly:
        case flagcxDevPeerAccessReadOnly:
          return getIntraPointer(offset, peer);
        default:
          return nullptr;
      }
    }

    FLAGCX_DEVICE_INLINE_DECORATOR void *
    getMulticastPointer(size_t /*offset*/, const Multimem &) const {
      return nullptr;
    }
#endif // FLAGCX_CHECK_DEVICE_CC

    FLAGCX_HOST_DEVICE_INLINE bool hasAccess() const {
      return _impl != nullptr;
    }
    FLAGCX_HOST_DEVICE_INLINE void *getRawPtr() const {
      return _rawPtr;
    }
    FLAGCX_HOST_DEVICE_INLINE void **getDevPeerPtrs() const { return nullptr; }
    FLAGCX_HOST_DEVICE_INLINE int getMrIndex() const { return -1; }

    FLAGCX_HOST_DEVICE_INLINE bool operator==(const Window &o) const {
      return _impl == o._impl && _viewOffset == o._viewOffset;
    }
    FLAGCX_HOST_DEVICE_INLINE bool operator!=(const Window &o) const {
      return !(*this == o);
    }

#ifndef __HGGCCC__
    // Host-side population from flagcxWindow_t (vendor path).
    void populateFromHost(flagcxWindow_t win, void *rawPtr,
                          int /*intraRank*/, int /*mrIndex*/,
                          uintptr_t /*mrBase*/, int /*ipcIndex*/,
                          void ** /*ipcDevPeerPtrs*/) {
      _impl = nullptr;
      _viewOffset = 0;
      _rawPtr = nullptr;
      // The backend checks the complete view range before publishing it.
      if (win && !win->isSymmetricDefault && win->vendorBase &&
          win->vendorBase->base &&
          win->userBase && rawPtr &&
          reinterpret_cast<uintptr_t>(rawPtr) >=
              reinterpret_cast<uintptr_t>(win->userBase) &&
          reinterpret_cast<uintptr_t>(rawPtr) -
                  reinterpret_cast<uintptr_t>(win->userBase) < win->userSize) {
        _impl = (pcclWindow_t)win->vendorBase->base;
        _viewOffset = reinterpret_cast<uintptr_t>(rawPtr) -
                      reinterpret_cast<uintptr_t>(win->userBase);
        // Native winHost is SDK metadata, not the user buffer address.
        _rawPtr = rawPtr;
      }
    }
#endif // __HGGCCC__
  };

  // ---- Comm: wraps pcclDevComm ----
  struct Comm {
    pcclDevComm _impl;

    FLAGCX_HOST_DEVICE_INLINE Comm() : _impl() {}

    // Implicit conversion to pcclDevComm for pccl API calls
    FLAGCX_HOST_DEVICE_INLINE operator const pcclDevComm &() const {
      return _impl;
    }

    FLAGCX_DEVICE_INLINE_DECORATOR int getIntraRank() const {
      return _impl.lsaRank;
    }
    FLAGCX_DEVICE_INLINE_DECORATOR int getIntraSize() const {
      return _impl.lsaSize;
    }
    FLAGCX_DEVICE_INLINE_DECORATOR int getRank() const { return _impl.rank; }
    FLAGCX_DEVICE_INLINE_DECORATOR int getSize() const { return _impl.nRanks; }
    // pccl GIN has no FIFO: the transport is the device API itself.
    FLAGCX_DEVICE_INLINE_DECORATOR void *
    getFifoBuffer(int /*contextId*/) const {
      return nullptr;
    }
    FLAGCX_DEVICE_INLINE_DECORATOR Multimem getMulticastHandle() const {
      return Multimem{};
    }

    // P2P signal support — pccl GIN keeps completion inside the device API,
    // so the direct-signal plane is not exposed.
    FLAGCX_DEVICE_INLINE_DECORATOR bool p2pSignalSupport(int /*peer*/) const {
      return false;
    }

    FLAGCX_DEVICE_INLINE_DECORATOR uint64_t *
    getSignalPeerPtr(int /*peer*/) const {
      return nullptr;
    }

    FLAGCX_DEVICE_INLINE_DECORATOR bool usesDirectP2pSignals() const {
      return false;
    }

    // One-sided transport exists only when the devComm carries GIN
    // connections; otherwise the IR must stay on the peer-pointer path.
    FLAGCX_DEVICE_INLINE_DECORATOR bool isOneSidedTransportReady() const {
      return _impl.ginConnectionCount > 0;
    }

    FLAGCX_DEVICE_INLINE_DECORATOR bool supportsDirectCounterAccess() const {
      return false;
    }

    // No-op: vendor Comm is populated via devComm pointer cast
    template <typename DI>
    static FLAGCX_HOST_DEVICE_INLINE void populateFromInternal(Comm &,
                                                               const DI &) {}
  };

#if FLAGCX_CHECK_DEVICE_CC
  // ---- CoopBlock: wraps pcclCoopCta ----
  struct CoopBlock {
    pcclCoopCta _impl;

    FLAGCX_HOST_DEVICE_INLINE CoopBlock() : _impl() {}

    FLAGCX_DEVICE_INLINE_DECORATOR int threadRank() const {
      return _impl.thread_rank();
    }
    FLAGCX_DEVICE_INLINE_DECORATOR int size() const { return _impl.size(); }
    FLAGCX_DEVICE_INLINE_DECORATOR void sync() { _impl.sync(); }
  };

  // ---- CoopTile<N>: wraps pcclCoopTile<N> ----
  template <int N>
  struct CoopTile {
    pcclCoopTile<N> _impl;

    FLAGCX_DEVICE_INLINE_DECORATOR int threadRank() const {
      return _impl.thread_rank();
    }
    FLAGCX_DEVICE_INLINE_DECORATOR int size() const { return N; }
    FLAGCX_DEVICE_INLINE_DECORATOR flagcxLaneMask_t laneMask() const {
      return static_cast<flagcxLaneMask_t>(_impl.laneMask());
    }
    FLAGCX_DEVICE_INLINE_DECORATOR void sync() { _impl.sync(); }
  };

  using CoopThread = CoopTile<1>;
  using CoopWarp = CoopTile<Intrin::simtWidth>;

  // ---- CoopTileSpan: wraps pcclCoopWarpSpan ----
  struct CoopTileSpan {
    pcclCoopWarpSpan _impl;

    FLAGCX_DEVICE_INLINE_DECORATOR CoopTileSpan(int t0, int nTiles, int id)
        : _impl(t0, nTiles, id) {}

    FLAGCX_DEVICE_INLINE_DECORATOR int threadRank() const {
      return _impl.thread_rank();
    }
    FLAGCX_DEVICE_INLINE_DECORATOR int size() const { return _impl.size(); }
    FLAGCX_DEVICE_INLINE_DECORATOR void sync() { _impl.sync(); }
  };

  // ---- CoopLanes: wraps pcclCoopLanes ----
  struct CoopLanes {
    pcclCoopLanes _impl;

    FLAGCX_DEVICE_INLINE_DECORATOR static uint32_t
    nativeMask(flagcxLaneMask_t lmask) {
      Intrin::validateMask(lmask);
      return static_cast<uint32_t>(lmask);
    }

    FLAGCX_DEVICE_INLINE_DECORATOR
    CoopLanes(flagcxLaneMask_t lmask = Intrin::fullMask())
        : _impl{nativeMask(lmask)} {}

    FLAGCX_DEVICE_INLINE_DECORATOR int threadRank() const {
      return _impl.thread_rank();
    }
    FLAGCX_DEVICE_INLINE_DECORATOR int size() const { return _impl.size(); }
    FLAGCX_DEVICE_INLINE_DECORATOR void sync() { _impl.sync(); }
    FLAGCX_DEVICE_INLINE_DECORATOR flagcxLaneMask_t getLmask() const {
      return static_cast<flagcxLaneMask_t>(_impl.lmask);
    }
  };

  // ---- CoopAny: wraps pcclCoopAny ----
  struct CoopAny {
    pcclCoopAny _impl;

    CoopAny() = default;
    CoopAny(CoopAny const &) = default;

    FLAGCX_DEVICE_INLINE_DECORATOR CoopAny(CoopBlock b) : _impl(b._impl) {}
    template <int N>
    FLAGCX_DEVICE_INLINE_DECORATOR CoopAny(CoopTile<N> t) : _impl(t._impl) {}
    FLAGCX_DEVICE_INLINE_DECORATOR CoopAny(CoopTileSpan s) : _impl(s._impl) {}
    FLAGCX_DEVICE_INLINE_DECORATOR CoopAny(CoopLanes l) : _impl(l._impl) {}

    FLAGCX_DEVICE_INLINE_DECORATOR int threadRank() const {
      return _impl.thread_rank();
    }
    FLAGCX_DEVICE_INLINE_DECORATOR int size() const { return _impl.size(); }
    FLAGCX_DEVICE_INLINE_DECORATOR void sync() { _impl.sync(); }
  };
#endif // FLAGCX_CHECK_DEVICE_CC

  // ---- Barrier handles ----
  struct IntraBarrierHandle {
    pcclLsaBarrierHandle_t _impl;
  };
  struct InterBarrierHandle {
    pcclGinBarrierHandle_t _impl;
  };

#if FLAGCX_CHECK_DEVICE_CC
  // ---- Barrier alias: delegates to standalone Barrier<Backend, Tag> ----
  template <typename Tag, typename Coop>
  using Barrier = ::Barrier<PpuPcclBackend, Tag, Coop>;

  // ---- Action type conversion helpers (flagcx -> pccl) ----
  FLAGCX_DEVICE_INLINE_DECORATOR static pcclGin_None toPccl(flagcxDevNet_None) {
    return {};
  }
  FLAGCX_DEVICE_INLINE_DECORATOR static pcclGin_SignalInc
  toPccl(flagcxDevNet_SignalInc a) {
    return {a.signal};
  }
  FLAGCX_DEVICE_INLINE_DECORATOR static pcclGin_SignalAdd
  toPccl(flagcxDevNet_SignalAdd a) {
    return {a.signal, a.value};
  }
  FLAGCX_DEVICE_INLINE_DECORATOR static pcclGin_CounterInc
  toPccl(flagcxDevNet_CounterInc a) {
    return {a.counter};
  }
  FLAGCX_DEVICE_INLINE_DECORATOR static pcclGin_DescriptorSmem
  toPccl(flagcxDevNet_DescriptorSmem a) {
    return {(pcclGinDescriptorSmem *)a.smem._impl};
  }

  // ---- Net: wraps pcclGin for one-sided operations ----
  struct Net {
    Comm _dc;
    pcclGin _gin;
    int _contextId;
    flagcxDevNetResourceSharingMode_t _sharingMode;

    FLAGCX_DEVICE_INLINE_DECORATOR
    Net(const Comm &dc, int contextIndex,
        flagcxDevNetResourceSharingMode_t sharingMode =
            flagcxDevNetResourceSharingDevice)
        : _dc(dc), _gin(dc._impl, contextIndex), _contextId(contextIndex),
          _sharingMode(sharingMode) {
      if (!flagcxDevNetResourceSharingModeValid(sharingMode))
        FLAGCX_DEVICE_TRAP();
      // Keep the native default protection, which also safely covers the
      // narrower Block/Thread promises on SDKs without sharing controls.
    }

    FLAGCX_DEVICE_INLINE_DECORATOR bool isIntraPeer(int peer) const {
      int intraBase = _dc.getRank() - _dc.getIntraRank();
      return peer >= intraBase && peer < intraBase + _dc.getIntraSize();
    }

    FLAGCX_DEVICE_INLINE_DECORATOR flagcxDevNetResourceSharingMode_t
    getResourceSharingMode() const {
      return _sharingMode;
    }

    FLAGCX_DEVICE_INLINE_DECORATOR bool isValid() const { return true; }

    FLAGCX_DEVICE_INLINE_DECORATOR int getContextId() const {
      return _contextId;
    }

    FLAGCX_DEVICE_INLINE_DECORATOR uint64_t *
    getSignalPtr(flagcxDevSignal_t /*signal*/) const {
      return nullptr;
    }

    FLAGCX_DEVICE_INLINE_DECORATOR uint64_t *
    getPeerSignalPtr(int /*localPeer*/, flagcxDevSignal_t /*signal*/) const {
      return nullptr;
    }

    FLAGCX_DEVICE_INLINE_DECORATOR uint64_t *
    getCounterPtr(flagcxDevCounter_t /*counter*/) const {
      return nullptr;
    }

    // --- One-sided: put (raw Window) ---
    template <typename RA, typename LA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_DECORATOR void
    put(Team team, int peer, Window dst, size_t dstOff, Window src,
        size_t srcOff, size_t bytes, RA ra, LA la, Coop coop, Desc desc,
        flagcxDeviceScope_t ar, flagcxDeviceScope_t es) const {
      _gin.put((pcclTeam_t)team, peer, dst._impl, dst._viewOffset + dstOff,
               src._impl, src._viewOffset + srcOff,
               bytes, toPccl(ra), toPccl(la), coop._impl, toPccl(desc),
               Atomic::toNativeScope(ar), Atomic::toNativeScope(es));
    }

    // --- One-sided: putValue ---
    template <typename T, typename RA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_DECORATOR void
    putValue(Team team, int peer, Window dst, size_t dstOff, T value, RA ra,
             Coop coop, Desc desc, flagcxDeviceScope_t ar,
             flagcxDeviceScope_t es) const {
      _gin.putValue((pcclTeam_t)team, peer, dst._impl,
                    dst._viewOffset + dstOff, value,
                    toPccl(ra), coop._impl, toPccl(desc),
                    Atomic::toNativeScope(ar), Atomic::toNativeScope(es));
    }

    // --- One-sided: signal ---
    template <typename RA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_DECORATOR void
    signal(Team team, int peer, RA ra, Coop coop, Desc desc,
           flagcxDeviceScope_t ar, flagcxDeviceScope_t es) const {
      _gin.signal((pcclTeam_t)team, peer, toPccl(ra), coop._impl, toPccl(desc),
                  Atomic::toNativeScope(ar), Atomic::toNativeScope(es));
    }

    // --- One-sided: flush ---
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_DECORATOR void
    flush(Coop coop, flagcxDeviceMemoryOrder_t order) const {
      _gin.flush(coop._impl, Atomic::toNativeOrder(order));
    }

    // --- One-sided: waitSignal ---
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_DECORATOR void
    waitSignal(Coop coop, flagcxDevSignal_t signal, uint64_t least, int bits,
               flagcxDeviceMemoryOrder_t order) const {
      _gin.waitSignal(coop._impl, signal, least, bits,
                      Atomic::toNativeOrder(order));
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_DECORATOR void
    waitSignalMeetShadow(Coop coop, flagcxDevSignal_t signal, int bits,
                         flagcxDeviceMemoryOrder_t order) const {
      _gin.waitSignalMeetShadow(coop._impl, signal, bits,
                                Atomic::toNativeOrder(order));
    }

    template <typename Coop, typename Uint>
    FLAGCX_DEVICE_INLINE_DECORATOR void
    waitSignalFollowShadow(Coop coop, flagcxDevSignal_t signal, Uint leastDelta,
                           Uint *before, Uint *delta, int bits,
                           flagcxDeviceMemoryOrder_t order) const {
      _gin.waitSignalFollowShadow(coop._impl, signal, leastDelta, before, delta,
                                  bits, Atomic::toNativeOrder(order));
    }

    // --- Shadow manipulation ---
    FLAGCX_DEVICE_INLINE_DECORATOR uint64_t *
    getSignalShadowPtr(flagcxDevSignal_t signal) const {
      return _gin.getSignalShadowPtr(signal);
    }

    FLAGCX_DEVICE_INLINE_DECORATOR void
    increaseSignalShadow(flagcxDevSignal_t signal, uint64_t delta) const {
      _gin.increaseSignalShadow(signal, delta);
    }

    FLAGCX_DEVICE_INLINE_DECORATOR uint64_t
    readSignal(flagcxDevSignal_t signal, int bits,
               flagcxDeviceMemoryOrder_t order) const {
      return _gin.readSignal(signal, bits, Atomic::toNativeOrder(order));
    }

    FLAGCX_DEVICE_INLINE_DECORATOR void
    resetSignal(flagcxDevSignal_t signal) const {
      _gin.resetSignal(signal);
    }

    // --- Counter ---
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_DECORATOR void
    waitCounter(Coop coop, flagcxDevCounter_t counter, uint64_t least, int bits,
                flagcxDeviceMemoryOrder_t order) const {
      _gin.waitCounter(coop._impl, counter, least, bits,
                       Atomic::toNativeOrder(order));
    }

    FLAGCX_DEVICE_INLINE_DECORATOR uint64_t
    readCounter(flagcxDevCounter_t counter, int bits,
                flagcxDeviceMemoryOrder_t order) const {
      return _gin.readCounter(counter, bits, Atomic::toNativeOrder(order));
    }

    FLAGCX_DEVICE_INLINE_DECORATOR void
    resetCounter(flagcxDevCounter_t counter) const {
      _gin.resetCounter(counter);
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_DECORATOR flagcxResult_t send(Coop, Window, size_t,
                                                       size_t, flagcxDataType_t,
                                                       int) const {
      return flagcxInternalError;
    }
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_DECORATOR flagcxResult_t recv(Coop, Window, size_t,
                                                       size_t, flagcxDataType_t,
                                                       int) const {
      return flagcxInternalError;
    }
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_DECORATOR flagcxResult_t term(Coop) const {
      return flagcxInternalError;
    }
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_DECORATOR flagcxResult_t wait(Coop) const {
      return flagcxInternalError;
    }

    // --- One-sided: get (pccl GIN implements it for real) ---
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_DECORATOR void
    get(Team team, int peer, Window src, size_t srcOff, Window dst,
        size_t dstOff, size_t bytes, Coop coop) const {
      _gin.get((pcclTeam_t)team, peer, src._impl, src._viewOffset + srcOff,
               dst._impl, dst._viewOffset + dstOff,
               bytes, coop._impl);
    }
  };
#endif // FLAGCX_CHECK_DEVICE_CC
};

// PCCL 2.2.0 only supports Relaxed fences; reject stronger fences rather than
// silently weakening their semantics.
#if FLAGCX_CHECK_DEVICE_CC
FLAGCX_MAYBE_UNUSED static FLAGCX_DEVICE_INLINE_DECORATOR pcclGinFenceLevel
flagcxPcclDevNetFenceLevel(flagcxDevNetFenceLevel fence) {
  if (fence != flagcxDevNetFenceLevel::Relaxed)
    FLAGCX_DEVICE_TRAP();
  return pcclGinFenceLevel::Relaxed;
}
#endif // FLAGCX_CHECK_DEVICE_CC

// ============================================================
// Barrier specializations for PpuPcclBackend
// ============================================================
#if FLAGCX_CHECK_DEVICE_CC

// ---- Barrier<PpuPcclBackend, flagcxTeamTagIntra, Coop> ----
// Wraps pcclLsaBarrierSession<NativeCoop> via placement new.
template <typename Coop>
struct Barrier<PpuPcclBackend, flagcxTeamTagIntra, Coop> {
  using Atomic = PlatformTraits<PpuPlatform>::Atomic;
  using Comm = CommTraits<PpuPcclBackend>::Comm;
  using Team = CommTraits<PpuPcclBackend>::Team;
  using Multimem = CommTraits<PpuPcclBackend>::Multimem;
  using NativeCoop = decltype(std::declval<Coop>()._base._impl);

  Coop _coop;
  alignas(pcclLsaBarrierSession<NativeCoop>) char _implStorage[sizeof(
      pcclLsaBarrierSession<NativeCoop>)];
  bool _active;

  // Default ctor — inactive
  FLAGCX_DEVICE_INLINE_DECORATOR
  Barrier() : _coop(), _active(false) {}

  // Active ctor
  FLAGCX_DEVICE_INLINE_DECORATOR
  Barrier(Coop coop, const Comm &dc, Team team, uint32_t index,
          bool /*multimem*/ = false, const Multimem & = {})
      : _coop(coop), _active(true) {
    new (_implStorage) pcclLsaBarrierSession<NativeCoop>(
        _coop._base._impl, dc._impl, (pcclTeam_t)team, dc._impl.lsaBarrier,
        index, false, pcclMultimemHandle_t{});
  }

  FLAGCX_DEVICE_INLINE_DECORATOR
  ~Barrier() {
    if (_active)
      reinterpret_cast<pcclLsaBarrierSession<NativeCoop> *>(_implStorage)
          ->~pcclLsaBarrierSession();
  }

  FLAGCX_DEVICE_INLINE_DECORATOR void
  arrive(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    reinterpret_cast<pcclLsaBarrierSession<NativeCoop> *>(_implStorage)
        ->arrive(_coop._base._impl, Atomic::toNativeOrder(order));
  }

  FLAGCX_DEVICE_INLINE_DECORATOR void
  wait(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    reinterpret_cast<pcclLsaBarrierSession<NativeCoop> *>(_implStorage)
        ->wait(_coop._base._impl, Atomic::toNativeOrder(order));
  }

  FLAGCX_DEVICE_INLINE_DECORATOR void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    reinterpret_cast<pcclLsaBarrierSession<NativeCoop> *>(_implStorage)
        ->sync(_coop._base._impl, Atomic::toNativeOrder(order));
  }
};

// ---- Barrier<PpuPcclBackend, flagcxTeamTagInter, Coop> ----
// Wraps pcclGinBarrierSession<NativeCoop> via placement new.
template <typename Coop>
struct Barrier<PpuPcclBackend, flagcxTeamTagInter, Coop> {
  using Atomic = PlatformTraits<PpuPlatform>::Atomic;
  using Comm = CommTraits<PpuPcclBackend>::Comm;
  using Team = CommTraits<PpuPcclBackend>::Team;
  using Net = CommTraits<PpuPcclBackend>::Net;
  using NativeCoop = decltype(std::declval<Coop>()._base._impl);

  Coop _coop;
  alignas(pcclGinBarrierSession<NativeCoop>) char _implStorage[sizeof(
      pcclGinBarrierSession<NativeCoop>)];
  int _nInterPeers;

  FLAGCX_DEVICE_INLINE_DECORATOR
  Barrier() : _coop(), _nInterPeers(0) {}

  FLAGCX_DEVICE_INLINE_DECORATOR
  Barrier(Coop coop, const Net &net, const Comm &dc, Team team, uint32_t index,
          int nInterPeers)
      : _coop(coop), _nInterPeers(nInterPeers) {
    new (_implStorage) pcclGinBarrierSession<NativeCoop>(
        _coop._base._impl, net._gin, (pcclTeam_t)team,
        net._gin.comm.railGinBarrier, index);
  }

  FLAGCX_DEVICE_INLINE_DECORATOR
  ~Barrier() {
    if (_nInterPeers > 0)
      reinterpret_cast<pcclGinBarrierSession<NativeCoop> *>(_implStorage)
          ->~pcclGinBarrierSession();
  }

  FLAGCX_DEVICE_INLINE_DECORATOR void
  arrive(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
         flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    // PCCL has no split GIN barrier. Reject rather than omit rendezvous.
    (void)order;
    if (_nInterPeers == 0 && fence == flagcxDevNetFenceLevel::Relaxed)
      return;
    FLAGCX_DEVICE_TRAP();
  }

  FLAGCX_DEVICE_INLINE_DECORATOR void
  wait(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    // Use sync() for inter-node barriers on this backend.
    (void)order;
    if (_nInterPeers == 0 && fence == flagcxDevNetFenceLevel::Relaxed)
      return;
    FLAGCX_DEVICE_TRAP();
  }

  FLAGCX_DEVICE_INLINE_DECORATOR void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    if (_nInterPeers > 0) {
      reinterpret_cast<pcclGinBarrierSession<NativeCoop> *>(_implStorage)
          ->sync(_coop._base._impl, Atomic::toNativeOrder(order),
                 flagcxPcclDevNetFenceLevel(fence));
    } else if (fence != flagcxDevNetFenceLevel::Relaxed)
      FLAGCX_DEVICE_TRAP();
  }
};

// ---- Barrier<PpuPcclBackend, flagcxTeamTagWorld, Coop> ----
// World: wraps pcclBarrierSession. Intra: wraps pcclLsaBarrierSession.
// Uses placement new for the union of both types.
template <typename Coop>
struct Barrier<PpuPcclBackend, flagcxTeamTagWorld, Coop> {
  using Atomic = PlatformTraits<PpuPlatform>::Atomic;
  using Comm = CommTraits<PpuPcclBackend>::Comm;
  using Net = CommTraits<PpuPcclBackend>::Net;
  using NativeCoop = decltype(std::declval<Coop>()._base._impl);

  // Storage large enough for the larger of the two session types
  static constexpr size_t kWorldSize = sizeof(pcclBarrierSession<NativeCoop>);
  static constexpr size_t kIntraSize =
      sizeof(pcclLsaBarrierSession<NativeCoop>);
  static constexpr size_t kMaxSize =
      (kWorldSize > kIntraSize) ? kWorldSize : kIntraSize;
  static constexpr size_t kWorldAlign = alignof(pcclBarrierSession<NativeCoop>);
  static constexpr size_t kIntraAlign =
      alignof(pcclLsaBarrierSession<NativeCoop>);
  static constexpr size_t kMaxAlign =
      (kWorldAlign > kIntraAlign) ? kWorldAlign : kIntraAlign;

  Coop _coop;
  alignas(kMaxAlign) char _implStorage[kMaxSize];
  bool _intraOnly;

  // World barrier (intra + inter)
  FLAGCX_DEVICE_INLINE_DECORATOR
  Barrier(Coop coop, flagcxTeamTagWorld, const Net &net, const Comm &dc,
          uint32_t index, bool /*multimem*/, int)
      : _coop(coop), _intraOnly(false) {
    (void)dc;
    new (_implStorage) pcclBarrierSession<NativeCoop>(
        _coop._base._impl, pcclTeamTagWorld(), net._gin, index, false);
  }

  // Intra-only barrier
  FLAGCX_DEVICE_INLINE_DECORATOR
  Barrier(Coop coop, flagcxTeamTagIntra, const Net &, const Comm &dc,
          uint32_t index, bool /*multimem*/, int)
      : _coop(coop), _intraOnly(true) {
    new (_implStorage) pcclLsaBarrierSession<NativeCoop>(
        _coop._base._impl, dc._impl, pcclTeamLsa(dc._impl), dc._impl.lsaBarrier,
        index, false);
  }

  // Inter-only barrier (pcclTeamTagRail)
  FLAGCX_DEVICE_INLINE_DECORATOR
  Barrier(Coop coop, flagcxTeamTagInter, const Net &net, const Comm &,
          uint32_t index, bool, int)
      : _coop(coop), _intraOnly(false) {
    new (_implStorage) pcclBarrierSession<NativeCoop>(
        _coop._base._impl, pcclTeamTagRail(), net._gin, index);
  }

  FLAGCX_DEVICE_INLINE_DECORATOR
  ~Barrier() {
    if (_intraOnly)
      reinterpret_cast<pcclLsaBarrierSession<NativeCoop> *>(_implStorage)
          ->~pcclLsaBarrierSession();
    else
      reinterpret_cast<pcclBarrierSession<NativeCoop> *>(_implStorage)
          ->~pcclBarrierSession();
  }

  FLAGCX_DEVICE_INLINE_DECORATOR void
  arrive(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
         flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    if (fence != flagcxDevNetFenceLevel::Relaxed)
      FLAGCX_DEVICE_TRAP();
    if (_intraOnly) {
      reinterpret_cast<pcclLsaBarrierSession<NativeCoop> *>(_implStorage)
          ->arrive(_coop._base._impl, Atomic::toNativeOrder(order));
    } else {
      // PCCL world/inter sessions expose sync() only.
      FLAGCX_DEVICE_TRAP();
    }
  }

  FLAGCX_DEVICE_INLINE_DECORATOR void
  wait(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    if (fence != flagcxDevNetFenceLevel::Relaxed)
      FLAGCX_DEVICE_TRAP();
    if (_intraOnly) {
      reinterpret_cast<pcclLsaBarrierSession<NativeCoop> *>(_implStorage)
          ->wait(_coop._base._impl, Atomic::toNativeOrder(order));
    } else {
      FLAGCX_DEVICE_TRAP();
    }
  }

  FLAGCX_DEVICE_INLINE_DECORATOR void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    if (_intraOnly) {
      if (fence != flagcxDevNetFenceLevel::Relaxed)
        FLAGCX_DEVICE_TRAP();
      reinterpret_cast<pcclLsaBarrierSession<NativeCoop> *>(_implStorage)
          ->sync(_coop._base._impl, Atomic::toNativeOrder(order));
    } else {
      reinterpret_cast<pcclBarrierSession<NativeCoop> *>(_implStorage)
          ->sync(_coop._base._impl, Atomic::toNativeOrder(order),
                 flagcxPcclDevNetFenceLevel(fence));
    }
  }
};
#endif // FLAGCX_CHECK_DEVICE_CC

#define FLAGCX_DEVICE_API_VENDOR 1
using DeviceAPI = CommTraits<PpuPcclBackend>;

#else
// Vendor path forced off — fall back to the IPC/FIFO default backend.
#include "default_comm_traits.h"
#undef FLAGCX_DEVICE_API_VENDOR
using DeviceAPI = CommTraits<DefaultBackend<PpuPlatform>>;

#endif // FLAGCX_FORCE_DEFAULT_PATH

#endif // FLAGCX_PPU_PCCL_COMM_TRAITS_H_
