/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * NVSHMEM CommTraits — device-side backend using NVSHMEM PGAS APIs.
 * Provides CommTraits<NvshmemBackend> specialization with:
 *   - Comm, Team, Window, Multimem (data types)
 *   - Net (one-sided: put, putValue, signal, flush, wait)
 *   - Barrier specializations (intra/inter/world via nvshmemx_signal_op)
 ************************************************************************/

#ifndef FLAGCX_NVSHMEM_COMM_TRAITS_H_
#define FLAGCX_NVSHMEM_COMM_TRAITS_H_

#include "completion_sequence.h"
#include "flagcx_kernel_core.h"
#include <nvshmem.h>
#include <nvshmemx.h>

// nvshmem_uint64_wait_until, nvshmem_putmem_signal, and nvshmem_ptr are
// device-only (no host declaration in NVSHMEM headers). Provide inline no-op
// stubs so template bodies compile in host .cc files (never called at runtime).
// nvshmemx_signal_op already has a host declaration — do NOT stub it.
#ifndef __CUDACC__
#include <cstddef>
#include <cstdint>
#ifndef NVSHMEM_CMP_GE
#define NVSHMEM_CMP_GE 3
#endif
#ifndef NVSHMEM_SIGNAL_ADD
#define NVSHMEM_SIGNAL_ADD 1
#endif
static inline void nvshmem_uint64_wait_until(uint64_t *, int, uint64_t) {}
static inline void nvshmem_putmem_signal(void *, const void *, size_t,
                                         uint64_t *, uint64_t, int, int) {}
static inline void *nvshmem_ptr(void *, int) { return nullptr; }
#endif

struct NvshmemBackend {};

template <>
struct CommTraits<NvshmemBackend> {
  using Intrin = PlatformTraits<NvidiaPlatform>::Intrin;
  using Atomic = PlatformTraits<NvidiaPlatform>::Atomic;
  using CoopOps = PlatformTraits<NvidiaPlatform>::CoopOps;
  using Clock = PlatformTraits<NvidiaPlatform>::Clock;

  // ---- Multimem ----
  struct Multimem {
    void *mcBasePtr;
  };

  // ---- Team ----
  struct Team {
    int nRanks, rank, stride;
  };

  // ---- Window ----
  struct Window {
    void *symBase;
    size_t allocSize;
    void *rawPtr;

    FLAGCX_DEVICE_INLINE_FUNC bool validRange(size_t offset, size_t bytes,
                                              int) const {
      return symBase && flagcxValidRange(offset, bytes, allocSize);
    }

    FLAGCX_DEVICE_INLINE_FUNC void *
    getPeerPointer(size_t offset, const Team &team, int peer) const {
      int worldPeer =
          flagcxResolvePeer(team, peer, nvshmem_my_pe(), nvshmem_n_pes());
      if (worldPeer < 0 || !validRange(offset, 1, 0))
        return nullptr;
      return nvshmem_ptr((char *)symBase + offset, worldPeer);
    }

    // nvshmem_ptr supports all declared access contracts.
    FLAGCX_DEVICE_INLINE_FUNC void *
    getPeerPointer(size_t offset, const Team &team, int peer,
                   flagcxDeviceMemoryAccessIntent_t access) const {
      return flagcxValidAccessIntent(access)
                 ? getPeerPointer(offset, team, peer)
                 : nullptr;
    }
    FLAGCX_DEVICE_INLINE_FUNC void *getLocalPointer(size_t offset) const {
      return validRange(offset, 1, 0) ? flagcxOffsetPointer(rawPtr, offset)
                                      : nullptr;
    }
    FLAGCX_DEVICE_INLINE_FUNC void *getIntraPointer(size_t offset,
                                                    int peer) const {
      if (peer < 0 || peer >= nvshmem_team_n_pes(NVSHMEMX_TEAM_NODE) ||
          !validRange(offset, 1, 0))
        return nullptr;
      int pe = nvshmem_team_translate_pe(NVSHMEMX_TEAM_NODE, peer,
                                         NVSHMEM_TEAM_WORLD);
      return pe < 0 ? nullptr : nvshmem_ptr((char *)symBase + offset, pe);
    }

    FLAGCX_DEVICE_INLINE_FUNC void *
    getIntraPointer(size_t offset, int peer,
                    flagcxDeviceMemoryAccessIntent_t access) const {
      return flagcxValidAccessIntent(access) ? getIntraPointer(offset, peer)
                                             : nullptr;
    }
    FLAGCX_DEVICE_INLINE_FUNC void *
    getMulticastPointer(size_t, const Multimem &) const {
      return nullptr; // NVSHMEM doesn't use multicast
    }
    FLAGCX_HOST_DEVICE_INLINE_FUNC void *getRawPtr() const { return rawPtr; }
    FLAGCX_HOST_DEVICE_INLINE_FUNC bool hasAccess() const {
      return symBase != nullptr;
    }
    FLAGCX_HOST_DEVICE_INLINE_FUNC void **getDevPeerPtrs() const {
      return nullptr;
    }
    FLAGCX_HOST_DEVICE_INLINE_FUNC int getMrIndex() const { return 0; }
    FLAGCX_DEVICE_INLINE_FUNC bool operator==(const Window &o) const {
      return symBase == o.symBase;
    }
    FLAGCX_DEVICE_INLINE_FUNC bool operator!=(const Window &o) const {
      return !(*this == o);
    }
  };

  // ---- Comm ----
  struct Comm {
    int rank, nRanks;
    int intraRank, intraSize;
    nvshmem_team_t intraTeam;
    nvshmem_team_t interTeam;
    nvshmem_team_t worldTeam;

    uint64_t *signalBuffer;
    int signalCount;
    uint64_t *counterBuffer;
    int counterCount;
    uint64_t *shadowBuffer;

    uint64_t *gridSyncState; // per-block flags: arrive[CTA_COUNT] +
                             // release[CTA_COUNT], x3 barriers

    FLAGCX_DEVICE_INLINE_FUNC int getIntraRank() const { return intraRank; }
    FLAGCX_DEVICE_INLINE_FUNC int getIntraSize() const { return intraSize; }
    FLAGCX_DEVICE_INLINE_FUNC int getRank() const { return rank; }
    FLAGCX_DEVICE_INLINE_FUNC int getSize() const { return nRanks; }
    FLAGCX_DEVICE_INLINE_FUNC void *getFifoBuffer(int) const { return nullptr; }
    FLAGCX_DEVICE_INLINE_FUNC Multimem getMulticastHandle() const {
      Multimem mm;
      mm.mcBasePtr = nullptr;
      return mm;
    }

    // P2P signal support — NVSHMEM always has P2P capability
    FLAGCX_DEVICE_INLINE_FUNC bool p2pSignalSupport(int /*peer*/) const {
      return true;
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t *getSignalPeerPtr(int localPeer) const {
      int worldPeer = rank - intraRank + localPeer;
      return (uint64_t *)nvshmem_ptr((void *)signalBuffer, worldPeer);
    }

    // Unified IR must use NVSHMEM signal operations rather than directly
    // atomically updating an implementation-owned symmetric buffer.
    FLAGCX_DEVICE_INLINE_FUNC bool usesDirectP2pSignals() const {
      return false;
    }

    FLAGCX_DEVICE_INLINE_FUNC bool isOneSidedTransportReady() const {
      return true;
    }

    template <typename DI>
    static FLAGCX_HOST_DEVICE_INLINE_FUNC void
    populateFromInternal(Comm &dc, const DI &di) {
      // Only copy fields present in flagcxDevCommInternal (baseline).
      // NVSHMEM-specific fields (teams, barriers) are populated via devComm
      // pointer path, so this fallback only needs baseline fields.
      dc.rank = di.rank;
      dc.nRanks = di.nRanks;
      dc.intraRank = di.intraRank;
      dc.intraSize = di.intraSize;
      dc.intraTeam = NVSHMEM_TEAM_INVALID;
      dc.interTeam = NVSHMEM_TEAM_INVALID;
      dc.worldTeam = NVSHMEM_TEAM_WORLD;
      dc.signalBuffer = di.signalBuffer;
      dc.signalCount = di.signalCount;
      dc.counterBuffer = di.counterBuffer;
      dc.counterCount = di.counterCount;
      dc.shadowBuffer = di.shadowBuffer;
      dc.gridSyncState = nullptr;
    }
  };

  // ---- Coop types: aliased from PlatformTraits ----
  using CoopBlock = typename PlatformTraits<NvidiaPlatform>::CoopBlock;
  template <int N>
  using CoopTile =
      typename PlatformTraits<NvidiaPlatform>::template CoopTile<N>;
  using CoopThread = typename PlatformTraits<NvidiaPlatform>::CoopThread;
  using CoopWarp = typename PlatformTraits<NvidiaPlatform>::CoopWarp;
  using CoopTileSpan = typename PlatformTraits<NvidiaPlatform>::CoopTileSpan;
  using CoopLanes = typename PlatformTraits<NvidiaPlatform>::CoopLanes;
  using CoopAny = typename PlatformTraits<NvidiaPlatform>::CoopAny;

  // ---- Barrier handles ----
  struct IntraBarrierHandle {
    int nBarriers;
  };
  struct InterBarrierHandle {
    int placeholder;
  };

  // ---- DescriptorSmem: empty for NVSHMEM ----
  struct DescriptorSmem {};

  // ---- Barrier alias ----
  using BarrierNotification = flagcxCompletion::VendorNotification;
  template <typename Tag, typename Coop>
  using Barrier = ::Barrier<NvshmemBackend, Tag, Coop>;

  // ---- Net ----
  struct Net {
    using Completion =
        PutCompletion<CompletionMechanism::Vendor, CompletionMechanism::Atomic>;
    Comm _dc;
    int _contextId;
    flagcxDevNetResourceSharingMode_t _sharingMode;

    FLAGCX_HOST_DEVICE_INLINE_FUNC
    Net(const Comm &dc, int contextIndex,
        flagcxDevNetResourceSharingMode_t sharingMode =
            flagcxDevNetResourceSharingDevice)
        : _dc(dc), _contextId(contextIndex), _sharingMode(sharingMode) {
      if (!flagcxDevNetResourceSharingModeValid(sharingMode))
        FLAGCX_DEVICE_TRAP();
      // Keep the native default protection, which also safely covers the
      // narrower Block/Thread promises on SDKs without sharing controls.
    }

    FLAGCX_DEVICE_INLINE_FUNC flagcxDevNetResourceSharingMode_t
    getResourceSharingMode() const {
      return _sharingMode;
    }

    FLAGCX_DEVICE_INLINE_FUNC bool supportsGet(const Team &, int) const {
      return isValid() && _dc.isOneSidedTransportReady();
    }

    FLAGCX_DEVICE_INLINE_FUNC bool canSignal(int) const {
      return isValid() && _dc.isOneSidedTransportReady();
    }

    FLAGCX_DEVICE_INLINE_FUNC bool isValid() const {
      if (_dc.signalCount > 0 && _dc.signalBuffer == nullptr)
        return false;
      if (_dc.counterCount > 0 &&
          !flagcxAtomic::validSlot(_dc.counterBuffer, sizeof(uint64_t),
                                   AtomicOp::FetchAdd,
                                   flagcxDeviceMemoryAccessIntentReadWrite))
        return false;
      return true;
    }

    FLAGCX_DEVICE_INLINE_FUNC int getContextId() const { return _contextId; }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t *
    getSignalPtr(flagcxDevSignal_t signalId) const {
      return &_dc.signalBuffer[signalIndex(signalId)];
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t *
    getPeerSignalPtr(int localPeer, flagcxDevSignal_t signalId) const {
      uint64_t *peerBuffer = _dc.getSignalPeerPtr(localPeer);
      return peerBuffer ? &peerBuffer[signalIndex(signalId)] : nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t *
    getCounterPtr(flagcxDevCounter_t counterId) const {
      return &_dc.counterBuffer[counterIndex(counterId)];
    }

    // ---- Helper: resolve PE from team + peer index ----
    FLAGCX_DEVICE_INLINE_FUNC int resolvePE(Team team, int peer) const {
      // peer is team-local rank; derive base from own world rank
      return flagcxResolvePeer(team, peer, _dc.rank, _dc.nRanks);
    }

    // ---- One-sided: put ----
    template <typename RA, typename LA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_FUNC void
    put(Team team, int peer, Window dst, size_t dstOff, Window src,
        size_t srcOff, size_t bytes, RA ra, LA la, Coop coop, Desc desc,
        flagcxDeviceScope_t ar, flagcxDeviceScope_t es) const {
      (void)desc;
      (void)ar;
      (void)es;
      coop.sync();
      if (coop.threadRank() == 0) {
        void *dstPtr = (char *)dst.symBase + dstOff;
        void *srcPtr = (char *)src.rawPtr + srcOff;
        int pe = resolvePE(team, peer);
        putImpl(dstPtr, srcPtr, bytes, pe, ra, la);
      }
      coop.sync();
    }

    // ---- One-sided: putValue ----
    template <typename T, typename RA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_FUNC void
    putValue(Team team, int peer, Window dst, size_t dstOff, T value, RA ra,
             Coop coop, Desc desc, flagcxDeviceScope_t ar,
             flagcxDeviceScope_t es) const {
      (void)desc;
      (void)ar;
      (void)es;
      coop.sync();
      if (coop.threadRank() == 0) {
        int pe = resolvePE(team, peer);
        void *dstPtr = (char *)dst.symBase + dstOff;
        nvshmem_putmem(dstPtr, (const void *)&value, sizeof(T), pe);
        signalImpl(pe, ra);
      }
      coop.sync();
    }

    // ---- One-sided: signal ----
    template <typename RA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_FUNC void signal(Team team, int peer, RA ra, Coop coop,
                                          Desc desc, flagcxDeviceScope_t ar,
                                          flagcxDeviceScope_t es) const {
      (void)desc;
      (void)ar;
      (void)es;
      const int pe = resolvePE(team, peer);
      if (pe < 0 || pe >= _dc.nRanks)
        return flagcxRejectDeviceOperation();
      coop.sync();
      if (coop.threadRank() == 0) {
        signalImpl(pe, ra);
      }
      coop.sync();
    }

    // ---- Ordering: flush ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    flush(Coop coop, flagcxDeviceMemoryOrder_t order) const {
      if (order == flagcxDeviceMemoryOrderAcqRel) {
        coop.sync();
        if (coop.threadRank() == 0)
          nvshmem_quiet();
        coop.sync();
      } else {
        nvshmem_fence();
      }
    }

    // ---- Wait: waitSignal ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignal(Coop coop, flagcxDevSignal_t signalId, uint64_t least, int bits,
               flagcxDeviceMemoryOrder_t order) const {
      (void)bits;
      (void)order;
      coop.sync();
      if (coop.threadRank() == 0) {
        uint64_t *addr = getSignalPtr(signalId);
        nvshmem_uint64_wait_until(addr, NVSHMEM_CMP_GE, least);
      }
      coop.sync();
    }

    // ---- Wait: waitSignalMeetShadow ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignalMeetShadow(Coop coop, flagcxDevSignal_t signalId, int bits,
                         flagcxDeviceMemoryOrder_t order) const {
      (void)bits;
      (void)order;
      auto shadow = signalShadow(signalId);
      if (!shadow.ptr)
        return flagcxRejectDeviceOperation();
      flagcxCompletion::meet(coop, shadow, [&](uint64_t target) {
        nvshmem_uint64_wait_until(getSignalPtr(signalId), NVSHMEM_CMP_GE,
                                  target);
      });
    }

    // ---- Wait: waitSignalFollowShadow ----
    template <typename Coop, typename Uint>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignalFollowShadow(Coop coop, flagcxDevSignal_t signalId,
                           Uint leastDelta, Uint *before, Uint *delta, int bits,
                           flagcxDeviceMemoryOrder_t order) const {
      auto shadow = signalShadow(signalId);
      if (!shadow.ptr)
        return flagcxRejectDeviceOperation();
      flagcxCompletion::follow<uint64_t>(*this, coop, signalId, shadow,
                                         leastDelta, before, delta, bits,
                                         order);
    }

    // ---- Shadow access ----
    FLAGCX_DEVICE_INLINE_FUNC uint64_t *
    getSignalShadowPtr(flagcxDevSignal_t signalId) const {
      if (!_dc.shadowBuffer || _dc.signalCount <= 0 ||
          signalId >= unsigned(_dc.signalCount))
        return nullptr;
      return &_dc.shadowBuffer[signalIndex(signalId)];
    }

    FLAGCX_DEVICE_INLINE_FUNC flagcxCompletion::SignalShadow<uint64_t>
    signalShadow(flagcxDevSignal_t id) const {
      return {getSignalShadowPtr(id)};
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    increaseSignalShadow(flagcxDevSignal_t signalId, uint64_t delta) const {
      auto shadow = signalShadow(signalId);
      if (!shadow.ptr)
        return flagcxRejectDeviceOperation();
      shadow.increase(delta);
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t
    readSignal(flagcxDevSignal_t signalId, int bits,
               flagcxDeviceMemoryOrder_t order) const {
      (void)bits;
      return Atomic::load(getSignalPtr(signalId), order);
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    resetSignal(flagcxDevSignal_t signalId) const {
      if (!getSignalShadowPtr(signalId))
        return flagcxRejectDeviceOperation();
      Atomic::store(getSignalPtr(signalId), (uint64_t)0,
                    flagcxDeviceMemoryOrderRelease);
      Atomic::store(getSignalShadowPtr(signalId), (uint64_t)0,
                    flagcxDeviceMemoryOrderRelease);
    }

    // ---- Counter: waitCounter ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitCounter(Coop coop, flagcxDevCounter_t counterId, uint64_t least,
                int bits, flagcxDeviceMemoryOrder_t order) const {
      (void)bits;
      coop.sync();
      if (coop.threadRank() == 0) {
        uint64_t *counter = getCounterPtr(counterId);
        int iter = 0;
        while (Atomic::load(counter, order) < least) {
          Intrin::spinBackoff(iter++);
        }
      }
      coop.sync();
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t
    readCounter(flagcxDevCounter_t counterId, int bits,
                flagcxDeviceMemoryOrder_t order) const {
      (void)bits;
      return Atomic::load(getCounterPtr(counterId), order);
    }

    // ---- Two-sided: send/recv/term/wait (NVSHMEM uses one-sided, these are
    //      no-op stubs to satisfy the DeviceAPI interface) ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t send(Coop coop, Window, size_t,
                                                  size_t, flagcxDataType_t,
                                                  int) const {
      (void)coop;
      return flagcxSuccess;
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t recv(Coop coop, Window, size_t,
                                                  size_t, flagcxDataType_t,
                                                  int) const {
      (void)coop;
      return flagcxSuccess;
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t term(Coop coop) const {
      (void)coop;
      return flagcxSuccess;
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t wait(Coop coop) const {
      (void)coop;
      return flagcxSuccess;
    }

    // ---- One-sided: get ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void get(Team team, int peer, Window src,
                                       size_t srcOff, Window dst, size_t dstOff,
                                       size_t bytes, Coop coop) const {
      coop.sync();
      if (coop.threadRank() == 0) {
        int pe = resolvePE(team, peer);
        void *dstPtr = (char *)dst.rawPtr + dstOff;
        void *srcPtr = (char *)src.symBase + srcOff;
        nvshmem_getmem(dstPtr, srcPtr, bytes, pe);
      }
      coop.sync();
    }

  private:
    FLAGCX_DEVICE_INLINE_FUNC int
    signalIndex(flagcxDevSignal_t signalId) const {
      return _contextId * _dc.signalCount + (int)signalId;
    }

    FLAGCX_DEVICE_INLINE_FUNC int
    counterIndex(flagcxDevCounter_t counterId) const {
      return _contextId * _dc.counterCount + (int)counterId;
    }

    // ---- put dispatch: select fused put+signal vs plain put ----
    template <typename LA>
    FLAGCX_DEVICE_INLINE_FUNC void putImpl(void *dst, void *src, size_t bytes,
                                           int pe, flagcxDevNet_SignalInc ra,
                                           LA la) const {
      uint64_t *sigAddr = getSignalPtr(ra.signal);
      nvshmem_putmem_signal(dst, src, bytes, sigAddr, 1, NVSHMEM_SIGNAL_ADD,
                            pe);
      counterImpl(la);
    }

    template <typename LA>
    FLAGCX_DEVICE_INLINE_FUNC void putImpl(void *dst, void *src, size_t bytes,
                                           int pe, flagcxDevNet_SignalAdd ra,
                                           LA la) const {
      uint64_t *sigAddr = getSignalPtr(ra.signal);
      nvshmem_putmem_signal(dst, src, bytes, sigAddr, ra.value,
                            NVSHMEM_SIGNAL_ADD, pe);
      counterImpl(la);
    }

    template <typename LA>
    FLAGCX_DEVICE_INLINE_FUNC void putImpl(void *dst, void *src, size_t bytes,
                                           int pe, flagcxDevNet_CounterInc c,
                                           LA) const {
      nvshmem_putmem(dst, src, bytes, pe);
      counterImpl(c);
    }

    template <typename RA, typename LA>
    FLAGCX_DEVICE_INLINE_FUNC void putImpl(void *dst, void *src, size_t bytes,
                                           int pe, RA, LA la) const {
      nvshmem_putmem(dst, src, bytes, pe);
      counterImpl(la);
    }

    // ---- signal dispatch ----
    FLAGCX_DEVICE_INLINE_FUNC void signalImpl(int pe,
                                              flagcxDevNet_SignalInc ra) const {
      uint64_t *sigAddr = getSignalPtr(ra.signal);
      nvshmemx_signal_op(sigAddr, 1, NVSHMEM_SIGNAL_ADD, pe);
    }
    FLAGCX_DEVICE_INLINE_FUNC void signalImpl(int pe,
                                              flagcxDevNet_SignalAdd ra) const {
      uint64_t *sigAddr = getSignalPtr(ra.signal);
      nvshmemx_signal_op(sigAddr, ra.value, NVSHMEM_SIGNAL_ADD, pe);
    }
    template <typename RA>
    FLAGCX_DEVICE_INLINE_FUNC void signalImpl(int, RA) const {}

    // ---- counter helper ----
    FLAGCX_DEVICE_INLINE_FUNC void
    counterImpl(flagcxDevNet_CounterInc c) const {
      applyPutActions(*this, 0, flagcxDevNet_None{}, c);
    }
    template <typename LA>
    FLAGCX_DEVICE_INLINE_FUNC void counterImpl(LA) const {}

  public:
    FLAGCX_DEVICE_INLINE_FUNC void completeCounter(flagcxDevCounter_t id,
                                                   uint64_t delta) const {
      Atomic::fetchAdd(getCounterPtr(id), delta,
                       flagcxDeviceMemoryOrderRelease);
    }

    // ---- reset counter ----
    FLAGCX_DEVICE_INLINE_FUNC void
    resetCounter(flagcxDevCounter_t counterId) const {
      Atomic::store(getCounterPtr(counterId), (uint64_t)0,
                    flagcxDeviceMemoryOrderRelease);
    }
  }; // struct Net
};   // struct CommTraits<NvshmemBackend>

// ============================================================
// Barrier specializations for NvshmemBackend
// ============================================================
// Grid-wide synchronization helpers for NVSHMEM barriers.
// Block 0 collects arrive flags from all blocks, performs the
// nvshmemx_barrier_block PE-level barrier, then releases others.
// ============================================================

FLAGCX_DEVICE_INLINE_FUNC void
flagcxNvshmemRequireRelaxedFence(flagcxDevNetFenceLevel fence) {
  // A single block enters the native PE barrier. Its completion contract for
  // operations issued by the other blocks has not been established here.
  if (fence != flagcxDevNetFenceLevel::Relaxed)
    FLAGCX_DEVICE_TRAP();
}

// One grid-wide collective per team. All blocks must be resident and enter
// together. The caller index does not select an independent PE barrier.
// A CTA owns its arrival word. Only block zero publishes releases.
template <typename Coop>
FLAGCX_DEVICE_INLINE_FUNC void nvshmemGridSync(Coop &coop, nvshmem_team_t team,
                                               uint64_t *state) {
#ifdef __CUDACC__
  using Atomic = PlatformTraits<NvidiaPlatform>::Atomic;
  const int blocks = FLAGCX_GRID_DIM_X;
  const int block = FLAGCX_BLOCK_IDX_X;
  if (!state || blocks > FLAGCX_DEVICE_CTA_COUNT ||
      coop.size() != FLAGCX_BLOCK_DIM_X)
    FLAGCX_DEVICE_TRAP();
  auto *release = state + FLAGCX_DEVICE_CTA_COUNT;
  coop.sync();
  if (coop.threadRank() == 0) {
    const uint64_t next =
        Atomic::load(state + block, flagcxDeviceMemoryOrderRelaxed) + 1;
    Atomic::store(state + block, next, flagcxDeviceMemoryOrderRelease);
    if (block != 0) {
      // The release may already have arrived. Waiting for another change
      // would lose that wakeup. A later launch may use a smaller grid.
      while (Atomic::load(release + block, flagcxDeviceMemoryOrderAcquire) !=
             next) {
      }
    }
  }
  if (block == 0) {
    coop.sync();
    for (int i = coop.threadRank(); i < blocks; i += coop.size()) {
      const uint64_t previous =
          Atomic::load(release + i, flagcxDeviceMemoryOrderRelaxed);
      while (Atomic::load(state + i, flagcxDeviceMemoryOrderAcquire) ==
             previous) {
      }
    }
    coop.sync();
    // nvshmemGridState admits an absent team only for single-node INTER.
    // All CTAs still rendezvous and receive a release for this generation.
    if (team != NVSHMEM_TEAM_INVALID)
      nvshmemx_barrier_block(team);
    coop.sync();
    for (int i = coop.threadRank(); i < blocks; i += coop.size()) {
      const uint64_t generation =
          Atomic::load(state + i, flagcxDeviceMemoryOrderRelaxed);
      Atomic::store(release + i, generation, flagcxDeviceMemoryOrderRelease);
    }
  }
  coop.sync();
#endif
}

FLAGCX_DEVICE_INLINE_FUNC uint64_t *
nvshmemGridState(const CommTraits<NvshmemBackend>::Comm &dc,
                 nvshmem_team_t team, int kind, uint32_t index) {
  // Only a singleton INTER team is intentionally omitted by the host.
  const bool singleton =
      kind == 1 && dc.intraSize > 0 && dc.nRanks == dc.intraSize;
  if (!dc.gridSyncState || index >= FLAGCX_DEVICE_CTA_COUNT ||
      (team == NVSHMEM_TEAM_INVALID && !singleton))
    FLAGCX_DEVICE_TRAP();
  return dc.gridSyncState + 2 * kind * FLAGCX_DEVICE_CTA_COUNT;
}

// ---- Barrier<NvshmemBackend, flagcxTeamTagIntra, Coop> ----
template <typename Coop>
struct Barrier<NvshmemBackend, flagcxTeamTagIntra, Coop> {
  using Intrin = PlatformTraits<NvidiaPlatform>::Intrin;
  using Atomic = PlatformTraits<NvidiaPlatform>::Atomic;
  using Comm = CommTraits<NvshmemBackend>::Comm;
  using Team = CommTraits<NvshmemBackend>::Team;
  using Multimem = CommTraits<NvshmemBackend>::Multimem;

  Coop _coop;
  nvshmem_team_t _team;
  int _teamSize, _teamRank;
  uint64_t *_gridSyncState; // arrive[CTA_COUNT] + release[CTA_COUNT]

  FLAGCX_DEVICE_INLINE_FUNC Barrier()
      : _coop(), _team(NVSHMEM_TEAM_INVALID), _teamSize(0), _teamRank(0),
        _gridSyncState(nullptr) {}

  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, const Comm &dc, Team team, uint32_t index, bool = false,
          const Multimem & = {})
      : _coop(coop), _team(dc.intraTeam), _teamSize(dc.intraSize),
        _teamRank(dc.intraRank),
        _gridSyncState(nvshmemGridState(dc, _team, 0, index)) {}

  FLAGCX_DEVICE_INLINE_FUNC void
  arrive(flagcxDeviceMemoryOrder_t = flagcxDeviceMemoryOrderAcqRel) {
    // The native PE barrier cannot publish an independent arrival.
    FLAGCX_DEVICE_TRAP();
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  wait(flagcxDeviceMemoryOrder_t = flagcxDeviceMemoryOrderAcqRel) {
    FLAGCX_DEVICE_TRAP();
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    nvshmemGridSync(_coop, _team, _gridSyncState);
  }
};

// ---- Barrier<NvshmemBackend, flagcxTeamTagInter, Coop> ----
template <typename Coop>
struct Barrier<NvshmemBackend, flagcxTeamTagInter, Coop> {
  using Intrin = PlatformTraits<NvidiaPlatform>::Intrin;
  using Atomic = PlatformTraits<NvidiaPlatform>::Atomic;
  using Comm = CommTraits<NvshmemBackend>::Comm;
  using Team = CommTraits<NvshmemBackend>::Team;
  using Net = CommTraits<NvshmemBackend>::Net;
  using Multimem = CommTraits<NvshmemBackend>::Multimem;

  Coop _coop;
  nvshmem_team_t _team;
  int _teamSize, _teamRank;
  uint64_t *_gridSyncState; // arrive[CTA_COUNT] + release[CTA_COUNT]

  FLAGCX_DEVICE_INLINE_FUNC Barrier()
      : _coop(), _team(NVSHMEM_TEAM_INVALID), _teamSize(0), _teamRank(0),
        _gridSyncState(nullptr) {}

  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, const Net &, const Comm &dc, Team, uint32_t index, int = 0)
      : _coop(coop), _team(dc.interTeam),
        _teamSize((dc.intraSize > 0) ? dc.nRanks / dc.intraSize : 1),
        _teamRank((dc.intraSize > 0) ? dc.rank / dc.intraSize : 0),
        _gridSyncState(nvshmemGridState(dc, _team, 1, index)) {}

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    flagcxNvshmemRequireRelaxedFence(fence);
    nvshmemGridSync(_coop, _team, _gridSyncState);
  }
};

// ---- Barrier<NvshmemBackend, flagcxTeamTagWorld, Coop> ----
template <typename Coop>
struct Barrier<NvshmemBackend, flagcxTeamTagWorld, Coop> {
  using Intrin = PlatformTraits<NvidiaPlatform>::Intrin;
  using Atomic = PlatformTraits<NvidiaPlatform>::Atomic;
  using Comm = CommTraits<NvshmemBackend>::Comm;
  using Team = CommTraits<NvshmemBackend>::Team;
  using Net = CommTraits<NvshmemBackend>::Net;
  using Multimem = CommTraits<NvshmemBackend>::Multimem;

  Coop _coop;
  nvshmem_team_t _team;
  uint64_t *_gridSyncState; // arrive[CTA_COUNT] + release[CTA_COUNT]

  FLAGCX_DEVICE_INLINE_FUNC Barrier()
      : _coop(), _team(NVSHMEM_TEAM_INVALID), _gridSyncState(nullptr) {}

  // World barrier (intra + inter)
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, flagcxTeamTagWorld, const Net &net, const Comm &dc,
          uint32_t index, bool multimem, int nInterPeers)
      : _coop(coop), _team(dc.worldTeam),
        _gridSyncState(nvshmemGridState(dc, _team, 2, index)) {}

  // Intra-only barrier
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, flagcxTeamTagIntra, const Net &, const Comm &dc,
          uint32_t index, bool, int)
      : _coop(coop), _team(dc.intraTeam),
        _gridSyncState(nvshmemGridState(dc, _team, 0, index)) {}

  // Inter-only barrier
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, flagcxTeamTagInter, const Net &net, const Comm &dc,
          uint32_t index, bool, int nInterPeers)
      : _coop(coop), _team(dc.interTeam),
        _gridSyncState(nvshmemGridState(dc, _team, 1, index)) {}

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    flagcxNvshmemRequireRelaxedFence(fence);
    nvshmemGridSync(_coop, _team, _gridSyncState);
  }
};

#endif // FLAGCX_NVSHMEM_COMM_TRAITS_H_
