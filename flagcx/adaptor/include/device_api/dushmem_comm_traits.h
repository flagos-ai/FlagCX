/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * DUSHMEM CommTraits — device-side backend using DUSHMEM PGAS APIs
 * (Sugon/HIP, DTK). Provides CommTraits<DushmemBackend> specialization:
 *   - Comm, Team, Window, Multimem (data types)
 *   - Net (one-sided: put, putValue, signal, flush, wait)
 *   - Barrier specializations (intra/inter/world via per-channel remote
 *     signal counters on the DUSHMEM symmetric heap)
 *
 * The Comm layout must stay identical to flagcxShmemCommInternal in
 * shmem/dushmem_adaptor.h — verified by static_asserts in the backend.
 ************************************************************************/

#ifndef FLAGCX_DUSHMEM_COMM_TRAITS_H_
#define FLAGCX_DUSHMEM_COMM_TRAITS_H_

#include "completion_sequence.h"
#include "du_platform_traits.h"
#include "flagcx_kernel_core.h"
#include <dushmem.h>
#include <dushmemx.h>
#include <type_traits>

// dushmem_uint64_wait_until and dushmem_putmem_signal are device-only (only
// declared under __HIPCC__ in DUSHMEM headers). Provide inline no-op stubs so
// template bodies compile in plain host .cc files (never called at runtime).
// dushmem_ptr, dushmemx_signal_op, and dushmemx_barrier_block already have
// unconditional host declarations — do NOT stub them.
#ifndef __HIPCC__
#include <cstddef>
#include <cstdint>
#ifndef DUSHMEM_CMP_GE
#define DUSHMEM_CMP_GE 3
#endif
#ifndef DUSHMEM_SIGNAL_ADD
#define DUSHMEM_SIGNAL_ADD 10
#endif
static inline void dushmem_uint64_wait_until(uint64_t *, int, uint64_t) {}
static inline void dushmem_putmem_signal(void *, const void *, size_t,
                                         uint64_t *, uint64_t, int, int) {}
#endif

struct DushmemBackend {};

template <>
struct CommTraits<DushmemBackend> {
  using Intrin = PlatformTraits<DuPlatform>::Intrin;
  using Atomic = PlatformTraits<DuPlatform>::Atomic;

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

    // World PE of this node's first rank (== rank - intraRank). Set at DevMem
    // creation; used to translate an intra-node local rank passed to
    // getIntraPointer into a DUSHMEM world PE before the symmetric lookup.
    int worldPeBase = 0;

    FLAGCX_DEVICE_INLINE_FUNC bool validRange(size_t offset, size_t bytes,
                                              int) const {
      return symBase && flagcxValidRange(offset, bytes, allocSize);
    }

    FLAGCX_DEVICE_INLINE_FUNC void *
    getPeerPointer(size_t offset, const Team &team, int peer) const {
      int worldPeer =
          flagcxResolvePeer(team, peer, dushmem_my_pe(), dushmem_n_pes());
      if (worldPeer < 0 || !validRange(offset, 1, 0))
        return nullptr;
      return dushmem_ptr((char *)symBase + offset, worldPeer);
    }

    // dushmem_ptr supports all declared access contracts.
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
      // `peer` is an intra-node rank, but dushmem_ptr takes a world PE.
      // Translate via this node's base so a nonzero node does not read PE
      // 0..intraSize-1 (another node's data) on a multi-node run.
      if (peer < 0 || worldPeBase < 0 || peer > INT32_MAX - worldPeBase ||
          !validRange(offset, 1, 0))
        return nullptr;
      int worldPeer = worldPeBase + peer;
      if (worldPeer >= dushmem_n_pes())
        return nullptr;
      return dushmem_ptr((char *)symBase + offset, worldPeer);
    }

    FLAGCX_DEVICE_INLINE_FUNC void *
    getIntraPointer(size_t offset, int peer,
                    flagcxDeviceMemoryAccessIntent_t access) const {
      return flagcxValidAccessIntent(access) ? getIntraPointer(offset, peer)
                                             : nullptr;
    }
    FLAGCX_DEVICE_INLINE_FUNC void *
    getMulticastPointer(size_t, const Multimem &) const {
      return nullptr; // DUSHMEM doesn't use multicast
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
    dushmem_team_t intraTeam;
    dushmem_team_t interTeam;
    dushmem_team_t worldTeam;

    uint64_t *signalBuffer;
    int signalCount;
    uint64_t *counterBuffer;
    int counterCount;
    uint64_t *shadowBuffer;

    // Each barrier kind stores two [nRanks][CTA_COUNT] arrays on the
    // symmetric heap, first arrivals and then local consumption progress.
    uint64_t *gridSyncState;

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

    // P2P signal support — DUSHMEM always has P2P capability
    FLAGCX_DEVICE_INLINE_FUNC bool p2pSignalSupport(int /*peer*/) const {
      return true;
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t *getSignalPeerPtr(int localPeer) const {
      int worldPeer = rank - intraRank + localPeer;
      return (uint64_t *)dushmem_ptr((void *)signalBuffer, worldPeer);
    }

    // Unified IR must use DUSHMEM signal operations rather than directly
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
      // DUSHMEM-specific fields (teams, barriers) are populated via devComm
      // pointer path, so this fallback only needs baseline fields.
      dc.rank = di.rank;
      dc.nRanks = di.nRanks;
      dc.intraRank = di.intraRank;
      dc.intraSize = di.intraSize;
      dc.intraTeam = DUSHMEM_TEAM_INVALID;
      dc.interTeam = DUSHMEM_TEAM_INVALID;
      dc.worldTeam = DUSHMEM_TEAM_WORLD;
      dc.signalBuffer = di.signalBuffer;
      dc.signalCount = di.signalCount;
      dc.counterBuffer = di.counterBuffer;
      dc.counterCount = di.counterCount;
      dc.shadowBuffer = di.shadowBuffer;
      dc.gridSyncState = nullptr;
    }
  };

  // ---- Coop types: aliased from PlatformTraits ----
  using CoopOps = PlatformTraits<DuPlatform>::CoopOps;
  using Clock = PlatformTraits<DuPlatform>::Clock;
  using CoopBlock = typename PlatformTraits<DuPlatform>::CoopBlock;
  template <int N>
  using CoopTile = typename PlatformTraits<DuPlatform>::template CoopTile<N>;
  using CoopThread = typename PlatformTraits<DuPlatform>::CoopThread;
  using CoopWarp = typename PlatformTraits<DuPlatform>::CoopWarp;
  using CoopTileSpan = typename PlatformTraits<DuPlatform>::CoopTileSpan;
  using CoopLanes = typename PlatformTraits<DuPlatform>::CoopLanes;
  using CoopAny = typename PlatformTraits<DuPlatform>::CoopAny;

  // ---- Barrier handles ----
  struct IntraBarrierHandle {
    int nBarriers;
  };
  struct InterBarrierHandle {
    int placeholder;
  };

  // ---- DescriptorSmem: empty for DUSHMEM ----
  struct DescriptorSmem {};

  // ---- Barrier alias ----
  using BarrierNotification = flagcxCompletion::PushAtomic;
  template <typename Tag, typename Coop>
  using Barrier = ::Barrier<DushmemBackend, Tag, Coop>;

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
    }

    FLAGCX_DEVICE_INLINE_FUNC
    flagcxDevNetResourceSharingMode_t getResourceSharingMode() const {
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

    template <typename T>
    FLAGCX_DEVICE_INLINE_FUNC static void
    putInline(void *dst, const T &value, int pe,
              std::integral_constant<size_t, 8>) {
      uint64_t bits;
      __builtin_memcpy(&bits, &value, sizeof(bits));
      dushmem_uint64_p(static_cast<uint64_t *>(dst), bits, pe);
    }

    template <typename T>
    FLAGCX_DEVICE_INLINE_FUNC static void
    putInline(void *dst, const T &value, int pe,
              std::integral_constant<size_t, 4>) {
      uint32_t bits;
      __builtin_memcpy(&bits, &value, sizeof(bits));
      dushmem_uint32_p(static_cast<uint32_t *>(dst), bits, pe);
    }

    template <typename T>
    FLAGCX_DEVICE_INLINE_FUNC static void
    putInline(void *dst, const T &value, int pe,
              std::integral_constant<size_t, 2>) {
      uint16_t bits;
      __builtin_memcpy(&bits, &value, sizeof(bits));
      dushmem_uint16_p(static_cast<uint16_t *>(dst), bits, pe);
    }

    template <typename T, size_t Size>
    FLAGCX_DEVICE_INLINE_FUNC static void
    putInline(void *dst, const T &value, int pe,
              std::integral_constant<size_t, Size>) {
      const unsigned char *bytes = (const unsigned char *)&value;
      for (size_t i = 0; i < Size; ++i)
        dushmem_uchar_p((unsigned char *)dst + i, bytes[i], pe);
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
        // The source value lives in thread-private memory, which the remote
        // transport cannot register or read with DMA. Send its bits inline.
        putInline(dstPtr, value, pe,
                  std::integral_constant<size_t, sizeof(T)>{});
        // Order the value before the following remote signal.
        dushmem_fence();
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
      // Unified IR's flush must drain previously enqueued one-sided writes.
      // dushmem_fence() only orders WQEs; it does not ring the doorbell or
      // wait for completion, so inline scalar putValue writes can still be
      // in-flight when the host reads the buffer back (S18 INTER case).
      // default_comm_traits.h::flush() drains its FIFO for every order.
      (void)order;
      coop.sync();
      if (coop.threadRank() == 0)
        dushmem_quiet();
      coop.sync();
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
        dushmem_uint64_wait_until(addr, DUSHMEM_CMP_GE, least);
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
        dushmem_uint64_wait_until(getSignalPtr(signalId), DUSHMEM_CMP_GE,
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

    // ---- Two-sided: send/recv/term/wait ----
    // DUSHMEM backend is one-sided only. These entry points are reachable
    // through flagcxDevNet and the public scalar-IR send/receive path, so a
    // silent flagcxSuccess would let callers consume unchanged buffers while
    // believing a transfer completed. Report flagcxNotSupported instead
    // (two-sided communication is intentionally out of backend scope).
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t send(Coop coop, Window, size_t,
                                                  size_t, flagcxDataType_t,
                                                  int) const {
      (void)coop;
      return flagcxNotSupported;
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t recv(Coop coop, Window, size_t,
                                                  size_t, flagcxDataType_t,
                                                  int) const {
      (void)coop;
      return flagcxNotSupported;
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t term(Coop coop) const {
      (void)coop;
      return flagcxNotSupported;
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t wait(Coop coop) const {
      (void)coop;
      return flagcxNotSupported;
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
        dushmem_getmem(dstPtr, srcPtr, bytes, pe);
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
      dushmem_putmem_signal(dst, src, bytes, sigAddr, 1, DUSHMEM_SIGNAL_ADD,
                            pe);
      counterImpl(la);
    }

    template <typename LA>
    FLAGCX_DEVICE_INLINE_FUNC void putImpl(void *dst, void *src, size_t bytes,
                                           int pe, flagcxDevNet_SignalAdd ra,
                                           LA la) const {
      uint64_t *sigAddr = getSignalPtr(ra.signal);
      dushmem_putmem_signal(dst, src, bytes, sigAddr, ra.value,
                            DUSHMEM_SIGNAL_ADD, pe);
      counterImpl(la);
    }

    template <typename LA>
    FLAGCX_DEVICE_INLINE_FUNC void putImpl(void *dst, void *src, size_t bytes,
                                           int pe, flagcxDevNet_CounterInc c,
                                           LA) const {
      dushmem_putmem(dst, src, bytes, pe);
      counterImpl(c);
    }

    template <typename RA, typename LA>
    FLAGCX_DEVICE_INLINE_FUNC void putImpl(void *dst, void *src, size_t bytes,
                                           int pe, RA, LA la) const {
      dushmem_putmem(dst, src, bytes, pe);
      counterImpl(la);
    }

    // ---- signal dispatch ----
    FLAGCX_DEVICE_INLINE_FUNC void signalImpl(int pe,
                                              flagcxDevNet_SignalInc ra) const {
      uint64_t *sigAddr = getSignalPtr(ra.signal);
      dushmemx_signal_op(sigAddr, 1, DUSHMEM_SIGNAL_ADD, pe);
    }
    FLAGCX_DEVICE_INLINE_FUNC void signalImpl(int pe,
                                              flagcxDevNet_SignalAdd ra) const {
      uint64_t *sigAddr = getSignalPtr(ra.signal);
      dushmemx_signal_op(sigAddr, ra.value, DUSHMEM_SIGNAL_ADD, pe);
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
};   // struct CommTraits<DushmemBackend>

// ============================================================
// Barrier specializations for DushmemBackend
// ============================================================
// `index` is an independent barrier channel: only the CTA using that channel
// on each participating PE rendezvous. There is no grid-wide rendezvous and no
// dependence on blockIdx, so a kernel in which only a subset of CTAs enter a
// barrier (or where CTAs use different barrier kinds) can complete.
//
// gridSyncState lives on the DUSHMEM symmetric heap so a PE can atomically
// increment a remote slot (dushmemx_signal_op). Layout, per barrier kind
// (intra=0, inter=1, world=2):
//   counter[nRanks][CTA_COUNT]   arrival counters, remote atomic-add
//   epoch[nRanks][CTA_COUNT]     arrivals consumed locally from each PE
// Wait is level-triggered on counter >= epoch+1: a peer that published before
// this CTA samples the counter is never missed (no missed-edge race), and the
// monotonically increasing counter needs no reset between rounds.
// ============================================================

// Base of one barrier kind's region inside the symmetric gridSyncState.
FLAGCX_HOST_DEVICE_INLINE_FUNC uint64_t *
dushmemBarrierGroup(uint64_t *gridSyncState, int nRanks, int group) {
  if (!gridSyncState || nRanks <= 0)
    FLAGCX_DEVICE_TRAP();
  return gridSyncState +
         (size_t)group * 2 * (size_t)nRanks * FLAGCX_DEVICE_CTA_COUNT;
}

struct DushmemBarrierTransport {
  using Word = uint64_t;
  using Ptr = Word *;
  static FLAGCX_DEVICE_INLINE_FUNC void add(Ptr inbox, Word delta, int pe) {
    dushmemx_signal_op(inbox, delta, DUSHMEM_SIGNAL_ADD, pe);
  }
};

// Arrive: publish this PE's arrival into every participating PE's
// counter[myPE][channel] slot using a remote atomic add.
template <typename Coop>
FLAGCX_DEVICE_INLINE_FUNC void
dushmemChannelArrive(Coop &coop, uint64_t *counter, uint32_t channel, int myPE,
                     int base, int stride, int nPes) {
#ifdef __HIPCC__
  coop.sync();
  if (coop.threadRank() == 0) {
    using Arrival = flagcxCompletion::NotificationOps<
        CommTraits<DushmemBackend>::BarrierNotification,
        DushmemBarrierTransport>;
    uint64_t *slot = &counter[(size_t)myPE * FLAGCX_DEVICE_CTA_COUNT + channel];
    for (int i = 0; i < nPes; ++i) {
      int pe = base + i * stride;
      Arrival::publish(slot, 1, pe);
    }
    // Push the signal ops out so remote counter slots observe the arrival.
    dushmem_quiet();
  }
  coop.sync();
#endif
}

// Team membership can change between rounds. Each lane consumes one arrival
// from each of its assigned sources, leaving early arrivals for later rounds.
template <typename Coop>
FLAGCX_DEVICE_INLINE_FUNC void
dushmemChannelWait(Coop &coop, uint64_t *counter, uint64_t *epoch,
                   uint32_t channel, int base, int stride, int nPes) {
#ifdef __HIPCC__
  using Tickets = flagcxCompletion::TicketOps<
      flagcxCompletion::VolatileTicketAccess<uint64_t>>;
  coop.sync();
  for (int i = coop.threadRank(); i < nPes; i += coop.size()) {
    const int pe = base + i * stride;
    const size_t slot = (size_t)pe * FLAGCX_DEVICE_CTA_COUNT + channel;
    Tickets::consume(counter + slot, epoch + slot);
  }
  coop.sync();
#endif
}

// ---- Barrier<DushmemBackend, flagcxTeamTagIntra, Coop> ----
template <typename Coop>
struct Barrier<DushmemBackend, flagcxTeamTagIntra, Coop> {
  using Comm = CommTraits<DushmemBackend>::Comm;
  using Team = CommTraits<DushmemBackend>::Team;
  using Multimem = CommTraits<DushmemBackend>::Multimem;

  Coop _coop;
  uint64_t *_counter;
  uint64_t *_epoch;
  uint32_t _channel;
  int _myPE, _base, _stride, _nPes;

  FLAGCX_DEVICE_INLINE_FUNC Barrier()
      : _coop(), _counter(nullptr), _epoch(nullptr), _channel(0), _myPE(0),
        _base(0), _stride(1), _nPes(1) {}

  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, const Comm &dc, Team team, uint32_t index, bool = false,
          const Multimem & = {})
      : _coop(coop),
        _counter(dushmemBarrierGroup(dc.gridSyncState, dc.nRanks, 0)),
        _epoch(_counter + (size_t)dc.nRanks * FLAGCX_DEVICE_CTA_COUNT),
        _channel(index), _myPE(dc.rank),
        _base(flagcxResolvePeer(team, 0, dc.intraRank, dc.intraSize)),
        _stride(team.stride), _nPes(team.nRanks) {
    // Both ends must be on this node, including for a reversed subteam.
    // A valid first peer also guarantees nRanks > 0 before subtracting.
    if (_base < 0 ||
        flagcxResolvePeer(team, team.nRanks - 1, dc.intraRank, dc.intraSize) <
            0 ||
        dc.rank < dc.intraRank ||
        dc.rank - dc.intraRank > dc.nRanks - dc.intraSize)
      FLAGCX_DEVICE_TRAP();
    _base += dc.rank - dc.intraRank;
    // DevComm allocates CTA_COUNT channels; a larger index would alias
    // channel 0. Trap instead of reusing another channel's counters.
    if (_channel >= (uint32_t)FLAGCX_DEVICE_CTA_COUNT)
      FLAGCX_DEVICE_TRAP();
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  arrive(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    dushmemChannelArrive(_coop, _counter, _channel, _myPE, _base, _stride,
                         _nPes);
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  wait(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    dushmemChannelWait(_coop, _counter, _epoch, _channel, _base, _stride,
                       _nPes);
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    arrive(order);
    wait(order);
  }
};

// ---- Barrier<DushmemBackend, flagcxTeamTagInter, Coop> ----
template <typename Coop>
struct Barrier<DushmemBackend, flagcxTeamTagInter, Coop> {
  using Comm = CommTraits<DushmemBackend>::Comm;
  using Team = CommTraits<DushmemBackend>::Team;
  using Net = CommTraits<DushmemBackend>::Net;
  using Multimem = CommTraits<DushmemBackend>::Multimem;

  Coop _coop;
  uint64_t *_counter;
  uint64_t *_epoch;
  uint32_t _channel;
  int _myPE, _base, _stride, _nPes;

  FLAGCX_DEVICE_INLINE_FUNC Barrier()
      : _coop(), _counter(nullptr), _epoch(nullptr), _channel(0), _myPE(0),
        _base(0), _stride(1), _nPes(1) {}

  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, const Net &, const Comm &dc, Team team, uint32_t index,
          int = 0)
      : _coop(coop),
        _counter(dushmemBarrierGroup(dc.gridSyncState, dc.nRanks, 1)),
        _epoch(_counter + (size_t)dc.nRanks * FLAGCX_DEVICE_CTA_COUNT),
        _channel(index), _myPE(dc.rank),
        _base(flagcxResolvePeer(team, 0, dc.rank, dc.nRanks)),
        _stride(team.stride), _nPes(team.nRanks) {
    // The complete INTER column can be traversed in either direction.
    if (_base < 0 || dc.intraSize <= 0 || dc.nRanks % dc.intraSize != 0 ||
        _nPes != dc.nRanks / dc.intraSize ||
        (_stride != dc.intraSize && _stride != -dc.intraSize) ||
        flagcxResolvePeer(team, _nPes - 1, dc.rank, dc.nRanks) < 0)
      FLAGCX_DEVICE_TRAP();
    // DevComm allocates CTA_COUNT channels; a larger index would alias
    // channel 0. Trap instead of reusing another channel's counters.
    if (_channel >= (uint32_t)FLAGCX_DEVICE_CTA_COUNT)
      FLAGCX_DEVICE_TRAP();
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    // quiet publishes this channel's tickets. It cannot establish a
    // network fence for transfers issued by other participants.
    if (fence != flagcxDevNetFenceLevel::Relaxed)
      FLAGCX_DEVICE_TRAP();
    dushmemChannelArrive(_coop, _counter, _channel, _myPE, _base, _stride,
                         _nPes);
    dushmemChannelWait(_coop, _counter, _epoch, _channel, _base, _stride,
                       _nPes);
  }
};

// ---- Barrier<DushmemBackend, flagcxTeamTagWorld, Coop> ----
template <typename Coop>
struct Barrier<DushmemBackend, flagcxTeamTagWorld, Coop> {
  using Comm = CommTraits<DushmemBackend>::Comm;
  using Team = CommTraits<DushmemBackend>::Team;
  using Net = CommTraits<DushmemBackend>::Net;
  using Multimem = CommTraits<DushmemBackend>::Multimem;

  Coop _coop;
  uint64_t *_counter;
  uint64_t *_epoch;
  uint32_t _channel;
  int _myPE, _base, _stride, _nPes;

  FLAGCX_DEVICE_INLINE_FUNC Barrier()
      : _coop(), _counter(nullptr), _epoch(nullptr), _channel(0), _myPE(0),
        _base(0), _stride(1), _nPes(1) {}

  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, flagcxTeamTagWorld, const Net &net, const Comm &dc,
          uint32_t index, bool multimem, int nInterPeers)
      : _coop(coop),
        _counter(dushmemBarrierGroup(dc.gridSyncState, dc.nRanks, 2)),
        _epoch(_counter + (size_t)dc.nRanks * FLAGCX_DEVICE_CTA_COUNT),
        _channel(index), _myPE(dc.rank), _base(0), _stride(1),
        _nPes(dc.nRanks) {
    // DevComm allocates CTA_COUNT channels; a larger index would alias
    // channel 0. Trap instead of reusing another channel's counters.
    if (_channel >= (uint32_t)FLAGCX_DEVICE_CTA_COUNT)
      FLAGCX_DEVICE_TRAP();
  }

  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, flagcxTeamTagIntra, const Net &, const Comm &dc,
          uint32_t index, bool, int)
      : _coop(coop),
        _counter(dushmemBarrierGroup(dc.gridSyncState, dc.nRanks, 0)),
        _epoch(_counter + (size_t)dc.nRanks * FLAGCX_DEVICE_CTA_COUNT),
        _channel(index), _myPE(dc.rank), _base(dc.rank - dc.intraRank),
        _stride(1), _nPes(dc.intraSize) {
    // DevComm allocates CTA_COUNT channels; a larger index would alias
    // channel 0. Trap instead of reusing another channel's counters.
    if (_channel >= (uint32_t)FLAGCX_DEVICE_CTA_COUNT)
      FLAGCX_DEVICE_TRAP();
  }

  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, flagcxTeamTagInter, const Net &net, const Comm &dc,
          uint32_t index, bool, int nInterPeers)
      : _coop(coop),
        _counter(dushmemBarrierGroup(dc.gridSyncState, dc.nRanks, 1)),
        _epoch(_counter + (size_t)dc.nRanks * FLAGCX_DEVICE_CTA_COUNT),
        _channel(index), _myPE(dc.rank),
        _base(dc.intraSize > 0 ? dc.rank % dc.intraSize : -1),
        _stride(dc.intraSize),
        _nPes((dc.intraSize > 0) ? dc.nRanks / dc.intraSize : 0) {
    if (_nPes <= 0 || dc.nRanks % dc.intraSize != 0 || dc.rank < 0 ||
        dc.rank >= dc.nRanks)
      FLAGCX_DEVICE_TRAP();
    // DevComm allocates CTA_COUNT channels; a larger index would alias
    // channel 0. Trap instead of reusing another channel's counters.
    if (_channel >= (uint32_t)FLAGCX_DEVICE_CTA_COUNT)
      FLAGCX_DEVICE_TRAP();
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    // quiet publishes this channel's tickets. It cannot establish a
    // network fence for transfers issued by other participants.
    if (fence != flagcxDevNetFenceLevel::Relaxed)
      FLAGCX_DEVICE_TRAP();
    dushmemChannelArrive(_coop, _counter, _channel, _myPE, _base, _stride,
                         _nPes);
    dushmemChannelWait(_coop, _counter, _epoch, _channel, _base, _stride,
                       _nPes);
  }
};

#endif // FLAGCX_DUSHMEM_COMM_TRAITS_H_
