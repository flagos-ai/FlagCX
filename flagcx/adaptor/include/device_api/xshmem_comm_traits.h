#ifndef FLAGCX_XSHMEM_COMM_TRAITS_H_
#define FLAGCX_XSHMEM_COMM_TRAITS_H_

#include "flagcx_kernel_core.h"
#include "xshmem_state_layout.h"
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "xshmem/xshmem.h"
#include "xshmem/xshmemx.h"

#if defined(__xpu__)
#include "xpu/kernel/xtdk.h"
// assert_device (xpu3) lives in xtdk_io.h, which xtdk.h does not pull in on
// the __xpu__ path.
#include "xpu/kernel/xtdk_io.h"
#else
// Some xccl releases keep device comparison/signal constants out of their
// host-facing header. Their values are irrelevant to the no-op host shims.
#ifndef XSHMEM_CMP_GE
#define XSHMEM_CMP_GE 0
#endif
#ifndef XSHMEM_SIGNAL_ADD
#define XSHMEM_SIGNAL_ADD 0
#endif
#ifndef XSHMEM_SIGNAL_SET
#define XSHMEM_SIGNAL_SET 0
#endif
#endif

// xccl exposes several XSHMEM operations only to the XPU device pass. Keep
// those names out of host template parsing, just as nvshmem_comm_traits.h does
// for NVSHMEM's device-only entry points. Host versions are compile-time shims;
// Device API methods are never executed by host code.
namespace flagcxXshmemDevice {
#if defined(__xpu__)
FLAGCX_DEVICE_INLINE_FUNC float *localScratch() {
  return (float *)get_xshmemi_local_buf();
}
FLAGCX_DEVICE_INLINE_FUNC int localScratchBytes() {
  return XSHMEMI_LOCAL_BUF_LEN;
}
FLAGCX_DEVICE_INLINE_FUNC int myPe() { return xshmem_my_pe(); }
// xccl exposes no xshmem_ptr, but its own put/signal paths translate a
// symmetric address the same way nvshmem_ptr does, so do it here:
//   remote = peer_heap_base_remote_p2p[pe] + (ptr - heap_base)
// The result is WRITE-ONLY. kl3 has no C2C read (xshmemi_get* traps), so the
// returned pointer must never be dereferenced for a load.
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR void *
peerWritePtr(FLAGCX_DEVICE_GLOBAL_PTR void *ptr, int pe) {
  // No null check on the state: it is a __shared_ptr__ into the kernel's own
  // shared allocation, and XSHMEM_DEVICE_INIT usually places it at shared
  // offset 0 -- i.e. a valid state compares equal to nullptr. xshmem's own
  // device code never tests it either; XSHMEM_DEVICE_INIT is the contract.
  __shared_ptr__ xshmemi_device_host_state_t *state =
      get_xshmemi_device_state();
  if (ptr == nullptr || pe < 0 || pe >= xshmem_n_pes())
    return nullptr;
  FLAGCX_DEVICE_GLOBAL_PTR char *heapBase =
      (FLAGCX_DEVICE_GLOBAL_PTR char *)state->heap_base;
  if (pe == state->my_pe)
    return ptr;
  FLAGCX_DEVICE_GLOBAL_PTR char *peerBase = nullptr;
  if (!state->peer_heap_base_remote_p2p || !heapBase)
    return nullptr;
  GM2LM((FLAGCX_DEVICE_GLOBAL_PTR char *)state->peer_heap_base_remote_p2p +
            uint64_t(pe) * sizeof(peerBase),
        &peerBase, sizeof(peerBase));
  if (peerBase == nullptr)
    return nullptr;
  const auto offset = (FLAGCX_DEVICE_GLOBAL_PTR char *)ptr - heapBase;
  return peerBase + offset;
}
FLAGCX_DEVICE_INLINE_FUNC void threadFence() { mfence(); }
// xshmemi_quiet<SCOPE> brackets its fence with xshmemi_threadgroup_sync<SCOPE>,
// so the scope must match the set of cores that actually reach the call. The
// CLUSTER form is a sync_cluster(): calling it from a single core while the
// other cores of the cluster wait on a different barrier deadlocks. Keep both
// forms and let each call site pick by its cooperative scope.
FLAGCX_DEVICE_INLINE_FUNC void quietCluster(int pe) {
  xshmemi_quiet<XSHMEMI_THREADGROUP_CLUSTER>(pe);
}
FLAGCX_DEVICE_INLINE_FUNC void quietCore(int pe) {
  xshmemi_quiet<XSHMEMI_THREADGROUP_CORE>(pe);
}
FLAGCX_DEVICE_INLINE_FUNC void quiet(int pe) { quietCluster(pe); }
FLAGCX_DEVICE_INLINE_FUNC void signalOp(FLAGCX_DEVICE_GLOBAL_PTR uint64_t *addr,
                                        uint64_t value, int op, int pe) {
  xshmemx_signal_op(addr, value, op, pe);
}
FLAGCX_DEVICE_INLINE_FUNC void
waitUntil(FLAGCX_DEVICE_GLOBAL_PTR uint64_t *addr, int cmp, uint64_t value) {
  xshmem_signal_wait_until(addr, cmp, value);
}
FLAGCX_DEVICE_INLINE_FUNC void fence() { xshmem_fence(); }
FLAGCX_DEVICE_INLINE_FUNC void barrierAll() { xshmem_barrier_all(); }
FLAGCX_DEVICE_INLINE_FUNC void
putFloatCluster(FLAGCX_DEVICE_GLOBAL_PTR float *dst,
                FLAGCX_DEVICE_GLOBAL_PTR float *src, size_t count, int pe) {
  xshmemx_float_put_nbi_cluster(dst, src, count, pe);
}
// Byte offset of `ptr` within the symmetric heap. The cluster put above
// translates the destination through a 32-bit symmetric offset on P800, so a
// destination at or beyond 2 GiB wraps and faults / drops data. Used by put()
// to fall back to the store-based (64-bit peer pointer) path.
FLAGCX_DEVICE_INLINE_FUNC uint64_t
symmetricOffset(FLAGCX_DEVICE_GLOBAL_PTR void *ptr) {
  __shared_ptr__ xshmemi_device_host_state_t *state =
      get_xshmemi_device_state();
  return (uint64_t)((FLAGCX_DEVICE_GLOBAL_PTR char *)ptr -
                    (FLAGCX_DEVICE_GLOBAL_PTR char *)state->heap_base);
}
#else
FLAGCX_DEVICE_INLINE_FUNC float *localScratch() { return nullptr; }
FLAGCX_DEVICE_INLINE_FUNC int localScratchBytes() { return 0; }
FLAGCX_DEVICE_INLINE_FUNC int myPe() { return 0; }
FLAGCX_DEVICE_INLINE_FUNC void *peerWritePtr(void *, int) { return nullptr; }
FLAGCX_DEVICE_INLINE_FUNC void threadFence() {}
FLAGCX_DEVICE_INLINE_FUNC void quietCluster(int) {}
FLAGCX_DEVICE_INLINE_FUNC void quietCore(int) {}
FLAGCX_DEVICE_INLINE_FUNC void quiet(int) {}
FLAGCX_DEVICE_INLINE_FUNC void signalOp(uint64_t *, uint64_t, int, int) {}
FLAGCX_DEVICE_INLINE_FUNC void waitUntil(uint64_t *, int, uint64_t) {}
FLAGCX_DEVICE_INLINE_FUNC void fence() {}
FLAGCX_DEVICE_INLINE_FUNC void barrierAll() {}
FLAGCX_DEVICE_INLINE_FUNC void putFloatCluster(float *, float *, size_t, int) {}
FLAGCX_DEVICE_INLINE_FUNC uint64_t symmetricOffset(void *) { return 0; }
#endif

// A partial multi-core group cannot rendezvous on P800. Check the
// mapping before even the first store, not just at the subsequent quiet.
template <typename Coop>
FLAGCX_DEVICE_INLINE_FUNC bool usesCluster(Coop coop) {
  const int size = coop.size();
  const int rank = coop.threadRank();
  if (size == FLAGCX_BLOCK_DIM_X && rank == FLAGCX_THREAD_IDX_X)
    return true;
  if (size != 1 || rank != 0)
    __builtin_trap();
  return false;
}

template <typename Coop>
FLAGCX_DEVICE_INLINE_FUNC void quietForCoop(Coop coop, int pe) {
  if (usesCluster(coop))
    quietCluster(pe);
  else
    quietCore(pe);
}
} // namespace flagcxXshmemDevice

// A signal/counter word in the symmetric heap. P800 has no atomic on global
// memory and none is emulated here: every word below is single-writer by
// construction (see xshmem_state_layout.h), so a plain volatile access is both
// correct and the only thing the hardware offers.
typedef volatile FLAGCX_DEVICE_GLOBAL_PTR uint64_t XshmemGMWord;

struct XshmemBackend {};

template <>
struct CommTraits<XshmemBackend> {
  using Intrin = PlatformTraits<KunlunxinPlatform>::Intrin;
  using Atomic = PlatformTraits<KunlunxinPlatform>::Atomic;
  using CoopOps = PlatformTraits<KunlunxinPlatform>::CoopOps;
  using Clock = PlatformTraits<KunlunxinPlatform>::Clock;

  // ---- Multimem ----
  struct Multimem {
    void *mcBasePtr;
  };

  // ---- Team ----
  // XSHMEM has no team objects; PE ids equal global ranks.
  struct Team {
    int nRanks, rank, stride;
  };

  // ---- Local scratch (per-core LM staging buffer) ----
  static FLAGCX_DEVICE_INLINE_FUNC float *localScratch() {
    return flagcxXshmemDevice::localScratch();
  }
  static FLAGCX_DEVICE_INLINE_FUNC int localScratchBytes() {
    return flagcxXshmemDevice::localScratchBytes();
  }

  // ---- Window ----
  struct Window {
    FLAGCX_DEVICE_GLOBAL_PTR void *symBase;
    uint64_t allocSize;
    FLAGCX_DEVICE_GLOBAL_PTR void *rawPtr;
    FLAGCX_DEVICE_GLOBAL_PTR int *intraPeMap;
    int intraRank;
    int intraSize;

    FLAGCX_DEVICE_INLINE_FUNC bool validRange(size_t offset, size_t bytes,
                                              int) const {
      return symBase && flagcxValidRange(offset, bytes, allocSize);
    }

    // Local and peer heaps are word aligned. Compute the low bits from
    // the local symmetric address before peer translation, even for a
    // view beginning inside an allocation. XPU cannot cast GM to uintptr_t.
    FLAGCX_DEVICE_INLINE_FUNC bool isAligned(size_t offset,
                                             size_t alignment) const {
      const uint64_t mask = alignment - 1;
      return symBase &&
             ((flagcxXshmemDevice::symmetricOffset(symBase) + offset) & mask) ==
                 0;
    }

    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR void *
    getLocalPointer(size_t offset) const {
      if (!rawPtr || offset >= allocSize)
        return nullptr;
      return (FLAGCX_DEVICE_GLOBAL_PTR char *)rawPtr + offset;
    }

    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR void *
    getPeerPointer(size_t offset, const Team &team, int peer,
                   flagcxDeviceMemoryAccessIntent_t intent) const {
      if (!flagcxValidTeamPeer(team, peer) || !flagcxValidAccessIntent(intent))
        return nullptr;
      if (team.nRanks == intraSize && team.rank == intraRank &&
          team.stride == 1)
        return this->getIntraPointer(offset, peer, intent);
      return this->mappedPointer(
          offset, flagcxResolvePeer(team, peer, flagcxXshmemDevice::myPe()),
          intent);
    }

    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR void *
    getIntraPointer(size_t offset, int peer,
                    flagcxDeviceMemoryAccessIntent_t intent) const {
      if (!flagcxValidAccessIntent(intent) || !intraPeMap || peer < 0 ||
          peer >= intraSize)
        return nullptr;
      return this->mappedPointer(offset, intraPeMap[peer], intent);
    }

    // The legacy no-intent API requires RW, which C2C cannot provide.
    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR void *
    getPeerPointer(size_t, const Team &, int) const {
#if defined(__xpu__)
      assert_device(false && "P800 C2C has no read-write peer mapping");
#endif
      return nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR void *
    getIntraPointer(size_t offset, int peer) const {
      return this->getPeerPointer(offset, Team{intraSize, intraRank, 1}, peer);
    }

    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR void *
    mappedPointer(size_t offset, int pe,
                  flagcxDeviceMemoryAccessIntent_t intent) const {
      if (pe < 0 || !this->validRange(offset, 1, 0))
        return nullptr;
      auto ptr = (FLAGCX_DEVICE_GLOBAL_PTR char *)symBase + offset;
      if (intent == flagcxDeviceMemoryAccessIntentWriteOnly)
        return flagcxXshmemDevice::peerWritePtr(ptr, pe);
      if (intent == flagcxDeviceMemoryAccessIntentReadOnly &&
          pe == flagcxXshmemDevice::myPe())
        return ptr;
      return nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR void *
    getMulticastPointer(size_t, const Multimem &) const {
      return nullptr;
    }
    FLAGCX_HOST_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR void *
    getRawPtr() const {
      return rawPtr;
    }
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
    FLAGCX_DEVICE_GLOBAL_PTR int *intraPeMap;
    xshmem_team_t intraTeam;
    xshmem_team_t interTeam;
    xshmem_team_t worldTeam;

    FLAGCX_DEVICE_GLOBAL_PTR uint64_t *signalBuffer;
    int signalCount;
    FLAGCX_DEVICE_GLOBAL_PTR uint64_t *counterBuffer;
    int counterCount;
    FLAGCX_DEVICE_GLOBAL_PTR uint64_t *shadowBuffer;

    FLAGCX_DEVICE_GLOBAL_PTR uint64_t *gridSyncState;

    FLAGCX_DEVICE_GLOBAL_PTR void *devStateHandle;

    FLAGCX_DEVICE_GLOBAL_PTR uint64_t *scratchBuffer;
    uint64_t scratchBytes;

    FLAGCX_DEVICE_INLINE_FUNC int getIntraRank() const { return intraRank; }
    FLAGCX_DEVICE_INLINE_FUNC int getIntraSize() const { return intraSize; }
    FLAGCX_DEVICE_INLINE_FUNC int getRank() const { return rank; }
    FLAGCX_DEVICE_INLINE_FUNC int getSize() const { return nRanks; }
    FLAGCX_DEVICE_INLINE_FUNC void *getFifoBuffer(int) const { return nullptr; }

    // Window over the symmetric scratch, so the regular put path can target it
    // exactly like an application-registered buffer.
    FLAGCX_DEVICE_INLINE_FUNC Window getScratchWindow() const {
      Window w;
      w.symBase = scratchBuffer;
      w.allocSize = scratchBytes;
      w.rawPtr = scratchBuffer;
      w.intraPeMap = intraPeMap;
      w.intraRank = intraRank;
      w.intraSize = intraSize;
      return w;
    }
    FLAGCX_DEVICE_INLINE_FUNC Multimem getMulticastHandle() const {
      Multimem mm;
      mm.mcBasePtr = nullptr;
      return mm;
    }

    FLAGCX_DEVICE_INLINE_FUNC bool p2pSignalSupport(int localPeer) const {
      // this-> : xpu-clang drops the const qualifier on member calls from a
      // const member of a class nested in an explicit specialization.
      return this->getSignalPeerPtr(localPeer) != nullptr;
    }
    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR uint64_t *
    getSignalPeerPtr(int localPeer) const {
      int worldPeer = intraPeMap[localPeer];
      return (FLAGCX_DEVICE_GLOBAL_PTR uint64_t *)
          flagcxXshmemDevice::peerWritePtr(signalBuffer, worldPeer);
    }
    FLAGCX_DEVICE_INLINE_FUNC bool usesDirectP2pSignals() const {
      return false;
    }
    FLAGCX_DEVICE_INLINE_FUNC bool isOneSidedTransportReady() const {
      return true;
    }
    // A "direct" counter update is a read-modify-write on a global-memory word,
    // which P800 cannot do atomically. Counter increments must go through the
    // Net local-action path, where the word has exactly one writer.
    FLAGCX_DEVICE_INLINE_FUNC bool supportsDirectCounterAccess() const {
      return false;
    }

    template <typename DI>
    static FLAGCX_HOST_DEVICE_INLINE_FUNC void
    populateFromInternal(Comm &dc, const DI &di) {
      // Only scalar baseline fields are copied here; signal/counter/shadow
      // buffers and the device state handle are filled in by the host launcher
      // (they live in address-space 1 on the xpu3 device pass and cannot be
      // assigned from plain host pointers inside this header). This keeps the
      // function parseable by both the host pass and the xpu3 device pass.
      dc.rank = di.rank;
      dc.nRanks = di.nRanks;
      dc.intraRank = di.intraRank;
      dc.intraSize = di.intraSize;
      dc.intraPeMap = nullptr;
      dc.intraTeam = XSHMEM_TEAM_INVALID;
      dc.interTeam = XSHMEM_TEAM_INVALID;
      dc.worldTeam = XSHMEM_TEAM_WORLD;
      dc.signalBuffer = nullptr;
      dc.signalCount = 0;
      dc.counterBuffer = nullptr;
      dc.counterCount = 0;
      dc.shadowBuffer = nullptr;
      dc.gridSyncState = nullptr;
      dc.devStateHandle = nullptr;
      dc.scratchBuffer = nullptr;
      dc.scratchBytes = 0;
    }
  };

  // ---- Coop types: supplied by the XPU platform layer ----
  using CoopBlock = typename PlatformTraits<KunlunxinPlatform>::CoopBlock;
  template <int N>
  using CoopTile =
      typename PlatformTraits<KunlunxinPlatform>::template CoopTile<N>;
  using CoopThread = typename PlatformTraits<KunlunxinPlatform>::CoopThread;
  using CoopWarp = typename PlatformTraits<KunlunxinPlatform>::CoopWarp;
  using CoopTileSpan = typename PlatformTraits<KunlunxinPlatform>::CoopTileSpan;
  using CoopLanes = typename PlatformTraits<KunlunxinPlatform>::CoopLanes;
  using CoopAny = typename PlatformTraits<KunlunxinPlatform>::CoopAny;

  // ---- Barrier handles ----
  struct IntraBarrierHandle {
    int nBarriers;
  };
  struct InterBarrierHandle {
    int placeholder;
  };

  // ---- DescriptorSmem: empty for XSHMEM ----
  struct DescriptorSmem {};

  // ---- Barrier alias ----
  template <typename Tag, typename Coop>
  using Barrier = ::Barrier<XshmemBackend, Tag, Coop>;

  // ---- Net ----
  struct Net {
    using Completion = PutCompletion<CompletionMechanism::SingleWriter,
                                     CompletionMechanism::SingleWriter, false>;
    friend struct flagcxPutActions;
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

    FLAGCX_DEVICE_INLINE_FUNC bool supportsGet(const Team &team,
                                               int peer) const {
      return this->isValid() && resolvePE(_dc, team, peer) == _dc.rank;
    }

    FLAGCX_DEVICE_INLINE_FUNC bool canSignal(int) const {
      return this->isValid() && _dc.isOneSidedTransportReady();
    }

    FLAGCX_DEVICE_INLINE_FUNC bool isValid() const {
      if (_dc.signalCount > 0 && _dc.signalBuffer == nullptr)
        return false;
      if (_dc.counterCount > 0 && _dc.counterBuffer == nullptr)
        return false;
      if (_dc.signalCount > 0 && _dc.shadowBuffer == nullptr)
        return false;
      return _dc.devStateHandle != nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC int getContextId() const { return _contextId; }

    // The "signal pointer" is this PE's own receive slot. Passing it to
    // xshmemx_signal_op makes the peer's slot at the same symmetric offset the
    // write target, which is exactly the per-source slot this PE owns there.
    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR uint64_t *
    getSignalPtr(flagcxDevSignal_t signalId) const {
      return &_dc.signalBuffer[this->signalBase(signalId) + _dc.rank];
    }

    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR uint64_t *
    getPeerSignalPtr(int, flagcxDevSignal_t) const {
      return nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR uint64_t *
    getCounterPtr(flagcxDevCounter_t counterId) const {
      return &_dc.counterBuffer[this->counterBase(counterId) + _dc.rank];
    }

    // ---- Helper: resolve PE from team + peer index ----
    static FLAGCX_DEVICE_INLINE_FUNC int resolvePE(const Comm &dc, Team team,
                                                   int peer) {
      if (!flagcxValidTeamPeer(team, peer))
        return -1;
      if (dc.intraPeMap != nullptr && team.nRanks == dc.intraSize &&
          team.rank == dc.intraRank && team.stride == 1)
        return dc.intraPeMap[peer];
      return flagcxResolvePeer(team, peer, dc.rank, dc.nRanks);
    }

    // ---- One-sided: put ----
    template <typename RA, typename LA, typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void completePut(int pe, RA ra, LA la,
                                               Coop coop) const {
      flagcxXshmemDevice::threadFence();
      coop.sync();
      // A full block must drain stores from every participating core.
      flagcxXshmemDevice::quietForCoop(coop, pe);
      if (coop.threadRank() == 0) {
        applyPutActions(*this, pe, ra, la);
      }
      coop.sync();
    }

    template <typename RA, typename LA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_FUNC void
    put(Team team, int peer, Window dst, size_t dstOff, Window src,
        size_t srcOff, size_t bytes, RA ra, LA la, Coop coop, Desc desc,
        flagcxDeviceScope_t ar, flagcxDeviceScope_t es) const {
      (void)desc;
      (void)ar;
      (void)es;
      // Two transports are available. XSHMEM's aligned put is a *cluster
      // collective*. The peer mapping permits single-core stores too, but
      // the completion path still needs a supported rendezvous scope.
      const bool cluster = flagcxXshmemDevice::usesCluster(coop);
      const int pe = resolvePE(_dc, team, peer);
      if (pe < 0 || pe >= _dc.nRanks)
        return flagcxRejectDeviceOperation();
      // Empty transfers can designate the end of either view. They still
      // order earlier writes and publish actions, without forming pointers.
      if (bytes == 0) {
        if (!src.validRange(srcOff, 0, 0) || !dst.validRange(dstOff, 0, 0))
          return flagcxRejectDeviceOperation();
        return completePut(pe, ra, la, coop);
      }
      const bool aligned = bytes % sizeof(uint32_t) == 0 &&
                           dst.isAligned(dstOff, alignof(uint32_t)) &&
                           src.isAligned(srcOff, alignof(uint32_t));
      // P800's cluster put translates the destination through a 32-bit
      // symmetric offset, so a destination at or beyond 2 GiB wraps and faults
      // / drops data. Fall back to the store-based path (64-bit peer pointers).
      const uint64_t limit = 0x80000000ULL;
      const uint64_t start =
          aligned && cluster
              ? flagcxXshmemDevice::symmetricOffset(
                    (FLAGCX_DEVICE_GLOBAL_PTR char *)dst.symBase + dstOff)
              : 0;
      bool overSym32 = start >= limit || bytes > limit - start;
      if (!aligned || overSym32 || !cluster) {
        FLAGCX_DEVICE_GLOBAL_PTR char *remote =
            (FLAGCX_DEVICE_GLOBAL_PTR char *)dst.getPeerPointer(
                dstOff, team, peer, flagcxDeviceMemoryAccessIntentWriteOnly);
        FLAGCX_DEVICE_GLOBAL_PTR char *local =
            (FLAGCX_DEVICE_GLOBAL_PTR char *)src.getLocalPointer(srcOff);
        if (remote == nullptr || local == nullptr) {
          if (coop.threadRank() == 0)
            __builtin_trap();
          return;
        }
        if (aligned) {
          FLAGCX_DEVICE_GLOBAL_PTR uint32_t *rw =
              (FLAGCX_DEVICE_GLOBAL_PTR uint32_t *)remote;
          FLAGCX_DEVICE_GLOBAL_PTR uint32_t *lw =
              (FLAGCX_DEVICE_GLOBAL_PTR uint32_t *)local;
          for (size_t i = (size_t)coop.threadRank(); i < bytes / 4;
               i += (size_t)coop.size())
            rw[i] = lw[i];
        } else {
          Intrin::coopCopyUnaligned(remote, local, bytes, coop.threadRank(),
                                    coop.size());
        }
        return completePut(pe, ra, la, coop);
      }

      // The installed aligned put is a cluster collective.
      coop.sync();
      this->putImpl(
          _dc,
          (FLAGCX_DEVICE_GLOBAL_PTR float *)((FLAGCX_DEVICE_GLOBAL_PTR char *)
                                                 dst.symBase +
                                             dstOff),
          (FLAGCX_DEVICE_GLOBAL_PTR float *)((FLAGCX_DEVICE_GLOBAL_PTR char *)
                                                 src.rawPtr +
                                             srcOff),
          bytes, pe, ra, la);
      coop.sync();
    }

    // ---- One-sided: putValue ----
    template <typename T, typename RA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_FUNC void
    putValue(Team team, int peer, Window dst, size_t dstOff, T value, RA ra,
             Coop coop, Desc, flagcxDeviceScope_t, flagcxDeviceScope_t) const {
      if (!dst.isAligned(dstOff, alignof(T)))
        return flagcxRejectDeviceOperation();
      coop.sync();
      FLAGCX_DEVICE_GLOBAL_PTR T *remote =
          (FLAGCX_DEVICE_GLOBAL_PTR T *)dst.getPeerPointer(
              dstOff, team, peer, flagcxDeviceMemoryAccessIntentWriteOnly);
      int pe = resolvePE(_dc, team, peer);
      if (remote != nullptr) {
        if (coop.threadRank() == 0) {
          *remote = value;
          flagcxXshmemDevice::threadFence();
        }
      } else if (!putValueSignal(
                     dst, dstOff, value, pe, coop,
                     std::integral_constant<bool,
                                            sizeof(T) == sizeof(uint64_t)>())) {
        return;
      }
      coop.sync();
      flagcxXshmemDevice::quietForCoop(coop, pe);
      if (coop.threadRank() == 0) {
        this->publishSignal(pe, ra);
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
      const int pe = resolvePE(_dc, team, peer);
      if (pe < 0 || pe >= _dc.nRanks)
        return flagcxRejectDeviceOperation();
      coop.sync();
      if (coop.threadRank() == 0) {
        this->publishSignal(pe, ra);
      }
      coop.sync();
    }

    // ---- Ordering: flush ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    flush(Coop coop, flagcxDeviceMemoryOrder_t order) const {
      if (order == flagcxDeviceMemoryOrderAcqRel) {
        coop.sync();
        for (int pe = 0; pe < _dc.nRanks; ++pe)
          flagcxXshmemDevice::quietForCoop(coop, pe);
        coop.sync();
      } else {
        flagcxXshmemDevice::fence();
      }
    }

    // ---- Wait: waitSignal ----
    // A signal is the sum of its per-source slots, so xshmem_signal_wait_until
    // (single address) cannot express the condition; spin on the aggregate.
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignal(Coop coop, flagcxDevNetSignal_t signalId, uint64_t least,
               int bits, flagcxDeviceMemoryOrder_t order) const {
      (void)bits;
      (void)order;
      coop.sync();
      if (coop.threadRank() == 0)
        this->spinSignal(signalId, least);
      coop.sync();
    }

    // ---- Wait: waitSignalMeetShadow ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignalMeetShadow(Coop coop, flagcxDevSignal_t signalId, int bits,
                         flagcxDeviceMemoryOrder_t order) const {
      (void)bits;
      (void)order;
      coop.sync();
      if (coop.threadRank() == 0)
        this->spinSignal(signalId,
                         *(XshmemGMWord *)this->getSignalShadowPtr(signalId));
      coop.sync();
    }

    // ---- Wait: waitSignalFollowShadow ----
    template <typename Coop, typename Uint>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignalFollowShadow(Coop coop, flagcxDevSignal_t signalId,
                           Uint leastDelta, Uint *before, Uint *delta, int bits,
                           flagcxDeviceMemoryOrder_t order) const {
      (void)bits;
      (void)order;
      coop.sync();
      if (coop.threadRank() == 0) {
        uint64_t shadow = *(XshmemGMWord *)this->getSignalShadowPtr(signalId);
        uint64_t current =
            this->spinSignal(signalId, shadow + (uint64_t)leastDelta);
        if (before)
          *before = (Uint)shadow;
        if (delta)
          *delta = (Uint)(current - shadow);
      }
      coop.sync();
    }

    // ---- Shadow access ----
    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR uint64_t *
    getSignalShadowPtr(flagcxDevSignal_t signalId) const {
      return &_dc.shadowBuffer[this->shadowIndex(signalId)];
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    increaseSignalShadow(flagcxDevSignal_t signalId, uint64_t delta) const {
      XshmemGMWord *shadow = (XshmemGMWord *)this->getSignalShadowPtr(signalId);
      *shadow = *shadow + delta;
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t readSignal(
        flagcxDevSignal_t signalId, int, flagcxDeviceMemoryOrder_t) const {
      return this->sumSignal(signalId);
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    resetSignal(flagcxDevSignal_t signalId) const {
      *(XshmemGMWord *)this->getSignalResetBaselinePtr(signalId) =
          this->sumSignalRemote(signalId);
      *(XshmemGMWord *)this->getSignalLocalPtr(signalId) = (uint64_t)0;
      *(XshmemGMWord *)this->getSignalShadowPtr(signalId) = (uint64_t)0;
      flagcxXshmemDevice::threadFence();
    }

    // ---- Local signal write ----
    // Only the local-action slot is writable: the per-source slots belong to
    // their senders, so an absolute value can only be published locally.
    FLAGCX_DEVICE_INLINE_FUNC void setSignal(flagcxDevSignal_t signalId,
                                             uint64_t value) const {
      *(XshmemGMWord *)this->getSignalLocalPtr(signalId) = value;
    }

    // ---- Counter interfaces ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitCounter(Coop coop, flagcxDevCounter_t counterId, uint64_t least, int,
                flagcxDeviceMemoryOrder_t order) const {
      (void)order;
      coop.sync();
      if (coop.threadRank() == 0) {
        int iter = 0;
        while (this->sumCounter(counterId) < least)
          Intrin::spinBackoff(iter++);
      }
      coop.sync();
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t readCounter(
        flagcxDevCounter_t counterId, int, flagcxDeviceMemoryOrder_t) const {
      return this->sumCounter(counterId);
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    resetCounter(flagcxDevCounter_t counterId) const {
      *(XshmemGMWord *)this->getCounterResetBaselinePtr(counterId) =
          this->sumCounterRemote(counterId);
      *(XshmemGMWord *)this->getCounterLocalPtr(counterId) = (uint64_t)0;
      flagcxXshmemDevice::threadFence();
    }

    // ---- Collective: barrierAll ----
    FLAGCX_DEVICE_INLINE_FUNC void barrierAll() const {
      flagcxXshmemDevice::barrierAll();
    }

    // ---- Two-sided: send/recv/term/wait ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t send(Coop, Window, size_t, size_t,
                                                  flagcxDataType_t, int) const {
      return flagcxNotSupported;
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t recv(Coop, Window, size_t, size_t,
                                                  flagcxDataType_t, int) const {
      return flagcxNotSupported;
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t term(Coop) const {
      return flagcxNotSupported;
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t wait(Coop) const {
      return flagcxNotSupported;
    }

    // ---- One-sided: get ----
    // XCCL's installed XSHMEM versions do not expose one stable collective-get
    // spelling, and this transport cannot read a remote peer through a direct
    // pointer. Keep the explicit read-only lookup so this Net boundary reports
    // the unsupported operation instead of misusing a write-only mapping.
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void get(Team team, int peer, Window src,
                                       size_t srcOff, Window dst, size_t dstOff,
                                       size_t bytes, Coop coop) const {
      // An empty self read can begin one past either view. Keep the
      // rendezvous and fence, but do not request a dereferenceable byte.
      if (!bytes &&
          (!this->supportsGet(team, peer) || !src.validRange(srcOff, 0, 0) ||
           !dst.validRange(dstOff, 0, 0)))
        return flagcxRejectDeviceOperation();
      coop.sync();
      if (bytes) {
        FLAGCX_DEVICE_GLOBAL_PTR char *remote =
            (FLAGCX_DEVICE_GLOBAL_PTR char *)src.getPeerPointer(
                srcOff, team, peer, flagcxDeviceMemoryAccessIntentReadOnly);
        FLAGCX_DEVICE_GLOBAL_PTR char *local =
            (FLAGCX_DEVICE_GLOBAL_PTR char *)dst.getLocalPointer(dstOff);
        if (remote == nullptr || local == nullptr) {
          if (coop.threadRank() == 0)
            __builtin_trap();
          return;
        }
        Intrin::coopCopyUnaligned(local, remote, bytes, coop.threadRank(),
                                  coop.size());
      }
      flagcxXshmemDevice::threadFence();
      coop.sync();
    }

  private:
    template <typename T, typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC bool putValueSignal(Window dst, size_t dstOff,
                                                  T value, int pe, Coop coop,
                                                  std::true_type) const {
      if (coop.threadRank() == 0) {
        union {
          T value;
          uint64_t bits;
        } encoded;
        encoded.value = value;
        flagcxXshmemDevice::signalOp(
            (FLAGCX_DEVICE_GLOBAL_PTR uint64_t
                 *)((FLAGCX_DEVICE_GLOBAL_PTR char *)dst.symBase + dstOff),
            encoded.bits, XSHMEM_SIGNAL_SET, pe);
      }
      return true;
    }

    template <typename T, typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC bool
    putValueSignal(Window, size_t, T, int, Coop coop, std::false_type) const {
      if (coop.threadRank() == 0)
        __builtin_trap();
      return false;
    }

    // Base word index of the fan-out block owned by one (context, signal).
    // Layout is described in xshmem_state_layout.h.
    FLAGCX_DEVICE_INLINE_FUNC int signalBase(flagcxDevSignal_t signalId) const {
      return (_contextId * _dc.signalCount + (int)signalId) *
             FLAGCX_XSHMEM_SIGNAL_SLOTS(_dc.nRanks);
    }

    FLAGCX_DEVICE_INLINE_FUNC int
    counterBase(flagcxDevCounter_t counterId) const {
      return (_contextId * _dc.counterCount + (int)counterId) *
             FLAGCX_XSHMEM_SIGNAL_SLOTS(_dc.nRanks);
    }

    // The shadow buffer is local and holds one aggregate per (context, signal),
    // so it keeps the original flat indexing.
    FLAGCX_DEVICE_INLINE_FUNC int
    shadowIndex(flagcxDevSignal_t signalId) const {
      return _contextId * _dc.signalCount + (int)signalId;
    }

    // Ticket this PE has already sent to `dst` for one signal/counter. Written
    // only by this PE, so the plain read-add-write below has a single writer.
    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR uint64_t *
    getSignalSentPtr(flagcxDevSignal_t signalId, int dst) const {
      return &_dc.signalBuffer[this->signalBase(signalId) + _dc.nRanks + dst];
    }

    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR uint64_t *
    getCounterSentPtr(flagcxDevCounter_t counterId, int dst) const {
      return &_dc.counterBuffer[this->counterBase(counterId) + _dc.nRanks +
                                dst];
    }

    // Slot for increments published by this PE to itself. Kept apart from the
    // per-source receive slots so a self-directed remote action (peer == rank,
    // which happens in AlltoAll) cannot clobber a local action's count.
    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR uint64_t *
    getSignalLocalPtr(flagcxDevSignal_t signalId) const {
      return &_dc.signalBuffer[this->signalBase(signalId) + 2 * _dc.nRanks];
    }

    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR uint64_t *
    getCounterLocalPtr(flagcxDevCounter_t counterId) const {
      return &_dc.counterBuffer[this->counterBase(counterId) + 2 * _dc.nRanks];
    }

    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR uint64_t *
    getSignalResetBaselinePtr(flagcxDevSignal_t signalId) const {
      return &_dc.signalBuffer[this->signalBase(signalId) +
                               FLAGCX_XSHMEM_RESET_BASELINE_INDEX(_dc.nRanks)];
    }

    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR uint64_t *
    getCounterResetBaselinePtr(flagcxDevCounter_t counterId) const {
      return &_dc.counterBuffer[this->counterBase(counterId) +
                                FLAGCX_XSHMEM_RESET_BASELINE_INDEX(_dc.nRanks)];
    }

    // Remote aggregate: every source's monotonic ticket. This is the portion
    // that a receiver-side reset cannot clear at its source.
    FLAGCX_DEVICE_INLINE_FUNC uint64_t
    sumSignalRemote(flagcxDevSignal_t signalId) const {
      int base = this->signalBase(signalId);
      uint64_t total = 0;
      for (int src = 0; src < _dc.nRanks; ++src)
        total += *(XshmemGMWord *)&_dc.signalBuffer[base + src];
      return total;
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t
    sumCounterRemote(flagcxDevCounter_t counterId) const {
      int base = this->counterBase(counterId);
      uint64_t total = 0;
      for (int src = 0; src < _dc.nRanks; ++src)
        total += *(XshmemGMWord *)&_dc.counterBuffer[base + src];
      return total;
    }

    // Logical values include actions since the most recent local reset.
    // Sender-side ticket state is excluded from reset and remains monotonic.
    FLAGCX_DEVICE_INLINE_FUNC uint64_t
    sumSignal(flagcxDevSignal_t signalId) const {
      return this->sumSignalRemote(signalId) -
             *(XshmemGMWord *)this->getSignalResetBaselinePtr(signalId) +
             *(XshmemGMWord *)this->getSignalLocalPtr(signalId);
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t
    sumCounter(flagcxDevCounter_t counterId) const {
      return this->sumCounterRemote(counterId) -
             *(XshmemGMWord *)this->getCounterResetBaselinePtr(counterId) +
             *(XshmemGMWord *)this->getCounterLocalPtr(counterId);
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t spinSignal(flagcxDevSignal_t signalId,
                                                  uint64_t least) const {
      int iter = 0;
      uint64_t current = this->sumSignal(signalId);
      while (current < least) {
        Intrin::spinBackoff(iter++);
        current = this->sumSignal(signalId);
      }
      return current;
    }

    // Publish an increment of `delta` to `pe`. SET is the only signal op P800
    // implements, so send the running total this PE owes that destination.
    FLAGCX_DEVICE_INLINE_FUNC void
    sendSignalTicket(int pe, flagcxDevSignal_t signalId, uint64_t delta) const {
      XshmemGMWord *sent = (XshmemGMWord *)this->getSignalSentPtr(signalId, pe);
      uint64_t ticket = *sent + delta;
      *sent = ticket;
      flagcxXshmemDevice::signalOp(this->getSignalPtr(signalId), ticket,
                                   XSHMEM_SIGNAL_SET, pe);
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    sendCounterTicket(int pe, flagcxDevCounter_t counterId,
                      uint64_t delta) const {
      XshmemGMWord *sent =
          (XshmemGMWord *)this->getCounterSentPtr(counterId, pe);
      uint64_t ticket = *sent + delta;
      *sent = ticket;
      flagcxXshmemDevice::signalOp(this->getCounterPtr(counterId), ticket,
                                   XSHMEM_SIGNAL_SET, pe);
    }

    // ---- Cooperative data put (all cores issue one non-blocking call) ----
    static FLAGCX_DEVICE_INLINE_FUNC void
    putData(FLAGCX_DEVICE_GLOBAL_PTR float *dst,
            FLAGCX_DEVICE_GLOBAL_PTR float *src, size_t bytes, int pe) {
      flagcxXshmemDevice::putFloatCluster(dst, src, bytes / sizeof(float), pe);
    }

    // ---- put dispatch ----
    template <typename RA, typename LA>
    FLAGCX_DEVICE_INLINE_FUNC void
    putImpl(const Comm &, FLAGCX_DEVICE_GLOBAL_PTR float *dst,
            FLAGCX_DEVICE_GLOBAL_PTR float *src, size_t bytes, int pe, RA ra,
            LA la) const {
      putData(dst, src, bytes, pe);
      // Only reached from the aligned path, which is a cluster collective: the
      // whole block is here, so the cluster-scoped drain is the right one.
      flagcxXshmemDevice::quietCluster(pe);
      if (FLAGCX_THREAD_IDX_X == 0) {
        applyPutActions(*this, pe, ra, la);
      }
    }

    // Remote actions target the peer's symmetric signal/counter allocation.
    // P800 has no C2C atomic, so an increment is published as a SET of this
    // PE's private slot inside the peer (see xshmem_state_layout.h).
    FLAGCX_DEVICE_INLINE_FUNC void
    publishSignal(int pe, flagcxDevNet_SignalInc action) const {
      this->sendSignalTicket(pe, action.signal, (uint64_t)1);
    }
    FLAGCX_DEVICE_INLINE_FUNC void
    publishSignal(int pe, flagcxDevNet_SignalAdd action) const {
      this->sendSignalTicket(pe, action.signal, action.value);
    }
    FLAGCX_DEVICE_INLINE_FUNC void
    publishSignal(int pe, flagcxDevNet_CounterInc action) const {
      this->sendCounterTicket(pe, action.counter, (uint64_t)1);
    }
    template <typename Action>
    FLAGCX_DEVICE_INLINE_FUNC void publishSignal(int, Action) const {}

    // Local actions are published only after the put has completed locally.
    // They land in a slot no remote PE writes, so this PE is the sole writer.
    FLAGCX_DEVICE_INLINE_FUNC void
    localActionImpl(flagcxDevNet_SignalInc action) const {
      this->bumpLocal(this->getSignalLocalPtr(action.signal), (uint64_t)1);
    }
    FLAGCX_DEVICE_INLINE_FUNC void
    localActionImpl(flagcxDevNet_SignalAdd action) const {
      this->bumpLocal(this->getSignalLocalPtr(action.signal), action.value);
    }
    FLAGCX_DEVICE_INLINE_FUNC void completeCounter(flagcxDevCounter_t id,
                                                   uint64_t delta) const {
      this->bumpLocal(this->getCounterLocalPtr(id), delta);
    }
    template <typename Action>
    FLAGCX_DEVICE_INLINE_FUNC void localActionImpl(Action) const {}

    static FLAGCX_DEVICE_INLINE_FUNC void
    bumpLocal(FLAGCX_DEVICE_GLOBAL_PTR uint64_t *slot, uint64_t delta) {
      XshmemGMWord *w = (XshmemGMWord *)slot;
      *w = *w + delta;
    }
  };
};

// XSHMEM's installed device API only implements a barrier over
// XSHMEM_TEAM_WORLD (non_abi/device/coll/barrier.h asserts on any other team),
// so a team-scoped barrier is built here. Every local cluster arrives first,
// then cluster 0 publishes this PE's arrival ticket into the slot it owns
// inside each team member — the same single-writer + SET scheme xshmem's own
// barrier uses, because P800 has no remote atomic to accumulate with.
template <typename Coop>
FLAGCX_DEVICE_INLINE_FUNC void
xshmemGridArrive(Coop &coop, volatile FLAGCX_DEVICE_GLOBAL_PTR uint64_t *state,
                 int worldBase, int teamSize, int teamStride, int teamRank,
                 FLAGCX_DEVICE_GLOBAL_PTR const int *teamPeMap) {
  int nclusters = FLAGCX_GRID_DIM_X;
  volatile FLAGCX_DEVICE_GLOBAL_PTR uint64_t *localArrive = state;
  volatile FLAGCX_DEVICE_GLOBAL_PTR uint64_t *arriveRelease =
      state + FLAGCX_DEVICE_CTA_COUNT;
  // This PE's own slot; its symmetric offset selects the same slot in the peer.
  FLAGCX_DEVICE_GLOBAL_PTR uint64_t *myArriveSlot =
      (FLAGCX_DEVICE_GLOBAL_PTR uint64_t *)(state +
                                            2 * FLAGCX_DEVICE_CTA_COUNT +
                                            teamRank);

  // Complete operations issued by this cluster before publishing arrival.
  for (int member = 0; member < teamSize; ++member) {
    int pe = teamPeMap ? teamPeMap[member] : worldBase + member * teamStride;
    flagcxXshmemDevice::quietForCoop(coop, pe);
  }
  coop.sync();
  if (coop.threadRank() == 0)
    localArrive[FLAGCX_BLOCK_IDX_X]++;
  flagcxXshmemDevice::threadFence();
  coop.sync();

  uint64_t expected = localArrive[FLAGCX_BLOCK_IDX_X];
  if (FLAGCX_BLOCK_IDX_X == 0) {
    for (int i = coop.threadRank(); i < nclusters; i += coop.size()) {
      while (localArrive[i] < expected) {
      }
    }
    coop.sync();
    if (coop.threadRank() == 0) {
      for (int member = 0; member < teamSize; ++member) {
        int pe =
            teamPeMap ? teamPeMap[member] : worldBase + member * teamStride;
        flagcxXshmemDevice::signalOp(myArriveSlot, expected, XSHMEM_SIGNAL_SET,
                                     pe);
      }
    }
    coop.sync();
    for (int i = coop.threadRank(); i < nclusters; i += coop.size())
      arriveRelease[i] = expected;
    flagcxXshmemDevice::threadFence();
  } else if (coop.threadRank() == 0) {
    while (arriveRelease[FLAGCX_BLOCK_IDX_X] < expected) {
    }
  }
  coop.sync();
}

template <typename Coop>
FLAGCX_DEVICE_INLINE_FUNC void
xshmemGridWait(Coop &coop, volatile FLAGCX_DEVICE_GLOBAL_PTR uint64_t *state,
               int teamSize) {
  volatile FLAGCX_DEVICE_GLOBAL_PTR uint64_t *localArrive = state;
  volatile FLAGCX_DEVICE_GLOBAL_PTR uint64_t *arriveSlots =
      state + 2 * FLAGCX_DEVICE_CTA_COUNT;
  volatile FLAGCX_DEVICE_GLOBAL_PTR uint64_t *waitRelease =
      state + 2 * FLAGCX_DEVICE_CTA_COUNT + FLAGCX_XSHMEM_MAX_PES;
  uint64_t expected = localArrive[FLAGCX_BLOCK_IDX_X];

  if (FLAGCX_BLOCK_IDX_X == 0) {
    // Each member owns one slot, so the barrier completes when every slot has
    // caught up to this generation instead of when one counter reaches N.
    for (int member = coop.threadRank(); member < teamSize;
         member += coop.size()) {
      while (arriveSlots[member] < expected) {
      }
    }
    coop.sync();
    if (coop.threadRank() == 0)
      flagcxXshmemDevice::threadFence();
    coop.sync();
    for (int i = coop.threadRank(); i < FLAGCX_GRID_DIM_X; i += coop.size())
      waitRelease[i] = expected;
    flagcxXshmemDevice::threadFence();
  } else if (coop.threadRank() == 0) {
    while (waitRelease[FLAGCX_BLOCK_IDX_X] < expected) {
    }
  }
  coop.sync();
}

template <typename Coop>
struct XshmemBarrierBase {
  Coop coop;
  volatile FLAGCX_DEVICE_GLOBAL_PTR uint64_t *state;
  int worldBase;
  int teamSize;
  int teamStride;
  int teamRank;
  FLAGCX_DEVICE_GLOBAL_PTR const int *teamPeMap;

  FLAGCX_DEVICE_INLINE_FUNC XshmemBarrierBase()
      : coop(), state(nullptr), worldBase(0), teamSize(0), teamStride(1),
        teamRank(0), teamPeMap(nullptr) {}
  FLAGCX_DEVICE_INLINE_FUNC
  XshmemBarrierBase(Coop c, FLAGCX_DEVICE_GLOBAL_PTR uint64_t *s, int base,
                    int size, int stride, int rank,
                    FLAGCX_DEVICE_GLOBAL_PTR const int *peMap = nullptr)
      : coop(c), state((volatile FLAGCX_DEVICE_GLOBAL_PTR uint64_t *)s),
        worldBase(base), teamSize(size), teamStride(stride), teamRank(rank),
        teamPeMap(peMap) {}

  FLAGCX_DEVICE_INLINE_FUNC void arrive(flagcxDeviceMemoryOrder_t) {
    if (state && teamSize > 0)
      xshmemGridArrive(coop, state, worldBase, teamSize, teamStride, teamRank,
                       teamPeMap);
  }
  FLAGCX_DEVICE_INLINE_FUNC void wait(flagcxDeviceMemoryOrder_t) {
    if (state && teamSize > 0)
      xshmemGridWait(coop, state, teamSize);
  }
  FLAGCX_DEVICE_INLINE_FUNC void sync(flagcxDeviceMemoryOrder_t order) {
    arrive(order);
    wait(order);
  }
};

FLAGCX_DEVICE_INLINE_FUNC void
flagcxXshmemRequireRelaxedFence(flagcxDevNetFenceLevel fence) {
  // The existing barrier drains its team peers, but its Put/Get completion
  // contract has not been verified for every XSHMEM access path.
  if (fence != flagcxDevNetFenceLevel::Relaxed)
    FLAGCX_DEVICE_TRAP();
}

template <typename Coop>
struct Barrier<XshmemBackend, flagcxTeamTagIntra, Coop>
    : XshmemBarrierBase<Coop> {
  using Base = XshmemBarrierBase<Coop>;
  using Comm = CommTraits<XshmemBackend>::Comm;
  using Team = CommTraits<XshmemBackend>::Team;
  using Multimem = CommTraits<XshmemBackend>::Multimem;

  FLAGCX_DEVICE_INLINE_FUNC Barrier() : Base() {}
  FLAGCX_DEVICE_INLINE_FUNC Barrier(Coop coop, const Comm &dc, Team team,
                                    uint32_t, bool = false,
                                    const Multimem & = {})
      : Base(coop, dc.gridSyncState, 0, team.nRanks, 1, team.rank,
             dc.intraPeMap) {}
};

template <typename Coop>
struct Barrier<XshmemBackend, flagcxTeamTagInter, Coop>
    : private XshmemBarrierBase<Coop> {
  using Base = XshmemBarrierBase<Coop>;
  using Comm = CommTraits<XshmemBackend>::Comm;
  using Team = CommTraits<XshmemBackend>::Team;
  using Net = CommTraits<XshmemBackend>::Net;

  FLAGCX_DEVICE_INLINE_FUNC Barrier() : Base() {}
  FLAGCX_DEVICE_INLINE_FUNC Barrier(Coop coop, const Net &, const Comm &dc,
                                    Team team, uint32_t, int = 0)
      : Base(coop,
             dc.gridSyncState
                 ? dc.gridSyncState + FLAGCX_XSHMEM_BARRIER_STATE_STRIDE
                 : nullptr,
             dc.rank - team.rank * team.stride, team.nRanks, team.stride,
             team.rank) {}

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    flagcxXshmemRequireRelaxedFence(fence);
    Base::sync(order);
  }
};

template <typename Coop>
struct Barrier<XshmemBackend, flagcxTeamTagWorld, Coop>
    : private XshmemBarrierBase<Coop> {
  using Base = XshmemBarrierBase<Coop>;
  using Comm = CommTraits<XshmemBackend>::Comm;
  using Net = CommTraits<XshmemBackend>::Net;

  FLAGCX_DEVICE_INLINE_FUNC Barrier() : Base() {}
  FLAGCX_DEVICE_INLINE_FUNC Barrier(Coop coop, flagcxTeamTagWorld, const Net &,
                                    const Comm &dc, uint32_t, bool, int)
      : Base(coop,
             dc.gridSyncState
                 ? dc.gridSyncState + 2 * FLAGCX_XSHMEM_BARRIER_STATE_STRIDE
                 : nullptr,
             0, dc.nRanks, 1, dc.rank) {}
  FLAGCX_DEVICE_INLINE_FUNC Barrier(Coop coop, flagcxTeamTagIntra, const Net &,
                                    const Comm &dc, uint32_t, bool, int)
      : Base(coop, dc.gridSyncState, 0, dc.intraSize, 1, dc.intraRank,
             dc.intraPeMap) {}
  FLAGCX_DEVICE_INLINE_FUNC Barrier(Coop coop, flagcxTeamTagInter, const Net &,
                                    const Comm &dc, uint32_t, bool, int)
      : Base(coop,
             dc.gridSyncState
                 ? dc.gridSyncState + FLAGCX_XSHMEM_BARRIER_STATE_STRIDE
                 : nullptr,
             dc.intraRank, dc.intraSize > 0 ? dc.nRanks / dc.intraSize : 1,
             dc.intraSize > 0 ? dc.intraSize : 1,
             dc.intraSize > 0 ? (dc.rank - dc.intraRank) / dc.intraSize : 0) {}

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    flagcxXshmemRequireRelaxedFence(fence);
    Base::sync(order);
  }
};

#endif
