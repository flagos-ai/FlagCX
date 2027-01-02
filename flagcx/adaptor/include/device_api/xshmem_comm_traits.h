#ifndef FLAGCX_XSHMEM_COMM_TRAITS_H_
#define FLAGCX_XSHMEM_COMM_TRAITS_H_

#include "completion_sequence.h"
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
using XshmemCompletion = PutCompletion<CompletionMechanism::SingleWriter,
                                       CompletionMechanism::SingleWriter>;
using XshmemTickets = flagcxCompletion::TicketOps<
    flagcxCompletion::VolatileTicketAccess<uint64_t, XshmemGMWord *>>;

struct XshmemTransport {
  using Tickets = XshmemTickets;
  using Ptr = XshmemGMWord *;
#if defined(__arch_xpu3__)
  // Reserve once per single-writer destination. Legacy split-phase callers
  // can resolve the address before draining outstanding payload stores.
  struct MappedSignal {
    XshmemGMWord *outbox;
    uint64_t ticket;

    FLAGCX_DEVICE_INLINE_FUNC void publish(XshmemGMWord *sent, int dst) const {
      *outbox = ticket;
      *sent = ticket;
      flagcxXshmemDevice::quietCore(dst);
    }
  };

  static FLAGCX_DEVICE_INLINE_FUNC MappedSignal prepareSignal(Ptr sent,
                                                              Ptr slot, int dst,
                                                              uint64_t delta) {
    auto *inbox = const_cast<FLAGCX_DEVICE_GLOBAL_PTR uint64_t *>(slot);
    auto *outbox = static_cast<XshmemGMWord *>(
        flagcxXshmemDevice::peerWritePtr(inbox, dst));
    // Reserve without advancing the private cursor until publication.
    return {outbox, outbox ? flagcxCompletion::advance(*sent, delta) : 0};
  }
#endif

  // Both public Signals and internal barrier arrivals publish absolute
  // tickets. Barrier slots are reserved separately from user signal IDs.
  static FLAGCX_DEVICE_INLINE_FUNC void signal(Ptr sent, Ptr inbox, int pe,
                                               uint64_t delta, bool mapped) {
#if defined(__arch_xpu3__)
    if (mapped) {
      auto pending = prepareSignal(sent, inbox, pe, delta);
      if (pending.outbox)
        return pending.publish(sent, pe);
    }
#else
    (void)mapped;
#endif
    using Signal = flagcxCompletion::NotificationOps<XshmemCompletion::Signal,
                                                     XshmemTransport>;
    Signal::publish(sent, inbox, delta, pe);
  }

  static FLAGCX_DEVICE_INLINE_FUNC void set(Ptr inbox, Ptr, uint64_t ticket,
                                            int pe) {
    auto *slot = const_cast<FLAGCX_DEVICE_GLOBAL_PTR uint64_t *>(inbox);
    flagcxXshmemDevice::signalOp(slot, ticket, XSHMEM_SIGNAL_SET, pe);
    // Drain this SET before the same owner can replace it with a newer ticket.
    flagcxXshmemDevice::quietCore(pe);
  }
};

// An ephemeral view of one physical slot. Access the descriptor through
// its original pointer type (local C++ Comm or XTDK address space 1).
// Keep the publication protocol here, including for FlagTree bitcode.
struct XshmemTicket {
  FLAGCX_DEVICE_GLOBAL_PTR uint64_t *base;
  int rank, ranks;

  template <class Ptr>
  static FLAGCX_DEVICE_INLINE_FUNC XshmemTicket at(Ptr dc, int context,
                                                   unsigned id,
                                                   bool counter = false) {
    const int count = counter ? dc->counterCount : dc->signalCount;
    auto *buffer = counter ? dc->counterBuffer : dc->signalBuffer;
    const int n = dc->nRanks;
    if (!buffer || count <= 0 || id >= unsigned(count) || context < 0 ||
        n <= 0 || n > FLAGCX_XSHMEM_MAX_PES || dc->rank < 0 || dc->rank >= n)
      return {};
    const auto slot = flagcxCompletion::offset(context, count, id);
    return {buffer + slot * FLAGCX_XSHMEM_SIGNAL_SLOTS(n), dc->rank, n};
  }

  template <class Ptr, class Team>
  static FLAGCX_DEVICE_INLINE_FUNC int resolve(Ptr dc, Team team, int peer) {
    if (!flagcxValidTeamPeer(team, peer))
      return -1;
    if (dc->intraPeMap && team.nRanks == dc->intraSize &&
        team.rank == dc->intraRank && team.stride == 1)
      return dc->intraPeMap[peer];
    return flagcxResolvePeer(team, peer, dc->rank, dc->nRanks);
  }

  FLAGCX_DEVICE_INLINE_FUNC XshmemGMWord *local() const {
    return (XshmemGMWord *)(base + 2 * ranks);
  }
  FLAGCX_DEVICE_INLINE_FUNC XshmemGMWord *baseline() const {
    return (XshmemGMWord *)(base + FLAGCX_XSHMEM_RESET_BASELINE_INDEX(ranks));
  }
  FLAGCX_DEVICE_INLINE_FUNC uint64_t value() const {
    if (!base) {
      flagcxRejectDeviceOperation();
      return 0;
    }
    return XshmemTickets::value(base, ranks, baseline()) + *local();
  }
  FLAGCX_DEVICE_INLINE_FUNC void resetValue() const {
    if (!base)
      return flagcxRejectDeviceOperation();
    XshmemTickets::reset(base, ranks, baseline());
    *local() = 0;
  }
  FLAGCX_DEVICE_INLINE_FUNC void publish(int pe, uint64_t delta,
                                         bool mapped = false) const {
    if (!base || pe < 0 || pe >= ranks)
      return flagcxRejectDeviceOperation();
    XshmemTransport::signal(base + ranks + pe, base + rank, pe, delta,
                            mapped && rank != pe);
  }
  FLAGCX_DEVICE_INLINE_FUNC uint64_t spin(uint64_t least) const {
    return XshmemTickets::waitSignal([&]() { return value(); }, least);
  }
  FLAGCX_DEVICE_INLINE_FUNC bool
  validWait(int bits, flagcxDeviceMemoryOrder_t order) const {
    return base && bits > 0 && bits <= 64 &&
           flagcxAtomic::validOrder(AtomicOp::Load, order);
  }
  template <class Coop>
  FLAGCX_DEVICE_INLINE_FUNC void wait(Coop coop, uint64_t least, int bits,
                                      flagcxDeviceMemoryOrder_t order) const {
    if (!validWait(bits, order))
      return flagcxRejectDeviceOperation();
    coop.sync();
    if (coop.threadRank() == 0)
      spin(least);
    coop.sync();
    if (order != flagcxDeviceMemoryOrderRelaxed)
      flagcxXshmemDevice::threadFence();
  }
};

// Both LM and AS1 descriptors project the same receiver-local Signal state.
// Counters share the ticket algorithm but have no consumption cursor.
struct XshmemSignal {
  XshmemTicket ticket;
  FLAGCX_DEVICE_GLOBAL_PTR uint64_t *shadow;

  template <class Ptr>
  static FLAGCX_DEVICE_INLINE_FUNC XshmemSignal at(Ptr dc, int context,
                                                   unsigned id) {
    auto ticket = XshmemTicket::at(dc, context, id);
    if (!ticket.base || !dc->shadowBuffer)
      return {ticket, nullptr};
    return {ticket, dc->shadowBuffer +
                        flagcxCompletion::offset(context, dc->signalCount, id)};
  }

  using Progress = flagcxCompletion::SignalShadow<uint64_t, XshmemGMWord *>;
  FLAGCX_DEVICE_INLINE_FUNC Progress progress() const { return {shadow}; }

  template <class Coop>
  FLAGCX_DEVICE_INLINE_FUNC void meet(Coop coop, int bits,
                                      flagcxDeviceMemoryOrder_t order) const {
    if (!shadow || !ticket.validWait(bits, order))
      return flagcxRejectDeviceOperation();
    flagcxCompletion::meet(coop, progress(),
                           [&](uint64_t target) { ticket.spin(target); });
    if (order != flagcxDeviceMemoryOrderRelaxed)
      flagcxXshmemDevice::threadFence();
  }

  FLAGCX_DEVICE_INLINE_FUNC void reset() const {
    if (!shadow)
      return flagcxRejectDeviceOperation();
    ticket.resetValue();
    progress().storeShadow(0);
    flagcxXshmemDevice::threadFence();
  }
};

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
  using BarrierNotification = flagcxCompletion::PushSingleWriter;
  template <typename Tag, typename Coop>
  using Barrier = ::Barrier<XshmemBackend, Tag, Coop>;

  // ---- Net ----
  struct Net {
    using Completion = XshmemCompletion;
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
      auto slot = this->signalTicket(signalId);
      return slot.base ? slot.base + slot.rank : nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR uint64_t *
    getPeerSignalPtr(int, flagcxDevSignal_t) const {
      return nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR uint64_t *
    getCounterPtr(flagcxDevCounter_t counterId) const {
      auto slot = this->counterTicket(counterId);
      return slot.base ? slot.base + slot.rank : nullptr;
    }

    // ---- Helper: resolve PE from team + peer index ----
    static FLAGCX_DEVICE_INLINE_FUNC int resolvePE(const Comm &dc, Team team,
                                                   int peer) {
      return XshmemTicket::resolve(&dc, team, peer);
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
          Intrin::coopCopyBytes(remote, local, bytes, coop.threadRank(),
                                coop.size());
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
        this->publishSignal(pe, ra,
                            team.nRanks == _dc.intraSize &&
                                team.rank == _dc.intraRank && team.stride == 1);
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
      this->signalTicket(signalId).wait(coop, least, bits, order);
    }

    // ---- Wait: waitSignalMeetShadow ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignalMeetShadow(Coop coop, flagcxDevSignal_t signalId, int bits,
                         flagcxDeviceMemoryOrder_t order) const {
      this->signalState(signalId).meet(coop, bits, order);
    }

    // ---- Wait: waitSignalFollowShadow ----
    template <typename Coop, typename Uint>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignalFollowShadow(Coop coop, flagcxDevSignal_t signalId,
                           Uint leastDelta, Uint *before, Uint *delta, int bits,
                           flagcxDeviceMemoryOrder_t order) const {
      auto state = this->signalState(signalId);
      if (!state.shadow || !state.ticket.validWait(bits, order))
        return flagcxRejectDeviceOperation();
      flagcxCompletion::follow<uint64_t>(*this, coop, signalId,
                                         state.progress(), leastDelta, before,
                                         delta, bits, order);
    }

    // ---- Shadow access ----
    FLAGCX_DEVICE_INLINE_FUNC FLAGCX_DEVICE_GLOBAL_PTR uint64_t *
    getSignalShadowPtr(flagcxDevSignal_t signalId) const {
      return this->signalState(signalId).shadow;
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    increaseSignalShadow(flagcxDevSignal_t signalId, uint64_t delta) const {
      auto state = this->signalState(signalId);
      if (!state.shadow)
        return flagcxRejectDeviceOperation();
      state.progress().increase(delta);
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t
    readSignal(flagcxDevSignal_t signalId, int,
               flagcxDeviceMemoryOrder_t order) const {
      // FollowShadow can observe more tickets than the preceding wait.
      // Acquire the payloads covered by this sample before publishing it.
      const uint64_t observed = this->signalTicket(signalId).value();
      if (order != flagcxDeviceMemoryOrderRelaxed)
        flagcxXshmemDevice::threadFence();
      return observed;
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    resetSignal(flagcxDevSignal_t signalId) const {
      this->signalState(signalId).reset();
    }

    // ---- Local signal write ----
    // Only the local-action slot is writable: the per-source slots belong to
    // their senders, so an absolute value can only be published locally.
    FLAGCX_DEVICE_INLINE_FUNC void setSignal(flagcxDevSignal_t signalId,
                                             uint64_t value) const {
      auto slot = this->signalTicket(signalId);
      if (!slot.base)
        return flagcxRejectDeviceOperation();
      *slot.local() = value;
    }

    // ---- Counter interfaces ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitCounter(Coop coop, flagcxDevCounter_t counterId, uint64_t least,
                int bits, flagcxDeviceMemoryOrder_t order) const {
      this->counterTicket(counterId).wait(coop, least, bits, order);
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t readCounter(
        flagcxDevCounter_t counterId, int, flagcxDeviceMemoryOrder_t) const {
      return this->counterTicket(counterId).value();
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    resetCounter(flagcxDevCounter_t counterId) const {
      this->counterTicket(counterId).resetValue();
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

    FLAGCX_DEVICE_INLINE_FUNC XshmemSignal signalState(unsigned id) const {
      return XshmemSignal::at(&_dc, _contextId, id);
    }
    FLAGCX_DEVICE_INLINE_FUNC XshmemTicket signalTicket(unsigned id) const {
      return XshmemTicket::at(&_dc, _contextId, id);
    }
    FLAGCX_DEVICE_INLINE_FUNC XshmemTicket counterTicket(unsigned id) const {
      return XshmemTicket::at(&_dc, _contextId, id, true);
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
    FLAGCX_DEVICE_INLINE_FUNC void publishSignal(int pe,
                                                 flagcxDevNet_SignalInc action,
                                                 bool mapped = false) const {
      this->signalTicket(action.signal).publish(pe, (uint64_t)1, mapped);
    }
    FLAGCX_DEVICE_INLINE_FUNC void publishSignal(int pe,
                                                 flagcxDevNet_SignalAdd action,
                                                 bool mapped = false) const {
      this->signalTicket(action.signal).publish(pe, action.value, mapped);
    }
    FLAGCX_DEVICE_INLINE_FUNC void
    publishSignal(int pe, flagcxDevNet_CounterInc action, bool = false) const {
      this->counterTicket(action.counter).publish(pe, (uint64_t)1);
    }
    template <typename Action>
    FLAGCX_DEVICE_INLINE_FUNC void publishSignal(int, Action,
                                                 bool = false) const {}

    // Local actions are published only after the put has completed locally.
    // They land in a slot no remote PE writes, so this PE is the sole writer.
    FLAGCX_DEVICE_INLINE_FUNC void
    localActionImpl(flagcxDevNet_SignalInc action) const {
      this->bumpLocal(this->signalTicket(action.signal).local(), (uint64_t)1);
    }
    FLAGCX_DEVICE_INLINE_FUNC void
    localActionImpl(flagcxDevNet_SignalAdd action) const {
      this->bumpLocal(this->signalTicket(action.signal).local(), action.value);
    }
    FLAGCX_DEVICE_INLINE_FUNC void completeCounter(flagcxDevCounter_t id,
                                                   uint64_t delta) const {
      this->bumpLocal(this->counterTicket(id).local(), delta);
    }
    template <typename Action>
    FLAGCX_DEVICE_INLINE_FUNC void localActionImpl(Action) const {}

    static FLAGCX_DEVICE_INLINE_FUNC void bumpLocal(XshmemGMWord *slot,
                                                    uint64_t delta) {
      XshmemGMWord *w = (XshmemGMWord *)slot;
      *w = *w + delta;
    }
  };
};

// One cooperative group owns each channel. Its symmetric state outlives
// split IR calls, which reconstruct the session between arrive and wait.
template <typename Coop, typename PeMap = FLAGCX_DEVICE_GLOBAL_PTR const int *>
struct XshmemBarrierBase {
  Coop coop;
  XshmemGMWord *state;
  int memberBase, teamSize, teamStride, myPE;
  PeMap teamPeMap;

  FLAGCX_DEVICE_INLINE_FUNC XshmemBarrierBase()
      : coop(), state(nullptr), memberBase(0), teamSize(0), teamStride(1),
        myPE(0), teamPeMap(nullptr) {}
  using Team = CommTraits<XshmemBackend>::Team;
  // INTRA team arithmetic is node-local. Translate through the PE map
  // only after validating the selected subteam in that coordinate space.
  template <class CommPtr>
  FLAGCX_DEVICE_INLINE_FUNC XshmemBarrierBase(Coop c, CommPtr dc, int kind,
                                              uint32_t index, Team team)
      : XshmemBarrierBase(c, dc, kind, index, team,
                          dc && kind == 0 ? dc->intraPeMap : nullptr) {}

  template <class CommPtr>
  FLAGCX_DEVICE_INLINE_FUNC XshmemBarrierBase(Coop c, CommPtr dc, int kind,
                                              uint32_t index, Team team,
                                              PeMap map)
      : coop(c), state(nullptr), memberBase(0), teamSize(team.nRanks),
        teamStride(team.stride), myPE(0), teamPeMap(nullptr) {
    if (!dc || !dc->gridSyncState || index >= FLAGCX_DEVICE_CTA_COUNT ||
        dc->nRanks <= 0 || dc->nRanks > FLAGCX_XSHMEM_MAX_PES || dc->rank < 0 ||
        dc->rank >= dc->nRanks || kind < 0 || kind >= 3)
      return;
    const int limit = kind == 0 ? dc->intraSize : dc->nRanks;
    const int self = kind == 0 ? dc->intraRank : dc->rank;
    if (limit <= 0 || limit > dc->nRanks || teamSize <= 0 || teamSize > limit)
      return;
    if (kind == 1 && (dc->intraSize <= 0 || dc->nRanks % dc->intraSize ||
                      (teamSize > 1 && teamStride % dc->intraSize)))
      return;
    memberBase = flagcxResolvePeer(team, 0, self, limit);
    if (memberBase < 0 ||
        flagcxResolvePeer(team, teamSize - 1, self, limit) < 0)
      return;
    if (kind == 0) {
      teamPeMap = map;
      if (!teamPeMap || pe(team.rank) != dc->rank)
        return;
      for (int m = 0; m < teamSize; ++m) {
        const int target = pe(m);
        if (target < 0 || target >= dc->nRanks)
          return;
      }
    }
    myPE = dc->rank;
    state = dc->gridSyncState + kind * FLAGCX_XSHMEM_BARRIER_STATE_STRIDE +
            index * FLAGCX_XSHMEM_BARRIER_SLOTS;
  }

  FLAGCX_DEVICE_INLINE_FUNC int pe(int member) const {
    const int pos = memberBase + member * teamStride;
    return teamPeMap ? teamPeMap[pos] : pos;
  }

  // The caller must opt into arrival-only synchronization explicitly.
  // Ordering alone says nothing about outstanding peer transfers.
  enum class Completion { DrainTeam, DrainRemote, AlreadyComplete };

  FLAGCX_DEVICE_INLINE_FUNC void waitSource(int src) const {
    XshmemTickets::consume(state + FLAGCX_XSHMEM_BARRIER_ARRIVED + src,
                           state + FLAGCX_XSHMEM_BARRIER_CONSUMED + src);
  }

  FLAGCX_DEVICE_INLINE_FUNC void publishArrivals() {
    auto *slot = state + FLAGCX_XSHMEM_BARRIER_ARRIVED + myPE;
    for (int member = 0; member < teamSize; ++member) {
      const int dst = pe(member);
      if (dst == myPE)
        *slot = XshmemTickets::issue(state + dst, 1);
      else
        XshmemTransport::signal(state + dst, slot, dst, 1, bool(teamPeMap));
    }
  }

  FLAGCX_DEVICE_INLINE_FUNC void arriveImpl(flagcxDeviceMemoryOrder_t order,
                                            Completion completion) {
    if (!state)
      return flagcxRejectDeviceOperation();
    // Validate the scope even if there are no transfers to complete.
    (void)flagcxXshmemDevice::usesCluster(coop);
    if (completion != Completion::AlreadyComplete) {
      for (int member = 0; member < teamSize; ++member) {
        const int dst = pe(member);
        if (completion == Completion::DrainTeam || dst != myPE)
          flagcxXshmemDevice::quietForCoop(coop, dst);
      }
    }
    if (order == flagcxDeviceMemoryOrderRelease ||
        order == flagcxDeviceMemoryOrderAcqRel)
      flagcxXshmemDevice::threadFence();
    coop.sync();
    if (coop.threadRank() == 0) {
      publishArrivals();
      // Publish the local ticket even for a relaxed rendezvous.
      flagcxXshmemDevice::threadFence();
    }
    coop.sync();
  }

  FLAGCX_DEVICE_INLINE_FUNC void arrive(flagcxDeviceMemoryOrder_t order) {
    arriveImpl(order, Completion::DrainTeam);
  }

  // Cyclic, directed exchange on a full INTRA team. Each group writes to
  // rank + distance and receives from rank - distance. Ready travels in
  // reverse, Done follows the data. This is not a team-wide barrier.
  FLAGCX_DEVICE_INLINE_FUNC void peerExchange(int rank, int distance,
                                              bool done) {
    if (!state || rank < 0 || rank >= teamSize || distance <= 0 ||
        distance >= teamSize || pe(rank) != myPE)
      return flagcxRejectDeviceOperation();
    const int next = rank + distance;
    const int prev = rank - distance;
    const int target = pe(next >= teamSize ? next - teamSize : next);
    const int source = pe(prev < 0 ? prev + teamSize : prev);
    if (target == myPE || source == myPE)
      return flagcxRejectDeviceOperation();
    (void)flagcxXshmemDevice::usesCluster(coop);
    const int tid = coop.threadRank();
    const int dst = done ? target : source;
#if defined(__arch_xpu3__)
    XshmemTransport::MappedSignal signal{};
    if (tid == 0) {
      signal = XshmemTransport::prepareSignal(
          state + dst, state + FLAGCX_XSHMEM_BARRIER_ARRIVED + myPE, dst, 1);
      if (!signal.outbox)
        return flagcxRejectDeviceOperation();
    }
#else
    if (done)
      flagcxXshmemDevice::quietForCoop(coop, target);
#endif
    // Release every writer before the leader drains the target. The
    // receiver can poll independently until the final group rendezvous.
    flagcxXshmemDevice::threadFence();
    coop.sync();
    if (tid == 0) {
#if defined(__arch_xpu3__)
      // P800 cluster quiet runs the PE system fence on core 0 between
      // two syncs. Use the same fence here with our existing syncs.
      if (done)
        flagcxXshmemDevice::quietCore(target);
      // Publish only after the data drain. Overlap the private cursor
      // update with the remote store, then drain before channel reuse.
      signal.publish(state + dst, dst);
#else
      XshmemTransport::signal(state + dst,
                              state + FLAGCX_XSHMEM_BARRIER_ARRIVED + myPE, dst,
                              1, false);
#endif
      flagcxXshmemDevice::threadFence();
    }
    // A different core polls while the sender drains its notification.
    // For a singleton the same core publishes before entering the wait.
    if (tid == coop.size() - 1) {
      const int src = done ? source : target;
      waitSource(src);
      flagcxXshmemDevice::threadFence();
    }
    coop.sync();
    flagcxXshmemDevice::threadFence();
  }

  // For groups issuing only remote transfers. Other groups writing local
  // memory independently must be joined separately by the caller.
  FLAGCX_DEVICE_INLINE_FUNC void syncRemote(flagcxDeviceMemoryOrder_t order) {
    arriveImpl(order, Completion::DrainRemote);
    wait(order);
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  rendezvousArrive(flagcxDeviceMemoryOrder_t order) {
    arriveImpl(order, Completion::AlreadyComplete);
  }

  FLAGCX_DEVICE_INLINE_FUNC void wait(flagcxDeviceMemoryOrder_t order) {
    if (!state || !state[myPE])
      return flagcxRejectDeviceOperation();
    const int tid = coop.threadRank();
    for (int member = tid; member < teamSize; member += coop.size()) {
      const int src = pe(member);
      waitSource(src);
    }
    coop.sync();
    // Owners must finish writing the consumption cursor before channel
    // reuse. Acquire also orders subsequent reads by the other cores.
    if (tid < teamSize || order == flagcxDeviceMemoryOrderAcquire ||
        order == flagcxDeviceMemoryOrderAcqRel)
      flagcxXshmemDevice::threadFence();
    coop.sync();
  }

  FLAGCX_DEVICE_INLINE_FUNC void sync(flagcxDeviceMemoryOrder_t order) {
#if defined(__arch_xpu3__)
    // A cluster can dedicate three cores to each member: drain, publish
    // and wait. Keep the ordinary implementation for smaller groups.
    if (state && teamPeMap && coop.size() >= 3 * teamSize &&
        flagcxXshmemDevice::usesCluster(coop)) {
      const int tid = coop.threadRank();
      const bool sender = tid >= teamSize && tid < 2 * teamSize;
      const int dst = sender ? pe(tid - teamSize) : -1;
      auto *slot = state + FLAGCX_XSHMEM_BARRIER_ARRIVED + myPE;
      XshmemTransport::MappedSignal pending{};

      // Join every writer before issuing one system fence per PE, including
      // self. Preparing an inbox has no effect on the remote PE or cursor.
      flagcxXshmemDevice::threadFence();
      coop.sync();
      if (tid < teamSize)
        flagcxXshmemDevice::quietCore(pe(tid));
      else if (sender && dst != myPE)
        pending = XshmemTransport::prepareSignal(state + dst, slot, dst, 1);

      // No sender can publish until ALL destinations have drained.
      coop.sync();
      if (sender) {
        if (dst == myPE)
          *slot = XshmemTickets::issue(state + dst, 1);
        else if (pending.outbox)
          pending.publish(state + dst, dst);
        else
          XshmemTransport::signal(state + dst, slot, dst, 1, false);
      } else if (tid >= 2 * teamSize && tid < 3 * teamSize) {
        waitSource(pe(tid - 2 * teamSize));
      }
      // Publish both sent and consumed cursors before channel reuse.
      flagcxXshmemDevice::threadFence();
      coop.sync();
      if (order == flagcxDeviceMemoryOrderAcquire ||
          order == flagcxDeviceMemoryOrderAcqRel)
        flagcxXshmemDevice::threadFence();
      return;
    }
#endif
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
                                    uint32_t index, bool = false,
                                    const Multimem & = {})
      : Base(coop, &dc, 0, index, team) {}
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
                                    Team team, uint32_t index, int = 0)
      : Base(coop, &dc, 1, index, team) {}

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
                                    const Comm &dc, uint32_t index, bool, int)
      : Base(coop, &dc, 2, index, {dc.nRanks, dc.rank, 1}) {}
  FLAGCX_DEVICE_INLINE_FUNC Barrier(Coop coop, flagcxTeamTagIntra, const Net &,
                                    const Comm &dc, uint32_t index, bool, int)
      : Base(coop, &dc, 0, index, {dc.intraSize, dc.intraRank, 1}) {}
  FLAGCX_DEVICE_INLINE_FUNC Barrier(Coop coop, flagcxTeamTagInter, const Net &,
                                    const Comm &dc, uint32_t index, bool, int)
      : Base(coop, &dc, 1, index,
             {dc.intraSize > 0 ? dc.nRanks / dc.intraSize : 0,
              dc.intraSize > 0 ? dc.rank / dc.intraSize : 0, dc.intraSize}) {}

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    flagcxXshmemRequireRelaxedFence(fence);
    Base::sync(order);
  }
};

#endif
