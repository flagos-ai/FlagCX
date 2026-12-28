/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Default Device Traits — Common IPC-based implementation.
 *
 * CommTraits<DefaultBackend<PlatformTag>> provides:
 *   - Intrin, Atomic: inherited from PlatformTraits<PlatformTag> via using
 *   - Window:   IPC peer pointers + raw pointer
 *   - Comm:  rank/size + IPC barriers + signal buffers
 *   - Team:     pure arithmetic (nRanks, rank, stride)
 *   - Multimem: placeholder (no multicast)
 *
 * This partial specialization is written ONCE and works for any platform.
 * Adding a new platform requires zero changes here.
 ************************************************************************/

#ifndef FLAGCX_FALLBACK_DEVICE_TRAITS_H_
#define FLAGCX_FALLBACK_DEVICE_TRAITS_H_

#include "default_completion.h"
#include "fifo_producer_gate.h"
#include "flagcx_kernel_core.h"
#include <cassert>
#ifndef FLAGCX_DEVICE_COMPILE
#include "sym_heap.h"
#endif

// MCC 5.2 cannot lower the i64 overflow intrinsic produced by the division
// check on mp_31. The product fits exactly when its high half is zero.
static FLAGCX_DEVICE_INLINE_FUNC bool flagcxValidByteProduct(size_t count,
                                                             size_t width) {
#if defined(__MUSA_ARCH__) && __MUSA_ARCH__ > 0
  static_assert(sizeof(size_t) == sizeof(uint64_t),
                "MUSA requires 64-bit sizes");
  return width && __umul64hi(count, width) == 0;
#else
  return width && count <= SIZE_MAX / width;
#endif
}

// Default Net contract shared by every platform using DefaultBackend.
// A platform adapter supplies GDA resources and operation implementations.
enum DefaultNetGdaCapability {
  DefaultNetGdaPut = 1u << 0,
  DefaultNetGdaGet = 1u << 1,
  DefaultNetGdaPutValue = 1u << 2,
  DefaultNetGdaSignal = 1u << 3,
  DefaultNetGdaFlush = 1u << 4,
  DefaultNetGdaSignalCompletion = 1u << 5,
  DefaultNetGdaCounterCompletion = 1u << 6,
  DefaultNetGdaBarrier = 1u << 7,
};

// The GDA implementation is fixed by the build; a DevComm selects Proxy or GDA.
struct DefaultNetContext {
  void *handle;
  int contextId;
  bool useGda;
  flagcxDevNetResourceSharingMode_t resourceSharingMode;

  FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr DefaultNetContext(
      void *handle = nullptr, int contextId = 0,
      flagcxDevNetResourceSharingMode_t sharingMode =
          flagcxDevNetResourceSharingDevice,
      bool useGda = false)
      : handle(handle), contextId(contextId), useGda(useGda),
        resourceSharingMode(sharingMode) {}
};

template <typename Operation>
struct DefaultNetProxyApi {
  template <typename... Args>
  FLAGCX_DEVICE_INLINE_FUNC static auto call(DefaultNetContext ctx,
                                             Args &&...args)
      -> decltype(Operation::proxy(ctx, static_cast<Args &&>(args)...)) {
    return Operation::proxy(ctx, static_cast<Args &&>(args)...);
  }
};

// None binding: reuse the existing FIFO implementation. A platform may
// specialize this when its build links a GDA adaptor and matching device code.
template <typename PlatformTag>
struct DefaultNetProvider {
  static constexpr bool isGda = false;

  FLAGCX_DEVICE_INLINE_FUNC static uint64_t
  beginBarrierWait(DefaultNetContext) {
    return 0;
  }
  FLAGCX_DEVICE_INLINE_FUNC static bool continueBarrierWait(DefaultNetContext,
                                                            uint64_t) {
    return true;
  }
  FLAGCX_DEVICE_INLINE_FUNC static bool
  supportsBarrierFence(DefaultNetContext, flagcxDevNetFenceLevel fence) {
    return flagcxDevNetFenceValid(fence);
  }
  template <typename NetT>
  FLAGCX_DEVICE_INLINE_FUNC static bool isValid(DefaultNetContext ctx,
                                                const NetT &, bool proxyReady) {
    return flagcxDevNetResourceSharingModeValid(ctx.resourceSharingMode) &&
           proxyReady;
  }
  template <typename Operation, typename... Args>
  FLAGCX_DEVICE_INLINE_FUNC static auto call(DefaultNetContext ctx,
                                             Args &&...args)
      -> decltype(DefaultNetProxyApi<Operation>::call(
          ctx, static_cast<Args &&>(args)...)) {
    if (!flagcxDevNetResourceSharingModeValid(ctx.resourceSharingMode))
      FLAGCX_DEVICE_TRAP();
    return DefaultNetProxyApi<Operation>::call(ctx,
                                               static_cast<Args &&>(args)...);
  }
};

// Runtime selection is limited to Proxy vs the single compiled GDA candidate.
template <typename PlatformTag>
struct DefaultNetDispatchBase {
  template <typename NetT>
  FLAGCX_DEVICE_INLINE_FUNC static bool
  isValid(DefaultNetContext ctx, const NetT &net, bool proxyReady) {
    if (!flagcxDevNetResourceSharingModeValid(ctx.resourceSharingMode))
      return false;
    return ctx.useGda
               ? DefaultNetProvider<PlatformTag>::isGda &&
                     ctx.handle != nullptr &&
                     DefaultNetProvider<PlatformTag>::isValid(ctx, net, false)
               : proxyReady;
  }
  FLAGCX_DEVICE_INLINE_FUNC static uint64_t
  beginBarrierWait(DefaultNetContext ctx) {
    return ctx.useGda ? DefaultNetProvider<PlatformTag>::beginBarrierWait(ctx)
                      : 0;
  }
  FLAGCX_DEVICE_INLINE_FUNC static bool
  continueBarrierWait(DefaultNetContext ctx, uint64_t start) {
    return !ctx.useGda ||
           DefaultNetProvider<PlatformTag>::continueBarrierWait(ctx, start);
  }
  FLAGCX_DEVICE_INLINE_FUNC static bool
  supportsBarrierFence(DefaultNetContext ctx, flagcxDevNetFenceLevel fence) {
    return ctx.useGda ? DefaultNetProvider<PlatformTag>::supportsBarrierFence(
                            ctx, fence)
                      : flagcxDevNetFenceValid(fence);
  }
  template <typename Operation, typename... Args>
  FLAGCX_DEVICE_INLINE_FUNC static auto call(DefaultNetContext ctx,
                                             Args &&...args)
      -> decltype(DefaultNetProxyApi<Operation>::call(
          ctx, static_cast<Args &&>(args)...)) {
    if (!flagcxDevNetResourceSharingModeValid(ctx.resourceSharingMode))
      FLAGCX_DEVICE_TRAP();
    if (ctx.useGda) {
      if (!DefaultNetProvider<PlatformTag>::isGda || ctx.handle == nullptr)
        FLAGCX_DEVICE_TRAP();
      return DefaultNetProvider<PlatformTag>::template call<Operation>(
          ctx, static_cast<Args &&>(args)...);
    }
    return DefaultNetProxyApi<Operation>::call(ctx,
                                               static_cast<Args &&>(args)...);
  }
};

// Platforms may wrap Proxy calls while inheriting the common validity,
// Barrier control and GDA dispatch contract.
template <typename PlatformTag>
struct DefaultNetDispatch : DefaultNetDispatchBase<PlatformTag> {};

template <typename PlatformTag>
struct DefaultNetProviderPolicy {
  struct WindowState {};
  struct CommState {};
  struct BarrierState {};

  template <typename Window>
  FLAGCX_HOST_DEVICE_INLINE_FUNC static void initWindow(Window &) {}

  template <typename Window>
  FLAGCX_HOST_DEVICE_INLINE_FUNC static bool hasWindowAccess(const Window &) {
    return false;
  }

  template <typename Comm, typename HostComm>
  FLAGCX_HOST_DEVICE_INLINE_FUNC static void initComm(Comm &,
                                                      const HostComm &) {}

  template <typename Comm>
  FLAGCX_HOST_DEVICE_INLINE_FUNC static DefaultNetContext
  makeContext(const Comm &, void *fifo, int contextId) {
    return DefaultNetContext{fifo, contextId};
  }

  template <typename Barrier>
  FLAGCX_HOST_DEVICE_INLINE_FUNC static void initBarrier(Barrier &,
                                                         DefaultNetContext) {}

  template <typename Barrier>
  FLAGCX_HOST_DEVICE_INLINE_FUNC static DefaultNetContext
  barrierContext(const Barrier &, void *fifo, int contextId) {
    return DefaultNetContext{fifo, contextId};
  }
};

template <typename PlatformTag>
struct CommTraits<DefaultBackend<PlatformTag>> {
  // Platform capabilities (resolved via PlatformTag)
  using Platform = PlatformTag;
  using Intrin = typename PlatformTraits<PlatformTag>::Intrin;
  using Atomic = typename PlatformTraits<PlatformTag>::Atomic;
  using CoopOps = typename PlatformTraits<PlatformTag>::CoopOps;
  using Clock = typename PlatformTraits<PlatformTag>::Clock;
  using CompletionWord = typename PlatformCompletionWord<PlatformTag>::type;
  using CompletionStorage = DefaultCompletionStorage<CompletionWord>;
  static_assert(sizeof(CompletionWord) == sizeof(uint32_t) ||
                    sizeof(CompletionWord) == sizeof(uint64_t),
                "DefaultBackend completion word must be 32 or 64 bits");
  static constexpr int completionBits = sizeof(CompletionWord) * 8;
  static constexpr int defaultCounterBits =
      completionBits < 56 ? completionBits : 56;

  // ---- Team: Pure arithmetic ----
  struct Team {
    int nRanks, rank, stride;
  };

  // ---- Multimem: Placeholder ----
  struct Multimem {
    void *mcBasePtr;
  };

  // ---- Window: Symmetric (VMM) or Asymmetric (IPC) ----
  enum WindowMode { ASYMMETRIC = 0, SYMMETRIC = 1 };
  using SymPeerLayout = flagcxPeerLayout;
  struct Window : DefaultNetProviderPolicy<PlatformTag>::WindowState {
    WindowMode mode;   // SYMMETRIC (VMM) or ASYMMETRIC (IPC)
    void *flatBasePtr; // Flat VA base (SYMMETRIC mode, nullable)
    size_t allocSize;  // Per-rank allocation size (SYMMETRIC mode)
    // VMM layouts belong to the DevMem, IPC layouts to the shared IPC slot.
    flagcxDevObjectPtr<const SymPeerLayout> symPeerLayouts;
    void *mcBasePtr;    // Multicast base (nullable, SYMMETRIC mode only)
    void **ipcBasePtrs; // IPC peer pointers (ASYMMETRIC mode, nullable)
    size_t viewOffset;  // Displacement of this DevMem within its Window
    size_t viewSize;    // Byte length requested at DevMem creation
    int intraRank;      // Local rank index
    int intraSize;      // Number of local ranks (bounds for ipcBasePtrs)
    uintptr_t mrBase;   // MR base VA (inter-node, orthogonal to mode)
    int mrIndex;        // MR table index (-1 if none)
    int mrPeerCount;    // Zero for uniform Proxy limits
    void *rawPtr;       // Raw pointer fallback (for getLocalPointer)
    // Borrowed from the data MR, indexed by WORLD rank.
    flagcxDevObjectPtr<const size_t> mrPeerLimits;

    FLAGCX_HOST_DEVICE_INLINE_FUNC bool hasGdaWindow() const {
      return DefaultNetProviderPolicy<PlatformTag>::hasWindowAccess(*this);
    }

    // A missing mapping may select NET. A malformed local index must
    // instead fail validation on the direct path.
    FLAGCX_DEVICE_INLINE_FUNC bool usesGdaForWrite(int index) const {
      if (!hasGdaWindow())
        return false;
      if (index < 0)
        return true;
      if (index >= intraSize)
        return false;
      return mode == SYMMETRIC ? !flatBasePtr
                               : !ipcBasePtrs || !ipcBasePtrs[index];
    }

    // A negative index represents a peer outside the local mapping table.
    FLAGCX_DEVICE_INLINE_FUNC bool validRange(size_t offset, size_t bytes,
                                              int index) const {
      return flagcxValidViewRange(offset, bytes, viewOffset, viewSize) &&
             validMappingRange(offset, bytes, index);
    }

  private:
    FLAGCX_DEVICE_INLINE_FUNC bool
    validMappingRange(size_t offset, size_t bytes, int index) const {
      if (index < 0)
        return true;
      if (mode != SYMMETRIC) {
        if (!ipcBasePtrs)
          return true;
        if (index >= intraSize)
          return false;
        if (!ipcBasePtrs[index])
          return true;
        const size_t displacement = viewOffset + offset;
        return symPeerLayouts &&
               flagcxValidRange(displacement, bytes,
                                symPeerLayouts[index].userSize) &&
               flagcxValidRange(displacement, bytes,
                                UINTPTR_MAX - reinterpret_cast<uintptr_t>(
                                                  ipcBasePtrs[index]));
      }
      if (index >= intraSize || !flatBasePtr ||
          !flagcxValidByteProduct(size_t(index), allocSize))
        return false;
      const size_t slot = size_t(index) * allocSize;
      size_t start = 0, limit = allocSize;
      if (symPeerLayouts) {
        start = symPeerLayouts[index].userOffset;
        limit = symPeerLayouts[index].userSize;
        if (!flagcxValidRange(start, limit, allocSize))
          return false;
      }
      const uintptr_t available =
          UINTPTR_MAX - reinterpret_cast<uintptr_t>(flatBasePtr);
      if (!flagcxValidRange(viewOffset + offset, bytes, limit) ||
          !flagcxValidRange(slot, start, available))
        return false;
      return flagcxValidRange(viewOffset + offset, bytes,
                              available - slot - start);
    }

    FLAGCX_DEVICE_INLINE_FUNC void *mappedPointer(size_t offset,
                                                  int peer) const {
      size_t displacement = viewOffset + offset;
      if (mode == SYMMETRIC) {
        if (symPeerLayouts)
          displacement += symPeerLayouts[peer].userOffset;
        return flagcxOffsetPointer(flatBasePtr,
                                   size_t(peer) * allocSize + displacement);
      }
      return ipcBasePtrs ? flagcxOffsetPointer(ipcBasePtrs[peer], displacement)
                         : nullptr;
    }

  public:
    // Only full registrations can bind GDA. An intra-node write to such
    // a window is bounded by the target MR and its local mapping, even
    // when the caller registered fewer bytes than the target.
    FLAGCX_DEVICE_INLINE_FUNC void *
    getGdaWritePointer(size_t offset, size_t bytes, int intraPeer,
                       int worldPeer, int nranks) const {
      if (intraPeer < 0 || intraPeer >= intraSize ||
          !flagcxValidRange(offset, bytes, SIZE_MAX - viewOffset) ||
          !DefaultNetProvider<PlatformTag>::validDestination(
              this->netDeviceHandle, worldPeer, nranks, offset, bytes) ||
          !validMappingRange(offset, bytes, intraPeer))
        return nullptr;
      return mappedPointer(bytes ? offset : 0, intraPeer);
    }

    FLAGCX_DEVICE_INLINE_FUNC void *
    getPeerPointer(size_t offset, const Team &team, int peer) const {
      // Both flat VMM and IPC arrays are indexed by local rank.
      return getIntraPointer(
          offset, flagcxResolvePeer(team, peer, intraRank, intraSize));
    }

    // IPC/VMM mappings support all declared access contracts.
    FLAGCX_DEVICE_INLINE_FUNC void *
    getPeerPointer(size_t offset, const Team &team, int peer,
                   flagcxDeviceMemoryAccessIntent_t access) const {
      return flagcxValidAccessIntent(access)
                 ? getPeerPointer(offset, team, peer)
                 : nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC void *getLocalPointer(size_t offset) const {
      if (mode == SYMMETRIC ||
          (ipcBasePtrs && intraRank >= 0 && intraRank < intraSize &&
           ipcBasePtrs[intraRank]))
        return getIntraPointer(offset, intraRank);
      return offset < viewSize ? flagcxOffsetPointer(rawPtr, offset) : nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC void *getIntraPointer(size_t offset,
                                                    int peer) const {
      if (peer < 0 || peer >= intraSize || !validRange(offset, 1, peer))
        return nullptr;
      return mappedPointer(offset, peer);
    }

    FLAGCX_DEVICE_INLINE_FUNC void *
    getIntraPointer(size_t offset, int peer,
                    flagcxDeviceMemoryAccessIntent_t access) const {
      return flagcxValidAccessIntent(access) ? getIntraPointer(offset, peer)
                                             : nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC void *
    getMulticastPointer(size_t offset, const Multimem &mm) const {
      (void)mm;
      if (mode != SYMMETRIC || !mcBasePtr || intraRank < 0 ||
          !validRange(offset, 1, intraRank))
        return nullptr;
      // LSA bindings share userOffset and mappedSize, but a peer's
      // registration can end before the local view. Legacy flat windows
      // have no per-rank layout table.
      const size_t displacement = viewOffset + offset;
      if (symPeerLayouts) {
        for (int peer = 0; peer < intraSize; ++peer)
          if (displacement >= symPeerLayouts[peer].userSize)
            return nullptr;
      }
      // mcBasePtr already includes the registration's user offset.
      return flagcxOffsetPointer(mcBasePtr, displacement);
    }

    FLAGCX_HOST_DEVICE_INLINE_FUNC bool hasAccess() const {
      return (mode == SYMMETRIC && flatBasePtr != nullptr) ||
             (mode == ASYMMETRIC && ipcBasePtrs && symPeerLayouts) ||
             mrIndex >= 0 || hasGdaWindow();
    }
    FLAGCX_HOST_DEVICE_INLINE_FUNC void *getRawPtr() const { return rawPtr; }
    FLAGCX_HOST_DEVICE_INLINE_FUNC void **getDevPeerPtrs() const {
      return ipcBasePtrs;
    }
    FLAGCX_HOST_DEVICE_INLINE_FUNC int getMrIndex() const { return mrIndex; }

    FLAGCX_DEVICE_INLINE_FUNC bool operator==(const Window &o) const {
      if (mode == SYMMETRIC && o.mode == SYMMETRIC)
        return flatBasePtr == o.flatBasePtr && intraRank == o.intraRank &&
               viewOffset == o.viewOffset;
      return rawPtr == o.rawPtr;
    }
    FLAGCX_DEVICE_INLINE_FUNC bool operator!=(const Window &o) const {
      return !(*this == o);
    }

#ifndef FLAGCX_DEVICE_COMPILE
    // Host-side population from flagcxWindow_t (sym heap or IPC).
    void populateFromHost(flagcxWindow_t win, void *rawPtr_, size_t viewSize_,
                          int intraRank_, int intraSize_, int mrIndex_,
                          uintptr_t mrBase_, void **ipcDevPeerPtrs_,
                          const SymPeerLayout *ipcLayouts) {
      DefaultNetProviderPolicy<PlatformTag>::initWindow(*this);
      rawPtr = rawPtr_;
      viewSize = viewSize_;
      viewOffset = 0;
      intraRank = intraRank_;
      intraSize = intraSize_;
      mrBase = mrBase_;
      mrIndex = mrIndex_;
      mrPeerCount = 0;
      mrPeerLimits = nullptr;

      flagcxSymWindow_t d =
          (win && win->isSymmetricDefault) ? win->defaultBase : nullptr;

      if (d && d->hasFlatMapping && d->flatBase) {
        mode = SYMMETRIC;
        flatBasePtr = d->flatBase;
        allocSize = d->rankLayouts != nullptr ? d->slotStride : d->allocSize;
        symPeerLayouts = nullptr;
        mcBasePtr = d->mcBase;
        ipcBasePtrs = nullptr;
      } else {
        mode = ASYMMETRIC;
        flatBasePtr = nullptr;
        allocSize = 0;
        symPeerLayouts = ipcLayouts;
        mcBasePtr = nullptr;
        ipcBasePtrs = ipcDevPeerPtrs_;
      }
      if ((mode == SYMMETRIC || ipcBasePtrs) && d && d->localBase && rawPtr_ &&
          reinterpret_cast<uintptr_t>(rawPtr_) >=
              reinterpret_cast<uintptr_t>(d->localBase))
        viewOffset = reinterpret_cast<uintptr_t>(rawPtr_) -
                     reinterpret_cast<uintptr_t>(d->localBase);
    }
#endif // FLAGCX_DEVICE_COMPILE
  };

  // ---- Comm: All fallback layers ----
  struct Comm : CompletionStorage,
                DefaultNetProviderPolicy<PlatformTag>::CommState {
    // Baseline
    int rank, nRanks;
    int intraRank, intraSize;
    void *fifoBuffers[FLAGCX_DEVICE_CTA_COUNT];

    // IPC barriers
    uint64_t **barrierPeers;
    uint64_t
        *epochBuffer; // Device pointer: [intra live, inter live] × CTA_COUNT
    int nBarriers;

    // Inter-node signal relay
    int nInterPeers;

    // NCCL GIN-style barrier
    int teamRank;          // this rank's position in inter-node team
    int nTeamRanks;        // total nodes in team
    int barrierSignalBase; // first signal slot for barriers
    int interBarrierCount; // allocated Inter barrier channels

    // One-sided fallback
    uint64_t *signalBuffer;
    uint64_t *localSignalBuffer;
    uint64_t *shadowBuffer;
    uint64_t *counterBuffer;
    int signalCount;
    int counterCount;
    int contextCount;

    int netOneSidedReady;
    int netSignalReady;
    int netPutValueReady;
    int useP2pSignals;

    // Direct local signal delivery through IPC or mapped SHM.
    // signalPeerPtrs[peer] → peer's direct signal plane when reachable
    uint64_t **signalPeerPtrs;

    FLAGCX_DEVICE_INLINE_FUNC int getIntraRank() const { return intraRank; }
    FLAGCX_DEVICE_INLINE_FUNC int getIntraSize() const { return intraSize; }
    FLAGCX_DEVICE_INLINE_FUNC int getRank() const { return rank; }
    FLAGCX_DEVICE_INLINE_FUNC int getSize() const { return nRanks; }
    FLAGCX_DEVICE_INLINE_FUNC void *getFifoBuffer(int contextId) const {
      return fifoBuffers[contextId];
    }
    FLAGCX_DEVICE_INLINE_FUNC Multimem getMulticastHandle() const {
      Multimem mm;
      mm.mcBasePtr = nullptr;
      return mm;
    }

    // P2P signal support getter
    FLAGCX_DEVICE_INLINE_FUNC bool p2pSignalSupport(int peer) const {
      if (!usesDirectP2pSignals() || peer < 0 || peer >= intraSize ||
          signalCount <= 0)
        return false;
      const auto *base = getCompletionSignalPeerPtr(peer);
      return flagcxAtomic::validSlot(
          base, size_t(signalCount) * sizeof(CompletionWord),
          AtomicOp::FetchAdd, flagcxDeviceMemoryAccessIntentReadWrite);
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t *getSignalPeerPtr(int peer) const {
      return signalPeerPtrs ? signalPeerPtrs[peer] : nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC CompletionWord *
    getCompletionSignalPeerPtr(int peer) const {
      return this->getDirectSignalPeerPtr(*this, peer);
    }

    FLAGCX_DEVICE_INLINE_FUNC CompletionWord *
    getCompletionSignalBuffer() const {
      return this->getDirectSignalBuffer(*this);
    }

    FLAGCX_DEVICE_INLINE_FUNC CompletionWord *
    getCompletionCounterBuffer() const {
      return this->getDirectCounterBuffer(*this);
    }

    FLAGCX_DEVICE_INLINE_FUNC bool usesDirectP2pSignals() const {
      return useP2pSignals != 0;
    }

    FLAGCX_DEVICE_INLINE_FUNC bool isOneSidedTransportReady() const {
      return netOneSidedReady != 0;
    }

    FLAGCX_DEVICE_INLINE_FUNC bool validCounterStorage() const {
      return counterCount > 0 && contextCount > 0 && counterBuffer &&
             flagcxAtomic::validSlot(
                 getCompletionCounterBuffer(),
                 size_t(counterCount) * sizeof(CompletionWord),
                 AtomicOp::FetchAdd, flagcxDeviceMemoryAccessIntentReadWrite);
    }

    // Populate from host-side handle (deferred template avoids forward-decl)
    template <typename DI>
    static FLAGCX_HOST_DEVICE_INLINE_FUNC void
    populateFromInternal(Comm &dc, const DI &di) {
      DefaultNetProviderPolicy<PlatformTag>::initComm(dc, di);
      dc.rank = di.rank;
      dc.nRanks = di.nRanks;
      dc.intraRank = di.intraRank;
      dc.intraSize = di.intraSize;
      for (int i = 0; i < di.contextCount; i++)
        dc.fifoBuffers[i] = di.fifoBuffers[i];
      dc.barrierPeers = di.barrierPeers;
      dc.epochBuffer = di.epochBuffer;
      dc.nBarriers = di.nBarriers;
      dc.nInterPeers = di.nInterPeers;
      dc.teamRank = di.teamRank;
      dc.nTeamRanks = di.nTeamRanks;
      dc.barrierSignalBase = di.barrierSignalBase;
      dc.interBarrierCount = di.interBarrierCount;
      dc.signalBuffer = di.signalBuffer;
      dc.localSignalBuffer = di.localSignalBuffer;
      dc.shadowBuffer = di.shadowBuffer;
      dc.counterBuffer =
          di.counterDeviceBuffer ? di.counterDeviceBuffer : di.counterBuffer;
      dc.populateCompletion(di);
      dc.signalCount = di.signalCount;
      dc.counterCount = di.counterCount;
      dc.contextCount = di.contextCount;
      dc.signalPeerPtrs = di.signalPeerPtrs;
      dc.netOneSidedReady = di.netOneSidedReady;
      dc.netSignalReady = di.netSignalReady;
      dc.netPutValueReady = di.netPutValueReady;
      dc.useP2pSignals = di.useP2pSignals;
    }
  };

  // ---- Coop types: aliased from PlatformTraits ----
  using CoopBlock = typename PlatformTraits<PlatformTag>::CoopBlock;
  template <int N>
  using CoopTile = typename PlatformTraits<PlatformTag>::template CoopTile<N>;
  using CoopThread = typename PlatformTraits<PlatformTag>::CoopThread;
  using CoopWarp = typename PlatformTraits<PlatformTag>::CoopWarp;
  using CoopTileSpan = typename PlatformTraits<PlatformTag>::CoopTileSpan;
  using CoopLanes = typename PlatformTraits<PlatformTag>::CoopLanes;
  using CoopAny = typename PlatformTraits<PlatformTag>::CoopAny;

  // ---- Barrier handles ----
  struct IntraBarrierHandle {
    int nBarriers;
  };
  struct InterBarrierHandle {
    int placeholder;
  };

  // ---- DescriptorSmem: empty on fallback ----
  struct DescriptorSmem {};

  // ---- Barrier alias: delegates to standalone Barrier<Backend, Tag>
  // ----
  using BarrierNotification = flagcxCompletion::PushAtomic;
  template <typename Tag, typename Coop>
  using Barrier = ::Barrier<DefaultBackend<PlatformTag>, Tag, Coop>;

  // ============================================================
  // Proxy transport: FIFO encoding, producer gate, and completion domain.
  // ============================================================
  struct ProxyProvider {

    // Build trd common header: prim(4) | peerRank(20) | primSpecific(36)
    FLAGCX_DEVICE_INLINE_FUNC
    static uint64_t buildTrd(uint64_t prim, uint64_t peerRank,
                             uint64_t primSpecific) {
      return ((prim & flagcxTriggerMask(flagcxDeviceTriggerBitsPrim))
              << flagcxDeviceTriggerOffPrim) |
             ((peerRank & flagcxTriggerMask(flagcxDeviceTriggerBitsPeerRank))
              << flagcxDeviceTriggerOffPeerRank) |
             primSpecific;
    }

    FLAGCX_DEVICE_INLINE_FUNC static bool fifoWordBefore(CompletionWord lhs,
                                                         CompletionWord rhs) {
      return CompletionStorage::before(lhs, rhs);
    }

    FLAGCX_DEVICE_INLINE_FUNC static flagcxResult_t
    fifoTerminalStatus(uint64_t *buffer) {
      return static_cast<flagcxResult_t>(
          Atomic::load(&buffer[flagcxFifoIdxTerminalStatus],
                       flagcxDeviceMemoryOrderAcquire));
    }

    // Enqueue a trigger into the device FIFO buffer.
    // Atomically reserves a slot, waits for space, writes 3 words.
    FLAGCX_DEVICE_INLINE_FUNC
    static flagcxResult_t fifoEnqueue(void *fifoBuffer, uint64_t fstVal,
                                      uint64_t sndVal, uint64_t trdVal) {
      uint64_t *buffer = (uint64_t *)fifoBuffer;
      CompletionWord *producerState = reinterpret_cast<CompletionWord *>(
          &buffer[flagcxFifoIdxProducerState]);
      if (!flagcxFifoProducerTryEnter<Atomic>(producerState)) {
        flagcxResult_t terminal = fifoTerminalStatus(buffer);
        return terminal == flagcxSuccess ? flagcxInternalError : terminal;
      }
      uint64_t capacity = Atomic::load(&buffer[flagcxFifoIdxCapacity],
                                       flagcxDeviceMemoryOrderRelaxed);

      // 1. Atomically reserve a slot
      CompletionWord *produced =
          reinterpret_cast<CompletionWord *>(&buffer[flagcxFifoIdxProduced]);
      CompletionWord *consumed =
          reinterpret_cast<CompletionWord *>(&buffer[flagcxFifoIdxConsumed]);
      CompletionWord mySlot = Atomic::fetchAdd(produced, CompletionWord{1},
                                               flagcxDeviceMemoryOrderAcqRel);

      // 2. Wait until there's space (mySlot - consumed < capacity)
      int iter = 0;
      while ((CompletionWord)(mySlot -
                              Atomic::load(consumed,
                                           flagcxDeviceMemoryOrderAcquire)) >=
             (CompletionWord)capacity) {
        flagcxResult_t terminal = fifoTerminalStatus(buffer);
        if (terminal != flagcxSuccess) {
          flagcxFifoProducerLeave<Atomic>(producerState);
          return terminal;
        }
        Intrin::spinBackoff(iter++);
      }

      // A terminal error may be published after the slot reservation but before
      // the FIFO becomes full. Leave the sequence hole unpublished; terminal
      // cleanup waits for this producer reference and then advances all failed
      // reservations to the stable produced value.
      flagcxResult_t terminal = fifoTerminalStatus(buffer);
      if (terminal != flagcxSuccess) {
        flagcxFifoProducerLeave<Atomic>(producerState);
        return terminal;
      }

      // 3. Compute slot index and get pointers to slot's 3 uint64_t fields
      uint64_t idx = (uint64_t)mySlot % capacity;
      uint64_t *slotFst =
          buffer + flagcxFifoIdxData +
          idx * (sizeof(flagcxDeviceTrigger) / sizeof(uint64_t));
      uint64_t *slotSnd = slotFst + 1;
      uint64_t *slotTrd = slotFst + 2;

      // 4. Write fst, snd (payload, relaxed)
      Atomic::store(slotFst, fstVal, flagcxDeviceMemoryOrderRelaxed);
      Atomic::store(slotSnd, sndVal, flagcxDeviceMemoryOrderRelaxed);

      // 5. Write trd with valid bit (release ensures payload visible before
      // control)
#if defined(USE_PPU_ADAPTOR)
      (void)Atomic::exchange(slotTrd, trdVal | flagcxDeviceTriggerValidMask,
                             flagcxDeviceMemoryOrderRelease);
#else
      Atomic::store(slotTrd, trdVal | flagcxDeviceTriggerValidMask,
                    flagcxDeviceMemoryOrderRelease);
#endif

      flagcxFifoProducerLeave<Atomic>(producerState);
      return flagcxSuccess;
    }

    // Flush: snapshot produced, then spin until completed >= snapshot.
    // The CPU proxy advances 'completed' after IB test() confirms each op done.
    // This replaces the old PrimWait+streamSynchronize approach that caused
    // deadlocks.
    FLAGCX_DEVICE_INLINE_FUNC
    static flagcxResult_t fifoFlush(void *fifoBuffer) {
      uint64_t *buffer = (uint64_t *)fifoBuffer;
      flagcxResult_t terminal = fifoTerminalStatus(buffer);
      if (terminal != flagcxSuccess)
        return terminal;
      CompletionWord *produced =
          reinterpret_cast<CompletionWord *>(&buffer[flagcxFifoIdxProduced]);
      CompletionWord *completed =
          reinterpret_cast<CompletionWord *>(&buffer[flagcxFifoIdxCompleted]);
      CompletionWord snapshot =
          Atomic::load(produced, flagcxDeviceMemoryOrderAcquire);
      int iter = 0;
      while (fifoWordBefore(
          Atomic::load(completed, flagcxDeviceMemoryOrderAcquire), snapshot)) {
        terminal = fifoTerminalStatus(buffer);
        if (terminal != flagcxSuccess)
          return terminal;
        Intrin::spinBackoff(iter++);
      }
      // Terminal cleanup can retire a failed reservation by advancing
      // completed. Observe the preceding error publication as well.
      return fifoTerminalStatus(buffer);
    }

    // Wait: just flush (no PrimWait enqueue needed with completion-based
    // flush).
    FLAGCX_DEVICE_INLINE_FUNC
    static flagcxResult_t fifoWait(void *fifoBuffer) {
      return fifoFlush(fifoBuffer);
    }

    FLAGCX_DEVICE_INLINE_FUNC static void
    validateCompletionId(int signalCount, int counterCount, int slot,
                         uint64_t bufferType) {
      int count = bufferType == 0 ? signalCount : counterCount;
      if (bufferType > 1 || slot < 0 || slot >= count ||
          uint64_t(slot) >= flagcxDeviceTriggerCompletionCapacity)
        FLAGCX_DEVICE_TRAP();
    }

    FLAGCX_DEVICE_INLINE_FUNC static uint64_t
    completionControl(int slot, uint64_t bufferType) {
      return (uint64_t(flagcxDeviceTriggerFormatVersion)
              << flagcxDeviceTriggerOffFormatVersion) |
             (bufferType << flagcxDeviceTriggerOffBufferType) |
             (uint64_t(slot) << flagcxDeviceTriggerOffSignalIdx);
    }

    FLAGCX_DEVICE_INLINE_FUNC static flagcxResult_t
    enqueueSignal(void *fifoBuffer, int signalCount, int counterCount,
                  int signalIdx, uint64_t value, int peer, uint64_t bufferType,
                  flagcxDevicePrim prim = flagcxDevicePrimSignal) {
      validateCompletionId(signalCount, counterCount, signalIdx, bufferType);
      if (peer < 0 ||
          uint64_t(peer) > flagcxTriggerMask(flagcxDeviceTriggerBitsPeerRank))
        FLAGCX_DEVICE_TRAP();
      return fifoEnqueue(
          fifoBuffer, 0, value,
          buildTrd(prim, peer, completionControl(signalIdx, bufferType)));
    }

    FLAGCX_DEVICE_INLINE_FUNC static void
    waitSignalValue(void *fifoBuffer, uint64_t *signalBuffer, int index,
                    uint64_t expected) {
      uint64_t current =
          Atomic::load(&signalBuffer[index], flagcxDeviceMemoryOrderAcquire);
      int iter = 0;
      while (current < expected) {
        if (fifoBuffer != nullptr &&
            Atomic::load(&((uint64_t *)fifoBuffer)[flagcxFifoIdxTerminalStatus],
                         flagcxDeviceMemoryOrderAcquire) != flagcxSuccess)
          break;
        Intrin::spinBackoff(iter++);
        current =
            Atomic::load(&signalBuffer[index], flagcxDeviceMemoryOrderAcquire);
      }
    }
  };

  // ============================================================
  // Net: a DevComm selects Proxy FIFO or a platform GDA provider.
  // ============================================================
  struct Net {
#if FLAGCX_DEVICE_HAS_NET_TRANSPORT
    using Completion =
        PutCompletion<CompletionMechanism::Atomic, CompletionMechanism::Atomic>;
#endif
    Comm _dc;
    void *fifoBuffer;
    uint64_t *signalBuffer;
    uint64_t *shadowBuffer;
    uint64_t *counterBuffer;
    int signalCount;
    int counterCount;
    int _contextId;
    flagcxDevNetResourceSharingMode_t _sharingMode;
    int teamRank;
    int nTeamRanks;
    int barrierSignalBase;

    // Operation tags follow NCCL GIN's per-operation dispatch pattern. The
    // Proxy implementation remains the only compiled specialization for now.
    struct PutOp {
      template <typename NetT, typename... Args>
      FLAGCX_DEVICE_INLINE_FUNC static void
      proxy(DefaultNetContext, const NetT &net, Args &&...args) {
        net.proxyPut(static_cast<Args &&>(args)...);
      }
    };
    struct GetOp {
      template <typename NetT, typename... Args>
      FLAGCX_DEVICE_INLINE_FUNC static void
      proxy(DefaultNetContext, const NetT &net, Args &&...args) {
        net.proxyGet(static_cast<Args &&>(args)...);
      }
    };
    struct PutValueOp {
      template <typename NetT, typename... Args>
      FLAGCX_DEVICE_INLINE_FUNC static void
      proxy(DefaultNetContext, const NetT &net, Args &&...args) {
        net.proxyPutValue(static_cast<Args &&>(args)...);
      }
    };
    struct SignalOp {
      template <typename NetT, typename... Args>
      FLAGCX_DEVICE_INLINE_FUNC static void
      proxy(DefaultNetContext, const NetT &net, Args &&...args) {
        net.proxySignal(static_cast<Args &&>(args)...);
      }
    };
    struct FlushOp {
      template <typename NetT, typename... Args>
      FLAGCX_DEVICE_INLINE_FUNC static void
      proxy(DefaultNetContext, const NetT &net, Args &&...args) {
        net.proxyFlush(static_cast<Args &&>(args)...);
      }
    };
    struct WaitSignalOp {
      template <typename NetT, typename... Args>
      FLAGCX_DEVICE_INLINE_FUNC static void
      proxy(DefaultNetContext, const NetT &net, Args &&...args) {
        net.proxyWaitSignal(static_cast<Args &&>(args)...);
      }
    };
    struct ReadSignalOp {
      template <typename NetT, typename... Args>
      FLAGCX_DEVICE_INLINE_FUNC static uint64_t
      proxy(DefaultNetContext, const NetT &net, Args &&...args) {
        return net.proxyReadSignal(static_cast<Args &&>(args)...);
      }
    };
    struct ResetSignalOp {
      template <typename NetT, typename... Args>
      FLAGCX_DEVICE_INLINE_FUNC static void
      proxy(DefaultNetContext, const NetT &net, Args &&...args) {
        net.proxyResetSignal(static_cast<Args &&>(args)...);
      }
    };
    struct WaitCounterOp {
      template <typename NetT, typename... Args>
      FLAGCX_DEVICE_INLINE_FUNC static void
      proxy(DefaultNetContext, const NetT &net, Args &&...args) {
        net.proxyWaitCounter(static_cast<Args &&>(args)...);
      }
    };
    struct ReadCounterOp {
      template <typename NetT, typename... Args>
      FLAGCX_DEVICE_INLINE_FUNC static uint64_t
      proxy(DefaultNetContext, const NetT &net, Args &&...args) {
        return net.proxyReadCounter(static_cast<Args &&>(args)...);
      }
    };
    struct ResetCounterOp {
      template <typename NetT, typename... Args>
      FLAGCX_DEVICE_INLINE_FUNC static void
      proxy(DefaultNetContext, const NetT &net, Args &&...args) {
        net.proxyResetCounter(static_cast<Args &&>(args)...);
      }
    };

    FLAGCX_DEVICE_INLINE_FUNC
    Net(const Comm &dc, int contextIndex,
        flagcxDevNetResourceSharingMode_t sharingMode =
            flagcxDevNetResourceSharingDevice)
        : _dc(dc), fifoBuffer(nullptr), signalBuffer(dc.signalBuffer),
          shadowBuffer(dc.shadowBuffer), counterBuffer(dc.counterBuffer),
          signalCount(dc.signalCount), counterCount(dc.counterCount),
          _sharingMode(sharingMode) {
      if (!flagcxDevNetResourceSharingModeValid(sharingMode))
        FLAGCX_DEVICE_TRAP();
      int cnt = (dc.contextCount > 0) ? dc.contextCount : 1;
      _contextId = contextIndex % cnt;
      if (dc.contextCount > 0 && _contextId >= 0)
        fifoBuffer = dc.fifoBuffers[_contextId];
      teamRank = dc.teamRank;
      nTeamRanks = dc.nTeamRanks;
      barrierSignalBase = dc.barrierSignalBase;
    }

    FLAGCX_DEVICE_INLINE_FUNC int getContextId() const { return _contextId; }

    FLAGCX_DEVICE_INLINE_FUNC flagcxDevNetResourceSharingMode_t
    getResourceSharingMode() const {
      return _sharingMode;
    }

    FLAGCX_DEVICE_INLINE_FUNC DefaultNetContext context() const {
      DefaultNetContext ctx =
          DefaultNetProviderPolicy<PlatformTag>::makeContext(_dc, fifoBuffer,
                                                             _contextId);
      ctx.resourceSharingMode = _sharingMode;
      return ctx;
    }

    // The physical context stride includes the private INTER barrier slots.
    FLAGCX_DEVICE_INLINE_FUNC bool validUserSignal(flagcxDevSignal_t id) const {
      const int count =
          _dc.interBarrierCount > 0 ? barrierSignalBase : signalCount;
      return count > 0 && id < static_cast<flagcxDevSignal_t>(count);
    }

    FLAGCX_DEVICE_INLINE_FUNC CompletionWord *
    getSignalPtr(flagcxDevSignal_t signalId) const {
      if (!validUserSignal(signalId))
        return nullptr;
      return &_dc.getCompletionSignalBuffer()[_contextId * signalCount +
                                              (int)signalId];
    }

    FLAGCX_DEVICE_INLINE_FUNC CompletionWord *
    getPeerSignalPtr(int localPeer, flagcxDevSignal_t signalId) const {
      if (!validUserSignal(signalId))
        return nullptr;
      CompletionWord *peerBuffer = _dc.getCompletionSignalPeerPtr(localPeer);
      return peerBuffer ? &peerBuffer[_contextId * signalCount + (int)signalId]
                        : nullptr;
    }

    FLAGCX_DEVICE_INLINE_FUNC CompletionWord *
    getCounterPtr(flagcxDevCounter_t counterId) const {
      CompletionWord *base = _dc.getCompletionCounterBuffer();
      if (!_dc.validCounterStorage() || counterId >= unsigned(counterCount) ||
          _contextId < 0 || _contextId >= _dc.contextCount)
        return nullptr;
      return base + size_t(_contextId) * counterCount + counterId;
    }

    FLAGCX_DEVICE_INLINE_FUNC bool isIntraPeer(int peer) const {
      int intraBase = _dc.rank - _dc.intraRank;
      return peer >= intraBase && peer < intraBase + _dc.intraSize;
    }

    // Proxy MRs can be registered after this Net was cached. The FIFO
    // belongs to the context; validProxyWindow checks each registration
    // at submission. GDA still requires a published transport at creation.
    FLAGCX_DEVICE_INLINE_FUNC bool isDataTransportReady() const {
      return (!context().useGda || _dc.isOneSidedTransportReady()) && isValid();
    }

    FLAGCX_DEVICE_INLINE_FUNC bool supportsGet(const Team &, int) const {
      // The only compiled GDA provider implements writes, not GetOp.
      return !context().useGda && isDataTransportReady();
    }

    FLAGCX_DEVICE_INLINE_FUNC bool canSignal(int localPeer) const {
      if (context().useGda)
        return isValid();
      if (_dc.p2pSignalSupport(localPeer))
        return true;
      return _dc.netSignalReady && isValid();
    }

    FLAGCX_DEVICE_INLINE_FUNC bool isValid() const {
      const bool proxyReady =
          (signalCount == 0 || _dc.getCompletionSignalBuffer() != nullptr) &&
          (counterCount == 0 || _dc.validCounterStorage()) &&
          fifoBuffer != nullptr;
      return DefaultNetDispatch<PlatformTag>::isValid(context(), *this,
                                                      proxyReady);
    }

    FLAGCX_DEVICE_INLINE_FUNC CompletionWord
    loadSignalValue(int idx, flagcxDeviceMemoryOrder_t order) const {
      CompletionWord value = CompletionStorage::template loadCompletion<Atomic>(
          _dc.getCompletionSignalBuffer(), signalBuffer, idx, order);
      if (_dc.localSignalBuffer != nullptr)
        value += static_cast<CompletionWord>(
            Atomic::load(&_dc.localSignalBuffer[idx], order));
      return value;
    }

    FLAGCX_DEVICE_INLINE_FUNC CompletionWord
    loadCounterValue(int idx, flagcxDeviceMemoryOrder_t order) const {
      // The proxy and device never perform RMWs on the same allocation.
      // Acquire both publications before reporting their modular sum.
      const CompletionWord direct =
          Atomic::load(&_dc.getCompletionCounterBuffer()[idx], order);
      const uint64_t proxy = Atomic::load(&counterBuffer[idx], order);
      return static_cast<CompletionWord>(direct +
                                         static_cast<CompletionWord>(proxy));
    }

    FLAGCX_DEVICE_INLINE_FUNC void completeCounter(flagcxDevCounter_t counterId,
                                                   uint64_t delta) const {
      CompletionWord *ptr = getCounterPtr(counterId);
      if (!ptr)
        return flagcxRejectDeviceOperation();
      Atomic::fetchAdd(ptr, CompletionStorage::completionValue(delta),
                       flagcxDeviceMemoryOrderRelease);
    }

    FLAGCX_DEVICE_INLINE_FUNC static void
    validateCompletionValue(uint64_t value) {
      // The public ABI stays uint64_t. A 32-bit completion specialization
      // rejects values it cannot represent instead of truncating them.
      CompletionStorage::validate(value);
    }

    FLAGCX_DEVICE_INLINE_FUNC static void validateCompletionBits(int bits) {
      CompletionStorage::validateBits(bits);
    }

    // ---- Two-sided FIFO encoders ----
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t
    enqueueFifoTerm(int totalCoops) const {
      return ProxyProvider::fifoEnqueue(
          fifoBuffer, (uint64_t)totalCoops, 0,
          ProxyProvider::buildTrd(flagcxDevicePrimTerm, 0, 0));
    }

    // A DevComm selects one Net backend. Two-sided operations belong only to
    // Proxy; GDA does not silently submit them through the Proxy FIFO.
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t requireProxyFifo() const {
      if (context().useGda)
        return flagcxNotSupported;
      return fifoBuffer != nullptr ? flagcxSuccess : flagcxInvalidUsage;
    }

    // ---- Two-sided Coop-scope operations ----
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t
    enqueueSendRecv(flagcxDevicePrim prim, const Window &mem, size_t offset,
                    size_t count, flagcxDataType_t datatype, int peer) const {
      // The FIFO carries an element count, but the view is bounded in bytes.
      const size_t width = flagcxDeviceTypeSize(datatype);
      if (!flagcxValidByteProduct(count, width) ||
          count > flagcxTriggerMask(flagcxDeviceTriggerBitsCount) || peer < 0 ||
          peer >= _dc.getSize() ||
          uint64_t(peer) > flagcxTriggerMask(flagcxDeviceTriggerBitsPeerRank) ||
          !mem.validRange(offset, count * width, mem.intraRank))
        return flagcxInvalidArgument;

      // Empty messages must still match their peer. Use a valid base address
      // even when the requested empty interval starts at the end of the view.
      void *ptr = mem.getLocalPointer(count ? offset : 0);
      if (!ptr ||
          count * width > UINTPTR_MAX - reinterpret_cast<uintptr_t>(ptr))
        return flagcxInvalidUsage;
      const uint64_t control =
          (uint64_t(datatype) << flagcxDeviceTriggerOffDatatype) |
          (uint64_t(count) << flagcxDeviceTriggerOffCount);
      return ProxyProvider::fifoEnqueue(
          fifoBuffer, reinterpret_cast<uintptr_t>(ptr), 0,
          ProxyProvider::buildTrd(prim, peer, control));
    }

    // Group members issue one logical operation. Only the leader validates
    // and submits it, including when the request is rejected before enqueue.
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t
    twoSided(flagcxDevicePrim prim, Coop coop, const Window *mem = nullptr,
             size_t offset = 0, size_t count = 0,
             flagcxDataType_t datatype = flagcxUint8, int peer = 0) const {
      const int size = coop.size();
      const int rank = coop.threadRank();
      if (size <= 0)
        return flagcxInvalidArgument;
      // Iluvatar blocks expose a full wave mask even when multiple waves
      // participate. Only a group within one wave can use that mask.
      const flagcxLaneMask_t mask = size > 1 && size <= Intrin::simtWidth
                                        ? platformGroupMask(&coop, 0)
                                        : 0;
      // A block can run disjoint groups concurrently. Use the physical
      // leader's slot, including for interleaved lane masks.
      int leader = int(FLAGCX_THREAD_IDX_X) - rank;
#if (defined(USE_NVIDIA_ADAPTOR) && defined(__CUDA_ARCH__)) ||                 \
    defined(FLAGCX_PPU_DEVICE_COMPILE)
      // Only blocks and spans need scratch on platforms with shuffle.
      constexpr int slots = 1024 / Intrin::simtWidth;
      leader /= Intrin::simtWidth;
#else
      constexpr int slots = 1024;
      if (mask) {
        leader =
            int(FLAGCX_THREAD_IDX_X) / Intrin::simtWidth * Intrin::simtWidth;
        for (flagcxLaneMask_t lanes = mask; !(lanes & 1); lanes >>= 1)
          ++leader;
      }
#endif
      if (size > 1 && unsigned(leader) >= unsigned(slots))
        return flagcxNotSupported;
      coop.sync();
      flagcxResult_t result = flagcxSuccess;
      if (rank == 0) {
        result = requireProxyFifo();
        if (result == flagcxSuccess) {
          if (prim == flagcxDevicePrimWait)
            result = ProxyProvider::fifoWait(fifoBuffer);
          else if (prim == flagcxDevicePrimTerm)
            result = enqueueFifoTerm((FLAGCX_GRID_DIM_X * FLAGCX_BLOCK_DIM_X) /
                                     size);
          else
            result = enqueueSendRecv(prim, *mem, offset, count, datatype, peer);
        }
      }
      if (size == 1)
        return result;
#if (defined(USE_NVIDIA_ADAPTOR) && defined(__CUDA_ARCH__)) ||                 \
    defined(FLAGCX_PPU_DEVICE_COMPILE)
      if (mask) {
        coop.sync();
        return CoopOps::broadcast(CoopLanes{mask}, result, 0);
      }
#endif
      // The last sync keeps the leader from reusing the slot while
      // another group member is still reading the previous result.
      static_assert(flagcxNumResults <= 256, "FIFO result exceeds one byte");
#ifdef FLAGCX_SCRATCHPAD_MEMORY
      FLAGCX_SCRATCHPAD_MEMORY uint8_t results[slots];
#else
      static uint8_t results[slots];
#endif
      if (rank == 0)
        results[leader] = static_cast<uint8_t>(result);
      coop.sync();
      result = static_cast<flagcxResult_t>(results[leader]);
      coop.sync();
      return result;
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t send(Coop coop, Window mem,
                                                  size_t offset, size_t count,
                                                  flagcxDataType_t datatype,
                                                  int peer) const {
      return twoSided(flagcxDevicePrimSend, coop, &mem, offset, count, datatype,
                      peer);
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t recv(Coop coop, Window mem,
                                                  size_t offset, size_t count,
                                                  flagcxDataType_t datatype,
                                                  int peer) const {
      return twoSided(flagcxDevicePrimRecv, coop, &mem, offset, count, datatype,
                      peer);
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t term(Coop coop) const {
      return twoSided(flagcxDevicePrimTerm, coop);
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t wait(Coop coop) const {
      return twoSided(flagcxDevicePrimWait, coop);
    }

    // ---- One-sided FIFO encoders ----
    FLAGCX_DEVICE_INLINE_FUNC static uint64_t
    transferParameters(size_t srcOffset, size_t dstOffset, size_t size,
                       int peer, int srcMrIdx, int dstMrIdx,
                       uint32_t signalValue = 0) {
      if (!flagcxProxyAddressFits(srcMrIdx, srcOffset) ||
          !flagcxProxyAddressFits(dstMrIdx, dstOffset) ||
          size > flagcxTriggerMask(flagcxDeviceTriggerBitsSize) || peer < 0 ||
          uint64_t(peer) > flagcxTriggerMask(flagcxDeviceTriggerBitsPeerRank) ||
          signalValue >
              flagcxTriggerMask(flagcxDeviceTriggerBitsSignalValuePut))
        FLAGCX_DEVICE_TRAP();
      return (uint64_t(size) << flagcxDeviceTriggerOffSize) |
             (uint64_t(srcMrIdx) << flagcxDeviceTriggerOffSrcMrIdx) |
             (uint64_t(dstMrIdx) << flagcxDeviceTriggerOffDstMrIdx) |
             (uint64_t(signalValue) << flagcxDeviceTriggerOffSignalValuePut);
    }

    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t
    enqueueFifoPut(size_t srcOffset, size_t dstOffset, size_t size, int peer,
                   int srcMrIdx, int dstMrIdx) const {
      uint64_t fstValue =
          (uint64_t(srcOffset) << flagcxDeviceTriggerOffSrcOffset) |
          (uint64_t(dstOffset) << flagcxDeviceTriggerOffDstOffset);
      uint64_t sndValue = transferParameters(srcOffset, dstOffset, size, peer,
                                             srcMrIdx, dstMrIdx);
      return ProxyProvider::fifoEnqueue(
          fifoBuffer, fstValue, sndValue,
          ProxyProvider::buildTrd(flagcxDevicePrimPut, peer,
                                  ProxyProvider::completionControl(0, 0)));
    }

    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t
    enqueueFifoGet(size_t srcOffset, size_t dstOffset, size_t size, int peer,
                   int srcMrIdx, int dstMrIdx) const {
      uint64_t fstValue =
          (uint64_t(srcOffset) << flagcxDeviceTriggerOffSrcOffset) |
          (uint64_t(dstOffset) << flagcxDeviceTriggerOffDstOffset);
      uint64_t sndValue = transferParameters(srcOffset, dstOffset, size, peer,
                                             srcMrIdx, dstMrIdx);
      return ProxyProvider::fifoEnqueue(
          fifoBuffer, fstValue, sndValue,
          ProxyProvider::buildTrd(flagcxDevicePrimGet, peer,
                                  ProxyProvider::completionControl(0, 0)));
    }

    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t
    enqueueFifoSignalRaw(int signalIdx, int peer) const {
      return ProxyProvider::enqueueSignal(fifoBuffer, signalCount, counterCount,
                                          signalIdx, 1, peer, 0);
    }

    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t enqueueFifoSignal(
        int signalIdx, uint32_t value, int peer, uint64_t bufferType) const {
      return ProxyProvider::enqueueSignal(fifoBuffer, signalCount, counterCount,
                                          signalIdx, value, peer, bufferType);
    }

    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t enqueueFifoSignalValue(
        int signalIdx, uint64_t value, int peer, uint64_t bufferType) const {
      return ProxyProvider::enqueueSignal(fifoBuffer, signalCount, counterCount,
                                          signalIdx, value, peer, bufferType,
                                          flagcxDevicePrimSignalValue);
    }

    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t enqueueFifoPutValue(
        size_t dstOffset, uint64_t value, int peer, int dstMrIdx) const {
      uint64_t fstValue = uint64_t(dstOffset) &
                          flagcxTriggerMask(flagcxDeviceTriggerBitsDstOffset);
      uint64_t trdSpecific = uint64_t(dstMrIdx)
                             << flagcxDeviceTriggerOffPutValueDstMrIdx;
      return ProxyProvider::fifoEnqueue(
          fifoBuffer, fstValue, value,
          ProxyProvider::buildTrd(flagcxDevicePrimPutValue, peer, trdSpecific));
    }

    FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t enqueueFifoPutSignal(
        size_t srcOffset, size_t dstOffset, size_t size, int signalIdx,
        uint32_t signalValue, int peer, int srcMrIdx, int dstMrIdx) const {
      ProxyProvider::validateCompletionId(signalCount, counterCount, signalIdx,
                                          0);
      uint64_t fstValue =
          (uint64_t(srcOffset) << flagcxDeviceTriggerOffSrcOffset) |
          (uint64_t(dstOffset) << flagcxDeviceTriggerOffDstOffset);
      uint64_t sndValue = transferParameters(srcOffset, dstOffset, size, peer,
                                             srcMrIdx, dstMrIdx, signalValue);
      return ProxyProvider::fifoEnqueue(
          fifoBuffer, fstValue, sndValue,
          ProxyProvider::buildTrd(
              flagcxDevicePrimPutSignal, peer,
              ProxyProvider::completionControl(signalIdx, 0)));
    }

    // ---- MR offset helper ----
    FLAGCX_DEVICE_INLINE_FUNC
    static size_t toDataOffset(const Window &win, size_t off) {
      // Use rawPtr (the original buffer VA used for MR registration) rather
      // than getLocalPointer() which may return a VMM flat-mapped VA that
      // differs from the MR-registered VA.
      return (uintptr_t)win.getRawPtr() + off - win.mrBase;
    }

    // ---- Action decomposition helpers ----
    template <typename T>
    FLAGCX_DEVICE_INLINE_FUNC constexpr bool isSignal(T) const {
      return false;
    }
    FLAGCX_DEVICE_INLINE_FUNC constexpr bool
    isSignal(flagcxDevNet_SignalInc) const {
      return true;
    }
    FLAGCX_DEVICE_INLINE_FUNC constexpr bool
    isSignal(flagcxDevNet_SignalAdd) const {
      return true;
    }

    template <typename T>
    FLAGCX_DEVICE_INLINE_FUNC constexpr int getSignalIdx(T) const {
      return 0;
    }
    FLAGCX_DEVICE_INLINE_FUNC constexpr int
    getSignalIdx(flagcxDevNet_SignalInc a) const {
      return a.signal;
    }
    FLAGCX_DEVICE_INLINE_FUNC constexpr int
    getSignalIdx(flagcxDevNet_SignalAdd a) const {
      return a.signal;
    }

    template <typename T>
    FLAGCX_DEVICE_INLINE_FUNC constexpr uint64_t getSignalValue(T) const {
      return 0;
    }
    FLAGCX_DEVICE_INLINE_FUNC constexpr uint64_t
    getSignalValue(flagcxDevNet_SignalInc) const {
      return 1;
    }
    FLAGCX_DEVICE_INLINE_FUNC constexpr uint64_t
    getSignalValue(flagcxDevNet_SignalAdd a) const {
      return a.value;
    }

    template <typename T>
    FLAGCX_DEVICE_INLINE_FUNC void
    enqueueFifoSignalAction(T action, int peer, uint64_t bufferType) const {
      uint64_t value = getSignalValue(action);
      if (value <= flagcxTriggerMask(flagcxDeviceTriggerBitsSignalValue))
        enqueueFifoSignal(getSignalIdx(action), (uint32_t)value, peer,
                          bufferType);
      else
        enqueueFifoSignalValue(getSignalIdx(action), value, peer, bufferType);
    }

    template <typename T>
    FLAGCX_DEVICE_INLINE_FUNC constexpr bool canFuseSignal(T) const {
      return false;
    }
    FLAGCX_DEVICE_INLINE_FUNC constexpr bool
    canFuseSignal(flagcxDevNet_SignalInc) const {
      return true;
    }
    FLAGCX_DEVICE_INLINE_FUNC constexpr bool
    canFuseSignal(flagcxDevNet_SignalAdd a) const {
      return a.value <=
             flagcxTriggerMask(flagcxDeviceTriggerBitsSignalValuePut);
    }

    template <typename T>
    FLAGCX_DEVICE_INLINE_FUNC constexpr bool isCounter(T) const {
      return false;
    }
    FLAGCX_DEVICE_INLINE_FUNC constexpr bool
    isCounter(flagcxDevNet_CounterInc) const {
      return true;
    }

    template <typename T>
    FLAGCX_DEVICE_INLINE_FUNC constexpr int getCounterIdx(T) const {
      return 0;
    }
    FLAGCX_DEVICE_INLINE_FUNC constexpr int
    getCounterIdx(flagcxDevNet_CounterInc a) const {
      return a.counter;
    }

    // ---- Team-scoped peer → world rank resolution ----
    FLAGCX_DEVICE_INLINE_FUNC int teamRankToWorld(Team team, int peer) const {
      return flagcxResolvePeer(team, peer, _dc.rank, _dc.nRanks);
    }

    // Check before the first enqueue, including operations that publish
    // a separate signal or counter after the payload.
    FLAGCX_DEVICE_INLINE_FUNC bool validProxyWindow(const Window &win,
                                                    size_t off, size_t bytes,
                                                    int worldRank) const {
      const uintptr_t base = reinterpret_cast<uintptr_t>(win.getRawPtr());
      if (!flagcxValidRange(off, bytes, win.viewSize) || !win.mrBase ||
          base < win.mrBase ||
          !flagcxValidRange(off, bytes, UINTPTR_MAX - base))
        return false;
      const size_t offset = toDataOffset(win, off);
      // Empty transfers emit no data trigger. Keep the real offset for
      // peer bounds below, but only check the MR index for FIFO encoding.
      if (!flagcxProxyAddressFits(win.mrIndex, bytes ? offset : 0))
        return false;
      // A uniform MR covers the full local view on every rank.
      return win.mrPeerCount == 0 ||
             (win.mrPeerLimits && worldRank >= 0 &&
              worldRank < win.mrPeerCount &&
              flagcxValidRange(offset, bytes, win.mrPeerLimits[worldRank]));
    }

    template <typename RA>
    FLAGCX_DEVICE_INLINE_FUNC bool validProxySignal(RA ra,
                                                    bool direct = false) const {
      if (!isSignal(ra))
        return true;
      const int id = getSignalIdx(ra);
      return (direct || _dc.netSignalReady) && id >= 0 && validUserSignal(id) &&
             uint64_t(id) < flagcxDeviceTriggerCompletionCapacity &&
             uint64_t(CompletionWord(getSignalValue(ra))) == getSignalValue(ra);
    }

    // ---- One-sided: public dispatch and Proxy implementation ----
    template <typename RA, typename LA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_FUNC void
    put(Team team, int peer, Window dst, size_t dstOff, Window src,
        size_t srcOff, size_t bytes, RA ra, LA la, Coop coop, Desc desc,
        flagcxDeviceScope_t ar, flagcxDeviceScope_t es) const {
      int target = teamRankToWorld(team, peer);
      if (!isDataTransportReady() ||
          (!context().useGda &&
           (target < 0 || (!_dc.isOneSidedTransportReady() && isSignal(ra)) ||
            uint64_t(target) >
                flagcxTriggerMask(flagcxDeviceTriggerBitsPeerRank) ||
            !validProxyWindow(src, srcOff, bytes, _dc.rank) ||
            !validProxyWindow(dst, dstOff, bytes, target) ||
            bytes > UINT32_MAX || !validProxySignal(ra) ||
            (isCounter(la) &&
             (getCounterIdx(la) < 0 || getCounterIdx(la) >= counterCount ||
              uint64_t(getCounterIdx(la)) >=
                  flagcxDeviceTriggerCompletionCapacity))))) {
        return flagcxRejectDeviceOperation();
      }
      DefaultNetDispatch<PlatformTag>::template call<PutOp>(
          context(), *this, team, peer, dst, dstOff, src, srcOff, bytes, ra, la,
          coop, desc, ar, es);
    }

    template <typename RA, typename LA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_FUNC void
    proxyPut(Team team, int peer, Window dst, size_t dstOff, Window src,
             size_t srcOff, size_t bytes, RA ra, LA la, Coop coop, Desc desc,
             flagcxDeviceScope_t ar, flagcxDeviceScope_t es) const {
      (void)desc;
      (void)ar;
      (void)es;
      int worldPeer = teamRankToWorld(team, peer);
      coop.sync();
      if (coop.threadRank() == 0) {
        // Empty payloads have no data MR handles at the host Proxy. Keep
        // completion actions on the same FIFO, after any earlier transfers.
        const bool fused = bytes != 0 && canFuseSignal(ra);
        if (bytes != 0) {
          const size_t srcDataOff = toDataOffset(src, srcOff);
          const size_t dstDataOff = toDataOffset(dst, dstOff);
          if (fused)
            enqueueFifoPutSignal(srcDataOff, dstDataOff, bytes,
                                 getSignalIdx(ra), (uint32_t)getSignalValue(ra),
                                 worldPeer, src.getMrIndex(), dst.getMrIndex());
          else
            enqueueFifoPut(srcDataOff, dstDataOff, bytes, worldPeer,
                           src.getMrIndex(), dst.getMrIndex());
        }
        if (!fused && isSignal(ra)) {
          validateCompletionValue(getSignalValue(ra));
          enqueueFifoSignalAction(ra, worldPeer, 0);
        }
        if (isCounter(la))
          enqueueFifoSignal(getCounterIdx(la), 1, 0, 1);
      }
      coop.sync();
    }

    // ---- One-sided: get (Coop-scope, Default only) ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void get(Team team, int peer, Window src,
                                       size_t srcOff, Window dst, size_t dstOff,
                                       size_t bytes, Coop coop) const {
      int target = teamRankToWorld(team, peer);
      if (!supportsGet(team, peer) || target < 0 ||
          uint64_t(target) >
              flagcxTriggerMask(flagcxDeviceTriggerBitsPeerRank) ||
          !validProxyWindow(src, srcOff, bytes, target) ||
          !validProxyWindow(dst, dstOff, bytes, _dc.rank) ||
          bytes > UINT32_MAX) {
        return flagcxRejectDeviceOperation();
      }
      DefaultNetDispatch<PlatformTag>::template call<GetOp>(
          context(), *this, team, peer, src, srcOff, dst, dstOff, bytes, coop);
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    proxyGet(Team team, int peer, Window src, size_t srcOff, Window dst,
             size_t dstOff, size_t bytes, Coop coop) const {
      int worldPeer = teamRankToWorld(team, peer);
      coop.sync();
      if (bytes != 0 && coop.threadRank() == 0) {
        size_t srcDataOff = toDataOffset(src, srcOff);
        size_t dstDataOff = toDataOffset(dst, dstOff);
        enqueueFifoGet(srcDataOff, dstDataOff, bytes, worldPeer,
                       src.getMrIndex(), dst.getMrIndex());
      }
      coop.sync();
    }

    // ---- One-sided: putValue ----
    template <typename T, typename RA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_FUNC void
    putValue(Team team, int peer, Window dst, size_t dstOff, T value, RA ra,
             Coop coop, Desc desc, flagcxDeviceScope_t ar,
             flagcxDeviceScope_t es) const {
      int target = teamRankToWorld(team, peer);
      if (!_dc.isOneSidedTransportReady() || !isValid() ||
          (!context().useGda &&
           (target < 0 ||
            uint64_t(target) >
                flagcxTriggerMask(flagcxDeviceTriggerBitsPeerRank) ||
            !_dc.netPutValueReady || sizeof(T) != sizeof(uint64_t) ||
            !validProxyWindow(dst, dstOff, sizeof(uint64_t), target) ||
            !validProxySignal(ra)))) {
        return flagcxRejectDeviceOperation();
      }
      DefaultNetDispatch<PlatformTag>::template call<PutValueOp>(
          context(), *this, team, peer, dst, dstOff, value, ra, coop, desc, ar,
          es);
    }

    template <typename T, typename RA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_FUNC void
    proxyPutValue(Team team, int peer, Window dst, size_t dstOff, T value,
                  RA ra, Coop coop, Desc desc, flagcxDeviceScope_t ar,
                  flagcxDeviceScope_t es) const {
      (void)desc;
      (void)ar;
      (void)es;
      // The FIFO has no width field. The host always posts eight bytes.
      if (sizeof(T) != sizeof(uint64_t))
        return flagcxRejectDeviceOperation();
      int worldPeer = teamRankToWorld(team, peer);
      coop.sync();
      if (coop.threadRank() == 0) {
        size_t dstDataOff = toDataOffset(dst, dstOff);
        enqueueFifoPutValue(dstDataOff, (uint64_t)value, worldPeer,
                            dst.getMrIndex());
        if (isSignal(ra)) {
          validateCompletionValue(getSignalValue(ra));
          enqueueFifoSignalAction(ra, worldPeer, 0);
        }
      }
      coop.sync();
    }

    // ---- One-sided: signal ----
    template <typename RA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_FUNC void signal(Team team, int peer, RA ra, Coop coop,
                                          Desc desc, flagcxDeviceScope_t ar,
                                          flagcxDeviceScope_t es) const {
      DefaultNetDispatch<PlatformTag>::template call<SignalOp>(
          context(), *this, team, peer, ra, coop, desc, ar, es);
    }

    template <typename RA, typename Coop, typename Desc>
    FLAGCX_DEVICE_INLINE_FUNC void
    proxySignal(Team team, int peer, RA ra, Coop coop, Desc desc,
                flagcxDeviceScope_t ar, flagcxDeviceScope_t es) const {
      (void)desc;
      (void)ar;
      (void)es;
      int worldPeer = teamRankToWorld(team, peer);
      if (worldPeer < 0)
        return flagcxRejectDeviceOperation();
      const int localPeer = worldPeer - (_dc.rank - _dc.intraRank);
      const bool direct = _dc.p2pSignalSupport(localPeer);
      if (!validProxySignal(ra, direct))
        return flagcxRejectDeviceOperation();
      coop.sync();
      if (coop.threadRank() == 0) {
        if (isSignal(ra)) {
          if (direct)
            Atomic::fetchAdd(
                getPeerSignalPtr(localPeer, getSignalIdx(ra)),
                CompletionStorage::completionValue(getSignalValue(ra)),
                flagcxDeviceMemoryOrderRelease);
          else
            enqueueFifoSignalAction(ra, worldPeer, 0);
        }
      }
      coop.sync();
    }

    // ---- flush: drain FIFO (snapshot-spin, no PrimWait) ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    flush(Coop coop, flagcxDeviceMemoryOrder_t order) const {
      DefaultNetDispatch<PlatformTag>::template call<FlushOp>(context(), *this,
                                                              coop, order);
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    proxyFlush(Coop coop, flagcxDeviceMemoryOrder_t order) const {
      (void)order;
      coop.sync();
      if (coop.threadRank() == 0 && fifoBuffer != nullptr) {
        if (ProxyProvider::fifoFlush(fifoBuffer) != flagcxSuccess)
          FLAGCX_DEVICE_TRAP();
      }
      coop.sync();
    }

    // ---- waitSignal: GPU spin on the combined local and network signals ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignal(Coop coop, flagcxDevSignal_t signalId, uint64_t least, int bits,
               flagcxDeviceMemoryOrder_t order) const {
      DefaultNetDispatch<PlatformTag>::template call<WaitSignalOp>(
          context(), *this, coop, signalId, least, bits, order);
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    proxyWaitSignal(Coop coop, flagcxDevSignal_t signalId, uint64_t least,
                    int bits, flagcxDeviceMemoryOrder_t order) const {
      if (!validUserSignal(signalId))
        return flagcxRejectDeviceOperation();
      validateCompletionBits(bits);
      CompletionWord target = CompletionStorage::completionValue(least);
      coop.sync();
      if (coop.threadRank() == 0) {
        int idx = _contextId * signalCount + (int)signalId;
        int iter = 0;
        while (CompletionStorage::waitBefore(loadSignalValue(idx, order),
                                             target)) {
          if (fifoBuffer != nullptr &&
              ProxyProvider::fifoTerminalStatus((uint64_t *)fifoBuffer) !=
                  flagcxSuccess)
            break;
          Intrin::spinBackoff(iter++);
        }
      }
      coop.sync();
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignalMeetShadow(Coop coop, flagcxDevSignal_t signalId, int bits,
                         flagcxDeviceMemoryOrder_t order) const {
      auto shadow = signalShadow(signalId);
      if (!shadow.ptr)
        return flagcxRejectDeviceOperation();
      // The provider owns the collective wait. Make the leader's preceding
      // Increase visible before taking the group's target snapshot.
      coop.sync();
      waitSignal(coop, signalId, shadow.loadShadow(), bits, order);
    }

    template <typename Coop, typename Uint>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitSignalFollowShadow(Coop coop, flagcxDevSignal_t signalId,
                           Uint leastDelta, Uint *before, Uint *delta, int bits,
                           flagcxDeviceMemoryOrder_t order) const {
      auto shadow = signalShadow(signalId);
      if (!shadow.ptr ||
          (sizeof(CompletionWord) == 4 &&
           uint64_t(leastDelta) > flagcxCompletion::maxOutstanding32))
        return flagcxRejectDeviceOperation();
      flagcxCompletion::follow<CompletionWord>(*this, coop, signalId, shadow,
                                               leastDelta, before, delta, bits,
                                               order);
    }

    // ---- Shadow manipulation ----
    FLAGCX_DEVICE_INLINE_FUNC uint64_t *
    getSignalShadowPtr(flagcxDevSignal_t signalId) const {
      if (!validUserSignal(signalId) || !shadowBuffer)
        return nullptr;
      return shadowBuffer +
             flagcxCompletion::offset(_contextId, signalCount, signalId);
    }

    FLAGCX_DEVICE_INLINE_FUNC flagcxCompletion::SignalShadow<CompletionWord>
    signalShadow(flagcxDevSignal_t id) const {
      return {getSignalShadowPtr(id)};
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    increaseSignalShadow(flagcxDevSignal_t signalId, uint64_t delta) const {
      auto shadow = signalShadow(signalId);
      if (!shadow.ptr)
        return flagcxRejectDeviceOperation();
      shadow.storeShadow(
          CompletionStorage::advance(shadow.loadShadow(), delta));
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t
    readSignal(flagcxDevSignal_t signalId, int bits,
               flagcxDeviceMemoryOrder_t order) const {
      return DefaultNetDispatch<PlatformTag>::template call<ReadSignalOp>(
          context(), *this, signalId, bits, order);
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t
    proxyReadSignal(flagcxDevSignal_t signalId, int bits,
                    flagcxDeviceMemoryOrder_t order) const {
      if (!validUserSignal(signalId)) {
        flagcxRejectDeviceOperation();
        return 0;
      }
      validateCompletionBits(bits);
      int idx = _contextId * signalCount + (int)signalId;
      return static_cast<uint64_t>(loadSignalValue(idx, order));
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    resetSignal(flagcxDevSignal_t signalId) const {
      DefaultNetDispatch<PlatformTag>::template call<ResetSignalOp>(
          context(), *this, signalId);
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    proxyResetSignal(flagcxDevSignal_t signalId) const {
      if (!getSignalShadowPtr(signalId))
        return flagcxRejectDeviceOperation();
      int idx = _contextId * signalCount + (int)signalId;
      Atomic::store(&_dc.getCompletionSignalBuffer()[idx], CompletionWord{0},
                    flagcxDeviceMemoryOrderRelease);
      if (_dc.localSignalBuffer != nullptr)
        Atomic::store(&_dc.localSignalBuffer[idx], uint64_t{0},
                      flagcxDeviceMemoryOrderRelease);
      CompletionStorage::template resetProxy<Atomic>(
          signalBuffer, idx, flagcxDeviceMemoryOrderRelease);
      Atomic::store(&shadowBuffer[idx], (uint64_t)0,
                    flagcxDeviceMemoryOrderRelease);
    }

    // ---- Counter: GPU polls the direct and proxy slots at [ctx*N+id] ----
    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    waitCounter(Coop coop, flagcxDevCounter_t counterId, uint64_t least,
                int bits, flagcxDeviceMemoryOrder_t order) const {
      DefaultNetDispatch<PlatformTag>::template call<WaitCounterOp>(
          context(), *this, coop, counterId, least, bits, order);
    }

    template <typename Coop>
    FLAGCX_DEVICE_INLINE_FUNC void
    proxyWaitCounter(Coop coop, flagcxDevCounter_t counterId, uint64_t least,
                     int bits, flagcxDeviceMemoryOrder_t order) const {
      if (!getCounterPtr(counterId))
        return flagcxRejectDeviceOperation();
      validateCompletionBits(bits);
      CompletionWord target = CompletionStorage::completionValue(least);
      coop.sync();
      if (coop.threadRank() == 0) {
        int idx = _contextId * counterCount + (int)counterId;
        int iter = 0;
        while (CompletionStorage::waitBefore(loadCounterValue(idx, order),
                                             target)) {
          if (fifoBuffer != nullptr &&
              ProxyProvider::fifoTerminalStatus((uint64_t *)fifoBuffer) !=
                  flagcxSuccess)
            break;
          Intrin::spinBackoff(iter++);
        }
      }
      coop.sync();
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t
    readCounter(flagcxDevCounter_t counterId, int bits,
                flagcxDeviceMemoryOrder_t order) const {
      return DefaultNetDispatch<PlatformTag>::template call<ReadCounterOp>(
          context(), *this, counterId, bits, order);
    }

    FLAGCX_DEVICE_INLINE_FUNC uint64_t
    proxyReadCounter(flagcxDevCounter_t counterId, int bits,
                     flagcxDeviceMemoryOrder_t order) const {
      if (!getCounterPtr(counterId)) {
        flagcxRejectDeviceOperation();
        return 0;
      }
      validateCompletionBits(bits);
      int idx = _contextId * counterCount + (int)counterId;
      return static_cast<uint64_t>(loadCounterValue(idx, order));
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    resetCounter(flagcxDevCounter_t counterId) const {
      DefaultNetDispatch<PlatformTag>::template call<ResetCounterOp>(
          context(), *this, counterId);
    }

    FLAGCX_DEVICE_INLINE_FUNC void
    proxyResetCounter(flagcxDevCounter_t counterId) const {
      if (!getCounterPtr(counterId))
        return flagcxRejectDeviceOperation();
      int idx = _contextId * counterCount + (int)counterId;
      Atomic::store(&_dc.getCompletionCounterBuffer()[idx], CompletionWord{0},
                    flagcxDeviceMemoryOrderRelease);
      Atomic::store(&counterBuffer[idx], uint64_t{0},
                    flagcxDeviceMemoryOrderRelease);
    }
  };
};

// ============================================================
// Barrier specializations for DefaultBackend<P>
//
// Standalone partial specializations (C++ forbids explicit specialization
// of member templates inside a partial class specialization).
// ============================================================

// CoreX 5.0.1 cannot annotate the combined control flow when both
// pre/post barriers and the caller's transport loops are force-inlined.
// Keep one device call per sync in native kernels. The bitcode library
// retains its usual inlining and export rules.
#if defined(FLAGCX_ILUVATAR_DEVICE_COMPILE) &&                                 \
    !defined(__clang_llvm_bitcode_lib__)
#define FLAGCX_DEFAULT_BARRIER_SYNC FLAGCX_DEVICE_FUNC __attribute__((noinline))
#else
#define FLAGCX_DEFAULT_BARRIER_SYNC FLAGCX_DEVICE_INLINE_FUNC
#endif

// ---- Barrier<DefaultBackend<P>, flagcxTeamTagIntra, Coop> ----
// Thread-striped per-peer inbox barrier using IPC-mapped atomics.
template <typename P, typename Coop>
struct Barrier<DefaultBackend<P>, flagcxTeamTagIntra, Coop> {
  using Atomic = typename PlatformTraits<P>::Atomic;
  using Intrin = typename PlatformTraits<P>::Intrin;
  using Comm = typename CommTraits<DefaultBackend<P>>::Comm;
  using Team = typename CommTraits<DefaultBackend<P>>::Team;
  using Multimem = typename CommTraits<DefaultBackend<P>>::Multimem;

  Coop _coop;
  uint64_t **_peerBuffers;
  int _nRanks, _myRank;
  int _nBarriers;
  uint32_t _ctaIndex;
  uint64_t *_epochBuffer;
  uint64_t _epoch;
  DefaultNetContext _netContext;

  // Default ctor (no-op, for barrier composition)
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier()
      : _coop(), _peerBuffers(nullptr), _nRanks(0), _myRank(0), _nBarriers(0),
        _ctaIndex(0), _epochBuffer(nullptr), _epoch(0), _netContext{} {}

  // Active ctor
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, const Comm &dc, Team team, uint32_t index, bool = false,
          const Multimem & = {})
      : _coop(coop), _peerBuffers(dc.barrierPeers), _nRanks(team.nRanks),
        _myRank(team.rank), _nBarriers(dc.nBarriers), _ctaIndex(index),
        _epochBuffer(dc.epochBuffer), _epoch(0),
        _netContext(DefaultNetProviderPolicy<P>::makeContext(dc, nullptr, 0)) {
    if (!valid() || (dc.intraSize > 0 && _nRanks > dc.intraSize)) {
      _epochBuffer = nullptr;
      flagcxRejectDeviceOperation();
      return;
    }
    for (int peer = 0; peer < _nRanks; ++peer) {
      if (!_peerBuffers[peer]) {
        _epochBuffer = nullptr;
        flagcxRejectDeviceOperation();
        return;
      }
    }
    _epoch = Atomic::load(&_epochBuffer[index], flagcxDeviceMemoryOrderAcquire);
  }

  FLAGCX_DEVICE_INLINE_FUNC bool valid() const {
    return _epochBuffer && _peerBuffers && _nRanks > 0 && _myRank >= 0 &&
           _myRank < _nRanks && _nBarriers > 0 &&
           _ctaIndex < unsigned(_nBarriers) &&
           _ctaIndex < FLAGCX_DEVICE_CTA_COUNT;
  }

  // arrive: thread-striped store epoch+1 to each peer's inbox slot for me
  FLAGCX_DEVICE_INLINE_FUNC void
  arrive(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    if (!valid())
      return flagcxRejectDeviceOperation();
    _coop.sync();
    for (int i = _coop.threadRank(); i < _nRanks - 1; i += _coop.size()) {
      int peer = 1 + _myRank + i;
      if (peer >= _nRanks)
        peer -= _nRanks;
      uint64_t *slot =
          &_peerBuffers[peer][size_t(_myRank) * _nBarriers + _ctaIndex];
      Atomic::store(slot, _epoch + 1, flagcxDeviceMemoryOrderRelease);
    }
  }

  // wait: thread-striped spin on own inbox slots from each peer
  FLAGCX_DEVICE_INLINE_FUNC void
  wait(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    if (!valid())
      return flagcxRejectDeviceOperation();
    // A single local rank has no IPC peer. Advance the local epoch and
    // synchronize the group without polling remote state.
    if (_nRanks == 1) {
      ++_epoch;
      if (_coop.threadRank() == 0)
        Atomic::store(&_epochBuffer[_ctaIndex], _epoch,
                      flagcxDeviceMemoryOrderRelease);
      _coop.sync();
      return;
    }
    const uint64_t start = DefaultNetDispatch<P>::beginBarrierWait(_netContext);
    for (int i = _coop.threadRank(); i < _nRanks - 1; i += _coop.size()) {
      int peer = 1 + _myRank + i;
      if (peer >= _nRanks)
        peer -= _nRanks;
      uint64_t *slot =
          &_peerBuffers[_myRank][size_t(peer) * _nBarriers + _ctaIndex];
      int iter = 0;
      uint64_t current = Atomic::load(slot, flagcxDeviceMemoryOrderAcquire);
      while (current < _epoch + 1) {
        if (!DefaultNetDispatch<P>::continueBarrierWait(_netContext, start))
          break;
        Intrin::spinBackoff(iter++);
        current = Atomic::load(slot, flagcxDeviceMemoryOrderAcquire);
      }
    }
    // Every thread reaches both CTA synchronizations even when one peer fails.
    if (_netContext.useGda)
      _coop.sync();
    if (DefaultNetDispatch<P>::continueBarrierWait(_netContext, start)) {
      _epoch += 1;
      if (_coop.threadRank() == 0)
        Atomic::store(&_epochBuffer[_ctaIndex], _epoch,
                      flagcxDeviceMemoryOrderRelease);
    }
    _coop.sync();
  }

  // sync = arrive + wait
  FLAGCX_DEFAULT_BARRIER_SYNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    arrive(order);
    wait(order);
  }
};

// ---- Barrier<DefaultBackend<P>, flagcxTeamTagInter, Coop> ----
// NCCL GIN-style: all ranks participate, interleaved signal+wait per peer.
// No leader gating. GPU polls device memory signal buffer directly.
// Barrier signals use regular PrimSignal FIFO entries (async, non-blocking
// proxy).
template <typename P, typename Coop>
struct Barrier<DefaultBackend<P>, flagcxTeamTagInter, Coop>
    : DefaultNetProviderPolicy<P>::BarrierState {
  using Comm = typename CommTraits<DefaultBackend<P>>::Comm;
  using Team = typename CommTraits<DefaultBackend<P>>::Team;
  using Net = typename CommTraits<DefaultBackend<P>>::Net;
  using ProxyProvider = typename CommTraits<DefaultBackend<P>>::ProxyProvider;
  using SignalOp = typename Net::SignalOp;
  using WaitSignalOp = typename Net::WaitSignalOp;
  using FlushOp = typename Net::FlushOp;

  Coop _coop;
  void *_fifoBuffer;
  uint64_t *_signalBuffer;
  uint64_t *_shadowBuffer;
  int _signalCount;
  int _contextId;
  int _teamRank;
  int _nTeamRanks;
  int _barrierSignal0; // base signal slot for this barrier instance
  int _stride;         // intraSize — used to compute target global rank
  int _localRank;      // intra-node rank (for rank-to-rank peer mapping)
  flagcxDevNetResourceSharingMode_t _sharingMode;

  // Default ctor (no-op)
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier()
      : _coop(), _fifoBuffer(nullptr), _signalBuffer(nullptr),
        _shadowBuffer(nullptr), _signalCount(0), _contextId(0), _teamRank(0),
        _nTeamRanks(0), _barrierSignal0(0), _stride(0), _localRank(0),
        _sharingMode(flagcxDevNetResourceSharingDevice) {
    DefaultNetProviderPolicy<P>::initBarrier(*this, DefaultNetContext{});
  }

  // Active ctor
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, const Net &net, const Comm &dc, Team, uint32_t index,
          int nInterPeers)
      : _coop(coop), _fifoBuffer(net.fifoBuffer),
        _signalBuffer(net.signalBuffer), _shadowBuffer(net.shadowBuffer),
        _signalCount(net.signalCount), _contextId(net.getContextId()),
        _teamRank(net.teamRank), _nTeamRanks(net.nTeamRanks),
        _barrierSignal0(-1), _stride(dc.intraSize), _localRank(dc.intraRank),
        _sharingMode(net.getResourceSharingMode()) {
    DefaultNetProviderPolicy<P>::initBarrier(*this, net.context());
    // A WORLD session also constructs this half on a single node.
    // Validate the complete reservation before multiplying by the channel.
    if (_teamRank < 0 || _teamRank >= _nTeamRanks ||
        index >= FLAGCX_DEVICE_CTA_COUNT || _contextId < 0 ||
        _contextId >= dc.contextCount)
      return;
    if (_nTeamRanks == 1) {
      _barrierSignal0 = 0;
      return;
    }
    const int base = net.barrierSignalBase;
    if (nInterPeers <= 0 || !_shadowBuffer || !_signalBuffer ||
        !net.context().handle || _stride <= 0 || _localRank < 0 ||
        _localRank >= _stride || dc.interBarrierCount <= 0 ||
        index >= unsigned(dc.interBarrierCount) || base < 0 ||
        base > _signalCount ||
        index >= unsigned((_signalCount - base) / _nTeamRanks))
      return;
    _barrierSignal0 = base + int(index) * _nTeamRanks;
  }

  FLAGCX_DEVICE_INLINE_FUNC DefaultNetContext context() const {
    DefaultNetContext ctx = DefaultNetProviderPolicy<P>::barrierContext(
        *this, _fifoBuffer, _contextId);
    ctx.resourceSharingMode = _sharingMode;
    return ctx;
  }

  // Proxy implementations of the same operations used by Net. Each Barrier
  // lane acts as a one-thread Coop; no block-wide sync belongs inside these.
  FLAGCX_DEVICE_INLINE_FUNC void
  proxySignal(Team, int peer, flagcxDevNet_SignalInc action,
              typename PlatformTraits<P>::CoopThread, flagcxDevNet_None,
              flagcxDeviceScope_t, flagcxDeviceScope_t) const {
    int targetRank = peer * _stride + _localRank;
    if (ProxyProvider::enqueueSignal(_fifoBuffer, _signalCount, 0,
                                     (int)action.signal, 1, targetRank,
                                     0) != flagcxSuccess)
      FLAGCX_DEVICE_TRAP();
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  proxyWaitSignal(typename PlatformTraits<P>::CoopThread,
                  flagcxDevSignal_t signalId, uint64_t expected, int,
                  flagcxDeviceMemoryOrder_t) const {
    int absIdx = _contextId * _signalCount + (int)signalId;
    ProxyProvider::waitSignalValue(_fifoBuffer, _signalBuffer, absIdx,
                                   expected);
    if (_fifoBuffer != nullptr &&
        ProxyProvider::fifoTerminalStatus(
            static_cast<uint64_t *>(_fifoBuffer)) != flagcxSuccess)
      FLAGCX_DEVICE_TRAP();
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  proxyFlush(typename PlatformTraits<P>::CoopThread,
             flagcxDeviceMemoryOrder_t) const {
    if (_fifoBuffer != nullptr &&
        ProxyProvider::fifoFlush(_fifoBuffer) != flagcxSuccess)
      FLAGCX_DEVICE_TRAP();
  }

private:
  // Internal phases for sync(). The fence is passed to both phases in the
  // same call; no state is kept in the Barrier object between calls.
  FLAGCX_DEVICE_INLINE_FUNC void arriveImpl(flagcxDeviceMemoryOrder_t order,
                                            flagcxDevNetFenceLevel fence) {
    // Complete this context's earlier puts before publishing arrival. The
    // Proxy FIFO also orders release signals after prior requests, but GDA
    // providers must provide an equivalent FlushOp before enabling Put.
    if (flagcxDevNetFenceHas(fence, flagcxDevNetFenceLevel::Put)) {
      _coop.sync();
      if (_coop.threadRank() == 0)
        DefaultNetDispatch<P>::template call<FlushOp>(
            context(), *this, typename PlatformTraits<P>::CoopThread{},
            flagcxDeviceMemoryOrderRelease);
      _coop.sync();
    }
    if (_nTeamRanks <= 1)
      return;
    int nPeers = _nTeamRanks - 1;
    _coop.sync();
    // Native SignalInc advances the destination slot. Only waitImpl advances
    // the receiver's expected count; no sender epoch is published.
    _coop.sync();
    // Each thread handles a subset of peers (cooperative distribution)
    for (int i = _coop.threadRank(); i < nPeers; i += _coop.size()) {
      int peerIdx = (1 + _teamRank + i) % _nTeamRanks;
      int signalIdx = _barrierSignal0 + _teamRank;
      DefaultNetDispatch<P>::template call<SignalOp>(
          context(), *this, Team{_nTeamRanks, _teamRank, _stride}, peerIdx,
          flagcxDevNet_SignalInc{(flagcxDevSignal_t)signalIdx},
          typename PlatformTraits<P>::CoopThread{}, flagcxDevNet_None{},
          flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
    }
    _coop.sync();
  }

  FLAGCX_DEVICE_INLINE_FUNC void waitImpl(flagcxDeviceMemoryOrder_t order,
                                          flagcxDevNetFenceLevel fence) {
    if (_nTeamRanks <= 1 &&
        !flagcxDevNetFenceHas(fence, flagcxDevNetFenceLevel::Get)) {
      return;
    }
    int nPeers = _nTeamRanks > 1 ? _nTeamRanks - 1 : 0;
    _coop.sync();
    // Each thread waits for a subset of peers (cooperative distribution)
    for (int i = _coop.threadRank(); i < nPeers; i += _coop.size()) {
      int peerIdx = (1 + _teamRank + i) % _nTeamRanks;
      // Wait for peer's signal at slot [barrierSignal0 + peerIdx]
      int signalIdx = _barrierSignal0 + peerIdx;
      int absIdx = _contextId * _signalCount + signalIdx;
      // Increment shadow (expected value) and spin on signal buffer
      _shadowBuffer[absIdx] += 1;
      uint64_t expected = _shadowBuffer[absIdx];
      DefaultNetDispatch<P>::template call<WaitSignalOp>(
          context(), *this, typename PlatformTraits<P>::CoopThread{},
          (flagcxDevSignal_t)signalIdx, expected,
          (int)CommTraits<DefaultBackend<P>>::completionBits,
          flagcxDeviceMemoryOrderAcquire);
    }
    // Flush: ensure all signal FIFO entries from arriveImpl() completed on wire
    if (_coop.threadRank() == 0) {
      DefaultNetDispatch<P>::template call<FlushOp>(
          context(), *this, typename PlatformTraits<P>::CoopThread{},
          flagcxDeviceMemoryOrderAcquire);
    }
    _coop.sync();
  }

public:
  // Strong fences apply to this barrier's one selected Net context.
  FLAGCX_DEFAULT_BARRIER_SYNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    if (_barrierSignal0 < 0 || _nTeamRanks <= 0 ||
        !flagcxDevNetFenceValid(fence) ||
        !DefaultNetDispatch<P>::supportsBarrierFence(context(), fence))
      return flagcxRejectDeviceOperation();
    arriveImpl(order, fence);
    waitImpl(order, fence);
  }
};

// ---- Barrier<DefaultBackend<P>, flagcxTeamTagWorld, Coop> ----
// Composes intra + inter barriers.
// Multi-node: inter sync followed by intra sync.
// Single-node: just one intra sync.
template <typename P, typename Coop>
struct Barrier<DefaultBackend<P>, flagcxTeamTagWorld, Coop> {
  using Comm = typename CommTraits<DefaultBackend<P>>::Comm;
  using Team = typename CommTraits<DefaultBackend<P>>::Team;
  using Net = typename CommTraits<DefaultBackend<P>>::Net;

  Coop _coop;
  Barrier<DefaultBackend<P>, flagcxTeamTagIntra, Coop> _intra;
  Barrier<DefaultBackend<P>, flagcxTeamTagInter, Coop> _inter;
  int _nInterPeers;

  // World barrier: intra (IPC) + inter (selected Net provider)
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, flagcxTeamTagWorld, const Net &net, const Comm &dc,
          uint32_t index, bool multimem, int nInterPeers)
      : _coop(coop),
        _intra(coop, dc, Team{dc.intraSize, dc.intraRank, 1}, index),
        _inter(coop, net, dc, Team{}, index, nInterPeers),
        _nInterPeers(nInterPeers) {}

  // Intra-only barrier: inter is default constructed (no-op)
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, flagcxTeamTagIntra, const Net &, const Comm &dc,
          uint32_t index, bool multimem, int)
      : _coop(coop),
        _intra(coop, dc, Team{dc.intraSize, dc.intraRank, 1}, index), _inter(),
        _nInterPeers(0) {}

  // Inter-only barrier: intra is default constructed (no-op)
  FLAGCX_DEVICE_INLINE_FUNC
  Barrier(Coop coop, flagcxTeamTagInter, const Net &net, const Comm &dc,
          uint32_t index, bool, int nInterPeers)
      : _coop(coop), _intra(),
        _inter(coop, net, dc, Team{}, index, nInterPeers),
        _nInterPeers(nInterPeers) {}

  FLAGCX_DEFAULT_BARRIER_SYNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    if ((_intra._nRanks != 0 && !_intra.valid()) ||
        (_nInterPeers > 0 && _inter._nTeamRanks <= 1) ||
        (_nInterPeers <= 0 && _inter._nTeamRanks > 1))
      return flagcxRejectDeviceOperation();
    if (_nInterPeers > 0) {
      if (_inter._barrierSignal0 < 0 || !flagcxDevNetFenceValid(fence) ||
          !DefaultNetDispatch<P>::supportsBarrierFence(_inter.context(), fence))
        return flagcxRejectDeviceOperation();
      // Phase 1: inter signal+wait (rank-to-rank across nodes)
      _inter.sync(order, fence);
      // Phase 2: intra sync (broadcast inter completion to local ranks)
      if (_intra._nRanks > 0)
        _intra.sync(flagcxDeviceMemoryOrderAcquire);
    } else {
      // Single-node: one intra sync
      if (fence != flagcxDevNetFenceLevel::Relaxed)
        return flagcxRejectDeviceOperation();
      if (_intra._nRanks > 0)
        _intra.sync(order);
    }
  }
};

#undef FLAGCX_DEFAULT_BARRIER_SYNC

#endif // FLAGCX_FALLBACK_DEVICE_TRAITS_H_
