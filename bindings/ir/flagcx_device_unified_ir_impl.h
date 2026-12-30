/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * FlagCX Unified One-Sided IR — Implementation.
 *
 * Transport-transparent dispatch: checks the peer pointer for a P2P
 * reachability, falls back to Net path otherwise.
 *
 * Included by the bitcode compilation unit via flagcx_device_scalar_ir_impl.h.
 *
 ************************************************************************/
#ifndef FLAGCX_DEVICE_UNIFIED_IR_IMPL_H_
#define FLAGCX_DEVICE_UNIFIED_IR_IMPL_H_

#include "comm_traits.h"
#include "flagcx_device_unified_ir.h"
#include <stdint.h> // For uint64_t, uint32_t, uint16_t
#include <type_traits>

/* ================================================================
 * Internal helper: scoped memory fence
 * ================================================================ */

static FLAGCX_DEVICE_INLINE_FUNC void
flagcxScopedFence(flagcxDevMemoryScope_t scope) {
  switch (scope) {
    case flagcxDeviceScopeSystem:
      DeviceAPI::Intrin::threadfenceSystem();
      break;
    case flagcxDeviceScopeDevice:
      DeviceAPI::Intrin::threadfenceDevice();
      break;
    default:
      break; // Block/Thread: no fence needed
  }
}

/* ================================================================
 * Internal helpers: direct global-memory access (P2P path)
 * ================================================================ */

template <typename Ptr>
static FLAGCX_DEVICE_INLINE_FUNC void
flagcxStoreVolatile64Internal(Ptr ptr, uint64_t value) {
  auto dst = FLAGCX_IR_GLOBAL_PTR_CAST(volatile uint64_t, ptr);
  *dst = value;
#if defined(__CCE_IS_AICORE__) && defined(USE_ASCEND_ADAPTOR)
  // Ascend spells the store-release as plain STG + dirty-line sweep; the
  // platform's CceAtomic::store uses the identical pair and the same
  // measured rationale (2026-11-17 host-readback probe, 910C): a bare
  // STG is not guaranteed at a coherent point by kernel tail.
  asc_dcci_entire_out();
#endif
}

// Platforms without cooperative copies use their Intrin or the byte baseline.
template <typename Intrin, typename DstPtr, typename SrcPtr>
static FLAGCX_DEVICE_INLINE_FUNC auto
flagcxCoopCopyBytesInternal(DstPtr dst, SrcPtr src, size_t bytes, int rank,
                            int size, int)
    -> decltype(Intrin::coopCopyBytes(dst, src, bytes, rank, size), void()) {
  Intrin::coopCopyBytes(dst, src, bytes, rank, size);
}

// A correct byte-copy baseline for platforms without an optimized method.
// Address-space spelling is centralized in FLAGCX_IR_GLOBAL_PTR_CAST.
template <typename Intrin, typename DstPtr, typename SrcPtr>
static FLAGCX_DEVICE_INLINE_FUNC void
flagcxCoopCopyBytesInternal(DstPtr dstIn, SrcPtr srcIn, size_t bytes, int rank,
                            int size, long) {
  auto dst = FLAGCX_IR_GLOBAL_PTR_CAST(unsigned char, dstIn);
  auto src = FLAGCX_IR_GLOBAL_PTR_CAST(const unsigned char, srcIn);
  for (size_t i = (size_t)rank; i < bytes; i += (size_t)size)
    dst[i] = src[i];
}

template <typename API, typename Coop, typename DstPtr, typename SrcPtr>
static FLAGCX_DEVICE_INLINE_FUNC auto
flagcxCopyGlobal(Coop coop, DstPtr dst, SrcPtr src, size_t bytes, int)
    -> decltype(API::CoopOps::template copyBytes<flagcxDeviceMemoryGlobal,
                                                 flagcxDeviceMemoryGlobal>(
        coop, dst, src, bytes)) {
  API::CoopOps::template copyBytes<flagcxDeviceMemoryGlobal,
                                   flagcxDeviceMemoryGlobal>(coop, dst, src,
                                                             bytes);
}

template <typename API, typename Coop, typename DstPtr, typename SrcPtr>
static FLAGCX_DEVICE_INLINE_FUNC void
flagcxCopyGlobal(Coop coop, DstPtr dst, SrcPtr src, size_t bytes, long) {
  flagcxCoopCopyBytesInternal<typename API::Intrin>(
      dst, src, bytes, coop.threadRank(), coop.size(), 0);
}

template <typename Ops, typename DstPtr, typename SrcPtr>
static FLAGCX_DEVICE_INLINE_FUNC auto
flagcxCopyWarp(flagcxCoopWarp coop, DstPtr dst, SrcPtr src, size_t bytes,
               bool peerDst, int)
    -> decltype(Ops::template copyBytes<flagcxDeviceMemoryGlobal,
                                        flagcxDeviceMemoryGlobal, false, true>(
        coop, dst, src, bytes)) {
  if (peerDst)
    return Ops::template copyBytes<flagcxDeviceMemoryGlobal,
                                   flagcxDeviceMemoryGlobal, false, true>(
        coop, dst, src, bytes);
  flagcxCopyGlobal<DeviceAPI>(coop, dst, src, bytes, 0);
}

template <typename Ops, typename DstPtr, typename SrcPtr>
static FLAGCX_DEVICE_INLINE_FUNC void flagcxCopyWarp(flagcxCoopWarp coop,
                                                     DstPtr dst, SrcPtr src,
                                                     size_t bytes, bool, long) {
  flagcxCopyGlobal<DeviceAPI>(coop, dst, src, bytes, 0);
}

template <typename DstPtr, typename SrcPtr>
static FLAGCX_DEVICE_INLINE_FUNC void
flagcxCoopMemcpy(flagcxDevCoopKind_t coopKind, DstPtr dst, SrcPtr src,
                 size_t bytes, bool byteCopy = false, bool peerDst = false) {
#if defined(__xpu__)
  if (byteCopy) {
    auto coop = flagcxMakeCoopFromKind(coopKind);
    return DeviceAPI::Intrin::coopCopyUnaligned(dst, src, bytes,
                                                coop.threadRank(), coop.size());
  }
#else
  (void)byteCopy;
#endif
#if defined(USE_PPU_ADAPTOR)
  if (coopKind == FLAGCX_COOP_BLOCK)
    return DeviceAPI::CoopOps::copyBlockBytes(
        PlatformTraits<PpuPlatform>::CoopBlock{}, dst, src, bytes, peerDst);
#endif
  if (coopKind == FLAGCX_COOP_WARP)
    return flagcxCopyWarp<DeviceAPI::CoopOps>(flagcxCoopWarp{}, dst, src, bytes,
                                              peerDst, 0);
  flagcxCopyGlobal<DeviceAPI>(flagcxMakeCoopFromKind(coopKind), dst, src, bytes,
                              0);
}

// Validate before descriptor lookup, including backends with a local Net.
static FLAGCX_DEVICE_INLINE_FUNC bool
flagcxValidCompletionContext(const void FLAGCX_IR_GLOBAL_PTR *opaque) {
  const auto *comm = (const flagcxDevComm *)opaque;
#if FLAGCX_DEVICE_REQUIRES_LOCAL_NET_DESCRIPTOR
  return comm && comm->_contextCount > 0;
#else
  return comm && flagcxDevCommHasNetContexts(*comm);
#endif
}

static FLAGCX_DEVICE_INLINE_FUNC bool
flagcxValidCompletionSlot(const void FLAGCX_IR_GLOBAL_PTR *opaque, unsigned id,
                          bool counter) {
  if (!flagcxValidCompletionContext(opaque))
    return false;
  const auto *comm = (const flagcxDevComm *)opaque;
  const int count = counter ? comm->_counterCount : comm->_signalCount;
  return count > 0 && id < unsigned(count);
}

// Only Signal, WaitSignal and ReadSignal have provider-side argument reporting.
// GDA checks userSignalCount (excluding barrier slots) and records the error.
static FLAGCX_DEVICE_INLINE_FUNC bool
flagcxValidSignalRequest(const void FLAGCX_IR_GLOBAL_PTR *opaque,
                         const flagcxDevNet &net, unsigned id) {
  const auto *comm = (const flagcxDevComm *)opaque;
  if (net.usesGda())
    return comm->_commBase.isOneSidedTransportReady() &&
           net.isDataTransportReady();
  return comm->_signalCount > 0 && id < unsigned(comm->_signalCount);
}

/* ================================================================
 * Category U4: Unified Signal (2)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevSignalInc(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                   flagcxDevTeamKind_t teamKind, int peer,
                   flagcxDevSignal_t signal, flagcxDevContext_t contextId,
                   flagcxDevCoopKind_t coopKind, flagcxDevMemoryScope_t scope) {
  if (!flagcxValidCompletionContext(commOpaque) ||
      !flagcxAtomic::validScope(scope))
    return flagcxRejectDeviceOperation();
  FLAGCX_IR_NET_DECL(net, commOpaque, contextId);
  if (!flagcxValidSignalRequest(commOpaque, FLAGCX_IR_NET_REF(net), signal))
    return flagcxRejectDeviceOperation();
  flagcxDevNetSignalSigIncS(FLAGCX_IR_NET_ARG(net), commOpaque, teamKind, peer,
                            coopKind, signal);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevSignalAdd(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                   flagcxDevTeamKind_t teamKind, int peer,
                   flagcxDevSignal_t signal, uint64_t value,
                   flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
                   flagcxDevMemoryScope_t scope) {
  if (!flagcxValidCompletionContext(commOpaque) ||
      !flagcxAtomic::validScope(scope) ||
      (flagcxBackendCompletionBits<DeviceAPI>::value == 32 &&
       value > UINT32_MAX))
    return flagcxRejectDeviceOperation();
  FLAGCX_IR_NET_DECL(net, commOpaque, contextId);
  if (!flagcxValidSignalRequest(commOpaque, FLAGCX_IR_NET_REF(net), signal))
    return flagcxRejectDeviceOperation();
  flagcxDevNetSignalSigAddS(FLAGCX_IR_NET_ARG(net), commOpaque, teamKind, peer,
                            coopKind, signal, value);
}

/* ================================================================
 * Category U5: Unified Wait (2)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevWaitSignal(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                    flagcxDevSignal_t signal, uint64_t least, int bits,
                    flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
                    flagcxDevMemoryOrder_t order) {
  if (!flagcxValidCompletionContext(commOpaque))
    return flagcxRejectDeviceOperation();
  FLAGCX_IR_NET_DECL(net, commOpaque, contextId);
  if (!flagcxValidSignalRequest(commOpaque, FLAGCX_IR_NET_REF(net), signal))
    return flagcxRejectDeviceOperation();
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  FLAGCX_IR_NET_REF(net).waitSignal(coop, signal, least, bits, order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevWaitCounter(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                     flagcxDevCounter_t counter, uint64_t least, int bits,
                     flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
                     flagcxDevMemoryOrder_t order) {
  if (!flagcxValidCompletionSlot(commOpaque, counter, true))
    return flagcxRejectDeviceOperation();
  FLAGCX_IR_NET_DECL(net, commOpaque, contextId);
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  FLAGCX_IR_NET_REF(net).waitCounter(coop, counter, least, bits, order);
}

/* ================================================================
 * Category U6: Unified Read (2)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC uint64_t flagcxDevReadSignal(
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxDevSignal_t signal,
    int bits, flagcxDevContext_t contextId, flagcxDevMemoryOrder_t order) {
  if (!flagcxValidCompletionContext(commOpaque)) {
    flagcxRejectDeviceOperation();
    return 0;
  }
  FLAGCX_IR_NET_DECL(net, commOpaque, contextId);
  if (!flagcxValidSignalRequest(commOpaque, FLAGCX_IR_NET_REF(net), signal)) {
    flagcxRejectDeviceOperation();
    return 0;
  }
  return FLAGCX_IR_NET_REF(net).readSignal(signal, bits, order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC uint64_t flagcxDevReadCounter(
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxDevCounter_t counter,
    int bits, flagcxDevContext_t contextId, flagcxDevMemoryOrder_t order) {
  if (!flagcxValidCompletionSlot(commOpaque, counter, true)) {
    flagcxRejectDeviceOperation();
    return 0;
  }
  FLAGCX_IR_NET_DECL(net, commOpaque, contextId);
  return FLAGCX_IR_NET_REF(net).readCounter(counter, bits, order);
}

/* ================================================================
 * Category U7: Unified Flush / Reset / Shadow (4)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevFlush(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
               flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
               flagcxDevMemoryOrder_t order) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;

#if FLAGCX_DEVICE_HAS_NET_TRANSPORT
  // A communicator may use IPC for one memory object and Net fallback for
  // another, so flush both domains.  Flushing an empty FIFO is harmless.
  DeviceAPI::Intrin::threadfenceSystem();
  if (comm && flagcxDevCommHasNetContexts(*comm)) {
    FLAGCX_IR_NET_DECL(net, commOpaque, contextId);
    if (!FLAGCX_IR_NET_REF(net).isDataTransportReady())
      return;
    flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
    FLAGCX_IR_NET_REF(net).flush(coop, order);
  }
#else
  // No device net transport on this platform (Ascend 2201 today).  Both
  // statements above reference capabilities this pass declares absent:
  // Intrin::threadfenceSystem is the never-defined trap call (measured:
  // the same undefined-symbol class that killed probe r144 N2 through the
  // put arm), and the net flush arm sits behind a runtime predicate, which
  // DCE cannot remove at instantiation time (probe r145 named the inlined
  // kernel as the referrer; r146 then showed only caller-side CONSTANT
  // scope/kind arguments fold out of flagcxScopedFence - a runtime bool
  // guard is not one).  What cannot run is irrelevant: an IPC-only comm
  // has no net contexts, so the FIFO this flushes is empty by
  // construction.  What flush must still do here is order the calling
  // core's earlier peer stores ahead of the kernel's result-store, and
  // the measured dcci pair behind Intrin::threadfenceDevice is the
  // ordering primitive for exactly that envelope (device scope, single
  // chip; see the fence note in device_utils.h and the rendezvous record
  // in ascend_platform_traits.h, whose two-card peer visibility gate is
  // the hardware premise for the same choice made for put at r144/r146).
  (void)comm;
  (void)contextId;
  (void)coopKind;
  (void)order;
  DeviceAPI::Intrin::threadfenceDevice();
#endif
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevResetSignal(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                     flagcxDevContext_t contextId, flagcxDevSignal_t slot) {
  if (!flagcxValidCompletionSlot(commOpaque, slot, false))
    return flagcxRejectDeviceOperation();
  FLAGCX_IR_NET_DECL(net, commOpaque, contextId);
  flagcxDevNetResetSignal(FLAGCX_IR_NET_ARG(net), slot);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevResetCounter(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                      flagcxDevContext_t contextId, flagcxDevCounter_t slot) {
  if (!flagcxValidCompletionSlot(commOpaque, slot, true))
    return flagcxRejectDeviceOperation();
  FLAGCX_IR_NET_DECL(net, commOpaque, contextId);
  flagcxDevNetResetCounter(FLAGCX_IR_NET_ARG(net), slot);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevIncreaseSignalShadow(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                              flagcxDevContext_t contextId,
                              flagcxDevSignal_t slot, uint64_t delta) {
  if (!flagcxValidCompletionSlot(commOpaque, slot, false))
    return flagcxRejectDeviceOperation();
  FLAGCX_IR_NET_DECL(net, commOpaque, contextId);
  flagcxDevNetIncreaseSignalShadow(FLAGCX_IR_NET_ARG(net), slot, delta);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevWaitSignalMeetShadow(
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxDevContext_t contextId,
    flagcxDevSignal_t slot, int bits, flagcxDevCoopKind_t coopKind,
    flagcxDevMemoryOrder_t order) {
  if (!flagcxValidCompletionSlot(commOpaque, slot, false))
    return flagcxRejectDeviceOperation();
  FLAGCX_IR_NET_DECL(net, commOpaque, contextId);
  flagcxDevNetWaitSignalMeetShadowS(FLAGCX_IR_NET_ARG(net), coopKind, slot,
                                    bits, order);
}

/* ================================================================
 * Category U8: Unified Barrier (3)
 *
 * Reject non-INTRA split operations before touching the communicator or
 * entering a collective. All participants must supply the same team.
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevBarrierArrive(
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxDevTeamKind_t teamKind,
    uint32_t index, flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
    flagcxDevMemoryOrder_t order, flagcxDevMemoryScope_t scope) {
  (void)contextId;
  // Barrier visibility is at team scope. A narrower request does not
  // weaken it or imply a separate network completion fence.
  if (!commOpaque || unsigned(coopKind) > FLAGCX_COOP_BLOCK ||
      unsigned(scope) > FLAGCX_MEMORY_SCOPE_THREAD ||
      !flagcxValidBarrierArriveOrder(order))
    return flagcxRejectDeviceOperation();
  if (teamKind != FLAGCX_TEAM_INTRA)
    return flagcxRejectDeviceOperation();
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  flagcxTeam team = flagcxTeamIntra(*comm);
  flagcxDevBarrier<flagcxTeamTagIntra, flagcxCoopAny> bar(
      coop, *comm, team, index, /*multimem=*/false);
  bar.arrive(order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevBarrierWait(
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxDevTeamKind_t teamKind,
    uint32_t index, flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
    flagcxDevMemoryOrder_t order, flagcxDevMemoryScope_t scope) {
  (void)contextId;
  // Barrier visibility is at team scope. A narrower request does not
  // weaken it or imply a separate network completion fence.
  if (!commOpaque || unsigned(coopKind) > FLAGCX_COOP_BLOCK ||
      unsigned(scope) > FLAGCX_MEMORY_SCOPE_THREAD ||
      !flagcxValidBarrierWaitOrder(order))
    return flagcxRejectDeviceOperation();
  if (teamKind != FLAGCX_TEAM_INTRA)
    return flagcxRejectDeviceOperation();
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  flagcxTeam team = flagcxTeamIntra(*comm);
  flagcxDevBarrier<flagcxTeamTagIntra, flagcxCoopAny> bar(
      coop, *comm, team, index, /*multimem=*/false);
  bar.wait(order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevBarrierSync(
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxDevTeamKind_t teamKind,
    uint32_t index, flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
    flagcxDevMemoryOrder_t order, flagcxDevMemoryScope_t scope) {
  // Barrier visibility is at team scope. A narrower request does not
  // weaken it or imply a separate network completion fence.
  if (!commOpaque || unsigned(coopKind) > FLAGCX_COOP_BLOCK ||
      unsigned(scope) > FLAGCX_MEMORY_SCOPE_THREAD ||
      !flagcxValidBarrierSyncOrder(order))
    return flagcxRejectDeviceOperation();
  if (!flagcxBarrierCheck(teamKind == FLAGCX_TEAM_INTRA ||
                          flagcxValidCompletionContext(commOpaque)))
    return flagcxRejectDeviceOperation();
  switch (teamKind) {
    case FLAGCX_TEAM_INTRA: {
      const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
      flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
      flagcxTeam team = flagcxTeamIntra(*comm);
      flagcxDevBarrier<flagcxTeamTagIntra, flagcxCoopAny> bar(
          coop, *comm, team, index, /*multimem=*/false);
      bar.sync(order);
      break;
    }
    case FLAGCX_TEAM_INTER: {
      FLAGCX_IR_NET_DECL(net, commOpaque, contextId);
      flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
      flagcxTeam team = flagcxMakeInterTeamFromNet(FLAGCX_IR_NET_REF(net));
      flagcxDevBarrier<flagcxTeamTagInter, flagcxCoopAny> bar(
          coop, FLAGCX_IR_NET_REF(net), team, index);
      bar.sync(order, flagcxDevNetFenceLevel::Relaxed);
      break;
    }
    case FLAGCX_TEAM_WORLD: {
      FLAGCX_IR_NET_DECL(net, commOpaque, contextId);
      flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
      flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopAny> bar(
          coop, flagcxTeamTagWorld{}, FLAGCX_IR_NET_REF(net), index,
          /*multimem=*/false);
      bar.sync(order, flagcxDevNetFenceLevel::Relaxed);
      break;
    }
    default:
      return flagcxRejectDeviceOperation();
  }
}

/* ================================================================
 * Category U1: Unified Put (4)
 * ================================================================ */

// Topology determines which mapping to try. A malformed request must never
// fall through to Net, even if the provider is otherwise ready.
enum class flagcxTransferRoute { Reject, Direct, Net };

struct flagcxTransfer {
  flagcxTeam team;
  int worldPeer;
  int intraPeer;
  decltype(flagcxGetPeerPointerWithAccess(
      flagcxDevMem{}, 0, flagcxTeam{}, 0,
      flagcxDeviceMemoryAccessIntentWriteOnly)) remote;
  decltype(flagcxGetLocalPointer(flagcxDevMem{}, 0)) local;
  bool byteCopy;
  bool peerDst;
};

static FLAGCX_DEVICE_INLINE_FUNC flagcxTransferRoute flagcxResolveTransfer(
    flagcxTransfer &transfer, const flagcxDevComm &comm,
    flagcxDevTeamKind_t kind, int peer, const flagcxDevMem &remote,
    size_t remoteOffset, const flagcxDevMem *local, size_t localOffset,
    size_t bytes, flagcxDeviceMemoryAccessIntent_t intent,
    flagcxDevMemoryScope_t scope, flagcxDevMemoryOrder_t order) {
  using Route = flagcxTransferRoute;
  if (!flagcxValidTeamKind(kind) || comm.getIntraSize() <= 0 ||
      comm.getIntraRank() < 0 || comm.getIntraRank() >= comm.getIntraSize() ||
      unsigned(scope) > unsigned(flagcxDeviceScopeThread) ||
      unsigned(order) > unsigned(flagcxDeviceMemoryOrderSeqCst))
    return Route::Reject;
  transfer.team = flagcxMakeTeamFromKind(comm, kind);
  transfer.worldPeer = flagcxTeamRankToWorld(comm, transfer.team, peer);
  if (transfer.worldPeer < 0)
    return Route::Reject;
  transfer.intraPeer = flagcxTeamRankToIntra(comm, transfer.team, peer);
  const bool intra = transfer.intraPeer >= 0;
  transfer.peerDst = intent == flagcxDeviceMemoryAccessIntentWriteOnly &&
                     intra && transfer.intraPeer != comm.getIntraRank();
  if ((kind == FLAGCX_TEAM_INTRA && !intra) ||
      (kind == FLAGCX_TEAM_INTER && intra) ||
      (local &&
       !local->_winBase.validRange(localOffset, bytes, comm.getIntraRank())))
    return Route::Reject;
#if defined(FLAGCX_USE_XPU_NETIO) && !defined(FLAGCX_DEVICE_API_VENDOR)
  if (intent == flagcxDeviceMemoryAccessIntentWriteOnly &&
      remote._winBase.hasGdaWindow()) {
    // Only a missing mapping may select NET. A malformed direct request
    // must fail before a store or a completion action is issued.
    if (remote._winBase.usesGdaForWrite(transfer.intraPeer))
      return Route::Net;
    transfer.remote = remote._winBase.getGdaWritePointer(
        remoteOffset, bytes, transfer.intraPeer, transfer.worldPeer,
        comm.getSize());
    if (!transfer.remote)
      return Route::Reject;
  } else
#endif
  {
    if (!remote._winBase.validRange(remoteOffset, bytes, transfer.intraPeer))
      return Route::Reject;
    if (!intra)
      return Route::Net;

    // Empty transfers can carry actions. Probe the mapping at its base.
    transfer.remote = flagcxGetPeerPointerWithAccess(
        remote, bytes ? remoteOffset : 0, transfer.team, peer, intent);
    if (!transfer.remote)
      return Route::Net;
  }
  if (local && bytes) {
    transfer.local = flagcxGetLocalPointer(*local, localOffset);
    if (!transfer.local)
      return Route::Reject;
  }
#if !defined(__xpu__)
  if (bytes &&
      (bytes - 1 > UINTPTR_MAX - reinterpret_cast<uintptr_t>(transfer.remote) ||
       (local &&
        bytes - 1 > UINTPTR_MAX - reinterpret_cast<uintptr_t>(transfer.local))))
    return Route::Reject;
  if (!local &&
      (reinterpret_cast<uintptr_t>(transfer.remote) % alignof(uint64_t)) != 0)
    return Route::Reject;
#elif defined(FLAGCX_COMM_TRAITS_SHMEM)
  if (local) {
    transfer.byteCopy =
        bytes % sizeof(uint32_t) != 0 ||
        !remote._winBase.isAligned(remoteOffset, alignof(uint32_t)) ||
        !local->_winBase.isAligned(localOffset, alignof(uint32_t));
  } else if (!remote._winBase.isAligned(remoteOffset, alignof(uint64_t))) {
    return Route::Reject;
  }
#else
  transfer.byteCopy = ((localOffset | remoteOffset | bytes) & 3u) != 0;
  if (!local && remoteOffset % alignof(uint64_t))
    return Route::Reject;
#endif
  return Route::Direct;
}

template <class Action>
static FLAGCX_DEVICE_INLINE_FUNC bool
flagcxValidAction(const flagcxDevComm &comm, Action action) {
  return validPutAction(comm._signalCount, comm._counterCount,
                        flagcxBackendCompletionBits<DeviceAPI>::value, action);
}

#if FLAGCX_DEVICE_HAS_NET_TRANSPORT
// GIN submits CounterInc with the payload. Single-writer backends must
// finish their MTE/cluster protocol before applying the local action.
template <class Net, class LA>
struct flagcxDirectActions {
  const Net &net;
  flagcxTeam team;
  static constexpr bool backendPut =
      !std::is_same<LA, flagcxDevNet_None>::value &&
      (Net::Completion::localCounter == CompletionMechanism::Vendor ||
       Net::Completion::localCounter == CompletionMechanism::SingleWriter);

  template <class RA>
  FLAGCX_DEVICE_INLINE_FUNC void publishSignal(int peer, RA ra) const {
    net.signal(team, peer, ra, flagcxMakeCoopFromKind(FLAGCX_COOP_THREAD));
  }
  FLAGCX_DEVICE_INLINE_FUNC void completeCounter(flagcxDevCounter_t id,
                                                 uint64_t delta) const {
    complete(id, delta, std::integral_constant<bool, backendPut>{});
  }

private:
  FLAGCX_DEVICE_INLINE_FUNC void complete(flagcxDevCounter_t id, uint64_t delta,
                                          std::false_type) const {
    net.completeCounter(id, delta);
  }
  FLAGCX_DEVICE_INLINE_FUNC void complete(flagcxDevCounter_t, uint64_t,
                                          std::true_type) const {
    flagcxRejectDeviceOperation();
  }
};
#endif

template <bool Value>
static FLAGCX_DEVICE_INLINE_FUNC void
flagcxDirectWrite(const flagcxTransfer &transfer, size_t bytes, uint64_t value,
                  flagcxDevCoopKind_t kind, flagcxDevMemoryScope_t scope,
                  flagcxDevMemoryOrder_t order, bool notify) {
  const bool release = order == flagcxDeviceMemoryOrderRelease ||
                       order == flagcxDeviceMemoryOrderAcqRel;
  if (Value) {
    auto coop = flagcxMakeCoopFromKind(kind);
    coop.sync();
    if (coop.threadRank() == 0) {
      if (release)
        flagcxScopedFence(scope);
      flagcxStoreVolatile64Internal(transfer.remote, value);
      if (notify)
        flagcxScopedFence(flagcxDeviceScopeSystem);
    }
    if (!notify)
      coop.sync();
  } else {
    if (release)
      flagcxScopedFence(scope);
    if (bytes)
      flagcxCoopMemcpy(kind, transfer.remote, transfer.local, bytes,
                       transfer.byteCopy, transfer.peerDst);
    if (notify)
      flagcxScopedFence(flagcxDeviceScopeSystem);
  }
}

// All Put and PutValue variants validate both actions before the first store.
// The plain Direct path does not need a descriptor or a transport.
template <bool Value, typename RA, typename LA>
static FLAGCX_DEVICE_INLINE_FUNC void
flagcxUnifiedWrite(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                   const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
                   const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset,
                   size_t bytes, uint64_t value, flagcxDevTeamKind_t teamKind,
                   int peer, flagcxDevContext_t contextId,
                   flagcxDevCoopKind_t coopKind, flagcxDevMemoryScope_t scope,
                   flagcxDevMemoryOrder_t order, RA ra, LA la) {
  if (!flagcxValidateTransferKind(coopKind))
    return;
  if (!commOpaque)
    return flagcxRejectDeviceOperation();
  const auto &comm = *(const flagcxDevComm *)commOpaque;
  const auto *destination = (const flagcxDevMem *)dstOpaque;
  const auto *src = (const flagcxDevMem *)srcOpaque;
  constexpr bool signal = !std::is_same<RA, flagcxDevNet_None>::value;
  constexpr bool counter = !std::is_same<LA, flagcxDevNet_None>::value;
  flagcxTransfer transfer{};
  auto route = flagcxTransferRoute::Reject;
  if (destination && (Value || src) && flagcxValidAction(comm, ra) &&
      flagcxValidAction(comm, la))
    route = flagcxResolveTransfer(
        transfer, comm, teamKind, peer, *destination, dstOffset, src, srcOffset,
        bytes, flagcxDeviceMemoryAccessIntentWriteOnly, scope, order);
#if defined(FLAGCX_USE_XPU_NETIO) && defined(__CUDACC__)
  if (flagcxValidCompletionContext(commOpaque)) {
    FLAGCX_IR_NET_DECL(candidate, commOpaque, contextId);
    const bool direct = route == flagcxTransferRoute::Direct;
    const bool valid =
        direct || (route == flagcxTransferRoute::Net &&
                   destination->hasWindow() && (Value || src->hasWindow()));
    if (!flagcxValidateGdaIrWrite<Value>(
            comm, FLAGCX_IR_NET_REF(candidate), coopKind, valid, direct,
            destination ? &destination->_winBase : nullptr, transfer.worldPeer,
            dstOffset))
      return;
  }
#endif
  if (route == flagcxTransferRoute::Reject)
    return flagcxRejectDeviceOperation();
  const auto &dst = *destination;
  if (route == flagcxTransferRoute::Direct && !signal && !counter)
    return flagcxDirectWrite<Value>(transfer, bytes, value, coopKind, scope,
                                    order, false);

#if FLAGCX_DEVICE_HAS_NET_TRANSPORT
  if (!flagcxValidCompletionContext(commOpaque))
    return flagcxRejectDeviceOperation();
  FLAGCX_IR_NET_DECL(descriptor, commOpaque, contextId);
  const auto &net = FLAGCX_IR_NET_REF(descriptor);
  using Actions = flagcxDirectActions<flagcxDevNet, LA>;
  if (!net.validAction(comm, la))
    return flagcxRejectDeviceOperation();
  if (!Actions::backendPut && route == flagcxTransferRoute::Direct &&
      (!signal || net.canSignal(transfer.intraPeer))) {
    flagcxDirectWrite<Value>(transfer, bytes, value, coopKind, scope, order,
                             true);
    auto coop = flagcxMakeCoopFromKind(coopKind);
    if (!Value)
      coop.sync();
    if (coop.threadRank() == 0) {
      applyPutActions(Actions{net, transfer.team}, peer, ra, la);
    }
    coop.sync();
    return;
  }
  if (!net.isDataTransportReady() || !dst.hasWindow() ||
      (!Value && !src->hasWindow()))
    return flagcxRejectDeviceOperation();
  if (Value)
    net.putValue(transfer.team, peer, dst, dstOffset, value, ra,
                 flagcxMakeCoopFromKind(coopKind));
  else
    flagcxNetPutFromKind(net, transfer.team, peer, dst, dstOffset, *src,
                         srcOffset, bytes, ra, la, coopKind);
#else
  (void)contextId;
  return flagcxRejectDeviceOperation();
#endif
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevPut(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
             const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
             const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset,
             size_t bytes, flagcxDevTeamKind_t teamKind, int peer,
             flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
             flagcxDevMemoryScope_t scope, flagcxDevMemoryOrder_t order) {
  flagcxUnifiedWrite<false>(commOpaque, dstOpaque, dstOffset, srcOpaque,
                            srcOffset, bytes, 0, teamKind, peer, contextId,
                            coopKind, scope, order, flagcxDevNet_None{},
                            flagcxDevNet_None{});
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevPut_RSigInc(
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    flagcxDevTeamKind_t teamKind, int peer, flagcxDevContext_t contextId,
    flagcxDevCoopKind_t coopKind, flagcxDevMemoryScope_t scope,
    flagcxDevMemoryOrder_t order, flagcxDevSignal_t remoteSignal) {
  flagcxUnifiedWrite<false>(
      commOpaque, dstOpaque, dstOffset, srcOpaque, srcOffset, bytes, 0,
      teamKind, peer, contextId, coopKind, scope, order,
      flagcxDevNet_SignalInc{remoteSignal}, flagcxDevNet_None{});
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevPut_RSigAdd(
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    flagcxDevTeamKind_t teamKind, int peer, flagcxDevContext_t contextId,
    flagcxDevCoopKind_t coopKind, flagcxDevMemoryScope_t scope,
    flagcxDevMemoryOrder_t order, flagcxDevSignal_t remoteSignal,
    uint64_t signalValue) {
  flagcxUnifiedWrite<false>(
      commOpaque, dstOpaque, dstOffset, srcOpaque, srcOffset, bytes, 0,
      teamKind, peer, contextId, coopKind, scope, order,
      flagcxDevNet_SignalAdd{remoteSignal, signalValue}, flagcxDevNet_None{});
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevPut_LCtrInc(
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    flagcxDevTeamKind_t teamKind, int peer, flagcxDevContext_t contextId,
    flagcxDevCoopKind_t coopKind, flagcxDevMemoryScope_t scope,
    flagcxDevMemoryOrder_t order, flagcxDevCounter_t localCounter) {
  flagcxUnifiedWrite<false>(commOpaque, dstOpaque, dstOffset, srcOpaque,
                            srcOffset, bytes, 0, teamKind, peer, contextId,
                            coopKind, scope, order, flagcxDevNet_None{},
                            flagcxDevNet_CounterInc{localCounter});
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevPut_RSigInc_LCtrInc(
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    flagcxDevTeamKind_t teamKind, int peer, flagcxDevContext_t contextId,
    flagcxDevCoopKind_t coopKind, flagcxDevMemoryScope_t scope,
    flagcxDevMemoryOrder_t order, flagcxDevSignal_t remoteSignal,
    flagcxDevCounter_t localCounter) {
  flagcxUnifiedWrite<false>(commOpaque, dstOpaque, dstOffset, srcOpaque,
                            srcOffset, bytes, 0, teamKind, peer, contextId,
                            coopKind, scope, order,
                            flagcxDevNet_SignalInc{remoteSignal},
                            flagcxDevNet_CounterInc{localCounter});
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevPut_RSigAdd_LCtrInc(
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    flagcxDevTeamKind_t teamKind, int peer, flagcxDevContext_t contextId,
    flagcxDevCoopKind_t coopKind, flagcxDevMemoryScope_t scope,
    flagcxDevMemoryOrder_t order, flagcxDevSignal_t remoteSignal,
    uint64_t signalValue, flagcxDevCounter_t localCounter) {
  flagcxUnifiedWrite<false>(commOpaque, dstOpaque, dstOffset, srcOpaque,
                            srcOffset, bytes, 0, teamKind, peer, contextId,
                            coopKind, scope, order,
                            flagcxDevNet_SignalAdd{remoteSignal, signalValue},
                            flagcxDevNet_CounterInc{localCounter});
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevGet(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
             const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset,
             const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
             size_t bytes, flagcxDevTeamKind_t teamKind, int peer,
             flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
             flagcxDevMemoryScope_t scope, flagcxDevMemoryOrder_t order) {
  if (!flagcxValidateTransferKind(coopKind))
    return;
  if (!commOpaque || !dstOpaque || !srcOpaque)
    return flagcxRejectDeviceOperation();
  const auto &comm = *(const flagcxDevComm *)commOpaque;
  const auto &src = *(const flagcxDevMem *)srcOpaque;
  const auto &dst = *(const flagcxDevMem *)dstOpaque;
  flagcxTransfer transfer{};
  auto route = flagcxResolveTransfer(
      transfer, comm, teamKind, peer, src, srcOffset, &dst, dstOffset, bytes,
      flagcxDeviceMemoryAccessIntentReadOnly, scope, order);
  if (route == flagcxTransferRoute::Direct) {
    if (bytes)
      flagcxCoopMemcpy(coopKind, transfer.local, transfer.remote, bytes,
                       transfer.byteCopy);
    if (order == flagcxDeviceMemoryOrderAcquire ||
        order == flagcxDeviceMemoryOrderAcqRel)
      flagcxScopedFence(scope);
    return;
  }
#if FLAGCX_DEVICE_HAS_NET_TRANSPORT
  if (route != flagcxTransferRoute::Net ||
      !flagcxValidCompletionContext(commOpaque) || !src.hasWindow() ||
      !dst.hasWindow())
    return flagcxRejectDeviceOperation();
  FLAGCX_IR_NET_DECL(net, commOpaque, contextId);
  if (!FLAGCX_IR_NET_REF(net).isDataTransportReady())
    return flagcxRejectDeviceOperation();
  // The C++ Net boundary also checks provider-specific Get support.
  FLAGCX_IR_NET_REF(net).get(transfer.team, peer, src, srcOffset, dst,
                             dstOffset, bytes,
                             flagcxMakeCoopFromKind(coopKind));
#else
  (void)contextId;
  return flagcxRejectDeviceOperation();
#endif
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevPutValue(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                  const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
                  uint64_t value, flagcxDevTeamKind_t teamKind, int peer,
                  flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
                  flagcxDevMemoryScope_t scope, flagcxDevMemoryOrder_t order) {
  flagcxUnifiedWrite<true>(commOpaque, dstOpaque, dstOffset, nullptr, 0,
                           sizeof(value), value, teamKind, peer, contextId,
                           coopKind, scope, order, flagcxDevNet_None{},
                           flagcxDevNet_None{});
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevPutValue_RSigInc(
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    uint64_t value, flagcxDevTeamKind_t teamKind, int peer,
    flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
    flagcxDevMemoryScope_t scope, flagcxDevMemoryOrder_t order,
    flagcxDevSignal_t remoteSignal) {
  flagcxUnifiedWrite<true>(
      commOpaque, dstOpaque, dstOffset, nullptr, 0, sizeof(value), value,
      teamKind, peer, contextId, coopKind, scope, order,
      flagcxDevNet_SignalInc{remoteSignal}, flagcxDevNet_None{});
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevPutValue_RSigAdd(
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    uint64_t value, flagcxDevTeamKind_t teamKind, int peer,
    flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
    flagcxDevMemoryScope_t scope, flagcxDevMemoryOrder_t order,
    flagcxDevSignal_t remoteSignal, uint64_t signalValue) {
  flagcxUnifiedWrite<true>(
      commOpaque, dstOpaque, dstOffset, nullptr, 0, sizeof(value), value,
      teamKind, peer, contextId, coopKind, scope, order,
      flagcxDevNet_SignalAdd{remoteSignal, signalValue}, flagcxDevNet_None{});
}

#endif // FLAGCX_DEVICE_UNIFIED_IR_IMPL_H_
