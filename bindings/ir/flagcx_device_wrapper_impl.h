/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * FlagCX Device API — C wrapper implementations for LLVM IR generation.
 *
 * This file is compiled by clang with -emit-llvm to produce LLVM bitcode.
 * All functions use FLAGCX_IR_EXTERN_C (= extern "C" under
 * __clang_llvm_bitcode_lib__) to ensure stable, unmangled symbol names.
 ************************************************************************/
#ifndef FLAGCX_DEVICE_WRAPPER_IMPL_H_
#define FLAGCX_DEVICE_WRAPPER_IMPL_H_

#include "flagcx_device_wrapper.h"
#include <new>

#if defined(USE_KUNLUNXIN_ADAPTOR) && defined(__clang_llvm_bitcode_lib__)

/* ================================================================
 * KunlunXin / XPU Device IR boundary.
 *
 * XTDK's C++ frontend cannot call generic-address-space member functions on
 * address-space-1 pointers, so the FlagTree-linked entry points delegate
 * to KunlunXin-specific views that read the SHMEM Comm / Window fields
 * directly.  The full C++ wrapper is not compiled for this translation unit.
 * ================================================================ */

#include "flagcx_device_unified_ir.h"
#include "kunlunxin/ir_views.h"

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxDevCommGetIntraRank(const void FLAGCX_IR_GLOBAL_PTR *opaque) {
  return KlxCommView{static_cast<KlxCommPtr>(opaque)}.intraRank();
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxDevCommGetIntraSize(const void FLAGCX_IR_GLOBAL_PTR *opaque) {
  return KlxCommView{static_cast<KlxCommPtr>(opaque)}.intraSize();
}

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
flagcxGetIntraPointerC(const void FLAGCX_IR_GLOBAL_PTR *opaque,
                       FLAGCX_IR_OFFSET_TYPE offset, int peer) {
  return KlxMemView{static_cast<KlxMemPtr>(opaque)}.intraPointer(offset, peer);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxIntraBarrierArriveS(const void FLAGCX_IR_GLOBAL_PTR *opaque,
                          flagcxCoopKind_t coopKind, uint32_t index,
                          bool multimem, flagcxDeviceMemoryOrder_t order) {
  (void)multimem;
  if (!flagcxValidBarrierArriveOrder(order))
    return flagcxRejectDeviceOperation();
  flagcxCoopAny coop = klxMakeCoopFromKind(coopKind);
  KlxCommView{static_cast<KlxCommPtr>(opaque)}
      .barrier(coop, index)
      .arrive(order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxIntraBarrierWaitS(const void FLAGCX_IR_GLOBAL_PTR *opaque,
                        flagcxCoopKind_t coopKind, uint32_t index,
                        bool multimem, flagcxDeviceMemoryOrder_t order) {
  (void)multimem;
  if (!flagcxValidBarrierWaitOrder(order))
    return flagcxRejectDeviceOperation();
  flagcxCoopAny coop = klxMakeCoopFromKind(coopKind);
  // Older XPU kernels encode acquire as 1 (FlagCX relaxed).
  if (order == flagcxDeviceMemoryOrderRelaxed)
    order = flagcxDeviceMemoryOrderAcquire;
  KlxCommView{static_cast<KlxCommPtr>(opaque)}.barrier(coop, index).wait(order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxIntraBarrierSyncS(const void FLAGCX_IR_GLOBAL_PTR *opaque,
                        flagcxCoopKind_t coopKind, uint32_t index,
                        bool multimem, flagcxDeviceMemoryOrder_t order) {
  (void)multimem;
  if (!flagcxValidBarrierSyncOrder(order))
    return flagcxRejectDeviceOperation();
  flagcxCoopAny coop = klxMakeCoopFromKind(coopKind);
  // PR 2070 kernels passed TLE codes 1/2/3 for acquire/release/acq_rel.
  // These overlap three valid FlagCX orders. Preserve both interpretations
  // at this legacy entry point, even when linking previously compiled IR.
  if (order == flagcxDeviceMemoryOrderRelaxed)
    order = flagcxDeviceMemoryOrderAcquire;
  else if (order == flagcxDeviceMemoryOrderAcquire ||
           order == flagcxDeviceMemoryOrderRelease)
    order = flagcxDeviceMemoryOrderAcqRel;
  KlxCommView{static_cast<KlxCommPtr>(opaque)}.barrier(coop, index).sync(order);
}

// The two rendezvous entries require no outstanding peer writes.
// The matching wait uses the normal INTRA channel and consumption cursor.
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_FUNC void
flagcxIntraRendezvousArriveS(const void FLAGCX_IR_GLOBAL_PTR *opaque,
                             flagcxCoopKind_t coopKind, uint32_t index,
                             bool multimem, flagcxDeviceMemoryOrder_t order) {
  if (!opaque || multimem || !flagcxValidBarrierArriveOrder(order))
    return flagcxRejectDeviceOperation();
  KlxCommView{static_cast<KlxCommPtr>(opaque)}
      .barrier(klxMakeCoopFromKind(coopKind), index)
      .rendezvousArrive(order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_FUNC void
flagcxIntraRendezvousS(const void FLAGCX_IR_GLOBAL_PTR *opaque,
                       flagcxCoopKind_t coopKind, uint32_t index, bool multimem,
                       flagcxDeviceMemoryOrder_t order) {
  if (!opaque || multimem || !flagcxValidBarrierSyncOrder(order))
    return flagcxRejectDeviceOperation();
  auto bar = KlxCommView{static_cast<KlxCommPtr>(opaque)}.barrier(
      klxMakeCoopFromKind(coopKind), index);
  bar.rendezvousArrive(order);
  bar.wait(order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_FUNC void
flagcxIntraBarrierRemoteSyncS(const void FLAGCX_IR_GLOBAL_PTR *opaque,
                              flagcxCoopKind_t coopKind, uint32_t index,
                              bool multimem, flagcxDeviceMemoryOrder_t order) {
  if (!opaque || multimem || !flagcxValidBarrierSyncOrder(order))
    return flagcxRejectDeviceOperation();
  auto bar = KlxCommView{static_cast<KlxCommPtr>(opaque)}.barrier(
      klxMakeCoopFromKind(coopKind), index);
  bar.syncRemote(order);
}

// This operation exchanges one dependency in each direction. The caller
// supplies the same positive cyclic distance on every INTRA rank.
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_FUNC void
flagcxIntraPeerExchangeS(const void FLAGCX_IR_GLOBAL_PTR *opaque,
                         flagcxCoopKind_t coopKind, uint32_t index,
                         int32_t distance, uint32_t done) {
  if (!opaque || done > 1)
    return flagcxRejectDeviceOperation();
  KlxCommView comm{static_cast<KlxCommPtr>(opaque)};
  comm.barrier(klxMakeCoopFromKind(coopKind), index)
      .peerExchange(comm.intraRank(), distance, done != 0);
}

// XSHMEM uses the communicator's indexed barrier for INTRA, just like the
// scalar entries above. Keep the standalone ABI definitions non-inline.
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_FUNC void flagcxDevBarrierArrive(
    const void FLAGCX_IR_GLOBAL_PTR *opaque, flagcxDevTeamKind_t teamKind,
    uint32_t index, flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
    flagcxDevMemoryOrder_t order, flagcxDevMemoryScope_t scope) {
  (void)contextId;
  // Barrier visibility is at team scope. A narrower request does not
  // weaken it or imply a separate network completion fence.
  if (!opaque || unsigned(coopKind) > FLAGCX_COOP_BLOCK ||
      unsigned(scope) > FLAGCX_MEMORY_SCOPE_THREAD ||
      !flagcxValidBarrierArriveOrder(order))
    return flagcxRejectDeviceOperation();
  if (teamKind != FLAGCX_TEAM_INTRA)
    return flagcxRejectDeviceOperation();
  flagcxCoopAny coop = klxMakeCoopFromKind(coopKind);
  KlxCommView{static_cast<KlxCommPtr>(opaque)}
      .barrier(coop, index)
      .arrive(order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_FUNC void flagcxDevBarrierWait(
    const void FLAGCX_IR_GLOBAL_PTR *opaque, flagcxDevTeamKind_t teamKind,
    uint32_t index, flagcxDevContext_t contextId, flagcxDevCoopKind_t coopKind,
    flagcxDevMemoryOrder_t order, flagcxDevMemoryScope_t scope) {
  (void)contextId;
  // Barrier visibility is at team scope. A narrower request does not
  // weaken it or imply a separate network completion fence.
  if (!opaque || unsigned(coopKind) > FLAGCX_COOP_BLOCK ||
      unsigned(scope) > FLAGCX_MEMORY_SCOPE_THREAD ||
      !flagcxValidBarrierWaitOrder(order))
    return flagcxRejectDeviceOperation();
  if (teamKind != FLAGCX_TEAM_INTRA)
    return flagcxRejectDeviceOperation();
  flagcxCoopAny coop = klxMakeCoopFromKind(coopKind);
  KlxCommView{static_cast<KlxCommPtr>(opaque)}.barrier(coop, index).wait(order);
}

#elif FLAGCX_CHECK_DEVICE_CC

#include "flagcx_kernel_core.h"

/* ================================================================
 * Category 1: Comm Queries (4)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxDevCommGetRank(const void FLAGCX_IR_GLOBAL_PTR *commOpaque) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  return comm->getRank();
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxDevCommGetSize(const void FLAGCX_IR_GLOBAL_PTR *commOpaque) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  return comm->getSize();
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxDevCommGetIntraRank(const void FLAGCX_IR_GLOBAL_PTR *commOpaque) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  return comm->getIntraRank();
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxDevCommGetIntraSize(const void FLAGCX_IR_GLOBAL_PTR *commOpaque) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  return comm->getIntraSize();
}

/* ================================================================
 * Category 2: Cooperative Group — Init / Query / Sync (8)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxCoopAnyInitBlock(void *coopOpaque) {
  flagcxCoopAny *coop = (flagcxCoopAny *)coopOpaque;
#if FLAGCX_DEVICE_HAS_PLACEMENT_NEW
  ::new (coop) flagcxCoopAny(flagcxCoopBlock());
#else
  *coop = flagcxCoopAny(flagcxCoopBlock());
#endif
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxCoopAnyInitWarp(void *coopOpaque) {
  flagcxCoopAny *coop = (flagcxCoopAny *)coopOpaque;
#if FLAGCX_DEVICE_HAS_PLACEMENT_NEW
  ::new (coop) flagcxCoopAny(flagcxCoopWarp());
#else
  *coop = flagcxCoopAny(flagcxCoopWarp());
#endif
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxCoopAnyInitThread(void *coopOpaque) {
  flagcxCoopAny *coop = (flagcxCoopAny *)coopOpaque;
#if FLAGCX_DEVICE_HAS_PLACEMENT_NEW
  ::new (coop) flagcxCoopAny(flagcxCoopThread());
#else
  *coop = flagcxCoopAny(flagcxCoopThread());
#endif
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxCoopAnyInitTileSpan(void *coopOpaque, int t0, int nTiles, int id) {
  flagcxCoopAny *coop = (flagcxCoopAny *)coopOpaque;
#if FLAGCX_DEVICE_HAS_PLACEMENT_NEW
  ::new (coop) flagcxCoopAny(flagcxCoopTileSpan(t0, nTiles, id));
#else
  *coop = flagcxCoopAny(flagcxCoopTileSpan(t0, nTiles, id));
#endif
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxCoopAnyInitLanes(void *coopOpaque, flagcxLaneMask_t laneMask) {
  flagcxCoopAny *coop = (flagcxCoopAny *)coopOpaque;
#if FLAGCX_DEVICE_HAS_PLACEMENT_NEW
  ::new (coop) flagcxCoopAny(flagcxCoopLanes(laneMask));
#else
  *coop = flagcxCoopAny(flagcxCoopLanes(laneMask));
#endif
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxCoopThreadRankC(const void *coopOpaque) {
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  return coop->threadRank();
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxCoopSizeC(const void *coopOpaque) {
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  return coop->size();
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxCoopSyncC(void *coopOpaque) {
  flagcxCoopAny *coop = (flagcxCoopAny *)coopOpaque;
  coop->sync();
}

/* ================================================================
 * Category 3: Team Functions (5)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxGetTeamIntra(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                   void *teamOpaque) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  flagcxTeam *out = (flagcxTeam *)teamOpaque;
  *out = flagcxTeamIntra(*comm);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxGetTeamWorld(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                   void *teamOpaque) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  flagcxTeam *out = (flagcxTeam *)teamOpaque;
  *out = flagcxTeamWorld(*comm);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxGetTeamInter(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                   void *teamOpaque) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  flagcxTeam *out = (flagcxTeam *)teamOpaque;
  *out = flagcxTeamInter(*comm);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxTeamRankToWorldC(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                       const void *teamOpaque, int rank) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  return flagcxTeamRankToWorld(*comm, *team, rank);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxTeamRankToIntraC(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                       const void *teamOpaque, int rank) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  return flagcxTeamRankToIntra(*comm, *team, rank);
}

/* ================================================================
 * Category 4: Pointer Access (6)
 * ================================================================ */

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
flagcxGetPeerPointerC(const void FLAGCX_IR_GLOBAL_PTR *memOpaque, size_t offset,
                      const void *teamOpaque, int peer) {
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  return FLAGCX_IR_GLOBAL_PTR_CAST(
      void, flagcxGetPeerPointer(*mem, offset, *team, peer));
}

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
flagcxGetPeerPointerWithAccessC(const void FLAGCX_IR_GLOBAL_PTR *memOpaque,
                                size_t offset, const void *teamOpaque, int peer,
                                flagcxDevPeerAccess_t access) {
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  return FLAGCX_IR_GLOBAL_PTR_CAST(
      void, flagcxGetPeerPointerWithAccess(*mem, offset, *team, peer, access));
}

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
flagcxGetLocalPointerC(const void FLAGCX_IR_GLOBAL_PTR *memOpaque,
                       size_t offset) {
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  return FLAGCX_IR_GLOBAL_PTR_CAST(void, flagcxGetLocalPointer(*mem, offset));
}

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
flagcxGetIntraPointerC(const void FLAGCX_IR_GLOBAL_PTR *memOpaque,
                       FLAGCX_IR_OFFSET_TYPE offset, int peer) {
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  return FLAGCX_IR_GLOBAL_PTR_CAST(void,
                                   flagcxGetIntraPointer(*mem, offset, peer));
}

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
flagcxGetIntraPointerWithAccessC(const void FLAGCX_IR_GLOBAL_PTR *memOpaque,
                                 size_t offset, int peer,
                                 flagcxDevPeerAccess_t access) {
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  return FLAGCX_IR_GLOBAL_PTR_CAST(
      void, flagcxGetIntraPointerWithAccess(*mem, offset, peer, access));
}

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
flagcxGetMulticastPointerC(const void FLAGCX_IR_GLOBAL_PTR *memOpaque,
                           size_t offset,
                           const void FLAGCX_IR_GLOBAL_PTR *commOpaque) {
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  return FLAGCX_IR_GLOBAL_PTR_CAST(
      void, flagcxGetMulticastPointer(*mem, offset, *comm));
}

/* ================================================================
 * Category 5: Utility (1)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC size_t
flagcxDataTypeSizeDevice(flagcxDataType_t dt) {
  return flagcxDeviceTypeSize(dt);
}

/* ================================================================
 * Category 6: Intra-Node Barrier Session (4)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxIntraBarrierSessionInit(void *sessionOpaque, const void *coopOpaque,
                              const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                              const void *teamOpaque, uint32_t index,
                              bool multimem) {
  flagcxIntraBarrierSession_C *session =
      (flagcxIntraBarrierSession_C *)sessionOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
#if FLAGCX_DEVICE_HAS_PLACEMENT_NEW
  ::new (&(session->bar)) flagcxDevBarrier<flagcxTeamTagIntra, flagcxCoopAny>(
      *coop, *comm, *team, index, multimem);
#else
  session->bar = flagcxDevBarrier<flagcxTeamTagIntra, flagcxCoopAny>(
      *coop, *comm, *team, index, multimem);
#endif
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxIntraBarrierSessionArrive(void *sessionOpaque,
                                flagcxDeviceMemoryOrder_t order) {
  flagcxIntraBarrierSession_C *session =
      (flagcxIntraBarrierSession_C *)sessionOpaque;
  session->bar.arrive(order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxIntraBarrierSessionWait(void *sessionOpaque,
                              flagcxDeviceMemoryOrder_t order) {
  flagcxIntraBarrierSession_C *session =
      (flagcxIntraBarrierSession_C *)sessionOpaque;
  session->bar.wait(order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxIntraBarrierSessionSync(void *sessionOpaque,
                              flagcxDeviceMemoryOrder_t order) {
  flagcxIntraBarrierSession_C *session =
      (flagcxIntraBarrierSession_C *)sessionOpaque;
  session->bar.sync(order);
}

/* ================================================================
 * Category 7: Inter-Node Barrier Session (2)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxInterBarrierSessionInit(void *sessionOpaque, const void *coopOpaque,
                              const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                              const void *teamOpaque, uint32_t index) {
  flagcxInterBarrierSession_C *session =
      (flagcxInterBarrierSession_C *)sessionOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
#if FLAGCX_DEVICE_HAS_PLACEMENT_NEW
  ::new (&(session->bar)) flagcxDevBarrier<flagcxTeamTagInter, flagcxCoopAny>(
      *coop, *trans, *team, index);
#else
  session->bar = flagcxDevBarrier<flagcxTeamTagInter, flagcxCoopAny>(
      *coop, *trans, *team, index);
#endif
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxInterBarrierSessionSync(void *sessionOpaque,
                              flagcxDeviceMemoryOrder_t order,
                              flagcxDevNetFenceLevel fence) {
  flagcxInterBarrierSession_C *session =
      (flagcxInterBarrierSession_C *)sessionOpaque;
  session->bar.sync(order, fence);
}

/* ================================================================
 * Category 8: World Barrier Session (2)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxWorldBarrierSessionInit(void *sessionOpaque, const void *coopOpaque,
                              flagcxTeamTagWorld tag,
                              const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                              uint32_t index, bool multimem) {
  flagcxBarrierSession_C *session = (flagcxBarrierSession_C *)sessionOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
#if FLAGCX_DEVICE_HAS_PLACEMENT_NEW
  ::new (&(session->bar)) flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopAny>(
      *coop, tag, *trans, index, multimem);
#else
  session->bar = flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopAny>(
      *coop, tag, *trans, index, multimem);
#endif
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxWorldBarrierSessionSync(void *sessionOpaque,
                              flagcxDeviceMemoryOrder_t order,
                              flagcxDevNetFenceLevel fence) {
  flagcxBarrierSession_C *session = (flagcxBarrierSession_C *)sessionOpaque;
  session->bar.sync(order, fence);
}

/* ================================================================
 * Category 9: Transport — Init / Signal Read / Wait / Counter / Flush (7)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetInitC(void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                  const void FLAGCX_IR_GLOBAL_PTR *commOpaque, int idx) {
  flagcxDevNet *trans = (flagcxDevNet *)transOpaque;
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
#if FLAGCX_DEVICE_HAS_PLACEMENT_NEW
  ::new (trans) flagcxDevNet(*comm, idx);
#else
  *trans = flagcxDevNet(*comm, idx);
#endif
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC uint64_t flagcxDevNetReadSignal(
    const void FLAGCX_IR_GLOBAL_PTR *transOpaque, flagcxDevSignal_t signalId,
    int bits, flagcxDeviceMemoryOrder_t order) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  return trans->readSignal(signalId, bits, order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetWaitSignal(const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                       const void *coopOpaque, flagcxDevSignal_t signalId,
                       uint64_t least, int bits,
                       flagcxDeviceMemoryOrder_t order) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->waitSignal(*coop, signalId, least, bits, order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetWaitSignalMeetShadow(const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                                 const void *coopOpaque,
                                 flagcxDevSignal_t signalId, int bits,
                                 flagcxDeviceMemoryOrder_t order) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->waitSignalMeetShadow(*coop, signalId, bits, order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC uint64_t flagcxDevNetReadCounter(
    const void FLAGCX_IR_GLOBAL_PTR *transOpaque, flagcxDevCounter_t counterId,
    int bits, flagcxDeviceMemoryOrder_t order) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  return trans->readCounter(counterId, bits, order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetWaitCounter(const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                        const void *coopOpaque, flagcxDevCounter_t counterId,
                        uint64_t least, int bits,
                        flagcxDeviceMemoryOrder_t order) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->waitCounter(*coop, counterId, least, bits, order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetFlush(const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                  const void *coopOpaque, flagcxDeviceMemoryOrder_t order) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->flush(*coop, order);
}

/* ================================================================
 * Category 9b: Net — Reset / Shadow (4)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetResetSignal(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                        flagcxDevSignal_t slot) {
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  net->resetSignal(slot);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetResetCounter(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                         flagcxDevCounter_t slot) {
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  net->resetCounter(slot);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetIncreaseSignalShadow(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                                 flagcxDevSignal_t slot, uint64_t delta) {
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  net->increaseSignalShadow(slot, delta);
}

/* ================================================================
 * Category 10: Transport — Two-Sided (4)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxDevNetSend(const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                 const void *coopOpaque,
                 const void FLAGCX_IR_GLOBAL_PTR *memOpaque, size_t offset,
                 size_t count, flagcxDataType_t datatype, int peer) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  return (int)trans->send(*coop, *mem, offset, count, datatype, peer);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxDevNetRecv(const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                 const void *coopOpaque,
                 const void FLAGCX_IR_GLOBAL_PTR *memOpaque, size_t offset,
                 size_t count, flagcxDataType_t datatype, int peer) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  return (int)trans->recv(*coop, *mem, offset, count, datatype, peer);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxDevNetWait(const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                 const void *coopOpaque) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  return (int)trans->wait(*coop);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxDevNetTerm(const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                 const void *coopOpaque) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  return (int)trans->term(*coop);
}

/* ================================================================
 * Category 11: Transport — One-Sided put
 * (6 supported + 10 deprecated compatibility variants)
 * ================================================================ */

/* (None, None) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetPut(const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                const void *teamOpaque, int peer,
                const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
                const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset,
                size_t bytes, const void *coopOpaque) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  const flagcxDevMem *dst = (const flagcxDevMem *)dstOpaque;
  const flagcxDevMem *src = (const flagcxDevMem *)srcOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->put(*team, peer, *dst, dstOffset, *src, srcOffset, bytes,
             flagcxDevNet_None{}, flagcxDevNet_None{}, *coop);
}

/* (SigInc, None) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevNetPut_RSigInc(
    const void FLAGCX_IR_GLOBAL_PTR *transOpaque, const void *teamOpaque,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    const void *coopOpaque, flagcxDevSignal_t remoteSignal) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  const flagcxDevMem *dst = (const flagcxDevMem *)dstOpaque;
  const flagcxDevMem *src = (const flagcxDevMem *)srcOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->put(*team, peer, *dst, dstOffset, *src, srcOffset, bytes,
             flagcxDevNet_SignalInc{remoteSignal}, flagcxDevNet_None{}, *coop);
}

/* (SigAdd, None) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevNetPut_RSigAdd(
    const void FLAGCX_IR_GLOBAL_PTR *transOpaque, const void *teamOpaque,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    const void *coopOpaque, flagcxDevSignal_t remoteSignal,
    uint64_t remoteValue) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  const flagcxDevMem *dst = (const flagcxDevMem *)dstOpaque;
  const flagcxDevMem *src = (const flagcxDevMem *)srcOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->put(*team, peer, *dst, dstOffset, *src, srcOffset, bytes,
             flagcxDevNet_SignalAdd{remoteSignal, remoteValue},
             flagcxDevNet_None{}, *coop);
}

/* (None, CtrInc) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevNetPut_LCtrInc(
    const void FLAGCX_IR_GLOBAL_PTR *transOpaque, const void *teamOpaque,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    const void *coopOpaque, flagcxDevCounter_t localCounter) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  const flagcxDevMem *dst = (const flagcxDevMem *)dstOpaque;
  const flagcxDevMem *src = (const flagcxDevMem *)srcOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->put(*team, peer, *dst, dstOffset, *src, srcOffset, bytes,
             flagcxDevNet_None{}, flagcxDevNet_CounterInc{localCounter}, *coop);
}

/* (SigInc, CtrInc) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetPut_RSigInc_LCtrInc(
    const void FLAGCX_IR_GLOBAL_PTR *transOpaque, const void *teamOpaque,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    const void *coopOpaque, flagcxDevSignal_t remoteSignal,
    flagcxDevCounter_t localCounter) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  const flagcxDevMem *dst = (const flagcxDevMem *)dstOpaque;
  const flagcxDevMem *src = (const flagcxDevMem *)srcOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->put(*team, peer, *dst, dstOffset, *src, srcOffset, bytes,
             flagcxDevNet_SignalInc{remoteSignal},
             flagcxDevNet_CounterInc{localCounter}, *coop);
}

/* (SigAdd, CtrInc) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetPut_RSigAdd_LCtrInc(
    const void FLAGCX_IR_GLOBAL_PTR *transOpaque, const void *teamOpaque,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    const void *coopOpaque, flagcxDevSignal_t remoteSignal,
    uint64_t remoteValue, flagcxDevCounter_t localCounter) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  const flagcxDevMem *dst = (const flagcxDevMem *)dstOpaque;
  const flagcxDevMem *src = (const flagcxDevMem *)srcOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->put(*team, peer, *dst, dstOffset, *src, srcOffset, bytes,
             flagcxDevNet_SignalAdd{remoteSignal, remoteValue},
             flagcxDevNet_CounterInc{localCounter}, *coop);
}

/* ================================================================
 * Category 12: Transport — One-Sided signal (3)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetSignalSigInc(const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                         const void *teamOpaque, int peer,
                         const void *coopOpaque, flagcxDevSignal_t signal) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->signal(*team, peer, flagcxDevNet_SignalInc{signal}, *coop);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetSignalSigAdd(const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                         const void *teamOpaque, int peer,
                         const void *coopOpaque, flagcxDevSignal_t signal,
                         uint64_t value) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->signal(*team, peer, flagcxDevNet_SignalAdd{signal, value}, *coop);
}

/* ================================================================
 * Category 13: Transport — One-Sided putValue<uint64_t> (4)
 * ================================================================ */

/* (None, None) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetPutValue(const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                     const void *teamOpaque, int peer,
                     const void FLAGCX_IR_GLOBAL_PTR *dstOpaque,
                     size_t dstOffset, uint64_t value, const void *coopOpaque) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  const flagcxDevMem *dst = (const flagcxDevMem *)dstOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->putValue(*team, peer, *dst, dstOffset, value, flagcxDevNet_None{},
                  *coop);
}

/* (SigInc, None) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevNetPutValue_RSigInc(
    const void FLAGCX_IR_GLOBAL_PTR *transOpaque, const void *teamOpaque,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    uint64_t value, const void *coopOpaque, flagcxDevSignal_t remoteSignal) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  const flagcxDevMem *dst = (const flagcxDevMem *)dstOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->putValue(*team, peer, *dst, dstOffset, value,
                  flagcxDevNet_SignalInc{remoteSignal}, *coop);
}

/* (SigAdd, None) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevNetPutValue_RSigAdd(
    const void FLAGCX_IR_GLOBAL_PTR *transOpaque, const void *teamOpaque,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    uint64_t value, const void *coopOpaque, flagcxDevSignal_t remoteSignal,
    uint64_t remoteAddValue) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  const flagcxDevMem *dst = (const flagcxDevMem *)dstOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->putValue(*team, peer, *dst, dstOffset, value,
                  flagcxDevNet_SignalAdd{remoteSignal, remoteAddValue}, *coop);
}

/* ================================================================
 * Category 14: Transport — One-Sided get (1)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetGet(const void FLAGCX_IR_GLOBAL_PTR *transOpaque,
                const void *teamOpaque, int peer,
                const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset,
                const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
                size_t bytes, const void *coopOpaque) {
  const flagcxDevNet *trans = (const flagcxDevNet *)transOpaque;
  const flagcxTeam *team = (const flagcxTeam *)teamOpaque;
  const flagcxDevMem *src = (const flagcxDevMem *)srcOpaque;
  const flagcxDevMem *dst = (const flagcxDevMem *)dstOpaque;
  const flagcxCoopAny *coop = (const flagcxCoopAny *)coopOpaque;
  trans->get(*team, peer, *src, srcOffset, *dst, dstOffset, bytes, *coop);
}

// Include scalar IR implementations (struct-free API for Triton/LLVM)
#include "flagcx_device_scalar_ir_impl.h"

// Keep deprecated pre-Unified-IR one-sided symbols linkable.
#include "flagcx_device_compat_ir_impl.h"

#endif /* FLAGCX_CHECK_DEVICE_CC */
#endif /* FLAGCX_DEVICE_WRAPPER_IMPL_H_ */
