/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * FlagCX Device Scalar IR API — Implementation.
 *
 * This file implements the scalar (S-suffixed) IR functions.
 * It is included by the bitcode compilation unit alongside the existing
 * flagcx_device_wrapper_impl.h.
 ************************************************************************/
#ifndef FLAGCX_DEVICE_SCALAR_IR_IMPL_H_
#define FLAGCX_DEVICE_SCALAR_IR_IMPL_H_

#include "flagcx_device_scalar_ir.h"

// flagcx_device_core.h is already included by flagcx_device_wrapper_impl.h
// which includes us. We rely on its types (flagcxDevComm, flagcxCoopAny, etc.).

/* ================================================================
 * Internal helper: construct flagcxCoopAny from kind enum
 *
 * Used by all scalar functions that need a cooperative group.
 * Constructs the type-erased CoopAny on the stack transiently.
 * ================================================================ */

static FLAGCX_DEVICE_INLINE_FUNC flagcxCoopAny
flagcxMakeCoopFromKind(flagcxCoopKind_t kind) {
  switch (kind) {
    case FLAGCX_COOP_BLOCK:
      return flagcxCoopAny(flagcxCoopBlock());
    case FLAGCX_COOP_WARP:
      return flagcxCoopAny(flagcxCoopWarp());
    case FLAGCX_COOP_THREAD:
      return flagcxCoopAny(flagcxCoopThread());
    default:
      return flagcxCoopAny(flagcxCoopThread()); // fail-safe: no-op sync
  }
}

static FLAGCX_DEVICE_INLINE_FUNC flagcxCoopAny flagcxMakeCoopFromKindEx(
    flagcxCoopKind_t kind, uint64_t param0, uint32_t param1, uint32_t param2) {
  switch (kind) {
    case FLAGCX_COOP_BLOCK:
      return flagcxCoopAny(flagcxCoopBlock());
    case FLAGCX_COOP_WARP:
      return flagcxCoopAny(flagcxCoopWarp());
    case FLAGCX_COOP_THREAD:
      return flagcxCoopAny(flagcxCoopThread());
    case FLAGCX_COOP_TILE_SPAN:
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_PPU_ADAPTOR) ||                 \
    defined(USE_KUNLUNXIN_ADAPTOR)
      // Check for overflow before converting unsigned IR arguments to int.
      if (param0 > INT32_MAX || param1 > INT32_MAX || param2 > INT32_MAX)
        FLAGCX_DEVICE_TRAP();
#endif
      return flagcxCoopAny(
          flagcxCoopTileSpan((int)param0, (int)param1, (int)param2));
    case FLAGCX_COOP_LANES:
      return flagcxCoopAny(flagcxCoopLanes(param0));
    default:
      return flagcxCoopAny(flagcxCoopThread()); // fail-safe: no-op sync
  }
}

/* ================================================================
 * Internal helper: construct flagcxTeam from kind enum + comm
 * ================================================================ */

static FLAGCX_DEVICE_INLINE_FUNC bool
flagcxValidTeamKind(flagcxTeamKind_t kind) {
  return kind == FLAGCX_TEAM_INTRA || kind == FLAGCX_TEAM_WORLD ||
         kind == FLAGCX_TEAM_INTER;
}

static FLAGCX_DEVICE_INLINE_FUNC flagcxTeam
flagcxMakeTeamFromKind(const flagcxDevComm &comm, flagcxTeamKind_t kind) {
  switch (kind) {
    case FLAGCX_TEAM_INTRA:
      return flagcxTeamIntra(comm);
    case FLAGCX_TEAM_INTER:
      return flagcxTeamInter(comm);
    case FLAGCX_TEAM_WORLD:
      return flagcxTeamWorld(comm);
    default:
      return flagcxTeamIntra(comm);
  }
}

/* ================================================================
 * Internal helper: grid-wide barrier (sense-reversing)
 *
 * Synchronizes all blocks on the same GPU. Uses a monotonic
 * sense-flip protocol so it's safely reusable across iterations.
 * gridSyncState[0] = arrive counter, gridSyncState[1] = sense.
 * ================================================================ */

// Unused by every current IR entry point, and written against CUDA builtins
// (threadIdx/gridDim/atomicAdd). Keep it CUDA-only rather than porting dead
// code to platforms that have no device-wide atomic.
#if defined(__CUDACC__)
static FLAGCX_DEVICE_INLINE_FUNC void
flagcxGridSync(unsigned int *gridSyncState) {
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned int curSense = *(volatile unsigned int *)&gridSyncState[1];
    unsigned int arrived = atomicAdd(&gridSyncState[0], 1u) + 1;
    if (arrived == gridDim.x) {
      // Last block: reset counter, flip sense to release others
      atomicExch(&gridSyncState[0], 0u);
      __threadfence();
      atomicExch(&gridSyncState[1], 1u - curSense);
    } else {
      // Spin until sense flips (all blocks arrived)
#ifndef NDEBUG
      unsigned int __spins = 0;
#endif
      while (*(volatile unsigned int *)&gridSyncState[1] == curSense) {
#ifndef NDEBUG
        if (++__spins >= 100000000u)
          __trap(); // grid barrier timeout — likely a hang
#endif
      }
    }
  }
  __syncthreads();
}
#endif // __CUDACC__

/* ================================================================
 * Category 2: Scalar Cooperative Group (6)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxCoopThreadRankS(flagcxCoopKind_t kind) {
  flagcxCoopAny coop = flagcxMakeCoopFromKind(kind);
  return coop.threadRank();
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxCoopSizeS(flagcxCoopKind_t kind) {
  flagcxCoopAny coop = flagcxMakeCoopFromKind(kind);
  return coop.size();
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxCoopSyncS(flagcxCoopKind_t kind) {
  flagcxCoopAny coop = flagcxMakeCoopFromKind(kind);
  coop.sync();
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxCoopThreadRankExS(flagcxCoopKind_t kind, uint64_t param0, uint32_t param1,
                        uint32_t param2) {
  flagcxCoopAny coop = flagcxMakeCoopFromKindEx(kind, param0, param1, param2);
  return coop.threadRank();
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxCoopSizeExS(flagcxCoopKind_t kind, uint64_t param0, uint32_t param1,
                  uint32_t param2) {
  flagcxCoopAny coop = flagcxMakeCoopFromKindEx(kind, param0, param1, param2);
  return coop.size();
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxCoopSyncExS(flagcxCoopKind_t kind, uint64_t param0, uint32_t param1,
                  uint32_t param2) {
  flagcxCoopAny coop = flagcxMakeCoopFromKindEx(kind, param0, param1, param2);
  coop.sync();
}

/* ================================================================
 * Category 3: Scalar Team (2)
 *
 * Suffix 'S' = scalar-style (enum-based), vs 'C' = C-wrapper style
 * (opaque struct pointer) in flagcx_device_wrapper_impl.h.
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxTeamRankToWorldS(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                       flagcxTeamKind_t teamKind, int rank) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  flagcxTeam team = flagcxMakeTeamFromKind(*comm, teamKind);
  return flagcxTeamRankToWorld(*comm, team, rank);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxTeamRankToIntraS(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                       flagcxTeamKind_t teamKind, int rank) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  flagcxTeam team = flagcxMakeTeamFromKind(*comm, teamKind);
  return flagcxTeamRankToIntra(*comm, team, rank);
}

/* ================================================================
 * Category 4: Pointer Access (scalar team) (6)
 * ================================================================ */

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
flagcxGetPeerPointerS(const void FLAGCX_IR_GLOBAL_PTR *memOpaque, size_t offset,
                      const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                      flagcxTeamKind_t teamKind, int peer) {
  if (!memOpaque || !commOpaque || !flagcxValidTeamKind(teamKind) ||
      ((const flagcxDevComm *)commOpaque)->getIntraSize() <= 0)
    return nullptr;
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  flagcxTeam team = flagcxMakeTeamFromKind(*comm, teamKind);
  return FLAGCX_IR_GLOBAL_PTR_CAST(
      void, flagcxGetPeerPointer(*mem, offset, team, peer));
}

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
flagcxGetPeerPointerWithAccessS(const void FLAGCX_IR_GLOBAL_PTR *memOpaque,
                                size_t offset,
                                const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                                flagcxTeamKind_t teamKind, int peer,
                                flagcxDevPeerAccess_t access) {
  if (!memOpaque || !commOpaque || !flagcxValidTeamKind(teamKind) ||
      ((const flagcxDevComm *)commOpaque)->getIntraSize() <= 0)
    return nullptr;
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  flagcxTeam team = flagcxMakeTeamFromKind(*comm, teamKind);
  return FLAGCX_IR_GLOBAL_PTR_CAST(
      void, flagcxGetPeerPointerWithAccess(*mem, offset, team, peer, access));
}

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
flagcxGetLocalPointerS(const void FLAGCX_IR_GLOBAL_PTR *memOpaque,
                       size_t offset) {
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  return FLAGCX_IR_GLOBAL_PTR_CAST(void, flagcxGetLocalPointer(*mem, offset));
}

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
flagcxGetIntraPointerS(const void FLAGCX_IR_GLOBAL_PTR *memOpaque,
                       size_t offset, int peer) {
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  return FLAGCX_IR_GLOBAL_PTR_CAST(void,
                                   flagcxGetIntraPointer(*mem, offset, peer));
}

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
flagcxGetIntraPointerWithAccessS(const void FLAGCX_IR_GLOBAL_PTR *memOpaque,
                                 size_t offset, int peer,
                                 flagcxDevPeerAccess_t access) {
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  return FLAGCX_IR_GLOBAL_PTR_CAST(
      void, flagcxGetIntraPointerWithAccess(*mem, offset, peer, access));
}

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR void *
flagcxGetMulticastPointerS(const void FLAGCX_IR_GLOBAL_PTR *memOpaque,
                           size_t offset,
                           const void FLAGCX_IR_GLOBAL_PTR *commOpaque) {
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  return FLAGCX_IR_GLOBAL_PTR_CAST(
      void, flagcxGetMulticastPointer(*mem, offset, *comm));
}

static FLAGCX_DEVICE_INLINE_FUNC flagcxTeam
flagcxMakeInterTeamFromNet(const flagcxDevNet &net) {
  return flagcxInterTeamFromComm(net._dc);
}

/* ================================================================
 * Category 6: Scalar Barrier — Intra (3)
 *
 * ArriveS/WaitS read the live epoch directly from epochBuffer[index].
 * The barrier's wait() writes back the advanced epoch to the same slot.
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxIntraBarrierArriveS(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                          flagcxCoopKind_t coopKind, uint32_t index,
                          bool multimem, flagcxDeviceMemoryOrder_t order) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  flagcxTeam team = flagcxTeamIntra(*comm);
  flagcxDevBarrier<flagcxTeamTagIntra, flagcxCoopAny> bar(coop, *comm, team,
                                                          index, multimem);
  bar.arrive(order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxIntraBarrierWaitS(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                        flagcxCoopKind_t coopKind, uint32_t index,
                        bool multimem, flagcxDeviceMemoryOrder_t order) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  flagcxTeam team = flagcxTeamIntra(*comm);
  flagcxDevBarrier<flagcxTeamTagIntra, flagcxCoopAny> bar(coop, *comm, team,
                                                          index, multimem);
  bar.wait(order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxIntraBarrierSyncS(const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                        flagcxCoopKind_t coopKind, uint32_t index,
                        bool multimem, flagcxDeviceMemoryOrder_t order) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  flagcxTeam team = flagcxTeamIntra(*comm);
  flagcxDevBarrier<flagcxTeamTagIntra, flagcxCoopAny> bar(coop, *comm, team,
                                                          index, multimem);
  bar.sync(order);
}

/* ================================================================
 * Category 7: Scalar Barrier — Inter (1)
 *
 * Inter barriers take a flagcxDevNet (which contains the full comm).
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxInterBarrierSyncS(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                        flagcxCoopKind_t coopKind, uint32_t index,
                        flagcxDeviceMemoryOrder_t order,
                        flagcxDevNetFenceLevel fence) {
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  flagcxTeam team = flagcxMakeInterTeamFromNet(*net);
  flagcxDevBarrier<flagcxTeamTagInter, flagcxCoopAny> bar(coop, *net, team,
                                                          index);
  bar.sync(order, fence);
}

/* ================================================================
 * Category 8: Scalar Barrier — World (1)
 *
 * World barriers use flagcxTeamTagWorld tag dispatch.
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxWorldBarrierSyncS(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                        flagcxCoopKind_t coopKind, uint32_t index,
                        bool multimem, flagcxDeviceMemoryOrder_t order,
                        flagcxDevNetFenceLevel fence) {
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopAny> bar(
      coop, flagcxTeamTagWorld{}, *net, index, multimem);
  bar.sync(order, fence);
}

/* ================================================================
 * Category 9: Net — Obtain Pre-Allocated Transport (1)
 *
 * Returns a pointer into the comm-owned pre-allocated flagcxDevNet[]
 * array (device-resident, built by flagcxDevCommGetDevicePtr).
 * Lifetime: valid as long as the DevComm device pointer is alive
 * (freed on flagcxDevCommDestroy or flagcxDevCommFreeDevicePtr).
 * The returned pointer is read-only and safe to use from any thread.
 * ================================================================ */

FLAGCX_IR_EXTERN_C
FLAGCX_DEVICE_INLINE_FUNC FLAGCX_IR_GLOBAL_RETURN_PTR const void *
flagcxDevNetGetFromCommS(const void FLAGCX_IR_GLOBAL_PTR *commOpaque, int idx) {
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  if (!comm)
    return nullptr;
  // Return pointer into pre-allocated device array (built by
  // flagcxDevCommGetDevicePtr). Each entry is a fully-constructed
  // flagcxDevNet for that context index — no per-call construction.
  auto nets = flagcxDevCommNetContexts(*comm);
  if (!nets || comm->_contextCount <= 0)
    return nullptr;
  int safeIdx = (int)((unsigned)idx % (unsigned)comm->_contextCount);
  return FLAGCX_IR_GLOBAL_PTR_CAST(const void, &nets[safeIdx]);
}

/* ================================================================
 * Category 10: Net — Signal / Counter / Flush (scalar coop) (7+3)
 * ================================================================ */

// A non-Ex transfer has no mask or span parameters. Reject those kinds before
// flagcxMakeCoopFromKind can turn them into independent Thread requests.
static FLAGCX_DEVICE_INLINE_FUNC bool
flagcxValidateTransferKind(flagcxCoopKind_t kind) {
  if (kind == FLAGCX_COOP_THREAD || kind == FLAGCX_COOP_BLOCK)
    return true;
#if defined(USE_KUNLUNXIN_ADAPTOR)
  if (kind == FLAGCX_COOP_WARP && FLAGCX_SIMT_WIDTH == FLAGCX_BLOCK_DIM_X)
    return true;
#elif !defined(USE_ENFLAME_ADAPTOR)
  if (kind == FLAGCX_COOP_WARP)
    return true;
#endif
  flagcxRejectDeviceOperation();
  return false;
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC uint64_t flagcxDevNetReadSignalS(
    const void FLAGCX_IR_GLOBAL_PTR *netOpaque, flagcxDevSignal_t signalId,
    int bits, flagcxDeviceMemoryOrder_t order) {
  if (!netOpaque) {
    flagcxRejectDeviceOperation();
    return 0;
  }
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  return net->readSignal(signalId, bits, order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetWaitSignalS(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                        flagcxCoopKind_t coopKind, flagcxDevSignal_t signalId,
                        uint64_t least, int bits,
                        flagcxDeviceMemoryOrder_t order) {
  if (!flagcxValidateTransferKind(coopKind))
    return;
  if (!netOpaque)
    return flagcxRejectDeviceOperation();
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  net->waitSignal(coop, signalId, least, bits, order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetWaitSignalMeetShadowS(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                                  flagcxCoopKind_t coopKind,
                                  flagcxDevSignal_t signalId, int bits,
                                  flagcxDeviceMemoryOrder_t order) {
  if (!flagcxValidateTransferKind(coopKind))
    return;
  if (!netOpaque)
    return flagcxRejectDeviceOperation();
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  net->waitSignalMeetShadow(coop, signalId, bits, order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC uint64_t flagcxDevNetReadCounterS(
    const void FLAGCX_IR_GLOBAL_PTR *netOpaque, flagcxDevCounter_t counterId,
    int bits, flagcxDeviceMemoryOrder_t order) {
  if (!netOpaque) {
    flagcxRejectDeviceOperation();
    return 0;
  }
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  return net->readCounter(counterId, bits, order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetWaitCounterS(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                         flagcxCoopKind_t coopKind,
                         flagcxDevCounter_t counterId, uint64_t least, int bits,
                         flagcxDeviceMemoryOrder_t order) {
  if (!flagcxValidateTransferKind(coopKind))
    return;
  if (!netOpaque)
    return flagcxRejectDeviceOperation();
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  net->waitCounter(coop, counterId, least, bits, order);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetFlushS(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                   flagcxCoopKind_t coopKind, flagcxDeviceMemoryOrder_t order) {
  if (!flagcxValidateTransferKind(coopKind))
    return;
  if (!netOpaque)
    return flagcxRejectDeviceOperation();
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  net->flush(coop, order);
}

/* Reset / Shadow — shared with C-API, defined in flagcx_device_wrapper_impl.h.
 * Not duplicated here to avoid ODR violations when both headers are included
 * in the same translation unit. */

/* ================================================================
 * Category 11: Net — Two-Sided (scalar coop) (4)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxDevNetSendS(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                  flagcxCoopKind_t coopKind,
                  const void FLAGCX_IR_GLOBAL_PTR *memOpaque, size_t offset,
                  size_t count, flagcxDataType_t datatype, int peer) {
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  return (int)net->send(coop, *mem, offset, count, datatype, peer);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxDevNetRecvS(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                  flagcxCoopKind_t coopKind,
                  const void FLAGCX_IR_GLOBAL_PTR *memOpaque, size_t offset,
                  size_t count, flagcxDataType_t datatype, int peer) {
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  const flagcxDevMem *mem = (const flagcxDevMem *)memOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  return (int)net->recv(coop, *mem, offset, count, datatype, peer);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxDevNetWaitS(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                  flagcxCoopKind_t coopKind) {
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  return (int)net->wait(coop);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int
flagcxDevNetTermS(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                  flagcxCoopKind_t coopKind) {
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  return (int)net->term(coop);
}

/* ================================================================
 * Category 12: Net — One-Sided put (scalar coop + team kind) (16)
 * ================================================================ */

template <typename RA, typename LA>
static FLAGCX_DEVICE_INLINE_FUNC void
flagcxNetPutFromKind(const flagcxDevNet &net, flagcxTeam team, int peer,
                     const flagcxDevMem &dst, size_t dstOffset,
                     const flagcxDevMem &src, size_t srcOffset, size_t bytes,
                     RA ra, LA la, flagcxCoopKind_t kind) {
#if defined(FLAGCX_USE_XPU_NETIO)
  // The GDA provider requires an exact type. Its Warp/Block scopes post
  // one request per caller, whereas IR describes one request per group.
  // Keep those groups on the provider's unsupported path (zero posts).
  if (kind == FLAGCX_COOP_THREAD && net.context().useGda) {
    net.put(team, peer, dst, dstOffset, src, srcOffset, bytes, ra, la,
            flagcxCoopThread{});
    return;
  }
#endif
  net.put(team, peer, dst, dstOffset, src, srcOffset, bytes, ra, la,
          flagcxMakeCoopFromKind(kind));
}

#if defined(FLAGCX_USE_XPU_NETIO) && defined(__CUDACC__)
// Both IR families describe one request per group. Validate the context
// before the provider reads its error word or votes on per-lane input.
template <bool Value>
static FLAGCX_DEVICE_INLINE_FUNC bool
flagcxValidateGdaIrWrite(const flagcxDevComm &comm, const flagcxDevNet &net,
                         flagcxCoopKind_t kind, bool valid, bool direct,
                         const DeviceAPI::Window *dst = nullptr,
                         int worldPeer = -1, size_t dstOffset = 0) {
  if (!net.usesGda())
    return true;
  if (!comm._commBase.isOneSidedTransportReady() || !net.isValid()) {
    flagcxRejectDeviceOperation();
    return false;
  }
  using Provider = DefaultNetProvider<DeviceAPI::Platform>;
  // Only the leader posts an inline value. Every lane must still participate
  // in the same vote, including lanes with an invalid target range.
  if (Value && valid && !direct)
    valid = dst && Provider::validIrValueDestination(net.context(), *dst,
                                                     worldPeer, dstOffset);
  return Provider::validateIrWrite(net.context(), valid, direct, Value,
                                   kind == FLAGCX_COOP_WARP,
                                   kind == FLAGCX_COOP_BLOCK);
}
#endif

template <typename RA, typename LA>
static FLAGCX_DEVICE_INLINE_FUNC void
flagcxScalarPut(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                flagcxTeamKind_t teamKind, int peer,
                const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
                const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset,
                size_t bytes, RA ra, LA la, flagcxCoopKind_t coopKind) {
  if (!flagcxValidateTransferKind(coopKind))
    return;
  if (!netOpaque || !commOpaque)
    return flagcxRejectDeviceOperation();
  const auto &net = *(const flagcxDevNet *)netOpaque;
  const auto &comm = *(const flagcxDevComm *)commOpaque;
  const bool valid = dstOpaque && srcOpaque && flagcxValidTeamKind(teamKind);
#if defined(FLAGCX_USE_XPU_NETIO) && defined(__CUDACC__)
  if (!flagcxValidateGdaIrWrite<false>(comm, net, coopKind, valid, false))
    return;
#endif
  if (!valid)
    return flagcxRejectDeviceOperation();
  flagcxNetPutFromKind(net, flagcxMakeTeamFromKind(comm, teamKind), peer,
                       *(const flagcxDevMem *)dstOpaque, dstOffset,
                       *(const flagcxDevMem *)srcOpaque, srcOffset, bytes, ra,
                       la, coopKind);
}

/* (None, None) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetPutS(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                 const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                 flagcxTeamKind_t teamKind, int peer,
                 const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
                 const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset,
                 size_t bytes, flagcxCoopKind_t coopKind) {
  flagcxScalarPut(netOpaque, commOpaque, teamKind, peer, dstOpaque, dstOffset,
                  srcOpaque, srcOffset, bytes, flagcxDevNet_None{},
                  flagcxDevNet_None{}, coopKind);
}

/* (SigInc, None) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevNetPutS_RSigInc(
    const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxTeamKind_t teamKind,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    flagcxCoopKind_t coopKind, flagcxDevSignal_t remoteSignal) {
  flagcxScalarPut(netOpaque, commOpaque, teamKind, peer, dstOpaque, dstOffset,
                  srcOpaque, srcOffset, bytes,
                  flagcxDevNet_SignalInc{remoteSignal}, flagcxDevNet_None{},
                  coopKind);
}

/* (SigAdd, None) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevNetPutS_RSigAdd(
    const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxTeamKind_t teamKind,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    flagcxCoopKind_t coopKind, flagcxDevSignal_t remoteSignal,
    uint64_t remoteValue) {
  flagcxScalarPut(netOpaque, commOpaque, teamKind, peer, dstOpaque, dstOffset,
                  srcOpaque, srcOffset, bytes,
                  flagcxDevNet_SignalAdd{remoteSignal, remoteValue},
                  flagcxDevNet_None{}, coopKind);
}

/* (None, CtrInc) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevNetPutS_LCtrInc(
    const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxTeamKind_t teamKind,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    flagcxCoopKind_t coopKind, flagcxDevCounter_t localCounter) {
  flagcxScalarPut(netOpaque, commOpaque, teamKind, peer, dstOpaque, dstOffset,
                  srcOpaque, srcOffset, bytes, flagcxDevNet_None{},
                  flagcxDevNet_CounterInc{localCounter}, coopKind);
}

/* (SigInc, CtrInc) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetPutS_RSigInc_LCtrInc(
    const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxTeamKind_t teamKind,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    flagcxCoopKind_t coopKind, flagcxDevSignal_t remoteSignal,
    flagcxDevCounter_t localCounter) {
  flagcxScalarPut(netOpaque, commOpaque, teamKind, peer, dstOpaque, dstOffset,
                  srcOpaque, srcOffset, bytes,
                  flagcxDevNet_SignalInc{remoteSignal},
                  flagcxDevNet_CounterInc{localCounter}, coopKind);
}

/* (SigAdd, CtrInc) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetPutS_RSigAdd_LCtrInc(
    const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxTeamKind_t teamKind,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset, size_t bytes,
    flagcxCoopKind_t coopKind, flagcxDevSignal_t remoteSignal,
    uint64_t remoteValue, flagcxDevCounter_t localCounter) {
  flagcxScalarPut(netOpaque, commOpaque, teamKind, peer, dstOpaque, dstOffset,
                  srcOpaque, srcOffset, bytes,
                  flagcxDevNet_SignalAdd{remoteSignal, remoteValue},
                  flagcxDevNet_CounterInc{localCounter}, coopKind);
}

/* ================================================================
 * Category 13: Net — One-Sided signal (scalar) (3)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetSignalSigIncS(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                          const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                          flagcxTeamKind_t teamKind, int peer,
                          flagcxCoopKind_t coopKind, flagcxDevSignal_t signal) {
  if (!flagcxValidateTransferKind(coopKind))
    return;
  if (!netOpaque || !commOpaque || !flagcxValidTeamKind(teamKind))
    return flagcxRejectDeviceOperation();
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  flagcxTeam team = flagcxMakeTeamFromKind(*comm, teamKind);
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  net->signal(team, peer, flagcxDevNet_SignalInc{signal}, coop);
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetSignalSigAddS(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                          const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                          flagcxTeamKind_t teamKind, int peer,
                          flagcxCoopKind_t coopKind, flagcxDevSignal_t signal,
                          uint64_t value) {
  if (!flagcxValidateTransferKind(coopKind))
    return;
  if (!netOpaque || !commOpaque || !flagcxValidTeamKind(teamKind))
    return flagcxRejectDeviceOperation();
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  flagcxTeam team = flagcxMakeTeamFromKind(*comm, teamKind);
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  net->signal(team, peer, flagcxDevNet_SignalAdd{signal, value}, coop);
}

/* ================================================================
 * Category 14: Net — One-Sided putValue<uint64_t> (scalar) (4)
 * ================================================================ */

template <class RA>
static FLAGCX_DEVICE_INLINE_FUNC void flagcxScalarPutValue(
    const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxTeamKind_t teamKind,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    uint64_t value, flagcxCoopKind_t coopKind, RA ra) {
  if (!flagcxValidateTransferKind(coopKind))
    return;
  if (!netOpaque || !commOpaque)
    return flagcxRejectDeviceOperation();
  const auto &net = *(const flagcxDevNet *)netOpaque;
  const auto &comm = *(const flagcxDevComm *)commOpaque;
  const auto *dst = (const flagcxDevMem *)dstOpaque;
  const bool valid = dst && flagcxValidTeamKind(teamKind);
#if defined(FLAGCX_USE_XPU_NETIO) && defined(__CUDACC__)
  const int world =
      valid ? flagcxTeamRankToWorld(
                  comm, flagcxMakeTeamFromKind(comm, teamKind), peer)
            : -1;
  if (!flagcxValidateGdaIrWrite<true>(comm, net, coopKind, valid, false,
                                      dst ? &dst->_winBase : nullptr, world,
                                      dstOffset))
    return;
#endif
  if (!valid)
    return flagcxRejectDeviceOperation();
  net.putValue(flagcxMakeTeamFromKind(comm, teamKind), peer, *dst, dstOffset,
               value, ra, flagcxMakeCoopFromKind(coopKind));
}

/* (None) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevNetPutValueS(
    const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxTeamKind_t teamKind,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    uint64_t value, flagcxCoopKind_t coopKind) {
  flagcxScalarPutValue(netOpaque, commOpaque, teamKind, peer, dstOpaque,
                       dstOffset, value, coopKind, flagcxDevNet_None{});
}

/* (SigInc) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevNetPutValueS_RSigInc(
    const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxTeamKind_t teamKind,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    uint64_t value, flagcxCoopKind_t coopKind, flagcxDevSignal_t remoteSignal) {
  flagcxScalarPutValue(netOpaque, commOpaque, teamKind, peer, dstOpaque,
                       dstOffset, value, coopKind,
                       flagcxDevNet_SignalInc{remoteSignal});
}

/* (SigAdd) */
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void flagcxDevNetPutValueS_RSigAdd(
    const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
    const void FLAGCX_IR_GLOBAL_PTR *commOpaque, flagcxTeamKind_t teamKind,
    int peer, const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
    uint64_t value, flagcxCoopKind_t coopKind, flagcxDevSignal_t remoteSignal,
    uint64_t remoteAddValue) {
  flagcxScalarPutValue(netOpaque, commOpaque, teamKind, peer, dstOpaque,
                       dstOffset, value, coopKind,
                       flagcxDevNet_SignalAdd{remoteSignal, remoteAddValue});
}

/* ================================================================
 * Category 15: Net — One-Sided get (scalar) (1)
 * ================================================================ */

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void
flagcxDevNetGetS(const void FLAGCX_IR_GLOBAL_PTR *netOpaque,
                 const void FLAGCX_IR_GLOBAL_PTR *commOpaque,
                 flagcxTeamKind_t teamKind, int peer,
                 const void FLAGCX_IR_GLOBAL_PTR *srcOpaque, size_t srcOffset,
                 const void FLAGCX_IR_GLOBAL_PTR *dstOpaque, size_t dstOffset,
                 size_t bytes, flagcxCoopKind_t coopKind) {
  if (!flagcxValidateTransferKind(coopKind))
    return;
  if (!netOpaque || !commOpaque || !flagcxValidTeamKind(teamKind) ||
      !srcOpaque || !dstOpaque)
    return flagcxRejectDeviceOperation();
  const flagcxDevNet *net = (const flagcxDevNet *)netOpaque;
  const flagcxDevComm *comm = (const flagcxDevComm *)commOpaque;
  const flagcxDevMem *src = (const flagcxDevMem *)srcOpaque;
  const flagcxDevMem *dst = (const flagcxDevMem *)dstOpaque;
  flagcxTeam team = flagcxMakeTeamFromKind(*comm, teamKind);
  flagcxCoopAny coop = flagcxMakeCoopFromKind(coopKind);
  net->get(team, peer, *src, srcOffset, *dst, dstOffset, bytes, coop);
}

/* ================================================================
 * Include Unified One-Sided IR implementations
 *
 * The unified API builds on top of the scalar IR helpers defined above
 * (flagcxMakeTeamFromKind, flagcxMakeCoopFromKind, flagcxDevNetGetFromCommS,
 * barrier functions, etc.).
 * ================================================================ */
#include "flagcx_device_unified_ir_impl.h"

#endif /* FLAGCX_DEVICE_SCALAR_IR_IMPL_H_ */
