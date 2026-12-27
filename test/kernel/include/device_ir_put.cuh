/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#pragma once

// Shared HIP and MACA Unified IR kernels. Include after the S20 signal
// variants and the platform's cooperative participation helper.
// S21-S24 use slot = (coop * variants + variant) * 2 + team.
// Keep the loop uniform across the CTA, including lanes that only participate
// in block synchronization. Unrolling duplicates the inlined IR for each slot.
static FLAGCX_DEVICE_INLINE_FUNC flagcxDevCoopKind_t
unifiedPutCoop(int slot, int variants) {
  const int coop = slot / (2 * variants);
  return coop == 0   ? FLAGCX_COOP_THREAD
         : coop == 1 ? FLAGCX_COOP_WARP
                     : FLAGCX_COOP_BLOCK;
}

static FLAGCX_DEVICE_INLINE_FUNC int
unifiedPutPeer(const void FLAGCX_IR_GLOBAL_PTR *comm,
               flagcxDevTeamKind_t team) {
  if (team == FLAGCX_TEAM_INTRA)
    return (flagcxDevCommGetIntraRank(comm) + 1) %
           flagcxDevCommGetIntraSize(comm);
  const int rank = flagcxDevCommGetRank(comm);
  const int size = flagcxDevCommGetSize(comm);
  if (team == FLAGCX_TEAM_WORLD)
    return (rank + 1) % size;
  const int intraSize = flagcxDevCommGetIntraSize(comm);
  return (rank / intraSize + 1) % (size / intraSize);
}

// ---------------------------------------------------------------------------
// S21: flagcxDevPut + flagcxDevSignalInc + flagcxDevSignalAdd +
//      flagcxDevWaitSignal + flagcxDevReadSignal + flagcxDevResetSignal
//      — INTRA or INTER + WORLD (split put+signal form)
// 12 combos: 3 coop kinds × 2 signal variants × 2 teams.
// slot = (coopIdx * 2 + signalVariant) * 2 + teamIdx.
// Per combo:
//   ResetSignal(slot=combo) → Put(bytes) →
//   signalVariant==0: SignalInc → WaitSignal(slot, 1)
//   signalVariant==1: SignalAdd(value=3) → WaitSignal(slot, 3)
//   Then verify payload.
// Each CTA records its verdict. The host verifies the payload separately.
// ---------------------------------------------------------------------------
static FLAGCX_DEVICE_INLINE_FUNC void
runPutSignalWait(flagcxDevTeamKind_t firstTeam,
                 const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                 const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                 const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *result,
                 size_t bytes, unsigned skew, int selectedVariant) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  const int worldRank = flagcxDevCommGetRank(devCommPtr);

  const int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  const int nContexts = comm->getContextCount();
  const flagcxDevContext_t contextId =
      nContexts > 0 ? myBlockIdx % nContexts : 0;

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  const auto slice = unifiedPayloadSlice(bytes, myBlockIdx);
  bool ok = true;

  constexpr int variants = FLAGCX_UNIFIED_IR_SIGNAL_ADD + 1;
  constexpr int slots = kFlagcxTestPayloadGroups * variants;
#pragma unroll 1
  for (int slot = 0; slot < slots; ++slot) {
    const int variant = (slot / 2) % variants;
    if (variant != selectedVariant)
      continue;
    const auto coopKind = unifiedPutCoop(slot, variants);
    const auto teamKind = slot % 2 ? FLAGCX_TEAM_WORLD : firstTeam;
    const int peer = unifiedPutPeer(devCommPtr, teamKind);
    const int completion = unifiedCompletionId(myBlockIdx, slot);
    const auto sig = static_cast<flagcxDevSignal_t>(completion);
    const uint64_t expected = variant == FLAGCX_UNIFIED_IR_SIGNAL_INC ? 1 : 3;
    if (FLAGCX_THREAD_IDX_X == 0)
      flagcxDevResetSignal(devCommPtr, contextId, sig);
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,
                         flagcxDeviceScopeSystem);
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {
      const size_t off =
          size_t(unifiedPayloadGroup(slot, variants)) * bytes + slice.offset;
      flagcxDevPut(devCommPtr, dstMemPtr, off, srcMemPtr, off, slice.bytes,
                   teamKind, peer, contextId, coopKind, flagcxDeviceScopeSystem,
                   flagcxDeviceMemoryOrderRelease);
      if (variant == FLAGCX_UNIFIED_IR_SIGNAL_INC) {
        flagcxDevSignalInc(devCommPtr, teamKind, peer, sig, contextId, coopKind,
                           flagcxDeviceScopeSystem);
      } else {
        flagcxDevSignalAdd(devCommPtr, teamKind, peer, sig, (uint64_t)3,
                           contextId, coopKind, flagcxDeviceScopeSystem);
      }
    }
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
    if (flagcxUnifiedIrTestCoopActive(coopKind))
      flagcxDevWaitSignal(devCommPtr, sig, expected, kCompletionBits, contextId,
                          coopKind, flagcxDeviceMemoryOrderAcquire);
    if (FLAGCX_THREAD_IDX_X == 0) {
      uint64_t v =
          flagcxDevReadSignal(devCommPtr, sig, kCompletionBits, contextId,
                              flagcxDeviceMemoryOrderAcquire);
      if (v != expected)
        ok = false;
    }
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
  }

  // Drain this CTA before the host validates and reuses the payload.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                 flagcxDeviceMemoryOrderRelaxed);

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
}

__global__ void
kernelDevPutSignalWaitIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                                  int *result, size_t bytes, unsigned skew,
                                  int selectedVariant) {
  runPutSignalWait(FLAGCX_TEAM_INTRA, devCommPtr, dstMemPtr, srcMemPtr, result,
                   bytes, skew, selectedVariant);
}

void launchKernelDevPutSignalWaitIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew, int selectedVariant) {
  kernelDevPutSignalWaitIntraWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, dstMemPtr, srcMemPtr, devResult, bytes, skew,
      selectedVariant);
}

// ---------------------------------------------------------------------------
// S22: flagcxDevPut_RSigInc + flagcxDevPut_RSigAdd — INTRA or INTER + WORLD teams
// 12 combos: 3 coop kinds × 2 remote-signal variants × 2 teams.
// slot = (coopIdx * 2 + signalVariant) * 2 + teamIdx.
// Per combo:
//   ResetSignal(slot) → assert ReadSignal==0
//   signalVariant==0: Put_RSigInc (expected=1)
//   signalVariant==1: Put_RSigAdd(value=3) (expected=3)
//   WaitSignal(slot, expected) → assert ReadSignal==expected
// Each CTA records its verdict. The host verifies the payload separately.
// ---------------------------------------------------------------------------
static FLAGCX_DEVICE_INLINE_FUNC void
runPutRSig(flagcxDevTeamKind_t firstTeam,
           const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
           const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
           const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *result,
           size_t bytes, unsigned skew, int selectedVariant) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  const int worldRank = flagcxDevCommGetRank(devCommPtr);

  const int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  const int nContexts = comm->getContextCount();
  const flagcxDevContext_t contextId =
      nContexts > 0 ? myBlockIdx % nContexts : 0;

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  const auto slice = unifiedPayloadSlice(bytes, myBlockIdx);
  bool ok = true;

  constexpr int variants = FLAGCX_UNIFIED_IR_SIGNAL_ADD + 1;
  constexpr int slots = kFlagcxTestPayloadGroups * variants;
#pragma unroll 1
  for (int slot = 0; slot < slots; ++slot) {
    const int variant = (slot / 2) % variants;
    if (variant != selectedVariant)
      continue;
    const auto coopKind = unifiedPutCoop(slot, variants);
    const auto teamKind = slot % 2 ? FLAGCX_TEAM_WORLD : firstTeam;
    const int peer = unifiedPutPeer(devCommPtr, teamKind);
    const int completion = unifiedCompletionId(myBlockIdx, slot);
    const auto sig = static_cast<flagcxDevSignal_t>(completion);
    const uint64_t expected = variant == FLAGCX_UNIFIED_IR_SIGNAL_INC ? 1 : 3;
    if (FLAGCX_THREAD_IDX_X == 0)
      flagcxDevResetSignal(devCommPtr, contextId, sig);
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
    if (FLAGCX_THREAD_IDX_X == 0) {
      uint64_t v =
          flagcxDevReadSignal(devCommPtr, sig, kCompletionBits, contextId,
                              flagcxDeviceMemoryOrderAcquire);
      if (v != 0)
        ok = false;
    }
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,
                         flagcxDeviceScopeSystem);
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {
      const size_t off =
          size_t(unifiedPayloadGroup(slot, variants)) * bytes + slice.offset;
      if (variant == FLAGCX_UNIFIED_IR_SIGNAL_INC)
        flagcxDevPut_RSigInc(devCommPtr, dstMemPtr, off, srcMemPtr, off,
                             slice.bytes, teamKind, peer, contextId, coopKind,
                             flagcxDeviceScopeSystem,
                             flagcxDeviceMemoryOrderRelease, sig);
      else
        flagcxDevPut_RSigAdd(devCommPtr, dstMemPtr, off, srcMemPtr, off,
                             slice.bytes, teamKind, peer, contextId, coopKind,
                             flagcxDeviceScopeSystem,
                             flagcxDeviceMemoryOrderRelease, sig, (uint64_t)3);
    }
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
    if (flagcxUnifiedIrTestCoopActive(coopKind))
      flagcxDevWaitSignal(devCommPtr, sig, expected, kCompletionBits, contextId,
                          coopKind, flagcxDeviceMemoryOrderAcquire);
    if (FLAGCX_THREAD_IDX_X == 0) {
      uint64_t v =
          flagcxDevReadSignal(devCommPtr, sig, kCompletionBits, contextId,
                              flagcxDeviceMemoryOrderAcquire);
      if (v != expected)
        ok = false;
    }
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
  }

  // Drain this CTA before the host validates and reuses the payload.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                 flagcxDeviceMemoryOrderRelaxed);

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
}

__global__ void
kernelDevPutRSigIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                            const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                            const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                            int *result, size_t bytes, unsigned skew,
                            int selectedVariant) {
  runPutRSig(FLAGCX_TEAM_INTRA, devCommPtr, dstMemPtr, srcMemPtr, result, bytes,
             skew, selectedVariant);
}

void launchKernelDevPutRSigIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew, int selectedVariant) {
  kernelDevPutRSigIntraWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, dstMemPtr, srcMemPtr, devResult, bytes, skew,
      selectedVariant);
}

// ---------------------------------------------------------------------------
// S23: flagcxDevPut_LCtrInc + flagcxDevPut_RSigInc_LCtrInc +
//      flagcxDevPut_RSigAdd_LCtrInc — INTRA or INTER + WORLD teams
// 18 combos: 3 coop kinds × 3 put variants × 2 teams.
// slot = (coopIdx * 3 + variant) * 2 + teamIdx, counter = signal = slot.
// Per combo:
//   ResetCounter(ctr=combo) → assert ReadCounter==0
//   ResetSignal(sig=combo) → assert ReadSignal==0
//   variant==0: Put_LCtrInc (counter-only)
//   variant==1: Put_RSigInc_LCtrInc (signal+counter, sig expected=1)
//   variant==2: Put_RSigAdd_LCtrInc (signal+counter, sig expected=3)
//   WaitCounter(ctr=combo, 1) → assert ReadCounter==1
//   Two empty counter-only puts → assert ReadCounter==3 after flush
//   If variant!=0: WaitSignal(sig=combo, expected) → assert
//   ReadSignal==expected
// Each CTA records its verdict. The host verifies the payload separately.
// ---------------------------------------------------------------------------
enum {
  FLAGCX_UNIFIED_IR_PUT_LCTR_INC = 0,
  FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC = 1,
  FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC = 2,
};

static FLAGCX_DEVICE_INLINE_FUNC void
runPutCounter(flagcxDevTeamKind_t firstTeam,
              const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
              const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
              const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *result,
              size_t bytes, unsigned skew, int selectedVariant) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  const int worldRank = flagcxDevCommGetRank(devCommPtr);

  const int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  const int nContexts = comm->getContextCount();
  const flagcxDevContext_t contextId =
      nContexts > 0 ? myBlockIdx % nContexts : 0;

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  const auto slice = unifiedPayloadSlice(bytes, myBlockIdx);
  bool ok = true;

  constexpr int variants = FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC + 1;
  constexpr int slots = kFlagcxTestPayloadGroups * variants;
#pragma unroll 1
  for (int slot = 0; slot < slots; ++slot) {
    const int variant = (slot / 2) % variants;
    if (variant != selectedVariant)
      continue;
    const auto coopKind = unifiedPutCoop(slot, variants);
    const auto teamKind = slot % 2 ? FLAGCX_TEAM_WORLD : firstTeam;
    const int peer = unifiedPutPeer(devCommPtr, teamKind);
    const int completion = unifiedCompletionId(myBlockIdx, slot);
    const auto sig = static_cast<flagcxDevSignal_t>(completion);
    const auto ctr = static_cast<flagcxDevCounter_t>(completion);

    // Reset counter and signal
    if (FLAGCX_THREAD_IDX_X == 0) {
      flagcxDevResetCounter(devCommPtr, contextId, ctr);
      flagcxDevResetSignal(devCommPtr, contextId, sig);
    }
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
    // Assert both are zero
    if (FLAGCX_THREAD_IDX_X == 0) {
      uint64_t cv =
          flagcxDevReadCounter(devCommPtr, ctr, kCompletionBits, contextId,
                               flagcxDeviceMemoryOrderAcquire);
      uint64_t sv =
          flagcxDevReadSignal(devCommPtr, sig, kCompletionBits, contextId,
                              flagcxDeviceMemoryOrderAcquire);
      if (cv != 0 || sv != 0)
        ok = false;
    }
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,
                         flagcxDeviceScopeSystem);
    // Put operation with counter (and optionally signal)
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {
      const size_t off =
          size_t(unifiedPayloadGroup(slot, variants)) * bytes + slice.offset;
      if (variant == FLAGCX_UNIFIED_IR_PUT_LCTR_INC)
        flagcxDevPut_LCtrInc(devCommPtr, dstMemPtr, off, srcMemPtr, off,
                             slice.bytes, teamKind, peer, contextId, coopKind,
                             flagcxDeviceScopeSystem,
                             flagcxDeviceMemoryOrderRelease, ctr);
      else if (variant == FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC)
        flagcxDevPut_RSigInc_LCtrInc(devCommPtr, dstMemPtr, off, srcMemPtr, off,
                                     slice.bytes, teamKind, peer, contextId,
                                     coopKind, flagcxDeviceScopeSystem,
                                     flagcxDeviceMemoryOrderRelease, sig, ctr);
      else
        flagcxDevPut_RSigAdd_LCtrInc(
            devCommPtr, dstMemPtr, off, srcMemPtr, off, slice.bytes, teamKind,
            peer, contextId, coopKind, flagcxDeviceScopeSystem,
            flagcxDeviceMemoryOrderRelease, sig, (uint64_t)3, ctr);
    }
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
    // Wait and verify counter
    if (flagcxUnifiedIrTestCoopActive(coopKind))
      flagcxDevWaitCounter(devCommPtr, ctr, 1, kCompletionBits, contextId,
                           coopKind, flagcxDeviceMemoryOrderAcquire);
    if (FLAGCX_THREAD_IDX_X == 0) {
      uint64_t cv =
          flagcxDevReadCounter(devCommPtr, ctr, kCompletionBits, contextId,
                               flagcxDeviceMemoryOrderAcquire);
      if (cv != 1)
        ok = false;
    }
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
    // Only the combined variants signal the peer.
    if (variant != FLAGCX_UNIFIED_IR_PUT_LCTR_INC) {
      const uint64_t expectedSig =
          (variant == FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC) ? 1 : 3;
      if (flagcxUnifiedIrTestCoopActive(coopKind))
        flagcxDevWaitSignal(devCommPtr, sig, expectedSig, kCompletionBits,
                            contextId, coopKind,
                            flagcxDeviceMemoryOrderAcquire);
      if (FLAGCX_THREAD_IDX_X == 0) {
        uint64_t sv =
            flagcxDevReadSignal(devCommPtr, sig, kCompletionBits, contextId,
                                flagcxDeviceMemoryOrderAcquire);
        if (sv != expectedSig)
          ok = false;
      }
      flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
    }

    // Reuse a nonzero counter for two empty requests. Each still owns one
    // completion and neither may issue a second remote notification.
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {
      for (int repeat = 0; repeat < 2; ++repeat)
        flagcxDevPut_LCtrInc(devCommPtr, dstMemPtr, 0, srcMemPtr, 0, 0,
                             teamKind, peer, contextId, coopKind,
                             flagcxDeviceScopeSystem,
                             flagcxDeviceMemoryOrderRelease, ctr);
      flagcxDevWaitCounter(devCommPtr, ctr, 3, kCompletionBits, contextId,
                           coopKind, flagcxDeviceMemoryOrderAcquire);
    }
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
  }

  // Drain this CTA before the host validates and reuses the payload.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                 flagcxDeviceMemoryOrderRelaxed);

  if (FLAGCX_THREAD_IDX_X == 0) {
    for (int slot = 0; slot < slots; ++slot) {
      if ((slot / 2) % variants != selectedVariant)
        continue;
      const auto ctr = static_cast<flagcxDevCounter_t>(
          unifiedCompletionId(myBlockIdx, slot));
      if (flagcxDevReadCounter(devCommPtr, ctr, kCompletionBits, contextId,
                               flagcxDeviceMemoryOrderAcquire) != 3)
        ok = false;
    }
    result[myBlockIdx] = ok ? 1 : 0;
  }
}

__global__ void
kernelDevPutCounterIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                               const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                               const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                               int *result, size_t bytes, unsigned skew,
                               int selectedVariant) {
  runPutCounter(FLAGCX_TEAM_INTRA, devCommPtr, dstMemPtr, srcMemPtr, result,
                bytes, skew, selectedVariant);
}

void launchKernelDevPutCounterIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew, int selectedVariant) {
  kernelDevPutCounterIntraWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, dstMemPtr, srcMemPtr, devResult, bytes, skew,
      selectedVariant);
}

// ---------------------------------------------------------------------------
// S24: flagcxDevPutValue_RSigInc + flagcxDevPutValue_RSigAdd — INTRA or INTER + WORLD
// 12 combos: 3 coop kinds × 2 remote-signal variants × 2 teams.
// slot = (coopIdx * 2 + signalVariant) * 2 + teamIdx.
// Per combo:
//   ResetSignal(slot) → assert ReadSignal==0
//   signalVariant==0: PutValue_RSigInc (expected=1)
//   signalVariant==1: PutValue_RSigAdd(value=3) (expected=3)
//   WaitSignal(slot, expected) → assert ReadSignal==expected
// Each CTA records its verdict. The host verifies the payload separately.
// Buffer layout: each combo writes 1 uint64_t at slot offset.
// ---------------------------------------------------------------------------
static FLAGCX_DEVICE_INLINE_FUNC void runPutValueRSig(
    flagcxDevTeamKind_t firstTeam, const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr, int *result, unsigned skew) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  const int worldRank = flagcxDevCommGetRank(devCommPtr);

  const int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  const int nContexts = comm->getContextCount();
  const flagcxDevContext_t contextId =
      nContexts > 0 ? myBlockIdx % nContexts : 0;

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  bool ok = true;

  constexpr int variants = FLAGCX_UNIFIED_IR_SIGNAL_ADD + 1;
  constexpr int slots = kFlagcxTestPayloadGroups * variants;
#pragma unroll 1
  for (int slot = 0; slot < slots; ++slot) {
    const int variant = (slot / 2) % variants;
    const auto coopKind = unifiedPutCoop(slot, variants);
    const auto teamKind = slot % 2 ? FLAGCX_TEAM_WORLD : firstTeam;
    const int peer = unifiedPutPeer(devCommPtr, teamKind);
    const int completion = unifiedCompletionId(myBlockIdx, slot);
    const auto sig = static_cast<flagcxDevSignal_t>(completion);
    const uint64_t expected = variant == FLAGCX_UNIFIED_IR_SIGNAL_INC ? 1 : 3;
    if (FLAGCX_THREAD_IDX_X == 0)
      flagcxDevResetSignal(devCommPtr, contextId, sig);
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
    if (FLAGCX_THREAD_IDX_X == 0) {
      uint64_t v =
          flagcxDevReadSignal(devCommPtr, sig, kCompletionBits, contextId,
                              flagcxDeviceMemoryOrderAcquire);
      if (v != 0)
        ok = false;
    }
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,
                         flagcxDeviceScopeSystem);
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {
      const size_t off = (myBlockIdx * slots + slot) * sizeof(uint64_t);
      const uint64_t val =
          (uint64_t)(worldRank * 100 + myBlockIdx * slots + slot);
      if (variant == FLAGCX_UNIFIED_IR_SIGNAL_INC)
        flagcxDevPutValue_RSigInc(devCommPtr, dstMemPtr, off, val, teamKind,
                                  peer, contextId, coopKind,
                                  flagcxDeviceScopeSystem,
                                  flagcxDeviceMemoryOrderRelease, sig);
      else
        flagcxDevPutValue_RSigAdd(
            devCommPtr, dstMemPtr, off, val, teamKind, peer, contextId,
            coopKind, flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease,
            sig, (uint64_t)3);
    }
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
    if (flagcxUnifiedIrTestCoopActive(coopKind))
      flagcxDevWaitSignal(devCommPtr, sig, expected, kCompletionBits, contextId,
                          coopKind, flagcxDeviceMemoryOrderAcquire);
    if (FLAGCX_THREAD_IDX_X == 0) {
      uint64_t v =
          flagcxDevReadSignal(devCommPtr, sig, kCompletionBits, contextId,
                              flagcxDeviceMemoryOrderAcquire);
      if (v != expected)
        ok = false;
    }
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
  }

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
}

__global__ void
kernelDevPutValueRSigIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                 const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                 int *result, size_t /*bytes*/, unsigned skew) {
  runPutValueRSig(FLAGCX_TEAM_INTRA, devCommPtr, dstMemPtr, result, skew);
}

void launchKernelDevPutValueRSigIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew) {
  kernelDevPutValueRSigIntraWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, dstMemPtr, devResult, bytes, skew);
}

__global__ void
kernelDevPutSignalWaitInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                                  int *result, size_t bytes, unsigned skew,
                                  int selectedVariant) {
  runPutSignalWait(FLAGCX_TEAM_INTER, devCommPtr, dstMemPtr, srcMemPtr, result,
                   bytes, skew, selectedVariant);
}

void launchKernelDevPutSignalWaitInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew, int selectedVariant) {
  kernelDevPutSignalWaitInterWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, dstMemPtr, srcMemPtr, devResult, bytes, skew,
      selectedVariant);
}

__global__ void
kernelDevPutRSigInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                            const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                            const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                            int *result, size_t bytes, unsigned skew,
                            int selectedVariant) {
  runPutRSig(FLAGCX_TEAM_INTER, devCommPtr, dstMemPtr, srcMemPtr, result, bytes,
             skew, selectedVariant);
}

void launchKernelDevPutRSigInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew, int selectedVariant) {
  kernelDevPutRSigInterWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, dstMemPtr, srcMemPtr, devResult, bytes, skew,
      selectedVariant);
}

__global__ void
kernelDevPutCounterInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                               const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                               const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                               int *result, size_t bytes, unsigned skew,
                               int selectedVariant) {
  runPutCounter(FLAGCX_TEAM_INTER, devCommPtr, dstMemPtr, srcMemPtr, result,
                bytes, skew, selectedVariant);
}

void launchKernelDevPutCounterInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew, int selectedVariant) {
  kernelDevPutCounterInterWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, dstMemPtr, srcMemPtr, devResult, bytes, skew,
      selectedVariant);
}

__global__ void
kernelDevPutValueRSigInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                 const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                 int *result, size_t /*bytes*/, unsigned skew) {
  runPutValueRSig(FLAGCX_TEAM_INTER, devCommPtr, dstMemPtr, result, skew);
}

void launchKernelDevPutValueRSigInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew) {
  kernelDevPutValueRSigInterWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, dstMemPtr, devResult, bytes, skew);
}
