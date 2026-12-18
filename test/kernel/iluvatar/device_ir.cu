/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Device IR kernel implementations — CoreX kernels exercising FlagCX
 * Device API IR functions via device pointers.
 *
 * Intra-node (S1–S10): aligned with device_api_intra K1–K10.
 * Inter-node transport: separate section.
 *
 * Compiled by the CoreX compiler into device_ir.o.
 ************************************************************************/

#include "flagcx.h"
#include "flagcx_kernel.h"
#include "iluvatar_adaptor.h"
#include "flagcx_device_internal.h"

// IR wrapper declarations and inline implementations.
#include "flagcx_device_wrapper.h"
#include "flagcx_device_wrapper_impl.h" // also pulls in scalar_ir_impl.h

#include "device_ir.h"
#include "device_signal_test_layout.h"

// Resolve the CoreX completion width without inspecting backend storage.
static constexpr int kCompletionBits =
    flagcxBackendCompletionBits<DeviceAPI>::value;

// ===========================================================================
// Scalar IR (S-suffixed) kernels — Intra-Node (S1–S10)
// ===========================================================================

// ---------------------------------------------------------------------------
// S1: Comm Queries (Scalar)
// ---------------------------------------------------------------------------

__global__ void kernelCommQueriesS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *results) {
  if (FLAGCX_THREAD_IDX_X == 0 && FLAGCX_BLOCK_IDX_X == 0) {
    results[0] = flagcxDevCommGetRank(devCommPtr);
    results[1] = flagcxDevCommGetSize(devCommPtr);
    results[2] = flagcxDevCommGetIntraRank(devCommPtr);
    results[3] = flagcxDevCommGetIntraSize(devCommPtr);
  }
}

void launchKernelCommQueriesS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResults,
                              flagcxStream_t stream) {
  kernelCommQueriesS<<<1, 1, 0, stream->base>>>(devCommPtr, devResults);
}

// ---------------------------------------------------------------------------
// S2: Coop Groups (Scalar) — block, tile_span, lanes in one kernel
// ---------------------------------------------------------------------------

// Sub-kernel: block-level coop check (1 block, 32 threads)
__global__ void kernelCoopGroupsS_block(int *results) {
  int rank = flagcxCoopThreadRankS(FLAGCX_COOP_BLOCK);
  int size = flagcxCoopSizeS(FLAGCX_COOP_BLOCK);
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // Thread 0 checks all threads got correct rank/size
  __shared__ int pass;
  if (FLAGCX_THREAD_IDX_X == 0) pass = 1;
  __syncthreads();
  if (rank != (int)FLAGCX_THREAD_IDX_X || size != (int)FLAGCX_BLOCK_DIM_X)
    atomicExch(&pass, 0);
  __syncthreads();
  if (FLAGCX_THREAD_IDX_X == 0) results[0] = pass;
}

// Sub-kernel: tile_span coop check.
__global__ void kernelCoopGroupsS_tileSpan(int *results) {
  // CoreX only supports an exact full-block tile span. This 128-thread block
  // is two complete 64-lane waves.
  uint32_t t0 = 0;
  uint32_t nTiles = FLAGCX_BLOCK_DIM_X / FLAGCX_SIMT_WIDTH;
  uint32_t id = 0;

  int rank = flagcxCoopThreadRankExS(FLAGCX_COOP_TILE_SPAN, t0, nTiles, id);
  int size = flagcxCoopSizeExS(FLAGCX_COOP_TILE_SPAN, t0, nTiles, id);
  flagcxCoopSyncExS(FLAGCX_COOP_TILE_SPAN, t0, nTiles, id);

  // Expected group geometry follows the exact supported span.
  __shared__ int pass;
  if (FLAGCX_THREAD_IDX_X == 0) pass = 1;
  __syncthreads();
  if (rank != (int)FLAGCX_THREAD_IDX_X || size != (int)FLAGCX_BLOCK_DIM_X)
    atomicExch(&pass, 0);
  __syncthreads();
  if (FLAGCX_THREAD_IDX_X == 0) results[1] = pass;
}

// Sub-kernel: lanes coop check (one complete hardware warp/wave).
__global__ void kernelCoopGroupsS_lanes(int *results) {
  flagcxLaneMask_t laneMask = DeviceAPI::Intrin::fullMask();
  FLAGCX_SHARED_DECORATOR int laneValues[FLAGCX_SIMT_WIDTH];

  int rank = flagcxCoopThreadRankExS(FLAGCX_COOP_LANES, laneMask, 0, 0);
  int size = flagcxCoopSizeExS(FLAGCX_COOP_LANES, laneMask, 0, 0);
  laneValues[rank] = rank + 1;
  flagcxCoopSyncExS(FLAGCX_COOP_LANES, laneMask, 0, 0);

  // Expected: rank = lane index, size = hardware SIMT width.
  __shared__ int pass;
  if (FLAGCX_THREAD_IDX_X == 0) pass = 1;
  __syncthreads();
  if (rank != (int)FLAGCX_THREAD_IDX_X || size != FLAGCX_SIMT_WIDTH ||
      laneValues[FLAGCX_SIMT_WIDTH - 1] != FLAGCX_SIMT_WIDTH)
    atomicExch(&pass, 0);
  __syncthreads();
  if (FLAGCX_THREAD_IDX_X == 0) results[2] = pass;
}

void launchKernelCoopGroupsS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResults,
                             flagcxStream_t stream) {
  kernelCoopGroupsS_block<<<1, 32, 0, stream->base>>>(devResults);
  kernelCoopGroupsS_tileSpan<<<1, 128, 0, stream->base>>>(devResults);
  kernelCoopGroupsS_lanes<<<1, FLAGCX_SIMT_WIDTH, 0, stream->base>>>(
      devResults);
}

// ---------------------------------------------------------------------------
// S3: Team Queries (Scalar)
// ---------------------------------------------------------------------------

__global__ void kernelTeamQueriesS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *results) {
  if (FLAGCX_THREAD_IDX_X == 0 && FLAGCX_BLOCK_IDX_X == 0) {
    int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
    int worldRank =
        flagcxTeamRankToWorldS(devCommPtr, FLAGCX_TEAM_INTRA, intraRank);

    results[0] = intraRank;
    results[1] = worldRank;
  }
}

void launchKernelTeamQueriesS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResults,
                                   flagcxStream_t stream) {
  kernelTeamQueriesS<<<1, 1, 0, stream->base>>>(devCommPtr, devResults);
}

// ---------------------------------------------------------------------------
// S4: Local Pointer (Scalar)
// ---------------------------------------------------------------------------

__global__ void kernelLocalPointerS(const void FLAGCX_IR_GLOBAL_PTR *devMemPtr, void *rawBuff,
                                         int *results) {
  if (FLAGCX_THREAD_IDX_X == 0 && FLAGCX_BLOCK_IDX_X == 0) {
    // The Device IR boundary declares an address_space(1) return; convert
    // back to a generic pointer explicitly for ivcore.
    void *localPtr = (void *)flagcxGetLocalPointerS(devMemPtr, 0);
    // Verify local pointer is non-null and points to same data as rawBuff
    // (may be a different VA due to VMM flat-mapping)
    if (localPtr == nullptr) {
      results[0] = 0;
    } else {
      float val = *((volatile float *)localPtr);
      float expected = *((volatile float *)rawBuff);
      results[0] = (val == expected) ? 1 : 0;
    }
  }
}

void launchKernelLocalPointerS(const void FLAGCX_IR_GLOBAL_PTR *devMemPtr, void *rawBuff,
                                    int *devResults, flagcxStream_t stream) {
  kernelLocalPointerS<<<1, 1, 0, stream->base>>>(devMemPtr, rawBuff,
                                                       devResults);
}

// ---------------------------------------------------------------------------
// S5: Intra Pointer (Scalar)
// ---------------------------------------------------------------------------

__global__ void kernelIntraPointerS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                    const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                                    float *output, int count) {
  int myRank = flagcxDevCommGetIntraRank(devCommPtr);
  int nRanks = flagcxDevCommGetIntraSize(devCommPtr);
  int peer = (myRank + 1) % nRanks;

  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;
  for (int i = tid; i < count; i += nthreads) {
    size_t offset = i * sizeof(float);
    float *peerPtr = (float *)flagcxGetIntraPointerS(devMemPtr, offset, peer);
    output[i] = *peerPtr;
  }
}

__global__ void kernelIntraPointerWithAccessS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                              const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                                              float *output, int count) {
  int myRank = flagcxDevCommGetIntraRank(devCommPtr);
  int nRanks = flagcxDevCommGetIntraSize(devCommPtr);
  int peer = (myRank + 1) % nRanks;

  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;
  for (int i = tid; i < count; i += nthreads) {
    size_t offset = i * sizeof(float);
    float *peerPtr = (float *)flagcxGetIntraPointerWithAccessS(
        devMemPtr, offset, peer, flagcxDevPeerAccessReadOnly);
    if (output[i] != *peerPtr)
      output[i] = -1.0f;
  }
}

void launchKernelIntraPointerS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                    const void FLAGCX_IR_GLOBAL_PTR *devMemPtr, float *devOutput,
                                    int count,
                                    flagcxStream_t stream) {
  kernelIntraPointerS<<<4, 256, 0, stream->base>>>(
      devCommPtr, devMemPtr, devOutput, count);
  kernelIntraPointerWithAccessS<<<4, 256, 0, stream->base>>>(
      devCommPtr, devMemPtr, devOutput, count);
}

// ---------------------------------------------------------------------------
// S8: Intra Barrier Sync (Scalar)
// ---------------------------------------------------------------------------

__global__ void kernelIntraBarrierSyncS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                        const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                                        float *buffer, float *output,
                                        int count) {
  int myRank = flagcxDevCommGetIntraRank(devCommPtr);
  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;

  for (int i = tid; i < count; i += nthreads) {
    buffer[i] = (float)(myRank + 1);
  }

  flagcxIntraBarrierSyncS(devCommPtr, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderAcqRel);

  int nRanks = flagcxDevCommGetIntraSize(devCommPtr);
  int peer = (myRank + 1) % nRanks;
  for (int i = tid; i < count; i += nthreads) {
    size_t offset = i * sizeof(float);
    float *peerPtr = (float *)flagcxGetIntraPointerS(devMemPtr, offset, peer);
    output[i] = *peerPtr;
  }
}

void launchKernelIntraBarrierSyncS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                        const void FLAGCX_IR_GLOBAL_PTR *devMemPtr, float *buffer,
                                        float *output, int N,
                                        flagcxStream_t stream) {
  kernelIntraBarrierSyncS<<<4, 256, 0, stream->base>>>(
      devCommPtr, devMemPtr, buffer, output, N);
}

// ---------------------------------------------------------------------------
// S9: Intra Barrier Sync Split (Release + read + Acquire)
// ---------------------------------------------------------------------------

__global__ void kernelIntraBarrierArriveWaitS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                              const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                                              float *buffer, float *output,
                                              int count) {
  int myRank = flagcxDevCommGetIntraRank(devCommPtr);
  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;

  for (int i = tid; i < count; i += nthreads) {
    buffer[i] = (float)(myRank + 500);
  }

  flagcxIntraBarrierSyncS(devCommPtr, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelease);

  int nRanks = flagcxDevCommGetIntraSize(devCommPtr);
  int peer = (myRank + 1) % nRanks;
  for (int i = tid; i < count; i += nthreads) {
    size_t offset = i * sizeof(float);
    float *peerPtr = (float *)flagcxGetIntraPointerS(devMemPtr, offset, peer);
    output[i] = *peerPtr;
  }

  flagcxIntraBarrierSyncS(devCommPtr, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderAcquire);
}

void launchKernelIntraBarrierArriveWaitS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                        const void FLAGCX_IR_GLOBAL_PTR *devMemPtr, float *buffer,
                                        float *output, int N,
                                        flagcxStream_t stream) {
  kernelIntraBarrierArriveWaitS<<<4, 256, 0, stream->base>>>(
      devCommPtr, devMemPtr, buffer, output, N);
}

// ---------------------------------------------------------------------------
// S6: Peer Pointer (Scalar) — team-based peer memory access
// ---------------------------------------------------------------------------

__global__ void kernelPeerPointerS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                                   float *output, int count) {
  int myRank = flagcxDevCommGetIntraRank(devCommPtr);
  int nRanks = flagcxDevCommGetIntraSize(devCommPtr);
  int peer = (myRank + 1) % nRanks;

  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;
  for (int i = tid; i < count; i += nthreads) {
    size_t offset = i * sizeof(float);
    float *peerPtr = (float *)flagcxGetPeerPointerS(
        devMemPtr, offset, devCommPtr, FLAGCX_TEAM_INTRA, peer);
    output[i] = *peerPtr;
  }
}

__global__ void kernelPeerPointerWithAccessS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                             const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                                             float *output, int count) {
  int myRank = flagcxDevCommGetIntraRank(devCommPtr);
  int nRanks = flagcxDevCommGetIntraSize(devCommPtr);
  int peer = (myRank + 1) % nRanks;

  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;
  for (int i = tid; i < count; i += nthreads) {
    size_t offset = i * sizeof(float);
    float *peerPtr = (float *)flagcxGetPeerPointerWithAccessS(
        devMemPtr, offset, devCommPtr, FLAGCX_TEAM_INTRA, peer,
        flagcxDevPeerAccessReadOnly);
    if (output[i] != *peerPtr)
      output[i] = -1.0f;
  }
}

void launchKernelPeerPointerS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                              const void FLAGCX_IR_GLOBAL_PTR *devMemPtr, float *devOutput,
                              int count,
                              flagcxStream_t stream) {
  kernelPeerPointerS<<<4, 256, 0, stream->base>>>(
      devCommPtr, devMemPtr, devOutput, count);
  kernelPeerPointerWithAccessS<<<4, 256, 0, stream->base>>>(
      devCommPtr, devMemPtr, devOutput, count);
}

// ---------------------------------------------------------------------------
// S10: Intra AllReduce (Scalar) — composite using barriers + pointers
// ---------------------------------------------------------------------------

__global__ void kernelIntraAllReduceS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                           const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                                           float *buffer, int count) {
  int myRank = flagcxDevCommGetIntraRank(devCommPtr);
  int nRanks = flagcxDevCommGetIntraSize(devCommPtr);

  // Cooperative indexing: partition elements across all ranks so each element
  // is processed by exactly one rank (eliminates cross-GPU race).
  int localNthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;
  int globalTid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_DIM_X * (myRank + FLAGCX_BLOCK_IDX_X * nRanks);
  int globalNthreads = localNthreads * nRanks;

  // Pre-reduce barrier (acquire — ensure peer writes are visible)
  flagcxIntraBarrierSyncS(devCommPtr, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderAcquire);

  // Reduce + write: each rank handles a disjoint subset of elements,
  // reads from all peers, writes result to all peers.
  for (int i = globalTid; i < count; i += globalNthreads) {
    float sum = 0.0f;
    for (int peer = 0; peer < nRanks; peer++) {
      size_t offset = i * sizeof(float);
      float *peerPtr = (float *)flagcxGetIntraPointerS(devMemPtr, offset, peer);
      sum += *peerPtr;
    }
    for (int peer = 0; peer < nRanks; peer++) {
      size_t offset = i * sizeof(float);
      float *peerPtr = (float *)flagcxGetIntraPointerS(devMemPtr, offset, peer);
      *peerPtr = sum;
    }
  }

  // Post-reduce barrier (release — ensure writes are visible)
  flagcxIntraBarrierSyncS(devCommPtr, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelease);
}

void launchKernelIntraAllReduceS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *devMemPtr, float *buffer,
                                  int count, flagcxStream_t stream) {
  kernelIntraAllReduceS<<<4, 256, 0, stream->base>>>(
      devCommPtr, devMemPtr, buffer, count);
}

// ---------------------------------------------------------------------------
// S7: Multicast Pointer (Scalar) — NVLS-dependent, commented out
// ---------------------------------------------------------------------------

// __global__ void kernelScalarMulticastPointer(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
//                                              const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
//                                              float *output, int nElems) {
//   int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
//   if (tid < nElems) {
//     size_t offset = tid * sizeof(float);
//     float *mcPtr = (float *)flagcxGetMulticastPointerS(
//         devMemPtr, offset, devCommPtr);
//     output[tid] = *mcPtr;
//   }
// }
//
// void launchKernelMulticastPointerS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
//                                    const void FLAGCX_IR_GLOBAL_PTR *devMemPtr, float *devOutput,
//                                    int nBlocks, int nThreads,
//                                    flagcxStream_t stream) {
//   int nElems = nBlocks * nThreads;
//   kernelScalarMulticastPointer<<<nBlocks, nThreads, 0, stream->base>>>(
//       devCommPtr, devMemPtr, devOutput, nElems);
// }

// ===========================================================================
// Inter-Node Transport Tests (S1–S15, aligned with device_api_inter K1–K15)
// ===========================================================================

// ---------------------------------------------------------------------------
// S1: Transport Handle — GetFromCommS
// ---------------------------------------------------------------------------

__global__ void kernelNetGetFromCommS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *results) {
  if (FLAGCX_THREAD_IDX_X == 0 && FLAGCX_BLOCK_IDX_X == 0) {
    const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
    results[0] = (net != nullptr) ? 1 : 0;
    results[1] = flagcxDevCommGetIntraSize(devCommPtr);
    results[2] = ((const flagcxDevComm *)devCommPtr)->getContextCount();
  }
}

void launchKernelNetGetFromCommS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResults,
                                 flagcxStream_t stream) {
  kernelNetGetFromCommS<<<FLAGCX_DEVICE_CTA_COUNT, 128, 0, stream->base>>>(devCommPtr, devResults);
}

// ---------------------------------------------------------------------------
// S2: Signal/Counter Reset
// ---------------------------------------------------------------------------

__global__ void kernelNetResetS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *results) {
  if (FLAGCX_THREAD_IDX_X != 0)
    return;
  const void FLAGCX_IR_GLOBAL_PTR *net =
      flagcxDevNetGetFromCommS(devCommPtr, 0);
  int *r = results + FLAGCX_BLOCK_IDX_X * 3;
  r[0] = r[1] = r[2] = 0;
  if (!net || !((const flagcxDevNet *)net)->isValid())
    return;
  bool ok = true;
  for (int kind = 0; kind < FlagcxTestSignalKinds; ++kind) {
    int sig = legacySignalId((FlagcxTestSignalKind)kind, FLAGCX_BLOCK_IDX_X,
                             FLAGCX_GRID_DIM_X);
    flagcxDevNetResetSignal(net, sig);
    ok &= flagcxDevNetReadSignalS(net, sig, kCompletionBits,
                                  flagcxDeviceMemoryOrderAcquire) == 0;
  }
  r[0] = ok ? 1 : 0;
  int sig =
      legacySignalId(FlagcxTestPipeline, FLAGCX_BLOCK_IDX_X, FLAGCX_GRID_DIM_X);
  flagcxDevNetIncreaseSignalShadow(net, sig, 5);
  r[1] = flagcxDevNetReadSignalS(net, sig, kCompletionBits,
                                 flagcxDeviceMemoryOrderAcquire) == 0
             ? 1
             : 0;
  flagcxDevNetResetSignal(net, sig);
  flagcxDevNetResetCounter(net, FLAGCX_BLOCK_IDX_X);
  r[2] = flagcxDevNetReadCounterS(net, FLAGCX_BLOCK_IDX_X, kCompletionBits,
                                  flagcxDeviceMemoryOrderAcquire) == 0
             ? 1
             : 0;
}

void launchKernelNetResetS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResults,
                           flagcxStream_t stream) {
  kernelNetResetS<<<FLAGCX_DEVICE_CTA_COUNT, 128, 0, stream->base>>>(devCommPtr, devResults);
}

// ===========================================================================
// S3–S8: One-sided transport kernels
// ===========================================================================

// ---------------------------------------------------------------------------
// S11: WaitSignalS + FlushS (standalone)
// Each rank signals all inter peers, waits for signals from all inter peers.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// S11: WaitSignal + Flush (standalone)
// Reset signal, signal all inter peers, wait for signals, then flush.
// ---------------------------------------------------------------------------

__global__ void
kernelNetWaitSignalFlushS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                          uint64_t *results, unsigned skew) {
  int myRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraBase = myRank - intraRank;


  const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
  if (!net) {
    return;
  }


  int nInterRanks = nRanks - intraSize;
  int tid = FLAGCX_THREAD_IDX_X;
  int nthreads = FLAGCX_BLOCK_DIM_X;

  const int sig = legacySignalId(FlagcxTestWaitFlush, FLAGCX_BLOCK_IDX_X,
                                 FLAGCX_GRID_DIM_X);
  flagcxTestSignalDelay(myRank, FLAGCX_BLOCK_IDX_X, skew);
  if (FLAGCX_THREAD_IDX_X == 0) {
    unsigned observed = 0;
    for (int b = 0; b < FLAGCX_GRID_DIM_X; ++b)
      if (b != FLAGCX_BLOCK_IDX_X)
        observed +=
            atomicAdd(
                (unsigned int *)(results + b * kFlagcxTestWaitResultWords + 2),
                0u) != 0;
    results[FLAGCX_BLOCK_IDX_X * kFlagcxTestWaitResultWords + 3] = observed;
  }
  if (FLAGCX_THREAD_IDX_X == 0)
    flagcxDevNetResetSignal(net, sig);
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
  if (FLAGCX_THREAD_IDX_X == 0)
    results[FLAGCX_BLOCK_IDX_X * kFlagcxTestWaitResultWords] =
        flagcxDevNetReadSignalS(net, sig, kCompletionBits,
                                flagcxDeviceMemoryOrderAcquire);

  // World barrier sync (aligned with K11:1412)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderAcqRel,
                          flagcxDevNetFenceLevel::Relaxed);

  // Signal all inter peers (aligned with K11:1417-1420)
  for (int peer = tid; peer < nRanks; peer += nthreads) {
    if (peer < intraBase || peer >= intraBase + intraSize) {
      flagcxDevNetSignalSigIncS(net, devCommPtr, FLAGCX_TEAM_WORLD, peer,
                                FLAGCX_COOP_THREAD, (flagcxDevSignal_t)sig);
    }
  }


  // Wait for signals from all inter peers (aligned with K11:1423-1424)
  if (nInterRanks > 0) {
    flagcxDevNetWaitSignalS(net, FLAGCX_COOP_BLOCK, (flagcxDevSignal_t)sig,
                            (uint64_t)nInterRanks, kCompletionBits,
                            flagcxDeviceMemoryOrderAcquire);
  }

  if (FLAGCX_THREAD_IDX_X == 0) {
    results[FLAGCX_BLOCK_IDX_X * kFlagcxTestWaitResultWords + 1] =
        flagcxDevNetReadSignalS(net, sig, kCompletionBits,
                                flagcxDeviceMemoryOrderAcquire);
  }
  // Flush (aligned with K11:1427)
  flagcxDevNetFlushS(net, FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderRelaxed);


  // Final world barrier (aligned with K11:1429)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderAcqRel,
                          flagcxDevNetFenceLevel::Relaxed);
  if (FLAGCX_THREAD_IDX_X == 0)
    atomicAdd((unsigned int *)(results +
                               FLAGCX_BLOCK_IDX_X * kFlagcxTestWaitResultWords +
                               2),
              1u);
}

void launchKernelNetWaitSignalFlushS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, flagcxStream_t stream,
    uint64_t *results, unsigned skew) {
  kernelNetWaitSignalFlushS<<<FLAGCX_DEVICE_CTA_COUNT, 128, 0, stream->base>>>(
      devCommPtr, results, skew);
}

// ---------------------------------------------------------------------------
// WaitCounterS (COMMENTED — standalone SignalCtrIncS is not supported
// by the GIN protocol. Counter wait is tested in S5 via PutS_RSigInc_LCtrInc.)
// ---------------------------------------------------------------------------

// __global__ void kernelNetWaitCounterS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr) {
//   if (FLAGCX_THREAD_IDX_X == 0 && FLAGCX_BLOCK_IDX_X == 0) {
//     int myRank = flagcxDevCommGetRank(devCommPtr);
//     int nRanks = flagcxDevCommGetSize(devCommPtr);
//     int next = (myRank + 1) % nRanks;
//
//     const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
//     if (!net) return;
//
//     uint64_t c0 = flagcxDevNetReadCounterS(net, (flagcxDevCounter_t)0, kCompletionBits,
//                                            flagcxDeviceMemoryOrderRelaxed);
//
//     flagcxDevNetWaitCounterS(net, FLAGCX_COOP_BLOCK, (flagcxDevCounter_t)0,
//                              c0 + 1, kCompletionBits, flagcxDeviceMemoryOrderAcquire);
//   }
// }
//
// void launchKernelNetWaitCounterS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
//                                  flagcxStream_t stream) {
//   kernelNetWaitCounterS<<<1, 32, 0, stream->base>>>(devCommPtr);
// }

// ---------------------------------------------------------------------------
// S10: Shadow (MeetShadowS — commented in test driver)
// increaseSignalShadow + signalSigInc to inter peers + waitSignalMeetShadow
// ---------------------------------------------------------------------------

__global__ void kernelNetWaitSignalMeetShadowS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr) {
  int myRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraBase = myRank - intraRank;

  const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
  if (!net) return;

  int nInterPeers = nRanks - intraSize;

  // Reset signal slot 2 and increase shadow
  if (FLAGCX_THREAD_IDX_X == 0) {
    flagcxDevNetResetSignal(net, (flagcxDevSignal_t)2);
    flagcxDevNetIncreaseSignalShadow(net, (flagcxDevSignal_t)2,
                                     (uint64_t)nInterPeers);
  }

  // First world barrier: ensure all ranks have reset + increased shadow
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, 0, false,
                          flagcxDeviceMemoryOrderAcqRel,
                          flagcxDevNetFenceLevel::Relaxed);

  // Second world barrier: ensure all ranks are ready before signaling
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, 1, false,
                          flagcxDeviceMemoryOrderAcqRel,
                          flagcxDevNetFenceLevel::Relaxed);

  // Single-thread: signal all inter peers, then wait
  if (FLAGCX_THREAD_IDX_X == 0) {
    for (int peer = 0; peer < nRanks; peer++) {
      if (peer >= intraBase && peer < intraBase + intraSize) continue;
      flagcxDevNetSignalSigIncS(net, devCommPtr, FLAGCX_TEAM_WORLD, peer,
                                FLAGCX_COOP_THREAD, (flagcxDevSignal_t)2);
    }

    // Wait until signal meets shadow
    flagcxDevNetWaitSignalMeetShadowS(net, FLAGCX_COOP_THREAD,
                                      (flagcxDevSignal_t)2, kCompletionBits,
                                      flagcxDeviceMemoryOrderAcquire);
  }
}

void launchKernelNetWaitSignalMeetShadowS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                          flagcxStream_t stream) {
  kernelNetWaitSignalMeetShadowS<<<1, 32, 0, stream->base>>>(devCommPtr);
}

// ---------------------------------------------------------------------------
// S12: Inter-Barrier Test
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// S12: Inter Barrier (stress test)
// Tests inter-node barrier synchronization with multiple iterations.
// ---------------------------------------------------------------------------

__global__ void kernelInterBarrierStress(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                         int *devResults, int nIters) {
  int myRank = flagcxDevCommGetRank(devCommPtr);


  const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
  if (!net) {
    if (FLAGCX_THREAD_IDX_X == 0 && FLAGCX_BLOCK_IDX_X == 0) {
      devResults[0] = -1; // no net context
    }
    return;
  }


  // Inter barrier loop (aligned with K12:1461-1463)
  for (int i = 0; i < nIters; i++) {
    flagcxInterBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X,
                            flagcxDeviceMemoryOrderAcqRel,
                            flagcxDevNetFenceLevel::Relaxed);
  }

  if (FLAGCX_THREAD_IDX_X == 0 && FLAGCX_BLOCK_IDX_X == 0) {
    devResults[0] = 1; // success (aligned with K12:1466)
  }
}

void launchKernelInterBarrierS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResults,
                               int nIters, flagcxStream_t stream) {
  kernelInterBarrierStress<<<FLAGCX_DEVICE_CTA_COUNT, 128, 0, stream->base>>>(devCommPtr, devResults,
                                                         nIters);
}

// ---------------------------------------------------------------------------
// S6: FlushDecouple — PutS(None,None) + FlushS + SignalSigIncS + WaitSignalS + FlushS
// AlltoAll: put with no signal, flush, then signal separately, wait, flush.
// ---------------------------------------------------------------------------

__global__ void
kernelNetFlushDecoupleS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                        const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                        const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                        size_t countPerPeer, unsigned skew) {
  const int sig =
      legacySignalId(FlagcxTestFlush, FLAGCX_BLOCK_IDX_X, FLAGCX_GRID_DIM_X);
  int myRank = flagcxDevCommGetRank(devCommPtr);
  const bool receives =
      FLAGCX_BLOCK_IDX_X ==
      signalOwnerCta(myRank, FLAGCX_GRID_DIM_X, FLAGCX_BLOCK_DIM_X);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraBase = myRank - intraRank;


  const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
  if (!net) {
    return;
  }


  size_t chunkBytes = countPerPeer * sizeof(float);
  int nInterRanks = nRanks - intraSize;

  // Read baseline signal (aligned with K6:692)
  flagcxTestSignalDelay(myRank, FLAGCX_BLOCK_IDX_X, skew);
  uint64_t s0 =
      flagcxDevNetReadSignalS(net, (flagcxDevSignal_t)sig, kCompletionBits,
                              flagcxDeviceMemoryOrderRelaxed);

  // Pre-barrier (aligned with K6:693)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);


  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;

  // Thread-parallelized put with None+None (aligned with K6:701-708)
  for (int peer = tid; peer < nRanks; peer += nthreads) {
    if (peer >= intraBase && peer < intraBase + intraSize) continue;
    flagcxDevNetPutS(net, devCommPtr, FLAGCX_TEAM_WORLD, peer,
                     recvMemPtr, (size_t)myRank * chunkBytes,
                     sendMemPtr, (size_t)peer * chunkBytes,
                     chunkBytes, FLAGCX_COOP_THREAD);
  }


  // Flush BEFORE signaling (aligned with K6:709)
  flagcxDevNetFlushS(net, FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderRelaxed);


  // Thread-parallelized signal loop (aligned with K6:712-716)
  for (int peer = tid; peer < nRanks; peer += nthreads) {
    if (peer >= intraBase && peer < intraBase + intraSize) continue;
    flagcxDevNetSignalSigIncS(net, devCommPtr, FLAGCX_TEAM_WORLD, peer,
                              FLAGCX_COOP_THREAD, (flagcxDevSignal_t)sig);
  }


  // WaitSignal (aligned with K6:717)
  if (receives)
    flagcxDevNetWaitSignalS(net, FLAGCX_COOP_BLOCK, (flagcxDevSignal_t)sig,
                            s0 + (uint64_t)nInterRanks, kCompletionBits,
                            flagcxDeviceMemoryOrderAcquire);

  // Flush after wait (aligned with K6:718)
  flagcxDevNetFlushS(net, FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderRelaxed);


  // Final barrier (aligned with K6:719)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed, flagcxDevNetFenceLevel::Relaxed);
}

void launchKernelNetFlushDecoupleS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr, size_t countPerPeer,
                                   flagcxStream_t stream) {
  kernelNetFlushDecoupleS<<<FLAGCX_DEVICE_CTA_COUNT, 128, 0, stream->base>>>(
      devCommPtr, sendMemPtr, recvMemPtr, countPerPeer,
      flagcxTestHostSignalSkew());
}

// ---------------------------------------------------------------------------
// S3: PutS_RSigInc + WaitSignalS + FlushS
// AlltoAll with fused remote signal increment.
// ---------------------------------------------------------------------------

__global__ void
kernelNetPutSignalIncS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                       const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                       const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                       size_t countPerPeer, unsigned skew) {
  const int sig =
      legacySignalId(FlagcxTestPutInc, FLAGCX_BLOCK_IDX_X, FLAGCX_GRID_DIM_X);
  int myRank = flagcxDevCommGetRank(devCommPtr);
  const bool receives =
      FLAGCX_BLOCK_IDX_X ==
      signalOwnerCta(myRank, FLAGCX_GRID_DIM_X, FLAGCX_BLOCK_DIM_X);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraBase = myRank - intraRank;

  const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
  if (!net) {
    return;
  }

  size_t chunkBytes = countPerPeer * sizeof(float);

  // World barrier before reading baseline signal (aligned with K3:386-387)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);

  // Read baseline signal (aligned with K3:388)
  flagcxTestSignalDelay(myRank, FLAGCX_BLOCK_IDX_X, skew);
  uint64_t s0 =
      flagcxDevNetReadSignalS(net, (flagcxDevSignal_t)sig, kCompletionBits,
                              flagcxDeviceMemoryOrderRelaxed);

  // World barrier sync (aligned with K3:395)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);

  // Thread-parallelized put loop (aligned with K3:411-422)
  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;

  for (int peer = tid; peer < nRanks; peer += nthreads) {
    if (peer >= intraBase && peer < intraBase + intraSize) continue;
    flagcxDevNetPutS_RSigInc(net, devCommPtr, FLAGCX_TEAM_WORLD, peer,
                             recvMemPtr, (size_t)myRank * chunkBytes,
                             sendMemPtr, (size_t)peer * chunkBytes, chunkBytes,
                             FLAGCX_COOP_THREAD, (flagcxDevSignal_t)sig);
  }

  // WaitSignal + Flush (aligned with K3:429-430)
  int nInterRanks = nRanks - intraSize;
  if (receives)
    flagcxDevNetWaitSignalS(net, FLAGCX_COOP_BLOCK, (flagcxDevSignal_t)sig,
                            s0 + (uint64_t)nInterRanks, kCompletionBits,
                            flagcxDeviceMemoryOrderAcquire);

  flagcxDevNetFlushS(net, FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderRelaxed);

  // Final world barrier (aligned with K3:436)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed, flagcxDevNetFenceLevel::Relaxed);
}

void launchKernelNetPutSignalIncS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                                  size_t countPerPeer, flagcxStream_t stream) {
  kernelNetPutSignalIncS<<<FLAGCX_DEVICE_CTA_COUNT, 128, 0, stream->base>>>(
      devCommPtr, sendMemPtr, recvMemPtr, countPerPeer,
      flagcxTestHostSignalSkew());
}

// ---------------------------------------------------------------------------
// S3b: Multi-context PutS_RSigInc + WaitSignalS + FlushS
//
// One CTA owns each context. Every context sends one independent value to the
// same-intra-rank peer on the next node and receives one from the previous
// node. Data, release signal, wait, and flush stay in the same context.
// ---------------------------------------------------------------------------
__global__ void
kernelNetMultiContextPutSignalIncS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                                   size_t dataBase, int *results) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int contextId = FLAGCX_BLOCK_IDX_X;
  int contextCount = comm->getContextCount();
  if (contextId >= contextCount)
    return;

  if (contextId == 0 && FLAGCX_THREAD_IDX_X == 0)
    results[FLAGCX_DEVICE_CTA_COUNT] = contextCount;

  const void FLAGCX_IR_GLOBAL_PTR *net =
      flagcxDevNetGetFromCommS(devCommPtr, contextId);
  if (!net) {
    if (FLAGCX_THREAD_IDX_X == 0)
      results[contextId] = -1;
    return;
  }

  int myRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int nNodes = intraSize > 0 ? nRanks / intraSize : 0;
  if (nNodes <= 1) {
    if (FLAGCX_THREAD_IDX_X == 0)
      results[contextId] = 0;
    return;
  }

  if (FLAGCX_THREAD_IDX_X == 0)
    flagcxDevNetResetSignal(
        net, (flagcxDevSignal_t)dedicatedSignalId(FLAGCX_GRID_DIM_X));
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
  uint64_t baseline = flagcxDevNetReadSignalS(
      net, (flagcxDevSignal_t)dedicatedSignalId(FLAGCX_GRID_DIM_X),
      kCompletionBits, flagcxDeviceMemoryOrderRelaxed);

  // All ranks reset this context's signal before any rank sends on it.
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, (uint32_t)contextId, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);

  if (FLAGCX_THREAD_IDX_X == 0) {
    int nodeIdx = myRank / intraSize;
    int peerNode = (nodeIdx + 1) % nNodes;
    int peer = peerNode * intraSize + intraRank;
    size_t srcOffset = dataBase + (size_t)contextId * sizeof(float);
    size_t dstOffset = dataBase + ((size_t)myRank * FLAGCX_DEVICE_CTA_COUNT +
                                   (size_t)contextId) *
                                      sizeof(float);
    flagcxDevNetPutS_RSigInc(
        net, devCommPtr, FLAGCX_TEAM_WORLD, peer, recvMemPtr, dstOffset,
        sendMemPtr, srcOffset, sizeof(float), FLAGCX_COOP_THREAD,
        (flagcxDevSignal_t)dedicatedSignalId(FLAGCX_GRID_DIM_X));
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  flagcxDevNetWaitSignalS(
      net, FLAGCX_COOP_BLOCK,
      (flagcxDevSignal_t)dedicatedSignalId(FLAGCX_GRID_DIM_X), baseline + 1,
      kCompletionBits, flagcxDeviceMemoryOrderAcquire);
  flagcxDevNetFlushS(net, FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcquire);

  // Keep the context alive until every rank has observed its release.
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, (uint32_t)contextId, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);
  if (FLAGCX_THREAD_IDX_X == 0)
    results[contextId] = 1;
}

void launchKernelNetMultiContextPutSignalIncS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr, size_t dataBase,
    int *devResults, flagcxStream_t stream) {
  kernelNetMultiContextPutSignalIncS<<<FLAGCX_DEVICE_CTA_COUNT, 128, 0,
                                       stream->base>>>(
      devCommPtr, sendMemPtr, recvMemPtr, dataBase, devResults);
}

// ---------------------------------------------------------------------------
// S4: PutS_RSigAdd + WaitSignalS + FlushS
// AlltoAll with remote signal add (value = 1 per peer).
// ---------------------------------------------------------------------------

__global__ void
kernelNetPutSignalAddS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                       const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                       const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                       size_t countPerPeer, unsigned skew) {
  const int sig =
      legacySignalId(FlagcxTestPutAdd, FLAGCX_BLOCK_IDX_X, FLAGCX_GRID_DIM_X);
  int myRank = flagcxDevCommGetRank(devCommPtr);
  const bool receives =
      FLAGCX_BLOCK_IDX_X ==
      signalOwnerCta(myRank, FLAGCX_GRID_DIM_X, FLAGCX_BLOCK_DIM_X);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraBase = myRank - intraRank;


  const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
  if (!net) {
    return;
  }


  size_t chunkBytes = countPerPeer * sizeof(float);

  // World barrier before reading baseline signal (aligned with K4:470-471)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);


  // Read baseline signal (aligned with K4:472)
  flagcxTestSignalDelay(myRank, FLAGCX_BLOCK_IDX_X, skew);
  uint64_t s0 =
      flagcxDevNetReadSignalS(net, (flagcxDevSignal_t)sig, kCompletionBits,
                              flagcxDeviceMemoryOrderRelaxed);

  // World barrier sync (aligned with K4:473)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);


  int nInterRanks = nRanks - intraSize;
  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;

  // Thread-parallelized put + separate signal loop (aligned with K4:477-486)
  for (int peer = tid; peer < nRanks; peer += nthreads) {
    if (peer >= intraBase && peer < intraBase + intraSize) continue;
    // Put with None+None (aligned with K4:479-483)
    flagcxDevNetPutS(net, devCommPtr, FLAGCX_TEAM_WORLD, peer,
                     recvMemPtr, (size_t)myRank * chunkBytes,
                     sendMemPtr, (size_t)peer * chunkBytes,
                     chunkBytes, FLAGCX_COOP_THREAD);
    // Separate SignalAdd with value=2 (aligned with K4:484-485)
    flagcxDevNetSignalSigAddS(net, devCommPtr, FLAGCX_TEAM_WORLD, peer,
                              FLAGCX_COOP_THREAD, (flagcxDevSignal_t)sig, 2);
  }


  // WaitSignal for s0 + nInterRanks * 2 (aligned with K4:487)
  if (receives)
    flagcxDevNetWaitSignalS(net, FLAGCX_COOP_BLOCK, (flagcxDevSignal_t)sig,
                            s0 + (uint64_t)nInterRanks * 2, kCompletionBits,
                            flagcxDeviceMemoryOrderAcquire);

  // Flush (aligned with K4:488)
  flagcxDevNetFlushS(net, FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderRelaxed);


  // Final world barrier (aligned with K4:489)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed, flagcxDevNetFenceLevel::Relaxed);
}

void launchKernelNetPutSignalAddS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr, size_t countPerPeer,
                                  flagcxStream_t stream) {
  kernelNetPutSignalAddS<<<FLAGCX_DEVICE_CTA_COUNT, 128, 0, stream->base>>>(
      devCommPtr, sendMemPtr, recvMemPtr, countPerPeer,
      flagcxTestHostSignalSkew());
}

// ---------------------------------------------------------------------------
// S5: PutS_RSigInc_LCtrInc + WaitSignalS + WaitCounterS + FlushS
// AlltoAll with both remote signal inc and local counter inc.
// ---------------------------------------------------------------------------

__global__ void
kernelNetCounterPipelineS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                          const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                          const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                          size_t countPerPeer, uint64_t *results,
                          unsigned skew) {
  const int sig =
      legacySignalId(FlagcxTestPipeline, FLAGCX_BLOCK_IDX_X, FLAGCX_GRID_DIM_X);
  int myRank = flagcxDevCommGetRank(devCommPtr);
  const bool receives =
      FLAGCX_BLOCK_IDX_X ==
      signalOwnerCta(myRank, FLAGCX_GRID_DIM_X, FLAGCX_BLOCK_DIM_X);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraBase = myRank - intraRank;


  const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
  if (!net) {
    return;
  }


  size_t chunkBytes = countPerPeer * sizeof(float);
  int nInterRanks = nRanks - intraSize;
  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;

  const uint64_t sent = countInterPeersAssignedTo(
      FLAGCX_BLOCK_IDX_X, FLAGCX_GRID_DIM_X, FLAGCX_BLOCK_DIM_X, nRanks,
      intraBase, intraSize);
  // World barrier before reading baselines (aligned with K5:521-522)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);


  // Read baseline signal and counter (aligned with K5:523-524)
  flagcxTestSignalDelay(myRank, FLAGCX_BLOCK_IDX_X, skew);
  uint64_t s0 =
      flagcxDevNetReadSignalS(net, (flagcxDevSignal_t)sig, kCompletionBits,
                              flagcxDeviceMemoryOrderRelaxed);
  uint64_t c0 =
      flagcxDevNetReadCounterS(net, (flagcxDevCounter_t)FLAGCX_BLOCK_IDX_X,
                               kCompletionBits, flagcxDeviceMemoryOrderRelaxed);

  // World barrier sync (aligned with K5:525)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);


  // Round 1: Put with SignalInc + CounterInc (aligned with K5:529-536)
  for (int peer = tid; peer < nRanks; peer += nthreads) {
    if (peer >= intraBase && peer < intraBase + intraSize) continue;
    flagcxDevNetPutS_RSigInc_LCtrInc(
        net, devCommPtr, FLAGCX_TEAM_WORLD, peer, recvMemPtr,
        (size_t)myRank * chunkBytes, sendMemPtr, (size_t)peer * chunkBytes,
        chunkBytes, FLAGCX_COOP_THREAD, (flagcxDevSignal_t)sig,
        (flagcxDevCounter_t)FLAGCX_BLOCK_IDX_X);
  }


  // WaitCounter (aligned with K5:537)
  flagcxDevNetWaitCounterS(net, FLAGCX_COOP_BLOCK,
                           (flagcxDevCounter_t)FLAGCX_BLOCK_IDX_X, c0 + sent,
                           kCompletionBits, flagcxDeviceMemoryOrderAcquire);

  if (receives)
    flagcxDevNetWaitSignalS(net, FLAGCX_COOP_BLOCK, (flagcxDevSignal_t)sig,
                            s0 + (uint64_t)nInterRanks, kCompletionBits,
                            flagcxDeviceMemoryOrderAcquire);
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
  // Stamp sentinel (aligned with K5:540-541)
  for (int peer = tid; peer < nRanks; peer += nthreads) {
    float *slot = (float *)flagcxGetLocalPointerS(sendMemPtr, (size_t)peer * chunkBytes);
    *slot = 999.0f;
  }

  // Barrier between rounds (aligned with K5:542)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);


  // Round 2: Put with SignalInc + CounterInc again (aligned with K5:546-553)
  for (int peer = tid; peer < nRanks; peer += nthreads) {
    if (peer >= intraBase && peer < intraBase + intraSize) continue;
    flagcxDevNetPutS_RSigInc_LCtrInc(
        net, devCommPtr, FLAGCX_TEAM_WORLD, peer, recvMemPtr,
        (size_t)myRank * chunkBytes, sendMemPtr, (size_t)peer * chunkBytes,
        chunkBytes, FLAGCX_COOP_THREAD, (flagcxDevSignal_t)sig,
        (flagcxDevCounter_t)FLAGCX_BLOCK_IDX_X);
  }


  // WaitCounter for c0 + 2*nInterRanks (aligned with K5:554)
  flagcxDevNetWaitCounterS(
      net, FLAGCX_COOP_BLOCK, (flagcxDevCounter_t)FLAGCX_BLOCK_IDX_X,
      c0 + 2 * sent, kCompletionBits, flagcxDeviceMemoryOrderAcquire);

  // WaitSignal for s0 + 2*nInterRanks (aligned with K5:555)
  if (receives)
    flagcxDevNetWaitSignalS(net, FLAGCX_COOP_BLOCK, (flagcxDevSignal_t)sig,
                            s0 + 2 * (uint64_t)nInterRanks, kCompletionBits,
                            flagcxDeviceMemoryOrderAcquire);

  // Flush (aligned with K5:556)
  flagcxDevNetFlushS(net, FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderRelaxed);

  if (FLAGCX_THREAD_IDX_X == 0) {
    uint64_t *r = results + FLAGCX_BLOCK_IDX_X * kFlagcxTestPipelineResultWords;
    r[0] = flagcxDevNetReadCounterS(net, FLAGCX_BLOCK_IDX_X, kCompletionBits,
                                    flagcxDeviceMemoryOrderAcquire) -
           c0;
    r[1] = sent + 1; // Nonzero also proves an idle CTA executed.
    r[2] = flagcxDevNetReadSignalS(net, sig, kCompletionBits,
                                   flagcxDeviceMemoryOrderAcquire) -
           s0;
    r[3] = receives ? 2 * (uint64_t)nInterRanks : 0;
  }
  // Final world barrier (aligned with K5:562)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed, flagcxDevNetFenceLevel::Relaxed);
}

void launchKernelNetCounterPipelineS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr, size_t countPerPeer,
    flagcxStream_t stream, uint64_t *results) {
  kernelNetCounterPipelineS<<<FLAGCX_DEVICE_CTA_COUNT, 128, 0, stream->base>>>(
      devCommPtr, sendMemPtr, recvMemPtr, countPerPeer, results,
      flagcxTestHostSignalSkew());
}

// ---------------------------------------------------------------------------
// S9: Signal (SigInc + SigAdd) — merged into single kernel
// Tests both SignalSigIncS and SignalSigAddS + WaitSignalS in sequence.
// ---------------------------------------------------------------------------

__global__ void kernelNetSignalS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                 unsigned skew) {
  const int sig =
      legacySignalId(FlagcxTestSignal, FLAGCX_BLOCK_IDX_X, FLAGCX_GRID_DIM_X);
  int myRank = flagcxDevCommGetRank(devCommPtr);
  const bool receives =
      FLAGCX_BLOCK_IDX_X ==
      signalOwnerCta(myRank, FLAGCX_GRID_DIM_X, FLAGCX_BLOCK_DIM_X);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraBase = myRank - intraRank;


  const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
  if (!net) {
    return;
  }


  int nInterRanks = nRanks - intraSize;
  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;

  // World barrier before reading baseline (aligned with K9:653-654)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);


  // Read baseline signal on slot 1 (aligned with K9:655)
  flagcxTestSignalDelay(myRank, FLAGCX_BLOCK_IDX_X, skew);
  uint64_t s1 =
      flagcxDevNetReadSignalS(net, (flagcxDevSignal_t)sig, kCompletionBits,
                              flagcxDeviceMemoryOrderRelaxed);

  // World barrier sync (aligned with K9:656)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);


  // Signal loop (aligned with K9:659-662)
  for (int peer = tid; peer < nRanks; peer += nthreads) {
    if (peer != myRank && (peer < intraBase || peer >= intraBase + intraSize)) {
      flagcxDevNetSignalSigIncS(net, devCommPtr, FLAGCX_TEAM_WORLD, peer,
                                FLAGCX_COOP_THREAD, (flagcxDevSignal_t)sig);
    }
  }


  // WaitSignal (aligned with K9:663-664)
  if (nInterRanks > 0) {
    if (receives)
      flagcxDevNetWaitSignalS(net, FLAGCX_COOP_BLOCK, (flagcxDevSignal_t)sig,
                              s1 + (uint64_t)nInterRanks, kCompletionBits,
                              flagcxDeviceMemoryOrderAcquire);
  }


  // Final world barrier (aligned with K9:665)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed, flagcxDevNetFenceLevel::Relaxed);
}

void launchKernelNetSignalS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, flagcxStream_t stream) {
  kernelNetSignalS<<<FLAGCX_DEVICE_CTA_COUNT, 128, 0, stream->base>>>(
      devCommPtr, flagcxTestHostSignalSkew());
}

// ---------------------------------------------------------------------------
// S7: PutValue — tests both PutValueS(None)+Signal and PutValueS_RSigInc
// Each rank writes uint64_t value = myRank*1000 + peer to peer's recv area.
// Phase 1: PutValueS(None) + SignalSigIncS + WaitSignalS
// Phase 2: PutValueS_RSigInc + WaitSignalS (fused putValue + signal)
// ---------------------------------------------------------------------------

__global__ void kernelNetPutValueS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                                   size_t putValBase, unsigned skew) {
  const int sig =
      legacySignalId(FlagcxTestPutValue, FLAGCX_BLOCK_IDX_X, FLAGCX_GRID_DIM_X);
  int myRank = flagcxDevCommGetRank(devCommPtr);
  const bool receives =
      FLAGCX_BLOCK_IDX_X ==
      signalOwnerCta(myRank, FLAGCX_GRID_DIM_X, FLAGCX_BLOCK_DIM_X);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraBase = myRank - intraRank;


  const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
  if (!net) {
    return;
  }


  int nInterRanks = nRanks - intraSize;
  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;

  // World barrier before reading baseline (aligned with K7:604-605)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);


  // Read baseline signal on slot 1 (aligned with K7:606)
  flagcxTestSignalDelay(myRank, FLAGCX_BLOCK_IDX_X, skew);
  uint64_t s1 =
      flagcxDevNetReadSignalS(net, (flagcxDevSignal_t)sig, kCompletionBits,
                              flagcxDeviceMemoryOrderRelaxed);

  // World barrier sync (aligned with K7:607)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);


  // PutValue loop (aligned with K7:608-620)
  for (int peer = tid; peer < nRanks; peer += nthreads) {
    if (peer >= intraBase && peer < intraBase + intraSize) continue;
    uint64_t val = (uint64_t)myRank * 1000u + (uint64_t)peer;
    flagcxDevNetPutValueS_RSigInc(
        net, devCommPtr, FLAGCX_TEAM_WORLD, peer, recvMemPtr,
        putValBase + (size_t)myRank * sizeof(uint64_t), val, FLAGCX_COOP_THREAD,
        (flagcxDevSignal_t)sig);
  }


  // WaitSignal (aligned with K7:622-623)
  if (nInterRanks > 0) {
    if (receives)
      flagcxDevNetWaitSignalS(net, FLAGCX_COOP_BLOCK, (flagcxDevSignal_t)sig,
                              s1 + (uint64_t)nInterRanks, kCompletionBits,
                              flagcxDeviceMemoryOrderAcquire);
  }


  // Final world barrier (aligned with K7:624)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed, flagcxDevNetFenceLevel::Relaxed);
}

void launchKernelNetPutValueS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                              size_t putValBase, flagcxStream_t stream) {
  kernelNetPutValueS<<<FLAGCX_DEVICE_CTA_COUNT, 128, 0, stream->base>>>(
      devCommPtr, recvMemPtr, putValBase, flagcxTestHostSignalSkew());
}

// ---------------------------------------------------------------------------
// S8: GetS + FlushS
// AlltoAll via one-sided get: each rank pulls from every inter peer.
// ---------------------------------------------------------------------------

__global__ void kernelNetGetS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                              const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr, size_t countPerPeer) {
  int myRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraBase = myRank - intraRank;


  const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
  if (!net) {
    return;
  }


  size_t chunkBytes = countPerPeer * sizeof(float);
  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;

  // World barrier (aligned with K8:975)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);


  // Get loop (aligned with K8:981-989)
  for (int peer = tid; peer < nRanks; peer += nthreads) {
    if (peer >= intraBase && peer < intraBase + intraSize) continue;
    flagcxDevNetGetS(net, devCommPtr, FLAGCX_TEAM_WORLD, peer,
                     sendMemPtr, (size_t)myRank * chunkBytes,
                     recvMemPtr, (size_t)peer * chunkBytes,
                     chunkBytes, FLAGCX_COOP_THREAD);
  }


  // Flush (aligned with K8:990)
  flagcxDevNetFlushS(net, FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderRelaxed);


  // Final world barrier (aligned with K8:991)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed, flagcxDevNetFenceLevel::Relaxed);

}

void launchKernelNetGetS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                         const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr, size_t countPerPeer,
                         flagcxStream_t stream) {
  kernelNetGetS<<<FLAGCX_DEVICE_CTA_COUNT, 128, 0, stream->base>>>(devCommPtr, sendMemPtr,
                                              recvMemPtr, countPerPeer);
}

// ---------------------------------------------------------------------------
// S15: Two-sided (COMMENTED)
// ---------------------------------------------------------------------------
// __global__ void kernelNetTwoSidedS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
//                                    const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
//                                    const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
//                                    size_t countPerPeer) {
//   int myRank = flagcxDevCommGetRank(devCommPtr);
//   int nRanks = flagcxDevCommGetSize(devCommPtr);
//   const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
//   if (!net) return;
//   size_t chunkBytes = countPerPeer * sizeof(float);
//   // Post receives from all peers
//   for (int peer = 0; peer < nRanks; peer++) {
//     if (peer == myRank) continue;
//     flagcxDevNetRecvS(net, FLAGCX_COOP_BLOCK, recvMemPtr,
//                       (size_t)peer * chunkBytes, countPerPeer,
//                       flagcxFloat, peer);
//   }
//   // Send to all peers
//   for (int peer = 0; peer < nRanks; peer++) {
//     if (peer == myRank) continue;
//     flagcxDevNetSendS(net, FLAGCX_COOP_BLOCK, sendMemPtr,
//                       (size_t)peer * chunkBytes, countPerPeer,
//                       flagcxFloat, peer);
//   }
//   flagcxDevNetTermS(net, FLAGCX_COOP_BLOCK);
//   flagcxDevNetWaitS(net, FLAGCX_COOP_BLOCK);
// }
//
// void launchKernelNetTwoSidedS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
//                               const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr, size_t countPerPeer,
//                               flagcxStream_t stream) {
//   kernelNetTwoSidedS<<<1, 128, 0, stream->base>>>(devCommPtr, sendMemPtr,
//                                                    recvMemPtr, countPerPeer);
// }

// ---------------------------------------------------------------------------
// S13: WorldBarrierS — sync + arrive/wait split in one kernel
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// S13: WorldBarrierS — sync + arrive/wait split in one kernel
// Tests world barrier synchronization in both sync and split (arrive/wait) modes.
// ---------------------------------------------------------------------------

__global__ void kernelWorldBarrierS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr) {
  int myRank = flagcxDevCommGetRank(devCommPtr);


  const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
  if (!net) {
    return;
  }


  // Test sync (aligned with K13:1496)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderAcqRel,
                          flagcxDevNetFenceLevel::Relaxed);


  // Test arrive + wait (split) (aligned with K13:1499-1500)
  flagcxWorldBarrierArriveS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                            flagcxDeviceMemoryOrderRelease,
                            flagcxDevNetFenceLevel::Relaxed);


  flagcxWorldBarrierWaitS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderAcquire,
                          flagcxDevNetFenceLevel::Relaxed);

}

void launchKernelWorldBarrierS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, flagcxStream_t stream) {
  kernelWorldBarrierS<<<FLAGCX_DEVICE_CTA_COUNT, 128, 0, stream->base>>>(devCommPtr);
}

// ---------------------------------------------------------------------------
// S14: OneSidedAlltoAll (composite) — put + signal + wait + flush + world barrier
// Each rank puts its chunk to every inter peer using PutS_RSigInc,
// waits for signals, flushes, then world barrier for completion.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// S14: OneSidedAlltoAll — composite put + signal + wait + flush + world barrier
// One-sided alltoall pattern using put with signal increment.
// ---------------------------------------------------------------------------

__global__ void
kernelNetOneSidedAlltoAllS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                           const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                           const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                           size_t countPerPeer, unsigned skew) {
  const int sig =
      legacySignalId(FlagcxTestAlltoAll, FLAGCX_BLOCK_IDX_X, FLAGCX_GRID_DIM_X);
  int myRank = flagcxDevCommGetRank(devCommPtr);
  const bool receives =
      FLAGCX_BLOCK_IDX_X ==
      signalOwnerCta(myRank, FLAGCX_GRID_DIM_X, FLAGCX_BLOCK_DIM_X);
  int nRanks = flagcxDevCommGetSize(devCommPtr);


  const void FLAGCX_IR_GLOBAL_PTR *net = flagcxDevNetGetFromCommS(devCommPtr, 0);
  if (!net) {
    return;
  }


  size_t chunkBytes = countPerPeer * sizeof(float);

  // Read signal baseline (aligned with K14:210)
  flagcxTestSignalDelay(myRank, FLAGCX_BLOCK_IDX_X, skew);
  uint64_t s0 =
      flagcxDevNetReadSignalS(net, (flagcxDevSignal_t)sig, kCompletionBits,
                              flagcxDeviceMemoryOrderRelaxed);

  // Pre-communication barrier (aligned with K14:213)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);


  // Thread-parallelized put loop (aligned with K14:217-221)
  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;

  for (int peer = tid; peer < nRanks; peer += nthreads) {
    flagcxDevNetPutS_RSigInc(net, devCommPtr, FLAGCX_TEAM_WORLD, peer,
                             recvMemPtr, (size_t)myRank * chunkBytes,
                             sendMemPtr, (size_t)peer * chunkBytes, chunkBytes,
                             FLAGCX_COOP_THREAD, (flagcxDevSignal_t)sig);
  }


  // Wait for all incoming signals (aligned with K14:223)
  if (receives)
    flagcxDevNetWaitSignalS(net, FLAGCX_COOP_BLOCK, (flagcxDevSignal_t)sig,
                            s0 + (uint64_t)nRanks, kCompletionBits,
                            flagcxDeviceMemoryOrderAcquire);

  // Flush to ensure data visibility (aligned with K14:224)
  flagcxDevNetFlushS(net, FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderRelaxed);


  // Post-communication barrier (aligned with K14:227)
  flagcxWorldBarrierSyncS(net, FLAGCX_COOP_BLOCK, FLAGCX_BLOCK_IDX_X, false,
                          flagcxDeviceMemoryOrderRelaxed,
                          flagcxDevNetFenceLevel::Relaxed);
}

void launchKernelNetOneSidedAlltoAllS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                      const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                                      const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                                      size_t countPerPeer,
                                      flagcxStream_t stream) {
  kernelNetOneSidedAlltoAllS<<<FLAGCX_DEVICE_CTA_COUNT, 128, 0, stream->base>>>(
      devCommPtr, sendMemPtr, recvMemPtr, countPerPeer,
      flagcxTestHostSignalSkew());
}

FLAGCX_DEVICE_INLINE_DECORATOR bool
flagcxUnifiedIrTestCoopActive(flagcxDevCoopKind_t coopKind) {
  if (coopKind == FLAGCX_COOP_THREAD)
    return FLAGCX_THREAD_IDX_X == 0;
  if (coopKind == FLAGCX_COOP_WARP)
    return FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH;
  return coopKind == FLAGCX_COOP_BLOCK;
}

enum {
  FLAGCX_UNIFIED_IR_SIGNAL_INC = 0,
  FLAGCX_UNIFIED_IR_SIGNAL_ADD = 1,
};

// ---------------------------------------------------------------------------
// S18: flagcxDevPut (includes DevPutValue) — INTRA + WORLD teams
// Tests 3 cooperation levels × 2 teams = 6 combinations
// Buffer layout (6× base size):
//   Combination index = coopLevel * 2 + teamIdx
//   [0, bytes):        THREAD + INTRA    (idx 0)
//   [bytes, 2*bytes):  THREAD + WORLD    (idx 1)
//   [2*bytes, 3*bytes): WARP + INTRA     (idx 2)
//   [3*bytes, 4*bytes): WARP + WORLD     (idx 3)
//   [4*bytes, 5*bytes): BLOCK + INTRA    (idx 4)
//   [5*bytes, 6*bytes): BLOCK + WORLD    (idx 5)
// ---------------------------------------------------------------------------
__global__ void kernelDevPutIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                         const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                         const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                                         int *result, size_t bytes) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);

  int nBlocks = FLAGCX_GRID_DIM_X;
  int myBlockIdx = FLAGCX_BLOCK_IDX_X;

  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  // === Combination 0: THREAD + INTRA ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (intraRank + 1) % intraSize;
    size_t off = 0 * bytes;
    flagcxDevPut(devCommPtr, dstMemPtr, off, srcMemPtr, off, bytes,
                 FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_THREAD,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 1: THREAD + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (worldRank + 1) % nRanks;
    size_t off = 1 * bytes;
    flagcxDevPut(devCommPtr, dstMemPtr, off, srcMemPtr, off, bytes,
                 FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_THREAD,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 2: WARP + INTRA ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (intraRank + 1) % intraSize;
    size_t off = 2 * bytes;
    flagcxDevPut(devCommPtr, dstMemPtr, off, srcMemPtr, off, bytes,
                 FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_WARP,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 3: WARP + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (worldRank + 1) % nRanks;
    size_t off = 3 * bytes;
    flagcxDevPut(devCommPtr, dstMemPtr, off, srcMemPtr, off, bytes,
                 FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_WARP,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 4: BLOCK + INTRA ===
  {
    int peer = (intraRank + 1) % intraSize;
    size_t blockBytes = (bytes + nBlocks - 1) / nBlocks;
    size_t myOffset = myBlockIdx * blockBytes;
    size_t baseOff = 4 * bytes;
    size_t copyBytes = (myOffset + blockBytes > bytes) ? (bytes - myOffset) : blockBytes;
    if (myOffset < bytes) {
      flagcxDevPut(devCommPtr, dstMemPtr, baseOff + myOffset,
                   srcMemPtr, baseOff + myOffset, copyBytes,
                   FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_BLOCK,
                   flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
    }
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 5: BLOCK + WORLD ===
  {
    int peer = (worldRank + 1) % nRanks;
    size_t blockBytes = (bytes + nBlocks - 1) / nBlocks;
    size_t myOffset = myBlockIdx * blockBytes;
    size_t baseOff = 5 * bytes;
    size_t copyBytes = (myOffset + blockBytes > bytes) ? (bytes - myOffset) : blockBytes;
    if (myOffset < bytes) {
      flagcxDevPut(devCommPtr, dstMemPtr, baseOff + myOffset,
                   srcMemPtr, baseOff + myOffset, copyBytes,
                   FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_BLOCK,
                   flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
    }
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // Flush to ensure all operations complete
  // Every producer flushes after its own submissions, even on a shared context.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                   flagcxDeviceMemoryOrderRelaxed);

  // Write result
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    result[0] = 1;
  }
}

void launchKernelDevPutIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult, size_t bytes,
                                    flagcxStream_t stream) {
  kernelDevPutIntraWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, dstMemPtr, srcMemPtr, devResult, bytes);
}

// ---------------------------------------------------------------------------
// S18: flagcxDevPutValue — INTRA + WORLD teams
// Writes a scalar value (uint64) to a remote peer's buffer.
// Uses 6 combinations: 3 coop kinds × 2 teams (INTRA, WORLD).
// Buffer layout: slot combo = coopIdx*2 + teamIdx, each holds 1 uint64_t.
// Expected value at slot combo = (uint64_t)(proc * 100 + combo).
// ---------------------------------------------------------------------------
__global__ void kernelDevPutValueIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                              const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                              int *result, size_t /*bytes*/) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  // === Combination 0: THREAD + INTRA ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (intraRank + 1) % intraSize;
    uint64_t val = (uint64_t)(worldRank * 100 + 0);
    flagcxDevPutValue(devCommPtr, dstMemPtr, (size_t)0 * sizeof(uint64_t), val,
                      FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_THREAD,
                      flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 1: THREAD + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (worldRank + 1) % nRanks;
    uint64_t val = (uint64_t)(worldRank * 100 + 1);
    flagcxDevPutValue(devCommPtr, dstMemPtr, (size_t)1 * sizeof(uint64_t), val,
                      FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_THREAD,
                      flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 2: WARP + INTRA ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (intraRank + 1) % intraSize;
    uint64_t val = (uint64_t)(worldRank * 100 + 2);
    flagcxDevPutValue(devCommPtr, dstMemPtr, (size_t)2 * sizeof(uint64_t), val,
                      FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_WARP,
                      flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 3: WARP + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (worldRank + 1) % nRanks;
    uint64_t val = (uint64_t)(worldRank * 100 + 3);
    flagcxDevPutValue(devCommPtr, dstMemPtr, (size_t)3 * sizeof(uint64_t), val,
                      FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_WARP,
                      flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 4: BLOCK + INTRA ===
  if (myBlockIdx == 0) {
    int peer = (intraRank + 1) % intraSize;
    uint64_t val = (uint64_t)(worldRank * 100 + 4);
    flagcxDevPutValue(devCommPtr, dstMemPtr, (size_t)4 * sizeof(uint64_t), val,
                      FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_BLOCK,
                      flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 5: BLOCK + WORLD ===
  if (myBlockIdx == 0) {
    int peer = (worldRank + 1) % nRanks;
    uint64_t val = (uint64_t)(worldRank * 100 + 5);
    flagcxDevPutValue(devCommPtr, dstMemPtr, (size_t)5 * sizeof(uint64_t), val,
                      FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_BLOCK,
                      flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // Every producer flushes after its own submissions, even on a shared context.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                   flagcxDeviceMemoryOrderRelaxed);

  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) result[0] = 1;
}

void launchKernelDevPutValueIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                        const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr, int *devResult,
                                        size_t bytes, flagcxStream_t stream) {
  kernelDevPutValueIntraWorldS<<<4, 128, 0,
                                 stream->base>>>(devCommPtr, dstMemPtr,
                                                 devResult, bytes);
}

// ---------------------------------------------------------------------------
// S19: flagcxDevGet — INTRA + WORLD teams
// Tests 3 cooperation levels × 2 teams = 6 combinations
// Buffer layout: 6× base size
// ---------------------------------------------------------------------------
__global__ void kernelDevGetIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                         const void FLAGCX_IR_GLOBAL_PTR *remoteMemPtr,
                                         const void FLAGCX_IR_GLOBAL_PTR *localMemPtr,
                                         int *result, size_t bytes) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);

  int nBlocks = FLAGCX_GRID_DIM_X;
  int myBlockIdx = FLAGCX_BLOCK_IDX_X;

  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  // === Combination 0: THREAD + INTRA ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (intraRank + 1) % intraSize;
    size_t off = 0 * bytes;
    flagcxDevGet(devCommPtr, remoteMemPtr, off, localMemPtr, off, bytes,
                 FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_THREAD,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderAcquire);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 1: THREAD + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (worldRank + 1) % nRanks;
    size_t off = 1 * bytes;
    flagcxDevGet(devCommPtr, remoteMemPtr, off, localMemPtr, off, bytes,
                 FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_THREAD,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderAcquire);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 2: WARP + INTRA ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (intraRank + 1) % intraSize;
    size_t off = 2 * bytes;
    flagcxDevGet(devCommPtr, remoteMemPtr, off, localMemPtr, off, bytes,
                 FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_WARP,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderAcquire);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 3: WARP + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (worldRank + 1) % nRanks;
    size_t off = 3 * bytes;
    flagcxDevGet(devCommPtr, remoteMemPtr, off, localMemPtr, off, bytes,
                 FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_WARP,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderAcquire);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 4: BLOCK + INTRA ===
  {
    int peer = (intraRank + 1) % intraSize;
    size_t blockBytes = (bytes + nBlocks - 1) / nBlocks;
    size_t myOffset = myBlockIdx * blockBytes;
    size_t baseOff = 4 * bytes;
    size_t copyBytes = (myOffset + blockBytes > bytes) ? (bytes - myOffset) : blockBytes;
    if (myOffset < bytes) {
      flagcxDevGet(devCommPtr, remoteMemPtr, baseOff + myOffset,
                   localMemPtr, baseOff + myOffset, copyBytes,
                   FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_BLOCK,
                   flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderAcquire);
    }
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 5: BLOCK + WORLD ===
  {
    int peer = (worldRank + 1) % nRanks;
    size_t blockBytes = (bytes + nBlocks - 1) / nBlocks;
    size_t myOffset = myBlockIdx * blockBytes;
    size_t baseOff = 5 * bytes;
    size_t copyBytes = (myOffset + blockBytes > bytes) ? (bytes - myOffset) : blockBytes;
    if (myOffset < bytes) {
      flagcxDevGet(devCommPtr, remoteMemPtr, baseOff + myOffset,
                   localMemPtr, baseOff + myOffset, copyBytes,
                   FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_BLOCK,
                   flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderAcquire);
    }
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // Flush to ensure all operations complete
  // Every producer flushes after its own submissions, even on a shared context.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                   flagcxDeviceMemoryOrderRelaxed);

  if (FLAGCX_THREAD_IDX_X == 0 && myBlockIdx == 0) result[0] = 1;
}

void launchKernelDevGetIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, const void FLAGCX_IR_GLOBAL_PTR *remoteMemPtr,
                                    const void FLAGCX_IR_GLOBAL_PTR *localMemPtr, int *devResult, size_t bytes,
                                    flagcxStream_t stream) {
  kernelDevGetIntraWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, remoteMemPtr, localMemPtr, devResult, bytes);
}

// ---------------------------------------------------------------------------
// S16: flagcxDevBarrierSync — INTRA + WORLD
// 2 combos: BLOCK cooperation × 2 teams.
// Barrier currently supports CTA-scoped cooperation only.
// ---------------------------------------------------------------------------
__global__ void kernelDevBarrierIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *result) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? FLAGCX_BLOCK_IDX_X % nContexts : 0;

  flagcxDevBarrierSync(devCommPtr, FLAGCX_TEAM_INTRA,
                       /*index=*/FLAGCX_BLOCK_IDX_X, contextId,
                       FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,
                       flagcxDeviceScopeSystem);

  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  flagcxDevBarrierSync(devCommPtr, FLAGCX_TEAM_WORLD,
                       /*index=*/FLAGCX_BLOCK_IDX_X, contextId,
                       FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,
                       flagcxDeviceScopeSystem);

  if (FLAGCX_THREAD_IDX_X == 0) result[FLAGCX_BLOCK_IDX_X] = 1;
}

void launchKernelDevBarrierIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResult,
                                        flagcxStream_t stream) {
  kernelDevBarrierIntraWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, devResult);
}

// ---------------------------------------------------------------------------
// S16: flagcxDevBarrierArrive + flagcxDevBarrierWait — INTRA + WORLD
// 2 combos: BLOCK cooperation × 2 teams.
// Barrier currently supports CTA-scoped cooperation only.
// ---------------------------------------------------------------------------
__global__ void kernelDevBarrierArriveWaitIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                                      int *result) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId =
      nContexts > 0 ? FLAGCX_BLOCK_IDX_X % nContexts : 0;

  flagcxDevBarrierArrive(devCommPtr, FLAGCX_TEAM_INTRA, FLAGCX_BLOCK_IDX_X,
                         contextId, FLAGCX_COOP_BLOCK,
                         flagcxDeviceMemoryOrderRelease,
                         flagcxDeviceScopeSystem);
  flagcxDevBarrierWait(devCommPtr, FLAGCX_TEAM_INTRA, FLAGCX_BLOCK_IDX_X,
                       contextId, FLAGCX_COOP_BLOCK,
                       flagcxDeviceMemoryOrderAcquire,
                       flagcxDeviceScopeSystem);

  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  flagcxDevBarrierArrive(devCommPtr, FLAGCX_TEAM_WORLD, FLAGCX_BLOCK_IDX_X,
                         contextId, FLAGCX_COOP_BLOCK,
                         flagcxDeviceMemoryOrderRelease,
                         flagcxDeviceScopeSystem);
  flagcxDevBarrierWait(devCommPtr, FLAGCX_TEAM_WORLD, FLAGCX_BLOCK_IDX_X,
                       contextId, FLAGCX_COOP_BLOCK,
                       flagcxDeviceMemoryOrderAcquire,
                       flagcxDeviceScopeSystem);

  if (FLAGCX_THREAD_IDX_X == 0) result[FLAGCX_BLOCK_IDX_X] = 1;
}

void launchKernelDevBarrierArriveWaitIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                                 int *devResult,
                                                 flagcxStream_t stream) {
  kernelDevBarrierArriveWaitIntraWorldS<<<4, 128, 0,
                                         stream->base>>>(devCommPtr, devResult);
}

// ---------------------------------------------------------------------------
// S20: flagcxDevSignalInc + flagcxDevSignalAdd + flagcxDevWaitSignal +
//      flagcxDevReadSignal + flagcxDevResetSignal — INTRA + WORLD (signal-only)
// 12 combos: 3 coop kinds × 2 signal variants × 2 teams.
// slot = (coopIdx * 2 + signalVariant) * 2 + teamIdx.
// Per combo:
//   Reset(slot) → assert ReadSignal==0
//   SignalInc or SignalAdd(peer=next) → WaitSignal → assert ReadSignal
// result[0] = 1 iff all assertions pass.
// ---------------------------------------------------------------------------
__global__ void kernelDevSignalStandaloneIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *result, unsigned skew) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  uint64_t expectedInc = 1;  // leg A: 4 blocks, 4 contexts, 1 block per context
  uint64_t expectedAdd = 5;  // leg B: 1 block per context does +5

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  bool ok = true;

#define S20_INTRA_COMBO(slot, teamKind, peer, coopKind, signalVariant,         \
                        waitOrder)                                             \
  do {                                                                         \
    uint64_t expected = (signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC        \
                            ? expectedInc                                      \
                            : expectedAdd;                                     \
    if (FLAGCX_THREAD_IDX_X == 0)                                              \
      flagcxDevResetSignal(                                                    \
          devCommPtr, contextId,                                               \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)));         \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != 0)                                                              \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,          \
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,     \
                         flagcxDeviceScopeSystem);                             \
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {                             \
      if ((signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC)                     \
        flagcxDevSignalInc(                                                    \
            devCommPtr, teamKind, peer,                                        \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),        \
            contextId, coopKind, flagcxDeviceScopeSystem);                     \
      else                                                                     \
        flagcxDevSignalAdd(                                                    \
            devCommPtr, teamKind, peer,                                        \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),        \
            expected, contextId, coopKind, flagcxDeviceScopeSystem);           \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (flagcxUnifiedIrTestCoopActive(coopKind))                               \
      flagcxDevWaitSignal(                                                     \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          expected, kCompletionBits, contextId, coopKind, waitOrder);          \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != expected)                                                       \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
  } while (0)

  S20_INTRA_COMBO(0, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC,
                  flagcxDeviceMemoryOrderRelaxed);
  S20_INTRA_COMBO(1, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC,
                  flagcxDeviceMemoryOrderAcquire);
  S20_INTRA_COMBO(2, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD,
                  flagcxDeviceMemoryOrderRelaxed);
  S20_INTRA_COMBO(3, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD,
                  flagcxDeviceMemoryOrderAcquire);
  S20_INTRA_COMBO(4, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC,
                  flagcxDeviceMemoryOrderSeqCst);
  S20_INTRA_COMBO(5, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC,
                  flagcxDeviceMemoryOrderRelaxed);
  S20_INTRA_COMBO(6, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD,
                  flagcxDeviceMemoryOrderSeqCst);
  S20_INTRA_COMBO(7, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD,
                  flagcxDeviceMemoryOrderRelaxed);
  S20_INTRA_COMBO(8, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC,
                  flagcxDeviceMemoryOrderSeqCst);
  S20_INTRA_COMBO(9, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC,
                  flagcxDeviceMemoryOrderAcquire);
  S20_INTRA_COMBO(10, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD,
                  flagcxDeviceMemoryOrderSeqCst);
  S20_INTRA_COMBO(11, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD,
                  flagcxDeviceMemoryOrderAcquire);

#undef S20_INTRA_COMBO

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
}

void launchKernelDevSignalStandaloneIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResult,
    flagcxStream_t stream, unsigned skew) {
  kernelDevSignalStandaloneIntraWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, devResult, skew);
}

// ---------------------------------------------------------------------------
// S17: flagcxDevTeamResolution — INTRA + WORLD teams
// Tests 3 cooperation levels × 2 teams = 6 combinations
// Each rank writes sizeof(float) to peer's buffer at deterministic offset
// Buffer layout: [i*maxRanks*sizeof(float), (i+1)*maxRanks*sizeof(float)) for
// combo i. Within each region, rank writes at rankInTeam * sizeof(float).
// ---------------------------------------------------------------------------
__global__ void kernelDevTeamResolutionIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                                    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                                    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                                                    int *result) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;

  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  // Determine max ranks for buffer sizing
  int maxRanks = intraSize;
  if (nRanks > maxRanks) maxRanks = nRanks;

  // === Combination 0: THREAD + INTRA ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (intraRank + 1) % intraSize;
    size_t dstOff = 0 * maxRanks * sizeof(float) + intraRank * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_THREAD,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 1: THREAD + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (worldRank + 1) % nRanks;
    size_t dstOff = 1 * maxRanks * sizeof(float) + worldRank * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_THREAD,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 2: WARP + INTRA ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (intraRank + 1) % intraSize;
    size_t dstOff = 2 * maxRanks * sizeof(float) + intraRank * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_WARP,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 3: WARP + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (worldRank + 1) % nRanks;
    size_t dstOff = 3 * maxRanks * sizeof(float) + worldRank * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_WARP,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 4: BLOCK + INTRA ===
  {
    int peer = (intraRank + 1) % intraSize;
    size_t dstOff = 4 * maxRanks * sizeof(float) + intraRank * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_BLOCK,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 5: BLOCK + WORLD ===
  {
    int peer = (worldRank + 1) % nRanks;
    size_t dstOff = 5 * maxRanks * sizeof(float) + worldRank * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_BLOCK,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // Flush to ensure all FIFO operations complete before barrier
  if (FLAGCX_THREAD_IDX_X == 0) {
    flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_THREAD,
                   flagcxDeviceMemoryOrderRelaxed);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // Barrier to ensure all puts land before host reads
  flagcxDevBarrierSync(devCommPtr, FLAGCX_TEAM_INTRA, /*index=*/myBlockIdx,
                       contextId, FLAGCX_COOP_BLOCK,
                       flagcxDeviceMemoryOrderAcqRel,
                       flagcxDeviceScopeSystem);

  // Flush after barrier
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
  if (FLAGCX_THREAD_IDX_X == 0) {
    flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_THREAD,
                   flagcxDeviceMemoryOrderRelaxed);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  if (FLAGCX_THREAD_IDX_X == 0 && myBlockIdx == 0) result[0] = 1;
}

void launchKernelDevTeamResolutionIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                               const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                               const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult,
                                               flagcxStream_t stream) {
  kernelDevTeamResolutionIntraWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, dstMemPtr, srcMemPtr, devResult);
}

// ---------------------------------------------------------------------------
// S21: flagcxDevPut + flagcxDevSignalInc + flagcxDevSignalAdd +
//      flagcxDevWaitSignal + flagcxDevReadSignal + flagcxDevResetSignal
//      — INTRA + WORLD (split put+signal form)
// 12 combos: 3 coop kinds × 2 signal variants × 2 teams.
// slot = (coopIdx * 2 + signalVariant) * 2 + teamIdx.
// Per combo:
//   ResetSignal(slot=combo) → Put(bytes) →
//   signalVariant==0: SignalInc → WaitSignal(slot, 1)
//   signalVariant==1: SignalAdd(value=3) → WaitSignal(slot, 3)
//   Then verify payload.
// result[0] = 1 iff all signal reads and payload checks pass.
// ---------------------------------------------------------------------------
__global__ void
kernelDevPutSignalWaitIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                                  int *result, size_t bytes, unsigned skew,
                                  int selectedVariant) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  const auto slice = unifiedPayloadSlice(bytes, myBlockIdx);
  bool ok = true;

#define S21_INTRA_COMBO(slot, teamKind, peer, coopKind, signalVariant)         \
  do {                                                                         \
    if (((slot) / 2) % 2 != selectedVariant)                                  \
      break;                                                                  \
    uint64_t expected = (signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC        \
                            ? (uint64_t)1                                      \
                            : (uint64_t)3;                                     \
    if (FLAGCX_THREAD_IDX_X == 0)                                              \
      flagcxDevResetSignal(                                                    \
          devCommPtr, contextId,                                               \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)));         \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,          \
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,     \
                         flagcxDeviceScopeSystem);                             \
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {                             \
      size_t off = size_t(unifiedPayloadGroup((slot), 2)) * bytes +           \
                   slice.offset;                                              \
      flagcxDevPut(devCommPtr, dstMemPtr, off, srcMemPtr, off, slice.bytes,   \
                   teamKind, peer, contextId, coopKind,                        \
                   flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);   \
      if ((signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC) {                   \
        flagcxDevSignalInc(                                                    \
            devCommPtr, teamKind, peer,                                        \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),        \
            contextId, coopKind, flagcxDeviceScopeSystem);                     \
      } else {                                                                 \
        flagcxDevSignalAdd(                                                    \
            devCommPtr, teamKind, peer,                                        \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),        \
            (uint64_t)3, contextId, coopKind, flagcxDeviceScopeSystem);        \
      }                                                                        \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (flagcxUnifiedIrTestCoopActive(coopKind))                               \
      flagcxDevWaitSignal(                                                     \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          expected, kCompletionBits, contextId, coopKind,                      \
          flagcxDeviceMemoryOrderAcquire);                                     \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != expected)                                                       \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
  } while (0)

  // THREAD: two signal variants × two teams (slots 0-3)
  S21_INTRA_COMBO(0, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S21_INTRA_COMBO(1, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S21_INTRA_COMBO(2, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S21_INTRA_COMBO(3, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

  // WARP: two signal variants × two teams (slots 4-7)
  S21_INTRA_COMBO(4, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S21_INTRA_COMBO(5, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S21_INTRA_COMBO(6, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S21_INTRA_COMBO(7, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

  // BLOCK: two signal variants × two teams (slots 8-11)
  S21_INTRA_COMBO(8, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S21_INTRA_COMBO(9, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S21_INTRA_COMBO(10, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S21_INTRA_COMBO(11, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

#undef S21_INTRA_COMBO

  // Drain this CTA before the host validates and reuses the payload.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                 flagcxDeviceMemoryOrderRelaxed);

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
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
// S22: flagcxDevPut_RSigInc + flagcxDevPut_RSigAdd — INTRA + WORLD teams
// 12 combos: 3 coop kinds × 2 remote-signal variants × 2 teams.
// slot = (coopIdx * 2 + signalVariant) * 2 + teamIdx.
// Per combo:
//   ResetSignal(slot) → assert ReadSignal==0
//   signalVariant==0: Put_RSigInc (expected=1)
//   signalVariant==1: Put_RSigAdd(value=3) (expected=3)
//   WaitSignal(slot, expected) → assert ReadSignal==expected
// result[0] = 1 iff all assertions pass.
// ---------------------------------------------------------------------------
__global__ void
kernelDevPutRSigIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                            const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                            const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                            int *result, size_t bytes, unsigned skew,
                            int selectedVariant) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  const auto slice = unifiedPayloadSlice(bytes, myBlockIdx);
  bool ok = true;

#define S22_INTRA_COMBO(slot, teamKind, peer, coopKind, signalVariant)         \
  do {                                                                         \
    if (((slot) / 2) % 2 != selectedVariant)                                  \
      break;                                                                  \
    uint64_t expected = (signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC        \
                            ? (uint64_t)1                                      \
                            : (uint64_t)3;                                     \
    if (FLAGCX_THREAD_IDX_X == 0)                                              \
      flagcxDevResetSignal(                                                    \
          devCommPtr, contextId,                                               \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)));         \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != 0)                                                              \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,          \
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,     \
                         flagcxDeviceScopeSystem);                             \
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {                             \
      size_t off = size_t(unifiedPayloadGroup((slot), 2)) * bytes +           \
                   slice.offset;                                              \
      if ((signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC)                     \
        flagcxDevPut_RSigInc(                                                  \
            devCommPtr, dstMemPtr, off, srcMemPtr, off, slice.bytes,          \
            teamKind, peer,                                                   \
            contextId, coopKind, flagcxDeviceScopeSystem,                      \
            flagcxDeviceMemoryOrderRelease,                                    \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)));       \
      else                                                                     \
        flagcxDevPut_RSigAdd(                                                  \
            devCommPtr, dstMemPtr, off, srcMemPtr, off, slice.bytes,          \
            teamKind, peer,                                                   \
            contextId, coopKind, flagcxDeviceScopeSystem,                      \
            flagcxDeviceMemoryOrderRelease,                                    \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),        \
            (uint64_t)3);                                                      \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (flagcxUnifiedIrTestCoopActive(coopKind))                               \
      flagcxDevWaitSignal(                                                     \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          expected, kCompletionBits, contextId, coopKind,                      \
          flagcxDeviceMemoryOrderAcquire);                                     \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != expected)                                                       \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
  } while (0)

  // THREAD: two remote-signal variants × two teams (slots 0-3)
  S22_INTRA_COMBO(0, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S22_INTRA_COMBO(1, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S22_INTRA_COMBO(2, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S22_INTRA_COMBO(3, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

  // WARP: two remote-signal variants × two teams (slots 4-7)
  S22_INTRA_COMBO(4, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S22_INTRA_COMBO(5, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S22_INTRA_COMBO(6, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S22_INTRA_COMBO(7, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

  // BLOCK: two remote-signal variants × two teams (slots 8-11)
  S22_INTRA_COMBO(8, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S22_INTRA_COMBO(9, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S22_INTRA_COMBO(10, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S22_INTRA_COMBO(11, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

#undef S22_INTRA_COMBO

  // Drain this CTA before the host validates and reuses the payload.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                 flagcxDeviceMemoryOrderRelaxed);

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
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
//      flagcxDevPut_RSigAdd_LCtrInc — INTRA + WORLD teams
// 18 combos: 3 coop kinds × 3 put variants × 2 teams.
// slot = (coopIdx * 3 + variant) * 2 + teamIdx, counter = signal = slot.
// Per combo:
//   ResetCounter(ctr=combo) → assert ReadCounter==0
//   ResetSignal(sig=combo) → assert ReadSignal==0
//   variant==0: Put_LCtrInc (counter-only)
//   variant==1: Put_RSigInc_LCtrInc (signal+counter, sig expected=1)
//   variant==2: Put_RSigAdd_LCtrInc (signal+counter, sig expected=3)
//   WaitCounter(ctr=combo, 1) → assert ReadCounter==1
//   If variant!=0: WaitSignal(sig=combo, expected) → assert ReadSignal==expected
// result[0] = 1 iff all assertions pass.
// ---------------------------------------------------------------------------
enum {
  FLAGCX_UNIFIED_IR_PUT_LCTR_INC = 0,
  FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC = 1,
  FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC = 2,
};

__global__ void
kernelDevPutCounterIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                               const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                               const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                               int *result, size_t bytes, unsigned skew,
                               int selectedVariant) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  const auto slice = unifiedPayloadSlice(bytes, myBlockIdx);
  bool ok = true;

#define S23_INTRA_COMBO(slot, teamKind, peer, coopKind, variant)               \
  do {                                                                         \
    if (((slot) / 2) % 3 != selectedVariant)                                  \
      break;                                                                  \
    flagcxDevCounter_t ctr =                                                   \
        (flagcxDevCounter_t)unifiedCompletionId(myBlockIdx, (slot));           \
    flagcxDevSignal_t sig =                                                    \
        (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot));            \
    /* Reset counter and signal */                                             \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      flagcxDevResetCounter(devCommPtr, contextId, ctr);                       \
      flagcxDevResetSignal(devCommPtr, contextId, sig);                        \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    /* Assert both are zero */                                                 \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t cv =                                                            \
          flagcxDevReadCounter(devCommPtr, ctr, kCompletionBits, contextId,    \
                               flagcxDeviceMemoryOrderAcquire);                \
      uint64_t sv =                                                            \
          flagcxDevReadSignal(devCommPtr, sig, kCompletionBits, contextId,     \
                              flagcxDeviceMemoryOrderAcquire);                 \
      if (cv != 0 || sv != 0)                                                  \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,          \
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,     \
                         flagcxDeviceScopeSystem);                             \
    /* Put operation with counter (and optionally signal) */                   \
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {                             \
      size_t off = size_t(unifiedPayloadGroup((slot), 3)) * bytes +           \
                   slice.offset;                                              \
      if (variant == 0)                                                        \
        flagcxDevPut_LCtrInc(devCommPtr, dstMemPtr, off, srcMemPtr, off,       \
                             slice.bytes, teamKind, peer, contextId,          \
            coopKind,                                                         \
                             flagcxDeviceScopeSystem,                          \
                             flagcxDeviceMemoryOrderRelease, ctr);             \
      else if (variant == 1)                                                   \
        flagcxDevPut_RSigInc_LCtrInc(                                          \
            devCommPtr, dstMemPtr, off, srcMemPtr, off, slice.bytes,          \
            teamKind, peer,                                                   \
            contextId, coopKind, flagcxDeviceScopeSystem,                      \
            flagcxDeviceMemoryOrderRelease, sig, ctr);                         \
      else                                                                     \
        flagcxDevPut_RSigAdd_LCtrInc(                                          \
            devCommPtr, dstMemPtr, off, srcMemPtr, off, slice.bytes,          \
            teamKind, peer,                                                   \
            contextId, coopKind, flagcxDeviceScopeSystem,                      \
            flagcxDeviceMemoryOrderRelease, sig, (uint64_t)3, ctr);            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    /* Wait and verify counter */                                              \
    if (flagcxUnifiedIrTestCoopActive(coopKind))                               \
      flagcxDevWaitCounter(devCommPtr, ctr, 1, kCompletionBits, contextId,     \
                           coopKind, flagcxDeviceMemoryOrderAcquire);          \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t cv =                                                            \
          flagcxDevReadCounter(devCommPtr, ctr, kCompletionBits, contextId,    \
                               flagcxDeviceMemoryOrderAcquire);                \
      if (cv != 1)                                                             \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    /* Wait and verify signal (if variant != 0) */                             \
    if (variant != 0) {                                                        \
      uint64_t expectedSig = (variant == 1) ? 1 : 3;                           \
      if (flagcxUnifiedIrTestCoopActive(coopKind))                             \
        flagcxDevWaitSignal(devCommPtr, sig, expectedSig, kCompletionBits,     \
                            contextId, coopKind,                               \
                            flagcxDeviceMemoryOrderAcquire);                   \
      if (FLAGCX_THREAD_IDX_X == 0) {                                          \
        uint64_t sv =                                                          \
            flagcxDevReadSignal(devCommPtr, sig, kCompletionBits, contextId,   \
                                flagcxDeviceMemoryOrderAcquire);               \
        if (sv != expectedSig)                                                 \
          ok = false;                                                          \
      }                                                                        \
      flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                      \
    }                                                                          \
  } while (0)

  // THREAD: three put variants × two teams (slots 0-5)
  S23_INTRA_COMBO(0, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_PUT_LCTR_INC);
  S23_INTRA_COMBO(1, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_PUT_LCTR_INC);
  S23_INTRA_COMBO(2, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_THREAD,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC);
  S23_INTRA_COMBO(3, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC);
  S23_INTRA_COMBO(4, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_THREAD,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC);
  S23_INTRA_COMBO(5, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC);

  // WARP: three put variants × two teams (slots 6-11)
  S23_INTRA_COMBO(6, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_PUT_LCTR_INC);
  S23_INTRA_COMBO(7, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_PUT_LCTR_INC);
  S23_INTRA_COMBO(8, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_WARP,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC);
  S23_INTRA_COMBO(9, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC);
  S23_INTRA_COMBO(10, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_WARP,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC);
  S23_INTRA_COMBO(11, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC);

  // BLOCK: three put variants × two teams (slots 12-17)
  S23_INTRA_COMBO(12, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_PUT_LCTR_INC);
  S23_INTRA_COMBO(13, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_PUT_LCTR_INC);
  S23_INTRA_COMBO(14, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_BLOCK,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC);
  S23_INTRA_COMBO(15, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC);
  S23_INTRA_COMBO(16, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_BLOCK,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC);
  S23_INTRA_COMBO(17, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC);

#undef S23_INTRA_COMBO

  // Drain this CTA before the host validates and reuses the payload.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                 flagcxDeviceMemoryOrderRelaxed);

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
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
// S24: flagcxDevPutValue_RSigInc + flagcxDevPutValue_RSigAdd — INTRA + WORLD
// 12 combos: 3 coop kinds × 2 remote-signal variants × 2 teams.
// slot = (coopIdx * 2 + signalVariant) * 2 + teamIdx.
// Per combo:
//   ResetSignal(slot) → assert ReadSignal==0
//   signalVariant==0: PutValue_RSigInc (expected=1)
//   signalVariant==1: PutValue_RSigAdd(value=3) (expected=3)
//   WaitSignal(slot, expected) → assert ReadSignal==expected
// result[0] = 1 iff all assertions pass.
// Buffer layout: each combo writes 1 uint64_t at slot offset.
// ---------------------------------------------------------------------------
__global__ void
kernelDevPutValueRSigIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                 const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                 int *result, size_t /*bytes*/, unsigned skew) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  bool ok = true;

#define S24_INTRA_COMBO(slot, teamKind, peer, coopKind, signalVariant)         \
  do {                                                                         \
    uint64_t expected = (signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC        \
                            ? (uint64_t)1                                      \
                            : (uint64_t)3;                                     \
    if (FLAGCX_THREAD_IDX_X == 0)                                              \
      flagcxDevResetSignal(                                                    \
          devCommPtr, contextId,                                               \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)));         \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != 0)                                                              \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,          \
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,     \
                         flagcxDeviceScopeSystem);                             \
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {                             \
      size_t off = (myBlockIdx * 12 + (slot)) * sizeof(uint64_t);              \
      uint64_t val = (uint64_t)(worldRank * 100 + myBlockIdx * 12 + (slot));   \
      if ((signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC)                     \
        flagcxDevPutValue_RSigInc(                                             \
            devCommPtr, dstMemPtr, off, val, teamKind, peer, contextId,        \
            coopKind, flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease, \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)));       \
      else                                                                     \
        flagcxDevPutValue_RSigAdd(                                             \
            devCommPtr, dstMemPtr, off, val, teamKind, peer, contextId,        \
            coopKind, flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease, \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),        \
            (uint64_t)3);                                                      \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (flagcxUnifiedIrTestCoopActive(coopKind))                               \
      flagcxDevWaitSignal(                                                     \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          expected, kCompletionBits, contextId, coopKind,                      \
          flagcxDeviceMemoryOrderAcquire);                                     \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != expected)                                                       \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
  } while (0)

  // THREAD: two remote-signal variants × two teams (slots 0-3)
  S24_INTRA_COMBO(0, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S24_INTRA_COMBO(1, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S24_INTRA_COMBO(2, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S24_INTRA_COMBO(3, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

  // WARP: two remote-signal variants × two teams (slots 4-7)
  S24_INTRA_COMBO(4, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S24_INTRA_COMBO(5, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S24_INTRA_COMBO(6, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S24_INTRA_COMBO(7, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

  // BLOCK: two remote-signal variants × two teams (slots 8-11)
  S24_INTRA_COMBO(8, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S24_INTRA_COMBO(9, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S24_INTRA_COMBO(10, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S24_INTRA_COMBO(11, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

#undef S24_INTRA_COMBO

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
}

void launchKernelDevPutValueRSigIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew) {
  kernelDevPutValueRSigIntraWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, dstMemPtr, devResult, bytes, skew);
}

// ---------------------------------------------------------------------------
// S25: flagcxDevIncreaseSignalShadow + flagcxDevWaitSignalMeetShadow +
//      flagcxDevFlush — INTRA + WORLD teams
// 6 combos: 3 coop kinds × 2 teams (INTRA, WORLD), slot = combo.
// Per combo:
//   ResetSignal(slot) → assert ReadSignal==0
//   IncreaseSignalShadow(slot, increment=5)
//   SignalInc(peer=next, slot) → repeat 5 times
//   WaitSignalMeetShadow(slot) → assert ReadSignal==5
//   Flush(contextId)
// result[0] = 1 iff all assertions pass.
// ---------------------------------------------------------------------------
__global__ void kernelDevSignalShadowFlushIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *result, unsigned skew) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  bool ok = true;

#define S25_INTRA_COMBO(slot, teamKind, peer, coopKind)                        \
  do {                                                                         \
    if (FLAGCX_THREAD_IDX_X == 0)                                              \
      flagcxDevResetSignal(                                                    \
          devCommPtr, contextId,                                               \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)));         \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != 0)                                                              \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,          \
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,     \
                         flagcxDeviceScopeSystem);                             \
    /* Increase shadow by 5 */                                                 \
    if (FLAGCX_THREAD_IDX_X == 0)                                              \
      flagcxDevIncreaseSignalShadow(                                           \
          devCommPtr, contextId,                                               \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          (uint64_t)5);                                                        \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    /* Signal 5 times to meet shadow */                                        \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      for (int i = 0; i < 5; i++)                                              \
        flagcxDevSignalInc(                                                    \
            devCommPtr, teamKind, peer,                                        \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),        \
            contextId, FLAGCX_COOP_THREAD, flagcxDeviceScopeSystem);           \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    /* Wait for shadow to be met */                                            \
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {                             \
      flagcxDevWaitSignalMeetShadow(                                           \
          devCommPtr, contextId,                                               \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, coopKind, flagcxDeviceMemoryOrderAcquire);          \
    }                                                                          \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != 5)                                                              \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    /* Flush */                                                                \
    if (flagcxUnifiedIrTestCoopActive(coopKind))                               \
      flagcxDevFlush(devCommPtr, contextId, coopKind,                          \
                     flagcxDeviceMemoryOrderAcquire);                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
  } while (0)

  // combo 0: THREAD + INTRA
  S25_INTRA_COMBO(0, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_THREAD);
  // combo 1: THREAD + WORLD
  S25_INTRA_COMBO(1, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD);
  // combo 2: WARP + INTRA
  S25_INTRA_COMBO(2, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_WARP);
  // combo 3: WARP + WORLD
  S25_INTRA_COMBO(3, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP);
  // combo 4: BLOCK + INTRA
  S25_INTRA_COMBO(4, FLAGCX_TEAM_INTRA, (intraRank + 1) % intraSize,
                  FLAGCX_COOP_BLOCK);
  // combo 5: BLOCK + WORLD
  S25_INTRA_COMBO(5, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK);

#undef S25_INTRA_COMBO

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
}

void launchKernelDevSignalShadowFlushIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResult,
    flagcxStream_t stream, unsigned skew) {
  kernelDevSignalShadowFlushIntraWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, devResult, skew);
}

// ===========================================================================
// Unified One-Sided IR Tests — INTER Suite (S16–S25)
// INTER + WORLD teams across THREAD, WARP, and BLOCK cooperation kinds
// ===========================================================================

// ---------------------------------------------------------------------------
// S18: flagcxDevPut — INTER + WORLD teams
// Tests 3 cooperation levels × 2 teams = 6 combinations
// Buffer layout (6× base size):
//   Combination index = coopLevel * 2 + teamIdx
//   [0, bytes):        THREAD + INTER    (idx 0)
//   [bytes, 2*bytes):  THREAD + WORLD    (idx 1)
//   [2*bytes, 3*bytes): WARP + INTER     (idx 2)
//   [3*bytes, 4*bytes): WARP + WORLD     (idx 3)
//   [4*bytes, 5*bytes): BLOCK + INTER    (idx 4)
//   [5*bytes, 6*bytes): BLOCK + WORLD    (idx 5)
// ---------------------------------------------------------------------------
__global__ void kernelDevPutInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                        const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                        const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                                        int *result, size_t bytes) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int nNodes = nRanks / intraSize;
  int nodeIdx = worldRank / intraSize;

  int nBlocks = FLAGCX_GRID_DIM_X;
  int myBlockIdx = FLAGCX_BLOCK_IDX_X;

  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  // === Combination 0: THREAD + INTER ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (nodeIdx + 1) % nNodes;
    size_t off = 0 * bytes;
    flagcxDevPut(devCommPtr, dstMemPtr, off, srcMemPtr, off, bytes,
                 FLAGCX_TEAM_INTER, peer, contextId, FLAGCX_COOP_THREAD,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 1: THREAD + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (worldRank + 1) % nRanks;
    size_t off = 1 * bytes;
    flagcxDevPut(devCommPtr, dstMemPtr, off, srcMemPtr, off, bytes,
                 FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_THREAD,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 2: WARP + INTER ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (nodeIdx + 1) % nNodes;
    size_t off = 2 * bytes;
    flagcxDevPut(devCommPtr, dstMemPtr, off, srcMemPtr, off, bytes,
                 FLAGCX_TEAM_INTER, peer, contextId, FLAGCX_COOP_WARP,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 3: WARP + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (worldRank + 1) % nRanks;
    size_t off = 3 * bytes;
    flagcxDevPut(devCommPtr, dstMemPtr, off, srcMemPtr, off, bytes,
                 FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_WARP,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 4: BLOCK + INTER ===
  {
    int peer = (nodeIdx + 1) % nNodes;
    size_t blockBytes = (bytes + nBlocks - 1) / nBlocks;
    size_t myOffset = myBlockIdx * blockBytes;
    size_t baseOff = 4 * bytes;
    size_t copyBytes = (myOffset + blockBytes > bytes) ? (bytes - myOffset) : blockBytes;
    if (myOffset < bytes) {
      flagcxDevPut(devCommPtr, dstMemPtr, baseOff + myOffset,
                   srcMemPtr, baseOff + myOffset, copyBytes,
                   FLAGCX_TEAM_INTER, peer, contextId, FLAGCX_COOP_BLOCK,
                   flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
    }
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 5: BLOCK + WORLD ===
  {
    int peer = (worldRank + 1) % nRanks;
    size_t blockBytes = (bytes + nBlocks - 1) / nBlocks;
    size_t myOffset = myBlockIdx * blockBytes;
    size_t baseOff = 5 * bytes;
    size_t copyBytes = (myOffset + blockBytes > bytes) ? (bytes - myOffset) : blockBytes;
    if (myOffset < bytes) {
      flagcxDevPut(devCommPtr, dstMemPtr, baseOff + myOffset,
                   srcMemPtr, baseOff + myOffset, copyBytes,
                   FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_BLOCK,
                   flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
    }
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // Flush to ensure all operations complete
  // Every producer flushes after its own submissions, even on a shared context.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                   flagcxDeviceMemoryOrderRelaxed);

  // Write result
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    result[0] = 1;
  }
}

void launchKernelDevPutInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult, size_t bytes,
                                   flagcxStream_t stream) {
  kernelDevPutInterWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, dstMemPtr, srcMemPtr, devResult, bytes);
}

// ---------------------------------------------------------------------------
// S18: flagcxDevPutValue — INTER + WORLD teams
// Writes a scalar uint64 value to a remote peer's buffer.
// Uses 6 combinations: 3 coop kinds × 2 teams (INTER, WORLD).
// Expected value at slot combo = (uint64_t)(proc * 100 + combo).
// ---------------------------------------------------------------------------
__global__ void kernelDevPutValueInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                              const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                              int *result, size_t /*bytes*/) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int nNodes = nRanks / intraSize;
  int nodeIdx = worldRank / intraSize;

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  // === Combination 0: THREAD + INTER ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (nodeIdx + 1) % nNodes;
    uint64_t val = (uint64_t)(worldRank * 100 + 0);
    flagcxDevPutValue(devCommPtr, dstMemPtr, (size_t)0 * sizeof(uint64_t), val,
                      FLAGCX_TEAM_INTER, peer, contextId, FLAGCX_COOP_THREAD,
                      flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 1: THREAD + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (worldRank + 1) % nRanks;
    uint64_t val = (uint64_t)(worldRank * 100 + 1);
    flagcxDevPutValue(devCommPtr, dstMemPtr, (size_t)1 * sizeof(uint64_t), val,
                      FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_THREAD,
                      flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 2: WARP + INTER ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (nodeIdx + 1) % nNodes;
    uint64_t val = (uint64_t)(worldRank * 100 + 2);
    flagcxDevPutValue(devCommPtr, dstMemPtr, (size_t)2 * sizeof(uint64_t), val,
                      FLAGCX_TEAM_INTER, peer, contextId, FLAGCX_COOP_WARP,
                      flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 3: WARP + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (worldRank + 1) % nRanks;
    uint64_t val = (uint64_t)(worldRank * 100 + 3);
    flagcxDevPutValue(devCommPtr, dstMemPtr, (size_t)3 * sizeof(uint64_t), val,
                      FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_WARP,
                      flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 4: BLOCK + INTER ===
  if (myBlockIdx == 0) {
    int peer = (nodeIdx + 1) % nNodes;
    uint64_t val = (uint64_t)(worldRank * 100 + 4);
    flagcxDevPutValue(devCommPtr, dstMemPtr, (size_t)4 * sizeof(uint64_t), val,
                      FLAGCX_TEAM_INTER, peer, contextId, FLAGCX_COOP_BLOCK,
                      flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 5: BLOCK + WORLD ===
  if (myBlockIdx == 0) {
    int peer = (worldRank + 1) % nRanks;
    uint64_t val = (uint64_t)(worldRank * 100 + 5);
    flagcxDevPutValue(devCommPtr, dstMemPtr, (size_t)5 * sizeof(uint64_t), val,
                      FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_BLOCK,
                      flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // Every producer flushes after its own submissions, even on a shared context.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                   flagcxDeviceMemoryOrderRelaxed);

  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) result[0] = 1;
}

void launchKernelDevPutValueInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                        const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr, int *devResult,
                                        size_t bytes, flagcxStream_t stream) {
  kernelDevPutValueInterWorldS<<<4, 128, 0,
                                 stream->base>>>(devCommPtr, dstMemPtr,
                                                 devResult, bytes);
}

// ---------------------------------------------------------------------------
// S19: flagcxDevGet — INTER + WORLD teams
// Tests 3 cooperation levels × 2 teams = 6 combinations
// Buffer layout: 6× base size
// ---------------------------------------------------------------------------
__global__ void kernelDevGetInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                        const void FLAGCX_IR_GLOBAL_PTR *remoteMemPtr,
                                        const void FLAGCX_IR_GLOBAL_PTR *localMemPtr,
                                        int *result, size_t bytes) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int nNodes = nRanks / intraSize;
  int nodeIdx = worldRank / intraSize;

  int nBlocks = FLAGCX_GRID_DIM_X;
  int myBlockIdx = FLAGCX_BLOCK_IDX_X;

  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  // === Combination 0: THREAD + INTER ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (nodeIdx + 1) % nNodes;
    size_t off = 0 * bytes;
    flagcxDevGet(devCommPtr, remoteMemPtr, off, localMemPtr, off, bytes,
                 FLAGCX_TEAM_INTER, peer, contextId, FLAGCX_COOP_THREAD,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderAcquire);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 1: THREAD + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (worldRank + 1) % nRanks;
    size_t off = 1 * bytes;
    flagcxDevGet(devCommPtr, remoteMemPtr, off, localMemPtr, off, bytes,
                 FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_THREAD,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderAcquire);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 2: WARP + INTER ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (nodeIdx + 1) % nNodes;
    size_t off = 2 * bytes;
    flagcxDevGet(devCommPtr, remoteMemPtr, off, localMemPtr, off, bytes,
                 FLAGCX_TEAM_INTER, peer, contextId, FLAGCX_COOP_WARP,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderAcquire);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 3: WARP + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (worldRank + 1) % nRanks;
    size_t off = 3 * bytes;
    flagcxDevGet(devCommPtr, remoteMemPtr, off, localMemPtr, off, bytes,
                 FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_WARP,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderAcquire);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 4: BLOCK + INTER ===
  {
    int peer = (nodeIdx + 1) % nNodes;
    size_t blockBytes = (bytes + nBlocks - 1) / nBlocks;
    size_t myOffset = myBlockIdx * blockBytes;
    size_t baseOff = 4 * bytes;
    size_t copyBytes = (myOffset + blockBytes > bytes) ? (bytes - myOffset) : blockBytes;
    if (myOffset < bytes) {
      flagcxDevGet(devCommPtr, remoteMemPtr, baseOff + myOffset,
                   localMemPtr, baseOff + myOffset, copyBytes,
                   FLAGCX_TEAM_INTER, peer, contextId, FLAGCX_COOP_BLOCK,
                   flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderAcquire);
    }
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 5: BLOCK + WORLD ===
  {
    int peer = (worldRank + 1) % nRanks;
    size_t blockBytes = (bytes + nBlocks - 1) / nBlocks;
    size_t myOffset = myBlockIdx * blockBytes;
    size_t baseOff = 5 * bytes;
    size_t copyBytes = (myOffset + blockBytes > bytes) ? (bytes - myOffset) : blockBytes;
    if (myOffset < bytes) {
      flagcxDevGet(devCommPtr, remoteMemPtr, baseOff + myOffset,
                   localMemPtr, baseOff + myOffset, copyBytes,
                   FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_BLOCK,
                   flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderAcquire);
    }
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // Flush to ensure all operations complete
  // Every producer flushes after its own submissions, even on a shared context.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                   flagcxDeviceMemoryOrderRelaxed);

  if (FLAGCX_THREAD_IDX_X == 0 && myBlockIdx == 0) result[0] = 1;
}

void launchKernelDevGetInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, const void FLAGCX_IR_GLOBAL_PTR *remoteMemPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *localMemPtr, int *devResult, size_t bytes,
                                   flagcxStream_t stream) {
  kernelDevGetInterWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, remoteMemPtr, localMemPtr, devResult, bytes);
}

// ---------------------------------------------------------------------------
// S16: flagcxDevBarrierSync — INTER + WORLD
// 2 combos: BLOCK cooperation × 2 teams.
// Barrier currently supports CTA-scoped cooperation only.
// ---------------------------------------------------------------------------
__global__ void kernelDevBarrierInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *result) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? FLAGCX_BLOCK_IDX_X % nContexts : 0;

  flagcxDevBarrierSync(devCommPtr, FLAGCX_TEAM_INTER,
                       /*index=*/FLAGCX_BLOCK_IDX_X, contextId,
                       FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,
                       flagcxDeviceScopeSystem);

  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  flagcxDevBarrierSync(devCommPtr, FLAGCX_TEAM_WORLD,
                       /*index=*/FLAGCX_BLOCK_IDX_X, contextId,
                       FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,
                       flagcxDeviceScopeSystem);

  if (FLAGCX_THREAD_IDX_X == 0) result[FLAGCX_BLOCK_IDX_X] = 1;
}

void launchKernelDevBarrierInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResult,
                                       flagcxStream_t stream) {
  kernelDevBarrierInterWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, devResult);
}

// ---------------------------------------------------------------------------
// S16: flagcxDevBarrierArrive + flagcxDevBarrierWait — INTER + WORLD
// 2 combos: BLOCK cooperation × 2 teams.
// Barrier currently supports CTA-scoped cooperation only.
// ---------------------------------------------------------------------------
__global__ void kernelDevBarrierArriveWaitInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                                      int *result) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId =
      nContexts > 0 ? FLAGCX_BLOCK_IDX_X % nContexts : 0;

  flagcxDevBarrierArrive(devCommPtr, FLAGCX_TEAM_INTER, FLAGCX_BLOCK_IDX_X,
                         contextId, FLAGCX_COOP_BLOCK,
                         flagcxDeviceMemoryOrderRelease,
                         flagcxDeviceScopeSystem);
  flagcxDevBarrierWait(devCommPtr, FLAGCX_TEAM_INTER, FLAGCX_BLOCK_IDX_X,
                       contextId, FLAGCX_COOP_BLOCK,
                       flagcxDeviceMemoryOrderAcquire,
                       flagcxDeviceScopeSystem);

  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  flagcxDevBarrierArrive(devCommPtr, FLAGCX_TEAM_WORLD, FLAGCX_BLOCK_IDX_X,
                         contextId, FLAGCX_COOP_BLOCK,
                         flagcxDeviceMemoryOrderRelease,
                         flagcxDeviceScopeSystem);
  flagcxDevBarrierWait(devCommPtr, FLAGCX_TEAM_WORLD, FLAGCX_BLOCK_IDX_X,
                       contextId, FLAGCX_COOP_BLOCK,
                       flagcxDeviceMemoryOrderAcquire,
                       flagcxDeviceScopeSystem);

  if (FLAGCX_THREAD_IDX_X == 0) result[FLAGCX_BLOCK_IDX_X] = 1;
}

void launchKernelDevBarrierArriveWaitInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                                 int *devResult,
                                                 flagcxStream_t stream) {
  kernelDevBarrierArriveWaitInterWorldS<<<4, 128, 0,
                                         stream->base>>>(devCommPtr, devResult);
}

// ---------------------------------------------------------------------------
// S20: flagcxDevSignalInc + flagcxDevSignalAdd + flagcxDevWaitSignal +
//      flagcxDevReadSignal + flagcxDevResetSignal — INTER + WORLD (signal-only)
// 12 combos: 3 coop kinds × 2 signal variants × 2 teams.
// slot = (coopIdx * 2 + signalVariant) * 2 + teamIdx.
// Per combo:
//   Reset(slot) → assert ReadSignal==0
//   SignalInc or SignalAdd(peer=next) → WaitSignal → assert ReadSignal
// result[0] = 1 iff all assertions pass.
// ---------------------------------------------------------------------------
__global__ void kernelDevSignalStandaloneInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *result, unsigned skew) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int nNodes = nRanks / intraSize;
  int nodeIdx = worldRank / intraSize;

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  uint64_t expectedInc = 1;  // leg A: 1 block per context does +1
  uint64_t expectedAdd = 5;  // leg B: 1 block per context does +5

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  bool ok = true;

#define S20_INTER_COMBO(slot, teamKind, peer, coopKind, signalVariant)         \
  do {                                                                         \
    uint64_t expected = (signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC        \
                            ? expectedInc                                      \
                            : expectedAdd;                                     \
    if (FLAGCX_THREAD_IDX_X == 0)                                              \
      flagcxDevResetSignal(                                                    \
          devCommPtr, contextId,                                               \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)));         \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != 0)                                                              \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,          \
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,     \
                         flagcxDeviceScopeSystem);                             \
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {                             \
      if ((signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC)                     \
        flagcxDevSignalInc(                                                    \
            devCommPtr, teamKind, peer,                                        \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),        \
            contextId, coopKind, flagcxDeviceScopeSystem);                     \
      else                                                                     \
        flagcxDevSignalAdd(                                                    \
            devCommPtr, teamKind, peer,                                        \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),        \
            expected, contextId, coopKind, flagcxDeviceScopeSystem);           \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (flagcxUnifiedIrTestCoopActive(coopKind))                               \
      flagcxDevWaitSignal(                                                     \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          expected, kCompletionBits, contextId, coopKind,                      \
          flagcxDeviceMemoryOrderAcquire);                                     \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != expected)                                                       \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
  } while (0)

  S20_INTER_COMBO(0, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S20_INTER_COMBO(1, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S20_INTER_COMBO(2, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S20_INTER_COMBO(3, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S20_INTER_COMBO(4, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S20_INTER_COMBO(5, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S20_INTER_COMBO(6, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S20_INTER_COMBO(7, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S20_INTER_COMBO(8, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S20_INTER_COMBO(9, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S20_INTER_COMBO(10, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S20_INTER_COMBO(11, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

#undef S20_INTER_COMBO

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
}

void launchKernelDevSignalStandaloneInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResult,
    flagcxStream_t stream, unsigned skew) {
  kernelDevSignalStandaloneInterWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, devResult, skew);
}

// ---------------------------------------------------------------------------
// S17: flagcxDevTeamResolution — INTER + WORLD teams
// 9 combos: 3 coop kinds × 3 teams (INTER, WORLD, INTRA).  The INTRA cases on
// the two-virtual-node communicator verify that ranks on a nonzero node use
// the caller's world rank as the team-conversion base.
// Each rank writes sizeof(float) to peer's buffer at deterministic offset
// Buffer layout: [i*maxRanks*sizeof(float), (i+1)*maxRanks*sizeof(float)) for
// combo i. Within each region, rank writes at rankInTeam * sizeof(float).
// ---------------------------------------------------------------------------
__global__ void kernelDevTeamResolutionInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                                    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                                    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                                                    int *result) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraRank = flagcxDevCommGetIntraRank(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int nNodes = nRanks / intraSize;
  int nodeIdx = worldRank / intraSize;

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;

  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  // Determine max ranks for buffer sizing
  int maxRanks = nRanks;
  if (nNodes > maxRanks) maxRanks = nNodes;

  // === Combination 0: THREAD + INTER ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (nodeIdx + 1) % nNodes;
    size_t dstOff = 0 * maxRanks * sizeof(float) + nodeIdx * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_INTER, peer, contextId, FLAGCX_COOP_THREAD,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 1: THREAD + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (worldRank + 1) % nRanks;
    size_t dstOff = 1 * maxRanks * sizeof(float) + worldRank * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_THREAD,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 2: WARP + INTER ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (nodeIdx + 1) % nNodes;
    size_t dstOff = 2 * maxRanks * sizeof(float) + nodeIdx * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_INTER, peer, contextId, FLAGCX_COOP_WARP,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 3: WARP + WORLD ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (worldRank + 1) % nRanks;
    size_t dstOff = 3 * maxRanks * sizeof(float) + worldRank * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_WARP,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 4: BLOCK + INTER ===
  {
    int peer = (nodeIdx + 1) % nNodes;
    size_t dstOff = 4 * maxRanks * sizeof(float) + nodeIdx * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_INTER, peer, contextId, FLAGCX_COOP_BLOCK,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 5: BLOCK + WORLD ===
  {
    int peer = (worldRank + 1) % nRanks;
    size_t dstOff = 5 * maxRanks * sizeof(float) + worldRank * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_WORLD, peer, contextId, FLAGCX_COOP_BLOCK,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 6: THREAD + INTRA on the multi-node communicator ===
  // On node 1, worldRank != intraRank.  Using team.rank as the world-rank
  // conversion base makes flagcxValidateAndDispatch silently drop this put.
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X == 0) {
    int peer = (intraRank + 1) % intraSize;
    size_t dstOff = 6 * maxRanks * sizeof(float) + intraRank * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_THREAD,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 7: WARP + INTRA on the multi-node communicator ===
  if (myBlockIdx == 0 && FLAGCX_THREAD_IDX_X < FLAGCX_SIMT_WIDTH) {
    int peer = (intraRank + 1) % intraSize;
    size_t dstOff = 7 * maxRanks * sizeof(float) + intraRank * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_WARP,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // === Combination 8: BLOCK + INTRA on the multi-node communicator ===
  {
    int peer = (intraRank + 1) % intraSize;
    size_t dstOff = 8 * maxRanks * sizeof(float) + intraRank * sizeof(float);
    flagcxDevPut(devCommPtr, dstMemPtr, dstOff, srcMemPtr, 0, sizeof(float),
                 FLAGCX_TEAM_INTRA, peer, contextId, FLAGCX_COOP_BLOCK,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // Flush to ensure all FIFO operations complete before barrier
  if (FLAGCX_THREAD_IDX_X == 0) {
    flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_THREAD,
                   flagcxDeviceMemoryOrderRelaxed);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  // Barrier to ensure all puts land before host reads
  flagcxDevBarrierSync(devCommPtr, FLAGCX_TEAM_INTER, /*index=*/myBlockIdx,
                       contextId, FLAGCX_COOP_BLOCK,
                       flagcxDeviceMemoryOrderAcqRel,
                       flagcxDeviceScopeSystem);

  // Flush after barrier
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);
  if (FLAGCX_THREAD_IDX_X == 0) {
    flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_THREAD,
                   flagcxDeviceMemoryOrderRelaxed);
  }
  flagcxCoopSyncS(FLAGCX_COOP_BLOCK);

  if (FLAGCX_THREAD_IDX_X == 0 && myBlockIdx == 0) result[0] = 1;
}

void launchKernelDevTeamResolutionInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                               const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                               const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult,
                                               flagcxStream_t stream) {
  kernelDevTeamResolutionInterWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, dstMemPtr, srcMemPtr, devResult);
}

// ---------------------------------------------------------------------------
// S21: flagcxDevPut + flagcxDevSignalInc + flagcxDevSignalAdd +
//      flagcxDevWaitSignal + flagcxDevReadSignal + flagcxDevResetSignal
//      — INTER + WORLD (split put+signal form)
// 12 combos: 3 coop kinds × 2 signal variants × 2 teams.
// slot = (coopIdx * 2 + signalVariant) * 2 + teamIdx.
// Per combo:
//   ResetSignal(slot=combo) → Put(bytes) →
//   signalVariant==0: SignalInc → WaitSignal(slot, 1)
//   signalVariant==1: SignalAdd(value=3) → WaitSignal(slot, 3)
//   Then verify payload.
// result[0] = 1 iff all signal reads and payload checks pass.
// ---------------------------------------------------------------------------
__global__ void
kernelDevPutSignalWaitInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                                  int *result, size_t bytes, unsigned skew,
                                  int selectedVariant) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int nNodes = nRanks / intraSize;
  int nodeIdx = worldRank / intraSize;

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  const auto slice = unifiedPayloadSlice(bytes, myBlockIdx);
  bool ok = true;

#define S21_INTER_COMBO(slot, teamKind, peer, coopKind, signalVariant)         \
  do {                                                                         \
    if (((slot) / 2) % 2 != selectedVariant)                                  \
      break;                                                                  \
    uint64_t expected = (signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC        \
                            ? (uint64_t)1                                      \
                            : (uint64_t)3;                                     \
    if (FLAGCX_THREAD_IDX_X == 0)                                              \
      flagcxDevResetSignal(                                                    \
          devCommPtr, contextId,                                               \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)));         \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,          \
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,     \
                         flagcxDeviceScopeSystem);                             \
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {                             \
      size_t off = size_t(unifiedPayloadGroup((slot), 2)) * bytes +           \
                   slice.offset;                                              \
      flagcxDevPut(devCommPtr, dstMemPtr, off, srcMemPtr, off, slice.bytes,   \
                   teamKind, peer, contextId, coopKind,                        \
                   flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);   \
      if ((signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC)                     \
        flagcxDevSignalInc(                                                    \
            devCommPtr, teamKind, peer,                                        \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),        \
            contextId, coopKind, flagcxDeviceScopeSystem);                     \
      else                                                                     \
        flagcxDevSignalAdd(                                                    \
            devCommPtr, teamKind, peer,                                        \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),        \
            (uint64_t)3, contextId, coopKind, flagcxDeviceScopeSystem);        \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (flagcxUnifiedIrTestCoopActive(coopKind))                               \
      flagcxDevWaitSignal(                                                     \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          expected, kCompletionBits, contextId, coopKind,                      \
          flagcxDeviceMemoryOrderAcquire);                                     \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != expected)                                                       \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
  } while (0)

  // THREAD: two signal variants × two teams (slots 0-3)
  S21_INTER_COMBO(0, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S21_INTER_COMBO(1, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S21_INTER_COMBO(2, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S21_INTER_COMBO(3, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

  // WARP: two signal variants × two teams (slots 4-7)
  S21_INTER_COMBO(4, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S21_INTER_COMBO(5, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S21_INTER_COMBO(6, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S21_INTER_COMBO(7, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

  // BLOCK: two signal variants × two teams (slots 8-11)
  S21_INTER_COMBO(8, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S21_INTER_COMBO(9, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S21_INTER_COMBO(10, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S21_INTER_COMBO(11, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

#undef S21_INTER_COMBO

  // Drain this CTA before the host validates and reuses the payload.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                 flagcxDeviceMemoryOrderRelaxed);

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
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

// ---------------------------------------------------------------------------
// S22: flagcxDevPut_RSigInc + flagcxDevPut_RSigAdd — INTER + WORLD teams
// 12 combos: 3 coop kinds × 2 remote-signal variants × 2 teams.
// slot = (coopIdx * 2 + signalVariant) * 2 + teamIdx.
// Per combo:
//   ResetSignal(slot) → assert ReadSignal==0
//   signalVariant==0: Put_RSigInc (expected=1)
//   signalVariant==1: Put_RSigAdd(value=3) (expected=3)
//   WaitSignal(slot, expected) → assert ReadSignal==expected
// result[0] = 1 iff all assertions pass.
// ---------------------------------------------------------------------------
__global__ void
kernelDevPutRSigInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                            const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                            const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                            int *result, size_t bytes, unsigned skew,
                            int selectedVariant) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int nNodes = nRanks / intraSize;
  int nodeIdx = worldRank / intraSize;

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  const auto slice = unifiedPayloadSlice(bytes, myBlockIdx);
  bool ok = true;

#define S22_INTER_COMBO(slot, teamKind, peer, coopKind, signalVariant)         \
  do {                                                                         \
    if (((slot) / 2) % 2 != selectedVariant)                                  \
      break;                                                                  \
    uint64_t expected = (signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC        \
                            ? (uint64_t)1                                      \
                            : (uint64_t)3;                                     \
    if (FLAGCX_THREAD_IDX_X == 0)                                              \
      flagcxDevResetSignal(                                                    \
          devCommPtr, contextId,                                               \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)));         \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != 0)                                                              \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,          \
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,     \
                         flagcxDeviceScopeSystem);                             \
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {                             \
      size_t off = size_t(unifiedPayloadGroup((slot), 2)) * bytes +           \
                   slice.offset;                                              \
      if ((signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC)                     \
        flagcxDevPut_RSigInc(                                                  \
            devCommPtr, dstMemPtr, off, srcMemPtr, off, slice.bytes,          \
            teamKind, peer,                                                   \
            contextId, coopKind, flagcxDeviceScopeSystem,                      \
            flagcxDeviceMemoryOrderRelease,                                    \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)));       \
      else                                                                     \
        flagcxDevPut_RSigAdd(                                                  \
            devCommPtr, dstMemPtr, off, srcMemPtr, off, slice.bytes,          \
            teamKind, peer,                                                   \
            contextId, coopKind, flagcxDeviceScopeSystem,                      \
            flagcxDeviceMemoryOrderRelease,                                    \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),        \
            (uint64_t)3);                                                      \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (flagcxUnifiedIrTestCoopActive(coopKind))                               \
      flagcxDevWaitSignal(                                                     \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          expected, kCompletionBits, contextId, coopKind,                      \
          flagcxDeviceMemoryOrderAcquire);                                     \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != expected)                                                       \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
  } while (0)

  // THREAD: two remote-signal variants × two teams (slots 0-3)
  S22_INTER_COMBO(0, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S22_INTER_COMBO(1, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S22_INTER_COMBO(2, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S22_INTER_COMBO(3, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

  // WARP: two remote-signal variants × two teams (slots 4-7)
  S22_INTER_COMBO(4, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S22_INTER_COMBO(5, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S22_INTER_COMBO(6, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S22_INTER_COMBO(7, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

  // BLOCK: two remote-signal variants × two teams (slots 8-11)
  S22_INTER_COMBO(8, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S22_INTER_COMBO(9, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S22_INTER_COMBO(10, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S22_INTER_COMBO(11, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

#undef S22_INTER_COMBO

  // Drain this CTA before the host validates and reuses the payload.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                 flagcxDeviceMemoryOrderRelaxed);

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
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

// ---------------------------------------------------------------------------
// S23: flagcxDevPut_LCtrInc + flagcxDevPut_RSigInc_LCtrInc +
//      flagcxDevPut_RSigAdd_LCtrInc — INTER + WORLD teams
// 18 combos: 3 coop kinds × 3 put variants × 2 teams.
// slot = (coopIdx * 3 + variant) * 2 + teamIdx, counter = signal = slot.
// Per combo:
//   ResetCounter(ctr=combo) → assert ReadCounter==0
//   ResetSignal(sig=combo) → assert ReadSignal==0
//   variant==0: Put_LCtrInc (counter-only)
//   variant==1: Put_RSigInc_LCtrInc (signal+counter, sig expected=1)
//   variant==2: Put_RSigAdd_LCtrInc (signal+counter, sig expected=3)
//   WaitCounter(ctr=combo, 1) → assert ReadCounter==1
//   If variant!=0: WaitSignal(sig=combo, expected) → assert ReadSignal==expected
// result[0] = 1 iff all assertions pass.
// ---------------------------------------------------------------------------
__global__ void
kernelDevPutCounterInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                               const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                               const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                               int *result, size_t bytes, unsigned skew,
                               int selectedVariant) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int nNodes = nRanks / intraSize;
  int nodeIdx = worldRank / intraSize;

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  const auto slice = unifiedPayloadSlice(bytes, myBlockIdx);
  bool ok = true;

#define S23_INTER_COMBO(slot, teamKind, peer, coopKind, variant)               \
  do {                                                                         \
    if (((slot) / 2) % 3 != selectedVariant)                                  \
      break;                                                                  \
    flagcxDevCounter_t ctr =                                                   \
        (flagcxDevCounter_t)unifiedCompletionId(myBlockIdx, (slot));           \
    flagcxDevSignal_t sig =                                                    \
        (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot));            \
    /* Reset counter and signal */                                             \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      flagcxDevResetCounter(devCommPtr, contextId, ctr);                       \
      flagcxDevResetSignal(devCommPtr, contextId, sig);                        \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    /* Assert both are zero */                                                 \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t cv =                                                            \
          flagcxDevReadCounter(devCommPtr, ctr, kCompletionBits, contextId,    \
                               flagcxDeviceMemoryOrderAcquire);                \
      uint64_t sv =                                                            \
          flagcxDevReadSignal(devCommPtr, sig, kCompletionBits, contextId,     \
                              flagcxDeviceMemoryOrderAcquire);                 \
      if (cv != 0 || sv != 0)                                                  \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,          \
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,     \
                         flagcxDeviceScopeSystem);                             \
    /* Put operation with counter (and optionally signal) */                   \
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {                             \
      size_t off = size_t(unifiedPayloadGroup((slot), 3)) * bytes +           \
                   slice.offset;                                              \
      if (variant == 0)                                                        \
        flagcxDevPut_LCtrInc(devCommPtr, dstMemPtr, off, srcMemPtr, off,       \
                             slice.bytes, teamKind, peer, contextId,          \
            coopKind,                                                         \
                             flagcxDeviceScopeSystem,                          \
                             flagcxDeviceMemoryOrderRelease, ctr);             \
      else if (variant == 1)                                                   \
        flagcxDevPut_RSigInc_LCtrInc(                                          \
            devCommPtr, dstMemPtr, off, srcMemPtr, off, slice.bytes,          \
            teamKind, peer,                                                   \
            contextId, coopKind, flagcxDeviceScopeSystem,                      \
            flagcxDeviceMemoryOrderRelease, sig, ctr);                         \
      else                                                                     \
        flagcxDevPut_RSigAdd_LCtrInc(                                          \
            devCommPtr, dstMemPtr, off, srcMemPtr, off, slice.bytes,          \
            teamKind, peer,                                                   \
            contextId, coopKind, flagcxDeviceScopeSystem,                      \
            flagcxDeviceMemoryOrderRelease, sig, (uint64_t)3, ctr);            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    /* Wait and verify counter */                                              \
    if (flagcxUnifiedIrTestCoopActive(coopKind))                               \
      flagcxDevWaitCounter(devCommPtr, ctr, 1, kCompletionBits, contextId,     \
                           coopKind, flagcxDeviceMemoryOrderAcquire);          \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t cv =                                                            \
          flagcxDevReadCounter(devCommPtr, ctr, kCompletionBits, contextId,    \
                               flagcxDeviceMemoryOrderAcquire);                \
      if (cv != 1)                                                             \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    /* Wait and verify signal (if variant != 0) */                             \
    if (variant != 0) {                                                        \
      uint64_t expectedSig = (variant == 1) ? 1 : 3;                           \
      if (flagcxUnifiedIrTestCoopActive(coopKind))                             \
        flagcxDevWaitSignal(devCommPtr, sig, expectedSig, kCompletionBits,     \
                            contextId, coopKind,                               \
                            flagcxDeviceMemoryOrderAcquire);                   \
      if (FLAGCX_THREAD_IDX_X == 0) {                                          \
        uint64_t sv =                                                          \
            flagcxDevReadSignal(devCommPtr, sig, kCompletionBits, contextId,   \
                                flagcxDeviceMemoryOrderAcquire);               \
        if (sv != expectedSig)                                                 \
          ok = false;                                                          \
      }                                                                        \
      flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                      \
    }                                                                          \
  } while (0)

  // THREAD: three put variants × two teams (slots 0-5)
  S23_INTER_COMBO(0, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_PUT_LCTR_INC);
  S23_INTER_COMBO(1, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_PUT_LCTR_INC);
  S23_INTER_COMBO(2, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_THREAD,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC);
  S23_INTER_COMBO(3, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC);
  S23_INTER_COMBO(4, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_THREAD,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC);
  S23_INTER_COMBO(5, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC);

  // WARP: three put variants × two teams (slots 6-11)
  S23_INTER_COMBO(6, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_PUT_LCTR_INC);
  S23_INTER_COMBO(7, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_PUT_LCTR_INC);
  S23_INTER_COMBO(8, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_WARP,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC);
  S23_INTER_COMBO(9, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC);
  S23_INTER_COMBO(10, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_WARP,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC);
  S23_INTER_COMBO(11, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC);

  // BLOCK: three put variants × two teams (slots 12-17)
  S23_INTER_COMBO(12, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_PUT_LCTR_INC);
  S23_INTER_COMBO(13, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_PUT_LCTR_INC);
  S23_INTER_COMBO(14, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_BLOCK,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC);
  S23_INTER_COMBO(15, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_INC_LCTR_INC);
  S23_INTER_COMBO(16, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_BLOCK,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC);
  S23_INTER_COMBO(17, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK,
                  FLAGCX_UNIFIED_IR_PUT_RSIG_ADD_LCTR_INC);

#undef S23_INTER_COMBO

  // Drain this CTA before the host validates and reuses the payload.
  flagcxDevFlush(devCommPtr, contextId, FLAGCX_COOP_BLOCK,
                 flagcxDeviceMemoryOrderRelaxed);

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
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

// ---------------------------------------------------------------------------
// S24: flagcxDevPutValue_RSigInc + flagcxDevPutValue_RSigAdd — INTER + WORLD
// 12 combos: 3 coop kinds × 2 remote-signal variants × 2 teams.
// slot = (coopIdx * 2 + signalVariant) * 2 + teamIdx.
// Per combo:
//   ResetSignal(slot) → assert ReadSignal==0
//   signalVariant==0: PutValue_RSigInc (expected=1)
//   signalVariant==1: PutValue_RSigAdd(value=3) (expected=3)
//   WaitSignal(slot, expected) → assert ReadSignal==expected
// result[0] = 1 iff all assertions pass.
// Buffer layout: each combo writes 1 uint64_t at slot offset.
// ---------------------------------------------------------------------------
__global__ void
kernelDevPutValueRSigInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                 const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                 int *result, size_t /*bytes*/, unsigned skew) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int nNodes = nRanks / intraSize;
  int nodeIdx = worldRank / intraSize;

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  bool ok = true;

#define S24_INTER_COMBO(slot, teamKind, peer, coopKind, signalVariant)         \
  do {                                                                         \
    uint64_t expected = (signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC        \
                            ? (uint64_t)1                                      \
                            : (uint64_t)3;                                     \
    if (FLAGCX_THREAD_IDX_X == 0)                                              \
      flagcxDevResetSignal(                                                    \
          devCommPtr, contextId,                                               \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)));         \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != 0)                                                              \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,          \
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,     \
                         flagcxDeviceScopeSystem);                             \
    if (flagcxUnifiedIrTestCoopActive(coopKind)) {                             \
      size_t off = (myBlockIdx * 12 + (slot)) * sizeof(uint64_t);              \
      uint64_t val = (uint64_t)(worldRank * 100 + myBlockIdx * 12 + (slot));   \
      if ((signalVariant) == FLAGCX_UNIFIED_IR_SIGNAL_INC)                     \
        flagcxDevPutValue_RSigInc(                                             \
            devCommPtr, dstMemPtr, off, val, teamKind, peer, contextId,        \
            coopKind, flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease, \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)));       \
      else                                                                     \
        flagcxDevPutValue_RSigAdd(                                             \
            devCommPtr, dstMemPtr, off, val, teamKind, peer, contextId,        \
            coopKind, flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease, \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),        \
            (uint64_t)3);                                                      \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (flagcxUnifiedIrTestCoopActive(coopKind))                               \
      flagcxDevWaitSignal(                                                     \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          expected, kCompletionBits, contextId, coopKind,                      \
          flagcxDeviceMemoryOrderAcquire);                                     \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != expected)                                                       \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
  } while (0)

  // THREAD: two remote-signal variants × two teams (slots 0-3)
  S24_INTER_COMBO(0, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S24_INTER_COMBO(1, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S24_INTER_COMBO(2, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S24_INTER_COMBO(3, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

  // WARP: two remote-signal variants × two teams (slots 4-7)
  S24_INTER_COMBO(4, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S24_INTER_COMBO(5, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S24_INTER_COMBO(6, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S24_INTER_COMBO(7, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

  // BLOCK: two remote-signal variants × two teams (slots 8-11)
  S24_INTER_COMBO(8, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S24_INTER_COMBO(9, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_INC);
  S24_INTER_COMBO(10, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD);
  S24_INTER_COMBO(11, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK, FLAGCX_UNIFIED_IR_SIGNAL_ADD);

#undef S24_INTER_COMBO

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
}

void launchKernelDevPutValueRSigInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew) {
  kernelDevPutValueRSigInterWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, dstMemPtr, devResult, bytes, skew);
}

// ---------------------------------------------------------------------------
// S25: flagcxDevIncreaseSignalShadow + flagcxDevWaitSignalMeetShadow +
//      flagcxDevFlush — INTER + WORLD teams
// 6 combos: 3 coop kinds × 2 teams (INTER, WORLD), slot = combo.
// Per combo:
//   ResetSignal(slot) → assert ReadSignal==0
//   IncreaseSignalShadow(slot, increment=5)
//   SignalInc(peer=next, slot) → repeat 5 times
//   WaitSignalMeetShadow(slot) → assert ReadSignal==5
//   Flush(contextId)
// result[0] = 1 iff all assertions pass.
// ---------------------------------------------------------------------------
__global__ void kernelDevSignalShadowFlushInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *result, unsigned skew) {
  const flagcxDevComm *comm = (const flagcxDevComm *)devCommPtr;
  int worldRank = flagcxDevCommGetRank(devCommPtr);
  int nRanks = flagcxDevCommGetSize(devCommPtr);
  int intraSize = flagcxDevCommGetIntraSize(devCommPtr);
  int nNodes = nRanks / intraSize;
  int nodeIdx = worldRank / intraSize;

  int myBlockIdx = FLAGCX_BLOCK_IDX_X;
  int nContexts = comm->getContextCount();
  flagcxDevContext_t contextId = nContexts > 0 ? myBlockIdx % nContexts : 0;

  flagcxTestSignalDelay(worldRank, myBlockIdx, skew);
  bool ok = true;

#define S25_INTER_COMBO(slot, teamKind, peer, coopKind)                        \
  do {                                                                         \
    if (FLAGCX_THREAD_IDX_X == 0)                                              \
      flagcxDevResetSignal(                                                    \
          devCommPtr, contextId,                                               \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)));         \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != 0)                                                              \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    flagcxDevBarrierSync(devCommPtr, teamKind, myBlockIdx, contextId,          \
                         FLAGCX_COOP_BLOCK, flagcxDeviceMemoryOrderAcqRel,     \
                         flagcxDeviceScopeSystem);                             \
    /* Increase shadow by 5 */                                                 \
    if (FLAGCX_THREAD_IDX_X == 0)                                              \
      flagcxDevIncreaseSignalShadow(                                           \
          devCommPtr, contextId,                                               \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          (uint64_t)5);                                                        \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    /* Signal 5 times to meet shadow */                                        \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      for (int i = 0; i < 5; i++)                                              \
        flagcxDevSignalInc(                                                    \
            devCommPtr, teamKind, peer,                                        \
            (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),        \
            contextId, FLAGCX_COOP_THREAD, flagcxDeviceScopeSystem);           \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    /* Wait for shadow to be met */                                            \
    if (flagcxUnifiedIrTestCoopActive(coopKind))                               \
      flagcxDevWaitSignalMeetShadow(                                           \
          devCommPtr, contextId,                                               \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, coopKind, flagcxDeviceMemoryOrderAcquire);          \
    if (FLAGCX_THREAD_IDX_X == 0) {                                            \
      uint64_t v = flagcxDevReadSignal(                                        \
          devCommPtr,                                                          \
          (flagcxDevSignal_t)unifiedCompletionId(myBlockIdx, (slot)),          \
          kCompletionBits, contextId, flagcxDeviceMemoryOrderAcquire);         \
      if (v != 5)                                                              \
        ok = false;                                                            \
    }                                                                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
    /* Flush */                                                                \
    if (flagcxUnifiedIrTestCoopActive(coopKind))                               \
      flagcxDevFlush(devCommPtr, contextId, coopKind,                          \
                     flagcxDeviceMemoryOrderAcquire);                          \
    flagcxCoopSyncS(FLAGCX_COOP_BLOCK);                                        \
  } while (0)

  // combo 0: THREAD + INTER
  S25_INTER_COMBO(0, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_THREAD);
  // combo 1: THREAD + WORLD
  S25_INTER_COMBO(1, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_THREAD);
  // combo 2: WARP + INTER
  S25_INTER_COMBO(2, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_WARP);
  // combo 3: WARP + WORLD
  S25_INTER_COMBO(3, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_WARP);
  // combo 4: BLOCK + INTER
  S25_INTER_COMBO(4, FLAGCX_TEAM_INTER, (nodeIdx + 1) % nNodes,
                  FLAGCX_COOP_BLOCK);
  // combo 5: BLOCK + WORLD
  S25_INTER_COMBO(5, FLAGCX_TEAM_WORLD, (worldRank + 1) % nRanks,
                  FLAGCX_COOP_BLOCK);

#undef S25_INTER_COMBO

  if (FLAGCX_THREAD_IDX_X == 0)
    result[myBlockIdx] = ok ? 1 : 0;
}

void launchKernelDevSignalShadowFlushInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResult,
    flagcxStream_t stream, unsigned skew) {
  kernelDevSignalShadowFlushInterWorldS<<<4, 128, 0, stream->base>>>(
      devCommPtr, devResult, skew);
}

// ---------------------------------------------------------------------------
// Host-callable IR launcher bridges (CoreX address-space ABI)
//
// Every launchKernel*S declaration in test/kernel/include/device_ir.h takes at
// least one `const void FLAGCX_IR_GLOBAL_PTR *` parameter. In this translation
// unit FLAGCX_ILUVATAR_DEVICE_COMPILE is defined, so that qualifier expands to
// address_space(1) and each launcher's mangled name carries AS1.
//
// The T3/T4 programs (test/unittest/device_api/test_device_ir_*.cpp) are
// compiled by the host compiler, which never defines the device-pass marker and
// therefore sees a generic `const void *`. Same function name with a different
// parameter type means a different mangled name, so those direct calls resolve
// to nothing and the link fails with 45 "undefined reference to launchKernel*S".
//
// Give each launcher a generic-pointer overload in this file, where the AS1
// spelling is legal. Overload resolution keeps the two apart: there is no
// address_space(1) <-> generic conversion (see device_utils.h), so a host call
// binds to the plain overload while the bridge's explicitly cast call binds to
// the AS1 one. The AS1 IR surface and every shared test source stay untouched.
// ---------------------------------------------------------------------------

void launchKernelCommQueriesS(const void *devCommPtr, int *devResults, flagcxStream_t stream) {
  launchKernelCommQueriesS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, devResults, stream);
}
void launchKernelCoopGroupsS(const void *devCommPtr, int *devResults, flagcxStream_t stream) {
  launchKernelCoopGroupsS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, devResults, stream);
}
void launchKernelTeamQueriesS(const void *devCommPtr, int *devResults, flagcxStream_t stream) {
  launchKernelTeamQueriesS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, devResults, stream);
}
void launchKernelLocalPointerS(const void *devMemPtr, void *rawBuff, int *devResults, flagcxStream_t stream) {
  launchKernelLocalPointerS((const void FLAGCX_IR_GLOBAL_PTR *)devMemPtr, rawBuff, devResults, stream);
}
void launchKernelIntraPointerS(const void *devCommPtr, const void *devMemPtr, float *devOutput, int count, flagcxStream_t stream) {
  launchKernelIntraPointerS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)devMemPtr, devOutput, count, stream);
}
void launchKernelPeerPointerS(const void *devCommPtr, const void *devMemPtr, float *devOutput, int count, flagcxStream_t stream) {
  launchKernelPeerPointerS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)devMemPtr, devOutput, count, stream);
}
void launchKernelIntraBarrierSyncS(const void *devCommPtr, const void *devMemPtr, float *buffer, float *output, int N, flagcxStream_t stream) {
  launchKernelIntraBarrierSyncS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)devMemPtr, buffer, output, N, stream);
}
void launchKernelIntraBarrierArriveWaitS(const void *devCommPtr, const void *devMemPtr, float *buffer, float *output, int N, flagcxStream_t stream) {
  launchKernelIntraBarrierArriveWaitS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)devMemPtr, buffer, output, N, stream);
}
void launchKernelIntraAllReduceS(const void *devCommPtr, const void *devMemPtr, float *buffer, int count, flagcxStream_t stream) {
  launchKernelIntraAllReduceS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)devMemPtr, buffer, count, stream);
}
void launchKernelNetGetFromCommS(const void *devCommPtr, int *devResults, flagcxStream_t stream) {
  launchKernelNetGetFromCommS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, devResults, stream);
}
void launchKernelNetResetS(const void *devCommPtr, int *devResults, flagcxStream_t stream) {
  launchKernelNetResetS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, devResults, stream);
}
void launchKernelNetPutSignalIncS(const void *devCommPtr, const void *sendMemPtr, const void *recvMemPtr, size_t countPerPeer, flagcxStream_t stream) {
  launchKernelNetPutSignalIncS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)sendMemPtr, (const void FLAGCX_IR_GLOBAL_PTR *)recvMemPtr, countPerPeer, stream);
}
void launchKernelNetPutSignalAddS(const void *devCommPtr, const void *sendMemPtr, const void *recvMemPtr, size_t countPerPeer, flagcxStream_t stream) {
  launchKernelNetPutSignalAddS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)sendMemPtr, (const void FLAGCX_IR_GLOBAL_PTR *)recvMemPtr, countPerPeer, stream);
}
void launchKernelNetCounterPipelineS(const void *devCommPtr,
                                     const void *sendMemPtr,
                                     const void *recvMemPtr,
                                     size_t countPerPeer, flagcxStream_t stream,
                                     uint64_t *results) {
  launchKernelNetCounterPipelineS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr,
                                  (const void FLAGCX_IR_GLOBAL_PTR *)sendMemPtr,
                                  (const void FLAGCX_IR_GLOBAL_PTR *)recvMemPtr,
                                  countPerPeer, stream, results);
}
void launchKernelNetFlushDecoupleS(const void *devCommPtr, const void *sendMemPtr, const void *recvMemPtr, size_t countPerPeer, flagcxStream_t stream) {
  launchKernelNetFlushDecoupleS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)sendMemPtr, (const void FLAGCX_IR_GLOBAL_PTR *)recvMemPtr, countPerPeer, stream);
}
void launchKernelNetPutValueS(const void *devCommPtr, const void *recvMemPtr, size_t putValBase, flagcxStream_t stream) {
  launchKernelNetPutValueS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)recvMemPtr, putValBase, stream);
}
void launchKernelNetSignalS(const void *devCommPtr, flagcxStream_t stream) {
  launchKernelNetSignalS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, stream);
}
void launchKernelNetWaitSignalFlushS(const void *devCommPtr,
                                     flagcxStream_t stream, uint64_t *results,
                                     unsigned skew) {
  launchKernelNetWaitSignalFlushS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr,
                                  stream, results, skew);
}
void launchKernelInterBarrierS(const void *devCommPtr, int *devResults, int nIters, flagcxStream_t stream) {
  launchKernelInterBarrierS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, devResults, nIters, stream);
}
void launchKernelWorldBarrierS(const void *devCommPtr, flagcxStream_t stream) {
  launchKernelWorldBarrierS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, stream);
}
void launchKernelNetOneSidedAlltoAllS(const void *devCommPtr, const void *sendMemPtr, const void *recvMemPtr, size_t countPerPeer, flagcxStream_t stream) {
  launchKernelNetOneSidedAlltoAllS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)sendMemPtr, (const void FLAGCX_IR_GLOBAL_PTR *)recvMemPtr, countPerPeer, stream);
}
void launchKernelDevPutIntraWorldS(const void *devCommPtr, const void *dstMemPtr, const void *srcMemPtr, int *devResult, size_t bytes, flagcxStream_t stream) {
  launchKernelDevPutIntraWorldS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)dstMemPtr, (const void FLAGCX_IR_GLOBAL_PTR *)srcMemPtr, devResult, bytes, stream);
}
void launchKernelDevGetIntraWorldS(const void *devCommPtr, const void *remoteMemPtr, const void *localMemPtr, int *devResult, size_t bytes, flagcxStream_t stream) {
  launchKernelDevGetIntraWorldS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)remoteMemPtr, (const void FLAGCX_IR_GLOBAL_PTR *)localMemPtr, devResult, bytes, stream);
}
void launchKernelDevPutSignalWaitIntraWorldS(
    const void *devCommPtr, const void *dstMemPtr, const void *srcMemPtr,
    int *devResult, size_t bytes, flagcxStream_t stream, unsigned skew,
    int selectedVariant) {
  launchKernelDevPutSignalWaitIntraWorldS(
      (const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr,
      (const void FLAGCX_IR_GLOBAL_PTR *)dstMemPtr,
      (const void FLAGCX_IR_GLOBAL_PTR *)srcMemPtr, devResult, bytes, stream,
      skew, selectedVariant);
}
void launchKernelDevBarrierIntraWorldS(const void *devCommPtr, int *devResult, flagcxStream_t stream) {
  launchKernelDevBarrierIntraWorldS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, devResult, stream);
}
void launchKernelDevPutInterWorldS(const void *devCommPtr, const void *dstMemPtr, const void *srcMemPtr, int *devResult, size_t bytes, flagcxStream_t stream) {
  launchKernelDevPutInterWorldS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)dstMemPtr, (const void FLAGCX_IR_GLOBAL_PTR *)srcMemPtr, devResult, bytes, stream);
}
void launchKernelDevGetInterWorldS(const void *devCommPtr, const void *remoteMemPtr, const void *localMemPtr, int *devResult, size_t bytes, flagcxStream_t stream) {
  launchKernelDevGetInterWorldS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)remoteMemPtr, (const void FLAGCX_IR_GLOBAL_PTR *)localMemPtr, devResult, bytes, stream);
}
void launchKernelDevPutSignalWaitInterWorldS(
    const void *devCommPtr, const void *dstMemPtr, const void *srcMemPtr,
    int *devResult, size_t bytes, flagcxStream_t stream, unsigned skew,
    int selectedVariant) {
  launchKernelDevPutSignalWaitInterWorldS(
      (const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr,
      (const void FLAGCX_IR_GLOBAL_PTR *)dstMemPtr,
      (const void FLAGCX_IR_GLOBAL_PTR *)srcMemPtr, devResult, bytes, stream,
      skew, selectedVariant);
}
void launchKernelDevBarrierInterWorldS(const void *devCommPtr, int *devResult, flagcxStream_t stream) {
  launchKernelDevBarrierInterWorldS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, devResult, stream);
}
void launchKernelDevPutRSigIntraWorldS(const void *devCommPtr,
                                       const void *dstMemPtr,
                                       const void *srcMemPtr, int *devResult,
                                       size_t bytes, flagcxStream_t stream,
                                       unsigned skew, int selectedVariant) {
  launchKernelDevPutRSigIntraWorldS(
      (const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr,
      (const void FLAGCX_IR_GLOBAL_PTR *)dstMemPtr,
      (const void FLAGCX_IR_GLOBAL_PTR *)srcMemPtr, devResult, bytes, stream,
      skew, selectedVariant);
}
void launchKernelDevPutRSigInterWorldS(const void *devCommPtr,
                                       const void *dstMemPtr,
                                       const void *srcMemPtr, int *devResult,
                                       size_t bytes, flagcxStream_t stream,
                                       unsigned skew, int selectedVariant) {
  launchKernelDevPutRSigInterWorldS(
      (const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr,
      (const void FLAGCX_IR_GLOBAL_PTR *)dstMemPtr,
      (const void FLAGCX_IR_GLOBAL_PTR *)srcMemPtr, devResult, bytes, stream,
      skew, selectedVariant);
}
void launchKernelDevPutValueIntraWorldS(const void *devCommPtr, const void *dstMemPtr, int *devResult, size_t bytes, flagcxStream_t stream) {
  launchKernelDevPutValueIntraWorldS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)dstMemPtr, devResult, bytes, stream);
}
void launchKernelDevPutValueInterWorldS(const void *devCommPtr, const void *dstMemPtr, int *devResult, size_t bytes, flagcxStream_t stream) {
  launchKernelDevPutValueInterWorldS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)dstMemPtr, devResult, bytes, stream);
}
void launchKernelDevPutValueRSigIntraWorldS(const void *devCommPtr,
                                            const void *dstMemPtr,
                                            int *devResult, size_t bytes,
                                            flagcxStream_t stream,
                                            unsigned skew) {
  launchKernelDevPutValueRSigIntraWorldS(
      (const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr,
      (const void FLAGCX_IR_GLOBAL_PTR *)dstMemPtr, devResult, bytes, stream,
      skew);
}
void launchKernelDevPutValueRSigInterWorldS(const void *devCommPtr,
                                            const void *dstMemPtr,
                                            int *devResult, size_t bytes,
                                            flagcxStream_t stream,
                                            unsigned skew) {
  launchKernelDevPutValueRSigInterWorldS(
      (const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr,
      (const void FLAGCX_IR_GLOBAL_PTR *)dstMemPtr, devResult, bytes, stream,
      skew);
}
void launchKernelDevPutCounterIntraWorldS(const void *devCommPtr,
                                          const void *dstMemPtr,
                                          const void *srcMemPtr, int *devResult,
                                          size_t bytes, flagcxStream_t stream,
                                          unsigned skew, int selectedVariant) {
  launchKernelDevPutCounterIntraWorldS(
      (const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr,
      (const void FLAGCX_IR_GLOBAL_PTR *)dstMemPtr,
      (const void FLAGCX_IR_GLOBAL_PTR *)srcMemPtr, devResult, bytes, stream,
      skew, selectedVariant);
}
void launchKernelDevPutCounterInterWorldS(const void *devCommPtr,
                                          const void *dstMemPtr,
                                          const void *srcMemPtr, int *devResult,
                                          size_t bytes, flagcxStream_t stream,
                                          unsigned skew, int selectedVariant) {
  launchKernelDevPutCounterInterWorldS(
      (const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr,
      (const void FLAGCX_IR_GLOBAL_PTR *)dstMemPtr,
      (const void FLAGCX_IR_GLOBAL_PTR *)srcMemPtr, devResult, bytes, stream,
      skew, selectedVariant);
}
void launchKernelDevSignalStandaloneIntraWorldS(const void *devCommPtr,
                                                int *devResult,
                                                flagcxStream_t stream,
                                                unsigned skew) {
  launchKernelDevSignalStandaloneIntraWorldS(
      (const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, devResult, stream, skew);
}
void launchKernelDevSignalStandaloneInterWorldS(const void *devCommPtr,
                                                int *devResult,
                                                flagcxStream_t stream,
                                                unsigned skew) {
  launchKernelDevSignalStandaloneInterWorldS(
      (const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, devResult, stream, skew);
}
void launchKernelDevSignalShadowFlushIntraWorldS(const void *devCommPtr,
                                                 int *devResult,
                                                 flagcxStream_t stream,
                                                 unsigned skew) {
  launchKernelDevSignalShadowFlushIntraWorldS(
      (const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, devResult, stream, skew);
}
void launchKernelDevSignalShadowFlushInterWorldS(const void *devCommPtr,
                                                 int *devResult,
                                                 flagcxStream_t stream,
                                                 unsigned skew) {
  launchKernelDevSignalShadowFlushInterWorldS(
      (const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, devResult, stream, skew);
}
void launchKernelDevBarrierArriveWaitIntraWorldS(const void *devCommPtr, int *devResult, flagcxStream_t stream) {
  launchKernelDevBarrierArriveWaitIntraWorldS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, devResult, stream);
}
void launchKernelDevBarrierArriveWaitInterWorldS(const void *devCommPtr, int *devResult, flagcxStream_t stream) {
  launchKernelDevBarrierArriveWaitInterWorldS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, devResult, stream);
}
void launchKernelDevTeamResolutionIntraWorldS(const void *devCommPtr, const void *dstMemPtr, const void *srcMemPtr, int *devResult, flagcxStream_t stream) {
  launchKernelDevTeamResolutionIntraWorldS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)dstMemPtr, (const void FLAGCX_IR_GLOBAL_PTR *)srcMemPtr, devResult, stream);
}
void launchKernelDevTeamResolutionInterWorldS(const void *devCommPtr, const void *dstMemPtr, const void *srcMemPtr, int *devResult, flagcxStream_t stream) {
  launchKernelDevTeamResolutionInterWorldS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, (const void FLAGCX_IR_GLOBAL_PTR *)dstMemPtr, (const void FLAGCX_IR_GLOBAL_PTR *)srcMemPtr, devResult, stream);
}

void launchKernelNetGetS(const void *devCommPtr, const void *sendMemPtr,
                         const void *recvMemPtr, size_t countPerPeer,
                         flagcxStream_t stream) {
  launchKernelNetGetS((const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr,
                      (const void FLAGCX_IR_GLOBAL_PTR *)sendMemPtr,
                      (const void FLAGCX_IR_GLOBAL_PTR *)recvMemPtr,
                      countPerPeer, stream);
}
void launchKernelNetWaitSignalMeetShadowS(const void *devCommPtr,
                                          flagcxStream_t stream) {
  launchKernelNetWaitSignalMeetShadowS(
      (const void FLAGCX_IR_GLOBAL_PTR *)devCommPtr, stream);
}

__global__ void
kernelSignalTestContextCountS(const void FLAGCX_IR_GLOBAL_PTR *ptr,
                              int *result) {
  if (FLAGCX_BLOCK_IDX_X == 0 && FLAGCX_THREAD_IDX_X == 0)
    result[0] = ((const flagcxDevComm *)ptr)->getContextCount();
}
void launchKernelSignalTestContextCountS(const void FLAGCX_IR_GLOBAL_PTR *ptr,
                                         int *result, flagcxStream_t stream) {
  kernelSignalTestContextCountS<<<kFlagcxTestUnifiedCtas, 128, 0,
                                  stream->base>>>(ptr, result);
}
void launchKernelSignalTestContextCountS(const void *ptr, int *result,
                                         flagcxStream_t stream) {
  launchKernelSignalTestContextCountS((const void FLAGCX_IR_GLOBAL_PTR *)ptr,
                                      result, stream);
}

#define FLAGCX_TEST_FLUSH_IR
#include "flush_completion_kernel.h"
