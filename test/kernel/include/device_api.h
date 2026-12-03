/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Test-only Device API kernel declarations.
 * These kernels are compiled from device_api.cu in test/kernel/[platform]/
 * NOT part of libflagcx.so.
 ************************************************************************/

#ifndef TEST_KERNEL_DEVICE_API_H_
#define TEST_KERNEL_DEVICE_API_H_

#include "device_signal_test_layout.h"
#include "flagcx_kernel.h"

// Intra-node AllReduce using FlagCX Device API.
#if defined(USE_ENFLAME_ADAPTOR)
flagcxResult_t
launchKernelIntraAllReduce(flagcxDevMem_t devMem, flagcxDevMem_t helperMem,
                           size_t count, flagcxDataType_t datatype,
                           flagcxDevComm_t devComm, flagcxStream_t stream);
#else
flagcxResult_t launchKernelIntraAllReduce(flagcxDevMem_t devMem, size_t count,
                                          flagcxDataType_t datatype,
                                          flagcxDevComm_t devComm,
                                          flagcxStream_t stream);
#endif

// Inter-node one-sided AlltoAll (put + waitSignal + flush).
flagcxResult_t
launchKernelNetOneSidedAlltoAll(flagcxDevMem_t sendMem, flagcxDevMem_t recvMem,
                                size_t count, flagcxDataType_t datatype,
                                flagcxDevComm_t devComm, flagcxStream_t stream);

// Inter-node two-sided AlltoAll (send/recv + term/wait via FIFO).
flagcxResult_t
launchKernelNetTwoSidedAlltoAll(flagcxDevMem_t sendMem, flagcxDevMem_t recvMem,
                                size_t count, flagcxDataType_t datatype,
                                flagcxDevComm_t devComm, flagcxStream_t stream);

// Inter-node Device API test kernels.
flagcxResult_t launchKernelNetPutSignalInc(flagcxDevMem_t sendMem,
                                           flagcxDevMem_t recvMem, size_t count,
                                           flagcxDataType_t datatype,
                                           flagcxDevComm_t devComm,
                                           flagcxStream_t stream);

flagcxResult_t launchKernelNetPutSignalAdd(flagcxDevMem_t sendMem,
                                           flagcxDevMem_t recvMem, size_t count,
                                           flagcxDataType_t datatype,
                                           flagcxDevComm_t devComm,
                                           flagcxStream_t stream);

// Multiple kernel-proxy contexts issue data followed by a standalone release.
flagcxResult_t launchKernelNetMultiContextPutRelease(
    flagcxDevMem_t sendMem, flagcxDevMem_t recvMem, size_t count,
    flagcxDataType_t datatype, flagcxDevComm_t devComm, flagcxStream_t stream);

flagcxResult_t
launchKernelNetCounterPipeline(flagcxDevMem_t sendMem, flagcxDevMem_t recvMem,
                               size_t count, flagcxDataType_t datatype,
                               flagcxDevComm_t devComm, flagcxStream_t stream,
                               uint64_t *resultBuf);

flagcxResult_t launchKernelNetPutValue(flagcxDevMem_t recvMem,
                                       flagcxDevComm_t devComm,
                                       flagcxStream_t stream,
                                       size_t putValBase);

flagcxResult_t launchKernelNetSignal(flagcxDevComm_t devComm,
                                     flagcxStream_t stream);

flagcxResult_t
launchKernelNetFlushDecouple(flagcxDevMem_t sendMem, flagcxDevMem_t recvMem,
                             size_t count, flagcxDataType_t datatype,
                             flagcxDevComm_t devComm, flagcxStream_t stream);

flagcxResult_t launchKernelNetFollowShadow(flagcxDevComm_t devComm,
                                           flagcxStream_t stream);

flagcxResult_t launchKernelNetMeetShadow(flagcxDevComm_t devComm,
                                         flagcxStream_t stream);

// Ascend-only checked variants: the kernel reports the post-reset slot value
// and the wait outputs to `results` so the host oracle can reject a wait that
// a stale completion satisfied.
flagcxResult_t launchKernelNetFollowShadowChecked(flagcxDevComm_t devComm,
                                                  flagcxStream_t stream,
                                                  uint64_t *results);

flagcxResult_t launchKernelNetMeetShadowChecked(flagcxDevComm_t devComm,
                                                flagcxStream_t stream,
                                                uint64_t *results);

flagcxResult_t launchKernelNetReset(flagcxDevComm_t devComm,
                                    flagcxStream_t stream, uint64_t *resultBuf);

flagcxResult_t launchKernelNetGet(flagcxDevMem_t sendMem,
                                  flagcxDevMem_t recvMem, size_t count,
                                  flagcxDataType_t datatype,
                                  flagcxDevComm_t devComm,
                                  flagcxStream_t stream);

// =========================================================================
// Intra-node Device API test kernels (test_device_api_intra)
// =========================================================================

// K1: Local Pointer — verify flagcxGetLocalPointer returns rawPtr
// results[0] = (localPtr == rawPtr) ? 1 : 0
flagcxResult_t launchKernelLocalPointer(flagcxDevMem_t devMem, void *rawPtr,
                                        int *results, flagcxStream_t stream);

// K2: Intra Pointer — read peer's buffer via flagcxGetIntraPointer
// Writes peer's data into output buffer
#if defined(USE_ENFLAME_ADAPTOR)
flagcxResult_t launchKernelIntraPointer(flagcxDevMem_t devMem,
                                        flagcxDevMem_t helperMem,
                                        flagcxDevComm_t devComm, float *output,
                                        size_t count, flagcxStream_t stream);
#else
flagcxResult_t launchKernelIntraPointer(flagcxDevMem_t devMem,
                                        flagcxDevComm_t devComm, float *output,
                                        size_t count, flagcxStream_t stream);
#endif

// K3: Peer Pointer (team) — read peer via flagcxGetPeerPointer(mem, off, team,
// peer)
#if defined(USE_ENFLAME_ADAPTOR)
flagcxResult_t launchKernelPeerPointer(flagcxDevMem_t devMem,
                                       flagcxDevMem_t helperMem,
                                       flagcxDevComm_t devComm, float *output,
                                       size_t count, flagcxStream_t stream);
#else
flagcxResult_t launchKernelPeerPointer(flagcxDevMem_t devMem,
                                       flagcxDevComm_t devComm, float *output,
                                       size_t count, flagcxStream_t stream);
#endif

// K5r/K6r: read-only peer pointers.  The kernel reads the peer's bytes through
// the Window's GM-typed accessors with ReadOnly, and checks that the same
// entry points reject WriteOnly/ReadWrite.
// results[0] = intra read pass, results[1] = team read pass,
// results[2] = WriteOnly/ReadWrite rejected.
flagcxResult_t launchKernelPeerAccessReadOnly(flagcxDevMem_t devMem,
                                              flagcxDevComm_t devComm,
                                              int *results, size_t count,
                                              flagcxStream_t stream);

// K5: Intra Barrier Sync — write local, barrier, read peer
#if defined(USE_ENFLAME_ADAPTOR)
flagcxResult_t launchKernelIntraBarrierSync(flagcxDevMem_t devMem,
                                            flagcxDevMem_t helperMem,
                                            flagcxDevComm_t devComm,
                                            float *output, size_t count,
                                            flagcxStream_t stream);
#else
flagcxResult_t launchKernelIntraBarrierSync(flagcxDevMem_t devMem,
                                            flagcxDevComm_t devComm,
                                            float *output, size_t count,
                                            flagcxStream_t stream);
#endif

// K6: Intra Barrier Arrive/Wait — write local, arrive, wait, read peer
#if defined(USE_ENFLAME_ADAPTOR)
flagcxResult_t launchKernelIntraBarrierArriveWait(flagcxDevMem_t devMem,
                                                  flagcxDevMem_t helperMem,
                                                  flagcxDevComm_t devComm,
                                                  float *output, size_t count,
                                                  flagcxStream_t stream);
#else
flagcxResult_t launchKernelIntraBarrierArriveWait(flagcxDevMem_t devMem,
                                                  flagcxDevComm_t devComm,
                                                  float *output, size_t count,
                                                  flagcxStream_t stream);
#endif

// K7: SymPtr — test flagcxSymPtr<float> localPtr/intraPtr + arithmetic
// results[0] = all checks pass ? 1 : 0
flagcxResult_t launchKernelIntraSymPtr(flagcxDevMem_t devMem,
                                       flagcxDevComm_t devComm, int *results,
                                       flagcxStream_t stream);

// K9: DevMem & Comm Queries — hasWindow, getIntraRank/Size, getRank/Size
// results[0..5] = hasWindow, intraRank, intraSize, rank, size, hasPeerPtrs
flagcxResult_t launchKernelCommQueries(flagcxDevMem_t devMem,
                                       flagcxDevComm_t devComm, int *results,
                                       flagcxStream_t stream);

// K10: Coop Groups — test all coop types threadRank/size/sync
// results[0..N] = pass/fail for each coop type
flagcxResult_t launchKernelCoopGroups(int *results, flagcxStream_t stream);

// K11: Team — flagcxTeamIntra, RankToWorld, RankToIntra, RankIsMember
// results[0..N] = pass/fail for each team query
flagcxResult_t launchKernelTeam(flagcxDevComm_t devComm, int *results,
                                flagcxStream_t stream);

// K12: Intra AllReduce (composite) — end-to-end peer pointer + barrier
// Already declared above as launchKernelIntraAllReduce

// =========================================================================
// Inter-node Device API test kernels (K1/K11/K12/K13)
// =========================================================================

// K1: DevNetGetFromComm — verify flagcxDevNet construction from DevComm
// results[0] = 1 if valid (contextCount > 0), 0 otherwise
// results[1] = intraSize
flagcxResult_t launchKernelNetGetFromComm(flagcxDevComm_t devComm, int *results,
                                          flagcxStream_t stream);

// K11: per-CTA reset/signal/wait/flush. Each CTA writes four uint64_t
// results: reset value, final value, execution marker, observed completed CTAs.
flagcxResult_t launchKernelNetWaitSignalFlush(flagcxDevComm_t devComm,
                                              flagcxStream_t stream,
                                              uint64_t *results, unsigned skew);

// K12: Inter Barrier — inter-node barrier stress test
flagcxResult_t launchKernelInterBarrier(flagcxDevComm_t devComm, int *results,
                                        int nIters, flagcxStream_t stream);

// K13: World Barrier — sync + arrive/wait split
flagcxResult_t launchKernelWorldBarrier(flagcxDevComm_t devComm, int *results,
                                        flagcxStream_t stream);

#endif // TEST_KERNEL_DEVICE_API_H_
