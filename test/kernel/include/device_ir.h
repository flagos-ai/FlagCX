/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Test-only Device IR kernel declarations.
 * These kernels exercise S-suffixed (scalar) IR functions.
 *
 * Intra-node tests (S1–S10) are aligned with device_api_intra K1–K10.
 * Inter-node tests (S1–S15) are aligned with device_api_inter K1–K15.
 *
 * Compiled from device_ir.cu in test/kernel/[platform]/.
 ************************************************************************/

#ifndef TEST_KERNEL_DEVICE_IR_H_
#define TEST_KERNEL_DEVICE_IR_H_

#include <stdint.h>

#include "device_api/flagcx_device_enums.h"
#include "device_signal_test_layout.h"
#include "device_utils.h"
#include "flagcx.h"

// Check the selected backend in each device build without imposing these
// combinations on future backends in the public API.
#if defined(FLAGCX_DEVICE_COMPILE) && FLAGCX_DEVICE_HAS_NET_TRANSPORT
#include "device_api/comm_traits.h"
namespace flagcxTestCompletion {
using M = CompletionMechanism;
using Actual = DeviceAPI::Net::Completion;
using flagcxCompletion::PullSingleWriter;
using flagcxCompletion::PushAtomic;
using flagcxCompletion::PushSingleWriter;
using flagcxCompletion::VendorNotification;

template <class Signal, M Counter, class Arrival>
struct Matches {
  static constexpr bool value =
      std::is_same<Actual::Signal, Signal>::value &&
      Actual::localCounter == Counter &&
      std::is_same<DeviceAPI::BarrierNotification, Arrival>::value;
};

#if defined(FLAGCX_COMM_TRAITS_SHMEM)
#if defined(USE_ASCEND_ADAPTOR)
static_assert(
    Matches<PushSingleWriter, M::SingleWriter, PullSingleWriter>::value,
    "ACLSHMEM pushes signals and pulls barrier tickets");
#elif defined(USE_KUNLUNXIN_ADAPTOR)
static_assert(
    Matches<PushSingleWriter, M::SingleWriter, PushSingleWriter>::value,
    "XSHMEM pushes signal and barrier tickets");
#elif defined(USE_DU_ADAPTOR)
static_assert(Matches<VendorNotification, M::Atomic, PushAtomic>::value,
              "DUSHMEM pushes barrier arrivals with atomic add");
#else
static_assert(Matches<VendorNotification, M::Atomic, VendorNotification>::value,
              "NVSHMEM owns signals and PE barriers");
#endif
#elif defined(FLAGCX_DEVICE_API_VENDOR)
static_assert(Matches<VendorNotification, M::Vendor, VendorNotification>::value,
              "GIN owns completion and the SDK owns barrier delivery");
#else
static_assert(Matches<PushAtomic, M::Atomic, PushAtomic>::value,
              "Default pushes atomic signals and barrier arrivals");
#endif
} // namespace flagcxTestCompletion
#endif

// S21-S22 use the full 12-slot product of cooperation kind, signal variant,
// and team. S23 uses the corresponding 18-slot product with three completion
// variants. Keep the expected sets in test-only code so a platform cannot
// silently turn an unsupported case into a passing one. NVIDIA expects every
// slot. A platform that cannot issue a cross-node THREAD put may opt out of the
// leading THREAD slots without changing public Device API or CommTraits
// contracts.
#define FLAGCX_TEST_UNIFIED_PUT_COOP_ALL_MASK ((uint32_t)0xfff)
#define FLAGCX_TEST_UNIFIED_PUT_COOP_NO_THREAD_MASK ((uint32_t)0xff0)
#define FLAGCX_TEST_UNIFIED_PUT_COUNTER_ALL_MASK ((uint32_t)0x3ffff)
#define FLAGCX_TEST_UNIFIED_PUT_COUNTER_NO_THREAD_MASK ((uint32_t)0x3ffc0)
#define FLAGCX_TEST_UNIFIED_INTRA_PUT_COOP_EXPECTED_MASK                       \
  FLAGCX_TEST_UNIFIED_PUT_COOP_ALL_MASK
#define FLAGCX_TEST_UNIFIED_INTRA_PUT_COUNTER_EXPECTED_MASK                    \
  FLAGCX_TEST_UNIFIED_PUT_COUNTER_ALL_MASK

#if defined(FLAGCX_TEST_NO_REMOTE_THREAD_PUT)
#define FLAGCX_TEST_UNIFIED_INTER_PUT_COOP_EXPECTED_MASK                       \
  FLAGCX_TEST_UNIFIED_PUT_COOP_NO_THREAD_MASK
#define FLAGCX_TEST_UNIFIED_INTER_PUT_COUNTER_EXPECTED_MASK                    \
  FLAGCX_TEST_UNIFIED_PUT_COUNTER_NO_THREAD_MASK
#else
#define FLAGCX_TEST_UNIFIED_INTER_PUT_COOP_EXPECTED_MASK                       \
  FLAGCX_TEST_UNIFIED_PUT_COOP_ALL_MASK
#define FLAGCX_TEST_UNIFIED_INTER_PUT_COUNTER_EXPECTED_MASK                    \
  FLAGCX_TEST_UNIFIED_PUT_COUNTER_ALL_MASK
#endif

// =========================================================================
// Intra-Node Scalar IR kernel launchers (S1–S10)
// =========================================================================

// S1: Comm Queries — rank, size, intraRank, intraSize
void launchKernelCommQueriesS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                              int *devResults, flagcxStream_t stream);

// S2: Coop Groups — block, tile_span, lanes (results[0..2] = pass flags)
void launchKernelCoopGroupsS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                             int *devResults, flagcxStream_t stream);

// S3: Team Queries — writes intraRank, worldRank to results[0..1]
void launchKernelTeamQueriesS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                              int *devResults, flagcxStream_t stream);

// S4: Local Pointer — verifies localPtr == rawBuff
void launchKernelLocalPointerS(const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                               void *rawBuff, int *devResults,
                               flagcxStream_t stream);

// S5: Intra Pointer — reads peer's data via intra pointer
#if defined(USE_ENFLAME_ADAPTOR)
void launchKernelIntraPointerS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                               const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                               const void FLAGCX_IR_GLOBAL_PTR *helperMemPtr,
                               float *devOutput, int count,
                               flagcxStream_t stream);
#else
void launchKernelIntraPointerS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                               const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                               float *devOutput, int count,
                               flagcxStream_t stream);
#endif

// S6: Peer Pointer — team-based peer memory access
#if defined(USE_ENFLAME_ADAPTOR)
void launchKernelPeerPointerS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                              const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                              const void FLAGCX_IR_GLOBAL_PTR *helperMemPtr,
                              float *devOutput, int count,
                              flagcxStream_t stream);
#else
void launchKernelPeerPointerS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                              const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                              float *devOutput, int count,
                              flagcxStream_t stream);
#endif

// S7: Multicast Pointer — NVLS-dependent, commented out
// void launchKernelMulticastPointerS(const void FLAGCX_IR_GLOBAL_PTR
// *devCommPtr,
//                                    const void FLAGCX_IR_GLOBAL_PTR
//                                    *devMemPtr, float *devOutput, int nBlocks,
//                                    int nThreads, flagcxStream_t stream);

// S8: Intra Barrier Sync — write buffer, barrier, read peer
#if defined(USE_ENFLAME_ADAPTOR)
void launchKernelIntraBarrierSyncS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *helperMemPtr, float *buffer, float *output,
    int N, flagcxStream_t stream);
#else
void launchKernelIntraBarrierSyncS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                                   float *buffer, float *output, int N,
                                   flagcxStream_t stream);
#endif

// S9: two full scalar barriers — SyncS(Release) + read + SyncS(Acquire)
#if defined(USE_ENFLAME_ADAPTOR)
void launchKernelIntraBarrierArriveWaitS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *helperMemPtr, float *buffer, float *output,
    int N, flagcxStream_t stream);
#else
void launchKernelIntraBarrierArriveWaitS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *devMemPtr, float *buffer, float *output,
    int N, flagcxStream_t stream);
#endif

// S10: Intra AllReduce — composite using barriers + pointers
#if defined(USE_ENFLAME_ADAPTOR)
void launchKernelIntraAllReduceS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                 const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                                 const void FLAGCX_IR_GLOBAL_PTR *helperMemPtr,
                                 float *buffer, int count,
                                 flagcxStream_t stream);
#else
void launchKernelIntraAllReduceS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                 const void FLAGCX_IR_GLOBAL_PTR *devMemPtr,
                                 float *buffer, int count,
                                 flagcxStream_t stream);
#endif

// =========================================================================
// Inter-Node Transport Tests (S1–S15, aligned with device_api_inter K1–K15)
// =========================================================================

// S1: Transport Handle — verify NetGetFromCommS non-null
void launchKernelNetGetFromCommS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                 int *devResults, flagcxStream_t stream);

// S2: Signal/Counter Reset — read/reset/shadow
void launchKernelNetResetS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                           int *devResults, flagcxStream_t stream);

// S3: Put + SigInc — PutS_RSigInc + WaitSignalS + FlushS
void launchKernelNetPutSignalIncS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                                  size_t countPerPeer, flagcxStream_t stream);

#ifdef USE_NVIDIA_ADAPTOR
// S3b: one independent put+signal+wait+flush chain per transport context.
void launchKernelNetMultiContextPutSignalIncS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr, size_t dataBase,
    int *devResults, flagcxStream_t stream);
#endif

// S4: Put + SigAdd — PutS_RSigAdd + WaitSignalS + FlushS
void launchKernelNetPutSignalAddS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                                  const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                                  size_t countPerPeer, flagcxStream_t stream);

// S5: Put + SigInc + CtrInc — PutS_RSigInc_LCtrInc + WaitSignalS + WaitCounterS
// + FlushS. Four uint64_t results per CTA: counter delta, sent count + 1
// (execution marker), signal delta, expected inbound signal delta.
void launchKernelNetCounterPipelineS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr, size_t countPerPeer,
    flagcxStream_t stream, uint64_t *results);

// S6: Put(None) + Flush + Signal (FlushDecouple) — PutS + FlushS +
// SignalSigIncS + WaitSignalS + FlushS
void launchKernelNetFlushDecoupleS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                                   size_t countPerPeer, flagcxStream_t stream);

// S7: PutValue — PutValueS(None)+Signal then PutValueS_RSigInc (both in one
// kernel)
void launchKernelNetPutValueS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                              const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                              size_t putValBase, flagcxStream_t stream);

// S8: Get — GetS + FlushS
void launchKernelNetGetS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                         const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
                         const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
                         size_t countPerPeer, flagcxStream_t stream);

// S9: Signal — SignalSigIncS + SignalSigAddS + WaitSignalS (both in one kernel)
void launchKernelNetSignalS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                            flagcxStream_t stream);

// S10: Shadow (commented — MeetShadowS)
void launchKernelNetWaitSignalMeetShadowS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, flagcxStream_t stream);

// S11: per-CTA reset/signal/wait/flush; four uint64_t results per CTA
// (reset value, final value, execution marker, observed completed CTAs).
void launchKernelNetWaitSignalFlushS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, flagcxStream_t stream,
    uint64_t *results, unsigned skew);

// S12: Inter Barrier — stress test
void launchKernelInterBarrierS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                               int *devResults, int nIters,
                               flagcxStream_t stream);

// S13: World Barrier — sync
void launchKernelWorldBarrierS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                               int *result, flagcxStream_t stream);

// S14: AlltoAll (one-sided composite) — put + signal + wait + flush + world
// barrier
void launchKernelNetOneSidedAlltoAllS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr, size_t countPerPeer,
    flagcxStream_t stream);

// S15: AlltoAll (two-sided, commented)
// void launchKernelNetTwoSidedS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
// const void FLAGCX_IR_GLOBAL_PTR *sendMemPtr,
//                               const void FLAGCX_IR_GLOBAL_PTR *recvMemPtr,
//                               size_t countPerPeer, flagcxStream_t stream);

// =========================================================================
// Unified One-Sided IR Tests — INTRA Suite (S16–S25)
// Tests INTRA + WORLD teams across THREAD, WARP, and BLOCK coop kinds.
// =========================================================================

// S18: DevPut — INTRA + WORLD
void launchKernelDevPutIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                                   int *devResult, size_t bytes,
                                   flagcxStream_t stream);

// S19: DevGet — INTRA + WORLD
void launchKernelDevGetIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *remoteMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *localMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream);

// S21-S23 launch one variant per call; the host validates before buffer reuse.
// bytes is the total per coop/team payload group, partitioned across four CTAs.
// selectedVariant: 0/1 for S21/S22 and 0/1/2 for S23.
// S21: DevPutSignalWait — INTRA + WORLD
void launchKernelDevPutSignalWaitIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew, int selectedVariant);

// S16 launchers select all four indices (-1) or a single index (0..3).
// DevBarrier — INTRA + WORLD
flagcxResult_t
launchKernelDevBarrierIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                  int *devResult, bool world, int selected,
                                  flagcxStream_t stream);

// S16: DevBarrierArriveWait — INTRA only
flagcxResult_t launchKernelDevBarrierArriveWaitIntraS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResult, int selected,
    flagcxStream_t stream);

// S18: DevPutValue — INTRA + WORLD
void launchKernelDevPutValueIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream);

// S20: DevSignalStandalone — INTRA + WORLD
void launchKernelDevSignalStandaloneIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResult,
    flagcxStream_t stream, unsigned skew = 0);

// S17: DevTeamResolution — INTRA + WORLD
void launchKernelDevTeamResolutionIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult,
    flagcxStream_t stream);

// =========================================================================
// Unified One-Sided IR Tests — INTER Suite (S16–S25)
// Tests INTER + WORLD teams across THREAD, WARP, and BLOCK coop kinds.
// =========================================================================

// S18: DevPut — INTER + WORLD
void launchKernelDevPutInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
                                   const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr,
                                   int *devResult, size_t bytes,
                                   flagcxStream_t stream);

// S19: DevGet — INTER + WORLD
void launchKernelDevGetInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *remoteMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *localMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream);

// S21: DevPutSignalWait — INTER + WORLD
void launchKernelDevPutSignalWaitInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew, int selectedVariant);

// S16: DevBarrier — INTER + WORLD
flagcxResult_t
launchKernelDevBarrierInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
                                  int *devResult, bool world, int selected,
                                  flagcxStream_t stream);

// S18: DevPutValue — INTER + WORLD
void launchKernelDevPutValueInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream);

// S20: DevSignalStandalone — INTER + WORLD
void launchKernelDevSignalStandaloneInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResult,
    flagcxStream_t stream, unsigned skew = 0);

// S17: DevTeamResolution — INTER + WORLD
void launchKernelDevTeamResolutionInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult,
    flagcxStream_t stream);

// =========================================================================
// Unified One-Sided IR Tests — completion variants (S22–S25)
// =========================================================================

// S22: DevPut_RSigInc + DevPut_RSigAdd — INTRA + WORLD
void launchKernelDevPutRSigIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew, int selectedVariant);

// S22: DevPut_RSigInc + DevPut_RSigAdd — INTER + WORLD
void launchKernelDevPutRSigInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew, int selectedVariant);

// S23: DevPut_LCtrInc + DevPut_RSigInc_LCtrInc + DevPut_RSigAdd_LCtrInc — INTRA
// + WORLD
void launchKernelDevPutCounterIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew, int selectedVariant);

// S23: DevPut_LCtrInc + DevPut_RSigInc_LCtrInc + DevPut_RSigAdd_LCtrInc — INTER
// + WORLD
void launchKernelDevPutCounterInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr,
    const void FLAGCX_IR_GLOBAL_PTR *srcMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew, int selectedVariant);

// S24: DevPutValue_RSigInc + DevPutValue_RSigAdd — INTRA + WORLD
void launchKernelDevPutValueRSigIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew = 0);

// S24: DevPutValue_RSigInc + DevPutValue_RSigAdd — INTER + WORLD
void launchKernelDevPutValueRSigInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr,
    const void FLAGCX_IR_GLOBAL_PTR *dstMemPtr, int *devResult, size_t bytes,
    flagcxStream_t stream, unsigned skew = 0);

// S25: DevIncreaseSignalShadow + DevWaitSignalMeetShadow + DevFlush — INTRA +
// WORLD
void launchKernelDevSignalShadowFlushIntraWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResult,
    flagcxStream_t stream, unsigned skew = 0);

// S25: DevIncreaseSignalShadow + DevWaitSignalMeetShadow + DevFlush — INTER +
// WORLD
void launchKernelDevSignalShadowFlushInterWorldS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *devResult,
    flagcxStream_t stream, unsigned skew = 0);

// Test-only query; no public Device API ABI changes.
void launchKernelSignalTestContextCountS(
    const void FLAGCX_IR_GLOBAL_PTR *devCommPtr, int *result,
    flagcxStream_t stream);

#endif // TEST_KERNEL_DEVICE_IR_H_
