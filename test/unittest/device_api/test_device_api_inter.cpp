/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * API correctness test for FlagCX inter-node Device API (Net path).
 *
 * Legacy cases align with device_ir_inter S1–S15.
 *   K1:  DevNetGetFromComm
 *   K2:  Signal/Counter Reset (resetSignal, resetCounter, readSignal, shadow)
 *   K3:  Put + SigInc (putSignalInc)
 *   K4:  Put + SigAdd (putSignalAddDecoupled)
 *   K4b: Multi-context Put + standalone release
 *   K5:  Put + SigInc + CtrInc (CounterPipeline)
 *   K6:  Put(None) + Flush + Signal (PutFlushSignalComposite)
 *   K7:  PutValue
 *   K8:  Get
 *   K9:  Signal (SigInc + SigAdd, standalone)
 *   K10: Shadow (Ascend — FollowShadow + MeetShadow)
 *   K11: WaitSignal + Flush (composite)
 *   K12: Inter Barrier
 *   K13: World Barrier
 *   K14: AlltoAll (one-sided composite)
 *   K15: AlltoAll (two-sided, commented)
 *   K16: NetFlushCompletion (Proxy or SHMEM)
 *
 * Requirements:
 *   - Multi-node, OR single-node with FLAGCX_P2P_DISABLE=1
 *   - FLAGCX_USE_HETERO_COMM=1 (for DevComm setup)
 *   - -R 2 (Window registration prepares IPC or symmetric mappings)
 *
 * Usage: mpirun -np N ./test_device_api_inter [options]
 *   -b <minbytes>  -e <maxbytes>  -f <stepfactor>
 *   -w <warmup>    -n <iters>
 *   -R 2          flagcxMemAlloc + CommWindowRegister
 *
 * Signal/counter slot assignments:
 *   slot 0: K3(SignalInc), K5(CounterPipeline), K6(PutFlushSignalComposite),
 *K14(OneSided) slot 1: K7(PutValue), K9(Signal) slot 2: K4b(MultiContext),
 *K10(Shadow) counter 0: K5(CounterInc)
 *
 * DevCommRequirements: interSignalCount=3, interCounterCount=1
 ************************************************************************/

#include "check.h"
#include "device_api.h"
#include "device_api/flagcx_device_internal.h"
#include "device_api_inter_topology.h"
#include "device_api_report.h"
#include "device_api_test_session.hpp"
#include "device_api_window.h"
#include "device_signal_test.h"
#include "flagcx.h"
#include "flagcx_kernel.h"
#include "flush_completion.hpp"
#include "global_comm.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unistd.h>

#define DATATYPE flagcxFloat

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

static void initSendBuff(void *sendBuff, size_t countPerPeer, int nRanks,
                         int myRank, flagcxDeviceHandle_t devHandle,
                         flagcxStream_t stream, void *hostScratch) {
  float *h = (float *)hostScratch;
  for (int r = 0; r < nRanks; r++)
    for (size_t i = 0; i < countPerPeer; i++)
      h[(size_t)r * countPerPeer + i] =
          (float)(myRank * 1000 + r * 100 + (int)i);
  devHandle->deviceMemcpy(sendBuff, hostScratch,
                          (size_t)nRanks * countPerPeer * sizeof(float),
                          flagcxMemcpyHostToDevice, stream);
  devHandle->streamSynchronize(stream);
}

static bool verifyAlltoAll(const float *buf, size_t countPerPeer, int nRanks,
                           int myRank) {
  for (int src = 0; src < nRanks; src++)
    for (size_t i = 0; i < countPerPeer; i++) {
      float expected = (float)(src * 1000 + myRank * 100 + (int)i);
      if (buf[(size_t)src * countPerPeer + i] != expected)
        return false;
    }
  return true;
}

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_ASCEND_ADAPTOR)
static bool verifyInterAlltoAll(const float *buf, size_t countPerPeer,
                                int nRanks, int myRank, int intraSize) {
  int myNode = myRank / intraSize;
  for (int src = 0; src < nRanks; src++) {
    if (src / intraSize == myNode)
      continue;
    for (size_t i = 0; i < countPerPeer; i++) {
      float expected = (float)(src * 1000 + myRank * 100 + (int)i);
      if (buf[(size_t)src * countPerPeer + i] != expected)
        return false;
    }
  }
  return true;
}
#endif

static bool verifyPutValue(const void *buf, size_t putValBase, int nRanks,
                           int myRank) {
  const uint64_t *vals = (const uint64_t *)((const char *)buf + putValBase);
  for (int src = 0; src < nRanks; src++) {
    uint64_t expected = (uint64_t)src * 1000u + (uint64_t)myRank;
    if (vals[src] != expected)
      return false;
  }
  return true;
}

static bool verifyReset(const uint64_t *r) {
  return r[0] == 0 && r[1] == 0 && r[2] == 0 && r[3] == 0;
}

static void printResult(const char *name, bool ok, int rank) {
  printf("[rank %d] %-30s %s\n", rank, name, ok ? "PASS" : "FAIL");
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

static int runDeviceApiTest(int argc, char *argv[],
                            DeviceApiTestSession &resources) {
  parser args(argc, argv);
  int winFlags;
  if (!deviceApiWindowMode(args, &winFlags))
    return 1;
  size_t minBytes = args.getMinBytes();
  size_t maxBytes = args.getMaxBytes();
  int stepFactor = args.getStepFactor();
  int numWarmupIters = args.getWarmupIters();
  uint64_t splitMask = args.getSplitMask();

  if (minBytes == 0 || maxBytes < minBytes) {
    fprintf(stderr, "Error: invalid message-size range\n");
    return 1;
  }
  if (stepFactor <= 1) {
    printf("Error: stepFactor must be > 1, got %d\n", stepFactor);
    return 1;
  }

  auto &devHandle = resources.devHandle;
  auto &comm = resources.comm;
  flagcxUniqueId uniqueId;

  int color = 0;
  int worldSize = 1, worldRank = 0;
  int totalProcs = 1, proc = 0;
  auto &splitComm = resources.group;
  initMpiEnv(argc, argv, worldRank, worldSize, proc, totalProcs, color,
             splitComm, splitMask);
  resources.check(flagcxDeviceHandleInit(&devHandle));
  const auto signalOptions = flagcxSignalTestOptions(splitComm);

  int nGpu;
  resources.check(devHandle->getDeviceCount(&nGpu));
  resources.check(nGpu > 0 ? flagcxSuccess : flagcxInvalidArgument);
  int interleaved = 0;
  if (worldRank == 0) {
    const char *value = std::getenv("FLAGCX_TEST_INTERLEAVED_RANKS");
    interleaved = value && std::strcmp(value, "1") == 0;
  }
  MPI_Bcast(&interleaved, 1, MPI_INT, 0, MPI_COMM_WORLD);
  int deviceRank = worldRank;
  if (interleaved) {
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, worldRank,
                        MPI_INFO_NULL, &local);
    MPI_Comm_rank(local, &deviceRank);
    MPI_Comm_free(&local);
  }
  resources.check(devHandle->setDevice(deviceRank % nGpu));

  flagcxResult_t uniqueStatus = flagcxSuccess;
  if (proc == 0)
    uniqueStatus = flagcxGetUniqueId(&uniqueId);
  resources.check(uniqueStatus);
  MPI_Bcast((void *)&uniqueId, sizeof(flagcxUniqueId), MPI_BYTE, 0, splitComm);
  MPI_Barrier(MPI_COMM_WORLD);

  resources.checkInit(flagcxCommInitRank(&comm, totalProcs, &uniqueId, proc));

  // The positive INTER fixture requires contiguous nodes. Test rejection
  // directly here, before that fixture can mask a production regression.
  if (interleaved) {
    resources.check(comm->hasNonContiguousRanks ? flagcxSuccess
                                                : flagcxInvalidUsage);
    resources.check(
        flagcxMemAlloc(&resources.sendBuff, 64, resources.memAllocator));
    auto checkRejected = [&](flagcxResult_t result) {
      resources.check(result == flagcxNotSupported && !resources.devComm &&
                              !resources.sendMem
                          ? flagcxSuccess
                          : flagcxInternalError);
    };
    checkRejected(flagcxDevMemCreate(comm, resources.sendBuff, 64, nullptr,
                                     &resources.sendMem));
    checkRejected(flagcxIpcWindowRegisterAndDevMemCreate(
        comm, resources.sendBuff, 64, &resources.sendMem));
    flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
    checkRejected((flagcxDevCommCreate)(comm, &reqs, &resources.devComm));
    checkRejected(flagcxDevCommCreateSized(comm, &reqs, sizeof(reqs),
                                           &resources.devComm));
    printResult("Interleaved rank rejection", true, proc);
    return 0;
  }

  const int intraSize = comm->localRanks;
  if (!flagcxTestInterTopology(splitComm, intraSize, comm->localRank)) {
    return 1;
  }

  if (maxBytes < static_cast<size_t>(totalProcs) * sizeof(float) ||
      maxBytes > std::numeric_limits<size_t>::max() -
                     static_cast<size_t>(totalProcs) * sizeof(uint64_t)) {
    fprintf(stderr, "Message buffers must hold at least one float per rank\n");
    return 1;
  }
  size_t recvBuffSize = maxBytes + (size_t)totalProcs * sizeof(uint64_t);
  const size_t putValBase = maxBytes;

  auto &sendBuff = resources.sendBuff;
  auto &recvBuff = resources.recvBuff;
  auto &sendWin = resources.sendWin;
  auto &recvWin = resources.recvWin;

  auto &stream = resources.stream;
  resources.check(devHandle->streamCreate(&stream));

  auto &hostBuff = resources.hostBuff;
  hostBuff = malloc(recvBuffSize);
  resources.check(hostBuff ? flagcxSuccess : flagcxSystemError);
  memset(hostBuff, 0, recvBuffSize);

  auto &dResultBuf = resources.dResultBuf;
  resources.check(devHandle->deviceMalloc(
      (void **)&dResultBuf, 4 * FLAGCX_DEVICE_CTA_COUNT * sizeof(uint64_t),
      flagcxMemDevice, NULL));
  uint64_t hResultBuf[4 * FLAGCX_DEVICE_CTA_COUNT] = {};

  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.intraBarrierCount = FLAGCX_DEVICE_CTA_COUNT;
  reqs.interBarrierCount = FLAGCX_DEVICE_CTA_COUNT;
  reqs.interContextCount = signalOptions.contexts;
  reqs.interSignalCount = legacySignalCount(FLAGCX_DEVICE_CTA_COUNT);
  reqs.interCounterCount = FLAGCX_DEVICE_CTA_COUNT;
  auto &devComm = resources.devComm;
  resources.check(flagcxDevCommCreate(comm, &reqs, &devComm));
  resources.initDeviceState();

#ifdef FLAGCX_TEST_ALLOCATOR_SHMEM
  resources.memAllocator = flagcxMemSHMEM;
  const auto &memAllocator = resources.memAllocator;
#else
  resources.memAllocator = flagcxMemCCL;
  const auto &memAllocator = resources.memAllocator;
#endif
  resources.check(flagcxMemAlloc(&sendBuff, maxBytes, memAllocator));
  resources.check(flagcxMemAlloc(&recvBuff, recvBuffSize, memAllocator));

  resources.check(flagcxCommWindowRegister(comm, sendBuff, maxBytes, &sendWin,
                                           winFlags, memAllocator));
  resources.check(flagcxCommWindowRegister(comm, recvBuff, recvBuffSize,
                                           &recvWin, winFlags, memAllocator));

  auto &sendMem = resources.sendMem;
  auto &recvMem = resources.recvMem;
  resources.check(
      flagcxDevMemCreate(comm, sendBuff, maxBytes, sendWin, &sendMem));
  resources.check(
      flagcxDevMemCreate(comm, recvBuff, recvBuffSize, recvWin, &recvMem));
#ifdef FLAGCX_TEST_SHMEM_FLUSH
  void *commPtr = nullptr, *dstPtr = nullptr, *srcPtr = nullptr;
  resources.check(flagcxDevCommGetDevicePtr(devComm, &commPtr));
  resources.check(flagcxDevMemGetDevicePtr(recvMem, &dstPtr));
  resources.check(flagcxDevMemGetDevicePtr(sendMem, &srcPtr));
#endif

  flagcxResult_t reportStatus = flagcxSuccess;
  if (proc == 0 && color == 0) {
    printf("# FlagCX Device API Inter-Node Test\n");
    printf("# nRanks: %d, regMode: window\n", totalProcs);
    reportStatus = deviceApiReportWindowMode(comm, winFlags);
    printf("# K1=DevNetGetFromComm  K2=Reset  K3=PutSigInc  K4=PutSigAdd\n");
    printf("# K5=CounterPipeline  K6=PutFlushSignalComposite  K7=PutValue  "
           "K8=Get\n");
    printf("# K9=Signal  K10=Shadow(Ascend)  K11=WaitSignalComposite\n");
    printf("# K12=InterBarrier  K13=WorldBarrier  K14=OneSidedAlltoAll\n");
    printf("# K15=TwoSidedAlltoAll(commented)\n#\n");
  }
  resources.check(reportStatus);

  // --- K1: DevNetGetFromComm ---
  bool allPass = true;
  resources.check(devHandle->deviceMemset(
      dResultBuf, 0, 4 * FLAGCX_DEVICE_CTA_COUNT * sizeof(uint64_t),
      flagcxMemDevice, stream));
  resources.check(
      launchKernelNetGetFromComm(devComm, (int *)dResultBuf, stream));
  resources.check(devHandle->streamSynchronize(stream));
  resources.check(devHandle->deviceMemcpy(hResultBuf, dResultBuf,
                                          3 * sizeof(int),
                                          flagcxMemcpyDeviceToHost, stream));
  resources.check(devHandle->streamSynchronize(stream));
  {
    int *k1Res = (int *)hResultBuf;
    resources.check(devHandle->streamSynchronize(stream));
    flagcxSignalTestCheckContexts(k1Res[2], splitComm);
    bool k1Ok = (k1Res[0] == 1);
    allPass &= k1Ok;
    if (proc == 0 && color == 0)
      printf("  %-30s %s (intraSize=%d)\n", "K1 DevNetGetFromComm",
             k1Ok ? "PASS" : "FAIL", k1Res[1]);
  }

  // Warm-up: K3 only
  for (int i = 0; i < numWarmupIters; i++) {
    size_t cp =
        std::max((size_t)1, maxBytes / sizeof(float) / (size_t)totalProcs);
    resources.check(launchKernelNetPutSignalInc(sendMem, recvMem, cp, DATATYPE,
                                                devComm, stream));
  }
  resources.check(devHandle->streamSynchronize(stream));

  // Initial K2 reset — establishes clean signal/counter/shadow state
  resources.check(launchKernelNetReset(devComm, stream, dResultBuf));
  resources.check(devHandle->streamSynchronize(stream));
  MPI_Barrier(MPI_COMM_WORLD);

  // Main test loop
  const DeviceApiReporter reporter("test_device_api_inter", proc);

  for (size_t size = minBytes; size <= maxBytes; size *= (size_t)stepFactor) {
    size_t countPerPeer = size / sizeof(float) / (size_t)totalProcs;
    if (countPerPeer == 0)
      countPerPeer = 1;
    size_t floatSize = (size_t)totalProcs * countPerPeer * sizeof(float);

    if (proc == 0 && color == 0)
      printf("# Size = %zu bytes, countPerPeer = %zu\n", size, countPerPeer);

    MPI_Barrier(MPI_COMM_WORLD);

    // --- K2: Reset ---
    resources.check(launchKernelNetReset(devComm, stream, dResultBuf));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(
        hResultBuf, dResultBuf, 4 * FLAGCX_DEVICE_CTA_COUNT * sizeof(uint64_t),
        flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));
    bool k2Ok = true;
    for (int b = 0; b < flagcxTestLegacyCtas(); ++b)
      k2Ok &= verifyReset(hResultBuf + 4 * b);
    printResult("K2 Reset", k2Ok, proc);
    allPass &= k2Ok;
    MPI_Barrier(MPI_COMM_WORLD);

    // --- K3: Put + SigInc ---
    initSendBuff(sendBuff, countPerPeer, totalProcs, proc, devHandle, stream,
                 hostBuff);
    resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                            flagcxMemDevice, stream));
    resources.check(launchKernelNetPutSignalInc(sendMem, recvMem, countPerPeer,
                                                DATATYPE, devComm, stream));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(hostBuff, recvBuff, floatSize,
                                            flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));
    bool k3Ok =
        verifyAlltoAll((const float *)hostBuff, countPerPeer, totalProcs, proc);
    printResult("K3 PutSigInc", k3Ok, proc);
    allPass &= k3Ok;
    MPI_Barrier(MPI_COMM_WORLD);

    // --- K4: Put + SigAdd ---
    initSendBuff(sendBuff, countPerPeer, totalProcs, proc, devHandle, stream,
                 hostBuff);
    resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                            flagcxMemDevice, stream));
    resources.check(launchKernelNetPutSignalAdd(sendMem, recvMem, countPerPeer,
                                                DATATYPE, devComm, stream));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(hostBuff, recvBuff, floatSize,
                                            flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));
    bool k4Ok =
        verifyAlltoAll((const float *)hostBuff, countPerPeer, totalProcs, proc);
    printResult("K4 PutSigAdd", k4Ok, proc);
    allPass &= k4Ok;
    MPI_Barrier(MPI_COMM_WORLD);

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_ASCEND_ADAPTOR)
    // --- K4b: multi-context data + standalone release ---
    initSendBuff(sendBuff, countPerPeer, totalProcs, proc, devHandle, stream,
                 hostBuff);
    resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                            flagcxMemDevice, stream));
    // Make launch skew deterministic for the first size. Without the kernel's
    // pre-communication rendezvous, peers can signal rank 0 before it captures
    // its baseline and rank 0 waits forever for one extra signal.
    if (size == minBytes && proc == 0)
      usleep(100000);
    resources.check(launchKernelNetMultiContextPutRelease(
        sendMem, recvMem, countPerPeer, DATATYPE, devComm, stream));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(hostBuff, recvBuff, floatSize,
                                            flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));
    bool k4bOk = verifyInterAlltoAll((const float *)hostBuff, countPerPeer,
                                     totalProcs, proc, intraSize);
    printResult("K4b MultiContextPutRelease", k4bOk, proc);
    allPass &= k4bOk;
    MPI_Barrier(MPI_COMM_WORLD);
#endif

    // --- K5: Put + SigInc + CtrInc (CounterPipeline) ---
    initSendBuff(sendBuff, countPerPeer, totalProcs, proc, devHandle, stream,
                 hostBuff);
    resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                            flagcxMemDevice, stream));
    resources.check(launchKernelNetCounterPipeline(
        sendMem, recvMem, countPerPeer, DATATYPE, devComm, stream, dResultBuf));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(
        hResultBuf, dResultBuf, 4 * FLAGCX_DEVICE_CTA_COUNT * sizeof(uint64_t),
        flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(hostBuff, recvBuff, floatSize,
                                            flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));
#if defined(USE_ASCEND_ADAPTOR)
    // This native single-core pipeline sends to every other world rank.
    bool k5Ok = hResultBuf[1] == uint64_t(totalProcs - 1) &&
                hResultBuf[0] == 2 * uint64_t(totalProcs - 1);
#else
    bool k5Ok = flagcxPipelineResults(hResultBuf, FLAGCX_DEVICE_CTA_COUNT,
                                      FLAGCX_DEVICE_THREADS_PER_CTA, totalProcs,
                                      proc, proc - comm->localRank, intraSize);
#endif
    for (int src = 0; src < totalProcs; ++src)
      k5Ok &= ((const float *)hostBuff)[(size_t)src * countPerPeer] == 999.0f;
    printResult("K5 CounterPipeline", k5Ok, proc);
    allPass &= k5Ok;
    MPI_Barrier(MPI_COMM_WORLD);

    // --- K6: Put(None) + Flush + Signal (PutFlushSignalComposite) ---
    initSendBuff(sendBuff, countPerPeer, totalProcs, proc, devHandle, stream,
                 hostBuff);
    resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                            flagcxMemDevice, stream));
    resources.check(launchKernelNetFlushDecouple(sendMem, recvMem, countPerPeer,
                                                 DATATYPE, devComm, stream));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(hostBuff, recvBuff, floatSize,
                                            flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));
    bool k6Ok =
        verifyAlltoAll((const float *)hostBuff, countPerPeer, totalProcs, proc);
    printResult("K6 PutFlushSignalComposite", k6Ok, proc);
    allPass &= k6Ok;
#if defined(USE_ASCEND_ADAPTOR)
    // The Ascend kernel checks a composite path: the scalar token is read
    // back by node peers (aclshmem_ptr publishes the same-node read direction
    // only), but the standalone SignalInc that doors it also flushes the
    // sender cache, so the verdict covers put+flush+signal, not Flush in
    // isolation.  Each rank's verdict lands in this rank's own slack word.  A
    // rank with no node peer has no legal direct observer, so the case is
    // reported as a skip rather than a pass.
    if (intraSize > 1) {
      uint32_t k6FlushVerdict = 0;
      resources.check(devHandle->deviceMemcpy(
          &k6FlushVerdict,
          (char *)recvBuff + floatSize + (size_t)proc * sizeof(uint32_t),
          sizeof(uint32_t), flagcxMemcpyDeviceToHost, stream));
      bool k6FlushOk = (k6FlushVerdict == 1);
      printResult("K6 FlushComposite", k6FlushOk, proc);
      allPass &= k6FlushOk;
    } else {
      printf("[rank %d] %-30s SKIP (no same-node peer)\n", proc,
             "K6 FlushComposite");
    }
#endif
    MPI_Barrier(MPI_COMM_WORLD);

    // --- K7: PutValue ---
    resources.check(devHandle->deviceMemset(
        (char *)recvBuff + putValBase, 0, (size_t)totalProcs * sizeof(uint64_t),
        flagcxMemDevice, stream));
    resources.check(
        launchKernelNetPutValue(recvMem, devComm, stream, putValBase));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(
        (char *)hostBuff + putValBase, (char *)recvBuff + putValBase,
        (size_t)totalProcs * sizeof(uint64_t), flagcxMemcpyDeviceToHost,
        stream));
    resources.check(devHandle->streamSynchronize(stream));
    bool k7Ok = verifyPutValue(hostBuff, putValBase, totalProcs, proc);
    printResult("K7 PutValue", k7Ok, proc);
    allPass &= k7Ok;
    MPI_Barrier(MPI_COMM_WORLD);

#if defined(USE_ASCEND_ADAPTOR)
    // --- K8: Get (net read; the direction cann-shmem translates) ---
    initSendBuff(sendBuff, countPerPeer, totalProcs, proc, devHandle, stream,
                 hostBuff);
    resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                            flagcxMemDevice, stream));
    resources.check(launchKernelNetGet(sendMem, recvMem, countPerPeer, DATATYPE,
                                       devComm, stream));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(hostBuff, recvBuff, floatSize,
                                            flagcxMemcpyDeviceToHost, stream));
    bool k8Ok =
        verifyAlltoAll((const float *)hostBuff, countPerPeer, totalProcs, proc);
    printResult("K8 Get", k8Ok, proc);
    allPass &= k8Ok;
    MPI_Barrier(MPI_COMM_WORLD);
#else
    // --- K8: Get --- SKIPPED (get unsupported on vendor path)
    // initSendBuff(sendBuff, countPerPeer, totalProcs, proc, devHandle, stream,
    //              hostBuff);
    // resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
    // flagcxMemDevice,
    //                                     stream));
    // resources.check(launchKernelNetGet(sendMem, recvMem, countPerPeer,
    // DATATYPE,
    //                                devComm, stream));
    // resources.check(devHandle->streamSynchronize(stream));
    // resources.check(devHandle->deviceMemcpy(hostBuff, recvBuff, floatSize,
    //                                     flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));
    // bool k8Ok =
    //     verifyAlltoAll((const float *)hostBuff, countPerPeer, totalProcs,
    //     proc);
    // printResult("K8 Get", k8Ok, proc);
    printResult("K8 Get (SKIP)", true, proc);
    MPI_Barrier(MPI_COMM_WORLD);
#endif

    // --- K9: Signal (standalone SigInc + SigAdd) ---
    resources.check(launchKernelNetSignal(devComm, stream));
    resources.check(devHandle->streamSynchronize(stream));
    printResult("K9 Signal", true, proc); // hang-free = PASS
    MPI_Barrier(MPI_COMM_WORLD);

#if defined(USE_ASCEND_ADAPTOR)
    // --- K10: Shadow (FollowShadow + MeetShadow) ---
    // Both kernels reset slot 2 behind the entry barrier and report the
    // post-reset value, the FollowShadow outputs and the post-wait value; the
    // oracle rejects a wait satisfied by a stale completion (MC952 review P2).
    resources.check(devHandle->deviceMemset(dResultBuf, 0, sizeof(hResultBuf),
                                            flagcxMemDevice, stream));
    resources.check(
        launchKernelNetFollowShadowChecked(devComm, stream, dResultBuf));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(hResultBuf, dResultBuf,
                                            sizeof(hResultBuf),
                                            flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));
    bool k10aOk = hResultBuf[0] == 0 && hResultBuf[1] == 0 &&
                  hResultBuf[2] == uint64_t(totalProcs - 1) &&
                  hResultBuf[3] == uint64_t(totalProcs - 1) &&
                  hResultBuf[4] == hResultBuf[3] && hResultBuf[5] == 0;
    printResult("K10a FollowShadow", k10aOk, proc);
    allPass &= k10aOk;
    MPI_Barrier(MPI_COMM_WORLD);

    resources.check(devHandle->deviceMemset(dResultBuf, 0, sizeof(hResultBuf),
                                            flagcxMemDevice, stream));
    resources.check(
        launchKernelNetMeetShadowChecked(devComm, stream, dResultBuf));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(hResultBuf, dResultBuf,
                                            sizeof(hResultBuf),
                                            flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));
    bool k10bOk =
        hResultBuf[0] == 0 && hResultBuf[1] == uint64_t(totalProcs - 1);
    printResult("K10b MeetShadow", k10bOk, proc);
    allPass &= k10bOk;
    MPI_Barrier(MPI_COMM_WORLD);
#endif

    // --- K11: WaitSignal + Flush (composite) ---
    bool k11Ok = true, sawOverlap = false;
    for (int iteration = 0; iteration < signalOptions.repeats; ++iteration) {
      resources.check(devHandle->deviceMemset(dResultBuf, 0, sizeof(hResultBuf),
                                              flagcxMemDevice, stream));
      resources.check(launchKernelNetWaitSignalFlush(
          devComm, stream, dResultBuf, signalOptions.skew));
      resources.check(devHandle->streamSynchronize(stream));
      resources.check(
          devHandle->deviceMemcpy(hResultBuf, dResultBuf, sizeof(hResultBuf),
                                  flagcxMemcpyDeviceToHost, stream));
      resources.check(devHandle->streamSynchronize(stream));
      k11Ok &= flagcxWaitSignalResults(hResultBuf, flagcxTestLegacyCtas(),
                                       totalProcs - intraSize, &sawOverlap);
    }
    k11Ok &=
        flagcxSignalOverlapResult(sawOverlap, signalOptions.skew, splitComm);
    printResult("K11 WaitSignalComposite", k11Ok, proc);
    allPass &= k11Ok;
    MPI_Barrier(MPI_COMM_WORLD);

    // --- K12: Inter Barrier ---
    resources.check(devHandle->deviceMemset(
        dResultBuf, 0, 4 * FLAGCX_DEVICE_CTA_COUNT * sizeof(uint64_t),
        flagcxMemDevice, stream));
    resources.check(
        launchKernelInterBarrier(devComm, (int *)dResultBuf, 3, stream));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(hResultBuf, dResultBuf,
                                            sizeof(uint64_t),
                                            flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));
    {
      int barResult = (int)hResultBuf[0];
      bool k12Ok = (barResult == 1);
      printResult("K12 InterBarrier", k12Ok, proc);
      allPass &= k12Ok;
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // --- K13: World Barrier ---
    resources.check(devHandle->deviceMemset(
        dResultBuf, 0, 4 * FLAGCX_DEVICE_CTA_COUNT * sizeof(uint64_t),
        flagcxMemDevice, stream));
    resources.check(
        launchKernelWorldBarrier(devComm, (int *)dResultBuf, stream));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(hResultBuf, dResultBuf,
                                            sizeof(uint64_t),
                                            flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));
    {
      bool k13Ok = ((int)hResultBuf[0] == 1);
      printResult("K13 WorldBarrier", k13Ok, proc);
      allPass &= k13Ok;
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // --- K14: AlltoAll (one-sided composite) ---
    initSendBuff(sendBuff, countPerPeer, totalProcs, proc, devHandle, stream,
                 hostBuff);
    resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                            flagcxMemDevice, stream));
    resources.check(launchKernelNetOneSidedAlltoAll(
        sendMem, recvMem, countPerPeer, DATATYPE, devComm, stream));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(hostBuff, recvBuff, floatSize,
                                            flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));
    bool k14Ok =
        verifyAlltoAll((const float *)hostBuff, countPerPeer, totalProcs, proc);
    printResult("K14 OneSidedAlltoAll", k14Ok, proc);
    reporter.report("K14", size, k14Ok ? "PASS" : "FAIL");
    allPass &= k14Ok;
    MPI_Barrier(MPI_COMM_WORLD);

#ifdef FLAGCX_TEST_PROXY_FLUSH
    {
      int *slot = reinterpret_cast<int *>(dResultBuf);
      const size_t bytes = countPerPeer * sizeof(float);
      const char *status = checkFlushCompletion(
          resources, proc, totalProcs, intraSize, bytes, unsigned(size), slot,
          [&](int peer, bool bypass) {
            launchNetFlushCompletion(devComm, recvMem, sendMem, bytes, peer,
                                     bypass, slot, stream);
          });
      printf("[rank %d] K16 NetFlushCompletion (proxy, context 0, %zu bytes): "
             "%s\n",
             proc, bytes, status);
      reporter.report("K16", size, status);
      allPass &= std::strcmp(status, "FAIL") != 0;
    }
#elif defined(FLAGCX_TEST_SHMEM_FLUSH)
    {
      const char *status = checkShmemFlushCompletion(
          resources, proc, totalProcs, intraSize, unsigned(size),
          reinterpret_cast<int *>(dResultBuf), commPtr, dstPtr, srcPtr,
          launchNetShmemFlush);
      printf("[rank %d] K16 NetFlushCompletion (SHMEM, 4 bytes): %s\n", proc,
             status);
      reporter.report("K16", size, status);
      allPass &= std::strcmp(status, "FAIL") != 0;
    }
#endif

    // --- K15: AlltoAll (two-sided, commented) ---
    // initSendBuff(sendBuff, countPerPeer, totalProcs, proc, devHandle, stream,
    //              hostBuff);
    // resources.check(
    //     devHandle->deviceMemset(recvBuff, 0, floatSize, flagcxMemDevice,
    //     NULL));
    // resources.check(launchKernelNetTwoSidedAlltoAll(sendMem, recvMem,
    // countPerPeer,
    //                                         DATATYPE, devComm, stream));
    // resources.check(devHandle->streamSynchronize(stream));
    // resources.check(devHandle->deviceMemcpy(hostBuff, recvBuff, floatSize,
    //                                     flagcxMemcpyDeviceToHost, NULL));
    // bool k15Ok =
    //     verifyAlltoAll((const float *)hostBuff, countPerPeer, totalProcs,
    //     proc);
    // printResult("K15 TwoSidedAlltoAll", k15Ok, proc);
    // MPI_Barrier(MPI_COMM_WORLD);

    if (proc == 0 && color == 0)
      printf("#\n");

    MPI_Barrier(MPI_COMM_WORLD);
    if (size > maxBytes / static_cast<size_t>(stepFactor))
      break;
  }

  // Summary
  MPI_Barrier(MPI_COMM_WORLD);
  int pass = allPass ? 1 : 0;
  int globalPass = 0;
  MPI_Allreduce(&pass, &globalPass, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  printf("[rank %d] === Overall: %s ===\n", proc, globalPass ? "PASS" : "FAIL");

  // One checked cleanup path serves successful and failed runs.
  resources.check(resources.finish());
  return globalPass ? 0 : 1;
}

int main(int argc, char *argv[]) {
  return deviceApiTestMain(argc, argv, runDeviceApiTest);
}
