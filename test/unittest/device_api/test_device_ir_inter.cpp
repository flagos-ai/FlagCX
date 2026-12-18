/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Device IR Inter-Node Tests — Scalar IR transport functions.
 *
 * Aligned 1:1 with device_api_inter K1–K15:
 *   S1:  DevNetGetFromComm (NetGetFromCommS)
 *   S2:  Reset (read/reset/shadow)
 *   S3:  PutSignalInc (PutS_RSigInc + WaitSignalS + FlushS)
 *   S4:  PutSignalAdd (PutS_RSigAdd + WaitSignalS + FlushS)
 *   S5:  CounterPipeline (PutS_RSigInc_LCtrInc + WaitSignalS + WaitCounterS)
 *   S6:  Put(None) + Flush + Signal (PutFlushSignalComposite)
 *   S7:  PutValue (PutValueS None+Signal, then PutValueS_RSigInc)
 *   S8:  Get (GetS + FlushS)
 *   S9:  Signal (SignalSigIncS + SignalSigAddS)
 *   S10: Shadow (commented — MeetShadowS)
 *   S11: WaitSignal + Flush (composite)
 *   S12: Inter Barrier (InterBarrierStress)
 *   S13: World Barrier (WorldBarrierSyncS + SplitS)
 *   S14: AlltoAll (one-sided composite)
 *   S15: AlltoAll (two-sided, commented)
 *
 * Requirements:
 *   - Multi-node, OR single-node with FLAGCX_P2P_DISABLE=1
 *   - FLAGCX_USE_HETERO_COMM=1 (for DevComm with inter context)
 *   - -R 2 (Window registration prepares IPC or symmetric mappings)
 *
 * Usage: mpirun -np N ./test_device_ir_inter [options]
 *   -b <minbytes>  -e <maxbytes>  -f <stepfactor>
 ************************************************************************/

#include "check.h"
#include "device_api_report.h"
#include "device_api_test_session.hpp"
#include "device_api_window.h"
#include "device_ir.h"
#include "device_signal_test.h"
#include "flagcx.h"
#include "flagcx_kernel.h"

#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>

#if defined(FLAGCX_TEST_ALLOCATOR_SHMEM) && defined(USE_DU_ADAPTOR)
extern "C" void flagcxDushmemSyncDeviceState();
extern "C" void flagcxDushmemFinalizeDeviceState();
#endif
#include <vector>

// ===========================================================================
// Main test driver
// ===========================================================================

static int runDeviceApiTest(int argc, char *argv[],
                            DeviceApiTestSession &resources) {
  parser args(argc, argv);
  int winFlags;
  if (!deviceApiWindowMode(args, &winFlags))
    return 1;
  auto &devHandle = resources.devHandle;
  auto &comm = resources.comm;
  flagcxUniqueId uniqueId;

  int worldSize = 1, worldRank = 0;
  int totalProcs = 1, proc = 0;
  auto &splitComm = resources.group;
  uint64_t splitMask = 0;
  int color = 0;
  initMpiEnv(argc, argv, worldRank, worldSize, proc, totalProcs, color,
             splitComm, splitMask);
  resources.check(flagcxDeviceHandleInit(&devHandle));
  const auto signalOptions = flagcxSignalTestOptions(splitComm);

  size_t minBytes = args.getMinBytes();
  size_t maxBytes = args.getMaxBytes();
  int stepFactor = args.getStepFactor();

  if (stepFactor <= 1) {
    if (proc == 0)
      printf("Error: stepFactor must be > 1, got %d\n", stepFactor);
    return 1;
  }

  int nGpu;
  resources.check(devHandle->getDeviceCount(&nGpu));
  resources.check(devHandle->setDevice(worldRank % nGpu));

  flagcxResult_t uniqueStatus = flagcxSuccess;
  if (proc == 0)
    uniqueStatus = flagcxGetUniqueId(&uniqueId);
  resources.check(uniqueStatus);
  MPI_Bcast((void *)&uniqueId, sizeof(flagcxUniqueId), MPI_BYTE, 0, splitComm);
  MPI_Barrier(MPI_COMM_WORLD);

  resources.checkInit(flagcxCommInitRank(&comm, totalProcs, &uniqueId, proc));

  auto &stream = resources.stream;
  resources.check(devHandle->streamCreate(&stream));

  // Create DevComm with enough signal/counter slots (initializes NVSHMEM)
  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.intraBarrierCount = FLAGCX_DEVICE_CTA_COUNT;
  reqs.interBarrierCount = FLAGCX_DEVICE_CTA_COUNT;
  reqs.interContextCount = signalOptions.contexts;
  reqs.interSignalCount = legacySignalCount(FLAGCX_DEVICE_CTA_COUNT);
  reqs.interCounterCount = FLAGCX_DEVICE_CTA_COUNT;

  auto &devComm = resources.devComm;
  resources.check(flagcxDevCommCreate(comm, &reqs, &devComm));
#if defined(FLAGCX_TEST_ALLOCATOR_SHMEM) && defined(USE_DU_ADAPTOR)
  flagcxDushmemSyncDeviceState();
#endif

  // Reserve a disjoint row per rank/context for the explicit multi-context
  // transport test. The fixed CTA stride keeps the device-side layout stable
  // without exporting contextCount through the public API.
  size_t multiContextBase =
      (maxBytes + sizeof(float) - 1) & ~(sizeof(float) - 1);
  size_t multiContextBytes =
      (size_t)totalProcs * FLAGCX_DEVICE_CTA_COUNT * sizeof(float);
  size_t sendBufSize =
      multiContextBase + FLAGCX_DEVICE_CTA_COUNT * sizeof(float);
  size_t putValBase =
      (multiContextBase + multiContextBytes + sizeof(uint64_t) - 1) &
      ~(sizeof(uint64_t) - 1);
  size_t bufSize = putValBase + (size_t)totalProcs * sizeof(uint64_t);
  auto &sendBuff = resources.sendBuff;
  auto &recvBuff = resources.recvBuff;
#ifdef FLAGCX_TEST_ALLOCATOR_SHMEM
  resources.memAllocator = flagcxMemSHMEM;
  const auto &memAllocator = resources.memAllocator;
#else
  resources.memAllocator = flagcxMemCCL;
  const auto &memAllocator = resources.memAllocator;
#endif
  resources.check(flagcxMemAlloc(&sendBuff, sendBufSize, memAllocator));
  resources.check(flagcxMemAlloc(&recvBuff, bufSize, memAllocator));

  // Window registration prepares the selected IPC or symmetric mappings.
  auto &sendWin = resources.sendWin;
  auto &recvWin = resources.recvWin;
  resources.check(flagcxCommWindowRegister(comm, sendBuff, sendBufSize,
                                           &sendWin, winFlags, memAllocator));
  resources.check(flagcxCommWindowRegister(comm, recvBuff, bufSize, &recvWin,
                                           winFlags, memAllocator));

  // Create DevMem handles
  auto &sendMem = resources.sendMem;
  auto &recvMem = resources.recvMem;
  resources.check(
      flagcxDevMemCreate(comm, sendBuff, sendBufSize, sendWin, &sendMem));
  resources.check(
      flagcxDevMemCreate(comm, recvBuff, bufSize, recvWin, &recvMem));

  // Get device pointers for IR functions
  void *devCommPtr = nullptr;
  resources.check(flagcxDevCommGetDevicePtr(devComm, &devCommPtr));
  void *sendMemPtr = nullptr, *recvMemPtr = nullptr;
  resources.check(flagcxDevMemGetDevicePtr(sendMem, &sendMemPtr));
  resources.check(flagcxDevMemGetDevicePtr(recvMem, &recvMemPtr));

  // Allocate results buffer
  auto &devResults = resources.devResults;
  resources.check(devHandle->deviceMalloc(
      (void **)&devResults, 4 * FLAGCX_DEVICE_CTA_COUNT * sizeof(uint64_t),
      flagcxMemDevice, NULL));

  // Host scratch
  auto &hostBuf = resources.hostBuf;
  hostBuf = new float[maxBytes / sizeof(float)];

  flagcxResult_t reportStatus = flagcxSuccess;
  if (proc == 0) {
    printf("=== Device IR Inter-Node Transport Tests ===\n");
    printf("Ranks: %d\n\n", totalProcs);
    reportStatus = deviceApiReportWindowMode(comm, winFlags);
  }
  resources.check(reportStatus);

  // =========================================================================
  // S1: DevNetGetFromComm (NetGetFromCommS) — run once before loop
  // =========================================================================
  MPI_Barrier(MPI_COMM_WORLD);
  resources.check(devHandle->deviceMemset(devResults, 0, 4 * sizeof(int),
                                          flagcxMemDevice, stream));

  launchKernelNetGetFromCommS(devCommPtr, devResults, stream);
  resources.check(devHandle->streamSynchronize(stream));

  int hostS1[4] = {0};
  resources.check(devHandle->deviceMemcpy(hostS1, devResults, 4 * sizeof(int),
                                          flagcxMemcpyDeviceToHost, stream));

  resources.check(devHandle->streamSynchronize(stream));
  flagcxSignalTestCheckContexts(hostS1[2], splitComm);
  bool s1Pass = (hostS1[0] == 1);
  bool s1Skip = (hostS1[0] == 0);
  int intraSize = hostS1[1] > 0 ? hostS1[1] : totalProcs;
  int intraBase = proc - (proc % intraSize);
  printf("[rank %d] S1  DevNetGetFromCommS: %s (intraSize=%d)\n", proc,
         s1Skip ? "SKIP (no transport contexts)" : (s1Pass ? "PASS" : "FAIL"),
         intraSize);
  if (s1Skip)
    s1Pass = true;

  // =========================================================================
  // S2: Reset — run once before loop
  // =========================================================================
  resources.check(devHandle->deviceMemset(devResults, 0, 4 * sizeof(int),
                                          flagcxMemDevice, stream));

  launchKernelNetResetS(devCommPtr, devResults, stream);
  resources.check(devHandle->streamSynchronize(stream));

  int hostS2[3 * FLAGCX_DEVICE_CTA_COUNT] = {};
  resources.check(devHandle->deviceMemcpy(hostS2, devResults, sizeof(hostS2),
                                          flagcxMemcpyDeviceToHost, stream));
  resources.check(devHandle->streamSynchronize(stream));

  bool s2Pass = true;
  for (int v : hostS2)
    s2Pass &= v == 1;
  bool s2Skip = s1Skip;
  printf("[rank %d] S2  ResetS: %s\n", proc,
         s2Skip ? "SKIP (no transport contexts)" : (s2Pass ? "PASS" : "FAIL"));
  if (s2Skip)
    s2Pass = true;
  MPI_Barrier(MPI_COMM_WORLD);

#ifdef USE_NVIDIA_ADAPTOR
  // =========================================================================
  // S3b: explicit multi-context data + release — run once before size loop
  // =========================================================================
  bool s3bPass = true;
  if (!s1Skip) {
    std::vector<float> multiSend(FLAGCX_DEVICE_CTA_COUNT);
    for (int context = 0; context < FLAGCX_DEVICE_CTA_COUNT; ++context)
      multiSend[context] = (float)(proc * 1000 + context);
    resources.check(devHandle->deviceMemcpy(
        (char *)sendBuff + multiContextBase, multiSend.data(),
        multiSend.size() * sizeof(float), flagcxMemcpyHostToDevice, stream));
    resources.check(devHandle->deviceMemset((char *)recvBuff + multiContextBase,
                                            0, multiContextBytes,
                                            flagcxMemDevice, stream));
    resources.check(devHandle->deviceMemset(
        devResults, 0, (FLAGCX_DEVICE_CTA_COUNT + 1) * sizeof(int),
        flagcxMemDevice, stream));
    resources.check(devHandle->streamSynchronize(stream));
    MPI_Barrier(MPI_COMM_WORLD);

    launchKernelNetMultiContextPutSignalIncS(devCommPtr, sendMemPtr, recvMemPtr,
                                             multiContextBase, devResults,
                                             stream);
    resources.check(devHandle->streamSynchronize(stream));

    int hostContextResults[FLAGCX_DEVICE_CTA_COUNT + 1] = {};
    std::vector<float> multiRecv((size_t)totalProcs * FLAGCX_DEVICE_CTA_COUNT);
    resources.check(devHandle->deviceMemcpy(hostContextResults, devResults,
                                            sizeof(hostContextResults),
                                            flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));
    resources.check(devHandle->deviceMemcpy(
        multiRecv.data(), (char *)recvBuff + multiContextBase,
        multiContextBytes, flagcxMemcpyDeviceToHost, stream));
    resources.check(devHandle->streamSynchronize(stream));

    int contextCount = hostContextResults[FLAGCX_DEVICE_CTA_COUNT];
    int nNodes = intraSize > 0 ? totalProcs / intraSize : 0;
    s3bPass = contextCount > 0 && contextCount <= FLAGCX_DEVICE_CTA_COUNT &&
              nNodes > 1;
    int intraRank = proc % intraSize;
    int nodeIdx = proc / intraSize;
    int prevNode = nNodes > 0 ? (nodeIdx + nNodes - 1) % nNodes : 0;
    int sourceRank = prevNode * intraSize + intraRank;
    for (int context = 0; context < contextCount && s3bPass; ++context) {
      float expected = (float)(sourceRank * 1000 + context);
      size_t index = (size_t)sourceRank * FLAGCX_DEVICE_CTA_COUNT + context;
      if (hostContextResults[context] != 1 || multiRecv[index] != expected)
        s3bPass = false;
    }
    printf("[rank %d] S3b MultiContextPutSignalIncS: %s (contexts=%d)\n", proc,
           s3bPass ? "PASS" : "FAIL", contextCount);
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);
  }
#endif

  // =========================================================================
  // Main test loop: S3–S14
  // =========================================================================
  bool allInterPass = true;
#ifdef USE_NVIDIA_ADAPTOR
  allInterPass &= s3bPass;
#endif

  // Helper lambda: init sendBuff with alltoall pattern
  auto initSend = [&](size_t countPerPeer) {
    for (int r = 0; r < totalProcs; r++)
      for (size_t i = 0; i < countPerPeer; i++)
        hostBuf[(size_t)r * countPerPeer + i] =
            (float)(proc * 1000 + r * 100 + (int)i);
    devHandle->deviceMemcpy(sendBuff, hostBuf,
                            (size_t)totalProcs * countPerPeer * sizeof(float),
                            flagcxMemcpyHostToDevice, stream);
    devHandle->streamSynchronize(stream);
  };

  // Helper lambda: verify alltoall pattern in recvBuff (inter peers only)
  auto verifyAlltoAll = [&](size_t countPerPeer) -> bool {
    devHandle->deviceMemcpy(hostBuf, recvBuff,
                            (size_t)totalProcs * countPerPeer * sizeof(float),
                            flagcxMemcpyDeviceToHost, stream);
    for (int src = 0; src < totalProcs; src++) {
      if (src >= intraBase && src < intraBase + intraSize)
        continue;
      for (size_t i = 0; i < countPerPeer; i++) {
        float expected = (float)(src * 1000 + proc * 100 + (int)i);
        if (hostBuf[(size_t)src * countPerPeer + i] != expected)
          return false;
      }
    }
    return true;
  };

  const DeviceApiReporter reporter("test_device_ir_inter", proc);

  for (size_t size = minBytes; size <= maxBytes; size *= (size_t)stepFactor) {
    size_t countPerPeer =
        std::max((size_t)1, size / sizeof(float) / (size_t)totalProcs);
    size_t floatSize = (size_t)totalProcs * countPerPeer * sizeof(float);

    if (proc == 0)
      printf("# Size = %zu bytes, countPerPeer = %zu\n", size, countPerPeer);

    MPI_Barrier(MPI_COMM_WORLD);

    // --- S3: PutSignalInc (PutS_RSigInc + WaitSignalS + FlushS) ---
    if (!s1Skip) {
      initSend(countPerPeer);
      resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                              flagcxMemDevice, stream));
      MPI_Barrier(MPI_COMM_WORLD);

      launchKernelNetPutSignalIncS(devCommPtr, sendMemPtr, recvMemPtr,
                                   countPerPeer, stream);
      resources.check(devHandle->streamSynchronize(stream));

      bool s3Ok = verifyAlltoAll(countPerPeer);
      printf("[rank %d] S3  PutSignalIncS: %s\n", proc, s3Ok ? "PASS" : "FAIL");
      allInterPass &= s3Ok;
      MPI_Barrier(MPI_COMM_WORLD);
    }

    // --- S4: PutSignalAdd (PutS_RSigAdd + WaitSignalS + FlushS) ---
    if (!s1Skip) {
      initSend(countPerPeer);
      resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                              flagcxMemDevice, stream));
      MPI_Barrier(MPI_COMM_WORLD);

      launchKernelNetPutSignalAddS(devCommPtr, sendMemPtr, recvMemPtr,
                                   countPerPeer, stream);
      resources.check(devHandle->streamSynchronize(stream));

      bool s4Ok = verifyAlltoAll(countPerPeer);
      printf("[rank %d] S4  PutSignalAddS: %s\n", proc, s4Ok ? "PASS" : "FAIL");
      fflush(stdout);
      allInterPass &= s4Ok;
      MPI_Barrier(MPI_COMM_WORLD);
    }

    // --- S5: CounterPipeline (PutS_RSigInc_LCtrInc + WaitSignalS +
    // WaitCounterS) ---
    if (!s1Skip) {
      initSend(countPerPeer);
      resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                              flagcxMemDevice, stream));
      MPI_Barrier(MPI_COMM_WORLD);

      launchKernelNetCounterPipelineS(devCommPtr, sendMemPtr, recvMemPtr,
                                      countPerPeer, stream,
                                      (uint64_t *)devResults);
      resources.check(devHandle->streamSynchronize(stream));

      // Custom verification: round 2 sends stamped data (999.0f at offset 0)
      devHandle->deviceMemcpy(hostBuf, recvBuff,
                              (size_t)totalProcs * countPerPeer * sizeof(float),
                              flagcxMemcpyDeviceToHost, stream);
      uint64_t pipelineResults[4 * FLAGCX_DEVICE_CTA_COUNT] = {};
      resources.check(devHandle->deviceMemcpy(
          pipelineResults, devResults, sizeof(pipelineResults),
          flagcxMemcpyDeviceToHost, stream));
      resources.check(devHandle->streamSynchronize(stream));
      bool s5Ok =
          flagcxPipelineResults(pipelineResults, FLAGCX_DEVICE_CTA_COUNT, 128,
                                totalProcs, proc, intraBase, intraSize);
      for (int src = 0; src < totalProcs; src++) {
        if (src >= intraBase && src < intraBase + intraSize)
          continue;
        if (hostBuf[(size_t)src * countPerPeer] != 999.0f) {
          s5Ok = false;
          break;
        }
      }
      printf("[rank %d] S5  CounterPipelineS: %s\n", proc,
             s5Ok ? "PASS" : "FAIL");
      fflush(stdout);
      allInterPass &= s5Ok;
      MPI_Barrier(MPI_COMM_WORLD);
    }

    // --- S6: Put(None) + Flush + Signal (PutFlushSignalComposite) ---
    if (!s1Skip) {
      initSend(countPerPeer);
      resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                              flagcxMemDevice, stream));
      MPI_Barrier(MPI_COMM_WORLD);

      launchKernelNetFlushDecoupleS(devCommPtr, sendMemPtr, recvMemPtr,
                                    countPerPeer, stream);
      resources.check(devHandle->streamSynchronize(stream));

      bool s6Ok = verifyAlltoAll(countPerPeer);
      printf("[rank %d] S6  PutFlushSignalComposite: %s\n", proc,
             s6Ok ? "PASS" : "FAIL");
      fflush(stdout);
      allInterPass &= s6Ok;
      MPI_Barrier(MPI_COMM_WORLD);
    }

    // --- S7: PutValue (PutValueS None+Signal, then PutValueS_RSigInc) ---
    if (!s1Skip) {
      resources.check(devHandle->deviceMemset(
          (char *)recvBuff + putValBase, 0,
          (size_t)totalProcs * sizeof(uint64_t), flagcxMemDevice, stream));
      MPI_Barrier(MPI_COMM_WORLD);

      launchKernelNetPutValueS(devCommPtr, recvMemPtr, putValBase, stream);
      resources.check(devHandle->streamSynchronize(stream));

      uint64_t *hostVals = new uint64_t[totalProcs]();
      resources.check(
          devHandle->deviceMemcpy(hostVals, (char *)recvBuff + putValBase,
                                  (size_t)totalProcs * sizeof(uint64_t),
                                  flagcxMemcpyDeviceToHost, stream));
      resources.check(devHandle->streamSynchronize(stream));
      bool s7Ok = true;
      for (int src = 0; src < totalProcs; src++) {
        if (src >= intraBase && src < intraBase + intraSize)
          continue;
        uint64_t expected = (uint64_t)src * 1000u + (uint64_t)proc;
        if (hostVals[src] != expected) {
          s7Ok = false;
          break;
        }
      }
      delete[] hostVals;

      printf("[rank %d] S7  PutValue: %s\n", proc, s7Ok ? "PASS" : "FAIL");
      fflush(stdout);
      allInterPass &= s7Ok;
      MPI_Barrier(MPI_COMM_WORLD);
    }

    // --- S8: Get (GetS + FlushS) --- SKIPPED (get unsupported on vendor path)
    if (!s1Skip) {
      // initSend(countPerPeer);
      // resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
      //                                     flagcxMemDevice, stream));
      // MPI_Barrier(MPI_COMM_WORLD);
      //
      // launchKernelNetGetS(devCommPtr, sendMemPtr, recvMemPtr, countPerPeer,
      //                     stream);
      // resources.check(devHandle->streamSynchronize(stream));
      //
      // bool s8Ok = verifyAlltoAll(countPerPeer);
      // printf("[rank %d] S8  Get: %s\n", proc, s8Ok ? "PASS" : "FAIL");
      // fflush(stdout);
      // allInterPass &= s8Ok;
      printf("[rank %d] S8  Get: SKIP (get unsupported on vendor path)\n",
             proc);
      fflush(stdout);
      MPI_Barrier(MPI_COMM_WORLD);
    }

    // --- S9: Signal (SignalSigIncS + SignalSigAddS) ---
    if (!s1Skip) {
      MPI_Barrier(MPI_COMM_WORLD);
      launchKernelNetSignalS(devCommPtr, stream);
      resources.check(devHandle->streamSynchronize(stream));

      printf("[rank %d] S9  Signal(SigInc+SigAdd): PASS\n", proc);
      fflush(stdout);
      MPI_Barrier(MPI_COMM_WORLD);
    }

    // --- S10: Shadow (commented — MeetShadowS) ---

    // --- S11: WaitSignal + Flush (composite) ---
    if (!s1Skip) {
      MPI_Barrier(MPI_COMM_WORLD);
      bool s11Ok = true, sawOverlap = false;
      uint64_t waitResults[kFlagcxTestWaitResultWords *
                           FLAGCX_DEVICE_CTA_COUNT] = {};
      for (int iteration = 0; iteration < signalOptions.repeats; ++iteration) {
        resources.check(devHandle->deviceMemset(
            devResults, 0, sizeof(waitResults), flagcxMemDevice, stream));
        launchKernelNetWaitSignalFlushS(
            devCommPtr, stream, (uint64_t *)devResults, signalOptions.skew);
        resources.check(devHandle->streamSynchronize(stream));
        resources.check(devHandle->deviceMemcpy(
            waitResults, devResults, sizeof(waitResults),
            flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));
        s11Ok &= flagcxWaitSignalResults(waitResults, FLAGCX_DEVICE_CTA_COUNT,
                                         totalProcs - intraSize, &sawOverlap);
      }
      s11Ok &=
          flagcxSignalOverlapResult(sawOverlap, signalOptions.skew, splitComm);
      allInterPass &= s11Ok;
      printf("[rank %d] S11 WaitSignalComposite: %s\n", proc,
             s11Ok ? "PASS" : "FAIL");
      fflush(stdout);
      MPI_Barrier(MPI_COMM_WORLD);
    }

    // --- S12: Inter Barrier (InterBarrierStress) ---
    if (!s1Skip) {
      resources.check(devHandle->deviceMemset(devResults, 0, 4 * sizeof(int),
                                              flagcxMemDevice, stream));
      MPI_Barrier(MPI_COMM_WORLD);
      launchKernelInterBarrierS(devCommPtr, devResults, 3, stream);
      resources.check(devHandle->streamSynchronize(stream));

      int hostRes[1] = {0};
      resources.check(devHandle->deviceMemcpy(
          hostRes, devResults, sizeof(int), flagcxMemcpyDeviceToHost, stream));
      resources.check(devHandle->streamSynchronize(stream));
      printf("[rank %d] S12 InterBarrier: %s\n", proc,
             hostRes[0] == 1 ? "PASS" : (hostRes[0] == -1 ? "SKIP" : "FAIL"));
      fflush(stdout);
      MPI_Barrier(MPI_COMM_WORLD);
    }

    // --- S13: World Barrier (sync + arrive/wait split) ---
    if (!s1Skip) {
      MPI_Barrier(MPI_COMM_WORLD);
      launchKernelWorldBarrierS(devCommPtr, stream);
      resources.check(devHandle->streamSynchronize(stream));

      printf("[rank %d] S13 WorldBarrier: PASS\n", proc);
      fflush(stdout);
      MPI_Barrier(MPI_COMM_WORLD);
    }

    // --- S14: AlltoAll (one-sided composite) ---
    if (!s1Skip) {
      initSend(countPerPeer);
      resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                              flagcxMemDevice, stream));
      MPI_Barrier(MPI_COMM_WORLD);

      launchKernelNetOneSidedAlltoAllS(devCommPtr, sendMemPtr, recvMemPtr,
                                       countPerPeer, stream);
      resources.check(devHandle->streamSynchronize(stream));

      bool s14Ok = verifyAlltoAll(countPerPeer);
      printf("[rank %d] S14 OneSidedAlltoAll: %s\n", proc,
             s14Ok ? "PASS" : "FAIL");
      reporter.report("S14", size, s14Ok ? "PASS" : "FAIL");
      fflush(stdout);
      allInterPass &= s14Ok;
      MPI_Barrier(MPI_COMM_WORLD);
    } else {
      reporter.report("S14", size, "SKIP");
    }

    // --- S15: AlltoAll (two-sided, commented) ---

    if (proc == 0)
      printf("#\n");

    MPI_Barrier(MPI_COMM_WORLD);
  }

  // =========================================================================
  // Summary
  // =========================================================================
  MPI_Barrier(MPI_COMM_WORLD);

  int allPass = s1Pass && s2Pass && allInterPass;
  int globalPass = 0;
  MPI_Allreduce(&allPass, &globalPass, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

  printf("[rank %d] === Overall: %s ===\n", proc, globalPass ? "PASS" : "FAIL");

  // One checked cleanup path serves successful and failed runs.
  resources.check(resources.finish());
#if defined(FLAGCX_TEST_ALLOCATOR_SHMEM) && defined(USE_DU_ADAPTOR)
  flagcxDushmemFinalizeDeviceState();
#endif
  return globalPass ? 0 : 1;
}

int main(int argc, char *argv[]) {
  return deviceApiTestMain(argc, argv, runDeviceApiTest);
}
