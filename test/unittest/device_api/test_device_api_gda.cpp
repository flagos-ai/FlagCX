/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 * Standalone GDA test entry. --synthetic uses a GPU with synthetic SQ/CQ and
 * no NIC. The default mode runs real MPI/NIC integration with explicit GDA.
 ************************************************************************/
#include "check.h"
#include "device_api/comm_traits.h"
#include "device_api/devnet/xpu_netio_gda_host.h"
#include "device_api_report.h"
#include "device_api_test_session.hpp"
#include "device_api_window.h"
#include "flagcx.h"
#include "flagcx_device_api.h"
#include "flagcx_kernel.h"
#include "global_comm.h"
#include "net_gda_test.h"
#include "utils.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#define DATATYPE flagcxFloat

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

static void printSkip(const char *name, const char *reason, int rank) {
  printf("[rank %d] %-30s SKIP (%s)\n", rank, name, reason);
}

static flagcxResult_t synchronizeGdaTest(flagcxDeviceHandle_t device,
                                         flagcxStream_t stream,
                                         flagcxDevComm_t comm) {
  FLAGCXCHECK(device->streamSynchronize(stream));
  if (comm->netUseGda != 0)
    return XpuNetioGda::pollError(comm);

  return flagcxSuccess;
}

static void printResult(const char *name, bool ok, int rank) {
  printf("[rank %d] %-30s %s\n", rank, name, ok ? "PASS" : "FAIL");
}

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
    printf("Error: invalid message-size range\n");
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

  int nGpu;
  resources.check(devHandle->getDeviceCount(&nGpu));
  resources.check(nGpu > 0 ? flagcxSuccess : flagcxInvalidArgument);
  resources.check(devHandle->setDevice(worldRank % nGpu));

  flagcxResult_t uniqueStatus = flagcxSuccess;
  if (proc == 0)
    uniqueStatus = flagcxGetUniqueId(&uniqueId);
  resources.check(uniqueStatus);
  MPI_Bcast((void *)&uniqueId, sizeof(flagcxUniqueId), MPI_BYTE, 0, splitComm);
  MPI_Barrier(MPI_COMM_WORLD);

  resources.checkInit(flagcxCommInitRank(&comm, totalProcs, &uniqueId, proc));

  int intraSize = comm->localRanks;
  int nNodes = 0;
  if (intraSize > 0 && totalProcs % intraSize == 0)
    nNodes = totalProcs / intraSize;
  if (nNodes < 2) {
    if (proc == 0) {
      printf("ERROR: inter test requires at least two logical nodes; "
             "totalRanks=%d intraSize=%d\n",
             totalProcs, intraSize);
    }
    return 1;
  }

  if (maxBytes < static_cast<size_t>(totalProcs) * sizeof(float) ||
      maxBytes > std::numeric_limits<size_t>::max() -
                     static_cast<size_t>(totalProcs) * sizeof(uint64_t)) {
    fprintf(stderr, "Message buffers must hold at least one float per rank\n");
    MPI_Abort(splitComm, 1);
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
  resources.check(devHandle->deviceMalloc((void **)&dResultBuf,
                                          sizeof(flagcxNetGdaVisibilityResult),
                                          flagcxMemDevice, NULL));
  uint64_t hResultBuf[4] = {};

  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.intraBarrierCount = 1;
  reqs.interBarrierCount = 1;
  reqs.interContextCount = 1;
  reqs.interSignalCount = 3;
  reqs.interCounterCount = 0;
  reqs.interForceEnable = true;
  int gdaEnabled = 0;
  resources.check(flagcxReadGdaConfig(&gdaEnabled));
  // Agree explicit selection before any rank enters collective creation.
  resources.check(gdaEnabled ? flagcxSuccess : flagcxInvalidArgument);
  auto &devComm = resources.devComm;
  resources.check(flagcxDevCommCreate(comm, &reqs, &devComm));

  resources.check(devComm->netUseGda && devComm->contextCount == 1
                      ? flagcxSuccess
                      : flagcxInvalidArgument);
  unsigned capabilities = 0, requiredAlignment = 0;
  uint32_t *errorFlag = nullptr;
  uint64_t maxChunkBytes = 0;
  resources.check(XpuNetioGda::queryComm(devComm, &capabilities, &errorFlag,
                                         &maxChunkBytes, &requiredAlignment));
  const bool validProfile =
      errorFlag && requiredAlignment && requiredAlignment <= (1u << 20) &&
      (requiredAlignment & (requiredAlignment - 1)) == 0 &&
      maxChunkBytes >= requiredAlignment;
  resources.check(validProfile ? flagcxSuccess : flagcxInvalidArgument);
  unsigned commonCapabilities = 0, commonAlignment = 0;
  MPI_Allreduce(&capabilities, &commonCapabilities, 1, MPI_UNSIGNED, MPI_BAND,
                splitComm);
  MPI_Allreduce(&requiredAlignment, &commonAlignment, 1, MPI_UNSIGNED, MPI_MAX,
                splitComm);
  requiredAlignment = commonAlignment;
  uint64_t commonMaxChunk = 0;
  MPI_Allreduce(&maxChunkBytes, &commonMaxChunk, 1, MPI_UINT64_T, MPI_MIN,
                splitComm);
  const unsigned required = DefaultNetGdaPut | DefaultNetGdaSignal |
                            DefaultNetGdaSignalCompletion | DefaultNetGdaFlush |
                            DefaultNetGdaBarrier;
  const bool supportsSignal = (commonCapabilities & required) == required;
  const bool supportsPutValue =
      (commonCapabilities & DefaultNetGdaPutValue) != 0;
  const size_t gdaChunkBytes = static_cast<size_t>(
      std::min<uint64_t>(commonMaxChunk,
                         std::max<uint64_t>(requiredAlignment, 3072)) /
      requiredAlignment * requiredAlignment);
  resources.check(XpuNetioGda::clearError(devComm));

  resources.memAllocator = flagcxMemCCL;
  const auto &memAllocator = resources.memAllocator;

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

  if (proc == 0 && color == 0) {
    printf("# FlagCX independent GDA Device API integration\n");
    printf("# nRanks=%d contexts=1 CTA=1 signals=3 counters=0\n", totalProcs);
  }
  resources.check(deviceApiReportWindowMode(comm, winFlags));
  printSkip("Reset", "GDA uses cumulative signals", proc);
  printSkip("CounterPipeline", "GDA counter completion unsupported", proc);
  printSkip("MultiContextPutRelease", "GDA currently supports one context",
            proc);
  printSkip("Get/Shadow/TwoSided", "public GDA operations unsupported", proc);

  // Use the communicator's published context array for the IR comparison.
  void *irComm = nullptr;
  if (supportsSignal) {
    resources.check(flagcxDevCommGetDevicePtr(devComm, &irComm));
    if (!irComm)
      MPI_Abort(splitComm, 1);
  }

  // --- K1: DevNetGetFromComm ---
  bool allPass = true;
  resources.check(devHandle->deviceMemset(dResultBuf, 0, 4 * sizeof(uint64_t),
                                          flagcxMemDevice, stream));
  resources.check(
      launchKernelGdaGetFromComm(devComm, (int *)dResultBuf, stream));
  resources.check(synchronizeGdaTest(devHandle, stream, devComm));
  resources.check(devHandle->deviceMemcpy(hResultBuf, dResultBuf,
                                          2 * sizeof(int),
                                          flagcxMemcpyDeviceToHost, stream));
  resources.check(synchronizeGdaTest(devHandle, stream, devComm));
  {
    int *k1Res = (int *)hResultBuf;
    bool k1Ok = (k1Res[0] == 1);
    allPass &= k1Ok;
    if (proc == 0 && color == 0)
      printf("  %-30s %s (intraSize=%d)\n", "K1 DevNetGetFromComm",
             k1Ok ? "PASS" : "FAIL", k1Res[1]);
  }

  const size_t warmupCount = maxBytes / sizeof(float) / (size_t)totalProcs;
  if (supportsSignal && warmupCount * sizeof(float) <= commonMaxChunk &&
      (warmupCount * sizeof(float)) % requiredAlignment == 0) {
    initSendBuff(sendBuff, warmupCount, totalProcs, proc, devHandle, stream,
                 hostBuff);
    resources.check(devHandle->deviceMemset(recvBuff, 0, maxBytes,
                                            flagcxMemDevice, stream));
    for (int i = 0; i < numWarmupIters; ++i) {
      resources.check(launchKernelGdaPutSignalInc(sendMem, recvMem, warmupCount,
                                                  DATATYPE, devComm, stream));
      resources.check(synchronizeGdaTest(devHandle, stream, devComm));
    }
  }
  MPI_Barrier(splitComm);
  unsigned alltoallRuns = 0;

  // Main test loop
  const DeviceApiReporter reporter("test_device_api_gda", proc);

  for (size_t size = minBytes; size <= maxBytes; size *= (size_t)stepFactor) {
    size_t countPerPeer = size / sizeof(float) / (size_t)totalProcs;
    if (countPerPeer == 0)
      countPerPeer = 1;
    size_t floatSize = (size_t)totalProcs * countPerPeer * sizeof(float);

    if (proc == 0 && color == 0)
      printf("# Size = %zu bytes, countPerPeer = %zu\n", size, countPerPeer);

    MPI_Barrier(MPI_COMM_WORLD);

    const bool payloadSupported =
        supportsSignal &&
        (countPerPeer * sizeof(float)) % requiredAlignment == 0 &&
        countPerPeer * sizeof(float) <= commonMaxChunk;
    if (payloadSupported) {
      for (int useIr = 0; useIr < 2; ++useIr) {
        resources.check(devHandle->deviceMemset(dResultBuf, 0, sizeof(uint64_t),
                                                flagcxMemDevice, stream));
        initSendBuff(sendBuff, countPerPeer, totalProcs, proc, devHandle,
                     stream, hostBuff);
        resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                                flagcxMemDevice, stream));
        resources.check(launchKernelGdaPutSignalInc(
            sendMem, recvMem, countPerPeer, DATATYPE, devComm, stream,
            useIr ? irComm : nullptr, (uint64_t *)dResultBuf));
        resources.check(synchronizeGdaTest(devHandle, stream, devComm));
        resources.check(devHandle->deviceMemcpy(
            hostBuff, recvBuff, floatSize, flagcxMemcpyDeviceToHost, stream));
        resources.check(synchronizeGdaTest(devHandle, stream, devComm));
        resources.check(
            devHandle->deviceMemcpy(hResultBuf, dResultBuf, sizeof(uint64_t),
                                    flagcxMemcpyDeviceToHost, stream));
        resources.check(synchronizeGdaTest(devHandle, stream, devComm));
        bool k3Ok = hResultBuf[0] == 1 &&
                    verifyAlltoAll((const float *)hostBuff, countPerPeer,
                                   totalProcs, proc);
        printResult(useIr ? "K3 Unified PutSigInc" : "K3 PutSigInc", k3Ok,
                    proc);
        allPass &= k3Ok;
        if (!useIr)
          MPI_Barrier(splitComm);
      }
    } else {
      printSkip("K3 PutSigInc", "public SignalInc unavailable", proc);
    }
    MPI_Barrier(splitComm);

    if (payloadSupported) {
      // --- K4: Put + SigAdd ---
      initSendBuff(sendBuff, countPerPeer, totalProcs, proc, devHandle, stream,
                   hostBuff);
      resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                              flagcxMemDevice, stream));
      resources.check(launchKernelGdaPutSignalAdd(
          sendMem, recvMem, countPerPeer, DATATYPE, devComm, stream));
      resources.check(synchronizeGdaTest(devHandle, stream, devComm));
      resources.check(devHandle->deviceMemcpy(
          hostBuff, recvBuff, floatSize, flagcxMemcpyDeviceToHost, stream));
      resources.check(synchronizeGdaTest(devHandle, stream, devComm));
      bool k4Ok = verifyAlltoAll((const float *)hostBuff, countPerPeer,
                                 totalProcs, proc);
      printResult("K4 PutSigAdd", k4Ok, proc);
      allPass &= k4Ok;
    } else {
      printSkip("K4 PutSigAdd", "public SignalAdd unavailable", proc);
    }
    MPI_Barrier(splitComm);

    if (payloadSupported) {
      // --- K6: Put(None) + Flush + Signal (PutFlushSignalComposite) ---
      initSendBuff(sendBuff, countPerPeer, totalProcs, proc, devHandle, stream,
                   hostBuff);
      resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                              flagcxMemDevice, stream));
      resources.check(launchKernelGdaFlushDecouple(
          sendMem, recvMem, countPerPeer, DATATYPE, devComm, stream));
      resources.check(synchronizeGdaTest(devHandle, stream, devComm));
      resources.check(devHandle->deviceMemcpy(
          hostBuff, recvBuff, floatSize, flagcxMemcpyDeviceToHost, stream));
      resources.check(synchronizeGdaTest(devHandle, stream, devComm));
      bool k6Ok = verifyAlltoAll((const float *)hostBuff, countPerPeer,
                                 totalProcs, proc);
      printResult("K6 PutFlushSignalComposite", k6Ok, proc);
      allPass &= k6Ok;
    } else {
      printSkip("K6 PutFlushSignalComposite",
                "public standalone signal unavailable", proc);
    }
    MPI_Barrier(splitComm);

    if (supportsPutValue && supportsSignal) {
      // --- K7: PutValue ---
      resources.check(devHandle->deviceMemset(
          (char *)recvBuff + putValBase, 0,
          (size_t)totalProcs * sizeof(uint64_t), flagcxMemDevice, stream));
      resources.check(
          launchKernelGdaPutValue(recvMem, devComm, stream, putValBase));
      resources.check(synchronizeGdaTest(devHandle, stream, devComm));
      resources.check(devHandle->deviceMemcpy(
          (char *)hostBuff + putValBase, (char *)recvBuff + putValBase,
          (size_t)totalProcs * sizeof(uint64_t), flagcxMemcpyDeviceToHost,
          stream));
      resources.check(synchronizeGdaTest(devHandle, stream, devComm));
      bool k7Ok = verifyPutValue(hostBuff, putValBase, totalProcs, proc);
      printResult("K7 PutValue", k7Ok, proc);
      allPass &= k7Ok;
    } else {
      printSkip("K7 PutValue",
                "this case requires putValue plus public signals", proc);
    }
    MPI_Barrier(splitComm);

    if (supportsSignal) {
      // --- K9: Signal (standalone SigInc + SigAdd) ---
      resources.check(launchKernelGdaSignal(devComm, stream));
      resources.check(synchronizeGdaTest(devHandle, stream, devComm));
      printResult("K9 Signal", true, proc); // hang-free = PASS
    } else {
      printSkip("K9 Signal", "public SignalInc/Add unavailable", proc);
    }
    MPI_Barrier(splitComm);

    if (supportsSignal) {
      // --- K11: WaitSignal + Flush (smoke) ---
      resources.check(launchKernelGdaWaitSignalFlush(devComm, stream));
      resources.check(synchronizeGdaTest(devHandle, stream, devComm));
      printResult("K11 WaitSignalFlushSmoke", true, proc); // hang-free = PASS
    } else {
      printSkip("K11 WaitSignalFlushSmoke", "public signal wait unavailable",
                proc);
    }
    MPI_Barrier(splitComm);

    // --- K12: Inter Barrier ---
    resources.check(devHandle->deviceMemset(dResultBuf, 0, 4 * sizeof(uint64_t),
                                            flagcxMemDevice, stream));
    resources.check(
        launchKernelGdaInterBarrier(devComm, (int *)dResultBuf, 3, stream));
    resources.check(synchronizeGdaTest(devHandle, stream, devComm));
    resources.check(devHandle->deviceMemcpy(hResultBuf, dResultBuf,
                                            sizeof(uint64_t),
                                            flagcxMemcpyDeviceToHost, stream));
    resources.check(synchronizeGdaTest(devHandle, stream, devComm));
    {
      int barResult = (int)hResultBuf[0];
      bool k12Ok = (barResult == 1);
      printResult("K12 InterBarrier", k12Ok, proc);
      allPass &= k12Ok;
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // --- K13: World Barrier ---
    resources.check(devHandle->deviceMemset(dResultBuf, 0, 4 * sizeof(uint64_t),
                                            flagcxMemDevice, stream));
    resources.check(
        launchKernelGdaWorldBarrier(devComm, (int *)dResultBuf, stream));
    resources.check(synchronizeGdaTest(devHandle, stream, devComm));
    resources.check(devHandle->deviceMemcpy(hResultBuf, dResultBuf,
                                            sizeof(uint64_t),
                                            flagcxMemcpyDeviceToHost, stream));
    resources.check(synchronizeGdaTest(devHandle, stream, devComm));
    {
      bool k13Ok = ((int)hResultBuf[0] == 1);
      printResult("K13 WorldBarrier", k13Ok, proc);
      allPass &= k13Ok;
    }
    MPI_Barrier(MPI_COMM_WORLD);

    // --- K14: AlltoAll (GDA notification and immediate cached-load validation)
    // ---
    if (supportsSignal &&
        (countPerPeer * sizeof(float)) % requiredAlignment == 0) {
      initSendBuff(sendBuff, countPerPeer, totalProcs, proc, devHandle, stream,
                   hostBuff);
      resources.check(devHandle->deviceMemset(recvBuff, 0, floatSize,
                                              flagcxMemDevice, stream));
      {
        static_assert(sizeof(flagcxNetGdaVisibilityResult) ==
                          sizeof(hResultBuf),
                      "diagnostic buffer size");
        resources.check(devHandle->deviceMemset(
            dResultBuf, 0, sizeof(hResultBuf), flagcxMemDevice, stream));
        resources.check(devHandle->deviceMemset(
            dResultBuf + 3, 0xff, sizeof(uint64_t), flagcxMemDevice, stream));
        // Small aligned chunks exercise multiple notifications and tails.
        resources.check(launchKernelGdaAlltoAll(
            sendMem, recvMem, countPerPeer, DATATYPE, devComm, stream,
            std::min(gdaChunkBytes, countPerPeer * sizeof(float)),
            reinterpret_cast<flagcxNetGdaVisibilityResult *>(dResultBuf)));
      }
      resources.check(synchronizeGdaTest(devHandle, stream, devComm));
      resources.check(devHandle->deviceMemcpy(
          hostBuff, recvBuff, floatSize, flagcxMemcpyDeviceToHost, stream));
      resources.check(synchronizeGdaTest(devHandle, stream, devComm));
      bool k14Ok = verifyAlltoAll((const float *)hostBuff, countPerPeer,
                                  totalProcs, proc);
      {
        flagcxNetGdaVisibilityResult result{};
        resources.check(
            devHandle->deviceMemcpy(&result, dResultBuf, sizeof(result),
                                    flagcxMemcpyDeviceToHost, stream));
        resources.check(synchronizeGdaTest(devHandle, stream, devComm));
        const bool visible =
            result.checkedBytes == floatSize && result.mismatchCount == 0;
        printResult("K14 GPU payload after signal", visible, proc);
        if (!visible)
          fprintf(stderr,
                  "[rank %d] GDA immediate payload check: checked=%llu "
                  "mismatches=%llu first=%llu\n",
                  proc, (unsigned long long)result.checkedBytes,
                  (unsigned long long)result.mismatchCount,
                  (unsigned long long)result.firstMismatchOffset);
        k14Ok &= visible;
      }
      printResult("K14 OneSidedAlltoAll", k14Ok, proc);
      reporter.report("K14", size, k14Ok ? "PASS" : "FAIL");
      allPass &= k14Ok;
      ++alltoallRuns;
    } else {
      printSkip("K14 OneSidedAlltoAll", "message violates provider alignment",
                proc);
      reporter.report("K14", size, "SKIP");
    }
    MPI_Barrier(splitComm);

    if (proc == 0 && color == 0)
      printf("#\n");

    MPI_Barrier(MPI_COMM_WORLD);
    if (size > maxBytes / static_cast<size_t>(stepFactor))
      break;
  }

  if (alltoallRuns == 0) {
    fprintf(stderr, "GDA suite did not execute an aligned AlltoAll case\n");
    allPass = false;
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
  if (argc == 2 && strcmp(argv[1], "--synthetic") == 0) {
    runGdaPutSignalTests();
    runGdaWaitControlTests();
    return 0;
  }
  return deviceApiTestMain(argc, argv, runDeviceApiTest);
}
