/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Device IR Unified Inter Suite Tests — INTER + WORLD teams
 * Tests one-sided operations with inter-node communication.
 *
 * Tests S16–S25 (INTER + WORLD teams across cooperative variants):
 *   S16: DevBarrier — INTER + WORLD (merged)
 *   S17: DevTeamResolution — INTER + WORLD
 *   S18: DevPut — INTER + WORLD
 *   S19: DevGet — INTER + WORLD
 *   S20: DevSignalStandalone — INTER + WORLD
 *   S21: DevPutSignalWait — INTER + WORLD
 *   S22: DevPut_RSig — INTER + WORLD
 *   S23: DevPutCounter — INTER + WORLD
 *   S24: DevPutValue_RSig — INTER + WORLD
 *   S25: DevSignalShadowFlush — INTER + WORLD
 *
 * Requirements:
 *   - Multi-node with 2+ nodes (requires INTER team)
 *   - FLAGCX_USE_HETERO_COMM=1 (for DevComm)
 *
 * Usage: mpirun -np N ./test_device_ir_unified_inter [options]
 *   -b <minbytes>  -e <maxbytes>  -f <stepfactor>
 ************************************************************************/

#include "check.h"
#include "device_api_report.h"
#include "device_api_test_buffer.h"
#include "device_api_test_session.hpp"
#include "device_ir.h"
#include "device_signal_test.h"
#include "flagcx.h"
#include "flagcx_kernel.h"
#include "global_comm.h"
#include "tools.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>

constexpr int kUnifiedIrSignalComboCount = 12;
constexpr int kUnifiedIrS23ComboCount = 18;
constexpr int kUnifiedIrInterTeamResolutionComboCount = 9;

// ===========================================================================
// Main test driver
// ===========================================================================

static int runDeviceApiTest(int argc, char *argv[],
                            DeviceApiTestSession &resources) {
  auto &devHandle = resources.devHandle;
  auto &comm = resources.comm;
  flagcxUniqueId uniqueId;

  int worldSize = 1, worldRank = 0;
  int totalProcs = 1, proc = 0;
#define RPRINTF(...)                                                           \
  do {                                                                         \
    printf("[rank %d] ", proc);                                                \
    printf(__VA_ARGS__);                                                       \
    fflush(stdout);                                                            \
  } while (0)
  auto &splitComm = resources.group;
  uint64_t splitMask = 0;
  int color = 0;
  initMpiEnv(argc, argv, worldRank, worldSize, proc, totalProcs, color,
             splitComm, splitMask);
  resources.check(flagcxDeviceHandleInit(&devHandle));
  const auto signalOptions = flagcxSignalTestOptions(splitComm);

  parser args(argc, argv);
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

  // Create DevComm with signal/counter/barrier slots
  // Signal variants use 12 slots; S23 uses 18 signal/counter slots.
  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.barrierCount = FLAGCX_DEVICE_CTA_COUNT;
  reqs.intraBarrierCount = FLAGCX_DEVICE_CTA_COUNT;
  reqs.interBarrierCount = FLAGCX_DEVICE_CTA_COUNT;
  reqs.interContextCount = signalOptions.contexts;
  reqs.interSignalCount = kFlagcxTestUnifiedCompletionCount;
  reqs.interCounterCount = kFlagcxTestUnifiedCompletionCount;

  auto &devComm = resources.devComm;
  resources.check(flagcxDevCommCreate(comm, &reqs, &devComm));

  // Allocate send/recv buffers for S23, the largest combination matrix.
  if (maxBytes > SIZE_MAX / kFlagcxTestUnifiedCompletionCount)
    MPI_Abort(MPI_COMM_WORLD, 1);
  size_t bufSize = std::max(maxBytes, size_t(sizeof(uint64_t))) *
                   kFlagcxTestUnifiedCompletionCount;
  bufSize = std::max(bufSize, deviceApiUnifiedBufferSize(
                                   maxBytes, size_t(totalProcs), 9));
  auto &sendBuff = resources.sendBuff;
  auto &recvBuff = resources.recvBuff;
#ifdef FLAGCX_TEST_ALLOCATOR_SHMEM
  resources.memAllocator = flagcxMemSHMEM;
  const auto &memAllocator = resources.memAllocator;
#else
  resources.memAllocator = flagcxMemCCL;
  const auto &memAllocator = resources.memAllocator;
#endif
  resources.check(flagcxMemAlloc(&sendBuff, bufSize, memAllocator));
  resources.check(flagcxMemAlloc(&recvBuff, bufSize, memAllocator));

  // Register symmetric windows
  auto &sendWin = resources.sendWin;
  auto &recvWin = resources.recvWin;
  resources.check(flagcxCommWindowRegister(comm, sendBuff, bufSize, &sendWin,
                                           flagcxTestWindowFlags(),
                                           memAllocator));
  resources.check(flagcxCommWindowRegister(comm, recvBuff, bufSize, &recvWin,
                                           flagcxTestWindowFlags(),
                                           memAllocator));

  // Create DevMem handles
  auto &sendMem = resources.sendMem;
  auto &recvMem = resources.recvMem;
  resources.check(
      flagcxDevMemCreate(comm, sendBuff, bufSize, sendWin, &sendMem));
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
      (void **)&devResults, 256 * sizeof(int), flagcxMemDevice, NULL));

#ifndef FLAGCX_TEST_NO_ATOMIC_COMPLETION
  resources.check(devHandle->deviceMemset(devResults, 0, sizeof(int),
                                          flagcxMemDevice, stream));
  launchKernelSignalTestContextCountS(devCommPtr, devResults, stream);
  resources.check(devHandle->streamSynchronize(stream));
  int actualContexts = 0;
  resources.check(devHandle->deviceMemcpy(&actualContexts, devResults,
                                          sizeof(int), flagcxMemcpyDeviceToHost,
                                          stream));
  resources.check(devHandle->streamSynchronize(stream));
  flagcxSignalTestCheckContexts(actualContexts, splitComm);
#endif

  // Host scratch mirrors the already combination-scaled device buffers.
  auto &hostSend = resources.hostSend;
  hostSend = new float[bufSize / sizeof(float)];
  auto &hostRecv = resources.hostRecv;
  hostRecv = new float[bufSize / sizeof(float)];

  // Team geometry
  int intraSize = comm->localRanks;
  int intraRank = comm->localRank;
  int nNodes = totalProcs / intraSize;
  int nodeIdx = proc / intraSize;

  if (proc == 0) {
    printf("=== Device IR Unified Inter Suite (INTER + WORLD teams) ===\n");
    printf("Ranks: %d, Nodes: %d, IntraSize: %d\n", totalProcs, nNodes,
           intraSize);
    if (FLAGCX_TEST_UNIFIED_INTER_PUT_COOP_EXPECTED_MASK ==
        FLAGCX_TEST_UNIFIED_PUT_COOP_ALL_MASK) {
      printf("S21-S22 expected cases: THREAD/WARP/BLOCK x 2 variants x "
             "INTER/WORLD\n");
      printf("S23 expected cases: THREAD/WARP/BLOCK x 3 variants x "
             "INTER/WORLD\n\n");
    } else {
      printf("S21-S22 expected cases: WARP/BLOCK x 2 variants x "
             "INTER/WORLD\n");
      printf("S23 expected cases: WARP/BLOCK x 3 variants x INTER/WORLD\n");
      printf("S21-S23 unsupported coop cases: THREAD x INTER/WORLD\n\n");
    }
  }

  if (nNodes < 2) {
    if (proc == 0) {
      printf("ERROR: Inter suite requires multi-node setup (nNodes >= 2)\n");
      printf("Current configuration: nNodes = %d\n", nNodes);
    }
    return 1;
  }

  bool allPass = true;
  const uint32_t expectedPutCoopMask =
      FLAGCX_TEST_UNIFIED_INTER_PUT_COOP_EXPECTED_MASK;
  const uint32_t expectedPutCounterMask =
      FLAGCX_TEST_UNIFIED_INTER_PUT_COUNTER_EXPECTED_MASK;
  // Each completion scenario must publish a verdict from every CTA.
  int zeroResults[kFlagcxTestUnifiedCtas] = {};

  // =========================================================================
  // Main test loop
  // =========================================================================
  DeviceApiRepeatedReporter reporter("test_device_ir_unified_inter", proc,
                                     signalOptions.repeats);

  for (int iteration = 0; iteration < signalOptions.repeats; ++iteration) {
    for (size_t size = minBytes; size <= maxBytes; size *= (size_t)stepFactor) {
      size_t count = size / sizeof(float);
      if (count == 0)
        count = 1;
      size_t bytes = count * sizeof(float);

      if (proc == 0 && iteration == 0)
        printf("# Size = %zu bytes, count = %zu\n", bytes, count);

      MPI_Barrier(MPI_COMM_WORLD);

      // =======================================================================
      // S16: DevBarrier — 3 coop kinds × 2 teams × 2 forms = 12 cases
      // =======================================================================
      {
        int hostResults[4];
        bool s16Pass = true;

        // Sub-block A: BarrierSync
        resources.check(devHandle->deviceMemset(
            devResults, 0, FLAGCX_DEVICE_CTA_COUNT * sizeof(int),
            flagcxMemDevice, stream));
        launchKernelDevBarrierInterWorldS(devCommPtr, devResults, stream);
        resources.check(devHandle->streamSynchronize(stream));
        resources.check(
            devHandle->deviceMemcpy(hostResults, devResults, 4 * sizeof(int),
                                    flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));
        for (int i = 0; i < 4; i++) {
          if (hostResults[i] != 1) {
            s16Pass = false;
            break;
          }
        }
        MPI_Barrier(MPI_COMM_WORLD);

        // Sub-block B: BarrierArrive + BarrierWait (split)
        resources.check(devHandle->deviceMemset(
            devResults, 0, FLAGCX_DEVICE_CTA_COUNT * sizeof(int),
            flagcxMemDevice, stream));
        launchKernelDevBarrierArriveWaitInterWorldS(devCommPtr, devResults,
                                                    stream);
        resources.check(devHandle->streamSynchronize(stream));
        resources.check(
            devHandle->deviceMemcpy(hostResults, devResults, 4 * sizeof(int),
                                    flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));
        for (int i = 0; i < 4; i++) {
          if (hostResults[i] != 1) {
            s16Pass = false;
            break;
          }
        }

        RPRINTF("S16 DevBarrier(INTER+WORLD): %s\n", s16Pass ? "PASS" : "FAIL");
        reporter.report("S16", size, s16Pass ? "PASS" : "FAIL");
        allPass &= s16Pass;
        MPI_Barrier(MPI_COMM_WORLD);
      }

      // =======================================================================
      // S17: DevTeamResolution — 3 coop × INTER/WORLD/INTRA = 9 cases
      // =======================================================================
      {
        int maxRanks = totalProcs;
        if (nNodes > maxRanks)
          maxRanks = nNodes;
        size_t s17Size =
            kUnifiedIrInterTeamResolutionComboCount * maxRanks * sizeof(float);

        // Keep rank 0 distinguishable from the zero-initialized receive buffer.
        float myTag = (float)(proc + 1);
        resources.check(devHandle->deviceMemcpy(
            sendBuff, &myTag, sizeof(float), flagcxMemcpyHostToDevice, stream));
        resources.check(devHandle->deviceMemset(recvBuff, 0, s17Size,
                                                flagcxMemDevice, stream));
        resources.check(devHandle->deviceMemset(devResults, 0, sizeof(int),
                                                flagcxMemDevice, stream));
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        launchKernelDevTeamResolutionInterWorldS(
            devCommPtr, recvMemPtr, sendMemPtr, devResults, stream);
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        int hostRes = 0;
        resources.check(
            devHandle->deviceMemcpy(&hostRes, devResults, sizeof(int),
                                    flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        float *s17Recv =
            new float[kUnifiedIrInterTeamResolutionComboCount * maxRanks];
        resources.check(devHandle->deviceMemcpy(
            s17Recv, recvBuff, s17Size, flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        bool s17Pass = (hostRes == 1);
        int prevNode = (nodeIdx + nNodes - 1) % nNodes;
        int prevWorld = (proc + totalProcs - 1) % totalProcs;

        for (int combo = 0; combo < 6 && s17Pass; combo++) {
          int teamIdx = combo % 2; // 0=INTER, 1=WORLD
          size_t baseOff = combo * maxRanks;

          if (teamIdx == 0) { // INTER
            float expected = (float)(prevNode * intraSize + intraRank + 1);
            if (s17Recv[baseOff + prevNode] != expected) {
              s17Pass = false;
            }
          } else { // WORLD
            float expected = (float)(prevWorld + 1);
            if (s17Recv[baseOff + prevWorld] != expected) {
              s17Pass = false;
            }
          }
        }

        // Combinations 6-8 are THREAD/WARP/BLOCK INTRA rings on the same
        // virtual-node topology.  They specifically cover ranks on node 1,
        // where worldRank != intraRank.
        int prevIntra = (intraRank + intraSize - 1) % intraSize;
        for (int combo = 6;
             combo < kUnifiedIrInterTeamResolutionComboCount && s17Pass;
             combo++) {
          float expected = (float)(nodeIdx * intraSize + prevIntra + 1);
          if (s17Recv[combo * maxRanks + prevIntra] != expected) {
            s17Pass = false;
          }
        }

        RPRINTF("S17 DevTeamResolution(INTER+WORLD+INTRA-locality): %s\n",
                s17Pass ? "PASS" : "FAIL");
        reporter.report("S17", size, s17Pass ? "PASS" : "FAIL");
        allPass &= s17Pass;
        delete[] s17Recv;
        MPI_Barrier(MPI_COMM_WORLD);
      }

      // =======================================================================
      // S18: DevPut + DevPutValue — INTER + WORLD
      // =======================================================================
      {
        // --- Sub-block A: DevPut ---
        for (size_t i = 0; i < 6 * count; i++)
          hostSend[i] = (float)(proc * 1000 + i);
        resources.check(devHandle->deviceMemcpy(
            sendBuff, hostSend, 6 * bytes, flagcxMemcpyHostToDevice, stream));
        resources.check(devHandle->deviceMemset(recvBuff, 0, 6 * bytes,
                                                flagcxMemDevice, stream));
        resources.check(devHandle->deviceMemset(devResults, 0, sizeof(int),
                                                flagcxMemDevice, stream));
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        launchKernelDevPutInterWorldS(devCommPtr, recvMemPtr, sendMemPtr,
                                      devResults, bytes, stream);
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        int hostRes = 0;
        resources.check(
            devHandle->deviceMemcpy(&hostRes, devResults, sizeof(int),
                                    flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));
        resources.check(devHandle->deviceMemcpy(
            hostRecv, recvBuff, 6 * bytes, flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        bool s18Pass = (hostRes == 1);
        int prevNode = (nodeIdx + nNodes - 1) % nNodes;
        int prevWorld = (proc + totalProcs - 1) % totalProcs;
        int prevNodeBase = prevNode * intraSize + intraRank;

        for (int combo = 0; combo < 6 && s18Pass; combo++) {
          int teamIdx = combo % 2;
          size_t off = combo * count;
          int senderRank = (teamIdx == 0) ? prevNodeBase : prevWorld;
          for (size_t i = 0; i < count && s18Pass; i++) {
            float expected = (float)(senderRank * 1000 + off + i);
            if (hostRecv[off + i] != expected)
              s18Pass = false;
          }
        }

        // --- Sub-block B: DevPutValue (6 combos, scalar uint64 per slot) ---
        // Slot stride is the shared test parameter (see the intra suite): the
        // Ascend kernel isolates each 8-byte slot on its own 128-byte GM line,
        // every other backend packs dense 8-byte slots.  Kernel and oracle
        // must agree, so the switch moves both.
        constexpr size_t kPutValueStrideBytes =
#ifdef FLAGCX_ASCEND_PUTVALUE_LINE_STRIDE
            128;
#else
            sizeof(uint64_t);
#endif
        constexpr size_t kPutValueStrideWords =
            kPutValueStrideBytes / sizeof(uint64_t);
        // 0xAA sentinel: an untouched slot must not look like a landed zero.
        resources.check(devHandle->deviceMemset(
            recvBuff, 0xAA, 6 * kPutValueStrideBytes, flagcxMemDevice, stream));
        resources.check(devHandle->deviceMemset(devResults, 0, sizeof(int),
                                                flagcxMemDevice, stream));
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        launchKernelDevPutValueInterWorldS(devCommPtr, recvMemPtr, devResults,
                                           bytes, stream);
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        resources.check(
            devHandle->deviceMemcpy(&hostRes, devResults, sizeof(int),
                                    flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));
        uint64_t hostRecvV[6 * kPutValueStrideWords];
        resources.check(devHandle->deviceMemcpy(
            hostRecvV, recvBuff, 6 * kPutValueStrideBytes,
            flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));
        if (hostRes != 1)
          s18Pass = false;
        for (int combo = 0; combo < 6 && s18Pass; combo++) {
          int teamIdx = combo % 2;
          int senderRank = (teamIdx == 0) ? prevNodeBase : prevWorld;
          uint64_t expected = (uint64_t)(senderRank * 100 + combo);
          if (hostRecvV[combo * kPutValueStrideWords] != expected)
            s18Pass = false;
        }

        RPRINTF("S18 DevPut+PutValue(INTER+WORLD): %s\n",
                s18Pass ? "PASS" : "FAIL");
        reporter.report("S18", size, s18Pass ? "PASS" : "FAIL");
        allPass &= s18Pass;
        MPI_Barrier(MPI_COMM_WORLD);
      }

      // =======================================================================
      // S19: DevGet — INTER + WORLD
      // =======================================================================
#ifdef FLAGCX_TEST_NO_REMOTE_READ
      RPRINTF(
          "S19 DevGet(INTER+WORLD): SKIP (no remote read on this device)\n");
      reporter.report("S19", size, "SKIP");
      MPI_Barrier(MPI_COMM_WORLD);
#else
      {
        for (size_t i = 0; i < 6 * count; i++)
          hostSend[i] = (float)(proc * 2000 + i);
        resources.check(devHandle->deviceMemcpy(
            sendBuff, hostSend, 6 * bytes, flagcxMemcpyHostToDevice, stream));
        resources.check(devHandle->deviceMemset(recvBuff, 0, 6 * bytes,
                                                flagcxMemDevice, stream));
        resources.check(devHandle->deviceMemset(devResults, 0, sizeof(int),
                                                flagcxMemDevice, stream));
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        launchKernelDevGetInterWorldS(devCommPtr, sendMemPtr, recvMemPtr,
                                      devResults, bytes, stream);
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        int hostRes = 0;
        resources.check(
            devHandle->deviceMemcpy(&hostRes, devResults, sizeof(int),
                                    flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        resources.check(devHandle->deviceMemcpy(
            hostRecv, recvBuff, 6 * bytes, flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        bool s19Pass = (hostRes == 1);
        int nextNode = (nodeIdx + 1) % nNodes;
        int nextWorld = (proc + 1) % totalProcs;
        int nextNodeBase = nextNode * intraSize + intraRank;

        for (int combo = 0; combo < 6 && s19Pass; combo++) {
          int teamIdx = combo % 2;
          size_t off = combo * count;
          int sourceRank = (teamIdx == 0) ? nextNodeBase : nextWorld;

          for (size_t i = 0; i < count && s19Pass; i++) {
            float expected = (float)(sourceRank * 2000 + off + i);
            if (hostRecv[off + i] != expected) {
              s19Pass = false;
            }
          }
        }

        RPRINTF("S19 DevGet(INTER+WORLD): %s\n", s19Pass ? "PASS" : "FAIL");
        reporter.report("S19", size, s19Pass ? "PASS" : "FAIL");
        allPass &= s19Pass;
        MPI_Barrier(MPI_COMM_WORLD);
      }
#endif

      // =======================================================================
      // S20: DevSignalStandalone — 3 coop × 2 teams × 2 actions = 12 cases
      //      — INTER + WORLD
      // =======================================================================
      {
        resources.check(devHandle->deviceMemcpy(
            devResults, zeroResults, sizeof(zeroResults),
            flagcxMemcpyHostToDevice, stream));
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        launchKernelDevSignalStandaloneInterWorldS(devCommPtr, devResults,
                                                   stream, signalOptions.skew);
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        int hostRes[kFlagcxTestUnifiedCtas] = {};
        resources.check(
            devHandle->deviceMemcpy(hostRes, devResults, sizeof(hostRes),
                                    flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        bool s20Pass = flagcxUnifiedSignalResults(hostRes);
        RPRINTF("S20 DevSignalStandalone(INTER+WORLD): %s\n",
                s20Pass ? "PASS" : "FAIL");
        reporter.report("S20", size, s20Pass ? "PASS" : "FAIL");
        allPass &= s20Pass;
        MPI_Barrier(MPI_COMM_WORLD);
      }

      // =======================================================================
      // S21: DevPutSignalWait — INTER + WORLD (12 full combinations)
      // ResetSignal → Put → SignalInc/SignalAdd → WaitSignal → ReadSignal
      // verify
      // =======================================================================
      {
        for (size_t i = 0;
             i < kFlagcxTestUnifiedCtas * kUnifiedIrSignalComboCount * count;
             i++)
          hostSend[i] = (float)(proc * 3000 + i);
        resources.check(devHandle->deviceMemcpy(
            sendBuff, hostSend,
            kFlagcxTestUnifiedCtas * kUnifiedIrSignalComboCount * bytes,
            flagcxMemcpyHostToDevice, stream));
        resources.check(devHandle->deviceMemset(
            recvBuff, 0,
            kFlagcxTestUnifiedCtas * kUnifiedIrSignalComboCount * bytes,
            flagcxMemDevice, stream));
        resources.check(devHandle->deviceMemcpy(
            devResults, zeroResults, sizeof(zeroResults),
            flagcxMemcpyHostToDevice, stream));
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        launchKernelDevPutSignalWaitInterWorldS(devCommPtr, recvMemPtr,
                                                sendMemPtr, devResults, bytes,
                                                stream, signalOptions.skew);
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        int hostRes[kFlagcxTestUnifiedCtas] = {};
        resources.check(
            devHandle->deviceMemcpy(hostRes, devResults, sizeof(hostRes),
                                    flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        resources.check(devHandle->deviceMemcpy(
            hostRecv, recvBuff,
            kFlagcxTestUnifiedCtas * kUnifiedIrSignalComboCount * bytes,
            flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        bool s21Pass = flagcxUnifiedSignalResults(hostRes);
        int prevNode = (nodeIdx + nNodes - 1) % nNodes;
        int prevWorld = (proc + totalProcs - 1) % totalProcs;
        int prevNodeBase = prevNode * intraSize + intraRank;

        for (int payload = 0;
             payload < kFlagcxTestUnifiedCtas * kUnifiedIrSignalComboCount &&
             s21Pass;
             ++payload) {
          int combo = payload % kUnifiedIrSignalComboCount;
          if ((expectedPutCoopMask & (uint32_t{1} << combo)) == 0)
            continue;
          int teamIdx = combo % 2;
          size_t off = payload * count;
          int senderRank = (teamIdx == 0) ? prevNodeBase : prevWorld;

          for (size_t i = 0; i < count && s21Pass; i++) {
            float expected = (float)(senderRank * 3000 + off + i);
            if (hostRecv[off + i] != expected) {
              s21Pass = false;
            }
          }
        }

        RPRINTF("S21 DevPutSignalWait(INTER+WORLD): %s\n",
                s21Pass ? "PASS" : "FAIL");
        reporter.report("S21", size, s21Pass ? "PASS" : "FAIL");
        allPass &= s21Pass;
        MPI_Barrier(MPI_COMM_WORLD);
      }

      // =======================================================================
      // S22: DevPut_RSigInc + DevPut_RSigAdd — INTER + WORLD
      // ResetSignal → assert ReadSignal==0 → Put_RSigInc/RSigAdd →
      // WaitSignal → assert ReadSignal==expected
      // =======================================================================
      {
        for (size_t i = 0;
             i < kFlagcxTestUnifiedCtas * kUnifiedIrSignalComboCount * count;
             i++)
          hostSend[i] = (float)(proc * 4000 + i);
        resources.check(devHandle->deviceMemcpy(
            sendBuff, hostSend,
            kFlagcxTestUnifiedCtas * kUnifiedIrSignalComboCount * bytes,
            flagcxMemcpyHostToDevice, stream));
        resources.check(devHandle->deviceMemset(
            recvBuff, 0,
            kFlagcxTestUnifiedCtas * kUnifiedIrSignalComboCount * bytes,
            flagcxMemDevice, stream));
        resources.check(devHandle->deviceMemcpy(
            devResults, zeroResults, sizeof(zeroResults),
            flagcxMemcpyHostToDevice, stream));
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        launchKernelDevPutRSigInterWorldS(devCommPtr, recvMemPtr, sendMemPtr,
                                          devResults, bytes, stream,
                                          signalOptions.skew);
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        int hostRes[kFlagcxTestUnifiedCtas] = {};
        resources.check(
            devHandle->deviceMemcpy(hostRes, devResults, sizeof(hostRes),
                                    flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        resources.check(devHandle->deviceMemcpy(
            hostRecv, recvBuff,
            kFlagcxTestUnifiedCtas * kUnifiedIrSignalComboCount * bytes,
            flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        bool s22Pass = flagcxUnifiedSignalResults(hostRes);
        int prevNode = (nodeIdx + nNodes - 1) % nNodes;
        int prevWorld = (proc + totalProcs - 1) % totalProcs;
        int prevNodeBase = prevNode * intraSize + intraRank;

        for (int payload = 0;
             payload < kFlagcxTestUnifiedCtas * kUnifiedIrSignalComboCount &&
             s22Pass;
             ++payload) {
          int combo = payload % kUnifiedIrSignalComboCount;
          if ((expectedPutCoopMask & (uint32_t{1} << combo)) == 0)
            continue;
          int teamIdx = combo % 2;
          size_t off = payload * count;
          int senderRank = (teamIdx == 0) ? prevNodeBase : prevWorld;

          for (size_t i = 0; i < count && s22Pass; i++) {
            float expected = (float)(senderRank * 4000 + off + i);
            if (hostRecv[off + i] != expected) {
              s22Pass = false;
            }
          }
        }

        RPRINTF("S22 DevPut_RSig(INTER+WORLD): %s\n",
                s22Pass ? "PASS" : "FAIL");
        reporter.report("S22", size, s22Pass ? "PASS" : "FAIL");
        allPass &= s22Pass;
        MPI_Barrier(MPI_COMM_WORLD);
      }

      // =======================================================================
      // S23: DevPut_LCtrInc + DevPut_RSigInc_LCtrInc + DevPut_RSigAdd_LCtrInc
      //      — INTER + WORLD (counter mega-scenario)
      // ResetCounter/Signal → assert Read==0 → Put_*LCtrInc variants →
      // WaitCounter → assert ReadCounter==1 → WaitSignal (if applicable) →
      // assert ReadSignal==expected
      // =======================================================================
      {
        for (size_t i = 0;
             i < kFlagcxTestUnifiedCtas * kUnifiedIrS23ComboCount * count; i++)
          hostSend[i] = (float)(proc * 5000 + i);
        resources.check(devHandle->deviceMemcpy(
            sendBuff, hostSend,
            kFlagcxTestUnifiedCtas * kUnifiedIrS23ComboCount * bytes,
            flagcxMemcpyHostToDevice, stream));
        resources.check(devHandle->deviceMemset(
            recvBuff, 0,
            kFlagcxTestUnifiedCtas * kUnifiedIrS23ComboCount * bytes,
            flagcxMemDevice, stream));
        resources.check(devHandle->deviceMemcpy(
            devResults, zeroResults, sizeof(zeroResults),
            flagcxMemcpyHostToDevice, stream));
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        launchKernelDevPutCounterInterWorldS(devCommPtr, recvMemPtr, sendMemPtr,
                                             devResults, bytes, stream,
                                             signalOptions.skew);
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        int hostRes[kFlagcxTestUnifiedCtas] = {};
        resources.check(
            devHandle->deviceMemcpy(hostRes, devResults, sizeof(hostRes),
                                    flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        resources.check(devHandle->deviceMemcpy(
            hostRecv, recvBuff,
            kFlagcxTestUnifiedCtas * kUnifiedIrS23ComboCount * bytes,
            flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        bool s23Pass = flagcxUnifiedSignalResults(hostRes);
        int prevNode = (nodeIdx + nNodes - 1) % nNodes;
        int prevWorld = (proc + totalProcs - 1) % totalProcs;
        int prevNodeBase = prevNode * intraSize + intraRank;

        for (int payload = 0;
             payload < kFlagcxTestUnifiedCtas * kUnifiedIrS23ComboCount &&
             s23Pass;
             ++payload) {
          int combo = payload % kUnifiedIrS23ComboCount;
          if ((expectedPutCounterMask & (uint32_t{1} << combo)) == 0)
            continue;
          int teamIdx = combo % 2;
          size_t off = payload * count;
          int senderRank = (teamIdx == 0) ? prevNodeBase : prevWorld;

          for (size_t i = 0; i < count && s23Pass; i++) {
            float expected = (float)(senderRank * 5000 + off + i);
            if (hostRecv[off + i] != expected) {
              s23Pass = false;
            }
          }
        }

        RPRINTF("S23 DevPutCounter(INTER+WORLD): %s\n",
                s23Pass ? "PASS" : "FAIL");
        reporter.report("S23", size, s23Pass ? "PASS" : "FAIL");
        allPass &= s23Pass;
        MPI_Barrier(MPI_COMM_WORLD);
      }

      // =======================================================================
      // S24: DevPutValue_RSigInc/Add — 3 coop × 2 teams × 2 variants = 12
      // ResetSignal → assert ReadSignal==0 → PutValue_RSigInc/RSigAdd →
      // WaitSignal → assert ReadSignal==expected
      // Each combo writes 1 uint64_t scalar value.
      // =======================================================================
      {
        resources.check(devHandle->deviceMemset(recvBuff, 0,
                                                kFlagcxTestUnifiedCtas *
                                                    kUnifiedIrSignalComboCount *
                                                    sizeof(uint64_t),
                                                flagcxMemDevice, stream));
        resources.check(devHandle->deviceMemcpy(
            devResults, zeroResults, sizeof(zeroResults),
            flagcxMemcpyHostToDevice, stream));
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        launchKernelDevPutValueRSigInterWorldS(devCommPtr, recvMemPtr,
                                               devResults, bytes, stream,
                                               signalOptions.skew);
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        int hostRes[kFlagcxTestUnifiedCtas] = {};
        resources.check(
            devHandle->deviceMemcpy(hostRes, devResults, sizeof(hostRes),
                                    flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        uint64_t hostRecvV[kFlagcxTestUnifiedCtas * kUnifiedIrSignalComboCount];
        resources.check(devHandle->deviceMemcpy(
            hostRecvV, recvBuff,
            kFlagcxTestUnifiedCtas * kUnifiedIrSignalComboCount *
                sizeof(uint64_t),
            flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        bool s24Pass = flagcxUnifiedSignalResults(hostRes);
        int prevNode = (nodeIdx + nNodes - 1) % nNodes;
        int prevWorld = (proc + totalProcs - 1) % totalProcs;
        int prevNodeBase = prevNode * intraSize + intraRank;

        for (int payload = 0;
             payload < kFlagcxTestUnifiedCtas * kUnifiedIrSignalComboCount &&
             s24Pass;
             ++payload) {
          int combo = payload % kUnifiedIrSignalComboCount;
          int teamIdx = combo % 2;
          int senderRank = (teamIdx == 0) ? prevNodeBase : prevWorld;
          uint64_t expected = (uint64_t)(senderRank * 100 + payload);
          if (hostRecvV[payload] != expected) {
            s24Pass = false;
          }
        }

        RPRINTF("S24 DevPutValue_RSig(INTER+WORLD): %s\n",
                s24Pass ? "PASS" : "FAIL");
        reporter.report("S24", size, s24Pass ? "PASS" : "FAIL");
        allPass &= s24Pass;
        MPI_Barrier(MPI_COMM_WORLD);
      }

      // =======================================================================
      // S25: DevIncreaseSignalShadow + DevWaitSignalMeetShadow + DevFlush
      //      — INTER + WORLD
      // ResetSignal → assert ReadSignal==0 → IncreaseSignalShadow(5) →
      // SignalInc × 5 → WaitSignalMeetShadow → assert ReadSignal==5 → Flush
      // =======================================================================
      {
        resources.check(devHandle->deviceMemcpy(
            devResults, zeroResults, sizeof(zeroResults),
            flagcxMemcpyHostToDevice, stream));
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        launchKernelDevSignalShadowFlushInterWorldS(devCommPtr, devResults,
                                                    stream, signalOptions.skew);
        resources.check(devHandle->streamSynchronize(stream));
        MPI_Barrier(MPI_COMM_WORLD);

        int hostRes[kFlagcxTestUnifiedCtas] = {};
        resources.check(
            devHandle->deviceMemcpy(hostRes, devResults, sizeof(hostRes),
                                    flagcxMemcpyDeviceToHost, stream));
        resources.check(devHandle->streamSynchronize(stream));

        bool s25Pass = flagcxUnifiedSignalResults(hostRes);
        RPRINTF("S25 DevSignalShadowFlush(INTER+WORLD): %s\n",
                s25Pass ? "PASS" : "FAIL");
        reporter.report("S25", size, s25Pass ? "PASS" : "FAIL");
        allPass &= s25Pass;
        MPI_Barrier(MPI_COMM_WORLD);
      }

      if (proc == 0)
        printf("\n");
    }

  } // repeated suite

  int localPass = allPass ? 1 : 0;
  int globalPass = 0;
  MPI_Allreduce(&localPass, &globalPass, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

  // One checked cleanup path serves successful and failed runs.
  resources.check(resources.finish());
  if (proc == 0) {
    printf("=== Final Result: %s ===\n",
           globalPass ? "ALL PASS" : "SOME FAILED");
  }

  return globalPass ? 0 : 1;
}

int main(int argc, char *argv[]) {
  return deviceApiTestMain(argc, argv, runDeviceApiTest);
}
