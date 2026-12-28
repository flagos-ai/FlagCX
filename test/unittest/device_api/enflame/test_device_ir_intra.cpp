/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Enflame-specific Device IR Intra-Node Tests
 * Uses dual-buffer pattern: separate data buffer + helper buffer
 * instead of single buffer with (count+i) offset.
 ************************************************************************/

#include "check.h"
#include "device_ir.h"
#include "flagcx.h"
#include "flagcx_kernel.h"
#include "tools.h"

#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>

int main(int argc, char *argv[]) {
  flagcxDeviceHandle_t devHandle;
  FLAGCXCHECK(flagcxDeviceHandleInit(&devHandle));
  flagcxComm_t comm;
  flagcxUniqueId uniqueId;

  int worldSize = 1, worldRank = 0;
  int totalProcs = 1, proc = 0;
#define RPRINTF(...)                                                           \
  do {                                                                         \
    printf("[rank %d] ", proc);                                                \
    printf(__VA_ARGS__);                                                       \
    fflush(stdout);                                                            \
  } while (0)
  MPI_Comm splitComm;
  uint64_t splitMask = 0;
  int color = 0;
  initMpiEnv(argc, argv, worldRank, worldSize, proc, totalProcs, color,
             splitComm, splitMask);

  parser args(argc, argv);
  size_t minBytes = args.getMinBytes();
  size_t maxBytes = args.getMaxBytes();
  int stepFactor = args.getStepFactor();

  if (stepFactor <= 1) {
    if (proc == 0)
      printf("Error: stepFactor must be > 1, got %d\n", stepFactor);
    MPI_Finalize();
    return 1;
  }

  int nGpu;
  FLAGCXCHECK(devHandle->getDeviceCount(&nGpu));
  FLAGCXCHECK(devHandle->setDevice(worldRank % nGpu));

  if (proc == 0)
    FLAGCXCHECK(flagcxGetUniqueId(&uniqueId));
  MPI_Bcast((void *)&uniqueId, sizeof(flagcxUniqueId), MPI_BYTE, 0, splitComm);
  MPI_Barrier(MPI_COMM_WORLD);

  FLAGCXCHECK(flagcxCommInitRank(&comm, totalProcs, &uniqueId, proc));

  flagcxStream_t stream;
  FLAGCXCHECK(devHandle->streamCreate(&stream));

  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.intraBarrierCount = 4;
  reqs.interBarrierCount = 4;
  reqs.interSignalCount = 2;
  reqs.interCounterCount = 1;
  flagcxDevComm_t devComm = nullptr;
  FLAGCXCHECK(flagcxDevCommCreate(comm, &reqs, &devComm));

  // Enflame dual-buffer: allocate TWO separate buffers, each maxBytes
  size_t bufSize = maxBytes;
  void *regBuff = nullptr;
  void *helperBuff = nullptr;
#ifdef FLAGCX_TEST_ALLOCATOR_SHMEM
  flagcxMemAllocator_t memAllocator = flagcxMemSHMEM;
#else
  flagcxMemAllocator_t memAllocator = flagcxMemCCL;
#endif
  FLAGCXCHECK(flagcxMemAlloc(&regBuff, bufSize, memAllocator));
  FLAGCXCHECK(flagcxMemAlloc(&helperBuff, bufSize, memAllocator));

  flagcxWindow_t win = nullptr;
  flagcxWindow_t helperWin = nullptr;
  FLAGCXCHECK(flagcxCommWindowRegister(
      comm, regBuff, bufSize, &win, FLAGCX_WIN_COLL_SYMMETRIC, memAllocator));
  FLAGCXCHECK(flagcxCommWindowRegister(comm, helperBuff, bufSize, &helperWin,
                                       FLAGCX_WIN_COLL_SYMMETRIC,
                                       memAllocator));

  flagcxDevMem_t devMem = nullptr;
  flagcxDevMem_t helperMem = nullptr;
  FLAGCXCHECK(flagcxDevMemCreate(comm, regBuff, bufSize, win, &devMem));
  FLAGCXCHECK(
      flagcxDevMemCreate(comm, helperBuff, bufSize, helperWin, &helperMem));

  void *devCommPtr = nullptr;
  FLAGCXCHECK(flagcxDevCommGetDevicePtr(devComm, &devCommPtr));
  void *devMemPtr = nullptr;
  FLAGCXCHECK(flagcxDevMemGetDevicePtr(devMem, &devMemPtr));
  void *helperMemPtr = nullptr;
  FLAGCXCHECK(flagcxDevMemGetDevicePtr(helperMem, &helperMemPtr));

  int peer = (proc + 1) % totalProcs;

  int *devResults = nullptr;
  FLAGCXCHECK(devHandle->deviceMalloc((void **)&devResults, 16 * sizeof(int),
                                      flagcxMemDevice, NULL));

  float *devOutput = nullptr;
  FLAGCXCHECK(devHandle->deviceMalloc((void **)&devOutput, bufSize,
                                      flagcxMemDevice, NULL));

  size_t maxCount = bufSize / sizeof(float);
  float *hostBuf = new float[maxCount];

  if (proc == 0) {
    printf("# FlagCX Device IR Intra-Node Test (Enflame)\n");
    printf("# nRanks: %d\n#\n", totalProcs);
  }

  bool allPass = true;

  for (size_t size = minBytes; size <= maxBytes; size *= (size_t)stepFactor) {
    size_t count = size / sizeof(float);
    if (count == 0)
      count = 1;

    if (proc == 0)
      printf("# Size = %zu bytes, count = %zu\n", size, count);

    MPI_Barrier(MPI_COMM_WORLD);

    // S1: Comm Queries
    FLAGCXCHECK(devHandle->deviceMemset(devResults, 0, 4 * sizeof(int),
                                        flagcxMemDevice, stream));
    launchKernelCommQueriesS(devCommPtr, devResults, stream);
    FLAGCXCHECK(devHandle->streamSynchronize(stream));

    int hostS1[4];
    FLAGCXCHECK(devHandle->deviceMemcpy(hostS1, devResults, 4 * sizeof(int),
                                        flagcxMemcpyDeviceToHost, stream));

    bool s1Pass = (hostS1[0] == proc) && (hostS1[1] == totalProcs) &&
                  (hostS1[2] == proc) && (hostS1[3] == totalProcs);
    RPRINTF("S1  CommQueries(Scalar): %s\n", s1Pass ? "PASS" : "FAIL");
    allPass &= s1Pass;

    // S2: Coop Groups
    // Expected: [1, 1, -1, -1] for block, thread, tile-span, lanes
    FLAGCXCHECK(devHandle->deviceMemset(devResults, 0, 12 * sizeof(int),
                                        flagcxMemDevice, stream));
    launchKernelCoopGroupsS(devCommPtr, devResults, stream);
    FLAGCXCHECK(devHandle->streamSynchronize(stream));

    int hostS2[12];
    FLAGCXCHECK(devHandle->deviceMemcpy(hostS2, devResults, 12 * sizeof(int),
                                        flagcxMemcpyDeviceToHost, stream));

    FLAGCXCHECK(devHandle->streamSynchronize(stream));
    for (int slot = 4; slot < 12; ++slot)
      hostS2[1] &= hostS2[slot] == 1;

    // Check each sub-test with detailed output
    const char *s2Names[4] = {"block", "thread", "tile-span", "lanes"};
    const int expectedS2[4] = {1, 1, -1, -1};
    bool s2Pass = true;
    for (int i = 0; i < 4; i++) {
      const char *status;
      if (expectedS2[i] == 1) {
        // Supported feature: expect 1
        status = (hostS2[i] == 1) ? "pass" : "fail";
        if (hostS2[i] != 1)
          s2Pass = false;
      } else {
        // Unsupported feature: expect -1
        status = (hostS2[i] == -1) ? "skip (unsupported)" : "fail";
        if (hostS2[i] != -1)
          s2Pass = false;
      }
      RPRINTF("S2  CoopGroups %-12s: %s\n", s2Names[i], status);
    }
    RPRINTF("S2  CoopGroups(Scalar): %s\n", s2Pass ? "PASS" : "FAIL");
    allPass &= s2Pass;

    // S3: Team Queries
    FLAGCXCHECK(devHandle->deviceMemset(devResults, 0, 2 * sizeof(int),
                                        flagcxMemDevice, stream));
    launchKernelTeamQueriesS(devCommPtr, devResults, stream);
    FLAGCXCHECK(devHandle->streamSynchronize(stream));

    int hostS3[2];
    FLAGCXCHECK(devHandle->deviceMemcpy(hostS3, devResults, 2 * sizeof(int),
                                        flagcxMemcpyDeviceToHost, stream));

    bool s3Pass = (hostS3[1] == proc);
    RPRINTF("S3  TeamQueries(Scalar): %s\n", s3Pass ? "PASS" : "FAIL");
    allPass &= s3Pass;

    // S4: Local Pointer
    FLAGCXCHECK(devHandle->deviceMemset(devResults, 0, sizeof(int),
                                        flagcxMemDevice, stream));
    {
      float magic = 42.0f;
      FLAGCXCHECK(devHandle->deviceMemcpy(regBuff, &magic, sizeof(float),
                                          flagcxMemcpyHostToDevice, stream));
      FLAGCXCHECK(devHandle->streamSynchronize(stream));
    }
    launchKernelLocalPointerS(devMemPtr, regBuff, devResults, stream);
    FLAGCXCHECK(devHandle->streamSynchronize(stream));

    int hostS4 = 0;
    FLAGCXCHECK(devHandle->deviceMemcpy(&hostS4, devResults, sizeof(int),
                                        flagcxMemcpyDeviceToHost, stream));

    bool s4Pass = (hostS4 == 1);
    RPRINTF("S4  LocalPointer(Scalar): %s\n", s4Pass ? "PASS" : "FAIL");
    allPass &= s4Pass;

    // S5: Intra Pointer (Enflame: pass both devMemPtr and helperMemPtr)
    for (size_t i = 0; i < count; i++)
      hostBuf[i] = (float)(proc * 1000 + (int)i);
    FLAGCXCHECK(devHandle->deviceMemcpy(regBuff, hostBuf, count * sizeof(float),
                                        flagcxMemcpyHostToDevice, stream));
    FLAGCXCHECK(devHandle->streamSynchronize(stream));
    MPI_Barrier(MPI_COMM_WORLD);

    FLAGCXCHECK(devHandle->deviceMemset(devOutput, 0, count * sizeof(float),
                                        flagcxMemDevice, stream));
    launchKernelIntraPointerS(devCommPtr, devMemPtr, helperMemPtr, devOutput,
                              count, stream);
    FLAGCXCHECK(devHandle->streamSynchronize(stream));

    FLAGCXCHECK(devHandle->deviceMemcpy(hostBuf, devOutput,
                                        count * sizeof(float),
                                        flagcxMemcpyDeviceToHost, stream));

    bool s5Pass = true;
    for (size_t i = 0; i < count; i++) {
      float expected = (float)(peer * 1000 + (int)i);
      if (fabsf(hostBuf[i] - expected) > 1e-3f) {
        s5Pass = false;
        break;
      }
    }
    RPRINTF("S5  IntraPointer(Scalar): %s\n", s5Pass ? "PASS" : "FAIL");
    allPass &= s5Pass;

    MPI_Barrier(MPI_COMM_WORLD);

    // S6: Peer Pointer (Enflame: pass both devMemPtr and helperMemPtr)
    for (size_t i = 0; i < count; i++)
      hostBuf[i] = (float)(proc * 1000 + (int)i);
    FLAGCXCHECK(devHandle->deviceMemcpy(regBuff, hostBuf, count * sizeof(float),
                                        flagcxMemcpyHostToDevice, stream));
    FLAGCXCHECK(devHandle->streamSynchronize(stream));
    MPI_Barrier(MPI_COMM_WORLD);

    FLAGCXCHECK(devHandle->deviceMemset(devOutput, 0, count * sizeof(float),
                                        flagcxMemDevice, stream));
    launchKernelPeerPointerS(devCommPtr, devMemPtr, helperMemPtr, devOutput,
                             count, stream);
    FLAGCXCHECK(devHandle->streamSynchronize(stream));

    FLAGCXCHECK(devHandle->deviceMemcpy(hostBuf, devOutput,
                                        count * sizeof(float),
                                        flagcxMemcpyDeviceToHost, stream));

    bool s6Pass = true;
    for (size_t i = 0; i < count; i++) {
      float expected = (float)(peer * 1000 + (int)i);
      if (fabsf(hostBuf[i] - expected) > 1e-3f) {
        s6Pass = false;
        break;
      }
    }
    RPRINTF("S6  PeerPointer(Scalar): %s\n", s6Pass ? "PASS" : "FAIL");
    allPass &= s6Pass;

    MPI_Barrier(MPI_COMM_WORLD);

    // S8: Intra Barrier Sync (Enflame: pass both devMemPtr and helperMemPtr)
    FLAGCXCHECK(devHandle->deviceMemset(regBuff, 0, count * sizeof(float),
                                        flagcxMemDevice, stream));
    FLAGCXCHECK(devHandle->deviceMemset(devOutput, 0, count * sizeof(float),
                                        flagcxMemDevice, stream));
    launchKernelIntraBarrierSyncS(devCommPtr, devMemPtr, helperMemPtr,
                                  (float *)regBuff, devOutput, count, stream);
    FLAGCXCHECK(devHandle->streamSynchronize(stream));

    FLAGCXCHECK(devHandle->deviceMemcpy(hostBuf, devOutput,
                                        count * sizeof(float),
                                        flagcxMemcpyDeviceToHost, stream));
    FLAGCXCHECK(devHandle->streamSynchronize(stream));

    float expectedS8 = (float)(peer + 1);
    bool s8Pass = true;
    for (size_t i = 0; i < count; i++) {
      if (!(fabsf(hostBuf[i] - expectedS8) <= 1e-3f)) {
        s8Pass = false;
        break;
      }
    }
    RPRINTF("S8  IntraBarrierSync(Scalar): %s\n", s8Pass ? "PASS" : "FAIL");
    allPass &= s8Pass;

    MPI_Barrier(MPI_COMM_WORLD);

    // S9: two full scalar barriers (Enflame: pass both devMemPtr and
    // helperMemPtr)
    FLAGCXCHECK(devHandle->deviceMemset(regBuff, 0, count * sizeof(float),
                                        flagcxMemDevice, stream));
    FLAGCXCHECK(devHandle->deviceMemset(devOutput, 0, count * sizeof(float),
                                        flagcxMemDevice, stream));
    launchKernelIntraBarrierArriveWaitS(devCommPtr, devMemPtr, helperMemPtr,
                                        (float *)regBuff, devOutput, count,
                                        stream);
    FLAGCXCHECK(devHandle->streamSynchronize(stream));

    FLAGCXCHECK(devHandle->deviceMemcpy(hostBuf, devOutput,
                                        count * sizeof(float),
                                        flagcxMemcpyDeviceToHost, stream));
    FLAGCXCHECK(devHandle->streamSynchronize(stream));

    float expectedS9 = (float)(peer + 500);
    bool s9Pass = true;
    for (size_t i = 0; i < count; i++) {
      if (!(fabsf(hostBuf[i] - expectedS9) <= 1e-3f)) {
        s9Pass = false;
        break;
      }
    }
    RPRINTF("S9  IntraBarrierTwoEpochs(Scalar): %s\n",
            s9Pass ? "PASS" : "FAIL");
    allPass &= s9Pass;

    MPI_Barrier(MPI_COMM_WORLD);

    // S10: Intra AllReduce (Enflame: pass both devMemPtr and helperMemPtr)
    for (size_t i = 0; i < count; i++)
      hostBuf[i] = (float)(proc + 1);
    FLAGCXCHECK(devHandle->deviceMemcpy(regBuff, hostBuf, count * sizeof(float),
                                        flagcxMemcpyHostToDevice, stream));
    FLAGCXCHECK(devHandle->streamSynchronize(stream));
    MPI_Barrier(MPI_COMM_WORLD);

    launchKernelIntraAllReduceS(devCommPtr, devMemPtr, helperMemPtr,
                                (float *)regBuff, count, stream);
    FLAGCXCHECK(devHandle->streamSynchronize(stream));

    FLAGCXCHECK(devHandle->deviceMemcpy(hostBuf, regBuff, count * sizeof(float),
                                        flagcxMemcpyDeviceToHost, stream));

    float expectedS10 = (float)(totalProcs * (totalProcs + 1) / 2);
    bool s10Pass = true;
    for (size_t i = 0; i < count; i++) {
      if (fabsf(hostBuf[i] - expectedS10) > 1e-1f) {
        s10Pass = false;
        break;
      }
    }
    RPRINTF("S10 IntraAllReduce(Scalar): %s\n", s10Pass ? "PASS" : "FAIL");
    allPass &= s10Pass;

    if (proc == 0)
      printf("#\n");

    MPI_Barrier(MPI_COMM_WORLD);
  }

  MPI_Barrier(MPI_COMM_WORLD);

  int pass = allPass ? 1 : 0;
  int globalPass = 0;
  MPI_Allreduce(&pass, &globalPass, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);

  printf("[rank %d] === Overall: %s ===\n", proc, globalPass ? "PASS" : "FAIL");

  delete[] hostBuf;
  FLAGCXCHECK(devHandle->deviceFree(devOutput, flagcxMemDevice, NULL));
  FLAGCXCHECK(devHandle->deviceFree(devResults, flagcxMemDevice, NULL));
  FLAGCXCHECK(flagcxDevMemFreeDevicePtr(devMem));
  FLAGCXCHECK(flagcxDevMemFreeDevicePtr(helperMem));
  FLAGCXCHECK(flagcxDevCommFreeDevicePtr(devComm));
  FLAGCXCHECK(flagcxDevMemDestroy(comm, devMem));
  FLAGCXCHECK(flagcxDevMemDestroy(comm, helperMem));
  FLAGCXCHECK(flagcxCommWindowDeregister(comm, win, memAllocator));
  FLAGCXCHECK(flagcxCommWindowDeregister(comm, helperWin, memAllocator));
  FLAGCXCHECK(flagcxMemFree(regBuff, memAllocator));
  FLAGCXCHECK(flagcxMemFree(helperBuff, memAllocator));
  FLAGCXCHECK(flagcxDevCommDestroy(comm, devComm));
  FLAGCXCHECK(devHandle->streamDestroy(stream));
  FLAGCXCHECK(flagcxCommFinalize(comm));
  FLAGCXCHECK(flagcxCommFinalize(comm));
  FLAGCXCHECK(flagcxCommDestroy(comm));
  FLAGCXCHECK(flagcxDeviceHandleFree(devHandle));

  MPI_Finalize();
  return globalPass ? 0 : 1;
}
