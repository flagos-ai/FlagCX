/*************************************************************************
 * Copyright (c) 2025 BAAI. All rights reserved.
 ************************************************************************/

#include "coll_proxy_transport.h"
#include "flagcx_hetero.h"
#include "group.h"
#include "launch_kernel.h"
#include "proxy.h"
#include "runner.h"
#include "runner_result.h"
#include "uni_runner_algorithm.h"
#include "uni_runner_impl.h"
#include "unirunner_topology.h"
#include <cerrno>
#include <cstdlib>

FLAGCX_PARAM(UniRunnerGroupSize, "UNIRUNNER_GROUPSIZE", 0);

flagcxResult_t flagcxReadUniRunnerAlgorithm(int64_t *value) {
  if (value == nullptr)
    return flagcxInvalidArgument;
  const char *configured = flagcxGetEnv("FLAGCX_UNIRUNNER_ALGO");
  if (configured == nullptr || configured[0] == '\0') {
    *value = -1;
    return flagcxSuccess;
  }
  errno = 0;
  char *end = nullptr;
  const long long parsed = strtoll(configured, &end, 0);
  if (errno != 0 || end == configured || *end != '\0' ||
      parsed < uniRunnerAlgorithmRingAR ||
      parsed > uniRunnerAlgorithmGemmReduceScatterDsl)
    return flagcxInvalidArgument;
  *value = parsed;
  return flagcxSuccess;
}

static int resolveUniRunnerGroupedAGGroupSize(flagcxComm_t comm) {
  if (comm->heteroComm->uniRunnerTopology != nullptr)
    return static_cast<int>(
        comm->heteroComm->uniRunnerTopology->groups.front().size());
  if (comm->nranks <= 0) {
    return 0;
  }

  int groupSize = flagcxParamUniRunnerGroupSize();
  if (groupSize <= 0) {
    groupSize = comm->localRanks > 1 ? comm->localRanks : comm->nranks;
  }
  if (groupSize <= 0 || groupSize > comm->nranks ||
      comm->nranks % groupSize != 0) {
    TRACE(FLAGCX_UNIRUNNER,
          "rank %d groupedAG groupSize %d invalid for nranks %d, fallback to "
          "nranks",
          comm->rank, groupSize, comm->nranks);
    groupSize = comm->nranks;
  }
  return groupSize;
}

static int resolveUniRunnerHierarchicalSlicedARGroupSize(flagcxComm_t comm) {
  if (comm->nranks <= 0) {
    return 0;
  }
  int64_t groupSize = flagcxParamUniRunnerGroupSize();
  if (groupSize <= 0) {
    groupSize = 8;
  }
  if (groupSize > comm->nranks || comm->nranks % groupSize != 0) {
    TRACE(FLAGCX_UNIRUNNER,
          "rank %d hierarchical SlicedAR groupSize %lld invalid for nranks %d, "
          "fallback to nranks",
          comm->rank, static_cast<long long>(groupSize), comm->nranks);
    groupSize = comm->nranks;
  }
  return static_cast<int>(groupSize);
}

static flagcxResult_t
ensureUniRunnerReduceTypeSupported(flagcxDataType_t datatype) {
#if defined(USE_DU_ADAPTOR) || defined(USE_PPU_ADAPTOR) ||                     \
    defined(USE_MUSA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
  // These static executors have no half or bfloat16 reduction specialization.
  if (datatype == flagcxFloat16 || datatype == flagcxBfloat16)
    return flagcxNotSupported;
#endif
  return flagcxSuccess;
}

static flagcxResult_t
convergeUniRunnerReduceTypeSupport(flagcxComm_t comm,
                                   flagcxDataType_t datatype) {
  const flagcxResult_t local = ensureUniRunnerReduceTypeSupported(datatype);
  // Only half and bfloat16 have platform-dependent executor support.
  if (comm->nranks == 1 ||
      (datatype != flagcxFloat16 && datatype != flagcxBfloat16))
    return local;
  flagcxResult_t common = flagcxSuccess;
  flagcxResult_t result = flagcxConvergeBootstrapStatus(comm, local, &common);
  return result == flagcxSuccess ? common : result;
}

static flagcxResult_t
finishUniRunnerScratch(flagcxComm_t comm, flagcxFusedInvocationBuffers *buffers,
                       bool initialized, flagcxResult_t result,
                       const uniRunnerHostGuard &owner) {
  if (buffers == NULL)
    return result;
  flagcxResult_t cleanup =
      initialized ? cleanupUniRunnerOwned(comm, owner) : flagcxSuccess;
  buffers->runnerCleanupPending = cleanup != flagcxSuccess;
  if (result == flagcxSuccess)
    result = cleanup;
  if (cleanup == flagcxSuccess && buffers->workspace != NULL) {
    cleanup =
        deviceAdaptor->deviceFree(buffers->workspace, flagcxMemDevice, NULL);
    if (cleanup == flagcxSuccess)
      buffers->workspace = NULL;
    if (result == flagcxSuccess)
      result = cleanup;
  }
  if (buffers->workspace != NULL || buffers->runnerCleanupPending) {
    flagcxUniRunnerState *state = &comm->heteroComm->proxyState->uniRunnerState;
    buffers->next = state->pendingFusedBuffers;
    state->pendingFusedBuffers = buffers;
  } else {
    free(buffers);
  }
  return result;
}

flagcxResult_t uniRunnerReduce(const void *sendbuff, void *recvbuff,
                               size_t count, flagcxDataType_t datatype,
                               flagcxRedOp_t op, int root, flagcxComm_t comm,
                               flagcxStream_t stream) {
  if (flagcxGetGroupDepth() > 0)
    return flagcxInvalidUsage;
  if (!comm->uniRunnerKernelSupported)
    return flagcxNotSupported;
  flagcxResult_t res = flagcxSuccess;
  flagcxHeteroComm_t hcomm = comm->heteroComm;
  flagcxUniRunnerState *runnerState = &hcomm->proxyState->uniRunnerState;
  uniRunnerHostGuard owner(runnerState->hostOwner);
  if (!owner)
    return flagcxInvalidUsage;
  flagcxFusedInvocationBuffers *scratchOwner = nullptr;
  void *scratchbuff = nullptr;
  bool initialized = false;
  size_t scratchBytes = 0;
  res = convergeUniRunnerReduceTypeSupport(comm, datatype);
  if (res != flagcxSuccess)
    return res;
  FLAGCXCHECK(validateUniRunnerReduceArgs(count, datatype, op));
  FLAGCXCHECK(validateUniRunnerLaunchConfig(flagcxCommOpReduce));
  FLAGCXCHECK(checkedUniRunnerTypeBytes(count, 2, datatype, &scratchBytes));
  res = flagcxCalloc(&scratchOwner, 1);
  if (res != flagcxSuccess)
    return res;
  res = deviceAdaptor->deviceMalloc(&scratchOwner->workspace, scratchBytes,
                                    flagcxMemDevice, stream);
  scratchbuff = scratchOwner->workspace;
  if (res != flagcxSuccess)
    return finishUniRunnerScratch(comm, scratchOwner, false, res, owner);
  res = initUniRunner(comm, stream, owner);
  if (res != flagcxSuccess)
    goto out;
  initialized = true;
  FLAGCXCHECKGOTO(initUniRunnerStateTreeRed(runnerState, sendbuff, recvbuff,
                                            scratchbuff, count, datatype, op,
                                            root, comm),
                  res, out);
  FLAGCXCHECKGOTO(runUniRunner(comm), res, out);
out:
  return finishUniRunnerScratch(comm, scratchOwner, initialized, res, owner);
}

flagcxResult_t uniRunnerGather(const void *sendbuff, void *recvbuff,
                               size_t count, flagcxDataType_t datatype,
                               int root, flagcxComm_t comm,
                               flagcxStream_t stream) {
  size_t size = count * getFlagcxDataTypeSize(datatype);
  char *buffer = static_cast<char *>(recvbuff);

  return flagcxRunnerRunGroup(
      []() { return flagcxHeteroGroupStart(); },
      [&]() {
        if (comm->rank == root) {
          for (int r = 0; r < comm->nranks; r++) {
            flagcxResult_t result = flagcxHeteroRecvOnChannel(
                static_cast<void *>(buffer + r * size), count, datatype, r,
                comm->heteroComm, stream,
                flagcxCollProxyChannelForEdge(r, root, 0));
            if (!flagcxRunnerResultAccepted(result))
              return result;
          }
        }
        return flagcxHeteroSendOnChannel(
            sendbuff, count, datatype, root, comm->heteroComm, stream,
            flagcxCollProxyChannelForEdge(comm->rank, root, 0));
      },
      []() { return flagcxHeteroGroupEnd(); });
}

flagcxResult_t uniRunnerScatter(const void *sendbuff, void *recvbuff,
                                size_t count, flagcxDataType_t datatype,
                                int root, flagcxComm_t comm,
                                flagcxStream_t stream) {
  size_t size = count * getFlagcxDataTypeSize(datatype);
  const char *buffer = static_cast<const char *>(sendbuff);

  return flagcxRunnerRunGroup(
      []() { return flagcxHeteroGroupStart(); },
      [&]() {
        if (comm->rank == root) {
          for (int r = 0; r < comm->nranks; r++) {
            flagcxResult_t result = flagcxHeteroSendOnChannel(
                static_cast<const void *>(buffer + r * size), count, datatype,
                r, comm->heteroComm, stream,
                flagcxCollProxyChannelForEdge(root, r, 0));
            if (!flagcxRunnerResultAccepted(result))
              return result;
          }
        }
        return flagcxHeteroRecvOnChannel(
            recvbuff, count, datatype, root, comm->heteroComm, stream,
            flagcxCollProxyChannelForEdge(root, comm->rank, 0));
      },
      []() { return flagcxHeteroGroupEnd(); });
}

flagcxResult_t uniRunnerBroadcast(const void *sendbuff, void *recvbuff,
                                  size_t count, flagcxDataType_t datatype,
                                  int root, flagcxComm_t comm,
                                  flagcxStream_t stream) {
  return flagcxRunnerRunGroup(
      []() { return flagcxHeteroGroupStart(); },
      [&]() {
        if (comm->rank == root) {
          for (int r = 0; r < comm->nranks; r++) {
            flagcxResult_t result = flagcxHeteroSendOnChannel(
                sendbuff, count, datatype, r, comm->heteroComm, stream,
                flagcxCollProxyChannelForEdge(root, r, 0));
            if (!flagcxRunnerResultAccepted(result))
              return result;
          }
        }
        return flagcxHeteroRecvOnChannel(
            recvbuff, count, datatype, root, comm->heteroComm, stream,
            flagcxCollProxyChannelForEdge(root, comm->rank, 0));
      },
      []() { return flagcxHeteroGroupEnd(); });
}

flagcxResult_t uniRunnerAllReduce(const void *sendbuff, void *recvbuff,
                                  size_t count, flagcxDataType_t datatype,
                                  flagcxRedOp_t op, flagcxComm_t comm,
                                  flagcxStream_t stream) {
  if (flagcxGetGroupDepth() > 0)
    return flagcxInvalidUsage;
  flagcxResult_t res = flagcxSuccess;
  flagcxHeteroComm_t hcomm = comm->heteroComm;
  flagcxUniRunnerState *runnerState = &hcomm->proxyState->uniRunnerState;
  uniRunnerHostGuard owner(runnerState->hostOwner);
  if (!owner)
    return flagcxInvalidUsage;
  flagcxFusedInvocationBuffers *scratchOwner = nullptr;
  void *scratchbuff = nullptr;
  size_t scratchBytes = 0;
  UniRunnerAlgorithm algorithm = uniRunnerAlgorithmRingAR;
  res = convergeUniRunnerReduceTypeSupport(comm, datatype);
  if (res != flagcxSuccess)
    return res;
  flagcxResult_t selectionResult = resolveUniRunnerAlgorithm(
      uniRunnerAlgorithmRingAR, uniRunnerAlgorithmRingAR,
      uniRunnerAlgorithmSlicedAR, &algorithm);
  if (selectionResult == flagcxSuccess)
    selectionResult = validateUniRunnerReduceArgs(count, datatype, op);
  if (selectionResult == flagcxSuccess &&
      algorithm != uniRunnerAlgorithmIpcRingAR)
    selectionResult = validateUniRunnerLaunchConfig(flagcxCommOpAllReduce);
  int64_t groupedArGroupSize = 0;
  if (selectionResult == flagcxSuccess &&
      algorithm == uniRunnerAlgorithmGroupedAR) {
    const int64_t requested = flagcxParamUniRunnerGroupSize();
    groupedArGroupSize = requested == 0 ? comm->localRanks : requested;
    if (groupedArGroupSize <= 0 || groupedArGroupSize > comm->nranks ||
        comm->nranks % groupedArGroupSize != 0) {
      WARN("GroupedAR requires GROUPSIZE to divide nranks (default: "
           "localRanks)");
      selectionResult = flagcxInvalidArgument;
    }
  }
  FLAGCXCHECK(selectionResult);
  INFO(FLAGCX_UNIRUNNER, "UniRunner actual algorithm=%d",
       static_cast<int>(algorithm));
  if (comm->perfEvidence.enabled) {
    comm->perfEvidence.runner = 1;
    comm->perfEvidence.algorithm = static_cast<int>(algorithm);
    comm->perfEvidence.operation = static_cast<int>(algorithm) == 4 ? 2 : 1;
  }
  res = initUniRunner(comm, stream, owner,
                      hcomm->uniRunnerTopology != nullptr &&
                          (algorithm == uniRunnerAlgorithmRingAG ||
                           algorithm == uniRunnerAlgorithmSlicedAR));
  if (res != flagcxSuccess)
    return res;
  switch (algorithm) {
    case uniRunnerAlgorithmGroupedAR: {
      // Match grouped AG's contiguous groups; one rank/NIC per local lane.
      FLAGCXCHECKGOTO(initUniRunnerStateGroupedAR(
                          runnerState, sendbuff, recvbuff, count, datatype, op,
                          comm, static_cast<int>(groupedArGroupSize)),
                      res, out);
      break;
    }
    case uniRunnerAlgorithmIpcRingAR:
      /* Primitive-level Ring/Simple AllReduce over intra-node IPC memory. */
      FLAGCXCHECKGOTO(initUniRunnerStateIpcRingAR(runnerState, sendbuff,
                                                  recvbuff, count, datatype, op,
                                                  comm),
                      res, out);
      break;
    case uniRunnerAlgorithmLocRed:
      /* initialize uniRunnerState for reduce test */
      FLAGCXCHECKGOTO(initUniRunnerStateLocRed(runnerState, sendbuff, recvbuff,
                                               count, datatype, op, comm),
                      res, out);
      break;
    case uniRunnerAlgorithmRingAG:
      /* initialize uniRunnerState for p2p test */
      FLAGCXCHECKGOTO(initUniRunnerStateRingAG(runnerState, sendbuff, recvbuff,
                                               count, datatype, op, comm),
                      res, out);
      break;
    case uniRunnerAlgorithmHierarchicalSlicedAR: {
      const int groupSize = resolveUniRunnerHierarchicalSlicedARGroupSize(comm);
      FLAGCXCHECKGOTO(
          checkedUniRunnerTypeBytes(count, 1, datatype, &scratchBytes), res,
          out);
      FLAGCXCHECKGOTO(flagcxCalloc(&scratchOwner, 1), res, out);
      FLAGCXCHECKGOTO(deviceAdaptor->deviceMalloc(&scratchOwner->workspace,
                                                  scratchBytes, flagcxMemDevice,
                                                  stream),
                      res, out);
      scratchbuff = scratchOwner->workspace;
      FLAGCXCHECKGOTO(initUniRunnerStateHierarchicalSlicedAR(
                          runnerState, sendbuff, recvbuff, scratchbuff, count,
                          datatype, op, comm, groupSize),
                      res, out);
      break;
    }
    case uniRunnerAlgorithmSlicedAR:
      if (hcomm->uniRunnerTopology != nullptr) {
        FLAGCXCHECKGOTO(
            checkedUniRunnerTypeBytes(count, 1, datatype, &scratchBytes), res,
            out);
        FLAGCXCHECKGOTO(
            reserveUniRunnerScratch(runnerState, scratchBytes, &scratchbuff),
            res, out);
      }
      /* initialize uniRunnerState for sliced AllReduce */
      FLAGCXCHECKGOTO(initUniRunnerStateSlicedAR(runnerState, sendbuff,
                                                 recvbuff, count, datatype, op,
                                                 comm, scratchbuff),
                      res, out);
      break;
    case uniRunnerAlgorithmRingAR:
      /* initialize uniRunnerState for ring AllReduce */
      FLAGCXCHECKGOTO(initUniRunnerStateRingAR(runnerState, sendbuff, recvbuff,
                                               count, datatype, op, comm),
                      res, out);
      break;
    default:
      res = flagcxInvalidArgument;
      goto out;
  }
  res = runUniRunner(comm, true);
out:
  if (algorithm == uniRunnerAlgorithmIpcRingAR && res != flagcxSuccess) {
    runnerState->ipcRingResourcesDirty = true;
  }
  if (scratchOwner == NULL) {
    return finishUniRunnerInvocation(comm, res, owner);
  }
  return finishUniRunnerScratch(comm, scratchOwner, true, res, owner);
}

flagcxResult_t uniRunnerReduceScatter(const void *sendbuff, void *recvbuff,
                                      size_t recvcount,
                                      flagcxDataType_t datatype,
                                      flagcxRedOp_t op, flagcxComm_t comm,
                                      flagcxStream_t stream) {
  if (flagcxGetGroupDepth() > 0)
    return flagcxInvalidUsage;
  if (!comm->uniRunnerKernelSupported)
    return flagcxNotSupported;
  flagcxResult_t res = flagcxSuccess;
  flagcxHeteroComm_t hcomm = comm->heteroComm;
  flagcxUniRunnerState *runnerState = &hcomm->proxyState->uniRunnerState;
  uniRunnerHostGuard owner(runnerState->hostOwner);
  if (!owner)
    return flagcxInvalidUsage;
  flagcxFusedInvocationBuffers *scratchOwner = nullptr;
  void *scratchbuff = nullptr;
  bool initialized = false;
  size_t scratchBytes = 0;
  res = convergeUniRunnerReduceTypeSupport(comm, datatype);
  if (res != flagcxSuccess)
    return res;
  FLAGCXCHECK(validateUniRunnerReduceArgs(recvcount, datatype, op));
  FLAGCXCHECK(validateUniRunnerLaunchConfig(flagcxCommOpReduceScatter));
  FLAGCXCHECK(checkedUniRunnerTypeBytes(recvcount, comm->nranks, datatype,
                                        &scratchBytes));
  res = flagcxCalloc(&scratchOwner, 1);
  if (res != flagcxSuccess)
    return res;
  res = deviceAdaptor->deviceMalloc(&scratchOwner->workspace, scratchBytes,
                                    flagcxMemDevice, stream);
  scratchbuff = scratchOwner->workspace;
  if (res != flagcxSuccess)
    return finishUniRunnerScratch(comm, scratchOwner, false, res, owner);
  res = initUniRunner(comm, stream, owner);
  if (res != flagcxSuccess)
    goto out;
  initialized = true;
  FLAGCXCHECKGOTO(initUniRunnerStateRingRS(runnerState, sendbuff, recvbuff,
                                           scratchbuff, recvcount, datatype, op,
                                           comm),
                  res, out);
  FLAGCXCHECKGOTO(runUniRunner(comm), res, out);
out:
  return finishUniRunnerScratch(comm, scratchOwner, initialized, res, owner);
}

static flagcxResult_t
submitUniRunnerP2pAllGather(const void *sendbuff, void *recvbuff,
                            size_t sendcount, flagcxDataType_t datatype,
                            flagcxComm_t comm, flagcxStream_t stream,
                            size_t rankBytes) {
  if (comm->streamValueSupported && flagcxGetGroupDepth() == 0)
    return submitUniRunnerPreparedAllGather(sendbuff, recvbuff, sendcount,
                                            datatype, comm, stream, rankBytes);
  char *bufferOut = static_cast<char *>(recvbuff);
  return flagcxRunnerRunGroup(
      []() { return flagcxHeteroGroupStart(); },
      [&]() {
        for (int r = 0; r < comm->nranks; r++) {
          flagcxResult_t result = flagcxHeteroSendOnChannel(
              sendbuff, sendcount, datatype, r, comm->heteroComm, stream,
              flagcxCollProxyChannelForEdge(comm->rank, r, 0));
          if (!flagcxRunnerResultAccepted(result))
            return result;
          result = flagcxHeteroRecvOnChannel(
              static_cast<void *>(bufferOut + r * rankBytes), sendcount,
              datatype, r, comm->heteroComm, stream,
              flagcxCollProxyChannelForEdge(r, comm->rank, 0));
          if (!flagcxRunnerResultAccepted(result))
            return result;
        }
        return flagcxSuccess;
      },
      []() { return flagcxHeteroGroupEnd(); });
}

flagcxResult_t uniRunnerAllGather(const void *sendbuff, void *recvbuff,
                                  size_t sendcount, flagcxDataType_t datatype,
                                  flagcxComm_t comm, flagcxStream_t stream) {
  if (comm == NULL || comm->heteroComm == NULL || comm->nranks <= 0) {
    return flagcxInvalidArgument;
  }
  size_t size = 0;
  size_t totalSize = 0;
  UniRunnerAlgorithm algorithm = uniRunnerAlgorithmGroupedAG;
  flagcxResult_t localResult = resolveUniRunnerAlgorithm(
      uniRunnerAlgorithmGroupedAG, uniRunnerAlgorithmGroupedAG,
      uniRunnerAlgorithmP2pAG, &algorithm);
  // An outer group defers P2P nodes until GroupEnd, while the DAG waits for
  // those nodes. Keep P2pAG available without silently changing algorithms.
  if (localResult == flagcxSuccess &&
      algorithm == uniRunnerAlgorithmGroupedAG && flagcxGetGroupDepth() > 0)
    return flagcxInvalidUsage;
  if (localResult == flagcxSuccess)
    localResult = checkedUniRunnerTypeBytes(sendcount, 1, datatype, &size);
  if (localResult == flagcxSuccess)
    localResult = checkedUniRunnerTypeBytes(
        sendcount, static_cast<size_t>(comm->nranks), datatype, &totalSize);

  const bool groupedAgSupported =
      comm->uniRunnerKernelSupported && comm->streamValueSupported;
  const bool useGroupedAg =
      algorithm == uniRunnerAlgorithmGroupedAG && groupedAgSupported;
  auto &state = comm->heteroComm->proxyState->uniRunnerState;
  // GroupedAG carries a busy owner through its existing capability agreement.
  // The P2pAG branch acquires its own lease in the prepared submission path.
  uniRunnerHostGuard owner(state.hostOwner, useGroupedAg);
  if (useGroupedAg && !owner && localResult == flagcxSuccess)
    localResult = flagcxInvalidUsage;
  if (algorithm == uniRunnerAlgorithmGroupedAG) {
    if (localResult == flagcxSuccess && !groupedAgSupported) {
      int64_t configured = -1;
      localResult = flagcxReadUniRunnerAlgorithm(&configured);
      if (localResult == flagcxSuccess && configured != -1)
        localResult = flagcxNotSupported;
    }
    flagcxResult_t common = flagcxSuccess;
    flagcxResult_t agreement =
        flagcxConvergeBootstrapStatus(comm, localResult, &common);
    if (agreement != flagcxSuccess)
      return agreement;
    if (common != flagcxSuccess)
      return common;
  }

  if (localResult == flagcxSuccess && useGroupedAg)
    localResult = validateUniRunnerLaunchConfig(flagcxCommOpAllGather);
  FLAGCXCHECK(localResult);
  if (!useGroupedAg) {
    if (comm->perfEvidence.enabled) {
      comm->perfEvidence.runner = 1;
      comm->perfEvidence.algorithm = 8;
      comm->perfEvidence.operation = 2;
    }
    INFO(FLAGCX_UNIRUNNER, "UniRunner actual algorithm=8 (P2pAG)");
    return submitUniRunnerP2pAllGather(sendbuff, recvbuff, sendcount, datatype,
                                       comm, stream, size);
  }
  if (comm->perfEvidence.enabled) {
    comm->perfEvidence.runner = 1;
    comm->perfEvidence.algorithm = 7;
    comm->perfEvidence.operation = 2;
  }
  INFO(FLAGCX_UNIRUNNER, "UniRunner actual algorithm=7 (GroupedAG)");

  const int groupSize = resolveUniRunnerGroupedAGGroupSize(comm);
  (void)totalSize;

  flagcxResult_t res = flagcxSuccess;
  flagcxHeteroComm_t hcomm = comm->heteroComm;
  flagcxUniRunnerState *runnerState = &hcomm->proxyState->uniRunnerState;
  res = initUniRunner(comm, stream, owner, hcomm->uniRunnerTopology != nullptr);
  if (res != flagcxSuccess)
    return res;
  // The self-copy uses cpyStream, while the caller may still be producing
  // sendbuff on stream. Order both streams before submitting the DAG.
  if (runnerState->groupedAgInputReadyEvent == nullptr) {
    FLAGCXCHECKGOTO(
        deviceAdaptor->eventCreate(&runnerState->groupedAgInputReadyEvent,
                                   flagcxEventDisableTiming),
        res, out);
    ++runnerState->resourceBuilds[2];
  }
  FLAGCXCHECKGOTO(
      deviceAdaptor->eventRecord(runnerState->groupedAgInputReadyEvent, stream),
      res, out);
  FLAGCXCHECKGOTO(
      deviceAdaptor->streamWaitEvent(runnerState->cpyStream,
                                     runnerState->groupedAgInputReadyEvent),
      res, out);
  FLAGCXCHECKGOTO(initUniRunnerStateGroupedAG(runnerState, sendbuff, recvbuff,
                                              sendcount, datatype, comm,
                                              groupSize),
                  res, out);
  FLAGCXCHECKGOTO(runUniRunner(comm, true), res, out);
out:
  return finishUniRunnerInvocation(comm, res, owner);
}

flagcxResult_t uniRunnerAlltoAll(const void *sendbuff, void *recvbuff,
                                 size_t count, flagcxDataType_t datatype,
                                 flagcxComm_t comm, flagcxStream_t stream) {
  size_t size = count * getFlagcxDataTypeSize(datatype);
  const char *bufferIn = static_cast<const char *>(sendbuff);
  char *bufferOut = static_cast<char *>(recvbuff);
  return flagcxRunnerRunGroup(
      []() { return flagcxHeteroGroupStart(); },
      [&]() {
        for (int r = 0; r < comm->nranks; r++) {
          flagcxResult_t result = flagcxHeteroSendOnChannel(
              static_cast<const void *>(bufferIn + r * size), count, datatype,
              r, comm->heteroComm, stream,
              flagcxCollProxyChannelForEdge(comm->rank, r, 0));
          if (!flagcxRunnerResultAccepted(result))
            return result;
          result = flagcxHeteroRecvOnChannel(
              static_cast<void *>(bufferOut + r * size), count, datatype, r,
              comm->heteroComm, stream,
              flagcxCollProxyChannelForEdge(r, comm->rank, 0));
          if (!flagcxRunnerResultAccepted(result))
            return result;
        }
        return flagcxSuccess;
      },
      []() { return flagcxHeteroGroupEnd(); });
}

flagcxResult_t uniRunnerAlltoAllv(const void *sendbuff, size_t *sendcounts,
                                  size_t *sdispls, void *recvbuff,
                                  size_t *recvcounts, size_t *rdispls,
                                  flagcxDataType_t datatype, flagcxComm_t comm,
                                  flagcxStream_t stream) {
  size_t size = getFlagcxDataTypeSize(datatype);
  const char *bufferIn = static_cast<const char *>(sendbuff);
  char *bufferOut = static_cast<char *>(recvbuff);
  return flagcxRunnerRunGroup(
      []() { return flagcxHeteroGroupStart(); },
      [&]() {
        for (int r = 0; r < comm->nranks; r++) {
          if (flagcxCCLAdaptorNeedSendrecv(sendcounts[r])) {
            flagcxResult_t result = flagcxHeteroSendOnChannel(
                static_cast<const void *>(bufferIn + sdispls[r] * size),
                sendcounts[r], datatype, r, comm->heteroComm, stream,
                flagcxCollProxyChannelForEdge(comm->rank, r, 0));
            if (!flagcxRunnerResultAccepted(result))
              return result;
          }
          if (flagcxCCLAdaptorNeedSendrecv(recvcounts[r])) {
            flagcxResult_t result = flagcxHeteroRecvOnChannel(
                static_cast<void *>(bufferOut + rdispls[r] * size),
                recvcounts[r], datatype, r, comm->heteroComm, stream,
                flagcxCollProxyChannelForEdge(r, comm->rank, 0));
            if (!flagcxRunnerResultAccepted(result))
              return result;
          }
        }
        return flagcxSuccess;
      },
      []() { return flagcxHeteroGroupEnd(); });
}

flagcxResult_t uniRunnerSend(const void *sendbuff, size_t count,
                             flagcxDataType_t datatype, int peer,
                             flagcxComm_t comm, flagcxStream_t stream) {
  FLAGCXCHECK(flagcxHeteroSend(sendbuff, count, datatype, peer,
                               comm->heteroComm, stream));
  return flagcxSuccess;
}

flagcxResult_t uniRunnerRecv(void *recvbuff, size_t count,
                             flagcxDataType_t datatype, int peer,
                             flagcxComm_t comm, flagcxStream_t stream) {
  FLAGCXCHECK(flagcxHeteroRecv(recvbuff, count, datatype, peer,
                               comm->heteroComm, stream));
  return flagcxSuccess;
}

flagcxResult_t uniRunnerGroupStart() {
  FLAGCXCHECK(flagcxHeteroGroupStart());
  return flagcxSuccess;
}

flagcxResult_t uniRunnerGroupEnd() {
  flagcxResult_t res = flagcxSuccess;
  FLAGCXCHECKGOTO(flagcxHeteroGroupEnd(), res, exit);
exit:
  return res;
}

struct flagcxRunner uniRunner = {
    // Communication functions
    uniRunnerReduce, uniRunnerGather, uniRunnerScatter, uniRunnerBroadcast,
    uniRunnerAllReduce, uniRunnerReduceScatter, uniRunnerAllGather,
    uniRunnerAlltoAll, uniRunnerAlltoAllv, uniRunnerSend, uniRunnerRecv,
    // Group semantics
    uniRunnerGroupStart, uniRunnerGroupEnd};
