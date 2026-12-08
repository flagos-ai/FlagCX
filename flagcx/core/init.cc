/*************************************************************************
 * Copyright (c) 2015-2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE-NCCL.txt for license information
 ************************************************************************/

#include "adaptor.h"
#include "adaptor_plugin_load.h"
#include "bootstrap.h"
#include "check.h"
#include "flagcx.h"
#include "flagcx_hetero.h"
#include "group.h"
#include "net.h"
#include "p2p.h"
#include "reg_pool.h"
#include "sym_heap.h"
#include "topo.h"
#include "transport.h"
#include "type.h"
#include "unirunner_topology.h"
#include "utils.h"
#include <algorithm>
#include <string.h>

static bool initialized = false;
pthread_mutex_t initLock = PTHREAD_MUTEX_INITIALIZER;

struct flagcxCommInitRankAsyncJob {
  struct flagcxAsyncJob base;
  struct flagcxHeteroComm *comm;
  struct flagcxHeteroComm **newcomm;
  int cudaDev;
  // For flagcxCommInitRank
  int nranks, myrank;
  flagcxUniqueId commId;
  // for flagcxCommSplit
  struct flagcxHeteroComm *parent;
  int color, key;
};

flagcxResult_t flagcxHeteroGetVersion(int *version) {
  if (version == NULL)
    return flagcxInvalidArgument;
  *version = FLAGCX_VERSION(1, 0, 0);
  return flagcxSuccess;
}

static flagcxResult_t flagcxInit() {
  if (__atomic_load_n(&initialized, __ATOMIC_ACQUIRE))
    return flagcxSuccess;
  pthread_mutex_lock(&initLock);
  if (!initialized) {
    // FLAGCXCHECK(loadDeviceSymbol());
    FLAGCXCHECK(bootstrapNetInit());
    __atomic_store_n(&initialized, true, __ATOMIC_RELEASE);
  }
  pthread_mutex_unlock(&initLock);
  return flagcxSuccess;
}

flagcxResult_t flagcxHeteroGetUniqueId(flagcxUniqueId *out) {
  FLAGCXCHECK(flagcxInit());
  flagcxResult_t res =
      bootstrapGetUniqueId((struct flagcxBootstrapHandle *)out);
  return res;
}

static uint64_t hashUniqueId(flagcxUniqueId const &id) {
  char const *bytes = (char const *)&id;
  uint64_t h = 0xdeadbeef;
  for (int i = 0; i < (int)sizeof(flagcxUniqueId); i++) {
    h ^= h >> 32;
    h *= 0x8db3db47fa2994ad;
    h += bytes[i];
  }
  return h;
}

static flagcxResult_t fillPeerInfo(flagcxHeteroComm_t comm,
                                   struct flagcxPeerInfo *info,
                                   uint64_t commHash) {
  info->rank = comm->rank;
  info->cudaDev = comm->cudaDev;
  info->hostHash = getHostHash() + commHash;
  info->pidHash = getPidHash() + commHash;
  info->busId = comm->busId;
  info->comm = comm;
  info->cudaCompCap = comm->compCap;
  if (flagcxPxnDisable(comm) == 0)
    FLAGCXCHECK(flagcxGpuGdrSupport(comm, &info->gdrSupport));

  return flagcxSuccess;
}

static flagcxResult_t initCollectiveRingState(flagcxHeteroComm_t comm) {
  if (comm == NULL || comm->nRanks <= 0 || comm->peerInfo == NULL)
    return flagcxInvalidArgument;

  const char *topologyFile = flagcxGetEnv("FLAGCX_UNIRUNNER_TOPOLOGY_FILE");
  if (topologyFile != NULL && topologyFile[0] != '\0') {
    try {
      std::ifstream file(topologyFile);
      nlohmann::json envelope;
      if (!file.is_open())
        return flagcxInvalidArgument;
      file >> envelope;
      auto plan = flagcxUniRunnerTopology::parse(envelope);
      if (plan.buses.size() != static_cast<size_t>(comm->nRanks))
        return flagcxInvalidArgument;
      for (int r = 0; r < comm->nRanks; ++r) {
        if (plan.buses[r] != static_cast<uint64_t>(comm->peerInfo[r].busId))
          return flagcxInvalidArgument;
        for (int peer = 0; peer < comm->nRanks; ++peer)
          if ((plan.nodes[r] == plan.nodes[peer]) !=
              (comm->peerInfo[r].hostHash == comm->peerInfo[peer].hostHash))
            return flagcxInvalidArgument;
      }
      comm->uniRunnerTopology = new flagcxUniRunnerTopology(std::move(plan));
      INFO(FLAGCX_INIT, "UniRunner topology rank=%d hash=%llu rings=%zu",
           comm->rank,
           static_cast<unsigned long long>(comm->uniRunnerTopology->hash),
           comm->uniRunnerTopology->rings.size());
    } catch (const std::exception &error) {
      WARN("Invalid UniRunner topology plan: %s", error.what());
      return flagcxInvalidArgument;
    }
  }

  // UniRunner's Ring/Simple path consumes communicator tuning fields that
  // are normally populated by a collective tuner. The hetero communicator
  // has no collective tuner yet, so install the device protocol defaults.
  comm->nChannels = comm->collChannels = std::min(MAXCHANNELS, 16);
  comm->buffSizes[FLAGCX_PROTO_SIMPLE] = 4 * 1024 * 1024;
  comm->threadThresholds[FLAGCX_ALGO_RING][FLAGCX_PROTO_SIMPLE] =
      FLAGCX_SIMPLE_THREAD_THRESHOLD;
  comm->maxThreads[FLAGCX_ALGO_RING][FLAGCX_PROTO_SIMPLE] = 256;

  for (int c = 0; c < comm->collChannels; ++c) {
    struct flagcxRing *ring = &comm->channels[c].ring;
    FLAGCXCHECK(flagcxCalloc(&ring->userRanks, comm->nRanks));
    if (comm->uniRunnerTopology != NULL) {
      const auto &rings = comm->uniRunnerTopology->rings;
      const auto &selected = rings[(c / 2) % rings.size()];
      std::copy(selected.begin(), selected.end(), ring->userRanks);
    } else if (c == 0) {
      for (int i = 0; i < comm->nRanks; ++i)
        ring->userRanks[i] = i;
      // The rank tie-breaker makes this order identical to the old sort.
      std::sort(
          ring->userRanks, ring->userRanks + comm->nRanks,
          [comm](int lhs, int rhs) {
            return comm->peerInfo[lhs].busId < comm->peerInfo[rhs].busId ||
                   (comm->peerInfo[lhs].busId == comm->peerInfo[rhs].busId &&
                    lhs < rhs);
          });
    } else {
      memcpy(ring->userRanks, comm->channels[0].ring.userRanks,
             static_cast<size_t>(comm->nRanks) * sizeof(int));
    }
    if ((c & 1) != 0)
      std::reverse(ring->userRanks, ring->userRanks + comm->nRanks);

    ring->index = -1;
    for (int i = 0; i < comm->nRanks; ++i) {
      if (ring->userRanks[i] == comm->rank) {
        ring->index = i;
        break;
      }
    }
    if (ring->index < 0)
      return flagcxInternalError;
    ring->prev =
        ring->userRanks[(ring->index + comm->nRanks - 1) % comm->nRanks];
    ring->next = ring->userRanks[(ring->index + 1) % comm->nRanks];
  }
  return flagcxSuccess;
}

static flagcxResult_t initTransportsRank(flagcxHeteroComm_t comm,
                                         flagcxHeteroComm_t parent) {
  INFO(FLAGCX_INIT, "inside initTransportsRank");
  flagcxResult_t ret = flagcxSuccess;
  int rank = comm->rank;
  int nranks = comm->nRanks;
  int nNodes = 1;

  // fill peer info
  FLAGCXCHECKGOTO(flagcxCalloc(&comm->peerInfo, nranks), ret, fail);
  INFO(FLAGCX_INIT, "start fillPeerInfo");
  FLAGCXCHECKGOTO(fillPeerInfo(comm, comm->peerInfo + rank, comm->commHash),
                  ret, fail);
  // Question: where did we initialize comm->bootstrap?
  INFO(FLAGCX_INIT, "start bootstrapAllGather for peerInfo");
  FLAGCXCHECKGOTO(bootstrapCollAllGather(comm->bootstrap,
                                         (void *)comm->peerInfo,
                                         sizeof(struct flagcxPeerInfo)),
                  ret, fail);
  FLAGCXCHECKGOTO(bootstrapCollBarrier(comm->bootstrap, rank, nranks, 0), ret,
                  fail);

  // check for duplicate GPUs
  INFO(FLAGCX_INIT, "start check for duplicate GPUs");
  for (int i = 0; i < nranks; i++) {
    if (comm->peerInfo[i].hostHash != comm->peerInfo[rank].hostHash)
      nNodes++;
    if ((i != rank) &&
        (comm->peerInfo[i].hostHash == comm->peerInfo[rank].hostHash) &&
        (comm->peerInfo[i].busId == comm->peerInfo[rank].busId)) {
      WARN("Duplicate GPU detected : rank %d and rank %d both on CUDA device "
           "%lx",
           rank, i, comm->peerInfo[rank].busId);
      ret = flagcxInvalidUsage;
      goto fail;
    }
  }

  {
    FLAGCXCHECKGOTO(flagcxCalloc(&comm->rankToNode, nranks), ret, fail);
    int *nodesFirstRank = NULL;
    FLAGCXCHECKGOTO(flagcxCalloc(&nodesFirstRank, nranks), ret, fail);
    comm->nNodes = 0;
    for (int r = 0; r < nranks; r++) {
      int node;
      for (node = 0; node < comm->nNodes; node++) {
        if (comm->peerInfo[nodesFirstRank[node]].hostHash ==
            comm->peerInfo[r].hostHash)
          break;
      }
      if (node == comm->nNodes) {
        nodesFirstRank[comm->nNodes] = r;
        comm->nNodes++;
      }
      comm->rankToNode[r] = node;
    }

    // Allocate nodeRanks and count localRanks per node
    FLAGCXCHECKGOTO(flagcxCalloc(&comm->nodeRanks, comm->nNodes), ret, fail);
    FLAGCXCHECKGOTO(flagcxCalloc(&comm->rankToLocalRank, nranks), ret, fail);
    for (int r = 0; r < nranks; r++) {
      int node = comm->rankToNode[r];
      comm->rankToLocalRank[r] = comm->nodeRanks[node].localRanks;
      comm->nodeRanks[node].localRanks++;
    }

    // Allocate localRankToRank arrays and find maxLocalRanks
    comm->maxLocalRanks = 0;
    for (int n = 0; n < comm->nNodes; n++) {
      FLAGCXCHECKGOTO(flagcxCalloc(&comm->nodeRanks[n].localRankToRank,
                                   comm->nodeRanks[n].localRanks),
                      ret, fail);
      comm->maxLocalRanks =
          std::max(comm->maxLocalRanks, comm->nodeRanks[n].localRanks);
      comm->nodeRanks[n].localRanks = 0; // Reset for filling
    }

    // Fill localRankToRank arrays
    for (int r = 0; r < nranks; r++) {
      int node = comm->rankToNode[r];
      comm->nodeRanks[node]
          .localRankToRank[comm->nodeRanks[node].localRanks++] = r;
    }

    // Set local info for this rank
    comm->node = comm->rankToNode[rank];
    comm->localRank = comm->rankToLocalRank[rank];
    comm->localRanks = comm->nodeRanks[comm->node].localRanks;
    comm->localRankToRank = comm->nodeRanks[comm->node].localRankToRank;

    // Build p2pSchedule with two-level scheduling
    int node = comm->node;
    int local = comm->localRank;
    int nLocals = comm->maxLocalRanks;
    struct flagcxNodeRanks *nodeRanks = comm->nodeRanks;
    bool flat = false;
    for (int n = 0; n < comm->nNodes; n++) {
      if (comm->nodeRanks[n].localRanks != nLocals) {
        flat = true;
        comm->nNodes = 1;
        node = 0;
        nLocals = nranks;
        local = rank;
        break;
      }
    }
    int nNodesPow2 = pow2Up(comm->nNodes);
    int nLocalsPow2 = pow2Up(nLocals);
    uint32_t nodeRound = 0;
    uint32_t nodeDelta = 0;
    int round = 0;
    do {
      if ((int)nodeDelta < comm->nNodes) { // Filter nonsensical node deltas
        int sendNode = (node + nodeDelta) % comm->nNodes;
        int recvNode = (node - nodeDelta + comm->nNodes) % comm->nNodes;
        uint32_t localRound = 0;
        uint32_t localDelta = 0;
        do {
          if ((int)localDelta < nLocals) { // Filter nonsensical local deltas
            int sendLocal = (local + localDelta) % nLocals;
            int recvLocal = (local - localDelta + nLocals) % nLocals;
            comm->p2pSchedule[round].sendRank =
                flat ? sendLocal
                     : nodeRanks[sendNode].localRankToRank[sendLocal];
            comm->p2pSchedule[round].recvRank =
                flat ? recvLocal
                     : nodeRanks[recvNode].localRankToRank[recvLocal];
            round += 1;
          }
          localRound += 1;
          localDelta =
              (localDelta + localRound) & (nLocalsPow2 - 1); // Quadratic update
        } while (localRound != (uint32_t)nLocalsPow2);
      }
      nodeRound += 1;
      nodeDelta = (nodeDelta + nodeRound) & (nNodesPow2 - 1);
    } while (nodeRound != (uint32_t)nNodesPow2);

    if (round != nranks) {
      WARN("P2p schedule creation has bugs: round=%d nranks=%d", round, nranks);
      ret = flagcxInternalError;
      free(nodesFirstRank);
      goto fail;
    }
    free(nodesFirstRank);
  }

  FLAGCXCHECKGOTO(initCollectiveRingState(comm), ret, fail);

  if (!flagcxParamTopoDetectionDisable()) {
    INFO(FLAGCX_INIT, "start flagcxTopoGetServerTopo");
    FLAGCXCHECKGOTO(flagcxTopoGetServerTopo(comm, &comm->topoServer), ret,
                    fail);
    FLAGCXCHECKGOTO(flagcxTopoComputePaths(comm->topoServer, comm), ret, fail);
    if (comm->rank == 0) {
      FLAGCXCHECK(flagcxTopoPrint(comm->topoServer));
    }
    INFO(FLAGCX_INIT, "start getting local net from gpu");
    FLAGCXCHECKGOTO(
        flagcxGetLocalNetFromGpu(comm->cudaDev, &comm->netDev, comm), ret,
        fail);

    INFO(FLAGCX_INIT, "start getting topoServer from other servers");
    FLAGCXCHECKGOTO(flagcxGetInterServerTopo(comm, &comm->interServerTopo,
                                             comm->topoServer),
                    ret, fail);
  } else {
    INFO(FLAGCX_INIT,
         "topology detection disabled by FLAGCX_DISABLE_TOPO_DETECTION");
  }

  return ret;
fail:
  return flagcxInternalError;
}

FLAGCX_PARAM(P2pBufferSize, "P2P_BUFFER_SIZE",
             64L * 1024 * 1024); // default value to 64MB
FLAGCX_PARAM(P2pChunkSize, "P2P_CHUNK_SIZE",
             16L * 1024 * 1024); // default value to 16MB
FLAGCX_PARAM(NetBufferSize, "NET_BUFFER_SIZE",
             64L * 1024 * 1024); // default value to 64MB
FLAGCX_PARAM(NetChunkSize, "NET_CHUNK_SIZE",
             4L * 1024 * 1024); // default value to 4MB

static flagcxResult_t flagcxCommInitRankFunc(struct flagcxAsyncJob *job_) {
  struct flagcxCommInitRankAsyncJob *job =
      (struct flagcxCommInitRankAsyncJob *)job_;
  flagcxHeteroComm_t comm = job->comm;
  flagcxResult_t res = flagcxSuccess;

  if (!job->parent) {
    // New version of calling bootstrapInit
    uint64_t magic = ((struct flagcxBootstrapHandle *)&job->commId)->magic;
    comm->magic = magic;
    FLAGCXCHECKGOTO(
        bootstrapCollInit((struct flagcxBootstrapHandle *)&job->commId,
                          comm->rank, comm->nRanks, magic, comm->abortFlag,
                          &comm->bootstrap),
        res, fail);
  }

  if (!job->parent) {
    // Setting up proxy network
    int nranks = comm->nRanks;
    for (int i = 0; i < MAXCHANNELS; i++) {
      FLAGCXCHECK(flagcxCalloc(&comm->channels[i].peers, nranks));
      for (int r = 0; r < nranks; r++) {
        FLAGCXCHECK(flagcxCalloc(&comm->channels[i].peers[r], nranks));
      }
    }
    FLAGCXCHECK(flagcxCalloc(&comm->connectSend, nranks));
    FLAGCXCHECK(flagcxCalloc(&comm->connectRecv, nranks));
    FLAGCXCHECK(flagcxCalloc(&comm->proxyState, 1));
    FLAGCXCHECK(flagcxCalloc(&comm->tasks.peers, nranks));
    FLAGCXCHECK(flagcxCalloc(&comm->tasks.p2pOrder, 2 * nranks));
    FLAGCXCHECK(flagcxCalloc(&comm->p2pSchedule, nranks));
    // Setup mutex/cond to work inter-process
    pthread_mutexattr_t mutexAttr;
    pthread_mutexattr_init(&mutexAttr);
    pthread_mutexattr_setpshared(&mutexAttr, PTHREAD_PROCESS_SHARED);
    pthread_mutex_init(&comm->proxyState->mutex, &mutexAttr);
    pthread_mutex_init(&comm->proxyState->rpcMutex, NULL);
    pthread_mutex_init(&comm->proxyState->relayImportMutex, NULL);
    pthread_condattr_t condAttr;
    pthread_condattr_init(&condAttr);
    pthread_condattr_setpshared(&condAttr, PTHREAD_PROCESS_SHARED);
    pthread_cond_init(&comm->proxyState->cond, &condAttr);

    for (int i = 0; i < MAXCHANNELS; i++) {
      FLAGCXCHECK(
          flagcxCalloc(&comm->proxyState->proxyOps[i].consPeers, nranks));
      comm->proxyState->proxyOps[i].consNextChannel =
          reinterpret_cast<struct flagcxProxyOps *>(0x1);
      comm->proxyState->proxyOps[i].prodNextChannel =
          reinterpret_cast<struct flagcxProxyOps *>(0x1);
      pthread_mutex_init(&comm->proxyState->proxyOps[i].mutex, 0);
      for (int peer = 0; peer < nranks; peer++) {
        comm->proxyState->proxyOps[i].consPeers[peer].nextPeer =
            reinterpret_cast<struct flagcxProxyOps::consPeer *>(0x1);
      }
    }

    comm->groupNext = reinterpret_cast<struct flagcxHeteroComm *>(0x1);
    comm->preconnectNext = reinterpret_cast<struct flagcxHeteroComm *>(0x1);

    bool runtimeProxy = false;
    const char *runtimeEnv = flagcxGetEnv("FLAGCX_RUNTIME_PROXY");
    if (runtimeEnv) {
      runtimeProxy = (std::stoi(runtimeEnv) == 1) ? true : false;
    }
    INFO(FLAGCX_INIT, "Flagcx RuntimeProxy flag set to %d", runtimeProxy);
    if (!runtimeProxy) {
      FLAGCXCHECK(flagcxProxyInit(comm));

      // Allocate gproxyConn array for peer proxy connections
      FLAGCXCHECK(flagcxCalloc(&comm->gproxyConn, comm->nRanks));
    }
  }

  flagcxNetBufferSize = flagcxParamNetBufferSize();
  flagcxNetChunkSize = flagcxParamNetChunkSize();
  flagcxNetChunks =
      (flagcxNetBufferSize + flagcxNetChunkSize - 1) / flagcxNetChunkSize;
  flagcxP2pBufferSize = flagcxParamP2pBufferSize();
  flagcxP2pChunkSize = flagcxParamP2pChunkSize();
  flagcxP2pChunks =
      (flagcxP2pBufferSize + flagcxP2pChunkSize - 1) / flagcxP2pChunkSize;
  assert(flagcxNetChunks <= FLAGCX_NET_MAX_STEPS);
  assert(flagcxP2pChunks <= FLAGCX_P2P_MAX_STEPS);

  FLAGCXCHECK(flagcxNetInit(comm));
  // Eager proxy threads start before NET selection. Publish the selected
  // adaptor before any NET send setup request can reach the service thread.
  __atomic_store_n(&comm->proxyState->netAdaptor, comm->netAdaptor,
                   __ATOMIC_RELEASE);
  INFO(FLAGCX_INIT, "Using network %s", comm->netAdaptor->name);
  INFO(FLAGCX_INIT, "getting busId for cudaDev %d", comm->cudaDev);
  FLAGCXCHECK(getBusId(comm->cudaDev, &comm->busId));
  comm->compCap = 0;
  if (deviceAdaptor->getDeviceArchitecture != NULL) {
    const flagcxResult_t architectureResult =
        deviceAdaptor->getDeviceArchitecture(comm->cudaDev, &comm->compCap);
    if (architectureResult == flagcxSuccess) {
      INFO(FLAGCX_INIT, "device architecture %d", comm->compCap);
    } else {
      comm->compCap = 0;
      INFO(FLAGCX_INIT,
           "device architecture unavailable (result %d); using conservative "
           "GDR visibility policy",
           architectureResult);
    }
  }
  INFO(FLAGCX_INIT, "getting commHash for rank %d", comm->rank);
  comm->commHash = getHash(job->commId.internal, FLAGCX_UNIQUE_ID_BYTES);
  INFO(FLAGCX_INIT, "commHash for rank %d is %lu", comm->rank, comm->commHash);
  // TODO: put net init into a separate function

  INFO(FLAGCX_INIT, "start initTransportsRank");
  FLAGCXCHECKGOTO(initTransportsRank(comm, NULL), res, fail);

exit:
  return res;
fail:
  comm->initState = res;
  goto exit;
}

static flagcxResult_t flagcxCommInitRankDev(flagcxHeteroComm_t *newcomm,
                                            int nranks, flagcxUniqueId commId,
                                            int myrank, int cudaDev,
                                            flagcxConfig_t *config) {
  flagcxResult_t res = flagcxSuccess;
  flagcxHeteroComm_t comm = NULL;
  struct flagcxCommInitRankAsyncJob *job = NULL;
  const char *env = flagcxGetEnv("FLAGCX_COMM_ID");

  if (env && myrank == 0) {
    INFO(FLAGCX_ENV, "FLAGCX_COMM_ID set by environment to %s", env);
    FLAGCXCHECKGOTO(
        bootstrapCollCreateRoot((struct flagcxBootstrapHandle *)&commId, true),
        res, fail);
  }

  if (nranks < 1 || myrank < 0 || myrank >= nranks) {
    WARN("Invalid rank requested : %d/%d", myrank, nranks);
    res = flagcxInvalidArgument;
    goto fail;
  }

  FLAGCXCHECKGOTO(flagcxCalloc(&comm, 1), res, fail);
  comm->startMagic = comm->endMagic =
      FLAGCX_MAGIC; // Used to detect comm corruption.
  FLAGCXCHECKGOTO(flagcxCalloc((uint32_t **)&comm->abortFlagRefCount, 1), res,
                  fail);
  FLAGCXCHECKGOTO(flagcxCalloc((uint32_t **)&comm->abortFlag, 1), res, fail);
  *comm->abortFlagRefCount = 1;
  /* start with flagcxInternalError and will be changed to flagcxSuccess if init
   * succeeds. */
  comm->initState = flagcxInternalError;
  comm->nRanks = nranks;
  comm->rank = myrank;
  comm->cudaDev = cudaDev;
  comm->rmaSignalIpcSlot = -1;
  *newcomm = comm;

  FLAGCXCHECKGOTO(flagcxCalloc(&job, 1), res, fail);
  job->comm = comm;
  job->nranks = nranks;
  job->commId = commId; // C++ struct assignment
  job->myrank = myrank;
  job->cudaDev = cudaDev;
  FLAGCXCHECKGOTO(flagcxCommInitRankFunc(&job->base), res, fail);
  free(job);
exit:
  return flagcxGroupErrCheck(res);
fail:
  if (comm) {
    free((void *)comm->abortFlag);
    if (comm->abortFlagRefCount)
      free(comm->abortFlagRefCount);
    free(comm);
  }
  if (newcomm)
    *newcomm = NULL;
  goto exit;
}

flagcxResult_t flagcxHeteroCommInitRank(flagcxHeteroComm_t *newcomm, int nranks,
                                        flagcxUniqueId commId, int myrank) {
  FLAGCXCHECK(flagcxInit());
  int cudaDev = 0;
  flagcxConfig_t config = {};
  // flagcxGetDevice(&cudaDev);
  flagcxResult_t deviceResult = deviceAdaptor->getDevice(&cudaDev);
  if (deviceResult != flagcxSuccess)
    return deviceResult;
  flagcxResult_t initResult =
      flagcxCommInitRankDev(newcomm, nranks, commId, myrank, cudaDev, &config);
  if (initResult != flagcxSuccess)
    return initResult;
  return flagcxHeteroCommStartRma(newcomm);
}

flagcxResult_t flagcxHeteroCommStartRma(flagcxHeteroComm_t *owner) {
  if (owner == NULL || *owner == NULL)
    return flagcxInvalidArgument;
  flagcxResult_t result = flagcxHeteroRmaProxyStart(*owner);
  if (result == flagcxSuccess)
    return result;
  flagcxResult_t cleanup = flagcxHeteroCommRollbackInit(owner);
  return cleanup != flagcxSuccess ? cleanup : result;
}

flagcxResult_t flagcxHeteroCommCount(const flagcxHeteroComm_t comm,
                                     int *count) {
  *count = comm->nRanks;
  return flagcxSuccess;
}

flagcxResult_t flagcxHeteroCommUserRank(const flagcxHeteroComm_t comm,
                                        int *rank) {
  *rank = comm->rank;
  return flagcxSuccess;
}

flagcxResult_t flagcxHeteroCommCloseRegistrations(flagcxHeteroComm_t comm) {
  if (!comm || !comm->proxyState)
    return flagcxInvalidArgument;
  if (comm->registrationsClosed)
    return flagcxSuccess;
  {
    flagcxResult_t cleanupStatus = (flagcxProxyTransportReady(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    // Prepared relay slots pin connection-owned imports and registrations.
    // Return them while proxy progress and those connections are still alive.
    const auto cleanupStatus =
        releaseUniRunnerPreparedGroups(&comm->proxyState->uniRunnerState);
    if (cleanupStatus != flagcxSuccess)
      return cleanupStatus;
  }
  {
    flagcxResult_t cleanupStatus =
        (flagcxSymRetryPendingCleanup(comm, flagcxSymCleanupLocal));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  while (comm->symWindows != NULL) {
    if (comm->symWindows->owner == NULL)
      return flagcxInvalidUsage;
    {
      flagcxResult_t cleanupStatus = (flagcxSymWindowDeregister(
          comm, comm->symWindows->owner, flagcxSymCleanupLocal));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
  }
  {
    flagcxResult_t cleanupStatus = (flagcxSymLsaDestroy(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    flagcxResult_t cleanupStatus = (flagcxGroupDrainRejected(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    flagcxResult_t cleanupStatus = (flagcxHeteroRmaProxyStop(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    flagcxResult_t cleanupStatus = (flagcxGroupDrainRejected(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    flagcxResult_t cleanupStatus = (globalRegPool.releaseOwner(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    flagcxResult_t cleanupStatus = (globalRegPool.removeAllP2pHandles(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    flagcxResult_t cleanupStatus = (globalRegPool.removeAllNetHandles(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    flagcxResult_t cleanupStatus = (flagcxProxyCloseRelayImports(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  comm->registrationsClosed = true;
  return flagcxSuccess;
}

flagcxResult_t flagcxHeteroCommPrepareDestroy(flagcxHeteroComm_t comm) {
  if (!comm || !comm->proxyState)
    return flagcxInvalidArgument;
  {
    flagcxResult_t cleanupStatus = (deviceAdaptor->setDevice(comm->cudaDev));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    flagcxResult_t cleanupStatus = (flagcxHeteroCommCloseRegistrations(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (!comm->destroyProxyComplete) {
    {
      flagcxResult_t cleanupStatus = (flagcxProxyStop(comm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    {
      flagcxResult_t cleanupStatus = (flagcxProxyFinalize(comm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
#ifdef USE_IBUC
    {
      flagcxResult_t cleanupStatus = (flagcxIbucDrainDeferredCleanup());
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
#endif
    comm->destroyProxyComplete = true;
    // Retirement can complete safely while reporting an earlier worker error.
    // Report it once with the owner retained; a retry resumes import cleanup.
    comm->destroyProxyResult = comm->proxyState->workerCleanupResult;
    if (comm->destroyProxyResult != flagcxSuccess)
      return comm->destroyProxyResult;
  }
  return cleanupUniRunnerIpcImports(&comm->proxyState->uniRunnerState);
}

static flagcxResult_t flagcxHeteroCommAgreeIpcClose(flagcxHeteroComm_t comm,
                                                    flagcxResult_t local) {
  if (comm->nRanks <= 1)
    return local;
  if (!comm->bootstrap)
    return flagcxInvalidUsage;
  flagcxComm domain = {};
  domain.rank = comm->rank;
  domain.nranks = comm->nRanks;
  domain.bootstrap = comm->bootstrap;
  flagcxResult_t common = local;
  {
    flagcxResult_t cleanupStatus =
        (flagcxConvergeBootstrapStatus(&domain, local, &common));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  return common;
}

static flagcxResult_t
flagcxHeteroCommFinalizeInternal(flagcxHeteroComm_t comm) {
  if (flagcxGetGroupDepth() != 0)
    return flagcxInvalidUsage;
  __atomic_store_n(&comm->closeStarted, true, __ATOMIC_RELEASE);
  while (comm->closePhase < 4) {
    flagcxResult_t local = deviceAdaptor->setDevice(comm->cudaDev);
    {
      flagcxResult_t cleanupStatus =
          (flagcxHeteroCommAgreeIpcClose(comm, local));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    if (!comm->closeLocalDone) {
      if (comm->closePhase == 0) {
        local = flagcxGroupDrainRejected(comm);
        if (local == flagcxSuccess)
          local = flagcxHeteroRmaProxyQuiesce(comm);
        if (local == flagcxSuccess)
          local = flagcxProxyTransportReady(comm);
      } else if (comm->closePhase == 1)
        local = flagcxHeteroCommCloseRegistrations(comm);
      else if (comm->closePhase == 2)
        local = flagcxHeteroCommPrepareDestroy(comm);
      else {
        for (int i = 0; local == flagcxSuccess && i < comm->ipcTableSize; ++i)
          local = releaseIpcTableEntry(&comm->ipcTable[i]);
      }
      if (local == flagcxSuccess)
        comm->closeLocalDone = true;
    }
    {
      flagcxResult_t cleanupStatus =
          (flagcxHeteroCommAgreeIpcClose(comm, local));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    ++comm->closePhase;
    comm->closeLocalDone = false;
  }
  comm->importsClosedConfirmed = true;
  return flagcxSuccess;
}

flagcxResult_t flagcxHeteroCommFinalize(flagcxHeteroComm_t comm) {
  if (!comm)
    return flagcxInvalidArgument;
  if (comm->importsClosedConfirmed)
    return flagcxSuccess;
  if (comm->ownerComm)
    return flagcxCommFinalize(comm->ownerComm);
  int expected = 0;
  if (!__atomic_compare_exchange_n(&comm->closeRunning, &expected, 1, false,
                                   __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
    return flagcxInProgress;
  flagcxResult_t result = flagcxHeteroCommFinalizeInternal(comm);
  __atomic_store_n(&comm->closeRunning, 0, __ATOMIC_RELEASE);
  return result;
}

flagcxResult_t flagcxHeteroCommDestroy(flagcxHeteroComm_t comm) {
  if (comm == NULL)
    return flagcxSuccess;
  flagcxResult_t deviceResult = deviceAdaptor->setDevice(comm->cudaDev);
  FLAGCXCHECK(deviceResult);
  if (deviceResult == flagcxInProgress)
    return deviceResult;
  if (comm->initRollbackPending) {
    {
      flagcxResult_t cleanupStatus = (flagcxHeteroRmaProxyQuiesce(comm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    {
      flagcxResult_t cleanupStatus = (flagcxHeteroCommPrepareDestroy(comm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    // Initializers have not admitted application operations or published a
    // Device API exporter. Local rollback may release these private owners.
    comm->importsClosedConfirmed = true;
  } else {
    {
      flagcxResult_t cleanupStatus = (flagcxHeteroCommFinalize(comm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
  }
  {
    flagcxResult_t cleanupStatus = (flagcxProxyDestroy(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    flagcxResult_t cleanupStatus =
        (cleanupUniRunnerPersistentState(&comm->proxyState->uniRunnerState));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    flagcxResult_t cleanupStatus = (flagcxHeteroRmaProxyRelease(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    flagcxResult_t pending = flagcxHeteroReleaseFlushState(comm);
    FLAGCXCHECK(pending);
    if (pending == flagcxInProgress)
      return pending;
  }
  if (comm->bootstrap) {
    {
      flagcxResult_t cleanupStatus = (bootstrapClose(comm->bootstrap));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    comm->bootstrap = nullptr;
  }
  if (comm->netPluginHeld) {
    {
      flagcxResult_t cleanupStatus = (flagcxNetAdaptorPluginFinalize());
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    comm->netPluginHeld = false;
  }
  delete comm->workerPool;
  comm->workerPool = NULL;
  for (int i = 0; i < MAXCHANNELS; i++) {
    free(comm->channels[i].ring.userRanks);
    for (int r = 0; comm->channels[i].peers != nullptr && r < comm->nRanks;
         r++) {
      free(comm->channels[i].peers[r]);
    }
    free(comm->channels[i].peers);
  }
  for (int i = 0; i < MAXCHANNELS; i++) {
    pthread_mutex_destroy(&comm->proxyState->proxyOps[i].mutex);
    free(comm->proxyState->proxyOps[i].consPeers);
  }
  pthread_mutex_destroy(&comm->proxyState->mutex);
  pthread_mutex_destroy(&comm->proxyState->rpcMutex);
  pthread_mutex_destroy(&comm->proxyState->relayImportMutex);
  pthread_cond_destroy(&comm->proxyState->cond);

  free(comm->connectSend);
  free(comm->connectRecv);
  if (comm->gproxyConn) {
    // ProxyDestroy has already released caller-side shadows. Remote handles
    // belong to the peer's service thread.
    free(comm->gproxyConn);
  }
  free(comm->proxyState);
  free(comm->tasks.peers);
  free(comm->tasks.p2pOrder);
  free(comm->p2pSchedule);
  delete comm->uniRunnerTopology;
  comm->uniRunnerTopology = NULL;
  free((void *)comm->abortFlag);
  free(comm->abortFlagRefCount);
  if (comm->topoServer) {
    flagcxTopoFree(comm->topoServer);
  }
  if (comm->interServerTopo) {
    flagcxInterServerTopoFree(comm->interServerTopo);
  }
  if (comm->nodeRanks != NULL) {
    // Flat scheduling may change nNodes; rankToNode retains the allocation's
    // original node domain.
    int allocatedNodes = 0;
    for (int rank = 0; rank < comm->nRanks; ++rank)
      allocatedNodes = std::max(allocatedNodes, comm->rankToNode[rank] + 1);
    for (int node = 0; node < allocatedNodes; ++node)
      free(comm->nodeRanks[node].localRankToRank);
    free(comm->nodeRanks);
  }
  free(comm->rankToNode);
  free(comm->rankToLocalRank);
  free(comm->peerInfo);
  free(comm);

  return flagcxSuccess;
}

flagcxResult_t flagcxHeteroCommRollbackInit(flagcxHeteroComm_t *owner) {
  if (owner == NULL || *owner == NULL)
    return flagcxSuccess;
  (*owner)->initRollbackPending = true;
  {
    flagcxResult_t cleanupStatus = (flagcxHeteroCommDestroy(*owner));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  *owner = NULL;
  return flagcxSuccess;
}
