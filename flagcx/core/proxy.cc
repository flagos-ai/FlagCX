/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE-NCCL.txt for license information
 ************************************************************************/

#include "proxy.h"
#include "adaptor.h"
#include "bootstrap.h"
#include "comm.h"
#include "device_api/completion_word.h"
#include "device_api/flagcx_device.h" // flagcxDevCommInternal, devComm
#include "flagcx_hetero.h"
#include "flagcx_kernel.h" // FLAGCX_DEVICE_CTA_COUNT
#include "info.h"
#include "kernel_proxy_completion.h"
#include "kernel_proxy_transport.h"
#include "net.h"
#include "onesided.h"
#include "p2p.h"
#include "setup_trace.h"
#include "socket.h"
#include "transport.h"
#include "worker_pool.h"
#define ENABLE_TIMER 0
#include "timer.h"

#include <assert.h>
#include <errno.h>
#include <new>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
using namespace std;

enum { proxyRecv = 0, proxySend = 1 };
extern union flagcxSocketAddress bootstrapNetIfAddr;

static bool proxyMatchOpType(int type) {
  switch (type) {
    case flagcxProxyMsgInit:
    case flagcxProxyMsgSharedInit:
    case flagcxProxyMsgSetup:
    case flagcxProxyMsgConnect:
    case flagcxProxyMsgGetFd:
    case flagcxProxyMsgRegister:
    case flagcxProxyMsgDeregister:
    case flagcxProxyMsgRegMr:
    case flagcxProxyMsgDeregMr:
    case flagcxProxyMsgSendRecv:
    case flagcxProxyMsgCancelRelay:
    case flagcxProxyMsgReleaseRelay:
    case flagcxProxyMsgLeaseRelay:
      return true;
    default:
      return false;
  }
}

static bool proxyCleanupOpType(int type) {
  return type == flagcxProxyMsgDeregister || type == flagcxProxyMsgDeregMr ||
         type == flagcxProxyMsgCancelRelay ||
         type == flagcxProxyMsgReleaseRelay;
}

FLAGCX_TEMPLETELIST_DEFINE(ProdProgChannel, struct flagcxProxyOps,
                           prodPrevChannel, prodNextChannel);
FLAGCX_TEMPLETELIST_DEFINE(ConsProgChannel, struct flagcxProxyOps,
                           consPrevChannel, consNextChannel);
FLAGCX_TEMPLETELIST_DEFINE(ProgPeer, struct flagcxProxyOps::consPeer, prevPeer,
                           nextPeer);

flagcxResult_t
flagcxProxyProgressChannelJoin(struct flagcxProxyState *proxyState,
                               struct flagcxProxyState *) {

  return flagcxSuccess;
}

static flagcxResult_t asyncProxyOpEnqueue(struct flagcxProxyLocalPeer *peer,
                                          flagcxProxyAsyncOp *newOp) {
  flagcxProxyAsyncOp *list = peer->asyncOps;
  if (list == NULL) {
    peer->asyncOps = newOp;
  } else {
    while (list->next)
      list = list->next;
    list->next = newOp;
    newOp->prev = list;
  }
  return flagcxSuccess;
}

// Counts concrete queued transport owners, including deferred retirement.
// Stream completion alone cannot retire accepted requests after cancellation.
flagcxResult_t flagcxProxyTransportReady(struct flagcxHeteroComm *comm) {
  if (comm == NULL)
    return flagcxSuccess;
  flagcxResult_t result = flagcxHeteroDrainFlushRequests(comm);
  FLAGCXCHECK(result);
  if (result == flagcxInProgress)
    return result;
  if (__atomic_load_n(&comm->rejectedGroupOps, __ATOMIC_ACQUIRE) != NULL)
    return flagcxInProgress;
  if (comm->proxyState != NULL &&
      __atomic_load_n(&comm->proxyState->pendingTransportOps,
                      __ATOMIC_ACQUIRE) != 0)
    return flagcxInProgress;
  return flagcxSuccess;
}

// Private scratch may outlive a cancelled callback while its accepted copy or
// network requests are still retiring. This counts only the transport queue.
flagcxResult_t flagcxProxyScratchReady(struct flagcxHeteroComm *comm) {
  if (comm == NULL)
    return flagcxSuccess;
  flagcxResult_t result = flagcxHeteroDrainFlushRequests(comm);
  FLAGCXCHECK(result);
  if (result == flagcxInProgress)
    return result;
  if (__atomic_load_n(&comm->rejectedGroupOps, __ATOMIC_ACQUIRE) != NULL)
    return flagcxInProgress;
  if (comm->proxyState == NULL)
    return flagcxSuccess;
  flagcxResult_t error =
      __atomic_load_n(&comm->proxyState->asyncResult, __ATOMIC_ACQUIRE);
  if (error != flagcxSuccess && error != flagcxInProgress &&
      __atomic_load_n(&comm->proxyState->pendingTransportOps,
                      __ATOMIC_ACQUIRE) != 0)
    return flagcxInProgress;
  return flagcxSuccess;
}

static void proxyTransportRetired(struct flagcxProxyState *state,
                                  struct flagcxProxyOp *op) {
  if (op->retirementCounted) {
    __atomic_fetch_sub(&state->pendingTransportOps, 1, __ATOMIC_RELEASE);
    op->retirementCounted = false;
  }
}

flagcxResult_t flagcxProxyRecordCopy(struct flagcxProxyArgs *args,
                                     flagcxEvent_t event,
                                     flagcxStream_t stream) {
  int slot = -1;
  for (int i = 0; i < FLAGCX_NET_MAX_STEPS; ++i) {
    if (args->pendingCopyEvents[i] == event) {
      slot = i;
      break;
    }
    if (slot == -1 && args->pendingCopyEvents[i] == NULL)
      slot = i;
  }
  if (slot == -1 || event == NULL)
    return flagcxInternalError;
  flagcxResult_t result = deviceAdaptor->eventRecord(event, stream);
  if (result == flagcxSuccess) {
    args->pendingCopyEvents[slot] = event;
    args->copyUncertain = false;
  }
  return result;
}

// Cancellation stops new posting. Already accepted copies and native requests
// remain owned until their actual completion, independently of logical done.
static flagcxResult_t proxyRetireAccepted(flagcxProxyConnection *connection,
                                          flagcxProxyArgs *args, int *retired) {
  *retired = 0;
  if (args->copyUncertain || args->nativeUncertain)
    return flagcxUnhandledDeviceError;
  for (auto &event : args->pendingCopyEvents) {
    if (event == NULL)
      continue;
    flagcxResult_t result = deviceAdaptor->eventQuery(event);
    if (result != flagcxSuccess)
      return result;
    event = NULL;
  }
  for (auto &sub : args->subs) {
    for (auto &request : sub.requests) {
      if (request == NULL || request == (void *)0x1)
        continue;
      if (connection == NULL || connection->transport != TRANSPORT_NET ||
          connection->transportResources == NULL)
        return flagcxInternalError;
      auto *net =
          connection->send
              ? ((sendNetResources *)connection->transportResources)->netAdaptor
              : ((recvNetResources *)connection->transportResources)
                    ->netAdaptor;
      int done = 0, sizes = 0;
      flagcxResult_t result = net->test(request, &done, &sizes);
      if (done)
        request = NULL;
      if (result != flagcxSuccess)
        return result;
      if (!done)
        return flagcxInProgress;
    }
  }
  *retired = 1;
  return flagcxSuccess;
}

static flagcxResult_t asyncProxyOpDequeue(struct flagcxProxyLocalPeer *peer,
                                          flagcxProxyAsyncOp *op) {
  {
    flagcxResult_t cleanupStatus =
        (flagcxReleaseSemaphore(&op->args.semaphore));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (peer->asyncOps == op)
    peer->asyncOps = op->next;
  if (op->next)
    op->next->prev = op->prev;
  if (op->prev)
    op->prev->next = op->next;
  if (op->reqSize)
    free(op->reqBuff);
  if (op->respSize)
    free(op->respBuff);
  delete op;
  return flagcxSuccess;
}

flagcxResult_t
flagcxProxyRecordConnectionError(struct flagcxProxyConnection *connection,
                                 flagcxResult_t result) {
  if (connection == NULL || result == flagcxSuccess ||
      result == flagcxInProgress)
    return result;

  flagcxResult_t expected = flagcxSuccess;
  __atomic_compare_exchange_n(&connection->result, &expected, result, false,
                              __ATOMIC_RELEASE, __ATOMIC_RELAXED);
  __atomic_store_n(&connection->state, connFailed, __ATOMIC_RELEASE);
  return result;
}

flagcxResult_t
flagcxProxyGetConnectionError(struct flagcxProxyConnection *connection) {
  if (connection == NULL)
    return flagcxInvalidArgument;
  if (__atomic_load_n(&connection->state, __ATOMIC_ACQUIRE) != connFailed)
    return flagcxSuccess;

  flagcxResult_t result =
      __atomic_load_n(&connection->result, __ATOMIC_ACQUIRE);
  return result == flagcxSuccess ? flagcxInternalError : result;
}

// Complete every parsed control RPC exactly once. Permanent setup/connect
// failures still need a response so the caller cannot wait forever or treat a
// half-built connection as usable.
static void proxyReleaseRetiredRelaySlot(flagcxProxyAsyncOp *op) {
  if (op->type != flagcxProxyMsgSendRecv || op->connection == NULL ||
      !op->connection->send || op->connection->transport != TRANSPORT_NET ||
      op->connection->transportResources == NULL ||
      op->reqSize != sizeof(flagcxNetRelaySendRequest) || op->reqBuff == NULL)
    return;
  auto *resources = (sendNetResources *)op->connection->transportResources;
  auto *request = (flagcxNetRelaySendRequest *)op->reqBuff;
  flagcxNetReleaseRelaySlot(resources, op->connection, request->requestId);
}

static flagcxResult_t proxyServiceCompleteOp(struct flagcxProxyLocalPeer *peer,
                                             struct flagcxProxyAsyncOp **owner,
                                             int *asyncOpCount,
                                             flagcxResult_t result) {
  struct flagcxProxyAsyncOp *op = *owner;
  int retired = 0;
  flagcxResult_t retirement =
      proxyRetireAccepted(op->connection, &op->args, &retired);
  if (result == flagcxSuccess && !retired) {
    if (retirement == flagcxSuccess || retirement == flagcxInProgress)
      return flagcxInProgress;
    result = retirement;
    flagcxProxyRecordConnectionError(op->connection, result);
  }
  // A response is attempted once, but physical retirement must continue after
  // a terminal error. Consuming the operation is independent of send success.
  if (op->cleanupOnly) {
    if (!retired)
      return retirement == flagcxSuccess ? flagcxInProgress : retirement;
    proxyReleaseRetiredRelaySlot(op);
    if (op->connection != NULL && op->connection->activeRelayOp == op)
      op->connection->activeRelayOp = NULL;
    asyncProxyOpDequeue(peer, op);
    --*asyncOpCount;
    *owner = NULL;
    return flagcxSuccess;
  }
  op->cleanupOnly = true;
  if (retired)
    proxyReleaseRetiredRelaySlot(op);
  if (op->type == flagcxProxyMsgSendRecv && op->respBuff != NULL &&
      op->respSize == 1) {
    // A completed NET send no longer reads this slot. A failed send must not
    // permit the source to overwrite the relay-owned buffer.
    op->respBuff[0] = retired ? 1 : 0;
  } else if (result != flagcxSuccess && op->respBuff != NULL &&
             op->respSize > 0 &&
             !(op->type == flagcxProxyMsgRegister && op->connection != NULL &&
               op->connection->transport == TRANSPORT_NET &&
               op->respSize == sizeof(void *))) {
    memset(op->respBuff, 0, op->respSize);
  }

  flagcxProxyRpcResponseHeader resp = {op->opId, result, op->respSize};
  flagcxResult_t sendResult =
      flagcxSocketSend(&peer->sock, &resp, sizeof(resp));
  if (sendResult == flagcxSuccess && op->respSize > 0)
    sendResult = flagcxSocketSend(&peer->sock, op->respBuff, op->respSize);

  if (retired) {
    if (op->connection != NULL && op->connection->activeRelayOp == op)
      op->connection->activeRelayOp = NULL;
    asyncProxyOpDequeue(peer, op);
    (*asyncOpCount)--;
    *owner = NULL;
  }
  return sendResult;
}

// ============================================================
// Proxy Init Request/Response (forward declarations for connection pool)
// ============================================================

struct flagcxProxyInitReq {
  int transport;
  int send;
  int tpLocalRank;
  int tpRank;
  int sameProcess;
};

struct flagcxProxyInitResp {
  flagcxProxyConnection *connection;
};

static flagcxResult_t
flagcxNetProxyConnect(struct flagcxProxyConnection *connection,
                      struct flagcxProxyState *proxyState, void *reqBuff,
                      int reqSize, void *respBuff, int respSize, int *done);

static flagcxResult_t flagcxNetRelaySendRpc(flagcxProxyAsyncOp *op,
                                            flagcxHeteroComm *comm,
                                            int sourceRank, int *done) {
  (void)comm;
  (void)sourceRank;
  if (op->reqSize != sizeof(flagcxNetRelaySendRequest) || op->respSize != 1 ||
      op->reqBuff == NULL || op->connection == NULL || !op->connection->send ||
      op->connection->transport != TRANSPORT_NET ||
      op->connection->state != connConnected || flagcxNetChunks <= 0 ||
      flagcxNetChunkSize <= 0)
    return flagcxInvalidArgument;
  auto *resources =
      static_cast<sendNetResources *>(op->connection->transportResources);
  if (resources == NULL || resources->netSendComm == NULL ||
      !resources->relayIpcBuffer || resources->relayExportBuffer == NULL ||
      resources->buffers[0] != resources->relayExportBuffer ||
      resources->mhandles[0] == NULL)
    return flagcxInvalidArgument;
  const auto *request =
      reinterpret_cast<const flagcxNetRelaySendRequest *>(op->reqBuff);
  if (request->bytes == 0 || request->bytes > (size_t)flagcxNetChunkSize ||
      request->sequence == UINT64_MAX || request->requestId == 0)
    return flagcxInvalidArgument;
  if (!flagcxNetRelaySlotOwned(resources, op->connection, request->requestId,
                               request->slot) ||
      flagcxNetRelaySlotOffset(request->slot) + request->bytes >
          static_cast<size_t>(resources->buffSizes[0]))
    return flagcxInvalidArgument;

  if (op->connection->activeRelayOp != NULL &&
      op->connection->activeRelayOp != op)
    return flagcxSuccess;
  op->connection->activeRelayOp = op;

  if (op->args.semaphore == nullptr) {
    op->args.chunkSize = flagcxNetChunkSize;
    op->args.chunkSteps = 1;
    op->args.sendStepMask = flagcxNetChunks - 1;
    op->args.opId = 0;
    op->args.step = 0;
    FLAGCXCHECK(flagcxCollProxyTransportInit(
        &op->args.collTransport, (uint32_t)flagcxNetChunks, request->generation,
        request->orderingKey, request->submitFlags));
    FLAGCXCHECK(flagcxNetCompletionScoreboardInit(
        &op->args.collTransport.scoreboard, op->args.collTransport.entries,
        (uint32_t)flagcxNetChunks, request->generation, request->sequence));
    op->args.collTransport.nextSubmit = request->sequence;
    op->args.sequenceBase = request->sequence;
    op->args.collTransport.laneMask = &op->connection->collDataLaneMask;
    op->args.regBufFlag = 1;
    op->args.regHandle = resources->mhandles[0];
    op->args.semaphore = std::make_shared<flagcxHostSemaphore>();
    op->args.semaphore->addCounter(0);
    op->args.semaphore->signalStart();
  }

  flagcxResult_t sendResult = flagcxProxySend(
      resources,
      resources->relayExportBuffer + flagcxNetRelaySlotOffset(request->slot),
      request->bytes, &op->args);
  if (sendResult != flagcxSuccess) {
    // A failed NET operation may still have an outstanding DMA read.
    flagcxNetPoisonRelayPool(resources);
    return sendResult;
  }
  *done = op->args.done;
  if (*done)
    flagcxNetReleaseRelaySlot(resources, op->connection, request->requestId);
  return flagcxSuccess;
}

static flagcxResult_t
flagcxNetSendProxySetup(struct flagcxProxyConnection *connection,
                        struct flagcxProxyState *proxyState, void *reqBuff,
                        int reqSize, void *respBuff, int respSize, int *done);
static flagcxResult_t
flagcxNetProxyRegister(struct flagcxProxyConnection *connection,
                       struct flagcxProxyState *proxyState, void *reqBuff,
                       int reqSize, void *respBuff, int respSize, int *done);
static flagcxResult_t
flagcxNetProxyDeregister(struct flagcxProxyConnection *connection,
                         struct flagcxProxyState *proxyState, void *reqBuff,
                         int reqSize, int *done);

static struct flagcxTransportComm flagcxP2pSendTransportComm = {
    NULL,
    NULL,
    NULL,
    NULL,
    flagcxP2pSendProxySetup,
    flagcxP2pSendProxyConnect,
    NULL,
    NULL,
    flagcxP2pProxyRegister,
    flagcxP2pProxyDeregister,
    flagcxP2pPrepareProxyOp,
    flagcxP2pProgressProxyOp,
    flagcxP2pCleanupProxyConnection,
};

static struct flagcxTransportComm flagcxP2pRecvTransportComm = {
    NULL,
    NULL,
    NULL,
    NULL,
    flagcxP2pRecvProxySetup,
    flagcxP2pRecvProxyConnect,
    NULL,
    NULL,
    flagcxP2pProxyRegister,
    flagcxP2pProxyDeregister,
    flagcxP2pPrepareProxyOp,
    flagcxP2pProgressProxyOp,
    flagcxP2pCleanupProxyConnection,
};

static struct flagcxTransportComm flagcxNetSendTransportComm = {
    NULL,
    NULL,
    NULL,
    NULL,
    flagcxNetSendProxySetup,
    flagcxNetProxyConnect,
    NULL,
    NULL,
    flagcxNetProxyRegister,
    flagcxNetProxyDeregister,
    flagcxNetPrepareProxyOp,
    flagcxNetProgressProxyOp,
    flagcxNetCleanupProxyConnection,
};

static struct flagcxTransportComm flagcxNetRecvTransportComm = {
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    flagcxNetProxyConnect,
    NULL,
    NULL,
    flagcxNetProxyRegister,
    flagcxNetProxyDeregister,
    flagcxNetPrepareProxyOp,
    flagcxNetProgressProxyOp,
    flagcxNetCleanupProxyConnection,
};

static struct flagcxTransportComm *flagcxProxyTransportComm(int transport,
                                                            int send) {
  if (transport == TRANSPORT_P2P)
    return send ? &flagcxP2pSendTransportComm : &flagcxP2pRecvTransportComm;
  if (transport == TRANSPORT_NET)
    return send ? &flagcxNetSendTransportComm : &flagcxNetRecvTransportComm;
  return NULL;
}

// ============================================================
// Connection Pool
// ============================================================

#define FLAGCX_PROXY_CONN_POOL_SIZE_POW2 7
#define FLAGCX_PROXY_CONN_POOL_SIZE (1 << (FLAGCX_PROXY_CONN_POOL_SIZE_POW2))
#define FLAGCX_PROXY_CONN_POOL_MASK ((FLAGCX_PROXY_CONN_POOL_SIZE)-1)

static flagcxResult_t
flagcxProxyNewConnection(struct flagcxProxyConnectionPool *pool, int *id) {
  if (pool->offset == FLAGCX_PROXY_CONN_POOL_SIZE) {
    FLAGCXCHECK(flagcxRealloc(&pool->pools, pool->banks, pool->banks + 1));
    FLAGCXCHECK(
        flagcxCalloc(pool->pools + pool->banks, FLAGCX_PROXY_CONN_POOL_SIZE));
    pool->banks++;
    pool->offset = 0;
  }
  *id = ((pool->banks - 1) << FLAGCX_PROXY_CONN_POOL_SIZE_POW2) + pool->offset;
  pool->offset++;
  return flagcxSuccess;
}

static flagcxResult_t
flagcxProxyGetConnection(struct flagcxProxyConnectionPool *pool, int id,
                         struct flagcxProxyConnection **conn) {
  int bank = id >> FLAGCX_PROXY_CONN_POOL_SIZE_POW2;
  int offset = id & FLAGCX_PROXY_CONN_POOL_MASK;
  if ((id < 0) || (pool->pools == NULL) || (bank >= pool->banks) ||
      (pool->pools[bank] == NULL))
    return flagcxInternalError;
  *conn = pool->pools[bank] + offset;
  return flagcxSuccess;
}

static flagcxResult_t
proxyConnInit(struct flagcxProxyLocalPeer *peer,
              struct flagcxProxyConnectionPool *connectionPool,
              struct flagcxHeteroComm *comm, struct flagcxProxyInitReq *req,
              struct flagcxProxyInitResp *resp,
              struct flagcxProxyConnection **connection) {
  int id;
  FLAGCXCHECK(flagcxProxyNewConnection(connectionPool, &id));
  FLAGCXCHECK(flagcxProxyGetConnection(connectionPool, id, connection));

  (*connection)->sock = &peer->sock;
  (*connection)->transport = req->transport;
  (*connection)->send = req->send;
  (*connection)->tcomm = flagcxProxyTransportComm(req->transport, req->send);
  if ((*connection)->tcomm == NULL)
    return flagcxNotSupported;
  (*connection)->tpLocalRank = req->tpLocalRank;
  (*connection)->tpRank = req->tpRank;
  (*connection)->sameProcess = req->sameProcess;
  (*connection)->cudaDev = comm->cudaDev;
  peer->tpLocalRank = req->tpLocalRank;
  peer->tpRank = req->tpRank;

  resp->connection = *connection;

  INFO(FLAGCX_PROXY,
       "[Service thread] New proxy %s connection %d from local rank %d, "
       "transport %d",
       (*connection)->send ? "send" : "recv", id, (*connection)->tpLocalRank,
       (*connection)->transport);
  __atomic_store_n(&(*connection)->result, flagcxSuccess, __ATOMIC_RELEASE);
  __atomic_store_n(&(*connection)->state, connInitialized, __ATOMIC_RELEASE);
  return flagcxSuccess;
}

static flagcxResult_t
proxyFreeConnection(struct flagcxProxyConnection *connection,
                    struct flagcxHeteroComm *comm, bool closeP2pImports) {
  if (connection == NULL || connection->tcomm == NULL ||
      connection->tcomm->cleanupProxyConnection == NULL)
    return flagcxSuccess;
  if (!closeP2pImports && connection->transport == TRANSPORT_P2P &&
      connection->transportResources != NULL &&
      connection->tcomm->cleanupProxyConnection ==
          flagcxP2pCleanupProxyConnection) {
    struct flagcxP2pResources *resources =
        (struct flagcxP2pResources *)connection->transportResources;
    resources->importsClosedConfirmed = comm->importsClosedConfirmed;
  }
  return connection->tcomm->cleanupProxyConnection(
      connection, closeP2pImports ? flagcxTransportCleanupCloseImports
                                  : flagcxTransportCleanupReleaseResources);
}

static void flagcxProxyCaptureCleanupResult(flagcxResult_t nextResult,
                                            flagcxResult_t *firstResult) {
  if (nextResult != flagcxSuccess && *firstResult == flagcxSuccess)
    *firstResult = nextResult;
}

static flagcxResult_t
flagcxProxyFreeConnections(struct flagcxProxyConnectionPool *pool,
                           struct flagcxHeteroComm *comm, int phase) {
  flagcxResult_t result = flagcxSuccess;

  if (pool == NULL)
    return flagcxSuccess;
  for (int b = 0; b < pool->banks; ++b) {
    if (pool->pools[b] == NULL)
      continue;
    int max = b == pool->banks - 1 ? pool->offset : FLAGCX_PROXY_CONN_POOL_SIZE;
    for (int i = 0; i < max; ++i) {
      struct flagcxProxyConnection *connection = pool->pools[b] + i;
      if (connection->state == connUninitialized ||
          connection->cleanupImportsDone)
        continue;
      flagcxResult_t current = proxyFreeConnection(connection, comm, true);
      if (current == flagcxSuccess)
        connection->cleanupImportsDone = true;
      flagcxProxyCaptureCleanupResult(current, &result);
    }
  }
  if (result != flagcxSuccess || phase == flagcxTransportCleanupCloseImports)
    return result;
  for (int b = 0; b < pool->banks; ++b) {
    if (pool->pools[b] == NULL)
      continue;
    bool bankReleased = true;
    int max = b == pool->banks - 1 ? pool->offset : FLAGCX_PROXY_CONN_POOL_SIZE;
    for (int i = 0; i < max; ++i) {
      struct flagcxProxyConnection *connection = pool->pools[b] + i;
      if (connection->state == connUninitialized ||
          connection->cleanupResourcesDone)
        continue;
      flagcxResult_t current = proxyFreeConnection(connection, comm, false);
      if (current == flagcxSuccess) {
        free(connection->transportResources);
        connection->transportResources = NULL;
        connection->cleanupResourcesDone = true;
      } else {
        bankReleased = false;
      }
      flagcxProxyCaptureCleanupResult(current, &result);
    }
    if (bankReleased) {
      free(pool->pools[b]);
      pool->pools[b] = NULL;
    }
  }
  if (result != flagcxSuccess)
    return result;
  free(pool->pools);
  pool->pools = NULL;
  pool->banks = 0;
  return flagcxSuccess;
}

static flagcxResult_t SaveProxy(struct flagcxHeteroComm *comm,
                                struct flagcxChannel *channel, int type,
                                int peer, struct flagcxProxyOp *op,
                                int connIndex, bool *justInquire) {
  if (peer < 0)
    return flagcxSuccess;

  flagcxResult_t asyncResult =
      __atomic_load_n(&comm->proxyState->asyncResult, __ATOMIC_ACQUIRE);
  if (asyncResult != flagcxSuccess && asyncResult != flagcxInProgress)
    return asyncResult;

  if (justInquire)
    *justInquire = true;
  else {
    struct flagcxProxyOps *proxyOps;
    struct flagcxIntruQueue<struct flagcxProxyOp, &flagcxProxyOp::next> *queue;

    proxyOps = &comm->proxyState->proxyOps[op->channelId];
    queue = type == proxySend ? &proxyOps->prodPeers.sendQueue
                              : &proxyOps->prodPeers.recvQueue;

    pthread_mutex_lock(&comm->proxyState->mutex);
    flagcxProdProgChannelListEnList(&comm->proxyState->prodProgChannelHead,
                                    proxyOps);
    op->retirementCounted = true;
    __atomic_fetch_add(&comm->proxyState->pendingTransportOps, 1,
                       __ATOMIC_RELEASE);
    flagcxIntruQueueEnqueue(queue, op);
    pthread_cond_signal(&comm->proxyState->cond);
    pthread_mutex_unlock(&comm->proxyState->mutex);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxProxySavePreparedOps(flagcxHeteroComm_t comm,
                                          flagcxProxyOp *const *ops,
                                          size_t count) {
  if (comm == nullptr || (count != 0 && ops == nullptr))
    return flagcxInvalidArgument;
  auto *state = comm->proxyState;
  const auto error = __atomic_load_n(&state->asyncResult, __ATOMIC_ACQUIRE);
  if (error != flagcxSuccess && error != flagcxInProgress)
    return error;
  // Validate the entire batch before transferring ownership of any slot.
  for (size_t i = 0; i < count; ++i)
    if (!ops[i]->prepared || ops[i]->channelId >= MAXCHANNELS ||
        ops[i]->root < 0 || ops[i]->root >= comm->nRanks ||
        (ops[i]->pattern != flagcxPatternSend &&
         ops[i]->pattern != flagcxPatternRecv) ||
        (ops[i]->pattern == flagcxPatternRecv && ops[i]->root == comm->rank))
      return flagcxInvalidUsage;
  pthread_mutex_lock(&state->mutex);
  for (size_t i = 0; i < count; ++i) {
    auto *op = ops[i];
    auto *channel = &state->proxyOps[op->channelId];
    flagcxProdProgChannelListEnList(&state->prodProgChannelHead, channel);
    op->selfCopy = op->root == comm->rank;
    op->retirementCounted = true;
    __atomic_store_n(&op->preparedRetired, false, __ATOMIC_RELEASE);
    __atomic_fetch_add(&state->pendingTransportOps, 1, __ATOMIC_RELEASE);
    if (op->pattern == flagcxPatternSend)
      flagcxIntruQueueEnqueue(&channel->prodPeers.sendQueue, op);
    else
      flagcxIntruQueueEnqueue(&channel->prodPeers.recvQueue, op);
  }
  pthread_cond_signal(&state->cond);
  pthread_mutex_unlock(&state->mutex);
  return flagcxSuccess;
}

flagcxResult_t flagcxProxySaveOp(struct flagcxHeteroComm *comm,
                                 struct flagcxProxyOp *op, bool *justInquire) {
  struct flagcxChannel *channel = &comm->channels[op->channelId];
  if (justInquire)
    *justInquire = false;
  switch (op->pattern) {
    case flagcxPatternSend:
      // Self-copy will be saved as a send operation
      if (op->root == comm->rank)
        op->selfCopy = 1;
      FLAGCXCHECK(
          SaveProxy(comm, channel, proxySend, op->root, op, 0, justInquire));
      break;
    case flagcxPatternRecv:
      if (op->root == comm->rank)
        return flagcxSuccess;
      FLAGCXCHECK(
          SaveProxy(comm, channel, proxyRecv, op->root, op, 0, justInquire));
      break;
  }
  return flagcxSuccess;
}

// Only for double check purpose, we can check if the progress queue is empty
// It is safe to not call this function in the progress thread.
static void flagcxProgressQueEmptyCheck(struct flagcxProxyState *proxyState) {
  bool error = 0;
  if (!flagcxProdProgChannelListEmpty(proxyState->prodProgChannelHead) ||
      !flagcxConsProgChannelListEmpty(proxyState->consProgChannelHead)) {
    error = 1;
  }
  for (int i = 0; i < MAXCHANNELS; i++) {
    if (!flagcxProgPeerListEmpty(proxyState->proxyOps[i].consProgPeerHead))
      error = 1;
    for (int r = 0; r < proxyState->nRanks; r++) {
      if (!flagcxIntruQueueEmpty(
              &proxyState->proxyOps[i].consPeers[r].sendQueue) ||
          !flagcxIntruQueueEmpty(
              &proxyState->proxyOps[i].consPeers[r].recvQueue))
        error = 1;
    }
    if (!flagcxIntruQueueEmpty(&proxyState->proxyOps[i].prodPeers.sendQueue) ||
        !flagcxIntruQueueEmpty(&proxyState->proxyOps[i].prodPeers.recvQueue))
      error = 1;
  }
  if (error)
    INFO(FLAGCX_INIT, "progress queue is not empty");
}

flagcxResult_t flagcxProxyRecordAsyncError(struct flagcxProxyState *proxyState,
                                           flagcxResult_t res) {
  if (proxyState == NULL || res == flagcxSuccess || res == flagcxInProgress)
    return res;

  flagcxResult_t expected = flagcxSuccess;
  __atomic_compare_exchange_n(&proxyState->asyncResult, &expected, res, false,
                              __ATOMIC_RELEASE, __ATOMIC_RELAXED);
  if (proxyState->abortFlag != NULL)
    __atomic_store_n(proxyState->abortFlag, 1, __ATOMIC_RELEASE);
  return res;
}

static void proxyRecordRetirementError(struct flagcxProxyState *state,
                                       flagcxResult_t result) {
  if (result == flagcxSuccess || result == flagcxInProgress)
    return;
  flagcxProxyRecordAsyncError(state, result);
  flagcxResult_t expected = flagcxSuccess;
  __atomic_compare_exchange_n(&state->workerCleanupResult, &expected, result,
                              false, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
}

static void proxyCheckNotificationError(struct flagcxProxyState *state,
                                        flagcxProxyOp *op) {
  auto &semaphore = op->args.semaphore;
  if (semaphore == nullptr)
    return;
  // Another communicator may have cancelled this shared semaphore. Its error
  // must still reach this proxy before the deferred notification is released.
  const flagcxResult_t result = semaphore->getNotificationError();
  if (result != flagcxSuccess && result != flagcxInProgress) {
    proxyRecordRetirementError(state, result);
    if (!semaphore->isCancelled())
      semaphore->cancelNotifications(result);
  }
}

static void flagcxProxyRetireOp(
    struct flagcxProxyState *proxyState,
    struct flagcxIntruQueue<struct flagcxProxyOp, &flagcxProxyOp::next> *queue,
    struct flagcxProxyOp *op) {
  if (op->args.done == 0) {
    if (op->args.semaphore != nullptr)
      op->args.semaphore->subCounter(op->args.opId);
    op->args.done = 1;
  }
  flagcxResult_t notification = op->args.semaphore == nullptr
                                    ? flagcxSuccess
                                    : op->args.semaphore->drainNotifications();
  const bool gpuDone =
      notification == flagcxSuccess &&
      (op->args.semaphore == nullptr || op->args.semaphore->pollEnd());
  proxyCheckNotificationError(proxyState, op);
  int retired = 0;
  flagcxResult_t cleanup =
      proxyRetireAccepted(op->connection, &op->args, &retired);
  flagcxIntruQueueDelete(queue, op);

  if (gpuDone && retired)
    cleanup = flagcxNetCancelRelaySendOp(op);
  if (gpuDone && retired && cleanup == flagcxSuccess)
    cleanup = flagcxReleaseSemaphore(&op->args.semaphore);
  if (notification != flagcxSuccess && notification != flagcxInProgress)
    cleanup = notification;
  if (!gpuDone || !retired || cleanup != flagcxSuccess) {
    proxyRecordRetirementError(proxyState, cleanup);

    op->next = proxyState->deferredRelayOps;
    proxyState->deferredRelayOps = op;
    return;
  }

  proxyTransportRetired(proxyState, op);
  flagcxProxyReleaseOp(op);
}

static void flagcxProxyRetireFailedQueue(
    struct flagcxProxyState *proxyState,
    struct flagcxIntruQueue<struct flagcxProxyOp, &flagcxProxyOp::next>
        *queue) {
  while (!flagcxIntruQueueEmpty(queue)) {
    struct flagcxProxyOp *op = flagcxIntruQueueHead(queue);
    if (op->args.semaphore != NULL)
      op->args.semaphore->cancelNotifications(
          __atomic_load_n(&proxyState->asyncResult, __ATOMIC_ACQUIRE));
    flagcxProxyRetireOp(proxyState, queue, op);
  }
}

static void flagcxProxyDrainDeferredRelayOps(struct flagcxProxyState *state,
                                             int *idle) {
  flagcxProxyOp **link = &state->deferredRelayOps;
  while (*link != NULL) {
    flagcxProxyOp *op = *link;
    const flagcxResult_t asyncResult =
        __atomic_load_n(&state->asyncResult, __ATOMIC_ACQUIRE);
    if (asyncResult != flagcxSuccess && asyncResult != flagcxInProgress &&
        op->args.semaphore != nullptr)
      op->args.semaphore->cancelNotifications(asyncResult);
    flagcxResult_t notification =
        op->args.semaphore == nullptr
            ? flagcxSuccess
            : op->args.semaphore->drainNotifications();
    const bool gpuDone =
        notification == flagcxSuccess &&
        (op->args.semaphore == nullptr || op->args.semaphore->pollEnd());
    proxyCheckNotificationError(state, op);
    int retired = 0;
    flagcxResult_t cleanup =
        proxyRetireAccepted(op->connection, &op->args, &retired);
    if (gpuDone && retired)
      cleanup = flagcxNetCancelRelaySendOp(op);
    if (gpuDone && retired && cleanup == flagcxSuccess)
      cleanup = flagcxReleaseSemaphore(&op->args.semaphore);
    if (notification != flagcxSuccess && notification != flagcxInProgress)
      cleanup = notification;
    if (!gpuDone || !retired || cleanup != flagcxSuccess) {
      proxyRecordRetirementError(state, cleanup);
      *idle = 0;
      link = &op->next;
      continue;
    }
    *link = op->next;

    proxyTransportRetired(state, op);
    flagcxProxyReleaseOp(op);
  }
}

flagcxResult_t flagcxProxyFailProgressQueue(
    struct flagcxProxyState *proxyState,
    struct flagcxIntruQueue<struct flagcxProxyOp, &flagcxProxyOp::next> *queue,
    flagcxResult_t result) {
  if (queue == NULL)
    return flagcxInvalidArgument;
  flagcxProxyRecordAsyncError(proxyState, result);
  for (struct flagcxProxyOp *op = flagcxIntruQueueHead(queue); op != NULL;
       op = op->next)
    if (op->args.semaphore != NULL)
      op->args.semaphore->cancelNotifications(result);
  flagcxProxyRetireFailedQueue(proxyState, queue);
  return result;
}

// Advancing a transport queue and reclaiming its notification resources have
// different completion proofs. Waiting for the whole group's event here can
// prevent later operations needed by that group from ever being progressed.
static flagcxResult_t proxyOpTransportReady(flagcxProxyOp *op, bool *ready) {
  *ready = false;
  if (op->args.done != 1)
    return flagcxSuccess;
  int retired = 0;
  const flagcxResult_t result =
      proxyRetireAccepted(op->connection, &op->args, &retired);
  if (result != flagcxSuccess && result != flagcxInProgress)
    return result;
  if (retired) {
    *ready = true;
    return flagcxSuccess;
  }
  return flagcxInProgress;
}

// process all the ProxyOps in the consumer queue
// idle is set to 1 if no operations are pending
// if idle is set to 0, it means there are pending operations
// For simplicity, if these are any pending operations in queue, we set idle to
// 0
flagcxResult_t flagcxProxyProgressOps(struct flagcxProxyState *proxyState,
                                      int *idle) {
  *idle = 1;
  flagcxProxyDrainDeferredRelayOps(proxyState, idle);
  if (!flagcxConsProgChannelListEmpty(proxyState->consProgChannelHead)) {
    struct flagcxProxyOps *proxyOps = proxyState->consProgChannelHead;
    do {
      struct flagcxProxyOps *next = proxyOps->consNextChannel;

      if (!flagcxProgPeerListEmpty(proxyOps->consProgPeerHead)) {
        struct flagcxProxyOps::consPeer *peer = proxyOps->consProgPeerHead;
        do {
          struct flagcxProxyOps::consPeer *next = peer->nextPeer;
          struct flagcxIntruQueue<struct flagcxProxyOp, &flagcxProxyOp::next>
              *queue;
          queue = &peer->sendQueue;
          if (!flagcxIntruQueueEmpty(queue)) {
            *idle &= 0;
            struct flagcxProxyOp *op = flagcxIntruQueueHead(queue);
            flagcxResult_t asyncResult =
                __atomic_load_n(&proxyState->asyncResult, __ATOMIC_ACQUIRE);
            if (op->args.semaphore != NULL &&
                op->args.semaphore->getNotificationError() != flagcxSuccess) {
              asyncResult = op->args.semaphore->getNotificationError();
              flagcxProxyRecordAsyncError(proxyState, asyncResult);
            }
            if (asyncResult != flagcxSuccess &&
                asyncResult != flagcxInProgress) {
              flagcxProxyRetireFailedQueue(proxyState, queue);
              op = NULL;
            }
            if (op != NULL) {
              flagcxResult_t res =
                  op->connection->tcomm == NULL ||
                          op->connection->tcomm->progressProxyOp == NULL
                      ? flagcxNotSupported
                      : op->connection->tcomm->progressProxyOp(op->connection,
                                                               op);
              if (res != flagcxSuccess && res != flagcxInProgress) {
                flagcxProxyFailProgressQueue(proxyState, queue, res);
                op = NULL;
              }
              if (op != NULL) {
                bool ready = false;
                res = proxyOpTransportReady(op, &ready);
                if (res != flagcxSuccess && res != flagcxInProgress)
                  flagcxProxyFailProgressQueue(proxyState, queue, res);
                else if (ready)
                  flagcxProxyRetireOp(proxyState, queue, op);
              }
            }
          }
          queue = &peer->recvQueue;
          if (!flagcxIntruQueueEmpty(queue)) {
            *idle &= 0;
            struct flagcxProxyOp *op = flagcxIntruQueueHead(queue);
            flagcxResult_t asyncResult =
                __atomic_load_n(&proxyState->asyncResult, __ATOMIC_ACQUIRE);
            if (op->args.semaphore != NULL &&
                op->args.semaphore->getNotificationError() != flagcxSuccess) {
              asyncResult = op->args.semaphore->getNotificationError();
              flagcxProxyRecordAsyncError(proxyState, asyncResult);
            }
            if (asyncResult != flagcxSuccess &&
                asyncResult != flagcxInProgress) {
              flagcxProxyRetireFailedQueue(proxyState, queue);
              op = NULL;
            }
            if (op != NULL) {
              flagcxResult_t res =
                  op->connection->tcomm == NULL ||
                          op->connection->tcomm->progressProxyOp == NULL
                      ? flagcxNotSupported
                      : op->connection->tcomm->progressProxyOp(op->connection,
                                                               op);
              if (res != flagcxSuccess && res != flagcxInProgress) {
                flagcxProxyFailProgressQueue(proxyState, queue, res);
                op = NULL;
              }
              if (op != NULL) {
                bool ready = false;
                res = proxyOpTransportReady(op, &ready);
                if (res != flagcxSuccess && res != flagcxInProgress)
                  flagcxProxyFailProgressQueue(proxyState, queue, res);
                else if (ready)
                  flagcxProxyRetireOp(proxyState, queue, op);
              }
            }
          }
          if (flagcxIntruQueueEmpty(&peer->sendQueue) &&
              flagcxIntruQueueEmpty(&peer->recvQueue)) {
            flagcxProgPeerListDelete(&proxyOps->consProgPeerHead, peer);
          }
          peer = next;
        } while (peer != NULL);
      }
      if (flagcxProgPeerListEmpty(proxyOps->consProgPeerHead)) {
        flagcxConsProgChannelListDelete(&proxyState->consProgChannelHead,
                                        proxyOps);
      }
      proxyOps = next;
    } while (proxyOps != NULL);
  }
  return flagcxSuccess;
}

// get proxy operations from the producer queue
// and move them to the consumer queue
// added means the number of operations fetched from producer queue and added to
// the consumer queue.
static flagcxResult_t
flagcxProxyGetPostedOps(struct flagcxProxyState *proxyState, int *added) {
  struct flagcxProxyProgressState *state = &proxyState->progressState;
  *added = 0;
  // No need to block waiting for the lock to be available. Exit, continue
  // progress, and come back later.
  if (pthread_mutex_trylock(&proxyState->mutex) != 0) {
    *added = 0;
    return flagcxSuccess;
  }

  // If we have ops to progress, no need to block waiting for something to
  // arrive
  if (flagcxConsProgChannelListEmpty(proxyState->consProgChannelHead) &&
      proxyState->deferredRelayOps == NULL) {
    while (flagcxProdProgChannelListEmpty(proxyState->prodProgChannelHead) &&
           state->stop == 0) {
      pthread_cond_wait(&proxyState->cond, &proxyState->mutex);
    }
    if (state->stop != 0) {
      pthread_mutex_unlock(&proxyState->mutex);
      *added = 0;
      return flagcxSuccess;
    }
  }

  // Put anything available right now in the producer queue into the consumer
  // queue.
  flagcxResult_t asyncResult =
      __atomic_load_n(&proxyState->asyncResult, __ATOMIC_ACQUIRE);
  const bool failed =
      asyncResult != flagcxSuccess && asyncResult != flagcxInProgress;
  while (!flagcxProdProgChannelListEmpty(proxyState->prodProgChannelHead)) {
    struct flagcxProxyOps *proxyOps =
        flagcxProdProgChannelListDeList(&proxyState->prodProgChannelHead);

    struct flagcxIntruQueue<struct flagcxProxyOp, &flagcxProxyOp::next> *queue;
    queue = &proxyOps->prodPeers.sendQueue;
    if (failed) {
      flagcxProxyRetireFailedQueue(proxyState, queue);
      flagcxProxyRetireFailedQueue(proxyState, &proxyOps->prodPeers.recvQueue);
      continue;
    }

    flagcxConsProgChannelListEnList(&proxyState->consProgChannelHead, proxyOps);
    while (!flagcxIntruQueueEmpty(queue)) {
      struct flagcxProxyOp *op = flagcxIntruQueueDequeue(queue);
      flagcxProgPeerListEnList(&proxyOps->consProgPeerHead,
                               &proxyOps->consPeers[op->root]);
      flagcxIntruQueueEnqueue(&proxyOps->consPeers[op->root].sendQueue, op);
      (*added)++;
    }
    queue = &proxyOps->prodPeers.recvQueue;
    while (!flagcxIntruQueueEmpty(queue)) {
      struct flagcxProxyOp *op = flagcxIntruQueueDequeue(queue);
      flagcxProgPeerListEnList(&proxyOps->consProgPeerHead,
                               &proxyOps->consPeers[op->root]);
      flagcxIntruQueueEnqueue(&proxyOps->consPeers[op->root].recvQueue, op);
      (*added)++;
    }
  }
  pthread_mutex_unlock(&proxyState->mutex);
  return flagcxSuccess;
}

FLAGCX_PARAM(ProgressAppendOpFreq, "PROGRESS_APPENDOP_FREQ", 8);
FLAGCX_PARAM(KernelProxyParallelism, "KERNEL_PROXY_PARALLELISM", 4);

static flagcxResult_t flagcxCollWorkerInit(void *state) {
  struct flagcxProxyState *proxyState = (flagcxProxyState *)state;
  return deviceAdaptor->setDevice(proxyState->cudaDev);
}

static flagcxResult_t flagcxCollWorkerProgressOnce(void *state, bool stopping,
                                                   bool *madeProgress,
                                                   bool *outstanding) {
  struct flagcxProxyState *proxyState = (flagcxProxyState *)state;
  struct flagcxProxyProgressState *progress = &proxyState->progressState;
  int idle = 1;
  /* Too frequent call of flagcxProxyGetPostedOps() will result in perf
   * regression for small message communication. proxyOpAppendCounter is a
   * counter that helps us decide if we need to append proxy ops. After each
   * progress, proxyOpAppendCounter will increase by 1 and compare with
   * environment variable flagcxParamProgressAppendOpFreq(). If they are equal,
   * we will append proxy ops. This will decrease the frequency of calling
   * flagcxProxyGetPostedOps() and reduce the perf impact. */
  flagcxProxyProgressOps(proxyState, &idle);
  bool append =
      idle || (++progress->appendCounter == flagcxParamProgressAppendOpFreq());
  int added = 0;
  if (append) {
    progress->appendCounter = 0;
    if (!stopping && __atomic_load_n(&progress->stop, __ATOMIC_ACQUIRE) == 0)
      flagcxProxyGetPostedOps(proxyState, &added);
  }
  // Preserve the old loop's cadence: an active consumer queue only yields
  // when it was time to check the producer queue and no work was appended.
  *madeProgress = !append || added != 0;
  *outstanding = idle == 0;
  return flagcxSuccess;
}

static void flagcxCollWorkerFinish(void *state) {
  struct flagcxProxyState *proxyState = (flagcxProxyState *)state;
  flagcxProgressQueEmptyCheck(proxyState);
}

static const flagcxWorkerOps flagcxCollWorkerOps = {
    flagcxCollWorkerInit, flagcxCollWorkerProgressOnce, flagcxCollWorkerFinish};

static flagcxResult_t expectedProxyResponseStore(struct flagcxProxyState *state,
                                                 void *opId, void *respBuff,
                                                 int respSize,
                                                 flagcxResult_t res) {
  struct flagcxExpectedProxyResponse *elem = state->expectedResponses;
  while (elem) {
    if (elem->opId == opId) {
      if (respSize != elem->respSize) {
        WARN("Mismatched response size for opId=%p", opId);
        return flagcxInternalError;
      }

      if (elem->done) {
        WARN("Storing response for already completed opId=%p", opId);
        return flagcxInternalError;
      }

      if (respSize > 0 && respBuff != NULL) {
        memcpy(elem->respBuff, respBuff, respSize);
        free(respBuff);
      }
      elem->done = true;
      elem->res = res;
      return flagcxSuccess;
    }
    elem = elem->next;
  }

  WARN("Proxy response for opId=%p doesn't match any expected response", opId);
  return flagcxInternalError;
}

static flagcxResult_t
expectedProxyResponseEnqueue(struct flagcxProxyState *state, void *opId,
                             int respSize) {
  if (respSize < 0)
    return flagcxInvalidArgument;
  struct flagcxExpectedProxyResponse *ex;
  FLAGCXCHECK(flagcxCalloc(&ex, 1));
  ex->opId = opId;

  // Pre-alloc response buffer
  if (respSize > 0) {
    ex->respBuff = malloc(respSize);
    if (ex->respBuff == NULL) {
      free(ex);
      return flagcxSystemError;
    }
  }
  ex->respSize = respSize;
  ex->res = flagcxInternalError;
  ex->done = false;

  // Enqueue
  struct flagcxExpectedProxyResponse *list = state->expectedResponses;
  if (list == NULL) {
    state->expectedResponses = ex;
    return flagcxSuccess;
  }
  while (list->next)
    list = list->next;
  list->next = ex;
  return flagcxSuccess;
}

static flagcxResult_t
expectedProxyResponseDequeue(struct flagcxProxyState *state, void *opId,
                             void *respBuff, int *found) {
  struct flagcxExpectedProxyResponse *elem = state->expectedResponses;
  struct flagcxExpectedProxyResponse *prev = NULL;
  *found = 0;
  while (elem) {
    if ((elem->opId == opId) && elem->done) {
      if (prev == NULL) {
        state->expectedResponses = elem->next;
      } else {
        prev->next = elem->next;
      }
      if (elem->respSize > 0)
        memcpy(respBuff, elem->respBuff, elem->respSize);
      flagcxResult_t res = elem->res;
      free(elem->respBuff);
      free(elem);
      *found = 1;
      return res;
    }
    prev = elem;
    elem = elem->next;
  }
  return flagcxSuccess;
}

static flagcxResult_t
expectedProxyResponseRemove(struct flagcxProxyState *state, void *opId) {
  struct flagcxExpectedProxyResponse *elem = state->expectedResponses;
  struct flagcxExpectedProxyResponse *prev = NULL;
  while (elem) {
    if (elem->opId == opId) {
      if (prev == NULL) {
        state->expectedResponses = elem->next;
      } else {
        prev->next = elem->next;
      }
      free(elem->respBuff);
      free(elem);
      return flagcxSuccess;
    }
    prev = elem;
    elem = elem->next;
  }
  WARN("Couldn't find opId=%p", opId);
  return flagcxInternalError;
}

static flagcxResult_t
flagcxProxyFailResponseRead(struct flagcxSocket *sock,
                            struct flagcxProxyRpcReadState *read,
                            flagcxResult_t result) {
  free(read->body);
  *read = {};
  (void)flagcxSocketClose(sock);
  return result;
}

static flagcxResult_t flagcxPollProxyResponseUnlocked(
    struct flagcxHeteroComm *comm, struct flagcxProxyConnector *proxyConn,
    void *respBuff, void *opId, bool *responseReceived) {
  if (responseReceived != NULL)
    *responseReceived = false;
  struct flagcxProxyState *sharedProxyState = comm->proxyState;
  // Check response queue
  int found = 0;
  flagcxResult_t res =
      expectedProxyResponseDequeue(sharedProxyState, opId, respBuff, &found);

  if (found != 0) {
    INFO(FLAGCX_PROXY, "flagcxPollProxyResponse Dequeued cached opId=%p", opId);
    if (responseReceived != NULL)
      *responseReceived = true;
    return res;
  }

  if (sharedProxyState->peerSocks == NULL || proxyConn->tpRank < 0 ||
      proxyConn->tpRank >= sharedProxyState->nPeerSocks)
    return flagcxInternalError;
  if (sharedProxyState->rpcReadStates == NULL)
    FLAGCXCHECK(flagcxCalloc(&sharedProxyState->rpcReadStates,
                             sharedProxyState->nPeerSocks));

  struct flagcxSocket *sock = &sharedProxyState->peerSocks[proxyConn->tpRank];
  auto *read = &sharedProxyState->rpcReadStates[proxyConn->tpRank];
  if (read->headerBytes < sizeof(read->header)) {
    int offset = static_cast<int>(read->headerBytes);
    res = flagcxSocketProgress(FLAGCX_SOCKET_RECV, sock, &read->header,
                               sizeof(read->header), &offset);
    if (res != flagcxSuccess)
      return flagcxProxyFailResponseRead(sock, read, res);
    read->headerBytes = offset;
    if (read->headerBytes < sizeof(read->header))
      return flagcxInProgress;

    // Validate the announced size before allocating or reading a body. Every
    // reply must correspond to an outstanding RPC on this communicator.
    struct flagcxExpectedProxyResponse *expected =
        sharedProxyState->expectedResponses;
    while (expected != NULL && expected->opId != read->header.opId)
      expected = expected->next;
    if (expected == NULL || expected->done || read->header.respSize < 0 ||
        expected->respSize != read->header.respSize)
      return flagcxProxyFailResponseRead(sock, read, flagcxInternalError);
    if (read->header.respSize > 0) {
      read->body = malloc(read->header.respSize);
      if (read->body == NULL)
        return flagcxProxyFailResponseRead(sock, read, flagcxSystemError);
    }
  }

  if (read->header.respSize > 0) {
    int offset = static_cast<int>(read->bodyBytes);
    res = flagcxSocketProgress(FLAGCX_SOCKET_RECV, sock, read->body,
                               read->header.respSize, &offset);
    if (res != flagcxSuccess)
      return flagcxProxyFailResponseRead(sock, read, res);
    read->bodyBytes = offset;
    if (read->bodyBytes < static_cast<size_t>(read->header.respSize))
      return flagcxInProgress;
  }

  const flagcxProxyRpcResponseHeader header = read->header;
  void *body = read->body;
  read->header = {};
  read->headerBytes = 0;
  read->body = NULL;
  read->bodyBytes = 0;
  res = expectedProxyResponseStore(sharedProxyState, header.opId, body,
                                   header.respSize, header.res);
  if (res != flagcxSuccess) {
    free(body);
    (void)flagcxSocketClose(sock);
    return res;
  }
  if (header.opId != opId)
    return flagcxInProgress;
  res = expectedProxyResponseDequeue(sharedProxyState, opId, respBuff, &found);
  if (responseReceived != NULL)
    *responseReceived = found != 0;
  return res;
}

flagcxResult_t flagcxPollProxyResponse(struct flagcxHeteroComm *comm,
                                       struct flagcxProxyConnector *proxyConn,
                                       void *respBuff, void *opId) {
  return flagcxPollProxyResponseWithStatus(comm, proxyConn, respBuff, opId,
                                           NULL);
}

flagcxResult_t flagcxPollProxyResponseWithStatus(
    struct flagcxHeteroComm *comm, struct flagcxProxyConnector *proxyConn,
    void *respBuff, void *opId, bool *responseReceived) {
  if (responseReceived != NULL)
    *responseReceived = false;
  if (__atomic_load_n(&comm->proxyState->rpcStopping, __ATOMIC_ACQUIRE))
    return flagcxInternalError;
  pthread_mutex_lock(&comm->proxyState->rpcMutex);
  flagcxResult_t res =
      __atomic_load_n(&comm->proxyState->rpcStopping, __ATOMIC_ACQUIRE)
          ? flagcxInternalError
          : flagcxPollProxyResponseUnlocked(comm, proxyConn, respBuff, opId,
                                            responseReceived);
  pthread_mutex_unlock(&comm->proxyState->rpcMutex);
  return res;
}

void flagcxProxyForgetResponse(struct flagcxHeteroComm *comm, void *opId) {
  if (comm == NULL || comm->proxyState == NULL)
    return;
  if (__atomic_load_n(&comm->proxyState->rpcStopping, __ATOMIC_ACQUIRE))
    return; // Stop owns the remaining expected-response list.
  pthread_mutex_lock(&comm->proxyState->rpcMutex);
  if (!__atomic_load_n(&comm->proxyState->rpcStopping, __ATOMIC_ACQUIRE))
    (void)expectedProxyResponseRemove(comm->proxyState, opId);
  pthread_mutex_unlock(&comm->proxyState->rpcMutex);
}

static bool flagcxProxyDmaBufferSupport() {
  const char *dmaBufEnable = flagcxGetEnv("FLAGCX_DMABUF_ENABLE");
  bool enabled = dmaBufEnable != NULL && strcmp(dmaBufEnable, "1") == 0;
  bool supported = false;
  if (deviceAdaptor->dmaSupport != NULL)
    deviceAdaptor->dmaSupport(&supported);
  return enabled && supported;
}

static flagcxResult_t
flagcxNetSendProxySetup(struct flagcxProxyConnection *connection,
                        struct flagcxProxyState *proxyState, void *reqBuff,
                        int reqSize, void *respBuff, int respSize, int *done) {
  (void)respBuff;
  if (connection == NULL || !connection->send || proxyState == NULL ||
      reqBuff == NULL || reqSize != sizeof(struct flagcxNetSendSetupRequest) ||
      respSize != 0 || done == NULL || connection->transportResources != NULL)
    return flagcxInvalidArgument;

  struct flagcxNetAdaptor *netAdaptor =
      __atomic_load_n(&proxyState->netAdaptor, __ATOMIC_ACQUIRE);
  if (netAdaptor == NULL)
    return flagcxInvalidArgument;

  const auto *request =
      static_cast<const struct flagcxNetSendSetupRequest *>(reqBuff);
  int relayNetDev = -1;
  FLAGCXCHECK(flagcxNetDevFromGuid(netAdaptor, request->netGuid, &relayNetDev));
  struct sendNetResources *resources = NULL;
  FLAGCXCHECK(flagcxCalloc(&resources, 1));
  // The service thread runs on the relay rank's device. Connection cleanup
  // releases the allocated stream, events, and NET buffer at proxy teardown.
  connection->transportResources = resources;
  INFO(FLAGCX_NET, "PXN relay setup received: source local rank %d NET/%d",
       connection->tpLocalRank, relayNetDev);
  FLAGCXCHECK(
      flagcxNetInitSendResources(netAdaptor, relayNetDev, resources, true));
  FLAGCXCHECK(flagcxNetAttachRelayPool(proxyState, connection->tpRank,
                                       connection, resources));
  *done = 1;
  return flagcxSuccess;
}

static flagcxResult_t
flagcxNetProxyConnect(struct flagcxProxyConnection *connection,
                      struct flagcxProxyState *proxyState, void *reqBuff,
                      int reqSize, void *respBuff, int respSize, int *done) {
  (void)reqSize;
  if (connection == NULL || connection->transportResources == NULL ||
      done == NULL)
    return flagcxInvalidArgument;

  const flagcxHeteroComm *setupComm =
      connection->send
          ? static_cast<sendNetResources *>(connection->transportResources)
                ->commPtr
          : static_cast<recvNetResources *>(connection->transportResources)
                ->commPtr;
  const int setupRank = setupComm ? setupComm->rank : -1;
  const int setupPeer =
      !setupComm ? -1
      : connection->send
          ? static_cast<sendNetResources *>(connection->transportResources)
                ->tpRemoteRank
          : static_cast<recvNetResources *>(connection->transportResources)
                ->tpRemoteRank;
  const int setupChannel =
      !setupComm ? -1
      : connection->send
          ? static_cast<sendNetResources *>(connection->transportResources)
                ->channelId
          : static_cast<recvNetResources *>(connection->transportResources)
                ->channelId;
  if (!(connection->send
            ? static_cast<sendNetResources *>(connection->transportResources)
                  ->setupConnectLogged
            : static_cast<recvNetResources *>(connection->transportResources)
                  ->setupConnectLogged))
    INFO(FLAGCX_NET,
         "NET proxy setup identity rank=%d request_rank=%d proxy_device=%d "
         "peer=%d channel=%d context=%s",
         setupRank, connection->tpRank, proxyState ? proxyState->cudaDev : -1,
         setupComm ? setupPeer : -1, setupComm ? setupChannel : -1,
         setupComm ? "local_comm" : "relay_or_unknown");
  bool dmaBufferSupport = flagcxProxyDmaBufferSupport();
  if (connection->send) {
    struct sendNetResources *resources =
        (struct sendNetResources *)connection->transportResources;
    if (resources->relayIpcBuffer) {
      if (proxyState == NULL || respBuff == NULL ||
          respSize != sizeof(flagcxNetRelayBufferInfo))
        return flagcxInvalidArgument;
    } else if (respSize != 0) {
      return flagcxInvalidArgument;
    }
    // PXN always exports the gdrMemAlloc buffer through device IPC and
    // registers that same allocation through regMr. CI runs with VMM off.
    if (resources->relayIpcBuffer)
      dmaBufferSupport = false;
    resources->useDmaBuf = dmaBufferSupport;
    if (resources->netSendComm == NULL) {
      FLAGCXCHECK(flagcxSetupPollCall(
          setupRank, setupPeer, setupChannel,
          connection->send ? "send" : "recv", "connect",
          &resources->setupConnectLogged, &resources->netSendComm, [&]() {
            return resources->netAdaptor->connect(resources->netDev, reqBuff,
                                                  &resources->netSendComm);
          }));
      return flagcxSuccess;
    }

    auto registerSendBuffer = [&]() -> flagcxResult_t {
      if (dmaBufferSupport && resources->netAdaptor == getNetAdaptor(RDMA)) {
        int dmabufFd;
        FLAGCXCHECK(deviceAdaptor->getHandleForAddressRange(
            &dmabufFd, resources->buffers[0], resources->buffSizes[0], 0));
        flagcxResult_t result = flagcxSetupCall(
            setupRank, setupPeer, setupChannel,
            connection->send ? "send" : "recv", "regMrDmaBuf", [&]() {
              return resources->netAdaptor->regMrDmaBuf(
                  resources->netSendComm, resources->buffers[0],
                  resources->buffSizes[0], FLAGCX_PTR_CUDA, 0ULL, dmabufFd, 0,
                  &resources->mhandles[0]);
            });
        (void)close(dmabufFd);
        return result;
      }
      int type = resources->netAdaptor == getNetAdaptor(SOCKET)
                     ? FLAGCX_PTR_HOST
                     : ((resources->netAdaptor == getNetAdaptor(RDMA) ||
                         (resources->ptrSupport & FLAGCX_PTR_CUDA))
                            ? FLAGCX_PTR_CUDA
                            : FLAGCX_PTR_HOST);
      return flagcxSetupCall(
          setupRank, setupPeer, setupChannel,
          connection->send ? "send" : "recv", "regMr", [&]() {
            return resources->netAdaptor->regMr(
                resources->netSendComm, resources->buffers[0],
                resources->buffSizes[0], type, 0, &resources->mhandles[0]);
          });
    };
    if (resources->relayIpcBuffer)
      INFO(FLAGCX_NET, "PXN relay registering %d-byte buffer %p on NET/%d",
           resources->buffSizes[0], resources->relayExportBuffer,
           resources->netDev);
    FLAGCXCHECK(registerSendBuffer());
    if (resources->relayIpcBuffer) {
      if (resources->mhandles[0] == NULL)
        return flagcxInternalError;
      auto *info = static_cast<flagcxNetRelayBufferInfo *>(respBuff);
      info->handleData = resources->relayHandleData;
      info->handleSize = resources->relayHandleSize;
      info->capacity = resources->buffSizes[0];
      info->chunkSize = static_cast<size_t>(flagcxNetChunkSize);
      info->poolId = flagcxNetRelayPoolId(resources);
      // A reply may be lost after publication; require an explicit source
      // release acknowledgement before freeing the exported allocation.
      if (__atomic_exchange_n(&resources->relaySourceReleased, false,
                              __ATOMIC_ACQ_REL))
        __atomic_add_fetch(&proxyState->relayExportsPending, 1,
                           __ATOMIC_RELEASE);
      INFO(FLAGCX_NET, "PXN relay registered exported buffer %p with NET/%d",
           resources->relayExportBuffer, resources->netDev);
    }
  } else {
    struct recvNetResources *resources =
        (struct recvNetResources *)connection->transportResources;
    resources->useDmaBuf = dmaBufferSupport;
    if (resources->netRecvComm == NULL) {
      FLAGCXCHECK(flagcxSetupPollCall(
          setupRank, setupPeer, setupChannel,
          connection->send ? "send" : "recv", "accept",
          &resources->setupConnectLogged, &resources->netRecvComm, [&]() {
            return resources->netAdaptor->accept(resources->netListenComm,
                                                 &resources->netRecvComm);
          }));
      return flagcxSuccess;
    }

    if (dmaBufferSupport) {
      int dmabufFd;
      FLAGCXCHECK(deviceAdaptor->getHandleForAddressRange(
          &dmabufFd, resources->buffers[0], resources->buffSizes[0], 0));
      flagcxResult_t result = flagcxSetupCall(
          setupRank, setupPeer, setupChannel,
          connection->send ? "send" : "recv", "regMrDmaBuf", [&]() {
            return resources->netAdaptor->regMrDmaBuf(
                resources->netRecvComm, resources->buffers[0],
                resources->buffSizes[0], FLAGCX_PTR_CUDA, 0ULL, dmabufFd, 0,
                &resources->mhandles[0]);
          });
      (void)close(dmabufFd);
      FLAGCXCHECK(result);
    } else {
      int type = resources->netAdaptor == getNetAdaptor(SOCKET)
                     ? FLAGCX_PTR_HOST
                     : ((resources->netAdaptor == getNetAdaptor(RDMA) ||
                         (resources->ptrSupport & FLAGCX_PTR_CUDA))
                            ? FLAGCX_PTR_CUDA
                            : FLAGCX_PTR_HOST);
      FLAGCXCHECK(flagcxSetupCall(
          setupRank, setupPeer, setupChannel,
          connection->send ? "send" : "recv", "regMr", [&]() {
            return resources->netAdaptor->regMr(
                resources->netRecvComm, resources->buffers[0],
                resources->buffSizes[0], type, 0, &resources->mhandles[0]);
          }));
    }
  }
  const auto netComm =
      connection->send
          ? static_cast<sendNetResources *>(connection->transportResources)
                ->netSendComm
          : static_cast<recvNetResources *>(connection->transportResources)
                ->netRecvComm;
  const int netDev =
      connection->send
          ? static_cast<sendNetResources *>(connection->transportResources)
                ->netDev
          : static_cast<recvNetResources *>(connection->transportResources)
                ->netDev;
  INFO(FLAGCX_NET,
       "NET_ENDPOINT rank=%d peer=%d channel=%d direction=%s connector=%p "
       "netComm=%p netDev=%d",
       setupRank, setupPeer, setupChannel, connection->send ? "send" : "recv",
       static_cast<void *>(connection), netComm, netDev);
  *done = 1;
  return flagcxSuccess;
}

static flagcxResult_t
flagcxNetProxyRegister(struct flagcxProxyConnection *connection,
                       struct flagcxProxyState *proxyState, void *reqBuff,
                       int reqSize, void *respBuff, int respSize, int *done) {
  (void)proxyState;
  if (connection == NULL || connection->transportResources == NULL ||
      reqBuff == NULL || respBuff == NULL || done == NULL ||
      reqSize != (int)sizeof(struct netRegInfo) ||
      respSize != (int)sizeof(void *))
    return flagcxInvalidArgument;

  struct netRegInfo *info = (struct netRegInfo *)reqBuff;
  void *handle = NULL;
  bool dmaBufferSupport = flagcxProxyDmaBufferSupport();
  void *netComm =
      connection->send
          ? ((struct sendNetResources *)connection->transportResources)
                ->netSendComm
          : ((struct recvNetResources *)connection->transportResources)
                ->netRecvComm;
  struct flagcxNetAdaptor *netAdaptor =
      connection->send
          ? ((struct sendNetResources *)connection->transportResources)
                ->netAdaptor
          : ((struct recvNetResources *)connection->transportResources)
                ->netAdaptor;

  flagcxResult_t result;
  if (dmaBufferSupport) {
    int dmabufFd;
    FLAGCXCHECK(deviceAdaptor->getHandleForAddressRange(
        &dmabufFd, (void *)info->buffer, info->size, 0));
    result =
        netAdaptor->regMrDmaBuf(netComm, (void *)info->buffer, info->size,
                                FLAGCX_PTR_CUDA, 0ULL, dmabufFd, 0, &handle);
    (void)close(dmabufFd);
  } else {
    result = netAdaptor->regMr(netComm, (void *)info->buffer, info->size,
                               FLAGCX_PTR_CUDA, 0, &handle);
  }
  // A provider may retain an allocation on failure. Return its handle so the
  // registration owner can retry deregistration instead of losing it.
  memcpy(respBuff, &handle, sizeof(handle));
  if (result != flagcxSuccess)
    return result;
  *done = 1;
  return flagcxSuccess;
}

static flagcxResult_t
flagcxNetProxyDeregister(struct flagcxProxyConnection *connection,
                         struct flagcxProxyState *proxyState, void *reqBuff,
                         int reqSize, int *done) {
  (void)proxyState;
  if (connection == NULL || connection->transportResources == NULL ||
      reqBuff == NULL || done == NULL || reqSize != (int)sizeof(void *))
    return flagcxInvalidArgument;
  void *handle = NULL;
  memcpy(&handle, reqBuff, sizeof(handle));
  if (connection->send) {
    struct sendNetResources *resources =
        (struct sendNetResources *)connection->transportResources;
    do {
      flagcxResult_t cleanupResult =
          resources->netAdaptor->deregMr(resources->netSendComm, handle);
      if (cleanupResult != flagcxSuccess)
        return cleanupResult;
    } while (0);
  } else {
    struct recvNetResources *resources =
        (struct recvNetResources *)connection->transportResources;
    do {
      flagcxResult_t cleanupResult =
          resources->netAdaptor->deregMr(resources->netRecvComm, handle);
      if (cleanupResult != flagcxSuccess)
        return cleanupResult;
    } while (0);
  }
  *done = 1;
  return flagcxSuccess;
}

static flagcxResult_t
proxyProgressAsync(struct flagcxProxyLocalPeer *peer,
                   flagcxProxyAsyncOp **owner, int *asyncOpCount,
                   struct flagcxProxyConnectionPool *connectionPool,
                   struct flagcxHeteroComm *comm) {
  int done = 0;
  flagcxResult_t res = flagcxSuccess;
  flagcxProxyAsyncOp *op = *owner;
  if (op->cleanupOnly) {
    return proxyServiceCompleteOp(peer, owner, asyncOpCount, flagcxSuccess);
  }
  if (op->type != flagcxProxyMsgInit && op->connection != NULL &&
      !proxyCleanupOpType(op->type)) {
    flagcxResult_t connectionResult =
        flagcxProxyGetConnectionError(op->connection);
    if (connectionResult != flagcxSuccess)
      return connectionResult;
  }
  if (op->type == flagcxProxyMsgInit) {
    // Allocate connection from pool
    res = proxyConnInit(
        peer, connectionPool, comm, (struct flagcxProxyInitReq *)op->reqBuff,
        (struct flagcxProxyInitResp *)op->respBuff, &op->connection);
    if (res != flagcxSuccess)
      return res;
    done = 1;
  } else {
    TRACE(FLAGCX_PROXY,
          "proxyProgressAsync opId=%p type=%d reqBuff=%p reqSize=%d "
          "respSize=%d transport=%d",
          op->opId, op->type, op->reqBuff, op->reqSize, op->respSize,
          op->connection->transport);

    struct flagcxTransportComm *tcomm = op->connection->tcomm;
    if (tcomm == NULL)
      return flagcxNotSupported;

    if (op->type == flagcxProxyMsgSetup) {
      if (tcomm->proxySetup == NULL)
        return flagcxNotSupported;
      FLAGCXCHECK(tcomm->proxySetup(op->connection, comm->proxyState,
                                    op->reqBuff, op->reqSize, op->respBuff,
                                    op->respSize, &done));
    } else if (op->type == flagcxProxyMsgConnect) {
      if (tcomm->proxyConnect == NULL)
        return flagcxNotSupported;
      FLAGCXCHECK(tcomm->proxyConnect(op->connection, comm->proxyState,
                                      op->reqBuff, op->reqSize, op->respBuff,
                                      op->respSize, &done));
    } else if (op->type == flagcxProxyMsgRegister) {
      if (tcomm->proxyRegister == NULL)
        return flagcxNotSupported;
      FLAGCXCHECK(tcomm->proxyRegister(op->connection, NULL, op->reqBuff,
                                       op->reqSize, op->respBuff, op->respSize,
                                       &done));
    } else if (op->type == flagcxProxyMsgDeregister) {
      if (tcomm->proxyDeregister == NULL)
        return flagcxNotSupported;
      FLAGCXCHECK(tcomm->proxyDeregister(op->connection, NULL, op->reqBuff,
                                         op->reqSize, &done));
    } else if (op->type == flagcxProxyMsgLeaseRelay) {
      if (op->reqSize != sizeof(flagcxNetRelayLeaseRequest) ||
          op->respSize != sizeof(uint32_t) || op->reqBuff == NULL ||
          op->connection == NULL || !op->connection->send ||
          op->connection->transport != TRANSPORT_NET ||
          op->connection->state != connConnected ||
          op->connection->transportResources == NULL)
        return flagcxInvalidArgument;
      if (op->done) {
        *reinterpret_cast<uint32_t *>(op->respBuff) = UINT32_MAX;
        done = 1;
      } else {
        auto *request =
            reinterpret_cast<const flagcxNetRelayLeaseRequest *>(op->reqBuff);
        auto *resources =
            static_cast<sendNetResources *>(op->connection->transportResources);
        auto *slot = reinterpret_cast<uint32_t *>(op->respBuff);
        flagcxResult_t leaseResult = flagcxNetLeaseRelaySlot(
            resources, op->connection, request->requestId, slot);
        if (leaseResult != flagcxSuccess && leaseResult != flagcxInProgress)
          return leaseResult;
        done = leaseResult == flagcxSuccess;
      }
    } else if (op->type == flagcxProxyMsgSendRecv) {
      FLAGCXCHECK(flagcxNetRelaySendRpc(op, comm, peer->tpRank, &done));
    } else if (op->type == flagcxProxyMsgCancelRelay) {
      if (op->reqSize != sizeof(flagcxNetRelayCancelRequest) ||
          op->respSize != 1 || op->reqBuff == NULL)
        return flagcxInvalidArgument;
      const auto *cancel =
          reinterpret_cast<const flagcxNetRelayCancelRequest *>(op->reqBuff);
      if (cancel->requestId == 0)
        return flagcxInvalidArgument;
      done = 1;
      for (flagcxProxyAsyncOp *pending = peer->asyncOps; pending != NULL;
           pending = pending->next) {
        if (pending->connection != op->connection)
          continue;
        if (pending->type == flagcxProxyMsgLeaseRelay &&
            pending->reqSize == sizeof(flagcxNetRelayLeaseRequest) &&
            pending->reqBuff != NULL &&
            reinterpret_cast<const flagcxNetRelayLeaseRequest *>(
                pending->reqBuff)
                    ->requestId == cancel->requestId) {
          pending->done = true;
          done = 0;
          continue;
        }
        if (pending->type != flagcxProxyMsgSendRecv ||
            pending->reqSize != sizeof(flagcxNetRelaySendRequest) ||
            pending->reqBuff == NULL)
          continue;
        const auto *request =
            reinterpret_cast<const flagcxNetRelaySendRequest *>(
                pending->reqBuff);
        if (request->requestId == cancel->requestId) {
          // Let an already submitted NET send retire before reusing its slot.
          // The cancellation reply certifies that the slot is idle.
          done = 0;
          break;
        }
      }
      if (done) {
        auto *resources =
            static_cast<sendNetResources *>(op->connection->transportResources);
        if (flagcxNetRelayPoolUnsafe(resources))
          return flagcxInternalError;
        flagcxNetReleaseRelaySlot(resources, op->connection, cancel->requestId);
        op->respBuff[0] = 1;
      }
    } else if (op->type == flagcxProxyMsgReleaseRelay) {
      if (op->reqSize != 0 || op->respSize != 0 || op->connection == NULL ||
          !op->connection->send || op->connection->transport != TRANSPORT_NET ||
          op->connection->transportResources == NULL)
        return flagcxInvalidArgument;
      auto *resources =
          static_cast<sendNetResources *>(op->connection->transportResources);
      if (!resources->relayIpcBuffer || op->connection->activeRelayOp != NULL ||
          flagcxNetRelayConnectionHasSlot(resources, op->connection))
        return flagcxInvalidArgument;
      if (!__atomic_exchange_n(&resources->relaySourceReleased, true,
                               __ATOMIC_ACQ_REL))
        __atomic_sub_fetch(&comm->proxyState->relayExportsPending, 1,
                           __ATOMIC_RELEASE);
      done = 1;
    } else {
      return flagcxInternalError;
    }
  }
  if (done) {
    if (op->type == flagcxProxyMsgSendRecv && op->respSize == 1)
      op->respBuff[0] = 1;
    INFO(FLAGCX_PROXY,
         "proxyProgressAsync opId=%p op.type=%d op.reqBuff=%p op.respSize=%d "
         "done",
         op->opId, op->type, op->reqBuff, op->respSize);
    if (op->type == flagcxProxyMsgSetup)
      __atomic_store_n(&op->connection->state, connSetupDone, __ATOMIC_RELEASE);
    else if (op->type == flagcxProxyMsgConnect)
      __atomic_store_n(&op->connection->state, connConnected, __ATOMIC_RELEASE);

    /* if setup or connect is done, we should not return any error at this point
     * since flagcxSocketSend might already send the respBuff to the requester.
     * If we still choose to abort and close the connection, it can cause
     * segfault if the requester is using the respBuff. */

    return proxyServiceCompleteOp(peer, owner, asyncOpCount, res);
  } else if (!proxyCleanupOpType(op->type) && comm->abortFlag &&
             __atomic_load_n(comm->abortFlag, __ATOMIC_ACQUIRE) != 0) {
    return flagcxInternalError;
  }

  return flagcxInProgress;
}

// A proxy request is a sequence of small writes protected by rpcMutex. Use
// bounded, interruptible writes so Stop can break a peer that stopped reading
// without first acquiring that mutex.
static flagcxResult_t flagcxProxySendRpcBytes(struct flagcxProxyState *state,
                                              struct flagcxSocket *sock,
                                              const void *data, int size) {
  if (sock->fd < 0 || sock->state != flagcxSocketStateReady)
    return flagcxInternalError;
  const char *bytes = static_cast<const char *>(data);
  int offset = 0;
  struct timespec started = {};
  if (clock_gettime(CLOCK_MONOTONIC, &started) != 0)
    return flagcxSystemError;
  const uint64_t deadline = uint64_t(started.tv_sec) * 1000000000ULL +
                            started.tv_nsec + 30000000000ULL;
  while (offset < size) {
    if (__atomic_load_n(&state->rpcStopping, __ATOMIC_ACQUIRE))
      return flagcxInternalError;
    ssize_t sent = send(sock->fd, bytes + offset, size - offset,
                        MSG_DONTWAIT | MSG_NOSIGNAL);
    if (sent > 0) {
      offset += sent;
      continue;
    }
    if (sent < 0 && errno == EINTR)
      continue;
    if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      struct timespec now = {};
      if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
        return flagcxSystemError;
      if (uint64_t(now.tv_sec) * 1000000000ULL + now.tv_nsec >= deadline)
        return flagcxRemoteError;
      struct pollfd waitForWrite = {sock->fd, POLLOUT, 0};
      int ready = poll(&waitForWrite, 1, 10);
      if (ready < 0 && errno != EINTR)
        return flagcxRemoteError;
      if (ready > 0 && (waitForWrite.revents & (POLLERR | POLLHUP | POLLNVAL)))
        return flagcxRemoteError;
      continue;
    }
    return flagcxRemoteError;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxProxyCallAsync(struct flagcxHeteroComm *comm,
                                    struct flagcxProxyConnector *proxyConn,
                                    int type, void *reqBuff, int reqSize,
                                    int respSize, void *opId) {
  struct flagcxSocket *sock = NULL;
  flagcxResult_t ret = flagcxSuccess;
  struct flagcxProxyState *sharedProxyState = comm->proxyState;
  struct flagcxProxyConnection *rpcConnection =
      proxyConn->remoteConnection != NULL ? proxyConn->remoteConnection
                                          : proxyConn->connection;

  flagcxResult_t asyncResult =
      __atomic_load_n(&sharedProxyState->asyncResult, __ATOMIC_ACQUIRE);
  if (asyncResult != flagcxSuccess && asyncResult != flagcxInProgress &&
      !proxyCleanupOpType(type))
    return asyncResult;
  if (__atomic_load_n(&sharedProxyState->rpcStopping, __ATOMIC_ACQUIRE))
    return flagcxInternalError;

  pthread_mutex_lock(&sharedProxyState->rpcMutex);
  if (__atomic_load_n(&sharedProxyState->rpcStopping, __ATOMIC_ACQUIRE) ||
      sharedProxyState->peerSocks == NULL || proxyConn->tpRank < 0 ||
      proxyConn->tpRank >= sharedProxyState->nPeerSocks) {
    ret = flagcxInternalError;
    goto error;
  }
  sock = &sharedProxyState->peerSocks[proxyConn->tpRank];

  FLAGCXCHECKGOTO(
      flagcxProxySendRpcBytes(sharedProxyState, sock, &type, sizeof(type)), ret,
      error);
  FLAGCXCHECKGOTO(flagcxProxySendRpcBytes(sharedProxyState, sock,
                                          &rpcConnection, sizeof(void *)),
                  ret, error);
  FLAGCXCHECKGOTO(flagcxProxySendRpcBytes(sharedProxyState, sock, &reqSize,
                                          sizeof(reqSize)),
                  ret, error);
  FLAGCXCHECKGOTO(flagcxProxySendRpcBytes(sharedProxyState, sock, &respSize,
                                          sizeof(respSize)),
                  ret, error);
  if (reqSize)
    FLAGCXCHECKGOTO(
        flagcxProxySendRpcBytes(sharedProxyState, sock, reqBuff, reqSize), ret,
        error);

  // Send opId to proxy
  FLAGCXCHECKGOTO(
      flagcxProxySendRpcBytes(sharedProxyState, sock, &opId, sizeof(opId)), ret,
      error);

  FLAGCXCHECKGOTO(
      expectedProxyResponseEnqueue(sharedProxyState, opId, respSize), ret,
      error);
  pthread_mutex_unlock(&sharedProxyState->rpcMutex);
  return flagcxSuccess;
error:
  // A failed write can leave a partial request on the wire. It cannot be
  // reused for another RPC frame; EOF lets the service discard that peer.
  if (sock != NULL)
    (void)flagcxSocketClose(sock);
  pthread_mutex_unlock(&sharedProxyState->rpcMutex);
  return ret;
}

static flagcxResult_t
proxyServiceInitOp(int type, struct flagcxProxyLocalPeer *peer,
                   struct flagcxProxyConnectionPool *connectionPool,
                   flagcxHeteroComm_t comm, int *asyncOpCount) {
  flagcxResult_t ret = flagcxSuccess;
  struct flagcxSocket *sock = &peer->sock;
  struct flagcxProxyAsyncOp *asyncOp = new (std::nothrow) flagcxProxyAsyncOp{};
  if (asyncOp == NULL)
    return flagcxSystemError;

  asyncOp->type = type;
  FLAGCXCHECKGOTO(flagcxSocketRecv(sock, &asyncOp->connection, sizeof(void *)),
                  ret, fail);

  FLAGCXCHECKGOTO(flagcxSocketRecv(sock, &asyncOp->reqSize, sizeof(int)), ret,
                  fail);
  FLAGCXCHECKGOTO(flagcxSocketRecv(sock, &asyncOp->respSize, sizeof(int)), ret,
                  fail);

  // Validate buffer sizes for Init to prevent heap corruption from
  // malformed/version-mismatched peers
  if (type == flagcxProxyMsgInit) {
    if (asyncOp->reqSize != (int)sizeof(struct flagcxProxyInitReq) ||
        asyncOp->respSize != (int)sizeof(struct flagcxProxyInitResp)) {
      WARN("proxyServiceInitOp: Init message size mismatch "
           "(reqSize=%d expected=%zu, respSize=%d expected=%zu)",
           asyncOp->reqSize, sizeof(struct flagcxProxyInitReq),
           asyncOp->respSize, sizeof(struct flagcxProxyInitResp));
      ret = flagcxInternalError;
      goto fail;
    }
  }

  if (asyncOp->reqSize) {
    FLAGCXCHECKGOTO(flagcxCalloc(&asyncOp->reqBuff, asyncOp->reqSize), ret,
                    fail);
    FLAGCXCHECKGOTO(flagcxSocketRecv(sock, asyncOp->reqBuff, asyncOp->reqSize),
                    ret, fail);
  }

  // Store opId for completion response
  FLAGCXCHECKGOTO(flagcxSocketRecv(sock, &asyncOp->opId, sizeof(asyncOp->opId)),
                  ret, fail);

  if (asyncOp->respSize)
    FLAGCXCHECKGOTO(flagcxCalloc(&asyncOp->respBuff, asyncOp->respSize), ret,
                    fail);

  // For Init messages, connection is NULL (will be allocated from pool in
  // proxyProgressAsync). For other messages, set the socket on the connection.
  if (type != flagcxProxyMsgInit) {
    asyncOp->connection->sock = sock;
  }

  asyncProxyOpEnqueue(peer, asyncOp);
  (*asyncOpCount)++;
  ret = proxyProgressAsync(peer, &asyncOp, asyncOpCount, connectionPool, comm);
  if (ret != flagcxSuccess && ret != flagcxInProgress) {
    // Completion may already have consumed the operation before a response
    // send failed. Propagate the socket error without touching that owner.
    if (asyncOp == NULL || asyncOp->cleanupOnly)
      return ret;
    // A rejected registration does not invalidate the established connection.
    if (!proxyCleanupOpType(type) && type != flagcxProxyMsgRegister)
      flagcxProxyRecordConnectionError(asyncOp->connection, ret);
    flagcxResult_t responseResult =
        proxyServiceCompleteOp(peer, &asyncOp, asyncOpCount, ret);
    if (responseResult != flagcxSuccess)
      return responseResult;
  }
  return flagcxSuccess;
fail:
  if (asyncOp->reqBuff)
    free(asyncOp->reqBuff);
  if (asyncOp->respBuff)
    free(asyncOp->respBuff);
  delete asyncOp;
  return ret;
}

flagcxResult_t flagcxProxyCallBlocking(struct flagcxHeteroComm *comm,
                                       struct flagcxProxyConnector *proxyConn,
                                       int type, void *reqBuff, int reqSize,
                                       void *respBuff, int respSize,
                                       bool *responseReceived) {
  if (responseReceived != NULL)
    *responseReceived = false;
  // Alloc some memory to act as a handle
  flagcxResult_t res = flagcxSuccess;
  void *opId = malloc(1);
  if (opId == NULL)
    return flagcxSystemError;

  FLAGCXCHECKGOTO(flagcxProxyCallAsync(comm, proxyConn, type, reqBuff, reqSize,
                                       respSize, opId),
                  res, fail);

  do {
    res = flagcxPollProxyResponseWithStatus(comm, proxyConn, respBuff, opId,
                                            responseReceived);
  } while (res == flagcxInProgress);

  if (!proxyConn->sameProcess && proxyConn->remoteConnection != NULL &&
      proxyConn->connection != NULL &&
      (type == flagcxProxyMsgSetup || type == flagcxProxyMsgConnect)) {
    if (res == flagcxSuccess) {
      __atomic_store_n(&proxyConn->connection->state,
                       type == flagcxProxyMsgSetup ? connSetupDone
                                                   : connConnected,
                       __ATOMIC_RELEASE);
    } else {
      flagcxProxyRecordConnectionError(proxyConn->connection, res);
    }
  }

exit:
  free(opId);
  return res;
fail:
  goto exit;
}

struct flagcxKernelWorkerState {
  struct flagcxHeteroComm *comm;
  int contextId;
  flagcxDeviceTrigger_t ptr = NULL;
  flagcxFifo_t fifo = NULL;
  flagcxStream_t stream = NULL;
  struct flagcxKernelProxyState *kproxyState = NULL;
  int groupCount = 0;
  int termCount = 0;
  bool hasPending = false;
  bool pendingTracked = false;
  struct flagcxDeviceTrigger pending = {};
  struct flagcxNetSubmitContext submit = {};
  flagcxResult_t result = flagcxSuccess;
};

static flagcxResult_t flagcxKernelWorkerInit(void *state);
static flagcxResult_t flagcxKernelWorkerProgressOnce(void *state, bool stopping,
                                                     bool *madeProgress,
                                                     bool *outstanding);
static void flagcxKernelWorkerFinish(void *state);
static const flagcxWorkerOps flagcxKernelWorkerOps = {
    flagcxKernelWorkerInit, flagcxKernelWorkerProgressOnce,
    flagcxKernelWorkerFinish};

flagcxResult_t flagcxProxyConnect(struct flagcxHeteroComm *comm, int transport,
                                  int send, int proxyRank,
                                  struct flagcxProxyConnector *proxyConn) {
  // A NET relay on another rank must execute on that rank's device even when
  // both ranks share an address space. Give the source a local shadow and use
  // IPC staging for all cross-rank NET sends.
  const bool remoteNetDevice =
      transport == TRANSPORT_NET && send && proxyRank != comm->rank;
  proxyConn->sameProcess = !remoteNetDevice &&
                                   (comm->peerInfo[proxyRank].hostHash ==
                                    comm->peerInfo[comm->rank].hostHash) &&
                                   (comm->peerInfo[proxyRank].pidHash ==
                                    comm->peerInfo[comm->rank].pidHash)
                               ? 1
                               : 0;
  proxyConn->connection = NULL;
  proxyConn->remoteConnection = NULL;
  proxyConn->transport = -1;
  proxyConn->tpRank = proxyRank;
  proxyConn->tpLocalRank = 0;

  // Lazy peerSocks allocation
  struct flagcxProxyState *sharedProxyState = comm->proxyState;
  if (sharedProxyState->peerSocks == NULL) {
    FLAGCXCHECK(flagcxCalloc(&sharedProxyState->peerSocks, comm->nRanks));
    sharedProxyState->nPeerSocks = comm->nRanks;
    for (int i = 0; i < comm->nRanks; i++)
      FLAGCXCHECK(flagcxSocketSetFd(-1, &sharedProxyState->peerSocks[i]));
  }
  // Lazy connect to peer
  {
    struct flagcxSocket *sock = &sharedProxyState->peerSocks[proxyRank];
    int ready = 0;
    FLAGCXCHECK(flagcxSocketReady(sock, &ready));
    if (!ready) {
      FLAGCXCHECK(flagcxSocketInit(sock,
                                   sharedProxyState->peerAddresses + proxyRank,
                                   comm->magic, flagcxSocketTypeProxy));
      FLAGCXCHECK(flagcxSocketConnect(sock));
    }
  }

  struct flagcxProxyInitReq req = {};
  req.transport = transport;
  req.send = send;
  req.tpLocalRank = comm->localRank;
  req.tpRank = comm->rank;
  req.sameProcess = proxyConn->sameProcess;

  // Mark initialized before the Init RPC so CallAsync uses peerSocks[tpRank]
  proxyConn->initialized = true;

  struct flagcxProxyInitResp resp = {};
  FLAGCXCHECK(flagcxProxyCallBlocking(comm, proxyConn, flagcxProxyMsgInit, &req,
                                      sizeof(req), &resp, sizeof(resp)));
  proxyConn->remoteConnection = resp.connection;
  if (proxyConn->remoteConnection == NULL) {
    WARN("flagcxProxyConnect: service thread returned NULL connection for rank "
         "%d -> peer %d",
         comm->rank, proxyRank);
    return flagcxInternalError;
  }
  if (proxyConn->sameProcess) {
    proxyConn->connection = proxyConn->remoteConnection;
  } else {
    struct flagcxProxyConnection *localConnection = NULL;
    FLAGCXCHECK(flagcxCalloc(&localConnection, 1));
    localConnection->transport = transport;
    localConnection->send = send;
    localConnection->tcomm = flagcxProxyTransportComm(transport, send);
    localConnection->result = flagcxSuccess;
    localConnection->state = connInitialized;
    proxyConn->connection = localConnection;
  }
  proxyConn->transport = transport;
  INFO(FLAGCX_PROXY,
       "flagcxProxyConnect rank %d -> peer %d local connection %p remote "
       "handle %p sameProcess %d",
       comm->rank, proxyRank, proxyConn->connection,
       proxyConn->remoteConnection, proxyConn->sameProcess);
  return flagcxSuccess;
}

flagcxResult_t flagcxProxyInit(struct flagcxHeteroComm *comm) {
  INFO(FLAGCX_INIT, "rank=%d flagcxProxyInit called.", comm->rank);
  FLAGCXCHECK(flagcxSocketInit(&comm->proxyState->listenSock,
                               &bootstrapNetIfAddr, comm->magic,
                               flagcxSocketTypeProxy, NULL, 0));
  FLAGCXCHECK(flagcxSocketListen(&comm->proxyState->listenSock));

  // Allgather proxy listen addresses
  FLAGCXCHECK(flagcxCalloc(&comm->proxyState->peerAddresses, comm->nRanks));
  comm->proxyState->peerAddresses[comm->rank] =
      comm->proxyState->listenSock.addr;
  FLAGCXCHECK(bootstrapCollAllGather(comm->bootstrap,
                                     comm->proxyState->peerAddresses,
                                     sizeof(union flagcxSocketAddress)));

  comm->proxyState->cudaDev = comm->cudaDev;
  __atomic_store_n(&comm->proxyState->netAdaptor, comm->netAdaptor,
                   __ATOMIC_RELEASE);
  comm->proxyState->nRanks = comm->nRanks;
  comm->proxyState->abortFlag = comm->abortFlag;
  comm->proxyState->asyncResult = flagcxSuccess;
  comm->proxyState->cleanupResult = flagcxSuccess;
  comm->proxyState->stop = 0;
  comm->proxyState->rpcStopping = 0;
  __atomic_store_n(&comm->proxyState->progressState.stop, 0, __ATOMIC_RELEASE);
  comm->proxyState->progressState.appendCounter = 0;
  __atomic_store_n(&comm->proxyState->kernelState.stop, 0, __ATOMIC_RELEASE);
  comm->proxyState->kernelState.contextCount = 0;
  const bool createdWorkerPool = comm->workerPool == NULL;
  if (createdWorkerPool)
    comm->workerPool = new (std::nothrow) flagcxWorkerPool;
  if (comm->workerPool == NULL) {
    flagcxSocketClose(&comm->proxyState->listenSock);
    return flagcxSystemError;
  }

  flagcxResult_t startResult =
      comm->workerPool->start(&flagcxCollWorkerOps, comm->proxyState,
                              &comm->proxyState->progressState.worker);
  if (startResult != flagcxSuccess)
    goto fail_workers;
#ifdef COMPILE_KERNEL_HOST
  {
    comm->proxyState->kernelState.terminalResult = flagcxSuccess;

    int nKernelProxies = flagcxParamKernelProxyParallelism();
    if (nKernelProxies < 1)
      nKernelProxies = 1;
    if (nKernelProxies > FLAGCX_DEVICE_CTA_COUNT)
      nKernelProxies = FLAGCX_DEVICE_CTA_COUNT;
    for (int i = 0; i < nKernelProxies; i++) {
      flagcxKernelWorkerState *arg =
          new (std::nothrow) flagcxKernelWorkerState{comm, i};
      if (arg == NULL) {
        startResult = flagcxSystemError;
        goto fail_workers;
      }
      comm->proxyState->kernelState.workerStates[i] = arg;
      startResult =
          comm->workerPool->start(&flagcxKernelWorkerOps, arg,
                                  &comm->proxyState->kernelState.workers[i]);
      if (startResult != flagcxSuccess) {
        WARN("flagcxProxyInit: failed to start kernel worker %d res=%d", i,
             (int)startResult);
        goto fail_workers;
      }
      comm->proxyState->kernelState.contextCount = i + 1;
    }
  }
#endif

  // All worker initialization is complete before the service can expose a
  // connection. This also makes a failed start safe to roll back locally.
  if (pthread_create(&comm->proxyState->thread, NULL, flagcxProxyService,
                     (void *)comm) != 0) {
    startResult = flagcxSystemError;
    goto fail_workers;
  }

  comm->proxyState->initialized = 1;
  return flagcxSuccess;

fail_workers:
  __atomic_store_n(&comm->proxyState->kernelState.stop, 1, __ATOMIC_RELEASE);
#ifdef COMPILE_KERNEL_HOST
  (void)deviceAdaptor->setDevice(comm->cudaDev);
  for (int i = 0; i < FLAGCX_DEVICE_CTA_COUNT; i++) {
    if (comm->proxyState->kernelState.workers[i] != NULL)
      (void)comm->workerPool->retire(&comm->proxyState->kernelState.workers[i]);
  }
  for (int i = 0; i < FLAGCX_DEVICE_CTA_COUNT; i++) {
    if (comm->proxyState->kernelState.workers[i] != NULL)
      continue;
    delete comm->proxyState->kernelState.workerStates[i];
    comm->proxyState->kernelState.workerStates[i] = NULL;
    flagcxFifo_t fifo = comm->proxyState->kernelState.fifos[i];
    if (fifo != NULL) {
      if (fifo->buffer != NULL) {
        flagcxResult_t cleanup = fifo->flagcxFifoDestroy();
        if (cleanup != flagcxSuccess)
          continue;
      }
      delete fifo;
      comm->proxyState->kernelState.fifos[i] = NULL;
    }
    comm->fifoBuffers[i] = NULL;
  }
  comm->proxyState->kernelState.contextCount = 0;
  for (int i = 0; i < FLAGCX_DEVICE_CTA_COUNT; ++i)
    if (comm->proxyState->kernelState.workers[i] != NULL ||
        comm->proxyState->kernelState.fifos[i] != NULL ||
        comm->proxyState->kernelState.workerStates[i] != NULL)
      comm->proxyState->kernelState.contextCount = i + 1;
#endif
  pthread_mutex_lock(&comm->proxyState->mutex);
  __atomic_store_n(&comm->proxyState->progressState.stop, 1, __ATOMIC_RELEASE);
  pthread_cond_signal(&comm->proxyState->cond);
  pthread_mutex_unlock(&comm->proxyState->mutex);
  if (comm->proxyState->progressState.worker != NULL)
    (void)comm->workerPool->retire(&comm->proxyState->progressState.worker);
  if (createdWorkerPool && comm->workerPool->workerCount() == 0) {
    delete comm->workerPool;
    comm->workerPool = NULL;
  }
  flagcxSocketClose(&comm->proxyState->listenSock);
  return startResult;
}

static flagcxResult_t
flagcxKernelWorkerReleaseLocal(struct flagcxKernelWorkerState *arg) {
  if (arg->stream != NULL) {
    flagcxResult_t result = deviceAdaptor->streamSynchronize(arg->stream);
    if (result != flagcxSuccess)
      return result;
    result = deviceAdaptor->streamDestroy(arg->stream);
    if (result != flagcxSuccess)
      return result;
    arg->stream = NULL;
  }
  free(arg->ptr);
  arg->ptr = NULL;
  return flagcxSuccess;
}

static flagcxResult_t flagcxProxyRetireWorkers(struct flagcxHeteroComm *comm,
                                               bool releaseResources) {
  if (comm->proxyState->connectionPool == NULL &&
      comm->proxyState->progressState.worker == NULL &&
      comm->proxyState->kernelState.contextCount == 0)
    return flagcxSuccess;
  flagcxResult_t deviceResult = deviceAdaptor->setDevice(comm->cudaDev);
  if (deviceResult != flagcxSuccess)
    return deviceResult;
  bool allWorkersRetired = true;
  // Stop progress thread before freeing any resource
  pthread_mutex_lock(&comm->proxyState->mutex);
  __atomic_store_n(&comm->proxyState->progressState.stop, 1, __ATOMIC_RELEASE);
  pthread_cond_signal(&comm->proxyState->cond);
  pthread_mutex_unlock(&comm->proxyState->mutex);
  if (comm->proxyState->progressState.worker != NULL) {
    flagcxResult_t workerResult =
        comm->workerPool->retire(&comm->proxyState->progressState.worker);
    if (workerResult != flagcxSuccess && workerResult != flagcxInProgress &&
        comm->proxyState->progressState.worker == NULL &&
        comm->proxyState->workerCleanupResult == flagcxSuccess)
      comm->proxyState->workerCleanupResult = workerResult;
    if (workerResult != flagcxSuccess)
      WARN("[Service thread] coll worker exited with result %d",
           (int)workerResult);
    if (comm->proxyState->progressState.worker != NULL)
      allWorkersRetired = false;
  }
#ifdef COMPILE_KERNEL_HOST
  // Retire all kernel workers before destroying any GPU-visible FIFO.
  for (int i = 0; i < comm->proxyState->kernelState.contextCount; i++) {
    if (comm->proxyState->kernelState.workers[i] == NULL)
      continue;
    flagcxResult_t workerResult =
        comm->workerPool->retire(&comm->proxyState->kernelState.workers[i]);
    if (workerResult != flagcxSuccess && workerResult != flagcxInProgress &&
        comm->proxyState->kernelState.workers[i] == NULL &&
        comm->proxyState->workerCleanupResult == flagcxSuccess)
      comm->proxyState->workerCleanupResult = workerResult;
    if (workerResult != flagcxSuccess)
      WARN("[Service thread] kernel worker %d exited with result %d", i,
           (int)workerResult);
    if (comm->proxyState->kernelState.workers[i] != NULL)
      allWorkersRetired = false;
  }
  // FIFO memory remains GPU-visible after a worker observes a terminal error.
  // Keep every FIFO alive until all workers have exited so terminal publication
  // cannot race another worker's teardown and GPU waiters have a stable word to
  // observe.
  if (allWorkersRetired && releaseResources) {
    for (int i = 0; i < comm->proxyState->kernelState.contextCount; i++) {
      if (comm->proxyState->kernelState.workerStates[i] != NULL) {
        flagcxResult_t result = flagcxKernelWorkerReleaseLocal(
            comm->proxyState->kernelState.workerStates[i]);
        if (result != flagcxSuccess)
          return result;
      }
      delete comm->proxyState->kernelState.workerStates[i];
      comm->proxyState->kernelState.workerStates[i] = NULL;
      flagcxFifo_t fifo = comm->proxyState->kernelState.fifos[i];
      if (fifo != nullptr) {
        flagcxResult_t fifoResult = fifo->flagcxFifoDestroy();
        if (fifoResult != flagcxSuccess)
          return fifoResult;
        delete fifo;
        comm->proxyState->kernelState.fifos[i] = nullptr;
      }
      comm->fifoBuffers[i] = nullptr;
    }
  }
#endif

  if (!allWorkersRetired)
    return flagcxInProgress;
  return flagcxSuccess;
}

static flagcxResult_t flagcxProxyCleanupLocal(struct flagcxHeteroComm *comm,
                                              bool releaseResources) {
  flagcxResult_t result = flagcxProxyRetireWorkers(comm, releaseResources);
  if (result != flagcxSuccess)
    return result;
  struct flagcxProxyState *state = comm->proxyState;
  // Async operations borrow worker storage. Retire workers before freeing
  // operations or sockets, and keep peer metadata until connections are gone.
  if (state->servicePeers != NULL) {
    for (int i = 0; i < state->nServicePeers; ++i) {
      auto *peer = state->servicePeers + i;
      while (peer->asyncOps != NULL) {
        auto *op = peer->asyncOps;
        op->cleanupOnly = true;
        int count = 1;
        flagcxResult_t retirement =
            proxyServiceCompleteOp(peer, &op, &count, flagcxSuccess);
        if (retirement != flagcxSuccess)
          return retirement;
      }
      FLAGCXCHECK(flagcxSocketClose(&peer->sock));
    }
  }
  result = flagcxProxyFreeConnections(
      state->connectionPool, comm,
      releaseResources ? flagcxTransportCleanupReleaseResources
                       : flagcxTransportCleanupCloseImports);
  if (result != flagcxSuccess)
    return result;
  if (!releaseResources)
    return flagcxSuccess;
  free(state->connectionPool);
  state->connectionPool = NULL;
  free(state->servicePeers);
  state->servicePeers = NULL;
  free(state->servicePollFds);
  state->servicePollFds = NULL;
  state->nServicePeers = 0;
  if (state->initialized == 1) {
    FLAGCXCHECK(flagcxSocketClose(&state->listenSock));
  }
  return flagcxSuccess;
}

void *flagcxProxyService(void *args) {
  int stop = 0;
  int asyncOpCount = 0;
  struct flagcxHeteroComm *comm = (struct flagcxHeteroComm *)args;
  flagcxResult_t res = flagcxSuccess;

  // Peer slots [0..maxConns-1], listen socket at [maxConns]
  int maxConns = comm->nRanks + 1;
  struct pollfd *pollfds =
      (struct pollfd *)calloc(maxConns + 1, sizeof(struct pollfd));
  struct flagcxProxyLocalPeer *peers = (struct flagcxProxyLocalPeer *)calloc(
      maxConns, sizeof(struct flagcxProxyLocalPeer));
  int npeers = 0;
  int maxnpeers = 0;
  comm->proxyState->servicePeers = peers;
  comm->proxyState->servicePollFds = pollfds;
  comm->proxyState->nServicePeers = maxConns;
  if (peers != NULL)
    for (int i = 0; i < maxConns; ++i)
      peers[i].sock.fd = -1;
  if (pollfds != NULL)
    for (int i = 0; i <= maxConns; ++i)
      pollfds[i].fd = -1;

  // Connection pool — owns all connection structs
  struct flagcxProxyConnectionPool *connectionPool = NULL;
  if (pollfds == NULL || peers == NULL) {
    res = flagcxSystemError;
    goto out;
  }
  FLAGCXCHECKGOTO(flagcxCalloc(&connectionPool, 1), res, out);
  comm->proxyState->connectionPool = connectionPool;
  connectionPool->offset = FLAGCX_PROXY_CONN_POOL_SIZE;

  // Set device context
  FLAGCXCHECKGOTO(deviceAdaptor->setDevice(comm->cudaDev), res, out);

  // All peer slots start invalid; listen socket at last index
  for (int i = 0; i < maxConns; i++) {
    pollfds[i].fd = -1;
    pollfds[i].events = POLLIN;
    peers[i].tpRank = -1;
    peers[i].tpLocalRank = -1;
  }
  pollfds[maxConns].fd = comm->proxyState->listenSock.fd;
  pollfds[maxConns].events = POLLIN;

  while (!stop || npeers > 0) {
    // Check backup atomic stop flag
    if (!stop && __atomic_load_n(&comm->proxyState->stop, __ATOMIC_ACQUIRE)) {
      stop = 1;
      INFO(FLAGCX_PROXY,
           "[Service thread] Stop flag detected via atomic, npeers=%d", npeers);
    }
    int ret;
    do {
      ret = poll(pollfds, maxConns + 1, asyncOpCount ? 0 : 500);
    } while (ret < 0 && errno == EINTR);
    if (ret < 0) {
      WARN("[Proxy Service] Poll failed: %s", strerror(errno));
      break;
    }

    // Progress async ops per-peer
    for (int i = 0; i < maxnpeers; i++) {
      if (pollfds[i].fd == -1 && peers[i].asyncOps == NULL)
        continue;
      struct flagcxProxyLocalPeer *peer = &peers[i];
      struct flagcxProxyAsyncOp *op = peer->asyncOps;
      while (op) {
        struct flagcxProxyAsyncOp *opNext = op->next;
        flagcxResult_t asyncResult =
            __atomic_load_n(&comm->proxyState->asyncResult, __ATOMIC_ACQUIRE);
        res = (asyncResult != flagcxSuccess &&
               asyncResult != flagcxInProgress && !proxyCleanupOpType(op->type))
                  ? asyncResult
                  : proxyProgressAsync(peer, &op, &asyncOpCount, connectionPool,
                                       comm);
        if (res == flagcxSuccess || res == flagcxInProgress) {
          op = opNext;
        } else {
          WARN("[Service thread] Error encountered progressing operation with "
               "res=%d",
               res);
          if (op == NULL) {
            flagcxProxyRecordAsyncError(comm->proxyState, res);
            op = opNext;
            continue;
          }
          if (!proxyCleanupOpType(op->type) &&
              op->type != flagcxProxyMsgRegister)
            flagcxProxyRecordConnectionError(op->connection, res);
          flagcxResult_t responseResult =
              proxyServiceCompleteOp(peer, &op, &asyncOpCount, res);
          if (responseResult != flagcxSuccess &&
              responseResult != flagcxInProgress) {
            // At this point no reliable RPC response can be delivered. Poison
            // the proxy so callers terminate through the socket/abort path.
            flagcxProxyRecordAsyncError(comm->proxyState, responseResult);
          }
          op = opNext;
        }
      }
    }

    // Helper lambda to process incoming data on a socket
    auto processSocket = [&](struct flagcxProxyLocalPeer *curPeer) -> bool {
      struct flagcxSocket *sock = &curPeer->sock;
      int type;
      int closed = 0;
      res = flagcxSocketTryRecv(sock, &type, sizeof(int), &closed,
                                false /*blocking*/);
      if (res != flagcxSuccess && res != flagcxInProgress) {
        WARN("[Service thread] Could not receive type, res=%u closed=%d", res,
             closed);
        return false;
      } else if (closed) {
        INFO(FLAGCX_PROXY, "[Service thread] Connection closed");
        return false;
      } else if (res == flagcxSuccess) {
        if (type == flagcxProxyMsgStop) {
          stop = 1;
          return false; // close the stop socket
        } else if (type == flagcxProxyMsgClose) {
          INFO(FLAGCX_PROXY, "[Service thread] Received close from peer");
          return false; // graceful close from peer
        } else if (proxyMatchOpType(type)) {
          res = proxyServiceInitOp(type, curPeer, connectionPool, comm,
                                   &asyncOpCount);
          if (res != flagcxSuccess) {
            WARN("[Service thread] Error encountered initializing operation "
                 "with res=%d",
                 res);
            flagcxProxyRecordAsyncError(comm->proxyState, res);
            return false;
          }
          return true;
        } else {
          INFO(FLAGCX_PROXY, "[Service thread] Unknown command %d from rank %d",
               type, comm->rank);
          return false;
        }
      }
      return true;
    };

    // Check listenSock for new connections (at last index)
    if (pollfds[maxConns].revents & POLLIN) {
      // Find first free slot (fd == -1)
      int slot = -1;
      for (int i = 0; i < maxConns; i++) {
        if (pollfds[i].fd == -1 && peers[i].asyncOps == NULL) {
          slot = i;
          break;
        }
      }

      if (slot >= 0) {
        struct flagcxSocket *newSock = &peers[slot].sock;
        FLAGCXCHECKGOTO(flagcxSocketInit(newSock), res, out);
        if (flagcxSocketAccept(newSock, &comm->proxyState->listenSock) !=
            flagcxSuccess) {
          INFO(FLAGCX_PROXY, "[Service thread] Accept failed");
        } else {
          pollfds[slot].fd = newSock->fd;
          pollfds[slot].events = POLLIN;
          peers[slot].tpRank = -1;
          peers[slot].tpLocalRank = -1;
          peers[slot].asyncOps = NULL;
          npeers++;
          if (maxnpeers < slot + 1)
            maxnpeers = slot + 1;
          INFO(FLAGCX_PROXY,
               "[Service thread] Accepted connection at slot %d (npeers=%d)",
               slot, npeers);
        }
      } else {
        WARN("[Service thread] No free slot for new connection (npeers=%d)",
             npeers);
      }
    }

    // Check all peer slots (only up to high-water mark)
    for (int i = 0; i < maxnpeers; i++) {
      if (pollfds[i].fd == -1)
        continue;
      bool closeConn = false;
      if (pollfds[i].revents & (POLLHUP | POLLERR)) {
        closeConn = true;
      } else if (pollfds[i].revents & POLLIN) {
        if (!processSocket(&peers[i]))
          closeConn = true;
      }
      if (closeConn) {
        // A disconnected socket cannot receive replies, but accepted native
        // requests still borrow these owners. Keep the slot until retirement.
        if (peers[i].asyncOps != NULL)
          flagcxProxyRecordAsyncError(comm->proxyState, flagcxRemoteError);
        for (auto *op = peers[i].asyncOps; op != NULL; op = op->next) {
          op->cleanupOnly = true;
          if (!proxyCleanupOpType(op->type) &&
              op->type != flagcxProxyMsgRegister)
            flagcxProxyRecordConnectionError(op->connection, flagcxRemoteError);
        }
        flagcxSocketClose(&peers[i].sock);
        pollfds[i].fd = -1;
        npeers--;
        INFO(FLAGCX_PROXY,
             "[Service thread] Closed connection at slot %d tpRank %d "
             "(npeers=%d)",
             i, peers[i].tpRank, npeers);
        peers[i].tpRank = -1;
        peers[i].tpLocalRank = -1;
      }
    }

    if (stop && npeers == 0)
      break;
  }
out:
  flagcxResult_t cleanupResult = flagcxProxyCleanupLocal(comm, false);
  __atomic_store_n(&comm->proxyState->cleanupResult, cleanupResult,
                   __ATOMIC_RELEASE);
  INFO(FLAGCX_PROXY, "[Service thread] Cleanup finished result=%d",
       cleanupResult);
  __atomic_store_n(&comm->proxyState->serviceExited, 1, __ATOMIC_RELEASE);
  return NULL;
}

// ============================================================================
// Kernel Proxy Direct NetAdaptor Posting
// Bypasses RMA Proxy: posts IB ops directly from kernel proxy thread.
// ============================================================================

struct flagcxKernelProxyState {
  struct flagcxKernelProxyTransport transport;
  int nRanks;
  struct flagcxFifo *fifo; // owning FIFO (for completed counter advancement)
  int contextId;
};

static void flagcxKernelProxyStoreLocalTerminal(struct flagcxFifo *fifo,
                                                flagcxResult_t result) {
  if (fifo != NULL && fifo->buffer != NULL && result != flagcxSuccess &&
      result != flagcxInProgress)
    __atomic_store_n(&fifo->buffer[flagcxFifoIdxTerminalStatus],
                     (uint64_t)result, __ATOMIC_RELEASE);
}

static void
flagcxKernelProxyPublishTerminal(struct flagcxKernelProxyState *state,
                                 struct flagcxHeteroComm *comm,
                                 flagcxResult_t result) {
  if (result == flagcxSuccess || result == flagcxInProgress)
    return;
  flagcxResult_t expected = flagcxSuccess;
  bool published = __atomic_compare_exchange_n(
      &comm->proxyState->kernelState.terminalResult, &expected, result, false,
      __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
  flagcxResult_t terminal = published ? result : expected;
  // A worker owns exactly one FIFO. Other workers observe terminalResult and
  // publish the same first error to their own FIFO before exiting.
  flagcxKernelProxyStoreLocalTerminal(state == NULL ? NULL : state->fifo,
                                      terminal);
  if (comm->rmaProxy != NULL)
    __atomic_store_n(&comm->rmaProxy->rmaError, 1, __ATOMIC_RELEASE);
}

static void
flagcxKernelProxyAdvanceCompleted(struct flagcxKernelProxyState *state,
                                  uint32_t advanced) {
  if (advanced == 0 || state->fifo == NULL)
    return;
  __atomic_fetch_add(
      flagcxFifoControlPtr(state->fifo->buffer, flagcxFifoIdxCompleted),
      (flagcxCompletionWord_t)advanced, __ATOMIC_RELEASE);
}

static flagcxResult_t
flagcxKernelProxyPostGetVisibilityFlush(void *context, void *recvComm,
                                        int dstMrIdx, uint64_t dstOff,
                                        size_t size, void **request) {
  return flagcxOneSidePostGetVisibilityFlush(
      static_cast<struct flagcxHeteroComm *>(context), dstMrIdx, dstOff, size,
      recvComm, request);
}

class flagcxKernelSubmitScope {
public:
  explicit flagcxKernelSubmitScope(
      const struct flagcxNetSubmitContext *submit) {
    active_ = flagcxNetSetSubmitContext(submit) == flagcxSuccess;
  }
  ~flagcxKernelSubmitScope() {
    if (active_)
      flagcxNetClearSubmitContext();
  }

private:
  bool active_ = false;
};

// Poll all native requests, irrespective of peer or posting order. The
// transport scoreboard converts arbitrary CQE order into one contiguous FIFO
// completion prefix.
static void flagcxKernelProxyPoll(struct flagcxKernelProxyState *state,
                                  struct flagcxHeteroComm *comm) {
  if (state->transport.nativeInflight == 0)
    return;
  struct flagcxNetAdaptor *net = comm->netAdaptor;
  if (net == NULL || net->test == NULL)
    return;
  // First collect every available GET data CQE. A later pass snapshots each
  // peer's contiguous completed prefix and can cover it with one flush.
  for (uint32_t i = 0; i < state->transport.capacity; ++i) {
    struct flagcxKernelProxyRequest *entry = &state->transport.requests[i];
    if (entry->state != FLAGCX_KERNEL_PROXY_REQUEST_POSTED ||
        entry->requiresGetFlush == 0 ||
        entry->completionStage != FLAGCX_KERNEL_PROXY_COMPLETION_DATA_POSTED)
      continue;
    int ready = 0;
    flagcxResult_t completionResult = flagcxSuccess;
    flagcxResult_t progressResult = flagcxKernelProxyProgressRequest(
        &state->transport, i, net->test,
        flagcxKernelProxyPostGetVisibilityFlush, comm, &ready,
        &completionResult);
    if (progressResult != flagcxSuccess) {
      WARN("flagcxKernelProxyPoll: GET data progress failed peer=%d res=%d",
           entry->peer, (int)progressResult);
      flagcxKernelProxyPublishTerminal(state, comm, progressResult);
    }
  }
  for (uint32_t i = 0; i < state->transport.capacity; ++i) {
    struct flagcxKernelProxyRequest *entry = &state->transport.requests[i];
    if (entry->state != FLAGCX_KERNEL_PROXY_REQUEST_POSTED)
      continue;
    int ready = 0;
    flagcxResult_t completionResult = flagcxSuccess;
    flagcxResult_t progressResult = flagcxKernelProxyProgressRequest(
        &state->transport, i, net->test,
        flagcxKernelProxyPostGetVisibilityFlush, comm, &ready,
        &completionResult);
    if (progressResult != flagcxSuccess) {
      WARN("flagcxKernelProxyPoll: progress failed peer=%d res=%d", entry->peer,
           (int)progressResult);
      int stagingSlot = -1;
      flagcxResult_t abortResult =
          flagcxKernelProxyAbortRequest(&state->transport, i, &stagingSlot);
      if (abortResult == flagcxSuccess && stagingSlot >= 0)
        abortResult =
            flagcxKernelProxyReleaseStagingSlot(&state->transport, stagingSlot);
      if (abortResult != flagcxSuccess)
        WARN("flagcxKernelProxyPoll: abort failed slot=%u res=%d", i,
             (int)abortResult);
      flagcxKernelProxyPublishTerminal(state, comm, progressResult);
      continue;
    }
    if (!ready)
      continue;

    uint32_t advanced = 0;
    int stagingSlot = -1;
    flagcxResult_t result = flagcxKernelProxyCompleteRequest(
        &state->transport, i, completionResult, &advanced, &stagingSlot);
    if (result != flagcxSuccess) {
      flagcxResult_t abortResult =
          flagcxKernelProxyAbortRequest(&state->transport, i, &stagingSlot);
      if (abortResult == flagcxSuccess && stagingSlot >= 0)
        abortResult =
            flagcxKernelProxyReleaseStagingSlot(&state->transport, stagingSlot);
      if (abortResult != flagcxSuccess)
        WARN("flagcxKernelProxyPoll: completion abort failed slot=%u res=%d", i,
             (int)abortResult);
      flagcxKernelProxyPublishTerminal(state, comm, result);
      continue;
    }
    if (stagingSlot >= 0) {
      result =
          flagcxKernelProxyReleaseStagingSlot(&state->transport, stagingSlot);
      if (result != flagcxSuccess)
        flagcxKernelProxyPublishTerminal(state, comm, result);
    }
    if (completionResult != flagcxSuccess)
      flagcxKernelProxyPublishTerminal(state, comm, completionResult);
    // Publish a terminal error before advancing completed. The GPU performs an
    // acquire load of completed and may return immediately once it reaches its
    // snapshot, so the terminal word must already be visible at that point.
    flagcxKernelProxyAdvanceCompleted(state, advanced);
  }
}

// Post an IB operation directly from the kernel proxy thread.
static flagcxResult_t flagcxKernelProxyPost(
    struct flagcxKernelProxyState *state, struct flagcxHeteroComm *comm,
    const struct flagcxNetSubmitContext *submit, int peer, int type,
    int contextId, uint64_t srcOff, uint64_t dstOff, size_t size, int srcMrIdx,
    int dstMrIdx, uint64_t signalOff, uint64_t signalValue, uint64_t putValue,
    bool *posted) {
  *posted = false;
  struct flagcxRmaProxyState *proxy = comm->rmaProxy;
  struct flagcxNetAdaptor *net = comm->netAdaptor;
  if (proxy == NULL || net == NULL) {
    WARN("flagcxKernelProxyPost: rmaProxy or netAdaptor not initialized");
    return flagcxInternalError;
  }

  // Validate MR indices (mirrors flagcxHeteroPut/PutValue validation)
  if (comm->oneSideHandleCount < 1 || comm->oneSideHandles[0] == NULL) {
    WARN("flagcxKernelProxyPost: no oneSideHandles available");
    return flagcxInternalError;
  }
  if (dstMrIdx >= 0 && dstMrIdx >= comm->oneSideHandleCount) {
    WARN("flagcxKernelProxyPost: dstMrIdx %d out of range (count=%d)", dstMrIdx,
         comm->oneSideHandleCount);
    return flagcxInvalidArgument;
  }
  if (srcMrIdx >= 0 && srcMrIdx >= comm->oneSideHandleCount) {
    WARN("flagcxKernelProxyPost: srcMrIdx %d out of range (count=%d)", srcMrIdx,
         comm->oneSideHandleCount);
    return flagcxInvalidArgument;
  }

  // Use this context's own QP (context 0 = RMA proxy, contexts 1..N = kernel
  // proxy).
  int ctx = contextId + 1;
  struct flagcxOneSideHandleInfo *h0 = comm->oneSideHandles[0];
  if (h0->contextSendComms == NULL || ctx >= h0->nContexts) {
    WARN("flagcxKernelProxyPost: contextSendComms not available ctx=%d "
         "nContexts=%d",
         ctx, h0->nContexts);
    return flagcxInternalError;
  }
  void *sendComm = h0->contextSendComms[ctx][peer];
  if (sendComm == NULL) {
    WARN("flagcxKernelProxyPost: sendComm is NULL for ctx=%d peer=%d", ctx,
         peer);
    return flagcxInternalError;
  }
  void **srcHandles = NULL, **dstHandles = NULL;
  if (size > 0 && srcMrIdx >= 0 && dstMrIdx >= 0) {
    srcHandles = (void **)comm->oneSideHandles[srcMrIdx];
    dstHandles = (void **)comm->oneSideHandles[dstMrIdx];
  }
  // Reject data-bearing ops with invalid MR indices (handles would be NULL).
  if (size > 0 && (srcHandles == NULL || dstHandles == NULL)) {
    WARN("flagcxKernelProxyPost: data op size=%zu with NULL handles peer=%d",
         size, peer);
    return flagcxInvalidArgument;
  }

  // Kernel proxy threads use their own per-context QPs and do not participate
  // in the RMA proxy's opSeqs/doneSeqs tracking. Completion is signaled to the
  // GPU via the signal/counter mechanism (WaitSignal).

  int stagingSlot = -1;
  uint64_t stagingOffset = 0;
  if (type == FLAGCX_RMA_PUT_VALUE) {
    flagcxResult_t slotResult =
        flagcxKernelProxyAcquireStagingSlot(&state->transport, &stagingSlot);
    if (slotResult != flagcxSuccess)
      return slotResult;
  }

  uint32_t requestSlot = 0;
  flagcxResult_t reserveResult = flagcxKernelProxyReserveRequest(
      &state->transport, submit, peer, stagingSlot, &requestSlot);
  if (reserveResult != flagcxSuccess) {
    if (stagingSlot >= 0)
      flagcxKernelProxyReleaseStagingSlot(&state->transport, stagingSlot);
    return reserveResult;
  }

  const bool requiresGetFlush =
      type == FLAGCX_RMA_GET && size != 0 &&
      flagcxOneSideGetCompletionRequiresFlush(comm, dstMrIdx);
  if (requiresGetFlush) {
    void *flushRecvComm = h0->contextRecvComms != NULL && ctx < h0->nContexts &&
                                  h0->contextRecvComms[ctx] != NULL
                              ? h0->contextRecvComms[ctx][comm->rank]
                              : NULL;
    flagcxResult_t configureResult = flagcxKernelProxyRequireGetFlush(
        &state->transport, requestSlot, dstMrIdx, dstOff, size, flushRecvComm);
    if (configureResult != flagcxSuccess) {
      flagcxResult_t cancelResult =
          flagcxKernelProxyCancelRequest(&state->transport, requestSlot);
      if (stagingSlot >= 0)
        flagcxKernelProxyReleaseStagingSlot(&state->transport, stagingSlot);
      return cancelResult == flagcxSuccess ? configureResult : cancelResult;
    }
  }

  void *request = NULL;
  flagcxResult_t res = flagcxSuccess;
  {
    flagcxKernelSubmitScope submitScope(submit);
    switch (type) {
      case FLAGCX_RMA_PUT:
        res = net->iput == NULL
                  ? flagcxNotSupported
                  : net->iput(sendComm, srcOff, dstOff, size, comm->rank, peer,
                              srcHandles, dstHandles, &request);
        break;
      case FLAGCX_RMA_GET:
        res = net->iget == NULL
                  ? flagcxNotSupported
                  : net->iget(sendComm, srcOff, dstOff, size, peer, comm->rank,
                              srcHandles, dstHandles, &request);
        break;
      case FLAGCX_RMA_PUT_SIGNAL: {
        if (net->iputSignal == NULL) {
          res = flagcxNotSupported;
          break;
        }
        void **sigHandles = (void **)comm->signalHandle;
        res = net->iputSignal(sendComm, srcOff, dstOff, size, comm->rank, peer,
                              srcHandles, dstHandles, signalOff, sigHandles,
                              signalValue, &request);
        break;
      }
      case FLAGCX_RMA_PUT_VALUE: {
        struct flagcxOneSideHandleInfo *stagingH = comm->stagingHandle;
        flagcxDevComm_t dc = comm->devCommHandle;
        if (stagingH == NULL || stagingH->baseVas == NULL || dc == NULL ||
            dc->putValueStagingBuffer == NULL ||
            contextId >= dc->putValueStagingContextCount ||
            dc->putValueStagingSlotCount !=
                (int)state->transport.stagingSlotCount) {
          res = flagcxInternalError;
          break;
        }
        if (dstMrIdx < 0 || dstMrIdx >= comm->oneSideHandleCount) {
          res = flagcxInvalidArgument;
          break;
        }
        if (net->iput == NULL) {
          res = flagcxNotSupported;
          break;
        }
        if (!flagcxKernelPutValueStagingOffset(dc, contextId, stagingSlot,
                                               &stagingOffset)) {
          res = flagcxInternalError;
          break;
        }
        volatile uint64_t *staging =
            (volatile uint64_t *)((uint8_t *)stagingH->baseVas[comm->rank] +
                                  stagingOffset);
        *staging = putValue;
        void **stagingHandles = (void **)stagingH;
        void **dstH = (void **)comm->oneSideHandles[dstMrIdx];
        res = net->iput(sendComm, stagingOffset, dstOff, sizeof(uint64_t),
                        comm->rank, peer, stagingHandles, dstH, &request);
        break;
      }
      default:
        res = flagcxInternalError;
        break;
    }
  }

  if (request != NULL) {
    flagcxResult_t completionResult =
        res == flagcxInProgress ? flagcxSuccess : res;
    flagcxResult_t publishResult = flagcxKernelProxyPublishRequest(
        &state->transport, requestSlot, request, completionResult);
    if (publishResult != flagcxSuccess) {
      flagcxKernelProxyPublishTerminal(state, comm, publishResult);
      return publishResult;
    }
    *posted = true;
    if (completionResult != flagcxSuccess)
      flagcxKernelProxyPublishTerminal(state, comm, completionResult);
    return flagcxSuccess;
  }

  if (res == flagcxSuccess && requiresGetFlush) {
    flagcxResult_t publishResult =
        flagcxKernelProxyPublishGetFlushPending(&state->transport, requestSlot);
    if (publishResult != flagcxSuccess) {
      flagcxResult_t cancelResult =
          flagcxKernelProxyCancelRequest(&state->transport, requestSlot);
      if (cancelResult != flagcxSuccess)
        publishResult = cancelResult;
      flagcxKernelProxyPublishTerminal(state, comm, publishResult);
      return publishResult;
    }
    *posted = true;
    return flagcxSuccess;
  }

  flagcxResult_t cancelResult =
      flagcxKernelProxyCancelRequest(&state->transport, requestSlot);
  if (cancelResult != flagcxSuccess)
    res = cancelResult;
  if (stagingSlot >= 0) {
    flagcxResult_t releaseResult =
        flagcxKernelProxyReleaseStagingSlot(&state->transport, stagingSlot);
    if (releaseResult != flagcxSuccess) {
      flagcxKernelProxyPublishTerminal(state, comm, releaseResult);
      return releaseResult;
    }
  }
  if (res != flagcxSuccess && res != flagcxInProgress) {
    WARN("flagcxKernelProxyPost: post failed peer=%d type=%d res=%d", peer,
         type, (int)res);
    flagcxKernelProxyPublishTerminal(state, comm, res);
  }
  return res;
}

// Drain accepted requests at shutdown. Staging slots and scoreboard entries
// remain owned until their native request retires.
static void flagcxKernelProxyDrain(struct flagcxKernelProxyState *state,
                                   struct flagcxHeteroComm *comm) {
  while (state->transport.nativeInflight != 0) {
    uint32_t before = state->transport.nativeInflight;
    flagcxKernelProxyPoll(state, comm);
    if (state->transport.nativeInflight == before)
      sched_yield();
  }
}

// Validate that a one-sided peer is reachable via the given context's QP.
static flagcxResult_t
flagcxKernelProxyValidatePeer(struct flagcxHeteroComm *comm, int peerRank,
                              int ctx) {
  struct flagcxOneSideHandleInfo *meshH =
      (comm->oneSideHandleCount > 0) ? comm->oneSideHandles[0] : NULL;
  if (meshH == NULL)
    return flagcxNotSupported;
  if (peerRank < 0 || peerRank >= comm->nRanks)
    return flagcxInvalidArgument;

  // Check per-context full-mesh connection exists for this peer
  if (meshH->contextSendComms == NULL || ctx >= meshH->nContexts ||
      meshH->contextSendComms[ctx] == NULL ||
      meshH->contextSendComms[ctx][peerRank] == NULL)
    return flagcxNotSupported;

  return flagcxSuccess;
}

static uint32_t
flagcxKernelProxySubmitFlags(struct flagcxDeviceTrigger *trigger) {
  switch (trigger->getPrim()) {
    case flagcxDevicePrimPut:
    case flagcxDevicePrimGet:
    case flagcxDevicePrimPutValue:
      return FLAGCX_NET_SUBMIT_DATA | FLAGCX_NET_SUBMIT_INDEPENDENT;
    case flagcxDevicePrimPutSignal:
      return FLAGCX_NET_SUBMIT_DATA | FLAGCX_NET_SUBMIT_RELEASE |
             FLAGCX_NET_SUBMIT_INDEPENDENT;
    case flagcxDevicePrimSignal:
    case flagcxDevicePrimSignalValue:
      return FLAGCX_NET_SUBMIT_RELEASE | FLAGCX_NET_SUBMIT_INDEPENDENT;
    default:
      return 0;
  }
}

static flagcxResult_t flagcxKernelWorkerInit(void *state) {
  flagcxKernelWorkerState *arg = (flagcxKernelWorkerState *)state;
  struct flagcxHeteroComm *comm = arg->comm;
  int contextId = arg->contextId;
  flagcxResult_t res = flagcxSuccess;
  flagcxResult_t existingTerminal = flagcxSuccess;
  uint64_t generation = 1;

  // Set device context
  FLAGCXCHECKGOTO(deviceAdaptor->setDevice(comm->cudaDev), res, done);

  // Create FIFO for this thread
  comm->proxyState->kernelState.fifos[contextId] = new flagcxFifo();
  comm->proxyState->kernelState.fifos[contextId]->buffer = NULL;
  FLAGCXCHECKGOTO(
      comm->proxyState->kernelState.fifos[contextId]->flagcxFifoInit(), res,
      done);
  arg->fifo = comm->proxyState->kernelState.fifos[contextId];
  // hostGetDevicePointer is an optional adaptor slot (see
  // device_plugin_load.cc and the null checks in default_dev_api_backend.cc
  // and flagcxStreamValueSupported); calling it blind is a null jump, not an
  // error. Fail the worker init instead so flagcxProxyInit reports it.
  if (deviceAdaptor->hostGetDevicePointer == nullptr) {
    WARN("flagcxKernelWorkerService: the device adaptor provides no "
         "hostGetDevicePointer; the kernel proxy cannot map its FIFO");
    res = flagcxNotSupported;
    goto done;
  }
  FLAGCXCHECKGOTO(
      deviceAdaptor->hostGetDevicePointer(
          &comm->fifoBuffers[contextId],
          (void *)comm->proxyState->kernelState.fifos[contextId]->buffer),
      res, done);
  existingTerminal = __atomic_load_n(
      &comm->proxyState->kernelState.terminalResult, __ATOMIC_ACQUIRE);
  if (existingTerminal != flagcxSuccess)
    __atomic_store_n(&arg->fifo->buffer[flagcxFifoIdxTerminalStatus],
                     (uint64_t)existingTerminal, __ATOMIC_RELEASE);

  // Create a dedicated stream
  FLAGCXCHECKGOTO(deviceAdaptor->streamCreate(&arg->stream), res, done);
  INFO(FLAGCX_P2P, "rank %d p2p stream %lu", comm->rank,
       (uintptr_t)arg->stream);

  // Allocate trigger structure
  FLAGCXCHECKGOTO(flagcxCalloc(&arg->ptr, sizeof(flagcxDeviceTrigger)), res,
                  done);

  // Initialize direct posting state (bypasses RMA Proxy for one-sided ops)
  arg->kproxyState = (struct flagcxKernelProxyState *)calloc(
      1, sizeof(flagcxKernelProxyState));
  if (arg->kproxyState == NULL) {
    WARN("flagcxProxyKernelService: failed to allocate kproxyState");
    res = flagcxSystemError;
    goto done;
  }
  arg->kproxyState->nRanks = comm->nRanks;
  arg->kproxyState->fifo = arg->fifo;
  arg->kproxyState->contextId = contextId;
  generation = comm->rmaProxy != NULL && comm->rmaProxy->generation != 0
                   ? comm->rmaProxy->generation
                   : 1;
  res = flagcxKernelProxyTransportInit(
      &arg->kproxyState->transport, FLAGCX_KERNEL_PROXY_MAX_INFLIGHT,
      FLAGCX_KERNEL_PROXY_PUT_VALUE_SLOTS, generation, (uint64_t)contextId);
  if (res != flagcxSuccess) {
    WARN("flagcxProxyKernelService: transport init failed res=%d", (int)res);
  }
done:
  arg->result = res;
  return res;
}

static flagcxResult_t flagcxKernelWorkerProgressOnce(void *state, bool stopping,
                                                     bool *madeProgress,
                                                     bool *outstanding) {
  flagcxKernelWorkerState *arg = (flagcxKernelWorkerState *)state;
  struct flagcxHeteroComm *comm = arg->comm;
  const int contextId = arg->contextId;
  const int ctx = contextId + 1;
  struct flagcxKernelProxyState *kproxyState = arg->kproxyState;
  flagcxFifo_t fifo = arg->fifo;
  flagcxStream_t stream = arg->stream;
  flagcxDeviceTrigger_t ptr = arg->ptr;
  int &groupCount = arg->groupCount;
  int &termCount = arg->termCount;
  bool &hasPending = arg->hasPending;
  bool &pendingTracked = arg->pendingTracked;
  struct flagcxDeviceTrigger &pending = arg->pending;
  struct flagcxNetSubmitContext &submit = arg->submit;
  flagcxResult_t res = flagcxSuccess;
  *madeProgress = false;
  *outstanding = false;
  if (stopping || __atomic_load_n(&comm->proxyState->kernelState.stop,
                                  __ATOMIC_ACQUIRE) != 0) {
    // Stop taking FIFO entries, but retire every accepted native request on
    // this worker before the pool lets finishOnThread release its transport.
    uint32_t before = kproxyState->transport.nativeInflight;
    if (before != 0)
      flagcxKernelProxyPoll(kproxyState, comm);
    *outstanding = kproxyState->transport.nativeInflight != 0;
    *madeProgress = before != kproxyState->transport.nativeInflight;
    return flagcxSuccess;
  }

  flagcxKernelProxyPoll(kproxyState, comm);
  flagcxResult_t terminal = __atomic_load_n(
      &comm->proxyState->kernelState.terminalResult, __ATOMIC_ACQUIRE);
  if (terminal != flagcxSuccess) {
    flagcxKernelProxyStoreLocalTerminal(fifo, terminal);
    res = terminal;
    arg->result = res;
    return res;
  }

  if (!hasPending) {
    res = dequeue(fifo->buffer, ptr);
    if (res == flagcxInProgress) {
      return flagcxSuccess;
    }
    if (res != flagcxSuccess) {
      flagcxKernelProxyPublishTerminal(kproxyState, comm, res);
      arg->result = res;
      return res;
    }
    pending = *ptr;
    hasPending = true;
    pendingTracked = false;
    *madeProgress = true;
  }

  if (!pendingTracked) {
    res = flagcxKernelProxyTrackNext(&kproxyState->transport,
                                     flagcxKernelProxySubmitFlags(&pending),
                                     &submit);
    if (res == flagcxInProgress) {
      return flagcxSuccess;
    }
    if (res != flagcxSuccess) {
      flagcxKernelProxyPublishTerminal(kproxyState, comm, res);
      arg->result = res;
      return res;
    }
    pendingTracked = true;
  }

  bool retryPending = false;
  bool postedIB = false;
  res = flagcxSuccess;
  if ((submit.flags & FLAGCX_NET_SUBMIT_RELEASE) != 0) {
    int ready = 0;
    flagcxResult_t firstError = flagcxSuccess;
    res = flagcxKernelProxyReleaseReady(&kproxyState->transport, &submit,
                                        &ready, &firstError);
    if (res == flagcxSuccess && firstError != flagcxSuccess)
      res = firstError;
    if (res == flagcxSuccess && !ready) {
      return flagcxSuccess;
    }
    if (res != flagcxSuccess) {
      flagcxKernelProxyPublishTerminal(kproxyState, comm, res);
    }
  }

  if (res == flagcxSuccess) {
    res = flagcxKernelProxyValidateFormat(pending);
    if (res != flagcxSuccess)
      WARN("rank=%d unsupported FIFO format=%llu prim=%llu", comm->rank,
           (unsigned long long)pending.getFormatVersion(),
           (unsigned long long)pending.getPrim());
  }
  if (res == flagcxSuccess)
    switch (pending.getPrim()) {
      case flagcxDevicePrimSend:
        if (groupCount == 0) {
          res = flagcxHeteroGroupStart();
          TRACE(FLAGCX_P2P,
                "rank=%d flagcxHeteroGroupStart called by proxyKernelService.",
                comm->rank);
          groupCount++;
        }
        TRACE(FLAGCX_P2P,
              "rank=%d flagcxDevicePrimSend called by proxyKernelService.",
              comm->rank);
        res = flagcxHeteroProxySend(
            (const void *)(uintptr_t)(pending.getAddr()), pending.getCount(),
            (flagcxDataType_t)(pending.getDatatype()), pending.getPeerRank(),
            comm, stream);
        break;
      case flagcxDevicePrimRecv:
        if (groupCount == 0) {
          res = flagcxHeteroGroupStart();
          TRACE(FLAGCX_P2P,
                "rank=%d flagcxHeteroGroupStart called by proxyKernelService.",
                comm->rank);
          groupCount++;
        }
        TRACE(FLAGCX_P2P,
              "rank=%d flagcxDevicePrimRecv called by proxyKernelService.",
              comm->rank);
        res = flagcxHeteroProxyRecv((void *)(uintptr_t)(pending.getAddr()),
                                    pending.getCount(),
                                    (flagcxDataType_t)(pending.getDatatype()),
                                    pending.getPeerRank(), comm, stream);
        break;
      case flagcxDevicePrimTerm: {
        termCount++;
        int totalCoops = (int)pending.getTotalCoops();
        TRACE(FLAGCX_P2P,
              "rank=%d flagcxDevicePrimTerm called by proxyKernelService "
              "groupCount=%d termCount=%d/%d.",
              comm->rank, groupCount, termCount, totalCoops);
        if (groupCount > 0 && termCount >= totalCoops) {
          res = flagcxHeteroGroupEnd();
          TRACE(FLAGCX_P2P,
                "rank=%d flagcxHeteroGroupEnd called by proxyKernelService.",
                comm->rank);
          groupCount--;
          termCount = 0;
        }
        break;
      }
      case flagcxDevicePrimPut: {
        INFO(FLAGCX_P2P,
             "rank=%d PrimPut peer=%d srcOff=%lu dstOff=%lu size=%lu "
             "inflight=%u",
             comm->rank, (int)pending.getPeerRank(),
             (unsigned long)pending.getSrcOffset(),
             (unsigned long)pending.getDstOffset(),
             (unsigned long)pending.getSize(),
             kproxyState->transport.nativeInflight);
        int peerRank = (int)pending.getPeerRank();
        res = flagcxKernelProxyValidatePeer(comm, peerRank, ctx);
        if (res != flagcxSuccess)
          break;
        int srcMrIdx = (int)pending.getSrcMrIdx();
        int dstMrIdx = (int)pending.getDstMrIdx();
        size_t srcOffset = (size_t)pending.getSrcOffset();
        size_t dstOffset = (size_t)pending.getDstOffset();
        size_t size = (size_t)pending.getSize();
        res = flagcxKernelProxyPost(
            kproxyState, comm, &submit, peerRank, FLAGCX_RMA_PUT, contextId,
            srcOffset, dstOffset, size, srcMrIdx, dstMrIdx, 0, 0, 0, &postedIB);
        retryPending = res == flagcxInProgress;
        INFO(FLAGCX_P2P, "rank=%d PrimPut posted res=%d postedIB=%d",
             comm->rank, (int)res, postedIB ? 1 : 0);
        break;
      }
      case flagcxDevicePrimSignal:
      case flagcxDevicePrimSignalValue: {
        flagcxDevComm_t dc = comm->devCommHandle;
        if (dc == NULL) {
          res = flagcxInternalError;
          break;
        }
        size_t completionOffset = 0;
        res = flagcxKernelProxyCompletionOffset(
            pending, contextId, dc->contextCount, dc->signalCount,
            dc->counterCount, &completionOffset);
        if (res != flagcxSuccess) {
          WARN("rank=%d invalid completion context=%d type=%llu slot=%llu",
               comm->rank, contextId,
               (unsigned long long)pending.getBufferType(),
               (unsigned long long)pending.getSignalIdx());
          break;
        }
        uint64_t signalValue = pending.getSignalValue();
        if (pending.getBufferType() == 0) {
          // Context-local ID is expanded only here, after consuming the FIFO.
          int peerRank = (int)pending.getPeerRank();
          res = flagcxKernelProxyValidatePeer(comm, peerRank, ctx);
          if (res != flagcxSuccess)
            break;
          if (comm->signalHandle == NULL) {
            res = flagcxInternalError;
            break;
          }
          res = flagcxKernelProxyPost(kproxyState, comm, &submit, peerRank,
                                      FLAGCX_RMA_PUT_SIGNAL, contextId, 0, 0, 0,
                                      -1, -1, completionOffset, signalValue, 0,
                                      &postedIB);
          retryPending = res == flagcxInProgress;
        } else {
          if (dc->counterBuffer == NULL) {
            res = flagcxInternalError;
            break;
          }
          uint64_t *counterPtr = (uint64_t *)dc->counterBuffer +
                                 completionOffset / sizeof(uint64_t);
          __atomic_fetch_add(counterPtr, signalValue, __ATOMIC_RELEASE);
        }
        break;
      }
      case flagcxDevicePrimWaitSignal: {
        // No-op: GPU now polls signal buffer directly (NCCL-style).
        // The proxy no longer needs to call streamWaitValue64.
        TRACE(FLAGCX_P2P,
              "rank=%d flagcxDevicePrimWaitSignal (no-op) by "
              "proxyKernelService.",
              comm->rank);
        break;
      }
      case flagcxDevicePrimPutSignal: {
        TRACE(FLAGCX_P2P,
              "rank=%d flagcxDevicePrimPutSignal called by proxyKernelService.",
              comm->rank);
        int peerRank = (int)pending.getPeerRank();
        res = flagcxKernelProxyValidatePeer(comm, peerRank, ctx);
        if (res != flagcxSuccess)
          break;
        int srcMrIdx = (int)pending.getSrcMrIdx();
        int dstMrIdx = (int)pending.getDstMrIdx();
        size_t srcOffset = (size_t)pending.getSrcOffset();
        size_t dstOffset = (size_t)pending.getDstOffset();
        size_t size = (size_t)pending.getSize();
        flagcxDevComm_t dc = comm->devCommHandle;
        if (dc == NULL) {
          res = flagcxInternalError;
          break;
        }
        size_t signalOff = 0;
        res = flagcxKernelProxyCompletionOffset(
            pending, contextId, dc->contextCount, dc->signalCount,
            dc->counterCount, &signalOff);
        if (res != flagcxSuccess)
          break;
        uint64_t signalValue = pending.getSignalValue();
        if (comm->signalHandle == NULL) {
          res = flagcxInternalError;
          break;
        }
        res = flagcxKernelProxyPost(kproxyState, comm, &submit, peerRank,
                                    FLAGCX_RMA_PUT_SIGNAL, contextId, srcOffset,
                                    dstOffset, size, srcMrIdx, dstMrIdx,
                                    signalOff, signalValue, 0, &postedIB);
        retryPending = res == flagcxInProgress;
        break;
      }
      case flagcxDevicePrimPutValue: {
        int peerRank = (int)pending.getPeerRank();
        res = flagcxKernelProxyValidatePeer(comm, peerRank, ctx);
        if (res != flagcxSuccess)
          break;
        int dstMrIdx = (int)pending.getDstMrIdx();
        size_t dstOffset = (size_t)pending.getDstOffset();
        uint64_t value = pending.getValue();
        res = flagcxKernelProxyPost(
            kproxyState, comm, &submit, peerRank, FLAGCX_RMA_PUT_VALUE,
            contextId, 0, dstOffset, 0, -1, dstMrIdx, 0, 0, value, &postedIB);
        retryPending = res == flagcxInProgress;
        break;
      }
      case flagcxDevicePrimGet: {
        TRACE(FLAGCX_P2P,
              "rank=%d flagcxDevicePrimGet called by proxyKernelService.",
              comm->rank);
        int peerRank = (int)pending.getPeerRank();
        res = flagcxKernelProxyValidatePeer(comm, peerRank, ctx);
        if (res != flagcxSuccess)
          break;
        int srcMrIdx = (int)pending.getSrcMrIdx();
        int dstMrIdx = (int)pending.getDstMrIdx();
        size_t srcOffset = (size_t)pending.getSrcOffset();
        size_t dstOffset = (size_t)pending.getDstOffset();
        size_t size = (size_t)pending.getSize();
        res = flagcxKernelProxyPost(
            kproxyState, comm, &submit, peerRank, FLAGCX_RMA_GET, contextId,
            srcOffset, dstOffset, size, srcMrIdx, dstMrIdx, 0, 0, 0, &postedIB);
        retryPending = res == flagcxInProgress;
        break;
      }
      case flagcxDevicePrimWait:
        // No-op: GPU now polls FIFO completed counter directly (NCCL-style).
        // The proxy no longer needs to call streamSynchronize.
        TRACE(FLAGCX_P2P,
              "rank=%d flagcxDevicePrimWait (no-op) by proxyKernelService.",
              comm->rank);
        break;
      case flagcxDevicePrimBarrierSignal: {
        // Legacy: no longer used by NCCL GIN-style barriers.
        // New barriers use per-peer PrimSignal entries (async, non-blocking).
        TRACE(FLAGCX_P2P,
              "rank=%d flagcxDevicePrimBarrierSignal (legacy no-op)",
              comm->rank);
        break;
      }
      default:
        break;
    }

  if (retryPending) {
    return flagcxSuccess;
  }

  // Mark item as consumed AFTER processing.
  // Release ensures the GPU's fifoEnqueue space-check (acquire load of
  // consumed) observes all prior CPU writes (slot clear, etc.).
  flagcxCompletionWord_t nextCons =
      __atomic_load_n(flagcxFifoControlPtr(fifo->buffer, flagcxFifoIdxConsumed),
                      __ATOMIC_RELAXED) +
      1;
  __atomic_store_n(flagcxFifoControlPtr(fifo->buffer, flagcxFifoIdxConsumed),
                   nextCons, __ATOMIC_RELEASE);
  if (!postedIB) {
    uint32_t advanced = 0;
    flagcxResult_t completeResult = flagcxKernelProxyCompleteImmediate(
        &kproxyState->transport, &submit, res, &advanced);
    if (completeResult != flagcxSuccess)
      res = completeResult;
    // Match the asynchronous completion path: a waiter that observes the
    // completed counter must also observe the terminal error.
    if (res != flagcxSuccess)
      flagcxKernelProxyPublishTerminal(kproxyState, comm, res);
    flagcxKernelProxyAdvanceCompleted(kproxyState, advanced);
  }
  hasPending = false;
  pendingTracked = false;
  *madeProgress = true;
  if (res != flagcxSuccess) {
    flagcxKernelProxyPublishTerminal(kproxyState, comm, res);
    arg->result = res;
    return res;
  }
  return flagcxSuccess;
}

static void flagcxKernelWorkerFinish(void *state) {
  flagcxKernelWorkerState *arg = (flagcxKernelWorkerState *)state;
  struct flagcxHeteroComm *comm = arg->comm;
  flagcxFifo_t fifo = arg->fifo;
  struct flagcxKernelProxyState *kproxyState = arg->kproxyState;
  flagcxResult_t res = arg->result;

  if (fifo != NULL && fifo->buffer != NULL)
    INFO(FLAGCX_PROXY,
         "rank=%d Proxy loop exited: stop=%d res=%d produced=%lu "
         "completed=%lu",
         comm->rank, comm->proxyState->kernelState.stop, (int)res,
         (unsigned long)__atomic_load_n(
             flagcxFifoControlPtr(fifo->buffer, flagcxFifoIdxProduced),
             __ATOMIC_ACQUIRE),
         (unsigned long)__atomic_load_n(
             flagcxFifoControlPtr(fifo->buffer, flagcxFifoIdxCompleted),
             __ATOMIC_ACQUIRE));

  // Drain all in-flight direct IB requests before teardown
  if (kproxyState != NULL) {
    bool producerGateClosed = false;
    flagcxResult_t terminal = __atomic_load_n(
        &comm->proxyState->kernelState.terminalResult, __ATOMIC_ACQUIRE);
    flagcxKernelProxyStoreLocalTerminal(fifo, terminal);
    if (terminal != flagcxSuccess && fifo != NULL) {
      // terminalStatus is published before the gate is closed. A producer that
      // loses the gate CAS observes that status; one that won the CAS remains
      // counted until it publishes or abandons its reservation.
      flagcxResult_t gateResult =
          flagcxKernelProxyCloseFifoProducerGate(fifo->buffer);
      if (gateResult != flagcxSuccess) {
        WARN("flagcxProxyKernelService: failed to close producer gate res=%d",
             (int)gateResult);
        res = gateResult;
      } else {
        producerGateClosed = true;
      }
    }
    flagcxKernelProxyDrain(kproxyState, comm);
    terminal = __atomic_load_n(&comm->proxyState->kernelState.terminalResult,
                               __ATOMIC_ACQUIRE);
    flagcxKernelProxyStoreLocalTerminal(fifo, terminal);
    if (terminal != flagcxSuccess && fifo != NULL) {
      // Drain may itself discover the first transport failure. Close the gate
      // here as well so the final produced snapshot is stable in both paths.
      if (!producerGateClosed) {
        flagcxResult_t gateResult =
            flagcxKernelProxyCloseFifoProducerGate(fifo->buffer);
        if (gateResult != flagcxSuccess) {
          WARN("flagcxProxyKernelService: failed to close producer gate "
               "after drain res=%d",
               (int)gateResult);
          res = gateResult;
        } else {
          producerGateClosed = true;
        }
      }
      // Already-published and reserved-but-unpublished descriptors are failed
      // only after all producers and accepted native requests have retired.
      if (producerGateClosed) {
        flagcxResult_t finalizeResult =
            flagcxKernelProxyFinalizeTerminalFifo(fifo->buffer);
        if (finalizeResult != flagcxSuccess) {
          WARN("flagcxProxyKernelService: failed to finalize terminal FIFO "
               "res=%d",
               (int)finalizeResult);
          res = finalizeResult;
        }
      }
    }
    flagcxKernelProxyTransportDestroy(&kproxyState->transport);
    free(kproxyState);
    arg->kproxyState = NULL;
  }
  // Failed cleanup remains in workerStates after the worker retires. The
  // caller retries it before releasing any FIFO or trigger backing.
  flagcxResult_t cleanup = flagcxKernelWorkerReleaseLocal(arg);
  if (cleanup != flagcxSuccess)
    arg->result = cleanup;
}

flagcxResult_t flagcxProxyFree(struct flagcxHeteroComm *comm) {
  // The service thread owns its connections. Free only caller-side shadows;
  // the remoteConnection values are opaque handles, never local allocations.
  auto releaseLocalConnection = [](struct flagcxProxyConnector *proxyConn) {
    if (proxyConn->connection != NULL &&
        proxyConn->connection != proxyConn->remoteConnection)
      free(proxyConn->connection);
    proxyConn->connection = NULL;
    proxyConn->remoteConnection = NULL;
  };
  for (int peer = 0; peer < comm->nRanks; peer++) {
    for (int c = 0; c < MAXCHANNELS; c++) {
      if (comm->channels[c].peers == NULL ||
          comm->channels[c].peers[peer] == NULL)
        continue;
      for (int index = 0; index < FLAGCX_MAX_CONNS; ++index) {
        releaseLocalConnection(
            &comm->channels[c].peers[peer]->recv[index].proxyConn);
        releaseLocalConnection(
            &comm->channels[c].peers[peer]->send[index].proxyConn);
      }
    }
    if (comm->gproxyConn != NULL)
      releaseLocalConnection(&comm->gproxyConn[peer]);
  }
  return flagcxSuccess;
}

static uint64_t flagcxProxyMonotonicNs() {
  struct timespec now = {};
  if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
    return 0;
  return uint64_t(now.tv_sec) * 1000000000ULL + now.tv_nsec;
}

static flagcxResult_t
flagcxProxyAcknowledgeRelayRelease(flagcxHeteroComm *comm,
                                   flagcxProxyConnector *connector,
                                   uint64_t deadlineNs) {
  auto *connection = connector->connection;
  if (connection->relayReleaseAcknowledged)
    return flagcxSuccess;
  if (deadlineNs == 0 || flagcxProxyMonotonicNs() >= deadlineNs)
    return flagcxInProgress;
  if (!connection->relayReleasePending) {
    flagcxResult_t result = flagcxProxyCallAsync(
        comm, connector, flagcxProxyMsgReleaseRelay, NULL, 0, 0, connector);
    if (result != flagcxSuccess)
      return result;
    connection->relayReleasePending = true;
  }
  while (flagcxProxyMonotonicNs() < deadlineNs) {
    flagcxResult_t result =
        flagcxPollProxyResponse(comm, connector, NULL, connector);
    if (result != flagcxInProgress) {
      connection->relayReleasePending = false;
      if (result == flagcxSuccess)
        connection->relayReleaseAcknowledged = true;
      return result;
    }
    usleep(1000);
  }
  // Keep the response owner and request identity for the next local retry.
  return flagcxInProgress;
}

flagcxResult_t flagcxProxyRelayImportsClosed(struct flagcxHeteroComm *comm) {
  if (comm == NULL || comm->proxyState == NULL)
    return flagcxInvalidArgument;
  for (struct flagcxNetRelayImport *import = comm->proxyState->relayImports;
       import != NULL; import = import->next)
    if (!import->closed)
      return flagcxInvalidUsage;
  for (int peer = 0; peer < comm->nRanks; peer++)
    for (int channel = 0; channel < MAXCHANNELS; channel++) {
      if (comm->channels[channel].peers == NULL ||
          comm->channels[channel].peers[peer] == NULL)
        continue;
      for (int index = 0; index < FLAGCX_MAX_CONNS; index++) {
        struct flagcxProxyConnection *connection = comm->channels[channel]
                                                       .peers[peer]
                                                       ->send[index]
                                                       .proxyConn.connection;
        if (connection != NULL && connection->relayImport != NULL &&
            !connection->relayReleaseAcked)
          return flagcxInvalidUsage;
      }
    }
  return flagcxSuccess;
}

flagcxResult_t flagcxProxyCloseRelayImports(struct flagcxHeteroComm *comm) {
  if (comm == NULL || comm->proxyState == NULL)
    return flagcxInvalidArgument;
  // A stopped service cannot repair a missing close/ACK. Do not hide a live
  // import simply because normal RPC submission is no longer possible.
  if (comm->proxyState->initialized != 1)
    return flagcxProxyRelayImportsClosed(comm);

  // Importers close first, while relay service threads and their exported NET
  // buffers are still alive. The relay keeps its allocation if this ACK is
  // missing, including when an in-flight operation has uncertain ownership.
  flagcxResult_t relayCleanupResult = flagcxSuccess;
  bool relayDeviceSet = false;
  const uint64_t nowNs = flagcxProxyMonotonicNs();
  const uint64_t releaseDeadlineNs = nowNs == 0 ? 0 : nowNs + 30000000000ULL;
  for (auto *import = comm->proxyState->relayImports; import != NULL;
       import = import->next) {
    bool active = false;
    do {
      active = false;
      for (int peer = 0; peer < comm->nRanks; ++peer) {
        for (int channel = 0; channel < MAXCHANNELS; ++channel) {
          if (comm->channels[channel].peers == NULL ||
              comm->channels[channel].peers[peer] == NULL)
            continue;
          for (int index = 0; index < FLAGCX_MAX_CONNS; ++index) {
            auto *connection = comm->channels[channel]
                                   .peers[peer]
                                   ->send[index]
                                   .proxyConn.connection;
            if (connection != NULL && connection->relayImport == import &&
                __atomic_load_n(&connection->relayActiveOps,
                                __ATOMIC_ACQUIRE) != 0)
              active = true;
          }
        }
      }
      if (active && releaseDeadlineNs != 0 &&
          flagcxProxyMonotonicNs() < releaseDeadlineNs)
        usleep(1000);
      else
        break;
    } while (true);
    if (active) {
      WARN("PXN shared relay mapping has active sends at shutdown; "
           "retaining it until process exit");
      if (relayCleanupResult == flagcxSuccess)
        relayCleanupResult = flagcxInternalError;
      continue;
    }
    if (!relayDeviceSet) {
      flagcxResult_t setResult = deviceAdaptor->setDevice(comm->cudaDev);
      if (setResult != flagcxSuccess) {
        if (relayCleanupResult == flagcxSuccess)
          relayCleanupResult = setResult;
        continue;
      }
      relayDeviceSet = true;
    }
    if (!import->closed) {
      INFO(FLAGCX_PROXY, "PXN closing shared relay import %llu from relay %d",
           static_cast<unsigned long long>(import->poolId), import->proxyRank);
      flagcxResult_t closeResult =
          deviceAdaptor->ipcMemHandleClose(import->base);
      if (closeResult != flagcxSuccess) {
        if (relayCleanupResult == flagcxSuccess)
          relayCleanupResult = closeResult;
        continue;
      }
      import->closed = true;
    }
    for (int peer = 0; peer < comm->nRanks; ++peer) {
      for (int channel = 0; channel < MAXCHANNELS; ++channel) {
        if (comm->channels[channel].peers == NULL ||
            comm->channels[channel].peers[peer] == NULL)
          continue;
        for (int index = 0; index < FLAGCX_MAX_CONNS; ++index) {
          auto *connector =
              &comm->channels[channel].peers[peer]->send[index].proxyConn;
          if (connector->connection == NULL ||
              connector->connection->relayImport != import ||
              connector->connection->relayReleaseAcked)
            continue;
          connector->connection->relayBufferImport = NULL;
          flagcxResult_t ackResult = flagcxProxyAcknowledgeRelayRelease(
              comm, connector, releaseDeadlineNs);
          if (ackResult == flagcxSuccess)
            connector->connection->relayReleaseAcked = 1;
          else if (relayCleanupResult == flagcxSuccess)
            relayCleanupResult = ackResult;
        }
      }
    }
  }

  return relayCleanupResult;
}

flagcxResult_t flagcxProxyStop(struct flagcxHeteroComm *comm) {
  if (comm->proxyState->initialized != 1)
    return flagcxProxyRelayImportsClosed(comm);
  flagcxResult_t result = flagcxProxyCloseRelayImports(comm);
  if (result != flagcxSuccess)
    return result;
  // Publish shutdown before waiting for rpcMutex. A writer waiting for socket
  // space checks rpcStopping and releases the mutex; response reads never wait
  // for a complete frame while holding it.
  __atomic_store_n(&comm->proxyState->rpcStopping, 1, __ATOMIC_RELEASE);
  __atomic_store_n(&comm->proxyState->stop, 1, __ATOMIC_RELEASE);

  // The service thread checks stop after at most one poll interval. Closing
  // client sockets also interrupts any incomplete request on that side.
  pthread_mutex_lock(&comm->proxyState->rpcMutex);
  if (comm->proxyState->peerSocks != NULL) {
    for (int i = 0; i < comm->proxyState->nPeerSocks; i++) {
      if (comm->proxyState->peerSocks[i].fd >= 0) {
        int closeType = flagcxProxyMsgClose;
        // Best effort only: a blocked close message must not prevent teardown.
        (void)send(comm->proxyState->peerSocks[i].fd, &closeType,
                   sizeof(closeType), MSG_DONTWAIT | MSG_NOSIGNAL);
        flagcxSocketClose(&comm->proxyState->peerSocks[i]);
      }
    }
  }
  if (comm->proxyState->rpcReadStates != NULL) {
    for (int i = 0; i < comm->proxyState->nPeerSocks; i++)
      free(comm->proxyState->rpcReadStates[i].body);
    free(comm->proxyState->rpcReadStates);
    comm->proxyState->rpcReadStates = NULL;
  }
  while (comm->proxyState->expectedResponses != NULL) {
    auto *response = comm->proxyState->expectedResponses;
    comm->proxyState->expectedResponses = response->next;
    free(response->respBuff);
    free(response);
  }
  pthread_mutex_unlock(&comm->proxyState->rpcMutex);
  __atomic_store_n(&comm->proxyState->kernelState.stop, 1, __ATOMIC_RELEASE);
  INFO(FLAGCX_PROXY, "flagcxProxyStop: done");
  return flagcxSuccess;
}

flagcxResult_t flagcxProxyFinalize(struct flagcxHeteroComm *comm) {
  struct flagcxProxyState *state = comm->proxyState;
  if (state->initialized == 1 && !state->serviceJoined) {
    if (pthread_join(state->thread, NULL) != 0)
      return flagcxSystemError;
    state->serviceJoined = true;
  }
  return flagcxProxyCleanupLocal(comm, false);
}

flagcxResult_t flagcxProxyDestroy(struct flagcxHeteroComm *comm) {
  if (comm == NULL || comm->proxyState == NULL)
    return flagcxInvalidArgument;
  if (!comm->importsClosedConfirmed)
    return flagcxInvalidUsage;
  struct flagcxProxyState *state = comm->proxyState;
  if (state->initialized == 1 && !state->serviceJoined)
    return flagcxInvalidUsage;
  flagcxResult_t result = flagcxProxyCleanupLocal(comm, true);
  if (result != flagcxSuccess)
    return result;
  result = flagcxProxyFree(comm);
  if (result != flagcxSuccess)
    return result;
  while (state->relayImports != NULL) {
    auto *import = state->relayImports;
    state->relayImports = import->next;
    free(import);
  }
  free(state->peerSocks);
  state->peerSocks = NULL;
  free(state->peerAddresses);
  state->peerAddresses = NULL;
  return flagcxSuccess;
}

flagcxResult_t flagcxProxyCloseImports(struct flagcxHeteroComm *comm) {
  if (comm == NULL || comm->proxyState == NULL)
    return flagcxInvalidArgument;
  return flagcxProxyFreeConnections(comm->proxyState->connectionPool, comm,
                                    flagcxTransportCleanupCloseImports);
}
