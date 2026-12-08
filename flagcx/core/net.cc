#include "net.h"
#include "adaptor.h"
#include "adaptor_plugin_load.h"
#include "device.h"
#include "gdr_visibility.h"
#include "group_resource.h"
#include "ib_common.h"
#include "net_transport.h"
#include "p2p.h"
#include "proxy.h"
#include "reg_pool.h"
#include "setup_trace.h"
#include "transport.h"

#include <errno.h>
#include <limits.h>
#include <string.h>
#include <string>
#include <time.h>
#include <unistd.h>

namespace {

flagcxResult_t
flagcxGetCollectiveWriteVisibilityPolicy(struct recvNetResources *resources,
                                         bool *required) {
  if (resources == NULL || resources->netAdaptor == NULL || required == NULL)
    return flagcxNotSupported;
  const uint8_t registrationRoute =
      resources->useDmaBuf ? static_cast<uint8_t>(FLAGCX_VMM_MR_ROUTE_DMABUF)
                           : static_cast<uint8_t>(FLAGCX_VMM_MR_ROUTE_NONE);
  // Derive from the concrete buffer path as well as setup metadata. This keeps
  // upgraded plugins and lightweight proxy fixtures fail-closed if they do not
  // explicitly populate useGdr.
  const int useGdr = resources->useGdr ||
                     resources->netAdaptor == getNetAdaptor(RDMA) ||
                     (resources->ptrSupport & FLAGCX_PTR_CUDA) != 0;
  flagcxGdrVisibilityDecision visibility = {};
  FLAGCXCHECK(flagcxResolveGdrVisibilityForConnection(
      resources->commPtr == NULL ? NULL : resources->commPtr->topoServer,
      resources->commPtr == NULL ? -1 : resources->commPtr->rank,
      resources->commPtr == NULL ? 0 : resources->commPtr->compCap,
      resources->netAdaptor, resources->netDev, useGdr,
      /*peerGpuMayPublish=*/0, registrationRoute, &visibility));
  *required = (visibility.requirements & FLAGCX_GDR_WRITE_REQUIRES_FLUSH) != 0;
  if (!*required)
    return flagcxSuccess;
  const flagcxResult_t capabilityResult = flagcxValidateGdrFlushCapability(
      visibility.requirements, resources->netAdaptor->gdrFlushCaps,
      FLAGCX_GDR_WRITE_REQUIRES_FLUSH);
  if (capabilityResult != flagcxSuccess) {
    // BAREX intentionally keeps a legacy no-op callback for automatic PPU CI
    // compatibility. An explicitly forced WRITE requirement cannot use that
    // callback as proof of device visibility.
    return capabilityResult;
  }
  return flagcxSuccess;
}

class flagcxCollSubmitScope {
public:
  explicit flagcxCollSubmitScope(const struct flagcxNetSubmitContext *context) {
    active_ = flagcxNetSetSubmitContext(context) == flagcxSuccess;
  }
  ~flagcxCollSubmitScope() {
    if (active_)
      flagcxNetClearSubmitContext();
  }

private:
  bool active_ = false;
};

} // namespace

int64_t flagcxNetBufferSize;
int64_t flagcxNetChunkSize;
int64_t flagcxNetChunks;

struct flagcxNetRelaySlot {
  struct flagcxProxyConnection *owner;
  uint64_t requestId;
};

struct flagcxNetRelayPool {
  struct flagcxNetRelayPool *next;
  struct flagcxProxyState *owner;
  int sourceRank;
  uint64_t id;
  char *base;
  size_t capacity;
  uint32_t slotCount;
  // A connector keeps one home slot. A full slab creates another 64 MiB pool
  // so a send waiting for its matching receive cannot block another peer.
  uint32_t assignedCount;
  struct flagcxNetRelaySlot *slots;
  flagcxIpcHandleData handleData;
  size_t handleSize;
  uint32_t refs;
  bool unsafe;
};

size_t flagcxNetRelaySlotOffset(uint32_t slot) {
  return static_cast<size_t>(slot) * static_cast<size_t>(flagcxNetChunkSize);
}

flagcxResult_t
flagcxNetAttachRelayPool(struct flagcxProxyState *proxyState, int sourceRank,
                         struct flagcxProxyConnection *connection,
                         struct sendNetResources *resources) {
  if (proxyState == NULL || resources == NULL || connection == NULL ||
      sourceRank < 0 || flagcxNetBufferSize <= 0 ||
      flagcxNetBufferSize > INT_MAX || flagcxNetChunkSize <= 0 ||
      flagcxNetChunkSize > flagcxNetBufferSize)
    return flagcxInvalidArgument;

  flagcxNetRelayPool *pool = proxyState->relayPools;
  while (pool != NULL && (pool->sourceRank != sourceRank ||
                          pool->assignedCount == pool->slotCount))
    pool = pool->next;
  if (pool == NULL) {
    pool = static_cast<flagcxNetRelayPool *>(calloc(1, sizeof(*pool)));
    if (pool == NULL)
      return flagcxSystemError;
    pool->owner = proxyState;
    pool->sourceRank = sourceRank;
    pool->capacity = static_cast<size_t>(flagcxNetBufferSize);
    const size_t slots =
        pool->capacity / static_cast<size_t>(flagcxNetChunkSize);
    if (slots == 0 || slots > UINT32_MAX) {
      free(pool);
      return flagcxInvalidArgument;
    }
    pool->slotCount = static_cast<uint32_t>(slots);
    pool->slots = static_cast<flagcxNetRelaySlot *>(
        calloc(pool->slotCount, sizeof(*pool->slots)));
    if (pool->slots == NULL) {
      free(pool);
      return flagcxSystemError;
    }
    INFO(FLAGCX_NET,
         "PXN relay allocating shared %zu-byte GDR pool for "
         "source %d",
         pool->capacity, sourceRank);
    flagcxResult_t result = deviceAdaptor->gdrMemAlloc(
        reinterpret_cast<void **>(&pool->base), pool->capacity, NULL);
    if (result == flagcxSuccess) {
      flagcxP2pIpcDesc desc = {};
      result =
          flagcxP2pExportShareableBuffer(pool->base, pool->capacity, &desc);
      if (result == flagcxSuccess) {
        pool->handleData = desc.handleData;
        pool->handleSize = desc.handleSize;
      }
    }
    if (result != flagcxSuccess) {
      if (pool->base != NULL)
        (void)deviceAdaptor->gdrMemFree(pool->base, NULL);
      free(pool->slots);
      free(pool);
      return result;
    }
    pool->id = ++proxyState->nextRelayPoolId;
    pool->next = proxyState->relayPools;
    proxyState->relayPools = pool;
    INFO(FLAGCX_NET, "PXN relay shared pool %llu source %d base %p slots %u",
         static_cast<unsigned long long>(pool->id), sourceRank, pool->base,
         pool->slotCount);
  }
  ++pool->refs;
  const uint32_t slot = pool->assignedCount++;
  pool->slots[slot].owner = connection;
  resources->relayPool = pool;
  resources->relaySlot = slot;
  resources->relayIpcBuffer = true;
  resources->relaySourceReleased = true;
  resources->relayExportBuffer = pool->base;
  resources->buffers[0] = pool->base;
  resources->buffSizes[0] = static_cast<int>(pool->capacity);
  resources->relayHandleData = pool->handleData;
  resources->relayHandleSize = pool->handleSize;
  return flagcxSuccess;
}

flagcxResult_t flagcxNetLeaseRelaySlot(struct sendNetResources *resources,
                                       struct flagcxProxyConnection *connection,
                                       uint64_t requestId, uint32_t *slot) {
  if (resources == NULL || resources->relayPool == NULL || connection == NULL ||
      requestId == 0 || slot == NULL)
    return flagcxInvalidArgument;
  flagcxNetRelayPool *pool = resources->relayPool;
  if (resources->relaySlot >= pool->slotCount ||
      pool->slots[resources->relaySlot].owner != connection)
    return flagcxInternalError;
  auto &entry = pool->slots[resources->relaySlot];
  // Serialize concurrent operations on this connector without borrowing a
  // slot reserved for a different NET connection.
  if (entry.requestId != 0 && entry.requestId != requestId)
    return flagcxInProgress;
  entry.requestId = requestId;
  *slot = resources->relaySlot;
  return flagcxSuccess;
}

bool flagcxNetRelaySlotOwned(struct sendNetResources *resources,
                             struct flagcxProxyConnection *connection,
                             uint64_t requestId, uint32_t slot) {
  if (resources == NULL || resources->relayPool == NULL ||
      slot != resources->relaySlot || slot >= resources->relayPool->slotCount)
    return false;
  const auto &entry = resources->relayPool->slots[slot];
  return entry.owner == connection && entry.requestId == requestId;
}

void flagcxNetReleaseRelaySlot(struct sendNetResources *resources,
                               struct flagcxProxyConnection *connection,
                               uint64_t requestId) {
  if (resources == NULL || resources->relayPool == NULL)
    return;
  flagcxNetRelayPool *pool = resources->relayPool;
  if (resources->relaySlot < pool->slotCount) {
    auto &entry = pool->slots[resources->relaySlot];
    if (entry.owner == connection && entry.requestId == requestId)
      entry.requestId = 0;
  }
}

bool flagcxNetRelayConnectionHasSlot(struct sendNetResources *resources,
                                     struct flagcxProxyConnection *connection) {
  if (resources == NULL || resources->relayPool == NULL)
    return false;
  return resources->relaySlot < resources->relayPool->slotCount &&
         resources->relayPool->slots[resources->relaySlot].owner ==
             connection &&
         resources->relayPool->slots[resources->relaySlot].requestId != 0;
}

uint64_t flagcxNetRelayPoolId(struct sendNetResources *resources) {
  return resources != NULL && resources->relayPool != NULL
             ? resources->relayPool->id
             : 0;
}

void flagcxNetPoisonRelayPool(struct sendNetResources *resources) {
  if (resources != NULL && resources->relayPool != NULL)
    resources->relayPool->unsafe = true;
}

bool flagcxNetRelayPoolUnsafe(struct sendNetResources *resources) {
  return resources == NULL || resources->relayPool == NULL ||
         resources->relayPool->unsafe;
}

struct flagcxNetRelaySendState {
  bool counted;
  flagcxStream_t stream;
  flagcxEvent_t event;
  size_t offset;
  size_t chunkBytes;
  uint64_t requestId;
  uint64_t cancelDeadlineNs;
  flagcxResult_t terminalResult;
  uint32_t slot;
  uint8_t sendReleased;
  uint8_t cancelReleased;
  int phase; // 0: ready, 1: lease reply, 2: copy, 3: send reply,
             // 4: cancel send, 5: cancel reply
};

static uint64_t flagcxNextRelayRequestId = 0;

static uint64_t flagcxRelayMonotonicNs() {
  struct timespec now = {};
  if (clock_gettime(CLOCK_MONOTONIC, &now) != 0)
    return 0;
  return uint64_t(now.tv_sec) * 1000000000ULL + now.tv_nsec;
}

flagcxResult_t flagcxNetCleanupRelaySendOp(struct flagcxProxyOp *op) {
  if (op == NULL || op->relaySendState == NULL)
    return flagcxSuccess;
  auto *state = static_cast<flagcxNetRelaySendState *>(op->relaySendState);
  if (state->phase != 0)
    return flagcxInProgress;
  if (op->prepared) {
    const auto stream = state->stream;
    const auto event = state->event;
    const bool counted = state->counted;
    *state = flagcxNetRelaySendState{};
    state->stream = stream;
    state->event = event;
    state->counted = counted;
    return flagcxSuccess;
  }
  if (state->event != NULL) {
    flagcxResult_t result = deviceAdaptor->eventDestroy(state->event);
    if (result != flagcxSuccess)
      return result;
    state->event = NULL;
  }
  if (state->stream != NULL) {
    flagcxResult_t result = deviceAdaptor->streamDestroy(state->stream);
    if (result != flagcxSuccess)
      return result;
    state->stream = NULL;
  }
  if (state->counted && op->connection != NULL)
    __atomic_sub_fetch(&op->connection->relayActiveOps, 1, __ATOMIC_ACQ_REL);
  free(state);
  op->relaySendState = NULL;
  return flagcxSuccess;
}

flagcxResult_t flagcxNetCancelRelaySendOp(struct flagcxProxyOp *op) {
  if (op == NULL || op->relaySendState == NULL)
    return flagcxSuccess;
  auto *state = static_cast<flagcxNetRelaySendState *>(op->relaySendState);
  if (state->phase == 0)
    return flagcxNetCleanupRelaySendOp(op);
  auto *connector =
      &op->comm->channels[op->channelId].peers[op->root]->send[0].proxyConn;
  if (state->phase == 1 || state->phase == 3) {
    bool received = false;
    void *id = state->phase == 1 ? (void *)state : (void *)op;
    void *response =
        state->phase == 1 ? (void *)&state->slot : (void *)&state->sendReleased;
    flagcxResult_t result = flagcxPollProxyResponseWithStatus(
        op->comm, connector, response, id, &received);
    if (result == flagcxInProgress)
      return result;
    if (received && state->phase == 3 && state->sendReleased != 0)
      state->phase = 0;
    else if (received && state->phase == 1 && state->slot == UINT32_MAX)
      state->phase = 0;
    else
      state->phase = 4;
  }
  // The caller has already retired local copies. Do not post another copy or
  // send while cancelling a lease whose data path was never published.
  if (state->phase == 2 || state->phase == 6)
    state->phase = 4;
  if (state->phase == 4) {
    flagcxNetRelayCancelRequest request = {state->requestId};
    state->cancelReleased = 0;
    flagcxResult_t result = flagcxProxyCallAsync(
        op->comm, connector, flagcxProxyMsgCancelRelay, &request,
        sizeof(request), 1, &state->cancelReleased);
    if (result != flagcxSuccess)
      return result;
    state->phase = 5;
  }
  if (state->phase == 5) {
    bool received = false;
    flagcxResult_t result = flagcxPollProxyResponseWithStatus(
        op->comm, connector, &state->cancelReleased, &state->cancelReleased,
        &received);
    if (!received)
      return result;
    if (result != flagcxSuccess || state->cancelReleased == 0) {
      state->phase = 4;
      return result == flagcxSuccess ? flagcxInProgress : result;
    }
    // Cancel ACK is the existing protocol's proof that the relay is idle.
    flagcxProxyForgetResponse(op->comm, op);
    flagcxProxyForgetResponse(op->comm, state);
    state->phase = 0;
  }
  return flagcxNetCleanupRelaySendOp(op);
}

static flagcxResult_t flagcxNetProgressRelaySend(struct flagcxProxyOp *op) {
  if (op->comm == NULL || op->nbytes < 0 || flagcxNetChunkSize <= 0)
    return flagcxInvalidArgument;
  if (op->args.done)
    return flagcxSuccess;
  if (!op->args.semaphore->pollStart(op->args.opId, op->args.step))
    return flagcxSuccess;

  auto *state = static_cast<flagcxNetRelaySendState *>(op->relaySendState);
  if (op->nbytes == 0) {
    op->args.semaphore->subCounter(op->args.opId);
    op->args.done = 1;
    return flagcxSuccess;
  }
  if (state == NULL)
    return flagcxInternalError;

  if (state->phase == 0) {
    state->chunkBytes =
        std::min(static_cast<size_t>(flagcxNetChunkSize),
                 static_cast<size_t>(op->nbytes) - state->offset);
    state->requestId =
        __atomic_add_fetch(&flagcxNextRelayRequestId, 1, __ATOMIC_RELAXED);
    state->slot = UINT32_MAX;
    flagcxNetRelayLeaseRequest lease = {state->requestId};
    auto *connector =
        &op->comm->channels[op->channelId].peers[op->root]->send[0].proxyConn;
    // A partially written request can still reserve a slot on the relay.
    state->phase = 1;
    FLAGCXCHECK(flagcxProxyCallAsync(
        op->comm, connector, flagcxProxyMsgLeaseRelay, &lease, sizeof(lease),
        sizeof(state->slot), state));
  }

  if (state->phase == 1) {
    auto *connector =
        &op->comm->channels[op->channelId].peers[op->root]->send[0].proxyConn;
    bool responseReceived = false;
    flagcxResult_t result = flagcxPollProxyResponseWithStatus(
        op->comm, connector, &state->slot, state, &responseReceived);
    if (result == flagcxInProgress)
      return flagcxSuccess;
    if (!responseReceived || result != flagcxSuccess ||
        state->slot == UINT32_MAX ||
        flagcxNetRelaySlotOffset(state->slot) + state->chunkBytes >
            op->connection->relayBufferCapacity) {
      state->terminalResult =
          result == flagcxSuccess ? flagcxInternalError : result;
      state->phase = 4;
    } else {
      state->phase = 2;
    }
  }

  if (state->phase == 2) {
    op->args.copyUncertain = true;
    FLAGCXCHECK(deviceAdaptor->deviceMemcpy(
        static_cast<char *>(op->connection->relayBufferImport) +
            flagcxNetRelaySlotOffset(state->slot),
        reinterpret_cast<char *>(op->recvbuff) + state->offset,
        state->chunkBytes, flagcxMemcpyDeviceToDevice, state->stream, NULL));
    FLAGCXCHECK(flagcxProxyRecordCopy(&op->args, state->event, state->stream));
    state->phase = 6; // copy in flight
  }

  if (state->phase == 6) {
    int completed = 0;
    FLAGCXCHECK(flagcxTransportClassifyCompletion(
        deviceAdaptor->eventQuery(state->event), &completed));
    if (!completed)
      return flagcxSuccess;
    flagcxNetRelaySendRequest request = {};
    request.bytes = state->chunkBytes;
    request.requestId = state->requestId;
    request.slot = state->slot;
    request.generation = op->args.collTransport.generation;
    request.orderingKey = op->args.collTransport.orderingKey;
    request.sequence = state->offset / flagcxNetChunkSize;
    request.submitFlags = op->args.collTransport.submitFlags;
    auto *connector =
        &op->comm->channels[op->channelId].peers[op->root]->send[0].proxyConn;
    state->sendReleased = 0;
    // A failed socket write may already have delivered a complete request.
    // Treat ownership as uncertain before publishing any part of the frame.
    state->phase = 3;
    FLAGCXCHECK(flagcxProxyCallAsync(op->comm, connector,
                                     flagcxProxyMsgSendRecv, &request,
                                     sizeof(request), 1, op));
  }

  if (state->phase == 3) {
    auto *connector =
        &op->comm->channels[op->channelId].peers[op->root]->send[0].proxyConn;
    bool responseReceived = false;
    flagcxResult_t result = flagcxPollProxyResponseWithStatus(
        op->comm, connector, &state->sendReleased, op, &responseReceived);
    if (result == flagcxInProgress)
      return flagcxSuccess;
    if (!responseReceived) {
      state->terminalResult = result;
      state->phase = 4;
    } else if (state->sendReleased == 0) {
      // The relay replied, but did not certify that this slot is idle.
      return result == flagcxSuccess ? flagcxInternalError : result;
    } else if (result != flagcxSuccess) {
      state->phase = 0;
      return result;
    } else {
      __atomic_add_fetch(&op->comm->pxnRelayChunksCompleted, 1,
                         __ATOMIC_RELEASE);
      state->phase = 0;
      state->offset += state->chunkBytes;
      if (state->offset == static_cast<size_t>(op->nbytes)) {
        op->args.semaphore->subCounter(op->args.opId);
        op->args.done = 1;
      }
    }
  }
  if (state->phase == 4) {
    auto *connector =
        &op->comm->channels[op->channelId].peers[op->root]->send[0].proxyConn;
    flagcxNetRelayCancelRequest cancel = {state->requestId};
    state->cancelReleased = 0;
    if (flagcxProxyCallAsync(op->comm, connector, flagcxProxyMsgCancelRelay,
                             &cancel, sizeof(cancel), 1,
                             &state->cancelReleased) != flagcxSuccess) {
      // No reliable reply is possible. Retain the connection IPC mapping.
      state->phase = 3;
      return state->terminalResult;
    }
    const uint64_t now = flagcxRelayMonotonicNs();
    state->cancelDeadlineNs = now == 0 ? 0 : now + 30000000000ULL;
    state->phase = 5;
  }
  if (state->phase == 5) {
    auto *connector =
        &op->comm->channels[op->channelId].peers[op->root]->send[0].proxyConn;
    bool responseReceived = false;
    flagcxResult_t cancelResult = flagcxPollProxyResponseWithStatus(
        op->comm, connector, &state->cancelReleased, &state->cancelReleased,
        &responseReceived);
    if (cancelResult == flagcxInProgress && state->cancelDeadlineNs != 0 &&
        flagcxRelayMonotonicNs() < state->cancelDeadlineNs)
      return flagcxSuccess;
    if (responseReceived && cancelResult == flagcxSuccess &&
        state->cancelReleased != 0) {
      flagcxProxyForgetResponse(op->comm, op);
      state->phase = 0;
    } else {
      state->phase = 3;
    }
    return state->terminalResult;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxNetDevFromGuid(struct flagcxNetAdaptor *netAdaptor,
                                    uint64_t netGuid, int *netDev) {
  if (netAdaptor == NULL || netAdaptor->devices == NULL ||
      netAdaptor->getProperties == NULL || netDev == NULL || netGuid == 0)
    return flagcxInvalidArgument;

  int ndev = 0;
  FLAGCXCHECK(netAdaptor->devices(&ndev));
  if (ndev <= 0)
    return flagcxNotSupported;

  int found = -1;
  for (int dev = 0; dev < ndev; ++dev) {
    flagcxNetProperties_t props = {};
    FLAGCXCHECK(netAdaptor->getProperties(dev, &props));
    if (props.guid != netGuid)
      continue;
    if (found >= 0)
      return flagcxNotSupported;
    found = dev;
  }
  if (found < 0)
    return flagcxNotSupported;
  *netDev = found;
  return flagcxSuccess;
}

flagcxResult_t flagcxNetInitSendResources(struct flagcxNetAdaptor *netAdaptor,
                                          int netDev,
                                          struct sendNetResources *resources,
                                          bool relay) {
  if (netAdaptor == NULL || resources == NULL || netDev < 0 ||
      flagcxNetChunks > FLAGCX_NET_MAX_STEPS ||
      (relay && flagcxNetChunkSize <= 0))
    return flagcxInvalidArgument;

  resources->netDev = netDev;
  resources->netAdaptor = netAdaptor;
  FLAGCXCHECK(flagcxSetupCall(
      resources->commPtr ? resources->commPtr->rank : -1,
      resources->tpRemoteRank, resources->channelId, "send", "streamCreate",
      [&]() { return deviceAdaptor->streamCreate(&resources->cpStream); }));
  for (int s = 0; s < flagcxNetChunks; ++s)
    FLAGCXCHECK(flagcxSetupCall(
        resources->commPtr ? resources->commPtr->rank : -1,
        resources->tpRemoteRank, resources->channelId, "send", "eventCreate",
        [&]() {
          return deviceAdaptor->eventCreate(&resources->cpEvents[s],
                                            flagcxEventDisableTiming);
        }));

  resources->buffSizes[0] = flagcxNetBufferSize;
  if (relay) {
    if (resources->netAdaptor != getNetAdaptor(RDMA)) {
      flagcxNetProperties_t props = {};
      FLAGCXCHECK(resources->netAdaptor->getProperties(netDev, &props));
      resources->ptrSupport = props.ptrSupport;
      if ((resources->ptrSupport & FLAGCX_PTR_CUDA) == 0)
        return flagcxNotSupported;
    }
    // The service thread attaches this connection to its source-rank pool.
  } else if (resources->netAdaptor == getNetAdaptor(SOCKET)) {
    resources->buffers[0] = (char *)malloc(resources->buffSizes[0]);
    if (resources->buffers[0] == NULL)
      return flagcxSystemError;
  } else if (resources->netAdaptor == getNetAdaptor(RDMA)) {
    FLAGCXCHECK(flagcxSetupCall(
        resources->commPtr ? resources->commPtr->rank : -1,
        resources->tpRemoteRank, resources->channelId, "send", "gdrMemAlloc",
        [&]() {
          return deviceAdaptor->gdrMemAlloc((void **)&resources->buffers[0],
                                            resources->buffSizes[0], NULL);
        }));
  } else {
    flagcxNetProperties_t props = {};
    FLAGCXCHECK(resources->netAdaptor->getProperties(netDev, &props));
    resources->ptrSupport = props.ptrSupport;
    if (resources->ptrSupport & FLAGCX_PTR_CUDA) {
      FLAGCXCHECK(flagcxSetupCall(
          resources->commPtr ? resources->commPtr->rank : -1,
          resources->tpRemoteRank, resources->channelId, "send", "gdrMemAlloc",
          [&]() {
            return deviceAdaptor->gdrMemAlloc((void **)&resources->buffers[0],
                                              resources->buffSizes[0], NULL);
          }));
    } else {
      resources->buffers[0] = (char *)malloc(resources->buffSizes[0]);
      if (resources->buffers[0] == NULL)
        return flagcxSystemError;
    }
  }
  resources->useGdr = resources->netAdaptor != getNetAdaptor(SOCKET) &&
                      (resources->netAdaptor == getNetAdaptor(RDMA) ||
                       (resources->ptrSupport & FLAGCX_PTR_CUDA) != 0);
  return flagcxSuccess;
}

flagcxResult_t flagcxNetPrepareProxyOp(struct flagcxHeteroComm *comm,
                                       struct flagcxProxyOp *op, void *buffer,
                                       size_t size, int peer,
                                       flagcxDataType_t dtype) {
  (void)dtype;
  if (comm == NULL || op == NULL || op->connection == NULL)
    return flagcxInvalidArgument;

  op->args.chunkSize = flagcxNetChunkSize;
  op->args.chunkSteps = (size + flagcxNetChunkSize - 1) / flagcxNetChunkSize;
  op->args.sendStepMask = flagcxNetChunks - 1;
  const int srcRank = op->pattern == flagcxPatternRecv ? peer : comm->rank;
  const int dstRank = op->pattern == flagcxPatternRecv ? comm->rank : peer;
  const uint64_t orderingKey =
      flagcxCollProxyOrderingKey(op->channelId, srcRank, dstRank);
  const uint32_t submitFlags =
      op->channelId == 0 ? 0 : FLAGCX_NET_SUBMIT_INDEPENDENT;
  TRACE(FLAGCX_NET,
        "NET proxy rank=%d peer=%d channel=%d direction=%s buffer=%p "
        "bytes=%zu chunks=%d chunk_size=%lld ordering_key=%llu flags=0x%x",
        comm->rank, peer, op->channelId,
        op->pattern == flagcxPatternRecv ? "recv" : "send", buffer, size,
        op->args.chunkSteps, (long long)flagcxNetChunkSize,
        (unsigned long long)orderingKey, submitFlags);
  if (op->prepareMode == flagcxProxyPrepareMode::Invocation) {
    const uint64_t generation = __atomic_add_fetch(
        &op->connection->collGeneration, 1, __ATOMIC_RELAXED);
    FLAGCXCHECK(flagcxCollProxyTransportInit(
        &op->args.collTransport, (uint32_t)flagcxNetChunks, generation,
        orderingKey, submitFlags));
    op->args.collTransport.laneMask = &op->connection->collDataLaneMask;
  }
  flagcxConnector *peerConns[] = {
      op->pattern == flagcxPatternRecv
          ? comm->channels[op->channelId].peers[peer]->recv
          : comm->channels[op->channelId].peers[peer]->send};
  if (op->pattern == flagcxPatternSend &&
      !peerConns[0]->proxyConn.sameProcess) {
    // The NET registration belongs to the relay. The source writes into the
    // relay-owned persistent buffer and asks the relay to send that slot.
    op->args.regBufFlag = 0;
    op->args.regHandle = NULL;
    if (size != 0) {
      if (flagcxNetChunkSize <= 0)
        return flagcxInvalidArgument;
      if (op->connection->relayBufferImport == NULL ||
          op->connection->relayBufferCapacity <
              static_cast<size_t>(flagcxNetChunkSize))
        return flagcxInternalError;
      flagcxNetRelaySendState *state = NULL;
      flagcxCountGroupResource(flagcxResourceRelay);
      FLAGCXCHECK(flagcxCalloc(&state, 1));
      op->relaySendState = state;
      flagcxResult_t result = deviceAdaptor->streamCreate(&state->stream);
      if (result == flagcxSuccess)
        result =
            deviceAdaptor->eventCreate(&state->event, flagcxEventDisableTiming);
      if (result != flagcxSuccess) {
        flagcxNetCleanupRelaySendOp(op);
        return result;
      }
      __atomic_add_fetch(&op->connection->relayActiveOps, 1, __ATOMIC_ACQ_REL);
      state->counted = true;
    }
    return flagcxSuccess;
  }
  return flagcxNetRegisterBuffer(comm, buffer, size, peerConns, 1,
                                 &op->args.regBufFlag, &op->args.regHandle);
}

flagcxResult_t
flagcxNetProgressProxyOp(struct flagcxProxyConnection *connection,
                         struct flagcxProxyOp *op) {
  if (connection == NULL || op == NULL)
    return flagcxInvalidArgument;
  if (connection->send && connection->transportResources == NULL &&
      op->comm != NULL)
    return flagcxNetProgressRelaySend(op);
  if (connection->transportResources == NULL)
    return flagcxInvalidArgument;
  return connection->send
             ? flagcxProxySend(
                   (struct sendNetResources *)connection->transportResources,
                   op->recvbuff, op->nbytes, &op->args)
             : flagcxProxyRecv(
                   (struct recvNetResources *)connection->transportResources,
                   op->recvbuff, op->nbytes, &op->args);
}

flagcxResult_t
flagcxNetCleanupProxyConnection(struct flagcxProxyConnection *connection,
                                int cleanupPhase) {
  if (connection == NULL)
    return flagcxInvalidArgument;
  if (connection->transportResources == NULL ||
      cleanupPhase == flagcxTransportCleanupCloseImports)
    return flagcxSuccess;
  if (cleanupPhase != flagcxTransportCleanupReleaseResources)
    return flagcxInvalidArgument;
  flagcxResult_t result =
      connection->send
          ? flagcxSendProxyFree(
                (struct sendNetResources *)connection->transportResources)
          : flagcxRecvProxyFree(
                (struct recvNetResources *)connection->transportResources);
  if (result != flagcxSuccess)
    return result;
  free(connection->transportResources);
  connection->transportResources = NULL;
  return flagcxSuccess;
}

static pthread_mutex_t netLock = PTHREAD_MUTEX_INITIALIZER;
// Use adaptor system for all network types
struct flagcxNetAdaptor *flagcxNetAdaptors[3] = {nullptr, getNetAdaptor(RDMA),
                                                 getNetAdaptor(SOCKET)};
enum flagcxNetState flagcxNetStates[3] = {
    flagcxNetStateInit, flagcxNetStateInit, flagcxNetStateInit};

static bool flagcxNetCanUseDmaBuf(struct flagcxNetAdaptor *netAdaptor,
                                  const flagcxNetProperties_t *properties) {
  if (netAdaptor == NULL || properties == NULL)
    return false;
  // DMA-BUF is an alternate GDR route only when this process will actually
  // export device buffers through it. A property bit by itself is insufficient.
  const char *enabled = flagcxGetEnv("FLAGCX_DMABUF_ENABLE");
  if (netAdaptor != getNetAdaptor(RDMA) || enabled == NULL ||
      strcmp(enabled, "1") != 0 ||
      (properties->ptrSupport & FLAGCX_PTR_DMABUF) == 0 ||
      deviceAdaptor == NULL || deviceAdaptor->dmaSupport == NULL ||
      deviceAdaptor->getHandleForAddressRange == NULL)
    return false;
  bool supported = false;
  return deviceAdaptor->dmaSupport(&supported) == flagcxSuccess && supported;
}

bool flagcxNetCanUseDeviceMemory(struct flagcxNetAdaptor *netAdaptor,
                                 const flagcxNetProperties_t *properties) {
  return netAdaptor != NULL && properties != NULL &&
         ((properties->ptrSupport & FLAGCX_PTR_CUDA) != 0 ||
          flagcxNetCanUseDmaBuf(netAdaptor, properties));
}

flagcxResult_t flagcxGpuGdrSupport(struct flagcxHeteroComm *comm,
                                   int *gdrSupport) {
  if (comm == NULL || comm->netAdaptor == NULL || gdrSupport == NULL)
    return flagcxInvalidArgument;
  *gdrSupport = 0;
  if (deviceAdaptor == NULL || deviceAdaptor->gdrMemAlloc == NULL ||
      deviceAdaptor->gdrMemFree == NULL)
    return flagcxSuccess;

  // As in NCCL's registration fallback, one successful local registration
  // establishes a GPU-level capability. It does not authorize every GPU/NIC
  // pair; the selected connection still performs its own MR registration.
  void *gpuPtr = NULL;
  const flagcxResult_t allocResult =
      deviceAdaptor->gdrMemAlloc(&gpuPtr, 64 * 1024, NULL);
  if (allocResult != flagcxSuccess || gpuPtr == NULL) {
    if (gpuPtr != NULL)
      (void)deviceAdaptor->gdrMemFree(gpuPtr, NULL);
    return flagcxSuccess;
  }
  int ndev = 0;
  bool retainAllocation = false;
  if (comm->netAdaptor->devices(&ndev) == flagcxSuccess) {
    for (int dev = 0; dev < ndev; ++dev) {
      flagcxNetProperties_t props = {};
      if (comm->netAdaptor->getProperties(dev, &props) != flagcxSuccess ||
          !flagcxNetCanUseDeviceMemory(comm->netAdaptor, &props))
        continue;

      if (props.ptrSupport & FLAGCX_PTR_CUDA) {
        bool builtInIb = comm->netAdaptor == &flagcxNetIb;
#ifdef USE_IBUC
        builtInIb |= comm->netAdaptor == &flagcxNetIbuc;
#endif
        if (builtInIb) {
          bool registered = false;
          const int access =
              IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
              IBV_ACCESS_REMOTE_READ |
              (comm->netAdaptor == &flagcxNetIb ? IBV_ACCESS_REMOTE_ATOMIC : 0);
          if (flagcxIbProbeGpuMrSupport(dev, access, &registered) ==
                  flagcxSuccess &&
              registered) {
            *gdrSupport = 1;
            break;
          }
        }
#ifdef USE_ACCL_BAREX
        else if (comm->netAdaptor == &flagcxNetBarex &&
                 comm->netAdaptor->regMr != NULL &&
                 comm->netAdaptor->deregMr != NULL) {
          // BAREX owns a runtime-wide memory pool; its MR API needs no
          // connection. A failed deregistration can leave a provider reference,
          // so keep the small allocation alive rather than freeing it early.
          void *handle = NULL;
          const flagcxResult_t regResult = comm->netAdaptor->regMr(
              NULL, gpuPtr, 64 * 1024, FLAGCX_PTR_CUDA, 0, &handle);
          if (regResult != flagcxSuccess || handle == NULL) {
            retainAllocation = true;
            break;
          }
          if (comm->netAdaptor->deregMr(NULL, handle) != flagcxSuccess) {
            retainAllocation = true;
            break;
          }
          *gdrSupport = 1;
          break;
        }
#endif
      }
      if (flagcxNetCanUseDmaBuf(comm->netAdaptor, &props)) {
        int dmaBufFd = -1;
        if (deviceAdaptor->getHandleForAddressRange(
                &dmaBufFd, gpuPtr, 64 * 1024, 0) == flagcxSuccess &&
            dmaBufFd >= 0)
          *gdrSupport = 1;
        if (dmaBufFd >= 0)
          (void)close(dmaBufFd);
        if (*gdrSupport)
          break;
      }
    }
  }
  if (retainAllocation) {
    WARN("GPU GDR probe could not confirm MR cleanup; retaining probe buffer");
    *gdrSupport = 0;
  } else if (deviceAdaptor->gdrMemFree(gpuPtr, NULL) != flagcxSuccess) {
    *gdrSupport = 0;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxNetCheckDeviceVersion(struct flagcxHeteroComm *comm,
                                           struct flagcxNetAdaptor *net,
                                           int dev) {
  flagcxNetProperties_v1_t props;

  FLAGCXCHECK(net->getProperties(dev, (void *)&props));
  flagcxNetDeviceType type = props.netDeviceType;
  if (type)
    switch (type) {
      case FLAGCX_NET_DEVICE_UNPACK:
        if (props.netDeviceVersion == FLAGCX_NET_DEVICE_UNPACK_VERSION) {
          INFO(FLAGCX_INIT,
               "Using FLAGCX_NET_DEVICE_UNPACK net plugin version %d",
               props.netDeviceVersion);
          return flagcxSuccess;
        } else {
          WARN("FLAGCX_DEVICE_UNPACK plugin has incompatible version %d, this "
               "flagcx build is compatible with %d, not using it",
               props.netDeviceVersion, FLAGCX_NET_DEVICE_UNPACK_VERSION);
          return flagcxInternalError;
        }
      default:
        WARN("Unknown device code index");
        return flagcxInternalError;
    }

  INFO(FLAGCX_INIT, "Using non-device net plugin version %d",
       props.netDeviceVersion);
  return flagcxSuccess;
}

static flagcxResult_t netGetState(int i, enum flagcxNetState *state) {
  pthread_mutex_lock(&netLock);
  if (flagcxNetStates[i] == flagcxNetStateInit) {
    int ndev;
    if (flagcxNetAdaptors[i] == nullptr) {
      flagcxNetStates[i] = flagcxNetStateDisabled;
    } else if (flagcxNetAdaptors[i]->init() != flagcxSuccess) {
      flagcxNetStates[i] = flagcxNetStateDisabled;
    } else if (flagcxNetAdaptors[i]->devices(&ndev) != flagcxSuccess ||
               ndev <= 0) {
      flagcxNetStates[i] = flagcxNetStateDisabled;
    } else {
      flagcxNetStates[i] = flagcxNetStateEnabled;
    }
  }
  *state = flagcxNetStates[i];
  pthread_mutex_unlock(&netLock);
  return flagcxSuccess;
}

flagcxResult_t flagcxNetInit(struct flagcxHeteroComm *comm) {
  // Initialize main communication network
  const char *netName;
  bool ok = false;

  const char *forceSocketEnv = getenv("FLAGCX_FORCE_NET_SOCKET");
  bool forceSocket = (forceSocketEnv && atoi(forceSocketEnv) == 1);

  netName = comm->config.netName;

  if (!forceSocket) {
    // Load net plugin if FLAGCX_NET_ADAPTOR_PLUGIN is set.
    // This populates flagcxNetAdaptors[0] with the plugin.
    // Must be called before the selection loop below.
    if (!comm->netPluginHeld) {
      FLAGCXCHECK(flagcxNetAdaptorPluginInit(&comm->netPluginHeld));
    }
  }

  if (forceSocket) {
    // Force socket network usage
    for (int i = 2; i >= 0; i--) {
      if (flagcxNetAdaptors[i] == nullptr)
        continue;
      if (flagcxNetAdaptors[i] != getNetAdaptor(SOCKET))
        continue;
      enum flagcxNetState state;
      FLAGCXCHECK(netGetState(i, &state));
      if (state != flagcxNetStateEnabled)
        continue;
      if (netName && strcasecmp(netName, flagcxNetAdaptors[i]->name) != 0)
        continue;
      if (flagcxSuccess !=
          flagcxNetCheckDeviceVersion(comm, flagcxNetAdaptors[i], 0)) {
        continue;
      }

      comm->netAdaptor = flagcxNetAdaptors[i];
      ok = true;

      break;
    }
  } else {
    // Normal network selection order: plugin, build-selected RDMA adaptor,
    // then socket.
    for (int i = 0; i < 3; i++) {
      if (flagcxNetAdaptors[i] == nullptr)
        continue;
      enum flagcxNetState state;
      FLAGCXCHECK(netGetState(i, &state));
      if (state != flagcxNetStateEnabled)
        continue;
      if (netName && strcasecmp(netName, flagcxNetAdaptors[i]->name) != 0)
        continue;
      if (flagcxSuccess !=
          flagcxNetCheckDeviceVersion(comm, flagcxNetAdaptors[i], 0)) {
        continue;
      }

      comm->netAdaptor = flagcxNetAdaptors[i];
      ok = true;

      break;
    }
  }

  if (!ok) {
    WARN("Error: network %s not found.", netName ? netName : "");
    return flagcxInvalidUsage;
  }
  return flagcxSuccess;
}

// Emit a pair of before/after poll records on the first query of a chunk and
// once per second thereafter. A missing after record identifies a call that
// did not return without flooding TRACE on a healthy proxy loop.
static bool flagcxTraceNetSendPoll(flagcxProxyArgs *args, uint8_t stage,
                                   int chunk) {
  if (__atomic_load_n(&flagcxDebugLevel, __ATOMIC_ACQUIRE) < FLAGCX_LOG_TRACE ||
      (flagcxDebugMask & FLAGCX_NET) == 0)
    return false;
  const uint64_t now = flagcxRelayMonotonicNs();
  if (args->netSendTraceStage == stage && args->netSendTraceChunk == chunk &&
      (now == 0 || (now >= args->netSendTraceTimeNs &&
                    now - args->netSendTraceTimeNs < 1000000000ULL)))
    return false;
  args->netSendTraceStage = stage;
  args->netSendTraceChunk = chunk;
  args->netSendTraceTimeNs = now;
  return true;
}

flagcxResult_t flagcxProxySend(sendNetResources *resources, void *data,
                               size_t size, flagcxProxyArgs *args) {
  if (args->done) {
    return flagcxSuccess;
  }
  if (!args->semaphore->pollStart(args->opId, args->step)) {
    if (flagcxTraceNetSendPoll(args, 1, -1))
      TRACE(FLAGCX_NET,
            "NET proxy send rank=%d peer=%d channel=%d op_id=%d step=%d "
            "stage=wait-start stream=%p",
            resources->commPtr == NULL ? resources->tpRank
                                       : resources->commPtr->rank,
            resources->tpRemoteRank, resources->channelId, args->opId,
            args->step, resources->cpStream);
    return flagcxSuccess;
  }
  if (args->transmitted < args->chunkSteps) {
    int stepMask = args->sendStepMask;

    if (args->waitCopy < args->chunkSteps &&
        args->waitCopy - args->transmitted < flagcxNetChunks) {
      int step = args->waitCopy & stepMask;
      args->subs[step].stepSize =
          std::min(args->chunkSize, size - args->totalCopySize);
      if (!args->regBufFlag) {
        args->subs[step].stepBuff =
            resources->buffers[0] + (flagcxNetChunkSize * step);
        TRACE(FLAGCX_NET,
              "NET proxy send rank=%d peer=%d channel=%d op_id=%d "
              "stage=copy-enter chunk=%d slot=%d src=%p dst=%p bytes=%d "
              "stream=%p",
              resources->commPtr == NULL ? resources->tpRank
                                         : resources->commPtr->rank,
              resources->tpRemoteRank, resources->channelId, args->opId,
              args->waitCopy, step, (char *)data + args->totalCopySize,
              args->subs[step].stepBuff, args->subs[step].stepSize,
              resources->cpStream);
        args->copyUncertain = true;
        flagcxResult_t copyResult;
        if (resources->netAdaptor == getNetAdaptor(RDMA)) {
          copyResult = deviceAdaptor->deviceMemcpy(
              args->subs[step].stepBuff, (char *)data + args->totalCopySize,
              args->subs[step].stepSize, flagcxMemcpyDeviceToDevice,
              resources->cpStream, args->subs[step].copyArgs);
        } else if (resources->netAdaptor == getNetAdaptor(SOCKET)) {
          copyResult = deviceAdaptor->deviceMemcpy(
              args->subs[step].stepBuff, (char *)data + args->totalCopySize,
              args->subs[step].stepSize, flagcxMemcpyDeviceToHost,
              resources->cpStream, args->subs[step].copyArgs);
        } else {
          copyResult = deviceAdaptor->deviceMemcpy(
              args->subs[step].stepBuff, (char *)data + args->totalCopySize,
              args->subs[step].stepSize,
              (resources->ptrSupport & FLAGCX_PTR_CUDA)
                  ? flagcxMemcpyDeviceToDevice
                  : flagcxMemcpyDeviceToHost,
              resources->cpStream, args->subs[step].copyArgs);
        }
        TRACE(FLAGCX_NET,
              "NET proxy send rank=%d peer=%d channel=%d op_id=%d "
              "stage=copy-return chunk=%d slot=%d result=%d stream=%p",
              resources->commPtr == NULL ? resources->tpRank
                                         : resources->commPtr->rank,
              resources->tpRemoteRank, resources->channelId, args->opId,
              args->waitCopy, step, copyResult, resources->cpStream);
        FLAGCXCHECK(copyResult);
        TRACE(FLAGCX_NET,
              "NET proxy send rank=%d peer=%d channel=%d op_id=%d "
              "stage=event-record-enter chunk=%d slot=%d event=%p stream=%p",
              resources->commPtr == NULL ? resources->tpRank
                                         : resources->commPtr->rank,
              resources->tpRemoteRank, resources->channelId, args->opId,
              args->waitCopy, step, resources->cpEvents[step],
              resources->cpStream);
        flagcxResult_t recordResult = flagcxProxyRecordCopy(
            args, resources->cpEvents[step], resources->cpStream);
        TRACE(FLAGCX_NET,
              "NET proxy send rank=%d peer=%d channel=%d op_id=%d "
              "stage=event-record-return chunk=%d slot=%d result=%d",
              resources->commPtr == NULL ? resources->tpRank
                                         : resources->commPtr->rank,
              resources->tpRemoteRank, resources->channelId, args->opId,
              args->waitCopy, step, recordResult);
        FLAGCXCHECK(recordResult);
      } else {
        args->subs[step].stepBuff =
            (void *)((char *)data + (flagcxNetChunkSize * args->waitCopy));
      }
      args->totalCopySize += args->subs[step].stepSize;
      args->waitCopy++;
    }

    if (args->posted < args->waitCopy) {
      int step = args->posted & stepMask;
      int done = 0;
      if (!args->regBufFlag) {
        int completed = 0;
        const bool firstCompletion = args->copied == args->posted;
        const bool tracePoll =
            firstCompletion && flagcxTraceNetSendPoll(args, 2, args->posted);
        if (tracePoll)
          TRACE(FLAGCX_NET,
                "NET proxy send rank=%d peer=%d channel=%d op_id=%d "
                "stage=copy-query-enter chunk=%d slot=%d event=%p stream=%p",
                resources->commPtr == NULL ? resources->tpRank
                                           : resources->commPtr->rank,
                resources->tpRemoteRank, resources->channelId, args->opId,
                args->posted, step, resources->cpEvents[step],
                resources->cpStream);
        flagcxResult_t eventResult =
            deviceAdaptor->eventQuery(resources->cpEvents[step]);
        flagcxResult_t classified =
            flagcxTransportClassifyCompletion(eventResult, &completed);
        if (tracePoll || (completed && firstCompletion) ||
            classified != flagcxSuccess)
          TRACE(FLAGCX_NET,
                "NET proxy send rank=%d peer=%d channel=%d op_id=%d "
                "stage=copy-query-return chunk=%d slot=%d event=%p "
                "result=%d completed=%d",
                resources->commPtr == NULL ? resources->tpRank
                                           : resources->commPtr->rank,
                resources->tpRemoteRank, resources->channelId, args->opId,
                args->posted, step, resources->cpEvents[step], eventResult,
                completed);
        FLAGCXCHECK(classified);
        if (completed) {
          args->copied++;
          done = 1;
        }
      } else {
        done = 1;
      }
      if (done) {
        void *req = NULL;
        struct flagcxNetSubmitContext *submit = NULL;
        flagcxResult_t trackRes =
            flagcxCollProxyTrackNext(&args->collTransport, &submit);
        if (trackRes == flagcxInProgress) {
          if (flagcxTraceNetSendPoll(args, 3, args->posted))
            TRACE(FLAGCX_NET,
                  "NET proxy send rank=%d peer=%d channel=%d op_id=%d "
                  "stage=track-wait chunk=%d slot=%d",
                  resources->commPtr == NULL ? resources->tpRank
                                             : resources->commPtr->rank,
                  resources->tpRemoteRank, resources->channelId, args->opId,
                  args->posted, step);
          return flagcxSuccess;
        }
        FLAGCXCHECK(trackRes);
        flagcxResult_t sendRes;
        TRACE(FLAGCX_NET,
              "NET proxy send rank=%d peer=%d channel=%d op_id=%d "
              "stage=isend-enter chunk=%d slot=%d src=%p bytes=%d",
              resources->commPtr == NULL ? resources->tpRank
                                         : resources->commPtr->rank,
              resources->tpRemoteRank, resources->channelId, args->opId,
              args->posted, step, args->subs[step].stepBuff,
              args->subs[step].stepSize);
        {
          flagcxCollSubmitScope submitScope(submit);
          sendRes = resources->netAdaptor->isend(
              resources->netSendComm,
              args->subs[args->posted & stepMask].stepBuff,
              args->subs[args->posted & stepMask].stepSize, 0,
              args->regBufFlag ? args->regHandle : resources->mhandles[0], NULL,
              &req);
        }
        TRACE(FLAGCX_NET,
              "NET proxy send rank=%d peer=%d channel=%d op_id=%d "
              "stage=isend-return chunk=%d slot=%d result=%d req=%p",
              resources->commPtr == NULL ? resources->tpRank
                                         : resources->commPtr->rank,
              resources->tpRemoteRank, resources->channelId, args->opId,
              args->posted, step, sendRes, req);
        if (sendRes != flagcxSuccess && sendRes != flagcxInProgress) {
          if (req != NULL)
            args->subs[step].requests[0] = req;
          else
            FLAGCXCHECK(flagcxCollProxyCancel(&args->collTransport, submit));
          return sendRes;
        }
        if (req) {
          args->subs[args->posted++ & stepMask].requests[0] = req;
        } else {
          FLAGCXCHECK(flagcxCollProxyCancel(&args->collTransport, submit));
        }
      }
    }

    if (args->transmitted < args->posted) {
      // Poll every accepted request. CQEs from different physical QPs may be
      // observed in any order; the scoreboard retires only a contiguous
      // sequence prefix.
      bool tracedOutstanding = false;
      for (int sequence = args->transmitted; sequence < args->posted;
           ++sequence) {
        int slot = sequence & stepMask;
        void *req = args->subs[slot].requests[0];
        if (req == NULL)
          continue;
        int done = 0, sizes = 0;
        const bool tracePoll =
            !tracedOutstanding && flagcxTraceNetSendPoll(args, 4, sequence);
        tracedOutstanding = true;
        if (tracePoll)
          TRACE(FLAGCX_NET,
                "NET proxy send rank=%d peer=%d channel=%d op_id=%d "
                "stage=cq-test-enter chunk=%d slot=%d req=%p",
                resources->commPtr == NULL ? resources->tpRank
                                           : resources->commPtr->rank,
                resources->tpRemoteRank, resources->channelId, args->opId,
                sequence, slot, req);
        flagcxResult_t testRes =
            resources->netAdaptor->test(req, &done, &sizes);
        if (tracePoll || done ||
            (testRes != flagcxSuccess && testRes != flagcxInProgress))
          TRACE(FLAGCX_NET,
                "NET proxy send rank=%d peer=%d channel=%d op_id=%d "
                "stage=cq-test-return chunk=%d slot=%d req=%p result=%d "
                "done=%d bytes=%d",
                resources->commPtr == NULL ? resources->tpRank
                                           : resources->commPtr->rank,
                resources->tpRemoteRank, resources->channelId, args->opId,
                sequence, slot, req, testRes, done, sizes);
        if (done)
          args->subs[slot].requests[0] = NULL;
        if (testRes != flagcxSuccess && testRes != flagcxInProgress)
          return testRes;
        if (done) {
          args->subs[slot].requests[0] = NULL;
          uint32_t advanced = 0;
          FLAGCXCHECK(flagcxCollProxyComplete(
              &args->collTransport,
              &args->collTransport.contexts[(args->sequenceBase + sequence) %
                                            args->collTransport.capacity],
              flagcxSuccess, &advanced));
          args->transmitted += advanced;
          TRACE(FLAGCX_NET,
                "NET proxy send rank=%d peer=%d channel=%d op_id=%d "
                "stage=scoreboard chunk=%d slot=%d advanced=%u transmitted=%d",
                resources->commPtr == NULL ? resources->tpRank
                                           : resources->commPtr->rank,
                resources->tpRemoteRank, resources->channelId, args->opId,
                sequence, slot, advanced, args->transmitted);
        }
      }
    }
  } else {
    if (args->done != 1) {
      TRACE(FLAGCX_NET,
            "NET proxy send rank=%d peer=%d channel=%d op_id=%d "
            "stage=complete transmitted=%d chunk_steps=%d",
            resources->commPtr == NULL ? resources->tpRank
                                       : resources->commPtr->rank,
            resources->tpRemoteRank, resources->channelId, args->opId,
            args->transmitted, args->chunkSteps);
      args->semaphore->subCounter(args->opId);
      args->done = 1;
    }
  }
  return flagcxSuccess;
}

// Log receive progress at stage changes and at most once per second while a
// stage remains pending. This keeps TRACE useful for a stalled proxy loop.
static void flagcxTraceNetRecv(recvNetResources *resources,
                               flagcxProxyArgs *args, uint8_t stageId,
                               const char *stage, void *request,
                               flagcxResult_t result, int done,
                               int advanced = -1, const void *source = NULL,
                               const void *destination = NULL,
                               size_t bytes = 0) {
  if (__atomic_load_n(&flagcxDebugLevel, __ATOMIC_ACQUIRE) < FLAGCX_LOG_TRACE ||
      (flagcxDebugMask & FLAGCX_NET) == 0)
    return;
  const uint64_t now = flagcxRelayMonotonicNs();
  if (args->netRecvTraceStage == stageId && now != 0 &&
      now - args->netRecvTraceTimeNs < 1000000000ULL)
    return;
  args->netRecvTraceStage = stageId;
  args->netRecvTraceTimeNs = now;
  const int chunk = stageId == 9 || stageId == 10 ? args->waitCopy
                    : stageId == 11 || stageId == 12 || stageId == 16
                        ? args->copied
                        : -1;
  const int slot = chunk < 0 ? -1 : chunk & args->sendStepMask;
  TRACE(FLAGCX_NET,
        "NET proxy recv rank=%d peer=%d channel=%d op_id=%d step=%d "
        "stage=%s chunk=%d slot=%d req=%p result=%d done=%d "
        "advanced=%d posted=%d post_flush=%d wait_copy=%d copied=%d "
        "chunk_steps=%d reg_buf=%d "
        "src=%p dst=%p bytes=%zu cp_stream=%p",
        resources->commPtr == NULL ? resources->tpRank
                                   : resources->commPtr->rank,
        resources->tpRemoteRank, resources->channelId, args->opId, args->step,
        stage, chunk, slot, request, result, done, advanced, args->posted,
        args->postFlush, args->waitCopy, args->copied, args->chunkSteps,
        args->regBufFlag, const_cast<void *>(source),
        const_cast<void *>(destination), bytes, resources->cpStream);
}

flagcxResult_t flagcxProxyRecv(recvNetResources *resources, void *data,
                               size_t size, flagcxProxyArgs *args) {
  if (args->done) {
    return flagcxSuccess;
  }
  if (!args->semaphore->pollStart(args->opId, args->step)) {
    flagcxTraceNetRecv(resources, args, 1, "wait-start", NULL, flagcxInProgress,
                       0);
    return flagcxSuccess;
  }
  if (args->copied < args->chunkSteps) {
    int stepMask = args->sendStepMask;
    if (args->posted < args->chunkSteps &&
        args->posted - args->copied < flagcxNetChunks) {
      int tags[8] = {0};
      void *req = NULL;
      const int sequence = args->posted;
      const int slot = sequence & stepMask;
      args->subs[slot].stepSize =
          std::min(args->chunkSize, size - args->totalPostSize);
      if (!args->regBufFlag) {
        args->subs[slot].stepBuff =
            resources->buffers[0] + flagcxNetChunkSize * slot;
      } else {
        args->subs[slot].stepBuff =
            (void *)((char *)data + flagcxNetChunkSize * args->posted);
      }
      struct flagcxNetSubmitContext *submit = NULL;
      flagcxResult_t trackRes =
          flagcxCollProxyTrackNext(&args->collTransport, &submit);
      if (trackRes == flagcxInProgress)
        return flagcxSuccess;
      FLAGCXCHECK(trackRes);
      flagcxResult_t recvRes;
      {
        flagcxCollSubmitScope submitScope(submit);
        recvRes = resources->netAdaptor->irecv(
            resources->netRecvComm, 1, &args->subs[slot].stepBuff,
            (size_t *)&args->subs[slot].stepSize, tags,
            args->regBufFlag ? &args->regHandle : resources->mhandles, NULL,
            &req);
      }
      if (recvRes != flagcxSuccess && recvRes != flagcxInProgress) {
        if (req != NULL)
          args->subs[slot].requests[0] = req;
        else
          FLAGCXCHECK(flagcxCollProxyCancel(&args->collTransport, submit));
        return recvRes;
      }
      if (req) {
        args->netCompleted[slot] = 0;
        args->subs[slot].requests[0] = req;
        args->totalPostSize += args->subs[slot].stepSize;
        args->posted++;
        flagcxTraceNetRecv(resources, args, 2, "recv-post", req, recvRes, 0);
        return flagcxSuccess;
      }
      FLAGCXCHECK(flagcxCollProxyCancel(&args->collTransport, submit));
    }

    // Receive CQEs are independent. Record every observed completion, then
    // let the flush/copy pipeline consume the contiguous prefix.
    for (int sequence = args->postFlush; sequence < args->posted; ++sequence) {
      int slot = sequence & stepMask;
      if (args->netCompleted[slot])
        continue;
      void *req = args->subs[slot].requests[0];
      int done = 0, sizes = 0;
      flagcxResult_t testRes = resources->netAdaptor->test(req, &done, &sizes);
      flagcxTraceNetRecv(resources, args, done ? 4 : 3,
                         done ? "recv-done" : "recv-wait", req, testRes, done);
      if (done)
        args->subs[slot].requests[0] = NULL;
      if (testRes != flagcxSuccess && testRes != flagcxInProgress)
        return testRes;
      if (done) {
        args->netCompleted[slot] = 1;
        args->subs[slot].requests[0] = NULL;
      }
    }

    if (args->postFlush < args->posted) {
      int step = args->postFlush & stepMask;
      if (args->netCompleted[step]) {
        if (resources->netAdaptor == getNetAdaptor(RDMA)) {
          bool flushRequired = false;
          FLAGCXCHECK(flagcxGetCollectiveWriteVisibilityPolicy(resources,
                                                               &flushRequired));
          if (!flushRequired) {
            args->subs[args->postFlush++ & stepMask].requests[0] = (void *)0x1;
            flagcxTraceNetRecv(resources, args, 5, "flush-skip", NULL,
                               flagcxSuccess, 1);
            return flagcxSuccess;
          }
          void *req = NULL;
          flagcxResult_t flushRes = resources->netAdaptor->iflush(
              resources->netRecvComm, 1,
              &args->subs[args->postFlush & stepMask].stepBuff,
              &args->subs[args->postFlush & stepMask].stepSize,
              args->regBufFlag ? &args->regHandle : resources->mhandles, &req);
          if (flushRes != flagcxSuccess && flushRes != flagcxInProgress) {
            args->subs[args->postFlush & stepMask].requests[0] = req;
            return flushRes;
          }
          if (req) {
            args->subs[args->postFlush++ & stepMask].requests[0] = req;
          } else if (flushRes == flagcxSuccess) {
            // Providers may complete a real flush synchronously. Advance the
            // pipeline instead of retrying the same completed step forever.
            args->subs[args->postFlush++ & stepMask].requests[0] = (void *)0x1;
          }
          flagcxTraceNetRecv(resources, args, 6, "flush-post", req, flushRes,
                             req == NULL && flushRes == flagcxSuccess);
        } else if (resources->netAdaptor == getNetAdaptor(SOCKET)) {
          args->subs[args->postFlush++ & stepMask].requests[0] = (void *)0x1;
          flagcxTraceNetRecv(resources, args, 5, "flush-skip", NULL,
                             flagcxSuccess, 1);
        } else {
          if (resources->ptrSupport & FLAGCX_PTR_CUDA) {
            // RDMA-style: flush
            bool flushRequired = false;
            FLAGCXCHECK(flagcxGetCollectiveWriteVisibilityPolicy(
                resources, &flushRequired));
            if (!flushRequired) {
              args->subs[args->postFlush++ & stepMask].requests[0] =
                  (void *)0x1;
              flagcxTraceNetRecv(resources, args, 5, "flush-skip", NULL,
                                 flagcxSuccess, 1);
              return flagcxSuccess;
            }
            void *req = NULL;
            flagcxResult_t flushRes = resources->netAdaptor->iflush(
                resources->netRecvComm, 1,
                &args->subs[args->postFlush & stepMask].stepBuff,
                &args->subs[args->postFlush & stepMask].stepSize,
                args->regBufFlag ? &args->regHandle : resources->mhandles,
                &req);
            if (flushRes != flagcxSuccess && flushRes != flagcxInProgress) {
              args->subs[args->postFlush & stepMask].requests[0] = req;
              return flushRes;
            }
            if (req) {
              args->subs[args->postFlush++ & stepMask].requests[0] = req;
            } else if (flushRes == flagcxSuccess) {
              args->subs[args->postFlush++ & stepMask].requests[0] =
                  (void *)0x1;
            }
            flagcxTraceNetRecv(resources, args, 6, "flush-post", req, flushRes,
                               req == NULL && flushRes == flagcxSuccess);
          } else {
            // Host-only: skip flush
            args->subs[args->postFlush++ & stepMask].requests[0] = (void *)0x1;
            flagcxTraceNetRecv(resources, args, 5, "flush-skip", NULL,
                               flagcxSuccess, 1);
          }
        }
        return flagcxSuccess;
      }
    }

    if (args->waitCopy < args->postFlush) {
      int step = args->waitCopy & stepMask;
      void *req = args->subs[step].requests[0];
      int done = 0, sizes;
      if (req == (void *)0x1) {
        done = 1;
        sizes = 0;
      } else {
        if (args->netRecvFlushTestChunk != args->waitCopy + 1) {
          args->netRecvFlushTestChunk = args->waitCopy + 1;
          flagcxTraceNetRecv(resources, args, 15, "flush-test-enter", req,
                             flagcxInProgress, 0);
        }
        flagcxResult_t testRes =
            resources->netAdaptor->test(req, &done, &sizes);
        flagcxTraceNetRecv(resources, args, done ? 8 : 7,
                           done ? "flush-done" : "flush-wait", req, testRes,
                           done);
        if (done)
          args->subs[step].requests[0] = NULL;
        if (testRes != flagcxSuccess && testRes != flagcxInProgress)
          return testRes;
      }
      if (done) {
        args->subs[step].requests[0] = NULL;
        if (!args->regBufFlag) {
          flagcxTraceNetRecv(resources, args, 9, "copy-submit", req,
                             flagcxInProgress, 0, -1, args->subs[step].stepBuff,
                             (char *)data + args->totalCopySize,
                             args->subs[step].stepSize);
          flagcxMemcpyType_t copyType =
              resources->netAdaptor == getNetAdaptor(RDMA) ||
                      (resources->netAdaptor != getNetAdaptor(SOCKET) &&
                       (resources->ptrSupport & FLAGCX_PTR_CUDA))
                  ? flagcxMemcpyDeviceToDevice
                  : flagcxMemcpyHostToDevice;
          TRACE(FLAGCX_NET,
                "NET proxy recv rank=%d peer=%d channel=%d op_id=%d "
                "stage=copy-enter chunk=%d slot=%d src=%p dst=%p bytes=%d "
                "stream=%p",
                resources->commPtr == NULL ? resources->tpRank
                                           : resources->commPtr->rank,
                resources->tpRemoteRank, resources->channelId, args->opId,
                args->waitCopy, step, args->subs[step].stepBuff,
                (char *)data + args->totalCopySize, args->subs[step].stepSize,
                resources->cpStream);
          args->copyUncertain = true;
          flagcxResult_t copyResult = deviceAdaptor->deviceMemcpy(
              (char *)data + args->totalCopySize, args->subs[step].stepBuff,
              args->subs[step].stepSize, copyType, resources->cpStream,
              args->subs[step].copyArgs);
          TRACE(FLAGCX_NET,
                "NET proxy recv rank=%d peer=%d channel=%d op_id=%d "
                "stage=copy-return chunk=%d slot=%d result=%d",
                resources->commPtr == NULL ? resources->tpRank
                                           : resources->commPtr->rank,
                resources->tpRemoteRank, resources->channelId, args->opId,
                args->waitCopy, step, copyResult);
          FLAGCXCHECK(copyResult);
          TRACE(FLAGCX_NET,
                "NET proxy recv rank=%d peer=%d channel=%d op_id=%d "
                "stage=event-record-enter chunk=%d slot=%d event=%p "
                "stream=%p",
                resources->commPtr == NULL ? resources->tpRank
                                           : resources->commPtr->rank,
                resources->tpRemoteRank, resources->channelId, args->opId,
                args->waitCopy, step, resources->cpEvents[step],
                resources->cpStream);
          flagcxResult_t recordResult = flagcxProxyRecordCopy(
              args, resources->cpEvents[step], resources->cpStream);
          TRACE(FLAGCX_NET,
                "NET proxy recv rank=%d peer=%d channel=%d op_id=%d "
                "stage=event-record-return chunk=%d slot=%d result=%d",
                resources->commPtr == NULL ? resources->tpRank
                                           : resources->commPtr->rank,
                resources->tpRemoteRank, resources->channelId, args->opId,
                args->waitCopy, step, recordResult);
          FLAGCXCHECK(recordResult);
          flagcxTraceNetRecv(
              resources, args, 10, "copy-recorded", resources->cpEvents[step],
              flagcxSuccess, 0, -1, args->subs[step].stepBuff,
              (char *)data + args->totalCopySize, args->subs[step].stepSize);
        }
        args->totalCopySize += args->subs[step].stepSize;
        args->waitCopy++;
        return flagcxSuccess;
      }
    }

    if (args->copied < args->waitCopy) {
      int step = args->copied & stepMask;
      if (!args->regBufFlag) {
        int completed = 0;
        bool traceQuery = false;
        if (__atomic_load_n(&flagcxDebugLevel, __ATOMIC_ACQUIRE) >=
                FLAGCX_LOG_TRACE &&
            (flagcxDebugMask & FLAGCX_NET) != 0) {
          const uint64_t now = flagcxRelayMonotonicNs();
          traceQuery = args->netRecvEventQueryChunk != args->copied + 1 ||
                       (now != 0 && now >= args->netRecvEventQueryTimeNs &&
                        now - args->netRecvEventQueryTimeNs >= 1000000000ULL);
          if (traceQuery)
            args->netRecvEventQueryTimeNs = now;
        }
        if (traceQuery) {
          args->netRecvEventQueryChunk = args->copied + 1;
          TRACE(FLAGCX_NET,
                "NET proxy recv rank=%d peer=%d channel=%d op_id=%d "
                "stage=event-query-enter chunk=%d slot=%d event=%p stream=%p",
                resources->commPtr == NULL ? resources->tpRank
                                           : resources->commPtr->rank,
                resources->tpRemoteRank, resources->channelId, args->opId,
                args->copied, step, resources->cpEvents[step],
                resources->cpStream);
        }
        flagcxResult_t eventResult =
            deviceAdaptor->eventQuery(resources->cpEvents[step]);
        flagcxResult_t classified =
            flagcxTransportClassifyCompletion(eventResult, &completed);
        if (traceQuery || completed || classified != flagcxSuccess)
          TRACE(FLAGCX_NET,
                "NET proxy recv rank=%d peer=%d channel=%d op_id=%d "
                "stage=event-query-return chunk=%d slot=%d result=%d "
                "completed=%d",
                resources->commPtr == NULL ? resources->tpRank
                                           : resources->commPtr->rank,
                resources->tpRemoteRank, resources->channelId, args->opId,
                args->copied, step, eventResult, completed);
        if (!completed || args->netRecvCopyDoneChunk != args->copied + 1) {
          flagcxTraceNetRecv(resources, args, completed ? 12 : 11,
                             completed ? "copy-done" : "copy-wait",
                             resources->cpEvents[step], eventResult, completed);
          if (completed)
            args->netRecvCopyDoneChunk = args->copied + 1;
        }
        FLAGCXCHECK(classified);
        if (completed) {
          uint32_t advanced = 0;
          FLAGCXCHECK(flagcxCollProxyComplete(
              &args->collTransport,
              &args->collTransport
                   .contexts[args->copied % args->collTransport.capacity],
              flagcxSuccess, &advanced));
          args->copied += advanced;
          flagcxTraceNetRecv(resources, args, 13, "scoreboard", NULL,
                             flagcxSuccess, 1, advanced);
        }
      } else {
        uint32_t advanced = 0;
        FLAGCXCHECK(flagcxCollProxyComplete(
            &args->collTransport,
            &args->collTransport
                 .contexts[args->copied % args->collTransport.capacity],
            flagcxSuccess, &advanced));
        args->copied += advanced;
        flagcxTraceNetRecv(resources, args, 13, "scoreboard", NULL,
                           flagcxSuccess, 1, advanced);
      }
    }
  } else {
    if (args->done != 1) {
      flagcxTraceNetRecv(resources, args, 14, "complete", NULL, flagcxSuccess,
                         1);
      args->semaphore->subCounter(args->opId);
      args->done = 1;
    }
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxSendProxyFree(sendNetResources *resources) {
  if (resources == NULL)
    return flagcxSuccess;
  // The existing release ACK and outstanding-slot checks remain the authority
  // for releasing the relay allocation. Keep the descriptor while pending.
  if (resources->relayPool != NULL) {
    if (!resources->relaySourceReleased)
      return flagcxInProgress;
    for (uint32_t i = 0; i < resources->relayPool->slotCount; ++i)
      if (resources->relayPool->slots[i].requestId != 0)
        return flagcxInProgress;
  }
  flagcxResult_t result;
  for (int s = 0; s < FLAGCX_NET_MAX_STEPS; ++s) {
    if (resources->cpEvents[s] == NULL)
      continue;
    result = deviceAdaptor->eventDestroy(resources->cpEvents[s]);
    if (result != flagcxSuccess)
      return result;
    resources->cpEvents[s] = NULL;
  }
  if (resources->cpStream != NULL) {
    result = deviceAdaptor->streamDestroy(resources->cpStream);
    if (result != flagcxSuccess)
      return result;
    resources->cpStream = NULL;
  }
  if (resources->mhandles[0] != NULL) {
    if (resources->netSendComm == NULL)
      return flagcxInternalError;
    result = resources->netAdaptor->deregMr(resources->netSendComm,
                                            resources->mhandles[0]);
    if (result != flagcxSuccess)
      return result;
    resources->mhandles[0] = NULL;
  }
  if (resources->netSendComm != NULL) {
    result = resources->netAdaptor->closeSend(resources->netSendComm);
    if (result != flagcxSuccess)
      return result;
    resources->netSendComm = NULL;
  }
  if (resources->relayPool != NULL) {
    flagcxNetRelayPool *pool = resources->relayPool;
    if (pool->refs == 0)
      return flagcxInternalError;
    if (pool->refs == 1) {
      result = deviceAdaptor->gdrMemFree(pool->base, NULL);
      if (result != flagcxSuccess)
        return result;
      pool->base = NULL;
      flagcxNetRelayPool **link = &pool->owner->relayPools;
      while (*link != NULL && *link != pool)
        link = &(*link)->next;
      if (*link == pool)
        *link = pool->next;
      free(pool->slots);
      free(pool);
    } else {
      --pool->refs;
    }
    resources->relayPool = NULL;
    resources->relayExportBuffer = NULL;
    resources->buffers[0] = NULL;
  } else if (resources->buffers[0] != NULL) {
    if (resources->netAdaptor == getNetAdaptor(SOCKET) ||
        (resources->netAdaptor != getNetAdaptor(RDMA) &&
         !(resources->ptrSupport & FLAGCX_PTR_CUDA))) {
      free(resources->buffers[0]);
    } else {
      result = deviceAdaptor->gdrMemFree(resources->buffers[0], NULL);
      if (result != flagcxSuccess)
        return result;
    }
    resources->buffers[0] = NULL;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxRecvProxyFree(recvNetResources *resources) {
  if (resources == NULL)
    return flagcxSuccess;
  flagcxResult_t result;
  for (int s = 0; s < FLAGCX_NET_MAX_STEPS; ++s) {
    if (resources->cpEvents[s] == NULL)
      continue;
    result = deviceAdaptor->eventDestroy(resources->cpEvents[s]);
    if (result != flagcxSuccess)
      return result;
    resources->cpEvents[s] = NULL;
  }
  if (resources->cpStream != NULL) {
    result = deviceAdaptor->streamDestroy(resources->cpStream);
    if (result != flagcxSuccess)
      return result;
    resources->cpStream = NULL;
  }
  if (resources->mhandles[0] != NULL) {
    if (resources->netRecvComm == NULL)
      return flagcxInternalError;
    result = resources->netAdaptor->deregMr(resources->netRecvComm,
                                            resources->mhandles[0]);
    if (result != flagcxSuccess)
      return result;
    resources->mhandles[0] = NULL;
  }
  if (resources->netRecvComm != NULL) {
    result = resources->netAdaptor->closeRecv(resources->netRecvComm);
    if (result != flagcxSuccess)
      return result;
    resources->netRecvComm = NULL;
  }
  if (resources->netListenComm != NULL) {
    result = resources->netAdaptor->closeListen(resources->netListenComm);
    if (result != flagcxSuccess)
      return result;
    resources->netListenComm = NULL;
  }
  if (resources->buffers[0] != NULL) {
    if (resources->netAdaptor == getNetAdaptor(SOCKET) ||
        (resources->netAdaptor != getNetAdaptor(RDMA) &&
         !(resources->ptrSupport & FLAGCX_PTR_CUDA))) {
      free(resources->buffers[0]);
    } else {
      result = deviceAdaptor->gdrMemFree(resources->buffers[0], NULL);
      if (result != flagcxSuccess)
        return result;
    }
    resources->buffers[0] = NULL;
  }
  return flagcxSuccess;
}

static flagcxResult_t netRegisterBuffer(flagcxHeteroComm *comm,
                                        const void *userbuff, size_t buffSize,
                                        struct flagcxConnector **peerConns,
                                        int nPeers, flagcxRegItem *regRecord,
                                        int *outRegBufFlag, void **outHandle) {
  *outRegBufFlag = 0;
  if (regRecord) {
    for (int p = 0; p < nPeers; ++p) {
      struct flagcxConnector *peerConn = peerConns[p];
      struct flagcxProxyConnector *peerProxyConn = NULL;
      bool found = false;
      if (peerConn == NULL)
        continue;
      peerProxyConn = &peerConn->proxyConn;
      void *cached = globalRegPool.getNetHandle(regRecord, comm, peerProxyConn);
      if (cached != NULL) {
        found = true;
        outHandle[p] = cached;
        *outRegBufFlag = 1;
      }
      if (!found) {
        struct netRegInfo info = {regRecord->beginAddr,
                                  regRecord->endAddr - regRecord->beginAddr};
        void *handle = NULL;
        flagcxResult_t result =
            globalRegPool.reserveNetHandle(regRecord, comm, peerProxyConn);
        if (result != flagcxSuccess)
          return result;
        bool responseReceived = false;
        flagcxCountGroupResource(flagcxResourceRegistration);
        result =
            flagcxProxyCallBlocking(comm, peerProxyConn, flagcxProxyMsgRegister,
                                    &info, sizeof(struct netRegInfo), &handle,
                                    sizeof(void *), &responseReceived);
        FLAGCXCHECK(globalRegPool.addNetHandle(
            comm, regRecord, handle, peerProxyConn,
            responseReceived || result == flagcxSuccess,
            result == flagcxSuccess));
        if (result != flagcxSuccess)
          return result;
        if (handle) {
          outHandle[p] = handle;
          *outRegBufFlag = 1;
          INFO(FLAGCX_REG,
               "rank %d - NET register userbuff %p (handle %p), buffSize %ld",
               comm->rank, userbuff, handle, buffSize);
        } else {
          INFO(FLAGCX_REG,
               "rank %d failed to NET register userbuff %p buffSize %ld",
               comm->rank, userbuff, buffSize);
        }
      }
    }
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxNetRegisterBuffer(flagcxHeteroComm *comm,
                                       const void *userbuff, size_t buffSize,
                                       struct flagcxConnector **peerConns,
                                       int nPeers, int *outRegBufFlag,
                                       void **outHandle) {
  TRACE(FLAGCX_REG, "comm = %p, userbuff = %p, buffSize = %ld, nPeers = %d",
        comm, userbuff, buffSize, nPeers);
  *outRegBufFlag = 0;
  if (comm && userbuff && buffSize > 0 && nPeers > 0) {
    flagcxRegItem *reg = globalRegPool.acquireItem(
        reinterpret_cast<void *>(comm), const_cast<void *>(userbuff));
    if (reg != NULL) {
      flagcxResult_t result =
          netRegisterBuffer(comm, userbuff, buffSize, peerConns, nPeers, reg,
                            outRegBufFlag, outHandle);
      globalRegPool.releaseItem(reg);
      if (result != flagcxSuccess)
        return result;
    }
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxNetDeregisterBuffer(void *comm,
                                         struct flagcxProxyConnector *proxyConn,
                                         void *handle) {
  INFO(FLAGCX_REG, "rank %d - deregister net buffer handle %p",
       reinterpret_cast<flagcxHeteroComm *>(comm)->rank, handle);
  return flagcxProxyCallBlocking(reinterpret_cast<flagcxHeteroComm *>(comm),
                                 proxyConn, flagcxProxyMsgDeregister, &handle,
                                 sizeof(void *), NULL, 0);
}
