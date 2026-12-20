#include "gloo_adaptor.h"
#include <algorithm>
#include <exception>
#include <memory>

#ifdef USE_GLOO_ADAPTOR
#include "group_runner.h"

FLAGCX_PARAM(GlooIbDisable, "GLOO_IB_DISABLE", 0);

static int groupDepth = 0;
// Borrow each posting owner through the outermost close, including retries.
static std::vector<flagcxInnerComm_t> groupParticipants;
static constexpr std::chrono::milliseconds flagcxGlooDefaultTimeout =
    std::chrono::seconds(10000);
// TODO: unsupported
flagcxResult_t glooAdaptorGetVersion(int *version) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t glooAdaptorGetUniqueId(flagcxInnerUniqueId_t *uniqueId) {
  return flagcxNotSupported;
}

static flagcxResult_t glooReleaseStagedBuffers(glooBufferList &buffers) {
  while (!buffers.empty()) {
    auto &buffer = buffers.back();
    // Deregister first. If free fails, keep the allocation for a later retry.
    buffer->unboundBuffer.reset();
    auto status =
        deviceAdaptor->deviceFree(buffer->buffer, flagcxMemHost, nullptr);
    if (status != flagcxSuccess)
      return status;
    buffers.pop_back();
  }
  return flagcxSuccess;
}

static bool glooHasPending(flagcxInnerComm_t comm) {
  for (const auto *pool : {&comm->base->sendBuffers, &comm->base->recvBuffers})
    for (const auto &buffer : *pool)
      if (buffer->cnt)
        return true;
  return false;
}

static bool glooInGroup(flagcxInnerComm_t comm) {
  return std::find(groupParticipants.begin(), groupParticipants.end(), comm) !=
         groupParticipants.end();
}

static flagcxResult_t glooCleanupOwner(flagcxInnerComm_t comm) {
  if (comm == NULL)
    return flagcxInvalidArgument;
  if (comm->sendUncertain || comm->recvUncertain)
    return flagcxRemoteError;
  if (!comm->base)
    return flagcxSuccess;
  if (glooInGroup(comm) || glooHasPending(comm))
    return flagcxInProgress;
  auto status = glooReleaseStagedBuffers(comm->base->sendBuffers);
  if (status != flagcxSuccess)
    return status;
  return glooReleaseStagedBuffers(comm->base->recvBuffers);
}

static stagedBuffer_t glooFindStagedBuffer(flagcxInnerComm_t comm,
                                           const void *pointer, size_t size,
                                           int isRecv) {
  const auto &buffers =
      isRecv ? comm->base->recvBuffers : comm->base->sendBuffers;
  for (const auto &buffer : buffers) {
    uintptr_t address = (uintptr_t)pointer;
    uintptr_t begin = (uintptr_t)buffer->buffer;
    if (buffer->unboundBuffer && address >= begin &&
        address - begin <= (size_t)buffer->size &&
        size <= (size_t)buffer->size - (address - begin))
      return buffer.get();
  }
  return NULL;
}

flagcxResult_t glooAdaptorGetStagedBuffer(const flagcxInnerComm_t comm,
                                          void **buff, size_t size,
                                          int stageKind) {
  if (comm == NULL || comm->base == nullptr || buff == NULL)
    return flagcxInvalidArgument;
  if (comm->sendUncertain || comm->recvUncertain)
    return flagcxRemoteError;
  auto &buffers = stageKind == flagcxHostStageSend ? comm->base->sendBuffers
                                                   : comm->base->recvBuffers;
  for (const auto &buffer : buffers) {
    // A failed free leaves an unregistered allocation for owner cleanup only.
    if (buffer->unboundBuffer && buffer->size - buffer->offset >= size) {
      *buff = static_cast<char *>(buffer->buffer) + buffer->offset;
      return flagcxSuccess;
    }
  }

  try {
    // Commit the descriptor before pinning memory so rollback cannot allocate.
    buffers.push_back(std::make_unique<stagedBuffer>());
  } catch (const std::bad_alloc &) {
    return flagcxSystemError;
  } catch (...) {
    return flagcxInternalError;
  }

  auto &entry = buffers.back();
  size_t newSize = 4096;
  while (newSize < size && newSize <= SIZE_MAX / 2)
    newSize *= 2;
  entry->size = std::max(newSize, size);
  flagcxResult_t status;
  try {
    status = deviceAdaptor->deviceMalloc(&entry->buffer, entry->size,
                                         flagcxMemHost, nullptr);
    if (status == flagcxSuccess && !entry->buffer)
      status = flagcxSystemError;
    if (status == flagcxSuccess) {
      entry->unboundBuffer =
          comm->base->createUnboundBuffer(entry->buffer, entry->size);
      if (entry->unboundBuffer) {
        *buff = entry->buffer;
        return flagcxSuccess;
      }
      status = flagcxInternalError;
    }
  } catch (const std::bad_alloc &) {
    status = flagcxSystemError;
  } catch (const std::exception &error) {
    WARN("Gloo staging acquisition failed: %s", error.what());
    status = flagcxInternalError;
  } catch (...) {
    status = flagcxInternalError;
  }
  if (!entry->buffer || deviceAdaptor->deviceFree(entry->buffer, flagcxMemHost,
                                                  nullptr) == flagcxSuccess)
    buffers.pop_back();
  return status;
}

// The caller has checked deferred device copies. Do not detach a group
// that also contains another owner's requests, even if some waits succeeded.
static void glooDetachFailedGroup(struct flagcxGroupWait *scope,
                                  flagcxInnerComm_t owner) {
  if (!scope || !owner || groupDepth != 1 || scope->detachOwner != owner ||
      groupParticipants.size() != 1 || groupParticipants.front() != owner)
    return;

  // Leave counts, offsets, registrations and backing allocations intact.
  // Both uncertain flags prohibit reuse and owner cleanup.
  owner->sendUncertain = owner->recvUncertain = true;
  owner->detached = true;
  groupParticipants.clear();
  groupDepth = 0;
  scope->groupDetached = true;
}

static flagcxResult_t glooWaitForBuffer(flagcxInnerComm_t owner,
                                        stagedBuffer_t buff, bool recv) {
  struct flagcxGroupWait *scope = flagcxGroupWaitGet();
  // Native callers retry failed waits on the same group. Only managed
  // waits have a deadline and treat a transport exception as terminal.
  if (scope && scope->isolationOnly)
    scope = nullptr;
  uint64_t timeoutMs = flagcxGlooDefaultTimeout.count();
  if (scope && scope->deadlineNs != UINT64_MAX) {
    uint64_t now = clockNano();
    if (now >= scope->deadlineNs) {
      scope->timedOut = true;
      return flagcxInProgress;
    }
    // Zero is a special timeout on some transports. Round up to milliseconds.
    uint64_t remainingNs = scope->deadlineNs - now;
    timeoutMs = remainingNs / 1000000 + (remainingNs % 1000000 != 0);
  }
  try {
    std::chrono::milliseconds timeout(timeoutMs);
    bool done = recv ? buff->unboundBuffer->waitRecv(timeout)
                     : buff->unboundBuffer->waitSend(timeout);
    return done ? flagcxSuccess : flagcxRemoteError;
  } catch (...) {
    if (scope) {
      // A native timeout can invalidate the transport context. Do not poll
      // it again or recycle memory still owned by outstanding requests.
      scope->timedOut = clockNano() >= scope->deadlineNs;
      owner->sendUncertain = owner->recvUncertain = true;
      glooDetachFailedGroup(scope, owner);
    }
    throw;
  }
}

// Allocate bookkeeping before posting. Even a first post that throws can
// leave a request in the transport without incrementing the buffer count.
static flagcxResult_t glooPreparePost(flagcxInnerComm_t comm, int peer,
                                      bool recv, uint32_t **tag) {
  try {
    auto &tags = recv ? comm->base->recvTags : comm->base->sendTags;
    *tag = &tags[peer];
    if (groupDepth && !glooInGroup(comm))
      groupParticipants.push_back(comm);
    return flagcxSuccess;
  } catch (const std::bad_alloc &) {
    return flagcxSystemError;
  } catch (...) {
    return flagcxInternalError;
  }
}

flagcxResult_t glooAdaptorSend(const void *sendbuff, size_t count,
                               flagcxDataType_t datatype, int peer,
                               flagcxInnerComm_t comm,
                               flagcxStream_t /*stream*/) {
  size_t size = count * getFlagcxDataTypeSize(datatype);
  if (comm == NULL || comm->base == nullptr)
    return flagcxInvalidArgument;
  if (comm->sendUncertain || comm->recvUncertain)
    return flagcxRemoteError;
  stagedBuffer_t buff = glooFindStagedBuffer(comm, sendbuff, size, 0);
  if (buff == NULL)
    return flagcxInvalidArgument;
  size_t offset = (uintptr_t)sendbuff - (uintptr_t)buff->buffer;
  uint32_t *tag = nullptr;
  FLAGCXCHECK(glooPreparePost(comm, peer, false, &tag));
  try {
    buff->unboundBuffer->send(peer, *tag, offset, size);
    ++*tag;
    if (groupDepth == 0) {
      if (glooWaitForBuffer(comm, buff, false) != flagcxSuccess) {
        comm->sendUncertain = true;
        return flagcxRemoteError;
      }
    } else {
      buff->offset = offset + size;
      ++buff->cnt;
    }
  } catch (const std::exception &error) {
    comm->sendUncertain = true;
    WARN("Gloo send failed: %s", error.what());
    return flagcxRemoteError;
  } catch (...) {
    comm->sendUncertain = true;
    return flagcxInternalError;
  }
  return flagcxSuccess;
}

flagcxResult_t glooAdaptorRecv(void *recvbuff, size_t count,
                               flagcxDataType_t datatype, int peer,
                               flagcxInnerComm_t comm,
                               flagcxStream_t /*stream*/) {
  size_t size = count * getFlagcxDataTypeSize(datatype);
  if (comm == NULL || comm->base == nullptr)
    return flagcxInvalidArgument;
  if (comm->sendUncertain || comm->recvUncertain)
    return flagcxRemoteError;
  stagedBuffer_t buff = glooFindStagedBuffer(comm, recvbuff, size, 1);
  if (buff == NULL)
    return flagcxInvalidArgument;
  size_t offset = (uintptr_t)recvbuff - (uintptr_t)buff->buffer;
  uint32_t *tag = nullptr;
  FLAGCXCHECK(glooPreparePost(comm, peer, true, &tag));
  try {
    buff->unboundBuffer->recv(peer, *tag, offset, size);
    ++*tag;
    if (groupDepth == 0) {
      if (glooWaitForBuffer(comm, buff, true) != flagcxSuccess) {
        comm->recvUncertain = true;
        return flagcxRemoteError;
      }
    } else {
      buff->offset = offset + size;
      ++buff->cnt;
    }
  } catch (const std::exception &error) {
    comm->recvUncertain = true;
    WARN("Gloo receive failed: %s", error.what());
    return flagcxRemoteError;
  } catch (...) {
    comm->recvUncertain = true;
    return flagcxInternalError;
  }
  return flagcxSuccess;
}

// TODO: unsupported
const char *glooAdaptorGetErrorString(flagcxResult_t result) {
  return "Not Implemented";
}

// TODO: unsupported
const char *glooAdaptorGetLastError(flagcxInnerComm_t comm) {
  return "Not Implemented";
}

flagcxResult_t glooAdaptorCommInitRank(flagcxInnerComm_t *comm, int nranks,
                                       flagcxInnerUniqueId_t /*commId*/,
                                       int rank,
                                       struct bootstrapState *bootstrap) {
  if (*comm && (*comm)->base)
    return flagcxInvalidUsage;
  // Create gloo transport device
  std::shared_ptr<::gloo::transport::Device> dev;
  flagcxNetProperties_t *properties = bootstrapGetNetProperties();
  if (flagcxParamGlooIbDisable() || flagcxParamTopoDetectionDisable()) {
    // Use transport tcp
    ::gloo::transport::tcp::attr attr;
    attr.iface = std::string(bootstrapGetNetIfName());
    dev = ::gloo::transport::tcp::CreateDevice(attr);
  } else {
    // Use transport ibverbs
    ::gloo::transport::ibverbs::attr attr;
    attr.name = properties->name;
    attr.port = properties->port;
    attr.index = 3; // default index
    const char *ibGidIndex = flagcxGetEnv("FLAGCX_IB_GID_INDEX");
    if (ibGidIndex != NULL) {
      attr.index = std::stoi(ibGidIndex);
    }
    dev = ::gloo::transport::ibverbs::CreateDevice(attr);
  }
  auto context = std::make_shared<flagcxGlooContext>(rank, nranks, bootstrap);
  context->connectFullMesh(dev);
  if (!*comm) {
    // Compute the size here because flagcxInnerComm varies by adaptor.
    void *storage = malloc(sizeof(**comm));
    if (!storage)
      return flagcxSystemError;
    *comm = new (storage) flagcxInnerComm{};
  }
  (*comm)->sendUncertain = false;
  (*comm)->recvUncertain = false;
  (*comm)->detached = false;
  (*comm)->base = std::move(context);
  return flagcxSuccess;
}

flagcxResult_t glooAdaptorCommFinalize(flagcxInnerComm_t comm) {
  flagcxResult_t result = glooCleanupOwner(comm);
  if (result != flagcxSuccess)
    return result;
  comm->base.reset();
  return flagcxSuccess;
}

flagcxResult_t glooAdaptorCommDestroy(flagcxInnerComm_t comm) {
  flagcxResult_t result = glooAdaptorCommFinalize(comm);
  if (result != flagcxSuccess)
    return result;
  comm->~flagcxInnerComm();
  free(comm);
  return flagcxSuccess;
}

flagcxResult_t glooAdaptorCommAbort(flagcxInnerComm_t comm) {
  return glooAdaptorCommFinalize(comm);
}

// TODO: unsupported
flagcxResult_t glooAdaptorCommResume(flagcxInnerComm_t comm) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t glooAdaptorCommSuspend(flagcxInnerComm_t comm) {
  return flagcxNotSupported;
}

flagcxResult_t glooAdaptorCommCount(const flagcxInnerComm_t comm, int *count) {
  *count = comm->base->size;
  return flagcxSuccess;
}

flagcxResult_t glooAdaptorCommCuDevice(const flagcxInnerComm_t comm,
                                       int *device) {
  device = NULL;
  return flagcxSuccess;
}

flagcxResult_t glooAdaptorCommUserRank(const flagcxInnerComm_t comm,
                                       int *rank) {
  *rank = comm->base->rank;
  return flagcxSuccess;
}

// TODO: unsupported
flagcxResult_t glooAdaptorCommGetAsyncError(flagcxInnerComm_t comm,
                                            flagcxResult_t *asyncError) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t glooAdaptorMemAlloc(void **ptr, size_t size) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t glooAdaptorMemFree(void *ptr) { return flagcxNotSupported; }

// TODO: unsupported
flagcxResult_t glooAdaptorCommRegister(flagcxInnerComm_t comm, void *buff,
                                       size_t size, void **handle) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t glooAdaptorCommDeregister(flagcxInnerComm_t comm, void *handle) {
  return flagcxNotSupported;
}

flagcxResult_t glooAdaptorCommWindowRegister(flagcxInnerComm_t comm, void *buff,
                                             size_t size,
                                             flagcxInnerWindow_t *win,
                                             int winFlags) {
  return flagcxNotSupported;
}

flagcxResult_t glooAdaptorCommWindowDeregister(flagcxInnerComm_t comm,
                                               flagcxInnerWindow_t win) {
  return flagcxNotSupported;
}

flagcxResult_t glooAdaptorReduce(const void *sendbuff, void *recvbuff,
                                 size_t count, flagcxDataType_t datatype,
                                 flagcxRedOp_t op, int root,
                                 flagcxInnerComm_t comm,
                                 flagcxStream_t /*stream*/) {
  ::gloo::ReduceOptions opts(comm->base);
  opts.setRoot(root);
  opts.setReduceFunction(
      getFunction<::gloo::ReduceOptions::Func>(datatype, op));
  GENERATE_GLOO_TYPES(datatype, setInput, opts, const_cast<void *>(sendbuff),
                      count);
  GENERATE_GLOO_TYPES(datatype, setOutput, opts, recvbuff, count);
  ::gloo::reduce(opts);
  return flagcxSuccess;
}

flagcxResult_t glooAdaptorGather(const void *sendbuff, void *recvbuff,
                                 size_t count, flagcxDataType_t datatype,
                                 int root, flagcxInnerComm_t comm,
                                 flagcxStream_t /*stream*/) {
  ::gloo::GatherOptions opts(comm->base);
  GENERATE_GLOO_TYPES(datatype, setInput, opts, const_cast<void *>(sendbuff),
                      count);
  // Set output pointer only when root
  if (root == comm->base->rank) {
    GENERATE_GLOO_TYPES(datatype, setOutput, opts, recvbuff,
                        comm->base->size * count);
  }
  opts.setRoot(root);
  ::gloo::gather(opts);
  return flagcxSuccess;
}

flagcxResult_t glooAdaptorScatter(const void *sendbuff, void *recvbuff,
                                  size_t count, flagcxDataType_t datatype,
                                  int root, flagcxInnerComm_t comm,
                                  flagcxStream_t /*stream*/) {
  ::gloo::ScatterOptions opts(comm->base);
  if (root == comm->base->rank) {
    std::vector<void *> sendPtrs(comm->base->size);
    for (int i = 0; i < comm->base->size; ++i) {
      sendPtrs[i] = static_cast<void *>(
          (char *)sendbuff + i * count * getFlagcxDataTypeSize(datatype));
    }
    GENERATE_GLOO_TYPES(datatype, setInputs, opts,
                        const_cast<void **>(sendPtrs.data()), comm->base->size,
                        count);
  }
  GENERATE_GLOO_TYPES(datatype, setOutput, opts, recvbuff, count);
  opts.setRoot(root);
  ::gloo::scatter(opts);
  return flagcxSuccess;
}

flagcxResult_t glooAdaptorBroadcast(const void *sendbuff, void *recvbuff,
                                    size_t count, flagcxDataType_t datatype,
                                    int root, flagcxInnerComm_t comm,
                                    flagcxStream_t /*stream*/) {
  ::gloo::BroadcastOptions opts(comm->base);
  // Set input pointer only when root
  if (root == comm->base->rank) {
    GENERATE_GLOO_TYPES(datatype, setInput, opts, const_cast<void *>(sendbuff),
                        count);
  }
  GENERATE_GLOO_TYPES(datatype, setOutput, opts, recvbuff, count);
  opts.setRoot(root);
  ::gloo::broadcast(opts);
  return flagcxSuccess;
}

flagcxResult_t glooAdaptorAllReduce(const void *sendbuff, void *recvbuff,
                                    size_t count, flagcxDataType_t datatype,
                                    flagcxRedOp_t op, flagcxInnerComm_t comm,
                                    flagcxStream_t /*stream*/) {
  ::gloo::AllreduceOptions opts(comm->base);
  opts.setReduceFunction(
      getFunction<::gloo::AllreduceOptions::Func>(datatype, op));
  GENERATE_GLOO_TYPES(datatype, setInput, opts, const_cast<void *>(sendbuff),
                      count);
  GENERATE_GLOO_TYPES(datatype, setOutput, opts, recvbuff, count);
  ::gloo::allreduce(opts);
  return flagcxSuccess;
}

// TODO: unsupported
flagcxResult_t
glooAdaptorReduceScatter(const void *sendbuff, void *recvbuff, size_t recvcount,
                         flagcxDataType_t datatype, flagcxRedOp_t op,
                         flagcxInnerComm_t comm, flagcxStream_t /*stream*/) {
  return flagcxNotSupported;
}

flagcxResult_t glooAdaptorAllGather(const void *sendbuff, void *recvbuff,
                                    size_t sendcount, flagcxDataType_t datatype,
                                    flagcxInnerComm_t comm,
                                    flagcxStream_t /*stream*/) {
  ::gloo::AllgatherOptions opts(comm->base);
  GENERATE_GLOO_TYPES(datatype, setInput, opts, const_cast<void *>(sendbuff),
                      sendcount);
  GENERATE_GLOO_TYPES(datatype, setOutput, opts, recvbuff,
                      comm->base->size * sendcount);
  ::gloo::allgather(opts);
  return flagcxSuccess;
}

flagcxResult_t glooAdaptorAlltoAll(const void *sendbuff, void *recvbuff,
                                   size_t count, flagcxDataType_t datatype,
                                   flagcxInnerComm_t comm,
                                   flagcxStream_t /*stream*/) {
  ::gloo::AlltoallOptions opts(comm->base);
  GENERATE_GLOO_TYPES(datatype, setInput, opts, const_cast<void *>(sendbuff),
                      comm->base->size * count);
  GENERATE_GLOO_TYPES(datatype, setOutput, opts, recvbuff,
                      comm->base->size * count);
  ::gloo::alltoall(opts);
  return flagcxSuccess;
}

flagcxResult_t glooAdaptorAlltoAllv(const void *sendbuff, size_t *sendcounts,
                                    size_t *sdispls, void *recvbuff,
                                    size_t *recvcounts, size_t *rdispls,
                                    flagcxDataType_t datatype,
                                    flagcxInnerComm_t comm,
                                    flagcxStream_t /*stream*/) {
  // Note that sdispls and rdispls are not used in Gloo.
  ::gloo::AlltoallvOptions opts(comm->base);
  std::vector<int64_t> sendCnt(comm->base->size);
  std::vector<int64_t> recvCnt(comm->base->size);
  for (int i = 0; i < comm->base->size; ++i) {
    sendCnt[i] = sendcounts[i];
    recvCnt[i] = recvcounts[i];
  }

  GENERATE_GLOO_TYPES(datatype, setInput, opts, const_cast<void *>(sendbuff),
                      sendCnt);
  GENERATE_GLOO_TYPES(datatype, setOutput, opts, recvbuff, recvCnt);
  ::gloo::alltoallv(opts);
  return flagcxSuccess;
}

flagcxResult_t glooAdaptorGroupStart() {
  groupDepth++;
  return flagcxSuccess;
}

flagcxResult_t glooAdaptorGroupEnd() {
  if (groupDepth <= 0)
    return flagcxInvalidUsage;
  if (groupDepth > 1) {
    --groupDepth;
    return flagcxSuccess;
  }

  // Completions on one unbound buffer are counted, not tagged. An
  // ambiguous post could satisfy an earlier request. Check both directions
  // before waiting, since the other direction may never make progress.
  // Preserve bare adaptor close after an uncounted first post failure.
  struct flagcxGroupWait *scope = flagcxGroupWaitGet();
  for (auto *owner : groupParticipants) {
    if ((owner->sendUncertain || owner->recvUncertain) &&
        (scope || groupParticipants.size() > 1 || glooHasPending(owner))) {
      glooDetachFailedGroup(scope, owner);
      return flagcxRemoteError;
    }
  }

  // Drain sends for every participant before receives. Keep the outer
  // boundary and outstanding counts intact on retryable failures.
  try {
    for (bool recv : {false, true}) {
      for (auto *owner : groupParticipants) {
        auto &buffers =
            recv ? owner->base->recvBuffers : owner->base->sendBuffers;
        for (auto &buff : buffers) {
          while (buff->cnt > 0) {
            auto status = glooWaitForBuffer(owner, buff.get(), recv);
            if (status != flagcxSuccess)
              return status;
            --buff->cnt;
          }
        }
      }
    }
  } catch (const std::exception &error) {
    WARN("Gloo group wait failed: %s", error.what());
    return flagcxRemoteError;
  } catch (...) {
    return flagcxInternalError;
  }
  // Peer tags span groups because the two ranks can batch differently.
  for (auto *owner : groupParticipants)
    for (auto *pool : {&owner->base->sendBuffers, &owner->base->recvBuffers})
      for (auto &buff : *pool)
        buff->offset = 0;
  groupParticipants.clear();
  groupDepth = 0;
  return flagcxSuccess;
}

flagcxResult_t
glooAdaptorDevCommReqsInit(flagcxInnerComm_t /*comm*/,
                           flagcxDevCommRequirements * /*reqs*/) {
  return flagcxNotSupported;
}

flagcxResult_t
glooAdaptorDevCommCreate(flagcxInnerComm_t /*comm*/,
                         const flagcxDevCommRequirements * /*reqs*/,
                         flagcxInnerDevComm_t * /*devComm*/) {
  return flagcxNotSupported;
}

flagcxResult_t glooAdaptorDevCommDestroy(flagcxInnerComm_t /*comm*/,
                                         flagcxInnerDevComm_t /*devComm*/) {
  return flagcxNotSupported;
}

struct flagcxCCLAdaptor glooAdaptor = {
    "GLOO",
    // Basic functions
    glooAdaptorGetVersion, glooAdaptorGetUniqueId, glooAdaptorGetErrorString,
    glooAdaptorGetLastError, glooAdaptorGetStagedBuffer,
    // Communicator functions
    glooAdaptorCommInitRank, glooAdaptorCommFinalize, glooAdaptorCommDestroy,
    glooAdaptorCommAbort, glooAdaptorCommResume, glooAdaptorCommSuspend,
    glooAdaptorCommCount, glooAdaptorCommCuDevice, glooAdaptorCommUserRank,
    glooAdaptorCommGetAsyncError, glooAdaptorMemAlloc, glooAdaptorMemFree,
    glooAdaptorCommRegister, glooAdaptorCommDeregister,
    // Symmetric functions
    glooAdaptorCommWindowRegister, glooAdaptorCommWindowDeregister,
    // Communication functions
    glooAdaptorReduce, glooAdaptorGather, glooAdaptorScatter,
    glooAdaptorBroadcast, glooAdaptorAllReduce, glooAdaptorReduceScatter,
    glooAdaptorAllGather, glooAdaptorAlltoAll, glooAdaptorAlltoAllv,
    glooAdaptorSend, glooAdaptorRecv,
    // Group semantics
    glooAdaptorGroupStart, glooAdaptorGroupEnd,
    // Device API
    glooAdaptorDevCommReqsInit, glooAdaptorDevCommCreate,
    glooAdaptorDevCommDestroy};

#endif // USE_GLOO_ADAPTOR
