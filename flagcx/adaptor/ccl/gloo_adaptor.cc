#include "gloo_adaptor.h"
#include <algorithm>
#include <exception>
#include <memory>

#ifdef USE_GLOO_ADAPTOR
#include "bootstrap_status.h"
#include "gloo/common/error.h"
#include "group_runner.h"
#include <climits>

FLAGCX_PARAM(GlooIbDisable, "GLOO_IB_DISABLE", 0);

static thread_local int groupDepth = 0;

// Keep the participant list until the outer close, including a close from
// another TLS destructor. A retry must see the same owners and counts.
struct glooGroupParticipants {
  std::vector<flagcxInnerComm_t> *owners = nullptr;

  size_t size() const { return owners ? owners->size() : 0; }
  flagcxInnerComm_t *begin() const { return owners ? owners->data() : nullptr; }
  flagcxInnerComm_t *end() const { return size() ? begin() + size() : begin(); }

  void push_back(flagcxInnerComm_t comm) {
    if (!owners)
      owners = new std::vector<flagcxInnerComm_t>;
    owners->push_back(comm);
  }

  void clear() {
    delete owners;
    owners = nullptr;
  }
};

static thread_local glooGroupParticipants groupParticipants;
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
    auto status = hostStagingFree(deviceAdaptor, buffer->staging);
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
  if (comm->base->sendCursor.grouped || glooHasPending(comm))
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
  const auto &cursor = isRecv ? comm->base->recvCursor : comm->base->sendCursor;
  uintptr_t address = (uintptr_t)pointer;
  for (size_t i = 0; i < buffers.size(); ++i) {
    const auto &buffer = buffers[(cursor.index + i) % buffers.size()];
    uintptr_t begin = (uintptr_t)buffer->staging.buffer;
    if (buffer->unboundBuffer && address >= begin &&
        address - begin <= (size_t)buffer->staging.size &&
        size <= (size_t)buffer->staging.size - (address - begin))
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
  if (comm->base->sendCursor.grouped && !glooInGroup(comm))
    return flagcxInvalidUsage;
  auto &buffers = stageKind == flagcxHostStageSend ? comm->base->sendBuffers
                                                   : comm->base->recvBuffers;
  auto &cursor = stageKind == flagcxHostStageSend ? comm->base->sendCursor
                                                  : comm->base->recvCursor;
  for (size_t i = 0; i < buffers.size(); ++i) {
    size_t index = (cursor.index + i) % buffers.size();
    const auto &buffer = buffers[index];
    // A failed free leaves an unregistered allocation for owner cleanup only.
    if (buffer->unboundBuffer && hostStagingFits(buffer->staging, size, buff)) {
      cursor.index = index;
      return flagcxSuccess;
    }
  }

  try {
    // Commit the descriptor before pinning memory so rollback cannot allocate.
    buffers.push_back(std::make_unique<glooStagedBuffer>());
  } catch (const std::bad_alloc &) {
    return flagcxSystemError;
  } catch (...) {
    return flagcxInternalError;
  }

  auto &entry = buffers.back();
  void *slice = nullptr;
  auto status =
      hostStagingAlloc(deviceAdaptor, entry->staging, cursor, size, &slice);
  if (status == flagcxSuccess) {
    try {
      entry->unboundBuffer = comm->base->createUnboundBuffer(
          entry->staging.buffer, entry->staging.size);
      if (entry->unboundBuffer) {
        hostStagingAllocated(cursor, buffers.size() - 1, size);
        *buff = slice;
        return flagcxSuccess;
      }
      status = flagcxInternalError;
    } catch (const std::bad_alloc &) {
      status = flagcxSystemError;
    } catch (const std::exception &error) {
      WARN("Gloo staging acquisition failed: %s", error.what());
      status = flagcxInternalError;
    } catch (...) {
      status = flagcxInternalError;
    }
  }
  if (hostStagingFree(deviceAdaptor, entry->staging) == flagcxSuccess)
    buffers.pop_back();
  return status;
}

// Core validates the outer Host caller, which need not post a request.
// Direct adaptor scopes without that proof must name a posting participant.
static void glooDetachFailedGroup(struct flagcxGroupWait *scope,
                                  flagcxInnerComm_t owner) {
  if (!scope || !owner || groupDepth != 1 || !scope->detachOwner)
    return;
  if (!scope->outerOwnerMatched &&
      std::find(groupParticipants.begin(), groupParticipants.end(),
                scope->detachOwner) == groupParticipants.end())
    return;

  // A failed post may have reached the transport without incrementing cnt.
  // Do not wait on other outstanding requests or reuse their registrations.
  for (auto *participant : groupParticipants) {
    participant->base->sendCursor.grouped = false;
    if (participant == owner || participant->sendUncertain ||
        participant->recvUncertain || glooHasPending(participant)) {
      participant->sendUncertain = participant->recvUncertain = true;
      participant->detached = true;
    } else {
      participant->base->sendCursor.index =
          participant->base->recvCursor.index = 0;
      for (auto *pool :
           {&participant->base->sendBuffers, &participant->base->recvBuffers})
        for (auto &buffer : *pool)
          buffer->staging.offset = 0;
    }
  }
  groupParticipants.clear();
  groupDepth = 0;
  scope->groupDetached = true;
}

static flagcxResult_t glooWaitForBuffer(flagcxInnerComm_t owner,
                                        stagedBuffer_t buff, bool recv) {
  struct flagcxGroupWait *scope = flagcxGroupWaitGet();
  // A native close uses the transport timeout but can still isolate a
  // broken connection. Only a managed wait consumes a caller deadline.
  const bool managed = scope && !scope->isolationOnly;
  uint64_t timeoutMs = flagcxGlooDefaultTimeout.count();
  if (managed && scope->deadlineNs != UINT64_MAX) {
    uint64_t now = clockNano();
    if (now >= scope->deadlineNs) {
      scope->timedOut = true;
      return flagcxInProgress;
    }
    // Zero is a special timeout on some transports. Round up to milliseconds.
    uint64_t remainingNs = scope->deadlineNs - now;
    timeoutMs = remainingNs / 1000000 + (remainingNs % 1000000 != 0);
  }
  auto isolate = [&] {
    if (managed)
      scope->timedOut = clockNano() >= scope->deadlineNs;
    owner->sendUncertain = owner->recvUncertain = true;
    glooDetachFailedGroup(scope, owner);
  };
  try {
    std::chrono::milliseconds timeout(timeoutMs);
    bool done = recv ? buff->unboundBuffer->waitRecv(timeout)
                     : buff->unboundBuffer->waitSend(timeout);
    return done ? flagcxSuccess : flagcxRemoteError;
  } catch (const gloo::IoException &) {
    // Gloo stores terminal I/O failures on the buffer. Waiting again would
    // rethrow the same error, even after the outstanding DMA has drained.
    isolate();
    throw;
  } catch (...) {
    // Keep the managed error policy and allow transient native wait retries.
    if (managed)
      isolate();
    throw;
  }
}

// Allocate bookkeeping before posting. Even a first post that throws can
// leave a request in the transport without incrementing the buffer count.
static flagcxResult_t glooPreparePost(flagcxInnerComm_t comm, int peer,
                                      bool recv, uint32_t **tag) {
  try {
    if (comm->base->sendCursor.grouped && !glooInGroup(comm))
      return flagcxInvalidUsage;
    auto &tags = recv ? comm->base->recvTags : comm->base->sendTags;
    *tag = &tags[peer];
    if (groupDepth && !comm->base->sendCursor.grouped) {
      groupParticipants.push_back(comm);
      comm->base->sendCursor.grouped = true;
    }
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
  size_t offset = (uintptr_t)sendbuff - (uintptr_t)buff->staging.buffer;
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
      hostStagingCommit(buff->staging, sendbuff, size);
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
  size_t offset = (uintptr_t)recvbuff - (uintptr_t)buff->staging.buffer;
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
      hostStagingCommit(buff->staging, recvbuff, size);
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

static std::shared_ptr<::gloo::transport::Device> glooCreateDevice() {
  if (flagcxParamGlooIbDisable() || flagcxParamTopoDetectionDisable()) {
    ::gloo::transport::tcp::attr attr;
    attr.iface = std::string(bootstrapGetNetIfName());
    return ::gloo::transport::tcp::CreateDevice(attr);
  }
  auto *properties = bootstrapGetNetProperties();
  ::gloo::transport::ibverbs::attr attr;
  attr.name = properties->name;
  attr.port = properties->port;
  const char *ibGidIndex = flagcxGetEnv("FLAGCX_IB_GID_INDEX");
  attr.index = ibGidIndex ? std::stoi(ibGidIndex) : 3;
  return ::gloo::transport::ibverbs::CreateDevice(attr);
}

template <typename F>
static flagcxResult_t glooInitStep(F step) {
  try {
    return step();
  } catch (const std::bad_alloc &) {
    return flagcxSystemError;
  } catch (const std::exception &error) {
    WARN("Gloo initialization failed: %s", error.what());
    return flagcxRemoteError;
  } catch (...) {
    return flagcxInternalError;
  }
}

flagcxResult_t
flagcxGlooContext::connectFullMesh(std::shared_ptr<flagcxGlooContext> &context,
                                   int rank, int nranks,
                                   bootstrapState *bootstrap) {
  // Keep all ranks at the same exchange even when one cannot prepare its
  // local buffers. The final connection result is agreed by the caller.
  auto agree = [&](flagcxResult_t local) {
    flagcxResult_t common = local;
    auto status =
        bootstrapConvergeStatus(bootstrap, rank, nranks, local, &common);
    return status == flagcxSuccess ? common : status;
  };
  auto exchange = [&](void *data, int bytes) {
    auto status = agree(bootstrapCollAllGather(bootstrap, data, bytes));
    if (status != flagcxSuccess)
      return status;
    return agree(bootstrapCollBarrier(bootstrap, rank, nranks, 0));
  };

  std::vector<std::vector<char>> addresses;
  std::vector<size_t> lengths;
  auto status = agree(glooInitStep([&] {
    auto dev = glooCreateDevice();
    context = std::make_shared<flagcxGlooContext>(rank, nranks);
    context->device_ = dev;
    context->transportContext_ = dev->createContext(rank, nranks);
    // TCP pairs capture the transport timeout at creation.
    context->transportContext_->setTimeout(context->getTimeout());
    addresses.resize(nranks);
    lengths.resize(nranks);
    for (int i = 0; i < nranks; ++i) {
      if (i == rank)
        continue;
      auto &pair = context->transportContext_->createPair(i);
      addresses[i] = pair->address().bytes();
      lengths[rank] = std::max(lengths[rank], addresses[i].size());
    }
    return flagcxSuccess;
  }));
  if (status != flagcxSuccess)
    return status;
  status = exchange(lengths.data(), sizeof(size_t));
  if (status != flagcxSuccess)
    return status;

  const size_t width = *std::max_element(lengths.begin(), lengths.end());
  const size_t n = nranks;
  size_t row = 0;
  std::vector<char> data, address;
  status = agree(glooInitStep([&] {
    if ((n > 1 && !width) || width > INT_MAX / n || width * n > SIZE_MAX / n)
      return flagcxInvalidArgument;
    row = n * width;
    data.resize(n * row);
    address.resize(width);
    for (int i = 0; i < nranks; ++i) {
      if (i != rank)
        memcpy(data.data() + rank * row + i * width, addresses[i].data(),
               addresses[i].size());
    }
    return flagcxSuccess;
  }));
  if (status != flagcxSuccess)
    return status;
  status = exchange(data.data(), static_cast<int>(row));
  if (status != flagcxSuccess)
    return status;

  return glooInitStep([&] {
    for (int i = 0; i < nranks; ++i) {
      if (i == rank)
        continue;
      memcpy(address.data(), data.data() + i * row + rank * width, width);
      context->getPair(i)->connect(address);
    }
    return flagcxSuccess;
  });
}

flagcxResult_t glooAdaptorCommInitRank(flagcxInnerComm_t *comm, int nranks,
                                       flagcxInnerUniqueId_t /*commId*/,
                                       int rank,
                                       struct bootstrapState *bootstrap) {
  if (*comm && (*comm)->base)
    return flagcxInvalidUsage;
  std::shared_ptr<flagcxGlooContext> context;
  auto status =
      flagcxGlooContext::connectFullMesh(context, rank, nranks, bootstrap);
  if (status != flagcxSuccess)
    return status;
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
  if (groupDepth == INT_MAX)
    return flagcxInvalidUsage;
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
  for (auto *owner : groupParticipants) {
    owner->base->sendCursor.grouped = false;
    owner->base->sendCursor.index = owner->base->recvCursor.index = 0;
    for (auto *pool : {&owner->base->sendBuffers, &owner->base->recvBuffers})
      for (auto &buff : *pool)
        buff->staging.offset = 0;
  }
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
    glooAdaptorDevCommDestroy,
    // Native communicator name
    flagcxCCLAdaptorUnsupportedCommGetName};

#endif // USE_GLOO_ADAPTOR
