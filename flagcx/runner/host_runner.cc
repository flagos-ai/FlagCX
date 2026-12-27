/*************************************************************************
 * Copyright (c) 2025 BAAI. All rights reserved.
 ************************************************************************/

#include "runner.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <exception>
#include <new>

// Host stages have no asynchronous completion handle. InProgress cannot
// authorize a dependent copy or be polled through a device communicator.
#define HOST_CHECK(call)                                                       \
  do {                                                                         \
    const auto hostStatus = (call);                                            \
    if (hostStatus != flagcxSuccess)                                           \
      return hostStatus == flagcxInProgress ? flagcxInvalidUsage : hostStatus; \
  } while (0)

static flagcxResult_t hostBytes(size_t count, flagcxDataType_t type,
                                size_t *size, int ranks = 1) {
  const size_t width = getFlagcxDataTypeSize(type);
  // Host transports include MPI int counts and bootstrap byte lengths.
  if (!width || ranks <= 0 || count > INT_MAX / width ||
      count > SIZE_MAX / width / ranks)
    return flagcxInvalidArgument;
  *size = count * width;
  return flagcxSuccess;
}

// A non-null wrapper is a real submission stream even when its base is zero.
// Keep the owner out of circulation if a transfer cannot be drained.
static flagcxResult_t hostDrain(flagcxComm_t comm) {
  if (!comm->hostCopyStream)
    return flagcxSuccess;
  auto status = deviceAdaptor->streamSynchronize(comm->hostCopyStream);
  if (status == flagcxSuccess)
    comm->hostCopyStream = nullptr;
  return status;
}

static flagcxResult_t hostEnqueue(flagcxComm_t comm, flagcxStream_t stream,
                                  void *dst, const void *src, size_t size,
                                  flagcxMemcpyType_t kind) {
  if (!size)
    return flagcxSuccess;
  // Unaligned tensor views and packed slices may not satisfy ACL async DMA.
  // Order the synchronous transfer after the actual submission stream.
  if (stream && ((uintptr_t(dst) | uintptr_t(src)) & 63) &&
      std::strcmp(deviceAdaptor->name, "CANN") == 0) {
    HOST_CHECK(deviceAdaptor->streamSynchronize(stream));
    comm->hostCopyStream = nullptr;
    stream = nullptr;
  }
  if (stream)
    comm->hostCopyStream = stream;
  return deviceAdaptor->deviceMemcpy(dst, const_cast<void *>(src), size, kind,
                                     stream, nullptr);
}

// Groups use the host adaptor's serialized submission context. The caller
// retains the stream wrapper and destination through the final GroupEnd.
// The communicator pins its staging allocations for the same interval.
struct hostReceive {
  flagcxComm_t comm;
  flagcxStream_t stream;
  void *dst;
  void *staging;
  size_t bytes;
  bool enqueued;
};

// One serialized host group may borrow several communicators. Track each
// outstanding DMA owner once, but preserve every receive in submission order.
struct hostGroupState {
  int depth = 0;
  bool closing = false;
  std::vector<flagcxComm_t> participants;
  std::vector<hostReceive> receives;
  size_t nextReceive = 0;

  void pin(flagcxComm_t comm) {
    if (!comm->hostPendingCopies)
      participants.push_back(comm);
    ++comm->hostPendingCopies;
  }

  // A reservation is rolled back before the next submission can begin.
  void cancel(flagcxComm_t comm) {
    if (!--comm->hostPendingCopies)
      participants.pop_back();
  }

  bool canDetach() const {
    if (depth != 1 || nextReceive)
      return false;
    for (auto comm : participants)
      if (comm && comm->hostCopyStream)
        return false;
    return true;
  }

  // Before copy-back begins, a non-null stream belongs to an immediate
  // transfer whose drain failed. Release just that reservation on success.
  flagcxResult_t drainCopies() {
    for (auto it = participants.rbegin(); it != participants.rend(); ++it) {
      auto &comm = *it;
      if (!comm || !comm->hostCopyStream)
        continue;
      auto status = hostDrain(comm);
      if (status != flagcxSuccess)
        return status;
      if (!--comm->hostPendingCopies)
        comm = nullptr;
    }
    return flagcxSuccess;
  }

  void reset() {
    participants.clear();
    receives.clear();
    nextReceive = 0;
    depth = 0;
    closing = false;
  }

  flagcxResult_t close();
};

// An owner may still close its group from a Torch TLS destructor. The
// outer close retires this state, never thread teardown. A lost owner keeps
// its reservations pinned without lending them to another thread.
static thread_local hostGroupState *hostGroup = nullptr;

static bool hostSubmissionBlocked(flagcxComm_t comm) {
  if ((hostGroup && hostGroup->closing) || comm->hostCopyStream ||
      comm->hostCopyEvent || comm->hostCopyUncertain)
    return true;
  if (!comm->hostPendingCopies)
    return false;
  // This also protects staging after transport close but before H2D drain.
  return !hostGroup || std::find(hostGroup->participants.begin(),
                                 hostGroup->participants.end(),
                                 comm) == hostGroup->participants.end();
}

// The caller still owns the stream here. Grouped copies can retry the drain
// in GroupEnd. For an ungrouped failure, retain only an event on that stream.
static flagcxResult_t hostFinishCopy(flagcxComm_t comm, flagcxResult_t status) {
  auto drained = hostDrain(comm);
  if (drained != flagcxSuccess && !hostGroup) {
    auto stream = comm->hostCopyStream;
    comm->hostCopyStream = nullptr;
    comm->hostCopyUncertain = true;
    flagcxEvent_t event = nullptr;
    if (deviceAdaptor->eventCreate && deviceAdaptor->eventRecord &&
        deviceAdaptor->eventQuery && deviceAdaptor->eventDestroy &&
        deviceAdaptor->eventCreate(&event, flagcxEventDisableTiming) ==
            flagcxSuccess &&
        event) {
      comm->hostCopyEvent = event;
      comm->hostCopyUncertain =
          deviceAdaptor->eventRecord(event, stream) != flagcxSuccess;
    }
  }
  return status == flagcxSuccess ? drained : status;
}

// Reserve once before a transfer can enqueue DMA, including packed spans.
// A failed drain leaves the owner pinned for the outer GroupEnd to retry.
struct hostCopyReservation {
  hostCopyReservation() = default;
  hostCopyReservation(const hostCopyReservation &) = delete;
  hostCopyReservation &operator=(const hostCopyReservation &) = delete;

  flagcxResult_t reserve(flagcxComm_t comm, flagcxStream_t stream,
                         size_t bytes) {
    if (!hostGroup || !stream || !bytes)
      return flagcxSuccess;
    try {
      hostGroup->pin(comm);
    } catch (const std::bad_alloc &) {
      return flagcxSystemError;
    }
    owner = comm;
    return flagcxSuccess;
  }

  ~hostCopyReservation() {
    if (owner && !owner->hostCopyStream)
      hostGroup->cancel(owner);
  }

private:
  flagcxComm_t owner = nullptr;
};

static flagcxResult_t hostCopy(flagcxComm_t comm, flagcxStream_t stream,
                               void *dst, const void *src, size_t size,
                               flagcxMemcpyType_t kind) {
  hostCopyReservation reservation;
  HOST_CHECK(reservation.reserve(comm, stream, size));
  auto status = hostEnqueue(comm, stream, dst, src, size, kind);
  return hostFinishCopy(comm, status);
}

// Reserve queue capacity before the transport can accept a request. Both a
// returned error and stack unwinding must discard just this receive.
struct hostReceiveReservation {
  explicit hostReceiveReservation(const hostReceive &item) {
    if (!hostGroup)
      return;
    hostGroup->receives.push_back(item);
    try {
      hostGroup->pin(item.comm);
    } catch (...) {
      hostGroup->receives.pop_back();
      throw;
    }
  }
  hostReceiveReservation(const hostReceiveReservation &) = delete;
  hostReceiveReservation &operator=(const hostReceiveReservation &) = delete;
  void commit(void *staging) noexcept {
    if (hostGroup) {
      hostGroup->receives.back().staging = staging;
      committed = true;
    }
  }
  ~hostReceiveReservation() {
    if (hostGroup && !committed) {
      hostGroup->cancel(hostGroup->receives.back().comm);
      hostGroup->receives.pop_back();
    }
  }

private:
  bool committed = false;
};

// Only Scatter on non-root ranks has no input buffer. A zero-byte
// allocation on a participating rank still follows the adaptor contract.
static flagcxResult_t hostCollectiveBuffers(flagcxComm_t comm, void **input,
                                            size_t inputBytes, void **output,
                                            size_t outputBytes,
                                            uint64_t *timers) {
  const auto start = clockNano();
  auto *host = cclAdaptors[flagcxCCLAdaptorHost];
  if (input)
    HOST_CHECK(host->getStagedBuffer(comm->hostComm, input, inputBytes,
                                     flagcxHostStageSend));
  HOST_CHECK(host->getStagedBuffer(comm->hostComm, output, outputBytes,
                                   flagcxHostStageCollectiveOutput));
  timers[TIMER_COLL_ALLOC] = clockNano() - start;
  return flagcxSuccess;
}

static void hostCollectiveTimings(flagcxComm_t comm, const char *operation,
                                  const uint64_t *timers) {
  // The adaptor caches both buffers. Keep the free metric at zero.
  INFO(FLAGCX_COLL,
       "Flagcx timings - %s %s: rank %d nranks %d total %.2fms "
       "(memory alloc %.2fms, memory free %.2fms, memory d2h %.2fms, "
       "memory h2d %.2fms, comm %.2fms)",
       cclAdaptors[flagcxCCLAdaptorHost]->name, operation, comm->rank,
       comm->nranks, (clockNano() - timers[TIMER_COLL_TOTAL]) / 1e6,
       timers[TIMER_COLL_ALLOC] / 1e6, timers[TIMER_COLL_FREE] / 1e6,
       timers[TIMER_COLL_MEM_D2H] / 1e6, timers[TIMER_COLL_MEM_H2D] / 1e6,
       timers[TIMER_COLL_COMM] / 1e6);
}

flagcxResult_t hostRunnerReduce(const void *sendbuff, void *recvbuff,
                                size_t count, flagcxDataType_t datatype,
                                flagcxRedOp_t op, int root, flagcxComm_t comm,
                                flagcxStream_t stream) {
  if (hostSubmissionBlocked(comm))
    return flagcxInvalidUsage;
  uint64_t timers[TIMERS_COLL_COUNT] = {0};
  timers[TIMER_COLL_TOTAL] = clockNano();
  void *buffIn;
  void *buffOut;
  size_t size;
  HOST_CHECK(hostBytes(count, datatype, &size));

  HOST_CHECK(
      hostCollectiveBuffers(comm, &buffIn, size, &buffOut, size, timers));

  // Memcpy d2h
  timers[TIMER_COLL_MEM_D2H] = clockNano();
  HOST_CHECK(
      hostCopy(comm, stream, buffIn, sendbuff, size, flagcxMemcpyDeviceToHost));
  timers[TIMER_COLL_MEM_D2H] = clockNano() - timers[TIMER_COLL_MEM_D2H];

  // Reduce
  timers[TIMER_COLL_COMM] = clockNano();
  HOST_CHECK(cclAdaptors[flagcxCCLAdaptorHost]->reduce(
      buffIn, buffOut, count, datatype, op, root, comm->hostComm, NULL));
  timers[TIMER_COLL_COMM] = clockNano() - timers[TIMER_COLL_COMM];

  // Memcpy h2d
  timers[TIMER_COLL_MEM_H2D] = clockNano();
  if (comm->rank == root) {
    HOST_CHECK(hostCopy(comm, stream, recvbuff, buffOut, size,
                        flagcxMemcpyHostToDevice));
  }
  timers[TIMER_COLL_MEM_H2D] = clockNano() - timers[TIMER_COLL_MEM_H2D];

  hostCollectiveTimings(comm, "Reduce", timers);
  return flagcxSuccess;
}

flagcxResult_t hostRunnerGather(const void *sendbuff, void *recvbuff,
                                size_t count, flagcxDataType_t datatype,
                                int root, flagcxComm_t comm,
                                flagcxStream_t stream) {
  if (hostSubmissionBlocked(comm))
    return flagcxInvalidUsage;
  uint64_t timers[TIMERS_COLL_COUNT] = {0};
  timers[TIMER_COLL_TOTAL] = clockNano();
  void *buffIn;
  void *buffOut;
  size_t size;
  HOST_CHECK(hostBytes(count, datatype, &size, comm->nranks));
  size_t totalSize = comm->nranks * size;

  HOST_CHECK(hostCollectiveBuffers(comm, &buffIn, size, &buffOut,
                                   comm->rank == root ? totalSize : size,
                                   timers));

  // Memcpy d2h
  timers[TIMER_COLL_MEM_D2H] = clockNano();
  HOST_CHECK(
      hostCopy(comm, stream, buffIn, sendbuff, size, flagcxMemcpyDeviceToHost));
  timers[TIMER_COLL_MEM_D2H] = clockNano() - timers[TIMER_COLL_MEM_D2H];

  // Gather
  timers[TIMER_COLL_COMM] = clockNano();
  HOST_CHECK(cclAdaptors[flagcxCCLAdaptorHost]->gather(
      buffIn, buffOut, count, datatype, root, comm->hostComm, NULL));
  timers[TIMER_COLL_COMM] = clockNano() - timers[TIMER_COLL_COMM];

  // Memcpy h2d
  timers[TIMER_COLL_MEM_H2D] = clockNano();
  if (comm->rank == root) {
    HOST_CHECK(hostCopy(comm, stream, recvbuff, buffOut, totalSize,
                        flagcxMemcpyHostToDevice));
  }
  timers[TIMER_COLL_MEM_H2D] = clockNano() - timers[TIMER_COLL_MEM_H2D];

  hostCollectiveTimings(comm, "gather", timers);
  return flagcxSuccess;
}

flagcxResult_t hostRunnerScatter(const void *sendbuff, void *recvbuff,
                                 size_t count, flagcxDataType_t datatype,
                                 int root, flagcxComm_t comm,
                                 flagcxStream_t stream) {
  if (hostSubmissionBlocked(comm))
    return flagcxInvalidUsage;
  uint64_t timers[TIMERS_COLL_COUNT] = {0};
  timers[TIMER_COLL_TOTAL] = clockNano();
  void *buffIn = nullptr;
  void *buffOut;
  size_t size;
  HOST_CHECK(hostBytes(count, datatype, &size, comm->nranks));
  size_t totalSize = comm->nranks * size;

  HOST_CHECK(hostCollectiveBuffers(comm, comm->rank == root ? &buffIn : nullptr,
                                   totalSize, &buffOut, size, timers));

  // Memcpy d2h
  timers[TIMER_COLL_MEM_D2H] = clockNano();
  // Only the root supplies the concatenated scatter inputs.
  if (comm->rank == root) {
    HOST_CHECK(hostCopy(comm, stream, buffIn, sendbuff, totalSize,
                        flagcxMemcpyDeviceToHost));
  }
  timers[TIMER_COLL_MEM_D2H] = clockNano() - timers[TIMER_COLL_MEM_D2H];

  // Scatter
  timers[TIMER_COLL_COMM] = clockNano();
  HOST_CHECK(cclAdaptors[flagcxCCLAdaptorHost]->scatter(
      buffIn, buffOut, count, datatype, root, comm->hostComm, NULL));
  timers[TIMER_COLL_COMM] = clockNano() - timers[TIMER_COLL_COMM];

  // Memcpy h2d
  timers[TIMER_COLL_MEM_H2D] = clockNano();
  HOST_CHECK(hostCopy(comm, stream, recvbuff, buffOut, size,
                      flagcxMemcpyHostToDevice));
  timers[TIMER_COLL_MEM_H2D] = clockNano() - timers[TIMER_COLL_MEM_H2D];

  hostCollectiveTimings(comm, "Scatter", timers);
  return flagcxSuccess;
}

flagcxResult_t hostRunnerBroadcast(const void *sendbuff, void *recvbuff,
                                   size_t count, flagcxDataType_t datatype,
                                   int root, flagcxComm_t comm,
                                   flagcxStream_t stream) {
  if (hostSubmissionBlocked(comm))
    return flagcxInvalidUsage;
  uint64_t timers[TIMERS_COLL_COUNT] = {0};
  timers[TIMER_COLL_TOTAL] = clockNano();
  void *buffIn;
  void *buffOut;
  size_t size;
  HOST_CHECK(hostBytes(count, datatype, &size));

  HOST_CHECK(
      hostCollectiveBuffers(comm, &buffIn, size, &buffOut, size, timers));

  // Memcpy d2h
  timers[TIMER_COLL_MEM_D2H] = clockNano();
  if (comm->rank == root) {
    HOST_CHECK(hostCopy(comm, stream, buffIn, sendbuff, size,
                        flagcxMemcpyDeviceToHost));
  }
  timers[TIMER_COLL_MEM_D2H] = clockNano() - timers[TIMER_COLL_MEM_D2H];

  // Broadcast
  timers[TIMER_COLL_COMM] = clockNano();
  HOST_CHECK(cclAdaptors[flagcxCCLAdaptorHost]->broadcast(
      buffIn, buffOut, count, datatype, root, comm->hostComm, NULL));
  timers[TIMER_COLL_COMM] = clockNano() - timers[TIMER_COLL_COMM];

  // Memcpy h2d
  timers[TIMER_COLL_MEM_H2D] = clockNano();
  // MPI broadcasts in place on the root and leaves buffOut untouched.
  if (comm->rank != root || sendbuff != recvbuff) {
    HOST_CHECK(hostCopy(comm, stream, recvbuff,
                        comm->rank == root ? buffIn : buffOut, size,
                        flagcxMemcpyHostToDevice));
  }
  timers[TIMER_COLL_MEM_H2D] = clockNano() - timers[TIMER_COLL_MEM_H2D];

  hostCollectiveTimings(comm, "Broadcast", timers);
  return flagcxSuccess;
}

flagcxResult_t hostRunnerAllReduce(const void *sendbuff, void *recvbuff,
                                   size_t count, flagcxDataType_t datatype,
                                   flagcxRedOp_t op, flagcxComm_t comm,
                                   flagcxStream_t stream) {
  if (hostSubmissionBlocked(comm))
    return flagcxInvalidUsage;
  uint64_t timers[TIMERS_COLL_COUNT] = {0};
  timers[TIMER_COLL_TOTAL] = clockNano();
  void *buffIn;
  void *buffOut;
  size_t size;
  HOST_CHECK(hostBytes(count, datatype, &size));

  HOST_CHECK(
      hostCollectiveBuffers(comm, &buffIn, size, &buffOut, size, timers));

  // Memcpy d2h
  timers[TIMER_COLL_MEM_D2H] = clockNano();
  HOST_CHECK(
      hostCopy(comm, stream, buffIn, sendbuff, size, flagcxMemcpyDeviceToHost));
  timers[TIMER_COLL_MEM_D2H] = clockNano() - timers[TIMER_COLL_MEM_D2H];

  // Allreduce
  timers[TIMER_COLL_COMM] = clockNano();
  HOST_CHECK(cclAdaptors[flagcxCCLAdaptorHost]->allReduce(
      buffIn, buffOut, count, datatype, op, comm->hostComm, NULL));
  timers[TIMER_COLL_COMM] = clockNano() - timers[TIMER_COLL_COMM];

  // Memcpy h2d
  timers[TIMER_COLL_MEM_H2D] = clockNano();
  HOST_CHECK(hostCopy(comm, stream, recvbuff, buffOut, size,
                      flagcxMemcpyHostToDevice));
  timers[TIMER_COLL_MEM_H2D] = clockNano() - timers[TIMER_COLL_MEM_H2D];

  hostCollectiveTimings(comm, "AllReduce", timers);
  return flagcxSuccess;
}

flagcxResult_t hostRunnerReduceScatter(const void *sendbuff, void *recvbuff,
                                       size_t recvcount,
                                       flagcxDataType_t datatype,
                                       flagcxRedOp_t op, flagcxComm_t comm,
                                       flagcxStream_t stream) {
  if (hostSubmissionBlocked(comm))
    return flagcxInvalidUsage;
  uint64_t timers[TIMERS_COLL_COUNT] = {0};
  timers[TIMER_COLL_TOTAL] = clockNano();
  void *buffIn;
  void *buffOut;
  size_t recvSize;
  HOST_CHECK(hostBytes(recvcount, datatype, &recvSize, comm->nranks));
  size_t sendSize = comm->nranks * recvSize;

  HOST_CHECK(hostCollectiveBuffers(comm, &buffIn, sendSize, &buffOut, recvSize,
                                   timers));

  // Memcpy d2h
  timers[TIMER_COLL_MEM_D2H] = clockNano();
  HOST_CHECK(hostCopy(comm, stream, buffIn, sendbuff, sendSize,
                      flagcxMemcpyDeviceToHost));
  timers[TIMER_COLL_MEM_D2H] = clockNano() - timers[TIMER_COLL_MEM_D2H];

  // Reducescatter
  timers[TIMER_COLL_COMM] = clockNano();
  HOST_CHECK(cclAdaptors[flagcxCCLAdaptorHost]->reduceScatter(
      buffIn, buffOut, recvcount, datatype, op, comm->hostComm, NULL));
  timers[TIMER_COLL_COMM] = clockNano() - timers[TIMER_COLL_COMM];

  // Memcpy h2d
  timers[TIMER_COLL_MEM_H2D] = clockNano();
  HOST_CHECK(hostCopy(comm, stream, recvbuff, buffOut, recvSize,
                      flagcxMemcpyHostToDevice));
  timers[TIMER_COLL_MEM_H2D] = clockNano() - timers[TIMER_COLL_MEM_H2D];

  hostCollectiveTimings(comm, "ReduceScatter", timers);
  return flagcxSuccess;
}

flagcxResult_t hostRunnerAllGather(const void *sendbuff, void *recvbuff,
                                   size_t sendcount, flagcxDataType_t datatype,
                                   flagcxComm_t comm, flagcxStream_t stream) {
  if (hostSubmissionBlocked(comm))
    return flagcxInvalidUsage;
  uint64_t timers[TIMERS_COLL_COUNT] = {0};
  timers[TIMER_COLL_TOTAL] = clockNano();
  void *buffIn;
  void *buffOut;
  size_t size;
  HOST_CHECK(hostBytes(sendcount, datatype, &size, comm->nranks));
  size_t totalSize = comm->nranks * size;

  HOST_CHECK(
      hostCollectiveBuffers(comm, &buffIn, size, &buffOut, totalSize, timers));

  // Memcpy d2h
  timers[TIMER_COLL_MEM_D2H] = clockNano();
  HOST_CHECK(
      hostCopy(comm, stream, buffIn, sendbuff, size, flagcxMemcpyDeviceToHost));
  timers[TIMER_COLL_MEM_D2H] = clockNano() - timers[TIMER_COLL_MEM_D2H];

  // Allgather
  timers[TIMER_COLL_COMM] = clockNano();
  HOST_CHECK(cclAdaptors[flagcxCCLAdaptorHost]->allGather(
      buffIn, buffOut, sendcount, datatype, comm->hostComm, NULL));
  timers[TIMER_COLL_COMM] = clockNano() - timers[TIMER_COLL_COMM];

  // Memcpy h2d
  timers[TIMER_COLL_MEM_H2D] = clockNano();
  HOST_CHECK(hostCopy(comm, stream, recvbuff, buffOut, totalSize,
                      flagcxMemcpyHostToDevice));
  timers[TIMER_COLL_MEM_H2D] = clockNano() - timers[TIMER_COLL_MEM_H2D];

  hostCollectiveTimings(comm, "AllGather", timers);
  return flagcxSuccess;
}

flagcxResult_t hostRunnerAlltoAll(const void *sendbuff, void *recvbuff,
                                  size_t count, flagcxDataType_t datatype,
                                  flagcxComm_t comm, flagcxStream_t stream) {
  if (hostSubmissionBlocked(comm))
    return flagcxInvalidUsage;
  uint64_t timers[TIMERS_COLL_COUNT] = {0};
  timers[TIMER_COLL_TOTAL] = clockNano();
  void *buffIn;
  void *buffOut;
  size_t size;
  HOST_CHECK(hostBytes(count, datatype, &size, comm->nranks));
  size *= comm->nranks;

  HOST_CHECK(
      hostCollectiveBuffers(comm, &buffIn, size, &buffOut, size, timers));

  // Memcpy d2h
  timers[TIMER_COLL_MEM_D2H] = clockNano();
  HOST_CHECK(
      hostCopy(comm, stream, buffIn, sendbuff, size, flagcxMemcpyDeviceToHost));
  timers[TIMER_COLL_MEM_D2H] = clockNano() - timers[TIMER_COLL_MEM_D2H];

  // Alltoall
  timers[TIMER_COLL_COMM] = clockNano();
  HOST_CHECK(cclAdaptors[flagcxCCLAdaptorHost]->alltoAll(
      buffIn, buffOut, count, datatype, comm->hostComm, NULL));
  timers[TIMER_COLL_COMM] = clockNano() - timers[TIMER_COLL_COMM];

  // Memcpy h2d
  timers[TIMER_COLL_MEM_H2D] = clockNano();
  HOST_CHECK(hostCopy(comm, stream, recvbuff, buffOut, size,
                      flagcxMemcpyHostToDevice));
  timers[TIMER_COLL_MEM_H2D] = clockNano() - timers[TIMER_COLL_MEM_H2D];

  hostCollectiveTimings(comm, "AlltoAll", timers);
  return flagcxSuccess;
}

// Gloo requires rank order. MPI and Bootstrap can address slices of a
// shared send span and can pack sparse layouts in device address order.
struct hostLayout {
  struct hostSpan {
    size_t deviceOffset, packedOffset, bytes;
  };
  std::vector<size_t> offsets;
  std::vector<hostSpan> spans;
  size_t bytes = 0;

  // Inputs have already been checked in elements. Only the DMA spans use
  // byte offsets. An overlapping send reuses the previous span's prefix.
  void append(int peer, size_t offset, size_t count, size_t width,
              size_t overlap = 0) {
    offsets[peer] = bytes / width - overlap;
    const size_t extra = (count > overlap ? count - overlap : 0) * width;
    if (!spans.empty() && spans.back().deviceOffset + spans.back().bytes ==
                              (offset + overlap) * width)
      spans.back().bytes += extra;
    else
      spans.push_back({offset * width, bytes, extra});
    bytes += extra;
  }

  flagcxResult_t build(const void *base, const size_t *counts,
                       const size_t *displs, size_t width, int ranks,
                       bool send) {
    if (!counts || !displs || !width || ranks <= 0)
      return flagcxInvalidArgument;
#if defined(USE_GLOO_ADAPTOR)
    const size_t maxCount = INT64_MAX, maxOffset = SIZE_MAX;
    send = false; // Gloo ignores both displacement arrays.
#elif defined(USE_MPI_ADAPTOR)
    const size_t maxCount = INT_MAX, maxOffset = INT_MAX;
#else
    const size_t maxCount = INT_MAX / width, maxOffset = SIZE_MAX;
#endif
    const size_t available =
        (UINTPTR_MAX - reinterpret_cast<uintptr_t>(base)) / width;
    try {
      offsets.resize(ranks);
      bool fits = true, checkOverlap = false;
      size_t end = 0;
      for (int i = 0; i < ranks; ++i) {
        const size_t count = counts[i];
        if (!count)
          continue; // Even the displacement can be undefined.
        const size_t offset = displs[i];
        if (!base || offset > available || count > available - offset ||
            count > maxCount)
          return flagcxInvalidArgument;
        checkOverlap |= send && offset < end;
        end = offset + count;
        fits = fits && bytes / width <= maxOffset &&
               count <= (SIZE_MAX - bytes) / width;
        if (fits)
          append(i, offset, count, width);
      }
      if (fits && !checkOverlap)
        return flagcxSuccess;
#ifdef USE_GLOO_ADAPTOR
      return flagcxInvalidArgument;
#else
      std::vector<int> peers;
      for (int i = 0; i < ranks; ++i)
        if (counts[i])
          peers.push_back(i);
      std::sort(peers.begin(), peers.end(),
                [&](int a, int b) { return displs[a] < displs[b]; });

      // Removing holes cannot increase a device displacement. Keep the
      // original rank order when it already fits and saves just as much.
      hostLayout compact;
      compact.offsets.resize(ranks);
      end = 0;
      for (int i : peers) {
        const size_t offset = displs[i];
        if (!send && offset < end)
          return flagcxInvalidArgument;
        const size_t overlap = offset < end ? end - offset : 0;
        compact.append(i, offset, counts[i], width, overlap);
        if (compact.offsets[i] > maxOffset)
          return fits ? flagcxSuccess : flagcxInvalidArgument;
        end = std::max(end, offset + counts[i]);
      }
      if (!fits || compact.bytes < bytes)
        *this = std::move(compact);
      return flagcxSuccess;
#endif
    } catch (const std::bad_alloc &) {
      return flagcxSystemError;
    }
  }

  flagcxResult_t transfer(flagcxComm_t comm, flagcxStream_t stream, void *host,
                          void *device, flagcxMemcpyType_t kind) const {
    hostCopyReservation reservation;
    HOST_CHECK(reservation.reserve(comm, stream, bytes));
    flagcxResult_t status = flagcxSuccess;
    for (const auto &span : spans) {
      auto *h = static_cast<char *>(host) + span.packedOffset;
      auto *d = static_cast<char *>(device) + span.deviceOffset;
      status = kind == flagcxMemcpyDeviceToHost
                   ? hostEnqueue(comm, stream, h, d, span.bytes, kind)
                   : hostEnqueue(comm, stream, d, h, span.bytes, kind);
      if (status != flagcxSuccess)
        break;
    }
    return hostFinishCopy(comm, status);
  }
};

flagcxResult_t hostRunnerAlltoAllv(const void *sendbuff, size_t *sendcounts,
                                   size_t *sdispls, void *recvbuff,
                                   size_t *recvcounts, size_t *rdispls,
                                   flagcxDataType_t datatype, flagcxComm_t comm,
                                   flagcxStream_t stream) {
  if (hostSubmissionBlocked(comm))
    return flagcxInvalidUsage;
  uint64_t timers[TIMERS_COLL_COUNT] = {0};
  timers[TIMER_COLL_TOTAL] = clockNano();
  void *buffIn;
  void *buffOut;
  if (comm->rank < 0 || comm->rank >= comm->nranks || !sendcounts ||
      !recvcounts || sendcounts[comm->rank] != recvcounts[comm->rank])
    return flagcxInvalidArgument;
  const auto width = getFlagcxDataTypeSize(datatype);
  hostLayout send, recv;
  HOST_CHECK(
      send.build(sendbuff, sendcounts, sdispls, width, comm->nranks, true));
  HOST_CHECK(
      recv.build(recvbuff, recvcounts, rdispls, width, comm->nranks, false));

  HOST_CHECK(hostCollectiveBuffers(comm, &buffIn, send.bytes, &buffOut,
                                   recv.bytes, timers));

  // Memcpy d2h
  timers[TIMER_COLL_MEM_D2H] = clockNano();
  HOST_CHECK(send.transfer(comm, stream, buffIn, const_cast<void *>(sendbuff),
                           flagcxMemcpyDeviceToHost));
  timers[TIMER_COLL_MEM_D2H] = clockNano() - timers[TIMER_COLL_MEM_D2H];

  // Alltoallv
  timers[TIMER_COLL_COMM] = clockNano();
  HOST_CHECK(cclAdaptors[flagcxCCLAdaptorHost]->alltoAllv(
      buffIn, sendcounts, send.offsets.data(), buffOut, recvcounts,
      recv.offsets.data(), datatype, comm->hostComm, NULL));
  timers[TIMER_COLL_COMM] = clockNano() - timers[TIMER_COLL_COMM];

  // Memcpy h2d
  timers[TIMER_COLL_MEM_H2D] = clockNano();
  HOST_CHECK(
      recv.transfer(comm, stream, buffOut, recvbuff, flagcxMemcpyHostToDevice));
  timers[TIMER_COLL_MEM_H2D] = clockNano() - timers[TIMER_COLL_MEM_H2D];

  hostCollectiveTimings(comm, "AlltoAllv", timers);
  return flagcxSuccess;
}

flagcxResult_t hostRunnerSend(const void *sendbuff, size_t count,
                              flagcxDataType_t datatype, int peer,
                              flagcxComm_t comm, flagcxStream_t stream) {
  if (hostSubmissionBlocked(comm))
    return flagcxInvalidUsage;
  uint64_t timers[TIMERS_COLL_COUNT] = {0};
  timers[TIMER_COLL_TOTAL] = clockNano();
  void *buffIn;
  size_t size;
  HOST_CHECK(hostBytes(count, datatype, &size));

  // step 1: get staged buffer
  timers[TIMER_COLL_ALLOC] = clockNano();
  HOST_CHECK(cclAdaptors[flagcxCCLAdaptorHost]->getStagedBuffer(
      comm->hostComm, &buffIn, size, flagcxHostStageSend));
  timers[TIMER_COLL_ALLOC] = clockNano() - timers[TIMER_COLL_ALLOC];

  // step 2: memcpy d2h
  timers[TIMER_COLL_MEM_D2H] = clockNano();
  HOST_CHECK(
      hostCopy(comm, stream, buffIn, sendbuff, size, flagcxMemcpyDeviceToHost));
  timers[TIMER_COLL_MEM_D2H] = clockNano() - timers[TIMER_COLL_MEM_D2H];

  // step 3: send
  timers[TIMER_COLL_COMM] = clockNano();
  HOST_CHECK(cclAdaptors[flagcxCCLAdaptorHost]->send(
      buffIn, count, datatype, peer, comm->hostComm, NULL));
  timers[TIMER_COLL_COMM] = clockNano() - timers[TIMER_COLL_COMM];

  timers[TIMER_COLL_TOTAL] = clockNano() - timers[TIMER_COLL_TOTAL];
  INFO(FLAGCX_COLL,
       "Flagcx timings - %s Send: rank %d nranks %d total %.2fms (memory "
       "alloc "
       "%.2fms, memory d2h %.2fms, comm %.2fms)",
       cclAdaptors[flagcxCCLAdaptorHost]->name, comm->rank, comm->nranks,
       timers[TIMER_COLL_TOTAL] / 1e6, timers[TIMER_COLL_ALLOC] / 1e6,
       timers[TIMER_COLL_MEM_D2H] / 1e6, timers[TIMER_COLL_COMM] / 1e6);
  return flagcxSuccess;
}

flagcxResult_t hostRunnerRecv(void *recvbuff, size_t count,
                              flagcxDataType_t datatype, int peer,
                              flagcxComm_t comm, flagcxStream_t stream) {
  if (hostSubmissionBlocked(comm))
    return flagcxInvalidUsage;
  uint64_t timers[TIMERS_COLL_COUNT] = {0};
  timers[TIMER_COLL_TOTAL] = clockNano();
  void *buffOut;
  size_t size;
  HOST_CHECK(hostBytes(count, datatype, &size));

  try {
    // Reserve both queue entries before a blocking adaptor advances its
    // receive offset. No allocation is needed after the transport accepts.
    hostReceiveReservation reservation(
        {comm, stream, recvbuff, nullptr, size, false});
    auto *host = cclAdaptors[flagcxCCLAdaptorHost];
    timers[TIMER_COLL_ALLOC] = clockNano();
    HOST_CHECK(host->getStagedBuffer(comm->hostComm, &buffOut, size,
                                     flagcxHostStageRecv));
    timers[TIMER_COLL_ALLOC] = clockNano() - timers[TIMER_COLL_ALLOC];

    timers[TIMER_COLL_COMM] = clockNano();
    HOST_CHECK(
        host->recv(buffOut, count, datatype, peer, comm->hostComm, NULL));
    reservation.commit(buffOut);
  } catch (const std::bad_alloc &) {
    return flagcxSystemError;
  } catch (const std::exception &error) {
    WARN("Host receive submission failed: %s", error.what());
    return flagcxRemoteError;
  } catch (...) {
    return flagcxInternalError;
  }
  timers[TIMER_COLL_COMM] = clockNano() - timers[TIMER_COLL_COMM];

  // step 3: memcpy h2d
  timers[TIMER_COLL_MEM_H2D] = clockNano();
  if (!hostGroup) {
    HOST_CHECK(hostCopy(comm, stream, recvbuff, buffOut, size,
                        flagcxMemcpyHostToDevice));
  }
  timers[TIMER_COLL_MEM_H2D] = clockNano() - timers[TIMER_COLL_MEM_H2D];

  timers[TIMER_COLL_TOTAL] = clockNano() - timers[TIMER_COLL_TOTAL];
  INFO(FLAGCX_COLL,
       "Flagcx timings - %s Recv: rank %d nranks %d total %.2fms (memory "
       "alloc "
       "%.2fms, memory free %.2fms, memory h2d %.2fms, comm %.2fms)",
       cclAdaptors[flagcxCCLAdaptorHost]->name, comm->rank, comm->nranks,
       timers[TIMER_COLL_TOTAL] / 1e6, timers[TIMER_COLL_ALLOC] / 1e6,
       timers[TIMER_COLL_FREE] / 1e6, timers[TIMER_COLL_MEM_H2D] / 1e6,
       timers[TIMER_COLL_COMM] / 1e6);
  return flagcxSuccess;
}

flagcxResult_t hostRunnerGroupStart() {
  if (hostGroup && (hostGroup->closing || hostGroup->depth == INT_MAX))
    return flagcxInvalidUsage;
  if (!hostGroup) {
    hostGroup = new (std::nothrow) hostGroupState;
    if (!hostGroup)
      return flagcxSystemError;
  }
  auto status = cclAdaptors[flagcxCCLAdaptorHost]->groupStart();
  if (status == flagcxSuccess) {
    ++hostGroup->depth;
    INFO(FLAGCX_COLL, "HostRunner GroupStart: depth %d", hostGroup->depth);
  } else if (!hostGroup->depth) {
    delete hostGroup;
    hostGroup = nullptr;
  }
  return status;
}

flagcxResult_t hostGroupState::close() {
  if (!depth && !closing)
    return flagcxInvalidUsage;
  // A failed transport may need to detach, which requires all DMA to be
  // drained. On an outer close retry, make progress before testing eligibility.
  if (closing && depth == 1) {
    auto status = drainCopies();
    if (status != flagcxSuccess)
      return status;
  }
  closing = true;
  if (depth) {
    // Check before transport close: once detached we must be able to retire
    // every reservation without allocating, waiting or touching device data.
    struct flagcxGroupWait *wait = flagcxGroupWaitGet();
    if (wait && wait->detachOwner && !canDetach())
      wait->detachOwner = nullptr;
    auto status = cclAdaptors[flagcxCCLAdaptorHost]->groupEnd();
    if (wait && wait->groupDetached) {
      // The transport still owns its staging. No H2D copy has been posted.
      for (const auto &item : receives)
        --item.comm->hostPendingCopies;
      reset();
      return status;
    }
    if (status != flagcxSuccess)
      return status;
    if (--depth) {
      closing = false;
      return flagcxSuccess;
    }
  }

  // The transport has closed the outer group and reset its offsets. Block
  // new staging acquisitions until every original stream has drained.
  auto drainStatus = drainCopies();
  if (drainStatus != flagcxSuccess)
    return drainStatus;
  // From here on, only the ordered receive queue owns reservations.
  // Its drain retries must not be mistaken for immediate transfers.
  participants.clear();
  while (nextReceive < receives.size()) {
    auto &item = receives[nextReceive];
    if (!item.enqueued) {
      // An earlier enqueue attempt may itself have left a pending copy.
      auto status = hostDrain(item.comm);
      if (status != flagcxSuccess)
        return status;
      status = hostEnqueue(item.comm, item.stream, item.dst, item.staging,
                           item.bytes, flagcxMemcpyHostToDevice);
      if (status != flagcxSuccess) {
        (void)hostDrain(item.comm);
        HOST_CHECK(status);
      }
      item.enqueued = true;
    }
    auto status = hostDrain(item.comm);
    if (status != flagcxSuccess)
      return status;
    --item.comm->hostPendingCopies;
    ++nextReceive;
  }
  INFO(FLAGCX_COLL, "HostRunner GroupEnd: %zu receives completed", nextReceive);
  reset();
  return flagcxSuccess;
}

flagcxResult_t hostRunnerGroupEnd() {
  if (!hostGroup)
    return flagcxInvalidUsage;
  auto status = hostGroup->close();
  // A detached transport also consumes the boundary even on error.
  if (!hostGroup->depth && !hostGroup->closing) {
    delete hostGroup;
    hostGroup = nullptr;
  }
  return status;
}

#undef HOST_CHECK

struct flagcxRunner hostRunner = {
    // Communication functions
    hostRunnerReduce, hostRunnerGather, hostRunnerScatter, hostRunnerBroadcast,
    hostRunnerAllReduce, hostRunnerReduceScatter, hostRunnerAllGather,
    hostRunnerAlltoAll, hostRunnerAlltoAllv, hostRunnerSend, hostRunnerRecv,
    // Group semantics
    hostRunnerGroupStart, hostRunnerGroupEnd};
