/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_P2P_IPC_CLEANUP_H_
#define FLAGCX_P2P_IPC_CLEANUP_H_

#include <new>
#include <time.h>

// Rollback may run during stack unwinding. Convert exceptions at each
// provider boundary so the next query or cleanup step can still run.
template <typename Fn>
static inline flagcxResult_t
flagcxP2pIpcDeviceCall(Fn &&call, bool *threw = nullptr) noexcept {
  if (threw)
    *threw = false;
  flagcxResult_t result;
  try {
    return call();
  } catch (const std::bad_alloc &) {
    result = flagcxSystemError;
  } catch (...) {
    result = flagcxUnhandledDeviceError;
  }
  if (threw)
    *threw = true;
  return result;
}

// The caller reserves all slots before opening the first mapping. A plugin
// publishing a non-null pointer transfers ownership, including on exception.
// Built-in runtime APIs only guarantee a valid output on a successful return.
template <typename Xfer>
static bool flagcxP2pOpenIpcMapping(Xfer &xfer, flagcxIpcMemHandle_t handle) {
  if (!deviceAdaptor || !deviceAdaptor->ipcMemHandleOpen ||
      !deviceAdaptor->ipcMemHandleClose)
    return false;
  xfer.openedIpcPtrs.push_back(nullptr);
  auto &mapping = xfer.openedIpcPtrs.back();
  bool threw = false;
  const auto result = flagcxP2pIpcDeviceCall(
      [&] { return deviceAdaptor->ipcMemHandleOpen(handle, &mapping); },
      &threw);
  if (result != flagcxSuccess && !threw &&
      deviceAdaptor == flagcxBuiltinDeviceAdaptor)
    mapping = nullptr;
  return result == flagcxSuccess && mapping;
}

// The tail event may never be recorded. Check the empty private stream
// before any IOV is copied, including when plugins install unsupported stubs.
static inline bool canRetireIpcStream(flagcxStream_t stream) noexcept {
  const auto works = [stream](flagcxResult_t (*probe)(flagcxStream_t)) {
    return probe && flagcxP2pIpcDeviceCall([&] { return probe(stream); }) ==
                        flagcxSuccess;
  };
  return works(deviceAdaptor->streamQuery) ||
         works(deviceAdaptor->streamSynchronize);
}

// A query error is not proof of retirement. Keep it for Test even if a
// second query confirms that the device has stopped touching the buffers.
static inline void rememberIpcError(flagcxResult_t &first, flagcxResult_t rc) {
  if (first == flagcxSuccess && rc != flagcxInProgress && rc != flagcxSuccess)
    first = rc;
}

// A plugin may consume the handle even when returning an error. Only retry
// operations whose implementation explicitly retains ownership on failure.
template <typename Handle>
static flagcxResult_t
releaseIpcHandle(Handle &handle, flagcxResult_t (*release)(Handle),
                 bool retryable, const char *name) noexcept {
  if (!handle)
    return flagcxSuccess;
  bool threw = false;
  auto status =
      release ? flagcxP2pIpcDeviceCall([&] { return release(handle); }, &threw)
              : flagcxInternalError;
  if (status != flagcxSuccess) {
    // A finished transfer cannot be returned to the caller as pending.
    if (status == flagcxInProgress)
      status = flagcxUnhandledDeviceError;
    // A throw leaves ownership unknown even for a normally retryable handle.
    const bool retry = release && retryable && !threw;
    const auto finalStatus =
        retry ? flagcxP2pIpcDeviceCall([&] { return release(handle); })
              : status;
    WARN("P2P IPC %s failed handle=%p error=%d retried=%d finalStatus=%d", name,
         (void *)handle, int(status), int(retry), int(finalStatus));
  }
  handle = nullptr;
  return status;
}

template <typename Xfer>
static flagcxResult_t cleanupIpcXfer(Xfer *xfer) noexcept {
  if (!deviceAdaptor)
    return flagcxInternalError;
  const bool builtin = deviceAdaptor == flagcxBuiltinDeviceAdaptor;
  // CANN keeps its last import reference if the native close fails.
#ifdef USE_ASCEND_ADAPTOR
  const bool retryMapping = builtin;
#else
  const bool retryMapping = false;
#endif
  flagcxResult_t result = flagcxSuccess;
  for (auto &ptr : xfer->openedIpcPtrs)
    rememberIpcError(result,
                     releaseIpcHandle(ptr, deviceAdaptor->ipcMemHandleClose,
                                      retryMapping, "mapping close"));
  xfer->openedIpcPtrs.clear();
  rememberIpcError(result,
                   releaseIpcHandle(xfer->event, deviceAdaptor->eventDestroy,
                                    builtin, "event destroy"));
  rememberIpcError(result,
                   releaseIpcHandle(xfer->stream, deviceAdaptor->streamDestroy,
                                    builtin, "stream destroy"));
  return result;
}

template <typename Xfer>
static flagcxResult_t queryIpcCompletion(Xfer *xfer, bool recorded,
                                         bool retiring,
                                         flagcxResult_t &first) noexcept {
  flagcxResult_t status = flagcxInternalError;
  if (recorded && xfer->event && deviceAdaptor->eventQuery) {
    status = flagcxP2pIpcDeviceCall(
        [&] { return deviceAdaptor->eventQuery(xfer->event); });
    if (status == flagcxSuccess || (!retiring && status == flagcxInProgress))
      return status;
    rememberIpcError(first, status);
  }
  if (xfer->stream && deviceAdaptor->streamQuery)
    status = flagcxP2pIpcDeviceCall(
        [&] { return deviceAdaptor->streamQuery(xfer->stream); });
  rememberIpcError(first, status);
  return status;
}

// The shared worker never blocks. Only a rollback, a blocking caller or the
// owning Engine's retirement thread may synchronize a stream.
// Polling a busy stream permits backoff and diagnostics without entering a
// potentially blocking SDK call. An unrecorded event is never queried.
class flagcxP2pIpcWait {
public:
  static constexpr int queryErrorLimit = 3;

  template <typename Xfer>
  bool progress(Xfer *xfer, bool recorded) noexcept {
    const auto status = queryIpcCompletion(xfer, recorded, true, first);
    if (status == flagcxSuccess)
      return true;
    last = status;
    if (deviceAdaptor->streamQuery) {
      if (status == flagcxInProgress) {
        queryErrors = 0;
        return false;
      }
      if (queryErrors < queryErrorLimit)
        ++queryErrors;
      if (queryErrors < queryErrorLimit)
        return false;
    }
    if (deviceAdaptor->streamSynchronize) {
      last = flagcxP2pIpcDeviceCall(
          [&] { return deviceAdaptor->streamSynchronize(xfer->stream); });
      rememberIpcError(first, last);
      return last == flagcxSuccess;
    }
    return false;
  }

  template <typename Xfer>
  void retry(Xfer *xfer, int gpu, const char *operation, int &delay) noexcept {
    const auto elapsed = nowMs() - start;
    if (elapsed >= nextWarning) {
      WARN("P2P IPC %s still pending after %lld ms gpu=%d conn=%p stream=%p "
           "event=%p firstError=%d lastStatus=%d",
           operation, elapsed, gpu, (void *)xfer->conn, (void *)xfer->stream,
           (void *)xfer->event, int(first), int(last));
      nextWarning = elapsed < 10000   ? 10000
                    : elapsed < 60000 ? 60000
                                      : elapsed + 60000;
    }
    const timespec interval{0, delay * 1000000L};
    (void)nanosleep(&interval, nullptr);
    if (delay < 32)
      delay *= 2;
  }

  ~flagcxP2pIpcWait() {
    if (nextWarning != 1000)
      INFO(FLAGCX_P2P, "P2P IPC wait ended after %lld ms firstError=%d",
           nowMs() - start, int(first));
  }

  flagcxResult_t first = flagcxSuccess;
  flagcxResult_t last = flagcxSuccess;

private:
  static long long nowMs() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000LL + ts.tv_nsec / 1000000;
  }
  long long start = nowMs();
  long long nextWarning = 1000;
  int queryErrors = 0;
};

// No ID is returned on failure. The caller may reuse either buffer as soon as
// we return, so retain the submission guard, mappings and pins until the last
// possible copy has retired. Never wait under an index or worker lock.
template <typename Xfer>
class flagcxP2pIpcRollback {
public:
  flagcxP2pIpcRollback(Xfer &pending, int gpu, bool write)
      : xfer(&pending), gpu(gpu), write(write) {}
  flagcxP2pIpcRollback(const flagcxP2pIpcRollback &) = delete;
  flagcxP2pIpcRollback &operator=(const flagcxP2pIpcRollback &) = delete;

  void published() { xfer = nullptr; }
  void copyStarted() { submitted = true; }
  void failed(flagcxResult_t status) { failure = status; }
  void tailRecorded() { recorded = true; }

  ~flagcxP2pIpcRollback() noexcept {
    if (!xfer)
      return;
    if (submitted) {
      flagcxP2pIpcWait wait;
      wait.first = failure;
      int failures = 0;
      bool reported = false;
      int delay = 1;
      while (!wait.progress(xfer, recorded)) {
        // A stream may lose its query/sync capability after the empty
        // stream probe. Try to establish a new tail on the private event.
        // It is safe to query only after a successful record.
        if (wait.last == flagcxInProgress)
          failures = 0;
        else if (++failures >= flagcxP2pIpcWait::queryErrorLimit) {
          failures = 0;
          if (!recorded && deviceAdaptor->eventQuery)
            recorded =
                flagcxP2pIpcDeviceCall([&] {
                  return deviceAdaptor->eventRecord(xfer->event, xfer->stream);
                }) == flagcxSuccess;
          // Signal loss of progress without releasing the unpublished copy.
          // Both activity guards outlive this rollback.
          if (!reported) {
            xfer->conn->transfers.beginFailedRollback();
            xfer->conn->engine->transfers.beginFailedRollback();
            reported = true;
          }
        }
        wait.retry(xfer, gpu, write ? "write rollback" : "read rollback",
                   delay);
      }
      if (reported) {
        xfer->conn->transfers.endFailedRollback();
        xfer->conn->engine->transfers.endFailedRollback();
      }
    }
    (void)cleanupIpcXfer(xfer);
  }

private:
  Xfer *xfer;
  int gpu;
  bool write;
  // An exception while publishing a recorded copy is a submission failure.
  flagcxResult_t failure = flagcxSystemError;
  bool submitted = false;
  bool recorded = false;
};

#endif
