#include "launch_kernel.h"
#include "group.h"
#include <climits>
#include <map>
#include <stdio.h>

flagcxLaunchFunc_t deviceAsyncKernel = NULL;
flagcxDeviceSemaphoreBufferPool deviceSemaphoreBufferPool;

FLAGCX_PARAM(SemaphoreBufferPoolCapacity, "SEMAPHORE_BUFFER_POOL_CAPACITY", 32);

flagcxDeviceSemaphoreBufferPool::flagcxDeviceSemaphoreBufferPool()
    : capacity(0), chunks(NULL), pending(NULL) {}

flagcxDeviceSemaphoreBufferPool::~flagcxDeviceSemaphoreBufferPool() {
  (void)clear();
}

flagcxResult_t flagcxDeviceSemaphoreBufferPool::getSlotId(int *id) {
  if (id == NULL)
    return flagcxInvalidArgument;
  flagcxResult_t result = flagcxSuccess;
  *id = -1;
  PTHREADCHECKGOTO(pthread_mutex_lock(&mutex), "pthread_mutex_lock", result,
                   exit);
  for (;;) {
    for (Chunk *chunk = chunks; chunk != NULL; chunk = chunk->next) {
      for (int i = 0; i < chunk->capacity; ++i) {
        if (chunk->inUse[i])
          continue;
        chunk->inUse[i] = 1;
        memset(chunk->signals + (size_t)FLAGCX_SIGNALS_PER_SEMAPHORE * i, 0,
               FLAGCX_SIGNALS_PER_SEMAPHORE * sizeof(int));
        *id = chunk->first + i;
        goto unlock;
      }
    }
    FLAGCXCHECKGOTO(grow(), result, unlock);
    if (result != flagcxSuccess)
      goto unlock;
  }
unlock:
  pthread_mutex_unlock(&mutex);
exit:
  return result;
}

flagcxResult_t flagcxDeviceSemaphoreBufferPool::grow() {
  if (pending == NULL) {
    int count = flagcxParamSemaphoreBufferPoolCapacity();
    if (count <= 0 || count > INT_MAX - capacity ||
        (size_t)count > SIZE_MAX / FLAGCX_SIGNALS_PER_SEMAPHORE / sizeof(int))
      return flagcxInvalidArgument;
    pending = (Chunk *)calloc(1, sizeof(Chunk));
    if (pending == NULL)
      return flagcxSystemError;
    pending->capacity = count;
    pending->first = capacity;
  }
  if (pending->inUse == NULL) {
    pending->inUse = (int *)calloc(pending->capacity, sizeof(int));
    if (pending->inUse == NULL)
      return flagcxSystemError;
  }
  if (!pending->allocated) {
    // Some adaptors return an owner even when allocation fails. Retain it
    // until cleanup succeeds; never publish it as a usable signal buffer.
    if (pending->signals != NULL) {
      flagcxResult_t result =
          deviceAdaptor->deviceFree(pending->signals, flagcxMemHost, NULL);
      if (result != flagcxSuccess)
        return result;
      pending->signals = NULL;
    }
    flagcxResult_t result = deviceAdaptor->deviceMalloc(
        (void **)&pending->signals,
        (size_t)pending->capacity * FLAGCX_SIGNALS_PER_SEMAPHORE * sizeof(int),
        flagcxMemHost, NULL);
    if (result != flagcxSuccess)
      return result;
    if (pending->signals == NULL)
      return flagcxSystemError;
    pending->allocated = 1;
  }
  flagcxResult_t result =
      deviceAdaptor->hostGetDevicePointer(&pending->dSignals, pending->signals);
  if (result != flagcxSuccess)
    return result;
  if (pending->dSignals == NULL)
    return flagcxSystemError;
  capacity += pending->capacity;
  pending->next = chunks;
  chunks = pending;
  pending = NULL;
  return flagcxSuccess;
}

flagcxDeviceSemaphoreBufferPool::Chunk *
flagcxDeviceSemaphoreBufferPool::findChunk(int id) {
  for (Chunk *chunk = chunks; chunk != NULL; chunk = chunk->next)
    if (id >= chunk->first && id - chunk->first < chunk->capacity)
      return chunk;
  assert(false);
  return NULL;
}

flagcxResult_t flagcxDeviceSemaphoreBufferPool::releaseSlot(int id) {
  flagcxResult_t result = flagcxSuccess;
  PTHREADCHECKGOTO(pthread_mutex_lock(&mutex), "pthread_mutex_lock", result,
                   exit);
  {
    Chunk *chunk = findChunk(id);
    if (chunk == NULL || !chunk->inUse[id - chunk->first])
      result = flagcxInvalidUsage;
    else
      chunk->inUse[id - chunk->first] = 0;
  }
  pthread_mutex_unlock(&mutex);
exit:
  return result;
}

flagcxResult_t flagcxDeviceSemaphoreBufferPool::clear() {
  flagcxResult_t result = flagcxSuccess;
  PTHREADCHECKGOTO(pthread_mutex_lock(&mutex), "pthread_mutex_lock", result,
                   exit);
  for (Chunk *chunk = chunks; chunk != NULL; chunk = chunk->next)
    for (int i = 0; i < chunk->capacity; ++i)
      if (chunk->inUse[i]) {
        result = flagcxInProgress;
        goto unlock;
      }
  {
    Chunk **lists[] = {&pending, &chunks};
    for (unsigned int i = 0; i < 2; ++i) {
      Chunk **list = lists[i];
      while (*list != NULL) {
        Chunk *chunk = *list;
        if (chunk->signals != NULL) {
          FLAGCXCHECKGOTO(
              deviceAdaptor->deviceFree(chunk->signals, flagcxMemHost, NULL),
              result, unlock);
          if (result != flagcxSuccess)
            goto unlock;
        }
        *list = chunk->next;
        free(chunk->inUse);
        free(chunk);
      }
    }
  }
  capacity = 0;
unlock:
  pthread_mutex_unlock(&mutex);
exit:
  return result;
}

int *flagcxDeviceSemaphoreBufferPool::getHostPtr(int id) {
  pthread_mutex_lock(&mutex);
  Chunk *chunk = findChunk(id);
  int *pointer = chunk->signals +
                 (size_t)FLAGCX_SIGNALS_PER_SEMAPHORE * (id - chunk->first);
  pthread_mutex_unlock(&mutex);
  return pointer;
}
void *flagcxDeviceSemaphoreBufferPool::getDevicePtr(int id) {
  pthread_mutex_lock(&mutex);
  Chunk *chunk = findChunk(id);
  void *pointer =
      (char *)chunk->dSignals +
      (size_t)FLAGCX_SIGNALS_PER_SEMAPHORE * (id - chunk->first) * sizeof(int);
  pthread_mutex_unlock(&mutex);
  return pointer;
}

void cpuAsyncKernel(void *args) {
  struct flagcxGroupCallback *context = (struct flagcxGroupCallback *)args;
  struct flagcxHostSemaphore *semaphore = context->semaphore;
  semaphore->runCallback();
  __atomic_store_n(&context->finished, 1, __ATOMIC_RELEASE);
  // Last object access: proxy owners cannot retire before this reference drops.
  __atomic_fetch_sub(&semaphore->callbacks, 1, __ATOMIC_RELEASE);
}

static pthread_mutex_t semaphoreOwnerMutex = PTHREAD_MUTEX_INITIALIZER;
flagcxResult_t flagcxReleaseSemaphore(std::shared_ptr<flagcxSemaphore> *owner) {
  flagcxResult_t result = flagcxSuccess;
  PTHREADCHECKGOTO(pthread_mutex_lock(&semaphoreOwnerMutex),
                   "pthread_mutex_lock", result, exit);
  if (*owner && owner->use_count() == 1) {
    result = (*owner)->release();
    if (result != flagcxSuccess)
      goto unlock;
  }
  owner->reset();
unlock:
  pthread_mutex_unlock(&semaphoreOwnerMutex);
exit:
  return result;
}

flagcxResult_t flagcxSemaphore::releaseDefaultStream() {
  if (ownedDefaultStream != NULL) {
    {
      flagcxResult_t cleanupStatus =
          (deviceAdaptor->streamFree(ownedDefaultStream));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    ownedDefaultStream = NULL;
  }
  return flagcxSuccess;
}

void flagcxSemaphore::cancelNotifications(flagcxResult_t error) {
  pthread_mutex_lock(&notificationMutex);
  if (!isCancelled()) {
    recordNotificationError(error == flagcxSuccess || error == flagcxInProgress
                                ? flagcxUnhandledDeviceError
                                : error);
    __atomic_store_n(&notificationCancelled, true, __ATOMIC_RELEASE);
  }
  pthread_mutex_unlock(&notificationMutex);
}

flagcxResult_t flagcxSemaphore::drainNotifications() {
  return isSealed() ? flagcxSuccess : flagcxInProgress;
}

void flagcxHostSemaphore::runCallback() {
  int expected = 0;
  if (__atomic_compare_exchange_n(&callbackStarted, &expected, 1, false,
                                  __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
    if (!isCancelled()) {
      signalStart();
      wait();
    }
  } else {
    while (!isCancelled() && __atomic_load_n(&counter, __ATOMIC_ACQUIRE) != 0)
      sched_yield();
  }
}

flagcxResult_t flagcxHostSemaphore::drainNotifications() {
  {
    flagcxResult_t cleanupStatus = (flagcxSemaphore::drainNotifications());
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  for (struct flagcxGroupCallback *context = callbackContexts; context != NULL;
       context = context->next) {
    // A rejected launch accepted no callback. Accepted callbacks alone drop
    // their own reference at their final access, independently of the stream.
    if (!context->submitted &&
        __atomic_exchange_n(&context->finished, 1, __ATOMIC_ACQ_REL) == 0)
      __atomic_fetch_sub(&callbacks, 1, __ATOMIC_RELEASE);
  }
  return __atomic_load_n(&callbacks, __ATOMIC_ACQUIRE) == 0 ? flagcxSuccess
                                                            : flagcxInProgress;
}

flagcxResult_t flagcxHostSemaphore::release() {
  {
    flagcxResult_t cleanupStatus = (drainNotifications());
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (__atomic_load_n(&callbacks, __ATOMIC_ACQUIRE) != 0)
    return flagcxInProgress;
  for (size_t i = 0; i < events.size(); ++i) {
    if (events[i] == NULL)
      continue;
    {
      flagcxResult_t cleanupStatus = (deviceAdaptor->eventDestroy(events[i]));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    events[i] = NULL;
  }
  {
    flagcxResult_t cleanupStatus = (releaseDefaultStream());
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  while (callbackContexts != NULL) {
    struct flagcxGroupCallback *context = callbackContexts;
    callbackContexts = context->next;
    free(context);
  }
  notificationStreams.clear();
  return flagcxSuccess;
}

void flagcxDeviceSemaphore::cancelNotifications(flagcxResult_t error) {
  pthread_mutex_lock(&signalMutex);
  flagcxSemaphore::cancelNotifications(error);
  if (signals != NULL)
    __atomic_store_n(signals + FLAGCX_SIGNAL_COUNTER_OFFSET, 0,
                     __ATOMIC_RELEASE);
  pthread_mutex_unlock(&signalMutex);
}
flagcxResult_t
flagcxDeviceSemaphore::captureCancellationCompletion(flagcxStream_t stream) {
  if (!notificationAttempted || completionArmed)
    return flagcxSuccess;
  if (headEvent == NULL || stream == NULL)
    return flagcxInProgress;
  {
    flagcxResult_t cleanupStatus =
        (deviceAdaptor->eventRecord(headEvent, stream));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  __atomic_store_n(&completionArmed, true, __ATOMIC_RELEASE);
  return flagcxSuccess;
}
flagcxResult_t flagcxDeviceSemaphore::drainNotifications() {
  {
    flagcxResult_t cleanupStatus = (flagcxSemaphore::drainNotifications());
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (!isCancelled() || __atomic_load_n(&completionDrained, __ATOMIC_ACQUIRE))
    return flagcxSuccess;
  if (notificationAttempted || completionArmed) {
    if (!__atomic_load_n(&completionArmed, __ATOMIC_ACQUIRE))
      return flagcxInProgress;
    flagcxResult_t result = deviceAdaptor->eventQuery(headEvent);
    recordNotificationError(result);
    if (result != flagcxSuccess)
      return result;
  }
  __atomic_store_n(&completionDrained, true, __ATOMIC_RELEASE);
  return flagcxSuccess;
}
flagcxResult_t flagcxDeviceSemaphore::release() {
  {
    flagcxResult_t cleanupStatus = (drainNotifications());
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (!notificationStreams.empty() && !pollEnd())
    return flagcxInProgress;
  // Preserve completion proof before event destruction can partly succeed.
  __atomic_store_n(&completionDrained, true, __ATOMIC_RELEASE);
  for (size_t i = 0; i < events.size(); ++i) {
    if (events[i] == NULL)
      continue;
    {
      flagcxResult_t cleanupStatus = (deviceAdaptor->eventDestroy(events[i]));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    events[i] = NULL;
  }
  {
    flagcxResult_t cleanupStatus = (releaseDefaultStream());
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (slotId >= 0) {
    {
      flagcxResult_t cleanupStatus =
          (deviceSemaphoreBufferPool.releaseSlot(slotId));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    slotId = -1;
  }
  notificationStreams.clear();
  headEvent = NULL;
  return flagcxSuccess;
}
void flagcxStreamValueSemaphore::cancelNotifications(flagcxResult_t error) {
  flagcxSemaphore::cancelNotifications(error);
  // Rejected operations cannot decrement their counters. Release an accepted
  // device wait explicitly, retaining its storage until the event completes.
  if (signals != NULL)
    __atomic_store_n(signals + 1, uint64_t(1), __ATOMIC_RELEASE);
}
flagcxResult_t flagcxStreamValueSemaphore::captureCancellationCompletion(
    flagcxStream_t stream) {
  if (!__atomic_load_n(&completionUnsafe, __ATOMIC_ACQUIRE))
    return flagcxSuccess;
  if (completionEvent == NULL || stream == NULL)
    return flagcxInProgress;
  {
    flagcxResult_t cleanupStatus =
        (deviceAdaptor->eventRecord(completionEvent, stream));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (__atomic_load_n(&diagnosticPending, __ATOMIC_ACQUIRE)) {
    flagcxResult_t result =
        deviceAdaptor->eventRecord(diagnosticTailEvent, stream);
    if (result != flagcxSuccess)
      return result;
  }
  __atomic_store_n(&completionState, 1, __ATOMIC_RELEASE);
  __atomic_store_n(&completionUnsafe, false, __ATOMIC_RELEASE);
  return flagcxSuccess;
}
flagcxResult_t flagcxStreamValueSemaphore::drainNotifications() {
  {
    flagcxResult_t cleanupStatus = (flagcxSemaphore::drainNotifications());
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (!isCancelled())
    return flagcxSuccess;
  if (__atomic_load_n(&completionUnsafe, __ATOMIC_ACQUIRE))
    return flagcxInProgress;
  const int state = __atomic_load_n(&completionState, __ATOMIC_ACQUIRE);
  if (state == 1) {
    flagcxResult_t result = deviceAdaptor->eventQuery(completionEvent);
    recordNotificationError(result);
    if (result != flagcxSuccess)
      return result;
  }
  markCompletionDrained();
  return flagcxSuccess;
}
flagcxResult_t flagcxStreamValueSemaphore::release() {
  {
    flagcxResult_t cleanupStatus = (drainNotifications());
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (__atomic_load_n(&completionUnsafe, __ATOMIC_ACQUIRE))
    return flagcxInProgress;
  if (completionEvent != NULL) {
    if (!pollEnd())
      return flagcxInProgress;
    markCompletionDrained();
    {
      flagcxResult_t cleanupStatus =
          (deviceAdaptor->eventDestroy(completionEvent));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    completionEvent = NULL;
  }
  // The original completion event precedes after_event. It must not authorize
  // freeing storage that a later diagnostic write can still access.
  {
    flagcxResult_t result = drainDiagnostics();
    if (result != flagcxSuccess)
      return result;
  }
  if (diagnosticTailEvent != nullptr) {
    flagcxResult_t result = deviceAdaptor->eventDestroy(diagnosticTailEvent);
    if (result != flagcxSuccess)
      return result;
    diagnosticTailEvent = nullptr;
  }
  for (size_t i = 0; i < events.size(); ++i) {
    if (events[i] == NULL)
      continue;
    {
      flagcxResult_t cleanupStatus = (deviceAdaptor->eventDestroy(events[i]));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    events[i] = NULL;
  }
  {
    flagcxResult_t cleanupStatus = (releaseDefaultStream());
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  streamValueBufferPool.release(signals);
  signals = NULL;
  diagnosticMarkers = nullptr;
  dDiagnosticMarkers = nullptr;
  __atomic_store_n(&diagnosticReady, false, __ATOMIC_RELEASE);
  notificationStreams.clear();
  return flagcxSuccess;
}

flagcxStreamValueBufferPool streamValueBufferPool;

flagcxStreamValueBufferPool::~flagcxStreamValueBufferPool() {
  flagcxResult_t result = clear();
  if (result != flagcxSuccess)
    WARN("Failed to clear stream-value semaphore pool: %d", result);
}

flagcxResult_t flagcxStreamValueBufferPool::clear() {
  std::lock_guard<std::mutex> lock(mutex);
  for (const auto &chunk : chunks) {
    for (int slot = 0; slot < chunk.capacity; ++slot) {
      if (chunk.inUse[slot] != 0)
        return flagcxInvalidUsage;
    }
  }
  while (!chunks.empty()) {
    Chunk &chunk = chunks.back();
    if (chunk.diagnosticMarkers != nullptr) {
      flagcxResult_t result = deviceAdaptor->deviceFree(chunk.diagnosticMarkers,
                                                        flagcxMemHost, nullptr);
      if (result != flagcxSuccess)
        return result;
      chunk.diagnosticMarkers = nullptr;
      chunk.dDiagnosticMarkers = nullptr;
      chunk.diagnosticAllocated = false;
    }
    flagcxResult_t result =
        deviceAdaptor->deviceFree(chunk.signals, flagcxMemHost, nullptr);
    if (result != flagcxSuccess)
      return result;
    free(chunk.inUse);
    chunks.pop_back();
  }
  return flagcxSuccess;
}

namespace {

std::mutex streamValueProbeMutex;
std::map<const flagcxDeviceAdaptor *, std::map<int, bool>>
    streamValueProbeCache;

struct flagcxStreamValueProbeResources {
  flagcxStreamValueProbeResources *next;
  flagcxDeviceAdaptor *adaptor;
  int device;
  flagcxStream_t stream;
  uint64_t *hostValue;
  bool writeQueued;
};
flagcxStreamValueProbeResources *pendingProbes;

static flagcxResult_t releaseProbe(flagcxStreamValueProbeResources *probe) {
  if (probe->writeQueued) {
    flagcxResult_t result = probe->adaptor->streamSynchronize(probe->stream);
    if (result != flagcxSuccess)
      return result;
    probe->writeQueued = false;
  }
  if (probe->hostValue != NULL) {
    flagcxResult_t result =
        probe->adaptor->deviceFree(probe->hostValue, flagcxMemHost, NULL);
    if (result != flagcxSuccess)
      return result;
    probe->hostValue = NULL;
  }
  if (probe->stream != NULL) {
    flagcxResult_t result = probe->adaptor->streamDestroy(probe->stream);
    if (result != flagcxSuccess)
      return result;
    probe->stream = NULL;
  }
  return flagcxSuccess;
}
static flagcxResult_t retryProbes(flagcxDeviceAdaptor *adaptor, int device) {
  auto **link = &pendingProbes;
  while (*link != NULL) {
    auto *probe = *link;
    if (probe->adaptor != adaptor || probe->device != device) {
      link = &probe->next;
      continue;
    }
    flagcxResult_t result = releaseProbe(probe);
    if (result != flagcxSuccess)
      return result;
    *link = probe->next;
    free(probe);
  }
  return flagcxSuccess;
}

// The stream is private to this probe. A failed drain retains its owner and
// prevents plugin unload; no device-wide fallback can wait for unrelated work.
flagcxResult_t probeStreamValueOps(flagcxDeviceAdaptor *adaptor, int device) {
  flagcxResult_t result = retryProbes(adaptor, device);
  if (result != flagcxSuccess)
    return result;
  auto *probe = (flagcxStreamValueProbeResources *)calloc(
      1, sizeof(flagcxStreamValueProbeResources));
  if (probe == NULL)
    return flagcxSystemError;
  probe->adaptor = adaptor;
  probe->device = device;
  probe->next = pendingProbes;
  pendingProbes = probe;
  result = adaptor->streamCreate(&probe->stream);
  if (result == flagcxSuccess && probe->stream == NULL)
    result = flagcxSystemError;
  if (result == flagcxSuccess)
    result = adaptor->deviceMalloc((void **)&probe->hostValue, sizeof(uint64_t),
                                   flagcxMemHost, NULL);
  if (result == flagcxSuccess && probe->hostValue == NULL)
    result = flagcxSystemError;
  void *deviceValue = NULL;
  if (result == flagcxSuccess) {
    *probe->hostValue = 0;
    result = adaptor->hostGetDevicePointer(&deviceValue, probe->hostValue);
    if (result == flagcxSuccess && deviceValue == NULL)
      result = flagcxSystemError;
  }
  if (result == flagcxSuccess) {
    result = adaptor->streamWriteValue64(probe->stream, deviceValue, 1, 0);
    probe->writeQueued = result == flagcxSuccess;
  }
  if (result == flagcxSuccess)
    result = adaptor->streamWaitValue64(probe->stream, deviceValue, 1, 0);
  flagcxResult_t cleanup = retryProbes(adaptor, device);
  return cleanup == flagcxSuccess ? result : cleanup;
}

} // namespace

flagcxResult_t flagcxStreamValueSupported(bool *supported) {
  if (supported == nullptr)
    return flagcxInvalidArgument;
  *supported = false;
  flagcxDeviceAdaptor *adaptor = deviceAdaptor;
  if (adaptor == nullptr || adaptor->streamWaitValue64 == nullptr ||
      adaptor->streamWriteValue64 == nullptr ||
      adaptor->hostGetDevicePointer == nullptr)
    return flagcxSuccess;

  int device = -1;
  FLAGCXCHECK(adaptor->getDevice(&device));
  std::lock_guard<std::mutex> lock(streamValueProbeMutex);
  auto &devices = streamValueProbeCache[adaptor];
  auto found = devices.find(device);
  if (found != devices.end()) {
    *supported = found->second;
    return flagcxSuccess;
  }

  flagcxResult_t result = probeStreamValueOps(adaptor, device);
  if (result == flagcxNotSupported) {
    devices[device] = false;
    return flagcxSuccess;
  }
  if (result != flagcxSuccess)
    return result;
  devices[device] = true;
  *supported = true;
  return flagcxSuccess;
}

flagcxResult_t flagcxStreamValueProbeCleanup() {
  std::lock_guard<std::mutex> lock(streamValueProbeMutex);
  while (pendingProbes != NULL) {
    auto *probe = pendingProbes;
    flagcxResult_t result = probe->adaptor->setDevice(probe->device);
    if (result != flagcxSuccess)
      return result;
    result = retryProbes(probe->adaptor, probe->device);
    if (result != flagcxSuccess)
      return result;
  }
  return flagcxSuccess;
}

void flagcxClearStreamValueProbeCache() {
  std::lock_guard<std::mutex> lock(streamValueProbeMutex);
  streamValueProbeCache.clear();
}

flagcxResult_t flagcxStreamValueBufferPool::grow() {
  Chunk chunk{};
  chunk.capacity = flagcxParamSemaphoreBufferPoolCapacity();
  if (chunk.capacity < 1) {
    chunk.capacity = 1;
  }
  flagcxResult_t result = deviceAdaptor->deviceMalloc(
      reinterpret_cast<void **>(&chunk.signals),
      static_cast<size_t>(chunk.capacity) * 2 * sizeof(uint64_t), flagcxMemHost,
      nullptr);
  if (result != flagcxSuccess)
    return result;
  if (chunk.signals == nullptr)
    return flagcxSystemError;
  result = deviceAdaptor->hostGetDevicePointer(&chunk.dSignals, chunk.signals);
  if (result != flagcxSuccess || chunk.dSignals == nullptr) {
    deviceAdaptor->deviceFree(chunk.signals, flagcxMemHost, nullptr);
    return result == flagcxSuccess ? flagcxSystemError : result;
  }
  result = flagcxCalloc(&chunk.inUse, chunk.capacity);
  if (result != flagcxSuccess) {
    deviceAdaptor->deviceFree(chunk.signals, flagcxMemHost, nullptr);
    return result;
  }
  chunks.push_back(chunk);
  return prepareDiagnostics(chunks.back());
}

flagcxResult_t flagcxStreamValueBufferPool::prepareDiagnostics(Chunk &chunk) {
  const char *enabled = flagcxGetEnv("FLAGCX_STREAM_VALUE_DIAGNOSTICS");
  if (enabled == nullptr || strcmp(enabled, "1") != 0)
    return flagcxSuccess;
  // UniRunner reserves slots before starting the resident executor. Keep
  // mapped allocations out of enqueueCompletion, where they could serialize
  // with that kernel and introduce a new wait into the reproducer.
  if (!chunk.diagnosticAllocated) {
    if (chunk.diagnosticMarkers != nullptr) {
      flagcxResult_t result = deviceAdaptor->deviceFree(chunk.diagnosticMarkers,
                                                        flagcxMemHost, nullptr);
      if (result != flagcxSuccess)
        return result;
      chunk.diagnosticMarkers = nullptr;
    }
    flagcxResult_t result = deviceAdaptor->deviceMalloc(
        reinterpret_cast<void **>(&chunk.diagnosticMarkers),
        static_cast<size_t>(chunk.capacity) * diagnosticSlotBytes,
        flagcxMemHost, nullptr);
    if (result != flagcxSuccess)
      return result;
    if (chunk.diagnosticMarkers == nullptr)
      return flagcxSystemError;
    chunk.diagnosticAllocated = true;
  }
  if (chunk.dDiagnosticMarkers == nullptr) {
    flagcxResult_t result = deviceAdaptor->hostGetDevicePointer(
        &chunk.dDiagnosticMarkers, chunk.diagnosticMarkers);
    if (result != flagcxSuccess)
      return result;
    if (chunk.dDiagnosticMarkers == nullptr)
      return flagcxSystemError;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxStreamValueBufferPool::reserve(size_t requiredFreeSlots) {
  if (requiredFreeSlots == 0)
    return flagcxSuccess;
  std::lock_guard<std::mutex> lock(mutex);
  size_t missing = requiredFreeSlots;
  for (auto &chunk : chunks) {
    flagcxResult_t result = prepareDiagnostics(chunk);
    if (result != flagcxSuccess)
      return result;
    for (int slot = 0; slot < chunk.capacity; ++slot) {
      if (chunk.inUse[slot] == 0 && --missing == 0)
        return flagcxSuccess;
    }
  }
  while (missing != 0) {
    flagcxResult_t result = grow();
    if (result != flagcxSuccess)
      return result;
    const size_t added = static_cast<size_t>(chunks.back().capacity);
    if (added >= missing)
      return flagcxSuccess;
    missing -= added;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxStreamValueBufferPool::acquire(uint64_t **signals,
                                                    void **dSignals) {
  std::lock_guard<std::mutex> lock(mutex);
  for (auto &chunk : chunks) {
    for (int slot = 0; slot < chunk.capacity; ++slot) {
      if (chunk.inUse[slot] == 0) {
        flagcxResult_t result = prepareDiagnostics(chunk);
        if (result != flagcxSuccess)
          return result;
        chunk.inUse[slot] = 1;
        *signals = chunk.signals + 2 * slot;
        *dSignals = static_cast<char *>(chunk.dSignals) +
                    static_cast<size_t>(2 * slot) * sizeof(uint64_t);
        memset(*signals, 0, 2 * sizeof(uint64_t));
        return flagcxSuccess;
      }
    }
  }

  flagcxResult_t result = grow();
  if (result != flagcxSuccess)
    return result;
  Chunk &chunk = chunks.back();
  chunk.inUse[0] = 1;
  *signals = chunk.signals;
  *dSignals = chunk.dSignals;
  memset(*signals, 0, 2 * sizeof(uint64_t));
  return flagcxSuccess;
}

flagcxResult_t flagcxStreamValueBufferPool::getDiagnostics(uint64_t *signals,
                                                           uint64_t **markers,
                                                           void **dMarkers) {
  std::lock_guard<std::mutex> lock(mutex);
  const uintptr_t address = reinterpret_cast<uintptr_t>(signals);
  for (auto &chunk : chunks) {
    const uintptr_t begin = reinterpret_cast<uintptr_t>(chunk.signals);
    const size_t bytes =
        static_cast<size_t>(chunk.capacity) * 2 * sizeof(uint64_t);
    if (address < begin || address - begin >= bytes)
      continue;
    const size_t slot = (address - begin) / (2 * sizeof(uint64_t));
    if (chunk.diagnosticMarkers == nullptr ||
        chunk.dDiagnosticMarkers == nullptr || chunk.inUse[slot] == 0 ||
        (address - begin) % (2 * sizeof(uint64_t)) != 0)
      return flagcxInvalidUsage;
    const size_t offset = slot * diagnosticSlotBytes;
    *markers = reinterpret_cast<uint64_t *>(
        reinterpret_cast<char *>(chunk.diagnosticMarkers) + offset);
    *dMarkers = static_cast<char *>(chunk.dDiagnosticMarkers) + offset;
    return flagcxSuccess;
  }
  return flagcxInvalidUsage;
}

void flagcxStreamValueBufferPool::release(uint64_t *signals) {
  if (signals == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex);
  const uintptr_t address = reinterpret_cast<uintptr_t>(signals);
  for (auto &chunk : chunks) {
    const uintptr_t begin = reinterpret_cast<uintptr_t>(chunk.signals);
    const uintptr_t end =
        begin + static_cast<size_t>(chunk.capacity) * 2 * sizeof(uint64_t);
    if (address >= begin && address < end) {
      const size_t offset = address - begin;
      assert(offset % (2 * sizeof(uint64_t)) == 0);
      chunk.inUse[offset / (2 * sizeof(uint64_t))] = 0;
      return;
    }
  }
  assert(false);
}

flagcxResult_t
flagcxStreamValueSemaphore::enqueueCompletion(flagcxStream_t launchStream) {
  {
    flagcxResult_t result = prepareDiagnostics(launchStream);
    if (result != flagcxSuccess)
      return result;
  }
  // Log both sides of each existing call so a blocked enqueue is visible.
  auto traceCall = [&](const char *stage, int result) {
    TRACE(FLAGCX_PROXY,
          "stream-value semaphore sem=%p stage=%s stream=%p signals=%p "
          "device_signals=%p event=%p tail_event=%p result=%d",
          static_cast<void *>(this), stage, static_cast<void *>(launchStream),
          static_cast<void *>(signals), dSignals,
          static_cast<void *>(completionEvent),
          static_cast<void *>(diagnosticTailEvent), result);
  };
  traceCall("event-create-enter", -1);
  flagcxResult_t result =
      deviceAdaptor->eventCreate(&completionEvent, flagcxEventDisableTiming);
  traceCall("event-create-return", result);
  {
    flagcxResult_t cleanupStatus = (result);
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  __atomic_store_n(&completionUnsafe, true, __ATOMIC_RELEASE);
  traceCall("start-write-enter", -1);
  result = deviceAdaptor->streamWriteValue64(launchStream, dSignals, 1, 0);
  traceCall("start-write-return", result);
  {
    flagcxResult_t cleanupStatus = (result);
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  traceCall("end-wait-enter", -1);
  result = deviceAdaptor->streamWaitValue64(
      launchStream, static_cast<char *>(dSignals) + sizeof(uint64_t), 1, 0);
  traceCall("end-wait-return", result);
  {
    flagcxResult_t cleanupStatus = (result);
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (diagnosticReady) {
    // Treat even a failed submission as potentially accepted until a tail
    // event proves that no marker write can still touch this allocation.
    __atomic_store_n(&diagnosticPending, true, __ATOMIC_RELEASE);
    traceCall("after-wait-write-enter", -1);
    result = deviceAdaptor->streamWriteValue64(launchStream, dDiagnosticMarkers,
                                               1, 0);
    traceCall("after-wait-write-return", result);
    if (result != flagcxSuccess)
      return result;
  }
  traceCall("event-record-enter", -1);
  result = deviceAdaptor->eventRecord(completionEvent, launchStream);
  traceCall("event-record-return", result);
  {
    flagcxResult_t cleanupStatus = (result);
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (diagnosticReady) {
    traceCall("after-event-write-enter", -1);
    result = deviceAdaptor->streamWriteValue64(
        launchStream,
        static_cast<char *>(dDiagnosticMarkers) + diagnosticMarkerStride, 1, 0);
    traceCall("after-event-write-return", result);
    if (result != flagcxSuccess)
      return result;
    traceCall("diagnostic-tail-record-enter", -1);
    result = deviceAdaptor->eventRecord(diagnosticTailEvent, launchStream);
    traceCall("diagnostic-tail-record-return", result);
    if (result != flagcxSuccess)
      return result;
  }
  // Publish the event handle only after it has captured the stream work.
  __atomic_store_n(&completionState, 1, __ATOMIC_RELEASE);
  __atomic_store_n(&completionUnsafe, false, __ATOMIC_RELEASE);
  traceCall("event-published", flagcxSuccess);
  return flagcxSuccess;
}

flagcxResult_t
flagcxStreamValueSemaphore::prepareDiagnostics(flagcxStream_t launchStream) {
  const char *enabled = flagcxGetEnv("FLAGCX_STREAM_VALUE_DIAGNOSTICS");
  if (enabled == nullptr || strcmp(enabled, "1") != 0)
    return flagcxSuccess;
  static uint64_t nextId = 0;
  diagnosticId = __atomic_add_fetch(&nextId, uint64_t(1), __ATOMIC_RELAXED);
  diagnosticStream = launchStream;
  // Separate allocation and cache lines for each marker. Only native stream
  // writes touch these words after initialization; CPU polling is read-only.
  flagcxResult_t result = streamValueBufferPool.getDiagnostics(
      signals, &diagnosticMarkers, &dDiagnosticMarkers);
  if (result != flagcxSuccess)
    return result;
  memset(diagnosticMarkers, 0,
         flagcxStreamValueBufferPool::diagnosticSlotBytes);
  result = deviceAdaptor->eventCreate(&diagnosticTailEvent,
                                      flagcxEventDisableTiming);
  if (result != flagcxSuccess)
    return result;
  __atomic_store_n(&diagnosticReady, true, __ATOMIC_RELEASE);
  return flagcxSuccess;
}

flagcxResult_t flagcxStreamValueSemaphore::drainDiagnostics() {
  if (!__atomic_load_n(&diagnosticPending, __ATOMIC_ACQUIRE))
    return flagcxSuccess;
  if (__atomic_load_n(&completionUnsafe, __ATOMIC_ACQUIRE))
    return flagcxInProgress;
  flagcxResult_t result = deviceAdaptor->eventQuery(diagnosticTailEvent);
  recordNotificationError(result);
  if (result == flagcxSuccess)
    __atomic_store_n(&diagnosticPending, false, __ATOMIC_RELEASE);
  return result;
}

void flagcxStreamValueSemaphore::subCounter(int opId) {
  auto it = stepInfo.find(opId);
  assert(it != stepInfo.end());
  const int idx = it->second;
  const int completed =
      __atomic_fetch_add(&steps[idx].first, 1, __ATOMIC_ACQ_REL) + 1;
  const int required = __atomic_load_n(&steps[idx].second, __ATOMIC_ACQUIRE);
  if (completed == required) {
    if (__atomic_sub_fetch(&counter, 1, __ATOMIC_ACQ_REL) == 0) {
      __atomic_store_n(signals + 1, uint64_t(1), __ATOMIC_RELEASE);
      TRACE(FLAGCX_PROXY,
            "stream-value semaphore sem=%p stage=end_signal_published "
            "op_id=%d signals=%p end_signal=1",
            static_cast<void *>(this), opId, static_cast<void *>(signals));
    }
  }
  if (__atomic_load_n(&flagcxDebugLevel, __ATOMIC_ACQUIRE) >=
          FLAGCX_LOG_TRACE &&
      (flagcxDebugMask & FLAGCX_PROXY) != 0) {
    TRACE(FLAGCX_PROXY,
          "stream-value semaphore sem=%p stage=sub-counter op_id=%d "
          "completed_steps=%d required_steps=%d remaining_counter=%d",
          static_cast<void *>(this), opId, completed, required, getCounter());
  }
}

void flagcxStreamValueSemaphore::traceCompletion(const char *reason,
                                                 int remaining, int state,
                                                 bool queried,
                                                 flagcxResult_t queryResult) {
  if (__atomic_load_n(&flagcxDebugLevel, __ATOMIC_ACQUIRE) < FLAGCX_LOG_TRACE ||
      (flagcxDebugMask & FLAGCX_PROXY) == 0)
    return;
  std::unique_lock<std::mutex> lock(traceMutex, std::try_to_lock);
  if (!lock.owns_lock())
    return;
  const uint64_t start =
      signals == nullptr ? 0 : __atomic_load_n(signals, __ATOMIC_ACQUIRE);
  const uint64_t end =
      signals == nullptr ? 0 : __atomic_load_n(signals + 1, __ATOMIC_ACQUIRE);
  const bool diagnostics = __atomic_load_n(&diagnosticReady, __ATOMIC_ACQUIRE);
  const uint64_t afterWait =
      diagnostics ? __atomic_load_n(diagnosticMarkers, __ATOMIC_ACQUIRE) : 0;
  const uint64_t afterEvent =
      diagnostics
          ? __atomic_load_n(reinterpret_cast<uint64_t *>(
                                reinterpret_cast<char *>(diagnosticMarkers) +
                                diagnosticMarkerStride),
                            __ATOMIC_ACQUIRE)
          : 0;
  const std::array<uint64_t, 8> snapshot = {static_cast<uint64_t>(remaining),
                                            static_cast<uint64_t>(state),
                                            start,
                                            end,
                                            static_cast<uint64_t>(queried),
                                            static_cast<uint64_t>(queryResult),
                                            afterWait,
                                            afterEvent};
  const auto now = std::chrono::steady_clock::now();
  if (traceSeen && snapshot == traceSnapshot &&
      now - traceTime < std::chrono::seconds(5))
    return;
  traceSeen = true;
  traceSnapshot = snapshot;
  traceTime = now;
  // An independent, bounded observation: never use the tail query to override
  // original completion or mutate the storage-retirement proof here.
  const bool queryTail =
      diagnostics && state != 0 &&
      !__atomic_load_n(&completionUnsafe, __ATOMIC_ACQUIRE) &&
      diagnosticTailEvent != nullptr &&
      __atomic_load_n(&diagnosticPending, __ATOMIC_ACQUIRE);
  if (queryTail)
    diagnosticTailQueryResult = deviceAdaptor->eventQuery(diagnosticTailEvent);
  // completionEvent is written by the submitting thread. Read it only after
  // the acquire load of completionState has observed its publication.
  TRACE(FLAGCX_PROXY,
        "stream-value semaphore sem=%p reason=%s counter=%d "
        "signals=%p device_signals=%p start_signal=%llu end_signal=%llu "
        "completion_state=%d event=%p event_query=%s event_result=%d "
        "diagnostics=%d diagnostic_id=%llu stream=%p after_wait=%llu "
        "after_event=%llu markers=%p device_markers=%p "
        "tail_event=%p tail_query=%s tail_result=%d",
        static_cast<void *>(this), reason, remaining,
        static_cast<void *>(signals), dSignals,
        static_cast<unsigned long long>(start),
        static_cast<unsigned long long>(end), state,
        state == 0 ? nullptr : static_cast<void *>(completionEvent),
        queried ? "queried" : "not_queried", queried ? int(queryResult) : -1,
        diagnostics,
        diagnostics ? static_cast<unsigned long long>(diagnosticId) : 0,
        diagnostics ? static_cast<void *>(diagnosticStream) : nullptr,
        static_cast<unsigned long long>(afterWait),
        static_cast<unsigned long long>(afterEvent),
        diagnostics ? static_cast<void *>(diagnosticMarkers) : nullptr,
        diagnostics ? dDiagnosticMarkers : nullptr,
        diagnostics ? static_cast<void *>(diagnosticTailEvent) : nullptr,
        queryTail ? "queried" : "not_queried",
        queryTail ? static_cast<int>(diagnosticTailQueryResult) : -1);
}

int flagcxStreamValueSemaphore::pollEnd() {
  if (!isSealed())
    return 0;
  const int remaining = __atomic_load_n(&counter, __ATOMIC_ACQUIRE);
  const int state = __atomic_load_n(&completionState, __ATOMIC_ACQUIRE);
  // Cancellation can include operations that were never published to a proxy.
  // Their counters cannot retire, but a successful stream drain proves that
  // no notification still uses the semaphore.
  if (isCancelled() && state == 2) {
    traceCompletion("cancelled_drained", remaining, state, false,
                    flagcxSuccess);
    return 1;
  }
  if (remaining != 0) {
    traceCompletion("counter_pending", remaining, state, false, flagcxSuccess);
    return 0;
  }
  if (state == 0) {
    traceCompletion("event_unpublished", remaining, state, false,
                    flagcxSuccess);
    return 0;
  }
  if (state == 2) {
    traceCompletion("complete_drained", remaining, state, false, flagcxSuccess);
    return 1;
  }
  const flagcxResult_t result = deviceAdaptor->eventQuery(completionEvent);
  recordNotificationError(result);
  traceCompletion(result == flagcxSuccess      ? "complete"
                  : result == flagcxInProgress ? "event_pending"
                                               : "event_error",
                  remaining, state, true, result);
  return result == flagcxSuccess;
}
