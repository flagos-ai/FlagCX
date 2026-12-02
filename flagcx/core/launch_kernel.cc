#include "launch_kernel.h"
#include "group.h"
#include <climits>
#include <map>
#include <stdio.h>
#include <utility>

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
std::map<const flagcxDeviceAdaptor *, std::map<std::pair<int, bool>, bool>>
    streamValueProbeCache;

struct flagcxStreamValueProbeResources {
  flagcxStreamValueProbeResources *next;
  flagcxDeviceAdaptor *adaptor;
  int device;
  flagcxStream_t stream;
  uint64_t *value;
  flagcxMemType_t memoryType;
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
  if (probe->value != NULL) {
    flagcxResult_t result =
        probe->adaptor->deviceFree(probe->value, probe->memoryType, NULL);
    if (result != flagcxSuccess)
      return result;
    probe->value = NULL;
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
flagcxResult_t probeStreamValueOps(flagcxDeviceAdaptor *adaptor, int device,
                                   bool deviceControl, bool *unavailable) {
  *unavailable = false;
  flagcxResult_t result = retryProbes(adaptor, device);
  if (result != flagcxSuccess)
    return result;
  auto *probe = (flagcxStreamValueProbeResources *)calloc(
      1, sizeof(flagcxStreamValueProbeResources));
  if (probe == NULL)
    return flagcxSystemError;
  probe->adaptor = adaptor;
  probe->device = device;
  probe->memoryType = deviceControl ? flagcxMemDevice : flagcxMemHost;
  probe->next = pendingProbes;
  pendingProbes = probe;
  result = adaptor->streamCreate(&probe->stream);
  if (result == flagcxSuccess && probe->stream == NULL)
    result = flagcxSystemError;
  if (result == flagcxSuccess) {
    if (deviceControl)
      result = adaptor->deviceMallocWithFlags(
          (void **)&probe->value, sizeof(uint64_t), probe->memoryType, NULL,
          FLAGCX_DEVICE_ALLOC_UNIRUNNER);
    else
      result = adaptor->deviceMalloc((void **)&probe->value, sizeof(uint64_t),
                                     probe->memoryType, NULL);
  }
  if (result == flagcxSuccess && probe->value == NULL)
    result = flagcxSystemError;
  void *deviceValue = probe->value;
  if (result == flagcxSuccess && !deviceControl) {
    *probe->value = 0;
    result = adaptor->hostGetDevicePointer(&deviceValue, probe->value);
    if (result == flagcxSuccess && deviceValue == NULL)
      result = flagcxSystemError;
  }
  const uint64_t expected = deviceControl ? UINT64_C(0xfedcba9876543210) : 1;
  if (result == flagcxSuccess) {
    result =
        adaptor->streamWriteValue64(probe->stream, deviceValue, expected, 0);
    probe->writeQueued = result == flagcxSuccess;
  }
  if (result == flagcxSuccess)
    result =
        adaptor->streamWaitValue64(probe->stream, deviceValue, expected, 0);
  if (result == flagcxSuccess && deviceControl) {
    result = adaptor->streamSynchronize(probe->stream);
    if (result == flagcxSuccess) {
      probe->writeQueued = false;
      uint64_t observed = 0;
      result = adaptor->deviceMemcpy(&observed, deviceValue, sizeof(observed),
                                     flagcxMemcpyDeviceToHost, NULL, NULL);
      if (result == flagcxSuccess && observed != expected)
        result = flagcxInternalError;
    }
  }
  flagcxResult_t cleanup = retryProbes(adaptor, device);
  *unavailable = cleanup == flagcxSuccess && result == flagcxNotSupported;
  return cleanup == flagcxSuccess ? result : cleanup;
}

} // namespace

static flagcxResult_t streamValueSupported(bool *supported,
                                           bool deviceControl) {
  if (supported == nullptr)
    return flagcxInvalidArgument;
  *supported = false;
  flagcxDeviceAdaptor *adaptor = deviceAdaptor;
  if (adaptor == nullptr || adaptor->streamWaitValue64 == nullptr ||
      adaptor->streamWriteValue64 == nullptr || adaptor->getDevice == nullptr ||
      adaptor->streamCreate == nullptr ||
      adaptor->streamSynchronize == nullptr ||
      adaptor->streamDestroy == nullptr || adaptor->deviceFree == nullptr ||
      (!deviceControl && adaptor->hostGetDevicePointer == nullptr) ||
      (deviceControl && adaptor->deviceMemcpy == nullptr))
    return flagcxSuccess;

  int device = -1;
  FLAGCXCHECK(adaptor->getDevice(&device));
  std::lock_guard<std::mutex> lock(streamValueProbeMutex);
  auto &devices = streamValueProbeCache[adaptor];
  const auto key = std::make_pair(device, deviceControl);
  auto found = devices.find(key);
  if (found != devices.end()) {
    *supported = found->second;
    return flagcxSuccess;
  }

  bool unavailable = false;
  flagcxResult_t result =
      probeStreamValueOps(adaptor, device, deviceControl, &unavailable);
  if (unavailable) {
    devices[key] = false;
    return flagcxSuccess;
  }
  if (result != flagcxSuccess)
    return result;
  devices[key] = true;
  *supported = true;
  return flagcxSuccess;
}

flagcxResult_t flagcxStreamValueSupported(bool *supported) {
  return streamValueSupported(supported, false);
}

flagcxResult_t flagcxUniRunnerDeviceControlSupported(bool *supported) {
  return streamValueSupported(supported, true);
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
  return flagcxSuccess;
}

flagcxResult_t flagcxStreamValueBufferPool::reserve(size_t requiredFreeSlots) {
  if (requiredFreeSlots == 0)
    return flagcxSuccess;
  std::lock_guard<std::mutex> lock(mutex);
  size_t missing = requiredFreeSlots;
  for (const auto &chunk : chunks) {
    for (int slot = 0; slot < chunk.capacity; ++slot) {
      if (chunk.inUse[slot] == 0 && --missing == 0)
        return flagcxSuccess;
    }
  }
  while (missing != 0) {
    FLAGCXCHECK(grow());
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
        chunk.inUse[slot] = 1;
        *signals = chunk.signals + 2 * slot;
        *dSignals = static_cast<char *>(chunk.dSignals) +
                    static_cast<size_t>(2 * slot) * sizeof(uint64_t);
        memset(*signals, 0, 2 * sizeof(uint64_t));
        return flagcxSuccess;
      }
    }
  }

  FLAGCXCHECK(grow());
  Chunk &chunk = chunks.back();
  chunk.inUse[0] = 1;
  *signals = chunk.signals;
  *dSignals = chunk.dSignals;
  memset(*signals, 0, 2 * sizeof(uint64_t));
  return flagcxSuccess;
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
  flagcxResult_t result =
      deviceAdaptor->eventCreate(&completionEvent, flagcxEventDisableTiming);
  if (result != flagcxSuccess)
    return result;
  __atomic_store_n(&completionUnsafe, true, __ATOMIC_RELEASE);
  result = deviceAdaptor->streamWriteValue64(launchStream, dSignals, 1, 0);
  if (result != flagcxSuccess)
    return result;
  result = deviceAdaptor->streamWaitValue64(
      launchStream, static_cast<char *>(dSignals) + sizeof(uint64_t), 1, 0);
  if (result != flagcxSuccess)
    return result;
  result = deviceAdaptor->eventRecord(completionEvent, launchStream);
  if (result != flagcxSuccess)
    return result;
  // Publish the event handle only after it has captured the stream work.
  __atomic_store_n(&completionState, 1, __ATOMIC_RELEASE);
  __atomic_store_n(&completionUnsafe, false, __ATOMIC_RELEASE);
  return flagcxSuccess;
}

void flagcxStreamValueSemaphore::subCounter(int opId) {
  auto it = stepInfo.find(opId);
  assert(it != stepInfo.end());
  const int idx = it->second;
  const int completed =
      __atomic_fetch_add(&steps[idx].first, 1, __ATOMIC_ACQ_REL) + 1;
  const int required = __atomic_load_n(&steps[idx].second, __ATOMIC_ACQUIRE);
  if (completed == required &&
      __atomic_sub_fetch(&counter, 1, __ATOMIC_ACQ_REL) == 0)
    __atomic_store_n(signals + 1, uint64_t(1), __ATOMIC_RELEASE);
}

int flagcxStreamValueSemaphore::pollEnd() {
  if (!isSealed())
    return 0;
  const int remaining = __atomic_load_n(&counter, __ATOMIC_ACQUIRE);
  const int state = __atomic_load_n(&completionState, __ATOMIC_ACQUIRE);
  // Cancellation may include unpublished operations. A successful stream drain
  // proves no notification uses the semaphore even if their counters remain.
  if (isCancelled() && state == 2)
    return 1;
  if (remaining != 0 || state == 0)
    return 0;
  if (state == 2)
    return 1;
  const flagcxResult_t result = deviceAdaptor->eventQuery(completionEvent);
  recordNotificationError(result);
  return result == flagcxSuccess;
}
