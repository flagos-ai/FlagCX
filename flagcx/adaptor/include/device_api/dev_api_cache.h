/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_DEV_API_CACHE_H_
#define FLAGCX_DEV_API_CACHE_H_
#include "adaptor.h"
#include "device_api/flagcx_device.h"
#include "device_api/flagcx_device_internal.h"

// Caller holds cachedPtrMutex; clear owners only after a successful free.
static inline flagcxResult_t
flagcxFreeCommCacheLocked(flagcxDevComm_t devComm) {
  devComm->cachedDevicePtrReady = false;
  void **owners[] = {&devComm->cachedGridBarrierPtr,
                     &devComm->cachedNetContextsPtr, &devComm->cachedDevicePtr};
  for (void **owner : owners) {
    if (*owner == nullptr)
      continue;
    flagcxResult_t result =
        deviceAdaptor->deviceFree(*owner, flagcxMemDevice, nullptr);
    if (result != flagcxSuccess)
      return result;
    *owner = nullptr;
  }
  return flagcxSuccess;
}

static inline flagcxResult_t flagcxFreeMemCacheLocked(flagcxDevMem_t devMem) {
  devMem->cachedDevicePtrReady = false;
  if (devMem->cachedDevicePtr == nullptr)
    return flagcxSuccess;
  flagcxResult_t result = deviceAdaptor->deviceFree(devMem->cachedDevicePtr,
                                                    flagcxMemDevice, nullptr);
  if (result == flagcxSuccess)
    devMem->cachedDevicePtr = nullptr;
  return result;
}

static inline flagcxResult_t flagcxFreeCommCache(flagcxDevComm_t devComm) {
  if (!devComm)
    return flagcxSuccess;

  pthread_mutex_lock(&devComm->cachedPtrMutex);
  flagcxResult_t result = flagcxFreeCommCacheLocked(devComm);
  pthread_mutex_unlock(&devComm->cachedPtrMutex);
  return result;
}

static inline flagcxResult_t flagcxFreeMemCache(flagcxDevMem_t devMem) {
  if (!devMem)
    return flagcxSuccess;

  pthread_mutex_lock(&devMem->cachedPtrMutex);
  flagcxResult_t result = flagcxFreeMemCacheLocked(devMem);
  pthread_mutex_unlock(&devMem->cachedPtrMutex);
  return result;
}

static inline flagcxResult_t flagcxGetMemCache(flagcxDevMem_t devMem,
                                               void **devPtr) {
  if (!devMem || !devPtr)
    return flagcxInvalidArgument;

  *devPtr = nullptr;
  pthread_mutex_lock(&devMem->cachedPtrMutex);

  if (devMem->cachedDevicePtrReady) {
    *devPtr = devMem->cachedDevicePtr;
    pthread_mutex_unlock(&devMem->cachedPtrMutex);
    return flagcxSuccess;
  }
  flagcxResult_t cleanup = flagcxFreeMemCacheLocked(devMem);
  if (cleanup != flagcxSuccess) {
    pthread_mutex_unlock(&devMem->cachedPtrMutex);
    return cleanup;
  }

  flagcxDevMem hostCopy(*devMem);

  void *dPtr = nullptr;
  flagcxResult_t res = flagcxSuccess;
  FLAGCXCHECKGOTO(deviceAdaptor->deviceMalloc(&dPtr, sizeof(flagcxDevMem),
                                              flagcxMemDevice, NULL),
                  res, fail);
  FLAGCXCHECKGOTO(
      deviceAdaptor->deviceMemcpy(dPtr, &hostCopy, sizeof(flagcxDevMem),
                                  flagcxMemcpyHostToDevice, NULL, NULL),
      res, fail);

  devMem->cachedDevicePtr = dPtr;
  devMem->cachedDevicePtrReady = true;
  *devPtr = dPtr;
  pthread_mutex_unlock(&devMem->cachedPtrMutex);
  return flagcxSuccess;

fail:
  devMem->cachedDevicePtr = dPtr;
  flagcxFreeMemCacheLocked(devMem);
  pthread_mutex_unlock(&devMem->cachedPtrMutex);
  return res;
}

#endif
