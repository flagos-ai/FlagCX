/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_DEV_API_CACHE_H_
#define FLAGCX_DEV_API_CACHE_H_
#include "adaptor.h"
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

#endif
