/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * ECCL (vendor) Device API backend for flagcxDevComm / flagcxDevMem lifecycle.
 * Linked when FLAGCX_COMM_TRAITS_CCL is defined on Enflame.
 *
 * Structure mirrors nccl_dev_api_backend.cc. The one thing worth spelling out
 * is how the opaque vendor handles reach the device:
 *   - Comm: flagcxInnerDevComm holds ecclDevComm_t by value and is
 *     layout-compatible with CommTraits<EcclBackend>::Comm, so the by-value
 *     copy performed here is exactly what the device pass reinterprets.
 *   - Window: flagcxInnerWindow holds the registration's ecclWindow_t, and
 *     flagcxVendorDevMemCreate stores the handle and the view displacement.
 ************************************************************************/

#include "adaptor.h"
#include "dev_api_backend.h"
#include "device_api/flagcx_device.h"
#include "vendor_dev_mem.h"

#include <cstddef>

#ifdef COMPILE_KERNEL_HOST
extern "C" size_t flagcxDevNetSizeOf();
extern "C" void flagcxDevNetLaunchConstruct(void *devNets, void *devComm,
                                            int count, void *stream);
#else
static size_t flagcxDevNetSizeOf() { return 0; }
static void flagcxDevNetLaunchConstruct(void *, void *, int, void *) {}
#endif

static flagcxResult_t
ecclDevApiCommCreate(flagcxComm_t comm,
                     const struct flagcxDevCommRequirements *reqs,
                     size_t reqsSize, flagcxDevComm_t devComm) {
  // The CCL adaptor consumes only the frozen requirements prefix.
  (void)reqsSize;
  flagcxInnerComm_t innerComm = comm->homoComm;
  if (innerComm == nullptr ||
      cclAdaptors[flagcxCCLAdaptorDevice]->devCommCreate == NULL) {
    return flagcxInternalError;
  }

  flagcxInnerDevComm_t innerDevComm = nullptr;
  flagcxResult_t ret = cclAdaptors[flagcxCCLAdaptorDevice]->devCommCreate(
      innerComm, reqs, &innerDevComm);
  if (ret != flagcxSuccess) {
    return ret;
  }

  devComm->devComm = innerDevComm;
  // The native GIN allocation uses these limits. Keep them in the existing
  // wrapper fields so IR can validate both actions before copying data.
  devComm->signalCount = reqs->interSignalCount;
  devComm->counterCount = reqs->interCounterCount;

  // Inter-node peer info, derived from the uniform node layout
  // (nNodes = nRanks / localRanks). Kernels use it to decide whether a peer is
  // reachable through LSA or has to go over GIN.
  int nRanks = comm->nranks;
  int localRanks = comm->localRanks;

  if (localRanks > 0 && nRanks > localRanks) {
    int nNodes = nRanks / localRanks;
    devComm->nInterPeers = nNodes - 1;
    devComm->teamRank = comm->rank / localRanks;
    devComm->nTeamRanks = nNodes;
  }

  return flagcxSuccess;
}

static flagcxResult_t ecclDevApiCommDestroy(flagcxComm_t comm,
                                            flagcxDevComm_t devComm) {
  if (comm != nullptr && devComm->devComm != nullptr) {
    flagcxInnerComm_t innerComm = comm->homoComm;
    if (innerComm != nullptr &&
        cclAdaptors[flagcxCCLAdaptorDevice]->devCommDestroy != NULL) {
      flagcxResult_t result =
          cclAdaptors[flagcxCCLAdaptorDevice]->devCommDestroy(innerComm,
                                                              devComm->devComm);
      if (result != flagcxSuccess)
        return result;
      devComm->devComm = nullptr;
    }
  }
  return flagcxSuccess;
}

static flagcxResult_t ecclDevApiCommGetDevicePtr(flagcxDevComm_t devComm,
                                                 void **devPtr) {
  if (!devComm || !devPtr)
    return flagcxInvalidArgument;

  pthread_mutex_lock(&devComm->cachedPtrMutex);

  if (devComm->cachedDevicePtr) {
    *devPtr = devComm->cachedDevicePtr;
    pthread_mutex_unlock(&devComm->cachedPtrMutex);
    return flagcxSuccess;
  }

  flagcxDevComm hostCopy(*devComm);
  hostCopy._netContexts = nullptr;

  void *dPtr = nullptr;
  void *netDevPtr = nullptr;
  void *gridSyncPtr = nullptr;
  flagcxResult_t res = flagcxSuccess;
  {
    size_t gsSize = 2 * sizeof(unsigned int);
    FLAGCXCHECKGOTO(deviceAdaptor->deviceMalloc(&gridSyncPtr, gsSize,
                                                flagcxMemDevice, NULL),
                    res, fail);
    FLAGCXCHECKGOTO(deviceAdaptor->deviceMemset(gridSyncPtr, 0, gsSize,
                                                flagcxMemDevice, NULL),
                    res, fail);
  }
  hostCopy._gridBarrierState = (unsigned int *)gridSyncPtr;

  FLAGCXCHECKGOTO(deviceAdaptor->deviceMalloc(&dPtr, sizeof(flagcxDevComm),
                                              flagcxMemDevice, NULL),
                  res, fail);
  FLAGCXCHECKGOTO(
      deviceAdaptor->deviceMemcpy(dPtr, &hostCopy, sizeof(flagcxDevComm),
                                  flagcxMemcpyHostToDevice, NULL, NULL),
      res, fail);

  if (hostCopy._contextCount > 0 && flagcxDevNetSizeOf() > 0) {
    size_t netArraySize = hostCopy._contextCount * flagcxDevNetSizeOf();
    FLAGCXCHECKGOTO(deviceAdaptor->deviceMalloc(&netDevPtr, netArraySize,
                                                flagcxMemDevice, NULL),
                    res, fail);
    flagcxDevNetLaunchConstruct(netDevPtr, dPtr, hostCopy._contextCount,
                                nullptr);
    void *netCtxField = (char *)dPtr + offsetof(flagcxDevComm, _netContexts);
    FLAGCXCHECKGOTO(
        deviceAdaptor->deviceMemcpy(netCtxField, &netDevPtr, sizeof(void *),
                                    flagcxMemcpyHostToDevice, NULL, NULL),
        res, fail);
    FLAGCXCHECKGOTO(deviceAdaptor->deviceSynchronize(), res, fail);
  }

  devComm->cachedDevicePtr = dPtr;
  devComm->cachedNetContextsPtr = netDevPtr;
  devComm->cachedGridBarrierPtr = gridSyncPtr;
  *devPtr = dPtr;
  pthread_mutex_unlock(&devComm->cachedPtrMutex);
  return flagcxSuccess;

fail:
  pthread_mutex_unlock(&devComm->cachedPtrMutex);
  if (gridSyncPtr) {
    deviceAdaptor->deviceFree(gridSyncPtr, flagcxMemDevice, NULL);
  }
  if (netDevPtr) {
    deviceAdaptor->deviceFree(netDevPtr, flagcxMemDevice, NULL);
  }
  if (dPtr) {
    deviceAdaptor->deviceFree(dPtr, flagcxMemDevice, NULL);
  }
  return res;
}

static flagcxResult_t ecclDevApiCommFreeDevicePtr(flagcxDevComm_t devComm) {
  if (!devComm)
    return flagcxSuccess;

  pthread_mutex_lock(&devComm->cachedPtrMutex);
  if (devComm->cachedGridBarrierPtr) {
    deviceAdaptor->deviceFree(devComm->cachedGridBarrierPtr, flagcxMemDevice,
                              NULL);
    devComm->cachedGridBarrierPtr = nullptr;
  }
  if (devComm->cachedNetContextsPtr) {
    deviceAdaptor->deviceFree(devComm->cachedNetContextsPtr, flagcxMemDevice,
                              NULL);
    devComm->cachedNetContextsPtr = nullptr;
  }
  if (devComm->cachedDevicePtr) {
    deviceAdaptor->deviceFree(devComm->cachedDevicePtr, flagcxMemDevice, NULL);
    devComm->cachedDevicePtr = nullptr;
  }
  pthread_mutex_unlock(&devComm->cachedPtrMutex);
  return flagcxSuccess;
}

static flagcxResult_t ecclDevApiMemGetDevicePtr(flagcxDevMem_t devMem,
                                                void **devPtr) {
  if (!devMem || !devPtr)
    return flagcxInvalidArgument;

  pthread_mutex_lock(&devMem->cachedPtrMutex);

  if (devMem->cachedDevicePtr) {
    *devPtr = devMem->cachedDevicePtr;
    pthread_mutex_unlock(&devMem->cachedPtrMutex);
    return flagcxSuccess;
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
  *devPtr = dPtr;
  pthread_mutex_unlock(&devMem->cachedPtrMutex);
  return flagcxSuccess;

fail:
  pthread_mutex_unlock(&devMem->cachedPtrMutex);
  if (dPtr) {
    deviceAdaptor->deviceFree(dPtr, flagcxMemDevice, NULL);
  }
  return res;
}

static flagcxResult_t ecclDevApiMemFreeDevicePtr(flagcxDevMem_t devMem) {
  if (!devMem)
    return flagcxSuccess;

  pthread_mutex_lock(&devMem->cachedPtrMutex);
  if (devMem->cachedDevicePtr) {
    deviceAdaptor->deviceFree(devMem->cachedDevicePtr, flagcxMemDevice, NULL);
    devMem->cachedDevicePtr = nullptr;
  }
  pthread_mutex_unlock(&devMem->cachedPtrMutex);
  return flagcxSuccess;
}

static flagcxResult_t ecclCommCleanup(flagcxComm_t comm) {
  (void)comm;
  return flagcxSuccess;
}

static struct flagcxDevApiBackend ecclBackend = {
    .name = "eccl",
    .devCommCreate = ecclDevApiCommCreate,
    .devCommDestroy = ecclDevApiCommDestroy,
    .devMemCreate = flagcxVendorDevMemCreate,
    .devMemDestroy = flagcxVendorDevMemDestroy,
    .devCommGetDevicePtr = ecclDevApiCommGetDevicePtr,
    .devCommFreeDevicePtr = ecclDevApiCommFreeDevicePtr,
    .devMemGetDevicePtr = ecclDevApiMemGetDevicePtr,
    .devMemFreeDevicePtr = ecclDevApiMemFreeDevicePtr,
    .commCleanup = ecclCommCleanup,
    .kind = flagcxDevApiVendor,
};

struct flagcxDevApiBackend *devApiBackend = &ecclBackend;
