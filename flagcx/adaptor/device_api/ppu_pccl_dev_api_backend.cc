/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * PCCL (vendor) Device API backend for flagcxDevComm lifecycle.
 * Linked when FLAGCX_COMM_TRAITS_CCL is defined.
 *************************************************************************/

#include "adaptor.h"
#include "dev_api_backend.h"
#include "device_api/flagcx_device.h"

#include <cstddef>
#include <type_traits>

static_assert(sizeof(DeviceAPI::Comm) == sizeof(pcclDevComm_t),
              "PCCL host/device communicator layout mismatch");
static_assert(alignof(DeviceAPI::Comm) == alignof(pcclDevComm_t),
              "PCCL host/device communicator alignment mismatch");
static_assert(std::is_trivially_copyable<DeviceAPI::Comm>::value,
              "PCCL communicator must be a copyable value");

// Host-visible helpers from kernel/ppu/device_api_host_helpers.cu
#ifdef COMPILE_KERNEL_HOST
extern "C" size_t flagcxDevNetSizeOf();
extern "C" void flagcxDevNetLaunchConstruct(void *devNets, void *devComm,
                                            int count, void *stream);
#else
static size_t flagcxDevNetSizeOf() { return 0; }
static void flagcxDevNetLaunchConstruct(void *, void *, int, void *) {}
#endif

static flagcxResult_t
pcclDevApiCommCreate(flagcxComm_t comm,
                     const struct flagcxDevCommRequirements *reqs,
                     size_t reqsSize, flagcxDevComm_t devComm) {
  // Keep the existing CCL adaptor ABI unchanged; it consumes only the frozen
  // requirements prefix.
  (void)reqsSize;
  auto *adaptor = cclAdaptors[flagcxCCLAdaptorDevice];
  flagcxInnerComm_t innerComm = comm->homoComm;
  if (innerComm == nullptr || adaptor == nullptr ||
      adaptor->devCommCreate == nullptr || adaptor->devCommDestroy == nullptr) {
    return flagcxInternalError;
  }

  flagcxInnerDevComm_t innerDevComm = nullptr;
  flagcxResult_t ret = adaptor->devCommCreate(innerComm, reqs, &innerDevComm);
  // Retain the adaptor's owner on failure for common rollback cleanup.
  devComm->devComm = innerDevComm;
  if (ret != flagcxSuccess)
    return ret;
  if (innerDevComm == nullptr)
    return flagcxInternalError;

  // Populate inter-node peer info so kernels know to use the GIN transport
  // path. Derive from uniform node layout: nNodes = nranks / localRanks.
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

static flagcxResult_t pcclDevApiCommDestroy(flagcxComm_t comm,
                                            flagcxDevComm_t devComm) {
  if (devComm == nullptr || devComm->devComm == nullptr)
    return flagcxSuccess;
  auto *adaptor = cclAdaptors[flagcxCCLAdaptorDevice];
  if (comm == nullptr || comm->homoComm == nullptr || adaptor == nullptr ||
      adaptor->devCommDestroy == nullptr)
    return flagcxInvalidUsage;
  flagcxResult_t result =
      adaptor->devCommDestroy(comm->homoComm, devComm->devComm);
  if (result != flagcxSuccess)
    return result;
  devComm->devComm = nullptr;
  return flagcxSuccess;
}

static flagcxResult_t pcclDevApiMemCreate(flagcxComm_t comm, void *buff,
                                          size_t size, flagcxWindow_t win,
                                          flagcxDevMem_t devMem) {
  if (buff == nullptr || size == 0 || devMem == nullptr)
    return flagcxInvalidArgument;
  if (win != nullptr) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(win->userBase);
    const uintptr_t ptr = reinterpret_cast<uintptr_t>(buff);
    // Subtract only after checking order, and avoid overflowing end pointers.
    if (win->isSymmetricDefault || win->vendorBase == nullptr ||
        win->vendorBase->base == nullptr || win->userBase == nullptr ||
        win->userSize > UINTPTR_MAX - base || ptr < base ||
        ptr - base >= win->userSize || size > win->userSize - (ptr - base))
      return flagcxInvalidUsage;
  }

  // GIN owns the transport; retain the registered window and view displacement
  // without exchanging IPC peer pointers.
  if (comm != nullptr) {
    devMem->intraRank = comm->localRank;
  }

  if (win != nullptr && !win->isSymmetricDefault && win->vendorBase) {
    devMem->hasWindow = true;
    devMem->isSymmetric = (win->winFlags & FLAGCX_WIN_COLL_SYMMETRIC) != 0;
    devMem->winHandle = (void *)win;
  }

  // Allocate and populate kernel Window (wraps pcclWindow_t)
  auto *kWin = new (std::nothrow) typename DeviceAPI::Window{};
  if (kWin == nullptr) {
    return flagcxSystemError;
  }
  kWin->populateFromHost(win, devMem->rawPtr, devMem->intraRank,
                         devMem->mrIndex, devMem->mrBase, devMem->ipcIndex,
                         nullptr);
  devMem->window = kWin;
  devMem->hasWindow = kWin->hasAccess();

  return flagcxSuccess;
}

static flagcxResult_t pcclDevApiMemDestroy(flagcxComm_t comm,
                                           flagcxDevMem_t devMem) {
  (void)comm;
  if (devMem != nullptr && devMem->window != nullptr) {
    delete static_cast<typename DeviceAPI::Window *>(devMem->window);
    devMem->window = nullptr;
  }
  return flagcxSuccess;
}

// Caller holds cachedPtrMutex; clear owners only after a successful free.
static flagcxResult_t pcclFreeCommCacheLocked(flagcxDevComm_t devComm) {
  devComm->cachedDevicePtrReady = false;
  for (void **owner :
       {&devComm->cachedGridBarrierPtr, &devComm->cachedNetContextsPtr,
        &devComm->cachedDevicePtr}) {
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

static flagcxResult_t pcclFreeMemCacheLocked(flagcxDevMem_t devMem) {
  devMem->cachedDevicePtrReady = false;
  if (devMem->cachedDevicePtr == nullptr)
    return flagcxSuccess;
  flagcxResult_t result = deviceAdaptor->deviceFree(devMem->cachedDevicePtr,
                                                    flagcxMemDevice, nullptr);
  if (result == flagcxSuccess)
    devMem->cachedDevicePtr = nullptr;
  return result;
}

static flagcxResult_t pcclDevApiCommGetDevicePtr(flagcxDevComm_t devComm,
                                                 void **devPtr) {
  if (!devComm || !devPtr)
    return flagcxInvalidArgument;

  pthread_mutex_lock(&devComm->cachedPtrMutex);

  *devPtr = nullptr;
  if (devComm->cachedDevicePtrReady) {
    *devPtr = devComm->cachedDevicePtr;
    pthread_mutex_unlock(&devComm->cachedPtrMutex);
    return flagcxSuccess;
  }
  flagcxResult_t cleanup = pcclFreeCommCacheLocked(devComm);
  if (cleanup != flagcxSuccess) {
    pthread_mutex_unlock(&devComm->cachedPtrMutex);
    return cleanup;
  }

  // Construct value struct on host stack
  flagcxDevComm hostCopy(*devComm);
  hostCopy._netContexts = nullptr;

  // Step 1: Allocate grid sync state (2 x unsigned int, zero-initialized)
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

  // Step 2: Copy flagcxDevComm to device
  FLAGCXCHECKGOTO(deviceAdaptor->deviceMalloc(&dPtr, sizeof(flagcxDevComm),
                                              flagcxMemDevice, NULL),
                  res, fail);
  FLAGCXCHECKGOTO(
      deviceAdaptor->deviceMemcpy(dPtr, &hostCopy, sizeof(flagcxDevComm),
                                  flagcxMemcpyHostToDevice, NULL, NULL),
      res, fail);

  // Step 3: Allocate + construct net array on device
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
  devComm->cachedDevicePtrReady = true;
  *devPtr = dPtr;
  pthread_mutex_unlock(&devComm->cachedPtrMutex);
  return flagcxSuccess;

fail:
  // Never publish an incomplete cache; retain failed frees for retry by Free
  // or the next Get.
  devComm->cachedDevicePtr = dPtr;
  devComm->cachedNetContextsPtr = netDevPtr;
  devComm->cachedGridBarrierPtr = gridSyncPtr;
  pcclFreeCommCacheLocked(devComm);
  pthread_mutex_unlock(&devComm->cachedPtrMutex);
  return res;
}

static flagcxResult_t pcclDevApiCommFreeDevicePtr(flagcxDevComm_t devComm) {
  if (!devComm)
    return flagcxSuccess;

  pthread_mutex_lock(&devComm->cachedPtrMutex);
  flagcxResult_t result = pcclFreeCommCacheLocked(devComm);
  pthread_mutex_unlock(&devComm->cachedPtrMutex);
  return result;
}

static flagcxResult_t pcclDevApiMemGetDevicePtr(flagcxDevMem_t devMem,
                                                void **devPtr) {
  if (!devMem || !devPtr)
    return flagcxInvalidArgument;

  pthread_mutex_lock(&devMem->cachedPtrMutex);

  *devPtr = nullptr;
  if (devMem->cachedDevicePtrReady) {
    *devPtr = devMem->cachedDevicePtr;
    pthread_mutex_unlock(&devMem->cachedPtrMutex);
    return flagcxSuccess;
  }
  flagcxResult_t cleanup = pcclFreeMemCacheLocked(devMem);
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
  pcclFreeMemCacheLocked(devMem);
  pthread_mutex_unlock(&devMem->cachedPtrMutex);
  return res;
}

static flagcxResult_t pcclDevApiMemFreeDevicePtr(flagcxDevMem_t devMem) {
  if (!devMem)
    return flagcxSuccess;

  pthread_mutex_lock(&devMem->cachedPtrMutex);
  flagcxResult_t result = pcclFreeMemCacheLocked(devMem);
  pthread_mutex_unlock(&devMem->cachedPtrMutex);
  return result;
}

static flagcxResult_t pcclCommCleanup(flagcxComm_t comm) {
  (void)comm;
  return flagcxSuccess;
}

static struct flagcxDevApiBackend ppuPcclBackend = {
    .name = "ppu_pccl",
    .devCommCreate = pcclDevApiCommCreate,
    .devCommDestroy = pcclDevApiCommDestroy,
    .devMemCreate = pcclDevApiMemCreate,
    .devMemDestroy = pcclDevApiMemDestroy,
    .devCommGetDevicePtr = pcclDevApiCommGetDevicePtr,
    .devCommFreeDevicePtr = pcclDevApiCommFreeDevicePtr,
    .devMemGetDevicePtr = pcclDevApiMemGetDevicePtr,
    .devMemFreeDevicePtr = pcclDevApiMemFreeDevicePtr,
    .commQuiesce = pcclCommCleanup,
    .commCleanup = pcclCommCleanup,
    .kind = flagcxDevApiVendor,
};

struct flagcxDevApiBackend *devApiBackend = &ppuPcclBackend;
