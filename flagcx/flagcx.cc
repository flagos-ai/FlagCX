#include "flagcx.h"
#include "adaptor.h"
#include "adaptor_plugin_load.h"
#include "alloc.h"
#include "bootstrap.h"
#include "check.h"
#include "cluster.h"
#include "comm.h"
#include "cost_model.h"
#include "dev_api_backend.h"
#include "device_api/devnet/flagcx_dev_net_adaptor.h"
#include "flagcx_hetero.h"
#include "flagcx_kernel_internal.h"
#include "flagcx_net.h"
#include "gdr_visibility.h"
#include "launch_kernel.h"
#include "mem_alloc_registry.h"
#include "net.h"
#include "onesided.h"
#include "param.h"
#include "proxy.h"
#include "reg_pool.h"
#include "runner.h"
#include "shmem_adaptor.h"
#include "sym_heap.h"
#include "timer.h"
#include "transport.h"
#include "utils.h"
#include <algorithm>
#include <cassert>
#include <limits.h>
#include <limits>
#include <stdio.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

flagcxRegPool globalRegPool;

// Public groups can route directly to a native SDK without a hetero group.
static __thread int flagcxNativeGroupDepth = 0;

// Keep the Host API boundary through copy-back retries, even if the transport
// has already closed. A surrounding device group owns a separate boundary.
struct flagcxHostGroupBoundary {
  flagcxComm_t owner;
  int depth;
};
static __thread struct flagcxHostGroupBoundary hostBoundary;

static __thread struct flagcxGroupWait *groupWait = NULL;

struct flagcxGroupWait *flagcxGroupWaitGet() {
  return groupWait;
}

struct flagcxGroupWait *flagcxGroupWaitBegin(struct flagcxGroupWait *wait,
                                             uint64_t budgetNs) {
  struct flagcxGroupWait *previous = groupWait;
  uint64_t now = clockNano();
  wait->deadlineNs = budgetNs > UINT64_MAX - now ? UINT64_MAX : now + budgetNs;
  wait->timedOut = false;
  wait->detachOwner = NULL;
  wait->groupDetached = false;
  wait->isolationOnly = false;
  wait->outerOwnerMatched = false;
  groupWait = wait;
  return previous;
}

void flagcxGroupWaitEnd(struct flagcxGroupWait *previous) {
  groupWait = previous;
}

bool flagcxGroupIsOpen() {
  return flagcxNativeGroupDepth != 0 || flagcxGetGroupDepth() != 0;
}

flagcxResult_t flagcxValidateGdrFlushCapability(uint32_t requirements,
                                                uint32_t capabilities,
                                                uint32_t direction) {
  // Requirement and provider-capability bits intentionally use the same READ
  // and WRITE positions, but keep the two enums separate: needing a visibility
  // boundary and being able to implement it are different contracts.
  static_assert(static_cast<uint32_t>(FLAGCX_GDR_READ_REQUIRES_FLUSH) ==
                    static_cast<uint32_t>(FLAGCX_NET_GDR_FLUSH_READ),
                "READ requirement and capability bits must stay aligned");
  static_assert(static_cast<uint32_t>(FLAGCX_GDR_WRITE_REQUIRES_FLUSH) ==
                    static_cast<uint32_t>(FLAGCX_NET_GDR_FLUSH_WRITE),
                "WRITE requirement and capability bits must stay aligned");
  const uint32_t knownDirections =
      FLAGCX_GDR_READ_REQUIRES_FLUSH | FLAGCX_GDR_WRITE_REQUIRES_FLUSH;
  if (direction == 0 || (direction & ~knownDirections) != 0)
    return flagcxInvalidArgument;
  return (requirements & direction & ~capabilities) == 0 ? flagcxSuccess
                                                         : flagcxNotSupported;
}

size_t getFlagcxDataTypeSize(flagcxDataType_t dtype) {
  switch (dtype) {
    // case flagcxInt8:
    case flagcxChar:
      return sizeof(char); // 1 byte
    case flagcxUint8:
      return sizeof(unsigned char); // 1 byte
    // case flagcxInt32:
    case flagcxInt:
      return sizeof(int); // 4 bytes
    case flagcxUint32:
      return sizeof(unsigned int); // 4 bytes
    case flagcxInt64:
      return sizeof(long long); // 8 bytes
    case flagcxUint64:
      return sizeof(unsigned long long); // 8 bytes
    // case flagcxFloat16:
    case flagcxHalf:
      return 2; // Half precision float is 2 bytes
    // case flagcxFloat32:
    case flagcxFloat:
      return sizeof(float); // 4 bytes
    // case flagcxFloat64:
    case flagcxDouble:
      return sizeof(double); // 8 bytes
    case flagcxBfloat16:
      return 2; // BFloat16 is typically 2 bytes
    default:
      fprintf(stderr, "Unknown flagcx data type\n");
      return 0;
  }
}

// Wrapper function for deviceMemcpy without the usage of invalid args
flagcxResult_t wrapper_deviceMemcpy(void *dst, void *src, size_t size,
                                    flagcxMemcpyType_t type,
                                    flagcxStream_t stream) {
  return deviceAdaptor->deviceMemcpy(dst, src, size, type, stream, NULL);
}

static struct flagcxDeviceHandle globalDeviceHandle {
  // Basic functions
  deviceAdaptor->deviceSynchronize, wrapper_deviceMemcpy,
      deviceAdaptor->deviceMemset, deviceAdaptor->deviceMalloc,
      deviceAdaptor->deviceFree, deviceAdaptor->setDevice,
      deviceAdaptor->getDevice, deviceAdaptor->getDeviceCount,
      deviceAdaptor->getVendor, deviceAdaptor->hostGetDevicePointer,
      // Stream functions
      deviceAdaptor->streamCreate, deviceAdaptor->streamDestroy,
      deviceAdaptor->streamCopy, deviceAdaptor->streamFree,
      deviceAdaptor->streamSynchronize, deviceAdaptor->streamQuery,
      deviceAdaptor->streamWaitEvent,
      // Event functions
      deviceAdaptor->eventCreate, deviceAdaptor->eventDestroy,
      deviceAdaptor->eventRecord, deviceAdaptor->eventSynchronize,
      deviceAdaptor->eventQuery, deviceAdaptor->eventElapsedTime,
      // IpcMemHandle functions
      deviceAdaptor->ipcMemHandleCreate, deviceAdaptor->ipcMemHandleGet,
      deviceAdaptor->ipcMemHandleOpen, deviceAdaptor->ipcMemHandleClose,
      deviceAdaptor->ipcMemHandleFree,
};

void flagcxRebuildGlobalDeviceHandle() {
  // Basic functions
  globalDeviceHandle.deviceSynchronize = deviceAdaptor->deviceSynchronize;
  globalDeviceHandle.deviceMemcpy = wrapper_deviceMemcpy;
  globalDeviceHandle.deviceMemset = deviceAdaptor->deviceMemset;
  globalDeviceHandle.deviceMalloc = deviceAdaptor->deviceMalloc;
  globalDeviceHandle.deviceFree = deviceAdaptor->deviceFree;
  globalDeviceHandle.setDevice = deviceAdaptor->setDevice;
  globalDeviceHandle.getDevice = deviceAdaptor->getDevice;
  globalDeviceHandle.getDeviceCount = deviceAdaptor->getDeviceCount;
  globalDeviceHandle.getVendor = deviceAdaptor->getVendor;
  globalDeviceHandle.hostGetDevicePointer = deviceAdaptor->hostGetDevicePointer;
  // Stream functions
  globalDeviceHandle.streamCreate = deviceAdaptor->streamCreate;
  globalDeviceHandle.streamDestroy = deviceAdaptor->streamDestroy;
  globalDeviceHandle.streamCopy = deviceAdaptor->streamCopy;
  globalDeviceHandle.streamFree = deviceAdaptor->streamFree;
  globalDeviceHandle.streamSynchronize = deviceAdaptor->streamSynchronize;
  globalDeviceHandle.streamQuery = deviceAdaptor->streamQuery;
  globalDeviceHandle.streamWaitEvent = deviceAdaptor->streamWaitEvent;
  // Event functions
  globalDeviceHandle.eventCreate = deviceAdaptor->eventCreate;
  globalDeviceHandle.eventDestroy = deviceAdaptor->eventDestroy;
  globalDeviceHandle.eventRecord = deviceAdaptor->eventRecord;
  globalDeviceHandle.eventSynchronize = deviceAdaptor->eventSynchronize;
  globalDeviceHandle.eventQuery = deviceAdaptor->eventQuery;
  globalDeviceHandle.eventElapsedTime = deviceAdaptor->eventElapsedTime;
  // IpcMemHandle functions
  globalDeviceHandle.ipcMemHandleCreate = deviceAdaptor->ipcMemHandleCreate;
  globalDeviceHandle.ipcMemHandleGet = deviceAdaptor->ipcMemHandleGet;
  globalDeviceHandle.ipcMemHandleOpen = deviceAdaptor->ipcMemHandleOpen;
  globalDeviceHandle.ipcMemHandleClose = deviceAdaptor->ipcMemHandleClose;
  globalDeviceHandle.ipcMemHandleFree = deviceAdaptor->ipcMemHandleFree;
}

flagcxResult_t flagcxEnsureCommReady(flagcxComm_t comm) {
  if (comm == NULL) {
    return flagcxInternalError;
  }
  if (comm->commType != flagcxCommunicatorHybrid &&
      comm->commType != flagcxCommunicatorHomo) {
    return flagcxInternalError;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxCommCheckSubmission(flagcxComm_t comm) {
  if (!comm)
    return flagcxInvalidArgument;
  return __atomic_load_n(&comm->closing, __ATOMIC_ACQUIRE) ||
                 comm->initRollbackPending || comm->pluginRollbackOnly
             ? flagcxInvalidUsage
             : flagcxSuccess;
}

bool useHomoComm(flagcxComm_t comm) {
  return comm->commType == flagcxCommunicatorHomo;
}

bool useHostComm() {
  const char *useHostComm = flagcxGetEnv("FLAGCX_USE_HOST_COMM");
  if (useHostComm) {
    return std::stoi(useHostComm) == 1;
  }
  return false;
}

bool useHeteroComm() {
  const char *useHeteroComm = flagcxGetEnv("FLAGCX_USE_HETERO_COMM");
  if (useHeteroComm) {
    return std::stoi(useHeteroComm) == 1;
  }
  return false;
}

struct flagcxDeviceHandleOwner {
  struct flagcxDeviceHandle handle;
  bool devicePluginHeld;
  bool cclPluginHeld;
};

flagcxResult_t flagcxDeviceHandleInit(flagcxDeviceHandle_t *output) {
  if (output == NULL)
    return flagcxInvalidArgument;
  *output = NULL;
  struct flagcxDeviceHandleOwner *owner = NULL;
  FLAGCXCHECK(flagcxCalloc(&owner, 1));
  *output = &owner->handle;
  flagcxResult_t result =
      flagcxDeviceAdaptorPluginInit(&owner->devicePluginHeld);
  if (result == flagcxSuccess)
    result = flagcxCCLAdaptorPluginInit(&owner->cclPluginHeld);
  owner->handle = globalDeviceHandle;
  if (result != flagcxSuccess) {
    flagcxResult_t cleanup = flagcxDeviceHandleFree(*output);
    if (cleanup != flagcxSuccess)
      return cleanup;
    *output = NULL;
  }
  return result;
}

flagcxResult_t flagcxDeviceHandleFree(flagcxDeviceHandle_t handle) {
  if (handle == NULL)
    return flagcxSuccess;
  struct flagcxDeviceHandleOwner *owner =
      (struct flagcxDeviceHandleOwner *)handle;
  if (owner->cclPluginHeld) {
    {
      flagcxResult_t cleanupStatus = (flagcxCCLAdaptorPluginFinalize());
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    owner->cclPluginHeld = false;
  }
  if (owner->devicePluginHeld) {
    flagcxResult_t result = flagcxDeviceAdaptorPluginFinalize();
    if (result != flagcxSuccess)
      return result;
    owner->devicePluginHeld = false;
  }
  free(owner);
  return flagcxSuccess;
}

flagcxResult_t flagcxHandleInit(flagcxHandlerGroup_t *handler) {
  if (handler == NULL)
    return flagcxInvalidArgument;
  *handler = NULL;
  FLAGCXCHECK(flagcxCalloc(handler, 1));
  flagcxResult_t result = flagcxDeviceHandleInit(&(*handler)->devHandle);
  if (result != flagcxSuccess && (*handler)->devHandle == NULL) {
    free(*handler);
    *handler = NULL;
  }
  return result;
}

flagcxResult_t flagcxHandleFree(flagcxHandlerGroup_t handler) {
  if (handler == NULL)
    return flagcxSuccess;
  flagcxResult_t result = flagcxDeviceHandleFree(handler->devHandle);
  if (result != flagcxSuccess)
    return result;
  handler->devHandle = NULL;
  handler->uniqueId = NULL;
  handler->comm = NULL;
  free(handler);
  return flagcxSuccess;
}

static flagcxResult_t flagcxMemFreeByBackend(void *ptr,
                                             flagcxMemAllocBackend_t backend) {
  switch (backend) {
    case flagcxMemAllocBackendNative:
      if (deviceAdaptor == nullptr || deviceAdaptor->gdrMemFree == nullptr) {
        WARN("flagcxMemFree: native allocator is not available");
        return flagcxInternalError;
      }
      return deviceAdaptor->gdrMemFree(ptr, nullptr);
    case flagcxMemAllocBackendCcl:
      if (cclAdaptors[flagcxCCLAdaptorDevice] == nullptr ||
          cclAdaptors[flagcxCCLAdaptorDevice]->memFree == nullptr) {
        WARN("flagcxMemFree: CCL allocator is not available");
        return flagcxInternalError;
      }
      return cclAdaptors[flagcxCCLAdaptorDevice]->memFree(ptr);
    case flagcxMemAllocBackendShmem:
      if (shmemAdaptor == nullptr || shmemAdaptor->free == nullptr) {
        WARN("flagcxMemFree: SHMEM allocator is not available");
        return flagcxInternalError;
      }
      return shmemAdaptor->free(ptr);
    default:
      WARN("flagcxMemFree: unknown allocation backend %d", (int)backend);
      return flagcxInvalidArgument;
  }
}

flagcxResult_t flagcxMemAlloc(void **ptr, size_t size,
                              flagcxMemAllocator_t allocator) {
  if (ptr == NULL || size == 0) {
    WARN("Invalid ptr(NULL) or size(0) for allocation.");
    return flagcxInvalidArgument;
  }
  *ptr = nullptr;

  flagcxResult_t res = flagcxSuccess;
  flagcxMemAllocBackend_t backend = flagcxMemAllocBackendNative;
  switch (allocator) {
    case flagcxMemCCL:
      if (useHeteroComm()) {
        backend = flagcxMemAllocBackendNative;
        if (deviceAdaptor == nullptr || deviceAdaptor->gdrMemAlloc == nullptr) {
          WARN("flagcxMemAlloc: native allocator is not available");
          return flagcxInternalError;
        }
        res = deviceAdaptor->gdrMemAlloc(ptr, size, nullptr);
      } else {
        backend = flagcxMemAllocBackendCcl;
        if (cclAdaptors[flagcxCCLAdaptorDevice] == nullptr ||
            cclAdaptors[flagcxCCLAdaptorDevice]->memAlloc == nullptr) {
          WARN("flagcxMemAlloc: CCL allocator is not available");
          return flagcxInternalError;
        }
        res = cclAdaptors[flagcxCCLAdaptorDevice]->memAlloc(ptr, size);
      }
      break;
    case flagcxMemSHMEM:
      backend = flagcxMemAllocBackendShmem;
      if (shmemAdaptor == nullptr || shmemAdaptor->malloc == nullptr) {
        WARN("flagcxMemAlloc: SHMEM allocator is not available");
        return flagcxInternalError;
      }
      res = shmemAdaptor->malloc(ptr, size);
      break;
    default:
      WARN("flagcxMemAlloc: unknown allocator %d", (int)allocator);
      return flagcxInvalidArgument;
  }

  if (res != flagcxSuccess) {
    if (*ptr != nullptr) {
      flagcxResult_t freeRes = flagcxMemFreeByBackend(*ptr, backend);
      if (freeRes != flagcxSuccess)
        WARN("flagcxMemAlloc: failed to roll back partial allocation");
      *ptr = nullptr;
    }
    return res;
  }
  if (*ptr == nullptr) {
    WARN("flagcxMemAlloc: backend %d returned a null pointer", (int)backend);
    return flagcxUnhandledDeviceError;
  }

  // Latest adaptors explicitly advertise whether their native allocator uses
  // VMM. A frozen v1 plugin cannot expose that field, so preserve its previous
  // environment-driven routing through latest-only loader metadata. Local
  // symmetric flat-map support is a separate capability and is not evidence
  // about the allocation itself.
  bool isVmm = backend == flagcxMemAllocBackendNative &&
               flagcxDeviceAdaptorNativeAllocIsVmm(deviceAdaptor,
                                                   flagcxParamVmmEnable());
  flagcxMemAllocationInfo info{*ptr, size, allocator, backend, isVmm};
  // Native non-VMM allocations are made on the calling device. Other
  // allocators may span devices or use their own context.
  int device = -1;
  if (backend == flagcxMemAllocBackendNative && !isVmm && deviceAdaptor &&
      deviceAdaptor->getDevice &&
      deviceAdaptor->getDevice(&device) == flagcxSuccess && device >= 0)
    info.devicePlusOne = device + 1;
  res = globalMemAllocRegistry.insert(info);
  if (res != flagcxSuccess) {
    flagcxResult_t freeRes = flagcxMemFreeByBackend(*ptr, backend);
    if (freeRes != flagcxSuccess)
      WARN("flagcxMemAlloc: failed to roll back untracked allocation");
    *ptr = nullptr;
    return res;
  }

  return flagcxSuccess;
}

flagcxResult_t flagcxMemFree(void *ptr, flagcxMemAllocator_t allocator) {
  if (ptr == NULL) {
    WARN("Invalid pointer(=NULL) for de-allocation.");
    return flagcxSuccess;
  }

  flagcxMemAllocationInfo info;
  flagcxResult_t res = globalMemAllocRegistry.findExact(ptr, &info);
  if (res != flagcxSuccess) {
    WARN("flagcxMemFree: pointer was not allocated by flagcxMemAlloc");
    return flagcxInvalidUsage;
  }
  if (allocator != info.allocator) {
    WARN("flagcxMemFree: allocator mismatch (requested %d, recorded %d)",
         (int)allocator, (int)info.allocator);
    return flagcxInvalidUsage;
  }

  // Remove ownership before calling the backend so concurrent frees cannot
  // both release the same allocation. Restore it if the backend rejects the
  // free and still owns the memory.
  FLAGCXCHECK(globalMemAllocRegistry.erase(ptr));
  res = flagcxMemFreeByBackend(ptr, info.backend);
  if (res != flagcxSuccess) {
    flagcxResult_t restoreRes = globalMemAllocRegistry.insert(info);
    if (restoreRes != flagcxSuccess)
      WARN("flagcxMemFree: failed to restore allocation provenance");
    return res;
  }
  INFO(FLAGCX_REG, "flagcxMemFree: backend %d memory deallocated",
       (int)info.backend);
  return flagcxSuccess;
}

// Build full-mesh IB connections (including self-loopback) for one-sided ops.
// Called once on the first flagcxOneSideRegister invocation; stored in
// handle[0]. Pattern aligned with NCCL GIN gin.cc:146-158.
// Build one full-mesh of IB connections for a single context.
// On success, stores sendComms[peer] and recvComms[peer] arrays into
// *outSend/*outRecv.
static flagcxResult_t
flagcxOneSideConvergeStatus(struct bootstrapState *bootstrap, int rank,
                            int nranks, flagcxResult_t localStatus) {
  if (bootstrap == NULL || rank < 0 || rank >= nranks || nranks <= 0)
    return flagcxInvalidArgument;
  constexpr int root = 0;
  constexpr int gatherTag = 0x5970;
  constexpr int broadcastTag = 0x5971;
  int local = static_cast<int>(localStatus);
  int common = local;
  if (rank == root) {
    for (int peer = 1; peer < nranks; peer++) {
      int peerStatus = static_cast<int>(flagcxSuccess);
      FLAGCXCHECK(bootstrapRecv(bootstrap, peer, gatherTag, &peerStatus,
                                sizeof(peerStatus)));
      if (common == flagcxSuccess && peerStatus != flagcxSuccess)
        common = peerStatus;
    }
    for (int peer = 1; peer < nranks; peer++)
      FLAGCXCHECK(bootstrapSend(bootstrap, peer, broadcastTag, &common,
                                sizeof(common)));
  } else {
    FLAGCXCHECK(
        bootstrapSend(bootstrap, root, gatherTag, &local, sizeof(local)));
    FLAGCXCHECK(
        bootstrapRecv(bootstrap, root, broadcastTag, &common, sizeof(common)));
  }
  return static_cast<flagcxResult_t>(common);
}

struct flagcxOneSideRoundProgress {
  int context;
  int round;
  int status;
  int ready;
};

// Every rank participates after each bounded batch of non-blocking
// connect/accept progress. This is both the per-round barrier and the failure
// path: no rank leaves the progress loop while another rank is still in it.
static flagcxResult_t flagcxOneSideConvergeRound(
    struct bootstrapState *bootstrap, int rank, int nranks, int context,
    int round, flagcxResult_t localStatus, bool localReady, bool *allReady) {
  if (bootstrap == NULL || allReady == NULL || rank < 0 || rank >= nranks ||
      nranks <= 0)
    return flagcxInvalidArgument;
  constexpr int gatherTag = 0x5972;
  constexpr int broadcastTag = 0x5973;
  flagcxOneSideRoundProgress local = {
      context, round, static_cast<int>(localStatus), localReady ? 1 : 0};
  flagcxOneSideRoundProgress common = local;
  if (rank == 0) {
    for (int peer = 1; peer < nranks; ++peer) {
      flagcxOneSideRoundProgress remote = {};
      FLAGCXCHECK(
          bootstrapRecv(bootstrap, peer, gatherTag, &remote, sizeof(remote)));
      if (remote.context != context || remote.round != round) {
        common.status = flagcxInternalError;
      } else if (common.status == flagcxSuccess &&
                 remote.status != flagcxSuccess) {
        common.status = remote.status;
      }
      common.ready &= remote.ready;
    }
    for (int peer = 1; peer < nranks; ++peer)
      FLAGCXCHECK(bootstrapSend(bootstrap, peer, broadcastTag, &common,
                                sizeof(common)));
  } else {
    FLAGCXCHECK(bootstrapSend(bootstrap, 0, gatherTag, &local, sizeof(local)));
    FLAGCXCHECK(
        bootstrapRecv(bootstrap, 0, broadcastTag, &common, sizeof(common)));
  }
  *allReady = common.ready != 0;
  return static_cast<flagcxResult_t>(common.status);
}

struct flagcxOneSideMeshCleanup {
  flagcxNetHandle_t *allHandles;
  void *listenComm;
  void **sendComms;
  void **recvComms;
  int nRanks;
  int activeConnectPeer;
  flagcxOneSideMeshCleanup *next;
};

// Keep every unclosed resource in the token if a provider close/reset fails.
// The next collective registration (or comm teardown) retries this token
// before a new listen handle can be published.
static flagcxResult_t
flagcxOneSideCleanupMesh(struct flagcxHeteroComm *heteroComm,
                         struct flagcxOneSideMeshCleanup *cleanup) {
  auto *net = heteroComm->netAdaptor;
  int peer = cleanup->activeConnectPeer;
  if (peer >= 0 && cleanup->allHandles != NULL && cleanup->sendComms != NULL &&
      cleanup->sendComms[peer] == NULL && net->resetConnect != NULL) {
    flagcxResult_t result = net->resetConnect(&cleanup->allHandles[peer]);
    if (result != flagcxSuccess)
      return result;
    cleanup->activeConnectPeer = -1;
  }
  if (cleanup->listenComm != NULL && net->resetListenAccept != NULL) {
    flagcxResult_t result = net->resetListenAccept(cleanup->listenComm);
    if (result != flagcxSuccess)
      return result;
  }
  for (int i = 0; i < cleanup->nRanks; ++i) {
    if (cleanup->sendComms != NULL && cleanup->sendComms[i] != NULL) {
      flagcxResult_t result = net->closeSend(cleanup->sendComms[i]);
      if (result != flagcxSuccess)
        return result;
      cleanup->sendComms[i] = NULL;
    }
    if (cleanup->recvComms != NULL && cleanup->recvComms[i] != NULL) {
      flagcxResult_t result = net->closeRecv(cleanup->recvComms[i]);
      if (result != flagcxSuccess)
        return result;
      cleanup->recvComms[i] = NULL;
    }
  }
  if (cleanup->listenComm != NULL) {
    flagcxResult_t result = net->closeListen(cleanup->listenComm);
    if (result != flagcxSuccess)
      return result;
    cleanup->listenComm = NULL;
  }
  free(cleanup->allHandles);
  free(cleanup->sendComms);
  free(cleanup->recvComms);
  cleanup->allHandles = NULL;
  cleanup->sendComms = NULL;
  cleanup->recvComms = NULL;
  return flagcxSuccess;
}

static flagcxResult_t
flagcxOneSideBuildOneContext(struct flagcxHeteroComm *heteroComm, int nranks,
                             int rank, int contextIdx, void ***outSend,
                             void ***outRecv) {
  flagcxResult_t res = flagcxSuccess;
  void *listenComm = NULL;
  flagcxNetHandle_t *allHandles = NULL;
  void **sendComms = NULL;
  void **recvComms = NULL;
  int activeConnectPeer = -1;
  auto *cleanup = static_cast<flagcxOneSideMeshCleanup *>(
      calloc(1, sizeof(flagcxOneSideMeshCleanup)));

  if (cleanup == NULL)
    res = flagcxSystemError;
  if (res == flagcxSuccess)
    res = flagcxCalloc(&sendComms, nranks);
  if (res == flagcxSuccess)
    res = flagcxCalloc(&recvComms, nranks);

  flagcxNetHandle_t myListenHandle = {};
  if (res == flagcxSuccess)
    res = heteroComm->netAdaptor->listen(heteroComm->netDev,
                                         (void *)myListenHandle, &listenComm);
  if (res == flagcxSuccess)
    res = flagcxCalloc(&allHandles, nranks);

  // No rank enters the listen-handle collective until every rank completed
  // local allocation/listen preparation successfully.
  {
    flagcxResult_t common =
        flagcxOneSideConvergeStatus(heteroComm->bootstrap, rank, nranks, res);
    if (common != flagcxSuccess) {
      res = common;
      goto fail_handles;
    }
  }

  {
    memcpy(&allHandles[rank], &myListenHandle, sizeof(flagcxNetHandle_t));
    res = bootstrapCollAllGather(heteroComm->bootstrap, (void *)allHandles,
                                 sizeof(flagcxNetHandle_t));
    res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, rank, nranks, res);
    if (res != flagcxSuccess)
      goto fail_handles;

    // NCCL GIN's full mesh has a barrier after each round. Converge bounded
    // progress batches as well, so a rank-local failure wakes peers that are
    // still waiting for their connect/accept to finish.
    for (int i = 0; i < nranks; i++) {
      int connectPeer = (rank + i) % nranks;
      int acceptPeer = (rank - i + nranks) % nranks;
      activeConnectPeer = connectPeer;
      bool allReady = false;
      while (!allReady) {
        flagcxResult_t localResult = flagcxSuccess;
        // Bound local spinning so a failed peer can join the status exchange
        // even if this rank's connection remains pending indefinitely.
        for (int attempt = 0; attempt < 32; ++attempt) {
          if (sendComms[connectPeer] == NULL) {
            localResult = heteroComm->netAdaptor->connect(
                heteroComm->netDev, (void *)&allHandles[connectPeer],
                &sendComms[connectPeer]);
            if (localResult != flagcxSuccess &&
                localResult != flagcxInProgress) {
              INFO(FLAGCX_REG,
                   "flagcxOneSideBuildFullMesh: ctx %d connect to peer %d "
                   "failed, res=%d",
                   contextIdx, connectPeer, localResult);
              break;
            }
          }
          if (recvComms[acceptPeer] == NULL) {
            localResult = heteroComm->netAdaptor->accept(
                listenComm, &recvComms[acceptPeer]);
            if (localResult != flagcxSuccess &&
                localResult != flagcxInProgress) {
              INFO(FLAGCX_REG,
                   "flagcxOneSideBuildFullMesh: ctx %d accept from peer %d "
                   "failed, res=%d",
                   contextIdx, acceptPeer, localResult);
              break;
            }
          }
          if (sendComms[connectPeer] != NULL && recvComms[acceptPeer] != NULL)
            break;
          sched_yield();
        }
        if (localResult == flagcxInProgress)
          localResult = flagcxSuccess;
        res = flagcxOneSideConvergeRound(
            heteroComm->bootstrap, rank, nranks, contextIdx, i, localResult,
            sendComms[connectPeer] != NULL && recvComms[acceptPeer] != NULL,
            &allReady);
        if (res != flagcxSuccess)
          goto fail_handles;
      }
      activeConnectPeer = -1;
    }

    res = heteroComm->netAdaptor->closeListen(listenComm);
    if (res != flagcxSuccess)
      goto fail_handles;
    listenComm = NULL;
    free(allHandles);
  }

  free(cleanup);
  INFO(FLAGCX_REG, "flagcxOneSideBuildFullMesh: rank %d ctx %d, %d connections",
       rank, contextIdx, nranks);
  *outSend = sendComms;
  *outRecv = recvComms;
  return flagcxSuccess;

fail_handles:
  if (cleanup != NULL) {
    cleanup->allHandles = allHandles;
    cleanup->listenComm = listenComm;
    cleanup->sendComms = sendComms;
    cleanup->recvComms = recvComms;
    cleanup->nRanks = nranks;
    cleanup->activeConnectPeer = activeConnectPeer;
    flagcxResult_t cleanupResult =
        flagcxOneSideCleanupMesh(heteroComm, cleanup);
    if (cleanupResult == flagcxSuccess) {
      free(cleanup);
    } else {
      WARN("flagcxOneSideBuildFullMesh: ctx %d rollback failed (%d); "
           "retaining connection ownership for retry",
           contextIdx, cleanupResult);
      cleanup->next = heteroComm->pendingOneSideMeshCleanup;
      heteroComm->pendingOneSideMeshCleanup = cleanup;
    }
  } else {
    free(allHandles);
    free(sendComms);
    free(recvComms);
  }
  *outSend = NULL;
  *outRecv = NULL;
  return res;
}

static flagcxResult_t
flagcxOneSideBuildFullMesh(struct flagcxHeteroComm *heteroComm,
                           struct flagcxOneSideHandleInfo *info) {
  int nranks = heteroComm->nRanks;
  int rank = heteroComm->rank;
  flagcxResult_t res = flagcxSuccess;

  // Determine number of contexts: 1 (RMA proxy) + N (kernel proxy threads).
  // contextCount defaults to 0; only set by flagcxProxyInit when
  // COMPILE_KERNEL_HOST. Ensure proxy is initialized so contextCount is
  // reliable.
  int nContexts = 1;
  if (heteroComm->proxyState != NULL &&
      heteroComm->proxyState->initialized == 0) {
    res = flagcxProxyInit(heteroComm);
  }
  if (res == flagcxSuccess && heteroComm->proxyState != NULL)
    nContexts = 1 + heteroComm->proxyState->kernelState.contextCount;
  info->nContexts = nContexts;
  info->nRanks = nranks;
  // The caller retains this owner even when allocation or a later context
  // fails. Its normal cleanup path can then resume individual closes.
  info->ownsConnections = 1;

  if (res == flagcxSuccess)
    res = flagcxCalloc(&info->contextSendComms, nContexts);
  if (res == flagcxSuccess)
    res = flagcxCalloc(&info->contextRecvComms, nContexts);
  res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, rank, nranks, res);
  if (res != flagcxSuccess)
    return res;

  // Build one full-mesh per context (collective: all ranks participate per
  // round)
  for (int ctx = 0; ctx < nContexts; ctx++) {
    flagcxResult_t localResult = flagcxOneSideBuildOneContext(
        heteroComm, nranks, rank, ctx, &info->contextSendComms[ctx],
        &info->contextRecvComms[ctx]);
    // Converge connection outcomes before any rank advances to the next
    // context or to MR metadata exchange.
    res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, rank, nranks,
                                      localResult);
    if (res != flagcxSuccess)
      return res;
  }

  // Legacy aliases: context 0 = RMA proxy
  info->fullSendComms = info->contextSendComms[0];
  info->fullRecvComms = info->contextRecvComms[0];

  INFO(FLAGCX_REG,
       "flagcxOneSideBuildFullMesh: rank %d, %d contexts × %d peers "
       "(including self-loopback)",
       rank, nContexts, nranks);
  return flagcxSuccess;
}

static flagcxResult_t
flagcxOneSideCleanupHandle(struct flagcxHeteroComm *,
                           struct flagcxOneSideHandleInfo *, bool);
static void flagcxOneSideRetainCleanup(struct flagcxHeteroComm *,
                                       struct flagcxOneSideHandleInfo *);

// Ensure full-mesh one-sided connections exist for this heteroComm.
// If no data handle has been registered yet, lazily build a connection-only
// handle at slot 0 so that signal/staging registration can proceed without
// requiring a prior flagcxCommRegister call.
// NOTE: This is a collective operation — all ranks must call it together.
static flagcxResult_t
flagcxOneSideEnsureFullMesh(struct flagcxHeteroComm *heteroComm) {
  if (heteroComm == NULL || heteroComm->netAdaptor == NULL ||
      heteroComm->netAdaptor->regMr == NULL)
    return flagcxNotSupported;

  if (heteroComm->bootstrap == NULL)
    return flagcxNotSupported;

  flagcxResult_t res = flagcxSuccess;
  struct flagcxOneSideHandleInfo *info = NULL;
  struct flagcxOneSideHandleInfo **publishHandles = heteroComm->oneSideHandles;
  int publishCapacity = heteroComm->oneSideHandleCapacity;
  bool replaceHandleArray = false;

  res = flagcxOneSideRetryPendingCleanup(heteroComm);
  res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                    heteroComm->nRanks, res);
  if (res != flagcxSuccess)
    return res;

  // Only take the existing-mesh fast path after every rank has retried and
  // converged cleanup retained by an earlier failed registration rollback.
  if (heteroComm->oneSideHandleCount > 0 &&
      heteroComm->oneSideHandles[0] != NULL &&
      heteroComm->oneSideHandles[0]->fullRecvComms != NULL) {
    return flagcxSuccess;
  }

  // Prepare capacity without publishing it until the full mesh converges.
  if (heteroComm->oneSideHandleCount >= heteroComm->oneSideHandleCapacity) {
    int newCap = heteroComm->oneSideHandleCapacity == 0
                     ? 4
                     : heteroComm->oneSideHandleCapacity * 2;
    publishHandles = (struct flagcxOneSideHandleInfo **)calloc(
        newCap, sizeof(struct flagcxOneSideHandleInfo *));
    if (publishHandles == NULL)
      res = flagcxSystemError;
    else {
      for (int i = 0; i < heteroComm->oneSideHandleCount; i++)
        publishHandles[i] = heteroComm->oneSideHandles[i];
      publishCapacity = newCap;
      replaceHandleArray = true;
    }
  }

  res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                    heteroComm->nRanks, res);
  if (res != flagcxSuccess)
    goto fail_info;
  res = flagcxCalloc(&info, 1);
  res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                    heteroComm->nRanks, res);
  if (res != flagcxSuccess)
    goto fail_info;
  res = flagcxOneSideBuildFullMesh(heteroComm, info);
  if (res != flagcxSuccess)
    goto fail_info;

  // Store at current slot (should be slot 0 if this is truly the first)
  {
    int slot = heteroComm->oneSideHandleCount;
    if (replaceHandleArray) {
      free(heteroComm->oneSideHandles);
      heteroComm->oneSideHandles = publishHandles;
      heteroComm->oneSideHandleCapacity = publishCapacity;
      replaceHandleArray = false;
    }
    heteroComm->oneSideHandles[slot] = info;
    heteroComm->oneSideHandleCount = slot + 1;

    // Publish sendComms to RMA proxy so its progress thread can use them
    if (slot == 0 && info->fullSendComms != NULL) {
      flagcxHeteroRmaProxyPublishSendComms(heteroComm, info->fullSendComms);
    }
  }

  INFO(FLAGCX_REG,
       "flagcxOneSideEnsureFullMesh: lazily built full-mesh connections "
       "(slot %d)",
       heteroComm->oneSideHandleCount - 1);
  return flagcxSuccess;

fail_info:
  if (info != NULL) {
    flagcxResult_t cleanupResult =
        flagcxOneSideCleanupHandle(heteroComm, info, true);
    if (cleanupResult != flagcxSuccess) {
      flagcxOneSideRetainCleanup(heteroComm, info);
      res = cleanupResult;
    } else {
      free(info);
    }
  }
  if (replaceHandleArray)
    free(publishHandles);
  return res;
}

static flagcxResult_t flagcxOneSideGetMrInfo(struct flagcxNetAdaptor *net,
                                             void *mrHandle,
                                             struct flagcxNetMrInfo *mrInfo) {
  if (net == NULL || mrHandle == NULL || mrInfo == NULL)
    return flagcxInvalidArgument;
  if (net->getMrInfo == NULL)
    return flagcxNotSupported;

  memset(mrInfo, 0, sizeof(*mrInfo));
  FLAGCXCHECK(net->getMrInfo(mrHandle, mrInfo));
  if (mrInfo->nKeys == 0 || mrInfo->nKeys > FLAGCX_NET_MAX_MR_KEYS)
    return flagcxInternalError;
  return flagcxSuccess;
}

static flagcxResult_t
flagcxOneSideExchangeMrInfo(struct bootstrapState *bootstrap, int rank,
                            int nranks, void *buffer, size_t size,
                            const struct flagcxNetMrInfo *localMrInfo,
                            struct flagcxOneSideHandleInfo *info) {
  if (bootstrap == NULL || info == NULL || localMrInfo == NULL || rank < 0 ||
      rank >= nranks)
    return flagcxInvalidArgument;

  flagcxResult_t res = flagcxSuccess;
  res = flagcxCalloc(&info->baseVas, nranks);
  if (res == flagcxSuccess)
    res = flagcxCalloc(&info->regionSizes, nranks);
  if (res == flagcxSuccess)
    res = flagcxCalloc(&info->mrInfos, nranks);
  res = flagcxOneSideConvergeStatus(bootstrap, rank, nranks, res);
  if (res != flagcxSuccess)
    goto fail;

  info->baseVas[rank] = (uintptr_t)buffer;
  info->regionSizes[rank] = size;
  info->mrInfos[rank] = *localMrInfo;
  info->nRanks = nranks;

  res = bootstrapCollAllGather(bootstrap, info->baseVas, sizeof(uintptr_t));
  res = flagcxOneSideConvergeStatus(bootstrap, rank, nranks, res);
  if (res != flagcxSuccess)
    goto fail;
  res = bootstrapCollAllGather(bootstrap, info->regionSizes, sizeof(size_t));
  res = flagcxOneSideConvergeStatus(bootstrap, rank, nranks, res);
  if (res != flagcxSuccess)
    goto fail;
  res = bootstrapCollAllGather(bootstrap, info->mrInfos,
                               sizeof(struct flagcxNetMrInfo));
  res = flagcxOneSideConvergeStatus(bootstrap, rank, nranks, res);
  if (res != flagcxSuccess)
    goto fail;
  return flagcxSuccess;

fail:
  free(info->mrInfos);
  free(info->regionSizes);
  free(info->baseVas);
  info->mrInfos = NULL;
  info->regionSizes = NULL;
  info->baseVas = NULL;
  return res;
}

// The FIFO encodes offsets from the MR base, which can differ from the
// beginning of a DevMem view. Mirror the transport's two range checks.
flagcxResult_t flagcxOneSidePrepareProxyLimits(flagcxOneSideHandleInfo *info) {
  if (!info || info->nRanks <= 0 || !info->regionSizes || !info->baseVas ||
      info->devRegionLimits || size_t(info->nRanks) > SIZE_MAX / sizeof(size_t))
    return flagcxInvalidArgument;
  const auto limit = [info](int rank) -> size_t {
    return std::min<size_t>(info->regionSizes[rank],
                            UINTPTR_MAX - info->baseVas[rank]);
  };
  const size_t first = limit(0);
  int i = 1;
  while (i < info->nRanks && limit(i) == first)
    ++i;
  if (i == info->nRanks)
    return flagcxSuccess;

  const size_t bytes = sizeof(size_t) * size_t(info->nRanks);
  auto *limits = static_cast<size_t *>(malloc(bytes));
  if (!limits)
    return flagcxSystemError;
  for (int rank = 0; rank < info->nRanks; ++rank)
    limits[rank] = limit(rank);

  // The registration rollback owns the allocation even if the copy fails.
  void *device = nullptr;
  flagcxResult_t result =
      deviceAdaptor->deviceMalloc(&device, bytes, flagcxMemDevice, nullptr);
  info->devRegionLimits = static_cast<size_t *>(device);
  if (result == flagcxSuccess)
    result = device ? deviceAdaptor->deviceMemcpy(device, limits, bytes,
                                                  flagcxMemcpyHostToDevice,
                                                  nullptr, nullptr)
                    : flagcxInternalError;
  free(limits);
  return result;
}

static flagcxResult_t
flagcxOneSideReleaseLocalMr(struct flagcxHeteroComm *heteroComm,
                            struct flagcxOneSideHandleInfo *info) {
  if (info->localMrHandle != NULL) {
    if (heteroComm == NULL || heteroComm->netAdaptor == NULL ||
        heteroComm->netAdaptor->deregMr == NULL || info->localRecvComm == NULL)
      return flagcxInternalError;
    flagcxResult_t result = heteroComm->netAdaptor->deregMr(
        info->localRecvComm, info->localMrHandle);
    if (result != flagcxSuccess)
      return result;
    info->localMrHandle = NULL;
    info->ownsLocalMr = 0;
  }
  if (info->devRegionLimits) {
    flagcxResult_t result = deviceAdaptor->deviceFree(info->devRegionLimits,
                                                      flagcxMemDevice, nullptr);
    if (result != flagcxSuccess)
      return result;
    info->devRegionLimits = nullptr;
  }
  free(info->mrInfos);
  free(info->regionSizes);
  free(info->baseVas);
  info->mrInfos = NULL;
  info->regionSizes = NULL;
  info->baseVas = NULL;
  return flagcxSuccess;
}

static flagcxResult_t
flagcxOneSideCloseConnections(struct flagcxHeteroComm *heteroComm,
                              struct flagcxOneSideHandleInfo *info) {
  if (info == NULL || !info->ownsConnections)
    return flagcxSuccess;
  if (heteroComm == NULL)
    return flagcxInvalidArgument;
  struct flagcxNetAdaptor *net = heteroComm->netAdaptor;
  for (int ctx = 0; ctx < info->nContexts; ctx++) {
    for (int peer = 0; peer < info->nRanks; peer++) {
      if (info->contextSendComms != NULL &&
          info->contextSendComms[ctx] != NULL &&
          info->contextSendComms[ctx][peer] != NULL) {
        if (net == NULL || net->closeSend == NULL)
          return flagcxInternalError;
        flagcxResult_t result =
            net->closeSend(info->contextSendComms[ctx][peer]);
        if (result != flagcxSuccess)
          return result;
        info->contextSendComms[ctx][peer] = NULL;
      }
      if (info->contextRecvComms != NULL &&
          info->contextRecvComms[ctx] != NULL &&
          info->contextRecvComms[ctx][peer] != NULL) {
        if (net == NULL || net->closeRecv == NULL)
          return flagcxInternalError;
        flagcxResult_t result =
            net->closeRecv(info->contextRecvComms[ctx][peer]);
        if (result != flagcxSuccess)
          return result;
        info->contextRecvComms[ctx][peer] = NULL;
      }
    }
  }
  for (int ctx = 0; ctx < info->nContexts; ctx++) {
    if (info->contextSendComms != NULL)
      free(info->contextSendComms[ctx]);
    if (info->contextRecvComms != NULL)
      free(info->contextRecvComms[ctx]);
  }
  free(info->contextSendComms);
  free(info->contextRecvComms);
  info->contextSendComms = NULL;
  info->contextRecvComms = NULL;
  info->fullSendComms = NULL;
  info->fullRecvComms = NULL;
  info->ownsConnections = 0;
  info->nRanks = 0;
  info->nContexts = 0;
  return flagcxSuccess;
}

// Release one handle in dependency order. On deregMr failure absolutely no
// upper-level ownership is discarded, so the same object can be retried.
static flagcxResult_t
flagcxOneSideCleanupHandle(struct flagcxHeteroComm *heteroComm,
                           struct flagcxOneSideHandleInfo *info,
                           bool closeConnections) {
  if (info == NULL)
    return flagcxSuccess;
  flagcxResult_t pending = flagcxHeteroDrainFlushRequests(heteroComm);
  FLAGCXCHECK(pending);
  if (pending == flagcxInProgress)
    return pending;
  flagcxResult_t release = flagcxOneSideReleaseLocalMr(heteroComm, info);
  if (release != flagcxSuccess)
    return release;
  if (closeConnections) {
    flagcxResult_t result = flagcxOneSideCloseConnections(heteroComm, info);
    if (result != flagcxSuccess)
      return result;
  }
  return flagcxSuccess;
}

static void flagcxOneSideRetainCleanup(struct flagcxHeteroComm *heteroComm,
                                       struct flagcxOneSideHandleInfo *info) {
  info->cleanupNext = heteroComm->pendingOneSideCleanup;
  heteroComm->pendingOneSideCleanup = info;
}

flagcxResult_t
flagcxOneSideRetryPendingCleanup(struct flagcxHeteroComm *heteroComm) {
  while (heteroComm->pendingOneSideMeshCleanup != NULL) {
    struct flagcxOneSideMeshCleanup *cleanup =
        heteroComm->pendingOneSideMeshCleanup;
    flagcxResult_t result = flagcxOneSideCleanupMesh(heteroComm, cleanup);
    if (result != flagcxSuccess)
      return result;
    heteroComm->pendingOneSideMeshCleanup = cleanup->next;
    free(cleanup);
  }
  while (heteroComm->pendingOneSideCleanup != NULL) {
    struct flagcxOneSideHandleInfo *info = heteroComm->pendingOneSideCleanup;
    flagcxResult_t result = flagcxOneSideCleanupHandle(heteroComm, info, true);
    if (result != flagcxSuccess)
      return result;
    heteroComm->pendingOneSideCleanup = info->cleanupNext;
    free(info);
  }
  return flagcxSuccess;
}

flagcxVmmMrRoute_t flagcxOneSideSelectVmmMrRoute(
    uint32_t deviceCaps, int netPtrSupport, bool dmaBufExportSupported,
    bool hasDmaBufRegistration, bool hasVaRegistration, bool dmaBufEnabled) {
  if (dmaBufEnabled && (deviceCaps & FLAGCX_VMM_MR_CAP_DMABUF) &&
      dmaBufExportSupported && (netPtrSupport & FLAGCX_PTR_DMABUF) &&
      hasDmaBufRegistration)
    return FLAGCX_VMM_MR_ROUTE_DMABUF;
  if ((deviceCaps & FLAGCX_VMM_MR_CAP_VA) &&
      (netPtrSupport & FLAGCX_PTR_CUDA) && hasVaRegistration)
    return FLAGCX_VMM_MR_ROUTE_VA;
  return FLAGCX_VMM_MR_ROUTE_NONE;
}

flagcxResult_t flagcxOneSideSelectCommonPublishSlot(const uint8_t *occupancy,
                                                    int nRanks, int nSlots,
                                                    int *slot) {
  if (nRanks <= 0 || nSlots < 0 || slot == nullptr ||
      (nSlots > 0 && occupancy == nullptr))
    return flagcxInvalidArgument;
  if (nSlots == 0) {
    *slot = 0;
    return flagcxSuccess;
  }

  const bool slotZeroOccupied = occupancy[0] != 0;
  for (int rank = 1; rank < nRanks; rank++) {
    if ((occupancy[rank * nSlots] != 0) != slotZeroOccupied)
      return flagcxInvalidUsage;
  }
  if (!slotZeroOccupied) {
    for (int rank = 0; rank < nRanks; rank++) {
      for (int i = 1; i < nSlots; i++) {
        if (occupancy[rank * nSlots + i] != 0)
          return flagcxInvalidUsage;
      }
    }
    *slot = 0;
    return flagcxSuccess;
  }

  for (int i = 1; i < nSlots; i++) {
    bool freeEverywhere = true;
    for (int rank = 0; rank < nRanks; rank++)
      freeEverywhere = freeEverywhere && occupancy[rank * nSlots + i] == 0;
    if (freeEverywhere) {
      *slot = i;
      return flagcxSuccess;
    }
  }
  *slot = nSlots;
  return flagcxSuccess;
}

bool flagcxOneSideRegistryRangeIsVmm(const void *buff, size_t size) {
  flagcxMemAllocationInfo allocation = {};
  return globalMemAllocRegistry.findRange(buff, size, &allocation) ==
             flagcxSuccess &&
         allocation.isVmm;
}

static flagcxResult_t flagcxOneSideValidateRegisteredMr(flagcxResult_t result,
                                                        const void *mrHandle) {
  // A provider that reports success without publishing an MR handle violates
  // the registration contract. Treat that as an internal error rather than a
  // capability miss so callers cannot silently fall back or skip the failure.
  return result == flagcxSuccess && mrHandle == NULL ? flagcxInternalError
                                                     : result;
}

static flagcxResult_t
flagcxOneSideGetDmaBufExportRange(void *buff, size_t size, void **exportBase,
                                  size_t *exportSize, uint64_t *dmaBufOffset) {
  if (buff == nullptr || size == 0 || exportBase == nullptr ||
      exportSize == nullptr || dmaBufOffset == nullptr)
    return flagcxInvalidArgument;

  flagcxMemAllocationInfo allocation = {};
  flagcxResult_t provenanceResult =
      globalMemAllocRegistry.findRange(buff, size, &allocation);
  if (provenanceResult != flagcxSuccess &&
      provenanceResult != flagcxInvalidUsage)
    return provenanceResult;

  // The allocation registry deliberately records the user-visible size, not
  // the allocator's granularity-rounded mapping extent. DMA-BUF export APIs
  // require the native extent, so always query it from the latest adaptor.
  // The registry remains the source of truth for ownership and user bounds.
  if (deviceAdaptor == nullptr || deviceAdaptor->getAddressRange == nullptr)
    return flagcxNotSupported;
  void *base = nullptr;
  size_t allocationSize = 0;
  flagcxResult_t rangeResult =
      deviceAdaptor->getAddressRange(buff, &base, &allocationSize);
  if (rangeResult != flagcxSuccess)
    return rangeResult;

  uintptr_t address = reinterpret_cast<uintptr_t>(buff);
  uintptr_t baseAddress = reinterpret_cast<uintptr_t>(base);
  if (base == nullptr || allocationSize == 0 || address < baseAddress)
    return flagcxInvalidUsage;
  size_t userOffset = address - baseAddress;
  if (userOffset > allocationSize || size > allocationSize - userOffset)
    return flagcxInvalidUsage;
  if (provenanceResult == flagcxSuccess) {
    uintptr_t trackedBase = reinterpret_cast<uintptr_t>(allocation.base);
    if (trackedBase < baseAddress || allocation.size > allocationSize ||
        trackedBase - baseAddress > allocationSize - allocation.size)
      return flagcxInvalidUsage;
  }

  long pageSizeResult = sysconf(_SC_PAGESIZE);
  if (pageSizeResult <= 0)
    return flagcxSystemError;
  uintptr_t pageSize = static_cast<uintptr_t>(pageSizeResult);
  uintptr_t registrationAddress = address - address % pageSize;
  // The export API requires both the base and length to be page aligned.
  // An ordinary cudaMalloc allocation is not guaranteed to meet that
  // requirement, so leave it eligible for ordinary VA registration.
  if (registrationAddress < baseAddress || baseAddress % pageSize != 0 ||
      allocationSize % pageSize != 0)
    return flagcxNotSupported;

  *exportBase = base;
  *exportSize = allocationSize;
  *dmaBufOffset = static_cast<uint64_t>(registrationAddress - baseAddress);
  return flagcxSuccess;
}

// Walk only the physical mappings touched by this MR. The adaptor's
// getAddressRange callback describes the mapping containing each address;
// unlike symPhysDescribe this query does not retain provider handles.
static flagcxResult_t flagcxOneSideGetVmmDmaBufExportRange(
    void *buff, size_t size, int expectedSegments, void **exportBase,
    size_t *exportSize, uint64_t *dmaBufOffset) {
  if (buff == nullptr || size == 0 || expectedSegments <= 0 ||
      exportBase == nullptr || exportSize == nullptr || dmaBufOffset == nullptr)
    return flagcxInvalidArgument;
  if (deviceAdaptor == nullptr || deviceAdaptor->getAddressRange == nullptr)
    return flagcxNotSupported;
  const uintptr_t address = reinterpret_cast<uintptr_t>(buff);
  if (size > std::numeric_limits<uintptr_t>::max() - address)
    return flagcxInvalidArgument;
  const uintptr_t userEnd = address + size;
  uintptr_t cursor = address;
  uintptr_t firstBase = 0;
  int count = 0;
  while (cursor < userEnd) {
    void *mappingBase = nullptr;
    size_t mappingSize = 0;
    flagcxResult_t result = deviceAdaptor->getAddressRange(
        reinterpret_cast<void *>(cursor), &mappingBase, &mappingSize);
    if (result != flagcxSuccess)
      return result;
    const uintptr_t base = reinterpret_cast<uintptr_t>(mappingBase);
    if (mappingSize == 0 || base > cursor ||
        mappingSize > std::numeric_limits<uintptr_t>::max() - base ||
        base + mappingSize <= cursor)
      return flagcxInvalidUsage;
    if (count == 0)
      firstBase = base;
    cursor = base + mappingSize;
    if (++count > expectedSegments)
      return flagcxNotSupported;
  }
  if (count != expectedSegments)
    return flagcxNotSupported;

  const long pageSize = sysconf(_SC_PAGESIZE);
  if (pageSize <= 0)
    return flagcxSystemError;
  const uintptr_t page = static_cast<uintptr_t>(pageSize);
  const uintptr_t registrationBase = address - address % page;
  if (firstBase % page != 0 || (cursor - firstBase) % page != 0 ||
      registrationBase < firstBase)
    return flagcxNotSupported;
  *exportBase = reinterpret_cast<void *>(firstBase);
  *exportSize = cursor - firstBase;
  *dmaBufOffset = static_cast<uint64_t>(registrationBase - firstBase);
  return flagcxSuccess;
}

static flagcxResult_t
flagcxOneSideChoosePublishSlot(flagcxHeteroComm_t heteroComm,
                               int *publishSlot) {
  if (heteroComm == nullptr || heteroComm->bootstrap == nullptr ||
      heteroComm->nRanks <= 0 || publishSlot == nullptr)
    return flagcxInvalidArgument;

  int *counts = nullptr;
  flagcxResult_t prepareResult = flagcxCalloc(&counts, heteroComm->nRanks);
  flagcxResult_t commonPrepare =
      flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                  heteroComm->nRanks, prepareResult);
  if (commonPrepare != flagcxSuccess) {
    free(counts);
    return commonPrepare;
  }
  counts[heteroComm->rank] = heteroComm->oneSideHandleCount;
  flagcxResult_t result =
      bootstrapCollAllGather(heteroComm->bootstrap, counts, sizeof(int));
  if (result != flagcxSuccess) {
    free(counts);
    return result;
  }
  int maxCount = 0;
  for (int rank = 0; rank < heteroComm->nRanks; rank++) {
    int count = counts[rank];
    if (count < 0) {
      free(counts);
      return flagcxInternalError;
    }
    if (count > maxCount)
      maxCount = count;
  }
  free(counts);
  if (maxCount == 0) {
    *publishSlot = 0;
    return flagcxSuccess;
  }

  size_t occupancyCount = 0;
  if (static_cast<size_t>(maxCount) >
      SIZE_MAX / static_cast<size_t>(heteroComm->nRanks)) {
    prepareResult = flagcxSystemError;
  } else {
    occupancyCount = static_cast<size_t>(heteroComm->nRanks) * maxCount;
  }
  uint8_t *occupancy = nullptr;
  if (prepareResult == flagcxSuccess)
    prepareResult = flagcxCalloc(&occupancy, occupancyCount);
  commonPrepare =
      flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                  heteroComm->nRanks, prepareResult);
  if (commonPrepare != flagcxSuccess) {
    free(occupancy);
    return commonPrepare;
  }
  uint8_t *local = occupancy + heteroComm->rank * maxCount;
  for (int i = 0; i < heteroComm->oneSideHandleCount; i++)
    local[i] = heteroComm->oneSideHandles[i] != nullptr ? 1 : 0;
  result = bootstrapCollAllGather(heteroComm->bootstrap, occupancy,
                                  maxCount * sizeof(uint8_t));
  if (result == flagcxSuccess)
    result = flagcxOneSideSelectCommonPublishSlot(occupancy, heteroComm->nRanks,
                                                  maxCount, publishSlot);
  free(occupancy);
  return result;
}

flagcxResult_t flagcxOneSideRegisterMr(struct flagcxHeteroComm *heteroComm,
                                       void *regComm, void *buff, size_t size,
                                       int ptrType, bool isVmm, int mrFlags,
                                       void **mrHandle,
                                       flagcxVmmMrRoute_t *selectedRoute,
                                       int mrRangeSegmentCount) {
  if (heteroComm == NULL || heteroComm->netAdaptor == NULL || regComm == NULL ||
      buff == NULL || size == 0 || mrHandle == NULL || selectedRoute == NULL ||
      mrRangeSegmentCount < 0)
    return flagcxInvalidArgument;
  *mrHandle = NULL;
  *selectedRoute = FLAGCX_VMM_MR_ROUTE_NONE;

  struct flagcxNetAdaptor *net = heteroComm->netAdaptor;
  const char *dmaBufEnv = flagcxGetEnv("FLAGCX_DMABUF_ENABLE");
  const bool dmaBufEnabled = dmaBufEnv != NULL && strcmp(dmaBufEnv, "1") == 0;
  if (ptrType == FLAGCX_PTR_CUDA && deviceAdaptor != NULL &&
      deviceAdaptor->symPhysSegmentCount != NULL) {
    int segmentCount = 0;
    flagcxResult_t countResult =
        deviceAdaptor->symPhysSegmentCount(buff, size, &segmentCount);
    if (countResult == flagcxSuccess) {
      if (segmentCount <= 0)
        return flagcxInternalError;
      if (mrRangeSegmentCount > 0 && mrRangeSegmentCount != segmentCount)
        return flagcxInvalidUsage;
      isVmm = true;
      mrRangeSegmentCount = segmentCount;
    } else if (countResult != flagcxNotSupported) {
      return countResult;
    }
  }
  isVmm = isVmm || mrRangeSegmentCount > 0;

  if (!isVmm || ptrType != FLAGCX_PTR_CUDA) {
    // Ordinary device allocations may use DMA-BUF too. Eligibility is
    // decided by exporting this allocation, not by assuming cudaMalloc uses
    // a particular driver allocation API.
    if (ptrType == FLAGCX_PTR_CUDA && dmaBufEnabled && deviceAdaptor != NULL &&
        deviceAdaptor->dmaSupport != NULL &&
        deviceAdaptor->getHandleForAddressRange != NULL &&
        net->regMrDmaBuf != NULL && net->getProperties != NULL) {
      flagcxNetProperties_t properties = {};
      flagcxResult_t result =
          net->getProperties(heteroComm->netDev, &properties);
      if (result != flagcxSuccess && result != flagcxNotSupported)
        return result;
      bool supported = false;
      if (result == flagcxSuccess &&
          (properties.ptrSupport & FLAGCX_PTR_DMABUF) != 0) {
        result = deviceAdaptor->dmaSupport(&supported);
        if (result != flagcxSuccess && result != flagcxNotSupported)
          return result;
      }
      if (supported) {
        void *exportBase = nullptr;
        size_t exportSize = 0;
        uint64_t offset = 0;
        int fd = -1;
        result = flagcxOneSideGetDmaBufExportRange(buff, size, &exportBase,
                                                   &exportSize, &offset);
        if (result == flagcxSuccess)
          result = deviceAdaptor->getHandleForAddressRange(&fd, exportBase,
                                                           exportSize, 0);
        if (result == flagcxSuccess && fd < 0)
          result = flagcxNotSupported;
        if (result == flagcxSuccess)
          result = net->regMrDmaBuf(regComm, buff, size, ptrType, offset, fd,
                                    mrFlags, mrHandle);
        if (fd >= 0)
          close(fd);
        result = flagcxOneSideValidateRegisteredMr(result, *mrHandle);
        if (result == flagcxSuccess) {
          *selectedRoute = FLAGCX_VMM_MR_ROUTE_DMABUF;
          return flagcxSuccess;
        }
        if (result != flagcxNotSupported)
          return result;
        if (*mrHandle != NULL) {
          if (net->deregMr == NULL)
            return flagcxInternalError;
          result = net->deregMr(regComm, *mrHandle);
          if (result != flagcxSuccess)
            return result;
          *mrHandle = NULL;
        }
      }
    }
    if (net->regMr == NULL)
      return flagcxNotSupported;
    flagcxResult_t result =
        net->regMr(regComm, buff, size, ptrType, mrFlags, mrHandle);
    result = flagcxOneSideValidateRegisteredMr(result, *mrHandle);
    if (result == flagcxSuccess)
      *selectedRoute = FLAGCX_VMM_MR_ROUTE_VA;
    return result;
  }

  const bool legacyDeviceV1 =
      deviceAdaptor != NULL && (deviceAdaptor->internalFlags &
                                FLAGCX_DEVICE_ADAPTOR_INTERNAL_LEGACY_V1) != 0;
  const bool legacyNetV1 =
      (net->internalFlags & FLAGCX_NET_ADAPTOR_INTERNAL_LEGACY_V1) != 0;
  const bool legacyV1 = legacyDeviceV1 || legacyNetV1;
  if (mrRangeSegmentCount == 0) {
    if (!legacyV1)
      return flagcxNotSupported;
    // A v1 registration has no segment query; its VMM allocation callback
    // supports only one physical allocation.
    mrRangeSegmentCount = 1;
  }
  const bool multiSegmentMr = mrRangeSegmentCount > 1;
  if (legacyV1 && multiSegmentMr)
    return flagcxNotSupported;
  if (legacyV1) {
    // v1 has no route capability bits. Its single-allocation behavior remains
    // callback driven, but the process-wide DMA-BUF switch still applies.
    if (dmaBufEnabled && deviceAdaptor != NULL &&
        deviceAdaptor->getHandleForAddressRange != NULL &&
        net->regMrDmaBuf != NULL) {
      int dmaBufFd = -1;
      flagcxResult_t exportResult = deviceAdaptor->getHandleForAddressRange(
          (void *)&dmaBufFd, buff, size, 0);
      if (exportResult == flagcxSuccess && dmaBufFd >= 0) {
        flagcxResult_t result = net->regMrDmaBuf(
            regComm, buff, size, ptrType, 0ULL, dmaBufFd, mrFlags, mrHandle);
        close(dmaBufFd);
        result = flagcxOneSideValidateRegisteredMr(result, *mrHandle);
        if (result == flagcxSuccess) {
          *selectedRoute = FLAGCX_VMM_MR_ROUTE_DMABUF;
          INFO(FLAGCX_REG,
               "Legacy v1 MR registered through DMA-BUF: buff=%p size=%zu",
               buff, size);
        }
        return result;
      }
      if (dmaBufFd >= 0)
        close(dmaBufFd);
    }

    if (net->regMr == NULL)
      return flagcxNotSupported;
    flagcxResult_t result =
        net->regMr(regComm, buff, size, ptrType, mrFlags, mrHandle);
    result = flagcxOneSideValidateRegisteredMr(result, *mrHandle);
    if (result == flagcxSuccess) {
      *selectedRoute = FLAGCX_VMM_MR_ROUTE_VA;
      INFO(FLAGCX_REG,
           "Legacy v1 MR registered through VA fallback: buff=%p size=%zu",
           buff, size);
    }
    return result;
  }

  flagcxNetProperties_t properties = {};
  if (net->getProperties == NULL)
    return flagcxNotSupported;
  flagcxResult_t propertiesResult =
      net->getProperties(heteroComm->netDev, &properties);
  if (propertiesResult != flagcxSuccess)
    return propertiesResult;

  // Match NCCL's operation-driven route selection: adaptor and provider
  // capabilities describe candidates, while exporting/registering this exact
  // allocation is the authoritative probe. Do not require the allocation to
  // appear in a private allocator map; externally-created VMM allocations are
  // valid inputs once symPhysAlloc has identified them as VMM-backed.
  const uint32_t deviceCaps = deviceAdaptor->vmmMrCaps;
  const uint32_t providerCaps = net->vmmMrCaps;
  const uint32_t effectiveCaps = deviceCaps & providerCaps;

  bool dmaBufExportSupported = false;
  if (dmaBufEnabled && (effectiveCaps & FLAGCX_VMM_MR_CAP_DMABUF) &&
      deviceAdaptor->dmaSupport != NULL) {
    flagcxResult_t supportResult =
        deviceAdaptor->dmaSupport(&dmaBufExportSupported);
    if (supportResult == flagcxNotSupported) {
      dmaBufExportSupported = false;
    } else if (supportResult != flagcxSuccess) {
      return supportResult;
    }
  }

  flagcxVmmMrRoute_t route = flagcxOneSideSelectVmmMrRoute(
      effectiveCaps, properties.ptrSupport, dmaBufExportSupported,
      deviceAdaptor->getHandleForAddressRange != NULL &&
          net->regMrDmaBuf != NULL,
      net->regMr != NULL, dmaBufEnabled);
  INFO(FLAGCX_REG,
       "VMM MR route selection: provider=%s dmaBufEnabled=%d deviceCaps=0x%x "
       "providerCaps=0x%x effectiveCaps=0x%x ptrSupport=0x%x "
       "dmaBufExport=%d regMrDmaBuf=%d regMr=%d selected=%d",
       net->name != NULL ? net->name : "unknown", dmaBufEnabled ? 1 : 0,
       deviceCaps, providerCaps, effectiveCaps, properties.ptrSupport,
       dmaBufExportSupported ? 1 : 0,
       deviceAdaptor->getHandleForAddressRange != NULL &&
               net->regMrDmaBuf != NULL
           ? 1
           : 0,
       net->regMr != NULL ? 1 : 0, static_cast<int>(route));
  if (route == FLAGCX_VMM_MR_ROUTE_NONE)
    return flagcxNotSupported;

  flagcxResult_t result = flagcxSuccess;
  if (route == FLAGCX_VMM_MR_ROUTE_DMABUF) {
    int dmaBufFd = -1;
    void *exportBase = nullptr;
    size_t exportSize = 0;
    uint64_t dmaBufOffset = 0;
    result = flagcxOneSideGetVmmDmaBufExportRange(
        buff, size, mrRangeSegmentCount, &exportBase, &exportSize,
        &dmaBufOffset);
    if (result == flagcxSuccess)
      result = deviceAdaptor->getHandleForAddressRange(
          (void *)&dmaBufFd, exportBase, exportSize, 0);
    if (result == flagcxSuccess && dmaBufFd < 0)
      result = flagcxNotSupported;
    INFO(FLAGCX_REG,
         "VMM MR DMA-BUF export: provider=%s base=%p size=%zu offset=%llu "
         "result=%d fdValid=%d",
         net->name != NULL ? net->name : "unknown", exportBase, exportSize,
         (unsigned long long)dmaBufOffset, static_cast<int>(result),
         dmaBufFd >= 0 ? 1 : 0);
    if (result == flagcxSuccess) {
      result = net->regMrDmaBuf(regComm, buff, size, FLAGCX_PTR_CUDA,
                                dmaBufOffset, dmaBufFd, mrFlags, mrHandle);
      INFO(FLAGCX_REG,
           "VMM MR NET registration: provider=%s route=dmabuf buff=%p "
           "size=%zu result=%d handleValid=%d",
           net->name != NULL ? net->name : "unknown", buff, size,
           static_cast<int>(result), *mrHandle != NULL ? 1 : 0);
    }
    if (dmaBufFd >= 0)
      close(dmaBufFd);

    // A component may advertise DMA-BUF generally but reject this allocation.
    // Try registering the complete VA range when both adaptors support that
    // route, including when the range spans multiple physical segments.
    if (result == flagcxNotSupported) {
      // A provider may return NotSupported after partially creating an MR.
      // Do not overwrite that ownership with the VA handle. Complete its
      // rollback first; if rollback fails, leave the handle visible to the
      // caller so the normal pending-cleanup state machine can retry it.
      if (*mrHandle != NULL) {
        if (net->deregMr == NULL)
          return flagcxInternalError;
        flagcxResult_t cleanupResult = net->deregMr(regComm, *mrHandle);
        if (cleanupResult != flagcxSuccess)
          return cleanupResult;
        *mrHandle = NULL;
      }
      route = flagcxOneSideSelectVmmMrRoute(
          effectiveCaps & ~FLAGCX_VMM_MR_CAP_DMABUF, properties.ptrSupport,
          false, false, net->regMr != NULL, false);
      if (route == FLAGCX_VMM_MR_ROUTE_VA) {
        *mrHandle = NULL;
        result =
            net->regMr(regComm, buff, size, FLAGCX_PTR_CUDA, mrFlags, mrHandle);
        INFO(FLAGCX_REG,
             "VMM MR NET registration: provider=%s route=va-fallback "
             "buff=%p size=%zu result=%d handleValid=%d",
             net->name != NULL ? net->name : "unknown", buff, size,
             static_cast<int>(result), *mrHandle != NULL ? 1 : 0);
      }
    }
    if (result != flagcxSuccess) {
      return result;
    }
  } else {
    result =
        net->regMr(regComm, buff, size, FLAGCX_PTR_CUDA, mrFlags, mrHandle);
    INFO(FLAGCX_REG,
         "VMM MR NET registration: provider=%s route=va buff=%p size=%zu "
         "result=%d handleValid=%d",
         net->name != NULL ? net->name : "unknown", buff, size,
         static_cast<int>(result), *mrHandle != NULL ? 1 : 0);
  }
  result = flagcxOneSideValidateRegisteredMr(result, *mrHandle);
  if (result == flagcxSuccess) {
    *selectedRoute = route;
    INFO(FLAGCX_REG, "VMM MR registered through %s: buff=%p size=%zu",
         route == FLAGCX_VMM_MR_ROUTE_DMABUF ? "DMA-BUF" : "VA", buff, size);
  }
  return result;
}

flagcxResult_t flagcxOneSideRegisterInternal(flagcxHeteroComm_t heteroComm,
                                             void *buff, size_t size,
                                             bool isVmm, bool acquireWindowRef,
                                             int *mrIndex,
                                             bool *rollbackPending,
                                             int mrRangeSegmentCount) {
  if (mrIndex != NULL)
    *mrIndex = -1;
  if (rollbackPending != NULL)
    *rollbackPending = false;
  if (heteroComm == NULL || heteroComm->netAdaptor == NULL ||
      heteroComm->netAdaptor->iput == NULL ||
      (heteroComm->netAdaptor->regMr == NULL &&
       heteroComm->netAdaptor->regMrDmaBuf == NULL) ||
      heteroComm->netAdaptor->getMrInfo == NULL) {
    return flagcxNotSupported;
  }

  if (heteroComm->bootstrap == NULL) {
    INFO(FLAGCX_REG, "flagcxOneSideRegister: bootstrap is NULL");
    return flagcxNotSupported;
  }

  // Check for duplicate registration of the same buffer within this comm.
  // Every registration entry point is collective: all ranks must agree on
  // the exact reused slot before any rank returns or begins a new metadata
  // transaction. This also covers public registrations after an asymmetric
  // deregMr failure left different local handle tables.
  int existingIndex = -1;
  flagcxResult_t lookupResult = flagcxSuccess;
  for (int i = 0; i < heteroComm->oneSideHandleCount; i++) {
    struct flagcxOneSideHandleInfo *h = heteroComm->oneSideHandles[i];
    if (h != NULL && h->baseVas != NULL && h->regionSizes != NULL &&
        h->baseVas[heteroComm->rank] == (uintptr_t)buff) {
      // A failed metadata release can leave a deregistered MR pending retry.
      if (!h->localMrHandle || h->regionSizes[heteroComm->rank] != size)
        lookupResult = flagcxInvalidUsage;
      else if (isVmm && h->registrationRoute == FLAGCX_VMM_MR_ROUTE_NONE)
        // Never attach a VMM window to an MR that was registered through the
        // ordinary-memory path before the native allocation was identified.
        lookupResult = flagcxInvalidUsage;
      else
        existingIndex = i;
      break;
    }
  }
  lookupResult =
      flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                  heteroComm->nRanks, lookupResult);
  if (lookupResult != flagcxSuccess)
    return lookupResult;
  // Encode index+1 so ranks agree on both reuse-vs-create and the public MR
  // index. Agreeing only on a boolean could silently pair different slots
  // after asymmetric cleanup histories.
  int *reuseDecisions = nullptr;
  flagcxResult_t allocationResult =
      flagcxCalloc(&reuseDecisions, heteroComm->nRanks);
  allocationResult =
      flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                  heteroComm->nRanks, allocationResult);
  if (allocationResult != flagcxSuccess) {
    free(reuseDecisions);
    return allocationResult;
  }
  reuseDecisions[heteroComm->rank] = existingIndex + 1;
  flagcxResult_t gatherResult = bootstrapCollAllGather(
      heteroComm->bootstrap, reuseDecisions, sizeof(int));
  if (gatherResult != flagcxSuccess) {
    free(reuseDecisions);
    return gatherResult;
  }
  for (int peer = 1; peer < heteroComm->nRanks; peer++) {
    if (reuseDecisions[peer] != reuseDecisions[0]) {
      free(reuseDecisions);
      return flagcxInvalidUsage;
    }
  }
  free(reuseDecisions);
  if (existingIndex >= 0) {
    struct flagcxOneSideHandleInfo *h =
        heteroComm->oneSideHandles[existingIndex];
    INFO(FLAGCX_REG,
         "flagcxOneSideRegister: buffer %p already registered at index %d",
         buff, existingIndex);
    if (acquireWindowRef) {
      flagcxResult_t refResult = flagcxOneSideConvergeStatus(
          heteroComm->bootstrap, heteroComm->rank, heteroComm->nRanks,
          h->windowRefs == UINT32_MAX ? flagcxSystemError : flagcxSuccess);
      if (refResult != flagcxSuccess)
        return refResult;
      h->windowRefs++;
    } else {
      h->commOwned = 1;
    }
    if (mrIndex != NULL)
      *mrIndex = existingIndex;
    return flagcxSuccess;
  }

  // A prior rollback may still own an MR whose deregistration failed. Retry
  // it before creating another connection/MR transaction.
  flagcxResult_t pendingResult = flagcxOneSideRetryPendingCleanup(heteroComm);
  pendingResult =
      flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                  heteroComm->nRanks, pendingResult);
  if (pendingResult != flagcxSuccess)
    return pendingResult;

  flagcxResult_t res = flagcxSuccess;
  void *mrHandle = NULL;
  struct flagcxNetMrInfo localMrInfo = {};
  void *regComm = NULL;
  struct flagcxOneSideHandleInfo *info = NULL;
  flagcxVmmMrRoute_t selectedRoute = FLAGCX_VMM_MR_ROUTE_NONE;
  struct flagcxOneSideHandleInfo **publishHandles = heteroComm->oneSideHandles;
  int publishCapacity = heteroComm->oneSideHandleCapacity;
  bool replaceHandleArray = false;
  int publishSlot = -1;
  res = flagcxOneSideChoosePublishSlot(heteroComm, &publishSlot);
  if (res != flagcxSuccess)
    return res;

  // Prepare a replacement array locally, but do not attach it until the
  // collective transaction succeeds on every rank.
  if (publishSlot >= heteroComm->oneSideHandleCapacity) {
    int newCap = heteroComm->oneSideHandleCapacity == 0
                     ? 4
                     : heteroComm->oneSideHandleCapacity;
    while (newCap <= publishSlot)
      newCap *= 2;
    publishHandles = (struct flagcxOneSideHandleInfo **)calloc(
        newCap, sizeof(struct flagcxOneSideHandleInfo *));
    if (publishHandles == NULL) {
      res = flagcxSystemError;
    } else {
      for (int i = 0; i < heteroComm->oneSideHandleCount; i++)
        publishHandles[i] = heteroComm->oneSideHandles[i];
      publishCapacity = newCap;
      replaceHandleArray = true;
    }
  }

  res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                    heteroComm->nRanks, res);
  if (res != flagcxSuccess) {
    if (replaceHandleArray)
      free(publishHandles);
    return res;
  }

  bool isFirstHandle = (publishSlot == 0);

  bool registrationStarted = false;
  res = flagcxCalloc(&info, 1);
  res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                    heteroComm->nRanks, res);
  if (res != flagcxSuccess)
    goto rollback;

  // First handle for this heteroComm: build a new full-mesh IB connection set
  if (isFirstHandle) {
    res = flagcxOneSideBuildFullMesh(heteroComm, info);
    if (res != flagcxSuccess)
      goto rollback;
  }

  // Use self recvComm for MR registration (PD match)
  {
    void *selfRecvComm =
        isFirstHandle
            ? info->fullRecvComms[heteroComm->rank]
            : heteroComm->oneSideHandles[0]->fullRecvComms[heteroComm->rank];
    info->localRecvComm = selfRecvComm;
    regComm = selfRecvComm;
  }

  registrationStarted = true;
  res = flagcxOneSideRegisterMr(heteroComm, regComm, buff, size,
                                FLAGCX_PTR_CUDA, isVmm, FLAGCX_NET_MR_FLAG_NONE,
                                &mrHandle, &selectedRoute, mrRangeSegmentCount);
  info->registrationRoute = (uint8_t)selectedRoute;
  // Visibility is a property of the device/NIC path, not of how this MR was
  // registered. In particular, an ordinary cudaMalloc-style allocation needs
  // the same post-READ acquire as a VMM allocation on Hygon.
  if (res == flagcxSuccess) {
    flagcxGdrVisibilityDecision visibility = {};
    res = flagcxResolveGdrVisibilityForConnection(
        heteroComm->topoServer, heteroComm->rank, heteroComm->compCap,
        heteroComm->netAdaptor, heteroComm->netDev, 1,
        /*peerGpuMayPublish=*/0, info->registrationRoute, &visibility);
    if (res == flagcxSuccess)
      info->gdrFlushRequirements = visibility.requirements;
  }
  if (mrHandle != NULL) {
    info->localMrHandle = mrHandle;
    info->ownsLocalMr = 1;
  }
  if (res == flagcxSuccess && mrHandle == NULL)
    res = flagcxInternalError;
  if (res != flagcxSuccess) {
    INFO(FLAGCX_REG,
         "flagcxOneSideRegister: registration/visibility setup failed, res=%d",
         res);
  } else {
    res =
        flagcxOneSideGetMrInfo(heteroComm->netAdaptor, mrHandle, &localMrInfo);
  }

  // Every rank reports local connection/MR preparation before any rank enters
  // the MR base/size/key metadata collectives.
  res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                    heteroComm->nRanks, res);
  if (res != flagcxSuccess)
    goto rollback;

  // Allgather MR info
  {
    int nranks = heteroComm->nRanks;
    heteroComm->oneSideDataMetadataExchangeCount++;
    flagcxResult_t exchangeResult =
        flagcxOneSideExchangeMrInfo(heteroComm->bootstrap, heteroComm->rank,
                                    nranks, buff, size, &localMrInfo, info);
#ifndef FLAGCX_DEVICE_API_VENDOR
    // Only the data MR path with kernel Proxy QPs needs device limits.
    // Converge allocation/copy errors before any rank publishes its slot.
    const auto *owner = isFirstHandle ? info : heteroComm->oneSideHandles[0];
    if (exchangeResult == flagcxSuccess && owner->nContexts > 1 &&
        flagcxProxyAddressFits(publishSlot, 0))
      exchangeResult = flagcxOneSidePrepareProxyLimits(info);
#endif
    res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                      nranks, exchangeResult);
    if (res != flagcxSuccess)
      goto rollback;

    int slot = publishSlot;
    if (replaceHandleArray) {
      free(heteroComm->oneSideHandles);
      heteroComm->oneSideHandles = publishHandles;
      heteroComm->oneSideHandleCapacity = publishCapacity;
      replaceHandleArray = false;
    }
    heteroComm->oneSideHandles[slot] = info;
    info->windowRefs = acquireWindowRef ? 1 : 0;
    info->commOwned = acquireWindowRef ? 0 : 1;
    if (slot >= heteroComm->oneSideHandleCount)
      heteroComm->oneSideHandleCount = slot + 1;
    if (mrIndex != NULL)
      *mrIndex = slot;

    // Publish fullSendComms to the RMA proxy on the first registration so
    // its progress thread can look up per-peer sendComms without racing
    // on the realloc-resized oneSideHandles array.
    if (slot == 0 && info->fullSendComms != NULL) {
      flagcxHeteroRmaProxyPublishSendComms(heteroComm, info->fullSendComms);
    }

    INFO(FLAGCX_REG,
         "One-sided register index %d allgather results (rank %d, nranks %d):",
         slot, heteroComm->rank, nranks);
    for (int i = 0; i < nranks; i++) {
      INFO(FLAGCX_REG, "  Rank %d: base_va=0x%lx, size=%zu, keys=%u", i,
           info->baseVas[i], info->regionSizes[i], info->mrInfos[i].nKeys);
    }
  }

  return flagcxSuccess;

rollback:
  flagcxResult_t cleanup =
      flagcxOneSideCleanupHandle(heteroComm, info, isFirstHandle);
  if (cleanup == flagcxSuccess) {
    free(info);
  } else {
    WARN("flagcxOneSideRegister: rollback retained for retry, res=%d",
         (int)cleanup);
    flagcxOneSideRetainCleanup(heteroComm, info);
  }
  if (registrationStarted) {
    // Once registration starts, even ranks that released their MR must keep
    // a cleanup token if a peer needs to retry collective deregistration.
    cleanup = flagcxOneSideConvergeStatus(
        heteroComm->bootstrap, heteroComm->rank, heteroComm->nRanks, cleanup);
    if (cleanup != flagcxSuccess && rollbackPending != NULL)
      *rollbackPending = true;
  }
  if (cleanup != flagcxSuccess)
    res = cleanup;
  if (replaceHandleArray)
    free(publishHandles);
  return res;
}

flagcxResult_t flagcxOneSideRegister(flagcxComm_t comm, void *buff,
                                     size_t size) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (comm->heteroComm == nullptr)
    return flagcxNotSupported;
  return flagcxOneSideRegisterInternal(
      comm->heteroComm, buff, size,
      flagcxOneSideRegistryRangeIsVmm(buff, size));
}

flagcxResult_t
flagcxOneSideDeregisterInternal(struct flagcxHeteroComm *heteroComm,
                                int index) {
  if (heteroComm == NULL || index < 0 ||
      index >= heteroComm->oneSideHandleCount ||
      heteroComm->oneSideHandles == NULL)
    return flagcxInvalidArgument;

  struct flagcxOneSideHandleInfo *info = heteroComm->oneSideHandles[index];
  if (info == NULL || info->windowRefs == 0)
    return flagcxInvalidUsage;
  flagcxResult_t pending = flagcxHeteroDrainFlushRequests(heteroComm);
  FLAGCXCHECK(pending);
  if (pending == flagcxInProgress)
    return pending;
  if (info->windowRefs > 1) {
    info->windowRefs--;
    return flagcxSuccess;
  }
  if (info->commOwned) {
    info->windowRefs = 0;
    return flagcxSuccess;
  }
  // A raw DevMem can match the MR by address without retaining the Window.
  // Protect the borrowed slot even when uniform limits need no device table.
  if (heteroComm->ownerComm) {
    for (auto *view = heteroComm->ownerComm->activeDevMems; view;
         view = view->activeNext)
      if (view->mrIndex == index)
        return flagcxInvalidUsage;
  }
  // Deregistration is deliberately rank-local. Communicator teardown can be
  // called serially by ranks in one process, and a collective here would
  // deadlock that valid lifecycle. A failed rank keeps the exact MR object and
  // its window so that rank can retry; successful ranks may release theirs.
  flagcxResult_t localResult = flagcxOneSideReleaseLocalMr(heteroComm, info);
  if (localResult != flagcxSuccess)
    return localResult;
  info->windowRefs = 0;
  if (info->ownsConnections) {
    // Slot zero remains as a connection-only owner. Later registrations and
    // signal/staging MRs still need its recvComm/PD and full-mesh QPs.
    return flagcxSuccess;
  }
  free(info);
  heteroComm->oneSideHandles[index] = NULL;
  return flagcxSuccess;
}

flagcxResult_t flagcxOneSideDeregister(struct flagcxHeteroComm *heteroComm) {
  if (heteroComm == NULL)
    return flagcxInternalError;

  flagcxResult_t pendingResult = flagcxOneSideRetryPendingCleanup(heteroComm);
  if (pendingResult != flagcxSuccess)
    return pendingResult;

  // Deregister all data handles in reverse order
  for (int i = heteroComm->oneSideHandleCount - 1; i >= 0; i--) {
    struct flagcxOneSideHandleInfo *info = heteroComm->oneSideHandles[i];
    if (info == NULL)
      continue;

    const bool closeConnections = info->ownsConnections != 0;
    // Signal/staging MRs use the first data handle's recvComm/PD. They must be
    // released before that connection owner can be destroyed.
    if (closeConnections &&
        (heteroComm->signalHandle != NULL || heteroComm->stagingHandle != NULL))
      return flagcxInProgress;
    flagcxResult_t result =
        flagcxOneSideCleanupHandle(heteroComm, info, closeConnections);
    if (result != flagcxSuccess)
      return result;
    if (closeConnections && heteroComm->rmaProxy != NULL)
      __atomic_store_n(&heteroComm->rmaProxy->fullSendComms, NULL,
                       __ATOMIC_RELEASE);
    free(info);
    heteroComm->oneSideHandles[i] = NULL;
  }

  free(heteroComm->oneSideHandles);
  heteroComm->oneSideHandles = NULL;
  heteroComm->oneSideHandleCount = 0;
  heteroComm->oneSideHandleCapacity = 0;
  return flagcxSuccess;
}

flagcxResult_t flagcxOneSideSignalRegisterInternal(
    const flagcxComm_t comm, void *buff, size_t size, int ptrType,
    bool isVmmAllocation, flagcxResult_t *ipcCleanupStatus) {
  if (ipcCleanupStatus != nullptr)
    *ipcCleanupStatus = flagcxSuccess;
  if (comm == NULL || buff == NULL || size == 0)
    return flagcxInvalidArgument;
  if (useHomoComm(comm) && !useHeteroComm()) {
    return flagcxSuccess;
  }

  struct flagcxHeteroComm *heteroComm = comm->heteroComm;
  if (heteroComm == NULL)
    return flagcxNotSupported;

  if (ptrType == FLAGCX_PTR_CUDA && !isVmmAllocation &&
      comm->bootstrap != nullptr) {
    const int pendingSlot = heteroComm->rmaSignalIpcSlot;
    flagcxResult_t local = heteroComm->rmaSignalBase != nullptr &&
                                   pendingSlot >= 0 &&
                                   !comm->ipcTable[pendingSlot].inUse
                               ? flagcxInvalidUsage
                               : flagcxSuccess;
    flagcxResult_t common = flagcxSuccess;
    flagcxResult_t agreement =
        flagcxConvergeBootstrapStatus(comm, local, &common);
    if (agreement != flagcxSuccess || common != flagcxSuccess) {
      const auto error = agreement != flagcxSuccess ? agreement : common;
      if (ipcCleanupStatus != nullptr)
        *ipcCleanupStatus = error;
      return error; // Retry signal deregistration before creating a new
                    // binding.
    }
  }

  // Per-heteroComm dedup: signal IPC and network state share this local base,
  // but either transport may be absent.
  if (heteroComm->rmaSignalBase != NULL) {
    if (heteroComm->rmaSignalBase != buff) {
      WARN("flagcxOneSideSignalRegister: comm %p already registered with a "
           "different buffer",
           (void *)comm);
      return flagcxInvalidUsage;
    }
    return flagcxSuccess;
  }

  struct flagcxOneSideHandleInfo *existing = heteroComm->signalHandle;
  if (existing != NULL) {
    if (existing->baseVas != NULL &&
        existing->baseVas[comm->rank] != (uintptr_t)buff) {
      WARN("flagcxOneSideSignalRegister: comm %p already registered with a "
           "different buffer",
           (void *)comm);
      return flagcxInvalidUsage;
    }
    return flagcxSuccess;
  }

  // Validate ptrType — only known pointer types are accepted.
  if (ptrType != FLAGCX_PTR_HOST && ptrType != FLAGCX_PTR_CUDA &&
      ptrType != FLAGCX_PTR_DMABUF) {
    WARN("flagcxOneSideSignalRegister: invalid ptrType %d", ptrType);
    return flagcxInvalidArgument;
  }

  // Build the local IPC mapping before attempting any network setup. This is
  // collective and remains valid when the RDMA provider is unavailable.
  const bool isVmm = ptrType == FLAGCX_PTR_CUDA && isVmmAllocation;
  int ipcSlot = -1;
  if (ptrType == FLAGCX_PTR_CUDA && !isVmm) {
    auto ipc = flagcxCommWindowRegisterIpcInternal(comm, buff, size, false);
    ipcSlot = ipc.slot;
    if (ipc.cleanupStatus != flagcxSuccess) {
      if (ipcCleanupStatus != nullptr)
        *ipcCleanupStatus = ipc.cleanupStatus;
      // Keep residual imports reachable by signal deregistration/CommDestroy.
      if (ipcSlot >= 0) {
        heteroComm->rmaSignalBase = buff;
        heteroComm->rmaSignalSize = size;
        heteroComm->rmaSignalIpcSlot = ipcSlot;
      }
      return ipc.cleanupStatus;
    }
  }
  heteroComm->rmaSignalBase = buff;
  heteroComm->rmaSignalSize = size;
  heteroComm->rmaSignalIpcSlot = ipcSlot;
  if (heteroComm->rmaProxy != NULL && heteroComm->rmaProxy->ipcState != NULL)
    flagcxHeteroRmaIpcDestroy(heteroComm);

  if (heteroComm->netAdaptor == NULL ||
      heteroComm->netAdaptor->iputSignal == NULL ||
      (heteroComm->netAdaptor->regMr == NULL &&
       heteroComm->netAdaptor->regMrDmaBuf == NULL) ||
      heteroComm->netAdaptor->getMrInfo == NULL) {
    if (ipcSlot >= 0)
      return flagcxSuccess;
    heteroComm->rmaSignalBase = NULL;
    heteroComm->rmaSignalSize = 0;
    return flagcxNotSupported;
  }

  if (heteroComm->bootstrap == NULL) {
    INFO(FLAGCX_REG, "flagcxOneSideSignalRegister: bootstrap is NULL");
    if (ipcSlot >= 0)
      return flagcxSuccess;
    heteroComm->rmaSignalBase = NULL;
    heteroComm->rmaSignalSize = 0;
    return flagcxNotSupported;
  }

  // Signal registration reuses full-mesh connections from this heteroComm's
  // first data handle.  Lazily build them if not yet established.
  {
    flagcxResult_t meshRes = flagcxOneSideEnsureFullMesh(heteroComm);
    if (meshRes != flagcxSuccess) {
      INFO(FLAGCX_REG,
           "flagcxOneSideSignalRegister: failed to ensure full-mesh (%d)",
           (int)meshRes);
      if (ipcSlot >= 0)
        return flagcxSuccess;
      heteroComm->rmaSignalBase = NULL;
      heteroComm->rmaSignalSize = 0;
      return meshRes;
    }
  }
  struct flagcxOneSideHandleInfo *firstDataHandle =
      heteroComm->oneSideHandles[0];

  flagcxResult_t res = flagcxSuccess;
  void *mrHandle = NULL;
  struct flagcxNetMrInfo localMrInfo = {};
  void *regComm = NULL;
  struct flagcxOneSideHandleInfo *info = NULL;
  flagcxVmmMrRoute_t selectedRoute = FLAGCX_VMM_MR_ROUTE_NONE;
  void *selfRecvComm = firstDataHandle->fullRecvComms[heteroComm->rank];
  regComm = selfRecvComm;

  res = flagcxCalloc(&info, 1);
  res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                    heteroComm->nRanks, res);
  if (res != flagcxSuccess)
    goto fail_mr;

  res = flagcxOneSideRegisterMr(heteroComm, regComm, buff, size, ptrType, isVmm,
                                FLAGCX_NET_MR_FLAG_FORCE_SO, &mrHandle,
                                &selectedRoute);
  info->registrationRoute = (uint8_t)selectedRoute;
  // Record the network-path policy on signal MRs as well as data MRs. The
  // actual wait still resolves per peer (and may conservatively add the D2D
  // acquire), while registration metadata and capability probes need the
  // baseline NIC-to-memory contract rather than a zero-initialized NONE value.
  // Host-pinned signals are not GDR and therefore must not inherit the
  // device-only READ/WRITE visibility requirements.
  if (res == flagcxSuccess) {
    flagcxGdrVisibilityDecision visibility = {};
    const int useGdr = ptrType != FLAGCX_PTR_HOST;
    res = flagcxResolveGdrVisibilityForConnection(
        heteroComm->topoServer, heteroComm->rank, heteroComm->compCap,
        heteroComm->netAdaptor, heteroComm->netDev, useGdr,
        /*peerGpuMayPublish=*/0, info->registrationRoute, &visibility);
    if (res == flagcxSuccess)
      info->gdrFlushRequirements = visibility.requirements;
  }
  if (mrHandle != NULL) {
    info->localMrHandle = mrHandle;
    info->localRecvComm = selfRecvComm;
    info->ownsLocalMr = 1;
  }
  if (res == flagcxSuccess && mrHandle == NULL)
    res = flagcxInternalError;
  if (res != flagcxSuccess) {
    INFO(FLAGCX_REG,
         "flagcxOneSideSignalRegister: registration/visibility setup failed, "
         "res=%d",
         res);
  } else {
    res =
        flagcxOneSideGetMrInfo(heteroComm->netAdaptor, mrHandle, &localMrInfo);
  }

  res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                    heteroComm->nRanks, res);
  if (res != flagcxSuccess)
    goto fail_mr;

  {
    int nranks = heteroComm->nRanks;
    flagcxResult_t exchangeResult =
        flagcxOneSideExchangeMrInfo(heteroComm->bootstrap, heteroComm->rank,
                                    nranks, buff, size, &localMrInfo, info);
    res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                      nranks, exchangeResult);
    if (res != flagcxSuccess)
      goto fail_mr;
    heteroComm->signalHandle = info;
    INFO(FLAGCX_REG, "Signal register allgather results (rank %d, nranks %d):",
         heteroComm->rank, nranks);
    for (int i = 0; i < nranks; i++) {
      INFO(FLAGCX_REG, "  Rank %d: base_va=0x%lx, size=%zu, keys=%u", i,
           info->baseVas[i], info->regionSizes[i], info->mrInfos[i].nKeys);
    }
  }

  if (ipcSlot >= 0)
    INFO(FLAGCX_REG, "Signal buffer IPC registered (slot %d) for D2D bypass",
         ipcSlot);

  return flagcxSuccess;

fail_mr:
  if (info) {
    flagcxResult_t cleanupResult =
        flagcxOneSideCleanupHandle(heteroComm, info, false);
    if (cleanupResult != flagcxSuccess) {
      flagcxOneSideRetainCleanup(heteroComm, info);
      info = NULL;
    }
    free(info);
  }
  if (ipcSlot >= 0)
    return flagcxSuccess;
  heteroComm->rmaSignalBase = NULL;
  heteroComm->rmaSignalSize = 0;
  heteroComm->rmaSignalIpcSlot = -1;
  return res;
}

flagcxResult_t flagcxOneSideSignalRegister(const flagcxComm_t comm, void *buff,
                                           size_t size, int ptrType) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  const bool isVmmAllocation =
      ptrType == FLAGCX_PTR_CUDA && flagcxOneSideRegistryRangeIsVmm(buff, size);
  return flagcxOneSideSignalRegisterInternal(comm, buff, size, ptrType,
                                             isVmmAllocation);
}

flagcxResult_t flagcxOneSideSignalDeregister(flagcxComm_t comm) {
  if (comm == NULL || comm->heteroComm == NULL) {
    return flagcxInternalError;
  }
  struct flagcxHeteroComm *heteroComm = comm->heteroComm;
  struct flagcxOneSideHandleInfo *info = heteroComm->signalHandle;
  if (info == NULL && heteroComm->rmaSignalBase == NULL) {
    return flagcxSuccess;
  }

  if (info != NULL) {
    flagcxResult_t result = flagcxOneSideCleanupHandle(heteroComm, info, false);
    if (result != flagcxSuccess)
      return result;
  }

  if (heteroComm->rmaProxy != NULL && heteroComm->rmaProxy->ipcState != NULL)
    flagcxHeteroRmaIpcDestroy(heteroComm);

  // Release IPC and network state independently.
  if (heteroComm->rmaSignalIpcSlot >= 0) {
    flagcxResult_t cleanupStatus =
        (flagcxCommRetireIpcSlot(comm, heteroComm->rmaSignalIpcSlot));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  heteroComm->rmaSignalIpcSlot = -1;
  heteroComm->rmaSignalBase = NULL;
  heteroComm->rmaSignalSize = 0;

  if (info != NULL) {
    free(info);
  }
  heteroComm->signalHandle = NULL;
  return flagcxSuccess;
}

flagcxResult_t flagcxOneSideStagingRegister(const flagcxComm_t comm, void *buff,
                                            size_t size) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  if (useHomoComm(comm) && !useHeteroComm()) {
    return flagcxSuccess;
  }

  // Per-heteroComm dedup
  struct flagcxOneSideHandleInfo *existingStg = comm->heteroComm->stagingHandle;
  if (existingStg != NULL) {
    if (existingStg->baseVas != NULL &&
        existingStg->baseVas[comm->rank] != (uintptr_t)buff) {
      WARN("flagcxOneSideStagingRegister: comm %p already registered with a "
           "different buffer",
           (void *)comm);
    }
    return flagcxSuccess;
  }

  struct flagcxHeteroComm *heteroComm = comm->heteroComm;
  if (heteroComm == NULL || heteroComm->netAdaptor == NULL ||
      heteroComm->netAdaptor->iput == NULL ||
      heteroComm->netAdaptor->regMr == NULL ||
      heteroComm->netAdaptor->getMrInfo == NULL) {
    INFO(FLAGCX_REG, "flagcxOneSideStagingRegister: heteroComm is NULL");
    return flagcxSuccess;
  }

  if (heteroComm->bootstrap == NULL) {
    INFO(FLAGCX_REG, "flagcxOneSideStagingRegister: bootstrap is NULL");
    return flagcxNotSupported;
  }

  // Staging registration reuses full-mesh connections from this heteroComm's
  // first data handle.  Lazily build them if not yet established.
  {
    flagcxResult_t meshRes = flagcxOneSideEnsureFullMesh(heteroComm);
    if (meshRes != flagcxSuccess) {
      INFO(FLAGCX_REG,
           "flagcxOneSideStagingRegister: failed to ensure full-mesh (%d)",
           (int)meshRes);
      return meshRes;
    }
  }
  struct flagcxOneSideHandleInfo *firstDataHandleStg =
      heteroComm->oneSideHandles[0];

  flagcxResult_t res = flagcxSuccess;
  void *mrHandle = NULL;
  struct flagcxNetMrInfo localMrInfo = {};
  void *regComm = NULL;
  struct flagcxOneSideHandleInfo *info = NULL;
  void *selfRecvComm = firstDataHandleStg->fullRecvComms[heteroComm->rank];
  regComm = selfRecvComm;

  res = flagcxCalloc(&info, 1);
  res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                    heteroComm->nRanks, res);
  if (res != flagcxSuccess)
    goto fail_mr;

  // Use self recvComm from this comm's first data handle for MR registration
  // (PD match)
  {
    int type = FLAGCX_PTR_HOST;
    res =
        heteroComm->netAdaptor->regMr(regComm, buff, size, type, 0, &mrHandle);
  }
  if (mrHandle != NULL) {
    info->localMrHandle = mrHandle;
    info->localRecvComm = selfRecvComm;
    info->ownsLocalMr = 1;
  }
  if (res != flagcxSuccess || mrHandle == NULL) {
    INFO(FLAGCX_REG, "flagcxOneSideStagingRegister: regMr failed, res=%d", res);
    res = flagcxNotSupported;
  } else {
    res =
        flagcxOneSideGetMrInfo(heteroComm->netAdaptor, mrHandle, &localMrInfo);
  }

  res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                    heteroComm->nRanks, res);
  if (res != flagcxSuccess)
    goto fail_mr;

  {
    int nranks = heteroComm->nRanks;
    flagcxResult_t exchangeResult =
        flagcxOneSideExchangeMrInfo(heteroComm->bootstrap, heteroComm->rank,
                                    nranks, buff, size, &localMrInfo, info);
    res = flagcxOneSideConvergeStatus(heteroComm->bootstrap, heteroComm->rank,
                                      nranks, exchangeResult);
    if (res != flagcxSuccess)
      goto fail_mr;
    heteroComm->stagingHandle = info;
    INFO(FLAGCX_REG, "Staging register allgather results (rank %d, nranks %d):",
         heteroComm->rank, nranks);
    for (int i = 0; i < nranks; i++) {
      INFO(FLAGCX_REG, "  Rank %d: base_va=0x%lx, size=%zu, keys=%u", i,
           info->baseVas[i], info->regionSizes[i], info->mrInfos[i].nKeys);
    }
  }

  return flagcxSuccess;

fail_mr:
  if (info) {
    flagcxResult_t cleanupResult =
        flagcxOneSideCleanupHandle(heteroComm, info, false);
    if (cleanupResult != flagcxSuccess) {
      flagcxOneSideRetainCleanup(heteroComm, info);
      info = NULL;
    }
    free(info);
  }
  return res;
}

flagcxResult_t flagcxOneSideStagingDeregister(const flagcxComm_t comm) {
  if (comm == NULL || comm->heteroComm == NULL)
    return flagcxInternalError;
  struct flagcxHeteroComm *heteroComm = comm->heteroComm;
  struct flagcxOneSideHandleInfo *info = heteroComm->stagingHandle;
  if (info == NULL)
    return flagcxSuccess;

  flagcxResult_t result = flagcxOneSideCleanupHandle(heteroComm, info, false);
  if (result != flagcxSuccess)
    return result;
  free(info);
  heteroComm->stagingHandle = NULL;
  return flagcxSuccess;
}

flagcxResult_t
flagcxOneSideBarrierRegister(const flagcxComm_t comm, void *recvComm,
                             void *buff, size_t size,
                             struct flagcxOneSideHandleInfo **outInfo) {
  if (comm == NULL || outInfo == NULL)
    return flagcxInvalidArgument;
  *outInfo = NULL;

  struct flagcxHeteroComm *heteroComm = comm->heteroComm;
  if (heteroComm == NULL || heteroComm->netAdaptor == NULL ||
      heteroComm->netAdaptor->regMr == NULL ||
      heteroComm->netAdaptor->getMrInfo == NULL)
    return flagcxNotSupported;

  if (comm->bootstrap == NULL)
    return flagcxNotSupported;

  struct flagcxNetAdaptor *net = heteroComm->netAdaptor;
  flagcxResult_t res = flagcxSuccess;
  void *mrHandle = NULL;
  struct flagcxNetMrInfo localMrInfo = {};
  struct flagcxOneSideHandleInfo *info = NULL;

  res = flagcxCalloc(&info, 1);
  res = flagcxOneSideConvergeStatus(comm->bootstrap, comm->rank, comm->nranks,
                                    res);
  if (res != flagcxSuccess)
    goto fail_mr;

  // Leaders (recvComm != NULL): register MR and extract keys
  if (recvComm != NULL && buff != NULL && size > 0) {
    void *regComm = recvComm;
    res = net->regMr(regComm, buff, size, FLAGCX_PTR_HOST,
                     FLAGCX_NET_MR_FLAG_FORCE_SO, &mrHandle);
    if (mrHandle != NULL) {
      info->localMrHandle = mrHandle;
      info->localRecvComm = recvComm;
      info->ownsLocalMr = 1;
    }
    if (res != flagcxSuccess || mrHandle == NULL) {
      INFO(FLAGCX_REG, "flagcxOneSideBarrierRegister: regMr failed, res=%d",
           res);
      res = flagcxNotSupported;
    } else {
      res = flagcxOneSideGetMrInfo(net, mrHandle, &localMrInfo);
    }
  }

  res = flagcxOneSideConvergeStatus(comm->bootstrap, comm->rank, comm->nranks,
                                    res);
  if (res != flagcxSuccess)
    goto fail_mr;

  // ALL ranks: allocate info, populate own entry, AllGather
  {
    int nranks = comm->nranks;
    int myRank = comm->rank;
    void *localBuffer = mrHandle == NULL ? NULL : buff;
    size_t localSize = mrHandle == NULL ? 0 : size;
    flagcxResult_t exchangeResult =
        flagcxOneSideExchangeMrInfo(comm->bootstrap, myRank, nranks,
                                    localBuffer, localSize, &localMrInfo, info);
    res = flagcxOneSideConvergeStatus(comm->bootstrap, myRank, nranks,
                                      exchangeResult);
    if (res != flagcxSuccess)
      goto fail_mr;

    INFO(FLAGCX_REG,
         "Barrier register allgather results (rank %d, nranks %d):", myRank,
         nranks);
    for (int i = 0; i < nranks; i++) {
      INFO(FLAGCX_REG, "  Rank %d: base_va=0x%lx, size=%zu, keys=%u", i,
           info->baseVas[i], info->regionSizes[i], info->mrInfos[i].nKeys);
    }
  }

  *outInfo = info;
  return flagcxSuccess;

fail_mr:
  if (info) {
    flagcxResult_t cleanupResult =
        flagcxOneSideCleanupHandle(heteroComm, info, false);
    if (cleanupResult != flagcxSuccess && heteroComm != NULL) {
      flagcxOneSideRetainCleanup(heteroComm, info);
      info = NULL;
    }
    free(info);
  }
  return res;
}

flagcxResult_t
flagcxOneSideBarrierDeregister(const flagcxComm_t comm,
                               struct flagcxOneSideHandleInfo *info) {
  if (info == NULL)
    return flagcxSuccess;
  if (comm == NULL)
    return flagcxInternalError;

  struct flagcxHeteroComm *heteroComm = comm->heteroComm;
  flagcxResult_t result = flagcxOneSideCleanupHandle(heteroComm, info, false);
  if (result != flagcxSuccess)
    return result;
  free(info);
  return flagcxSuccess;
}

static flagcxResult_t
flagcxValidateMemoryRange(void *buff, size_t size,
                          flagcxMemAllocator_t allocator) {
  if (allocator != flagcxMemCCL && allocator != flagcxMemSHMEM) {
    WARN("Invalid allocator %d for buffer registration.", (int)allocator);
    return flagcxInvalidArgument;
  }

  flagcxMemAllocationInfo info;
  flagcxResult_t res = globalMemAllocRegistry.findRange(buff, 1, &info);
  if (res == flagcxSuccess) {
    if (globalMemAllocRegistry.findRange(buff, size, &info) != flagcxSuccess) {
      WARN("Registration range exceeds its flagcxMemAlloc allocation.");
      return flagcxInvalidUsage;
    }
    if (info.allocator != allocator) {
      WARN("Registration allocator mismatch (requested %d, recorded %d).",
           (int)allocator, (int)info.allocator);
      return flagcxInvalidUsage;
    }
    if (allocator == flagcxMemSHMEM &&
        info.backend != flagcxMemAllocBackendShmem) {
      WARN("SHMEM registration requires a SHMEM-backed allocation.");
      return flagcxInvalidUsage;
    }
    return flagcxSuccess;
  }
  if (res != flagcxInvalidUsage)
    return res;

  // CCL registration also accepts external user buffers. SHMEM Device API
  // memory must come from flagcxMemAlloc so symmetric-heap provenance and
  // exact bounds are known.
  if (allocator == flagcxMemSHMEM) {
    WARN("SHMEM registration requires flagcxMemAlloc(..., flagcxMemSHMEM).");
    return flagcxInvalidUsage;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxCommRegister(const flagcxComm_t comm, void *buff,
                                  size_t size, void **handle,
                                  flagcxMemAllocator_t allocator) {
  if (comm != NULL)
    FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  if (handle == NULL || buff == NULL || size == 0)
    return flagcxInvalidArgument;
  *handle = NULL;
  if (comm != NULL) {
    FLAGCXCHECK(flagcxEnsureCommReady(comm));
  }
  FLAGCXCHECK(flagcxValidateMemoryRange(buff, size, allocator));
  void *key = comm == NULL
                  ? NULL
                  : (comm->heteroComm != NULL ? (void *)comm->heteroComm
                                              : (void *)comm->homoComm);
  flagcxRegItem *reg = NULL;
  flagcxResult_t result = globalRegPool.registerBuffer(key, buff, size, &reg);
  if (result != flagcxSuccess)
    return result;
  *handle = reg;
  if (comm != NULL && allocator != flagcxMemSHMEM) {
    if (useHomoComm(comm) && !useHeteroComm()) {
      if (globalRegPool.getHomoHandle(reg, key) == NULL) {
        // Reserve metadata before acquiring a native registration.
        result = globalRegPool.reserveHomoHandle(reg, key, comm->homoComm);
        if (result == flagcxSuccess) {
          void *native = NULL;
          result = cclAdaptors[flagcxCCLAdaptorDevice]->commRegister(
              comm->homoComm, buff, size, &native);
          flagcxResult_t saved = globalRegPool.setHomoHandle(reg, key, native);
          if (saved != flagcxSuccess)
            result = saved;
        }
      }
    } else {
      // Optional one-sided registration retains the existing FIFO fallback.
      flagcxResult_t optional = flagcxOneSideRegisterInternal(
          comm->heteroComm, buff, size,
          flagcxOneSideRegistryRangeIsVmm(buff, size));
      if (optional != flagcxSuccess)
        INFO(FLAGCX_REG, "one-sided register skipped (%d)", optional);
    }
  }
  globalRegPool.releaseItem(reg);
  if (result != flagcxSuccess) {
    flagcxResult_t cleanup = globalRegPool.deregisterBuffer(
        key, reg, comm != NULL ? (void *)comm->homoComm : NULL);
    if (cleanup != flagcxSuccess)
      return cleanup;
    *handle = NULL;
  }
  return result;
}

flagcxResult_t flagcxCommDeregister(const flagcxComm_t comm, void *handle,
                                    flagcxMemAllocator_t allocator) {
  (void)allocator;
  if (handle == NULL)
    return flagcxSuccess;
  if (comm == NULL) {
    if (!globalRegPool.isGlobalOnly(handle))
      return flagcxInvalidArgument;
    return globalRegPool.deregisterBuffer(NULL, handle);
  }
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  {
    flagcxResult_t cleanupStatus = (flagcxGroupDrainRejected(comm->heteroComm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    flagcxResult_t cleanupStatus =
        (flagcxProxyTransportReady(comm->heteroComm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  void *key = comm->heteroComm != NULL ? (void *)comm->heteroComm
                                       : (void *)comm->homoComm;
  return globalRegPool.deregisterBuffer(key, handle, (void *)comm->homoComm);
}

static flagcxResult_t flagcxRollbackWindowRegistration(
    flagcxComm_t comm, flagcxWindow_t *win, flagcxMemAllocator_t allocator,
    flagcxSymCleanupMode cleanupMode, flagcxResult_t originalResult,
    const char *phase) {
  if (win == nullptr || *win == nullptr)
    return originalResult;

  flagcxWindow_t failedWin = *win;
  // The lower-level registration path already attempted rollback and retained
  // this object when provider teardown failed. Do not immediately retry that
  // teardown here: the non-null output is the caller's cleanup token and must
  // remain valid until an explicit deregistration retry.
  if (failedWin->defaultBase != nullptr &&
      failedWin->defaultBase->state == flagcxSymWindowCleanupRequired) {
    flagcxResult_t retainResult = flagcxSymRetainPendingCleanup(
        comm != nullptr ? comm->heteroComm : nullptr, failedWin);
    return retainResult == flagcxSuccess ? originalResult : retainResult;
  }

  flagcxResult_t cleanupResult = flagcxCommWindowDeregisterInternal(
      comm, failedWin, allocator, cleanupMode);
  if (cleanupResult == flagcxSuccess) {
    *win = nullptr;
    return originalResult;
  }

  // A non-null output on failure is an explicit cleanup token. Keep it out of
  // the published list, retain it for communicator-destroy fallback, and let
  // the caller retry flagcxCommWindowDeregister with the same handle.
  WARN("flagcxCommWindowRegister: %s rollback returned %d; returning cleanup "
       "token %p",
       phase, (int)cleanupResult, failedWin);
  if (comm != nullptr && comm->heteroComm != nullptr &&
      failedWin->defaultBase != nullptr) {
    FLAGCXCHECK(flagcxSymRetainPendingCleanup(comm->heteroComm, failedWin));
  }
  return cleanupResult;
}

static flagcxResult_t
flagcxCommWindowRegisterFresh(flagcxComm_t comm, void *buff, size_t size,
                              flagcxWindow_t *win, int winFlags,
                              flagcxMemAllocator_t allocator) {
  if (buff == nullptr || size == 0 || win == nullptr || *win != nullptr) {
    return flagcxInvalidArgument;
  }
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  flagcxResult_t rangeStatus = flagcxValidateMemoryRange(buff, size, allocator);
  flagcxResult_t commonRangeStatus = rangeStatus;
  if (comm->nranks > 1)
    FLAGCXCHECK(
        flagcxConvergeBootstrapStatus(comm, rangeStatus, &commonRangeStatus));
  if (commonRangeStatus != flagcxSuccess)
    return commonRangeStatus;
  // SHMEM path: buffer is already in the SHMEM symmetric heap, so no
  // additional communicator window registration is needed.
  if (allocator == flagcxMemSHMEM) {
    *win = nullptr;
    return flagcxSuccess;
  }
  if (useHomoComm(comm) && !useHeteroComm()) {
    flagcxResult_t allocation = flagcxCalloc(win, 1);
    flagcxResult_t commonAllocation = allocation;
    if (comm->nranks > 1)
      FLAGCXCHECK(
          flagcxConvergeBootstrapStatus(comm, allocation, &commonAllocation));
    if (commonAllocation != flagcxSuccess) {
      free(*win);
      *win = nullptr;
      return commonAllocation;
    }
    flagcxResult_t res =
        cclAdaptors[flagcxCCLAdaptorDevice]->commWindowRegister(
            comm->homoComm, buff, size, &(*win)->vendorBase, winFlags);
    if (res == flagcxSuccess && (*win)->vendorBase == nullptr)
      res = flagcxNotSupported;
    if (res == flagcxSuccess) {
      (*win)->winFlags = winFlags;
      return flagcxSuccess;
    }
    if ((*win)->vendorBase != nullptr) {
      flagcxResult_t cleanup =
          cclAdaptors[flagcxCCLAdaptorDevice]->commWindowDeregister(
              comm->homoComm, (*win)->vendorBase);
      if (cleanup != flagcxSuccess)
        return cleanup;
    }
    free(*win);
    *win = nullptr;
    return res;
  }
  // Hetero Default path: prepare the explicitly requested mapping mode.
  if (comm->heteroComm != nullptr) {
    flagcxResult_t res =
        flagcxSymWindowRegister(comm->heteroComm, buff, size, win, winFlags);

    // Window construction is collective. Use the allocation-free convergence
    // path so even a rank-local ENOMEM cannot strand peers before IPC setup.
    flagcxResult_t commonWindowRes = flagcxSuccess;
    flagcxResult_t statusGatherRes =
        flagcxSymConvergeStatus(comm->heteroComm, res, &commonWindowRes);
    if (statusGatherRes != flagcxSuccess)
      commonWindowRes = statusGatherRes;
    if (commonWindowRes != flagcxSuccess) {
      return flagcxRollbackWindowRegistration(
          comm, win, allocator,
          statusGatherRes == flagcxSuccess ? flagcxSymCleanupCollective
                                           : flagcxSymCleanupLocal,
          commonWindowRes, "collective registration failure");
    }

    // buildIpcPeerPointers contains communicator-wide collectives. Select it
    // globally before any rank enters those collectives: different nodes can
    // have ordinary and VMM allocations for the same symmetric window.
    const bool localIpcEligible =
        winFlags == FLAGCX_WIN_ASYMMETRIC &&
        flagcxSymWindowCanUseLegacyIpc((*win)->defaultBase);
    flagcxResult_t commonIpcEligibility = flagcxSuccess;
    flagcxResult_t gatherRes = flagcxSymConvergeStatus(
        comm->heteroComm, localIpcEligible ? flagcxSuccess : flagcxNotSupported,
        &commonIpcEligibility);
    if (gatherRes != flagcxSuccess) {
      return flagcxRollbackWindowRegistration(
          comm, win, allocator, flagcxSymCleanupLocal, gatherRes,
          "IPC eligibility convergence failure");
    }
    if (commonIpcEligibility == flagcxSuccess) {
      auto ipcBuild =
          flagcxCommWindowRegisterIpcInternal(comm, buff, size, false);
      const int ipcSlot = ipcBuild.slot;
      bool allIpcReady = ipcBuild.result() == flagcxSuccess;

      if (allIpcReady) {
        (*win)->defaultBase->ipcSlot = ipcSlot;
        comm->ipcTable[ipcSlot].ownerHeld = true;
      } else {
        flagcxResult_t localCleanup = flagcxSuccess;
        if (ipcSlot >= 0)
          localCleanup = releaseIpcTableSlot(comm, ipcSlot);
        flagcxResult_t commonCleanup = flagcxSuccess;
        flagcxResult_t cleanupGather = flagcxSymConvergeStatus(
            comm->heteroComm, localCleanup, &commonCleanup);
        if (cleanupGather != flagcxSuccess || commonCleanup != flagcxSuccess) {
          if (localCleanup != flagcxSuccess && ipcSlot >= 0) {
            (*win)->defaultBase->ipcSlot = ipcSlot;
            comm->ipcTable[ipcSlot].ownerHeld = true;
          }
          return flagcxRollbackWindowRegistration(
              comm, win, allocator, flagcxSymCleanupLocal,
              cleanupGather != flagcxSuccess ? cleanupGather : commonCleanup,
              "IPC rollback failure");
        }
        if (ipcBuild.cleanupStatus != flagcxSuccess) {
          return flagcxRollbackWindowRegistration(
              comm, win, allocator, flagcxSymCleanupLocal,
              ipcBuild.cleanupStatus, "partial IPC cleanup failure");
        }
      }
    }

    // A skipped or failed IPC attempt needs NET only when the already mapped
    // VMM/NET routes cannot serve every peer. This also preserves local-only
    // flat VMM windows when IB is disabled.
    flagcxResult_t routeResult = flagcxSymWindowValidateDataRoutes(
        comm->heteroComm, (*win)->defaultBase);
    flagcxResult_t commonRouteResult = flagcxSuccess;
    flagcxResult_t routeConvergeResult = flagcxSymConvergeStatus(
        comm->heteroComm, routeResult, &commonRouteResult);
    if (routeConvergeResult != flagcxSuccess) {
      return flagcxRollbackWindowRegistration(
          comm, win, allocator, flagcxSymCleanupLocal, routeConvergeResult,
          "route validation convergence");
    }
    if (commonRouteResult == flagcxNotSupported) {
      flagcxResult_t fallbackCapability =
          flagcxParamIbDisable() ? flagcxNotSupported : flagcxSuccess;
      flagcxResult_t commonFallbackCapability = flagcxSuccess;
      flagcxResult_t fallbackConvergeResult = flagcxSymConvergeStatus(
          comm->heteroComm, fallbackCapability, &commonFallbackCapability);
      if (fallbackConvergeResult != flagcxSuccess) {
        return flagcxRollbackWindowRegistration(
            comm, win, allocator, flagcxSymCleanupLocal, fallbackConvergeResult,
            "NET fallback capability convergence");
      }
      flagcxResult_t fallbackResult = commonFallbackCapability;
      if (fallbackResult == flagcxSuccess &&
          !(*win)->defaultBase->hasNetworkMrRef) {
        fallbackResult = flagcxSymWindowEnsureNetworkMr(comm->heteroComm,
                                                        (*win)->defaultBase);
      }
      flagcxResult_t commonFallbackResult = flagcxSuccess;
      fallbackConvergeResult = flagcxSymConvergeStatus(
          comm->heteroComm, fallbackResult, &commonFallbackResult);
      if (fallbackConvergeResult != flagcxSuccess) {
        return flagcxRollbackWindowRegistration(
            comm, win, allocator, flagcxSymCleanupLocal, fallbackConvergeResult,
            "NET fallback result convergence");
      }
      if (commonFallbackResult != flagcxSuccess) {
        return flagcxRollbackWindowRegistration(
            comm, win, allocator, flagcxSymCleanupCollective,
            commonFallbackResult, "NET MR fallback failure");
      }
      routeResult = flagcxSymWindowValidateDataRoutes(comm->heteroComm,
                                                      (*win)->defaultBase);
      routeConvergeResult = flagcxSymConvergeStatus(
          comm->heteroComm, routeResult, &commonRouteResult);
      if (routeConvergeResult != flagcxSuccess) {
        return flagcxRollbackWindowRegistration(
            comm, win, allocator, flagcxSymCleanupLocal, routeConvergeResult,
            "route validation convergence");
      }
    }
    if (commonRouteResult != flagcxSuccess) {
      return flagcxRollbackWindowRegistration(
          comm, win, allocator, flagcxSymCleanupCollective, commonRouteResult,
          "route validation failure");
    }

    // Nothing becomes visible through comm->symWindows until VMM/IPC and the
    // required network MR have all converged successfully.
    flagcxSymWindowCommit(comm->heteroComm, *win);
    return res;
  }
  *win = nullptr;
  return flagcxNotSupported;
}

static flagcxResult_t
flagcxCommWindowDeregisterTracked(flagcxComm_t comm, flagcxWindow_t win,
                                  flagcxMemAllocator_t allocator,
                                  flagcxSymCleanupMode cleanupMode);

// Validate the complete transaction before mode-dependent provider collectives.
static flagcxResult_t
flagcxValidateWindowRegistration(flagcxComm_t comm, int mode,
                                 flagcxMemAllocator_t allocator,
                                 flagcxResult_t local) {
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (mode != FLAGCX_WIN_ASYMMETRIC && mode != FLAGCX_WIN_SYMMETRIC)
    local = flagcxInvalidArgument;
  if (local == flagcxSuccess && mode == FLAGCX_WIN_SYMMETRIC &&
      !flagcxParamVmmEnable())
    local = flagcxNotSupported;
  const bool homo = useHomoComm(comm) && !useHeteroComm();
  if (local == flagcxSuccess) {
    if (devApiBackend == nullptr ||
        (devApiBackend->kind == flagcxDevApiDefault &&
         (homo || allocator != flagcxMemCCL || comm->heteroComm == nullptr)) ||
        (devApiBackend->kind != flagcxDevApiDefault &&
         (!homo || mode != FLAGCX_WIN_SYMMETRIC)) ||
        (devApiBackend->kind == flagcxDevApiShmem &&
         allocator != flagcxMemSHMEM) ||
        (devApiBackend->kind == flagcxDevApiVendor &&
         allocator != flagcxMemCCL))
      local = flagcxNotSupported;
  }
  // Include allocator and backend/path selection, so ranks cannot split into
  // SHMEM, vendor and Default registration sequences either.
  int selection[] = {
      mode, static_cast<int>(allocator),
      devApiBackend != nullptr ? static_cast<int>(devApiBackend->kind) : -1,
      homo ? 1 : 0};
  if (comm->nranks > 1) {
    if (comm->bootstrap == nullptr)
      return flagcxInvalidArgument;
    constexpr int tag = 0x5964;
    if (comm->rank == 0) {
      for (int peer = 1; peer < comm->nranks; ++peer) {
        int other[4];
        FLAGCXCHECK(
            bootstrapRecv(comm->bootstrap, peer, tag, other, sizeof(other)));
        if (memcmp(selection, other, sizeof(selection)) != 0)
          local = flagcxInvalidArgument;
      }
    } else {
      FLAGCXCHECK(
          bootstrapSend(comm->bootstrap, 0, tag, selection, sizeof(selection)));
    }
    flagcxResult_t common = local;
    FLAGCXCHECK(flagcxConvergeBootstrapStatus(comm, local, &common));
    return common;
  }
  return local;
}

flagcxResult_t flagcxCommWindowRegister(flagcxComm_t comm, void *buff,
                                        size_t size, flagcxWindow_t *win,
                                        int winFlags,
                                        flagcxMemAllocator_t allocator) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  flagcxResult_t local = win == nullptr || buff == nullptr || size == 0
                             ? flagcxInvalidArgument
                             : flagcxSuccess;
  flagcxWindow_t reusable = win != nullptr ? *win : nullptr;
  if (local == flagcxSuccess && reusable != nullptr &&
      (reusable->ownerComm != comm || reusable->vendorBase != nullptr ||
       reusable->defaultBase != nullptr))
    local = flagcxInvalidUsage;
  if (local == flagcxSuccess && comm != nullptr &&
      comm->nextDevNetWindowId == std::numeric_limits<uint64_t>::max())
    local = flagcxInvalidUsage;
  FLAGCXCHECK(
      flagcxValidateWindowRegistration(comm, winFlags, allocator, local));
  flagcxWindow_t created = nullptr;
  flagcxResult_t result = flagcxCommWindowRegisterFresh(
      comm, buff, size, &created, winFlags, allocator);
  if (created == nullptr)
    return result;

  if (reusable != nullptr) {
    reusable->vendorBase = created->vendorBase;
    reusable->defaultBase = created->defaultBase;
    reusable->isSymmetricDefault = created->isSymmetricDefault;
    reusable->winFlags = created->winFlags;
    reusable->ownership = created->ownership;
    reusable->cleanupStarted = false;
    if (reusable->defaultBase != nullptr)
      reusable->defaultBase->owner = reusable;
    free(created);
  } else {
    created->ownerComm = comm;
    created->nextOwned = comm->publicWindows;
    comm->publicWindows = created;
    *win = created;
  }
  if (result == flagcxSuccess) {
    flagcxWindow_t window = *win;
    window->devNetRegistrationId = ++comm->nextDevNetWindowId;
    window->userBase = buff;
    window->userSize = size;
    window->devNetNext = comm->devNetWindows;
    comm->devNetWindows = window;

    flagcxDevComm_t devComm = comm->devNetCommHandle;
    if (devComm != nullptr && devComm->gdaDeviceContext != nullptr) {
      result = devNetAdaptor.registerWindow(comm, devComm, window);
      if (result != flagcxSuccess) {
        flagcxResult_t cleanup = flagcxCommWindowDeregisterTracked(
            comm, window, allocator, flagcxSymCleanupLocal);
        return cleanup == flagcxSuccess ? result : cleanup;
      }
    }
  }
  return result;
}

flagcxResult_t
flagcxCommWindowDeregisterInternal(flagcxComm_t comm, flagcxWindow_t win,
                                   flagcxMemAllocator_t allocator,
                                   flagcxSymCleanupMode cleanupMode) {
  if (win == nullptr) {
    return flagcxSuccess;
  }
  if (allocator == flagcxMemSHMEM) {
    return flagcxSuccess;
  }
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (win->devMemRefs != 0)
    return flagcxInvalidUsage;
  win->cleanupStarted = true;

  if (useHomoComm(comm) && !useHeteroComm() && win->vendorBase != nullptr &&
      !win->isSymmetricDefault) {
    // Backend owns this window — deregister via backend only
    flagcxResult_t res =
        win->vendorBase != nullptr
            ? cclAdaptors[flagcxCCLAdaptorDevice]->commWindowDeregister(
                  comm->homoComm, win->vendorBase)
            : flagcxSuccess;
    if (res == flagcxSuccess) {
      win->cleanupStarted = false;
      win->vendorBase = nullptr;
      win->winFlags = 0;
      if (win->ownerComm == nullptr)
        free(win);
    }
    return res; // propagate real errors, don't fall through
  }
  // Sym-heap owns this window (hetero path, or homo fallback)
  flagcxHeteroComm_t hetero = comm->heteroComm;
  flagcxSymWindow_t sym = win->defaultBase;
  int ipcSlot = sym != NULL ? sym->ipcSlot : -1;
  int mrIndex = sym != NULL ? sym->mrIndex : -1;
  bool hasNetworkMrRef = sym != NULL && sym->hasNetworkMrRef;
  if (ipcSlot >= comm->ipcTableCapacity)
    return flagcxInvalidUsage;
  if (ipcSlot >= 0 && comm->ipcTable[ipcSlot].refCount != 0)
    return flagcxInvalidUsage;
  // Close the submission gate before waiting for callers already enqueueing.
  if (sym != nullptr)
    __atomic_store_n(&sym->state, flagcxSymWindowCleanupRequired,
                     __ATOMIC_RELEASE);
  while (sym != nullptr &&
         __atomic_load_n(&sym->inSubmit, __ATOMIC_ACQUIRE) != 0)
    sched_yield();
  // Callers complete user streams and direct Device API kernels first.
  // Deregistration does not synchronize unrelated device work.
  flagcxResult_t syncResult = flagcxSuccess;
  flagcxResult_t commonSyncResult = syncResult;
  // Failed collective registration must keep every rank in the same rollback
  // sequence, including ranks with no synchronization callback to execute.
  if (cleanupMode == flagcxSymCleanupCollective) {
    flagcxResult_t cleanupStatus =
        (flagcxSymConvergeStatus(hetero, syncResult, &commonSyncResult));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (commonSyncResult != flagcxSuccess)
    return commonSyncResult;

  // Any rank may have queued RMA work targeting this window, including an
  // ordinary-allocation rank when another node owns an LSA mapping. Drain
  // accepted work everywhere before releasing an MR or reusing an LSA offset.
  flagcxResult_t drain = flagcxSuccess;
  if (sym != NULL && sym->published)
    drain = flagcxHeteroDrainAllRmaForCleanup(hetero);
  flagcxResult_t commonDrain = drain;
  if (cleanupMode == flagcxSymCleanupCollective) {
    flagcxResult_t cleanupStatus =
        (flagcxSymConvergeStatus(hetero, drain, &commonDrain));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (commonDrain != flagcxSuccess) {
    WARN("flagcxCommWindowDeregister: RMA drain failed rank=%d "
         "resourcePath=%d local=%d common=%d",
         comm->rank, sym != nullptr ? (int)sym->resourcePath : -1, (int)drain,
         (int)commonDrain);
    return commonDrain;
  }

  // A registration rollback may have retained an unpublished MR object rather
  // than a published mrIndex. Retry that exact object before releasing VMM
  // mappings or the allocation lease. All ranks carry the flag when the
  // rollback result converged, even though only the rank whose deregMr failed
  // has an entry in pendingOneSideCleanup.
  if (sym != NULL && sym->hasPendingNetworkCleanup) {
    flagcxResult_t pendingResult = flagcxOneSideRetryPendingCleanup(hetero);
    flagcxResult_t commonPendingResult = pendingResult;
    if (cleanupMode == flagcxSymCleanupCollective) {
      {
        flagcxResult_t cleanupStatus = (flagcxSymConvergeStatus(
            hetero, pendingResult, &commonPendingResult));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
    }
    if (commonPendingResult != flagcxSuccess)
      return commonPendingResult;
    sym->hasPendingNetworkCleanup = false;
  }

  // Keep a registered VA mapped until local deregMr succeeds.
  flagcxResult_t mrResult = flagcxSuccess;
  if (hasNetworkMrRef) {
    mrResult = flagcxOneSideDeregisterInternal(hetero, mrIndex);
    if (mrResult == flagcxSuccess) {
      sym->hasNetworkMrRef = false;
      sym->mrIndex = -1;
      sym->mrBase = 0;
    } else {
      WARN("flagcxCommWindowDeregister: MR release failed rank=%d "
           "mrIndex=%d resourcePath=%d result=%d",
           comm->rank, mrIndex, sym != nullptr ? (int)sym->resourcePath : -1,
           (int)mrResult);
    }
  }
  flagcxResult_t commonMrResult = flagcxSuccess;
  if (cleanupMode == flagcxSymCleanupCollective) {
    {
      flagcxResult_t cleanupStatus =
          (flagcxSymConvergeStatus(hetero, mrResult, &commonMrResult));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
  } else {
    commonMrResult = mrResult;
  }
  if (commonMrResult != flagcxSuccess)
    return commonMrResult;

  flagcxResult_t ipcResult = flagcxSuccess;
  if (ipcSlot >= 0) {
    ipcResult = releaseIpcTableSlot(comm, ipcSlot);
    if (ipcResult == flagcxSuccess)
      sym->ipcSlot = -1;
  }
  flagcxResult_t commonIpcResult = ipcResult;
  if (cleanupMode == flagcxSymCleanupCollective) {
    flagcxResult_t cleanupStatus =
        (flagcxSymConvergeStatus(hetero, ipcResult, &commonIpcResult));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (commonIpcResult != flagcxSuccess)
    return commonIpcResult;

  const bool publicHandle = win->ownerComm != nullptr;
  flagcxResult_t result = flagcxSymWindowDeregister(hetero, win, cleanupMode);
  if (result != flagcxSuccess) {
    WARN("flagcxCommWindowDeregister: mapping or lease cleanup failed "
         "rank=%d resourcePath=%d result=%d",
         comm->rank, sym != nullptr ? (int)sym->resourcePath : -1, (int)result);
    return result;
  }

  // Drop derived references only after fallible VMM cleanup succeeds. This
  // preserves a complete, retryable window when teardown reports an error.
  if (hetero != NULL && sym != NULL) {
    if (hetero->rmaProxy != NULL && hetero->rmaProxy->ipcState != NULL)
      flagcxHeteroRmaIpcDestroy(hetero);
  }
  if (publicHandle) {
    win->winFlags = 0;
    win->isSymmetricDefault = 0;
  }
  return flagcxSuccess;
}

static flagcxResult_t
flagcxCommWindowDeregisterTracked(flagcxComm_t comm, flagcxWindow_t win,
                                  flagcxMemAllocator_t allocator,
                                  flagcxSymCleanupMode cleanupMode) {
  if (comm == nullptr && win != nullptr)
    return flagcxInvalidArgument;
  if (win != nullptr) {
    if (win->ownerComm != nullptr && win->ownerComm != comm)
      return flagcxInvalidArgument;
    if (win->devMemRefs != 0)
      return flagcxInvalidUsage;
    if (win->defaultBase != nullptr && win->defaultBase->ipcSlot >= 0 &&
        comm->ipcTable[win->defaultBase->ipcSlot].refCount != 0)
      return flagcxInvalidUsage;
  }
  flagcxWindow_t *link = comm != nullptr ? &comm->devNetWindows : nullptr;
  while (link != nullptr && *link != nullptr && *link != win)
    link = &(*link)->devNetNext;
  flagcxWindow_t next = win != nullptr ? win->devNetNext : nullptr;
  flagcxDevMem_t views = win != nullptr ? win->devMemViews : nullptr;
  const bool publicHandle = win != nullptr && win->ownerComm != nullptr;
  if (win != nullptr && win->gdaRegistrationActive) {
    // Reject live views and quiesce device work before releasing this rank's
    // MR. Public Window deregistration is local and remains retryable.
    flagcxSymWindow_t sym = win->defaultBase;
    if (sym != nullptr) {
      __atomic_store_n(&sym->state, flagcxSymWindowCleanupRequired,
                       __ATOMIC_RELEASE);
      while (__atomic_load_n(&sym->inSubmit, __ATOMIC_ACQUIRE) != 0)
        sched_yield();
    }
    flagcxResult_t localReady = devNetAdaptor.prepareWindowDeregister(win);
    flagcxResult_t commonReady = localReady;
    if (cleanupMode == flagcxSymCleanupCollective) {
      FLAGCXCHECK(
          flagcxConvergeBootstrapStatus(comm, localReady, &commonReady));
    }
    if (commonReady != flagcxSuccess)
      return commonReady;

    flagcxResult_t local = devNetAdaptor.deregisterWindow(win);
    flagcxResult_t common = local;
    if (cleanupMode == flagcxSymCleanupCollective) {
      FLAGCXCHECK(flagcxConvergeBootstrapStatus(comm, local, &common));
    }
    if (common != flagcxSuccess)
      return common;
    win->gdaRegistrationActive = false;
  }
  flagcxResult_t result =
      flagcxCommWindowDeregisterInternal(comm, win, allocator, cleanupMode);
  if (result == flagcxSuccess) {
    for (flagcxDevMem_t view = views; view != nullptr;) {
      flagcxDevMem_t following = view->gdaWindowNext;
      view->winHandle = nullptr;
      view->gdaWindowNext = nullptr;
      view = following;
    }
    if (link != nullptr && *link == win)
      *link = next;
    if (publicHandle) {
      win->devNetRegistrationId = 0;
      win->userBase = nullptr;
      win->userSize = 0;
      win->devNetNext = nullptr;
      win->devMemViews = nullptr;
    }
  }
  return result;
}

flagcxResult_t flagcxCommWindowDeregister(flagcxComm_t comm, flagcxWindow_t win,
                                          flagcxMemAllocator_t allocator) {
  if (win == nullptr || allocator == flagcxMemSHMEM)
    return flagcxSuccess;
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (win->ownerComm != nullptr && win->ownerComm != comm)
    return flagcxInvalidArgument;
  if (win->vendorBase == nullptr && win->defaultBase == nullptr)
    return flagcxInvalidUsage;
  if (win->devMemRefs != 0)
    return flagcxInvalidUsage;
  win->cleanupStarted = true;
  {
    flagcxResult_t cleanupStatus = (flagcxGroupDrainRejected(comm->heteroComm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    flagcxResult_t cleanupStatus =
        (flagcxProxyTransportReady(comm->heteroComm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  return flagcxCommWindowDeregisterTracked(comm, win, allocator,
                                           flagcxSymCleanupLocal);
}

flagcxResult_t flagcxIsHomoComm(flagcxComm_t comm, int *isHomo) {
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (useHomoComm(comm)) {
    *isHomo = 1;
  } else {
    *isHomo = 0;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxCommGetName(flagcxComm_t comm, char *name,
                                 size_t capacity) {
  if (!comm || !name || !capacity)
    return flagcxInvalidArgument;
  name[0] = '\0';
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (useHeteroComm() || !useHomoComm(comm) || comm->tuner)
    return flagcxNotSupported;
  auto *adaptor = cclAdaptors[flagcxCCLAdaptorDevice];
  if (!adaptor || !adaptor->commGetName)
    return flagcxNotSupported;
  if (!comm->homoComm || !adaptor->commUserRank || !adaptor->commCount)
    return flagcxInternalError;
  int rank = -1, size = 0;
  auto result = adaptor->commUserRank(comm->homoComm, &rank);
  if (result != flagcxSuccess)
    return result;
  result = adaptor->commCount(comm->homoComm, &size);
  if (result != flagcxSuccess)
    return result;
  if (rank != comm->rank || size != comm->nranks)
    return flagcxNotSupported;
  result = adaptor->commGetName(comm->homoComm, name, capacity);
  if (result == flagcxSuccess && (!name[0] || !memchr(name, '\0', capacity)))
    result = flagcxInternalError;
  if (result != flagcxSuccess)
    name[0] = '\0';
  return result;
}

flagcxResult_t flagcxGetVersion(int *version) {
  // TODO: implement a method to retrieve global verison
  return flagcxHeteroGetVersion(version);
}

flagcxResult_t flagcxGetUniqueId(flagcxUniqueId_t uniqueId) {
  if (uniqueId == NULL) {
    WARN("flagcxGetUniqueId: uniqueId is NULL");
    return flagcxInvalidArgument;
  }

  // Init bootstrap net
  FLAGCXCHECK(bootstrapNetInit());

  // Init uniqueId using bootstrap
  struct flagcxBootstrapHandle handle;
  FLAGCXCHECK(bootstrapGetUniqueId(&handle));
  // flagcxUniqueId and bootstrapHandle don't have the same size and alignment
  // reset to 0 to avoid undefined data
  memset((void *)uniqueId, 0, sizeof(*uniqueId));
  // copy to avoid alignment mismatch
  memcpy((void *)uniqueId, &handle, sizeof(handle));
  return flagcxSuccess;
}

const char *flagcxGetErrorString(flagcxResult_t result) {
  static const char *const messages[] = {
      "Success",        "Unhandled device error", "System error",
      "Internal error", "Invalid argument",       "Invalid usage",
      "Remote error",   "Operation in progress",  "Unhandled CCL error",
      "Not supported"};
  if ((unsigned int)result >= sizeof(messages) / sizeof(messages[0]))
    return "Unknown error";
  return messages[result];
}

const char *flagcxGetLastError(flagcxComm_t comm) {
  if (comm == NULL)
    return "Undefined: flagcxComm is not fully initialized.";
  if (!comm->closing && !comm->pluginRollbackOnly &&
      !comm->initRollbackPending && useHomoComm(comm) &&
      comm->homoComm != NULL &&
      cclAdaptors[flagcxCCLAdaptorDevice]->getLastError != NULL)
    return cclAdaptors[flagcxCCLAdaptorDevice]->getLastError(comm->homoComm);
  return flagcxGetErrorString(comm->lastResult);
}

// ---- Custom op DevComm state init/destroy ----

FLAGCX_PARAM(CustomOpEnable, "CUSTOM_OP_ENABLE", 0);

#define FLAGCX_CUSTOM_OP_STAGED_BUFFER_SIZE (8 * 1024 * 1024)

// Forward declaration of custom allreduce implementation
// Defined in kernels/custom_allreduce.cu (NVIDIA only).
// Weak symbol: resolves to NULL when not linked (non-NVIDIA or no kernel
// build).
extern "C" __attribute__((weak)) flagcxResult_t
flagcxCustomAllReduceImpl(const void *sendbuff, void *recvbuff, size_t count,
                          flagcxDataType_t datatype, flagcxRedOp_t op,
                          flagcxComm_t comm, flagcxStream_t stream);

static flagcxResult_t flagcxDevCommStateDeregisterWindow(
    flagcxComm_t comm, flagcxWindow_t *window,
    flagcxSymCleanupMode cleanupMode = flagcxSymCleanupCollective) {
  if (window == nullptr || *window == nullptr)
    return flagcxSuccess;

  flagcxWindow_t current = *window;
  flagcxResult_t result = flagcxSuccess;
  if (current->vendorBase != nullptr) {
    result = cclAdaptors[flagcxCCLAdaptorDevice]->commWindowDeregister(
        comm->homoComm, current->vendorBase);
    if (result == flagcxSuccess)
      free(current);
  } else if (current->isSymmetricDefault) {
    // Use the public ownership path so a staged window's network MR is
    // released before its VMM/IPC mapping. Failures leave *window intact.
    result = flagcxCommWindowDeregisterInternal(comm, current, flagcxMemCCL,
                                                cleanupMode);
  } else {
    free(current);
  }
  if (result == flagcxSuccess)
    *window = nullptr;
  return result;
}

static flagcxResult_t flagcxDevCommStateCreateStagedView(flagcxComm_t comm,
                                                         void *buffer,
                                                         size_t size,
                                                         flagcxWindow_t window,
                                                         flagcxDevMem_t *view) {
#ifndef FLAGCX_DEVICE_API_VENDOR
  if (window == nullptr)
    return flagcxIpcWindowRegisterAndDevMemCreate(comm, buffer, size, view);
  if (window->isSymmetricDefault) {
    flagcxSymWindow_t sym = window->defaultBase;
    flagcxResult_t eligible = flagcxSuccess;
    FLAGCXCHECK(flagcxConvergeBootstrapStatus(
        comm,
        flagcxSymWindowCanUseLegacyIpc(sym) ? flagcxSuccess
                                            : flagcxNotSupported,
        &eligible));
    if (eligible == flagcxSuccess && sym->ipcSlot < 0) {
      auto ipc = flagcxCommWindowRegisterIpcInternal(comm, buffer, size, false);
      // Retain cleanup-only slots too; the staged Window owns rollback.
      if (ipc.slot >= 0)
        sym->ipcSlot = ipc.slot;
      if (ipc.result() != flagcxSuccess)
        return ipc.result();
    }
  }
#endif
  flagcxResult_t local = flagcxDevMemCreate(comm, buffer, size, window, view);
  flagcxResult_t common = flagcxSuccess;
  FLAGCXCHECK(flagcxConvergeBootstrapStatus(comm, local, &common));
  return common;
}

static flagcxResult_t flagcxDevCommStatePublishWindow(flagcxComm_t comm,
                                                      flagcxWindow_t window,
                                                      flagcxDevMem_t devMem) {
  if (window == nullptr || !window->isSymmetricDefault)
    return flagcxSuccess;
  if (comm == nullptr || comm->heteroComm == nullptr ||
      window->defaultBase == nullptr || devMem == nullptr)
    return flagcxInvalidArgument;

  flagcxSymWindow_t d = window->defaultBase;
  // Registration prepared the mapping before any local DevMem view.
  flagcxResult_t localResult =
      flagcxSymWindowValidateDataRoutes(comm->heteroComm, d);
  flagcxResult_t commonResult = flagcxSuccess;
  flagcxResult_t convergeResult =
      flagcxSymConvergeStatus(comm->heteroComm, localResult, &commonResult);
  if (convergeResult != flagcxSuccess)
    return convergeResult;
  if (commonResult != flagcxSuccess)
    return commonResult;

  flagcxSymWindowCommit(comm->heteroComm, window);
  return flagcxSuccess;
}

// Probe local capabilities only. The init policy exchange decides whether
// every rank can enter the collective DevComm creation path.
static bool flagcxCustomOpRequirements(flagcxComm_t comm,
                                       flagcxDevCommRequirements &reqs) {
  if (!flagcxParamCustomOpEnable() || flagcxCustomAllReduceImpl == nullptr)
    return false;

#ifdef FLAGCX_DEVICE_API_VENDOR
  auto init = cclAdaptors[flagcxCCLAdaptorDevice]->devCommReqsInit;
  if (init != nullptr) {
    const auto result = init(comm->homoComm, &reqs);
    if (result == flagcxSuccess)
      return true;
    if (result != flagcxNotSupported) {
      INFO(FLAGCX_INIT, "Custom allreduce: DevComm requirements init failed, "
                        "disabled");
      return false;
    }
  }
#else
  (void)comm;
#endif
  // Default requirements also apply when the adaptor lacks DevComm support.
  reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.intraBarrierCount = FLAGCX_DEVICE_CTA_COUNT;
  int mcSupported = 0;
  if (deviceAdaptor->symMulticastSupported)
    deviceAdaptor->symMulticastSupported(&mcSupported);
  reqs.intraMulticast = mcSupported != 0;
  INFO(FLAGCX_INIT, "Custom allreduce: using Default path (%s)",
       reqs.intraMulticast ? "multicast + LSA" : "LSA only");
  return true;
}

static flagcxResult_t flagcxDevCommStateInitStaging(flagcxComm_t comm,
                                                    flagcxDevCommState *state) {
  flagcxResult_t res = flagcxSuccess;
  // Allocate staged buffers
  state->stagedBuffSize = FLAGCX_CUSTOM_OP_STAGED_BUFFER_SIZE;

  // On the default path with multicast, allocate through the native GDR
  // owner. Whether that allocation is actually VMM-backed is captured
  // separately because gdrMemAlloc uses ordinary device memory when VMM is
  // disabled.
  bool useGdrAllocator = false;
#ifndef FLAGCX_DEVICE_API_VENDOR
  {
    int mcSupported = 0;
    if (deviceAdaptor->symMulticastSupported)
      deviceAdaptor->symMulticastSupported(&mcSupported);
    useGdrAllocator = mcSupported && deviceAdaptor->gdrMemAlloc != nullptr;
  }
#endif

  state->stagedAllocationIsVmm =
      useGdrAllocator && flagcxDeviceAdaptorNativeAllocIsVmm(
                             deviceAdaptor, flagcxParamVmmEnable());
  {
    const auto kind =
        useGdrAllocator ? flagcxInternalBufferGdr : flagcxInternalBufferCcl;
    res = flagcxCommAllocInternalBuffer(comm, &state->sendStagedBuff,
                                        state->stagedBuffSize, kind);
    if (res == flagcxSuccess)
      res = flagcxCommAllocInternalBuffer(comm, &state->recvStagedBuff,
                                          state->stagedBuffSize, kind);
    flagcxResult_t common = flagcxSuccess;
    FLAGCXCHECKGOTO(flagcxConvergeBootstrapStatus(comm, res, &common), res,
                    fail);
    if (common != flagcxSuccess) {
      res = common;
      goto fail;
    }
  }

#ifdef FLAGCX_DEVICE_API_VENDOR
  // Register windows (symmetric) — skip if adaptor doesn't support it
  if (cclAdaptors[flagcxCCLAdaptorDevice]->commWindowRegister != NULL) {
    FLAGCXCHECKGOTO(flagcxCalloc(&state->sendStagedWin, 1), res, fail);
    res = cclAdaptors[flagcxCCLAdaptorDevice]->commWindowRegister(
        comm->homoComm, state->sendStagedBuff, state->stagedBuffSize,
        &state->sendStagedWin->vendorBase, FLAGCX_WIN_SYMMETRIC);
    if (res != flagcxSuccess && res != flagcxNotSupported)
      goto fail;
    if (res == flagcxSuccess) {
      state->sendStagedWin->userBase = state->sendStagedBuff;
      state->sendStagedWin->userSize = state->stagedBuffSize;
      state->sendStagedWin->winFlags = FLAGCX_WIN_SYMMETRIC;
      FLAGCXCHECKGOTO(flagcxCalloc(&state->recvStagedWin, 1), res, fail);
      res = cclAdaptors[flagcxCCLAdaptorDevice]->commWindowRegister(
          comm->homoComm, state->recvStagedBuff, state->stagedBuffSize,
          &state->recvStagedWin->vendorBase, FLAGCX_WIN_SYMMETRIC);
      if (res != flagcxSuccess && res != flagcxNotSupported)
        goto fail;
      if (res == flagcxSuccess) {
        state->recvStagedWin->userBase = state->recvStagedBuff;
        state->recvStagedWin->userSize = state->stagedBuffSize;
        state->recvStagedWin->winFlags = FLAGCX_WIN_SYMMETRIC;
      } else {
        free(state->recvStagedWin);
        state->recvStagedWin = nullptr;
      }
    } else {
      free(state->sendStagedWin);
      state->sendStagedWin = nullptr;
    }
  }

#endif

  // Staging owns its mode selection. Ordinary allocations explicitly prepare
  // IPC, even on multicast-capable devices; VMM allocations request symmetry.
  if (state->sendStagedWin == nullptr && state->recvStagedWin == nullptr) {
    int mcSupported = 0;
    if (deviceAdaptor->symMulticastSupported)
      deviceAdaptor->symMulticastSupported(&mcSupported);
    if (mcSupported && comm->heteroComm != nullptr) {
      const int stagingMode = state->stagedAllocationIsVmm
                                  ? FLAGCX_WIN_SYMMETRIC
                                  : FLAGCX_WIN_ASYMMETRIC;
      // Register send staged buffer
      FLAGCXCHECKGOTO(flagcxSymWindowRegisterInternal(
                          comm->heteroComm, state->sendStagedBuff,
                          state->stagedBuffSize, &state->sendStagedWin,
                          stagingMode, state->stagedAllocationIsVmm),
                      res, fail);
      // Register recv staged buffer
      FLAGCXCHECKGOTO(flagcxSymWindowRegisterInternal(
                          comm->heteroComm, state->recvStagedBuff,
                          state->stagedBuffSize, &state->recvStagedWin,
                          stagingMode, state->stagedAllocationIsVmm),
                      res, fail);
    }
  }

  // Create DevMem (for kernel parameters)
  res = flagcxDevCommStateCreateStagedView(
      comm, state->sendStagedBuff, state->stagedBuffSize, state->sendStagedWin,
      &state->sendStagedMem);
  if (res != flagcxSuccess)
    goto fail;
  res = flagcxDevCommStateCreateStagedView(
      comm, state->recvStagedBuff, state->stagedBuffSize, state->recvStagedWin,
      &state->recvStagedMem);
  if (res != flagcxSuccess)
    goto fail;

    // Both views must provide the peer access used by the custom kernels.
#ifndef FLAGCX_DEVICE_API_VENDOR
  for (flagcxDevMem_t view : {state->sendStagedMem, state->recvStagedMem}) {
    auto *window = static_cast<DeviceAPI::Window *>(view->window);
    const bool hasPeerAccess =
        window != nullptr && ((window->mode == DeviceAPI::SYMMETRIC &&
                               window->flatBasePtr != nullptr) ||
                              (window->mode == DeviceAPI::ASYMMETRIC &&
                               window->ipcBasePtrs != nullptr));
    if (!hasPeerAccess) {
      res = flagcxNotSupported;
      break;
    }
  }
  {
    flagcxResult_t common = flagcxSuccess;
    FLAGCXCHECKGOTO(flagcxConvergeBootstrapStatus(comm, res, &common), res,
                    fail);
    if (common != flagcxSuccess) {
      res = common;
      goto fail;
    }
  }
#endif
  // Publish only after registration and local view construction have succeeded.
  if (state->sendStagedWin != nullptr &&
      state->sendStagedWin->isSymmetricDefault) {
    FLAGCXCHECKGOTO(flagcxDevCommStatePublishWindow(comm, state->sendStagedWin,
                                                    state->sendStagedMem),
                    res, fail);
  }
  if (state->recvStagedWin != nullptr &&
      state->recvStagedWin->isSymmetricDefault) {
    FLAGCXCHECKGOTO(flagcxDevCommStatePublishWindow(comm, state->recvStagedWin,
                                                    state->recvStagedMem),
                    res, fail);
  }

  // Verify multicast is actually available on the staged buffers
  if (state->hasMulticast && state->sendStagedWin != nullptr &&
      state->sendStagedWin->isSymmetricDefault) {
    flagcxSymWindow_t d = state->sendStagedWin->defaultBase;
    if (d == nullptr || d->mcBase == nullptr) {
      INFO(FLAGCX_INIT,
           "Custom allreduce: multicast bind failed, falling back to LSA");
      state->hasMulticast = false;
    }
  }

  // Register custom op
  state->customAllReduce = flagcxCustomAllReduceImpl;
  state->initialized = true;
  comm->devCommState = state;

  INFO(FLAGCX_INIT, "Custom allreduce: enabled, staged buffer %zuMB",
       state->stagedBuffSize / (1024 * 1024));
  return flagcxSuccess;

fail:
  if (state->devComm) {
    flagcxResult_t result = flagcxDevCommDestroy(comm, state->devComm);
    if (result != flagcxSuccess) {
      // The backend still owns resources reachable through state->devComm.
      // Publish the partially initialized state so communicator teardown can
      // retry instead of leaking the entire ownership graph.
      comm->devCommState = state;
      return result;
    }
    state->devComm = nullptr;
  }
  if (state->recvStagedMem) {
    flagcxResult_t cleanupResult =
        flagcxDevMemDestroy(comm, state->recvStagedMem);
    if (cleanupResult != flagcxSuccess) {
      comm->devCommState = state;
      return cleanupResult;
    }
    state->recvStagedMem = nullptr;
  }
  if (state->sendStagedMem) {
    flagcxResult_t cleanupResult =
        flagcxDevMemDestroy(comm, state->sendStagedMem);
    if (cleanupResult != flagcxSuccess) {
      comm->devCommState = state;
      return cleanupResult;
    }
    state->sendStagedMem = nullptr;
  }
  {
    flagcxResult_t cleanupResult = flagcxDevCommStateDeregisterWindow(
        comm, &state->recvStagedWin, flagcxSymCleanupLocal);
    if (cleanupResult == flagcxSuccess)
      cleanupResult = flagcxDevCommStateDeregisterWindow(
          comm, &state->sendStagedWin, flagcxSymCleanupLocal);
    if (cleanupResult != flagcxSuccess) {
      // Do not free a staged buffer while a failed MR/VMM teardown still owns
      // it. Communicator teardown can retry through the published state.
      comm->devCommState = state;
      return cleanupResult;
    }
  }
  state->sendStagedBuff = nullptr;
  state->recvStagedBuff = nullptr;
  free(state);
  comm->devCommState = nullptr;
  INFO(FLAGCX_INIT, "Custom allreduce: init failed, disabled");
  return flagcxSuccess; // non-fatal
}

static flagcxResult_t
flagcxDevCommStateInit(flagcxComm_t comm,
                       const flagcxDevCommRequirements &reqs) {
  // A local allocation failure must not skip a collective that peers enter.
  flagcxDevCommState *state = nullptr;
  const auto local = flagcxCalloc(&state, 1);
  flagcxResult_t common = local;
  if (comm->nranks > 1) {
    const auto status = flagcxConvergeBootstrapStatus(comm, local, &common);
    if (status != flagcxSuccess)
      common = status;
  }
  if (common != flagcxSuccess) {
    free(state);
    return common;
  }

  state->hasMulticast = reqs.intraMulticast;
  if (flagcxDevCommCreate(comm, &reqs, &state->devComm) != flagcxSuccess) {
    free(state);
    INFO(FLAGCX_INIT, "Custom allreduce: DevComm creation failed, disabled");
    return flagcxSuccess; // non-fatal
  }
  return flagcxDevCommStateInitStaging(comm, state);
}

static flagcxResult_t flagcxDevCommStateDestroy(flagcxComm_t comm) {
  if (comm->devCommState == nullptr)
    return flagcxSuccess;

  auto *state = comm->devCommState;

  // Destroy DevComm first — vendor may reference windows/buffers internally
  if (state->devComm) {
    flagcxResult_t result = flagcxDevCommDestroy(comm, state->devComm);
    if (result != flagcxSuccess)
      return result;
    state->devComm = nullptr;
  }
  if (state->sendStagedMem) {
    flagcxResult_t result = flagcxDevMemDestroy(comm, state->sendStagedMem);
    if (result != flagcxSuccess)
      return result;
    state->sendStagedMem = nullptr;
  }
  if (state->recvStagedMem) {
    flagcxResult_t result = flagcxDevMemDestroy(comm, state->recvStagedMem);
    if (result != flagcxSuccess)
      return result;
    state->recvStagedMem = nullptr;
  }
  flagcxResult_t result = flagcxDevCommStateDeregisterWindow(
      comm, &state->sendStagedWin, flagcxSymCleanupLocal);
  if (result != flagcxSuccess)
    return result;
  result = flagcxDevCommStateDeregisterWindow(comm, &state->recvStagedWin,
                                              flagcxSymCleanupLocal);
  if (result != flagcxSuccess)
    return result;
  state->sendStagedBuff = nullptr;
  state->recvStagedBuff = nullptr;
  free(state);
  comm->devCommState = nullptr;
  return flagcxSuccess;
}

static flagcxResult_t flagcxCollectUniqueIdResult(struct bootstrapState *state,
                                                  int rank, int nranks,
                                                  flagcxResult_t localResult) {
  std::vector<flagcxResult_t> resultData(nranks, flagcxSuccess);
  resultData[rank] = localResult;
  FLAGCXCHECK(bootstrapCollAllGather(state, (void *)resultData.data(),
                                     sizeof(flagcxResult_t)));
  FLAGCXCHECK(bootstrapCollBarrier(state, rank, nranks, 0));

  for (int peer = 0; peer < nranks; peer++) {
    if (resultData[peer] != flagcxSuccess) {
      return resultData[peer];
    }
  }
  return flagcxSuccess;
}

static flagcxResult_t flagcxBuildHomoRankList(flagcxComm_t comm,
                                              std::vector<int> &globalRanks) {
  globalRanks.assign(comm->homoRanks, -1);
  int clusterId = comm->clusterIds[comm->rank];
  for (int globalRank = 0; globalRank < comm->nranks; globalRank++) {
    if (comm->clusterIds[globalRank] != clusterId) {
      continue;
    }
    int homoRank = comm->globalRank2HomoRank[globalRank];
    if (homoRank < 0 || homoRank >= comm->homoRanks ||
        globalRanks[homoRank] != -1) {
      return flagcxInternalError;
    }
    globalRanks[homoRank] = globalRank;
  }
  for (int globalRank : globalRanks) {
    if (globalRank == -1) {
      return flagcxInternalError;
    }
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxHomoCommInit(struct bootstrapState *state,
                                  flagcxComm_t comm,
                                  flagcxInnerComm_t *homoComm /*out*/) {
  int rank = comm->rank;
  int nranks = comm->nranks;
  flagcxInnerUniqueId commIdStorage = {};
  flagcxInnerUniqueId_t commId = &commIdStorage;
  std::vector<int> homoGlobalRanks;
  flagcxResult_t uniqueIdResult =
      flagcxBuildHomoRankList(comm, homoGlobalRanks);
  if (uniqueIdResult == flagcxSuccess && comm->homoRank == 0) {
    INFO(FLAGCX_INIT,
         "HomoCommInit rank=%d device=%d homoRank=%d homoRanks=%d "
         "stage=native-get-unique-id begin",
         rank, comm->deviceOrdinal, comm->homoRank, comm->homoRanks);
    uniqueIdResult = cclAdaptors[flagcxCCLAdaptorDevice]->getUniqueId(&commId);
    INFO(FLAGCX_INIT,
         "HomoCommInit rank=%d device=%d homoRank=%d homoRanks=%d "
         "stage=native-get-unique-id end result=%d",
         rank, comm->deviceOrdinal, comm->homoRank, comm->homoRanks,
         uniqueIdResult);
  }
  INFO(FLAGCX_INIT,
       "HomoCommInit rank=%d device=%d homoRank=%d homoRanks=%d "
       "stage=unique-id-status begin",
       rank, comm->deviceOrdinal, comm->homoRank, comm->homoRanks);
  flagcxResult_t result =
      flagcxCollectUniqueIdResult(state, rank, nranks, uniqueIdResult);
  INFO(FLAGCX_INIT,
       "HomoCommInit rank=%d device=%d homoRank=%d homoRanks=%d "
       "stage=unique-id-status end result=%d",
       rank, comm->deviceOrdinal, comm->homoRank, comm->homoRanks, result);
  FLAGCXCHECK(result);

  INFO(FLAGCX_INIT,
       "HomoCommInit rank=%d device=%d homoRank=%d homoRanks=%d "
       "stage=unique-id-broadcast begin",
       rank, comm->deviceOrdinal, comm->homoRank, comm->homoRanks);
  result = bootstrapCollSubgroupBroadcast(state, homoGlobalRanks.data(),
                                          comm->homoRank, comm->homoRanks, 0,
                                          (void *)commId, sizeof(*commId));
  INFO(FLAGCX_INIT,
       "HomoCommInit rank=%d device=%d homoRank=%d homoRanks=%d "
       "stage=unique-id-broadcast end result=%d",
       rank, comm->deviceOrdinal, comm->homoRank, comm->homoRanks, result);
  FLAGCXCHECK(result);
  INFO(FLAGCX_INIT,
       "HomoCommInit rank=%d device=%d homoRank=%d homoRanks=%d "
       "stage=native-comm-init-rank begin",
       rank, comm->deviceOrdinal, comm->homoRank, comm->homoRanks);
  result = cclAdaptors[flagcxCCLAdaptorDevice]->commInitRank(
      homoComm, comm->homoRanks, commId, comm->homoRank, NULL);
  INFO(FLAGCX_INIT,
       "HomoCommInit rank=%d device=%d homoRank=%d homoRanks=%d "
       "stage=native-comm-init-rank end result=%d",
       rank, comm->deviceOrdinal, comm->homoRank, comm->homoRanks, result);
  FLAGCXCHECK(result);
  return flagcxSuccess;
}

struct flagcxUniRunnerRankCapability {
  int result;
  int supported;
  int kernelSupported;
};

static flagcxResult_t initUniRunnerCapabilities(flagcxComm_t comm) {
  flagcxUniRunnerRankCapability *capabilities = nullptr;
  flagcxResult_t allocationResult =
      flagcxCalloc(&capabilities, static_cast<size_t>(comm->nranks));
  flagcxResult_t commonAllocationResult = flagcxSuccess;
  flagcxResult_t result = flagcxConvergeBootstrapStatus(
      comm, allocationResult, &commonAllocationResult);
  if (result != flagcxSuccess || commonAllocationResult != flagcxSuccess) {
    free(capabilities);
    return result != flagcxSuccess ? result : commonAllocationResult;
  }

  bool localSupported = false;
  int kernelSupported = 0;
  flagcxResult_t probeResult = flagcxSuccess;
#if defined(COMPILE_KERNEL_HOST) &&                                            \
    (defined(USE_NVIDIA_ADAPTOR) || defined(USE_DU_ADAPTOR) ||                 \
     defined(USE_PPU_ADAPTOR) || defined(USE_MUSA_ADAPTOR) ||                  \
     defined(USE_METAX_ADAPTOR))
  kernelSupported = 1;
  probeResult = flagcxStreamValueSupported(&localSupported);
#endif
  capabilities[comm->rank] = {static_cast<int>(probeResult),
                              localSupported ? 1 : 0, kernelSupported};
  result = bootstrapCollAllGather(comm->bootstrap, capabilities,
                                  sizeof(flagcxUniRunnerRankCapability));
  if (result == flagcxSuccess) {
    bool allSupported = true;
    bool allKernelsSupported = true;
    for (int rank = 0; rank < comm->nranks; ++rank) {
      if (capabilities[rank].result != static_cast<int>(flagcxSuccess)) {
        result = static_cast<flagcxResult_t>(capabilities[rank].result);
        break;
      }
      allSupported = allSupported && capabilities[rank].supported != 0;
      allKernelsSupported =
          allKernelsSupported && capabilities[rank].kernelSupported != 0;
    }
    if (result == flagcxSuccess) {
      comm->streamValueSupported = allSupported;
      comm->uniRunnerKernelSupported = allKernelsSupported;
    }
  }
  free(capabilities);
  return result;
}

static flagcxResult_t flagcxCommReleasePluginRefs(flagcxComm_t comm) {
  if (comm->netPluginHeld) {
    {
      flagcxResult_t cleanupStatus = (flagcxNetAdaptorPluginFinalize());
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    comm->netPluginHeld = false;
  }
  if (comm->cclPluginHeld) {
    {
      flagcxResult_t cleanupStatus = (flagcxCCLAdaptorPluginFinalize());
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    comm->cclPluginHeld = false;
  }
  if (comm->devicePluginHeld) {
    flagcxResult_t result = flagcxDeviceAdaptorPluginFinalize();
    if (result != flagcxSuccess)
      return result;
    comm->devicePluginHeld = false;
  }
  return flagcxSuccess;
}

static bool builtinCompatFinalize(flagcxCCLAdaptor *adaptor) {
#if defined(USE_ASCEND_ADAPTOR)
  return adaptor == &hcclAdaptor;
#elif defined(USE_CAMBRICON_ADAPTOR)
  return adaptor == &cnclAdaptor;
#elif defined(USE_ENFLAME_ADAPTOR)
  return adaptor == &ecclAdaptor;
#elif defined(USE_MUSA_ADAPTOR)
  // The pinned MUSA SDK has native Finalize, independently of Destroy.
  (void)adaptor;
  return false;
#elif defined(USE_SUNRISE_ADAPTOR)
  return adaptor == &pcclAdaptor;
#elif defined(USE_KUNLUNXIN_ADAPTOR)
  return adaptor == &xcclAdaptor;
#else
  (void)adaptor;
  return false;
#endif
}

// All ranks must agree on close participation and optional DevComm creation.
// Reuse the IPC policy exchange even when only some ranks enable custom ops.
static flagcxResult_t flagcxCommInitPolicy(flagcxComm_t comm, bool &customOp) {
  constexpr int peerClose = 1, nativeClose = 2, skipCustomOp = 4;
  comm->nativeDestroyFinalize =
      builtinCompatFinalize(cclAdaptors[flagcxCCLAdaptorDevice]);
  if (comm->nranks <= 1)
    return flagcxSuccess;
  int *required = NULL;
  flagcxResult_t local = flagcxCalloc(&required, comm->nranks), common = local;
  flagcxResult_t result = flagcxConvergeBootstrapStatus(comm, local, &common);
  if (result == flagcxSuccess)
    result = common;
  if (result == flagcxSuccess) {
    int &flags = required[comm->rank];
    if (comm->internalBuffersNeedPeerClose || comm->heteroComm != NULL)
      flags |= peerClose;
    if (comm->nativeDestroyFinalize || comm->hostComm != NULL)
      flags |= nativeClose;
    if (!customOp)
      flags |= skipCustomOp;
    result = bootstrapCollAllGather(comm->bootstrap, required, sizeof(int));
  }
  if (result == flagcxSuccess) {
    for (int i = 0; i < comm->nranks; ++i) {
      comm->internalBuffersNeedPeerClose |= (required[i] & peerClose) != 0;
      comm->nativeCloseNeedsAgreement |= (required[i] & nativeClose) != 0;
      if (required[i] & skipCustomOp)
        customOp = false;
    }
  }
  free(required);
  return result;
}

static flagcxResult_t flagcxCommInitHost(flagcxComm_t comm) {
  flagcxResult_t properties = flagcxSuccess;
  if (!flagcxParamTopoDetectionDisable()) {
    properties = comm->heteroComm->netAdaptor->getProperties(
        comm->heteroComm->netDev, bootstrapGetNetProperties());
  }
  auto agree = [comm](flagcxResult_t local) {
    flagcxResult_t common = local;
    auto status = flagcxConvergeBootstrapStatus(comm, local, &common);
    return status == flagcxSuccess ? common : status;
  };
#ifdef USE_GLOO_ADAPTOR
  // All peers must be ready before any of them enters the mesh exchanges.
  auto ready = agree(properties);
  if (ready != flagcxSuccess)
    return ready;
#elif defined(USE_BOOTSTRAP_ADAPTOR)
  // Bootstrap only creates a local wrapper. Join the same exit agreement.
  if (properties != flagcxSuccess)
    return agree(properties);
#endif
  // MPI startup must include even ranks with a local topology error.
  flagcxInnerUniqueId hostCommId = {};
  auto local = cclAdaptors[flagcxCCLAdaptorHost]->commInitRank(
      &comm->hostComm, comm->nranks, &hostCommId, comm->rank, comm->bootstrap);
  return agree(properties == flagcxSuccess ? local : properties);
}

// Every rank sees the same ordered host hashes. Check all runs, including
// those on remote nodes, before discarding the bootstrap snapshot.
static void flagcxCheckRankLayout(flagcxComm_t comm, const uint64_t *hosts) {
  comm->hasNonContiguousRanks = false;
  comm->hasUnequalNodeSizes = false;
  std::unordered_set<uint64_t> seen;
  int firstSize = 0;
  for (int begin = 0; begin < comm->nranks;) {
    int end = begin + 1;
    while (end < comm->nranks && hosts[end] == hosts[begin])
      ++end;
    if (!seen.insert(hosts[begin]).second)
      comm->hasNonContiguousRanks = true;
    if (begin == 0)
      firstSize = end;
    else if (end - begin != firstSize)
      comm->hasUnequalNodeSizes = true;
    begin = end;
  }
}

static flagcxResult_t flagcxCommInitRankInternal(flagcxComm_t *comm, int nranks,
                                                 flagcxUniqueId_t commId,
                                                 int rank) {
  *comm = NULL;
  FLAGCXCHECK(flagcxCalloc(comm, 1));
  (*comm)->pluginRollbackOnly = true;
  flagcxResult_t pluginInitResult =
      flagcxDeviceAdaptorPluginInit(&(*comm)->devicePluginHeld);
  if (pluginInitResult == flagcxSuccess)
    pluginInitResult = flagcxCCLAdaptorPluginInit(&(*comm)->cclPluginHeld);
  if (pluginInitResult != flagcxSuccess) {
    flagcxResult_t cleanup = flagcxCommReleasePluginRefs(*comm);
    if (cleanup != flagcxSuccess)
      return cleanup;
    free(*comm);
    *comm = NULL;
    return pluginInitResult;
  }
  (*comm)->pluginRollbackOnly = false;
  flagcxResult_t deviceResult =
      deviceAdaptor->getDevice(&(*comm)->deviceOrdinal);
  if (deviceResult != flagcxSuccess) {
    (*comm)->pluginRollbackOnly = true;
    return deviceResult;
  }
  (*comm)->deviceOrdinalValid = true;
  (*comm)->ipcTable = (*comm)->ipcTableInline;
  (*comm)->ipcTableCapacity = FLAGCX_MAX_IPC_ENTRIES;
  (*comm)->rank = rank;
  (*comm)->nranks = nranks;
  (*comm)->nclusters = -1;
  (*comm)->homoRank = -1;
  (*comm)->homoRootRank = -1;
  (*comm)->homoRanks = -1;
  (*comm)->hasSingleRankHomoComm = -1;
  (*comm)->magic = 0;
  (*comm)->abortFlag = 0;
  (*comm)->bootstrap = NULL;
  (*comm)->streamValueSupported = false;
  (*comm)->uniRunnerKernelSupported = false;
  (*comm)->localRank = 0;
  (*comm)->localRanks = 1;
  (*comm)->localRankToRank = NULL;
  (*comm)->hostComm = NULL;
  (*comm)->hostCopyStream = nullptr;
  (*comm)->hostCopyEvent = nullptr;
  (*comm)->hostCopyUncertain = false;
  (*comm)->hostPendingCopies = 0;
  (*comm)->homoComm = NULL;
  (*comm)->heteroComm = NULL;
  (*comm)->clusterIds = NULL;
  (*comm)->clusterSizes = NULL;
  (*comm)->clusterInterRanks = NULL;
  (*comm)->globalRank2HomoRank = NULL;
  (*comm)->commType = flagcxCommunicatorUnknown;
  (*comm)->homoInterRootRank = -1;
  (*comm)->homoInterMyRank = -1;
  (*comm)->homoInterRanks = -1;
  (*comm)->homoInterComm = NULL;
  (*comm)->c2cSchedule = NULL;
  (*comm)->devCommState = NULL;
  (*comm)->pendingDevCommCleanup = NULL;

  uint64_t magic = ((struct flagcxBootstrapHandle *)commId)->magic;
  (*comm)->magic = magic;

  // Init bootstrap net
  FLAGCXCHECK(bootstrapNetInit());

  // Init bootstrap state (creates wrapped state)
  FLAGCXCHECK(bootstrapCollInit((struct flagcxBootstrapHandle *)commId, rank,
                                nranks, magic, (*comm)->abortFlag,
                                &(*comm)->bootstrap));
  struct bootstrapState *state = (*comm)->bootstrap;

  if (useHeteroComm())
    FLAGCXCHECK(initUniRunnerCapabilities(*comm));

  // Ready to detect heterogeneous/homogeneous communicator
  // Use bootstrap allgather to exchange Device info
  flagcxVendor *vendorData =
      NULL; // temp data used for device vendor gather operation.

  // Get current gpu vendor
  flagcxVendor vendor;
  deviceAdaptor->getVendor(vendor.internal);
  FLAGCXCHECK(flagcxCalloc(&vendorData, nranks));
  memcpy(vendorData + rank, &vendor, sizeof(flagcxVendor));
  FLAGCXCHECK(
      bootstrapCollAllGather(state, (void *)vendorData, sizeof(flagcxVendor)));
  FLAGCXCHECK(bootstrapCollBarrier(state, rank, nranks, 0));

  // Compute intra-node topology using hostHash
  {
    uint64_t myHash = getHostHash();
    uint64_t *hostHashes = nullptr;
    FLAGCXCHECK(flagcxCalloc(&hostHashes, nranks));
    hostHashes[rank] = myHash;
    FLAGCXCHECK(bootstrapCollAllGather(state, hostHashes, sizeof(uint64_t)));
    FLAGCXCHECK(bootstrapCollBarrier(state, rank, nranks, 0));

    int localCount = 0;
    for (int r = 0; r < nranks; r++) {
      if (hostHashes[r] == myHash)
        localCount++;
    }
    (*comm)->localRanks = localCount;

    FLAGCXCHECK(flagcxCalloc(&(*comm)->localRankToRank, localCount));
    int lr = 0;
    for (int r = 0; r < nranks; r++) {
      if (hostHashes[r] == myHash) {
        (*comm)->localRankToRank[lr] = r;
        if (r == rank)
          (*comm)->localRank = lr;
        lr++;
      }
    }
    flagcxCheckRankLayout(*comm, hostHashes);
    free(hostHashes);
    INFO(FLAGCX_INIT, "Intra-node topology: localRank=%d localRanks=%d",
         (*comm)->localRank, (*comm)->localRanks);
  }

  // Init cluster info
  int *globalRankToHomoRankData;
  int *clusterIdData;
  int *clusterInterRankData;
  FLAGCXCHECK(flagcxCalloc(&globalRankToHomoRankData, nranks));
  FLAGCXCHECK(flagcxCalloc(&clusterIdData, nranks));
  FLAGCXCHECK(flagcxCalloc(&clusterInterRankData, nranks));
  FLAGCXCHECK(flagcxCollectClusterInfos(
      vendorData, &(*comm)->commType, globalRankToHomoRankData + rank,
      &(*comm)->homoRootRank, &(*comm)->homoRanks, clusterIdData + rank,
      clusterInterRankData + rank, &(*comm)->nclusters, rank, nranks));
  FLAGCXCHECK(bootstrapCollAllGather(state, (void *)globalRankToHomoRankData,
                                     sizeof(int)));
  FLAGCXCHECK(
      bootstrapCollAllGather(state, (void *)clusterIdData, sizeof(int)));
  FLAGCXCHECK(
      bootstrapCollAllGather(state, (void *)clusterInterRankData, sizeof(int)));
  FLAGCXCHECK(bootstrapCollBarrier(state, rank, nranks, 0));
  (*comm)->homoRank = globalRankToHomoRankData[rank];
  (*comm)->clusterIds = clusterIdData;
  (*comm)->globalRank2HomoRank = globalRankToHomoRankData;

  // fill clusterVendorMap
  FLAGCXCHECK(flagcxFillClusterVendorInfo(vendorData, (*comm), clusterIdData,
                                          nranks, (*comm)->nclusters));

  int *clusterSizes;
  int *clusterInterRanks;
  FLAGCXCHECK(flagcxCalloc(&clusterSizes, (*comm)->nclusters));
  FLAGCXCHECK(flagcxCalloc(&clusterInterRanks, (*comm)->nclusters));
  for (int i = 0; i < (*comm)->nclusters; ++i) {
    clusterInterRanks[i] = -1;
  }

  int cid = 0;
  int sum = 0;
  for (int i = 0; i < nranks; ++i) {
    if (clusterIdData[i] == cid + 1) {
      clusterSizes[cid] = i - sum;
      cid += 1;
      sum = i;
    }
  }
  clusterSizes[cid] = nranks - sum;
  (*comm)->clusterSizes = clusterSizes;

  for (int i = 0; i < nranks; ++i) {
    if (clusterInterRankData[i] != -1) {
      clusterInterRanks[clusterIdData[i]] = clusterInterRankData[i];
    }
  }
  (*comm)->clusterInterRanks = clusterInterRanks;

  int start = 0;
  if (clusterIdData[rank] >= 1) {
    for (int i = 0; i < clusterIdData[rank]; ++i) {
      start += clusterSizes[i];
    }
  }

  // Build c2cSchedule
  FLAGCXCHECK(flagcxCalloc(&(*comm)->c2cSchedule, (*comm)->nclusters));
  int nLocals = (*comm)->nclusters;
  int local = (*comm)->clusterIds[rank];

  int nLocalsPow2 = pow2Up(nLocals);
  uint32_t localRound = 0;
  uint32_t localDelta = 0;
  int round = 0;
  do {
    if ((int)localDelta < nLocals) { // Filter nonsensical local deltas
      int sendLocal = (local + localDelta) % nLocals;
      int recvLocal = (local - localDelta + nLocals) % nLocals;
      (*comm)->c2cSchedule[round].sendCluster = sendLocal;
      (*comm)->c2cSchedule[round].recvCluster = recvLocal;
      round += 1;
    }
    localRound += 1;
    // Quadratic update
    localDelta = (localDelta + localRound) & (nLocalsPow2 - 1);
  } while (localRound != (uint32_t)nLocalsPow2);
  for (int i = 0; i < round; ++i) {
    INFO(FLAGCX_INIT,
         "cluster %d c2cSchedule[%d] sendCluster %d recvCluster %d", local, i,
         (*comm)->c2cSchedule[i].sendCluster,
         (*comm)->c2cSchedule[i].recvCluster);
  }

  // Update comm hasSingleRankHomoComm
  for (int i = 0; i < (*comm)->nclusters; ++i) {
    if ((*comm)->clusterSizes[i] == 1) {
      (*comm)->hasSingleRankHomoComm = 1;
    }
  }
  if ((*comm)->hasSingleRankHomoComm == -1) {
    (*comm)->hasSingleRankHomoComm = 0;
  }
  if ((*comm)->hasSingleRankHomoComm == 1 && useHomoComm(*comm)) {
    // no need to record it for homo comm
    (*comm)->hasSingleRankHomoComm = 0;
  }

  // Tuner init
  bool useTuner = false;
  const char *useTunerEnv = flagcxGetEnv("FLAGCX_USE_TUNER");
  if (useTunerEnv) {
    useTuner = (std::stoi(useTunerEnv) == 1) ? true : false;
  }
  INFO(FLAGCX_INIT, "Flagcx USE_TUNER flag set to %d", useTuner);
  if (useTuner) {
    (*comm)->tuner = &internalTuner;
    (*comm)->tunerInnerComm = NULL;
    (*comm)->isTunningComm = false;
    (*comm)->isTuningWithFlagscale = false;
    (*comm)->isUseSingleTunerComm = false;
    bool isTuningWithFlagscale = false;
    const char *isTuningWithFlagscaleEnv =
        flagcxGetEnv("FLAGCX_TUNING_WITH_FLAGSCALE");
    if (isTuningWithFlagscaleEnv) {
      isTuningWithFlagscale =
          (std::stoi(isTuningWithFlagscaleEnv) == 1) ? true : false;
    }
    (*comm)->isTuningWithFlagscale = isTuningWithFlagscale;

    bool isUseSingleTunerComm = false;
    const char *isUseSingleTunerCommEnv =
        flagcxGetEnv("TUNNING_WITH_SINGLE_COMM");

    if (isUseSingleTunerCommEnv) {
      isUseSingleTunerComm =
          (std::stoi(isUseSingleTunerCommEnv) == 1) ? true : false;
    }
    (*comm)->isUseSingleTunerComm = isUseSingleTunerComm;

    FLAGCXCHECK((*comm)->tuner->init((*comm)->nranks, (*comm)->rank,
                                     flagcxDebugLog, &((*comm)->tunerContext),
                                     state));
    uint32_t nConfigs = 0;
    FLAGCXCHECK(
        (*comm)->tuner->getCandidateNumber((*comm)->tunerContext, &nConfigs));
    if (nConfigs < 1) {
      WARN("Tuner returned 0 candidates, at least 1 is required.");
      return flagcxInternalError;
    }
    (*comm)->homoCommMap.clear();
    (*comm)->homoBestCommMap.clear();
    (*comm)->commMap.clear();

    if (!isUseSingleTunerComm) {
      // Note: The tuner only support homo comm optimization for now
      for (uint32_t i = 0; i < nConfigs; ++i) {
        struct flagcxCommTag tag = {""};
        FLAGCXCHECK(
            (*comm)->tuner->setCandidate((*comm)->tunerContext, i, &tag));
        INFO(FLAGCX_INIT | FLAGCX_TUNING,
             "start to prepare communicator tag=%s(%u/%u)", tag.tag, i,
             nConfigs);

        flagcxInnerComm_t innerComm = NULL;
        FLAGCXCHECK(flagcxHomoCommInit(state, *comm, &innerComm));
        // Insert item into commMap
        (*comm)->commMap[tag] = innerComm;
        // For backward compatible, also assign homo_comm field.
        (*comm)->homoComm = innerComm;
      }
    }

    if (isTuningWithFlagscale) {
      // Create a default communicator based on the default config
      flagcxInnerComm_t innerComm = NULL;
      FLAGCXCHECK(flagcxHomoCommInit(state, *comm, &innerComm));
      // Insert item into homoCommMap
      (*comm)->tunerInnerComm = innerComm;
      // For backward compatible, also assign homoComm field.
      (*comm)->homoComm = innerComm;
    }
  } else {
    (*comm)->tuner = NULL;
    FLAGCXCHECK(flagcxHomoCommInit(state, *comm, &((*comm)->homoComm)));
  }

  if (!useHomoComm(*comm) || useHeteroComm()) {
    flagcxUniqueId heteroCommId = {};
    flagcxResult_t uniqueIdResult = flagcxSuccess;
    if (rank == 0) {
      uniqueIdResult = flagcxHeteroGetUniqueId(&heteroCommId);
    }
    FLAGCXCHECK(
        flagcxCollectUniqueIdResult(state, rank, nranks, uniqueIdResult));
    FLAGCXCHECK(bootstrapCollBroadcast(
        state, rank, nranks, 0, (void *)&heteroCommId, sizeof(heteroCommId)));

    (*comm)->internalBuffersNeedPeerClose = true;
    // call flagcxHeteroCommInitRank
    flagcxResult_t heteroResult = flagcxHeteroCommInitRank(
        &(*comm)->heteroComm, nranks, heteroCommId, rank);
    flagcxResult_t commonInit = heteroResult;
    flagcxResult_t agreement =
        flagcxConvergeBootstrapStatus(*comm, heteroResult, &commonInit);
    if (agreement != flagcxSuccess || commonInit != flagcxSuccess) {
      (*comm)->initRollbackPending = true;
      if ((*comm)->heteroComm != NULL)
        (*comm)->heteroComm->initRollbackPending = true;
      return agreement != flagcxSuccess ? agreement : commonInit;
    }
    (*comm)->heteroComm->ownerComm = *comm;

    // Share ipcTable with heteroComm for intra-node D2D bypass
    (*comm)->heteroComm->ipcTable = (*comm)->ipcTable;
    (*comm)->heteroComm->ipcTableSize = (*comm)->ipcTableCapacity;

    // UniRunner takes precedence over both explicit Host selection and the
    // single-rank fallback. Its subgroups need not match MPI_COMM_WORLD.
    if (!useHeteroComm() && (useHostComm() || (*comm)->hasSingleRankHomoComm)) {
      auto hostResult = flagcxCommInitHost(*comm);
      if (hostResult != flagcxSuccess) {
        // Native owners, including a locally successful host communicator,
        // remain attached for the existing initialization rollback path.
        free(clusterInterRankData);
        free(vendorData);
        return hostResult;
      }
    }
  }

  if ((!useHomoComm(*comm) || useHeteroComm()) && !useHostComm()) {
    // Experimental for multi-nic support
    // Collect nic distance to ranks
    (*comm)->clusterInterRankList.resize((*comm)->nclusters);
    struct flagcxNicDistance *nicDistanceData;
    FLAGCXCHECK(flagcxCalloc(&nicDistanceData, nranks));
    FLAGCXCHECK(flagcxGetNicDistance((*comm)->heteroComm->topoServer, rank,
                                     nicDistanceData + rank));
    FLAGCXCHECK(bootstrapCollAllGather(state, (void *)nicDistanceData,
                                       sizeof(flagcxNicDistance)));
    FLAGCXCHECK(bootstrapCollBarrier(state, rank, nranks, 0));
    for (int i = 0; i < (*comm)->nclusters; ++i) {
      int minDistance = INT_MAX;
      std::unordered_map<int, std::vector<int>> nicDistanceToRanks;
      std::unordered_map<int, std::unordered_set<uint64_t>> nicDistanceToNic;
      for (int j = 0; j < nranks; ++j) {
        if (clusterIdData[j] != i) {
          continue;
        }
        int val = nicDistanceData[j].distance;
        uint64_t netGuid = nicDistanceData[j].netGuid;
        if (nicDistanceToNic[val].find(netGuid) ==
            nicDistanceToNic[val].end()) {
          nicDistanceToRanks[val].push_back(j);
          nicDistanceToNic[val].insert(netGuid);
        }
        minDistance = std::min(minDistance, val);
      }
      (*comm)->clusterInterRankList[i] =
          std::move(nicDistanceToRanks[minDistance]);
    }
    // Set homoInterMyRank, homoInterRootRank and homoInterRanks
    auto &myClusterInterRanks =
        (*comm)->clusterInterRankList[clusterIdData[rank]];
    for (size_t i = 0; i < myClusterInterRanks.size(); ++i) {
      if (rank == myClusterInterRanks[i]) {
        (*comm)->homoInterMyRank = i;
      }
    }
    if ((*comm)->homoInterMyRank != -1) {
      (*comm)->homoInterRootRank = myClusterInterRanks[0];
      (*comm)->homoInterRanks = myClusterInterRanks.size();
    }

    INFO(FLAGCX_INIT,
         "rank = %d, nranks = %d, nclusters = %d, "
         "clusterId = %d, clusterSize = %d, "
         "clusterInterRank = %d, homoRank = %d, "
         "homoRootRank = %d, homoRanks = %d, "
         "homoInterRootRank = %d, homoInterMyRank = %d, "
         "homoInterRanks = %d, hasSingleRankHomoComm = %d, ",
         rank, nranks, (*comm)->nclusters, (*comm)->clusterIds[rank],
         (*comm)->clusterSizes[(*comm)->clusterIds[rank]],
         (*comm)->clusterInterRanks[(*comm)->clusterIds[rank]],
         (*comm)->homoRank, (*comm)->homoRootRank, (*comm)->homoRanks,
         (*comm)->homoInterRootRank, (*comm)->homoInterMyRank,
         (*comm)->homoInterRanks, (*comm)->hasSingleRankHomoComm);

    // Experimental for multi-nic support
    flagcxInnerUniqueId homoInterCommIdStorage = {};
    flagcxInnerUniqueId_t homoInterCommId = &homoInterCommIdStorage;
    // Let homoInterRootRank call underlying GetUniqueId function
    // for initialization of homo inter communicator
    flagcxResult_t uniqueIdResult = flagcxSuccess;
    if (rank == (*comm)->homoInterRootRank) {
      uniqueIdResult =
          cclAdaptors[flagcxCCLAdaptorDevice]->getUniqueId(&homoInterCommId);
    }
    FLAGCXCHECK(
        flagcxCollectUniqueIdResult(state, rank, nranks, uniqueIdResult));

    // Call cclAdaptor->commInitRank
    if ((*comm)->homoInterRootRank != -1) {
      FLAGCXCHECK(bootstrapCollSubgroupBroadcast(
          state, myClusterInterRanks.data(), (*comm)->homoInterMyRank,
          (*comm)->homoInterRanks, 0, (void *)homoInterCommId,
          sizeof(*homoInterCommId)));
      FLAGCXCHECK(cclAdaptors[flagcxCCLAdaptorDevice]->commInitRank(
          &(*comm)->homoInterComm, (*comm)->homoInterRanks, homoInterCommId,
          (*comm)->homoInterMyRank, NULL));
    }
    free(nicDistanceData);
    const char *deviceFuncPathEnv = flagcxGetEnv("FLAGCX_DEVICE_FUNC_PATH");
    if (deviceFuncPathEnv) {
      FLAGCXCHECK(loadKernelSymbol(deviceFuncPathEnv, "deviceAsyncKernel",
                                   &deviceAsyncKernel));
      if (deviceAsyncKernel == NULL) {
        WARN("Failed to load async kernel from %s", deviceFuncPathEnv);
        return flagcxInvalidArgument;
      }
    }
  }

  free(clusterInterRankData);
  free(vendorData);
  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  bool customOp = flagcxCustomOpRequirements(*comm, reqs);
  flagcxResult_t policy = flagcxCommInitPolicy(*comm, customOp);
  if (policy != flagcxSuccess) {
    (*comm)->initRollbackPending = true;
    return policy;
  }
  (*comm)->initRollbackNeedsAgreement = true;
  flagcxResult_t custom =
      customOp ? flagcxDevCommStateInit(*comm, reqs) : flagcxSuccess;
  flagcxResult_t commonCustom = custom;
  flagcxResult_t agreement =
      flagcxConvergeBootstrapStatus(*comm, custom, &commonCustom);
  if (agreement != flagcxSuccess || commonCustom != flagcxSuccess) {
    (*comm)->initRollbackPending = true;
    return agreement != flagcxSuccess ? agreement : commonCustom;
  }

  return flagcxSuccess;
}

flagcxResult_t flagcxCommInitRank(flagcxComm_t *comm, int nranks,
                                  flagcxUniqueId_t commId, int rank) {
  if (nranks < 1 || rank < 0 || rank >= nranks) {
    WARN("Invalid rank requested : %d/%d", rank, nranks);
    return flagcxInvalidArgument;
  }
  if (commId == NULL || comm == NULL) {
    WARN("flagcxCommInitRank: commId or comm is NULL");
    return flagcxInvalidArgument;
  }
  flagcxResult_t result =
      flagcxCommInitRankInternal(comm, nranks, commId, rank);
  if (result != flagcxSuccess && *comm != NULL) {
    // All failed outputs retain a cleanup owner, including errors before
    // finalize policy initialization. Plugin-only rollback stays separate.
    if (!(*comm)->pluginRollbackOnly)
      (*comm)->initRollbackPending = true;
    (*comm)->lastResult = result;
    (*comm)->closing = true;
  }
  return result;
}

static flagcxResult_t flagcxCommPrepareLocalOwners(flagcxComm_t comm) {
  {
    flagcxResult_t cleanupStatus =
        (flagcxProxyTransportReady(comm->heteroComm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }

  {
    flagcxResult_t cleanupStatus = (flagcxCommCloseRetiredDevComms(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (comm->heteroComm != NULL) {
    flagcxResult_t cleanupStatus =
        (globalRegPool.releaseOwner(comm->heteroComm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  return flagcxSuccess;
}

static flagcxResult_t flagcxCommCloseLocalDevMems(flagcxComm_t comm) {
  // Public Windows must have no remaining device views or borrowed IPC
  // references before their local mappings are released. UniRunner-owned
  // views are destroyed later by its own state cleanup.
  // Staged views must outlive the custom-op DevComm.
  const auto *state = comm->devCommState;
  for (flagcxDevMem_t mem = comm->activeDevMems; mem != nullptr;) {
    flagcxDevMem_t next = mem->activeNext;
    if (!mem->runnerOwned && !(state && (mem == state->sendStagedMem ||
                                         mem == state->recvStagedMem))) {
      auto result = flagcxDevMemDestroy(comm, mem);
      if (result != flagcxSuccess)
        return result;
    }
    mem = next;
  }
  return flagcxSuccess;
}

// Never enter a second collective destroy before voting on this owner's
// local cleanup. A peer that already succeeded will skip the retry.
static flagcxResult_t flagcxCommCloseShmemOwners(flagcxComm_t comm) {
  bool drain = comm->closeProgress.shmem == flagcxShmemClose::Drain;
  if (!drain) {
    auto result = flagcxCommCloseLocalDevMems(comm);
    if (result != flagcxSuccess)
      return result;
  } else if (comm->pendingDevCommCleanup) {
    return flagcxDevCommRetryPendingCleanup(comm);
  }

  // An earlier explicit destroy may have released the backend collectively
  // but retained a local cache on just one rank. Drain such handles locally.
  while (auto *owner = comm->activeDevComms) {
    if (!drain && !owner->backendDestroyed)
      break;
    const bool staged =
        comm->devCommState && comm->devCommState->devComm == owner;
    auto result = flagcxDevCommDestroy(comm, owner);
    if (result != flagcxSuccess)
      return result;
    if (staged)
      comm->devCommState->devComm = nullptr;
    drain = false;
  }
  return flagcxSuccess;
}

static flagcxResult_t flagcxCommCloseLocalOwners(flagcxComm_t comm) {
  const auto shmem = comm->closeProgress.shmem;
  if (shmem == flagcxShmemClose::Inactive ||
      shmem == flagcxShmemClose::Prepare) {
    auto result = flagcxCommPrepareLocalOwners(comm);
    if (result != flagcxSuccess)
      return result;
  }
  if (shmem == flagcxShmemClose::Prepare || shmem == flagcxShmemClose::Drain)
    return flagcxCommCloseShmemOwners(comm);

  // A failed create rollback can exist for any Device API backend. Retry it
  // while the outer communicator and its vendor communicator are still live.
  {
    flagcxResult_t cleanupStatus = (flagcxDevCommRetryPendingCleanup(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }

  // Custom-op staged windows are also present in symWindows. Remove their
  // device objects and explicit owners first so the generic live-window drain
  // below cannot free a handle still referenced by devCommState.
  TRACE(FLAGCX_INIT, "flagcxCommFinalize custom-op cleanup begin comm=%p",
        comm);
  if (comm->devCommState != nullptr && comm->devCommState->devComm != nullptr) {
    const flagcxDevComm_t owner = comm->devCommState->devComm;
    while (comm->activeDevComms != owner) {
      if (comm->activeDevComms == nullptr)
        return flagcxInvalidUsage;
      {
        flagcxResult_t cleanupStatus =
            (flagcxDevCommDestroy(comm, comm->activeDevComms));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
    }
  }
  {
    flagcxResult_t cleanupStatus = (flagcxDevCommStateDestroy(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  TRACE(FLAGCX_INIT, "flagcxCommFinalize custom-op cleanup end comm=%p", comm);

  {
    auto result = flagcxCommCloseLocalDevMems(comm);
    if (result != flagcxSuccess)
      return result;
  }
  while (comm->activeDevComms != nullptr) {
    flagcxResult_t cleanupStatus =
        (flagcxDevCommDestroy(comm, comm->activeDevComms));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }

  // Public vendor windows are not part of the symmetric-heap list.
  for (flagcxWindow_t win = comm->publicWindows; win != nullptr;
       win = win->nextOwned) {
    if (win->vendorBase != nullptr) {
      {
        flagcxResult_t cleanupStatus = (flagcxCommWindowDeregisterTracked(
            comm, win, flagcxMemCCL, flagcxSymCleanupLocal));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
    }
  }

  if (comm->heteroComm != nullptr) {
    // Each stage retains ownership on failure so the same rank can retry the
    // call safely after transport shutdown coordination has completed.
    {
      flagcxResult_t cleanupStatus = (flagcxOneSideStagingDeregister(comm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    {
      flagcxResult_t cleanupStatus = (flagcxOneSideSignalDeregister(comm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    {
      flagcxResult_t cleanupStatus = (flagcxSymRetryPendingCleanup(
          comm->heteroComm, flagcxSymCleanupLocal));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    // Applications are allowed to destroy a communicator without explicitly
    // deregistering every window. Release local mappings before the shared MR
    // table and its connections disappear. Each window remains linked if a
    // fallible teardown step fails, so flagcxCommDestroy itself is retryable.
    while (comm->heteroComm != NULL && comm->heteroComm->symWindows != NULL) {
      flagcxWindow_t liveWindow = comm->heteroComm->symWindows->owner;
      if (liveWindow == NULL)
        return flagcxInternalError;
      {
        flagcxResult_t cleanupStatus = (flagcxCommWindowDeregisterTracked(
            comm, liveWindow, flagcxMemCCL, flagcxSymCleanupLocal));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
    }
    {
      flagcxResult_t cleanupStatus =
          (flagcxOneSideDeregister(comm->heteroComm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    {
      flagcxResult_t cleanupStatus = (flagcxSymLsaDestroy(comm->heteroComm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
  }

  return flagcxSuccess;
}

static void flagcxCommAppendNativeOwner(struct flagcxCommNativeOwner *owners,
                                        unsigned int *count,
                                        flagcxInnerComm_t handle, bool host) {
  if (handle == NULL)
    return;
  for (unsigned int i = 0; i < *count; ++i)
    if (owners[i].handle == handle && owners[i].host == host)
      return;
  owners[*count].handle = handle;
  owners[*count].host = host;
  ++*count;
}

static flagcxResult_t flagcxCommCatalogNativeOwners(flagcxComm_t comm) {
  struct flagcxCommNativeOwner *owners;
  size_t capacity;
  unsigned int count = 0;
  if (comm->nativeCatalogReady)
    return flagcxSuccess;
  capacity = 4 + comm->homoCommMap.size() + comm->commMap.size() +
             comm->homoBestCommMap.size();
  FLAGCXCHECK(flagcxCalloc(&owners, capacity));
  if (!comm->homoCommMap.empty())
    for (std::map<TunerCollCategory, flagcxInnerComm_t>::const_iterator it =
             comm->homoCommMap.begin();
         it != comm->homoCommMap.end(); ++it)
      flagcxCommAppendNativeOwner(owners, &count, it->second, false);
  if (!comm->commMap.empty())
    for (std::map<flagcxCommTag, flagcxInnerComm_t>::const_iterator it =
             comm->commMap.begin();
         it != comm->commMap.end(); ++it)
      flagcxCommAppendNativeOwner(owners, &count, it->second, false);
  if (!comm->homoBestCommMap.empty())
    for (std::map<TunerCollCategory, flagcxInnerComm_t>::const_iterator it =
             comm->homoBestCommMap.begin();
         it != comm->homoBestCommMap.end(); ++it)
      flagcxCommAppendNativeOwner(owners, &count, it->second, false);
  flagcxCommAppendNativeOwner(owners, &count, comm->homoComm, false);
  flagcxCommAppendNativeOwner(owners, &count, comm->homoInterComm, false);
  flagcxCommAppendNativeOwner(owners, &count, comm->tunerInnerComm, false);
  flagcxCommAppendNativeOwner(owners, &count, comm->hostComm, true);
  comm->nativeOwners = owners;
  comm->nativeOwnerCount = count;
  comm->nativeCatalogReady = true;
  return flagcxSuccess;
}

// This phase is status-converged before any SDK collective close. Allocation,
// local registration readers and unsupported capabilities cannot strand peers
// inside native Finalize/Destroy while this rank waits at the outer agreement.
static flagcxResult_t flagcxCommPrepareNativeOwners(flagcxComm_t comm) {
  FLAGCXCHECK(flagcxCommCatalogNativeOwners(comm));
  for (unsigned int i = 0; i < comm->nativeOwnerCount; ++i) {
    struct flagcxCommNativeOwner *owner = &comm->nativeOwners[i];
    if (owner->handle == NULL || owner->aborted)
      continue;
    struct flagcxCCLAdaptor *adaptor =
        cclAdaptors[owner->host ? flagcxCCLAdaptorHost
                                : flagcxCCLAdaptorDevice];
    if (!owner->host && comm->abortStarted)
      return flagcxInProgress;
    if (adaptor == NULL || (!owner->host && comm->nativeDestroyFinalize
                                ? adaptor->commDestroy == NULL
                                : adaptor->commFinalize == NULL))
      return flagcxNotSupported;
    if (!owner->registrationsReleased) {
      {
        flagcxResult_t cleanupStatus =
            (globalRegPool.releaseOwner(owner->handle, owner->handle));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
      owner->registrationsReleased = true;
    }
  }
  return flagcxSuccess;
}

static void flagcxCommClearNativeAliases(flagcxComm_t comm,
                                         flagcxInnerComm_t inner);

static flagcxResult_t flagcxCommFinalizeNativeOwners(flagcxComm_t comm) {
  flagcxResult_t result = flagcxSuccess;
  if (!comm->nativeCatalogReady)
    return flagcxInvalidUsage;
  while (comm->nativeFinalizeIndex < comm->nativeOwnerCount) {
    struct flagcxCommNativeOwner *owner =
        &comm->nativeOwners[comm->nativeFinalizeIndex];
    struct flagcxCCLAdaptor *adaptor =
        cclAdaptors[owner->host ? flagcxCCLAdaptorHost
                                : flagcxCCLAdaptorDevice];
    if (owner->handle == NULL || owner->aborted) {
      ++comm->nativeFinalizeIndex;
      continue;
    }
    if (!owner->registrationsReleased)
      return flagcxInvalidUsage;
    if (!owner->host && comm->nativeDestroyFinalize) {
      do {
        result = adaptor->commDestroy(owner->handle);
        if (result != flagcxInProgress ||
            comm->nativeFinalizeIndex + 1 == comm->nativeOwnerCount)
          break;
        if (comm->closeProgress.managed) {
          comm->closeProgress.ownerPending = true;
          return flagcxInProgress;
        }
        sched_yield();
      } while (true);
      FLAGCXCHECKGOTO(result, result, fail);
      if (result == flagcxInProgress)
        goto fail;
      flagcxCommClearNativeAliases(comm, owner->handle);
      owner->handle = NULL;
      ++comm->nativeFinalizeIndex;
      continue;
    }
    if (!adaptor || !adaptor->commFinalize)
      return flagcxNotSupported;
    if (!owner->accepted) {
      FLAGCXCHECKGOTO(adaptor->commFinalize(owner->handle), result, fail);
      // The last owner (host) retries local staging cleanup in commFinalize.
      // No asynchronous SDK operation was accepted for us to poll.
      if (owner->host && result == flagcxInProgress)
        return result;
      owner->accepted = true;
      owner->pending = result == flagcxInProgress;
    }
    if (owner->pending && !adaptor->commGetAsyncError)
      return flagcxNotSupported;
    if (owner->pending) {
      // A pending earlier owner must not return to the outer agreement while
      // peers enter the next collective close. Owner catalogs can differ by
      // rank, so a global rendezvous per local owner is not safe either.
      do {
        flagcxResult_t async = flagcxInProgress;
        result = adaptor->commGetAsyncError(owner->handle, &async);
        if (result == flagcxSuccess)
          result = async;
        if (result != flagcxInProgress ||
            comm->nativeFinalizeIndex + 1 == comm->nativeOwnerCount)
          break;
        if (comm->closeProgress.managed) {
          comm->closeProgress.ownerPending = true;
          return flagcxInProgress;
        }
        sched_yield();
      } while (true);
      FLAGCXCHECKGOTO(result, result, fail);
      if (result == flagcxInProgress)
        goto fail;
      owner->pending = false;
    }
    ++comm->nativeFinalizeIndex;
  }
  return flagcxSuccess;
fail:
  return result;
}

static void flagcxCommClearNativeAliases(flagcxComm_t comm,
                                         flagcxInnerComm_t inner) {
  if (comm->homoComm == inner)
    comm->homoComm = nullptr;
  if (comm->homoInterComm == inner)
    comm->homoInterComm = nullptr;
  if (comm->tunerInnerComm == inner)
    comm->tunerInnerComm = nullptr;
  if (!comm->homoCommMap.empty())
    for (std::map<TunerCollCategory, flagcxInnerComm_t>::iterator it =
             comm->homoCommMap.begin();
         it != comm->homoCommMap.end(); ++it)
      if (it->second == inner)
        it->second = NULL;
  if (!comm->commMap.empty())
    for (std::map<flagcxCommTag, flagcxInnerComm_t>::iterator it =
             comm->commMap.begin();
         it != comm->commMap.end(); ++it)
      if (it->second == inner)
        it->second = NULL;
  if (!comm->homoBestCommMap.empty())
    for (std::map<TunerCollCategory, flagcxInnerComm_t>::iterator it =
             comm->homoBestCommMap.begin();
         it != comm->homoBestCommMap.end(); ++it)
      if (it->second == inner)
        it->second = NULL;
}

flagcxResult_t flagcxDestroyHomoCommOwner(flagcxComm_t comm,
                                          flagcxInnerComm_t inner) {
  if (comm == NULL)
    return flagcxInvalidArgument;
  if (inner == NULL)
    return flagcxSuccess;
  {
    flagcxResult_t cleanupStatus = (globalRegPool.releaseOwner(inner, inner));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  {
    flagcxResult_t cleanupStatus =
        (cclAdaptors[flagcxCCLAdaptorDevice]->commDestroy(inner));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  flagcxCommClearNativeAliases(comm, inner);
  return flagcxSuccess;
}

static flagcxResult_t flagcxCommDestroyNativeOwners(flagcxComm_t comm) {
  for (unsigned int i = 0; i < comm->nativeOwnerCount; ++i) {
    struct flagcxCommNativeOwner *owner = &comm->nativeOwners[i];
    if (owner->handle == NULL)
      continue;
    if (owner->host) {
      {
        flagcxResult_t cleanupStatus =
            (cclAdaptors[flagcxCCLAdaptorHost]->commDestroy(owner->handle));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
      comm->hostComm = NULL;
    } else {
      {
        flagcxResult_t cleanupStatus =
            (flagcxDestroyHomoCommOwner(comm, owner->handle));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
    }
    owner->handle = NULL;
  }
  return flagcxSuccess;
}

// Once closing, the existing collective ring is exclusive to lifecycle
// operations. Forward one contribution per hop, retaining partial I/O on
// both sockets. The lowest failing rank wins, as in bootstrapConvergeStatus.
static flagcxResult_t flagcxCommProgressClose(flagcxComm_t comm,
                                              flagcxResult_t local) {
  struct flagcxCloseProgress *p = &comm->closeProgress;
  if (p->failure != flagcxSuccess)
    return p->failure;
  if (comm->bootstrap->mode != FLAGCX_BOOTSTRAP_COLL || !comm->bootstrap->coll)
    return flagcxInvalidUsage;
  struct bootstrapCollState *ring = comm->bootstrap->coll;
  const int marker = -0x434c4f53;
  const int stage =
      4 * comm->finalizePhase + 2 * comm->initRollbackPending + p->postPending;
  if (!p->active) {
    p->outgoing = {marker, stage, comm->rank, (int)local, p->round};
    p->failedRank = local == flagcxSuccess ? comm->nranks : comm->rank;
    p->result = local;
    p->active = true;
  }

  const int size = sizeof(struct flagcxCloseFrame);
  if (p->sent < size)
    p->failure = flagcxSocketProgress(FLAGCX_SOCKET_SEND, &ring->ringSendSocket,
                                      &p->outgoing, size, &p->sent);
  if (p->failure == flagcxSuccess && p->received < size)
    p->failure = flagcxSocketProgress(FLAGCX_SOCKET_RECV, &ring->ringRecvSocket,
                                      &p->incoming, size, &p->received);
  if (p->failure != flagcxSuccess)
    return p->failure;
  if (p->sent < size || p->received < size)
    return flagcxInProgress;

  const struct flagcxCloseFrame *vote = &p->incoming;
  int expected = comm->rank - p->hop - 1;
  if (expected < 0)
    expected += comm->nranks;
  if (vote->marker != marker || vote->stage != stage ||
      vote->round != p->round || vote->rank != expected || vote->status < 0 ||
      vote->status >= flagcxNumResults) {
    WARN("Invalid close agreement at phase %d on rank %d", comm->finalizePhase,
         comm->rank);
    p->failure = flagcxRemoteError;
    return p->failure;
  }
  if (vote->status != flagcxSuccess && vote->rank < p->failedRank) {
    p->failedRank = vote->rank;
    p->result = (flagcxResult_t)vote->status;
  }
  p->sent = p->received = 0;
  if (++p->hop < comm->nranks - 1) {
    p->outgoing = *vote;
    return flagcxInProgress;
  }
  p->active = false;
  p->hop = 0;
  ++p->round;
  return p->result;
}

enum {
  flagcxRelayCleanupPhase = 1,
  flagcxLocalOwnersPhase = 2,
  flagcxNativeFinalizePhase = 7
};

// A blocking collective under the Torch Core lock needs a common decision
// even when one rank has already completed its local part on a prior retry.
// Use the agreed phase, never the local list of remaining owners.
static bool flagcxCommNeedsCloseDecision(flagcxComm_t comm) {
  const auto &progress = comm->closeProgress;
  return progress.managed && comm->nranks > 1 &&
         (comm->finalizePhase == flagcxNativeFinalizePhase ||
          (comm->finalizePhase == flagcxLocalOwnersPhase &&
           progress.shmem == flagcxShmemClose::Drain));
}

static flagcxResult_t flagcxCommAgreeIpcClose(flagcxComm_t comm,
                                              flagcxResult_t local) {
  const bool needsDecision = flagcxCommNeedsCloseDecision(comm);
  const bool shmem = comm->closeProgress.shmem != flagcxShmemClose::Inactive;
  if (comm->nranks <= 1 ||
      (!comm->internalBuffersNeedPeerClose &&
       !comm->nativeCloseNeedsAgreement && !needsDecision && !shmem))
    return local;
  if (!comm->bootstrap)
    return flagcxInvalidUsage;
  if (comm->closeProgress.managed) {
    auto &progress = comm->closeProgress;
    if (progress.awaitingDecision)
      return flagcxInProgress;
    auto status = flagcxCommProgressClose(comm, local);
    if (comm->finalizePhase == flagcxRelayCleanupPhase &&
        !progress.postPending && !comm->finalizeLocalDone &&
        status == flagcxSuccess)
      progress.relayCleanupAgreed = true;
    // A peer may have sent its vote and then exhausted its local deadline.
    // Complete the ring first, then let Torch arbitrate outside the Core lock.
    if (needsDecision && !progress.postPending && status == flagcxSuccess) {
      progress.awaitingDecision = true;
      return flagcxInProgress;
    }
    return status;
  }
  flagcxResult_t common = local;
  {
    flagcxResult_t cleanupStatus =
        (flagcxConvergeBootstrapStatus(comm, local, &common));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  return common;
}

static flagcxResult_t
flagcxCommQueryActiveAsyncError(flagcxComm_t comm, flagcxResult_t *asyncError);

static flagcxResult_t flagcxCommDrainBarrierResources(flagcxComm_t comm) {
  flagcxResult_t result = flagcxSuccess;
  while (comm->pendingBarrierResources != NULL) {
    struct flagcxBarrierResources *owner = comm->pendingBarrierResources;
    if (owner->buffer != NULL) {
      if (owner->collectivePending) {
        flagcxResult_t async = flagcxInProgress;
        FLAGCXCHECKGOTO(flagcxCommQueryActiveAsyncError(comm, &async), result,
                        exit);
        if (result == flagcxInProgress)
          goto exit;
        FLAGCXCHECKGOTO(async, result, exit);
        if (result == flagcxInProgress)
          goto exit;
        owner->collectivePending = false;
      }
      if (!owner->streamDrained) {
        FLAGCXCHECKGOTO(deviceAdaptor->streamSynchronize(owner->stream), result,
                        exit);
        if (result == flagcxInProgress)
          goto exit;
        owner->streamDrained = true;
        // Cleanup retries must not borrow a completed user stream wrapper.
        owner->stream = NULL;
      }
      FLAGCXCHECKGOTO(flagcxProxyScratchReady(comm->heteroComm), result, exit);
      if (result == flagcxInProgress)
        goto exit;
      FLAGCXCHECKGOTO(deviceAdaptor->deviceFree(owner->buffer, flagcxMemDevice,
                                                owner->stream),
                      result, exit);
      if (result == flagcxInProgress)
        goto exit;
      owner->buffer = NULL;
    }
    comm->pendingBarrierResources = owner->next;
    free(owner);
  }
exit:
  return result;
}

static flagcxResult_t flagcxCommFinalizePhase(flagcxComm_t comm, int phase) {
  switch (phase) {
    case 0: {
      if (comm->hostPendingCopies)
        return flagcxInProgress;
      // The caller may already have released its stream wrapper. Only a
      // recorded event on that stream can confirm the failed copy drained.
      if (comm->hostCopyEvent) {
        if (!comm->hostCopyUncertain) {
          auto status = deviceAdaptor->eventQuery(comm->hostCopyEvent);
          if (status != flagcxSuccess)
            return status;
        }
        auto status = deviceAdaptor->eventDestroy(comm->hostCopyEvent);
        if (status != flagcxSuccess)
          return status;
        comm->hostCopyEvent = nullptr;
      }
      if (comm->hostCopyUncertain || comm->hostCopyStream)
        return flagcxUnhandledDeviceError;
      flagcxResult_t cleanupStatus =
          (flagcxGroupDrainRejected(comm->heteroComm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
      {
        flagcxResult_t cleanupStatus = (flagcxCommDrainBarrierResources(comm));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
      {
        flagcxResult_t cleanupStatus = (flagcxC2cDrainPendingResources(comm));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
      if (comm->heteroComm != NULL && comm->heteroComm->proxyState != NULL) {
        flagcxUniRunnerState *state =
            &comm->heteroComm->proxyState->uniRunnerState;
        if (state->redStream != NULL || state->cpyStream != NULL ||
            state->ipcCommStream != NULL || state->netCommStream != NULL ||
            state->fifo != NULL || state->ipcFifo != NULL) {
          flagcxResult_t cleanupStatus = (cleanupUniRunner(comm));
          FLAGCXCHECK(cleanupStatus);
          if (cleanupStatus == flagcxInProgress)
            return cleanupStatus;
        }
      }
      if (comm->heteroComm) {
        flagcxResult_t cleanupStatus = (flagcxCommQuiesce(comm));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
      {
        flagcxResult_t cleanupStatus =
            (flagcxProxyTransportReady(comm->heteroComm));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
      return flagcxFusedDrainPendingBuffers(comm);
    case flagcxRelayCleanupPhase: {
      flagcxResult_t status =
          comm->heteroComm ? flagcxCommCleanup(comm) : flagcxSuccess;
      comm->closeProgress.relayCleanupAgreed = false;
      return status;
    }
    case flagcxLocalOwnersPhase:
      return flagcxCommCloseLocalOwners(comm);
    case 3:
      return comm->heteroComm
                 ? flagcxHeteroCommCloseRegistrations(comm->heteroComm)
                 : flagcxSuccess;
    case 4:
      if (comm->heteroComm) {
        flagcxResult_t cleanupStatus =
            (flagcxHeteroCommPrepareDestroy(comm->heteroComm));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
      while (comm->activeDevMems) {
        flagcxResult_t cleanupStatus =
            (flagcxDevMemDestroy(comm, comm->activeDevMems));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
      return flagcxSuccess;
    case 5:
      return flagcxCommCleanupIpcTable(comm);
    case 6:
      return flagcxCommPrepareNativeOwners(comm);
    case flagcxNativeFinalizePhase:
      return flagcxCommFinalizeNativeOwners(comm);
    default:
      return flagcxInternalError;
  }
}

static flagcxResult_t flagcxCommRunClosePhases(flagcxComm_t comm, int end) {
  auto &progress = comm->closeProgress;
  while (comm->finalizePhase < end) {
    flagcxResult_t local = flagcxSuccess;
    if (!progress.postPending) {
      if (!progress.ownerPending) {
        if (!progress.active && comm->deviceOrdinalValid)
          local = deviceAdaptor->setDevice(comm->deviceOrdinal);
        flagcxResult_t status = flagcxCommAgreeIpcClose(comm, local);
        if (status != flagcxSuccess)
          return status;
        // Retirement is collective even if local cleanup already succeeded.
        if (comm->finalizePhase == flagcxLocalOwnersPhase &&
            progress.shmem == flagcxShmemClose::Inactive) {
          status = flagcxCommPrepareGdaDestroy(comm);
          if (status != flagcxSuccess)
            return status;
        }
      }
      progress.ownerPending = false;
      if (!comm->finalizeLocalDone) {
        local = flagcxCommFinalizePhase(comm, comm->finalizePhase);
        if (progress.ownerPending)
          return flagcxInProgress;
        comm->finalizeLocalDone = local == flagcxSuccess;
      }
      progress.postPending = true;
    }
    // A partial exchange must resume the frozen post-action vote. A completed
    // round (even a common InProgress) retries from the pre-action agreement.
    flagcxResult_t status = flagcxCommAgreeIpcClose(comm, local);
    progress.postPending = progress.active;
    if (status != flagcxSuccess)
      return status;
    // Only inspect the remaining owners after unanimous success. On a
    // failed vote finalizeLocalDone keeps successful ranks at this owner.
    if (comm->finalizePhase == flagcxLocalOwnersPhase &&
        (progress.shmem == flagcxShmemClose::Prepare ||
         progress.shmem == flagcxShmemClose::Drain)) {
      progress.shmem = comm->pendingDevCommCleanup || comm->activeDevComms
                           ? flagcxShmemClose::Drain
                           : flagcxShmemClose::Finish;
    } else {
      if (comm->finalizePhase == flagcxLocalOwnersPhase)
        progress.shmem = flagcxShmemClose::Inactive;
      ++comm->finalizePhase;
    }
    comm->finalizeLocalDone = false;
    // Yield only after the complete vote. A rank that has voted to enter
    // a collective phase must finish it even if its local budget expired.
    if (progress.managed && comm->finalizePhase < end)
      return flagcxInProgress;
  }
  return flagcxSuccess;
}

static flagcxResult_t flagcxCommFinalizeInternal(flagcxComm_t comm) {
  if (comm->finalized)
    return flagcxSuccess;
  if (flagcxGroupIsOpen())
    return flagcxInvalidUsage;
  __atomic_store_n(&comm->closing, true, __ATOMIC_RELEASE);
  comm->ipcClosingImports = true;
  // All user streams/kernels must already be complete. Only internal
  // producers and owned mappings are drained here; no tail events are added.
  flagcxResult_t status = flagcxCommRunClosePhases(comm, 8);
  if (status != flagcxSuccess)
    return status;
  comm->internalImportsConfirmed = true;
  if (comm->heteroComm)
    comm->heteroComm->importsClosedConfirmed = true;
  __atomic_store_n(&comm->finalized, true, __ATOMIC_RELEASE);
  return flagcxSuccess;
}

flagcxResult_t flagcxCommFinalize(flagcxComm_t comm) {
  if (comm == NULL || comm->initRollbackPending || comm->pluginRollbackOnly)
    return flagcxInvalidUsage;
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  int expected = 0;
  if (!__atomic_compare_exchange_n(&comm->lifecycleRunning, &expected, 1, false,
                                   __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
    return flagcxInProgress;
  flagcxResult_t result = flagcxCommFinalizeInternal(comm);
  comm->lastResult = result;
  __atomic_store_n(&comm->lifecycleRunning, 0, __ATOMIC_RELEASE);
  return result;
}

static flagcxResult_t flagcxCommDestroyResources(flagcxComm_t comm) {
  if (comm->destroyPhase == 0) {
    if (comm->deviceOrdinalValid) {
      flagcxResult_t cleanupStatus =
          (deviceAdaptor->setDevice(comm->deviceOrdinal));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    {
      flagcxResult_t cleanupStatus = (flagcxCommFreeInternalBuffers(comm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    {
      flagcxResult_t cleanupStatus = (flagcxCommDestroyNativeOwners(comm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    if (comm->heteroComm) {
      {
        flagcxResult_t cleanupStatus =
            (flagcxHeteroCommDestroy(comm->heteroComm));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
      comm->heteroComm = nullptr;
    }
    if (comm->bootstrap) {
      {
        flagcxResult_t cleanupStatus = (bootstrapClose(comm->bootstrap));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
      comm->bootstrap = nullptr;
    }
    if (comm->tuner && comm->tunerContext) {
      {
        flagcxResult_t cleanupStatus =
            (comm->tuner->destroy(comm->tunerContext));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
      comm->tunerContext = nullptr;
    }
    comm->destroyPhase = 1;
  }
  {
    flagcxResult_t cleanupStatus = (flagcxCommReleasePluginRefs(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  return flagcxSuccess;
}

static flagcxResult_t flagcxCommRollbackInit(flagcxComm_t comm) {
  if (!comm->initRollbackNeedsAgreement) {
    // Optional Device API allocation starts only after the agreement boundary.
    // Never grant local permission if an unexpected exporter is already owned.
    if (comm->internalBuffers != NULL || comm->activeDevMems != NULL ||
        comm->activeDevComms != NULL)
      return flagcxInvalidUsage;
    {
      flagcxResult_t cleanupStatus =
          (flagcxHeteroCommRollbackInit(&comm->heteroComm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    comm->internalImportsConfirmed = true;
    FLAGCXCHECK(flagcxCommCatalogNativeOwners(comm));
    return flagcxSuccess;
  }
  comm->ipcClosingImports = true;
  flagcxResult_t status = flagcxCommRunClosePhases(comm, 6);
  if (status != flagcxSuccess)
    return status;
  comm->internalImportsConfirmed = true;
  if (comm->heteroComm != NULL)
    comm->heteroComm->importsClosedConfirmed = true;
  FLAGCXCHECK(flagcxCommCatalogNativeOwners(comm));
  return flagcxSuccess;
}

static flagcxResult_t flagcxCommDestroyImpl(flagcxComm_t comm,
                                            struct flagcxCloseStepInfo *step) {
  if (comm == NULL)
    return flagcxInvalidArgument;
  if (comm->pluginRollbackOnly) {
    {
      flagcxResult_t cleanupStatus = (flagcxCommReleasePluginRefs(comm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    free(comm);
    return flagcxSuccess;
  }
  if (!comm->initRollbackPending) {
    FLAGCXCHECK(flagcxEnsureCommReady(comm));
  }
  int expected = 0;
  if (!__atomic_compare_exchange_n(&comm->lifecycleRunning, &expected, 1, false,
                                   __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
    return flagcxInProgress;
  // Keep the selected protocol across retries, including async status polls.
  const int phase = comm->finalizePhase;
  auto &ring = comm->closeProgress;
  const auto round = ring.round;
  const int hop = ring.hop, sent = ring.sent, received = ring.received;
  const bool postPending = ring.postPending;
  if (step) {
    ring.managed = true;
    if (ring.awaitingDecision && step->phase == phase &&
        step->round + 1 == round &&
        (step->gate == flagcxCloseCommit || step->gate == flagcxCloseCancel)) {
      // A cancelled vote consumed its whole round. Start a fresh pre-vote.
      // A committed vote resumes at the owner without voting twice.
      ring.awaitingDecision = false;
      ring.ownerPending = step->gate == flagcxCloseCommit;
    }
    *step = {};
  }
  flagcxResult_t result = comm->initRollbackPending
                              ? flagcxCommRollbackInit(comm)
                              : flagcxCommFinalizeInternal(comm);
  if (result == flagcxSuccess)
    result = flagcxCommDestroyResources(comm);
  if (result != flagcxSuccess) {
    // Snapshot under lifecycleRunning, before another closer can resume.
    const struct flagcxCloseProgress *progress = &comm->closeProgress;
    // A full hop resets both offsets. A completed vote also resets the hop.
    if (step && result == flagcxInProgress) {
      step->advanced = comm->finalizePhase != phase || ring.round != round ||
                       ring.hop != hop || ring.sent != sent ||
                       ring.received != received ||
                       ring.postPending != postPending;
      if (flagcxCommNeedsCloseDecision(comm) && !ring.postPending) {
        step->phase = comm->finalizePhase;
        // Completing the last ring hop increments round before we yield.
        step->round = ring.awaitingDecision ? ring.round - 1 : ring.round;
        if (ring.awaitingDecision)
          step->gate = flagcxCloseReady;
        else if (ring.active)
          step->gate = flagcxCloseVoting;
        else if (ring.ownerPending &&
                 comm->finalizePhase == flagcxNativeFinalizePhase) {
          // A peer can already be inside the next device collective. A
          // trailing Host owner only drains local staging, so polling the
          // last device owner can still yield to the caller's deadline.
          for (unsigned int i = comm->nativeFinalizeIndex + 1;
               i < comm->nativeOwnerCount; ++i) {
            const auto &owner = comm->nativeOwners[i];
            if (owner.handle && !owner.host && !owner.aborted) {
              step->gate = flagcxCloseFinishing;
              break;
            }
          }
        }
      }
    }
    if (step && progress->failure != flagcxSuccess) {
      *step = {progress->failure,     comm->rank,      comm->finalizePhase,
               progress->postPending, progress->round, false,
               flagcxCloseIdle};
      WARN("Close agreement failed on comm %p rank %d phase %d (%s), "
           "round %llu, error %d",
           (void *)comm, step->rank, step->phase,
           step->afterLocal ? "after" : "before",
           (unsigned long long)step->round, (int)step->error);
    }
    comm->lastResult = result;
    __atomic_store_n(&comm->lifecycleRunning, 0, __ATOMIC_RELEASE);
    return result;
  }
  while (comm->publicWindows) {
    flagcxWindow_t win = comm->publicWindows;
    comm->publicWindows = win->nextOwned;
    free(win);
  }
  if (comm->ipcTable != comm->ipcTableInline)
    free(comm->ipcTable);
  free(comm->clusterIds);
  free(comm->clusterSizes);
  free(comm->globalRank2HomoRank);
  free(comm->localRankToRank);
  free(comm->c2cSchedule);
  free(comm->clusterInterRanks);
  free(comm->nativeOwners);
  comm->homoCommMap.clear();
  comm->commMap.clear();
  comm->homoBestCommMap.clear();
  std::vector<std::vector<int>>().swap(comm->clusterInterRankList);
  std::vector<flagcxVendorType>().swap(comm->clusterVendorMap);
  free(comm);
  return flagcxSuccess;
}

flagcxResult_t flagcxCommDestroy(flagcxComm_t comm) {
  return flagcxCommDestroyImpl(comm, NULL);
}

flagcxResult_t flagcxCommDestroyStep(flagcxComm_t comm,
                                     struct flagcxCloseStepInfo *step) {
  if (!step)
    return flagcxInvalidArgument;
  return flagcxCommDestroyImpl(comm, step);
}

flagcxResult_t flagcxCommAbort(flagcxComm_t comm) {
  if (comm == NULL)
    return flagcxInvalidArgument;
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (comm->initRollbackPending || comm->pluginRollbackOnly)
    return flagcxInvalidUsage;
  bool gdaAborted = false;
  flagcxDevComm_t gda = comm->devNetCommHandle != nullptr
                            ? comm->devNetCommHandle
                            : comm->pendingDevCommCleanup;
  if (gda != nullptr && gda->gdaHostOwner != nullptr) {
    FLAGCXCHECK(devNetAdaptor.abortComm(gda));
    gdaAborted = true;
  }
  // GDA cancellation must reach device waits without consuming native owners.
  // Other heterogeneous Abort paths retain their existing unsupported result.
  if (!useHomoComm(comm) || comm->heteroComm != nullptr)
    return gdaAborted ? flagcxSuccess : flagcxNotSupported;
  if (gdaAborted && comm->homoComm == nullptr)
    return flagcxSuccess;
  int expected = 0;
  if (!__atomic_compare_exchange_n(&comm->lifecycleRunning, &expected, 1, false,
                                   __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
    return flagcxInProgress;
  flagcxResult_t result = flagcxSuccess;
  bool wasClosing = comm->closing;
  bool hadNativeCatalog = comm->nativeCatalogReady;
  unsigned int wasAbortIndex = comm->abortIndex;
  comm->closing = true;
  FLAGCXCHECKGOTO(flagcxCommCatalogNativeOwners(comm), result, exit);
  while (comm->abortIndex < comm->nativeOwnerCount) {
    struct flagcxCommNativeOwner *owner = &comm->nativeOwners[comm->abortIndex];
    if (!owner->host && owner->handle != NULL && !owner->aborted) {
      struct flagcxCCLAdaptor *adaptor = cclAdaptors[flagcxCCLAdaptorDevice];
      result = adaptor->commAbort ? adaptor->commAbort(owner->handle)
                                  : flagcxNotSupported;
      if (result != flagcxNotSupported)
        comm->abortStarted = true;
      if (result != flagcxSuccess)
        goto exit;
      owner->aborted = true;
      comm->abortStarted = true;
    }
    ++comm->abortIndex;
  }
  // Abort is local. SHMEM close still requires peer agreement even after the
  // last local device communicator has been released.
  if (!comm->internalImportsConfirmed && comm->nranks > 1 &&
      (comm->internalBuffersNeedPeerClose || comm->nativeCloseNeedsAgreement ||
       comm->hostComm != NULL ||
       comm->closeProgress.shmem != flagcxShmemClose::Inactive))
    result = flagcxInProgress;
exit:
  if (result == flagcxNotSupported && !comm->abortStarted) {
    comm->closing = wasClosing;
    // A pending Finalize owns its catalog and accepted SDK-close progress.
    // Discard only a catalog created by this unsupported Abort attempt.
    if (!hadNativeCatalog) {
      free(comm->nativeOwners);
      comm->nativeOwners = NULL;
      comm->nativeOwnerCount = comm->nativeFinalizeIndex = 0;
      comm->nativeCatalogReady = false;
    }
    comm->abortIndex = wasAbortIndex;
  }
  comm->lastResult = result;
  __atomic_store_n(&comm->lifecycleRunning, 0, __ATOMIC_RELEASE);
  if (result != flagcxSuccess)
    return result;
  return flagcxCommDestroy(comm);
}

flagcxResult_t flagcxCommResume(flagcxComm_t comm) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  FLAGCXCHECK(cclAdaptors[flagcxCCLAdaptorDevice]->commResume(comm->homoComm));
  if (!useHomoComm(comm)) {
    // TODO: to be implemented.
    return flagcxNotSupported;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxCommSuspend(flagcxComm_t comm) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  FLAGCXCHECK(cclAdaptors[flagcxCCLAdaptorDevice]->commSuspend(comm->homoComm));
  if (!useHomoComm(comm)) {
    // TODO: to be implemented.
    return flagcxNotSupported;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxCommCount(const flagcxComm_t comm, int *count) {
  if (comm == NULL || count == NULL)
    return flagcxInvalidArgument;
  if (comm->closing) {
    *count = comm->nranks;
    return flagcxSuccess;
  }
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (useHomoComm(comm)) {
    return cclAdaptors[flagcxCCLAdaptorDevice]->commCount(comm->homoComm,
                                                          count);
  }
  return flagcxHeteroCommCount(comm->heteroComm, count);
}

flagcxResult_t flagcxCommGetDeviceNumber(const flagcxComm_t comm, int *device) {
  if (comm == NULL || device == NULL)
    return flagcxInvalidArgument;
  if (comm->deviceOrdinalValid) {
    *device = comm->deviceOrdinal;
    return flagcxSuccess;
  }
  if (comm->closing)
    return flagcxInvalidUsage;
  return cclAdaptors[flagcxCCLAdaptorDevice]->commGetDeviceNumber(
      comm->homoComm, device);
}

flagcxResult_t flagcxCommUserRank(const flagcxComm_t comm, int *rank) {
  if (comm == NULL || rank == NULL)
    return flagcxInvalidArgument;
  if (comm->closing) {
    *rank = comm->rank;
    return flagcxSuccess;
  }
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (useHomoComm(comm)) {
    return cclAdaptors[flagcxCCLAdaptorDevice]->commUserRank(comm->homoComm,
                                                             rank);
  }
  return flagcxHeteroCommUserRank(comm->heteroComm, rank);
}

flagcxResult_t flagcxCommFifoBuffer(const flagcxComm_t comm, int contextId,
                                    void **buffer) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));

  if (buffer == nullptr) {
    return flagcxInvalidArgument;
  }

  if (contextId < 0 || contextId >= FLAGCX_DEVICE_CTA_COUNT) {
    return flagcxInvalidArgument;
  }

  // FIFO buffers are only available on hetero communicators
  if (useHomoComm(comm) && !useHeteroComm()) {
    return flagcxNotSupported;
  }

  if (comm->heteroComm == nullptr) {
    return flagcxNotSupported;
  }

  if (comm->heteroComm->fifoBuffers[contextId] == nullptr) {
    return flagcxInvalidUsage;
  }

  *buffer = comm->heteroComm->fifoBuffers[contextId];
  return flagcxSuccess;
}

static flagcxResult_t
flagcxCommQueryActiveAsyncError(flagcxComm_t comm, flagcxResult_t *asyncError) {
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  flagcxDevComm_t gda = comm->devNetCommHandle != nullptr
                            ? comm->devNetCommHandle
                            : comm->pendingDevCommCleanup;
  if (gda != nullptr && gda->gdaHostOwner != nullptr) {
    flagcxResult_t gdaError = devNetAdaptor.pollError(gda);
    if (gdaError != flagcxSuccess) {
      *asyncError = gdaError;
      return flagcxSuccess;
    }
    // An exclusively GDA communicator can have no vendor/proxy state.
    if (comm->homoComm == nullptr && comm->heteroComm == nullptr) {
      *asyncError = flagcxSuccess;
      return flagcxSuccess;
    }
  }

  auto *adaptor = cclAdaptors[flagcxCCLAdaptorDevice];
  auto query = adaptor ? adaptor->commGetAsyncError : nullptr;
  if (!comm->heteroComm || (useHomoComm(comm) && !useHeteroComm())) {
    if (!useHomoComm(comm) || !query)
      return flagcxNotSupported;
    return query(comm->homoComm, asyncError);
  }

  bool unsupported = false;
  flagcxResult_t result = flagcxSuccess;
  // Pending work on one transport must not hide another transport's error.
  auto observe = [&](flagcxResult_t status) {
    if (result == flagcxSuccess ||
        (result == flagcxInProgress && status != flagcxSuccess))
      result = status;
  };
  flagcxInnerComm_t handles[] = {
      comm->homoComm,
      comm->homoInterComm != comm->homoComm ? comm->homoInterComm : nullptr};
  for (auto handle : handles) {
    if (!handle)
      continue;
    flagcxResult_t status = flagcxSuccess;
    const auto rc = query ? query(handle, &status) : flagcxNotSupported;
    // Still check the remaining handles and the proxy for errors.
    if (rc == flagcxNotSupported) {
      unsupported = true;
      continue;
    }
    if (rc != flagcxSuccess && rc != flagcxInProgress)
      return rc;
    // A pending query need not have written its output.
    observe(rc == flagcxInProgress ? rc : status);
    if (result != flagcxSuccess && result != flagcxInProgress)
      break;
  }
  if (auto *proxy = comm->heteroComm->proxyState) {
    observe(__atomic_load_n(&proxy->asyncResult, __ATOMIC_ACQUIRE));
    observe(
        __atomic_load_n(&proxy->kernelState.terminalResult, __ATOMIC_ACQUIRE));
  }
  if (auto *rma = comm->heteroComm->rmaProxy)
    observe(__atomic_load_n(&rma->rmaError, __ATOMIC_ACQUIRE) != 0
                ? flagcxInternalError
                : flagcxSuccess);
  // A healthy proxy alone cannot confirm a pending device submission.
  if (unsupported && result == flagcxSuccess)
    return flagcxNotSupported;
  *asyncError = result;
  return flagcxSuccess;
}

flagcxResult_t flagcxCommGetAsyncError(flagcxComm_t comm,
                                       flagcxResult_t *asyncError) {
  if (comm == NULL || asyncError == nullptr)
    return flagcxInvalidArgument;
  if (comm->closing || comm->initRollbackPending || comm->pluginRollbackOnly) {
    // NCCL callers finalize once, then poll this entry for completion. Resume
    // only a pending Finalize; errors, Abort and init rollback keep their
    // explicit retry paths and must not query retired native handles.
    if (!comm->initRollbackPending && !comm->pluginRollbackOnly &&
        !comm->abortStarted && !comm->finalized &&
        comm->lastResult == flagcxInProgress) {
      *asyncError = flagcxCommFinalize(comm);
      return flagcxSuccess;
    }
    *asyncError = comm->lastResult;
    return flagcxSuccess;
  }

  return flagcxCommQueryActiveAsyncError(comm, asyncError);
}

static flagcxResult_t
flagcxBarrierSubmit(flagcxComm_t comm, struct flagcxBarrierResources *owner) {
  flagcxResult_t result = flagcxSuccess;
  FLAGCXCHECKGOTO(deviceAdaptor->deviceMalloc(&owner->buffer, comm->nranks,
                                              flagcxMemDevice, owner->stream),
                  result, exit);
  if (result == flagcxInProgress)
    goto exit;
  if (owner->buffer == NULL) {
    result = flagcxSystemError;
    goto exit;
  }
  FLAGCXCHECKGOTO(deviceAdaptor->deviceMemset(owner->buffer, 0, comm->nranks,
                                              flagcxMemDevice, owner->stream),
                  result, exit);
  if (result == flagcxInProgress)
    goto exit;
  FLAGCXCHECKGOTO(flagcxAllReduce(owner->buffer, owner->buffer, comm->nranks,
                                  flagcxChar, flagcxMax, comm, owner->stream),
                  result, exit);
  owner->collectivePending = result == flagcxInProgress;
exit:
  return result;
}

flagcxResult_t flagcxBarrier(flagcxComm_t comm, flagcxStream_t stream) {
  flagcxResult_t result = flagcxSuccess, cleanup = flagcxSuccess;
  struct flagcxBarrierResources *owner = NULL;
  FLAGCXCHECKGOTO(flagcxCommCheckSubmission(comm), result, exit);
  FLAGCXCHECKGOTO(flagcxEnsureCommReady(comm), result, exit);
  if (flagcxGroupIsOpen()) {
    result = flagcxInvalidUsage;
    goto exit;
  }
  FLAGCXCHECKGOTO(flagcxCommDrainBarrierResources(comm), result, exit);
  if (result == flagcxInProgress)
    goto exit;
  FLAGCXCHECKGOTO(flagcxCalloc(&owner, 1), result, exit);
  owner->stream = stream;
  owner->next = comm->pendingBarrierResources;
  comm->pendingBarrierResources = owner;
  FLAGCXCHECKGOTO(flagcxBarrierSubmit(comm, owner), result, exit);
exit:
  if (owner != NULL) {
    cleanup = flagcxCommDrainBarrierResources(comm);
    if (result == flagcxSuccess)
      result = cleanup;
  }
  return result;
}

flagcxResult_t flagcxReduce(const void *sendbuff, void *recvbuff, size_t count,
                            flagcxDataType_t datatype, flagcxRedOp_t op,
                            int root, flagcxComm_t comm,
                            flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (useHeteroComm()) {
    return flagcxRunners[flagcxUniRunner]->reduce(
        sendbuff, recvbuff, count, datatype, op, root, comm, stream);
  } else if (useHomoComm(comm)) {
    return flagcxRunners[flagcxHomoRunner]->reduce(
        sendbuff, recvbuff, count, datatype, op, root, comm, stream);
  } else if (useHostComm() || comm->hasSingleRankHomoComm) {
    // c2c validation
    if (comm->hasSingleRankHomoComm) {
      WARN("Host comm is required to perform C2C reduce op when "
           "comm->hasSingleRankHomoComm is True");
    }
    return flagcxRunners[flagcxHostRunner]->reduce(
        sendbuff, recvbuff, count, datatype, op, root, comm, stream);
  } else {
    return flagcxRunners[flagcxHybridRunner]->reduce(
        sendbuff, recvbuff, count, datatype, op, root, comm, stream);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxGather(const void *sendbuff, void *recvbuff, size_t count,
                            flagcxDataType_t datatype, int root,
                            flagcxComm_t comm, flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (useHeteroComm()) {
    return flagcxRunners[flagcxUniRunner]->gather(sendbuff, recvbuff, count,
                                                  datatype, root, comm, stream);
  } else if (useHomoComm(comm)) {
    return flagcxRunners[flagcxHomoRunner]->gather(
        sendbuff, recvbuff, count, datatype, root, comm, stream);
  } else if (useHostComm() || comm->hasSingleRankHomoComm) {
    // c2c validation
    if (comm->hasSingleRankHomoComm) {
      WARN("Host comm is required to perform C2C gather op when "
           "comm->hasSingleRankHomoComm is True");
    }
    return flagcxRunners[flagcxHostRunner]->gather(
        sendbuff, recvbuff, count, datatype, root, comm, stream);
  } else {
    return flagcxRunners[flagcxHybridRunner]->gather(
        sendbuff, recvbuff, count, datatype, root, comm, stream);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxScatter(const void *sendbuff, void *recvbuff, size_t count,
                             flagcxDataType_t datatype, int root,
                             flagcxComm_t comm, flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (useHeteroComm()) {
    return flagcxRunners[flagcxUniRunner]->scatter(
        sendbuff, recvbuff, count, datatype, root, comm, stream);
  } else if (useHomoComm(comm)) {
    return flagcxRunners[flagcxHomoRunner]->scatter(
        sendbuff, recvbuff, count, datatype, root, comm, stream);
  } else if (useHostComm() || comm->hasSingleRankHomoComm) {
    // c2c validation
    if (comm->hasSingleRankHomoComm) {
      WARN("Host comm is required to perform C2C scatter op when "
           "comm->hasSingleRankHomoComm is True");
    }
    return flagcxRunners[flagcxHostRunner]->scatter(
        sendbuff, recvbuff, count, datatype, root, comm, stream);
  } else {
    return flagcxRunners[flagcxHybridRunner]->scatter(
        sendbuff, recvbuff, count, datatype, root, comm, stream);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxBroadcast(const void *sendbuff, void *recvbuff,
                               size_t count, flagcxDataType_t datatype,
                               int root, flagcxComm_t comm,
                               flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (useHeteroComm()) {
    return flagcxRunners[flagcxUniRunner]->broadcast(
        sendbuff, recvbuff, count, datatype, root, comm, stream);
  } else if (useHomoComm(comm)) {
    return flagcxRunners[flagcxHomoRunner]->broadcast(
        sendbuff, recvbuff, count, datatype, root, comm, stream);
  } else if (useHostComm() || comm->hasSingleRankHomoComm) {
    // c2c validation
    if (comm->hasSingleRankHomoComm) {
      WARN("Host comm is required to perform C2C broadcast op when "
           "comm->hasSingleRankHomoComm is True");
    }
    return flagcxRunners[flagcxHostRunner]->broadcast(
        sendbuff, recvbuff, count, datatype, root, comm, stream);
  } else {
    return flagcxRunners[flagcxHybridRunner]->broadcast(
        sendbuff, recvbuff, count, datatype, root, comm, stream);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxAllReduce(const void *sendbuff, void *recvbuff,
                               size_t count, flagcxDataType_t datatype,
                               flagcxRedOp_t op, flagcxComm_t comm,
                               flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));

  // Try custom allreduce if registered
  if (comm->devCommState != NULL &&
      comm->devCommState->customAllReduce != NULL &&
      comm->localRanks == comm->nranks) {
    auto *state = comm->devCommState;
    size_t size = count * getFlagcxDataTypeSize(datatype);
    if (size <= state->stagedBuffSize) {
      flagcxResult_t res = state->customAllReduce(sendbuff, recvbuff, count,
                                                  datatype, op, comm, stream);
      if (res == flagcxSuccess) {
        return flagcxSuccess;
      }
      if (res != flagcxNotSupported) {
        return res;
      }
    }
    // size >= stagedBuffSize or flagcxNotSupported: fallback to standard path
  }

  if (useHeteroComm()) {
    return flagcxRunners[flagcxUniRunner]->allReduce(
        sendbuff, recvbuff, count, datatype, op, comm, stream);
  } else if (useHomoComm(comm)) {
    return flagcxRunners[flagcxHomoRunner]->allReduce(
        sendbuff, recvbuff, count, datatype, op, comm, stream);
  } else if (useHostComm() || comm->hasSingleRankHomoComm) {
    // c2c validation
    if (comm->hasSingleRankHomoComm) {
      WARN("Host comm is required to perform C2C allreduce op when "
           "comm->hasSingleRankHomoComm is True");
    }
    return flagcxRunners[flagcxHostRunner]->allReduce(
        sendbuff, recvbuff, count, datatype, op, comm, stream);
  } else {
    return flagcxRunners[flagcxHybridRunner]->allReduce(
        sendbuff, recvbuff, count, datatype, op, comm, stream);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxReduceScatter(const void *sendbuff, void *recvbuff,
                                   size_t recvcount, flagcxDataType_t datatype,
                                   flagcxRedOp_t op, flagcxComm_t comm,
                                   flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (useHeteroComm()) {
    return flagcxRunners[flagcxUniRunner]->reduceScatter(
        sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
  } else if (useHomoComm(comm)) {
    return flagcxRunners[flagcxHomoRunner]->reduceScatter(
        sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
  } else if (useHostComm() || comm->hasSingleRankHomoComm) {
    // c2c validation
    if (comm->hasSingleRankHomoComm) {
      WARN("Host comm is required to perform C2C reducescatter op when "
           "comm->hasSingleRankHomoComm is True");
    }
    return flagcxRunners[flagcxHostRunner]->reduceScatter(
        sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
  } else {
    return flagcxRunners[flagcxHybridRunner]->reduceScatter(
        sendbuff, recvbuff, recvcount, datatype, op, comm, stream);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxAllGather(const void *sendbuff, void *recvbuff,
                               size_t sendcount, flagcxDataType_t datatype,
                               flagcxComm_t comm, flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (useHeteroComm()) {
    return flagcxRunners[flagcxUniRunner]->allGather(
        sendbuff, recvbuff, sendcount, datatype, comm, stream);
  } else if (useHomoComm(comm)) {
    return flagcxRunners[flagcxHomoRunner]->allGather(
        sendbuff, recvbuff, sendcount, datatype, comm, stream);
  } else if (useHostComm()) {
    return flagcxRunners[flagcxHostRunner]->allGather(
        sendbuff, recvbuff, sendcount, datatype, comm, stream);
  } else {
    return flagcxRunners[flagcxHybridRunner]->allGather(
        sendbuff, recvbuff, sendcount, datatype, comm, stream);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxAlltoAll(const void *sendbuff, void *recvbuff,
                              size_t count, flagcxDataType_t datatype,
                              flagcxComm_t comm, flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (useHeteroComm()) {
    return flagcxRunners[flagcxUniRunner]->alltoAll(sendbuff, recvbuff, count,
                                                    datatype, comm, stream);
  } else if (useHomoComm(comm)) {
    return flagcxRunners[flagcxHomoRunner]->alltoAll(sendbuff, recvbuff, count,
                                                     datatype, comm, stream);
  } else if (useHostComm()) {
    return flagcxRunners[flagcxHostRunner]->alltoAll(sendbuff, recvbuff, count,
                                                     datatype, comm, stream);
  } else {
    return flagcxRunners[flagcxHybridRunner]->alltoAll(
        sendbuff, recvbuff, count, datatype, comm, stream);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxAlltoAllv(const void *sendbuff, size_t *sendcounts,
                               size_t *sdispls, void *recvbuff,
                               size_t *recvcounts, size_t *rdispls,
                               flagcxDataType_t datatype, flagcxComm_t comm,
                               flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));

  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (useHeteroComm()) {
    return flagcxRunners[flagcxUniRunner]->alltoAllv(
        sendbuff, sendcounts, sdispls, recvbuff, recvcounts, rdispls, datatype,
        comm, stream);
  } else if (useHomoComm(comm)) {
    return flagcxRunners[flagcxHomoRunner]->alltoAllv(
        sendbuff, sendcounts, sdispls, recvbuff, recvcounts, rdispls, datatype,
        comm, stream);
  } else if (useHostComm()) {
    return flagcxRunners[flagcxHostRunner]->alltoAllv(
        sendbuff, sendcounts, sdispls, recvbuff, recvcounts, rdispls, datatype,
        comm, stream);
  } else {
    return flagcxRunners[flagcxHybridRunner]->alltoAllv(
        sendbuff, sendcounts, sdispls, recvbuff, recvcounts, rdispls, datatype,
        comm, stream);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxSend(const void *sendbuff, size_t count,
                          flagcxDataType_t datatype, int peer,
                          flagcxComm_t comm, flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (useHeteroComm()) {
    return flagcxRunners[flagcxUniRunner]->send(sendbuff, count, datatype, peer,
                                                comm, stream);
  } else if (useHomoComm(comm)) {
    return flagcxRunners[flagcxHomoRunner]->send(sendbuff, count, datatype,
                                                 peer, comm, stream);
  } else if (useHostComm()) {
    return flagcxRunners[flagcxHostRunner]->send(sendbuff, count, datatype,
                                                 peer, comm, stream);
  } else {
    return flagcxRunners[flagcxHybridRunner]->send(sendbuff, count, datatype,
                                                   peer, comm, stream);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxRecv(void *recvbuff, size_t count,
                          flagcxDataType_t datatype, int peer,
                          flagcxComm_t comm, flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  FLAGCXCHECK(flagcxEnsureCommReady(comm));
  if (useHeteroComm()) {
    return flagcxRunners[flagcxUniRunner]->recv(recvbuff, count, datatype, peer,
                                                comm, stream);
  } else if (useHomoComm(comm)) {
    return flagcxRunners[flagcxHomoRunner]->recv(recvbuff, count, datatype,
                                                 peer, comm, stream);
  } else if (useHostComm()) {
    return flagcxRunners[flagcxHostRunner]->recv(recvbuff, count, datatype,
                                                 peer, comm, stream);
  } else {
    return flagcxRunners[flagcxHybridRunner]->recv(recvbuff, count, datatype,
                                                   peer, comm, stream);
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxGet(flagcxComm_t comm, int peer, size_t srcOffset,
                         size_t dstOffset, size_t size, int srcMrIdx,
                         int dstMrIdx) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  if (comm == NULL || comm->heteroComm == NULL)
    return flagcxInvalidArgument;
  return flagcxHeteroGet(comm->heteroComm, peer, srcOffset, dstOffset, size,
                         srcMrIdx, dstMrIdx);
}

class flagcxSymWindowSubmitGuard {
public:
  explicit flagcxSymWindowSubmitGuard(flagcxSymWindow_t window)
      : window_(flagcxSymWindowBeginSubmit(window) ? window : nullptr) {}
  ~flagcxSymWindowSubmitGuard() { flagcxSymWindowEndSubmit(window_); }
  bool valid() const { return window_ != nullptr; }

  flagcxSymWindowSubmitGuard(const flagcxSymWindowSubmitGuard &) = delete;
  flagcxSymWindowSubmitGuard &
  operator=(const flagcxSymWindowSubmitGuard &) = delete;

private:
  flagcxSymWindow_t window_;
};

flagcxResult_t flagcxGetAsync(void *localbuff, size_t count,
                              flagcxDataType_t datatype, int peer,
                              flagcxWindow_t peerWin, size_t peerWinOffset,
                              unsigned int flags, flagcxComm_t comm,
                              flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  if (flags != 0 || comm == NULL || comm->heteroComm == NULL ||
      peerWin == NULL || stream == NULL)
    return flagcxInvalidArgument;
  flagcxHeteroComm_t hetero = comm->heteroComm;
  if (peer < 0 || peer >= hetero->nRanks || !peerWin->isSymmetricDefault ||
      peerWin->defaultBase == NULL)
    return flagcxInvalidArgument;
  const size_t elementSize = getFlagcxDataTypeSize(datatype);
  if (elementSize == 0 || count > SIZE_MAX / elementSize)
    return flagcxInvalidArgument;
  const size_t size = count * elementSize;
  if (localbuff == NULL)
    return flagcxInvalidArgument;
  flagcxSymWindow_t srcWindow = peerWin->defaultBase;
  flagcxSymWindowSubmitGuard sourceGuard(srcWindow);
  if (!sourceGuard.valid())
    return flagcxInvalidUsage;
  if (!srcWindow->published || srcWindow->owner != peerWin)
    return flagcxInvalidArgument;
  bool sourceOwnedByComm = false;
  for (flagcxSymWindow_t window = hetero->symWindows; window != NULL;
       window = window->next) {
    if (window == srcWindow) {
      sourceOwnedByComm = true;
      break;
    }
  }
  if (!sourceOwnedByComm)
    return flagcxInvalidArgument;
  size_t peerUserSize = 0;
  FLAGCXCHECK(
      flagcxSymWindowPeerUserSize(hetero, srcWindow, peer, &peerUserSize));
  if (peerWinOffset > peerUserSize || size > peerUserSize - peerWinOffset)
    return flagcxInvalidArgument;
  size_t dstOffset = 0;
  flagcxSymWindow_t dstWindow =
      flagcxSymWindowFind(hetero, localbuff, size, &dstOffset);
  if (dstWindow == NULL)
    return flagcxInvalidArgument;
  flagcxSymWindowSubmitGuard destinationGuard(dstWindow);
  if (!destinationGuard.valid())
    return flagcxInvalidUsage;
  return flagcxHeteroGetStream(hetero, peer, peerWinOffset, dstOffset, size,
                               srcWindow->mrIndex, dstWindow->mrIndex,
                               srcWindow, dstWindow, stream);
}

flagcxResult_t flagcxPut(flagcxComm_t comm, int peer, size_t srcOffset,
                         size_t dstOffset, size_t size, int srcMrIdx,
                         int dstMrIdx) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  if (comm == NULL || comm->heteroComm == NULL)
    return flagcxInvalidArgument;
  return flagcxHeteroPut(comm->heteroComm, peer, srcOffset, dstOffset, size,
                         srcMrIdx, dstMrIdx);
}

flagcxResult_t flagcxBatchPut(flagcxComm_t comm, int peer,
                              const size_t *srcOffsets,
                              const size_t *dstOffsets, const size_t *sizes,
                              const int *srcMrIdxs, const int *dstMrIdxs,
                              size_t count) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  if (comm == NULL || comm->heteroComm == NULL)
    return flagcxInvalidArgument;
  return flagcxHeteroBatchPut(comm->heteroComm, peer, srcOffsets, dstOffsets,
                              sizes, srcMrIdxs, dstMrIdxs, count);
}

// ---- High-level NCCL-aligned one-sided APIs (window-based, stream-integrated)
// ----

flagcxResult_t flagcxPutSignal(const void *localbuff, size_t count,
                               flagcxDataType_t datatype, int peer,
                               flagcxWindow_t peerWin, size_t peerWinOffset,
                               unsigned int flags, flagcxComm_t comm,
                               flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  (void)flags;
  if (comm == NULL || comm->heteroComm == NULL)
    return flagcxInvalidArgument;
  if (peerWin == NULL)
    return flagcxInvalidArgument;
  if (peer < 0 || peer >= comm->heteroComm->nRanks) {
    WARN("flagcxPutSignal: peer %d out of range (nRanks=%d)", peer,
         comm->heteroComm->nRanks);
    return flagcxInvalidArgument;
  }

  flagcxHeteroComm_t hetero = comm->heteroComm;
  if (!peerWin->isSymmetricDefault || peerWin->defaultBase == NULL)
    return flagcxInvalidArgument;
  flagcxSymWindowSubmitGuard destinationGuard(peerWin->defaultBase);
  if (!destinationGuard.valid())
    return flagcxInvalidUsage;

  size_t elementSize = getFlagcxDataTypeSize(datatype);
  if (elementSize == 0 || count > SIZE_MAX / elementSize)
    return flagcxInvalidArgument;
  size_t byteSize = count * elementSize;
  if (byteSize > 0 && localbuff == NULL)
    return flagcxInvalidArgument;
  size_t peerUserSize = 0;
  FLAGCXCHECK(flagcxSymWindowPeerUserSize(hetero, peerWin->defaultBase, peer,
                                          &peerUserSize));
  if (peerWinOffset > peerUserSize || byteSize > peerUserSize - peerWinOffset)
    return flagcxInvalidArgument;

  // Resolve the source through the transport-neutral symmetric-window
  // registry. A window may be IPC-capable even if network MR registration
  // failed and mrIndex remains -1.
  size_t srcOffset = 0;
  flagcxSymWindow_t srcWindow =
      byteSize > 0
          ? flagcxSymWindowFind(hetero, localbuff, byteSize, &srcOffset)
          : NULL;
  if (byteSize > 0 && srcWindow == NULL) {
    WARN("flagcxPutSignal: localbuff %p is not in an active symmetric window",
         localbuff);
    return flagcxInvalidArgument;
  }
  flagcxSymWindowSubmitGuard sourceGuard(srcWindow);
  if (byteSize > 0 && !sourceGuard.valid())
    return flagcxInvalidUsage;
  flagcxSymWindow_t dstWindow = peerWin->defaultBase;
  int srcMrIdx = srcWindow != NULL ? srcWindow->mrIndex : -1;
  int dstMrIdx = dstWindow->mrIndex;

  // Signal offset: sender writes to its own slot in receiver's signal buffer,
  // so receiver can identify which peer sent the signal.
  size_t signalOffset = (size_t)hetero->rank * sizeof(uint64_t);

  uint64_t opSeq = 0;
  return flagcxHeteroPutSignalStream(
      hetero, peer, srcOffset, peerWinOffset, byteSize, signalOffset, srcMrIdx,
      dstMrIdx, 1 /*signalValue*/, srcWindow, dstWindow, stream, &opSeq);
}

flagcxResult_t flagcxSignal(int peer, unsigned int flags, flagcxComm_t comm,
                            flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  (void)flags;
  if (comm == NULL || comm->heteroComm == NULL)
    return flagcxInvalidArgument;
  if (peer < 0 || peer >= comm->heteroComm->nRanks) {
    WARN("flagcxSignal: peer %d out of range (nRanks=%d)", peer,
         comm->heteroComm->nRanks);
    return flagcxInvalidArgument;
  }

  // Sender writes to its own slot in receiver's signal buffer
  size_t signalOffset = (size_t)comm->heteroComm->rank * sizeof(uint64_t);
  uint64_t opSeq = 0;
  return flagcxHeteroPutSignalStream(comm->heteroComm, peer, 0, 0, 0,
                                     signalOffset, -1, -1, 1 /*signalValue*/,
                                     NULL, NULL, stream, &opSeq);
}

flagcxResult_t flagcxWaitSignal(int nDesc,
                                const flagcxWaitSignalDesc_t *signalDescs,
                                flagcxComm_t comm, flagcxStream_t stream) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  if (nDesc == 0)
    return flagcxSuccess;
  if (comm == NULL || comm->heteroComm == NULL)
    return flagcxInvalidArgument;
  if (stream == NULL || signalDescs == NULL)
    return flagcxInvalidArgument;

  flagcxHeteroComm_t hetero = comm->heteroComm;
  if (hetero->rmaProxy == NULL)
    return flagcxInvalidArgument;

  for (int i = 0; i < nDesc; i++) {
    int peer = signalDescs[i].peer;
    if (peer < 0 || peer >= hetero->nRanks) {
      WARN("flagcxWaitSignal: peer %d out of range (nRanks=%d)", peer,
           hetero->nRanks);
      return flagcxInvalidArgument;
    }
    uint64_t opCnt = (uint64_t)signalDescs[i].opCnt;

    // Signal offset: peer's slot in my local signal buffer
    // (sender writes to sender's rank slot on receiver)
    size_t signalOffset = (size_t)peer * sizeof(uint64_t);

    // Wait for signal value >= opCnt using GPU-side streamWaitValue64
    flagcxResult_t res =
        flagcxHeteroWaitSignal(hetero, peer, signalOffset, opCnt, stream);
    if (res != flagcxSuccess)
      return res;
  }
  return flagcxSuccess;
}

flagcxResult_t flagcxReadCounter(flagcxComm_t comm, uint64_t *count) {
  if (comm == NULL || comm->heteroComm == NULL)
    return flagcxInvalidArgument;
  return flagcxHeteroReadCounter(comm->heteroComm, count);
}

flagcxResult_t flagcxWaitCounter(flagcxComm_t comm, uint64_t target) {
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  if (comm == NULL || comm->heteroComm == NULL)
    return flagcxInvalidArgument;
  return flagcxHeteroWaitCounter(comm->heteroComm, target);
}

flagcxResult_t flagcxGroupStart(flagcxComm_t comm) {
  flagcxResult_t result = flagcxSuccess;
  int runnerIndex = flagcxGroupRunnerIndex(comm);
  bool native =
      runnerIndex == flagcxHomoRunner || runnerIndex == flagcxHostRunner;
  if (comm)
    FLAGCXCHECKGOTO(flagcxCommCheckSubmission(comm), result, exit);
  if (native && flagcxNativeGroupDepth == INT_MAX) {
    result = flagcxInvalidUsage;
    goto exit;
  }
  if (comm == NULL && runnerIndex == flagcxHomoRunner)
    INFO(FLAGCX_COLL,
         "flagcxGroupStart: comm is NULL, delegating to homo runner directly");
  FLAGCXCHECKGOTO(flagcxRunners[runnerIndex]->groupStart(), result, exit);
  if (result == flagcxSuccess && native) {
    ++flagcxNativeGroupDepth;
    if (runnerIndex == flagcxHostRunner && ++hostBoundary.depth == 1)
      hostBoundary.owner = comm;
  }
exit:
  return result;
}

flagcxResult_t flagcxGroupEnd(flagcxComm_t comm) {
  flagcxResult_t result = flagcxSuccess;
  int runnerIndex = flagcxGroupRunnerIndex(comm);
  bool native =
      runnerIndex == flagcxHomoRunner || runnerIndex == flagcxHostRunner;
  if (runnerIndex == flagcxHostRunner) {
    if (!hostBoundary.depth)
      return flagcxInvalidUsage;
  } else if (runnerIndex == flagcxHomoRunner) {
    if (flagcxNativeGroupDepth == hostBoundary.depth)
      return flagcxInvalidUsage;
  } else if (flagcxGetGroupDepth() == 0) {
    return flagcxInvalidUsage;
  }
  if (comm == NULL && runnerIndex == flagcxHomoRunner)
    INFO(FLAGCX_COLL,
         "flagcxGroupEnd: comm is NULL, delegating to homo runner directly");
  struct flagcxGroupWait localWait;
  struct flagcxGroupWait *wait =
      runnerIndex == flagcxHostRunner ? flagcxGroupWaitGet() : NULL;
  bool outerHost = runnerIndex == flagcxHostRunner && hostBoundary.depth == 1;
  if (outerHost && !wait) {
    wait = &localWait;
    flagcxGroupWaitBegin(wait, UINT64_MAX);
    wait->isolationOnly = true;
  }
  if (wait) {
    wait->groupDetached = false;
    wait->outerOwnerMatched = outerHost && comm == hostBoundary.owner;
    wait->detachOwner = wait->outerOwnerMatched ? comm->hostComm : NULL;
  }
  FLAGCXCHECKGOTO(flagcxRunners[runnerIndex]->groupEnd(), result, exit);
exit:
  // A failed HostRunner close normally remains retryable. Only a fully
  // isolated group consumes the boundary while returning an error.
  if (native && (runnerIndex != flagcxHostRunner || result == flagcxSuccess ||
                 (wait && wait->groupDetached))) {
    --flagcxNativeGroupDepth;
    if (runnerIndex == flagcxHostRunner && --hostBoundary.depth == 0)
      hostBoundary.owner = NULL;
  }
  if (wait)
    wait->outerOwnerMatched = false;
  if (wait == &localWait) {
    flagcxGroupWaitEnd(NULL);
    // Only native outer Host closes lose the disposition with localWait.
    // Keep retryable failures visible to callers using FLAGCXCHECK.
    if (localWait.groupDetached)
      return flagcxRemoteError;
    if (result == flagcxRemoteError) {
      WARN("Host GroupEnd returned flagcxRemoteError with the group still "
           "open. Retry GroupEnd on the original owner");
      return flagcxUnhandledCCLError;
    }
  }
  return result;
}
