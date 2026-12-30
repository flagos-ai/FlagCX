/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Host-side lifecycle management for flagcxDevComm_t and flagcxDevMem_t.
 * Thin dispatcher: delegates all backend-specific logic via devApiBackend.
 ************************************************************************/

#define FLAGCX_DISABLE_DEV_COMM_CREATE_SIZE_DISPATCH
#include "device_api/flagcx_device.h"
#include "alloc.h"
#include "bootstrap_status.h"
#include "comm.h"
#include "device_api/aclshmem_state_layout.h"
#include "device_api/devnet/flagcx_dev_net_adaptor.h"
#include "device_api/xshmem_state_layout.h"
#include "flagcx_hetero.h"
#include "flagcx_kernel_internal.h"
#include "mem_alloc_registry.h"
#include "p2p.h"
#include "proxy.h"
#include "sym_heap.h"
#include <cstdio>
#include <cstring>
#include <pthread.h>
#include <sched.h>

#include "dev_api_backend.h"
#include <algorithm>
#include <climits>
#include <cstdint>

// Internal exporter allocations outlive their device views and local imports.
flagcxResult_t flagcxCommAllocInternalBuffer(flagcxComm_t comm, void **pointer,
                                             size_t size,
                                             flagcxInternalBufferKind kind) {
  if (comm == nullptr || pointer == nullptr || size == 0)
    return flagcxInvalidArgument;
  *pointer = nullptr;
  auto *record =
      static_cast<flagcxInternalBuffer *>(malloc(sizeof(flagcxInternalBuffer)));
  if (record == nullptr)
    return flagcxSystemError;
  record->pointer = nullptr;
  record->kind = kind;
  flagcxResult_t result;
  if (kind == flagcxInternalBufferCcl)
    result =
        cclAdaptors[flagcxCCLAdaptorDevice]->memAlloc(&record->pointer, size);
  else if (kind == flagcxInternalBufferGdr)
    result = deviceAdaptor->gdrMemAlloc(&record->pointer, size, nullptr);
  else
    result = deviceAdaptor->deviceMalloc(
        &record->pointer, size,
        kind == flagcxInternalBufferHost ? flagcxMemHost : flagcxMemDevice,
        nullptr);
  if (record->pointer != nullptr) {
    // Retain even a provider's partial allocation on error for final cleanup.
    record->next = comm->internalBuffers;
    comm->internalBuffers = record;
  } else {
    free(record);
    return result == flagcxSuccess ? flagcxSystemError : result;
  }
  if (result == flagcxSuccess)
    *pointer = record->pointer;
  return result;
}

flagcxResult_t flagcxCommReleaseBuffer(flagcxComm_t comm, void *pointer,
                                       flagcxInternalBufferKind kind) {
  if (pointer == nullptr)
    return flagcxSuccess;
  if (comm != nullptr) {
    for (auto *node = comm->internalBuffers; node; node = node->next)
      if (node->pointer == pointer)
        return node->kind == kind ? flagcxSuccess : flagcxInvalidUsage;
  }
  if (comm != nullptr && comm->ipcClosingImports) {
    auto *node = (flagcxInternalBuffer *)malloc(sizeof(flagcxInternalBuffer));
    if (!node)
      return flagcxSystemError;
    *node = {pointer, kind, comm->internalBuffers};
    comm->internalBuffers = node;
    return flagcxSuccess;
  }
  if (kind == flagcxInternalBufferShm)
    return flagcxShmClose((flagcxShmHandle_t)pointer);
  if (kind == flagcxInternalBufferCcl)
    return cclAdaptors[flagcxCCLAdaptorDevice]->memFree(pointer);
  if (kind == flagcxInternalBufferGdr)
    return deviceAdaptor->gdrMemFree(pointer, nullptr);
  return deviceAdaptor->deviceFree(
      pointer,
      kind == flagcxInternalBufferHost ? flagcxMemHost : flagcxMemDevice,
      nullptr);
}

// Dropping a view transfers internal imports to Comm. External Windows close
// immediately through releaseIpcTableSlot, independently of allocation free.
flagcxResult_t flagcxCommRetireIpcSlot(flagcxComm_t comm, int slot) {
  if (!comm || slot < 0 || slot >= comm->ipcTableCapacity)
    return flagcxInvalidArgument;
  auto &entry = comm->ipcTable[slot];
  if (entry.ownership == flagcxBufferInternal && !comm->ipcClosingImports) {
    if (entry.refCount != 0)
      return flagcxInvalidUsage;
    entry.ownerHeld = true;
    entry.inUse = false;
    return flagcxSuccess;
  }
  return releaseIpcTableSlot(comm, slot);
}

flagcxResult_t flagcxCommFreeInternalBuffers(flagcxComm_t comm) {
  if (comm == nullptr || !comm->internalImportsConfirmed)
    return flagcxInvalidUsage;
  while (comm->internalBuffers != nullptr) {
    auto *record = comm->internalBuffers;
    flagcxResult_t result;
    if (record->kind == flagcxInternalBufferShm)
      result = flagcxShmClose((flagcxShmHandle_t)record->pointer);
    else if (record->kind == flagcxInternalBufferCcl)
      result = cclAdaptors[flagcxCCLAdaptorDevice]->memFree(record->pointer);
    else if (record->kind == flagcxInternalBufferGdr)
      result = deviceAdaptor->gdrMemFree(record->pointer, nullptr);
    else
      result = deviceAdaptor->deviceFree(
          record->pointer,
          record->kind == flagcxInternalBufferHost ? flagcxMemHost
                                                   : flagcxMemDevice,
          nullptr);
    if (result != flagcxSuccess)
      return result;
    comm->internalBuffers = record->next;
    free(record);
  }
  return flagcxSuccess;
}

// ==========================================================================
// DevComm lifecycle
// ==========================================================================

flagcxResult_t flagcxDevCommRetryPendingCleanup(flagcxComm_t comm) {
  if (comm == nullptr || comm->pendingDevCommCleanup == nullptr)
    return flagcxSuccess;
  flagcxDevComm_t pending = comm->pendingDevCommCleanup;
  flagcxResult_t result = flagcxDevCommDestroy(comm, pending);
  if (result == flagcxSuccess)
    comm->pendingDevCommCleanup = nullptr;
  return result;
}

static flagcxResult_t
flagcxCheckDeviceRequirements(flagcxComm_t comm,
                              const flagcxDevCommRequirements *reqs = nullptr) {
  if (devApiBackend->kind != flagcxDevApiDefault)
    return flagcxSuccess;
#if !FLAGCX_DEVICE_HAS_NET_TRANSPORT
  // Host-only Default builds still serve window and lifecycle operations.
  if (reqs && (reqs->interForceEnable || reqs->interSignalCount > 0 ||
               reqs->interCounterCount > 0 || reqs->interBarrierCount > 0))
    return flagcxNotSupported;
#endif
  if (comm->hasNonContiguousRanks) {
    WARN("Default Device API requires contiguous WORLD ranks on each node");
    return flagcxNotSupported;
  }
  if (reqs && reqs->interBarrierCount > 0 && comm->hasUnequalNodeSizes) {
    WARN("Default INTER barriers require equal rank counts on all nodes");
    return flagcxNotSupported;
  }
  return flagcxSuccess;
}

// Identical allocation sizes do not imply identical collective order across
// SHMEM implementations. Counter storage is local except on XSHMEM.
static flagcxResult_t
flagcxCheckShmemLayout(flagcxComm_t comm, const flagcxDevCommRequirements *reqs,
                       size_t reqsSize, int contexts) {
  struct Layout {
    uint64_t scratch;
    int contexts, signals, counters, channels, localRanks;
    char backend[16];
  };
  const bool xpu = !strcmp(devApiBackend->name, "xshmem");
  const bool acl = !strcmp(devApiBackend->name, "aclshmem");
  Layout local{};
  local.localRanks = comm->localRanks;
  local.signals = reqs->interSignalCount;
  local.counters = xpu ? reqs->interCounterCount : 0;
  local.contexts = (local.signals || local.counters || acl) ? contexts : 0;
  if (acl) {
    local.channels = std::max(
        FLAGCX_ACLSHMEM_BARRIER_INDICES,
        std::max(reqs->barrierCount,
                 std::max(reqs->intraBarrierCount, reqs->interBarrierCount)));
  }
  if (xpu &&
      reqsSize >= offsetof(flagcxDevCommRequirements, intraScratchBytes) +
                      sizeof(reqs->intraScratchBytes))
    local.scratch = reqs->intraScratchBytes;
  if (comm->nranks <= 1)
    return flagcxSuccess;
  if (!comm->bootstrap || comm->rank < 0 || comm->rank >= comm->nranks)
    return flagcxInvalidArgument;
  auto *all = static_cast<Layout *>(calloc(comm->nranks, sizeof(Layout)));
  flagcxResult_t ready = all ? flagcxSuccess : flagcxSystemError;
  const size_t length = strlen(devApiBackend->name);
  if (length >= sizeof(local.backend))
    ready = flagcxNotSupported;
  else
    memcpy(local.backend, devApiBackend->name, length + 1);
  flagcxResult_t common = flagcxSuccess;
  flagcxResult_t status = flagcxConvergeBootstrapStatus(comm, ready, &common);
  if (status == flagcxSuccess && common == flagcxSuccess) {
    all[comm->rank] = local;
    status = bootstrapCollAllGather(comm->bootstrap, all, sizeof(Layout));
    if (status == flagcxSuccess) {
      for (int i = 0; i < comm->nranks; ++i) {
        const auto &peer = all[i];
        if (memcmp(peer.backend, local.backend, sizeof(local.backend)) != 0) {
          common = flagcxNotSupported;
          break;
        }
        if (peer.contexts != local.contexts || peer.signals != local.signals ||
            peer.counters != local.counters ||
            peer.channels != local.channels || peer.scratch != local.scratch ||
            peer.localRanks != local.localRanks)
          // Keep scanning so a backend mismatch wins on every rank.
          common = flagcxInvalidUsage;
      }
    }
  }
  free(all);
  return status == flagcxSuccess ? common : status;
}

static flagcxResult_t
flagcxDevCommCreateInternal(flagcxComm_t comm,
                            const struct flagcxDevCommRequirements *reqs,
                            size_t reqsSize, flagcxDevComm_t *devComm) {
  if (comm == nullptr || reqs == nullptr || devComm == nullptr ||
      reqsSize < FLAGCX_DEV_COMM_REQUIREMENTS_LEGACY_SIZE)
    return flagcxInvalidArgument;
  *devComm = nullptr;
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  flagcxResult_t preflight = flagcxCheckDeviceRequirements(comm, reqs);
  if (devApiBackend->kind == flagcxDevApiDefault &&
      comm->commType == flagcxCommunicatorHomo && !useHeteroComm())
    return flagcxNotSupported;
  // Keep the existing cleanup agreement. A mixed communicator must also
  // agree on topology rejection before any backend allocates resources.
  if (comm->commType != flagcxCommunicatorHomo || comm->heteroComm != nullptr ||
      strcmp(devApiBackend->name, "default") == 0)
    comm->internalBuffersNeedPeerClose = true;
  if (preflight == flagcxSuccess)
    preflight = flagcxDevCommRetryPendingCleanup(comm);
  if (preflight == flagcxSuccess && comm->devCommCount == INT_MAX)
    preflight = flagcxInvalidUsage;
  const bool shmem = devApiBackend->kind == flagcxDevApiShmem;
  if (preflight == flagcxSuccess &&
      (reqs->interSignalCount < 0 || reqs->interCounterCount < 0 ||
       reqs->barrierCount < 0 || reqs->intraBarrierCount < 0 ||
       reqs->interBarrierCount < 0 || reqs->interContextCount < 0))
    preflight = flagcxInvalidArgument;
  int ctxCount = (reqs->interContextCount > 0) ? reqs->interContextCount : 1;
  if (comm->heteroComm != nullptr && comm->heteroComm->proxyState != nullptr) {
    int available = comm->heteroComm->proxyState->kernelState.contextCount;
    if (available > 0 && ctxCount > available)
      ctxCount = available;
  }
  if (ctxCount > FLAGCX_DEVICE_CTA_COUNT)
    ctxCount = FLAGCX_DEVICE_CTA_COUNT;
  if (preflight == flagcxSuccess && shmem) {
    const bool acl = !strcmp(devApiBackend->name, "aclshmem");
    const bool xpu = !strcmp(devApiBackend->name, "xshmem");
    // NV/DU use int context offsets. ACL and XSHMEM compute 64-bit offsets.
    const int limit = (acl || xpu) ? INT_MAX : INT_MAX / ctxCount;
    const int maxChannels = acl ? INT_MAX / (FLAGCX_ACLSHMEM_BARRIER_KINDS *
                                             FLAGCX_ACLSHMEM_BARRIER_SLOTS)
                                : FLAGCX_DEVICE_CTA_COUNT;
    if (comm->localRanks <= 0 || comm->nranks <= 0 ||
        comm->nranks % comm->localRanks != 0 ||
        (acl && comm->nranks > FLAGCX_ACLSHMEM_MAX_PES) ||
        (xpu && comm->nranks > FLAGCX_XSHMEM_MAX_PES) ||
        reqs->interSignalCount > limit || reqs->interCounterCount > limit ||
        reqs->barrierCount > maxChannels ||
        reqs->intraBarrierCount > maxChannels ||
        reqs->interBarrierCount > maxChannels)
      preflight = flagcxInvalidArgument;
  }
  if (preflight == flagcxSuccess &&
      devApiBackend->kind == flagcxDevApiDefault &&
      (reqs->barrierCount > FLAGCX_DEVICE_CTA_COUNT ||
       reqs->intraBarrierCount > FLAGCX_DEVICE_CTA_COUNT ||
       reqs->interBarrierCount > FLAGCX_DEVICE_CTA_COUNT))
    preflight = flagcxInvalidArgument;

  // Include the handle and mutex in the existing agreement. A rank that
  // cannot allocate them must not strand a peer inside backend creation.
  flagcxDevComm_t handle = nullptr;
  if (preflight == flagcxSuccess) {
    handle = static_cast<flagcxDevComm_t>(calloc(1, sizeof(*handle)));
    if (!handle || pthread_mutex_init(&handle->cachedPtrMutex, nullptr) != 0) {
      free(handle);
      handle = nullptr;
      preflight = flagcxSystemError;
    }
  }
  if (comm->bootstrap && (comm->internalBuffersNeedPeerClose ||
                          devApiBackend->kind != flagcxDevApiDefault)) {
    flagcxResult_t common = flagcxSuccess;
    const auto status = flagcxConvergeBootstrapStatus(comm, preflight, &common);
    preflight = status == flagcxSuccess ? common : status;
  }
  if (preflight != flagcxSuccess) {
    if (handle)
      pthread_mutex_destroy(&handle->cachedPtrMutex);
    free(handle);
    return preflight;
  }
  handle->barrierIpcIndex = -1;
  handle->signalIpcSlot = -1;

  // Baseline: always
  handle->rank = comm->rank;
  handle->nRanks = comm->nranks;
  handle->intraRank = comm->localRank;
  handle->intraSize = comm->localRanks;
  {
    handle->contextCount = ctxCount;
    for (int i = 0; i < ctxCount; i++) {
      handle->fifoBuffers[i] = (comm->heteroComm != nullptr)
                                   ? comm->heteroComm->fifoBuffers[i]
                                   : nullptr;
    }
  }

  // Backend-specific creation
  {
    flagcxResult_t ret = shmem ? flagcxCheckShmemLayout(comm, reqs, reqsSize,
                                                        handle->contextCount)
                               : flagcxSuccess;
    if (ret == flagcxSuccess) {
      // Forward the original sized request, including future fields. Only
      // native GIN and SHMEM need a private, adjusted prefix on clamping.
      flagcxDevCommRequirements effective =
          FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
      if (devApiBackend->kind != flagcxDevApiDefault &&
          reqs->interContextCount != handle->contextCount) {
        reqsSize = std::min(reqsSize, sizeof(effective));
        memcpy(&effective, reqs, reqsSize);
        effective.interContextCount = handle->contextCount;
        reqs = &effective;
      }
      // Layout agreement succeeded on every rank. Keep participation sticky
      // through failed creation and retry, independent of local window counts.
      if (shmem && comm->nranks > 1)
        comm->closeProgress.shmem = flagcxShmemClose::Prepare;
      ret = devApiBackend->devCommCreate(comm, reqs, reqsSize, handle);
    }
    if (ret != flagcxSuccess) {
      WARN("flagcxDevCommCreate: %s backend failed (%d)", devApiBackend->name,
           ret);
      flagcxResult_t cleanupRet = devApiBackend->devCommDestroy(comm, handle);
      if (cleanupRet != flagcxSuccess) {
        WARN("flagcxDevCommCreate: %s backend rollback failed (%d)",
             devApiBackend->name, cleanupRet);
        // The output remains NULL because creation failed, but the outer
        // communicator retains the partially-created owner for a later retry.
        comm->pendingDevCommCleanup = handle;
        return ret;
      }
      pthread_mutex_destroy(&handle->cachedPtrMutex);
      free(handle);
      return ret;
    }
  }

  *devComm = handle;
  handle->devCommId = ++comm->devCommCount;
  handle->previousActive = comm->activeDevComms;
  comm->activeDevComms = handle;

  // Publish to heteroComm so proxy thread can access this DevComm
  struct flagcxHeteroComm *hetero = comm->heteroComm;
  if (hetero != nullptr) {
    hetero->devCommHandle = handle;
  }
  if (handle->netUseGda)
    comm->devNetCommHandle = handle;

  return flagcxSuccess;
}

extern "C" flagcxResult_t
flagcxDevCommCreate(flagcxComm_t comm,
                    const struct flagcxDevCommRequirements *reqs,
                    flagcxDevComm_t *devComm) {
  if (devComm != nullptr)
    *devComm = nullptr;
  return flagcxDevCommCreateInternal(
      comm, reqs, FLAGCX_DEV_COMM_REQUIREMENTS_LEGACY_SIZE, devComm);
}

extern "C" flagcxResult_t
flagcxDevCommCreateSized(flagcxComm_t comm,
                         const struct flagcxDevCommRequirements *reqs,
                         size_t reqsSize, flagcxDevComm_t *devComm) {
  if (devComm != nullptr)
    *devComm = nullptr;
  return flagcxDevCommCreateInternal(comm, reqs, reqsSize, devComm);
}

flagcxResult_t flagcxCommPrepareGdaDestroy(flagcxComm_t comm) {
  // A failed drain has already revoked publication. Retained owners must
  // remain discoverable until QP retirement has succeeded on every rank.
  flagcxDevComm_t devComm = comm->devNetCommHandle;
  if (devComm == nullptr && comm->pendingDevCommCleanup != nullptr &&
      comm->pendingDevCommCleanup->gdaDraining)
    devComm = comm->pendingDevCommCleanup;
  for (flagcxDevComm_t active = comm->activeDevComms;
       devComm == nullptr && active != nullptr; active = active->previousActive)
    if (active->gdaHostOwner != nullptr && !active->gdaQuiesced)
      devComm = active;
  for (flagcxDevComm_t retired = comm->retiredDevComms;
       devComm == nullptr && retired != nullptr; retired = retired->retiredNext)
    if (retired->gdaHostOwner != nullptr && !retired->gdaQuiesced)
      devComm = retired;
  if (devComm == nullptr || devComm->gdaHostOwner == nullptr ||
      devComm->gdaQuiesced)
    return flagcxSuccess;

  if (comm->devNetCommHandle == devComm)
    comm->devNetCommHandle = nullptr;
  // Keep the original LIFO order for the subsequent rank-local owner cleanup.
  return devNetAdaptor.prepareCommDestroy(devComm);
}

extern "C" flagcxResult_t flagcxDevCommDestroy(flagcxComm_t comm,
                                               flagcxDevComm_t devComm) {
  if (devComm == nullptr) {
    return flagcxSuccess;
  }
  if (comm == nullptr &&
      (devComm->cachedNetContextsPtr || devComm->cachedDevicePtr ||
       devComm->cachedGridBarrierPtr))
    return flagcxInvalidArgument;
  if (!devComm->retired && devComm->devCommId != 0 &&
      (comm == nullptr || devComm->devCommId != comm->devCommCount ||
       comm->activeDevComms != devComm))
    return flagcxInvalidUsage;
  devComm->cleanupStarted = true;
  // GDA retirement is collective, including when internal IPC ownership is
  // transferred to the communicator below. Retire QPs before the first local
  // cleanup step can fail independently on one rank.
  const bool gdaPublished =
      comm != nullptr && comm->devNetCommHandle == devComm;
  if (gdaPublished)
    comm->devNetCommHandle = nullptr;
  if (devComm->gdaHostOwner != nullptr &&
      (gdaPublished || devComm->gdaDraining)) {
    if (comm != nullptr && comm->heteroComm != nullptr &&
        comm->heteroComm->devCommHandle == devComm)
      comm->heteroComm->devCommHandle = devComm->previousActive;
    flagcxResult_t result = devComm->gdaQuiesced
                                ? flagcxSuccess
                                : devNetAdaptor.prepareCommDestroy(devComm);
    if (comm != nullptr)
      comm->pendingDevCommCleanup = devComm;
    if (result != flagcxSuccess)
      return result;
  }
  const bool internalOwner =
      comm != nullptr &&
      (comm->internalBuffers != nullptr || devComm->myShmHandle != nullptr ||
       devComm->mySignalShmHandle != nullptr);
  if (devApiBackend->kind == flagcxDevApiDefault && internalOwner &&
      !comm->ipcClosingImports) {
    if (devComm->retired)
      return flagcxInvalidUsage;
    // QPs are now quiescent. Detach the GDA registrations locally so a new
    // DevComm can register the same Windows; only internal IPC ownership is
    // retained until communicator Finalize.
    if (devComm->gdaHostOwner != nullptr) {
      flagcxResult_t cleanupStatus = devNetAdaptor.destroyComm(devComm);
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    for (int slot : {devComm->barrierIpcIndex, devComm->signalIpcSlot})
      if (slot >= 0) {
        flagcxResult_t cleanupStatus = (flagcxCommRetireIpcSlot(comm, slot));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
    // Release active registrations so a later DevComm can create a new epoch.
    // Its internal IPC slots remain Comm-owned until Finalize.
    if (comm->heteroComm != nullptr) {
      if (devComm->ownedStagingRegistration != nullptr &&
          comm->heteroComm->stagingHandle ==
              devComm->ownedStagingRegistration) {
        flagcxResult_t cleanupStatus = (flagcxOneSideStagingDeregister(comm));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
      devComm->ownedStagingRegistration = nullptr;
      if (devComm->ownedSignalBuffer != nullptr &&
          comm->heteroComm->rmaSignalBase == devComm->ownedSignalBuffer) {
        flagcxResult_t cleanupStatus = (flagcxOneSideSignalDeregister(comm));
        FLAGCXCHECK(cleanupStatus);
        if (cleanupStatus == flagcxInProgress)
          return cleanupStatus;
      }
      devComm->ownedSignalBuffer = nullptr;
      devComm->ownedSignalRegistration = nullptr;
      if (comm->heteroComm->devCommHandle == devComm)
        comm->heteroComm->devCommHandle = devComm->previousActive;
    }
    if (devComm->devCommId != 0)
      --comm->devCommCount;
    if (comm->activeDevComms == devComm)
      comm->activeDevComms = devComm->previousActive;
    devComm->retired = true;
    devComm->retiredNext = comm->retiredDevComms;
    comm->retiredDevComms = devComm;
    if (comm->pendingDevCommCleanup == devComm)
      comm->pendingDevCommCleanup = nullptr;
    return flagcxSuccess;
  }

  // Proxy publication follows the original local teardown path.
  const bool wasPublished = comm != nullptr && comm->heteroComm != nullptr &&
                            comm->heteroComm->devCommHandle == devComm;
  if (wasPublished)
    comm->heteroComm->devCommHandle = devComm->previousActive;

  if (!devComm->backendDestroyed) {
    flagcxResult_t result = devApiBackend->devCommDestroy(comm, devComm);
    if (result != flagcxSuccess) {
      if (wasPublished && !devComm->gdaDraining)
        comm->heteroComm->devCommHandle = devComm;
      if (gdaPublished && !devComm->gdaDraining)
        comm->devNetCommHandle = devComm;
      return result;
    }
    devComm->backendDestroyed = true;
  }

  if (devComm->cachedNetContextsPtr != nullptr) {
    {
      flagcxResult_t cleanupStatus = (flagcxCommReleaseBuffer(
          comm, devComm->cachedNetContextsPtr, flagcxInternalBufferDevice));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    devComm->cachedNetContextsPtr = nullptr;
  }
  if (devComm->cachedDevicePtr != nullptr) {
    {
      flagcxResult_t cleanupStatus = (flagcxCommReleaseBuffer(
          comm, devComm->cachedDevicePtr, flagcxInternalBufferDevice));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    devComm->cachedDevicePtr = nullptr;
  }
  if (devComm->cachedGridBarrierPtr != nullptr) {
    {
      flagcxResult_t cleanupStatus = (flagcxCommReleaseBuffer(
          comm, devComm->cachedGridBarrierPtr, flagcxInternalBufferDevice));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    devComm->cachedGridBarrierPtr = nullptr;
  }
  pthread_mutex_destroy(&devComm->cachedPtrMutex);
  if (!devComm->retired && devComm->devCommId != 0)
    --comm->devCommCount;
  if (comm != nullptr && comm->activeDevComms == devComm)
    comm->activeDevComms = devComm->previousActive;
  if (devComm->retired)
    comm->retiredDevComms = devComm->retiredNext;
  if (comm != nullptr && comm->pendingDevCommCleanup == devComm)
    comm->pendingDevCommCleanup = nullptr;
  free(devComm);
  return flagcxSuccess;
}

flagcxResult_t flagcxCommCloseRetiredDevComms(flagcxComm_t comm) {
  if (!comm || !comm->ipcClosingImports)
    return flagcxInvalidUsage;
  while (comm->retiredDevComms) {
    flagcxResult_t cleanupStatus =
        (flagcxDevCommDestroy(comm, comm->retiredDevComms));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  return flagcxSuccess;
}

// ==========================================================================
// DevMem lifecycle
// ==========================================================================

static void freeUnboundDevMem(flagcxDevMem_t handle) {
  pthread_mutex_destroy(&handle->cachedPtrMutex);
  free(handle);
}

static flagcxResult_t flagcxDevMemCreateImpl(flagcxComm_t comm, void *buff,
                                             size_t size, flagcxWindow_t win,
                                             int preparedIpcSlot,
                                             flagcxDevMem_t *devMem) {
  if (devMem == nullptr)
    return flagcxInvalidArgument;
  *devMem = nullptr;
  if (comm == nullptr)
    return flagcxInvalidArgument;
  FLAGCXCHECK(flagcxCommCheckSubmission(comm));
  flagcxResult_t localPrepare =
      buff == nullptr || size == 0 ? flagcxInvalidArgument : flagcxSuccess;
  if (win != nullptr && win->cleanupStarted)
    localPrepare = flagcxInvalidUsage;

  // A valid allocation may contain several separately registered Windows.
  // Validate the requested view before taking any IPC or Window references.
  const uintptr_t address = reinterpret_cast<uintptr_t>(buff);
  if (localPrepare == flagcxSuccess && size > UINTPTR_MAX - address)
    localPrepare = flagcxInvalidUsage;
  if (localPrepare == flagcxSuccess && win &&
      (win->userBase || win->userSize)) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(win->userBase);
    if (!base || win->userSize > UINTPTR_MAX - base || address < base ||
        address - base > win->userSize ||
        size > win->userSize - (address - base))
      localPrepare = flagcxInvalidUsage;
  }
  if (localPrepare == flagcxSuccess)
    localPrepare = flagcxCheckDeviceRequirements(comm);
  flagcxDevMem_t handle = nullptr;
  if (localPrepare == flagcxSuccess) {
    handle = (flagcxDevMem_t)malloc(sizeof(struct flagcxDevMemInternal));
    if (handle == nullptr) {
      localPrepare = flagcxSystemError;
    } else {
      memset(handle, 0, sizeof(struct flagcxDevMemInternal));
      if (pthread_mutex_init(&handle->cachedPtrMutex, NULL) != 0) {
        free(handle);
        handle = nullptr;
        localPrepare = flagcxSystemError;
      }
    }
  }
  if (localPrepare == flagcxSuccess) {
    handle->rawPtr = buff;
    handle->viewSize = size;
    handle->ipcIndex = -1;
    handle->runnerOwned = preparedIpcSlot >= 0;
  }

  // A subrange is valid only when its complete byte range lies inside the
  // exact flagcxMemAlloc allocation that contains its first byte. Unknown
  // pointers remain supported for the default/CCL backend.
  if (localPrepare == flagcxSuccess) {
    flagcxMemAllocationInfo allocation;
    flagcxResult_t allocationRes =
        globalMemAllocRegistry.findRange(buff, 1, &allocation);
    if (allocationRes == flagcxSuccess) {
      if (globalMemAllocRegistry.findRange(buff, size, &allocation) !=
          flagcxSuccess) {
        localPrepare = flagcxInvalidUsage;
      } else {
        handle->allocationTracked = true;
        handle->allocationBase = allocation.base;
        handle->allocationSize = allocation.size;
        handle->allocator = allocation.allocator;
        handle->allocBackend = allocation.backend;
      }
    } else if (allocationRes != flagcxInvalidUsage) {
      localPrepare = allocationRes;
    }
  }
  if (localPrepare != flagcxSuccess) {
    if (handle != nullptr)
      freeUnboundDevMem(handle);
    return localPrepare;
  }
  if (preparedIpcSlot >= 0 && win != nullptr) {
    freeUnboundDevMem(handle);
    return flagcxInvalidUsage;
  }
  if (win != nullptr) {
    if ((win->ownerComm != nullptr && win->ownerComm != comm) ||
        (win->vendorBase == nullptr && win->defaultBase == nullptr) ||
        (win->defaultBase != nullptr &&
         win->defaultBase->state == flagcxSymWindowCleanupRequired) ||
        win->devMemRefs == UINT32_MAX) {
      freeUnboundDevMem(handle);
      return flagcxInvalidUsage;
    }
    ++win->devMemRefs;
    handle->boundWindow = win;
  }
  if (preparedIpcSlot >= 0) {
    if (preparedIpcSlot >= comm->ipcTableCapacity) {
      freeUnboundDevMem(handle);
      return flagcxInvalidUsage;
    }
    auto &entry = comm->ipcTable[preparedIpcSlot];
    if (!entry.hasDeviceTables(comm->localRanks) || entry.ownerHeld ||
        entry.basePtr != buff || entry.size < size ||
        entry.hostPeerPtrs == nullptr || entry.refCount == SIZE_MAX) {
      freeUnboundDevMem(handle);
      return flagcxInvalidUsage;
    }
    ++entry.refCount;
    handle->ipcIndex = preparedIpcSlot;
  }
  handle->activeNext = comm->activeDevMems;
  comm->activeDevMems = handle;
  // Backend-specific creation
  {
    flagcxResult_t ret =
        devApiBackend->devMemCreate(comm, buff, size, win, handle);
    if (ret != flagcxSuccess) {
      WARN("flagcxDevMemCreate: %s backend failed (%d)", devApiBackend->name,
           ret);
      flagcxResult_t cleanup = flagcxDevMemDestroy(comm, handle);
      if (cleanup != flagcxSuccess) {
        *devMem = handle;
        return cleanup;
      }
      return ret;
    }
  }

  if (win != nullptr) {
    handle->gdaWindowNext = win->devMemViews;
    win->devMemViews = handle;
  }
  *devMem = handle;
  return flagcxSuccess;
}

extern "C" flagcxResult_t flagcxDevMemCreate(flagcxComm_t comm, void *buff,
                                             size_t size, flagcxWindow_t win,
                                             flagcxDevMem_t *devMem) {
  return flagcxDevMemCreateImpl(comm, buff, size, win, -1, devMem);
}

flagcxResult_t flagcxIpcWindowRegisterAndDevMemCreate(flagcxComm_t comm,
                                                      void *buff, size_t size,
                                                      flagcxDevMem_t *devMem) {
  if (comm == nullptr || devMem == nullptr)
    return flagcxInvalidArgument;
  *devMem = nullptr;
  auto ipc = flagcxCommWindowRegisterIpcInternal(comm, buff, size, true);
  int slot = ipc.slot;
  flagcxResult_t local = ipc.result();
  flagcxResult_t common = local;
  if (common == flagcxSuccess)
    local = flagcxDevMemCreateImpl(comm, buff, size, nullptr, slot, devMem);
  else
    local = common;
  if (local == flagcxSuccess && (*devMem == nullptr || !(*devMem)->hasWindow))
    local = *devMem == nullptr ? flagcxSystemError : flagcxNotSupported;
  FLAGCXCHECK(flagcxConvergeBootstrapStatus(comm, local, &common));
  if (common == flagcxSuccess)
    return flagcxSuccess;

  // Every rank closes its imported mapping before any caller may free its
  // exporter allocation during the collective creation rollback.
  flagcxResult_t cleanup = flagcxSuccess;
  if (*devMem != nullptr) {
    cleanup = flagcxDevMemDestroy(comm, *devMem);
    if (cleanup == flagcxSuccess)
      *devMem = nullptr;
  } else if (slot >= 0) {
    cleanup = releaseIpcTableSlot(comm, slot);
  }
  flagcxResult_t commonCleanup = flagcxSuccess;
  FLAGCXCHECK(flagcxConvergeBootstrapStatus(comm, cleanup, &commonCleanup));
  return commonCleanup != flagcxSuccess ? commonCleanup : common;
}

extern "C" flagcxResult_t flagcxDevMemDestroy(flagcxComm_t comm,
                                              flagcxDevMem_t devMem) {
  if (devMem == nullptr)
    return flagcxSuccess;
  if (comm == nullptr)
    return flagcxInvalidArgument;

  devMem->cleanupStarted = true;
  if (!devMem->backendDestroyed) {
    {
      flagcxResult_t cleanupStatus =
          (devApiBackend->devMemDestroy(comm, devMem));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    devMem->backendDestroyed = true;
  }

  flagcxWindow_t hostWindow = devMem->boundWindow;
  if (hostWindow != nullptr) {
    flagcxDevMem_t *link = &hostWindow->devMemViews;
    while (*link != nullptr && *link != devMem)
      link = &(*link)->gdaWindowNext;
    if (*link == devMem)
      *link = devMem->gdaWindowNext;
    devMem->gdaWindowNext = nullptr;
  }

  if (devMem->ipcIndex >= 0) {
    if (devMem->ipcIndex >= comm->ipcTableCapacity)
      return flagcxInvalidUsage;
    struct flagcxIpcTableEntry *ipcEntry = &comm->ipcTable[devMem->ipcIndex];
    if (ipcEntry->refCount == 0)
      return flagcxInvalidUsage;
    if (ipcEntry->refCount == 1 && !ipcEntry->ownerHeld) {
      ipcEntry->refCount = 0;
      flagcxResult_t release = flagcxCommRetireIpcSlot(comm, devMem->ipcIndex);
      if (release != flagcxSuccess) {
        ipcEntry->refCount = 1;
        return release;
      }
    } else {
      --ipcEntry->refCount;
    }
  }
  devMem->ipcIndex = -1;
  if (devMem->cachedDevicePtr != nullptr) {
    {
      flagcxResult_t cleanupStatus = (flagcxCommReleaseBuffer(
          comm, devMem->cachedDevicePtr, flagcxInternalBufferDevice));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    devMem->cachedDevicePtr = nullptr;
  }
  if (devMem->segmentedPeerLayouts != nullptr) {
    {
      flagcxResult_t cleanupStatus = (flagcxCommReleaseBuffer(
          comm, devMem->segmentedPeerLayouts, flagcxInternalBufferDevice));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    devMem->segmentedPeerLayouts = nullptr;
  }
  if (devMem->boundWindow != nullptr) {
    --devMem->boundWindow->devMemRefs;
    devMem->boundWindow = nullptr;
  }
  flagcxDevMem_t *link = &comm->activeDevMems;
  while (*link != nullptr && *link != devMem)
    link = &(*link)->activeNext;
  if (*link == devMem)
    *link = devMem->activeNext;
  pthread_mutex_destroy(&devMem->cachedPtrMutex);
  free(devMem);
  return flagcxSuccess;
}

// ==========================================================================
// Device Pointer API
// ==========================================================================

extern "C" flagcxResult_t flagcxDevCommGetDevicePtr(flagcxDevComm_t devComm,
                                                    void **devPtr) {
  if (devPtr)
    *devPtr = nullptr;
  if (devComm == nullptr || devComm->cleanupStarted)
    return flagcxInvalidUsage;
  return devApiBackend->devCommGetDevicePtr(devComm, devPtr);
}

extern "C" flagcxResult_t flagcxDevCommFreeDevicePtr(flagcxDevComm_t devComm) {
  return devApiBackend->devCommFreeDevicePtr(devComm);
}

extern "C" flagcxResult_t flagcxDevMemGetDevicePtr(flagcxDevMem_t devMem,
                                                   void **devPtr) {
  if (devPtr)
    *devPtr = nullptr;
  if (devMem == nullptr || devMem->cleanupStarted)
    return flagcxInvalidUsage;
  return devApiBackend->devMemGetDevicePtr(devMem, devPtr);
}

extern "C" flagcxResult_t flagcxDevMemFreeDevicePtr(flagcxDevMem_t devMem) {
  return devApiBackend->devMemFreeDevicePtr(devMem);
}

// ==========================================================================
// Comm-level cleanup — called from flagcxCommDestroy in flagcx.cc
// ==========================================================================

extern "C" flagcxResult_t flagcxCommCleanup(flagcxComm_t comm) {
  return devApiBackend->commCleanup(comm);
}

flagcxResult_t flagcxCommQuiesce(flagcxComm_t comm) {
  if (comm == nullptr)
    return flagcxSuccess;
  // Backend producers (notably device FIFOs) feed the common RMA proxy. Drain
  // them first so already-accepted device work can still be enqueued.
  if (devApiBackend->commQuiesce != nullptr) {
    flagcxResult_t cleanupStatus = (devApiBackend->commQuiesce(comm));
    FLAGCXCHECK(cleanupStatus);
    if (cleanupStatus == flagcxInProgress)
      return cleanupStatus;
  }
  if (comm->heteroComm != nullptr) {
    {
      flagcxResult_t cleanupStatus =
          (flagcxHeteroRmaProxyQuiesce(comm->heteroComm));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
    comm->heteroComm->oneSideQuiesced = true;
  }
  return flagcxSuccess;
}

// ==========================================================================
// IPC table cleanup — called after hetero resources stop using the mappings,
// while the owning communicator and device adaptor are still alive.
// ==========================================================================

flagcxResult_t flagcxCommCleanupIpcTable(flagcxComm_t comm) {
  if (comm == nullptr)
    return flagcxSuccess;
  for (int k = 0; k < comm->ipcTableCapacity; k++) {
    struct flagcxIpcTableEntry *e = &comm->ipcTable[k];
    if (e->refCount != 0)
      return flagcxInvalidUsage;
    {
      flagcxResult_t cleanupStatus = (releaseIpcTableSlot(comm, k));
      FLAGCXCHECK(cleanupStatus);
      if (cleanupStatus == flagcxInProgress)
        return cleanupStatus;
    }
  }
  return flagcxSuccess;
}

flagcxResult_t releaseIpcTableSlot(flagcxComm_t comm, int slot) {
  if (comm == nullptr || slot < 0 || slot >= comm->ipcTableCapacity)
    return flagcxInvalidArgument;
  return releaseIpcTableEntry(&comm->ipcTable[slot], comm);
}

flagcxResult_t releaseIpcTableEntry(struct flagcxIpcTableEntry *e,
                                    flagcxComm_t comm) {
  if (e == nullptr)
    return flagcxInvalidArgument;
  if (e->refCount != 0)
    return flagcxInvalidUsage;
  // Once teardown starts, no caller may consume or deduplicate this mapping.
  // Failed closes/frees retain ownership, but never restore readiness.
  e->inUse = false;
  e->devPeerLayouts = nullptr;
  if (e->hostPeerBasePtrs != nullptr) {
    for (int i = 0; i < e->nPeers; i++) {
      if (e->hostPeerBasePtrs[i] != nullptr) {
        flagcxResult_t result =
            deviceAdaptor->ipcMemHandleClose(e->hostPeerBasePtrs[i]);
        if (result != flagcxSuccess)
          return result;
        e->hostPeerBasePtrs[i] = nullptr;
      }
    }
    free(e->hostPeerBasePtrs);
    e->hostPeerBasePtrs = nullptr;
  }
  if (e->devPeerPtrs != nullptr) {
    flagcxResult_t result =
        e->ownership == flagcxBufferInternal
            ? flagcxCommReleaseBuffer(comm, e->devPeerPtrs,
                                      flagcxInternalBufferDevice)
            : deviceAdaptor->deviceFree(e->devPeerPtrs, flagcxMemDevice,
                                        nullptr);
    if (result != flagcxSuccess)
      return result;
    e->devPeerPtrs = nullptr;
  }
  free(e->hostPeerPtrs);
  e->hostPeerPtrs = nullptr;
  e->basePtr = nullptr;
  e->size = 0;
  e->nPeers = 0;
  e->refCount = 0;
  e->inUse = false;
  e->ownerHeld = false;
  e->ownership = flagcxBufferExternal;
  return flagcxSuccess;
}

// ==========================================================================
// IPC peer pointer exchange
// ==========================================================================

struct flagcxIpcPeerDesc {
  flagcxIpcHandleData handleData;
  size_t handleSize;
  size_t allocationSize;
  size_t userOffset;
  size_t userSize;
  bool valid;
};

flagcxResult_t flagcxGetIpcExportRange(const void *buff, size_t size,
                                       void **exportBase,
                                       size_t *allocationSize,
                                       size_t *userOffset) {
  if (buff == nullptr || size == 0 || exportBase == nullptr ||
      allocationSize == nullptr || userOffset == nullptr)
    return flagcxInvalidArgument;

  *exportBase = const_cast<void *>(buff);
  *allocationSize = size;
  *userOffset = 0;
  if (deviceAdaptor->getAddressRange == nullptr)
    return flagcxSuccess;

  void *allocationBase = nullptr;
  size_t queriedSize = 0;
  flagcxResult_t res =
      deviceAdaptor->getAddressRange(buff, &allocationBase, &queriedSize);
  if (res == flagcxNotSupported)
    return flagcxSuccess;
  if (res != flagcxSuccess)
    return res;

  uintptr_t userAddress = reinterpret_cast<uintptr_t>(buff);
  uintptr_t baseAddress = reinterpret_cast<uintptr_t>(allocationBase);
  if (allocationBase == nullptr || userAddress < baseAddress) {
    WARN("IPC allocation range does not contain buffer %p (base %p)", buff,
         allocationBase);
    return flagcxInvalidUsage;
  }
  size_t offset = userAddress - baseAddress;
  if (offset > queriedSize || size > queriedSize - offset) {
    WARN("IPC buffer %p size %zu exceeds allocation %p size %zu", buff, size,
         allocationBase, queriedSize);
    return flagcxInvalidUsage;
  }

  *exportBase = allocationBase;
  *allocationSize = queriedSize;
  *userOffset = offset;
  return flagcxSuccess;
}

flagcxResult_t flagcxResolveIpcPeerAddress(void *importedBase,
                                           size_t allocationSize,
                                           size_t userOffset, size_t userSize,
                                           void **peerPtr) {
  if (importedBase == nullptr || allocationSize == 0 || userSize == 0 ||
      peerPtr == nullptr)
    return flagcxInvalidArgument;
  *peerPtr = nullptr;

  if (userOffset > allocationSize || userSize > allocationSize - userOffset) {
    WARN("IPC user range offset %zu size %zu exceeds allocation size %zu",
         userOffset, userSize, allocationSize);
    return flagcxInvalidUsage;
  }
  uintptr_t mappingBase = reinterpret_cast<uintptr_t>(importedBase);
  if (userOffset > UINTPTR_MAX - mappingBase ||
      userSize > UINTPTR_MAX - mappingBase - userOffset) {
    WARN("IPC peer mapping address overflow for base %p offset %zu",
         importedBase, userOffset);
    return flagcxInvalidUsage;
  }

  *peerPtr = reinterpret_cast<void *>(mappingBase + userOffset);
  return flagcxSuccess;
}

flagcxResult_t flagcxConvergeBootstrapStatus(flagcxComm_t comm,
                                             flagcxResult_t local,
                                             flagcxResult_t *common) {
  if (comm == nullptr || comm->bootstrap == nullptr || common == nullptr ||
      comm->rank < 0 || comm->rank >= comm->nranks || comm->nranks <= 0)
    return flagcxInvalidArgument;

  return bootstrapConvergeStatus(comm->bootstrap, comm->rank, comm->nranks,
                                 local, common);
}

static flagcxResult_t flagcxGrowIpcTable(flagcxComm_t comm) {
  if (comm == nullptr || comm->ipcTableCapacity <= 0 ||
      comm->ipcTableCapacity > INT_MAX / 2)
    return flagcxNotSupported;
  const int newCapacity = comm->ipcTableCapacity * 2;
  auto *entries = static_cast<flagcxIpcTableEntry *>(
      calloc(static_cast<size_t>(newCapacity), sizeof(flagcxIpcTableEntry)));
  if (entries == nullptr)
    return flagcxSystemError;
  memcpy(entries, comm->ipcTable,
         static_cast<size_t>(comm->ipcTableCapacity) * sizeof(*entries));
  flagcxIpcTableEntry *old = comm->ipcTable;
  comm->ipcTable = entries;
  comm->ipcTableCapacity = newCapacity;
  if (comm->heteroComm != nullptr) {
    comm->heteroComm->ipcTable = entries;
    comm->heteroComm->ipcTableSize = newCapacity;
  }
  if (old != comm->ipcTableInline)
    free(old);
  return flagcxSuccess;
}

flagcxIpcBuildResult buildIpcPeerPointers(flagcxComm_t comm, void *buff,
                                          size_t size) {
  flagcxResult_t res = flagcxSuccess;
  int slot = -1;
  for (int k = 0; k < comm->ipcTableCapacity; k++) {
    if (!comm->ipcTable[k].inUse && !comm->ipcTable[k].ownerHeld &&
        comm->ipcTable[k].refCount == 0 &&
        comm->ipcTable[k].basePtr == nullptr &&
        comm->ipcTable[k].hostPeerPtrs == nullptr &&
        comm->ipcTable[k].hostPeerBasePtrs == nullptr &&
        comm->ipcTable[k].devPeerPtrs == nullptr) {
      slot = k;
      break;
    }
  }
  if (slot < 0) {
    res = flagcxGrowIpcTable(comm);
    if (res == flagcxSuccess)
      slot = comm->ipcTableCapacity / 2;
  }

  if (slot >= 0) {
    auto &entry = comm->ipcTable[slot];
    entry.basePtr = buff;
    entry.size = size;
    entry.nPeers = comm->localRanks;
    // A reserved or partial entry is not a usable device view.
    entry.inUse = false;
  }

  int myRank = comm->rank;
  int nRanks = comm->nranks;
  int localRanks = comm->localRanks;
  int *localRankToRank = comm->localRankToRank;

  struct flagcxIpcPeerDesc *allDescs = nullptr;
  void **hostPeerPtrs = nullptr;
  void **hostPeerBasePtrs = nullptr;
  void **devPeerPtrs = nullptr;
  // Keep the pointer array at the front for existing consumers. The same
  // allocation owns the aligned layout array on both host and device.
  static_assert(sizeof(void *) % alignof(flagcxPeerLayout) == 0,
                "IPC pointer table must end on a peer layout boundary");
  constexpr size_t bytesPerPeer = sizeof(void *) + sizeof(flagcxPeerLayout);
  size_t tableBytes = 0;
  if (localRanks <= 0 || size_t(localRanks) > SIZE_MAX / bytesPerPeer ||
      !localRankToRank)
    res = flagcxInvalidArgument;
  else
    tableBytes = size_t(localRanks) * bytesPerPeer;
  flagcxPeerLayout *hostLayouts = nullptr;

  // Step 1: Get IPC handle for existing user buffer.
  struct flagcxIpcPeerDesc myIpcDesc;
  memset(&myIpcDesc, 0, sizeof(myIpcDesc));
  void *exportBase = buff;
  if (res == flagcxSuccess)
    res = flagcxGetIpcExportRange(buff, size, &exportBase,
                                  &myIpcDesc.allocationSize,
                                  &myIpcDesc.userOffset);
  if (res != flagcxSuccess) {
    WARN("buildIpcPeerPointers: cannot resolve allocation range for buff %p",
         buff);
  } else {
    INFO(FLAGCX_INIT,
         "buildIpcPeerPointers: buff=%p size=%zu exportBase=%p "
         "allocationSize=%zu userOffset=%zu",
         buff, size, exportBase, myIpcDesc.allocationSize,
         myIpcDesc.userOffset);
  }

  // Export lazily from the allocation base. globalRegPool entries describe
  // page-aligned registration ranges and may span more than one allocation,
  // so they cannot safely cache a single IPC handle.
  if (res == flagcxSuccess) {
    size_t ipcSize = 0;
    flagcxIpcMemHandle_t handlePtr = NULL;
    res = deviceAdaptor->ipcMemHandleCreate(&handlePtr, &ipcSize);
    if (res != flagcxSuccess) {
      WARN("buildIpcPeerPointers: ipcMemHandleCreate failed");
      if (handlePtr != NULL)
        deviceAdaptor->ipcMemHandleFree(handlePtr);
    } else if (handlePtr == NULL || ipcSize == 0 ||
               ipcSize > sizeof(myIpcDesc.handleData)) {
      WARN("buildIpcPeerPointers: IPC handle size %zu exceeds storage %zu",
           ipcSize, sizeof(myIpcDesc.handleData));
      if (handlePtr != NULL)
        deviceAdaptor->ipcMemHandleFree(handlePtr);
      res = flagcxNotSupported;
    } else {
      res = deviceAdaptor->ipcMemHandleGet(handlePtr, exportBase);
      if (res != flagcxSuccess) {
        WARN("buildIpcPeerPointers: ipcMemHandleGet failed for allocation %p",
             exportBase);
      } else {
        res = flagcxStoreIpcHandle(&myIpcDesc.handleData, handlePtr, ipcSize);
        if (res != flagcxSuccess) {
          WARN("buildIpcPeerPointers: cannot store IPC handle of size %zu",
               ipcSize);
        } else {
          myIpcDesc.handleSize = ipcSize;
          myIpcDesc.userSize = size;
          myIpcDesc.valid = true;
        }
      }
      deviceAdaptor->ipcMemHandleFree(handlePtr);
    }
  }

  // Step 2: All-gather IPC descriptors across local ranks
  allDescs = (struct flagcxIpcPeerDesc *)malloc(
      nRanks * sizeof(struct flagcxIpcPeerDesc));
  // Converge every rank-local preparation result before any rank enters the
  // descriptor metadata exchange. In particular, a failed export must not be
  // represented as an invalid descriptor while peers proceed to all-gather.
  flagcxResult_t localPrepare = res;
  if (localPrepare == flagcxSuccess && slot < 0)
    localPrepare = flagcxNotSupported;
  if (localPrepare == flagcxSuccess && allDescs == nullptr)
    localPrepare = flagcxSystemError;
  flagcxResult_t commonPrepare = flagcxSuccess;
  FLAGCXCHECKGOTO(
      flagcxConvergeBootstrapStatus(comm, localPrepare, &commonPrepare), res,
      fail);
  if (commonPrepare != flagcxSuccess) {
    res = commonPrepare;
    goto fail;
  }
  memset(allDescs, 0, nRanks * sizeof(struct flagcxIpcPeerDesc));
  allDescs[myRank] = myIpcDesc;

  FLAGCXCHECKGOTO(bootstrapCollAllGather(comm->bootstrap, allDescs,
                                         sizeof(struct flagcxIpcPeerDesc)),
                  res, fail);

  // IPC export is optional, but every local rank must make the same decision
  // before any peer starts opening handles. In particular, do not return
  // before the all-gather when one rank cannot export its allocation; that
  // would leave its local peers blocked in this collective.
  for (int lr = 0; lr < localRanks; lr++) {
    int globalR = localRankToRank[lr];
    if (globalR < 0 || globalR >= nRanks) {
      res = flagcxInvalidUsage;
      goto fail;
    }
    struct flagcxIpcPeerDesc *pd = &allDescs[globalR];
    if (!pd->valid) {
      INFO(FLAGCX_INIT,
           "buildIpcPeerPointers: rank %d has no exportable IPC handle; "
           "disabling IPC for this local group",
           globalR);
      res = flagcxNotSupported;
      goto fail;
    }
    if (pd->handleSize == 0 || pd->handleSize > sizeof(pd->handleData) ||
        pd->userOffset > pd->allocationSize ||
        pd->userSize > pd->allocationSize - pd->userOffset) {
      WARN("buildIpcPeerPointers: rank %d reported an invalid IPC range "
           "(handleSize=%zu allocationSize=%zu userOffset=%zu userSize=%zu)",
           globalR, pd->handleSize, pd->allocationSize, pd->userOffset,
           pd->userSize);
      res = flagcxInvalidUsage;
      goto fail;
    }
  }

  // Step 3: Open peer IPC handles
  hostPeerPtrs = (void **)calloc(1, tableBytes);
  if (!hostPeerPtrs) {
    res = flagcxSystemError;
    goto fail;
  }
  hostLayouts = reinterpret_cast<flagcxPeerLayout *>(hostPeerPtrs + localRanks);
  hostPeerBasePtrs = (void **)malloc(localRanks * sizeof(void *));
  if (!hostPeerBasePtrs) {
    res = flagcxSystemError;
    goto fail;
  }
  memset(hostPeerBasePtrs, 0, localRanks * sizeof(void *));

  comm->ipcTable[slot].hostPeerPtrs = hostPeerPtrs;
  comm->ipcTable[slot].hostPeerBasePtrs = hostPeerBasePtrs;
  for (int lr = 0; lr < localRanks; lr++) {
    int globalR = localRankToRank[lr];
    hostLayouts[lr] = {0, allDescs[globalR].userSize};
    if (globalR == myRank) {
      hostPeerPtrs[lr] = buff;
    } else {
      struct flagcxIpcPeerDesc *pd = &allDescs[globalR];
      if (pd->valid && deviceAdaptor->ipcMemHandleOpen) {
        void *peerPtr = nullptr;
        flagcxIpcMemHandle_t handlePtr = (flagcxIpcMemHandle_t)&pd->handleData;
        res = deviceAdaptor->ipcMemHandleOpen(handlePtr, &peerPtr);
        hostPeerBasePtrs[lr] = peerPtr;
        if (res != flagcxSuccess) {
          WARN("buildIpcPeerPointers: ipcMemHandleOpen failed for rank %d",
               globalR);
          goto fail;
        }
        FLAGCXCHECKGOTO(flagcxResolveIpcPeerAddress(
                            peerPtr, pd->allocationSize, pd->userOffset,
                            pd->userSize, &hostPeerPtrs[lr]),
                        res, fail);
      } else {
        hostPeerPtrs[lr] = nullptr;
      }
    }
  }

  free(allDescs);
  allDescs = nullptr;

  // Publish the pointers and bounds together, after the entire copy succeeds.
  FLAGCXCHECKGOTO(deviceAdaptor->deviceMalloc((void **)&devPeerPtrs, tableBytes,
                                              flagcxMemDevice, NULL),
                  res, fail);
  if (!devPeerPtrs) {
    res = flagcxSystemError;
    goto fail;
  }
  FLAGCXCHECKGOTO(
      deviceAdaptor->deviceMemcpy(devPeerPtrs, hostPeerPtrs, tableBytes,
                                  flagcxMemcpyHostToDevice, NULL, NULL),
      res, fail);

  // Store in comm->ipcTable
  comm->ipcTable[slot].hostPeerPtrs = hostPeerPtrs;
  comm->ipcTable[slot].hostPeerBasePtrs = hostPeerBasePtrs;
  comm->ipcTable[slot].devPeerPtrs = devPeerPtrs;
  comm->ipcTable[slot].devPeerLayouts =
      reinterpret_cast<const flagcxPeerLayout *>(devPeerPtrs + localRanks);
  comm->ipcTable[slot].nPeers = localRanks;
  comm->ipcTable[slot].basePtr = buff;
  comm->ipcTable[slot].size = size;
  comm->ipcTable[slot].refCount = 0;
  comm->ipcTable[slot].inUse = true;
  comm->ipcTable[slot].ownerHeld = false;

  INFO(FLAGCX_INIT,
       "buildIpcPeerPointers: rank %d slot %d buff=%p devPeerPtrs=%p", myRank,
       slot, buff, (void *)devPeerPtrs);
  for (int lr = 0; lr < localRanks; lr++) {
    INFO(FLAGCX_INIT,
         "buildIpcPeerPointers:   hostPeerPtrs[%d]=%p mappingBase=%p", lr,
         hostPeerPtrs[lr], hostPeerBasePtrs[lr]);
  }
  return {flagcxSuccess, flagcxSuccess, slot};

fail:
  free(allDescs);
  flagcxResult_t cleanup = flagcxSuccess;
  if (slot >= 0) {
    auto &entry = comm->ipcTable[slot];
    entry.hostPeerPtrs = hostPeerPtrs;
    entry.hostPeerBasePtrs = hostPeerBasePtrs;
    entry.devPeerPtrs = devPeerPtrs;
    entry.inUse = false;
    cleanup = releaseIpcTableSlot(comm, slot);
    if (cleanup != flagcxSuccess)
      WARN("buildIpcPeerPointers: build failed (%d), cleanup retained slot %d "
           "(%d)",
           res, slot, cleanup);
  }
  return {res, cleanup, cleanup == flagcxSuccess ? -1 : slot};
}

flagcxIpcBuildResult flagcxCommWindowRegisterIpcInternal(flagcxComm_t comm,
                                                         void *buff,
                                                         size_t size,
                                                         bool uniRunnerIpc) {
  if (comm == nullptr)
    return {flagcxInvalidArgument, flagcxSuccess, -1};
  flagcxResult_t common = flagcxSuccess;
  flagcxResult_t local =
      buff == nullptr || size == 0 ? flagcxInvalidArgument : flagcxSuccess;
  // For combined registration and DevMem creation, agree on eligibility
  // before exporting any IPC handle. Standalone registration is unaffected.
  if (uniRunnerIpc && local == flagcxSuccess) {
    local = flagcxCommCheckSubmission(comm);
    if (local == flagcxSuccess)
      local = flagcxCheckDeviceRequirements(comm);
  }
  flagcxResult_t agreement =
      flagcxConvergeBootstrapStatus(comm, local, &common);
  if (agreement != flagcxSuccess || common != flagcxSuccess)
    return {agreement != flagcxSuccess ? agreement : common,
            agreement != flagcxSuccess ? agreement : flagcxSuccess, -1};

  auto result = buildIpcPeerPointers(comm, buff, size);
  if (result.slot >= 0)
    for (auto *node = comm->internalBuffers; node; node = node->next)
      if (node->pointer == buff) {
        comm->ipcTable[result.slot].ownership = flagcxBufferInternal;
        break;
      }
  agreement = flagcxConvergeBootstrapStatus(comm, result.buildStatus, &common);
  if (agreement != flagcxSuccess || common != flagcxSuccess) {
    // Successful ranks roll back too. A builder that already failed cleanup
    // keeps its exact partial slot for the owner rather than discarding it.
    if (result.buildStatus == flagcxSuccess && result.slot >= 0) {
      result.cleanupStatus = releaseIpcTableSlot(comm, result.slot);
      if (result.cleanupStatus == flagcxSuccess)
        result.slot = -1;
      else
        comm->ipcTable[result.slot].inUse = false;
    }
    result.buildStatus = agreement != flagcxSuccess ? agreement : common;
    if (agreement == flagcxSuccess) {
      agreement =
          flagcxConvergeBootstrapStatus(comm, result.cleanupStatus, &common);
      result.cleanupStatus = agreement != flagcxSuccess ? agreement : common;
    } else {
      // Lost agreement cannot establish that peers closed their imports.
      result.cleanupStatus = agreement;
    }
  }
  if (result.slot >= 0)
    comm->ipcTable[result.slot].ownerHeld = !uniRunnerIpc;
  return result;
}

// ==========================================================================
// Communicator property query
// ==========================================================================

flagcxResult_t flagcxCommQueryProperties(flagcxComm_t comm,
                                         flagcxCommProperties_t *props) {
  if (comm == nullptr || props == nullptr) {
    return flagcxInvalidArgument;
  }
  memset(props, 0, sizeof(*props));

  // Baseline fields (always available)
  props->rank = comm->rank;
  props->nRanks = comm->nranks;
  props->deviceId = comm->heteroComm ? comm->heteroComm->cudaDev : -1;

  // Query multicast support via adaptor
#ifdef FLAGCX_DEVICE_API_VENDOR
  props->vendorDeviceApiSupport = true;
#else
  props->vendorDeviceApiSupport = false;
#endif
  int mcSupported = 0;
  if (deviceAdaptor->symMulticastSupported)
    deviceAdaptor->symMulticastSupported(&mcSupported);
  props->multicastSupport = (mcSupported != 0);
  props->netType = flagcxNetTypeNone;

  return flagcxSuccess;
}

// ==========================================================================
// Barrier requirement stubs (resource-handle model not yet implemented)
// ==========================================================================

flagcxResult_t
flagcxIntraBarrierCreateRequirement(flagcxTeam_t team, int nBarriers,
                                    flagcxIntraBarrierHandle_t *outHandle,
                                    flagcxDevCommRequirements *outReq) {
  (void)team;
  (void)nBarriers;
  (void)outHandle;
  (void)outReq;
  return flagcxNotSupported;
}

flagcxResult_t flagcxInterBarrierCreateRequirement(
    flagcxComm_t comm, flagcxTeam_t team, int nBarriers,
    flagcxInterBarrierHandle_t *outHandle, flagcxDevCommRequirements *outReq) {
  (void)comm;
  (void)team;
  (void)nBarriers;
  (void)outHandle;
  (void)outReq;
  return flagcxNotSupported;
}
