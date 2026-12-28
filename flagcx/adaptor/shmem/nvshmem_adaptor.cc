/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * NVSHMEM Adaptor — implementation of flagcxShmemAdaptor_t for NVSHMEM.
 * Manages NVSHMEM lifecycle, symmetric heap allocations, and device comm
 * state (signals, counters, barriers, teams).
 ************************************************************************/

#include "nvshmem_adaptor.h"
#include "shmem_adaptor.h"

#include "device_api/shmem_init.h"
#include "flagcx_kernel_internal.h"
#include "global_comm.h"

#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <nvshmem.h>
#include <nvshmemx.h>

// ============================================================
// Internal state for one devComm backed by NVSHMEM
// ============================================================

// ============================================================
// Lifecycle: reference-counted init/finalize
// ============================================================
static flagcxShmemRuntime shmemRuntime{};

static flagcxResult_t nvshmemAdaptorInit(int rank, int nranks, void *handle) {
  if (shmemRuntime.failed)
    return flagcxInternalError;
  // Acquire a runtime reference on every PE before checking the layout.
  // Finalize is collective, so a local mismatch must not release it here.
  (void)rank;
  (void)nranks;
  (void)handle;
  if (shmemRuntime.refs == 0) {
    nvshmem_init();
    if (nvshmemx_init_status() == NVSHMEM_STATUS_NOT_INITIALIZED)
      return flagcxInternalError;
  }
  ++shmemRuntime.refs;
  return flagcxSuccess;
}

static flagcxResult_t nvshmemAdaptorFinalize() {
  if (shmemRuntime.refs > 0 && --shmemRuntime.refs == 0) {
    nvshmem_finalize();
  }
  return flagcxSuccess;
}

// ============================================================
// Symmetric memory management
// ============================================================
static flagcxResult_t nvshmemAdaptorMalloc(void **ptr, size_t size) {
  if (shmemRuntime.failed)
    return flagcxInternalError;
  *ptr = nvshmem_malloc(size);
  if (*ptr == nullptr)
    return flagcxSystemError;
  cudaMemset(*ptr, 0, size);
  return flagcxSuccess;
}

static flagcxResult_t nvshmemAdaptorFree(void *ptr) {
  nvshmem_free(ptr);
  return flagcxSuccess;
}

// ============================================================
// Device Comm Create
// ============================================================
static flagcxResult_t
nvshmemAdaptorDevCommCreate(flagcxComm_t comm,
                            const struct flagcxDevCommRequirements *reqs,
                            size_t reqsSize, flagcxShmemComm_t *shmemComm) {
  if (comm == nullptr || reqs == nullptr || shmemComm == nullptr ||
      reqsSize < FLAGCX_DEV_COMM_REQUIREMENTS_LEGACY_SIZE)
    return flagcxInvalidArgument;
  *shmemComm = nullptr;

  flagcxShmemComm_t sc = nullptr;
  auto status = flagcxShmemAllocHostState(
      comm, comm->rank, comm->nranks, nvshmem_my_pe(), nvshmem_n_pes(),
      shmemRuntime.refs > 1 ? flagcxInvalidUsage : flagcxInternalError, sc);
  if (status != flagcxSuccess)
    return status;
  sc->intraTeam = NVSHMEM_TEAM_INVALID;
  sc->interTeam = NVSHMEM_TEAM_INVALID;

  sc->rank = comm->rank;
  sc->nRanks = comm->nranks;
  sc->intraRank = comm->localRank;
  sc->intraSize = comm->localRanks;

  sc->signalCount = reqs->interSignalCount;
  sc->counterCount = reqs->interCounterCount;
  int contextCount =
      (reqs->interContextCount > 0) ? reqs->interContextCount : 1;

  status = flagcxShmemStatus(comm, [&]() -> flagcxResult_t {
    // Signal buffer (symmetric heap, remote-writable), partitioned by logical
    // context as [contextCount][signalCount].
    if (sc->signalCount > 0) {
      size_t signalEntries = (size_t)contextCount * (size_t)sc->signalCount;
      size_t signalBytes = signalEntries * sizeof(uint64_t);
      sc->signalBuffer = (uint64_t *)nvshmem_malloc(signalBytes);
      if (!sc->signalBuffer) {
        return flagcxSystemError;
      }
      if (cudaMemset(sc->signalBuffer, 0, signalBytes) != cudaSuccess)
        return flagcxSystemError;
    }

    // Counter buffer (local device memory), partitioned by logical context.
    if (sc->counterCount > 0) {
      size_t counterEntries = (size_t)contextCount * (size_t)sc->counterCount;
      size_t counterBytes = counterEntries * sizeof(uint64_t);
      if (cudaMalloc(&sc->counterBuffer, counterBytes) != cudaSuccess) {
        return flagcxSystemError;
      }
      if (cudaMemset(sc->counterBuffer, 0, counterBytes) != cudaSuccess)
        return flagcxSystemError;
    }

    // Shadow buffer (local device memory), partitioned by logical context.
    if (sc->signalCount > 0) {
      size_t shadowEntries = (size_t)contextCount * (size_t)sc->signalCount;
      size_t shadowBytes = shadowEntries * sizeof(uint64_t);
      if (cudaMalloc(&sc->shadowBuffer, shadowBytes) != cudaSuccess) {
        return flagcxSystemError;
      }
      if (cudaMemset(sc->shadowBuffer, 0, shadowBytes) != cudaSuccess)
        return flagcxSystemError;
    }

    if (sc->intraSize > 0 && sc->nRanks % sc->intraSize != 0) {
      WARN(
          "nvshmem devCommCreate: nRanks (%d) not divisible by intraSize (%d); "
          "non-uniform topologies are not supported",
          sc->nRanks, sc->intraSize);
      return flagcxSystemError;
    }

    // Grid sync state for multi-block barrier coordination
    // 3 barriers x (arrive[CTA_COUNT] + release[CTA_COUNT]) = 6*CTA_COUNT
    size_t gridSyncSize = 6 * FLAGCX_DEVICE_CTA_COUNT * sizeof(uint64_t);
    if (cudaMalloc(&sc->gridSyncState, gridSyncSize) != cudaSuccess) {
      return flagcxSystemError;
    }
    if (cudaMemset(sc->gridSyncState, 0, gridSyncSize) != cudaSuccess)
      return flagcxSystemError;
    return flagcxSuccess;
  }());
  if (status != flagcxSuccess)
    goto fail;

  status = flagcxShmemStatus(comm, [&]() -> flagcxResult_t {
    // Team creation: intra-node
    // NOTE: assumes uniform intra-node GPU count across all nodes.
    // Heterogeneous topologies are not supported by this strided team-split.
    int nodeId = (sc->intraSize > 0) ? sc->rank / sc->intraSize : 0;
    if (nvshmem_team_split_strided(NVSHMEM_TEAM_WORLD, nodeId * sc->intraSize,
                                   1, sc->intraSize, NULL, 0,
                                   &sc->intraTeam) != 0) {
      return flagcxSystemError;
    }
    return flagcxSuccess;
  }());
  if (status != flagcxSuccess)
    goto fail;

  status = flagcxShmemStatus(comm, [&]() -> flagcxResult_t {
    // Team creation: inter-node
    int interSize = sc->nRanks / sc->intraSize;
    if (interSize > 1) {
      if (nvshmem_team_split_strided(NVSHMEM_TEAM_WORLD, sc->intraRank,
                                     sc->intraSize, interSize, NULL, 0,
                                     &sc->interTeam) != 0) {
        return flagcxSystemError;
      }
    } else {
      sc->interTeam = NVSHMEM_TEAM_INVALID;
    }

    sc->worldTeam = NVSHMEM_TEAM_WORLD;
    return flagcxSuccess;
  }());
  if (status != flagcxSuccess)
    goto fail;

  *shmemComm = sc;
  return flagcxSuccess;

fail:
  // Return ownership only to the internal backend. Common creation rolls
  // back on every rank and retains incomplete cleanup for a later retry.
  *shmemComm = sc;
  return status;
}

// ============================================================
// Device Comm Destroy
// ============================================================
static flagcxResult_t
nvshmemAdaptorDevCommDestroy(flagcxShmemComm_t shmemComm) {
  if (shmemComm == nullptr)
    return flagcxSuccess;

  // Finish collective releases before any retryable local free.
  if (shmemComm->interTeam != NVSHMEM_TEAM_INVALID) {
    nvshmem_team_destroy(shmemComm->interTeam);
    shmemComm->interTeam = NVSHMEM_TEAM_INVALID;
  }
  if (shmemComm->intraTeam != NVSHMEM_TEAM_INVALID) {
    nvshmem_team_destroy(shmemComm->intraTeam);
    shmemComm->intraTeam = NVSHMEM_TEAM_INVALID;
  }
  if (shmemComm->signalBuffer) {
    nvshmem_free(shmemComm->signalBuffer);
    shmemComm->signalBuffer = nullptr;
  }
  if (shmemComm->gridSyncState) {
    if (cudaFree(shmemComm->gridSyncState) != cudaSuccess)
      return flagcxUnhandledDeviceError;
    shmemComm->gridSyncState = nullptr;
  }
  if (shmemComm->shadowBuffer) {
    if (cudaFree(shmemComm->shadowBuffer) != cudaSuccess)
      return flagcxUnhandledDeviceError;
    shmemComm->shadowBuffer = nullptr;
  }
  if (shmemComm->counterBuffer) {
    if (cudaFree(shmemComm->counterBuffer) != cudaSuccess)
      return flagcxUnhandledDeviceError;
    shmemComm->counterBuffer = nullptr;
  }
  delete shmemComm;
  return flagcxSuccess;
}

// ============================================================
// Global adaptor instance
// ============================================================
static flagcxShmemAdaptor_t nvshmemAdaptorInstance = {
    .name = "nvshmem",
    .init = nvshmemAdaptorInit,
    .finalize = nvshmemAdaptorFinalize,
    .malloc = nvshmemAdaptorMalloc,
    .free = nvshmemAdaptorFree,
    .devCommCreate = nvshmemAdaptorDevCommCreate,
    .devCommDestroy = nvshmemAdaptorDevCommDestroy,
    .runtime = &shmemRuntime,
};

flagcxShmemAdaptor_t *shmemAdaptor = &nvshmemAdaptorInstance;
