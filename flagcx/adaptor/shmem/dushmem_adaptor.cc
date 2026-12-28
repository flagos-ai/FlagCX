/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * DUSHMEM Adaptor — implementation of flagcxShmemAdaptor_t for DUSHMEM
 * (Sugon/HIP SHMEM runtime, DTK). Manages DUSHMEM lifecycle, symmetric
 * heap allocations, and device comm state (signals, counters, barriers,
 * teams).
 *
 * Initialization modes:
 *   - handle == nullptr: dushmem_init() with the environment-selected
 *     bootstrap (PMI/PMIx under an MPI launcher, or DUSHMEM_BOOTSTRAP=UID).
 *   - handle != nullptr: `handle` points to a dushmemx_uniqueid_t already
 *     exchanged out-of-band by the caller (e.g. through the FlagCX socket
 *     bootstrap); init uses DUSHMEMX_INIT_WITH_UNIQUEID.
 ************************************************************************/

#include "dushmem_adaptor.h"
#include "shmem_adaptor.h"

#include "device_api/shmem_init.h"
#include "flagcx_kernel_internal.h"
#include "global_comm.h"

#include <cstdio>
#include <cstring>
#include <dushmem.h>
#include <dushmemx.h>
#include <hip/hip_runtime.h>

// ============================================================
// Lifecycle: reference-counted init/finalize
// ============================================================
static int shmemInitRefCount = 0;

static flagcxResult_t dushmemAdaptorInit(int rank, int nranks, void *handle) {
  if (shmemInitRefCount > 0) {
    // DUSHMEM has no re-init: additional devComms join the existing world.
    if (dushmem_my_pe() != rank || dushmem_n_pes() != nranks) {
      WARN("dushmem init: already initialized with a different world "
           "(caller %d/%d, dushmem %d/%d)",
           rank, nranks, dushmem_my_pe(), dushmem_n_pes());
      return flagcxInvalidUsage;
    }
    shmemInitRefCount++;
    return flagcxSuccess;
  }
  if (handle != nullptr) {
    // UID mode: the caller borrowed a dushmemx_uniqueid_t obtained from the
    // bootstrap PE (usually rank 0 via dushmemx_get_uniqueid) and exchanged
    // it through FlagCX's own bootstrap.
    dushmemx_init_attr_t attr = DUSHMEMX_INIT_ATTR_INITIALIZER;
    dushmemx_set_attr_uniqueid_args(rank, nranks, (dushmemx_uniqueid_t *)handle,
                                    &attr);
    if (dushmemx_init_attr(DUSHMEMX_INIT_WITH_UNIQUEID, &attr) != 0)
      return flagcxInternalError;
  } else {
    // Default mode: let DUSHMEM pick the bootstrap from the environment
    // (DUSHMEM_BOOTSTRAP / DUSHMEM_BOOTSTRAP_PMI). Works under mpirun with
    // PMI, and with the UID bootstrap when so configured.
    dushmem_init();
  }

  // dushmemx_init_status() returns DUSHMEM_STATUS_NOT_INITIALIZED (0) before
  // init completes; any other value means the runtime is (at least partially)
  // initialized.
  if (dushmemx_init_status() == DUSHMEM_STATUS_NOT_INITIALIZED)
    return flagcxInternalError;
  // DUSHMEM bootstraps in two stages: init returns with IS_BOOTSTRAPPED and
  // the runtime deliberately defers common_init (get_cucontext reports
  // GPU_NOT_SELECTED on the first pass), completing it lazily inside the
  // next collective call. team_split does not trigger that lazy path and
  // would fail with "called before DUSHMEM initialization has completed",
  // so finish the second stage eagerly with the same barrier the DUSHMEM
  // init-status unit test uses.
  if (dushmemx_init_status() < DUSHMEM_STATUS_IS_INITIALIZED) {
    dushmem_barrier_all();
  }
  if (dushmemx_init_status() < DUSHMEM_STATUS_IS_INITIALIZED) {
    WARN("dushmem init: runtime stuck at status %d (expected >= %d)",
         dushmemx_init_status(), DUSHMEM_STATUS_IS_INITIALIZED);
    dushmem_finalize();
    return flagcxInternalError;
  }
  if (dushmem_my_pe() != rank || dushmem_n_pes() != nranks) {
    WARN("dushmem init: caller (rank %d/%d) does not match the initialized "
         "dushmem world (pe %d/%d)",
         rank, nranks, dushmem_my_pe(), dushmem_n_pes());
    dushmem_finalize();
    return flagcxInternalError;
  }
  shmemInitRefCount++;
  return flagcxSuccess;
}

static flagcxResult_t dushmemAdaptorFinalize() {
  if (shmemInitRefCount > 0 && --shmemInitRefCount == 0) {
    dushmem_finalize();
  }
  return flagcxSuccess;
}

// ============================================================
// Symmetric memory management
// ============================================================
static flagcxResult_t dushmemAdaptorMalloc(void **ptr, size_t size) {
  *ptr = dushmem_malloc(size);
  if (*ptr == nullptr)
    return flagcxSystemError;
  hipMemset(*ptr, 0, size);
  return flagcxSuccess;
}

static flagcxResult_t dushmemAdaptorFree(void *ptr) {
  dushmem_free(ptr);
  return flagcxSuccess;
}

// ============================================================
// Device Comm Create
// ============================================================
static flagcxResult_t
dushmemAdaptorDevCommCreate(flagcxComm_t comm,
                            const struct flagcxDevCommRequirements *reqs,
                            size_t reqsSize, flagcxShmemComm_t *shmemComm) {
  if (comm == nullptr || reqs == nullptr || shmemComm == nullptr ||
      reqsSize < FLAGCX_DEV_COMM_REQUIREMENTS_LEGACY_SIZE)
    return flagcxInvalidArgument;
  *shmemComm = nullptr;

  // Barrier state is allocated for FLAGCX_DEVICE_CTA_COUNT channels per kind.
  // Reject counts above that capacity instead of silently aliasing channels;
  // device-side barrier constructors trap on an out-of-range channel index.
  if (reqs->barrierCount < 0 || reqs->intraBarrierCount < 0 ||
      reqs->interBarrierCount < 0 ||
      reqs->barrierCount > FLAGCX_DEVICE_CTA_COUNT ||
      reqs->intraBarrierCount > FLAGCX_DEVICE_CTA_COUNT ||
      reqs->interBarrierCount > FLAGCX_DEVICE_CTA_COUNT) {
    WARN("dushmem devCommCreate: barrier channel counts (%d/%d/%d) outside "
         "[0, %d]",
         reqs->barrierCount, reqs->intraBarrierCount, reqs->interBarrierCount,
         FLAGCX_DEVICE_CTA_COUNT);
    return flagcxInvalidArgument;
  }

  auto *sc = new (std::nothrow) flagcxShmemCommInternal();
  auto status = flagcxShmemStatus(comm, sc ? flagcxSuccess : flagcxSystemError);
  if (status != flagcxSuccess) {
    delete sc;
    return status;
  }
  memset(sc, 0, sizeof(*sc));
  sc->intraTeam = DUSHMEM_TEAM_INVALID;
  sc->interTeam = DUSHMEM_TEAM_INVALID;

  sc->rank = comm->homoRank;
  sc->nRanks = comm->homoRanks;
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
      sc->signalBuffer = (uint64_t *)dushmem_malloc(signalBytes);
      if (!sc->signalBuffer) {
        return flagcxSystemError;
      }
      if (hipMemset(sc->signalBuffer, 0, signalBytes) != hipSuccess)
        return flagcxSystemError;
    }

    // Counter buffer (local device memory), partitioned by logical context.
    // CounterInc is issued with a device-side atomic fetch-add, so the buffer
    // does not need to be symmetric.
    if (sc->counterCount > 0) {
      size_t counterEntries = (size_t)contextCount * (size_t)sc->counterCount;
      size_t counterBytes = counterEntries * sizeof(uint64_t);
      if (hipMalloc(&sc->counterBuffer, counterBytes) != hipSuccess) {
        return flagcxSystemError;
      }
      if (hipMemset(sc->counterBuffer, 0, counterBytes) != hipSuccess)
        return flagcxSystemError;
    }

    // Shadow buffer (local device memory), partitioned by logical context.
    if (sc->signalCount > 0) {
      size_t shadowEntries = (size_t)contextCount * (size_t)sc->signalCount;
      size_t shadowBytes = shadowEntries * sizeof(uint64_t);
      if (hipMalloc(&sc->shadowBuffer, shadowBytes) != hipSuccess) {
        return flagcxSystemError;
      }
      if (hipMemset(sc->shadowBuffer, 0, shadowBytes) != hipSuccess)
        return flagcxSystemError;
    }

    if (sc->intraSize > 0 && sc->nRanks % sc->intraSize != 0) {
      WARN(
          "dushmem devCommCreate: nRanks (%d) not divisible by intraSize (%d); "
          "non-uniform topologies are not supported",
          sc->nRanks, sc->intraSize);
      return flagcxSystemError;
    }
    return flagcxSuccess;
  }());
  if (status != flagcxSuccess)
    goto fail;

  status = flagcxShmemStatus(comm, [&]() -> flagcxResult_t {
    // Per-channel CTA barrier state for intra/inter/world barriers.
    // This buffer must live on the DUSHMEM symmetric heap because the
    // implementation publishes arrivals with remote dushmemx_signal_op().
    // Layout per barrier kind:
    //   counter[nRanks][CTA_COUNT] + epoch[CTA_COUNT]
    // Keep the epoch row in the same allocation so group stride stays
    // (nRanks + 1) * CTA_COUNT on both host and device sides.
    size_t gridSyncEntries =
        3 * ((size_t)sc->nRanks + 1) * (size_t)FLAGCX_DEVICE_CTA_COUNT;
    size_t gridSyncSize = gridSyncEntries * sizeof(uint64_t);
    sc->gridSyncState = (uint64_t *)dushmem_malloc(gridSyncSize);
    if (!sc->gridSyncState) {
      WARN("dushmem devCommCreate: cannot allocate %zu bytes of symmetric "
           "heap for barrier state (nRanks=%d, CTA_COUNT=%d); consider "
           "increasing the DUSHMEM symmetric heap size",
           gridSyncSize, sc->nRanks, FLAGCX_DEVICE_CTA_COUNT);
      return flagcxSystemError;
    }
    if (hipMemset(sc->gridSyncState, 0, gridSyncSize) != hipSuccess)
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
    if (dushmem_team_split_strided(DUSHMEM_TEAM_WORLD, nodeId * sc->intraSize,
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
      if (dushmem_team_split_strided(DUSHMEM_TEAM_WORLD, sc->intraRank,
                                     sc->intraSize, interSize, NULL, 0,
                                     &sc->interTeam) != 0) {
        return flagcxSystemError;
      }
    } else {
      sc->interTeam = DUSHMEM_TEAM_INVALID;
    }

    sc->worldTeam = DUSHMEM_TEAM_WORLD;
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
dushmemAdaptorDevCommDestroy(flagcxShmemComm_t shmemComm) {
  if (shmemComm == nullptr)
    return flagcxSuccess;

  // Finish collective releases before any retryable local free.
  if (shmemComm->interTeam != DUSHMEM_TEAM_INVALID) {
    dushmem_team_destroy(shmemComm->interTeam);
    shmemComm->interTeam = DUSHMEM_TEAM_INVALID;
  }
  if (shmemComm->intraTeam != DUSHMEM_TEAM_INVALID) {
    dushmem_team_destroy(shmemComm->intraTeam);
    shmemComm->intraTeam = DUSHMEM_TEAM_INVALID;
  }
  if (shmemComm->gridSyncState) {
    dushmem_free(shmemComm->gridSyncState);
    shmemComm->gridSyncState = nullptr;
  }
  if (shmemComm->signalBuffer) {
    dushmem_free(shmemComm->signalBuffer);
    shmemComm->signalBuffer = nullptr;
  }
  if (shmemComm->shadowBuffer) {
    if (hipFree(shmemComm->shadowBuffer) != hipSuccess)
      return flagcxUnhandledDeviceError;
    shmemComm->shadowBuffer = nullptr;
  }
  if (shmemComm->counterBuffer) {
    if (hipFree(shmemComm->counterBuffer) != hipSuccess)
      return flagcxUnhandledDeviceError;
    shmemComm->counterBuffer = nullptr;
  }
  delete shmemComm;
  return flagcxSuccess;
}

// ============================================================
// Global adaptor instance
// ============================================================
static flagcxShmemAdaptor_t dushmemAdaptorInstance = {
    .name = "dushmem",
    .init = dushmemAdaptorInit,
    .finalize = dushmemAdaptorFinalize,
    .malloc = dushmemAdaptorMalloc,
    .free = dushmemAdaptorFree,
    .devCommCreate = dushmemAdaptorDevCommCreate,
    .devCommDestroy = dushmemAdaptorDevCommDestroy,
};

flagcxShmemAdaptor_t *shmemAdaptor = &dushmemAdaptorInstance;
