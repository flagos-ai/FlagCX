/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_SHMEM_BACKEND_H_
#define FLAGCX_SHMEM_BACKEND_H_

#include "device_api/flagcx_device_internal.h"
#include "device_api/shmem_init.h"
#include "shmem_adaptor.h"

// The communicator owns one init reference until all resources, including
// partially created resources, have been released successfully.
static inline flagcxResult_t
flagcxCreateShmemState(flagcxComm_t comm, const flagcxDevCommRequirements *reqs,
                       size_t reqsSize, flagcxDevComm_t devComm,
                       flagcxResult_t initStatus, flagcxShmemComm_t *state) {
  auto *runtime = shmemAdaptor->runtime;
  flagcxResult_t status = initStatus;
  auto agreement = flagcxSuccess;
  if (comm->nranks > 1)
    agreement = flagcxConvergeBootstrapStatus(comm, initStatus, &status);
  if (agreement != flagcxSuccess || status != flagcxSuccess) {
    if (!runtime) {
      if (initStatus == flagcxSuccess)
        shmemAdaptor->finalize();
    } else {
      // Drop only the reference acquired by this attempt. Never enter a
      // collective finalize with a subset of the PEs. On a failed vote,
      // we cannot even establish whether every PE acquired the runtime.
      const bool acquired = initStatus == flagcxSuccess;
      if (acquired)
        --runtime->refs;
      // Only a failed init needs this second vote. Uniform failure did not
      // acquire any references, and can be retried. Never vote on a broken
      // bootstrap connection.
      const bool incomplete =
          agreement != flagcxSuccess ||
          flagcxShmemStatus(comm, acquired ? flagcxInternalError
                                           : flagcxSuccess) != flagcxSuccess;
      if (incomplete && runtime->refs == 0) {
        runtime->failed = true;
        WARN("SHMEM initialization incomplete, restart the worker group "
             "before reusing the runtime");
      }
    }
    return agreement != flagcxSuccess ? agreement : status;
  }
  devComm->shmemInitHeld = true;
  status = shmemAdaptor->devCommCreate(comm, reqs, reqsSize, state);
  devComm->devComm = (flagcxInnerDevComm_t)*state;
  if (status == flagcxSuccess && !*state)
    return flagcxInternalError;
  return status;
}

static inline flagcxResult_t flagcxDestroyShmemState(flagcxComm_t comm,
                                                     flagcxDevComm_t devComm) {
  if (!devComm->shmemInitHeld)
    return flagcxSuccess;
  flagcxResult_t local = flagcxSuccess;
  if (devComm->devComm) {
    local = shmemAdaptor->devCommDestroy((flagcxShmemComm_t)devComm->devComm);
    if (local == flagcxSuccess)
      devComm->devComm = nullptr;
  }
  // The last reference may finalize the whole PE world. A peer retrying a
  // local free must not be left behind in a finalized runtime.
  auto status = flagcxShmemStatus(comm, local);
  if (status != flagcxSuccess)
    return status;
  status = shmemAdaptor->finalize();
  if (status == flagcxSuccess)
    devComm->shmemInitHeld = false;
  return status;
}
#endif
