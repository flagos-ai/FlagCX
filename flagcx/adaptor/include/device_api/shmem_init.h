/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_SHMEM_INIT_H_
#define FLAGCX_SHMEM_INIT_H_

#include "debug.h"
#include "flagcx_kernel_internal.h"
#include "global_comm.h"
#include <new>

// All members of a symmetric heap must enter the next allocation in the
// same order. Only use during collective creation or teardown, never from lazy
// getters.
static inline flagcxResult_t flagcxShmemStatus(flagcxComm_t comm,
                                               flagcxResult_t local) {
  if (comm->nranks == 1)
    return local;
  flagcxResult_t common = flagcxSuccess;
  const auto status = flagcxConvergeBootstrapStatus(comm, local, &common);
  return status == flagcxSuccess ? common : status;
}

// Check the acquired world and allocate the local descriptor in a single
// vote before the first symmetric allocation. All PEs still hold the init
// reference, so common rollback can finalize collectively on failure.
template <typename State>
static inline flagcxResult_t
flagcxShmemAllocHostState(flagcxComm_t comm, int rank, int nranks, int pe,
                          int nPes, flagcxResult_t mismatch, State *&state) {
  state = nullptr;
  flagcxResult_t local = flagcxSuccess;
  if (pe != rank || nPes != nranks) {
    WARN("SHMEM PE layout mismatch: pe=%d/%d, expected %d/%d", pe, nPes, rank,
         nranks);
    local = mismatch;
  } else {
    state = new (std::nothrow) State();
    if (!state)
      local = flagcxSystemError;
  }
  const auto status = flagcxShmemStatus(comm, local);
  if (status != flagcxSuccess) {
    delete state;
    state = nullptr;
  }
  return status;
}
#endif
