/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_SHMEM_INIT_H_
#define FLAGCX_SHMEM_INIT_H_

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
#endif
