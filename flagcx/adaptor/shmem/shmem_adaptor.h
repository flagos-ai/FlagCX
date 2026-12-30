/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * SHMEM Adaptor Interface — struct of function pointers for SHMEM backends.
 * Implementations (e.g., nvshmem_adaptor.cc) fill these pointers.
 ************************************************************************/

#ifndef FLAGCX_SHMEM_ADAPTOR_H_
#define FLAGCX_SHMEM_ADAPTOR_H_

#include "flagcx.h"

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle for SHMEM-backed device comm state
struct flagcxShmemCommInternal;
typedef struct flagcxShmemCommInternal *flagcxShmemComm_t;

// Public requirements are size-tagged at the call boundary so future appended
// fields can be consumed without changing this adaptor callback again.
struct flagcxDevCommRequirements;

// Host-only state for runtimes whose last release is collective. A partial
// first initialization cannot be finalized or retried by individual PEs.
struct flagcxShmemRuntime {
  int refs;
  int failed;
};

struct flagcxShmemAdaptor {
  const char *name;

  // Lifecycle (reference-counted). handle is an optional, borrowed
  // backend-specific initialization context; the adaptor must not release it.
  flagcxResult_t (*init)(int rank, int nranks, void *handle);
  flagcxResult_t (*finalize)();

  // Symmetric memory management
  flagcxResult_t (*malloc)(void **ptr, size_t size);
  flagcxResult_t (*free)(void *ptr);

  // Device comm setup
  flagcxResult_t (*devCommCreate)(flagcxComm_t comm,
                                  const struct flagcxDevCommRequirements *reqs,
                                  size_t reqsSize,
                                  flagcxShmemComm_t *shmemComm);
  flagcxResult_t (*devCommDestroy)(flagcxShmemComm_t shmemComm);

  // Null for XSHMEM, where release only drops a local reference.
  struct flagcxShmemRuntime *runtime;
};

typedef struct flagcxShmemAdaptor flagcxShmemAdaptor_t;

// Global adaptor instance (set at load time by nvshmem_adaptor.cc).
// Defaults to nullptr when DEVICE_API_BACKEND is not shmem.
extern flagcxShmemAdaptor_t *shmemAdaptor __attribute__((weak));

#ifdef __cplusplus
}
#endif

#endif // FLAGCX_SHMEM_ADAPTOR_H_
