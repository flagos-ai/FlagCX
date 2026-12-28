/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * FlagCX Device API — public host-side lifecycle and configuration API.
 *
 * This header deliberately contains no adaptor or backend implementation
 * details. Device-side value types and primitives live in
 * flagcx_kernel_core.h; internal host helpers live outside the installed
 * public-header surface.
 ************************************************************************/

#ifndef FLAGCX_DEVICE_API_PUBLIC_H_
#define FLAGCX_DEVICE_API_PUBLIC_H_

#include "flagcx.h"

#include <stdbool.h>
#include <stddef.h>

// Opaque host-side Device API handles.
#ifndef FLAGCX_DEV_COMM_T_DEFINED
#define FLAGCX_DEV_COMM_T_DEFINED
typedef struct flagcxDevCommInternal *flagcxDevComm_t;
#endif

#ifndef FLAGCX_DEV_MEM_T_DEFINED
#define FLAGCX_DEV_MEM_T_DEFINED
typedef struct flagcxDevMemInternal *flagcxDevMem_t;
#endif

// Requirements for creating a device communicator. Existing fields form a
// frozen ABI prefix: do not reorder, resize, or change their meaning. New
// fields may only be appended, and are consumed only when the caller-provided
// structure size reaches that field.
typedef struct flagcxDevCommRequirements {
  bool intraMulticast;

  int barrierCount;
  // Barrier indices are channels: simultaneous Coop groups need distinct
  // indices, and corresponding groups on peer ranks use the same index.
  int intraBarrierCount;
  int interBarrierCount;

  int intraLLA2ABlockCount;
  int intraLLA2ASlotCount;

  bool interForceEnable;
  int interContextCount;
  // On ACLSHMEM, reserve separate Signal IDs for concurrent sending cores
  // sharing an effective context unless their sent ticket lines are disjoint.
  int interSignalCount;
  // ACLSHMEM writers sharing a context must reserve disjoint cache lines
  // for increments and resets. Include ID padding from flagcx_ascend_counter.h.
  int interCounterCount;

  // Symmetric scratch bytes per rank, reachable by every intra-node peer.
  size_t intraScratchBytes;
} flagcxDevCommRequirements;

#define FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER                               \
  {                                                                            \
    false,       /* intraMulticast */                                          \
        0, 0, 0, /* barrierCount, intraBarrierCount, interBarrierCount */      \
        0, 0,    /* intraLLA2ABlockCount, intraLLA2ASlotCount */               \
        false, 4, 0, 0, /* interForceEnable, interContextCount,                \
                           interSignalCount, interCounterCount */              \
        0               /* intraScratchBytes */                                \
  }

#ifdef __cplusplus
extern "C" {
#endif

// The Default Device API requires each node's WORLD ranks to form a
// contiguous interval in local rank order. Interleaved nodes are allowed by
// flagcxCommInitRank but DevComm and DevMem creation return flagcxNotSupported.
// INTER teams also require equal rank counts per node. An INTER barrier
// request on unequal nodes returns flagcxNotSupported at DevComm creation.
// Requirements are evaluated when this DevComm is created. Each successful
// create receives the next communicator-local ID; destroy active DevComms in
// reverse creation order so IDs can be reused without collision.
// Binary-compatible entry point retained for existing applications.
flagcxResult_t flagcxDevCommCreate(flagcxComm_t comm,
                                   const struct flagcxDevCommRequirements *reqs,
                                   flagcxDevComm_t *devComm);

// Size-aware ABI entry point used by the source-level flagcxDevCommCreate call
// below. The explicit size is not user-managed; sizeof(*reqs) is supplied by
// the header so future tail fields require no new public API version.
flagcxResult_t
flagcxDevCommCreateSized(flagcxComm_t comm,
                         const struct flagcxDevCommRequirements *reqs,
                         size_t reqsSize, flagcxDevComm_t *devComm);

// Complete kernels/graph replays using this view before destruction. Normal
// local teardown inserts no device-wide synchronization; collective GDA
// retirement additionally drains device work and QPs. Internal IPC owners may
// be retired to Comm for import closure in Finalize and backing release in
// Destroy. Only Success consumes a non-null handle; retry with the same handle
// otherwise.
// A published GDA DevComm is destroyed collectively: callers stop submissions
// and all ranks retire their QPs before any GDA MR is released. A failed
// teardown retains the handle for cleanup-only retries.
flagcxResult_t flagcxDevCommDestroy(flagcxComm_t comm, flagcxDevComm_t devComm);

// Local view construction; cross-rank Window resources must already have
// been registered by flagcxCommWindowRegister or an internal preparation step.
// Default Proxy data-only Put/Get can use a DevComm created before buffer
// registration. Register both buffers before creating their DevMem views.
// Proxy PutValue accepts only eight-byte payloads. Other widths are rejected
// before enqueue, including any associated signal.
// A GDA Window whose teardown has started cannot be bound again.
flagcxResult_t flagcxDevMemCreate(flagcxComm_t comm, void *buff, size_t size,
                                  flagcxWindow_t win, flagcxDevMem_t *devMem);
// A non-null view must be destroyed with the communicator that created it.
// A null view remains a successful no-op, including when comm is null.
// Complete all accesses first. Success consumes the view, without freeing user
// backing or Window-owned imports. Errors/InProgress retain it for retry.
flagcxResult_t flagcxDevMemDestroy(flagcxComm_t comm, flagcxDevMem_t devMem);

flagcxResult_t flagcxDevCommGetDevicePtr(flagcxDevComm_t devComm,
                                         void **devPtr);
flagcxResult_t flagcxDevCommFreeDevicePtr(flagcxDevComm_t devComm);
flagcxResult_t flagcxDevMemGetDevicePtr(flagcxDevMem_t devMem, void **devPtr);
flagcxResult_t flagcxDevMemFreeDevicePtr(flagcxDevMem_t devMem);

// Internal backend cleanup called during communicator Finalize.
flagcxResult_t flagcxCommCleanup(flagcxComm_t comm);

#ifdef __cplusplus
}
#endif

// Keep the public call spelling stable while communicating the caller's
// concrete requirements size to the library. Defining the opt-out macro is
// reserved for the library implementation and legacy-ABI compatibility tests.
#ifndef FLAGCX_DISABLE_DEV_COMM_CREATE_SIZE_DISPATCH
#define flagcxDevCommCreate(comm, reqs, devComm)                               \
  flagcxDevCommCreateSized((comm), (reqs), sizeof(*(reqs)), (devComm))
#endif

#endif // FLAGCX_DEVICE_API_PUBLIC_H_
