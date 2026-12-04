/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#ifndef FLAGCX_CCL_ADAPTOR_H_
#define FLAGCX_CCL_ADAPTOR_H_

#include "flagcx.h"
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// Forward declarations for opaque types not in flagcx.h
// (flagcxStream_t, flagcxWindow_t are already typedef'd in flagcx.h)
typedef struct flagcxInnerComm *flagcxInnerComm_t;
typedef struct flagcxInnerDevComm *flagcxInnerDevComm_t;
typedef struct flagcxDevCommRequirements flagcxDevCommRequirements;
struct bootstrapState;

// Private storage for native communicator identifiers. This accommodates
// CANN 9.0's 4108-byte HcclRootInfo without changing the public FlagCX ABI.
#define FLAGCX_INNER_UNIQUE_ID_BYTES 4120
typedef union {
  char internal[FLAGCX_INNER_UNIQUE_ID_BYTES];
  uint64_t alignment;
} flagcxInnerUniqueId;
typedef flagcxInnerUniqueId *flagcxInnerUniqueId_t;

// Version history:
//   v1 — 34 function pointers: getVersion, getUniqueId, getErrorString,
//         getLastError, getStagedBuffer, commInitRank, commFinalize,
//         commDestroy, commAbort, commResume, commSuspend, commCount,
//         commGetDeviceNumber, commUserRank, commGetAsyncError, memAlloc,
//         memFree, commRegister, commDeregister, commWindowRegister,
//         commWindowDeregister, reduce, gather, scatter, broadcast,
//         allReduce, reduceScatter, allGather, alltoAll, alltoAllv,
//         send, recv, groupStart, groupEnd
//   latest — v1 + devCommReqsInit, devCommCreate, devCommDestroy
//            (Device API host-side management), optional commGetName
struct flagcxCCLAdaptor_v1 {
  const char *name;
  // Basic functions
  flagcxResult_t (*getVersion)(int *version);
  flagcxResult_t (*getUniqueId)(flagcxInnerUniqueId_t *uniqueId);
  const char *(*getErrorString)(flagcxResult_t result);
  const char *(*getLastError)(flagcxInnerComm_t comm);
  flagcxResult_t (*getStagedBuffer)(const flagcxInnerComm_t comm, void **buff,
                                    size_t size, int isRecv);

  // Communicator functions
  flagcxResult_t (*commInitRank)(flagcxInnerComm_t *comm, int nranks,
                                 flagcxInnerUniqueId *commId, int rank,
                                 struct bootstrapState *bootstrap);
  flagcxResult_t (*commFinalize)(flagcxInnerComm_t comm);
  flagcxResult_t (*commDestroy)(flagcxInnerComm_t comm);
  // Success retires native state and retains the wrapper (base == NULL).
  // Destroy consumes that wrapper; errors/InProgress retain the native owner.
  flagcxResult_t (*commAbort)(flagcxInnerComm_t comm);
  flagcxResult_t (*commResume)(flagcxInnerComm_t comm);
  flagcxResult_t (*commSuspend)(flagcxInnerComm_t comm);
  flagcxResult_t (*commCount)(const flagcxInnerComm_t comm, int *count);
  flagcxResult_t (*commGetDeviceNumber)(const flagcxInnerComm_t comm,
                                        int *device);
  flagcxResult_t (*commUserRank)(const flagcxInnerComm_t comm, int *rank);
  flagcxResult_t (*commGetAsyncError)(flagcxInnerComm_t comm,
                                      flagcxResult_t *asyncError);
  flagcxResult_t (*memAlloc)(void **ptr, size_t size);
  flagcxResult_t (*memFree)(void *ptr);
  flagcxResult_t (*commRegister)(const flagcxInnerComm_t comm, void *buff,
                                 size_t size, void **handle);
  flagcxResult_t (*commDeregister)(const flagcxInnerComm_t comm, void *handle);
  // Symmetric functions
  flagcxResult_t (*commWindowRegister)(flagcxInnerComm_t comm, void *buff,
                                       size_t size, flagcxInnerWindow_t *win,
                                       int winFlags);
  flagcxResult_t (*commWindowDeregister)(flagcxInnerComm_t comm,
                                         flagcxInnerWindow_t win);

  // Communication functions
  flagcxResult_t (*reduce)(const void *sendbuff, void *recvbuff, size_t count,
                           flagcxDataType_t datatype, flagcxRedOp_t op,
                           int root, flagcxInnerComm_t comm,
                           flagcxStream_t stream);
  flagcxResult_t (*gather)(const void *sendbuff, void *recvbuff, size_t count,
                           flagcxDataType_t datatype, int root,
                           flagcxInnerComm_t comm, flagcxStream_t stream);
  flagcxResult_t (*scatter)(const void *sendbuff, void *recvbuff, size_t count,
                            flagcxDataType_t datatype, int root,
                            flagcxInnerComm_t comm, flagcxStream_t stream);
  flagcxResult_t (*broadcast)(const void *sendbuff, void *recvbuff,
                              size_t count, flagcxDataType_t datatype, int root,
                              flagcxInnerComm_t comm, flagcxStream_t stream);
  flagcxResult_t (*allReduce)(const void *sendbuff, void *recvbuff,
                              size_t count, flagcxDataType_t datatype,
                              flagcxRedOp_t op, flagcxInnerComm_t comm,
                              flagcxStream_t stream);
  flagcxResult_t (*reduceScatter)(const void *sendbuff, void *recvbuff,
                                  size_t recvcount, flagcxDataType_t datatype,
                                  flagcxRedOp_t op, flagcxInnerComm_t comm,
                                  flagcxStream_t stream);
  flagcxResult_t (*allGather)(const void *sendbuff, void *recvbuff,
                              size_t sendcount, flagcxDataType_t datatype,
                              flagcxInnerComm_t comm, flagcxStream_t stream);
  flagcxResult_t (*alltoAll)(const void *sendbuff, void *recvbuff, size_t count,
                             flagcxDataType_t datatype, flagcxInnerComm_t comm,
                             flagcxStream_t stream);
  flagcxResult_t (*alltoAllv)(const void *sendbuff, size_t *sendcounts,
                              size_t *sdispls, void *recvbuff,
                              size_t *recvcounts, size_t *rdispls,
                              flagcxDataType_t datatype, flagcxInnerComm_t comm,
                              flagcxStream_t stream);
  flagcxResult_t (*send)(const void *sendbuff, size_t count,
                         flagcxDataType_t datatype, int peer,
                         flagcxInnerComm_t comm, flagcxStream_t stream);
  flagcxResult_t (*recv)(void *recvbuff, size_t count,
                         flagcxDataType_t datatype, int peer,
                         flagcxInnerComm_t comm, flagcxStream_t stream);

  // Group semantics
  flagcxResult_t (*groupStart)();
  flagcxResult_t (*groupEnd)();
};

// External v2 is frozen independently of the internal latest structure.
struct flagcxCCLAdaptor_v2 {
  struct flagcxCCLAdaptor_v1 v1;
  flagcxResult_t (*commGetName)(flagcxInnerComm_t, char *, size_t);
};

// Latest version — extends v1 with Device API management and optional queries.
// All v1 fields must stay layout-compatible (same order, same offsets).
struct flagcxCCLAdaptor_latest {
  const char *name;
  // Basic functions
  flagcxResult_t (*getVersion)(int *version);
  flagcxResult_t (*getUniqueId)(flagcxInnerUniqueId_t *uniqueId);
  const char *(*getErrorString)(flagcxResult_t result);
  const char *(*getLastError)(flagcxInnerComm_t comm);
  flagcxResult_t (*getStagedBuffer)(const flagcxInnerComm_t comm, void **buff,
                                    size_t size, int isRecv);

  // Communicator functions
  flagcxResult_t (*commInitRank)(flagcxInnerComm_t *comm, int nranks,
                                 flagcxInnerUniqueId *commId, int rank,
                                 struct bootstrapState *bootstrap);
  flagcxResult_t (*commFinalize)(flagcxInnerComm_t comm);
  flagcxResult_t (*commDestroy)(flagcxInnerComm_t comm);
  // Abort retains the host wrapper; Destroy consumes it after native close.
  flagcxResult_t (*commAbort)(flagcxInnerComm_t comm);
  flagcxResult_t (*commResume)(flagcxInnerComm_t comm);
  flagcxResult_t (*commSuspend)(flagcxInnerComm_t comm);
  flagcxResult_t (*commCount)(const flagcxInnerComm_t comm, int *count);
  flagcxResult_t (*commGetDeviceNumber)(const flagcxInnerComm_t comm,
                                        int *device);
  flagcxResult_t (*commUserRank)(const flagcxInnerComm_t comm, int *rank);
  flagcxResult_t (*commGetAsyncError)(flagcxInnerComm_t comm,
                                      flagcxResult_t *asyncError);
  flagcxResult_t (*memAlloc)(void **ptr, size_t size);
  flagcxResult_t (*memFree)(void *ptr);
  flagcxResult_t (*commRegister)(const flagcxInnerComm_t comm, void *buff,
                                 size_t size, void **handle);
  flagcxResult_t (*commDeregister)(const flagcxInnerComm_t comm, void *handle);
  // Symmetric functions
  flagcxResult_t (*commWindowRegister)(flagcxInnerComm_t comm, void *buff,
                                       size_t size, flagcxInnerWindow_t *win,
                                       int winFlags);
  flagcxResult_t (*commWindowDeregister)(flagcxInnerComm_t comm,
                                         flagcxInnerWindow_t win);

  // Communication functions
  flagcxResult_t (*reduce)(const void *sendbuff, void *recvbuff, size_t count,
                           flagcxDataType_t datatype, flagcxRedOp_t op,
                           int root, flagcxInnerComm_t comm,
                           flagcxStream_t stream);
  flagcxResult_t (*gather)(const void *sendbuff, void *recvbuff, size_t count,
                           flagcxDataType_t datatype, int root,
                           flagcxInnerComm_t comm, flagcxStream_t stream);
  flagcxResult_t (*scatter)(const void *sendbuff, void *recvbuff, size_t count,
                            flagcxDataType_t datatype, int root,
                            flagcxInnerComm_t comm, flagcxStream_t stream);
  flagcxResult_t (*broadcast)(const void *sendbuff, void *recvbuff,
                              size_t count, flagcxDataType_t datatype, int root,
                              flagcxInnerComm_t comm, flagcxStream_t stream);
  flagcxResult_t (*allReduce)(const void *sendbuff, void *recvbuff,
                              size_t count, flagcxDataType_t datatype,
                              flagcxRedOp_t op, flagcxInnerComm_t comm,
                              flagcxStream_t stream);
  flagcxResult_t (*reduceScatter)(const void *sendbuff, void *recvbuff,
                                  size_t recvcount, flagcxDataType_t datatype,
                                  flagcxRedOp_t op, flagcxInnerComm_t comm,
                                  flagcxStream_t stream);
  flagcxResult_t (*allGather)(const void *sendbuff, void *recvbuff,
                              size_t sendcount, flagcxDataType_t datatype,
                              flagcxInnerComm_t comm, flagcxStream_t stream);
  flagcxResult_t (*alltoAll)(const void *sendbuff, void *recvbuff, size_t count,
                             flagcxDataType_t datatype, flagcxInnerComm_t comm,
                             flagcxStream_t stream);
  flagcxResult_t (*alltoAllv)(const void *sendbuff, size_t *sendcounts,
                              size_t *sdispls, void *recvbuff,
                              size_t *recvcounts, size_t *rdispls,
                              flagcxDataType_t datatype, flagcxInnerComm_t comm,
                              flagcxStream_t stream);
  flagcxResult_t (*send)(const void *sendbuff, size_t count,
                         flagcxDataType_t datatype, int peer,
                         flagcxInnerComm_t comm, flagcxStream_t stream);
  flagcxResult_t (*recv)(void *recvbuff, size_t count,
                         flagcxDataType_t datatype, int peer,
                         flagcxInnerComm_t comm, flagcxStream_t stream);

  // Group semantics
  flagcxResult_t (*groupStart)();
  flagcxResult_t (*groupEnd)();

  // Added beyond v1: Device API - Host-side management (NCCL Device API, etc.)
  flagcxResult_t (*devCommReqsInit)(flagcxInnerComm_t comm,
                                    flagcxDevCommRequirements *reqs);
  flagcxResult_t (*devCommCreate)(flagcxInnerComm_t comm,
                                  const flagcxDevCommRequirements *reqs,
                                  flagcxInnerDevComm_t *devComm);
  flagcxResult_t (*devCommDestroy)(flagcxInnerComm_t comm,
                                   flagcxInnerDevComm_t devComm);

  // Optional native communicator-name query; NULL when unsupported.
  flagcxResult_t (*commGetName)(flagcxInnerComm_t comm, char *name,
                                size_t capacity);
  // Direct allGather/reduceScatter cover all user buffer accesses on stream.
  int baseCollectivesOnStream;
};

#define flagcxCCLAdaptor flagcxCCLAdaptor_latest

// Upgrade a v1 plugin struct to latest in-place into dst.
// All fields added beyond v1 are zeroed (NULL).
static inline void
flagcxCCLAdaptorUpgradeV1(const struct flagcxCCLAdaptor_v1 *src,
                          struct flagcxCCLAdaptor_latest *dst) {
  memset(dst, 0, sizeof(*dst));
  memcpy(dst, src, sizeof(struct flagcxCCLAdaptor_v1));
}

static inline void
flagcxCCLAdaptorUpgradeV2(const struct flagcxCCLAdaptor_v2 *src,
                          struct flagcxCCLAdaptor_latest *dst) {
  flagcxCCLAdaptorUpgradeV1(&src->v1, dst);
  dst->commGetName = src->commGetName;
}

// Versioned export symbol names
#define FLAGCX_CCL_ADAPTOR_PLUGIN_SYMBOL_V2 flagcxCCLAdaptorPlugin_v2
#define FLAGCX_CCL_ADAPTOR_PLUGIN_SYMBOL_V1 flagcxCCLAdaptorPlugin_v1

#ifdef __cplusplus
} // end extern "C"
#endif

#endif // FLAGCX_CCL_ADAPTOR_H_
