/*************************************************************************
 * Copyright (c) 2025, ENFLAME CORPORATION. All rights reserved.
 ************************************************************************/

#include "enflame_adaptor.h"

#ifdef USE_ENFLAME_ADAPTOR

#include "adaptor.h"
#include "alloc.h"
#include "comm.h"

static_assert(sizeof(ecclUniqueId) <= sizeof(flagcxInnerUniqueId),
              "ecclUniqueId does not fit inside flagcxInnerUniqueId");

flagcxResult_t ecclAdaptorGetVersion(int *version) {
  return (flagcxResult_t)ecclGetVersion(version);
}

flagcxResult_t ecclAdaptorGetUniqueId(flagcxInnerUniqueId_t *uniqueId) {
  if (*uniqueId == NULL) {
    flagcxCalloc(uniqueId, 1);
  }
  return (flagcxResult_t)ecclGetUniqueId((ecclUniqueId *)(*uniqueId));
}

const char *ecclAdaptorGetErrorString(flagcxResult_t result) {
  return ecclGetErrorString((ecclResult_t)result);
}

const char *ecclAdaptorGetLastError(flagcxInnerComm_t comm) {
  return ecclGetLastError(comm->base);
}

flagcxResult_t ecclAdaptorGetStagedBuffer(const flagcxInnerComm_t comm,
                                          void **buff, size_t size,
                                          int isRecv) {
  return flagcxNotSupported;
}

flagcxResult_t ecclAdaptorCommInitRank(flagcxInnerComm_t *comm, int nranks,
                                       flagcxInnerUniqueId_t commId, int rank,
                                       struct bootstrapState * /*bootstrap*/) {
  if (*comm == NULL) {
    flagcxCalloc(comm, 1);
  }
  return (flagcxResult_t)ecclCommInitRank(&(*comm)->base, nranks,
                                          *(ecclUniqueId *)commId, rank);
}

flagcxResult_t ecclAdaptorCommFinalize(flagcxInnerComm_t comm) {
  (void)comm;
  return flagcxNotSupported;
}

flagcxResult_t ecclAdaptorCommDestroy(flagcxInnerComm_t comm) {
  if (comm == NULL)
    return flagcxInvalidArgument;
  if (comm->base == NULL) {
    free(comm);
    return flagcxSuccess;
  }

  flagcxResult_t result = (flagcxResult_t)ecclCommDestroy(comm->base);
  if (result != flagcxSuccess)
    return result;
  free(comm);
  return flagcxSuccess;
}

flagcxResult_t ecclAdaptorCommAbort(flagcxInnerComm_t comm) {
  if (comm == NULL)
    return flagcxInvalidArgument;
  if (comm->base == NULL)
    return flagcxSuccess;
  flagcxResult_t result = (flagcxResult_t)ecclCommAbort(comm->base);
  if (result != flagcxSuccess)
    return result;
  // Native Abort consumes the SDK context. Keep the wrapper for owner cleanup.
  comm->base = NULL;
  return flagcxSuccess;
}

flagcxResult_t ecclAdaptorCommResume(flagcxInnerComm_t comm) {
  return (flagcxResult_t)ecclInvalidUsage;
}

flagcxResult_t ecclAdaptorCommSuspend(flagcxInnerComm_t comm) {
  return (flagcxResult_t)ecclInvalidUsage;
}

flagcxResult_t ecclAdaptorCommCount(const flagcxInnerComm_t comm, int *count) {
  return (flagcxResult_t)ecclCommCount(comm->base, count);
}

flagcxResult_t ecclAdaptorCommCuDevice(const flagcxInnerComm_t comm,
                                       int *device) {
  return (flagcxResult_t)ecclCommDevice(comm->base, device);
}

flagcxResult_t ecclAdaptorCommUserRank(const flagcxInnerComm_t comm,
                                       int *rank) {
  return (flagcxResult_t)ecclCommUserRank(comm->base, rank);
}

flagcxResult_t ecclAdaptorCommGetAsyncError(flagcxInnerComm_t comm,
                                            flagcxResult_t *asyncError) {
  return (flagcxResult_t)ecclCommGetAsyncError(comm->base,
                                               (ecclResult_t *)asyncError);
}

flagcxResult_t ecclAdaptorMemAlloc(void **ptr, size_t size) {
  return flagcxEcclMemAlloc(ptr, size);
}

flagcxResult_t ecclAdaptorMemFree(void *ptr) { return flagcxEcclMemFree(ptr); }

flagcxResult_t ecclAdaptorCommRegister(const flagcxInnerComm_t comm, void *buff,
                                       size_t size, void **handle) {
  return flagcxNotSupported;
}

flagcxResult_t ecclAdaptorCommDeregister(const flagcxInnerComm_t comm,
                                         void *handle) {
  return flagcxNotSupported;
}

flagcxResult_t ecclAdaptorCommWindowRegister(flagcxInnerComm_t comm, void *buff,
                                             size_t size,
                                             flagcxInnerWindow_t *win,
                                             int winFlags) {
  if (!flagcxEcclDeviceApiSupported())
    return flagcxNotSupported;
  if (*win == NULL) {
    FLAGCXCHECK(flagcxCalloc(win, 1));
  }
  flagcxResult_t res =
      flagcxEcclWindowRegister(comm, buff, size, *win, winFlags);
  if (res == flagcxSuccess) {
    (*win)->winFlags = winFlags;
  } else {
    free(*win);
    *win = NULL;
  }
  return res;
}

flagcxResult_t ecclAdaptorCommWindowDeregister(flagcxInnerComm_t comm,
                                               flagcxInnerWindow_t win) {
  if (comm == NULL)
    return flagcxInvalidArgument;
  if (comm->base == NULL) {
    free(win); // Only the host wrapper remains after native Abort.
    return flagcxSuccess;
  }

  flagcxResult_t res = flagcxEcclWindowDeregister(comm, win);
  if (res == flagcxSuccess)
    free(win);
  return res;
}

flagcxResult_t ecclAdaptorReduce(const void *sendbuff, void *recvbuff,
                                 size_t count, flagcxDataType_t datatype,
                                 flagcxRedOp_t op, int root,
                                 flagcxInnerComm_t comm,
                                 flagcxStream_t stream) {
  return (flagcxResult_t)ecclReduce(sendbuff, recvbuff, count,
                                    (ecclDataType_t)datatype, (ecclRedOp_t)op,
                                    root, comm->base, stream->base);
}

flagcxResult_t ecclAdaptorGather(const void *sendbuff, void *recvbuff,
                                 size_t count, flagcxDataType_t datatype,
                                 int root, flagcxInnerComm_t comm,
                                 flagcxStream_t stream) {
  return (flagcxResult_t)ecclGather(sendbuff, recvbuff, count,
                                    (ecclDataType_t)datatype, root, comm->base,
                                    stream->base);
}

flagcxResult_t ecclAdaptorScatter(const void *sendbuff, void *recvbuff,
                                  size_t count, flagcxDataType_t datatype,
                                  int root, flagcxInnerComm_t comm,
                                  flagcxStream_t stream) {
  return (flagcxResult_t)ecclScatter(sendbuff, recvbuff, count,
                                     (ecclDataType_t)datatype, root, comm->base,
                                     stream->base);
}

flagcxResult_t ecclAdaptorBroadcast(const void *sendbuff, void *recvbuff,
                                    size_t count, flagcxDataType_t datatype,
                                    int root, flagcxInnerComm_t comm,
                                    flagcxStream_t stream) {
  return (flagcxResult_t)ecclBroadcast(sendbuff, recvbuff, count,
                                       (ecclDataType_t)datatype, root,
                                       comm->base, stream->base);
}

flagcxResult_t ecclAdaptorAllReduce(const void *sendbuff, void *recvbuff,
                                    size_t count, flagcxDataType_t datatype,
                                    flagcxRedOp_t op, flagcxInnerComm_t comm,
                                    flagcxStream_t stream) {
  return (flagcxResult_t)ecclAllReduce(
      sendbuff, recvbuff, count, (ecclDataType_t)datatype, (ecclRedOp_t)op,
      comm->base, stream->base);
}

flagcxResult_t
ecclAdaptorReduceScatter(const void *sendbuff, void *recvbuff, size_t recvcount,
                         flagcxDataType_t datatype, flagcxRedOp_t op,
                         flagcxInnerComm_t comm, flagcxStream_t stream) {
  return (flagcxResult_t)ecclReduceScatter(
      sendbuff, recvbuff, recvcount, (ecclDataType_t)datatype, (ecclRedOp_t)op,
      comm->base, stream->base);
}

flagcxResult_t ecclAdaptorAllGather(const void *sendbuff, void *recvbuff,
                                    size_t sendcount, flagcxDataType_t datatype,
                                    flagcxInnerComm_t comm,
                                    flagcxStream_t stream) {
  return (flagcxResult_t)ecclAllGather(sendbuff, recvbuff, sendcount,
                                       (ecclDataType_t)datatype, comm->base,
                                       stream->base);
}

flagcxResult_t ecclAdaptorAlltoAll(const void *sendbuff, void *recvbuff,
                                   size_t count, flagcxDataType_t datatype,
                                   flagcxInnerComm_t comm,
                                   flagcxStream_t stream) {
  return (flagcxResult_t)ecclAlltoall(sendbuff, count, (ecclDataType_t)datatype,
                                      recvbuff, count, (ecclDataType_t)datatype,
                                      comm->base, stream->base);
}

flagcxResult_t ecclAdaptorAlltoAllv(const void *sendbuff, size_t *sendcounts,
                                    size_t *sdispls, void *recvbuff,
                                    size_t *recvcounts, size_t *rdispls,
                                    flagcxDataType_t datatype,
                                    flagcxInnerComm_t comm,
                                    flagcxStream_t stream) {
  return (flagcxResult_t)ecclAlltoAllv(
      (void *)sendbuff, sendcounts, sdispls, (ecclDataType_t)datatype, recvbuff,
      recvcounts, rdispls, (ecclDataType_t)datatype, comm->base, stream->base);
}

flagcxResult_t ecclAdaptorSend(const void *sendbuff, size_t count,
                               flagcxDataType_t datatype, int peer,
                               flagcxInnerComm_t comm, flagcxStream_t stream) {
  return (flagcxResult_t)ecclSend(sendbuff, count, (ecclDataType_t)datatype,
                                  peer, comm->base, stream->base);
}

flagcxResult_t ecclAdaptorRecv(void *recvbuff, size_t count,
                               flagcxDataType_t datatype, int peer,
                               flagcxInnerComm_t comm, flagcxStream_t stream) {
  return (flagcxResult_t)ecclRecv(recvbuff, count, (ecclDataType_t)datatype,
                                  peer, comm->base, stream->base);
}

flagcxResult_t ecclAdaptorGroupStart() {
  return (flagcxResult_t)ecclGroupStart();
}

flagcxResult_t ecclAdaptorGroupEnd() { return (flagcxResult_t)ecclGroupEnd(); }

flagcxResult_t ecclAdaptorDevCommReqsInit(flagcxInnerComm_t comm,
                                          flagcxDevCommRequirements *reqs) {
  return flagcxEcclDevCommReqsInit(comm, reqs, FLAGCX_DEVICE_CTA_COUNT);
}

flagcxResult_t ecclAdaptorDevCommCreate(flagcxInnerComm_t comm,
                                        const flagcxDevCommRequirements *reqs,
                                        flagcxInnerDevComm_t *devComm) {
  if (!flagcxEcclDeviceApiSupported())
    return flagcxNotSupported;
  flagcxInnerDevComm_t inner =
      (flagcxInnerDevComm_t)malloc(sizeof(struct flagcxInnerDevComm));
  if (!inner)
    return flagcxSystemError;
  flagcxResult_t ret = flagcxEcclDevCommCreate(comm, reqs, inner);
  if (ret != flagcxSuccess) {
    free(inner);
    return ret;
  }
  *devComm = inner;
  return flagcxSuccess;
}

flagcxResult_t ecclAdaptorDevCommDestroy(flagcxInnerComm_t comm,
                                         flagcxInnerDevComm_t devComm) {
  if (comm == NULL)
    return flagcxInvalidArgument;
  if (comm->base == NULL) {
    free(devComm); // Only the host wrapper remains after native Abort.
    return flagcxSuccess;
  }

  if (!devComm)
    return flagcxSuccess;
  flagcxResult_t ret = flagcxEcclDevCommDestroy(comm, devComm);
  if (ret == flagcxSuccess)
    free(devComm);
  return ret;
}

struct flagcxCCLAdaptor ecclAdaptor = {
    "ECCL",
    // Basic functions
    ecclAdaptorGetVersion, ecclAdaptorGetUniqueId, ecclAdaptorGetErrorString,
    ecclAdaptorGetLastError, ecclAdaptorGetStagedBuffer,
    // Communicator functions
    ecclAdaptorCommInitRank, ecclAdaptorCommFinalize, ecclAdaptorCommDestroy,
    ecclAdaptorCommAbort, ecclAdaptorCommResume, ecclAdaptorCommSuspend,
    ecclAdaptorCommCount, ecclAdaptorCommCuDevice, ecclAdaptorCommUserRank,
    ecclAdaptorCommGetAsyncError, ecclAdaptorMemAlloc, ecclAdaptorMemFree,
    ecclAdaptorCommRegister, ecclAdaptorCommDeregister,
    // Symmetric functions
    ecclAdaptorCommWindowRegister, ecclAdaptorCommWindowDeregister,
    // Communication functions
    ecclAdaptorReduce, ecclAdaptorGather, ecclAdaptorScatter,
    ecclAdaptorBroadcast, ecclAdaptorAllReduce, ecclAdaptorReduceScatter,
    ecclAdaptorAllGather, ecclAdaptorAlltoAll, ecclAdaptorAlltoAllv,
    ecclAdaptorSend, ecclAdaptorRecv,
    // Group semantics
    ecclAdaptorGroupStart, ecclAdaptorGroupEnd,
    // Device API
    ecclAdaptorDevCommReqsInit, ecclAdaptorDevCommCreate,
    ecclAdaptorDevCommDestroy,
    // Native communicator name
    flagcxCCLAdaptorUnsupportedCommGetName};

#endif // USE_ENFLAME_ADAPTOR
