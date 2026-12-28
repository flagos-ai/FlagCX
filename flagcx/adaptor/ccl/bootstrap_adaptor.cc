#include "bootstrap_adaptor.h"
#include "bootstrap.h"

#ifdef USE_BOOTSTRAP_ADAPTOR
#include "host_staging.h"

static thread_local hostStagingGroup stagingGroup;

static flagcxResult_t bootstrapCleanupOwner(flagcxInnerComm_t comm) {
  if (!comm)
    return flagcxInvalidArgument;
  return hostReleaseStaging(comm->staging);
}

// TODO: unsupported
flagcxResult_t bootstrapAdaptorGetVersion(int *version) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t bootstrapAdaptorGetUniqueId(flagcxInnerUniqueId_t *uniqueId) {
  return flagcxNotSupported;
}

flagcxResult_t bootstrapAdaptorGetStagedBuffer(const flagcxInnerComm_t comm,
                                               void **buff, size_t size,
                                               int stageKind) {
  if (comm == NULL || comm->base == NULL || buff == NULL)
    return flagcxInvalidArgument;
  return hostAcquireStaging(comm->staging, stagingGroup, size, stageKind, buff);
}

// TODO: unsupported
const char *bootstrapAdaptorGetErrorString(flagcxResult_t result) {
  return "Not Implemented";
}

// TODO: unsupported
const char *bootstrapAdaptorGetLastError(flagcxInnerComm_t comm) {
  return "Not Implemented";
}

flagcxResult_t bootstrapAdaptorCommInitRank(flagcxInnerComm_t *comm, int nranks,
                                            flagcxInnerUniqueId_t /*commId*/,
                                            int rank,
                                            struct bootstrapState *bootstrap) {
  if (*comm == NULL) {
    // Compute the size here because flagcxInnerComm varies by adaptor.
    void *storage = malloc(sizeof(**comm));
    if (!storage)
      return flagcxSystemError;
    *comm = new (storage) flagcxInnerComm{};
  } else if ((*comm)->staging) {
    return flagcxInvalidUsage;
  }
  (*comm)->base = bootstrap;

  return flagcxSuccess;
}

flagcxResult_t bootstrapAdaptorCommFinalize(flagcxInnerComm_t comm) {
  return bootstrapCleanupOwner(comm);
}

flagcxResult_t bootstrapAdaptorCommDestroy(flagcxInnerComm_t comm) {
  flagcxResult_t result = bootstrapCleanupOwner(comm);
  if (result != flagcxSuccess)
    return result;
  comm->~flagcxInnerComm();
  free(comm);
  return flagcxSuccess;
}

flagcxResult_t bootstrapAdaptorCommAbort(flagcxInnerComm_t comm) {
  return bootstrapCleanupOwner(comm);
}

// TODO: unsupported
flagcxResult_t bootstrapAdaptorCommResume(flagcxInnerComm_t comm) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t bootstrapAdaptorCommSuspend(flagcxInnerComm_t comm) {
  return flagcxNotSupported;
}

flagcxResult_t bootstrapAdaptorCommCount(const flagcxInnerComm_t comm,
                                         int *count) {
  *count = bootstrapGetNranks(comm->base);
  return flagcxSuccess;
}

flagcxResult_t bootstrapAdaptorCommCuDevice(const flagcxInnerComm_t comm,
                                            int *device) {
  device = NULL;
  return flagcxSuccess;
}

flagcxResult_t bootstrapAdaptorCommUserRank(const flagcxInnerComm_t comm,
                                            int *rank) {
  *rank = bootstrapGetRank(comm->base);
  return flagcxSuccess;
}

// TODO: unsupported
flagcxResult_t bootstrapAdaptorCommGetAsyncError(flagcxInnerComm_t comm,
                                                 flagcxResult_t *asyncError) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t bootstrapAdaptorMemAlloc(void **ptr, size_t size) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t bootstrapAdaptorMemFree(void *ptr) { return flagcxNotSupported; }

// TODO: unsupported
flagcxResult_t bootstrapAdaptorCommRegister(flagcxInnerComm_t comm, void *buff,
                                            size_t size, void **handle) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t bootstrapAdaptorCommDeregister(flagcxInnerComm_t comm,
                                              void *handle) {
  return flagcxNotSupported;
}

flagcxResult_t bootstrapAdaptorCommWindowRegister(flagcxInnerComm_t comm,
                                                  void *buff, size_t size,
                                                  flagcxInnerWindow_t *win,
                                                  int winFlags) {
  return flagcxNotSupported;
}

flagcxResult_t bootstrapAdaptorCommWindowDeregister(flagcxInnerComm_t comm,
                                                    flagcxInnerWindow_t win) {
  return flagcxNotSupported;
}

flagcxResult_t bootstrapAdaptorGather(const void *sendbuff, void *recvbuff,
                                      size_t count, flagcxDataType_t datatype,
                                      int root, flagcxInnerComm_t comm,
                                      flagcxStream_t /*stream*/) {
  FLAGCXCHECK(
      GatherBootstrap(comm->base, sendbuff, recvbuff, count, datatype, root));
  return flagcxSuccess;
}

flagcxResult_t bootstrapAdaptorScatter(const void *sendbuff, void *recvbuff,
                                       size_t count, flagcxDataType_t datatype,
                                       int root, flagcxInnerComm_t comm,
                                       flagcxStream_t /*stream*/) {
  FLAGCXCHECK(
      ScatterBootstrap(comm->base, sendbuff, recvbuff, count, datatype, root));
  return flagcxSuccess;
}

flagcxResult_t bootstrapAdaptorBroadcast(const void *sendbuff, void *recvbuff,
                                         size_t count,
                                         flagcxDataType_t datatype, int root,
                                         flagcxInnerComm_t comm,
                                         flagcxStream_t /*stream*/) {
  FLAGCXCHECK(BroadcastBootstrap(comm->base, sendbuff, recvbuff, count,
                                 datatype, root));
  return flagcxSuccess;
}

flagcxResult_t
bootstrapAdaptorAllReduce(const void *sendbuff, void *recvbuff, size_t count,
                          flagcxDataType_t datatype, flagcxRedOp_t op,
                          flagcxInnerComm_t comm, flagcxStream_t /*stream*/) {
  FLAGCXCHECK(
      AllReduceBootstrap(comm->base, sendbuff, recvbuff, count, datatype, op));
  return flagcxSuccess;
}

flagcxResult_t bootstrapAdaptorReduce(const void *sendbuff, void *recvbuff,
                                      size_t count, flagcxDataType_t datatype,
                                      flagcxRedOp_t op, int root,
                                      flagcxInnerComm_t comm,
                                      flagcxStream_t /*stream*/) {
  FLAGCXCHECK(ReduceBootstrap(comm->base, sendbuff, recvbuff, count, datatype,
                              op, root));
  return flagcxSuccess;
}

flagcxResult_t bootstrapAdaptorReduceScatter(const void *sendbuff,
                                             void *recvbuff, size_t recvcount,
                                             flagcxDataType_t datatype,
                                             flagcxRedOp_t op,
                                             flagcxInnerComm_t comm,
                                             flagcxStream_t /*stream*/) {
  FLAGCXCHECK(ReduceScatterBootstrap(comm->base, sendbuff, recvbuff, recvcount,
                                     datatype, op));
  return flagcxSuccess;
}

flagcxResult_t bootstrapAdaptorAllGather(const void *sendbuff, void *recvbuff,
                                         size_t sendcount,
                                         flagcxDataType_t datatype,
                                         flagcxInnerComm_t comm,
                                         flagcxStream_t /*stream*/) {
  FLAGCXCHECK(
      AllGatherBootstrap(comm->base, sendbuff, recvbuff, sendcount, datatype));
  return flagcxSuccess;
}

flagcxResult_t bootstrapAdaptorAlltoAll(const void *sendbuff, void *recvbuff,
                                        size_t count, flagcxDataType_t datatype,
                                        flagcxInnerComm_t comm,
                                        flagcxStream_t /*stream*/) {
  FLAGCXCHECK(
      AlltoAllBootstrap(comm->base, sendbuff, recvbuff, count, datatype));
  return flagcxSuccess;
}

flagcxResult_t
bootstrapAdaptorAlltoAllv(const void *sendbuff, size_t *sendcounts,
                          size_t *sdispls, void *recvbuff, size_t *recvcounts,
                          size_t *rdispls, flagcxDataType_t datatype,
                          flagcxInnerComm_t comm, flagcxStream_t /*stream*/) {
  FLAGCXCHECK(AlltoAllvBootstrap(comm->base, sendbuff, sendcounts, sdispls,
                                 recvbuff, recvcounts, rdispls, datatype));
  return flagcxSuccess;
}

flagcxResult_t bootstrapAdaptorSend(const void *sendbuff, size_t count,
                                    flagcxDataType_t datatype, int peer,
                                    flagcxInnerComm_t comm,
                                    flagcxStream_t /*stream*/) {
  // TODO(MC952-arch): implement out-of-order sends
  size_t size = count * getFlagcxDataTypeSize(datatype);
  FLAGCXCHECK(bootstrapSend(comm->base, peer, BOOTSTRAP_ADAPTOR_SEND_RECV_TAG,
                            (void *)sendbuff, size));
  return flagcxSuccess;
}

flagcxResult_t bootstrapAdaptorRecv(void *recvbuff, size_t count,
                                    flagcxDataType_t datatype, int peer,
                                    flagcxInnerComm_t comm,
                                    flagcxStream_t /*stream*/) {
  // TODO(MC952-arch): implement out-of-order recvs
  size_t size = count * getFlagcxDataTypeSize(datatype);
  FLAGCXCHECK(bootstrapRecv(comm->base, peer, BOOTSTRAP_ADAPTOR_SEND_RECV_TAG,
                            recvbuff, size));
  return flagcxSuccess;
}

flagcxResult_t bootstrapAdaptorGroupStart() { return stagingGroup.start(); }

flagcxResult_t bootstrapAdaptorGroupEnd() { return stagingGroup.end(); }

flagcxResult_t
bootstrapAdaptorDevCommReqsInit(flagcxInnerComm_t /*comm*/,
                                flagcxDevCommRequirements * /*reqs*/) {
  return flagcxNotSupported;
}

flagcxResult_t
bootstrapAdaptorDevCommCreate(flagcxInnerComm_t /*comm*/,
                              const flagcxDevCommRequirements * /*reqs*/,
                              flagcxInnerDevComm_t * /*devComm*/) {
  return flagcxNotSupported;
}

flagcxResult_t
bootstrapAdaptorDevCommDestroy(flagcxInnerComm_t /*comm*/,
                               flagcxInnerDevComm_t /*devComm*/) {
  return flagcxNotSupported;
}

struct flagcxCCLAdaptor bootstrapAdaptor = {
    "BOOTSTRAP",
    // Basic functions
    bootstrapAdaptorGetVersion, bootstrapAdaptorGetUniqueId,
    bootstrapAdaptorGetErrorString, bootstrapAdaptorGetLastError,
    bootstrapAdaptorGetStagedBuffer,
    // Communicator functions
    bootstrapAdaptorCommInitRank, bootstrapAdaptorCommFinalize,
    bootstrapAdaptorCommDestroy, bootstrapAdaptorCommAbort,
    bootstrapAdaptorCommResume, bootstrapAdaptorCommSuspend,
    bootstrapAdaptorCommCount, bootstrapAdaptorCommCuDevice,
    bootstrapAdaptorCommUserRank, bootstrapAdaptorCommGetAsyncError,
    bootstrapAdaptorMemAlloc, bootstrapAdaptorMemFree,
    bootstrapAdaptorCommRegister, bootstrapAdaptorCommDeregister,
    // Symmetric functions
    bootstrapAdaptorCommWindowRegister, bootstrapAdaptorCommWindowDeregister,
    // Communication functions
    bootstrapAdaptorReduce, bootstrapAdaptorGather, bootstrapAdaptorScatter,
    bootstrapAdaptorBroadcast, bootstrapAdaptorAllReduce,
    bootstrapAdaptorReduceScatter, bootstrapAdaptorAllGather,
    bootstrapAdaptorAlltoAll, bootstrapAdaptorAlltoAllv, bootstrapAdaptorSend,
    bootstrapAdaptorRecv,
    // Group semantics
    bootstrapAdaptorGroupStart, bootstrapAdaptorGroupEnd,
    // Device API
    bootstrapAdaptorDevCommReqsInit, bootstrapAdaptorDevCommCreate,
    bootstrapAdaptorDevCommDestroy,
    // Native communicator name
    flagcxCCLAdaptorUnsupportedCommGetName};

#endif // USE_BOOTSTRAP_ADAPTOR
