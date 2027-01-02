#include "sunrise_adaptor.h"

#ifdef USE_SUNRISE_ADAPTOR
#include <map>

static_assert(sizeof(pcclUniqueId) <= sizeof(flagcxInnerUniqueId),
              "pcclUniqueId does not fit inside flagcxInnerUniqueId");

// Datatype and reduction op mappings
std::map<flagcxDataType_t, pcclDataType_t> f2p_datatype_map = {
    {flagcxInt8, pcclInt8},        {flagcxUint8, pcclUint8},
    {flagcxInt, pcclInt},          {flagcxInt32, pcclInt32},
    {flagcxUint32, pcclUint32},    {flagcxInt64, pcclInt64},
    {flagcxUint64, pcclUint64},    {flagcxHalf, pcclHalf},
    {flagcxFloat16, pcclFloat16},  {flagcxBfloat16, pcclBfloat16},
    {flagcxFloat32, pcclFloat32},  {flagcxFloat, pcclFloat},
    {flagcxNumTypes, pcclTypesNum}};

std::map<flagcxRedOp_t, pcclRedOp_t> f2p_reduceop_map = {{flagcxSum, pcclSum},
                                                         {flagcxProd, pcclProd},
                                                         {flagcxMax, pcclMax},
                                                         {flagcxMin, pcclMin},
                                                         {flagcxAvg, pcclAvg}};

std::map<pcclResult_t, flagcxResult_t> p2f_ret_map = {
    {pcclSuccess, flagcxSuccess},
    {pcclUnhandledTangError, flagcxUnhandledDeviceError},
    {pcclSystemError, flagcxSystemError},
    {pcclInternalError, flagcxInternalError},
    {pcclInvalidArgument, flagcxInvalidArgument},
    {pcclInvalidUsage, flagcxInvalidUsage},
    {pcclRemoteError, flagcxRemoteError},
    {pcclInProgress, flagcxInProgress},
    // TODO: no match flagcx error for pcclInvalidDeviceIndex, use
    // flagcxUnhandledDeviceError temporarily
    {pcclInvalidDeviceIndex, flagcxUnhandledDeviceError},
    {pccl_NUM_RESULTS, flagcxNumResults}};

std::map<flagcxResult_t, pcclResult_t> f2p_ret_map = {
    {flagcxSuccess, pcclSuccess},
    {flagcxUnhandledDeviceError, pcclUnhandledTangError},
    {flagcxSystemError, pcclSystemError},
    {flagcxInternalError, pcclInternalError},
    {flagcxInvalidArgument, pcclInvalidArgument},
    {flagcxInvalidUsage, pcclInvalidUsage},
    {flagcxRemoteError, pcclRemoteError},
    {flagcxInProgress, pcclInProgress},
    {flagcxNumResults, pccl_NUM_RESULTS}};

flagcxResult_t pcclAdaptorGetVersion(int *version) {
  return (flagcxResult_t)p2f_ret_map[pcclGetVersion(version)];
}

flagcxResult_t pcclAdaptorGetUniqueId(flagcxInnerUniqueId_t *uniqueId) {
  if (*uniqueId == NULL) {
    flagcxCalloc(uniqueId, 1);
  }
  return (
      flagcxResult_t)p2f_ret_map[pcclGetUniqueId((pcclUniqueId *)(*uniqueId))];
}

const char *pcclAdaptorGetErrorString(flagcxResult_t result) {
  return pcclGetErrorString(f2p_ret_map[result]);
}

const char *pcclAdaptorGetLastError(flagcxInnerComm_t comm) {
  return pcclGetLastError(comm->base);
}

// TODO: unsupported
flagcxResult_t pcclAdaptorGetStagedBuffer(const flagcxInnerComm_t comm,
                                          void **buff, size_t size,
                                          int isRecv) {
  return flagcxUnhandledDeviceError;
}

// Communicator functions
flagcxResult_t pcclAdaptorCommInitRank(flagcxInnerComm_t *comm, int nranks,
                                       flagcxInnerUniqueId_t commId, int rank,
                                       struct bootstrapState * /*bootstrap*/) {
  if (*comm == NULL) {
    flagcxCalloc(comm, 1);
  }
  return (flagcxResult_t)p2f_ret_map[pcclCommInitRank(
      &(*comm)->base, nranks, *(pcclUniqueId *)commId, rank)];
}

// Not exposed in flagcxCCLAdaptor, while pccl has this function
flagcxResult_t pcclAdaptorCommInitAll(flagcxInnerComm_t *comm, int nranks,
                                      const int *devlist) {
  if (*comm == NULL) {
    flagcxCalloc(comm, 1);
  }
  return (flagcxResult_t)
      p2f_ret_map[pcclCommInitAll(&(*comm)->base, nranks, devlist)];
}

// TODO: unsupported
flagcxResult_t pcclAdaptorCommFinalize(flagcxInnerComm_t comm) {
  (void)comm;
  return flagcxNotSupported;
}

flagcxResult_t pcclAdaptorCommDestroy(flagcxInnerComm_t comm) {
  if (comm == NULL)
    return flagcxInvalidArgument;
  if (comm->base == NULL) {
    free(comm);
    return flagcxSuccess;
  }

  flagcxResult_t result =
      (flagcxResult_t)p2f_ret_map[pcclCommDestroy(comm->base)];
  if (result != flagcxSuccess)
    return result;
  free(comm);
  return flagcxSuccess;
}

flagcxResult_t pcclAdaptorCommAbort(flagcxInnerComm_t comm) {
  if (comm == NULL)
    return flagcxInvalidArgument;
  if (comm->base == NULL)
    return flagcxSuccess;
  flagcxResult_t result =
      (flagcxResult_t)p2f_ret_map[pcclCommAbort(comm->base)];
  if (result != flagcxSuccess)
    return result;
  // Native Abort consumes the SDK context. Keep the wrapper for owner cleanup.
  comm->base = NULL;
  return flagcxSuccess;
}

// TODO: unsupported
flagcxResult_t pcclAdaptorCommResume(flagcxInnerComm_t comm) {
  return flagcxUnhandledDeviceError;
}

// TODO: unsupported
flagcxResult_t pcclAdaptorCommSuspend(flagcxInnerComm_t comm) {
  return flagcxUnhandledDeviceError;
}

flagcxResult_t pcclAdaptorCommCount(const flagcxInnerComm_t comm, int *count) {
  return (flagcxResult_t)p2f_ret_map[pcclCommCount(comm->base, count)];
}

flagcxResult_t pcclAdaptorCommCuDevice(const flagcxInnerComm_t comm,
                                       int *device) {
  return (flagcxResult_t)p2f_ret_map[pcclCommCuDevice(comm->base, device)];
}

flagcxResult_t pcclAdaptorCommUserRank(const flagcxInnerComm_t comm,
                                       int *rank) {
  return (flagcxResult_t)p2f_ret_map[pcclCommUserRank(comm->base, rank)];
}

// Other adaptor calls can insert unknown codes into p2f_ret_map as success.
// Async polling must only confirm completion for an explicit pcclSuccess.
static flagcxResult_t pcclAsyncResultToFlagcx(pcclResult_t status) {
  switch (status) {
    case pcclSuccess:
      return flagcxSuccess;
    case pcclUnhandledTangError:
    case pcclInvalidDeviceIndex:
      return flagcxUnhandledDeviceError;
    case pcclSystemError:
      return flagcxSystemError;
    case pcclInternalError:
      return flagcxInternalError;
    case pcclInvalidArgument:
      return flagcxInvalidArgument;
    case pcclInvalidUsage:
      return flagcxInvalidUsage;
    case pcclRemoteError:
      return flagcxRemoteError;
    case pcclInProgress:
      return flagcxInProgress;
    default:
      return flagcxUnhandledDeviceError;
  }
}

flagcxResult_t pcclAdaptorCommGetAsyncError(flagcxInnerComm_t comm,
                                            flagcxResult_t *asyncError) {
  if (comm == nullptr || comm->base == nullptr || asyncError == nullptr)
    return flagcxInvalidArgument;

  pcclResult_t nativeError = pcclSuccess;
  const auto result =
      pcclAsyncResultToFlagcx(pcclCommGetAsyncError(comm->base, &nativeError));
  if (result == flagcxSuccess)
    *asyncError = pcclAsyncResultToFlagcx(nativeError);
  return result;
}

// TODO: unsupported
flagcxResult_t pcclAdaptorMemAlloc(void **ptr, size_t size) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t pcclAdaptorMemFree(void *ptr) { return flagcxNotSupported; }

// TODO: unsupported
flagcxResult_t pcclAdaptorCommRegister(flagcxInnerComm_t comm, void *buff,
                                       size_t size, void **handle) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t pcclAdaptorCommDeregister(flagcxInnerComm_t comm, void *handle) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t pcclAdaptorCommWindowRegister(flagcxInnerComm_t comm, void *buff,
                                             size_t size,
                                             flagcxInnerWindow_t *win,
                                             int winFlags) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t pcclAdaptorCommWindowDeregister(flagcxInnerComm_t comm,
                                               flagcxInnerWindow_t win) {
  return flagcxNotSupported;
}

flagcxResult_t pcclAdaptorReduce(const void *sendbuff, void *recvbuff,
                                 size_t count, flagcxDataType_t datatype,
                                 flagcxRedOp_t op, int root,
                                 flagcxInnerComm_t comm,
                                 flagcxStream_t stream) {
  return (flagcxResult_t)p2f_ret_map[pcclReduce(
      sendbuff, recvbuff, count, f2p_datatype_map[datatype],
      f2p_reduceop_map[op], root, comm->base, stream->base)];
}

// TODO: unsupported
flagcxResult_t pcclAdaptorGather(const void *sendbuff, void *recvbuff,
                                 size_t count, flagcxDataType_t datatype,
                                 int root, flagcxInnerComm_t comm,
                                 flagcxStream_t stream) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t pcclAdaptorScatter(const void *sendbuff, void *recvbuff,
                                  size_t count, flagcxDataType_t datatype,
                                  int root, flagcxInnerComm_t comm,
                                  flagcxStream_t stream) {
  return flagcxNotSupported;
}

flagcxResult_t pcclAdaptorBroadcast(const void *sendbuff, void *recvbuff,
                                    size_t count, flagcxDataType_t datatype,
                                    int root, flagcxInnerComm_t comm,
                                    flagcxStream_t stream) {
  return (flagcxResult_t)p2f_ret_map[pcclBroadcast(
      sendbuff, recvbuff, count, f2p_datatype_map[datatype], root, comm->base,
      stream->base)];
}

flagcxResult_t pcclAdaptorAllReduce(const void *sendbuff, void *recvbuff,
                                    size_t count, flagcxDataType_t datatype,
                                    flagcxRedOp_t op, flagcxInnerComm_t comm,
                                    flagcxStream_t stream) {
  // FlagCX bypasses PyTorch; ensure the comm's device is active.
  if (comm != nullptr && comm->base != nullptr) {
    int comm_dev = -1;
    if (pcclCommCuDevice(comm->base, &comm_dev) == pcclSuccess &&
        comm_dev >= 0) {
      tangSetDevice(comm_dev);
    }
  }
  return (flagcxResult_t)p2f_ret_map[pcclAllReduce(
      sendbuff, recvbuff, count, f2p_datatype_map[datatype],
      f2p_reduceop_map[op], comm->base, stream->base)];
}

flagcxResult_t
pcclAdaptorReduceScatter(const void *sendbuff, void *recvbuff, size_t recvcount,
                         flagcxDataType_t datatype, flagcxRedOp_t op,
                         flagcxInnerComm_t comm, flagcxStream_t stream) {
  return (flagcxResult_t)p2f_ret_map[pcclReduceScatter(
      sendbuff, recvbuff, recvcount, f2p_datatype_map[datatype],
      f2p_reduceop_map[op], comm->base, stream->base)];
}

flagcxResult_t pcclAdaptorAllGather(const void *sendbuff, void *recvbuff,
                                    size_t sendcount, flagcxDataType_t datatype,
                                    flagcxInnerComm_t comm,
                                    flagcxStream_t stream) {
  return (flagcxResult_t)p2f_ret_map[pcclAllGather(
      sendbuff, recvbuff, sendcount, f2p_datatype_map[datatype], comm->base,
      stream->base)];
}

// TODO: unsupported
flagcxResult_t pcclAdaptorAlltoAll(const void *sendbuff, void *recvbuff,
                                   size_t count, flagcxDataType_t datatype,
                                   flagcxInnerComm_t comm,
                                   flagcxStream_t stream) {
  return flagcxUnhandledDeviceError;
}

// TODO: unsupported
flagcxResult_t pcclAdaptorAlltoAllv(const void *sendbuff, size_t *sendcounts,
                                    size_t *sdispls, void *recvbuff,
                                    size_t *recvcounts, size_t *rdispls,
                                    flagcxDataType_t datatype,
                                    flagcxInnerComm_t comm,
                                    flagcxStream_t stream) {
  return flagcxUnhandledDeviceError;
}

flagcxResult_t pcclAdaptorSend(const void *sendbuff, size_t count,
                               flagcxDataType_t datatype, int peer,
                               flagcxInnerComm_t comm, flagcxStream_t stream) {
  return (flagcxResult_t)
      p2f_ret_map[pcclSend(sendbuff, count, f2p_datatype_map[datatype], peer,
                           comm->base, stream->base)];
}

flagcxResult_t pcclAdaptorRecv(void *recvbuff, size_t count,
                               flagcxDataType_t datatype, int peer,
                               flagcxInnerComm_t comm, flagcxStream_t stream) {
  return (flagcxResult_t)
      p2f_ret_map[pcclRecv(recvbuff, count, f2p_datatype_map[datatype], peer,
                           comm->base, stream->base)];
}

flagcxResult_t pcclAdaptorGroupStart(void) {
  return (flagcxResult_t)p2f_ret_map[pcclGroupStart()];
}

flagcxResult_t pcclAdaptorGroupEnd(void) {
  return (flagcxResult_t)p2f_ret_map[pcclGroupEnd()];
}

// Adaptor descriptor
struct flagcxCCLAdaptor pcclAdaptor = {
    "PCCL",
    // Basic functions
    pcclAdaptorGetVersion, pcclAdaptorGetUniqueId, pcclAdaptorGetErrorString,
    pcclAdaptorGetLastError, pcclAdaptorGetStagedBuffer,
    // Communicator functions
    pcclAdaptorCommInitRank, pcclAdaptorCommFinalize, pcclAdaptorCommDestroy,
    pcclAdaptorCommAbort, pcclAdaptorCommResume, pcclAdaptorCommSuspend,
    pcclAdaptorCommCount, pcclAdaptorCommCuDevice, pcclAdaptorCommUserRank,
    pcclAdaptorCommGetAsyncError, pcclAdaptorMemAlloc, pcclAdaptorMemFree,
    pcclAdaptorCommRegister, pcclAdaptorCommDeregister,
    // Symmetric functions
    pcclAdaptorCommWindowRegister, pcclAdaptorCommWindowDeregister,
    // Communication functions
    pcclAdaptorReduce, pcclAdaptorGather, pcclAdaptorScatter,
    pcclAdaptorBroadcast, pcclAdaptorAllReduce, pcclAdaptorReduceScatter,
    pcclAdaptorAllGather, pcclAdaptorAlltoAll, pcclAdaptorAlltoAllv,
    pcclAdaptorSend, pcclAdaptorRecv,
    // Group semantics
    pcclAdaptorGroupStart, pcclAdaptorGroupEnd,
    // Device API
    NULL, NULL, NULL,
    // Native communicator name
    flagcxCCLAdaptorUnsupportedCommGetName};

#endif // USE_SUNRISE_ADAPTOR
