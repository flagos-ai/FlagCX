#include "mpi_adaptor.h"
#include <climits>
#include <functional>

#ifdef USE_MPI_ADAPTOR
#include "host_staging.h"

static thread_local hostStagingGroup stagingGroup;

static flagcxResult_t validateComm(flagcxInnerComm_t comm) {
  if (!comm || !comm->base) {
    return flagcxInvalidArgument;
  }

  if (!comm->base->isValidContext()) {
    printf("Error: Invalid MPI context: %s\n",
           comm->base->getLastError().c_str());
    return flagcxInternalError;
  }

  return flagcxSuccess;
}

flagcxResult_t mpiAdaptorGetVersion(int *version) {
  int subversion;
  int result = MPI_Get_version(version, &subversion);
  return (result == MPI_SUCCESS) ? flagcxSuccess : flagcxInternalError;
}

flagcxResult_t mpiAdaptorGetUniqueId(flagcxInnerUniqueId_t *uniqueId) {
  return flagcxSuccess;
}

static flagcxResult_t mpiCleanupOwner(flagcxInnerComm_t comm) {
  if (!comm)
    return flagcxInvalidArgument;
  if (!comm->base)
    return flagcxSuccess;
  return hostReleaseStaging(comm->base->staging);
}

flagcxResult_t mpiAdaptorGetStagedBuffer(const flagcxInnerComm_t comm,
                                         void **buff, size_t size,
                                         int stageKind) {
  if (comm == NULL || comm->base == nullptr || buff == NULL)
    return flagcxInvalidArgument;
  return hostAcquireStaging(comm->base->staging, stagingGroup, size, stageKind,
                            buff);
}

const char *mpiAdaptorGetErrorString(flagcxResult_t result) {
  switch (result) {
    case flagcxSuccess:
      return "MPI Success";
    case flagcxInternalError:
      return "MPI Internal Error";
    default:
      return "MPI Unknown Error";
  }
}

const char *mpiAdaptorGetLastError(flagcxInnerComm_t comm) {

  return "MPI: No Error";
}

flagcxResult_t mpiAdaptorCommInitRank(flagcxInnerComm_t *comm, int nranks,
                                      flagcxInnerUniqueId_t /*commId*/,
                                      int rank,
                                      struct bootstrapState *bootstrap) {
  if (!comm || nranks <= 0 || rank < 0 || rank >= nranks)
    return flagcxInvalidArgument;

  int initialized = 0, finalized = 0;
  if (MPI_Initialized(&initialized) != MPI_SUCCESS ||
      MPI_Finalized(&finalized) != MPI_SUCCESS)
    return flagcxInternalError;
  if (finalized)
    return flagcxInvalidUsage;

  if (!initialized) {
    int provided;
    int result = MPI_Init_thread(NULL, NULL, MPI_THREAD_MULTIPLE, &provided);
    if (result != MPI_SUCCESS) {
      return flagcxInternalError;
    }

    if (provided < MPI_THREAD_SERIALIZED) {
      printf("Warning: MPI does not support required thread level\n");
    }
  }

  // HostRunner stages root buffers using FlagCX ranks. This adaptor uses
  // MPI_COMM_WORLD directly, so neither ordering nor membership may differ.
  int mpiRank = -1, mpiSize = 0;
  if (MPI_Comm_rank(MPI_COMM_WORLD, &mpiRank) != MPI_SUCCESS ||
      MPI_Comm_size(MPI_COMM_WORLD, &mpiSize) != MPI_SUCCESS)
    return flagcxInternalError;
  if (rank != mpiRank || nranks != mpiSize) {
    WARN("FlagCX rank/size %d/%d does not match MPI_COMM_WORLD %d/%d", rank,
         nranks, mpiRank, mpiSize);
    return flagcxInvalidUsage;
  }

  if (*comm && (*comm)->base)
    return flagcxInvalidUsage;
  std::shared_ptr<flagcxMpiContext> context;
  try {
    context = std::make_shared<flagcxMpiContext>(rank, nranks, bootstrap);
  } catch (const std::bad_alloc &) {
    return flagcxSystemError;
  }
  if (!context->isValidContext()) {
    WARN("Failed to create MPI context: %s", context->getLastError().c_str());
    return flagcxInternalError;
  }

  if (!*comm) {
    // Compute the size here because flagcxInnerComm varies by adaptor.
    void *storage = malloc(sizeof(**comm));
    if (!storage)
      return flagcxSystemError;
    *comm = new (storage) flagcxInnerComm{};
  }
  (*comm)->base = std::move(context);
  return flagcxSuccess;
}

flagcxResult_t mpiAdaptorCommFinalize(flagcxInnerComm_t comm) {
  flagcxResult_t result = mpiCleanupOwner(comm);
  if (result != flagcxSuccess)
    return result;
  comm->base.reset();
  return flagcxSuccess;
}

flagcxResult_t mpiAdaptorCommDestroy(flagcxInnerComm_t comm) {
  flagcxResult_t result = mpiAdaptorCommFinalize(comm);
  if (result != flagcxSuccess)
    return result;
  comm->~flagcxInnerComm();
  free(comm);
  return flagcxSuccess;
}

flagcxResult_t mpiAdaptorCommAbort(flagcxInnerComm_t comm) {
  return mpiAdaptorCommFinalize(comm);
}

flagcxResult_t mpiAdaptorCommResume(flagcxInnerComm_t comm) {
  return flagcxNotSupported;
}

flagcxResult_t mpiAdaptorCommSuspend(flagcxInnerComm_t comm) {
  return flagcxNotSupported;
}

flagcxResult_t mpiAdaptorCommCount(const flagcxInnerComm_t comm, int *count) {
  *count = comm->base->getSize();
  return flagcxSuccess;
}

flagcxResult_t mpiAdaptorCommCuDevice(const flagcxInnerComm_t comm,
                                      int *device) {
  *device = -1;
  return flagcxSuccess;
}

flagcxResult_t mpiAdaptorCommUserRank(const flagcxInnerComm_t comm, int *rank) {
  *rank = comm->base->getRank();
  return flagcxSuccess;
}

flagcxResult_t mpiAdaptorCommGetAsyncError(flagcxInnerComm_t comm,
                                           flagcxResult_t *asyncError) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t mpiAdaptorMemAlloc(void **ptr, size_t size) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t mpiAdaptorMemFree(void *ptr) { return flagcxNotSupported; }

// TODO: unsupported
flagcxResult_t mpiAdaptorCommRegister(flagcxInnerComm_t comm, void *buff,
                                      size_t size, void **handle) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t mpiAdaptorCommDeregister(flagcxInnerComm_t comm, void *handle) {
  return flagcxNotSupported;
}

flagcxResult_t mpiAdaptorCommWindowRegister(flagcxInnerComm_t comm, void *buff,
                                            size_t size,
                                            flagcxInnerWindow_t *win,
                                            int winFlags) {
  return flagcxNotSupported;
}

flagcxResult_t mpiAdaptorCommWindowDeregister(flagcxInnerComm_t comm,
                                              flagcxInnerWindow_t win) {
  return flagcxNotSupported;
}

flagcxResult_t mpiAdaptorReduce(const void *sendbuff, void *recvbuff,
                                size_t count, flagcxDataType_t datatype,
                                flagcxRedOp_t op, int root,
                                flagcxInnerComm_t comm,
                                flagcxStream_t /*stream*/) {
  int result;
  MPI_Op mpiOp = getFlagcxToMpiOp(op);
  CALL_MPI_REDUCE(datatype, sendbuff, recvbuff, count, mpiOp, root,
                  comm->base->getMpiComm(), &result);
  return (result == MPI_SUCCESS) ? flagcxSuccess : flagcxInternalError;
}

flagcxResult_t mpiAdaptorBroadcast(const void *sendbuff, void *recvbuff,
                                   size_t count, flagcxDataType_t datatype,
                                   int root, flagcxInnerComm_t comm,
                                   flagcxStream_t /*stream*/) {
  int result;
  void *buffer =
      (comm->base->getRank() == root) ? const_cast<void *>(sendbuff) : recvbuff;

  CALL_MPI_BCAST(datatype, buffer, count, root, comm->base->getMpiComm(),
                 &result);
  return (result == MPI_SUCCESS) ? flagcxSuccess : flagcxInternalError;
}

flagcxResult_t mpiAdaptorAllReduce(const void *sendbuff, void *recvbuff,
                                   size_t count, flagcxDataType_t datatype,
                                   flagcxRedOp_t op, flagcxInnerComm_t comm,
                                   flagcxStream_t /*stream*/) {
  FLAGCXCHECK(validateComm(comm));

  int result;
  MPI_Op mpiOp = getFlagcxToMpiOp(op);
  CALL_MPI_ALLREDUCE(datatype, sendbuff, recvbuff, count, mpiOp,
                     comm->base->getMpiComm(), &result);
  return (result == MPI_SUCCESS) ? flagcxSuccess : flagcxInternalError;
}

flagcxResult_t mpiAdaptorGather(const void *sendbuff, void *recvbuff,
                                size_t count, flagcxDataType_t datatype,
                                int root, flagcxInnerComm_t comm,
                                flagcxStream_t /*stream*/) {
  int result;
  CALL_MPI_GATHER(datatype, sendbuff, count, recvbuff, count, root,
                  comm->base->getMpiComm(), &result);
  return (result == MPI_SUCCESS) ? flagcxSuccess : flagcxInternalError;
}

flagcxResult_t mpiAdaptorScatter(const void *sendbuff, void *recvbuff,
                                 size_t count, flagcxDataType_t datatype,
                                 int root, flagcxInnerComm_t comm,
                                 flagcxStream_t /*stream*/) {
  int result;
  CALL_MPI_SCATTER(datatype, sendbuff, count, recvbuff, count, root,
                   comm->base->getMpiComm(), &result);
  return (result == MPI_SUCCESS) ? flagcxSuccess : flagcxInternalError;
}

flagcxResult_t mpiAdaptorReduceScatter(const void *sendbuff, void *recvbuff,
                                       size_t recvcount,
                                       flagcxDataType_t datatype,
                                       flagcxRedOp_t op, flagcxInnerComm_t comm,
                                       flagcxStream_t /*stream*/) {
  int result;
  MPI_Op mpiOp = getFlagcxToMpiOp(op);
  CALL_MPI_REDUCE_SCATTER(datatype, sendbuff, recvbuff, recvcount, mpiOp,
                          comm->base->getMpiComm(), &result);
  return (result == MPI_SUCCESS) ? flagcxSuccess : flagcxInternalError;
}

flagcxResult_t mpiAdaptorAllGather(const void *sendbuff, void *recvbuff,
                                   size_t sendcount, flagcxDataType_t datatype,
                                   flagcxInnerComm_t comm,
                                   flagcxStream_t /*stream*/) {
  int result;
  CALL_MPI_ALLGATHER(datatype, sendbuff, sendcount, recvbuff, sendcount,
                     comm->base->getMpiComm(), &result);
  return (result == MPI_SUCCESS) ? flagcxSuccess : flagcxInternalError;
}

flagcxResult_t mpiAdaptorAlltoAll(const void *sendbuff, void *recvbuff,
                                  size_t count, flagcxDataType_t datatype,
                                  flagcxInnerComm_t comm,
                                  flagcxStream_t /*stream*/) {
  int result;
  CALL_MPI_ALLTOALL(datatype, sendbuff, count, recvbuff, count,
                    comm->base->getMpiComm(), &result);
  return (result == MPI_SUCCESS) ? flagcxSuccess : flagcxInternalError;
}

flagcxResult_t mpiAdaptorAlltoAllv(const void *sendbuff, size_t *sendcounts,
                                   size_t *sdispls, void *recvbuff,
                                   size_t *recvcounts, size_t *rdispls,
                                   flagcxDataType_t datatype,
                                   flagcxInnerComm_t comm,
                                   flagcxStream_t /*stream*/) {
  FLAGCXCHECK(validateComm(comm));

  // validate parameters
  if (!sendcounts || !sdispls || !recvcounts || !rdispls) {
    printf(
        "Error: AlltoAllv requires non-null count and displacement arrays\n");
    return flagcxInvalidArgument;
  }

  int size = comm->base->getSize();
  MPI_Datatype mpiDatatype = getFlagcxToMpiDataType(datatype);

  std::vector<int> mpiSendcounts(size), mpiRecvcounts(size);
  std::vector<int> mpiSdispls(size), mpiRdispls(size);

  for (int i = 0; i < size; i++) {
    if (sendcounts[i] > INT_MAX || recvcounts[i] > INT_MAX ||
        (sendcounts[i] && sdispls[i] > INT_MAX) ||
        (recvcounts[i] && rdispls[i] > INT_MAX))
      return flagcxInvalidArgument;
    mpiSendcounts[i] = static_cast<int>(sendcounts[i]);
    mpiRecvcounts[i] = static_cast<int>(recvcounts[i]);
    mpiSdispls[i] = sendcounts[i] ? static_cast<int>(sdispls[i]) : 0;
    mpiRdispls[i] = recvcounts[i] ? static_cast<int>(rdispls[i]) : 0;
  }

  int result =
      MPI_Alltoallv(sendbuff, mpiSendcounts.data(), mpiSdispls.data(),
                    mpiDatatype, recvbuff, mpiRecvcounts.data(),
                    mpiRdispls.data(), mpiDatatype, comm->base->getMpiComm());

  return (result == MPI_SUCCESS) ? flagcxSuccess : flagcxInternalError;
}

flagcxResult_t mpiAdaptorSend(const void *sendbuff, size_t count,
                              flagcxDataType_t datatype, int peer,
                              flagcxInnerComm_t comm,
                              flagcxStream_t /*stream*/) {
  FLAGCXCHECK(validateComm(comm));

  // validate peer range
  if (peer < 0 || peer >= comm->base->getSize()) {
    printf("Error: Invalid peer %d, must be in range [0, %d)\n", peer,
           comm->base->getSize());
    return flagcxInvalidArgument;
  }

  MPI_Datatype mpiDatatype = getFlagcxToMpiDataType(datatype);
  int tag = 0;

  int result = MPI_Send(sendbuff, static_cast<int>(count), mpiDatatype, peer,
                        tag, comm->base->getMpiComm());

  return (result == MPI_SUCCESS) ? flagcxSuccess : flagcxSystemError;
}

flagcxResult_t mpiAdaptorRecv(void *recvbuff, size_t count,
                              flagcxDataType_t datatype, int peer,
                              flagcxInnerComm_t comm,
                              flagcxStream_t /*stream*/) {
  FLAGCXCHECK(validateComm(comm));

  // validate peer range (allow MPI_ANY_SOURCE)
  if (peer != MPI_ANY_SOURCE && (peer < 0 || peer >= comm->base->getSize())) {
    printf(
        "Error: Invalid peer %d, must be in range [0, %d) or MPI_ANY_SOURCE\n",
        peer, comm->base->getSize());
    return flagcxInvalidArgument;
  }

  MPI_Datatype mpiDatatype = getFlagcxToMpiDataType(datatype);
  int tag = 0;
  MPI_Status status;

  int result = MPI_Recv(recvbuff, static_cast<int>(count), mpiDatatype, peer,
                        tag, comm->base->getMpiComm(), &status);

  return (result == MPI_SUCCESS) ? flagcxSuccess : flagcxSystemError;
}

flagcxResult_t mpiAdaptorGroupStart() { return stagingGroup.start(); }

flagcxResult_t mpiAdaptorGroupEnd() { return stagingGroup.end(); }

flagcxResult_t mpiAdaptorDevCommReqsInit(flagcxInnerComm_t /*comm*/,
                                         flagcxDevCommRequirements * /*reqs*/) {
  return flagcxNotSupported;
}

flagcxResult_t
mpiAdaptorDevCommCreate(flagcxInnerComm_t /*comm*/,
                        const flagcxDevCommRequirements * /*reqs*/,
                        flagcxInnerDevComm_t * /*devComm*/) {
  return flagcxNotSupported;
}

flagcxResult_t mpiAdaptorDevCommDestroy(flagcxInnerComm_t /*comm*/,
                                        flagcxInnerDevComm_t /*devComm*/) {
  return flagcxNotSupported;
}

struct flagcxCCLAdaptor mpiAdaptor = {
    "MPI",
    // Basic functions
    mpiAdaptorGetVersion, mpiAdaptorGetUniqueId, mpiAdaptorGetErrorString,
    mpiAdaptorGetLastError, mpiAdaptorGetStagedBuffer,
    // Communicator functions
    mpiAdaptorCommInitRank, mpiAdaptorCommFinalize, mpiAdaptorCommDestroy,
    mpiAdaptorCommAbort, mpiAdaptorCommResume, mpiAdaptorCommSuspend,
    mpiAdaptorCommCount, mpiAdaptorCommCuDevice, mpiAdaptorCommUserRank,
    mpiAdaptorCommGetAsyncError, mpiAdaptorMemAlloc, mpiAdaptorMemFree,
    mpiAdaptorCommRegister, mpiAdaptorCommDeregister,
    // Symmetric functions
    mpiAdaptorCommWindowRegister, mpiAdaptorCommWindowDeregister,
    // Communication functions
    mpiAdaptorReduce, mpiAdaptorGather, mpiAdaptorScatter, mpiAdaptorBroadcast,
    mpiAdaptorAllReduce, mpiAdaptorReduceScatter, mpiAdaptorAllGather,
    mpiAdaptorAlltoAll, mpiAdaptorAlltoAllv, mpiAdaptorSend, mpiAdaptorRecv,
    // Group semantics
    mpiAdaptorGroupStart, mpiAdaptorGroupEnd,
    // Device API
    mpiAdaptorDevCommReqsInit, mpiAdaptorDevCommCreate,
    mpiAdaptorDevCommDestroy,
    // Native communicator name
    flagcxCCLAdaptorUnsupportedCommGetName};

#endif // USE_MPI_ADAPTOR
