#include "ascend_adaptor.h"

#ifdef USE_ASCEND_ADAPTOR

#include "adaptor.h"
#if __has_include(<aclnnop/aclnn_div.h>)
#include <aclnnop/aclnn_div.h>
#include <dlfcn.h>
#endif
#include "alloc.h"
#include "comm.h"
#include "debug.h"
#include <climits>
#include <map>
#include <memory>
#include <new>
#include <stdint.h>
#include <vector>

static_assert(sizeof(HcclRootInfo) <= sizeof(flagcxInnerUniqueId),
              "HcclRootInfo does not fit inside flagcxInnerUniqueId");

std::map<flagcxDataType_t, HcclDataType> f2h_datatype_map = {
    {flagcxInt8, HCCL_DATA_TYPE_INT8},
    {flagcxUint8, HCCL_DATA_TYPE_UINT8},
    {flagcxInt, HCCL_DATA_TYPE_INT32},
    {flagcxInt32, HCCL_DATA_TYPE_INT32},
    {flagcxInt64, HCCL_DATA_TYPE_INT64},
    {flagcxHalf, HCCL_DATA_TYPE_FP16},
    {flagcxFloat16, HCCL_DATA_TYPE_FP16},
    {flagcxBfloat16, HCCL_DATA_TYPE_BFP16},
    {flagcxFloat32, HCCL_DATA_TYPE_FP32},
    {flagcxFloat, HCCL_DATA_TYPE_FP32},
    {flagcxDouble, HCCL_DATA_TYPE_FP64},
};

std::map<flagcxRedOp_t, HcclReduceOp> f2h_reduceop_map = {
    {flagcxSum, HCCL_REDUCE_SUM},
    {flagcxProd, HCCL_REDUCE_PROD},
    {flagcxMax, HCCL_REDUCE_MAX},
    {flagcxMin, HCCL_REDUCE_MIN}};

// TODO: not match fully
std::map<HcclResult, flagcxResult_t> h2f_ret_map = {
    {HCCL_SUCCESS, flagcxSuccess},
    {HCCL_E_PARA, flagcxInvalidArgument},
    {HCCL_E_PTR, flagcxUnhandledDeviceError},
    {HCCL_E_MEMORY, flagcxUnhandledDeviceError},
    {HCCL_E_INTERNAL, flagcxInternalError},
    {HCCL_E_NOT_SUPPORT, flagcxNotSupported},
    {HCCL_E_NOT_FOUND, flagcxUnhandledDeviceError},
    {HCCL_E_UNAVAIL, flagcxUnhandledDeviceError},
    {HCCL_E_SYSCALL, flagcxUnhandledDeviceError},
    {HCCL_E_TIMEOUT, flagcxUnhandledDeviceError},
    {HCCL_E_OPEN_FILE_FAILURE, flagcxUnhandledDeviceError},
    {HCCL_E_TCP_CONNECT, flagcxUnhandledDeviceError},
    {HCCL_E_ROCE_CONNECT, flagcxUnhandledDeviceError},
    {HCCL_E_TCP_TRANSFER, flagcxUnhandledDeviceError},
    {HCCL_E_ROCE_TRANSFER, flagcxUnhandledDeviceError},
    {HCCL_E_RUNTIME, flagcxUnhandledDeviceError},
    {HCCL_E_DRV, flagcxUnhandledDeviceError},
    {HCCL_E_PROFILING, flagcxUnhandledDeviceError},
    {HCCL_E_CCE, flagcxUnhandledDeviceError},
    {HCCL_E_NETWORK, flagcxUnhandledDeviceError},
    {HCCL_E_AGAIN, flagcxUnhandledDeviceError},
    {HCCL_E_REMOTE, flagcxRemoteError},
    {HCCL_E_SUSPENDING, flagcxUnhandledDeviceError},
    {HCCL_E_RESERVED, flagcxUnhandledDeviceError}};

std::map<flagcxResult_t, HcclResult> f2h_ret_map = {
    {flagcxSuccess, HCCL_SUCCESS},
    {flagcxInternalError, HCCL_E_INTERNAL},
    {flagcxNotSupported, HCCL_E_NOT_SUPPORT},
    {flagcxInvalidArgument, HCCL_E_PARA},
    {flagcxRemoteError, HCCL_E_REMOTE},
    {flagcxUnhandledDeviceError, HCCL_E_RESERVED}};

// Match Core's thread-local nesting. An abandoned batch has not been
// submitted to HCCL and must never be inherited by the next caller.
struct hcclGroupState {
  int depth = 0;
  flagcxInnerComm_t comm = nullptr;
  flagcxStream_t stream = nullptr;
  std::vector<HcclSendRecvItem> items;

  flagcxResult_t append(flagcxInnerComm_t owner, flagcxStream_t queue,
                        HcclSendRecvItem entry) {
    // One HcclBatchSendRecv can address only one communicator and stream.
    if (!items.empty() && (comm != owner || stream->base != queue->base))
      return flagcxInvalidUsage;
    if (items.size() == UINT32_MAX)
      return flagcxInvalidUsage;
    try {
      items.push_back(entry);
    } catch (const std::bad_alloc &) {
      return flagcxSystemError;
    } catch (...) {
      return flagcxInternalError;
    }
    comm = owner;
    stream = queue;
    return flagcxSuccess;
  }
};

// Torch may call GroupEnd from a TLS destructor. Keep the batch alive
// through that call regardless of TLS destructor order.
static thread_local hcclGroupState *hcclGroup = nullptr;

// TODO: unsupported
flagcxResult_t hcclAdaptorGetVersion(int *version) {
  return flagcxNotSupported;
}

flagcxResult_t hcclAdaptorGetUniqueId(flagcxInnerUniqueId_t *uniqueId) {
  return (
      flagcxResult_t)h2f_ret_map[HcclGetRootInfo((HcclRootInfo *)(*uniqueId))];
}

flagcxResult_t hcclAdaptorGetStagedBuffer(const flagcxInnerComm_t comm,
                                          void **buff, size_t size,
                                          int isRecv) {
  return flagcxNotSupported;
}

const char *hcclAdaptorGetErrorString(flagcxResult_t result) {
  return HcclGetErrorString((HcclResult)f2h_ret_map[result]);
}

// TODO: unsupported
const char *hcclAdaptorGetLastError(flagcxInnerComm_t comm) {
  return "Not Implemented";
}

flagcxResult_t hcclAdaptorCommInitRank(flagcxInnerComm_t *comm, int nranks,
                                       flagcxInnerUniqueId_t commId, int rank,
                                       struct bootstrapState * /*bootstrap*/) {
  if (*comm == NULL) {
    flagcxCalloc(comm, 1);
  }
  return (flagcxResult_t)h2f_ret_map[HcclCommInitRootInfo(
      nranks, (HcclRootInfo *)commId, rank, &(*comm)->base)];
}

// TODO: unsupported
flagcxResult_t hcclAdaptorCommFinalize(flagcxInnerComm_t comm) {
  (void)comm;
  return flagcxNotSupported;
}

flagcxResult_t hcclAdaptorCommDestroy(flagcxInnerComm_t comm) {
  if (comm == NULL)
    return flagcxInvalidArgument;
  if (comm->base == NULL) {
    free(comm);
    return flagcxSuccess;
  }
  flagcxResult_t result =
      (flagcxResult_t)h2f_ret_map[HcclCommDestroy(comm->base)];
  if (result != flagcxSuccess)
    return result;
  free(comm);
  return flagcxSuccess;
}

// TODO: unsupported
flagcxResult_t hcclAdaptorCommAbort(flagcxInnerComm_t comm) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t hcclAdaptorCommResume(flagcxInnerComm_t comm) {
  return flagcxUnhandledDeviceError;
}

// TODO: unsupported
flagcxResult_t hcclAdaptorCommSuspend(flagcxInnerComm_t comm) {
  return flagcxUnhandledDeviceError;
}

flagcxResult_t hcclAdaptorCommCount(const flagcxInnerComm_t comm, int *count) {
  return (flagcxResult_t)
      h2f_ret_map[HcclGetRankSize(comm->base, (uint32_t *)count)];
}

// TODO: unsupported
flagcxResult_t hcclAdaptorCommCuDevice(const flagcxInnerComm_t comm,
                                       int *device) {
  return flagcxUnhandledDeviceError;
}

flagcxResult_t hcclAdaptorCommUserRank(const flagcxInnerComm_t comm,
                                       int *rank) {
  return (
      flagcxResult_t)h2f_ret_map[HcclGetRankId(comm->base, (uint32_t *)rank)];
}

flagcxResult_t hcclAdaptorCommGetAsyncError(flagcxInnerComm_t comm,
                                            flagcxResult_t *asyncError) {
  if (comm == NULL || comm->base == NULL || asyncError == NULL)
    return flagcxInvalidArgument;

  *asyncError = flagcxSuccess;
  HcclResult hcclAsyncError = HCCL_SUCCESS;
  HcclResult queryResult = HcclGetCommAsyncError(comm->base, &hcclAsyncError);
  std::map<HcclResult, flagcxResult_t>::const_iterator mapped =
      h2f_ret_map.find(queryResult);
  if (mapped == h2f_ret_map.end()) {
    WARN("HcclGetCommAsyncError returned unknown status %d",
         static_cast<int>(queryResult));
    return flagcxUnhandledDeviceError;
  }
  if (mapped->second != flagcxSuccess) {
    WARN("HcclGetCommAsyncError failed with status %d",
         static_cast<int>(queryResult));
    return mapped->second;
  }

  mapped = h2f_ret_map.find(hcclAsyncError);
  if (mapped == h2f_ret_map.end()) {
    WARN("HcclGetCommAsyncError reported unknown asynchronous error %d",
         static_cast<int>(hcclAsyncError));
    return flagcxUnhandledDeviceError;
  }
  *asyncError = mapped->second;
  if (*asyncError != flagcxSuccess)
    WARN("HcclGetCommAsyncError reported asynchronous error %d",
         static_cast<int>(hcclAsyncError));
  return flagcxSuccess;
}

flagcxResult_t hcclAdaptorMemAlloc(void **ptr, size_t size) {
  // This HCCL stack exposes no ncclMemAlloc-style allocator, and the
  // symmetric-window buffers handed back here are later exported through
  // the CANN device adaptor's IPC bookkeeping, which only knows about
  // allocations that went through cannAdaptorDeviceMalloc. Route the CCL
  // allocation through the active device adaptor so both requirements are
  // satisfied.
  if (deviceAdaptor == nullptr || deviceAdaptor->deviceMalloc == nullptr) {
    WARN("hcclAdaptorMemAlloc: device allocator is not available");
    return flagcxInternalError;
  }
  return deviceAdaptor->deviceMalloc(ptr, size, flagcxMemDevice, nullptr);
}

flagcxResult_t hcclAdaptorMemFree(void *ptr) {
  if (deviceAdaptor == nullptr || deviceAdaptor->deviceFree == nullptr) {
    WARN("hcclAdaptorMemFree: device deallocator is not available");
    return flagcxInternalError;
  }
  return deviceAdaptor->deviceFree(ptr, flagcxMemDevice, nullptr);
}

// TODO: unsupported
flagcxResult_t hcclAdaptorCommRegister(flagcxInnerComm_t comm, void *buff,
                                       size_t size, void **handle) {
  return flagcxNotSupported;
}

// TODO: unsupported
flagcxResult_t hcclAdaptorCommDeregister(flagcxInnerComm_t comm, void *handle) {
  return flagcxNotSupported;
}

flagcxResult_t hcclAdaptorCommWindowRegister(flagcxInnerComm_t comm, void *buff,
                                             size_t size,
                                             flagcxInnerWindow_t *win,
                                             int winFlags) {
  return flagcxNotSupported;
}

flagcxResult_t hcclAdaptorCommWindowDeregister(flagcxInnerComm_t comm,
                                               flagcxInnerWindow_t win) {
  return flagcxNotSupported;
}

#if __has_include(<aclnnop/aclnn_div.h>)
// Resolve optional CANN operators only when a multi-rank AVG needs division.
struct HcclAvgApi {
  void *lib = dlopen("libopapi.so", RTLD_LAZY | RTLD_LOCAL);
  template <typename T> T symbol(const char *name) const {
    return lib ? reinterpret_cast<T>(dlsym(lib, name)) : nullptr;
  }
  decltype(&aclCreateTensor) tensor = symbol<decltype(tensor)>("aclCreateTensor");
  decltype(&aclCreateScalar) scalar = symbol<decltype(scalar)>("aclCreateScalar");
  decltype(&aclDestroyTensor) freeTensor = symbol<decltype(freeTensor)>("aclDestroyTensor");
  decltype(&aclDestroyScalar) freeScalar = symbol<decltype(freeScalar)>("aclDestroyScalar");
  using Cancel = aclnnStatus (*)(aclOpExecutor *);
  Cancel cancel = symbol<Cancel>("aclDestroyAclOpExecutor");
  decltype(&aclnnInplaceDivsGetWorkspaceSize) prepare =
      symbol<decltype(prepare)>("aclnnInplaceDivsGetWorkspaceSize");
  decltype(&aclnnInplaceDivs) divide = symbol<decltype(divide)>("aclnnInplaceDivs");
  bool available() const {
    return tensor && scalar && freeTensor && freeScalar && cancel && prepare && divide;
  }
};
#endif

// HCCL provides SUM; normalize only the output owned by this rank.
template <typename Reduce>
static flagcxResult_t hcclReduction(flagcxRedOp_t op, flagcxDataType_t datatype,
                                    const void *input, void *output, size_t count, int root,
                                    flagcxInnerComm_t comm, flagcxStream_t stream,
                                    Reduce reduce) {
  if (op != flagcxAvg)
    return h2f_ret_map[reduce(f2h_reduceop_map[op])];

  // HCCL must also recognize the input dtype on the SUM-only path.
  if (!f2h_datatype_map.count(datatype))
    return flagcxNotSupported;
  uint32_t size, rank;
  if (HcclGetRankSize(comm->base, &size) != HCCL_SUCCESS || size == 0 ||
      (root >= 0 && HcclGetRankId(comm->base, &rank) != HCCL_SUCCESS))
    return flagcxUnhandledCCLError;
  auto submitSum = [&]() {
    HcclResult status = reduce(HCCL_REDUCE_SUM);
    if (status == HCCL_SUCCESS)
      return flagcxSuccess;
    auto it = h2f_ret_map.find(status);
    return it == h2f_ret_map.end() ? flagcxUnhandledCCLError : it->second;
  };
  if (size == 1 || count == 0)
    return submitSum();

#if __has_include(<aclnnop/aclnn_div.h>)
  aclDataType type;
  switch (datatype) {
    case flagcxHalf: type = ACL_FLOAT16; break;
    case flagcxBfloat16: type = ACL_BF16; break;
    case flagcxFloat: type = ACL_FLOAT; break;
    case flagcxDouble: type = ACL_DOUBLE; break;
    default: return flagcxNotSupported;
  }
  static const HcclAvgApi api;
  if (!api.available())
    return flagcxNotSupported;
  // Prepare DIV on every rank before SUM. Non-root Reduce has no output.
  bool ownsOutput = root < 0 || rank == static_cast<uint32_t>(root);
  const int64_t length = count, stride = 1;
  auto tensor = api.tensor(&length, 1, type, &stride, 0, ACL_FORMAT_ND,
                                &length, 1, ownsOutput ? output : const_cast<void *>(input));
  int64_t divisor = size;
  auto scalar = api.scalar(&divisor, ACL_INT64);
  aclOpExecutor *executor = nullptr;
  uint64_t workspace = 0;
  auto result = flagcxUnhandledDeviceError;
  if (tensor && scalar &&
      api.prepare(tensor, scalar, &workspace, &executor) == 0) {
    result = workspace == 0 ? submitSum() : flagcxNotSupported;
    if (result == flagcxSuccess && ownsOutput) {
      if (api.divide(nullptr, 0, executor, stream->base) != 0)
        result = flagcxUnhandledDeviceError;
    } else if (api.cancel(executor) != 0) {
      result = flagcxUnhandledDeviceError;
    }
  }
  if (scalar) api.freeScalar(scalar);
  if (tensor) api.freeTensor(tensor);
  return result;
#else
  return flagcxNotSupported;
#endif
}

flagcxResult_t hcclAdaptorReduce(const void *sendbuff, void *recvbuff,
                                 size_t count, flagcxDataType_t datatype,
                                 flagcxRedOp_t op, int root,
                                 flagcxInnerComm_t comm,
                                 flagcxStream_t stream) {
  return hcclReduction(op, datatype, sendbuff, recvbuff, count, root, comm, stream,
                       [&](HcclReduceOp reduceOp) {
    return HcclReduce((void *)sendbuff, recvbuff, count, f2h_datatype_map[datatype],
                      reduceOp, root, comm->base, stream->base);
  });
}

// TODO: unsupported
flagcxResult_t hcclAdaptorGather(const void *sendbuff, void *recvbuff,
                                 size_t count, flagcxDataType_t datatype,
                                 int root, flagcxInnerComm_t comm,
                                 flagcxStream_t stream) {
  uint32_t rank, nranks;
  HcclResult res = HCCL_SUCCESS;
  res = HcclGetRankSize(comm->base, &nranks);
  res = HcclGetRankId(comm->base, &rank);
  size_t size = count * getFlagcxDataTypeSize(datatype);
  char *buffer = static_cast<char *>(recvbuff);
  std::vector<HcclSendRecvItem> sendRecvInfo;
  if (rank == root) {
    for (uint32_t r = 0; r < nranks; r++) {
      sendRecvInfo.emplace_back(HcclSendRecvItem{
          HcclSendRecvType::HCCL_RECV, static_cast<void *>(buffer + r * size),
          size, HcclDataType::HCCL_DATA_TYPE_INT8, r});
    }
  }
  void *sendbuffptr = (void *)sendbuff;
  sendRecvInfo.emplace_back(
      HcclSendRecvItem{HcclSendRecvType::HCCL_SEND, sendbuffptr, size,
                       HcclDataType::HCCL_DATA_TYPE_INT8, (uint32_t)root});
  uint32_t itemNum = sendRecvInfo.size();
  HcclBatchSendRecv(sendRecvInfo.data(), itemNum, comm->base, stream->base);

  return (flagcxResult_t)h2f_ret_map[res];
}

flagcxResult_t hcclAdaptorScatter(const void *sendbuff, void *recvbuff,
                                  size_t count, flagcxDataType_t datatype,
                                  int root, flagcxInnerComm_t comm,
                                  flagcxStream_t stream) {
  void *sendbuffptr = (void *)sendbuff;
  return (flagcxResult_t)h2f_ret_map[HcclScatter(
      sendbuffptr, recvbuff, count, (HcclDataType)f2h_datatype_map[datatype],
      root, comm->base, stream->base)];
}

flagcxResult_t hcclAdaptorBroadcast(const void *sendbuff, void *recvbuff,
                                    size_t count, flagcxDataType_t datatype,
                                    int root, flagcxInnerComm_t comm,
                                    flagcxStream_t stream) {

  const size_t typeSize = getFlagcxDataTypeSize(datatype);
  if (typeSize == 0 || count > SIZE_MAX / typeSize)
    return flagcxInvalidArgument;

  uint32_t rank;
  if (HcclGetRankId(comm->base, &rank) != HCCL_SUCCESS)
    return flagcxUnhandledDeviceError;
  if (rank == root && sendbuff != recvbuff && count != 0) {
    const size_t bytes = count * typeSize;
    DEVCHECK(aclrtMemcpy(recvbuff, bytes, sendbuff, bytes,
                         ACL_MEMCPY_DEVICE_TO_DEVICE));
  }
  void *buffer = (rank == root) ? const_cast<void *>(sendbuff) : recvbuff;
  return (flagcxResult_t)h2f_ret_map[HcclBroadcast(
      buffer, count, (HcclDataType)f2h_datatype_map[datatype], root, comm->base,
      stream->base)];
}

flagcxResult_t hcclAdaptorAllReduce(const void *sendbuff, void *recvbuff,
                                    size_t count, flagcxDataType_t datatype,
                                    flagcxRedOp_t op, flagcxInnerComm_t comm,
                                    flagcxStream_t stream) {
  return hcclReduction(op, datatype, sendbuff, recvbuff, count, -1, comm, stream,
                       [&](HcclReduceOp reduceOp) {
    return HcclAllReduce((void *)sendbuff, recvbuff, count, f2h_datatype_map[datatype],
                      reduceOp, comm->base, stream->base);
  });
}

flagcxResult_t
hcclAdaptorReduceScatter(const void *sendbuff, void *recvbuff, size_t recvcount,
                         flagcxDataType_t datatype, flagcxRedOp_t op,
                         flagcxInnerComm_t comm, flagcxStream_t stream) {
  return hcclReduction(op, datatype, sendbuff, recvbuff, recvcount, -1, comm, stream,
                       [&](HcclReduceOp reduceOp) {
    return HcclReduceScatter((void *)sendbuff, recvbuff, recvcount, f2h_datatype_map[datatype],
                      reduceOp, comm->base, stream->base);
  });
}

flagcxResult_t hcclAdaptorAllGather(const void *sendbuff, void *recvbuff,
                                    size_t sendcount, flagcxDataType_t datatype,
                                    flagcxInnerComm_t comm,
                                    flagcxStream_t stream) {
  void *sendbuffptr = (void *)sendbuff;
  return (flagcxResult_t)h2f_ret_map[HcclAllGather(
      sendbuffptr, recvbuff, sendcount,
      (HcclDataType)f2h_datatype_map[datatype], comm->base, stream->base)];
}

flagcxResult_t hcclAdaptorAlltoAll(const void *sendbuff, void *recvbuff,
                                   size_t count, flagcxDataType_t datatype,
                                   flagcxInnerComm_t comm,
                                   flagcxStream_t stream) {
  void *sendbuffptr = (void *)sendbuff;
  return (flagcxResult_t)h2f_ret_map[HcclAlltoAll(
      sendbuffptr, count, (HcclDataType)f2h_datatype_map[datatype], recvbuff,
      count, (HcclDataType)f2h_datatype_map[datatype], comm->base,
      stream->base)];
}

flagcxResult_t hcclAdaptorAlltoAllv(const void *sendbuff, size_t *sendcounts,
                                    size_t *sdispls, void *recvbuff,
                                    size_t *recvcounts, size_t *rdispls,
                                    flagcxDataType_t datatype,
                                    flagcxInnerComm_t comm,
                                    flagcxStream_t stream) {
  void *sendbuffptr = (void *)sendbuff;
  return (flagcxResult_t)h2f_ret_map[HcclAlltoAllV(
      sendbuffptr, sendcounts, sdispls,
      (HcclDataType)f2h_datatype_map[datatype], recvbuff, recvcounts, rdispls,
      (HcclDataType)f2h_datatype_map[datatype], comm->base, stream->base)];
}

flagcxResult_t hcclAdaptorSend(const void *sendbuff, size_t count,
                               flagcxDataType_t datatype, int peer,
                               flagcxInnerComm_t comm, flagcxStream_t stream) {
  void *sendbuffptr = (void *)sendbuff;
  HcclDataType hcclDatatype = (HcclDataType)f2h_datatype_map[datatype];
  if (!hcclGroup) {
    return (flagcxResult_t)
        h2f_ret_map[HcclSend(sendbuffptr, count, hcclDatatype, (uint32_t)peer,
                             comm->base, stream->base)];
  }

  return hcclGroup->append(comm, stream,
                           HcclSendRecvItem{HcclSendRecvType::HCCL_SEND,
                                            sendbuffptr, count, hcclDatatype,
                                            (uint32_t)peer});
}

flagcxResult_t hcclAdaptorRecv(void *recvbuff, size_t count,
                               flagcxDataType_t datatype, int peer,
                               flagcxInnerComm_t comm, flagcxStream_t stream) {
  HcclDataType hcclDatatype = (HcclDataType)f2h_datatype_map[datatype];
  if (!hcclGroup) {
    return (flagcxResult_t)
        h2f_ret_map[HcclRecv(recvbuff, count, hcclDatatype, (uint32_t)peer,
                             comm->base, stream->base)];
  }

  return hcclGroup->append(comm, stream,
                           HcclSendRecvItem{HcclSendRecvType::HCCL_RECV,
                                            recvbuff, count, hcclDatatype,
                                            (uint32_t)peer});
}

flagcxResult_t hcclAdaptorGroupStart() {
  if (!hcclGroup) {
    hcclGroup = new (std::nothrow) hcclGroupState;
    if (!hcclGroup)
      return flagcxSystemError;
  }
  if (hcclGroup->depth == INT_MAX)
    return flagcxInvalidUsage;
  ++hcclGroup->depth;
  return flagcxSuccess;
}

flagcxResult_t hcclAdaptorGroupEnd() {
  if (!hcclGroup)
    return flagcxInvalidUsage;
  if (--hcclGroup->depth)
    return flagcxSuccess;
  std::unique_ptr<hcclGroupState> batch(hcclGroup);
  hcclGroup = nullptr;
  if (batch->items.empty())
    return flagcxSuccess;
  auto result = HcclBatchSendRecv(batch->items.data(),
                                  static_cast<uint32_t>(batch->items.size()),
                                  batch->comm->base, batch->stream->base);
  auto mapped = h2f_ret_map.find(result);
  return mapped == h2f_ret_map.end() ? flagcxUnhandledDeviceError
                                     : mapped->second;
}

flagcxResult_t
hcclAdaptorDevCommReqsInit(flagcxInnerComm_t /*comm*/,
                           flagcxDevCommRequirements * /*reqs*/) {
  return flagcxNotSupported;
}

flagcxResult_t
hcclAdaptorDevCommCreate(flagcxInnerComm_t /*comm*/,
                         const flagcxDevCommRequirements * /*reqs*/,
                         flagcxInnerDevComm_t * /*devComm*/) {
  return flagcxNotSupported;
}

flagcxResult_t hcclAdaptorDevCommDestroy(flagcxInnerComm_t /*comm*/,
                                         flagcxInnerDevComm_t /*devComm*/) {
  return flagcxNotSupported;
}

struct flagcxCCLAdaptor hcclAdaptor = {
    "HCCL",
    // Basic functions
    hcclAdaptorGetVersion, hcclAdaptorGetUniqueId, hcclAdaptorGetErrorString,
    hcclAdaptorGetLastError, hcclAdaptorGetStagedBuffer,
    // Communicator functions
    hcclAdaptorCommInitRank, hcclAdaptorCommFinalize, hcclAdaptorCommDestroy,
    hcclAdaptorCommAbort, hcclAdaptorCommResume, hcclAdaptorCommSuspend,
    hcclAdaptorCommCount, hcclAdaptorCommCuDevice, hcclAdaptorCommUserRank,
    hcclAdaptorCommGetAsyncError, hcclAdaptorMemAlloc, hcclAdaptorMemFree,
    hcclAdaptorCommRegister, hcclAdaptorCommDeregister,
    // Symmetric functions
    hcclAdaptorCommWindowRegister, hcclAdaptorCommWindowDeregister,
    // Communication functions
    hcclAdaptorReduce, hcclAdaptorGather, hcclAdaptorScatter,
    hcclAdaptorBroadcast, hcclAdaptorAllReduce, hcclAdaptorReduceScatter,
    hcclAdaptorAllGather, hcclAdaptorAlltoAll, hcclAdaptorAlltoAllv,
    hcclAdaptorSend, hcclAdaptorRecv,
    // Group semantics
    hcclAdaptorGroupStart, hcclAdaptorGroupEnd,
    // Device API
    hcclAdaptorDevCommReqsInit, hcclAdaptorDevCommCreate,
    hcclAdaptorDevCommDestroy};

#endif // USE_ASCEND_ADAPTOR
