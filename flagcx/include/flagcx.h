#ifndef FLAGCX_H_
#define FLAGCX_H_

#include <stddef.h> // size_t
#include <stdint.h>

/* FlagCX API version — compile-time checks for consumers.
 * Bump MAJOR for breaking changes, MINOR for new APIs, PATCH for fixes. */
#define FLAGCX_VERSION_MAJOR 0
#define FLAGCX_VERSION_MINOR 15
#define FLAGCX_VERSION_PATCH 0
#define FLAGCX_VERSION_CODE                                                    \
  (FLAGCX_VERSION_MAJOR * 10000 + FLAGCX_VERSION_MINOR * 100 +                 \
   FLAGCX_VERSION_PATCH)

#ifdef __cplusplus
extern "C" {
#endif

/* Error type */
typedef enum {
  flagcxSuccess = 0,
  flagcxUnhandledDeviceError = 1,
  flagcxSystemError = 2,
  flagcxInternalError = 3,
  flagcxInvalidArgument = 4,
  flagcxInvalidUsage = 5,
  flagcxRemoteError = 6,
  flagcxInProgress = 7,
  flagcxUnhandledCCLError = 8,
  flagcxNotSupported = 9,
  flagcxNumResults = 10
} flagcxResult_t;

/* Data types */
typedef enum {
  flagcxInt8 = 0,
  flagcxChar = 0,
  flagcxUint8 = 1,
  flagcxInt32 = 2,
  flagcxInt = 2,
  flagcxUint32 = 3,
  flagcxInt64 = 4,
  flagcxUint64 = 5,
  flagcxFloat16 = 6,
  flagcxHalf = 6,
  flagcxFloat32 = 7,
  flagcxFloat = 7,
  flagcxFloat64 = 8,
  flagcxDouble = 8,
  flagcxBfloat16 = 9,
  flagcxNumTypes = 10
} flagcxDataType_t;

/* Reduction operation selector */
typedef enum { flagcxNumRedOps_dummy = 5 } flagcxRedOp_dummy_t;
typedef enum {
  flagcxSum = 0,
  flagcxProd = 1,
  flagcxMax = 2,
  flagcxMin = 3,
  flagcxAvg = 4,
  flagcxRedNoOp = 5,
  flagcxNumRedOps = 5,
  flagcxMaxRedOp = 0x7fffffff >> (32 - 8 * sizeof(flagcxRedOp_dummy_t))
} flagcxRedOp_t;

size_t getFlagcxDataTypeSize(flagcxDataType_t dtype);

/* Communication operation type */
typedef enum {
  flagcxCommOpSend = 0,
  flagcxCommOpRecv = 1,
  flagcxCommOpBroadcast = 2,
  flagcxCommOpGather = 3,
  flagcxCommOpScatter = 4,
  flagcxCommOpReduce = 5,
  flagcxCommOpAllReduce = 6,
  flagcxCommOpAllGather = 7,
  flagcxCommOpReduceScatter = 8,
  flagcxCommOpAlltoAll = 9,
  flagcxCommOpAlltoAllv = 10,
  flagcxCommNoOp = 11,
  flagcxNumCommOps = 12
} flagcxCommOp_t;

typedef enum {
  flagcxMemcpyHostToDevice = 0,
  flagcxMemcpyDeviceToHost = 1,
  flagcxMemcpyDeviceToDevice = 2
} flagcxMemcpyType_t;

typedef enum {
  flagcxMemHost = 0, // pinned memory
  flagcxMemDevice = 1,
  flagcxMemManaged = 2
} flagcxMemType_t;

typedef enum {
  flagcxEventDefault = 0,
  flagcxEventDisableTiming = 1
} flagcxEventType_t;

// TODO: add more vendor types
typedef enum {
  FLAGCX_VENDOR_NVIDIA = 0,
  FLAGCX_VENDOR_ILUVATAR_COREX = 1,
  FLAGCX_VENDOR_MLU = 2,
  FLAGCX_VENDOR_METAX = 3,
} flagcxVendorType;

#define FLAGCX_UNIQUE_ID_BYTES 256
typedef struct {
  char internal[FLAGCX_UNIQUE_ID_BYTES];
} flagcxUniqueId;
typedef flagcxUniqueId *flagcxUniqueId_t;

/* Opaque handle to flagcxComm */
typedef struct flagcxComm *flagcxComm_t;
/* Opaque handle to flagcxStream */
typedef struct flagcxStream *flagcxStream_t;
/* Opaque handle to flagcxEvent */
typedef struct flagcxEvent *flagcxEvent_t;
/* Opaque handle to flagcxIpcMemHandle */
typedef struct flagcxIpcMemHandle *flagcxIpcMemHandle_t;
/* Forward-declare inner window (defined in device adaptor header files) */
struct flagcxInnerWindow;
typedef struct flagcxInnerWindow *flagcxInnerWindow_t;
/* Forward-declare symmetric window (defined in sym_heap.h) */
struct flagcxSymWindow;
typedef struct flagcxSymWindow *flagcxSymWindow_t;
/* Opaque window handle (defined in sym_heap.h) */
struct flagcxWindow;
typedef struct flagcxWindow *flagcxWindow_t;

/* Func(kernel) arguments */
typedef struct {
  flagcxStream_t stream;
  flagcxEvent_t event;
  void **argList;
} flagcxFuncArgs;

struct flagcxDeviceHandle {
  // Basic functions
  flagcxResult_t (*deviceSynchronize)();
  flagcxResult_t (*deviceMemcpy)(void *dst, void *src, size_t size,
                                 flagcxMemcpyType_t type,
                                 flagcxStream_t stream);
  flagcxResult_t (*deviceMemset)(void *ptr, int value, size_t size,
                                 flagcxMemType_t type, flagcxStream_t stream);
  flagcxResult_t (*deviceMalloc)(void **ptr, size_t size, flagcxMemType_t type,
                                 flagcxStream_t stream);
  flagcxResult_t (*deviceFree)(void *ptr, flagcxMemType_t type,
                               flagcxStream_t stream);
  flagcxResult_t (*setDevice)(int dev);
  flagcxResult_t (*getDevice)(int *dev);
  flagcxResult_t (*getDeviceCount)(int *count);
  flagcxResult_t (*getVendor)(char *vendor);
  flagcxResult_t (*hostGetDevicePointer)(void **pDevice, void *pHost);
  // Stream functions
  flagcxResult_t (*streamCreate)(flagcxStream_t *stream);
  flagcxResult_t (*streamDestroy)(flagcxStream_t stream);
  flagcxResult_t (*streamCopy)(flagcxStream_t *newStream, void *oldStream);
  flagcxResult_t (*streamFree)(flagcxStream_t stream);
  flagcxResult_t (*streamSynchronize)(flagcxStream_t stream);
  flagcxResult_t (*streamQuery)(flagcxStream_t stream);
  flagcxResult_t (*streamWaitEvent)(flagcxStream_t stream, flagcxEvent_t event);
  // Event functions
  flagcxResult_t (*eventCreate)(flagcxEvent_t *event,
                                flagcxEventType_t eventType);
  flagcxResult_t (*eventDestroy)(flagcxEvent_t event);
  flagcxResult_t (*eventRecord)(flagcxEvent_t event, flagcxStream_t stream);
  flagcxResult_t (*eventSynchronize)(flagcxEvent_t event);
  flagcxResult_t (*eventQuery)(flagcxEvent_t event);
  flagcxResult_t (*eventElapsedTime)(float *ms, flagcxEvent_t start,
                                     flagcxEvent_t end);
  // IpcMemHandle functions
  flagcxResult_t (*ipcMemHandleCreate)(flagcxIpcMemHandle_t *handle,
                                       size_t *size);
  flagcxResult_t (*ipcMemHandleGet)(flagcxIpcMemHandle_t handle, void *devPtr);
  flagcxResult_t (*ipcMemHandleOpen)(flagcxIpcMemHandle_t handle,
                                     void **devPtr);
  flagcxResult_t (*ipcMemHandleClose)(void *devPtr);
  flagcxResult_t (*ipcMemHandleFree)(flagcxIpcMemHandle_t handle);
};
typedef struct flagcxDeviceHandle *flagcxDeviceHandle_t;

/* Initialize device handle — loads device/CCL adaptor plugins, returns a
 * populated device handle. Call before flagcxCommInitRank if you need device
 * operations (setDevice, getDeviceCount, streamCreate, etc.) early.
 * If not called explicitly, flagcxCommInitRank will load plugins internally. */
flagcxResult_t flagcxDeviceHandleInit(flagcxDeviceHandle_t *devHandle);

/* Free device handle — finalizes device/CCL adaptor plugins. */
flagcxResult_t flagcxDeviceHandleFree(flagcxDeviceHandle_t devHandle);

/* Deprecated: use flagcxDeviceHandleInit/Free and manage comm/uniqueId
 * separately */
struct flagcxHandlerGroup {
  flagcxUniqueId_t uniqueId;
  flagcxComm_t comm;
  flagcxDeviceHandle_t devHandle;
};
typedef struct flagcxHandlerGroup *flagcxHandlerGroup_t;

/* Deprecated: use flagcxDeviceHandleInit instead */
flagcxResult_t flagcxHandleInit(flagcxHandlerGroup_t *handler);

/* Deprecated: use flagcxDeviceHandleFree instead */
flagcxResult_t flagcxHandleFree(flagcxHandlerGroup_t handler);

/* Allocation and user-buffer registration. A backend may reserve more memory
 * than requested to satisfy its granularity, but FlagCX tracks the requested
 * size as the usable allocation boundary. */

/* Memory allocator selection */
typedef enum {
  flagcxMemCCL =
      0, /* CCL-managed in homogeneous mode; native platform allocation in
            heterogeneous mode. External CCL user buffers may also be
            registered without first calling flagcxMemAlloc. */
  flagcxMemSHMEM =
      1, /* SHMEM symmetric heap (NVSHMEM or XSHMEM). Buffers used
            by FlagCX Device API or SHMEM registration must be
            allocated by flagcxMemAlloc with this allocator. The
            selected SHMEM runtime must already be initialized;
            Device API users normally keep a flagcxDevComm alive. */
} flagcxMemAllocator_t;

/* flagcxMemFree requires the original base pointer and the same allocator that
 * were passed to flagcxMemAlloc. Pointers obtained directly from a native
 * allocator remain owned by that allocator and cannot be released through
 * flagcxMemFree. */

#ifdef __cplusplus
flagcxResult_t flagcxMemAlloc(void **ptr, size_t size,
                              flagcxMemAllocator_t allocator = flagcxMemCCL);
flagcxResult_t flagcxMemFree(void *ptr,
                             flagcxMemAllocator_t allocator = flagcxMemCCL);

/* Register/Deregister user buffer for zero-copy operation */
flagcxResult_t
flagcxCommRegister(const flagcxComm_t comm, void *buff, size_t size,
                   void **handle,
                   flagcxMemAllocator_t allocator = flagcxMemCCL);
flagcxResult_t
flagcxCommDeregister(const flagcxComm_t comm, void *handle,
                     flagcxMemAllocator_t allocator = flagcxMemCCL);
#else
flagcxResult_t flagcxMemAlloc(void **ptr, size_t size,
                              flagcxMemAllocator_t allocator);
flagcxResult_t flagcxMemFree(void *ptr, flagcxMemAllocator_t allocator);
flagcxResult_t flagcxCommRegister(const flagcxComm_t comm, void *buff,
                                  size_t size, void **handle,
                                  flagcxMemAllocator_t allocator);
flagcxResult_t flagcxCommDeregister(const flagcxComm_t comm, void *handle,
                                    flagcxMemAllocator_t allocator);
#endif

/* Window registration flags */
#define FLAGCX_WIN_ASYMMETRIC 0x00
#define FLAGCX_WIN_SYMMETRIC 0x01
// Compatibility name for the symmetric mode.
#define FLAGCX_WIN_COLL_SYMMETRIC FLAGCX_WIN_SYMMETRIC

/* Window modes are mutually exclusive values, not independent capability bits.
 * ASYMMETRIC uses node-local IPC peer pointers on the hetero Default backend;
 * SYMMETRIC requires node-local symmetric mappings. Both prepare NET for remote
 * nodes. Homo vendor backends support only SYMMETRIC. No automatic downgrade
 * between modes is performed. FLAGCX_VMM_ENABLE=0 disables SYMMETRIC requests
 * for every backend; enabling VMM does not select a mode or make an arbitrary
 * backing allocation IPC-compatible. Registration is
 * collective. Deregistration releases this rank's Window resources locally;
 * callers must finish local device work and ensure remote accesses to this
 * rank's buffer have completed before deregistration. Deregistration does not
 * close IPC mappings held by other ranks. The caller must keep the backing
 * allocation alive until every rank that imported it has closed its mapping.
 * Participating ranks can deregister locally, then use an application-level
 * barrier before releasing their backing allocations.
 * Deregistration never frees the user backing allocation. Destroy all DevMem
 * views of this Window first. A close/free failure or InProgress retains the
 * Window and completed cleanup progress for retry; it cannot create new views.
 * A successfully deregistered Window handle is empty and may be passed to a
 * later register call on the same communicator. */
#ifdef __cplusplus
flagcxResult_t
flagcxCommWindowRegister(flagcxComm_t comm, void *buff, size_t size,
                         flagcxWindow_t *win, int winFlags,
                         flagcxMemAllocator_t allocator = flagcxMemCCL);
flagcxResult_t
flagcxCommWindowDeregister(flagcxComm_t comm, flagcxWindow_t win,
                           flagcxMemAllocator_t allocator = flagcxMemCCL);
#else
flagcxResult_t flagcxCommWindowRegister(flagcxComm_t comm, void *buff,
                                        size_t size, flagcxWindow_t *win,
                                        int winFlags,
                                        flagcxMemAllocator_t allocator);
flagcxResult_t flagcxCommWindowDeregister(flagcxComm_t comm, flagcxWindow_t win,
                                          flagcxMemAllocator_t allocator);
#endif

/* Register a buffer for one-sided RDMA operations (Get/Put/PutValue).
 * Creates MR handles for RDMA-capable net adaptors.
 * Collective: ALL ranks in the communicator must call.
 * Returns flagcxNotSupported if the net adaptor doesn't support RDMA. */
flagcxResult_t flagcxOneSideRegister(flagcxComm_t comm, void *buff,
                                     size_t size);

/* Check if the FlagCX communicator type is homogeneous or heterogeneous */
flagcxResult_t flagcxIsHomoComm(flagcxComm_t comm, int *isHomo);

/* Copy the native communicator name for use by external operations.
 * Capacity includes the terminating NUL. A short buffer returns
 * flagcxInvalidArgument. Unsupported routes or adaptors return
 * flagcxNotSupported. Keep the communicator alive until all operations
 * using its name have completed.
 * Lookup only copies the name. Callers must order external operations
 * consistently with FlagCX collectives across ranks and establish any
 * required cross-stream dependencies themselves. */
flagcxResult_t flagcxCommGetName(flagcxComm_t comm, char *name,
                                 size_t capacity);

/* Return the version of the FlagCX library in the supplied integer.
 * It contains the underlying adaptor library version and FlagCX core version
 */
flagcxResult_t flagcxGetVersion(int *version);

/* Generates an Id to be used in flagcxCommInitRank. flagcxGetUniqueId should be
 * called once and the Id should be distributed to all ranks in the
 * communicator before calling flagcxCommInitRank.
 * The caller must provide a valid pointer to a flagcxUniqueId struct. */
flagcxResult_t flagcxGetUniqueId(flagcxUniqueId_t uniqueId);

/* Creates a communicator for this process's rank.
 * rank must be between 0 and nranks-1 and unique within a communicator clique.
 * Each rank is associated to a device, which has to be set before calling
 * flagcxCommInitRank. The call may synchronize with other rank processes. */
flagcxResult_t flagcxCommInitRank(flagcxComm_t *comm, int nranks,
                                  flagcxUniqueId_t commId, int rank);

/* Before lifecycle calls, complete all user streams, Device API kernels and
 * graph replays that access this communicator or its buffers. Do not submit
 * concurrently with Finalize/Destroy or invoke them inside an open group.
 * Finalize rejects new submissions, drains internal producers, closes imports,
 * and collectively confirms internal IPC closure before native SDK Finalize.
 * Internal backing stays owned until Destroy; external backing stays
 * user-owned. There is no per-operation work tracker or device-wide
 * synchronization. All ranks in a FlagCX IPC domain must enter/retry unfinished
 * Finalize in the same order, including ranks with no local allocation. On
 * Success, repeated Finalize is a local no-op. On error/InProgress the handle
 * and saved cleanup progress remain available for retry; the communicator stays
 * closed. Native SDK Finalize support and its asynchronous progress rules still
 * apply. */
flagcxResult_t flagcxCommFinalize(flagcxComm_t comm);

/* Calls Finalize if necessary, then releases local backing and other owners.
 * After successful Finalize, FlagCX adds no cross-rank shutdown exchanges;
 * native SDK Destroy retains its own platform restrictions. Only Success
 * consumes comm. On error/InProgress, retain the pointer and retry Destroy. */
flagcxResult_t flagcxCommDestroy(flagcxComm_t comm);

/* Frees resources associated with communicator object and aborts any operations
 * that might still be running on the device. */
flagcxResult_t flagcxCommAbort(flagcxComm_t comm);

/* Resume a communicator. */
flagcxResult_t flagcxCommResume(flagcxComm_t comm);

/* Suspend a communicator. */
flagcxResult_t flagcxCommSuspend(flagcxComm_t comm);

/* Returns a string for each error code. */
const char *flagcxGetErrorString(flagcxResult_t result);

/* Returns a human-readable message of the last error that occurred. */
const char *flagcxGetLastError(flagcxComm_t comm);

/* Checks whether the comm has encountered any asynchronous errors */
flagcxResult_t flagcxCommGetAsyncError(flagcxComm_t comm,
                                       flagcxResult_t *asyncError);

/* Gets the number of ranks in the communicator clique. */
flagcxResult_t flagcxCommCount(const flagcxComm_t comm, int *count);

/* Returns the device number associated with the communicator. */
flagcxResult_t flagcxCommGetDeviceNumber(const flagcxComm_t comm, int *device);

/* Returns the user-ordered "rank" associated with the communicator. */
flagcxResult_t flagcxCommUserRank(const flagcxComm_t comm, int *rank);

/*
 * Collective communication operations
 *
 * Collective communication operations must be called separately for each
 * communicator in a communicator clique.
 *
 * They return when operations have been enqueued on the FlagCX stream.
 *
 * Calls may synchronize with peer processes, so each participating rank
 * process must call the matching collective operation.
 */

/*
 * Barrier
 *
 * Blocks until all processes in the communicator have reached this routine.
 *
 */
flagcxResult_t flagcxBarrier(flagcxComm_t comm, flagcxStream_t stream);

/*
 * Reduce
 *
 * Reduces data arrays of length count in sendbuff into recvbuff using op
 * operation.
 * recvbuff may be NULL on all calls except for root device.
 * root is the rank (not the device) where data will reside after the
 * operation is complete.
 *
 * In-place operation will happen if sendbuff == recvbuff.
 */
flagcxResult_t flagcxReduce(const void *sendbuff, void *recvbuff, size_t count,
                            flagcxDataType_t datatype, flagcxRedOp_t op,
                            int root, flagcxComm_t comm, flagcxStream_t stream);

/*
 * Gather
 *
 * Gathers data arrays of length count in sendbuff into recvbuff.
 * recvbuff may bu NULL on all calls except root device.
 * root is the rank (not the device) where data will reside after the
 * operation is complete.
 *
 * In-place operations will happen if sendbuff == recvbuff + rank * count.
 */
flagcxResult_t flagcxGather(const void *sendbuff, void *recvbuff, size_t count,
                            flagcxDataType_t datatype, int root,
                            flagcxComm_t comm, flagcxStream_t stream);

/*
 * Scatter
 *
 * Scatters data arrays of sendcount in sendbuff into recvbuff.
 * sendbuff may bu NULL on all calls except root device.
 * root is the rank (not the device) where data will reside before the
 * operation is started.
 *
 * In-place operations will happen if sendbuff + rank * count == recvbuff.
 */
flagcxResult_t flagcxScatter(const void *sendbuff, void *recvbuff, size_t count,
                             flagcxDataType_t datatype, int root,
                             flagcxComm_t comm, flagcxStream_t stream);

/*
 * Broadcast
 *
 * Copies count values from root to all other devices.
 * root is the rank (not the device) where data resides before the
 * operation is started.
 *
 * In-place operation will happen if sendbuff == recvbuff.
 */
flagcxResult_t flagcxBroadcast(const void *sendbuff, void *recvbuff,
                               size_t count, flagcxDataType_t datatype,
                               int root, flagcxComm_t comm,
                               flagcxStream_t stream);

/*
 * All-Reduce
 *
 * Reduces data arrays of length count in sendbuff using op operation, and
 * leaves identical copies of result on each recvbuff.
 *
 * In-place operation will happen if sendbuff == recvbuff.
 */
flagcxResult_t flagcxAllReduce(const void *sendbuff, void *recvbuff,
                               size_t count, flagcxDataType_t datatype,
                               flagcxRedOp_t op, flagcxComm_t comm,
                               flagcxStream_t stream);

/*
 * Reduce-Scatter
 *
 * Reduces data in sendbuff using op operation and leaves reduced result
 * scattered over the devices so that recvbuff on rank i will contain the i-th
 * block of the result.
 * Assumes sendcount is equal to nranks*recvcount, which means that sendbuff
 * should have a size of at least nranks*recvcount elements.
 *
 * In-place operations will happen if recvbuff == sendbuff + rank * recvcount.
 */
flagcxResult_t flagcxReduceScatter(const void *sendbuff, void *recvbuff,
                                   size_t recvcount, flagcxDataType_t datatype,
                                   flagcxRedOp_t op, flagcxComm_t comm,
                                   flagcxStream_t stream);

/*
 * All-Gather
 *
 * Each device gathers sendcount values from other APUs into recvbuff,
 * receiving data from rank i at offset i*sendcount.
 * Assumes recvcount is equal to nranks*sendcount, which means that recvbuff
 * should have a size of at least nranks*sendcount elements.
 *
 * In-place operations will happen if sendbuff == recvbuff + rank * sendcount.
 */
flagcxResult_t flagcxAllGather(const void *sendbuff, void *recvbuff,
                               size_t sendcount, flagcxDataType_t datatype,
                               flagcxComm_t comm, flagcxStream_t stream);

/*
 * Synchronously gathers row-major FP32 input matrices in rank order and
 * multiplies the gathered matrix by the rank-local row-major weight matrix.
 * All ranks must pass matching dimensions, datatype, algorithm settings, and
 * K-slice settings. In-place and overlapping buffers are not supported.
 */
flagcxResult_t flagcxAllGatherGemm(const void *input, const void *weight,
                                   void *output, size_t mPerRank, size_t n,
                                   size_t k, flagcxDataType_t datatype,
                                   flagcxComm_t comm, flagcxStream_t stream);

/*
 * Synchronously multiplies row-major FP32 rank-local K partitions, sums the
 * local products, and scatters contiguous row blocks. Only flagcxSum is
 * supported. All ranks must pass matching arguments and fusion settings.
 * In-place and overlapping buffers are not supported.
 */
flagcxResult_t flagcxGemmReduceScatter(const void *input, const void *weight,
                                       void *output, size_t m, size_t n,
                                       size_t kPerRank,
                                       flagcxDataType_t datatype,
                                       flagcxRedOp_t op, flagcxComm_t comm,
                                       flagcxStream_t stream);

/*
 * All-to-all
 *
 * Each device sends count values to other APUs into recvbuffer,
 * receiving count values from other APUs into sendbuffer.
 *
 * In-place operations will happen if sendbuff == recvbuff.
 */
flagcxResult_t flagcxAlltoAll(const void *sendbuff, void *recvbuff,
                              size_t count, flagcxDataType_t datatype,
                              flagcxComm_t comm, flagcxStream_t stream);

/*
 * All-to-allv
 *
 * Each device may send different count values to other APUs into recvbuffer,
 * receiving different count values from other APUs into sendbuffer.
 *
 * In-place operations will happen if sendbuff == recvbuff.
 */
flagcxResult_t flagcxAlltoAllv(const void *sendbuff, size_t *sendcounts,
                               size_t *sdispls, void *recvbuff,
                               size_t *recvcounts, size_t *rdispls,
                               flagcxDataType_t datatype, flagcxComm_t comm,
                               flagcxStream_t stream);

/*
 * Send
 *
 * Send data from sendbuff to rank peer.
 *
 * Rank peer needs to call flagcxRecv with the same datatype and the same count
 * from this rank.
 *
 * This operation is blocking for the GPU. If multiple flagcxSend and flagcxRecv
 * operations need to progress concurrently to complete, they must be fused
 * within a flagcxGroupStart/ flagcxGroupEnd section.
 */
flagcxResult_t flagcxSend(const void *sendbuff, size_t count,
                          flagcxDataType_t datatype, int peer,
                          flagcxComm_t comm, flagcxStream_t stream);

/*
 * Receive
 *
 * Receive data from rank peer into recvbuff.
 *
 * Rank peer needs to call flagcxSend with the same datatype and the same count
 * to this rank.
 *
 * This operation is blocking for the GPU. If multiple flagcxSend and flagcxRecv
 * operations need to progress concurrently to complete, they must be fused
 * within a flagcxGroupStart/ flagcxGroupEnd section.
 */
flagcxResult_t flagcxRecv(void *recvbuff, size_t count,
                          flagcxDataType_t datatype, int peer,
                          flagcxComm_t comm, flagcxStream_t stream);

/*
 * One-sided RDMA operations
 *
 * These operations require prior registration via flagcxOneSideRegister or
 * flagcxCommWindowRegister. They are only supported on heterogeneous
 * communicators backed by an RDMA-capable net adaptor. For raw MR-index APIs,
 * callers must stop submitting work that references a Window before that
 * Window is deregistered. Direct device access to its peer mapping must also
 * be complete before local Window deregistration.
 */

/* Register a signal buffer for one-sided RDMA operations.
 * ptrType: FLAGCX_PTR_CUDA for device memory, FLAGCX_PTR_HOST for host-pinned
 * memory.  Collective: ALL ranks in the communicator must call. */
flagcxResult_t flagcxOneSideSignalRegister(const flagcxComm_t comm, void *buff,
                                           size_t size, int ptrType);

/* Release signal buffer MR resources. */
flagcxResult_t flagcxOneSideSignalDeregister(const flagcxComm_t comm);

/* Register a host-pinned staging buffer for one-sided PutValue operations.
 * Must be called after flagcxOneSideSignalRegister.  Collective: ALL ranks
 * in the communicator must call. */
flagcxResult_t flagcxOneSideStagingRegister(const flagcxComm_t comm, void *buff,
                                            size_t size);

/* Release staging buffer MR resources. */
flagcxResult_t flagcxOneSideStagingDeregister(const flagcxComm_t comm);

/* RDMA READ: pull size bytes from remote peer's buffer at srcOffset into the
 * local buffer at dstOffset. srcMrIdx / dstMrIdx index the per-window MR
 * handle table populated by flagcxOneSideRegister. Successful completion means
 * the local destination is device-visible; providers that require an acquire
 * complete their visibility flush before publishing completion. */
flagcxResult_t flagcxGet(flagcxComm_t comm, int peer, size_t srcOffset,
                         size_t dstOffset, size_t size, int srcMrIdx,
                         int dstMrIdx);

/* Stream-ordered Get from a symmetric peer window into a registered local
 * window. The intra-node path copies through the peer IPC mapping; otherwise
 * the operation is submitted to the network RMA proxy. Completion on stream
 * makes the destination device-visible. A successful operation also advances
 * the RMA completion counter once, after data movement has completed.
 * localbuff must belong to a live symmetric window. flags is reserved (0).
 * The local and peer backing allocations must remain valid until the read
 * finishes. All such operations must complete before either rank deregisters
 * its Window. */
flagcxResult_t flagcxGetAsync(void *localbuff, size_t count,
                              flagcxDataType_t datatype, int peer,
                              flagcxWindow_t peerWin, size_t peerWinOffset,
                              unsigned int flags, flagcxComm_t comm,
                              flagcxStream_t stream);

/* RDMA WRITE: push size bytes from local srcOffset to remote peer's buffer at
 * dstOffset. srcMrIdx / dstMrIdx index the per-window MR handle table
 * populated by flagcxOneSideRegister. Completion is local/source transport
 * completion, not proof that the remote GPU may consume the target. Use the
 * signal/wait APIs (or a higher-level synchronization boundary) before remote
 * device consumption. */
flagcxResult_t flagcxPut(flagcxComm_t comm, int peer, size_t srcOffset,
                         size_t dstOffset, size_t size, int srcMrIdx,
                         int dstMrIdx);

/* Batch RDMA WRITE. Each entry uses srcOffsets[i], dstOffsets[i], sizes[i],
 * srcMrIdxs[i], and dstMrIdxs[i]. Optimized net adaptors may submit the batch
 * as one linked-list ibv_post_send. */
flagcxResult_t flagcxBatchPut(flagcxComm_t comm, int peer,
                              const size_t *srcOffsets,
                              const size_t *dstOffsets, const size_t *sizes,
                              const int *srcMrIdxs, const int *dstMrIdxs,
                              size_t count);

/* RDMA WRITE + ATOMIC: write size bytes from local srcOffset to remote
 * dstOffset, then atomically increment the remote signal at signalOffset by
 * signalValue. When size == 0, only the signal ATOMIC is posted.
 *
 * Window-based, stream-integrated API (NCCL-aligned).
 * localbuff: local source buffer (registered via flagcxCommWindowRegister)
 * count: number of elements to transfer
 * datatype: element data type (determines byte size)
 * peer: target rank
 * peerWin: remote peer's window handle
 * peerWinOffset: byte offset into peer's window
 * flags: reserved (pass 0)
 * comm: communicator handle
 * stream: device stream for async execution and synchronization
 *
 * Automatically selects intra-node D2D or inter-node RDMA proxy path. */
flagcxResult_t flagcxPutSignal(const void *localbuff, size_t count,
                               flagcxDataType_t datatype, int peer,
                               flagcxWindow_t peerWin, size_t peerWinOffset,
                               unsigned int flags, flagcxComm_t comm,
                               flagcxStream_t stream);

/* Signal only (no data): notify remote peer of completion.
 * peer: target rank
 * flags: reserved (pass 0)
 * comm: communicator handle
 * stream: device stream for synchronization */
flagcxResult_t flagcxSignal(int peer, unsigned int flags, flagcxComm_t comm,
                            flagcxStream_t stream);

/* Descriptor for batch WaitSignal. */
typedef struct {
  uint64_t opCnt; /* number of operations to wait for from this peer */
  int peer;       /* source rank */
} flagcxWaitSignalDesc_t;

/* Batch wait for multiple peers' signals to complete.
 * nDesc: number of wait descriptors (0 is a valid no-op)
 * signalDescs: array of wait descriptors (may be NULL when nDesc == 0)
 * comm: communicator handle
 * stream: device stream (stalls until all described signals complete) */
flagcxResult_t flagcxWaitSignal(int nDesc,
                                const flagcxWaitSignalDesc_t *signalDescs,
                                flagcxComm_t comm, flagcxStream_t stream);

/* Read the current global RMA completion counter into *count.
 * Call this before issuing RMA ops (flagcxGet / flagcxPut / etc.) to
 * snapshot the baseline, then call flagcxWaitCounter to block until the
 * expected number of ops have completed. */
flagcxResult_t flagcxReadCounter(flagcxComm_t comm, uint64_t *count);

/* Block until the global RMA completion counter reaches target.
 * Typical pattern:
 *   uint64_t before;
 *   flagcxReadCounter(comm, &before);
 *   flagcxGet(comm, peer, ...);          // issues 1 async RMA op
 *   flagcxWaitCounter(comm, before + 1); // wait for that op to finish
 */
flagcxResult_t flagcxWaitCounter(flagcxComm_t comm, uint64_t target);

/*
 * Group semantics
 *
 * FlagCX currently supports one rank per process. Concurrent API calls from
 * multiple application threads are not supported. A group batches supported
 * operations issued by this process for its rank. In particular, use a group
 * when multiple sends and receives must be submitted together to make progress.
 *
 * flagcxGroupStart begins a group, and flagcxGroupEnd submits its batched
 * operations. GroupEnd does not guarantee device completion; synchronize the
 * stream to wait for completion.
 *
 * Do not mix communicator initialization and communication operations in the
 * same group.
 *
 * With UniRunner (FLAGCX_USE_HETERO_COMM=1), DAG collectives return
 * flagcxInvalidUsage inside a user group. AllGather inside a user group
 * requires the P2P algorithm (FLAGCX_UNIRUNNER_ALGO=8).
 * HybridRunner's C2C-planned collectives also return flagcxInvalidUsage
 * inside a user group; direct Send/Recv calls can be grouped.
 */

/*
 * Group Start
 *
 * Begin batching supported communication operations for this process's rank.
 * The batched operations are submitted by flagcxGroupEnd.
 */
flagcxResult_t flagcxGroupStart(flagcxComm_t comm);

/*
 * Group End
 *
 * Submit the operations batched since flagcxGroupStart. This does not
 * guarantee device completion; dependent stream operations must be submitted
 * after flagcxGroupEnd.
 *
 * For HostRunner, keep the communicators, buffers and stream wrappers alive
 * through the outermost close. A failed transport wait or copy drain can
 * leave that group open. Retry a pending close on the opening thread with
 * the original communicator, without resubmitting operations or starting a
 * new group. A successful drain does not undo an earlier operation error.
 *
 * For a native outermost HostRunner close, flagcxRemoteError means the
 * failed transport was isolated and the group closed. Do not retry GroupEnd
 * or reuse the failed transport. If the group remains open, a transport
 * failure instead returns flagcxUnhandledCCLError. Retry only the close
 * with a bounded wait. Never release resources while access is uncertain.
 */
flagcxResult_t flagcxGroupEnd(flagcxComm_t comm);

#ifdef __cplusplus
} // end extern "C"
#endif

#endif // end include guard
