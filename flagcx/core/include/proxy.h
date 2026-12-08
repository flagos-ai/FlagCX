/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef FLAGCX_PROXY_H_
#define FLAGCX_PROXY_H_

#include "coll_proxy_transport.h"
#include "device.h"
#include "flagcx_kernel.h"
#include "flagcx_kernel_internal.h"
#include "flagcx_net.h"
#include "group.h"
#include "info.h"
#include "ipcsocket.h"
#include "launch_kernel.h"
#include "net.h"
#include "reg_pool.h"
#include "socket.h"
#include "uni_runner_impl.h"
#include "worker_pool.h"
#include <memory>
#include <pthread.h>

#define FLAGCX_KERNEL_PROXY_MAX_INFLIGHT 256
#define FLAGCX_KERNEL_PROXY_PUT_VALUE_SLOTS 32

enum flagcxProxyOpState {
  flagcxProxyOpNone,
  flagcxProxyOpReady,
  flagcxProxyOpProgress
};

struct flagcxProxyKernelState {
  flagcxWorkerPool::Worker *workers[FLAGCX_DEVICE_CTA_COUNT];
  struct flagcxKernelWorkerState *workerStates[FLAGCX_DEVICE_CTA_COUNT];
  flagcxFifo_t fifos[FLAGCX_DEVICE_CTA_COUNT];
  int contextCount = 0;
  flagcxStream_t stream;
  int stop = 0;
  // First permanent kernel-proxy transport failure. Device FIFO terminal
  // words mirror this value so GPU waiters can stop spinning.
  volatile flagcxResult_t terminalResult = flagcxSuccess;
};

struct flagcxProxyArgs;
typedef flagcxResult_t (*proxyProgressFunc_t)(struct flagcxProxyState *,
                                              struct flagcxProxyArgs *);

#define FLAGCX_PROXY_MAX_SUBS MAXCHANNELS
static_assert(FLAGCX_MAX_WORK_ELEMENTS <= MAXCHANNELS,
              "Not enough sub space for max work elements");
static_assert(FLAGCX_COLL_PROXY_MAX_CHANNELS == MAXCHANNELS,
              "Collective channel selector must match communicator layout");

union flagcxProxyOpSpecifics {
  struct {
    size_t sizePerRank;
    int nNodes, node;
  } collnetDirect;
};

struct flagcxProxySubArgs {
  struct flagcxProxyConnection *connection;
  int reg;
  // p2p mhandle
  void *mhandle;
  int stepSize;
  void *stepBuff;
  void *stream;
  // kernel copy
  void *copyArgs;

  // collnet handles
  void *sendMhandle;
  void *recvMhandle;
  uint8_t *sendbuff;
  uint8_t *recvbuff;
  size_t offset;
  int channelId;
  int nsteps;
  ssize_t nbytes;
  int peer;

  int groupSize; // Number of consecutive sub operations sharing the same
                 // recvComm
  uint64_t base;
  uint64_t posted;
  uint64_t received;
  uint64_t flushed;
  uint64_t transmitted;
  uint64_t done;
  uint64_t end;
  void *requests[FLAGCX_STEPS];
  void *profilingEvents[FLAGCX_STEPS];
  void *recvRequestsCache[FLAGCX_STEPS];
  int recvRequestsSubCount;
};

struct flagcxProxyArgs {
  flagcxEvent_t pendingCopyEvents[FLAGCX_NET_MAX_STEPS] = {};
  bool copyUncertain = false;
  bool nativeUncertain = false;
  struct flagcxProxySubArgs subs[FLAGCX_NET_MAX_STEPS];
  proxyProgressFunc_t progress;
  int nsubs;
  int done;
  uint64_t opCount;
  int sliceSteps;
  int chunkSteps;
  size_t chunkSize;
  size_t stepSize;
  void *stepBuff;
  int waitCopy = 0;
  int posted = 0;
  int copied = 0;
  int postFlush = 0;
  int transmitted = 0;
  int sendStepMask;
  // Shared collective transport state. Adaptor requests may complete out of
  // order; the scoreboard controls contiguous chunk retirement.
  struct flagcxCollProxyTransport collTransport;
  uint64_t sequenceBase; // Wire sequence for the first chunk of this op.
  uint8_t netCompleted[FLAGCX_COLL_PROXY_MAX_STEPS];
  size_t totalCopySize;
  size_t totalPostSize;
  size_t totalSendSize;
  size_t totalRecvSize;
  size_t sendSizePerRound;
  size_t recvSizePerRound;
  uint8_t /*flagcxDataType_t*/ dtype;
  uint8_t /*flagcxDevRedOp_t*/ redOp;
  uint8_t /*flagcxPattern_t*/ pattern;
  uint8_t /*flagcxFunc_t*/ coll;
  uint8_t protocol;
  int state;
  char *sharedBuff[FLAGCX_STEPS];
  int sharedSize[FLAGCX_STEPS];

  int idle;
  // Rate-limit receive progress diagnostics when TRACE is enabled.
  uint8_t netRecvTraceStage = 0;
  uint64_t netRecvTraceTimeNs = 0;
  int netRecvFlushTestChunk = 0;
  int netRecvEventQueryChunk = 0;
  uint64_t netRecvEventQueryTimeNs = 0;
  int netRecvCopyDoneChunk = 0;
  uint8_t netSendTraceStage = 0;
  int netSendTraceChunk = -1;
  uint64_t netSendTraceTimeNs = 0;
  int p2pSendEventQueryChunk = 0;
  uint64_t p2pSendEventQueryTimeNs = 0;
  int p2pRecvEventQueryChunk = 0;
  uint64_t p2pRecvEventQueryTimeNs = 0;
  uint64_t p2pTraceTimeNs = 0;

  // Element linking
  struct flagcxProxyArgs *next;
  struct flagcxProxyArgs *nextPeer;
  struct flagcxProxyArgs **proxyAppendPtr;

  /*for launch*/
  std::shared_ptr<flagcxSemaphore> semaphore;
  int opId;
  int step;

  // user buffer registration
  void *regHandle = nullptr;
  int regBufFlag = 0;

  // P2P operation slot management
  uint64_t p2pOpHash = -1;
  uint64_t p2pPeerOpHash = -1;
  size_t p2pSlotIdx = 0;
  size_t p2pPeerSlotIdx = 0;
  void *p2pRmtAddr = nullptr; // remote addr for zero-copy P2P (send side reads,
                              // recv side writes)
  int p2pPlan = 0; // flagcxP2pTransferPlan, resolved after both offers arrive
  int p2pFallbackRequired = 0;

  union flagcxProxyOpSpecifics specifics;
};

enum class flagcxProxyPrepareMode { Invocation, Resources };

struct flagcxProxyOp {
  // Resource compilation must not advance either endpoint's invocation order.
  flagcxProxyPrepareMode prepareMode = flagcxProxyPrepareMode::Invocation;
  // Only the owning prepared plan deletes these descriptors. Published slots
  // become reusable at the proxy's final access, after transport AND GPU
  // retire.
  bool prepared = false;
  bool preparedRetired = true;
  bool retirementCounted = false;
  struct flagcxProxyConnection *connection;
  ssize_t nbytes;
  uint64_t opCount;
  int root;
  struct flagcxProxyOp *next;
  int nsteps;
  int chunkSize;
  uint8_t sliceSteps;
  uint8_t chunkSteps;
  uint8_t channelId;
  uint8_t /*flagcxDataType_t*/ dtype;
  uint8_t /*flagcxDevRedOp_t*/ redOp;
  uint8_t /*flagcxFunc_t*/ coll;
  uint8_t /*flagcxPattern_t*/ pattern;
  void *kernelSyncPtr;
  uint8_t protocol;
  uint8_t reg;
  // collnet buffer reg handles
  void *sendMhandle;
  void *recvMhandle;
  uint8_t *sendbuff;
  uint8_t *recvbuff;

  union flagcxProxyOpSpecifics specifics;

  struct flagcxProxyOp *enqNext;
  unsigned long long flagcxFuncTimes;
  int peerRank;
  int rank;
  uint64_t groupHash;
  /**
   * TODO: just for test, we will delete the flagcxHeteroComm_t comm;
   **/
  flagcxHeteroComm_t comm;
  flagcxProxyArgs args;
  flagcxStream_t stream;
  flagcxEvent_t event; // used to record host/device func
  int selfCopy = 0;
  void *relaySendState = NULL;
};

inline void flagcxProxyReleaseOp(flagcxProxyOp *op) {
  if (op->prepared) {
    op->next = nullptr;
    op->enqNext = nullptr;
    __atomic_store_n(&op->preparedRetired, true, __ATOMIC_RELEASE);
  } else {
    delete op;
  }
}

#define FLAGCX_MAX_NETDEVS 128

// ProxyOps are used to communicate between main thread and service thread
// Make sure we have enough to store two full rounds of operations on all
// channels. Otherwise we'd be unable to post half of them to free new elements.
#define MAX_OPS_PER_PEER (2 * MAXCHANNELS * FLAGCX_MAX_WORK_ELEMENTS_P2P)

struct flagcxProxyOpsPool {
  struct flagcxProxyOp ops[MAX_OPS_PER_PEER * FLAGCX_MAX_LOCAL_RANKS];
  volatile int nextOps;
  volatile int nextOpsEnd;
  volatile int freeOps[FLAGCX_MAX_LOCAL_RANKS];
  pthread_mutex_t mutex;
  pthread_cond_t cond;
};

struct flagcxProxyOps {
  pthread_mutex_t mutex;
  struct consPeer {
    struct flagcxIntruQueue<struct flagcxProxyOp, &flagcxProxyOp::next>
        sendQueue;
    struct flagcxIntruQueue<struct flagcxProxyOp, &flagcxProxyOp::next>
        recvQueue;
    struct consPeer *nextPeer;
    struct consPeer *prevPeer;
  };
  struct prodPeer {
    struct flagcxIntruQueue<struct flagcxProxyOp, &flagcxProxyOp::next>
        sendQueue;
    struct flagcxIntruQueue<struct flagcxProxyOp, &flagcxProxyOp::next>
        recvQueue;
  };

  struct consPeer *consPeers;
  struct prodPeer prodPeers;
  struct consPeer *consProgPeerHead;
  struct flagcxProxyOps *prodNextChannel;
  struct flagcxProxyOps *prodPrevChannel;
  struct flagcxProxyOps *consNextChannel;
  struct flagcxProxyOps *consPrevChannel;
};

struct flagcxProxySharedP2p {
  int refcount;
  int size;
  char *cudaBuff;
  char *hostBuff;
  struct flagcxProxyArgs *proxyAppend[MAXCHANNELS]; // Separate send and recv
};

struct flagcxProxyPeer {
  struct flagcxProxySharedP2p send;
  struct flagcxProxySharedP2p recv;
};

struct flagcxSharedNetComms {
  void *sendComm[MAXCHANNELS];
  void *recvComm[MAXCHANNELS];
  int sendRefCount[MAXCHANNELS];
  int recvRefCount[MAXCHANNELS];
};

struct flagcxProxyPool;
struct flagcxProxyProgressState {
  // Used by producers to send work to the collective worker
  struct flagcxProxyOpsPool *opsPool;
  char opsPoolShmSuffix[6];

  flagcxWorkerPool::Worker *worker;
  int appendCounter;
  volatile int stop;
  struct flagcxProxyPeer **localPeers;
  struct flagcxSharedNetComms *netComms[FLAGCX_MAX_NETDEVS];
  struct flagcxProxyArgs *active;
  struct flagcxProxyArgs *pool;
  struct flagcxProxyPool *pools;
  int nextOps;
};

// Expected proxy response fifo
struct flagcxExpectedProxyResponse {
  void *opId;
  int respSize;
  bool done;
  void *respBuff;
  flagcxResult_t res;
  struct flagcxExpectedProxyResponse *next;
};

struct flagcxProxyAsyncOp {
  int type;
  bool done;
  bool cleanupOnly;
  flagcxProxyArgs args;
  struct flagcxProxyConnection *connection;
  int reqSize, respSize;
  char *reqBuff, *respBuff;
  void *opId;
  flagcxProxyAsyncOp *prev;
  flagcxProxyAsyncOp *next;
};

// Common response header for all proxyOps
// We pack this into a struct to reduce the number of blocking send and recv
// calls
struct flagcxProxyRpcResponseHeader {
  void *opId;
  flagcxResult_t res;
  int respSize;
};

// Client-side framing state. A response may arrive in several nonblocking
// reads, including when another caller is polling the same proxy socket.
struct flagcxProxyRpcReadState {
  flagcxProxyRpcResponseHeader header;
  size_t headerBytes;
  void *body;
  size_t bodyBytes;
};

// UDS support
struct flagcxIpcHdr {
  int type;
  int rank;
  int reqSize;
  int respSize;
  void *opId;
  uint64_t data[16]; // 128-bytes
};

// Tracks per-accepted-connection state in the service thread
struct flagcxProxyLocalPeer {
  struct flagcxSocket sock;
  int tpRank;      // global rank of the peer that connected
  int tpLocalRank; // local rank of the peer
  struct flagcxProxyAsyncOp *asyncOps;
};

struct flagcxProxyConnectionPool {
  struct flagcxProxyConnection **pools;
  int banks;
  int offset;
};

struct flagcxProxyState {
  int refCount;
  int tpRank;
  int tpnRanks;
  int tpLocalnRanks;
  int cudaDev;
  int p2pnChannels;
  int p2pChunkSize;
  int nChannels;
  int buffSizes[FLAGCX_NUM_PROTOCOLS];
  bool allocP2pNetLLBuffers;
  bool dmaBufSupport;
  struct flagcxNetAdaptor *netAdaptor;
  volatile uint32_t *abortFlag;
  // Service threads
  pthread_t thread;
  bool serviceJoined;
  uint32_t serviceExited;
  uint32_t relayExportsPending;
  struct flagcxProxyConnectionPool *connectionPool;
  struct flagcxProxyLocalPeer *servicePeers;
  struct pollfd *servicePollFds;
  int nServicePeers;
  flagcxResult_t workerCleanupResult;
  uint64_t pendingTransportOps;
  pthread_t threadUDS;
  struct flagcxSocket listenSock;
  struct flagcxSocket ipcSock;
  // Set by flagcxProxyStop, checked by service thread as backup
  volatile int stop;
  // Set before taking rpcMutex so an in-flight RPC write can leave the lock.
  volatile uint32_t rpcStopping;
  flagcxResult_t asyncResult;
  // First teardown error recorded after the service thread has stopped
  // accepting work. Kept separate from asyncResult so cleanup failures do not
  // masquerade as data-plane completion failures.
  flagcxResult_t cleanupResult;
  int nRanks;

  // Used by main thread
  pthread_mutex_t mutex;
  // Serializes client RPC frames and access to expectedResponses. The proxy
  // progress thread can issue RPCs while the main thread is connecting peers.
  pthread_mutex_t rpcMutex;
  pthread_cond_t cond;
  union flagcxSocketAddress *peerAddresses;
  struct flagcxSocket *peerSocks; // Array[nRanks], indexed by rank
  int nPeerSocks;                 // Number of allocated peerSocks entries
  struct flagcxProxyRpcReadState *rpcReadStates; // Array[nPeerSocks]
  struct flagcxProxyOps proxyOps[MAXCHANNELS];

  struct flagcxProxyOps *prodProgChannelHead; /*producer*/
  struct flagcxProxyOps *consProgChannelHead; /*consumer*/

  void **sharedDevMems;
  struct flagcxIpcSocket peerIpcSock; // cuMEM API support (UDS)
  uint64_t *peerAddressesUDS;         // cuMem API support (UDS)

  // Collective progress worker
  struct flagcxProxyProgressState progressState;

  // One worker per kernel context
  struct flagcxProxyKernelState kernelState;
  flagcxUniRunnerState uniRunnerState;

  // Queue of expected responses from the proxy
  struct flagcxExpectedProxyResponse *expectedResponses;
  // Transport-complete or cancelled ops retain notification/native owners here
  // until final resource retirement, independently of active queue progress.
  struct flagcxProxyOp *deferredRelayOps;
  // Service-thread owned pools, and caller-side IPC imports of remote pools.
  struct flagcxNetRelayPool *relayPools;
  uint64_t nextRelayPoolId;
  struct flagcxNetRelayImport *relayImports;
  pthread_mutex_t relayImportMutex;

  // flag indicating if the proxy is initialized.
  // This flag is used for lazy initialization of the proxy.
  // Cooperate with FLAGCX_RUNTIME_PROXY environment variable.
  int initialized;
};

enum proxyConnectState {
  connUninitialized = 0,
  connInitialized = 1,
  connSharedInitialized = 2,
  connSetupDone = 3,
  connConnected = 4,
  connFailed = 5,
  numConnStates = 6
};

struct flagcxProxyConnection {
  int send, transport, shared;
  int tpRank, tpLocalRank, sameProcess;
  int cudaDev;
  struct flagcxSocket *sock;
  struct flagcxTransportComm *tcomm;
  struct flagcxProxyArgs *proxyAppend;
  struct flagcxProxyArgs **proxyAppendPtr;
  void *transportResources;
  bool cleanupImportsDone;
  bool cleanupResourcesDone;
  flagcxNetDeviceHandle_t *netDeviceHandle;
  void *mhandles[FLAGCX_NUM_PROTOCOLS];
  proxyConnectState state;
  // First terminal control-plane error for this connection.
  flagcxResult_t result;
  // Monotonic generation for collective requests on this connection/order
  // domain. Chunk sequence numbers restart at zero for each generation.
  uint64_t collGeneration;
  // Physical lanes accepted for collective data on this connection. Kept in
  // the transport-neutral proxy object so BAREX-only builds need no IB types.
  uint64_t collDataLaneMask;
  // Service-thread owner of this NET connection's shared copy stream/events.
  struct flagcxProxyAsyncOp *activeRelayOp;
  // Caller-side PXN mapping of the relay-owned send buffer.
  void *relayBufferImport;
  size_t relayBufferCapacity;
  struct flagcxNetRelayImport *relayImport;
  int relayReleaseAcked;
  uint32_t relayActiveOps;
  bool relayReleasePending;
  bool relayReleaseAcknowledged;
  struct flagcxCollNetSharedRes *collNet;
  int needsProxyProgress;
};

typedef flagcxResult_t (*threadFunc_t)(struct flagcxProxyArgs *);

enum proxyMode { proxyRing = 0, proxyFrom = 1, proxyTo = 2 };

void *flagcxProxyService(void *args);
flagcxResult_t flagcxProxySaveOp(struct flagcxHeteroComm *comm,
                                 struct flagcxProxyOp *proxyOp,
                                 bool *justInquire = NULL);
flagcxResult_t flagcxProxySavePreparedOps(flagcxHeteroComm_t comm,
                                          flagcxProxyOp *const *ops,
                                          size_t count);
flagcxResult_t flagcxProxyScratchReady(struct flagcxHeteroComm *comm);
flagcxResult_t flagcxProxyTransportReady(struct flagcxHeteroComm *comm);

flagcxResult_t flagcxProxyRecordCopy(struct flagcxProxyArgs *args,
                                     flagcxEvent_t event,
                                     flagcxStream_t stream);
flagcxResult_t flagcxProxyRecordAsyncError(struct flagcxProxyState *proxyState,
                                           flagcxResult_t result);
// One bounded consumer-queue pass, also draining deferred resource owners.
flagcxResult_t flagcxProxyProgressOps(struct flagcxProxyState *proxyState,
                                      int *idle);
flagcxResult_t flagcxProxyFailProgressQueue(
    struct flagcxProxyState *proxyState,
    struct flagcxIntruQueue<struct flagcxProxyOp, &flagcxProxyOp::next> *queue,
    flagcxResult_t result);
flagcxResult_t
flagcxProxyRecordConnectionError(struct flagcxProxyConnection *connection,
                                 flagcxResult_t result);
flagcxResult_t
flagcxProxyGetConnectionError(struct flagcxProxyConnection *connection);
flagcxResult_t flagcxProxyComputeP2p(struct flagcxInfo *info,
                                     struct flagcxProxyOp *proxyOp, int reg);
flagcxResult_t flagcxProxyStart(struct flagcxHeteroComm *comm);
flagcxResult_t flagcxProxyInit(struct flagcxHeteroComm *comm);
flagcxResult_t flagcxProxyCreate(struct flagcxHeteroComm *comm);
flagcxResult_t flagcxProxyConnect(struct flagcxHeteroComm *comm, int transport,
                                  int send, int proxyRank,
                                  struct flagcxProxyConnector *proxyConn);

// Only flagcxProxyMsgConnect & flagcxProxyMsgStop types are used for now.
enum flagcxProxyMsgType {
  flagcxProxyMsgInit = 1,
  flagcxProxyMsgSharedInit = 2,
  flagcxProxyMsgSetup = 3,
  flagcxProxyMsgConnect = 4,
  flagcxProxyMsgStart = 5,
  flagcxProxyMsgClose = 6,
  flagcxProxyMsgAbort = 7,
  flagcxProxyMsgStop = 8,
  flagcxProxyMsgGetFd = 9, // cuMem API support (UDS)
  flagcxProxyMsgRegister = 10,
  flagcxProxyMsgDeregister = 11,
  flagcxProxyMsgRegMr = 12,
  flagcxProxyMsgDeregMr = 13,
  flagcxProxyMsgSendRecv = 14,
  flagcxProxyMsgCancelRelay = 15,
  flagcxProxyMsgReleaseRelay = 16,
  flagcxProxyMsgLeaseRelay = 17
};

// This function is called by a client of the proxy that needs to invoke any of
// the non-progress proxyOp types Call this function on the client, supplying a
// locally unique opId. Then, poll on the return value of
// flagcxPollProxyResponse(), supplying the same opId to confirm the operation
// has completed
flagcxResult_t flagcxProxyCallAsync(struct flagcxHeteroComm *comm,
                                    struct flagcxProxyConnector *proxyConn,
                                    int type, void *reqBuff, int reqSize,
                                    int respSize, void *opId);

// This function will internally call flagcxProxyCallAsync() and spin until
// flagcxPollProxyResponse() confirms the result is received
// responseReceived distinguishes a complete error reply from a lost reply.
flagcxResult_t flagcxProxyCallBlocking(struct flagcxHeteroComm *comm,
                                       struct flagcxProxyConnector *proxyConn,
                                       int type, void *reqBuff, int reqSize,
                                       void *respBuff, int respSize,
                                       bool *responseReceived = NULL);
flagcxResult_t flagcxPollProxyResponse(struct flagcxHeteroComm *comm,
                                       struct flagcxProxyConnector *proxyConn,
                                       void *respBuff, void *opId);
// A returned RPC error is different from losing the reply: only a received
// relay release acknowledgement permits the source IPC allocation to be freed.
flagcxResult_t flagcxPollProxyResponseWithStatus(
    struct flagcxHeteroComm *comm, struct flagcxProxyConnector *proxyConn,
    void *respBuff, void *opId, bool *responseReceived);
void flagcxProxyForgetResponse(struct flagcxHeteroComm *comm, void *opId);

// UDS support
flagcxResult_t flagcxProxyClientGetFdBlocking(struct flagcxHeteroComm *comm,
                                              int rank, void *handle,
                                              int *convertedFd);

flagcxResult_t flagcxProxyCloseImports(struct flagcxHeteroComm *comm);
flagcxResult_t flagcxProxyCloseRelayImports(struct flagcxHeteroComm *comm);
flagcxResult_t flagcxProxyRelayImportsClosed(struct flagcxHeteroComm *comm);
flagcxResult_t flagcxProxyStop(struct flagcxHeteroComm *comm);
flagcxResult_t flagcxProxyShmUnlink(struct flagcxHeteroComm *comm);
flagcxResult_t flagcxProxyDestroy(struct flagcxHeteroComm *comm);

flagcxResult_t flagcxProxyFinalize(struct flagcxHeteroComm *comm);

#endif
