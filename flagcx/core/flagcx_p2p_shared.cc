/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * FlagCX shared-transport P2P Engine — implements the flagcx_p2p.h API when
 * built with USE_SHARED_P2P_ENGINE=1.
 *
 * Architecture: transport-neutral Engine over the shared net adaptors and
 * P2P topo manager. Mirrors the structure of UCCL's
 * uccl_engine.cc so that a NIXL FlagCX backend plugin can wrap it in
 * exactly the same way the NIXL UCCL plugin wraps uccl_engine.
 ************************************************************************/

#include "flagcx_p2p.h"

#include "adaptor.h"
#ifdef USE_ACCL_BAREX
#include "barex_runtime.h"
#endif
#include "bootstrap.h"
#include "debug.h"
#include "flagcx_mr_registry.h"
#include "flagcx_net.h"
#include "flagcx_net_adaptor.h"
#include "ib_common.h"
#include "mem_alloc_registry.h"
#include "onesided_types.h"
#include "p2p.h"
#include "p2p_activity.h"
#include "p2p_control.h"
#include "p2p_engine_backend.h"
#include "p2p_engine_transport.h"
#include "p2p_ipc_cleanup.h"
#include "p2p_listener.h"
#include "p2p_mr_owners.h"
#include "p2p_pointer.h"
#include "p2p_remote_region.h"
#include "p2p_scheduler.h"
#include "p2p_topo.h"
#include "p2p_visibility.h"
#include "p2p_worker_affinity.h"
#include "param.h"
#include "socket.h"
#include "worker_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <poll.h>
#include <pthread.h>
#include <shared_mutex>
#include <string>
#include <strings.h>
#include <thread>
#include <time.h>
#include <unordered_map>
#include <vector>
#if defined(__linux__)
#include <sys/epoll.h>
#endif
#include <unistd.h>

extern struct flagcxNetAdaptor flagcxNetIb;
#ifdef USE_ACCL_BAREX
extern struct flagcxNetAdaptor flagcxNetBarex;
#endif

namespace {

FLAGCX_PARAM(P2pQpsPerConn, "P2P_QPS_PER_CONN", 4);
FLAGCX_PARAM(P2pWorkersPerPool, "P2P_WORKERS_PER_POOL", 4);
FLAGCX_PARAM(P2pWorkerAffinity, "P2P_WORKER_AFFINITY", 0);
FLAGCX_PARAM(P2pShardCount, "P2P_SHARD_COUNT", 8);
FLAGCX_PARAM(P2pCqDepth, "P2P_CQ_DEPTH", 4096);
FLAGCX_PARAM(P2pMaxWrPerPost, "P2P_MAX_WR_PER_POST", 256);
FLAGCX_PARAM(P2pMaxRequests, "P2P_MAX_REQUESTS", 256);
FLAGCX_PARAM(P2pBatchPollSize, "P2P_BATCH_POLL_SIZE", 64);
FLAGCX_PARAM(P2pSliceSize, "P2P_SLICE_SIZE", 1LL << 30);
FLAGCX_PARAM(P2pFragmentLimit, "P2P_FRAGMENT_LIMIT", 4096);
FLAGCX_PARAM(P2pMaxSge, "P2P_MAX_SGE", 4);
FLAGCX_PARAM(P2pMaxInline, "P2P_MAX_INLINE", 64);
FLAGCX_PARAM(P2pIbPort, "P2P_IB_PORT", 1);
FLAGCX_PARAM(P2pGidIndex, "P2P_GID_INDEX", -1);
FLAGCX_PARAM(P2pMtu, "P2P_MTU", 4096);
FLAGCX_PARAM(P2pIbTc, "P2P_IB_TC", -1);
FLAGCX_PARAM(P2pRetryCnt, "P2P_RETRY_CNT", 7);
FLAGCX_PARAM(P2pNotifMaxPeers, "P2P_NOTIF_MAX_PEERS", 64);
FLAGCX_PARAM(P2pDestDevAffinity, "P2P_DEST_DEV_AFFINITY", 0);
FLAGCX_PARAM(P2pConnectTimeout, "P2P_CONNECT_TIMEOUT", 30);
FLAGCX_PARAM(MrSortedLookup, "MR_SORTED_LOOKUP", 0);

template <typename T>
inline T clampParam(int64_t v, T lo, T hi, T deft, const char *name) {
  if (v < (int64_t)lo || v > (int64_t)hi) {
    INFO(FLAGCX_INIT,
         "Ignore FLAGCX_%s=%lld (out of [%lld,%lld]); using default %lld", name,
         (long long)v, (long long)lo, (long long)hi, (long long)deft);
    return deft;
  }
  return (T)v;
}

void loadGlobalConfig(FlagcxP2pGlobalConfig &c) {
  c.qpsPerConn =
      clampParam<int>(flagcxParamP2pQpsPerConn(), 1, kFlagcxP2pMaxQpsPerEngine,
                      4, "P2P_QPS_PER_CONN");
  c.workersPerPool = clampParam<int>(flagcxParamP2pWorkersPerPool(), 1, 8, 4,
                                     "P2P_WORKERS_PER_POOL");
  c.workersPerPool = std::min(c.workersPerPool, c.qpsPerConn);
  c.shardCount =
      clampParam<int>(flagcxParamP2pShardCount(), 1, 64, 8, "P2P_SHARD_COUNT");
  c.shardCount = std::max(c.shardCount, c.workersPerPool);
  c.sharedCqDepth = clampParam<size_t>(flagcxParamP2pCqDepth(), 1, 1u << 20,
                                       4096, "P2P_CQ_DEPTH");
  c.maxWrPerPost = clampParam<size_t>(flagcxParamP2pMaxWrPerPost(), 1, 1024,
                                      256, "P2P_MAX_WR_PER_POST");
  c.maxRequests = clampParam<size_t>(flagcxParamP2pMaxRequests(), 1, 1u << 16,
                                     256, "P2P_MAX_REQUESTS");
  c.batchPollSize = clampParam<size_t>(flagcxParamP2pBatchPollSize(), 1, 256,
                                       64, "P2P_BATCH_POLL_SIZE");
  c.sliceSize = clampParam<size_t>(flagcxParamP2pSliceSize(), 0, 1u << 30,
                                   1u << 30, "P2P_SLICE_SIZE");
  c.fragmentLimit = clampParam<size_t>(flagcxParamP2pFragmentLimit(), 0,
                                       c.sliceSize, 4096, "P2P_FRAGMENT_LIMIT");
  c.maxSge =
      clampParam<size_t>(flagcxParamP2pMaxSge(), 1, 32, 4, "P2P_MAX_SGE");
  c.maxInline = clampParam<size_t>(flagcxParamP2pMaxInline(), 0, 1024, 64,
                                   "P2P_MAX_INLINE");
  c.ibPort =
      clampParam<uint8_t>(flagcxParamP2pIbPort(), 1, 255, 1, "P2P_IB_PORT");
  c.gidIndex =
      clampParam<int>(flagcxParamP2pGidIndex(), -1, 255, -1, "P2P_GID_INDEX");
  {
    int64_t mv = flagcxParamP2pMtu();
    if (mv == 512 || mv == 1024 || mv == 2048 || mv == 4096) {
      c.mtuLength = (int)mv;
    } else {
      WARN(
          "Ignore FLAGCX_P2P_MTU=%lld (must be 512/1024/2048/4096); using 4096",
          (long long)mv);
      c.mtuLength = 4096;
    }
  }
  c.ibTrafficClass =
      clampParam<int>(flagcxParamP2pIbTc(), -1, 255, -1, "P2P_IB_TC");
  c.retryCnt =
      clampParam<int>(flagcxParamP2pRetryCnt(), 0, 7, 7, "P2P_RETRY_CNT");
  c.notifMaxPeers = clampParam<int>(flagcxParamP2pNotifMaxPeers(), 1, 1024, 64,
                                    "P2P_NOTIF_MAX_PEERS");
  c.enableDestDeviceAffinity = (flagcxParamP2pDestDevAffinity() != 0);
}

void dumpGlobalConfigImpl(const FlagcxP2pGlobalConfig &c);

FlagcxP2pGlobalConfig &mutableGlobalConfig() {
  static FlagcxP2pGlobalConfig cfg;
  static std::once_flag once;
  std::call_once(once, [] {
    loadGlobalConfig(cfg);
    dumpGlobalConfigImpl(cfg);
  });
  return cfg;
}

void dumpGlobalConfigImpl(const FlagcxP2pGlobalConfig &c) {
  INFO(FLAGCX_INIT, "=== FlagCX P2P GlobalConfig ===");
  INFO(FLAGCX_INIT, "qpsPerConn=%d workersPerPool=%d shardCount=%d",
       c.qpsPerConn, c.workersPerPool, c.shardCount);
  INFO(FLAGCX_INIT,
       "sharedCqDepth=%zu maxWrPerPost=%zu maxRequests=%zu batchPollSize=%zu",
       c.sharedCqDepth, c.maxWrPerPost, c.maxRequests, c.batchPollSize);
  INFO(FLAGCX_INIT, "sliceSize=%zu fragmentLimit=%zu", c.sliceSize,
       c.fragmentLimit);
  INFO(FLAGCX_INIT,
       "ibPort=%u gidIndex=%d mtu=%d tc=%d retry=%d "
       "maxSge=%zu maxInline=%zu",
       (unsigned)c.ibPort, c.gidIndex, c.mtuLength, c.ibTrafficClass,
       c.retryCnt, c.maxSge, c.maxInline);
  INFO(FLAGCX_INIT, "notifMaxPeers=%d destDevAffinity=%d", c.notifMaxPeers,
       (int)c.enableDestDeviceAffinity);
}

} // namespace

const FlagcxP2pGlobalConfig &flagcxP2pGlobalConfig() {
  return mutableGlobalConfig();
}

void flagcxP2pDumpGlobalConfig() {
  dumpGlobalConfigImpl(flagcxP2pGlobalConfig());
}

struct FlagcxP2pListenHandleView {
  union flagcxSocketAddress connectAddr;
  uint64_t magic;
};
static_assert(sizeof(FlagcxP2pListenHandleView) <= FLAGCX_NET_HANDLE_MAXSIZE,
              "listen handle must fit in FLAGCX_NET_HANDLE_MAXSIZE");

enum {
  FLAGCX_P2P_MAX_NOTIF_PEERS = 64,
  FLAGCX_P2P_NOTIF_MAGIC = 0xDEADDEADu,
  FLAGCX_P2P_NOTIF_ACK_MAGIC = 0x46584E41u, // FXNA
  FLAGCX_P2P_MR_QUERY_MAGIC = 0x46584D51u,  // FXMQ
  FLAGCX_P2P_MR_REPLY_MAGIC = 0x46584D52u,  // FXMR
  FLAGCX_P2P_CTRL_FLAG_LOCAL = 1u << 0,
  FLAGCX_P2P_CTRL_FLAG_SAME_PROCESS = 1u << 1,
  FLAGCX_P2P_CTRL_FLAG_EMBEDDED_MR_ID = 1u << 2,
  FLAGCX_P2P_IPC_FLAG_CUDA = 1u << 0,
};

static_assert(FLAGCX_P2P_IPC_HANDLE_BYTES == FLAGCX_MR_IPC_HANDLE_BYTES,
              "IPC handle size mismatch between P2P and MR registry");
static_assert(FLAGCX_P2P_IPC_HANDLE_BYTES <= FLAGCX_IPC_HANDLE_SIZE,
              "P2P Engine IPC handle must fit the core wire size");

struct FlagcxP2pCtrlMeta {
  int32_t gpuIdx;
  int32_t notifPort;
  uint32_t flags;
  uint32_t reserved;
  uint64_t engineInstance;
};
static_assert(sizeof(FlagcxP2pCtrlMeta) == 24,
              "FlagcxP2pCtrlMeta size must be stable");

struct FlagcxP2pMemRegWire {
  uint64_t baseAddr;
  uint64_t size;
  uint64_t mrId;
  uint32_t nKeys;
  uint32_t rkeys[FLAGCX_NET_MAX_MR_KEYS];
};
static_assert(sizeof(FlagcxP2pMemRegWire) == 64,
              "FlagcxP2pMemRegWire size must be stable");

constexpr uint32_t kEmbeddedRkeysRid = UINT32_C(0xacc10001);
constexpr uint32_t kCachedRkeysRid = UINT32_C(0xacc10002);

struct FlagcxP2pIpcInfo {
  alignas(8) char handleData[FLAGCX_P2P_IPC_HANDLE_BYTES];
  uint64_t baseAddr;
  uint64_t offset;
  uint64_t size;
  uint32_t flags;
  uint32_t handleSize;
  char padding[24];
};
static_assert(sizeof(FlagcxP2pIpcInfo) == FLAGCX_P2P_IPC_INFO_SIZE,
              "FlagcxP2pIpcInfo size must match FLAGCX_P2P_IPC_INFO_SIZE");
static_assert(offsetof(FlagcxP2pIpcInfo, baseAddr) == 72 &&
                  offsetof(FlagcxP2pIpcInfo, padding) == 104,
              "P2P IPC info must retain its 72/32/24-byte layout");

struct FlagcxP2pNotifWireMsg {
  uint32_t magic;
  uint32_t reserved;
  FlagcxP2pNotifyMsg payload;
};

struct FlagcxP2pMrQueryWire {
  uint32_t magic;
  uint32_t reserved;
  uint64_t addr;
  uint64_t size;
  uint64_t mrId;
};
static_assert(sizeof(FlagcxP2pMrQueryWire) == 32,
              "MR query wire layout must be stable");

struct FlagcxP2pMrReplyWire {
  uint32_t magic;
  int32_t status;
  uint32_t count;
  uint32_t reserved;
};
static_assert(sizeof(FlagcxP2pMrReplyWire) == 16,
              "MR reply wire layout must be stable");

struct FlagcxP2pNotifConn {
  int fd;
  union flagcxSocketAddress addr;
  std::vector<char> inBuf;
};

struct FlagcxP2pListener {
  void *listenComm;
  char handle[FLAGCX_NET_HANDLE_MAXSIZE];
};

struct FlagcxP2pWorkerGroup;
struct FlagcxP2pWorkerState;
struct FlagcxP2pXferRecord;

// One handoff slot per Engine. While it is occupied, other copies remain
// pollable by the shared worker and can still be claimed by blocking callers.
struct flagcxP2pIpcRetirement {
  std::mutex mutex;
  std::condition_variable ready;
  std::shared_ptr<FlagcxP2pXferRecord> pending;
  std::thread thread;
  bool stopping = false;

  bool submit(const std::shared_ptr<FlagcxP2pXferRecord> &record);
  void run();
  void stop();
};

struct FlagcxP2pEngine {
  flagcxP2pIpcRetirement ipcRetirement;
  struct flagcxNetAdaptor *adaptor;
  bool isBarex;
  flagcxP2pActivity transfers;
  struct flagcxP2pTopoManager *topoMgr;
  int nDevs;
  int localGpuIdx = 0;
  bool hostOnly = false;
  // Registration outlives admission. StopAccept may close all BAREX listeners.
  int registrationNetDev = -1;
  FlagcxP2pListener listeners[MAX_IB_VDEVS];

  struct flagcxSocket notifListenSock;
  bool notifListenActive;
  std::mutex notifListenMutex;
  int notifListenPort;
#if defined(__linux__)
  int notifEpollFd;
#endif
  std::atomic<bool> stopNotif{false};
  std::thread notifThread;
  std::unordered_map<int, FlagcxP2pNotifConn> notifPeers;
  std::mutex notifPeerMutex;

  /* Bootstrap P2P listen state — used for ctrl meta + desc table exchange
     during connect/accept handshake. */
  struct bootstrapState *bsListenState;
  int bsListenPort;
  std::shared_timed_mutex listenerLock;
  std::mutex rpcThreadMutex;
  std::atomic<bool> stopAccept{false};
  volatile uint32_t acceptAbortFlag;

  /* Control-plane RPC service: accept daemon + per-session connection
     cache (initiator side) + kept-alive accepted connections (server
     side). See flagcxP2pEngineStartRpcServer / GetConn. */
  std::thread rpcServerThread;
  std::atomic<bool> stopRpcServer{false};
  std::atomic<uint64_t> runtimeSliceConfig{0};
  std::unordered_map<std::string, FlagcxP2pConn *> sessionConns;
  std::mutex sessionMutex;
  std::vector<FlagcxP2pConn *> acceptedConns;
  std::mutex acceptedMutex;
};

struct FlagcxP2pNetTransfer;
using FlagcxP2pXferMap =
    std::unordered_map<uint64_t, std::shared_ptr<FlagcxP2pXferRecord>>;

struct FlagcxP2pConn {
  FlagcxP2pEngine *engine;
  FlagcxP2pEngine *peerEngine;
  flagcxP2pActivity transfers;
  void *sendComm = nullptr;
  void *recvComm = nullptr;
  FlagcxP2pConn *nextClose = nullptr;
  flagcxNetAdaptor *closeAdaptor = nullptr;
  int netDev;
  int remoteGpuIdx;
  int remoteNotifPort;
  bool isLocal;
  bool sameProcess;
  bool peerSendsEmbeddedMrId = true;
  struct flagcxSocket notifSock;
  bool notifSockConnected = false;
  std::vector<flagcxP2pRemoteRegion> remoteRegions;
  std::mutex remoteMrMutex;
  // Serializes notification writes with request/reply MR refresh exchanges on
  // the same full-duplex control socket.
  std::mutex notifMutex;
  // The main IB adaptor owns a non-atomic request table and CQ progress state.
  // All post/test operations using this connection's net communicators share
  // this lock.
  std::mutex progressMutex;
  // All transfers on this connection are progressed by one P2P worker.
  std::shared_ptr<FlagcxP2pWorkerGroup> workerGroup;
  FlagcxP2pWorkerState *worker = NULL;
  // One retired single-slice IBRC transfer, protected by worker->mutex.
  std::unique_ptr<FlagcxP2pNetTransfer> cachedNetTransfer;
  // Consumed single-slice IBRC result, protected by gXferMutex.
#ifdef __cpp_lib_node_extract
  FlagcxP2pXferMap::node_type cachedRecord;
#else
  std::shared_ptr<FlagcxP2pXferRecord> cachedRecord;
#endif
};

struct FlagcxP2pMemRegEntry {
  FlagcxP2pMr mrId;
  void *mhandle;
  uintptr_t baseAddr;
  uintptr_t ipcAllocationBase;
  size_t size;
  int ibDevN;
  int ptrType;
  bool hasIpc;
  uint32_t ipcHandleSize;
  alignas(8) char ipcHandle[FLAGCX_P2P_IPC_HANDLE_BYTES];
  std::shared_ptr<struct flagcxP2pMrRecord> record;
  FlagcxP2pEngine *pinOwner = nullptr;
  uint64_t pinEpoch = 0;
};

struct FlagcxP2pTransferMr {
  uintptr_t base = 0;
  size_t size = 0;
  struct flagcxNetMrInfo info = {};
  struct flagcxOneSideHandleInfo handle = {};

  void init(uintptr_t regionBase, size_t regionSize,
            const struct flagcxNetMrInfo &regionInfo, void *localHandle) {
    base = regionBase;
    size = regionSize;
    info = regionInfo;
    handle.baseVas = &base;
    handle.regionSizes = &size;
    handle.mrInfos = &info;
    handle.localMrHandle = localHandle;
    handle.nRanks = 1;
  }
};

struct FlagcxP2pTransferStorage {
  struct FlagcxP2pTransferMr src;
  struct FlagcxP2pTransferMr dst;
  uint64_t laneMask = 0;
};

enum FlagcxP2pXferKind {
  FLAGCX_P2P_XFER_NET = 0,
  FLAGCX_P2P_XFER_IPC = 1,
};

enum FlagcxP2pNetPhase {
  FLAGCX_P2P_DATA_PENDING = 0,
  FLAGCX_P2P_FLUSH_POST_PENDING = 1,
  FLAGCX_P2P_FLUSH_PENDING = 2,
  FLAGCX_P2P_FLUSH_QUIESCE_PENDING = 3,
};

struct FlagcxP2pFlushTarget {
  void *data;
  void *mhandle;
};

// Submit contexts borrow the handles and lane masks until retirement. Keep
// their addresses stable when the owning xfer moves into the worker queue.
struct FlagcxP2pNetTransfer {
  flagcxP2pNetBackendContext backend;
  FlagcxP2pTransferStorage first;
  std::vector<FlagcxP2pTransferStorage> extra;
  flagcxP2pTransfer transfer;
  bool cacheEligible = false;

  // TransferReset retained the core vector capacity. Both MR initializers
  // overwrite base, size and keys before the next submission.
  void resetForReuse() {
    backend = {};
    first.src.handle = {};
    first.dst.handle = {};
    first.laneMask = 0;
  }
};

struct FlagcxP2pXfer {
  FlagcxP2pXferKind kind;
  FlagcxP2pNetPhase netPhase = FLAGCX_P2P_DATA_PENDING;
  // A single nonempty GPU slice always has a valid destination address.
  FlagcxP2pFlushTarget singleFlush{};
  std::vector<FlagcxP2pFlushTarget> flushTargets;
  size_t flushCount() const {
    return singleFlush.data ? 1 : flushTargets.size();
  }
  size_t nextFlush = 0;
  void *flushRequest = NULL;
  flagcxResult_t flushError = flagcxSuccess;
  FlagcxP2pConn *conn;
  int total;
  flagcxStream_t stream;
  flagcxEvent_t event;
  std::vector<void *> openedIpcPtrs;
  std::shared_ptr<void> singleMrPin;
  std::vector<std::shared_ptr<void>> mrPins;
  std::unique_ptr<FlagcxP2pNetTransfer> net;
};

struct FlagcxP2pXferRecord {
  ~FlagcxP2pXferRecord() { (void)pthread_cond_destroy(&waitCond); }
  void rememberError(flagcxResult_t status) {
    flagcxResult_t expected = flagcxSuccess;
    if (status != flagcxSuccess && status != flagcxInProgress)
      progressError.compare_exchange_strong(expected, status);
  }

  // Only the current owner updates this count. Start a fresh streak on
  // handoff, independently of the first error retained for Test and Drain.
  void noteIpcPoll(flagcxResult_t status) {
    if (status == flagcxInProgress || status == flagcxSuccess)
      ipcQueryErrors = 0;
    else if (ipcQueryErrors < flagcxP2pIpcWait::queryErrorLimit)
      ++ipcQueryErrors;
  }

  // Only asynchronous, unborrowed IBRC records can be recycled. Protected
  // by gXferMutex, including when a blocking caller takes a reference.
  bool reusable = false;
  // Installed and retired under waitMutex. The slot outlives the record.
  flagcxP2pScheduling::PendingWrite *pendingWrite = nullptr;
  uint64_t id = 0;
  FlagcxP2pXfer xfer{};
  std::atomic<bool> done{false};
  // Drain can observe the first error before device retirement.
  std::atomic<flagcxResult_t> progressError{flagcxSuccess};
  std::mutex waitMutex;
  pthread_cond_t waitCond = PTHREAD_COND_INITIALIZER;
  // Guarded by waitMutex. Never hold it across provider calls.
  enum class Owner { idle, worker, waiter, retirement, handoff, workerHandoff };
  // Changes still hold waitMutex. A network worker only needs a hint to
  // disable extra polls and never takes ownership from a waiter.
  std::atomic<unsigned> waiters{0};
  int ipcQueryErrors = 0;
  // Keep backoff across changes of owner. Only blocking threads sleep.
  int retryDelayMs = 1;
  Owner owner = Owner::idle;
  bool retryWorker = false;
};

struct FlagcxP2pWorkerState {
  ~FlagcxP2pWorkerState() { (void)pthread_cond_destroy(&cond); }
  int index = -1;
#ifdef __linux__
  int netDev = -1;
  cpu_set_t nicCpus{};
#endif
  std::mutex mutex;
  pthread_cond_t cond = PTHREAD_COND_INITIALIZER;
  std::vector<std::shared_ptr<FlagcxP2pXferRecord>> active;
  std::atomic<uint64_t> enqueueEpoch{0};
  bool sleeping = false; // Protected by mutex across the wait transition.
  bool recentlyCompleted = false; // Worker thread only.
  size_t cursor = 0;
  enum class State { running, recovering, stopped };
  std::atomic<State> state{State::running};
  bool accepting() const { return state.load() == State::running; }

  // Called with mutex held. Use the same lock order as finishP2pWorker.
  // Delegated transfers remain outstanding until their owner retires them.
  std::shared_ptr<FlagcxP2pXferRecord> claimNext(uint64_t &pollEpoch) {
    using Owner = FlagcxP2pXferRecord::Owner;
    for (size_t i = 0; i < active.size(); ++i) {
      if (cursor >= active.size())
        cursor = 0;
      const auto &record = active[cursor++];
      // Only this worker progresses network records, including recovery.
      // Retirement removes them under mutex before publishing completion.
      if (record->xfer.kind == FLAGCX_P2P_XFER_NET) {
        if (active.size() == 1 &&
            record->waiters.load(std::memory_order_relaxed) == 0)
          pollEpoch = enqueueEpoch.load(std::memory_order_relaxed);
        return record;
      }
      std::lock_guard<std::mutex> lock(record->waitMutex);
      if ((record->owner == Owner::idle ||
           record->owner == Owner::workerHandoff) &&
          !record->done.load()) {
        record->owner = Owner::worker;
        return record;
      }
    }
    return nullptr;
  }
};

struct FlagcxP2pWorkerGroup {
  flagcxWorkerPool pool;
  std::vector<std::unique_ptr<FlagcxP2pWorkerState>> workers;
  size_t nextWorker = 0; // guarded by registryMutex

  ~FlagcxP2pWorkerGroup() {
    pool.requestStopAll();
    for (const auto &worker : workers)
      (void)pthread_cond_signal(&worker->cond);
    (void)pool.joinAll();
  }
};

static std::vector<FlagcxP2pNotifyMsg> &notifyList() {
  static std::vector<FlagcxP2pNotifyMsg> list;
  return list;
}

static std::mutex &notifyMutex() {
  static std::mutex mu;
  return mu;
}

static FlagcxP2pXferMap &xferMap() {
  static FlagcxP2pXferMap map;
  return map;
}

static std::mutex &xferMutex() {
  static std::mutex mu;
  return mu;
}

static uint64_t flagcxP2pAllocateTransferId() {
  // Publication is synchronized by the transfer map. Zero stays reserved
  // after exhaustion so an old transfer ID can never be issued again.
  static std::atomic<uint64_t> next{1};
  auto id = next.load(std::memory_order_relaxed);
  while (id &&
         !next.compare_exchange_weak(id, id + 1, std::memory_order_relaxed)) {
  }
  return id;
}

#define gNotifyList notifyList()
#define gNotifyMutex notifyMutex()
#define gXferMap xferMap()
#define gXferMutex xferMutex()

static flagcxResult_t progressP2pWorker(void *opaque, bool stopping,
                                        bool *madeProgress, bool *outstanding);
static void finishP2pWorker(void *opaque);

// The registry lock serializes selection and replacement. A connection
// keeps its original group alive until its accepted work has retired.
static bool
selectP2pWorker(FlagcxP2pConn *conn,
                const std::shared_ptr<FlagcxP2pWorkerGroup> &group) {
  const auto &workers = group->workers;
  const size_t index = group->nextWorker++ % workers.size();
  for (size_t i = 0; i < workers.size(); ++i) {
    auto *candidate = workers[(index + i) % workers.size()].get();
    std::lock_guard<std::mutex> lock(candidate->mutex);
    if (!candidate->accepting())
      continue;
    conn->workerGroup = group;
    conn->worker = candidate;
    TRACE(FLAGCX_P2P, "P2P connection %p netDev=%d assigned worker=%zu", conn,
          conn->netDev, static_cast<size_t>(conn->worker->index));
    return true;
  }
  return false;
}

#ifdef __linux__
// All ports of a merged IB device share a pool. Do not privilege port zero
// if the ports are on different NUMA nodes.
static bool workerLocalCpus(int netDev, cpu_set_t *local) {
  if (netDev < 0 || netDev >= flagcxNMergedIbDevs || netDev >= MAX_IB_VDEVS)
    return false;
  const auto &merged = flagcxIbMergedDevs[netDev];
  if (merged.ndevs < 1 || merged.ndevs > FLAGCX_IB_MAX_DEVS_PER_NIC)
    return false;
  for (int i = 0; i < merged.ndevs; ++i) {
    const int dev = merged.devs[i];
    if (dev < 0 || dev >= flagcxNIbDevs || dev >= MAX_IB_DEVS)
      return false;
    char path[256], line[CPU_SET_N_U32 * 9 + 2];
    snprintf(path, sizeof(path), "/sys/class/infiniband/%.*s/device/local_cpus",
             MAXNAMESIZE, flagcxIbDevs[dev].devName);
    FILE *file = fopen(path, "r");
    if (!file)
      return false;
    const bool ok = fgets(line, sizeof(line), file) != nullptr;
    fclose(file);
    cpu_set_t port;
    if (!ok || !flagcxP2pAffinity::parseLocalCpus(line, &port))
      return false;
    if (i == 0)
      *local = port;
    else
      CPU_AND(local, local, &port);
  }
  return CPU_COUNT(local) != 0;
}

static flagcxResult_t initP2pWorker(void *opaque) {
  auto *worker = static_cast<FlagcxP2pWorkerState *>(opaque);
  cpu_set_t inherited;
  if (sched_getaffinity(0, sizeof(inherited), &inherited) != 0) {
    WARN("P2P worker sched_getaffinity failed errno=%d", errno);
    return flagcxSuccess;
  }
  cpu_set_t target =
      flagcxP2pAffinity::workerMask(worker->nicCpus, inherited, worker->index,
                                    flagcxP2pGlobalConfig().workersPerPool,
                                    flagcxParamP2pWorkerAffinity() == 2);
  if (!CPU_COUNT(&target) || CPU_EQUAL(&target, &inherited)) {
    INFO(FLAGCX_INIT,
         "P2P netDev=%d worker=%d keeps inherited affinity (%d CPUs)",
         worker->netDev, worker->index, CPU_COUNT(&inherited));
  } else if (sched_setaffinity(0, sizeof(target), &target) != 0) {
    WARN("P2P netDev=%d worker=%d sched_setaffinity failed errno=%d",
         worker->netDev, worker->index, errno);
  } else {
    char mask[CPU_SET_N_U32 * 9];
    flagcxCpusetToStr(&target, mask);
    INFO(FLAGCX_INIT, "P2P netDev=%d worker=%d NIC-local affinity=%s",
         worker->netDev, worker->index, mask);
  }
  return flagcxSuccess;
}
#endif

static bool bindP2pWorker(FlagcxP2pConn *conn) try {
  using Key = std::pair<bool, int>;
  static std::mutex registryMutex;
  static std::map<Key, std::weak_ptr<FlagcxP2pWorkerGroup>> groups;
  auto *engine = conn->engine;
  const int netDev = conn->netDev;
  const Key key(engine->isBarex, netDev);
  // Drop both references after unlocking. A last reference joins the pool.
  std::shared_ptr<FlagcxP2pWorkerGroup> previous, group;
  std::lock_guard<std::mutex> lock(registryMutex);
  auto &entry = groups[key];
  previous = entry.lock();
  if (previous && selectP2pWorker(conn, previous))
    return true;

  group = std::make_shared<FlagcxP2pWorkerGroup>();
  const int count = flagcxP2pGlobalConfig().workersPerPool;
  group->workers.reserve(count);
  flagcxWorkerOps ops = {NULL, progressP2pWorker, finishP2pWorker};
#ifdef __linux__
  cpu_set_t local{};
  const auto mode = flagcxParamP2pWorkerAffinity();
  if (!engine->isBarex && (mode == 1 || mode == 2)) {
    if (workerLocalCpus(netDev, &local))
      ops.initOnThread = initP2pWorker;
    else
      INFO(FLAGCX_INIT, "P2P netDev=%d no common NIC-local CPU set", netDev);
  }
#endif
  for (int i = 0; i < count; ++i) {
    group->workers.emplace_back(new FlagcxP2pWorkerState);
    FlagcxP2pWorkerState *state = group->workers.back().get();
    state->index = i;
#ifdef __linux__
    state->netDev = netDev;
    state->nicCpus = local;
#endif
    flagcxWorkerPool::Worker *handle = NULL;
    const flagcxResult_t startResult = group->pool.start(&ops, state, &handle);
    if (startResult != flagcxSuccess) {
      WARN("P2P worker group start failed netDev=%d worker=%d result=%d",
           netDev, i, (int)startResult);
      return false;
    }
  }
  if (!selectP2pWorker(conn, group))
    return false;
  entry = group;
  INFO(FLAGCX_INIT, "P2P worker group started adaptor=%s netDev=%d workers=%d",
       engine->adaptor->name, netDev, count);
  return true;
} catch (const std::exception &error) {
  WARN("P2P allocation or setup failure: %s", error.what());
  return false;
}

// IDs are never reissued. Do not dereference a caller's connection or
// retain a record past consumption just to answer repeated pending polls.
struct LastWrite {
  uintptr_t connection;
  uint64_t id;
  flagcxP2pScheduling::PendingWrite *slot;
  bool seenPending;

  // Only repeated pending polls justify sharing a cache line with the worker.
  // Never wait for the worker while holding the transfer map lock.
  void observePending(FlagcxP2pXferRecord &record) {
    if (!seenPending) {
      seenPending = true;
      return;
    }
    std::unique_lock<std::mutex> lock(record.waitMutex, std::try_to_lock);
    if (!lock || record.done.load(std::memory_order_relaxed))
      return;
    constexpr size_t slotCount = 256;
    static flagcxP2pScheduling::PendingWrite slots[slotCount];
    slot = &slots[id % slotCount];
    record.pendingWrite = slot;
    slot->publish(id);
  }
};
static thread_local LastWrite lastWrite{};

static bool registerP2pTransfer(FlagcxP2pConn *conn, uint64_t id,
                                FlagcxP2pXfer &&xfer) {
  if (conn->worker == NULL)
    return false;
  std::shared_ptr<FlagcxP2pXferRecord> record;
  bool wake = false;
  try {
    const bool reusable = xfer.net && xfer.net->cacheEligible;
#ifdef __cpp_lib_node_extract
    FlagcxP2pXferMap::node_type node;
#endif
    std::unique_lock<std::mutex> lock(gXferMutex, std::defer_lock);
    if (reusable) {
      lock.lock();
#ifdef __cpp_lib_node_extract
      node = std::move(conn->cachedRecord);
      if (node) {
        node.key() = id;
        // Retain a reference for rollback if insertion or enqueue fails.
        record = node.mapped();
      }
#else
      record = std::move(conn->cachedRecord);
#endif
      if (!record)
        lock.unlock();
    }
    if (record) {
      // Only successful network records enter the cache. No IPC state,
      // waiters or pending error can survive across submissions.
      record->done.store(false, std::memory_order_relaxed);
      record->owner = FlagcxP2pXferRecord::Owner::idle;
    } else {
      // Keep allocation outside the global lock on misses and bulk transfers.
      record = std::make_shared<FlagcxP2pXferRecord>();
      record->reusable = reusable;
    }
    record->id = id;
    record->xfer = std::move(xfer);
    {
      if (!lock.owns_lock())
        lock.lock();
      std::lock_guard<std::mutex> workerLock(conn->worker->mutex);
      auto publish = [&] {
#ifdef __cpp_lib_node_extract
        if (node)
          return gXferMap.insert(std::move(node)).inserted;
#endif
        return gXferMap.emplace(id, record).second;
      };
      if (!conn->worker->accepting() || !publish()) {
        // The IPC rollback guard still owns the unpublished copy.
        xfer = std::move(record->xfer);
        return false;
      }
      try {
        conn->worker->active.push_back(std::move(record));
        wake = conn->worker->sleeping;
        conn->worker->enqueueEpoch.fetch_add(1, std::memory_order_release);
      } catch (...) {
        gXferMap.erase(id);
        throw;
      }
    }
  } catch (...) {
    if (record)
      xfer = std::move(record->xfer);
    return false;
  }
  if (wake)
    (void)pthread_cond_signal(&conn->worker->cond);
  return true;
}

/* Legacy hash-map MR storage (used when FLAGCX_MR_SORTED_LOOKUP=0) */
static std::unordered_map<uintptr_t, FlagcxP2pMemRegEntry> &memRegInfo() {
  static std::unordered_map<uintptr_t, FlagcxP2pMemRegEntry> info;
  return info;
}
static std::unordered_map<FlagcxP2pMr, uintptr_t> &mrToBaseAddr() {
  static std::unordered_map<FlagcxP2pMr, uintptr_t> map;
  return map;
}
// Both lookup modes serialize registration and removal with the owner update.
static std::mutex &memMutex() {
  static std::mutex mu;
  return mu;
}
static uint64_t &nextMrId() {
  static uint64_t id = 1;
  return id;
}
#define gMemRegInfo memRegInfo()
#define gMrToBaseAddr mrToBaseAddr()
#define gMemMutex memMutex()
#define gNextMrId nextMrId()
static std::shared_ptr<flagcxP2pMrRecord> findMrRecord(FlagcxP2pMr mr) {
  std::lock_guard<std::mutex> lock(mrOwnerMutex());
  auto it = mrOwners().find(mr);
  return it == mrOwners().end()
             ? nullptr
             : std::static_pointer_cast<flagcxP2pMrRecord>(it->second.handle);
}

static bool memRegContains(const FlagcxP2pMemRegEntry &entry, uintptr_t addr,
                           size_t size) {
  if (addr < entry.baseAddr)
    return false;

  const uintptr_t offset = addr - entry.baseAddr;
  return offset <= entry.size && size <= entry.size - offset;
}

static const flagcxP2pMrSegment *
findMrSegmentForRange(const flagcxP2pMrRecord &record, uintptr_t address,
                      size_t size) {
  if (size == 0 && address == record.base + record.size)
    return record.segments.empty() ? nullptr : &record.segments.back();
  for (const auto &segment : record.segments) {
    if (address >= segment.base && address - segment.base < segment.size)
      return &segment;
  }
  return nullptr;
}

static bool rangeFitsMrSegment(const flagcxP2pMrSegment &segment,
                               uintptr_t address, size_t size) {
  if (address < segment.base)
    return false;
  const uintptr_t offset = address - segment.base;
  return offset <= segment.size && size <= segment.size - offset;
}

static bool remoteDescContains(const FlagcxP2pRdmaDesc &desc, size_t size);
static int resolveIbDevN(int netDev);

static bool descMrInfo(const FlagcxP2pRdmaDesc &desc,
                       struct flagcxNetMrInfo *info) {
  if (info == NULL)
    return false;
  memset(info, 0, sizeof(*info));
  const uint32_t nKeys = desc.nmsgs == 0 ? 1 : desc.nmsgs;
  if (nKeys == 0 || nKeys > FLAGCX_NET_MAX_MR_KEYS)
    return false;
  info->nKeys = nKeys;
  for (uint32_t i = 0; i < nKeys; ++i) {
    if (flagcxP2pDescGetKey(&desc, i, &info->rkeys[i]) != flagcxSuccess)
      return false;
  }
  return true;
}

// A registry lookup returns a metadata snapshot, not ownership. Check the
// submitting engine and acquire the provider reference together after lookup.
// A racing final deregistration must either lose to this pin or reject the IOV.
static bool pinMrRecord(FlagcxP2pEngine *engine, FlagcxP2pMemRegEntry &entry) {
  // Sample before pinning so a release racing the lookup cannot go unnoticed.
  const auto epoch = mrOwnerReleaseEpoch().load(std::memory_order_acquire);
  auto record =
      std::static_pointer_cast<flagcxP2pMrRecord>(pinMr(engine, entry.mrId));
  if (!record || record->id != entry.mrId || record->base != entry.baseAddr ||
      record->size != entry.size || record->segments.empty() ||
      record->segments.front().adaptorMr != entry.mhandle)
    return false;
  entry.record = std::move(record);
  entry.pinOwner = engine;
  entry.pinEpoch = epoch;
  return true;
}

static bool pinSortedMemReg(FlagcxP2pEngine *engine, const flagcxMrEntry &entry,
                            const flagcxMrExtension &ext,
                            FlagcxP2pMemRegEntry *out) {
  if (!(entry.ownerMask & FLAGCX_MR_OWNER_P2P) ||
      ext.type != FLAGCX_MR_OWNER_P2P)
    return false;
  out->mrId = ext.p2p.mrId;
  out->mhandle = entry.mhandles[FLAGCX_MR_OWNER_IDX_P2P];
  out->baseAddr = entry.baseAddr;
  out->size = entry.size;
  out->ibDevN = entry.ibDevN;
  out->ptrType = entry.ptrType;
  return pinMrRecord(engine, *out);
}

static bool isLegacySingleKeyDesc(const FlagcxP2pRdmaDesc &desc) {
  return desc.rid == 0 && desc.idx == 0 && desc.nmsgs == 0;
}

static bool matchesMemReg(const FlagcxP2pMemRegEntry &entry, uintptr_t addr,
                          size_t size, const FlagcxP2pRdmaDesc *desc) {
  if (!memRegContains(entry, addr, size) || !entry.record)
    return false;
  if (!desc)
    return true;
  // Same-process v5 descriptors always carry the registration ID.
  const bool legacy = isLegacySingleKeyDesc(*desc);
  if (!legacy && (!desc->nmsgs || !desc->idx || desc->idx != entry.mrId))
    return false;
  if (desc->rid == kCachedRkeysRid)
    return true;
  if (!legacy && desc->rid != kEmbeddedRkeysRid)
    return false;
  const auto *segment = findMrSegmentForRange(*entry.record, addr, size);
  if (!segment || !rangeFitsMrSegment(*segment, addr, size))
    return false;
  // Legacy IBRC exposes only the first port's key, even for merged NICs.
  if (legacy && entry.ibDevN >= 0)
    return segment->keys.nKeys > 0 && desc->rkey == segment->keys.rkeys[0];
  flagcxNetMrInfo keys;
  return descMrInfo(*desc, &keys) &&
         flagcxP2pSameRemoteKeys(keys, segment->keys);
}

// The hash registry permits nested ranges. Check the entire request and
// descriptor before selecting a candidate. Caller holds gMemMutex.
static bool findHashMemRegLocked(FlagcxP2pEngine *engine, uintptr_t addr,
                                 size_t size, FlagcxP2pMemRegEntry *out,
                                 const FlagcxP2pRdmaDesc *desc = nullptr) {
  for (const auto &candidate : gMemRegInfo) {
    if (matchesMemReg(candidate.second, addr, size, desc) &&
        engineOwnsMr(engine, candidate.second.mrId)) {
      *out = candidate.second;
      return true;
    }
  }
  return false;
}

static bool findMemRegForEngine(FlagcxP2pEngine *engine, uintptr_t addr,
                                size_t size, FlagcxP2pMemRegEntry *out,
                                const FlagcxP2pRdmaDesc *desc = nullptr) {
  if (!engine)
    return false;
  if (!flagcxParamMrSortedLookup()) {
    std::lock_guard<std::mutex> lock(gMemMutex);
    return findHashMemRegLocked(engine, addr, size, out, desc);
  }
  flagcxMrEntry entry{};
  flagcxMrExtension ext{};
  flagcxMrExtension *exts[FLAGCX_MR_OWNER_COUNT] = {&ext};
  if (flagcxMrRegistryLookup(flagcxGlobalMrRegistry, addr, &entry, exts) !=
          flagcxSuccess ||
      !pinSortedMemReg(engine, entry, ext, out) ||
      !matchesMemReg(*out, addr, size, desc))
    return false;
  // Only address lookups can serve EngineGetIpcInfo.
  out->hasIpc = ext.p2p.hasIpc;
  out->ipcAllocationBase = ext.p2p.ipcAllocationBase;
  out->ipcHandleSize = ext.p2p.ipcHandleSize;
  memcpy(out->ipcHandle, ext.p2p.ipcHandle, FLAGCX_P2P_IPC_HANDLE_BYTES);
  return true;
}

static bool findMemRegBatch(FlagcxP2pEngine *engine, const uint64_t *addrs,
                            const uint64_t *sizes, int count,
                            FlagcxP2pMemRegEntry *out) {
  if (!engine)
    return false;
  if (!flagcxParamMrSortedLookup()) {
    std::lock_guard<std::mutex> lock(gMemMutex);
    for (int i = 0; i < count; ++i)
      if (!findHashMemRegLocked(engine, addrs[i], sizes[i], &out[i]))
        return false;
    return true;
  }
  for (int i = 0; i < count; ++i)
    if (!findMemRegForEngine(engine, addrs[i], sizes[i], &out[i]))
      return false;
  return true;
}

static bool findMemRegByMr(FlagcxP2pEngine *engine, FlagcxP2pMr mr,
                           FlagcxP2pMemRegEntry *out) {
  if (!flagcxParamMrSortedLookup()) {
    std::lock_guard<std::mutex> lock(gMemMutex);
    auto mrIt = gMrToBaseAddr.find(mr);
    if (mrIt == gMrToBaseAddr.end())
      return false;
    auto entryIt = gMemRegInfo.find(mrIt->second);
    if (entryIt == gMemRegInfo.end() || entryIt->second.mrId != mr)
      return false;
    // A local transfer needs only the range and device metadata. pinMrRecord
    // acquires the owning reference without copying the registry's pin.
    const auto &entry = entryIt->second;
    out->mrId = mr;
    out->mhandle = entry.mhandle;
    out->baseAddr = entry.baseAddr;
    out->size = entry.size;
    out->ibDevN = entry.ibDevN;
    out->ptrType = entry.ptrType;
    return pinMrRecord(engine, *out);
  }

  flagcxMrEntry entry{};
  flagcxMrExtension ext{};
  flagcxMrExtension *exts[FLAGCX_MR_OWNER_COUNT] = {&ext};
  return flagcxMrRegistryLookupById(flagcxGlobalMrRegistry, mr, &entry, exts) ==
             flagcxSuccess &&
         ext.type == FLAGCX_MR_OWNER_P2P && ext.p2p.mrId == mr &&
         pinSortedMemReg(engine, entry, ext, out);
}

struct FlagcxP2pSliceSpec {
  int iov;
  size_t offset;
  size_t size;
  size_t localSegment;
  uint64_t remoteBase;
  size_t remoteSize;
  struct flagcxNetMrInfo remoteInfo;
};

static bool refreshRemoteRange(FlagcxP2pConn *conn,
                               const FlagcxP2pRdmaDesc &desc);

// Validate the full descriptor. Only cached descriptors need a copy of
// the keys for each segment touched by the requested prefix.
static bool resolveRemoteDesc(FlagcxP2pConn *conn,
                              const FlagcxP2pRdmaDesc &desc,
                              const flagcxNetMrInfo &keys, size_t size,
                              flagcxP2pMrRecord &record) {
  const bool cached = desc.rid == kCachedRkeysRid;
  if (!desc.nmsgs || (!cached && desc.rid != kEmbeddedRkeysRid))
    return false;
  if (!cached && conn->sameProcess) {
    FlagcxP2pMemRegEntry entry;
    return findMemRegForEngine(conn->peerEngine, desc.addr, desc.size, &entry,
                               &desc);
  }
  // Only earlier v5 peers can omit the ID for embedded keys.
  if (!desc.idx && (cached || conn->peerSendsEmbeddedMrId))
    return false;
  std::unique_lock<std::mutex> lock(conn->remoteMrMutex);
  if (!desc.idx)
    return flagcxP2pHasUniqueRemoteSegment(conn->remoteRegions, desc.addr,
                                           desc.size, keys);
  auto lookup = [&] {
    return flagcxP2pFindRemoteRange(conn->remoteRegions, desc.addr, desc.size,
                                    desc.idx, cached ? &record : nullptr, size);
  };
  const auto *region = lookup();
  if (!region) {
    // Registrations made after the handshake are queried only on a miss.
    lock.unlock();
    if (!refreshRemoteRange(conn, desc))
      return false;
    lock.lock();
    region = lookup();
  }
  return region &&
         (cached || (desc.addr + desc.size <= region->baseAddr + region->size &&
                     flagcxP2pSameRemoteKeys(keys, region->info)));
}

// A single local entry may donate its pin after the last segment access.
// The worker never borrows the caller's arrays.
static int startNetTransfer(FlagcxP2pConn *conn, void *const *dataVec,
                            const size_t *sizeVec,
                            const FlagcxP2pRdmaDesc *descs,
                            FlagcxP2pMemRegEntry *localEntries, int numIovs,
                            bool write, uint64_t *transferId,
                            LastWrite *hint = nullptr) {
  if (conn == NULL || conn->engine == NULL || conn->sendComm == NULL ||
      !conn->worker || !conn->worker->accepting() || transferId == NULL ||
      numIovs <= 0)
    return -1;

  const int connIbDevN =
      conn->engine->isBarex ? -1 : resolveIbDevN(conn->netDev);
  int ibPorts = 0;
  if (!conn->engine->isBarex &&
      (connIbDevN < 0 ||
       flagcxIbEngineGetCommNdevs(conn->sendComm, &ibPorts) != flagcxSuccess))
    return -1;

  const uint32_t flushRequirements =
      write ? FLAGCX_GDR_FLUSH_NONE
            : flagcxResolveGdrFlushRequirements(
                  deviceAdaptor == NULL ? FLAGCX_GDR_FLUSH_NONE
                                        : deviceAdaptor->gdrFlushRequirements);
  const bool needGpuReadFlush =
      (flushRequirements & FLAGCX_GDR_READ_REQUIRES_FLUSH) != 0;
  for (int i = 0; i < numIovs; ++i) {
    if (!conn->engine->isBarex && localEntries[i].ibDevN != connIbDevN) {
      WARN("NET/P2P_ENGINE : iov[%d] ibDevN mismatch (%d vs conn %d)", i,
           localEntries[i].ibDevN, connIbDevN);
      return -1;
    }
    if (!remoteDescContains(descs[i], sizeVec[i]) ||
        !memRegContains(localEntries[i],
                        reinterpret_cast<uintptr_t>(dataVec[i]), sizeVec[i]) ||
        localEntries[i].record == nullptr) {
      WARN("P2P transfer bounds check failed: iov=%d mr=%llu size=%zu", i,
           (unsigned long long)localEntries[i].mrId, sizeVec[i]);
      return -1;
    }
    // Nonempty ranges are validated during slice preparation below.
    if (!sizeVec[i] && flagcxP2pMrRecordValidate(
                           localEntries[i].record.get()) != flagcxSuccess)
      return -1;
    if (needGpuReadFlush &&
        flagcxP2pValidateReadVisibility(
            flushRequirements, conn->engine->adaptor->gdrFlushCaps,
            localEntries[i].ptrType, sizeVec[i],
            conn->recvComm != NULL && conn->engine->adaptor->iflush != NULL) !=
            flagcxSuccess) {
      WARN("P2P read rejected: GPU destination iov=%d requires a post-READ "
           "visibility flush, but the shared Engine has no usable flush "
           "provider",
           i);
      return -1;
    }
  }

  const uint64_t sliceConfig =
      conn->engine->runtimeSliceConfig.load(std::memory_order_acquire);
  const size_t sliceSize = sliceConfig >> 32;
  const size_t fragmentSize = uint32_t(sliceConfig);
  FlagcxP2pSliceSpec singleSpec{};
  bool useSingleSpec = false;
  std::vector<FlagcxP2pSliceSpec> batchSpecs;
  for (int i = 0; i < numIovs; ++i) {
    if (sizeVec[i] == 0)
      continue;
    const auto &record = *localEntries[i].record;
    const uintptr_t localStart = reinterpret_cast<uintptr_t>(dataVec[i]);
    flagcxP2pMrRecord remoteRecord;
    struct flagcxNetMrInfo descriptorInfo;
    if (!descMrInfo(descs[i], &descriptorInfo))
      return -1;

    // Independent QPs can use any negotiated port. Legacy IBRC only uses QP 0.
    const bool legacy = isLegacySingleKeyDesc(descs[i]);
    const bool cached = descs[i].rid == kCachedRkeysRid;
    const uint32_t requiredKeys = legacy ? 1 : static_cast<uint32_t>(ibPorts);
    if (!cached && descriptorInfo.nKeys < requiredKeys)
      return -1;
    if (!legacy && !resolveRemoteDesc(conn, descs[i], descriptorInfo,
                                      sizeVec[i], remoteRecord))
      return -1;
    if (cached) {
      if (requiredKeys > 1) {
        for (const auto &segment : remoteRecord.segments)
          if (segment.keys.nKeys < requiredKeys)
            return -1;
      }
    } else {
      flagcxP2pMrSegment segment;
      segment.base = descs[i].addr;
      segment.size = descs[i].size;
      segment.keys = descriptorInfo;
      // A single embedded IBRC range needs no temporary MR or slice vectors.
      if (numIovs == 1 && !conn->engine->isBarex &&
          descs[i].rid == kEmbeddedRkeysRid && record.segments.size() == 1 &&
          flagcxP2pSliceBytes(sizeVec[i], sliceSize, fragmentSize) ==
              sizeVec[i]) {
        // remoteDescContains already checked the requested prefix.
        if (!flagcxP2pMrSegmentValid(segment) ||
            flagcxP2pMrRecordValidate(&record) != flagcxSuccess ||
            !rangeFitsMrSegment(record.segments.front(), localStart,
                                sizeVec[i]))
          return -1;
        singleSpec = {i,           0, sizeVec[i], 0, segment.base, segment.size,
                      segment.keys};
        useSingleSpec = true;
        continue;
      }
      remoteRecord.base = segment.base;
      remoteRecord.size = segment.size;
      remoteRecord.segments.push_back(segment);
    }

    std::vector<flagcxP2pMrPairSlice> pairSlices;
    if (flagcxP2pMrSplitPair(&record, localStart, &remoteRecord, descs[i].addr,
                             sizeVec[i], sliceSize, fragmentSize,
                             &pairSlices) != flagcxSuccess)
      return -1;
    for (const auto &pair : pairSlices) {
      const auto &remoteSegment =
          remoteRecord.segments[pair.remoteSegmentIndex];
      FlagcxP2pSliceSpec spec = {};
      spec.iov = i;
      spec.offset = pair.offset;
      spec.size = pair.size;
      spec.localSegment = pair.localSegmentIndex;
      spec.remoteBase = remoteSegment.base;
      spec.remoteSize = remoteSegment.size;
      spec.remoteInfo = remoteSegment.keys;
      batchSpecs.push_back(spec);
    }
  }
  const size_t sliceCount = useSingleSpec ? 1 : batchSpecs.size();
  const auto *specs = useSingleSpec ? &singleSpec : batchSpecs.data();
  if (!sliceCount) {
    *transferId = 0;
    return 0;
  }

  const uint64_t xferId = flagcxP2pAllocateTransferId();
  if (!xferId)
    return -1;

  FlagcxP2pXfer xfer;
  xfer.kind = FLAGCX_P2P_XFER_NET;
  xfer.conn = conn;
  xfer.total = static_cast<int>(sliceCount);
  xfer.stream = NULL;
  xfer.event = NULL;
  if (useSingleSpec) {
    std::lock_guard<std::mutex> lock(conn->worker->mutex);
    xfer.net = std::move(conn->cachedNetTransfer);
  }
  if (!xfer.net)
    xfer.net.reset(new FlagcxP2pNetTransfer);
  xfer.net->cacheEligible = useSingleSpec;
  struct flagcxP2pTransferBackend backend = {};
  if (flagcxP2pNetBackendInit(
          &xfer.net->backend, conn->engine->adaptor, conn->sendComm,
          &conn->progressMutex, write ? 1 : 0, &backend,
          conn->engine->isBarex ? NULL : flagcxIbEngineQuiesceSend) !=
      flagcxSuccess)
    return -1;
#ifdef USE_ACCL_BAREX
  if (conn->engine->isBarex)
    xfer.net->backend.testRequest = flagcxBarexRuntimeP2pTest;
#endif

  // TransferInit copies the operations. The provider borrows only the
  // addresses in xfer.net, which stay stable across queue publication.
  auto prepareOp = [&](size_t i, flagcxP2pTransferOp &op) {
    FlagcxP2pFlushTarget target{};
    const FlagcxP2pSliceSpec &spec = specs[i];
    const FlagcxP2pMemRegEntry &local = localEntries[spec.iov];
    const flagcxP2pMrSegment &localSegment =
        local.record->segments[spec.localSegment];
    const uintptr_t localAddress =
        reinterpret_cast<uintptr_t>(dataVec[spec.iov]);
    const uint64_t remoteAddress = descs[spec.iov].addr + spec.offset;
    auto &storage = i == 0 ? xfer.net->first : xfer.net->extra[i - 1];
    if (write) {
      storage.src.init(localSegment.base, localSegment.size, localSegment.keys,
                       localSegment.adaptorMr);
      storage.dst.init(spec.remoteBase, spec.remoteSize, spec.remoteInfo, NULL);
      op.srcOffset = localAddress + spec.offset - localSegment.base;
      op.dstOffset = remoteAddress - spec.remoteBase;
      op.srcMr = &storage.src.handle;
      op.dstMr = &storage.dst.handle;
    } else {
      storage.src.init(spec.remoteBase, spec.remoteSize, spec.remoteInfo, NULL);
      storage.dst.init(localSegment.base, localSegment.size, localSegment.keys,
                       localSegment.adaptorMr);
      op.srcOffset = remoteAddress - spec.remoteBase;
      op.dstOffset = localAddress + spec.offset - localSegment.base;
      op.srcMr = &storage.src.handle;
      op.dstMr = &storage.dst.handle;
      if (needGpuReadFlush && local.ptrType == FLAGCX_PTR_CUDA) {
        target = {reinterpret_cast<void *>(localAddress + spec.offset),
                  localSegment.adaptorMr};
      }
    }
    op.size = spec.size;
    // IBRC's default QP 0 targets remote port 0, the only key carried by
    // a legacy descriptor. Other IOVs can still use independent QPs.
    const bool legacyIb =
        !conn->engine->isBarex && isLegacySingleKeyDesc(descs[spec.iov]);
    op.orderingKey = legacyIb ? 0 : flagcxP2pEngineOrderingKey(xferId, i);
    op.submitFlags = FLAGCX_NET_SUBMIT_DATA;
    if (!legacyIb)
      op.submitFlags |= FLAGCX_NET_SUBMIT_INDEPENDENT;
    op.laneMask = &storage.laneMask;
    return target;
  };

  if (sliceCount == 1) {
    flagcxP2pTransferOp op;
    xfer.singleFlush = prepareOp(0, op);
    if (flagcxP2pTransferInit(&xfer.net->transfer, &backend, &op, 1, 1, 1,
                              xferId, 1) != flagcxSuccess)
      return -1;
  } else {
    xfer.net->extra.resize(sliceCount - 1);
    std::vector<flagcxP2pTransferOp> batch(sliceCount);
    std::unordered_map<void *, size_t> flushTargetByMr;
    for (size_t i = 0; i < sliceCount; ++i) {
      const auto target = prepareOp(i, batch[i]);
      if (!target.data)
        continue;
      const auto inserted =
          flushTargetByMr.emplace(target.mhandle, xfer.flushTargets.size());
      if (inserted.second)
        xfer.flushTargets.push_back(target);
      else
        xfer.flushTargets[inserted.first->second].data = target.data;
    }
    const FlagcxP2pGlobalConfig &config = flagcxP2pGlobalConfig();
    const uint32_t maxInFlight = static_cast<uint32_t>(
        std::max<size_t>(1, std::min<size_t>(sliceCount, config.maxRequests)));
    const uint32_t maxPostBatch = static_cast<uint32_t>(
        std::max<size_t>(1, std::min<size_t>(sliceCount, config.maxWrPerPost)));
    if (flagcxP2pTransferInit(&xfer.net->transfer, &backend, batch.data(),
                              sliceCount, maxInFlight, maxPostBatch, xferId,
                              1) != flagcxSuccess)
      return -1;
  }

  if (numIovs > 1)
    xfer.mrPins.reserve(numIovs);
  for (int i = 0; i < numIovs; ++i) {
    auto &entry = localEntries[i];
    if (numIovs == 1 && entry.pinOwner == conn->engine &&
        entry.pinEpoch ==
            mrOwnerReleaseEpoch().load(std::memory_order_acquire)) {
      xfer.singleMrPin = std::move(entry.record);
      break;
    }
    auto pin = pinMr(conn->engine, entry.mrId);
    if (!pin || pin.get() != entry.record.get())
      return -1;
    if (numIovs == 1)
      xfer.singleMrPin = std::move(pin);
    else
      xfer.mrPins.push_back(std::move(pin));
  }

  // The worker performs the first post too. A transport failure after this
  // point is an asynchronous transfer result, not a submission error.
  if (!registerP2pTransfer(conn, xferId, std::move(xfer)))
    return -1;
  if (hint && useSingleSpec)
    *hint = {reinterpret_cast<uintptr_t>(conn), xferId, nullptr, false};
  *transferId = xferId;
  return 0;
}

static bool remoteDescContains(const FlagcxP2pRdmaDesc &desc, size_t size) {
  if (size > desc.size)
    return false;
  if (size != 0 && desc.addr == 0)
    return false;
  return desc.addr <= UINT64_MAX - size;
}

static int resolveIbDevN(int netDev) {
  if (netDev < 0 || netDev >= flagcxNMergedIbDevs)
    return -1;
  return flagcxIbMergedDevs[netDev].devs[0];
}

static uint16_t socketAddrPort(const union flagcxSocketAddress *addr) {
  if (addr == NULL)
    return 0;
  return ntohs(addr->sa.sa_family == AF_INET ? addr->sin.sin_port
                                             : addr->sin6.sin6_port);
}

static void socketAddrSetPort(union flagcxSocketAddress *addr, int port) {
  if (addr == NULL)
    return;
  if (addr->sa.sa_family == AF_INET) {
    addr->sin.sin_port = htons(port);
  } else if (addr->sa.sa_family == AF_INET6) {
    addr->sin6.sin6_port = htons(port);
  }
}

static bool socketAddrSameHost(const union flagcxSocketAddress *a,
                               const union flagcxSocketAddress *b) {
  if (a == NULL || b == NULL || a->sa.sa_family != b->sa.sa_family)
    return false;
  if (a->sa.sa_family == AF_INET) {
    return a->sin.sin_addr.s_addr == b->sin.sin_addr.s_addr;
  }
  if (a->sa.sa_family == AF_INET6) {
    return memcmp(&a->sin6.sin6_addr, &b->sin6.sin6_addr,
                  sizeof(a->sin6.sin6_addr)) == 0 &&
           a->sin6.sin6_scope_id == b->sin6.sin6_scope_id;
  }
  return false;
}

static std::string
socketAddrToHostString(const union flagcxSocketAddress *addr) {
  if (addr == NULL)
    return std::string();

  char host[NI_MAXHOST] = {};
  socklen_t salen = addr->sa.sa_family == AF_INET ? sizeof(struct sockaddr_in)
                                                  : sizeof(struct sockaddr_in6);
  if (getnameinfo(&addr->sa, salen, host, sizeof(host), NULL, 0,
                  NI_NUMERICHOST) != 0) {
    return std::string();
  }
  return std::string(host);
}

static std::string
socketAddrToHostPortString(const union flagcxSocketAddress *addr) {
  const std::string host = socketAddrToHostString(addr);
  if (host.empty())
    return std::string();

  const uint16_t port = socketAddrPort(addr);
  if (addr->sa.sa_family == AF_INET6) {
    return "[" + host + "]:" + std::to_string(port);
  }
  return host + ":" + std::to_string(port);
}

static void copyStringToBuf(const std::string &value, char *buf, size_t len) {
  if (buf == NULL || len == 0)
    return;
  snprintf(buf, len, "%s", value.c_str());
}

// A missing PCI mapping does not imply that the process has no GPUs.
// Only a successful count of zero permits operation without a device.
static bool initEngineDevice(FlagcxP2pEngine *engine) {
  int count = -1;
  if (engine->topoMgr) {
    count = engine->topoMgr->nGpus;
  } else if (deviceAdaptor && deviceAdaptor->getDeviceCount) {
    int visible = 0;
    auto rc = flagcxP2pIpcDeviceCall(
        [&] { return deviceAdaptor->getDeviceCount(&visible); });
    if (rc == flagcxSuccess) {
      if (visible < 0)
        return false;
      count = visible;
    } else if (rc != flagcxNotSupported) {
      return false;
    }
  }
  engine->hostOnly = count == 0;
  if (engine->hostOnly)
    return true;
  int gpu = -1;
  auto rc = deviceAdaptor && deviceAdaptor->getDevice
                ? flagcxP2pIpcDeviceCall(
                      [&] { return deviceAdaptor->getDevice(&gpu); })
                : flagcxNotSupported;
  if (rc == flagcxNotSupported) {
    INFO(FLAGCX_INIT, "P2P Engine: device query unsupported, using GPU 0");
    return true;
  }
  if (rc != flagcxSuccess || gpu < 0 || (count > 0 && gpu >= count))
    return false;
  engine->localGpuIdx = gpu;
  return true;
}

static int chooseEngineNetDev(FlagcxP2pEngine *engine) {
  if (engine == NULL || engine->nDevs <= 0)
    return -1;

  const bool portWasConfigured =
      !engine->isBarex && getenv("FLAGCX_P2P_IB_PORT") != NULL;
  const int configuredPort = flagcxP2pGlobalConfig().ibPort;
  auto usesConfiguredPort = [&](int candidate) {
    if (!portWasConfigured)
      return true;
    if (candidate < 0 || candidate >= flagcxNMergedIbDevs ||
        flagcxIbMergedDevs[candidate].ndevs <= 0)
      return false;
    for (int i = 0; i < flagcxIbMergedDevs[candidate].ndevs; ++i) {
      const int ibDevN = flagcxIbMergedDevs[candidate].devs[i];
      if (ibDevN < 0 || ibDevN >= flagcxNIbDevs ||
          flagcxIbDevs[ibDevN].portNum != configuredPort)
        return false;
    }
    return true;
  };

  if (engine->topoMgr && !engine->hostOnly) {
    // Rank only live listeners, even when no IB port was requested.
    bool eligible[MAX_IB_VDEVS]{};
    for (int d = 0; d < engine->nDevs; ++d)
      eligible[d] = engine->listeners[d].listenComm && usesConfiguredPort(d);

    int netDev = -1;
    if (flagcxP2pTopoGetNetDevFiltered(engine->topoMgr, engine->localGpuIdx,
                                       eligible, engine->nDevs,
                                       &netDev) != flagcxSuccess) {
      if (portWasConfigured) {
        WARN("P2P Engine: no usable path from GPU %d to IB port %d",
             engine->localGpuIdx, configuredPort);
      } else {
        WARN("P2P Engine: no usable network path from GPU %d",
             engine->localGpuIdx);
      }
      return -1;
    }
    if (netDev < 0 || netDev >= engine->nDevs || !eligible[netDev]) {
      WARN("P2P Engine: selected network device %d is unavailable", netDev);
      return -1;
    }
    return netDev;
  }

  for (int d = 0; d < engine->nDevs; d++) {
    if (engine->listeners[d].listenComm != NULL && usesConfiguredPort(d))
      return d;
  }
  if (portWasConfigured)
    WARN("P2P Engine: no main-IB device uses configured port %d",
         configuredPort);
  return -1;
}

// Device selection is thread-local. Keep the original device through IPC
// rollback and synchronous retirement, including early returns and exceptions.
class EngineDeviceScope {
public:
  explicit EngineDeviceScope(const FlagcxP2pEngine *engine,
                             bool preserve = true) noexcept {
    if (engine->hostOnly || !deviceAdaptor || !deviceAdaptor->setDevice)
      return;
    if (preserve && deviceAdaptor->getDevice) {
      int current = -1;
      status = flagcxP2pIpcDeviceCall(
          [&] { return deviceAdaptor->getDevice(&current); });
      if (status == flagcxSuccess) {
        if (current < 0) {
          status = flagcxInvalidArgument;
          return;
        }
        if (current != engine->localGpuIdx)
          previous = current;
      } else if (status != flagcxNotSupported) {
        return;
      }
    }
    status = flagcxP2pIpcDeviceCall(
        [&] { return deviceAdaptor->setDevice(engine->localGpuIdx); });
  }
  EngineDeviceScope(const EngineDeviceScope &) = delete;
  EngineDeviceScope &operator=(const EngineDeviceScope &) = delete;
  ~EngineDeviceScope() noexcept {
    if (previous >= 0 && flagcxP2pIpcDeviceCall([&] {
                           return deviceAdaptor->setDevice(previous);
                         }) != flagcxSuccess)
      WARN("P2P: failed to restore calling thread device %d", previous);
  }

  flagcxResult_t result() const { return status; }

private:
  int previous = -1;
  flagcxResult_t status = flagcxSuccess;
};

static void releaseEngineMrHandle(flagcxNetAdaptor *adaptor, bool barex,
                                  void *mhandle) noexcept try {
  if (mhandle == NULL)
    return;
  if (barex) {
    flagcxResult_t result = adaptor->deregMr(NULL, mhandle);
#ifdef USE_ACCL_BAREX
    // Engine cleanup consumes the provider handle even though the public API
    // cannot return a failure. Transfer retry ownership before dropping it.
    if (result != flagcxSuccess)
      (void)flagcxBarexRuntimeDeferMr(mhandle);
#else
    (void)result;
#endif
  } else {
    (void)flagcxIbEngineDeregMr(mhandle);
  }
} catch (...) {
  // A throwing provider may have consumed the handle. Never retry blindly,
  // and let the record deleter continue with the remaining segments.
  WARN("P2P MR cleanup threw for handle %p", mhandle);
}

static flagcxResult_t
registerEngineMr(FlagcxP2pEngine *engine, int netDev, uintptr_t data,
                 size_t size, int ptrType,
                 std::shared_ptr<struct flagcxP2pMrRecord> *recordOut) {
  if (engine == NULL || engine->adaptor == NULL || data == 0 || size == 0 ||
      recordOut == NULL)
    return flagcxInvalidArgument;
  if (data > UINTPTR_MAX - size)
    return flagcxInvalidArgument;

  // A transfer may outlive the engine that originally registered this MR.
  // Capture the provider only. The final reference retires each segment once.
  auto *adaptor = engine->adaptor;
  bool barex = engine->isBarex;
  std::shared_ptr<flagcxP2pMrRecord> record(
      new flagcxP2pMrRecord, [adaptor, barex](flagcxP2pMrRecord *r) {
        for (auto it = r->segments.rbegin(); it != r->segments.rend(); ++it)
          releaseEngineMrHandle(adaptor, barex, it->adaptorMr);
        delete r;
      });
  record->base = data;
  record->size = size;
  size_t segmentSize = size;
#ifdef USE_ACCL_BAREX
  if (engine->isBarex)
    segmentSize = flagcxBarexRuntimeMrSegmentSize(ptrType);
#endif
  if (segmentSize == 0)
    return flagcxInvalidArgument;

  record->segments.reserve(1 + (size - 1) / segmentSize);
  for (size_t offset = 0; offset < size;) {
    const size_t bytes = std::min(segmentSize, size - offset);
    // The record owns the output slot before entering the provider. Its
    // deleter also covers exceptions after the handle has been assigned.
    record->segments.emplace_back();
    auto &segment = record->segments.back();
    segment.base = data + offset;
    segment.size = bytes;
    flagcxResult_t result;
    if (engine->isBarex) {
      result = engine->adaptor->regMr(
          NULL, reinterpret_cast<void *>(segment.base), bytes, ptrType,
          FLAGCX_NET_MR_FLAG_NONE, &segment.adaptorMr);
    } else {
      result = flagcxIbEngineRegMr(
          netDev, reinterpret_cast<void *>(segment.base), bytes, ptrType,
          FLAGCX_NET_MR_FLAG_NONE, &segment.adaptorMr);
    }
    if (result != flagcxSuccess || segment.adaptorMr == NULL ||
        engine->adaptor->getMrInfo == NULL ||
        engine->adaptor->getMrInfo(segment.adaptorMr, &segment.keys) !=
            flagcxSuccess) {
      return result == flagcxSuccess ? flagcxInternalError : result;
    }
    offset += bytes;
  }
  if (flagcxP2pMrRecordValidate(record.get()) != flagcxSuccess) {
    return flagcxInternalError;
  }
  *recordOut = record;
  return flagcxSuccess;
}

static void traceP2pAddressRange(const char *stage, FlagcxP2pEngine *engine,
                                 uintptr_t addr, size_t size, FlagcxP2pMr mrId,
                                 int netDev, int ibDevN, int ptrType,
                                 void *mhandle) noexcept try {
  if (flagcxDebugLevel < FLAGCX_LOG_TRACE ||
      (flagcxDebugMask & FLAGCX_P2P) == 0) {
    return;
  }
  void *allocationBase = NULL;
  size_t allocationSize = 0;
  flagcxResult_t rangeResult = flagcxNotSupported;
  if (deviceAdaptor != NULL && deviceAdaptor->getAddressRange != NULL) {
    rangeResult = deviceAdaptor->getAddressRange(
        reinterpret_cast<const void *>(addr), &allocationBase, &allocationSize);
  }

  uintptr_t allocationOffset = 0;
  if (rangeResult == flagcxSuccess &&
      addr >= reinterpret_cast<uintptr_t>(allocationBase)) {
    allocationOffset = addr - reinterpret_cast<uintptr_t>(allocationBase);
  }

  TRACE(FLAGCX_P2P,
        "P2P address trace stage=%s engine=%p gpu=%d mr=%llu addr=%p "
        "size=%zu allocationBase=%p allocationSize=%zu "
        "allocationOffset=%zu rangeResult=%d netDev=%d ibDev=%d ptrType=%d "
        "mhandle=%p",
        stage, engine, engine != NULL ? engine->localGpuIdx : -1,
        (unsigned long long)mrId, reinterpret_cast<void *>(addr), size,
        allocationBase, allocationSize, (size_t)allocationOffset,
        (int)rangeResult, netDev, ibDevN, ptrType, mhandle);
} catch (...) {
  // The MR is already committed. A diagnostic failure must not hide its ID.
}

static void serializeIpcInfo(const FlagcxP2pIpcInfo &info, char *buf) {
  memcpy(buf, &info, sizeof(info));
}

static void deserializeIpcInfo(const char *buf, FlagcxP2pIpcInfo *info) {
  memset(info, 0, sizeof(*info));
  memcpy(info, buf, sizeof(*info));
}

static flagcxMemcpyType_t chooseMemcpyType(bool srcIsCuda, bool dstIsCuda) {
  if (srcIsCuda) {
    return dstIsCuda ? flagcxMemcpyDeviceToDevice : flagcxMemcpyDeviceToHost;
  }
  return dstIsCuda ? flagcxMemcpyHostToDevice : flagcxMemcpyDeviceToHost;
}

static int
submitIpcCopies(FlagcxP2pXfer &xfer,
                flagcxP2pIpcRollback<FlagcxP2pXfer> &rollback, uint64_t &xferId,
                const std::vector<FlagcxP2pMemRegEntry> &localEntries,
                const std::vector<FlagcxP2pMemRegEntry> &remoteEntries,
                const std::vector<bool> &haveRemoteEntry, void *const *localVec,
                const size_t *sizeVec, const FlagcxP2pRdmaDesc *descs,
                const std::vector<char *> &ipcBufs, bool isWrite) {
  auto *conn = xfer.conn;
  const int numIovs = xfer.total;
  std::vector<FlagcxP2pIpcInfo> ipcInfos;
  if (!conn->sameProcess) {
    ipcInfos.resize(numIovs);
    for (int i = 0; i < numIovs; ++i) {
      if (ipcBufs.empty() || i >= static_cast<int>(ipcBufs.size()) ||
          ipcBufs[i] == NULL)
        return -1;
      deserializeIpcInfo(ipcBufs[i], &ipcInfos[i]);
      if ((ipcInfos[i].flags & FLAGCX_P2P_IPC_FLAG_CUDA) == 0 ||
          ipcInfos[i].handleSize == 0 ||
          ipcInfos[i].handleSize > sizeof(ipcInfos[i].handleData) ||
          sizeVec[i] > ipcInfos[i].size)
        return -1;
    }
    // Acquire every mapping before queueing the first asynchronous copy. A
    // later open failure can then roll back without invalidating memory that
    // an earlier copy is still using.
    for (int i = 0; i < numIovs; ++i) {
      FlagcxP2pIpcInfo &ipcInfo = ipcInfos[i];
      flagcxIpcMemHandle_t handle =
          reinterpret_cast<flagcxIpcMemHandle_t>(ipcInfo.handleData);
      if (!flagcxP2pOpenIpcMapping(xfer, handle))
        return -1;
    }
  }

  const auto remoteIsCuda = [&](int i) {
    return !conn->sameProcess ||
           (haveRemoteEntry[i] && remoteEntries[i].ptrType == FLAGCX_PTR_CUDA);
  };
  bool needsStream = false;
  for (int i = 0; i < numIovs; ++i)
    if (sizeVec[i] &&
        (remoteIsCuda(i) || localEntries[i].ptrType == FLAGCX_PTR_CUDA))
      needsStream = true;
  if (needsStream) {
    // Without a recorded tail event, rollback must still be possible.
    if (!deviceAdaptor || !deviceAdaptor->streamCreate ||
        !deviceAdaptor->streamDestroy || !deviceAdaptor->eventCreate ||
        !deviceAdaptor->eventDestroy || !deviceAdaptor->eventRecord ||
        !deviceAdaptor->deviceMemcpy ||
        (!deviceAdaptor->eventQuery && !deviceAdaptor->streamQuery) ||
        (!deviceAdaptor->streamSynchronize && !deviceAdaptor->streamQuery))
      return -1;
    xferId = flagcxP2pAllocateTransferId();
    if (!xferId)
      return -1;
    const auto streamResult = flagcxP2pIpcDeviceCall(
        [&] { return deviceAdaptor->streamCreate(&xfer.stream); });
    if (streamResult != flagcxSuccess || !xfer.stream ||
        !canRetireIpcStream(xfer.stream))
      return -1;
    const auto eventResult = flagcxP2pIpcDeviceCall([&] {
      return deviceAdaptor->eventCreate(&xfer.event, flagcxEventDisableTiming);
    });
    if (eventResult != flagcxSuccess || !xfer.event)
      return -1;
  }

  for (int i = 0; i < numIovs; i++) {
    if (!sizeVec[i])
      continue;
    void *remotePtr =
        conn->sameProcess
            ? reinterpret_cast<void *>((uintptr_t)descs[i].addr)
            : static_cast<char *>(xfer.openedIpcPtrs[i]) + ipcInfos[i].offset;

    void *dst = isWrite ? remotePtr : localVec[i];
    void *src = isWrite ? localVec[i] : remotePtr;
    const bool dstIsCuda =
        isWrite ? remoteIsCuda(i) : localEntries[i].ptrType == FLAGCX_PTR_CUDA;
    const bool srcIsCuda =
        isWrite ? localEntries[i].ptrType == FLAGCX_PTR_CUDA : remoteIsCuda(i);

    const long long localOffset =
        (long long)((intptr_t)(uintptr_t)localVec[i] -
                    (intptr_t)localEntries[i].baseAddr);
    const long long remoteOffset =
        haveRemoteEntry[i] ? (long long)((intptr_t)(uintptr_t)remotePtr -
                                         (intptr_t)remoteEntries[i].baseAddr)
                           : 0;
    TRACE(FLAGCX_P2P,
          "P2P local transfer iov=%d local=%p localMr=%llu "
          "localBase=%p localSize=%zu localOffset=%lld descAddr=%p "
          "descSize=%u remote=%p remoteMr=%llu remoteBase=%p "
          "remoteSize=%zu remoteOffset=%lld src=%p dst=%p bytes=%zu "
          "srcCuda=%d dstCuda=%d",
          i, localVec[i], (unsigned long long)localEntries[i].mrId,
          reinterpret_cast<void *>(localEntries[i].baseAddr),
          localEntries[i].size, localOffset,
          reinterpret_cast<void *>((uintptr_t)descs[i].addr), descs[i].size,
          remotePtr,
          (unsigned long long)(haveRemoteEntry[i] ? remoteEntries[i].mrId : 0),
          reinterpret_cast<void *>(
              haveRemoteEntry[i] ? remoteEntries[i].baseAddr : 0),
          haveRemoteEntry[i] ? remoteEntries[i].size : 0, remoteOffset, src,
          dst, sizeVec[i], (int)srcIsCuda, (int)dstIsCuda);

    if (!srcIsCuda && !dstIsCuda) {
      memcpy(dst, src, sizeVec[i]);
      continue;
    }

    const flagcxMemcpyType_t copyType = chooseMemcpyType(srcIsCuda, dstIsCuda);
    TRACE(FLAGCX_P2P,
          "P2P local memcpy iov=%d gpu=%d src=%p dst=%p bytes=%zu "
          "copyType=%d stream=%p",
          i, conn->engine != NULL ? conn->engine->localGpuIdx : -1, src, dst,
          sizeVec[i], (int)copyType, xfer.stream);
    rollback.copyStarted();
    const auto result = flagcxP2pIpcDeviceCall([&] {
      return deviceAdaptor->deviceMemcpy(dst, src, sizeVec[i], copyType,
                                         xfer.stream, NULL);
    });
    if (result != flagcxSuccess) {
      rollback.failed(result);
      return -1;
    }
  }
  if (needsStream) {
    const auto result = flagcxP2pIpcDeviceCall(
        [&] { return deviceAdaptor->eventRecord(xfer.event, xfer.stream); });
    if (result != flagcxSuccess) {
      rollback.failed(result);
      return -1;
    }
    rollback.tailRecorded();
  }
  return 0;
}

static int setFdNonblocking(int fd) {
  const int flags = fcntl(fd, F_GETFL, 0);
  if (flags < 0)
    return -1;
  return fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

static void queueNotifMsg(const FlagcxP2pNotifyMsg &msg) {
  std::lock_guard<std::mutex> notifLock(gNotifyMutex);
  gNotifyList.push_back(msg);
}

static bool makeMemRegWire(FlagcxP2pMr mrId,
                           const struct flagcxP2pMrSegment &segment,
                           FlagcxP2pMemRegWire *wire);

static bool replyMrQuery(FlagcxP2pEngine *engine, int fd,
                         const FlagcxP2pMrQueryWire &query) {
  FlagcxP2pMrReplyWire reply = {};
  reply.magic = FLAGCX_P2P_MR_REPLY_MAGIC;
  reply.status = -1;
  std::vector<FlagcxP2pMemRegWire> regions;

  try {
    if (query.reserved == 0 && query.mrId != 0 && query.size != 0 &&
        query.addr <= UINT64_MAX - query.size) {
      std::lock_guard<std::mutex> lock(gMemMutex);

      std::shared_ptr<struct flagcxP2pMrRecord> record =
          engineOwnsMr(engine, query.mrId) ? findMrRecord(query.mrId) : nullptr;
      if (record != nullptr &&
          flagcxP2pMrRecordValidate(record.get()) == flagcxSuccess) {
        const uint64_t end = query.addr + query.size;
        uint64_t cursor = query.addr;
        for (const flagcxP2pMrSegment &segment : record->segments) {
          const uint64_t segmentEnd = segment.base + segment.size;
          if (segmentEnd <= cursor)
            continue;
          if (segment.base > cursor || segment.base >= end)
            break;
          FlagcxP2pMemRegWire wire;
          if (!makeMemRegWire(record->id, segment, &wire))
            break;
          regions.push_back(wire);
          cursor = std::min<uint64_t>(end, segmentEnd);
          if (cursor == end) {
            reply.status = 0;
            break;
          }
        }
      }
    }
  } catch (...) {
    // No bytes have been sent. A negative reply keeps framing intact even
    // when allocating a multi-segment response fails.
    reply.status = -1;
  }

  if (reply.status != 0 || regions.empty() || regions.size() > 65536) {
    reply.status = -1;
    regions.clear();
  }
  reply.count = static_cast<uint32_t>(regions.size());
  if (!flagcxP2pControl::send(fd, &reply, sizeof(reply), engine->stopNotif))
    return false;
  return regions.empty() ||
         flagcxP2pControl::send(fd, regions.data(),
                                regions.size() * sizeof(regions[0]),
                                engine->stopNotif);
}

static void notifRemoveConnLocked(FlagcxP2pEngine *engine, int fd) {
  std::unordered_map<int, FlagcxP2pNotifConn>::iterator it =
      engine->notifPeers.find(fd);
  if (it == engine->notifPeers.end())
    return;
#if defined(__linux__)
  if (engine->notifEpollFd >= 0) {
    epoll_ctl(engine->notifEpollFd, EPOLL_CTL_DEL, fd, NULL);
  }
#endif
  ::close(fd);
  engine->notifPeers.erase(it);
}

static int notifParseMessages(FlagcxP2pEngine *engine,
                              FlagcxP2pNotifConn *conn) {
  while (conn->inBuf.size() >= sizeof(uint32_t)) {
    uint32_t magic = 0;
    memcpy(&magic, conn->inBuf.data(), sizeof(magic));
    if (magic == FLAGCX_P2P_NOTIF_MAGIC) {
      if (conn->inBuf.size() < sizeof(FlagcxP2pNotifWireMsg))
        break;
      FlagcxP2pNotifWireMsg wireMsg;
      memcpy(&wireMsg, conn->inBuf.data(), sizeof(wireMsg));
      conn->inBuf.erase(conn->inBuf.begin(),
                        conn->inBuf.begin() + sizeof(wireMsg));
      queueNotifMsg(wireMsg.payload);
      continue;
    }
    if (magic == FLAGCX_P2P_MR_QUERY_MAGIC) {
      if (conn->inBuf.size() < sizeof(FlagcxP2pMrQueryWire))
        break;
      FlagcxP2pMrQueryWire query;
      memcpy(&query, conn->inBuf.data(), sizeof(query));
      conn->inBuf.erase(conn->inBuf.begin(),
                        conn->inBuf.begin() + sizeof(query));
      if (!replyMrQuery(engine, conn->fd, query))
        return -1; // A partial reply cannot be followed by another frame.
      continue;
    }
    WARN("NET/P2P_ENGINE : invalid notification/control magic 0x%x", magic);
    return -1;
  }
  return 0;
}

static int notifRegisterConn(FlagcxP2pEngine *engine, int fd,
                             const union flagcxSocketAddress *addr) {
#if defined(__linux__)
  if (engine->notifEpollFd >= 0) {
    struct epoll_event event;
    memset(&event, 0, sizeof(event));
    event.data.fd = fd;
    event.events = EPOLLIN | EPOLLET;
#ifdef EPOLLRDHUP
    event.events |= EPOLLRDHUP;
#endif
    if (epoll_ctl(engine->notifEpollFd, EPOLL_CTL_ADD, fd, &event) != 0) {
      return -1;
    }
  }
#endif

  std::lock_guard<std::mutex> lock(engine->notifPeerMutex);
  FlagcxP2pNotifConn conn;
  memset(&conn.addr, 0, sizeof(conn.addr));
  conn.fd = fd;
  if (addr != NULL)
    conn.addr = *addr;
  try {
    engine->notifPeers.emplace(fd, std::move(conn));
  } catch (...) {
    // The caller closes fd, which also drops its epoll registration.
    return -1;
  }
  return 0;
}

static void notifAcceptLoop(FlagcxP2pEngine *engine) {
  while (!engine->stopNotif.load(std::memory_order_relaxed)) {
    union flagcxSocketAddress remoteAddr;
    socklen_t sockLen = sizeof(remoteAddr);
    int fd = -1;
    {
      std::lock_guard<std::mutex> listenLock(engine->notifListenMutex);
      if (!engine->notifListenActive)
        return;
      fd = accept(engine->notifListenSock.fd, &remoteAddr.sa, &sockLen);
    }
    if (fd < 0) {
      if (errno == EINTR)
        continue;
      if (errno == EAGAIN || errno == EWOULDBLOCK)
        break;
      return;
    }

    const int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (char *)&one, sizeof(one));

    uint64_t magic = 0;
    enum flagcxSocketType type = flagcxSocketTypeUnknown;
    /* accept() does not inherit O_NONBLOCK on Linux. Configure the accepted
       socket before reading its preface and use a bounded, stop-aware read so
       an incomplete peer cannot wedge notification progress or teardown. */
    if (setFdNonblocking(fd) != 0 ||
        !flagcxP2pControl::receive(fd, &magic, sizeof(magic),
                                   engine->stopNotif) ||
        !flagcxP2pControl::receive(fd, &type, sizeof(type),
                                   engine->stopNotif) ||
        magic != FLAGCX_SOCKET_MAGIC || type != flagcxSocketTypeProxy ||
        notifRegisterConn(engine, fd, &remoteAddr) != 0) {
      ::close(fd);
      continue;
    }
    const uint32_t ack = FLAGCX_P2P_NOTIF_ACK_MAGIC;
    if (!flagcxP2pControl::send(fd, &ack, sizeof(ack), engine->stopNotif)) {
      std::lock_guard<std::mutex> lock(engine->notifPeerMutex);
      notifRemoveConnLocked(engine, fd);
    }
  }
}

static void notifHandleRead(FlagcxP2pEngine *engine, int fd, bool hungUp) {
  std::lock_guard<std::mutex> lock(engine->notifPeerMutex);
  std::unordered_map<int, FlagcxP2pNotifConn>::iterator it =
      engine->notifPeers.find(fd);
  if (it == engine->notifPeers.end())
    return;

  char buf[4096];
  while (true) {
    const ssize_t ret = recv(fd, buf, sizeof(buf), 0);
    if (ret == 0) {
      notifRemoveConnLocked(engine, fd);
      return;
    }
    if (ret < 0) {
      if (errno == EINTR)
        continue;
      if (errno == EAGAIN || errno == EWOULDBLOCK)
        break;
      notifRemoveConnLocked(engine, fd);
      return;
    }

    try {
      it->second.inBuf.insert(it->second.inBuf.end(), buf, buf + ret);
      if (notifParseMessages(engine, &it->second) == 0)
        continue;
    } catch (...) {
      // Keep an allocation failure local to the peer that owns this frame.
    }
    notifRemoveConnLocked(engine, fd);
    return;
  }
  // FIN and readable data may be reported together. Drop only a trailing
  // partial frame after all complete messages have been delivered.
  if (hungUp)
    notifRemoveConnLocked(engine, fd);
}

#if defined(__linux__)
static void notifPollThreadFunc(FlagcxP2pEngine *engine) {
  if (engine == NULL || engine->notifEpollFd < 0)
    return;

  struct epoll_event events[1 + FLAGCX_P2P_MAX_NOTIF_PEERS];
  while (!engine->stopNotif.load(std::memory_order_relaxed)) {
    const int n = epoll_wait(engine->notifEpollFd, events,
                             1 + FLAGCX_P2P_MAX_NOTIF_PEERS, 100);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      break;
    }

    for (int i = 0; i < n; ++i) {
      const int fd = events[i].data.fd;
      bool isListener = false;
      {
        std::lock_guard<std::mutex> listenLock(engine->notifListenMutex);
        isListener =
            engine->notifListenActive && fd == engine->notifListenSock.fd;
      }
      if (isListener) {
        notifAcceptLoop(engine);
        continue;
      }

      const bool hungUp = events[i].events & (EPOLLERR | EPOLLHUP
#ifdef EPOLLRDHUP
                                              | EPOLLRDHUP
#endif
                                             );
      if (hungUp || (events[i].events & EPOLLIN))
        notifHandleRead(engine, fd, hungUp);
    }
  }
}
#else
static void notifPollThreadFunc(FlagcxP2pEngine *engine) {
  while (!engine->stopNotif.load(std::memory_order_relaxed)) {
    std::vector<struct pollfd> pfds;
    {
      std::lock_guard<std::mutex> listenLock(engine->notifListenMutex);
      if (engine->notifListenActive) {
        struct pollfd pfd;
        memset(&pfd, 0, sizeof(pfd));
        pfd.fd = engine->notifListenSock.fd;
        pfd.events = POLLIN;
        pfds.push_back(pfd);
      }
    }

    {
      std::lock_guard<std::mutex> lock(engine->notifPeerMutex);
      for (std::unordered_map<int, FlagcxP2pNotifConn>::const_iterator it =
               engine->notifPeers.begin();
           it != engine->notifPeers.end(); ++it) {
        struct pollfd pfd;
        memset(&pfd, 0, sizeof(pfd));
        pfd.fd = it->first;
        pfd.events = POLLIN;
        pfds.push_back(pfd);
      }
    }

    if (pfds.empty()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      continue;
    }

    int ret;
    do {
      ret = poll(pfds.data(), pfds.size(), 100);
    } while (ret < 0 && errno == EINTR);

    if (ret <= 0)
      continue;

    for (size_t i = 0; i < pfds.size(); ++i) {
      const bool hungUp = pfds[i].revents & (POLLERR | POLLHUP);
      if (!hungUp && !(pfds[i].revents & POLLIN))
        continue;
      bool isListener = false;
      {
        std::lock_guard<std::mutex> listenLock(engine->notifListenMutex);
        isListener = engine->notifListenActive &&
                     pfds[i].fd == engine->notifListenSock.fd;
      }
      if (isListener) {
        notifAcceptLoop(engine);
      } else {
        notifHandleRead(engine, pfds[i].fd, hungUp);
      }
    }
  }
}
#endif

// Keep the shorter control-frame limit without extending the handshake.
static int controlTimeoutMs(const bootstrapState *handshake) {
  return std::min(5000, bootstrapP2pRemainingMs(handshake));
}

static int connectNotifSocket(FlagcxP2pConn *conn,
                              const union flagcxSocketAddress *remoteAddr,
                              int notifPort, bool accepting,
                              const bootstrapState *handshake) {
  if (!conn || !conn->engine || !remoteAddr || notifPort <= 0)
    return -1;
  if (conn->notifSockConnected)
    return 0;

  // Only the inbound handshake holds the listener read lock. StopAccept
  // must not cancel outbound connections or established notification traffic.
  auto *engine = conn->engine;
  const std::atomic<bool> &stop =
      accepting ? engine->stopAccept : engine->stopNotif;
  if (stop.load(std::memory_order_acquire))
    return -1;

  auto &sock = conn->notifSock;
  auto fail = [&]() {
    flagcxSocketClose(&sock);
    return -1;
  };
  union flagcxSocketAddress notifAddr = *remoteAddr;
  socketAddrSetPort(&notifAddr, notifPort);
  if (flagcxSocketInit(
          &sock, &notifAddr, FLAGCX_SOCKET_MAGIC, flagcxSocketTypeProxy,
          accepting ? &engine->acceptAbortFlag : nullptr, 1) != flagcxSuccess)
    return fail();
  if (flagcxSocketConnect(&sock) != flagcxSuccess)
    return fail();

  int ready = 0;
  while (!ready) {
    if (!bootstrapP2pRemainingMs(handshake) ||
        stop.load(std::memory_order_acquire) ||
        flagcxSocketReady(&sock, &ready) != flagcxSuccess)
      return fail();
    if (!ready)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  uint32_t ack = 0;
  if (!flagcxP2pControl::receive(sock.fd, &ack, sizeof(ack), stop,
                                 controlTimeoutMs(handshake)) ||
      ack != FLAGCX_P2P_NOTIF_ACK_MAGIC)
    return fail();

  sock.abortFlag = nullptr;
  if (stop.load(std::memory_order_acquire))
    return fail();
  conn->notifSockConnected = true;
  return 0;
}

enum class LocalTransferOp { Read, Write, WriteVector };

// Vector callers validate lengths before passing their arrays. Asynchronous
// copies retain the MR pins and IPC mappings without borrowing these arrays.
static int startLocalTransfer(FlagcxP2pConn *conn, const FlagcxP2pMr *localMrs,
                              void *const *localVec, const size_t *sizeVec,
                              const FlagcxP2pRdmaDesc *descs, int numIovs,
                              uint64_t *transferId,
                              const std::vector<char *> &ipcBufs,
                              LocalTransferOp op) try {
  const bool isWrite = op != LocalTransferOp::Read;
  if (conn == NULL || conn->engine == NULL || transferId == NULL ||
      !conn->worker || !conn->worker->accepting() || numIovs <= 0)
    return -1;

  *transferId = 0;
  TRACE(FLAGCX_P2P,
        "P2P local transfer begin conn=%p engine=%p gpu=%d sameProcess=%d "
        "isLocal=%d isWrite=%d numIovs=%d",
        conn, conn->engine,
        conn->engine != NULL ? conn->engine->localGpuIdx : -1,
        (int)conn->sameProcess, (int)conn->isLocal, (int)isWrite, numIovs);

  std::vector<FlagcxP2pMemRegEntry> localEntries(numIovs);
  std::vector<FlagcxP2pMemRegEntry> remoteEntries(numIovs);
  std::vector<bool> haveRemoteEntry(numIovs, false);

  bool hasData = false;
  for (int i = 0; i < numIovs; ++i) {
    if (!findMemRegByMr(conn->engine, localMrs[i], &localEntries[i]) ||
        !memRegContains(localEntries[i],
                        reinterpret_cast<uintptr_t>(localVec[i]), sizeVec[i]) ||
        !remoteDescContains(descs[i], sizeVec[i]))
      return -1;
    hasData |= sizeVec[i] != 0;
  }

  if (conn->sameProcess && conn->peerEngine == NULL)
    return -1;
  // Match the network path after validating every IOV, before selecting
  // a device, opening IPC handles or allocating a transfer ID.
  if (op == LocalTransferOp::WriteVector && !hasData)
    return 0;

  if (conn->sameProcess) {
    for (int i = 0; i < numIovs; i++) {
      if (findMemRegForEngine(conn->peerEngine, descs[i].addr, sizeVec[i],
                              &remoteEntries[i], &descs[i]))
        haveRemoteEntry[i] = true;
      if (sizeVec[i] != 0 && !haveRemoteEntry[i])
        return -1;
    }
  }

  if (conn->engine->hostOnly) {
    // Check the entire batch before the first synchronous host copy.
    if (!conn->sameProcess)
      return -1;
    for (int i = 0; i < numIovs; ++i) {
      if (sizeVec[i] && (localEntries[i].ptrType != FLAGCX_PTR_HOST ||
                         remoteEntries[i].ptrType != FLAGCX_PTR_HOST))
        return -1;
    }
  }
  EngineDeviceScope device(conn->engine);
  if (device.result() != flagcxSuccess)
    return -1;

  FlagcxP2pXfer xfer;
  xfer.kind = FLAGCX_P2P_XFER_IPC;
  if (!conn->sameProcess)
    xfer.openedIpcPtrs.reserve(numIovs);
  for (int i = 0; i < numIovs; ++i) {
    xfer.mrPins.push_back(localEntries[i].record);
    if (haveRemoteEntry[i])
      xfer.mrPins.push_back(remoteEntries[i].record);
  }
  xfer.conn = conn;
  xfer.total = numIovs;
  xfer.stream = NULL;
  xfer.event = NULL;
  flagcxP2pIpcRollback<FlagcxP2pXfer> rollback(xfer, conn->engine->localGpuIdx,
                                               isWrite);
  uint64_t xferId = 0;
  if (submitIpcCopies(xfer, rollback, xferId, localEntries, remoteEntries,
                      haveRemoteEntry, localVec, sizeVec, descs, ipcBufs,
                      isWrite) != 0)
    return -1;
  if (!xfer.stream)
    return 0;

  const flagcxStream_t stream = xfer.stream;
  const flagcxEvent_t event = xfer.event;
  if (!registerP2pTransfer(conn, xferId, std::move(xfer)))
    return -1;
  rollback.published();
  *transferId = xferId;
  TRACE(FLAGCX_P2P,
        "P2P local transfer submitted conn=%p transferId=%llu stream=%p "
        "event=%p",
        conn, (unsigned long long)xferId, stream, event);
  return 0;
} catch (const std::exception &error) {
  WARN("P2P local transfer failed: %s", error.what());
  return -1;
} catch (...) {
  WARN("P2P local transfer failed with an unknown exception");
  return -1;
}

// A published copy keeps its ID and pins until the tail event or its private
// stream proves completion. Never block a worker shared with other engines.
static bool progressIpcTransfer(FlagcxP2pXferRecord &record,
                                flagcxP2pIpcWait *wait) {
  auto &xfer = record.xfer;
  // Nonblocking polls run exclusively on a dedicated progress worker.
  EngineDeviceScope device(xfer.conn->engine, wait != nullptr);
  const auto selected = device.result();
  if (selected != flagcxSuccess || !deviceAdaptor) {
    const auto error =
        selected != flagcxSuccess ? selected : flagcxInternalError;
    record.rememberError(error);
    // Selection may fail only on this thread. Another thread can still
    // confirm completion by querying the event, even without a sync hook.
    record.noteIpcPoll(error);
    if (wait) {
      wait->last = error;
      rememberIpcError(wait->first, error);
    }
    return false;
  }

  if (wait) {
    const bool retired = wait->progress(&xfer, true);
    record.rememberError(wait->first);
    if (!retired) {
      record.noteIpcPoll(wait->last);
      return false;
    }
  } else {
    flagcxResult_t error = flagcxSuccess;
    const auto status = queryIpcCompletion(&xfer, true, false, error);
    record.rememberError(error);
    // The retirement thread can retry a thread-local query failure even
    // when the adaptor has no blocking synchronization hook.
    record.noteIpcPoll(status);
    if (status != flagcxSuccess)
      return false;
  }
  record.rememberError(cleanupIpcXfer(&xfer));
  return true;
}

// Only the exclusive owner may advance or retire this record. Blocking
// callers can take over IPC records after a query failure.
static bool
progressP2pRecord(const std::shared_ptr<FlagcxP2pXferRecord> &record,
                  bool *madeProgress, flagcxP2pIpcWait *wait,
                  uint64_t pollEpoch = 0) {
  FlagcxP2pXfer &xfer = record->xfer;
  flagcxResult_t terminalResult = flagcxSuccess;
  bool terminal = false;
  if (xfer.kind == FLAGCX_P2P_XFER_IPC) {
    terminal = progressIpcTransfer(*record, wait);
  } else {
    auto *conn = xfer.conn;
    auto *worker = conn->worker;
    // A lone IBRC slice shares one soft deadline and poll count across
    // data and visibility. Never start a second spin window at a phase edge.
    using Clock = std::chrono::steady_clock;
    constexpr unsigned kMaxPollRounds = 32;
    constexpr unsigned kClockCheckInterval = 4;
    constexpr auto kPollWindow = std::chrono::microseconds(10);
    Clock::time_point deadline;
    unsigned polls = 0;
    const bool lone = pollEpoch && xfer.total == 1 && !conn->engine->isBarex &&
                      record->progressError.load() == flagcxSuccess;
    auto canContinue = [&](bool phaseChange = false) {
      if (!lone || polls >= kMaxPollRounds || !worker->accepting() ||
          conn->transfers.isDraining() ||
          conn->engine->transfers.isDraining() ||
          worker->enqueueEpoch.load(std::memory_order_acquire) != pollEpoch)
        return false;
      // Sample every four polls and before crossing a phase boundary.
      return (!phaseChange && (!polls || polls % kClockCheckInterval != 0)) ||
             Clock::now() < deadline;
    };
    if (xfer.netPhase == FLAGCX_P2P_DATA_PENDING) {
      auto &transfer = xfer.net->transfer;
      if (!worker->accepting() && transfer.terminalResult == flagcxSuccess)
        flagcxP2pTransferStopPosting(&transfer);
      const uint32_t submitted = transfer.submitted;
      const uint32_t completed = transfer.completed;
      struct flagcxP2pTransferStatus status = {};
      flagcxResult_t progress = flagcxP2pTransferProgress(&transfer, &status);
      // Keep ownership briefly for a lone, accepted IBRC request. A queued
      // post under backpressure must return to the normal scheduling loop.
      if (lone && (status.inFlight || xfer.singleFlush.data)) {
        // The first pass polled once only if this slice was already posted.
        polls = submitted;
        deadline = Clock::now() + kPollWindow;
        if (status.inFlight) {
          std::lock_guard<std::mutex> progressLock(conn->progressMutex);
          while (progress == flagcxSuccess && status.result == flagcxSuccess &&
                 status.inFlight && canContinue()) {
            ++polls;
            progress = flagcxP2pTransferRepollSingle(&transfer, &status,
                                                     flagcxP2pNetTestLocked);
          }
        }
      }
      *madeProgress =
          status.submitted != submitted || status.completed != completed;
#ifdef USE_ACCL_BAREX
      // A synchronous caller must be able to finish before Destroy. Both
      // Drain and Destroy allow retirement once submitters have published.
      if (conn->engine->isBarex && (status.inFlight || *madeProgress) &&
          (conn->transfers.isDraining() ||
           conn->engine->transfers.isDraining())) {
        std::lock_guard<std::mutex> lock(conn->progressMutex);
        flagcxBarexRuntimeProgressSendClose(conn->sendComm, *madeProgress);
      }
#endif
      if (!status.done) {
        // A provider may report a failure before relinquishing its request.
        record->rememberError(status.result != flagcxSuccess ? status.result
                                                             : progress);
      } else {
        terminalResult =
            status.result != flagcxSuccess ? status.result : progress;
        if (flagcxP2pTransferResetCompleted(&transfer) != flagcxSuccess) {
          xfer.net->cacheEligible = false;
          WARN("P2P shared transfer reset failed on worker");
        }
        if (terminalResult == flagcxSuccess && xfer.flushCount()) {
          xfer.netPhase = FLAGCX_P2P_FLUSH_POST_PENDING;
          *madeProgress = true;
          if (!canContinue(true))
            return false;
        } else {
          terminal = true;
        }
      }
    } else if (lone) {
      // A previous turn exhausted its budget or hit provider backpressure.
      deadline = Clock::now() + kPollWindow;
    }
    if (xfer.netPhase == FLAGCX_P2P_FLUSH_POST_PENDING) {
      const auto &target = xfer.singleFlush.data
                               ? xfer.singleFlush
                               : xfer.flushTargets[xfer.nextFlush];
      void *data = target.data;
      void *mhandle = target.mhandle;
      int size = 1;
      void *request = NULL;
      {
        std::lock_guard<std::mutex> progressLock(conn->progressMutex);
        try {
          terminalResult = conn->engine->adaptor->iflush(
              conn->recvComm, 1, &data, &size, &mhandle, &request);
        } catch (...) {
          // Never repost an accepted flush. An unpublished request on an
          // exceptional return needs a fence before its MR can be released.
          xfer.flushRequest = request;
          xfer.flushError = flagcxInternalError;
          xfer.netPhase = request ? FLAGCX_P2P_FLUSH_PENDING
                                  : FLAGCX_P2P_FLUSH_QUIESCE_PENDING;
          throw;
        }
      }
      if (terminalResult == flagcxInProgress && request == NULL)
        return false;
      if (terminalResult != flagcxSuccess &&
          terminalResult != flagcxInProgress) {
        terminal = true;
      } else if (request == NULL) {
        terminalResult = flagcxInternalError;
        terminal = true;
      } else {
        xfer.flushRequest = request;
        xfer.netPhase = FLAGCX_P2P_FLUSH_PENDING;
        *madeProgress = true;
        if (!canContinue(true))
          return false;
      }
    }
    if (xfer.netPhase == FLAGCX_P2P_FLUSH_PENDING) {
      int done = 0;
      {
        std::lock_guard<std::mutex> progressLock(conn->progressMutex);
        try {
          do {
            ++polls;
            terminalResult =
                conn->engine->adaptor->test(xfer.flushRequest, &done, NULL);
          } while (!done &&
                   (terminalResult == flagcxSuccess ||
                    terminalResult == flagcxInProgress) &&
                   canContinue());
        } catch (...) {
          // The provider may already have consumed the request.
          xfer.flushError = flagcxInternalError;
          xfer.netPhase = FLAGCX_P2P_FLUSH_QUIESCE_PENDING;
          throw;
        }
      }
      if (terminalResult == flagcxInProgress) {
        if (!done)
          return false;
        terminalResult = flagcxInternalError;
      }
      if (terminalResult != flagcxSuccess) {
        record->rememberError(terminalResult);
        xfer.flushError = terminalResult;
        xfer.netPhase = FLAGCX_P2P_FLUSH_QUIESCE_PENDING;
        *madeProgress = true;
      } else if (done) {
        xfer.flushRequest = NULL;
        if (++xfer.nextFlush == xfer.flushCount())
          terminal = true;
        else
          xfer.netPhase = FLAGCX_P2P_FLUSH_POST_PENDING;
        *madeProgress = true;
      }
    } else if (xfer.netPhase == FLAGCX_P2P_FLUSH_QUIESCE_PENDING) {
      // A failed CQE may leave other NICs' loopback READs outstanding. Do not
      // release their GPU MR until all receive-side flush QPs have stopped.
      flagcxResult_t quiesceResult = flagcxNotSupported;
      if (!conn->engine->isBarex) {
        std::lock_guard<std::mutex> progressLock(conn->progressMutex);
        quiesceResult = flagcxIbEngineQuiesceRecvFlush(conn->recvComm);
      }
      if (quiesceResult == flagcxSuccess) {
        terminalResult = xfer.flushError;
        terminal = true;
        *madeProgress = true;
      }
    }
  }

  if (terminal) {
    auto *conn = xfer.conn;
    auto *worker = conn->worker;
    record->rememberError(terminalResult);
    terminalResult = record->progressError.load();
    std::vector<FlagcxP2pFlushTarget>().swap(xfer.flushTargets);
    std::vector<void *>().swap(xfer.openedIpcPtrs);
    // Completion includes provider retirement when the caller already
    // released the final registration reference.
    xfer.singleMrPin.reset();
    std::vector<std::shared_ptr<void>>().swap(xfer.mrPins);
    {
      std::lock_guard<std::mutex> lock(worker->mutex);
      auto &active = worker->active;
      if (!active.empty() && active.back() == record) {
        active.pop_back();
      } else {
        const auto it = std::find(active.begin(), active.end(), record);
        if (it != active.end())
          active.erase(it);
      }
      if (xfer.net && xfer.net->cacheEligible &&
          terminalResult == flagcxSuccess && !conn->cachedNetTransfer &&
          worker->accepting() && !conn->transfers.isDraining() &&
          !conn->engine->transfers.isDraining()) {
        xfer.net->resetForReuse();
        conn->cachedNetTransfer = std::move(xfer.net);
      }
    }
    // Destroy uncached storage outside the worker lock before publishing done.
    xfer.net.reset();
    if (wait)
      (void)pthread_cond_signal(&worker->cond);
    if (terminalResult != flagcxSuccess)
      WARN("P2P shared transfer %llu completed with error %d",
           (unsigned long long)record->id, (int)terminalResult);
    bool notifyWaiters;
    {
      // Late waiters check done under the same lock before sleeping.
      std::lock_guard<std::mutex> waitLock(record->waitMutex);
      // Invalidate under the same lock as hint installation, before done.
      if (record->pendingWrite) {
        record->pendingWrite->retire(record->id);
        record->pendingWrite = nullptr;
      }
      notifyWaiters = record->waiters != 0;
      record->done.store(true, std::memory_order_release);
    }
    if (notifyWaiters)
      (void)pthread_cond_broadcast(&record->waitCond);
    *madeProgress = true;
  }
  return terminal;
}

static flagcxResult_t progressP2pWorker(void *opaque, bool stopping,
                                        bool *madeProgress, bool *outstanding) {
  FlagcxP2pWorkerState *worker = static_cast<FlagcxP2pWorkerState *>(opaque);
  *madeProgress = false;
  uint64_t pollEpoch = 0;
  std::shared_ptr<FlagcxP2pXferRecord> record;
  {
    std::unique_lock<std::mutex> lock(worker->mutex);
    record = worker->claimNext(pollEpoch);
    // A serial caller often submits again just after observing completion.
    // Spin once without contending for the queue lock. An active record
    // owned by a waiter or IPC retirement still needs the normal handoff.
    const bool spin = worker->recentlyCompleted && worker->active.empty() &&
                      !stopping && worker->accepting();
    worker->recentlyCompleted = false;
    if (spin) {
      const auto epoch = worker->enqueueEpoch.load(std::memory_order_acquire);
      lock.unlock();
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::microseconds(20);
      unsigned spins = 0;
      while (worker->enqueueEpoch.load(std::memory_order_acquire) == epoch) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        __asm__ __volatile__("yield");
#endif
        if ((++spins & 31) == 0 && std::chrono::steady_clock::now() >= deadline)
          break;
      }
      lock.lock();
      // Recheck under the lock. On timeout let the pool observe stop before
      // entering the condition wait on the next pass.
      record = worker->claimNext(pollEpoch);
    } else if (!record && (!stopping || !worker->active.empty())) {
      // Wait only if no transfer is pollable. Bound the wait so the pool
      // also observes stop requests that race with entering the wait.
      struct timespec deadline;
      clock_gettime(CLOCK_REALTIME, &deadline);
      deadline.tv_nsec += 10 * 1000 * 1000;
      if (deadline.tv_nsec >= 1000 * 1000 * 1000) {
        deadline.tv_nsec -= 1000 * 1000 * 1000;
        ++deadline.tv_sec;
      }
      worker->sleeping = true;
      (void)pthread_cond_timedwait(&worker->cond, worker->mutex.native_handle(),
                                   &deadline);
      worker->sleeping = false;
      record = worker->claimNext(pollEpoch);
    }
    *outstanding = !worker->active.empty();
  }
  if (!record)
    return flagcxSuccess;

  using Owner = FlagcxP2pXferRecord::Owner;
  const bool network = record->xfer.kind == FLAGCX_P2P_XFER_NET;
  try {
    if (progressP2pRecord(record, madeProgress, nullptr,
                          stopping ? 0 : pollEpoch)) {
      worker->recentlyCompleted = network;
      return flagcxSuccess;
    }
  } catch (...) {
    if (worker->accepting())
      throw; // The pool enters finishP2pWorker on this thread.
    // Another failing request must not abort recovery of its siblings.
    record->rememberError(flagcxInternalError);
  }
  if (!network) {
    std::lock_guard<std::mutex> lock(record->waitMutex);
    if (record->ipcQueryErrors >= flagcxP2pIpcWait::queryErrorLimit &&
        record->xfer.conn->engine->ipcRetirement.submit(record)) {
      *madeProgress = true;
      return flagcxSuccess;
    }
    record->owner = Owner::idle;
    if (record->progressError.load() != flagcxSuccess)
      (void)pthread_cond_broadcast(&record->waitCond);
  }
  return flagcxSuccess;
}

// The pool invokes this on the original thread even if progressOnce threw.
// Close admission before publishing the error. Keep servicing every accepted
// request, including those with no blocking waiter. Waiting on just one can
// strand a flush behind another record holding the last receive credit.
static void finishP2pWorker(void *opaque) {
  auto *worker = static_cast<FlagcxP2pWorkerState *>(opaque);
  using State = FlagcxP2pWorkerState::State;
  using Owner = FlagcxP2pXferRecord::Owner;
  {
    std::lock_guard<std::mutex> lock(worker->mutex);
    if (worker->active.empty()) {
      worker->state.store(State::stopped);
      return;
    }
    worker->state.store(State::recovering);
    WARN("P2P worker recovering %zu active transfers", worker->active.size());
    for (const auto &record : worker->active) {
      std::lock_guard<std::mutex> waitLock(record->waitMutex);
      record->rememberError(flagcxInternalError);
      if (record->owner == Owner::worker)
        record->owner = Owner::idle;
      (void)pthread_cond_broadcast(&record->waitCond);
    }
  }

  bool outstanding = true;
  while (outstanding) {
    bool advanced = false;
    progressP2pWorker(worker, true, &advanced, &outstanding);
    if (outstanding && !advanced)
      std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  worker->state.store(State::stopped);
}

// ============================================================================
// Bootstrap P2P helpers for ctrl meta + desc table exchange
// ============================================================================

static flagcxResult_t bootstrapExchangeCtrlMeta(struct bootstrapState *bsState,
                                                FlagcxP2pConn *conn,
                                                FlagcxP2pCtrlMeta *localMeta,
                                                FlagcxP2pCtrlMeta *remoteMeta) {
  localMeta->flags |= FLAGCX_P2P_CTRL_FLAG_EMBEDDED_MR_ID;
  FLAGCXCHECK(bootstrapExchange(bsState, 0, 1, localMeta, sizeof(*localMeta),
                                remoteMeta, sizeof(*remoteMeta)));
  conn->peerSendsEmbeddedMrId =
      (remoteMeta->flags & FLAGCX_P2P_CTRL_FLAG_EMBEDDED_MR_ID) != 0;
  return flagcxSuccess;
}

static flagcxP2pControl::ProtocolTransport
p2pProtocolTransport(const FlagcxP2pEngine *engine) {
  return engine != NULL && engine->isBarex ? flagcxP2pControl::kProtocolBarex
                                           : flagcxP2pControl::kProtocolIbrc;
}

static bool exchangeP2pProtocol(struct bootstrapState *bsState,
                                const FlagcxP2pEngine *engine) {
  flagcxP2pControl::ProtocolHello local = flagcxP2pControl::protocolHello(
      flagcxP2pControl::kProtocolShared, p2pProtocolTransport(engine));
  flagcxP2pControl::ProtocolHello remote = {};
  if (bootstrapExchange(bsState, 0, flagcxP2pControl::kProtocolTag, &local,
                        sizeof(local), &remote,
                        sizeof(remote)) != flagcxSuccess)
    return false;
  if (!flagcxP2pControl::protocolCompatible(local, remote)) {
    WARN("NET/P2P_ENGINE : incompatible peer protocol impl=%u transport=%u "
         "version=%u",
         unsigned(remote.implementation), unsigned(remote.transport),
         unsigned(remote.version));
    return false;
  }
  return true;
}

static bool acceptP2pProtocol(struct bootstrapState *bsState,
                              const int header[2],
                              const std::atomic<bool> &stop,
                              const FlagcxP2pEngine *engine) {
  if (header[0] != flagcxP2pControl::kProtocolTag ||
      header[1] != sizeof(flagcxP2pControl::ProtocolHello))
    return false;
  flagcxP2pControl::ProtocolHello remote = {};
  if (!flagcxP2pControl::receive(bsState->p2p->sock.fd, &remote, sizeof(remote),
                                 stop, controlTimeoutMs(bsState)))
    return false;
  flagcxP2pControl::ProtocolHello local = flagcxP2pControl::protocolHello(
      flagcxP2pControl::kProtocolShared, p2pProtocolTransport(engine));
  if (bootstrapSend(bsState, 0, flagcxP2pControl::kProtocolTag, &local,
                    sizeof(local)) != flagcxSuccess)
    return false;
  return flagcxP2pControl::protocolCompatible(local, remote);
}

// Both v5 roles exchange a full listen frame, including the zero padding
// used by peers that predate IB geometry negotiation.
static flagcxResult_t exchangeP2pListenHandles(bootstrapState *state,
                                               void *local, void *remote) {
  constexpr int tag = 4;
  constexpr int size = FLAGCX_NET_HANDLE_MAXSIZE;
  if (state->p2p->isConnector)
    FLAGCXCHECK(bootstrapSend(state, 0, tag, local, size));
  FLAGCXCHECK(bootstrapP2pRecvExact(state, tag, remote, size));
  if (!state->p2p->isConnector)
    FLAGCXCHECK(bootstrapSend(state, 0, tag, local, size));
  return flagcxSuccess;
}

static bool makeMemRegWire(FlagcxP2pMr mrId,
                           const struct flagcxP2pMrSegment &segment,
                           FlagcxP2pMemRegWire *wire) {
  if (wire == NULL || mrId == 0 || segment.keys.nKeys == 0 ||
      segment.keys.nKeys > FLAGCX_NET_MAX_MR_KEYS)
    return false;
  memset(wire, 0, sizeof(*wire));
  wire->baseAddr = segment.base;
  wire->size = segment.size;
  wire->mrId = mrId;
  wire->nKeys = segment.keys.nKeys;
  memcpy(wire->rkeys, segment.keys.rkeys,
         segment.keys.nKeys * sizeof(uint32_t));
  return true;
}

static bool decodeRemoteRegion(const FlagcxP2pMemRegWire &wire,
                               flagcxP2pRemoteRegion *region) {
  if (region == NULL || wire.mrId == 0 || wire.nKeys == 0 ||
      wire.nKeys > FLAGCX_NET_MAX_MR_KEYS || wire.size == 0 ||
      wire.baseAddr > UINT64_MAX - wire.size)
    return false;
  memset(region, 0, sizeof(*region));
  region->baseAddr = wire.baseAddr;
  region->size = wire.size;
  region->mrId = wire.mrId;
  region->info.nKeys = wire.nKeys;
  memcpy(region->info.rkeys, wire.rkeys, wire.nKeys * sizeof(uint32_t));
  return true;
}

static bool hasUsableRemoteKey(const struct flagcxNetMrInfo &info) {
  for (uint32_t key = 0; key < info.nKeys; ++key) {
    if (info.rkeys[key] != 0)
      return true;
  }
  return false;
}

enum class RemoteMrQueryResult { Found, NotFound, Error };

// Caller holds notifMutex across the exchange. Always ask the peer, even
// when revalidating a generation that is still present in the local cache.
static RemoteMrQueryResult
queryRemoteRangeLocked(FlagcxP2pConn *conn, uint64_t addr, uint64_t size,
                       uint64_t mrId,
                       std::vector<flagcxP2pRemoteRegion> &regions) {
  auto failControlExchange = [&]() {
    flagcxSocketClose(&conn->notifSock);
    conn->notifSockConnected = false;
    return RemoteMrQueryResult::Error;
  };

  FlagcxP2pMrQueryWire query = {};
  query.magic = FLAGCX_P2P_MR_QUERY_MAGIC;
  query.addr = addr;
  query.size = size;
  query.mrId = mrId;
  if (!flagcxP2pControl::send(conn->notifSock.fd, &query, sizeof(query),
                              conn->engine->stopNotif))
    return failControlExchange();

  FlagcxP2pMrReplyWire reply = {};
  if (!flagcxP2pControl::receive(conn->notifSock.fd, &reply, sizeof(reply),
                                 conn->engine->stopNotif) ||
      reply.magic != FLAGCX_P2P_MR_REPLY_MAGIC || reply.reserved != 0 ||
      reply.count > 65536)
    return failControlExchange();
  // A well-formed negative reply means that the requested MR/range is no
  // longer published. It rejects this descriptor, but does not corrupt the
  // shared notification/control stream used by later descriptors.
  if (reply.status != 0) {
    if (reply.count != 0)
      return failControlExchange();
    return RemoteMrQueryResult::NotFound;
  }
  if (reply.count == 0)
    return failControlExchange();

  std::vector<FlagcxP2pMemRegWire> wireRegions;
  try {
    wireRegions.resize(reply.count);
    regions.clear();
    regions.reserve(reply.count);
  } catch (const std::bad_alloc &) {
    // The unread body would be mistaken for the next reply header.
    return failControlExchange();
  }
  if (!flagcxP2pControl::receive(conn->notifSock.fd, wireRegions.data(),
                                 wireRegions.size() * sizeof(wireRegions[0]),
                                 conn->engine->stopNotif))
    return failControlExchange();

  for (const FlagcxP2pMemRegWire &wire : wireRegions) {
    flagcxP2pRemoteRegion region;
    if (wire.mrId != mrId || !decodeRemoteRegion(wire, &region))
      return failControlExchange();
    // BAREX keys are indexed by physical NIC id. ACCL_USE_NICS may therefore
    // leave holes in an otherwise valid table; the selected channel validates
    // its own peer-NIC key before posting.
    if (!hasUsableRemoteKey(region.info))
      return failControlExchange();
    regions.push_back(region);
  }
  flagcxP2pIndexRemoteRegions(regions);
  if (!flagcxP2pFindRemoteRange(regions, addr, size, mrId))
    return failControlExchange();

  return RemoteMrQueryResult::Found;
}

static bool refreshRemoteRange(FlagcxP2pConn *conn,
                               const FlagcxP2pRdmaDesc &desc) {
  if (!conn || (desc.rid != kCachedRkeysRid && desc.rid != kEmbeddedRkeysRid) ||
      !desc.idx || !desc.size)
    return false;
  if (conn->sameProcess)
    return false;

  std::lock_guard<std::mutex> controlLock(conn->notifMutex);
  {
    std::lock_guard<std::mutex> lock(conn->remoteMrMutex);
    if (flagcxP2pFindRemoteRange(conn->remoteRegions, desc.addr, desc.size,
                                 desc.idx))
      return true;
  }
  if (!conn->notifSockConnected)
    return false;

  std::vector<flagcxP2pRemoteRegion> regions;
  if (queryRemoteRangeLocked(conn, desc.addr, desc.size, desc.idx, regions) !=
      RemoteMrQueryResult::Found)
    return false;

  const uint64_t first = regions.front().baseAddr;
  const uint64_t last = regions.back().baseAddr + regions.back().size;
  auto overlaps = [first, last](const flagcxP2pRemoteRegion &region) {
    return region.baseAddr < last && first < region.baseAddr + region.size;
  };

  // Registrations can be nested. An MR ID identifies an immutable segment
  // table, so one overlapping segment suffices to check each older ID.
  auto &cached = conn->remoteRegions;
  std::unique_lock<std::mutex> lock(conn->remoteMrMutex);
  cached.reserve(cached.size() + regions.size());
  std::unordered_map<uint64_t, flagcxP2pRemoteRegion> conflicts;
  for (const auto &region : cached)
    if (region.mrId != desc.idx && overlaps(region))
      conflicts.insert({region.mrId, region});

  bool success = true;
  if (!conflicts.empty()) {
    // notifMutex serializes cache writers. Allow unrelated cache hits while
    // waiting for the peer, then publish all changes under remoteMrMutex.
    lock.unlock();
    std::vector<flagcxP2pRemoteRegion> verified;
    for (auto it = conflicts.begin(); it != conflicts.end();) {
      const auto &old = it->second;
      const auto result = queryRemoteRangeLocked(conn, old.baseAddr, old.size,
                                                 old.mrId, verified);
      if (result == RemoteMrQueryResult::NotFound) {
        ++it;
        continue;
      }
      if (result == RemoteMrQueryResult::Error || verified.size() != 1 ||
          verified.front().baseAddr != old.baseAddr ||
          verified.front().size != old.size ||
          !flagcxP2pSameRemoteKeys(verified.front().info, old.info)) {
        // Discard unconfirmed IDs and fail this transfer on a broken probe.
        success = false;
        break;
      }
      it = conflicts.erase(it);
    }
    lock.lock();
  }

  cached.erase(std::remove_if(cached.begin(), cached.end(),
                              [&](const flagcxP2pRemoteRegion &region) {
                                if (region.mrId == desc.idx)
                                  return success && overlaps(region);
                                return conflicts.count(region.mrId) != 0;
                              }),
               cached.end());
  if (success)
    cached.insert(cached.end(), regions.begin(), regions.end());
  flagcxP2pIndexRemoteRegions(cached);
  return success;
}

static int bootstrapExchangeDescTable(struct bootstrapState *bsState,
                                      FlagcxP2pConn *conn) try {
  if (bsState == NULL || conn == NULL || conn->sendComm == NULL)
    return -1;

  std::vector<FlagcxP2pMemRegWire> localTable;
  if (!flagcxParamMrSortedLookup()) {
    /* Legacy: iterate hash map */
    std::lock_guard<std::mutex> lock(gMemMutex);
    localTable.reserve(gMemRegInfo.size());
    for (auto it = gMemRegInfo.begin(); it != gMemRegInfo.end(); ++it) {
      if (it->second.record == nullptr ||
          !engineOwnsMr(conn->engine, it->second.mrId))
        continue;
      for (const auto &segment : it->second.record->segments) {
        FlagcxP2pMemRegWire w;
        if (makeMemRegWire(it->second.record->id, segment, &w))
          localTable.push_back(w);
      }
    }
  } else {
    flagcxMrRegistryReadGuard guard(flagcxGlobalMrRegistry);
    if (!guard.locked())
      return -1;
    int count = flagcxMrRegistryCount(flagcxGlobalMrRegistry);
    if (count > 0) {
      struct flagcxMrEntry *entries =
          flagcxMrRegistryEntries(flagcxGlobalMrRegistry);
      localTable.reserve(count);
      for (int i = 0; i < count; i++) {
        if (!(entries[i].ownerMask & FLAGCX_MR_OWNER_P2P) ||
            entries[i].p2p == NULL ||
            !engineOwnsMr(conn->engine, entries[i].p2p->mrId))
          continue;
        std::shared_ptr<struct flagcxP2pMrRecord> record =
            findMrRecord(entries[i].p2p->mrId);
        if (record == nullptr)
          continue;
        for (const auto &segment : record->segments) {
          FlagcxP2pMemRegWire w;
          if (makeMemRegWire(record->id, segment, &w))
            localTable.push_back(w);
        }
      }
    }
  }

  uint32_t localCount = static_cast<uint32_t>(localTable.size());
  uint32_t remoteCount = 0;
  if (bootstrapExchange(bsState, 0, 2, &localCount, sizeof(localCount),
                        &remoteCount, sizeof(remoteCount)) != flagcxSuccess)
    return -1;

  // Sanity check: reject absurdly large counts to prevent OOM or overflow
  const uint32_t MAX_REMOTE_REGIONS = 65536;
  if (remoteCount > MAX_REMOTE_REGIONS) {
    WARN("bootstrapExchangeDescTable: remote count %u exceeds limit %u",
         remoteCount, MAX_REMOTE_REGIONS);
    return -1;
  }

  std::vector<FlagcxP2pMemRegWire> remoteTable(remoteCount);
  if (bootstrapExchange(
          bsState, 0, 3, localTable.data(),
          static_cast<int>(localCount * sizeof(FlagcxP2pMemRegWire)),
          remoteTable.data(),
          static_cast<int>(remoteCount * sizeof(FlagcxP2pMemRegWire))) !=
      flagcxSuccess)
    return -1;

  std::lock_guard<std::mutex> remoteLock(conn->remoteMrMutex);
  conn->remoteRegions.clear();
  conn->remoteRegions.reserve(remoteCount);
  for (uint32_t i = 0; i < remoteCount; i++) {
    flagcxP2pRemoteRegion r;
    if (!decodeRemoteRegion(remoteTable[i], &r))
      return -1;
    conn->remoteRegions.push_back(r);
  }
  flagcxP2pIndexRemoteRegions(conn->remoteRegions);
  return 0;
} catch (const std::exception &error) {
  WARN("P2P allocation or setup failure: %s", error.what());
  return -1;
}

class FlagcxP2pConnectionConfigScope {
public:
  explicit FlagcxP2pConnectionConfigScope(FlagcxP2pEngine *engine)
      : isBarex_(engine != NULL && engine->isBarex),
        result_(flagcxInvalidArgument), active_(false) {
    if (engine == NULL)
      return;
    const FlagcxP2pGlobalConfig &config = flagcxP2pGlobalConfig();
    if (isBarex_) {
#ifdef USE_ACCL_BAREX
      const struct flagcxBarexRuntimeConnectionConfig barexConfig = {
          static_cast<uint32_t>(config.qpsPerConn)};
      result_ = flagcxBarexRuntimeSetConnectionConfig(&barexConfig);
#else
      result_ = flagcxNotSupported;
#endif
    } else {
      const struct flagcxIbEngineConnectionConfig ibConfig = {
          getenv("FLAGCX_IB_QPS_PER_CONNECTION") == NULL
              ? config.qpsPerConn
              : FLAGCX_IB_ENGINE_CONFIG_INHERIT,
          getenv("FLAGCX_IB_GID_INDEX") == NULL
              ? config.gidIndex
              : FLAGCX_IB_ENGINE_CONFIG_INHERIT,
          config.mtuLength,
          getenv("FLAGCX_IB_TC") == NULL ? config.ibTrafficClass
                                         : FLAGCX_IB_ENGINE_CONFIG_INHERIT,
          getenv("FLAGCX_IB_RETRY_CNT") == NULL
              ? config.retryCnt
              : FLAGCX_IB_ENGINE_CONFIG_INHERIT};
      result_ = flagcxIbEngineSetConnectionConfig(&ibConfig);
    }
    active_ = result_ == flagcxSuccess;
  }

  ~FlagcxP2pConnectionConfigScope() {
    if (!active_)
      return;
    if (isBarex_) {
#ifdef USE_ACCL_BAREX
      flagcxBarexRuntimeClearConnectionConfig();
#endif
    } else {
      flagcxIbEngineClearConnectionConfig();
    }
  }

  flagcxResult_t result() const { return result_; }

private:
  bool isBarex_;
  flagcxResult_t result_;
  bool active_;
};

static void retryDeferredCloses();

FlagcxP2pEngine *flagcxP2pEngineCreate() try {
  retryDeferredCloses();
  // Both transport names select the BAREX adaptor in a shared build.
  const char *transport = flagcxGetEnv("FLAGCX_P2P_TRANSPORT");
  const bool useBarex =
      transport != NULL && (strcasecmp(transport, "accl") == 0 ||
                            strcasecmp(transport, "barex") == 0);
  if (useBarex) {
#ifdef USE_ACCL_BAREX
#else
    WARN("FLAGCX_P2P_TRANSPORT=accl but FlagCX was built without "
         "USE_ACCL_BAREX=1");
    return NULL;
#endif
  }

  std::unique_ptr<FlagcxP2pEngine> initial(new FlagcxP2pEngine);
  auto *engine = initial.get();
  const auto &config = flagcxP2pGlobalConfig();
  engine->runtimeSliceConfig.store(
      flagcxP2pControl::pack(config.sliceSize, config.fragmentLimit),
      std::memory_order_relaxed);
  engine->isBarex = useBarex;
#ifdef USE_ACCL_BAREX
  engine->adaptor = useBarex ? &flagcxNetBarex : &flagcxNetIb;
#else
  engine->adaptor = &flagcxNetIb;
#endif
  engine->topoMgr = NULL;
  engine->nDevs = 0;
  engine->notifListenActive = false;
  engine->notifListenPort = 0;
#if defined(__linux__)
  engine->notifEpollFd = -1;
#endif
  engine->stopNotif = false;
  engine->stopRpcServer = false;
  engine->bsListenState = NULL;
  engine->bsListenPort = 0;
  engine->stopAccept = false;
  engine->acceptAbortFlag = 0;
  memset(engine->listeners, 0, sizeof(engine->listeners));
  memset(&engine->notifListenSock, 0, sizeof(engine->notifListenSock));
  engine->notifListenSock.fd = -1;
  engine->notifListenSock.acceptFd = -1;

  if (engine->adaptor->init() != flagcxSuccess ||
      bootstrapNetInit() != flagcxSuccess || !engine->adaptor->devices ||
      engine->adaptor->devices(&engine->nDevs) != flagcxSuccess ||
      engine->nDevs <= 0 || engine->nDevs > MAX_IB_VDEVS)
    return nullptr;

  bool unavailable = false;
  const auto topoResult =
      flagcxP2pTopoInit(engine->adaptor, &engine->topoMgr, &unavailable);
  std::unique_ptr<flagcxP2pTopoManager, decltype(&flagcxP2pTopoDestroy)>
      topology(engine->topoMgr, flagcxP2pTopoDestroy);
  if (topoResult != flagcxSuccess &&
      (topoResult != flagcxNotSupported || !unavailable)) {
    WARN("P2P Engine: topology initialization failed (%d)", topoResult);
    return nullptr;
  }
  if (!initEngineDevice(engine)) {
    WARN("P2P Engine: failed to determine local GPU");
    return nullptr;
  }

  // Listener handles advertise the connection geometry. Use the same scoped
  // configuration mechanism here and around connect/accept so both peers
  // negotiate identical QP/channel counts.
  FlagcxP2pConnectionConfigScope connectionConfig(engine);
  if (connectionConfig.result() != flagcxSuccess)
    return nullptr;

  // Before this point no listener or global registry reference is owned.
  // From here on use normal teardown even when a provider throws.
  if (flagcxParamMrSortedLookup() &&
      flagcxMrRegistryGlobalInit() != flagcxSuccess)
    return nullptr;
  topology.release();
  std::unique_ptr<FlagcxP2pEngine, decltype(&flagcxP2pEngineDestroy)> owner(
      initial.release(), flagcxP2pEngineDestroy);
  for (int d = 0; d < engine->nDevs; d++) {
    if (engine->adaptor->listen(d, engine->listeners[d].handle,
                                &engine->listeners[d].listenComm) !=
        flagcxSuccess) {
      engine->listeners[d].listenComm = NULL;
    }
  }
  engine->registrationNetDev = chooseEngineNetDev(engine);
  if (engine->registrationNetDev < 0) {
    WARN("NET/%s_P2P : no data listener could be initialized",
         engine->adaptor->name);
    return NULL;
  }

  union flagcxSocketAddress notifAddr =
      engine->isBarex ? *bootstrapGetNetIfAddr() : flagcxIbIfAddr;
  socketAddrSetPort(&notifAddr, 0);
  flagcxResult_t notifRes =
      flagcxSocketInit(&engine->notifListenSock, &notifAddr,
                       FLAGCX_SOCKET_MAGIC, flagcxSocketTypeProxy, NULL, 1);
  if (notifRes == flagcxSuccess) {
    notifRes = flagcxSocketListen(&engine->notifListenSock);
  }
  if (notifRes == flagcxSuccess) {
    union flagcxSocketAddress boundAddr;
    engine->notifListenActive = true;
    if (flagcxSocketGetAddr(&engine->notifListenSock, &boundAddr) !=
        flagcxSuccess) {
      return nullptr;
    }
    engine->notifListenPort = socketAddrPort(&boundAddr);
#if defined(__linux__)
    engine->notifEpollFd = epoll_create1(0);
    if (engine->notifEpollFd < 0) {
      flagcxSocketClose(&engine->notifListenSock);
      engine->notifListenActive = false;
      engine->notifListenPort = 0;
    } else {
      struct epoll_event event;
      memset(&event, 0, sizeof(event));
      event.data.fd = engine->notifListenSock.fd;
      event.events = EPOLLIN | EPOLLET;
      if (epoll_ctl(engine->notifEpollFd, EPOLL_CTL_ADD,
                    engine->notifListenSock.fd, &event) != 0) {
        ::close(engine->notifEpollFd);
        engine->notifEpollFd = -1;
        flagcxSocketClose(&engine->notifListenSock);
        engine->notifListenActive = false;
        engine->notifListenPort = 0;
      }
    }
#endif
  }

  if (!engine->notifListenActive || engine->notifListenPort <= 0) {
    if (engine->notifListenSock.fd >= 0)
      flagcxSocketClose(&engine->notifListenSock);
    WARN("NET/%s_P2P : notification listener initialization failed",
         engine->adaptor->name);
    return NULL;
  }
  // Publish no background work before all listeners are usable.
  char bsListenHandle[FLAGCX_NET_HANDLE_MAXSIZE] = {};
  union flagcxSocketAddress bsAddr;
  auto result =
      bootstrapP2pListen(FLAGCX_SOCKET_MAGIC, &engine->acceptAbortFlag,
                         bsListenHandle, &engine->bsListenState);
  auto *state = engine->bsListenState;
  if (result != flagcxSuccess || !state || !state->p2p ||
      flagcxSocketGetAddr(&state->p2p->sock, &bsAddr) != flagcxSuccess ||
      (engine->bsListenPort = socketAddrPort(&bsAddr)) <= 0) {
    WARN("P2P bootstrap listener initialization failed");
    return nullptr;
  }

  try {
    engine->notifThread = std::thread(notifPollThreadFunc, engine);
  } catch (const std::exception &e) {
    WARN("P2P notification thread creation failed: %s", e.what());
    return nullptr;
  }

  return owner.release();
} catch (...) {
  WARN("P2P Engine: exception during initialization");
  return nullptr;
}

static void drainEngineTransfers(FlagcxP2pEngine *engine);

// Closing admission comes before inspecting the map. An earlier call either
// still counts as a submitter, or has published its ID (or rolled back).
// Drain never progresses requests. Leave completed results for Test and
// synchronous callers, including failures that Drain must not consume.
static flagcxResult_t tryDrainSharedTransfers(FlagcxP2pEngine *engine,
                                              FlagcxP2pConn *conn) {
  auto &activity = conn ? conn->transfers : engine->transfers;
  bool rollbackFailed = false;
  bool pending = !activity.tryClose(&rollbackFailed);
  if (rollbackFailed)
    return flagcxUnhandledDeviceError;
  std::lock_guard<std::mutex> lock(gXferMutex);
  for (const auto &entry : gXferMap) {
    const auto &record = *entry.second;
    const auto *owner = record.xfer.conn;
    if (conn ? owner != conn : owner->engine != engine)
      continue;
    if (record.done.load(std::memory_order_acquire))
      continue;
    const auto error = record.progressError.load(std::memory_order_acquire);
    // Admission is already closed. Only the legacy Drain stub can report
    // unsupported operation. Keep the original progress error for Test.
    if (error == flagcxNotSupported)
      return flagcxUnhandledDeviceError;
    if (error != flagcxSuccess)
      return error;
    pending = true;
  }
  return pending ? flagcxInProgress : flagcxSuccess;
}

flagcxResult_t flagcxP2pEngineDrain(FlagcxP2pEngine *engine) {
  return engine ? tryDrainSharedTransfers(engine, nullptr)
                : flagcxInvalidArgument;
}

flagcxResult_t flagcxP2pEngineConnDrain(FlagcxP2pConn *conn) {
  return conn ? tryDrainSharedTransfers(conn->engine, conn)
              : flagcxInvalidArgument;
}

void flagcxP2pEngineDestroy(FlagcxP2pEngine *engine) try {
  if (engine == NULL)
    return;

  EngineDeviceScope device(engine);
  if (device.result() != flagcxSuccess)
    WARN("P2P: failed to select device %d during teardown (%d)",
         engine->localGpuIdx, device.result());
  engine->transfers.close();
  flagcxP2pEngineStopAccept(engine);
  // StopAccept only prevents new data/RPC sessions. Established connections
  // continue to use accepted notification/control sockets for messages and
  // dynamic MR refresh, so stop that plane only during full destruction.
  engine->stopNotif.store(true, std::memory_order_release);
  {
    std::lock_guard<std::mutex> listenLock(engine->notifListenMutex);
    if (engine->notifListenActive) {
      flagcxSocketClose(&engine->notifListenSock);
      engine->notifListenActive = false;
    }
  }
  if (engine->notifThread.joinable())
    engine->notifThread.join();

  if (engine->bsListenState) {
    bootstrapClose(engine->bsListenState);
    engine->bsListenState = NULL;
  }

  {
    std::lock_guard<std::mutex> lock(engine->notifPeerMutex);
    for (std::unordered_map<int, FlagcxP2pNotifConn>::iterator it =
             engine->notifPeers.begin();
         it != engine->notifPeers.end(); ++it) {
      ::close(it->second.fd);
    }
    engine->notifPeers.clear();
  }
#if defined(__linux__)
  if (engine->notifEpollFd >= 0) {
    ::close(engine->notifEpollFd);
    engine->notifEpollFd = -1;
  }
#endif

  for (int d = 0; d < engine->nDevs; d++) {
    if (engine->listeners[d].listenComm) {
      engine->adaptor->closeListen(engine->listeners[d].listenComm);
      engine->listeners[d].listenComm = NULL;
    }
  }

  {
    std::lock_guard<std::mutex> lock(engine->sessionMutex);
    for (std::unordered_map<std::string, FlagcxP2pConn *>::iterator it =
             engine->sessionConns.begin();
         it != engine->sessionConns.end(); ++it) {
      flagcxP2pEngineConnDestroy(it->second);
    }
    engine->sessionConns.clear();
  }
  {
    std::lock_guard<std::mutex> lock(engine->acceptedMutex);
    for (size_t i = 0; i < engine->acceptedConns.size(); i++) {
      flagcxP2pEngineConnDestroy(engine->acceptedConns[i]);
    }
    engine->acceptedConns.clear();
  }

  // Direct connections are not necessarily present in either connection
  // cache. Retire only this Engine's requests; process-global bookkeeping may
  // still contain live transfers owned by another Engine instance.
  drainEngineTransfers(engine);
  engine->ipcRetirement.stop();
  retryDeferredCloses();

  flagcxP2pMrRef owned[32];
  while (size_t n = engineOwnedMrs(engine, owned, 32)) {
    for (size_t i = 0; i < n; ++i)
      for (size_t ref = 0; ref < owned[i].count; ++ref)
        flagcxP2pEngineMrDestroy(engine, owned[i].id);
    if (engineOwnsMr(engine, owned[0].id)) {
      WARN("P2P: cannot retire Engine with a live MR");
      return;
    }
  }

  /* Release P2P engine's refcount on the global MR registry */
  if (flagcxParamMrSortedLookup()) {
    flagcxMrRegistryGlobalRelease();
  }

  if (engine->topoMgr) {
    flagcxP2pTopoDestroy(engine->topoMgr);
  }

  if (engine->isBarex) {
#ifdef USE_ACCL_BAREX
    (void)flagcxBarexRuntimeDrainDeferredMrs();
#endif
  } else {
    (void)flagcxIbEngineDrainDeferredMrs();
  }

  delete engine;
} catch (...) {
  // Also used as the construction rollback deleter and by the C RPC API.
  WARN("P2P Engine: unexpected exception during teardown");
}

void flagcxP2pEngineStopAccept(FlagcxP2pEngine *engine) {
  if (engine == NULL)
    return;

  engine->stopAccept.store(true, std::memory_order_release);
  engine->stopRpcServer.store(true, std::memory_order_release);
  __atomic_store_n(&engine->acceptAbortFlag, 1, __ATOMIC_RELEASE);

  // Outbound handshakes on both transports need the peer to connect back
  // to our notification port. EngineDestroy closes that listener.
  {
    std::unique_lock<std::shared_timed_mutex> guard(engine->listenerLock);
    if (engine->bsListenState && engine->bsListenState->p2p) {
      flagcxSocketClose(&engine->bsListenState->p2p->sock);
    }

    for (int d = 0; d < engine->nDevs; d++) {
      if (engine->listeners[d].listenComm) {
        if (engine->isBarex) {
          engine->adaptor->closeListen(engine->listeners[d].listenComm);
          engine->listeners[d].listenComm = NULL;
        } else {
          flagcxIbEngineAbortListen(engine->listeners[d].listenComm);
        }
      }
    }
  }
  std::lock_guard<std::mutex> lock(engine->rpcThreadMutex);
  if (engine->rpcServerThread.joinable() &&
      engine->rpcServerThread.get_id() != std::this_thread::get_id())
    engine->rpcServerThread.join();
}

static int p2pHandshakeTimeoutMs() {
  return 1000 * clampParam<int>(flagcxParamP2pConnectTimeout(), 1, 3600, 30,
                                "P2P_CONNECT_TIMEOUT");
}

static flagcxResult_t
establishDuplexConnection(FlagcxP2pEngine *engine, int netDev, void *listenComm,
                          void *remoteHandle, void **sendComm, void **recvComm,
                          bool stopWithAccept,
                          const bootstrapState *handshake) {
  if (engine == NULL || listenComm == NULL || remoteHandle == NULL ||
      sendComm == NULL || recvComm == NULL || netDev < 0 ||
      netDev >= engine->nDevs || engine->adaptor == NULL)
    return flagcxInvalidArgument;
  *sendComm = NULL;
  *recvComm = NULL;
  if (!engine->isBarex)
    FLAGCXCHECK(flagcxIbEngineNegotiate(netDev, remoteHandle));
  flagcxResult_t result = flagcxSuccess;
  while (*sendComm == NULL || *recvComm == NULL) {
    // Both roles can be stranded after a peer completes only one side of the
    // duplex handshake, so both use an absolute deadline. StopAccept retains
    // its documented inbound-only meaning and cancels only the accept role.
    if ((stopWithAccept &&
         engine->stopAccept.load(std::memory_order_acquire)) ||
        !bootstrapP2pRemainingMs(handshake)) {
      result = flagcxSystemError;
      break;
    }
    try {
      if (!*sendComm)
        result = engine->adaptor->connect(netDev, remoteHandle, sendComm);
      if (result == flagcxSuccess && !*recvComm)
        result = engine->adaptor->accept(listenComm, recvComm);
    } catch (...) {
      result = flagcxInternalError;
    }
    if (result != flagcxSuccess)
      break;
    if (*sendComm == NULL || *recvComm == NULL)
      sched_yield();
  }
  if (result == flagcxSuccess && engine->isBarex) {
#ifdef USE_ACCL_BAREX
    uint32_t sendChannels = 0;
    uint32_t recvChannels = 0;
    if (flagcxBarexRuntimeGetCommChannels(*sendComm, &sendChannels) !=
            flagcxSuccess ||
        flagcxBarexRuntimeGetCommChannels(*recvComm, &recvChannels) !=
            flagcxSuccess ||
        sendChannels != recvChannels ||
        sendChannels !=
            static_cast<uint32_t>(flagcxP2pGlobalConfig().qpsPerConn)) {
      result = flagcxInternalError;
    }
#endif
  }
  if (result == flagcxSuccess)
    return flagcxSuccess;

  // The main IB connect/accept entry points keep asynchronous progress in the
  // caller-owned handle and listener. A failed handshake must discard both
  // incomplete stages. Transfer partial IB objects to the same retryable
  // close owner as completed ones before discarding their staging buffers.
  flagcxResult_t cleanupResult = flagcxSuccess;
  if (*sendComm == NULL) {
    if (engine->isBarex) {
#ifdef USE_ACCL_BAREX
      cleanupResult = flagcxBarexRuntimeResetConnect(remoteHandle);
#endif
    } else {
      auto &stage = static_cast<flagcxIbHandle *>(remoteHandle)->stage;
      *sendComm = stage.comm;
      stage.comm = nullptr;
      cleanupResult = flagcxIbEngineResetConnect(remoteHandle);
    }
  }
  if (!engine->isBarex && *recvComm == NULL) {
    auto &stage = static_cast<flagcxIbListenComm *>(listenComm)->stage;
    *recvComm = stage.comm;
    stage.comm = nullptr;
    flagcxResult_t recvCleanup = flagcxIbEngineResetListenAccept(listenComm);
    if (cleanupResult == flagcxSuccess)
      cleanupResult = recvCleanup;
  }
  return cleanupResult == flagcxSuccess ? result : cleanupResult;
}

// Only the two built-in adaptors are used by this engine. IBRC returns
// errors before freeing the comm and clears each released resource. BAREX
// retains ownership on InProgress. Never retry an ambiguous plugin close.
static std::mutex deferredCloseMutex;
static FlagcxP2pConn *deferredCloses = nullptr;

static void closeNativeConnection(FlagcxP2pConn *conn) {
  auto *adaptor = conn->closeAdaptor;
  auto close = [&](void *&comm, flagcxResult_t (*fn)(void *)) {
    if (!comm)
      return;
    const auto rc = fn(comm);
    if (rc == flagcxSuccess) {
      comm = nullptr;
      return;
    }
    WARN("NET/%s: connection close returned %d", adaptor->name, rc);
    if (adaptor != &flagcxNetIb && rc != flagcxInProgress)
      comm = nullptr;
  };
  if (conn->sendComm == conn->recvComm)
    conn->sendComm = nullptr;
  close(conn->sendComm, adaptor->closeSend);
  close(conn->recvComm, adaptor->closeRecv);
  if (!conn->sendComm && !conn->recvComm) {
    delete conn;
    return;
  }
  // No allocation on a failing teardown and no references to a dead engine.
  conn->workerGroup.reset();
  conn->worker = nullptr;
  conn->engine = conn->peerEngine = nullptr;
  std::lock_guard<std::mutex> lock(deferredCloseMutex);
  conn->nextClose = deferredCloses;
  deferredCloses = conn;
}

static void retryDeferredCloses() {
  FlagcxP2pConn *batch;
  {
    std::lock_guard<std::mutex> lock(deferredCloseMutex);
    batch = deferredCloses;
    deferredCloses = nullptr;
  }
  // One pass only. A permanently busy lane must not block other connections.
  while (batch) {
    auto *conn = batch;
    batch = batch->nextClose;
    closeNativeConnection(conn);
  }
}

FlagcxP2pConn *flagcxP2pEngineConnect(FlagcxP2pEngine *engine,
                                      const char *ipAddr, int remoteGpuIdx,
                                      int remotePort, bool sameProcess) try {
  if (engine == NULL || ipAddr == NULL)
    return NULL;

  // Connect uses a private listener and must match the PDs pinned by Reg.
  const int netDev = engine->registrationNetDev;
  if (netDev < 0 || netDev >= engine->nDevs)
    return NULL;

  // Step 1: Establish bootstrap P2P connection to remote's bootstrap listen
  // port
  struct flagcxBootstrapHandle bsHandle;
  memset(&bsHandle, 0, sizeof(bsHandle));
  bsHandle.magic = FLAGCX_SOCKET_MAGIC;

  const std::string ipPortStr = flagcxP2pControl::hostPort(ipAddr, remotePort);
  if (flagcxSocketGetAddrFromString(&bsHandle.addr, ipPortStr.c_str()) !=
      flagcxSuccess) {
    return NULL;
  }

  struct bootstrapState *bsConn = NULL;
  if (bootstrapP2pConnectTimed(&bsHandle, FLAGCX_SOCKET_MAGIC, NULL, &bsConn,
                               p2pHandshakeTimeoutMs()) != flagcxSuccess) {
    return NULL;
  }

  std::unique_ptr<bootstrapState, decltype(&bootstrapClose)> bootstrap(
      bsConn, bootstrapClose);
  if (!exchangeP2pProtocol(bsConn, engine)) {
    return NULL;
  }

  FlagcxP2pConnectionConfigScope connectionConfig(engine);
  if (connectionConfig.result() != flagcxSuccess) {
    return NULL;
  }

  // Step 2: Exchange per-handshake IB listen handles over bootstrap. Main IB
  // keeps asynchronous accept state in the listener object, so a distinct
  // listener prevents concurrent bootstrap sessions from consuming each
  // other's inbound connection.
  void *listenComm = NULL;
  alignas(flagcxIbHandle) char localIbHandle[FLAGCX_NET_HANDLE_MAXSIZE]{};
  if (engine->adaptor->listen(netDev, localIbHandle, &listenComm) !=
      flagcxSuccess) {
    return NULL;
  }

  std::unique_ptr<void, decltype(engine->adaptor->closeListen)> listener(
      listenComm, engine->adaptor->closeListen);
  if (!engine->isBarex &&
      flagcxIbEngineOffer(netDev, localIbHandle) != flagcxSuccess)
    return nullptr;
  alignas(flagcxIbHandle) char remoteIbHandle[FLAGCX_NET_HANDLE_MAXSIZE]{};
  if (exchangeP2pListenHandles(bsConn, localIbHandle, remoteIbHandle) !=
      flagcxSuccess) {
    return NULL;
  }

  // Step 3: establish a true main-adaptor send/recv pair. Both peers initiate
  // one outbound connection and accept one inbound connection; unlike the
  // retired P2P adaptor, main IB send and recv objects are not interchangeable.
  std::unique_ptr<FlagcxP2pConn, decltype(&flagcxP2pEngineConnDestroy)> owner(
      new (std::nothrow) FlagcxP2pConn, flagcxP2pEngineConnDestroy);
  auto *conn = owner.get();
  if (!conn)
    return nullptr;
  conn->engine = engine;
  flagcxResult_t connectResult = establishDuplexConnection(
      engine, netDev, listenComm, remoteIbHandle, &conn->sendComm,
      &conn->recvComm, false, bsConn);
  listener.reset();
  if (connectResult != flagcxSuccess) {
    return NULL;
  }

  FlagcxP2pListenHandleView *remoteHandle =
      reinterpret_cast<FlagcxP2pListenHandleView *>(remoteIbHandle);
  const union flagcxSocketAddress *peerAddress =
      engine->isBarex ? &bsHandle.addr : &remoteHandle->connectAddr;
  const union flagcxSocketAddress *localAddress =
      engine->isBarex ? bootstrapGetNetIfAddr() : &flagcxIbIfAddr;
  const bool sameHost = socketAddrSameHost(peerAddress, localAddress);
  const bool isLocal = sameHost;
  const bool isSameProcess = sameHost && sameProcess;

  // Step 4: Exchange ctrl meta over bootstrap
  FlagcxP2pCtrlMeta localMeta;
  memset(&localMeta, 0, sizeof(localMeta));
  localMeta.gpuIdx = engine->localGpuIdx;
  localMeta.notifPort = engine->notifListenPort;
  localMeta.engineInstance = reinterpret_cast<uintptr_t>(engine);
  localMeta.flags = 0;
  if (isLocal)
    localMeta.flags |= FLAGCX_P2P_CTRL_FLAG_LOCAL;
  if (isSameProcess)
    localMeta.flags |= FLAGCX_P2P_CTRL_FLAG_SAME_PROCESS;

  FlagcxP2pCtrlMeta remoteMeta;
  memset(&remoteMeta, 0, sizeof(remoteMeta));
  if (bootstrapExchangeCtrlMeta(bsConn, conn, &localMeta, &remoteMeta) !=
      flagcxSuccess) {
    return NULL;
  }

  conn->netDev = netDev;
  conn->remoteGpuIdx =
      remoteMeta.gpuIdx >= 0 ? remoteMeta.gpuIdx : remoteGpuIdx;
  conn->remoteNotifPort = remoteMeta.notifPort;
  conn->isLocal =
      isLocal || ((remoteMeta.flags & FLAGCX_P2P_CTRL_FLAG_LOCAL) != 0);
  conn->sameProcess =
      isSameProcess ||
      ((remoteMeta.flags & FLAGCX_P2P_CTRL_FLAG_SAME_PROCESS) != 0);
  conn->peerEngine =
      conn->sameProcess
          ? reinterpret_cast<FlagcxP2pEngine *>(remoteMeta.engineInstance)
          : NULL;
  conn->notifSockConnected = false;
  memset(&conn->notifSock, 0, sizeof(conn->notifSock));

  if (!conn->sameProcess &&
      (remoteMeta.notifPort <= 0 ||
       connectNotifSocket(conn, peerAddress, remoteMeta.notifPort, false,
                          bsConn) != 0)) {
    WARN("NET/P2P_ENGINE : connect notification channel failed");
    return NULL;
  }

  // Step 5: Exchange desc table over bootstrap
  if (bootstrapExchangeDescTable(bsConn, conn) != 0) {
    WARN("NET/P2P_ENGINE : connect desc-table exchange failed");
    return NULL;
  }

  // Step 6: Close transient bootstrap connection
  bootstrap.reset();
  if (!bindP2pWorker(conn)) {
    return NULL;
  }
  return owner.release();
} catch (...) {
  WARN("P2P handshake aborted by an exception");
  return nullptr;
}

static FlagcxP2pConn *
flagcxP2pEngineAcceptImpl(FlagcxP2pEngine *engine, char *ipAddrBuf,
                          size_t ipAddrBufLen, int *remoteGpuIdx,
                          flagcxP2pAcceptStatus &status) try {
  if (engine == NULL || ipAddrBuf == NULL || remoteGpuIdx == NULL)
    return NULL;
  std::shared_lock<std::shared_timed_mutex> guard(engine->listenerLock);
  if (engine->stopAccept.load(std::memory_order_acquire))
    return NULL;

  const int dev = engine->registrationNetDev;
  if (engine->bsListenState == NULL)
    return NULL;
  if (dev < 0 || dev >= engine->nDevs ||
      engine->listeners[dev].listenComm == NULL)
    return NULL;

  // Step 1: Accept bootstrap P2P connection from connector
  struct bootstrapState *bsConn = NULL;
  if (bootstrapP2pAcceptTimed(engine->bsListenState, &bsConn,
                              p2pHandshakeTimeoutMs()) != flagcxSuccess) {
    if (engine->bsListenState->p2p &&
        flagcxP2pListening(engine->bsListenState->p2p->sock.fd))
      status = flagcxP2pAcceptStatus::retry;
    return nullptr;
  }
  std::unique_ptr<bootstrapState, decltype(&bootstrapClose)> bootstrap(
      bsConn, bootstrapClose);
  status = flagcxP2pAcceptStatus::accepted;
  if (engine->stopAccept.load(std::memory_order_acquire)) {
    return NULL;
  }

  FlagcxP2pConnectionConfigScope connectionConfig(engine);
  if (connectionConfig.result() != flagcxSuccess) {
    return NULL;
  }

  // The first bootstrap frame distinguishes legacy connect (tag 4) from
  // runtime control. Do not establish any QP/MR state for a control request.
  int header[2] = {};
  const int fd = bsConn->p2p->sock.fd;
  if (!flagcxP2pControl::receive(fd, header, sizeof(header), engine->stopAccept,
                                 controlTimeoutMs(bsConn))) {
    return NULL;
  }
  if (header[0] == flagcxP2pControl::kTag) {
    if (header[1] <= 0 || header[1] > flagcxP2pControl::kMaxRequest) {
      return NULL;
    }
    std::string request(header[1], '\0');
    if (flagcxP2pControl::receive(fd, &request[0], request.size(),
                                  engine->stopAccept,
                                  controlTimeoutMs(bsConn))) {
      const char *error =
          flagcxP2pControl::update(engine->runtimeSliceConfig, request);
      const uint64_t config =
          engine->runtimeSliceConfig.load(std::memory_order_acquire);
      char reply[256];
      const int length =
          snprintf(reply, sizeof(reply),
                   "{\"status\":%d,\"slice_size\":%u,\"fragment_limit\":%u,"
                   "\"error\":\"%s\"}",
                   error ? -1 : 0, unsigned(config >> 32),
                   unsigned(uint32_t(config)), error ? error : "");
      // Failure to deliver the ACK does not undo an applied update. GET lets
      // the client resolve an uncertain result without retransmitting a SET.
      bootstrapSend(bsConn, 0, flagcxP2pControl::kTag, reply, length);
      if (!error && request != "GET")
        INFO(FLAGCX_INIT,
             "P2P runtime config engine=%p sliceSize=%u fragmentLimit=%u",
             engine, unsigned(config >> 32), unsigned(uint32_t(config)));
    }
    return NULL; // RPC accept loop continues; no data connection was created.
  }

  if (!acceptP2pProtocol(bsConn, header, engine->stopAccept, engine)) {
    WARN("NET/P2P_ENGINE : peer protocol is incompatible with shared Engine");
    return NULL;
  }

  // Protocol is compatible; exchange the transport-specific listen handles.
  // Use a listener dedicated to this bootstrap connection so concurrent
  // sessions cannot consume each other's inbound main-IB connection.
  void *listenComm = NULL;
  alignas(flagcxIbHandle) char localIbHandle[FLAGCX_NET_HANDLE_MAXSIZE]{};
  if (engine->adaptor->listen(dev, localIbHandle, &listenComm) !=
      flagcxSuccess) {
    return NULL;
  }
  std::unique_ptr<void, decltype(engine->adaptor->closeListen)> listener(
      listenComm, engine->adaptor->closeListen);
  if (!engine->isBarex &&
      flagcxIbEngineOffer(dev, localIbHandle) != flagcxSuccess)
    return nullptr;
  alignas(flagcxIbHandle) char remoteIbHandle[FLAGCX_NET_HANDLE_MAXSIZE]{};
  if (exchangeP2pListenHandles(bsConn, localIbHandle, remoteIbHandle) !=
      flagcxSuccess) {
    return NULL;
  }

  // Step 3: establish the same duplex main-adaptor pair as the connector.
  // Progressing connect and accept together avoids relying on endpoint role.
  std::unique_ptr<FlagcxP2pConn, decltype(&flagcxP2pEngineConnDestroy)> owner(
      new (std::nothrow) FlagcxP2pConn, flagcxP2pEngineConnDestroy);
  auto *conn = owner.get();
  if (!conn)
    return nullptr;
  conn->engine = engine;
  if (engine->stopAccept.load(std::memory_order_acquire)) {
    return NULL;
  }
  flagcxResult_t connectResult =
      establishDuplexConnection(engine, dev, listenComm, remoteIbHandle,
                                &conn->sendComm, &conn->recvComm, true, bsConn);
  listener.reset();
  if (connectResult != flagcxSuccess) {
    return NULL;
  }

  // Step 4: Exchange ctrl meta over bootstrap
  FlagcxP2pCtrlMeta localMeta;
  memset(&localMeta, 0, sizeof(localMeta));
  localMeta.gpuIdx = engine->localGpuIdx;
  localMeta.notifPort = engine->notifListenPort;
  localMeta.engineInstance = reinterpret_cast<uintptr_t>(engine);
  union flagcxSocketAddress peerAddress;
  memset(&peerAddress, 0, sizeof(peerAddress));
  flagcxResult_t peerAddressResult =
      engine->isBarex
          ? flagcxSocketGetAddr(&bsConn->p2p->sock, &peerAddress)
          : flagcxIbEngineGetCommAddress(conn->recvComm, &peerAddress);
  if (peerAddressResult != flagcxSuccess) {
    return NULL;
  }
  const union flagcxSocketAddress *localAddress =
      engine->isBarex ? bootstrapGetNetIfAddr() : &flagcxIbIfAddr;
  if (socketAddrSameHost(&peerAddress, localAddress)) {
    localMeta.flags |= FLAGCX_P2P_CTRL_FLAG_LOCAL;
  }

  FlagcxP2pCtrlMeta remoteMeta;
  memset(&remoteMeta, 0, sizeof(remoteMeta));
  if (bootstrapExchangeCtrlMeta(bsConn, conn, &localMeta, &remoteMeta) !=
      flagcxSuccess) {
    return NULL;
  }

  conn->netDev = dev;
  conn->remoteGpuIdx = remoteMeta.gpuIdx;
  conn->remoteNotifPort = remoteMeta.notifPort;
  conn->isLocal = (remoteMeta.flags & FLAGCX_P2P_CTRL_FLAG_LOCAL) != 0;
  conn->sameProcess =
      (remoteMeta.flags & FLAGCX_P2P_CTRL_FLAG_SAME_PROCESS) != 0;
  conn->peerEngine =
      conn->sameProcess
          ? reinterpret_cast<FlagcxP2pEngine *>(remoteMeta.engineInstance)
          : NULL;
  conn->notifSockConnected = false;
  memset(&conn->notifSock, 0, sizeof(conn->notifSock));

  copyStringToBuf(socketAddrToHostString(&peerAddress), ipAddrBuf,
                  ipAddrBufLen);
  *remoteGpuIdx = remoteMeta.gpuIdx;

  if (!conn->sameProcess &&
      (remoteMeta.notifPort <= 0 ||
       connectNotifSocket(conn, &peerAddress, remoteMeta.notifPort, true,
                          bsConn) != 0)) {
    WARN("NET/P2P_ENGINE : accept notification channel failed");
    return NULL;
  }

  // Step 5: Exchange desc table over bootstrap
  if (bootstrapExchangeDescTable(bsConn, conn) != 0) {
    WARN("NET/P2P_ENGINE : accept desc-table exchange failed");
    return NULL;
  }

  // Step 6: Close transient bootstrap connection
  bootstrap.reset();
  if (!bindP2pWorker(conn)) {
    return NULL;
  }
  return owner.release();
} catch (...) {
  WARN("P2P handshake aborted by an exception");
  return nullptr;
}

FlagcxP2pConn *flagcxP2pEngineAccept(FlagcxP2pEngine *engine, char *ipAddrBuf,
                                     size_t ipAddrBufLen, int *remoteGpuIdx) {
  auto status = flagcxP2pAcceptStatus::invalid;
  return flagcxP2pEngineAcceptImpl(engine, ipAddrBuf, ipAddrBufLen,
                                   remoteGpuIdx, status);
}

int flagcxP2pEngineStartListener(FlagcxP2pConn *conn) {
  (void)conn;
  return 0;
}

static bool readEngineTransfer(FlagcxP2pConn *conn, uint64_t transferId,
                               flagcxResult_t *transferResult,
                               bool strictTransferId);

enum class RetirementResult { completed, toCaller, toWorker, toRetirement };

// Called with exclusive ownership, without the worker or record mutex.
// A handoff publishes the new owner before returning. Do not access the
// transfer or its connection after that point.
static RetirementResult
retireP2pRecord(const std::shared_ptr<FlagcxP2pXferRecord> &record,
                flagcxP2pIpcWait &wait) {
  record->ipcQueryErrors = 0;
  for (;;) {
    bool advanced = false;
    try {
      if (progressP2pRecord(record, &advanced, &wait))
        return RetirementResult::completed;
    } catch (...) {
      record->rememberError(flagcxInternalError);
    }
    if (record->ipcQueryErrors >= flagcxP2pIpcWait::queryErrorLimit) {
      // Both device selection and completion queries can fail on just
      // this thread. A busy stream resets the streak in noteIpcPoll().
      using Owner = FlagcxP2pXferRecord::Owner;
      std::lock_guard<std::mutex> lock(record->waitMutex);
      auto *conn = record->xfer.conn;
      auto &retirement = conn->engine->ipcRetirement;
      auto *worker = conn->worker;
      const bool workerReady =
          worker->state.load() != FlagcxP2pWorkerState::State::stopped;
      if (record->owner == Owner::retirement) {
        if (record->waiters || workerReady) {
          // Same lock order as submit(). Clear the slot before publishing
          // the transfer, so a new submission cannot be cleared by run().
          std::lock_guard<std::mutex> slot(retirement.mutex);
          retirement.pending.reset();
          record->ipcQueryErrors = 0;
          if (record->waiters && (!record->retryWorker || !workerReady)) {
            record->owner = Owner::handoff;
            (void)pthread_cond_broadcast(&record->waitCond);
            return RetirementResult::toCaller;
          }
        }
      } else if (retirement.submit(record)) {
        return RetirementResult::toRetirement;
      }
      if (workerReady) {
        // Reserve a poll for the worker after caller and retirement errors,
        // or if the retirement slot is busy. A waiter cannot take it back.
        record->ipcQueryErrors = 0;
        record->owner = Owner::workerHandoff;
        (void)pthread_cond_signal(&worker->cond);
        return RetirementResult::toWorker;
      }
    }
    if (!advanced)
      wait.retry(&record->xfer, record->xfer.conn->engine->localGpuIdx,
                 "blocking retirement", record->retryDelayMs);
  }
}

// The current owner holds record->waitMutex. Publish the owner and the record
// together before the retirement thread can take the slot.
bool flagcxP2pIpcRetirement::submit(
    const std::shared_ptr<FlagcxP2pXferRecord> &record) {
  std::lock_guard<std::mutex> lock(mutex);
  if (pending || stopping)
    return false;
  if (!thread.joinable()) {
    try {
      thread = std::thread(&flagcxP2pIpcRetirement::run, this);
    } catch (const std::exception &) {
      // Leave the record pollable. Retry after another error interval.
      record->ipcQueryErrors = 0;
      return false;
    }
  }
  using Owner = FlagcxP2pXferRecord::Owner;
  record->retryWorker = record->owner == Owner::waiter;
  record->owner = Owner::retirement;
  pending = record;
  ready.notify_one();
  return true;
}

void flagcxP2pIpcRetirement::run() {
  for (;;) {
    std::shared_ptr<FlagcxP2pXferRecord> record;
    {
      std::unique_lock<std::mutex> lock(mutex);
      ready.wait(lock, [this] { return stopping || pending; });
      if (!pending)
        return;
      // Keep the slot occupied while synchronization may block. Other
      // transfers must remain available to their worker or a waiting caller.
      record = pending;
    }
    flagcxP2pIpcWait wait;
    if (retireP2pRecord(record, wait) == RetirementResult::completed) {
      std::lock_guard<std::mutex> lock(mutex);
      pending.reset();
    }
  }
}

void flagcxP2pIpcRetirement::stop() {
  {
    std::lock_guard<std::mutex> lock(mutex);
    stopping = true;
  }
  ready.notify_one();
  if (thread.joinable())
    thread.join();
}

static void
waitForP2pRecord(const std::shared_ptr<FlagcxP2pXferRecord> &record) {
  std::unique_lock<std::mutex> lock(record->waitMutex);
  using Owner = FlagcxP2pXferRecord::Owner;
  auto ready = [&] {
    if (record->done.load())
      return true;
    if (record->xfer.kind == FLAGCX_P2P_XFER_NET)
      return false;
    return record->owner == Owner::handoff ||
           (record->owner == Owner::idle &&
            record->progressError.load() != flagcxSuccess);
  };
  // Keep backoff and diagnostics across handoffs if both threads fail.
  flagcxP2pIpcWait wait;
  for (;;) {
    ++record->waiters;
    while (!ready())
      (void)pthread_cond_wait(&record->waitCond,
                              record->waitMutex.native_handle());
    --record->waiters;
    if (record->done.load())
      return;
    record->owner = Owner::waiter;
    lock.unlock();
    if (retireP2pRecord(record, wait) == RetirementResult::completed)
      return;
    lock.lock();
  }
}

static void drainConnectionTransfers(FlagcxP2pConn *conn) {
  for (;;) {
    std::shared_ptr<FlagcxP2pXferRecord> record;
    {
      std::lock_guard<std::mutex> lock(gXferMutex);
      for (const auto &entry : gXferMap) {
        if (entry.second->xfer.conn == conn) {
          record = entry.second;
          record->reusable = false;
          break;
        }
      }
    }
    if (!record)
      return;
    waitForP2pRecord(record);
    const flagcxResult_t transferResult =
        record->progressError.load(std::memory_order_acquire);
    {
      std::lock_guard<std::mutex> lock(gXferMutex);
      const auto it = gXferMap.find(record->id);
      if (it != gXferMap.end() && it->second == record)
        gXferMap.erase(it);
    }
    if (transferResult != flagcxSuccess) {
      WARN("P2P connection teardown drained failed transfer %llu result=%d",
           (unsigned long long)record->id, (int)transferResult);
    }
  }
}

static void drainEngineTransfers(FlagcxP2pEngine *engine) {
  for (;;) {
    std::shared_ptr<FlagcxP2pXferRecord> record;
    {
      std::lock_guard<std::mutex> lock(gXferMutex);
      for (const auto &entry : gXferMap) {
        if (entry.second->xfer.conn != NULL &&
            entry.second->xfer.conn->engine == engine) {
          record = entry.second;
          record->reusable = false;
          break;
        }
      }
    }
    if (!record)
      return;
    waitForP2pRecord(record);
    const flagcxResult_t transferResult =
        record->progressError.load(std::memory_order_acquire);
    {
      std::lock_guard<std::mutex> lock(gXferMutex);
      const auto it = gXferMap.find(record->id);
      if (it != gXferMap.end() && it->second == record)
        gXferMap.erase(it);
    }
    if (transferResult != flagcxSuccess) {
      WARN("P2P engine teardown drained failed transfer %llu result=%d",
           (unsigned long long)record->id, (int)transferResult);
    }
  }
}

void flagcxP2pEngineConnDestroy(FlagcxP2pConn *conn) {
  if (conn == NULL)
    return;

  // Requests retain conn, its progress mutex and native transport state until
  // terminal completion. Retire them before closing QPs/channels or deleting
  // the connection.
  conn->transfers.close();
  drainConnectionTransfers(conn);
  conn->cachedNetTransfer.reset();

  {
    std::lock_guard<std::mutex> controlLock(conn->notifMutex);
    if (conn->notifSockConnected) {
      flagcxSocketClose(&conn->notifSock);
      conn->notifSockConnected = false;
    }
  }
  retryDeferredCloses();
  conn->closeAdaptor = conn->engine->adaptor;
  closeNativeConnection(conn);
}

bool flagcxP2pEngineConnIsLocal(FlagcxP2pConn *conn) {
  return conn != NULL && conn->isLocal;
}

static std::shared_ptr<void> registerProviderMr(FlagcxP2pEngine *engine,
                                                int netDev,
                                                FlagcxP2pMemRegEntry &entry) {
  if (registerEngineMr(engine, netDev, entry.baseAddr, entry.size,
                       entry.ptrType, &entry.record) != flagcxSuccess ||
      !entry.record || entry.record->segments.empty())
    return {};
  entry.record->id = entry.mrId;
  entry.mhandle = entry.record->segments[0].adaptorMr;
  return entry.record;
}

#ifdef USE_NVIDIA_ADAPTOR
flagcxResult_t cudaAdaptorGetPointerType(const void *, int *);
flagcxResult_t flagcxCudaAllocationInfo(const void *, int *, int *);
#elif defined(USE_PPU_ADAPTOR)
flagcxResult_t ppuAdaptorGetPointerType(const void *, int *);
flagcxResult_t flagcxPpuAllocationInfo(const void *, int *, int *);
#endif

static bool describeRegistration(FlagcxP2pEngine *engine, int netDev,
                                 FlagcxP2pMemRegEntry &entry, int hint,
                                 flagcxP2pMrContext &context,
                                 void *&exportBase) {
  context.provider = engine->adaptor;
  if (entry.ibDevN >= 0) {
    const auto &merged = flagcxIbMergedDevs[netDev];
    if (merged.ndevs <= 0 || merged.ndevs > FLAGCX_IB_MAX_DEVS_PER_NIC)
      return false;

    // The shared adaptor pins each PD.
    context.ndevs = merged.ndevs;
    for (int i = 0; i < context.ndevs; ++i)
      context.devs[i] = merged.devs[i];
  }

  void *ptr = reinterpret_cast<void *>(entry.baseAddr);
  flagcxMemAllocationInfo info{};
  if (globalMemAllocRegistry.findRange(ptr, 1, &info) == flagcxSuccess) {
    // ACCL RegUserMr cannot pin VMM, even with a caller-supplied type hint.
    if (engine->isBarex && info.isVmm) {
      WARN("P2P Reg: BAREX does not support VMM allocations");
      return false;
    }
    size_t offset = entry.baseAddr - reinterpret_cast<uintptr_t>(info.base);
    if (entry.size > info.size - offset)
      return false;
    context.allocationId = info.allocationId;
    context.device = info.devicePlusOne - 1;
  }

  // Only built-in runtimes can report the allocation owner without extending
  // the plugin ABI. Managed memory and VMM may have no unique device.
  flagcxResult_t (*allocationInfo)(const void *, int *, int *) = nullptr;
#ifdef USE_NVIDIA_ADAPTOR
  if (deviceAdaptor &&
      deviceAdaptor->getPointerType == cudaAdaptorGetPointerType)
    allocationInfo = flagcxCudaAllocationInfo;
#elif defined(USE_PPU_ADAPTOR)
  if (engine->isBarex && deviceAdaptor &&
      deviceAdaptor->getPointerType == ppuAdaptorGetPointerType)
    allocationInfo = flagcxPpuAllocationInfo;
#endif
  const bool hinted = hint == FLAGCX_PTR_HOST || hint == FLAGCX_PTR_CUDA;
  entry.ptrType = hinted ? hint : 0;
  if (entry.ptrType != FLAGCX_PTR_HOST && !info.isVmm && allocationInfo) {
    int type, device;
    if (allocationInfo(ptr, &type, &device) != flagcxSuccess ||
        (hinted && type != hint))
      return false;
    entry.ptrType = type;
    if (device >= 0) {
      if (context.device >= 0 && context.device != device)
        return false;
      context.device = device;
    }
  }
  if (!hinted || (entry.ptrType == FLAGCX_PTR_CUDA && !context.allocationId)) {
    flagcxP2pPointerProbe probe;
    if (flagcxP2pProbePointer(ptr, entry.size, &entry.ptrType, probe,
                              !context.allocationId) != flagcxSuccess)
      return false;
    if (probe.inferFromIpc) {
      if (probe.exportBase &&
          flagcxP2pExportPointer(probe.exportBase, entry.ipcHandle,
                                 &entry.ipcHandleSize,
                                 &entry.ipcAllocationBase))
        entry.ptrType = FLAGCX_PTR_CUDA;
    } else if (!hinted) {
      exportBase = probe.exportBase;
    }
    if (entry.ptrType == FLAGCX_PTR_CUDA && !context.allocationId) {
      if (probe.invalidRange)
        return false;
      context.allocationBase = probe.allocationBase;
      context.allocationSize = probe.allocationSize;
    }
  }
  if (context.device >= 0 && entry.ptrType != FLAGCX_PTR_CUDA)
    return false;
  // BAREX passes the current device to RegUserMr. Reject a mismatch before
  // acquiring a reference or creating any provider registrations.
  if (engine->isBarex && context.device >= 0 &&
      context.device != engine->localGpuIdx) {
    WARN("P2P Reg: allocation device %d differs from engine device %d",
         context.device, engine->localGpuIdx);
    return false;
  }
  entry.hasIpc = entry.ptrType == FLAGCX_PTR_CUDA && entry.ipcHandleSize != 0;
  return true;
}

// Lock order is lifecycle -> registry. Check the identity again after the
// runtime queries. Callers must keep external allocations live until release.
static bool sameAllocation(const FlagcxP2pMemRegEntry &entry,
                           const flagcxP2pMrContext &context) {
  flagcxMemAllocationInfo info{};
  const auto status = globalMemAllocRegistry.findRange(
      reinterpret_cast<void *>(entry.baseAddr), entry.size, &info);
  return status == flagcxSuccess ? context.allocationId == info.allocationId
                                 : context.allocationId == 0;
}

// Reserve the ID under the registry's own lock, so all potentially throwing
// C++ allocations can finish before the final C registry insertion. Failed
// attempts may leave gaps. Never reuse their IDs.
static FlagcxP2pMr reserveP2pMrId() {
  auto *reg = flagcxGlobalMrRegistry;
  if (flagcxMrRegistryWrLock(reg) != flagcxSuccess)
    return 0;
  const auto id = reg->nextId++;
  flagcxMrRegistryWrUnlock(reg);
  return id;
}

static bool commitHashMr(FlagcxP2pEngine *engine, int dev,
                         const FlagcxP2pMemRegEntry &entry,
                         const flagcxP2pMrContext &context,
                         const std::shared_ptr<void> &handle) {
  const auto id = entry.mrId;
  if (!gMemRegInfo.emplace(entry.baseAddr, entry).second)
    return false;
  bool indexed = false;
  try {
    indexed = gMrToBaseAddr.emplace(id, entry.baseAddr).second;
    if (indexed && publishMrOwner(id, engine, dev, engine->localGpuIdx,
                                  entry.ptrType, handle, context))
      return true;
  } catch (...) {
    if (indexed)
      gMrToBaseAddr.erase(id);
    gMemRegInfo.erase(entry.baseAddr);
    throw;
  }
  if (indexed)
    gMrToBaseAddr.erase(id);
  gMemRegInfo.erase(entry.baseAddr);
  return false;
}

static bool commitSortedMr(FlagcxP2pEngine *engine, int dev,
                           const FlagcxP2pMemRegEntry &entry,
                           const flagcxP2pMrContext &context,
                           const std::shared_ptr<void> &handle) {
  std::unique_ptr<flagcxMrP2pExt, decltype(&free)> ext(
      static_cast<flagcxMrP2pExt *>(calloc(1, sizeof(flagcxMrP2pExt))), &free);
  if (!ext)
    return false;
  ext->mrId = entry.mrId;
  ext->hasIpc = entry.hasIpc;
  ext->ipcAllocationBase = entry.ipcAllocationBase;
  ext->ipcHandleSize = entry.ipcHandleSize;
  memcpy(ext->ipcHandle, entry.ipcHandle, sizeof(entry.ipcHandle));

  if (!publishMrOwner(entry.mrId, engine, dev, engine->localGpuIdx,
                      entry.ptrType, handle, context))
    return false;
  if (flagcxMrRegistryRegister(flagcxGlobalMrRegistry, entry.baseAddr,
                               entry.size, entry.ibDevN, entry.ptrType,
                               FLAGCX_MR_OWNER_P2P, entry.mhandle, ext.get(),
                               nullptr) != flagcxSuccess) {
    bool last = false;
    releaseMrOwner(entry.mrId, engine, &last);
    retireMr(entry.mrId);
    return false;
  }
  ext.release();
  return true;
}

int flagcxP2pEngineRegEx(FlagcxP2pEngine *engine, uintptr_t data, size_t size,
                         int hintType, FlagcxP2pMr &mrId) try {
  if (!engine || !data || !size || data > UINTPTR_MAX - size)
    return -1;
  const int netDev = engine->registrationNetDev;
  if (netDev < 0)
    return -1;
  FlagcxP2pMemRegEntry entry{};
  entry.baseAddr = data;
  entry.size = size;
  entry.ibDevN = engine->isBarex ? -1 : resolveIbDevN(netDev);
  if (!engine->isBarex && entry.ibDevN < 0)
    return -1;
  if (engine->hostOnly) {
    // Never infer HOST from a failed IPC export on a device-less engine.
    if (!hintType &&
        (!deviceAdaptor || !deviceAdaptor->getPointerType ||
         deviceAdaptor->getPointerType(reinterpret_cast<void *>(data),
                                       &hintType) != flagcxSuccess))
      return -1;
    if (hintType != FLAGCX_PTR_HOST)
      return -1;
  }
  EngineDeviceScope device(engine);
  const flagcxResult_t setDeviceResult = device.result();
  if (setDeviceResult != flagcxSuccess) {
    WARN("P2P Reg: failed to select engine device %d: %d", engine->localGpuIdx,
         static_cast<int>(setDeviceResult));
    return -1;
  }
  flagcxP2pMrContext context;
  void *exportBase = nullptr;
  if (!describeRegistration(engine, netDev, entry, hintType, context,
                            exportBase))
    return -1;
  const bool sorted = flagcxParamMrSortedLookup();
  std::unique_lock<std::mutex> lock(gMemMutex);
  for (;;) {
    if (!sameAllocation(entry, context))
      return -1;
    FlagcxP2pMr existingId = 0;
    if (sorted) {
      flagcxMrEntry existing{};
      flagcxMrExtension ext{};
      flagcxMrExtension *exts[FLAGCX_MR_OWNER_COUNT] = {&ext};
      if (flagcxMrRegistryFindExact(flagcxGlobalMrRegistry, data, &existing,
                                    exts) == flagcxSuccess) {
        if (existing.size != size || existing.ibDevN != entry.ibDevN ||
            existing.ptrType != entry.ptrType)
          return -1;
        if (ext.type == FLAGCX_MR_OWNER_P2P)
          existingId = ext.p2p.mrId;
      }
    } else {
      auto it = gMemRegInfo.find(data);
      if (it != gMemRegInfo.end()) {
        if (it->second.size != size || it->second.ibDevN != entry.ibDevN)
          return -1;
        existingId = it->second.mrId;
      }
    }
    if (existingId) {
      if (!retainMrOwner(existingId, engine, netDev, engine->localGpuIdx,
                         entry.ptrType, context)) {
        WARN("P2P Reg: incompatible registration at %p",
             reinterpret_cast<void *>(data));
        return -1;
      }
      mrId = existingId;
      return 0;
    }
    if (!exportBase)
      break;
    // Keep runtime calls outside the index lock. Another thread may publish
    // a compatible owner or recycle the allocation during export.
    lock.unlock();
    flagcxP2pExportPointer(exportBase, entry.ipcHandle, &entry.ipcHandleSize,
                           &entry.ipcAllocationBase);
    entry.hasIpc = entry.ipcHandleSize != 0;
    exportBase = nullptr;
    lock.lock();
  }
  entry.mrId = sorted ? reserveP2pMrId() : gNextMrId++;
  if (!entry.mrId)
    return -1;
  auto handle = registerProviderMr(engine, netDev, entry);
  if (!handle)
    return -1;
  if (!(sorted ? commitSortedMr(engine, netDev, entry, context, handle)
               : commitHashMr(engine, netDev, entry, context, handle)))
    return -1;
  mrId = entry.mrId;
  lock.unlock();
  traceP2pAddressRange(sorted ? "register" : "register-legacy", engine, data,
                       size, mrId, netDev, entry.ibDevN, entry.ptrType,
                       entry.mhandle);
  return 0;
} catch (const std::exception &error) {
  WARN("P2P registration failed: %s", error.what());
  return -1;
} catch (...) {
  WARN("P2P registration failed with an unknown exception");
  return -1;
}

int flagcxP2pEngineReg(FlagcxP2pEngine *engine, uintptr_t data, size_t size,
                       FlagcxP2pMr &mrId) {
  return flagcxP2pEngineRegEx(engine, data, size, 0, mrId);
}

void flagcxP2pEngineMrDestroy(FlagcxP2pEngine *engine, FlagcxP2pMr mr) {
  if (engine == NULL)
    return;

  std::lock_guard<std::mutex> lock(gMemMutex);
  bool lastOwner = false;
  if (!releaseMrOwner(mr, engine, &lastOwner) || !lastOwner)
    return;
  if (!flagcxParamMrSortedLookup()) {
    auto mrIt = gMrToBaseAddr.find(mr);
    if (mrIt == gMrToBaseAddr.end()) {
      restoreMrOwner(mr, engine);
      return;
    }
    auto entryIt = gMemRegInfo.find(mrIt->second);
    if (entryIt == gMemRegInfo.end()) {
      restoreMrOwner(mr, engine);
      return;
    }
    retireMr(mr);
    gMemRegInfo.erase(entryIt);
    gMrToBaseAddr.erase(mrIt);
    return;
  }

  /* Find entry by mrId to get baseAddr for deregister */
  struct flagcxMrEntry mrEntry;
  if (flagcxMrRegistryLookupById(flagcxGlobalMrRegistry, mr, &mrEntry, NULL) !=
      flagcxSuccess) {
    restoreMrOwner(mr, engine);
    return;
  }

  /* Remove from registry first — prevents concurrent readers from finding it */
  void *removedExt = NULL;
  flagcxResult_t res;
  FLAGCXCHECKGOTO(
      flagcxMrRegistryDeregister(flagcxGlobalMrRegistry, mrEntry.baseAddr,
                                 FLAGCX_MR_OWNER_P2P, NULL, &removedExt),
      res, fail);
  free(removedExt);

  retireMr(mr);
  return;

fail:
  restoreMrOwner(mr, engine);
}

int flagcxP2pEnginePrepareDesc(FlagcxP2pEngine *engine, FlagcxP2pMr mr,
                               const void *data, size_t size, char *descBuf) {
  if (engine == NULL || data == NULL || descBuf == NULL)
    return -1;
  if (!engineOwnsMr(engine, mr))
    return -1;

  if (!flagcxParamMrSortedLookup()) {
    /* Legacy: mutex + hash lookup */
    std::lock_guard<std::mutex> lock(gMemMutex);
    auto mrIt = gMrToBaseAddr.find(mr);
    if (mrIt == gMrToBaseAddr.end())
      return -1;
    auto entryIt = gMemRegInfo.find(mrIt->second);
    if (entryIt == gMemRegInfo.end())
      return -1;
    FlagcxP2pMemRegEntry *entry = &entryIt->second;
    if (!memRegContains(*entry, reinterpret_cast<uintptr_t>(data), size) ||
        size > UINT32_MAX || entry->record == nullptr)
      return -1;
    const uintptr_t dataAddr = reinterpret_cast<uintptr_t>(data);
    const flagcxP2pMrSegment *segment =
        findMrSegmentForRange(*entry->record, dataAddr, size);
    if (segment == nullptr)
      return -1;
    FlagcxP2pRdmaDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.addr = (uint64_t)(uintptr_t)data;
    desc.size = (uint32_t)size;
    if (flagcxP2pDescSetKeys(&desc, segment->keys.rkeys, segment->keys.nKeys) !=
        flagcxSuccess)
      return -1;
    desc.idx = entry->record->id;
    desc.rid = rangeFitsMrSegment(*segment, dataAddr, size) ? kEmbeddedRkeysRid
                                                            : kCachedRkeysRid;
    TRACE(FLAGCX_P2P,
          "P2P descriptor trace path=legacy engine=%p gpu=%d mr=%llu "
          "registryBase=%p registrySize=%zu data=%p dataOffset=%zu size=%zu "
          "descAddr=%p descSize=%u rkey=0x%x nkeys=%u",
          engine, engine->localGpuIdx, (unsigned long long)mr,
          reinterpret_cast<void *>(entry->baseAddr), entry->size, data,
          (size_t)((uintptr_t)data - entry->baseAddr), size,
          reinterpret_cast<void *>((uintptr_t)desc.addr), desc.size, desc.rkey,
          desc.nmsgs);
    flagcxP2pSerializeRdmaDesc(desc, descBuf);
    return 0;
  }

  /* New: single read-lock + containment search */
  uintptr_t dataAddr = (uintptr_t)data;

  if (flagcxMrRegistryRdLock(flagcxGlobalMrRegistry) != flagcxSuccess)
    return -1;

  int count = flagcxMrRegistryCount(flagcxGlobalMrRegistry);
  if (count == 0) {
    flagcxMrRegistryRdUnlock(flagcxGlobalMrRegistry);
    return -1;
  }
  struct flagcxMrEntry *entries =
      flagcxMrRegistryEntries(flagcxGlobalMrRegistry);

  /* Find the rightmost entry beginning at or before the requested address. */
  int idx = -1;
  if (count == 1) {
    if (entries[0].baseAddr <= dataAddr)
      idx = 0;
  } else {
    /* O(log n) containment: find rightmost entry with baseAddr <= dataAddr */
    int lo = 0, hi = count - 1;
    while (lo <= hi) {
      int mid = lo + (hi - lo) / 2;
      if (entries[mid].baseAddr <= dataAddr) {
        idx = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
  }

  auto matchesRequestedMr = [&](int candidate) {
    if (candidate < 0 || entries[candidate].baseAddr > dataAddr)
      return false;
    const uintptr_t offset = dataAddr - entries[candidate].baseAddr;
    return offset <= entries[candidate].size &&
           size <= entries[candidate].size - offset &&
           (entries[candidate].ownerMask & FLAGCX_MR_OWNER_P2P) &&
           entries[candidate].p2p != NULL &&
           entries[candidate].p2p->mrId == static_cast<uint64_t>(mr);
  };

  // At an adjacent MR boundary the binary search selects the following MR.
  // A zero-byte descriptor also belongs to the requested MR's end, so check
  // the predecessor before rejecting it.
  if (!matchesRequestedMr(idx) && size == 0 && idx > 0 &&
      matchesRequestedMr(idx - 1))
    --idx;

  if (!matchesRequestedMr(idx)) {
    flagcxMrRegistryRdUnlock(flagcxGlobalMrRegistry);
    return -1;
  }

  std::shared_ptr<struct flagcxP2pMrRecord> record =
      findMrRecord(entries[idx].p2p->mrId);
  if (record == nullptr) {
    flagcxMrRegistryRdUnlock(flagcxGlobalMrRegistry);
    return -1;
  }

  /* Verify (data, size) fits within the MR region (overflow-safe) */
  size_t offset = (size_t)(dataAddr - entries[idx].baseAddr);
  if (size > entries[idx].size - offset) {
    flagcxMrRegistryRdUnlock(flagcxGlobalMrRegistry);
    return -1;
  }

  if (size > UINT32_MAX) {
    flagcxMrRegistryRdUnlock(flagcxGlobalMrRegistry);
    return -1;
  }

  FlagcxP2pRdmaDesc desc;
  memset(&desc, 0, sizeof(desc));
  desc.addr = (uint64_t)dataAddr;
  desc.size = (uint32_t)size;
  const flagcxP2pMrSegment *segment =
      findMrSegmentForRange(*record, dataAddr, size);
  if (segment == nullptr ||
      flagcxP2pDescSetKeys(&desc, segment->keys.rkeys, segment->keys.nKeys) !=
          flagcxSuccess) {
    flagcxMrRegistryRdUnlock(flagcxGlobalMrRegistry);
    return -1;
  }
  desc.idx = record->id;
  desc.rid = rangeFitsMrSegment(*segment, dataAddr, size) ? kEmbeddedRkeysRid
                                                          : kCachedRkeysRid;

  TRACE(FLAGCX_P2P,
        "P2P descriptor trace path=registry engine=%p gpu=%d mr=%llu "
        "registryBase=%p registrySize=%zu data=%p dataOffset=%zu size=%zu "
        "descAddr=%p descSize=%u rkey=0x%x nkeys=%u",
        engine, engine->localGpuIdx, (unsigned long long)mr,
        reinterpret_cast<void *>(entries[idx].baseAddr), entries[idx].size,
        data, offset, size, reinterpret_cast<void *>((uintptr_t)desc.addr),
        desc.size, desc.rkey, desc.nmsgs);

  flagcxP2pSerializeRdmaDesc(desc, descBuf);
  flagcxMrRegistryRdUnlock(flagcxGlobalMrRegistry);
  return 0;
}

int flagcxP2pEngineUpdateDesc(FlagcxP2pRdmaDesc &desc, uint64_t remoteAddr,
                              uint32_t size) {
  if (remoteAddr < desc.addr)
    return -1;
  const uint64_t offset = remoteAddr - desc.addr;
  if (offset > desc.size || size > desc.size - offset)
    return -1;
  desc.addr = remoteAddr;
  desc.size = size;
  return 0;
}

int flagcxP2pEngineRead(FlagcxP2pConn *conn, FlagcxP2pMr mr, const void *data,
                        size_t size, FlagcxP2pRdmaDesc desc,
                        uint64_t *transferId) try {
  if (!transferId)
    return -1;
  *transferId = 0;
  if (conn == NULL || data == NULL)
    return -1;
  flagcxP2pTransferGuard operation(conn);
  if (!operation)
    return -1;
  TRACE(FLAGCX_P2P,
        "P2P read trace conn=%p engine=%p gpu=%d mr=%llu local=%p size=%zu "
        "descAddr=%p descSize=%u rkey=0x%x sameProcess=%d isLocal=%d path=%s",
        conn, conn->engine,
        conn->engine != NULL ? conn->engine->localGpuIdx : -1,
        (unsigned long long)mr, data, size,
        reinterpret_cast<void *>((uintptr_t)desc.addr), desc.size, desc.rkey,
        (int)conn->sameProcess, (int)conn->isLocal,
        conn->sameProcess && conn->isLocal ? "same-process-d2d" : "rdma");

  void *localData = const_cast<void *>(data);
  if (conn->sameProcess && conn->isLocal)
    return startLocalTransfer(conn, &mr, &localData, &size, &desc, 1,
                              transferId, {}, LocalTransferOp::Read);

  FlagcxP2pMemRegEntry localEntry;
  if (!findMemRegByMr(conn->engine, mr, &localEntry))
    return -1;

  return startNetTransfer(conn, &localData, &size, &desc, &localEntry, 1, false,
                          transferId);
} catch (const std::exception &error) {
  WARN("P2P %s failed: %s", __func__, error.what());
  return -1;
}

static int readVectorImpl(FlagcxP2pConn *conn,
                          const std::vector<FlagcxP2pMr> &mrIds,
                          const std::vector<void *> &dstVec,
                          const std::vector<size_t> &sizeVec,
                          const std::vector<FlagcxP2pRdmaDesc> &descs,
                          int numIovs, uint64_t *transferId,
                          const std::vector<char *> &ipcBufs) try {
  if (conn == NULL || numIovs <= 0) {
    WARN("P2P ReadVector invalid arguments: conn=%p numIovs=%d "
         "transferId=%p",
         conn, numIovs, (void *)transferId);
    return -1;
  }
  flagcxP2pTransferGuard operation(conn);
  if (!operation)
    return -1;

  if (mrIds.size() < static_cast<size_t>(numIovs) ||
      dstVec.size() < static_cast<size_t>(numIovs) ||
      sizeVec.size() < static_cast<size_t>(numIovs) ||
      descs.size() < static_cast<size_t>(numIovs)) {
    WARN("P2P ReadVector vector length mismatch: numIovs=%d", numIovs);
    return -1;
  }
  if (conn->isLocal && (conn->sameProcess || !ipcBufs.empty())) {
    TRACE(FLAGCX_P2P, "P2P ReadVector using local path: numIovs=%d", numIovs);
    int rc = startLocalTransfer(conn, mrIds.data(), dstVec.data(),
                                sizeVec.data(), descs.data(), numIovs,
                                transferId, ipcBufs, LocalTransferOp::Read);
    TRACE(FLAGCX_P2P, "P2P ReadVector local path returned: rc=%d", rc);
    return rc;
  }

  std::vector<FlagcxP2pMemRegEntry> localEntries(numIovs);
  for (int i = 0; i < numIovs; i++) {
    if (!findMemRegByMr(conn->engine, mrIds[i], &localEntries[i])) {
      WARN("P2P ReadVector MR lookup failed: iov=%d mr=%llu", i,
           (unsigned long long)mrIds[i]);
      return -1;
    }
  }

  return startNetTransfer(conn, dstVec.data(), sizeVec.data(), descs.data(),
                          localEntries.data(), numIovs, false, transferId);
} catch (const std::exception &error) {
  WARN("P2P %s failed: %s", __func__, error.what());
  return -1;
}

int flagcxP2pEngineReadVector(FlagcxP2pConn *conn,
                              const std::vector<FlagcxP2pMr> &mrIds,
                              const std::vector<void *> &dstVec,
                              const std::vector<size_t> &sizeVec,
                              const std::vector<FlagcxP2pRdmaDesc> &descs,
                              int numIovs, uint64_t *transferId,
                              const std::vector<char *> &ipcBufs) {
  if (!transferId)
    return -1;
  // The output can alias an input element. Publish only after the last
  // borrowed vector access, including those inside the transport helpers.
  uint64_t id = 0;
  const int rc = readVectorImpl(conn, mrIds, dstVec, sizeVec, descs, numIovs,
                                &id, ipcBufs);
  *transferId = id;
  return rc;
}

int flagcxP2pEngineWrite(FlagcxP2pConn *conn, FlagcxP2pMr mr, const void *data,
                         size_t size, FlagcxP2pRdmaDesc desc,
                         uint64_t *transferId) try {
  if (!transferId)
    return -1;
  *transferId = 0;
  if (conn == NULL || data == NULL)
    return -1;
  flagcxP2pTransferGuard operation(conn);
  if (!operation)
    return -1;

  void *localData = const_cast<void *>(data);
  if (conn->sameProcess && conn->isLocal)
    return startLocalTransfer(conn, &mr, &localData, &size, &desc, 1,
                              transferId, {}, LocalTransferOp::Write);

  FlagcxP2pMemRegEntry localEntry;
  if (!findMemRegByMr(conn->engine, mr, &localEntry))
    return -1;

  return startNetTransfer(conn, &localData, &size, &desc, &localEntry, 1, true,
                          transferId, &lastWrite);
} catch (const std::exception &error) {
  WARN("P2P %s failed: %s", __func__, error.what());
  return -1;
}

// Caller holds both transfer activity slots across publication.
static int submitWriteVector(FlagcxP2pConn *conn,
                             const std::vector<FlagcxP2pMr> &mrIds,
                             const std::vector<void *> &dstVec,
                             const std::vector<size_t> &sizeVec,
                             const std::vector<FlagcxP2pRdmaDesc> &descs,
                             int numIovs, uint64_t *transferId,
                             const std::vector<char *> &ipcBufs) {
  *transferId = 0;
  if (numIovs <= 0)
    return -1;
  if (mrIds.size() < static_cast<size_t>(numIovs) ||
      dstVec.size() < static_cast<size_t>(numIovs) ||
      sizeVec.size() < static_cast<size_t>(numIovs) ||
      descs.size() < static_cast<size_t>(numIovs))
    return -1;

  if (conn->isLocal && (conn->sameProcess || !ipcBufs.empty())) {
    return startLocalTransfer(conn, mrIds.data(), dstVec.data(), sizeVec.data(),
                              descs.data(), numIovs, transferId, ipcBufs,
                              LocalTransferOp::WriteVector);
  }

  std::vector<FlagcxP2pMemRegEntry> localEntries(numIovs);
  for (int i = 0; i < numIovs; i++) {
    if (!findMemRegByMr(conn->engine, mrIds[i], &localEntries[i]))
      return -1;
  }

  return startNetTransfer(conn, dstVec.data(), sizeVec.data(), descs.data(),
                          localEntries.data(), numIovs, true, transferId);
}

int flagcxP2pEngineWriteVector(FlagcxP2pConn *conn,
                               const std::vector<FlagcxP2pMr> &mrIds,
                               const std::vector<void *> &dstVec,
                               const std::vector<size_t> &sizeVec,
                               const std::vector<FlagcxP2pRdmaDesc> &descs,
                               int numIovs, uint64_t *transferId,
                               const std::vector<char *> &ipcBufs) try {
  if (!transferId)
    return -1;
  *transferId = 0;
  flagcxP2pTransferGuard operation(conn);
  if (!operation)
    return -1;
  return submitWriteVector(conn, mrIds, dstVec, sizeVec, descs, numIovs,
                           transferId, ipcBufs);
} catch (const std::exception &error) {
  WARN("P2P %s failed: %s", __func__, error.what());
  return -1;
}

int flagcxP2pEngineSend(FlagcxP2pConn *conn, FlagcxP2pMr mr, const void *data,
                        size_t size, uint64_t *transferId) {
  (void)conn;
  (void)mr;
  (void)data;
  (void)size;
  (void)transferId;
  return -1;
}

int flagcxP2pEngineSendVector(FlagcxP2pConn *conn,
                              std::vector<FlagcxP2pMr> mrIds,
                              std::vector<const void *> srcVec,
                              std::vector<size_t> sizeVec, int numIovs,
                              uint64_t *transferId) {
  (void)conn;
  (void)mrIds;
  (void)srcVec;
  (void)sizeVec;
  (void)numIovs;
  (void)transferId;
  return -1;
}

int flagcxP2pEngineRecv(FlagcxP2pConn *conn, FlagcxP2pMr mr, void *data,
                        size_t maxSize) {
  (void)conn;
  (void)mr;
  (void)data;
  (void)maxSize;
  return -1;
}

static bool readEngineTransfer(FlagcxP2pConn *conn, uint64_t transferId,
                               flagcxResult_t *transferResult,
                               bool strictTransferId) {
  if (transferResult == NULL)
    return true;
  *transferResult = flagcxSuccess;
  if (transferId == 0)
    return true;
  const bool recent = lastWrite.id == transferId &&
                      lastWrite.connection == reinterpret_cast<uintptr_t>(conn);
  if (recent && lastWrite.slot && lastWrite.slot->matches(transferId))
    return false;
  // Declare before the guard so the last reference is released after
  // unlocking. Pending polls only borrow the map entry.
  std::shared_ptr<FlagcxP2pXferRecord> retired;
  std::lock_guard<std::mutex> lock(gXferMutex);
  auto it = gXferMap.find(transferId);
  if (it == gXferMap.end()) {
    // The old status and synchronous wait paths treat a missing ID as done.
    // Only the new result-aware API reports it as invalid.
    if (strictTransferId)
      *transferResult = flagcxInvalidArgument;
    return true;
  }
  const std::shared_ptr<FlagcxP2pXferRecord> &record = it->second;
  if (record->xfer.conn != conn) {
    *transferResult = flagcxInvalidArgument;
    return true;
  }
  if (!record->done.load(std::memory_order_acquire)) {
    if (recent && !lastWrite.slot)
      lastWrite.observePending(*record);
    return false;
  }
  *transferResult = record->progressError.load(std::memory_order_relaxed);
  // done publishes the worker's last access. The map lock excludes new
  // borrowers, and a worker still dropping its reference just costs a miss.
  if (record->reusable && *transferResult == flagcxSuccess &&
      record.use_count() == 1 && !conn->cachedRecord) {
#ifdef __cpp_lib_node_extract
    // Detach only after consumption. No live ID can name this node again.
    conn->cachedRecord = gXferMap.extract(it);
    return true;
#else
    conn->cachedRecord = std::move(it->second);
#endif
  } else {
    retired = std::move(it->second);
  }
  gXferMap.erase(it);
  return true;
}

static flagcxResult_t waitEngineTransfer(FlagcxP2pConn *conn,
                                         uint64_t transferId) {
  std::shared_ptr<FlagcxP2pXferRecord> record;
  {
    std::lock_guard<std::mutex> lock(gXferMutex);
    const auto it = gXferMap.find(transferId);
    if (it != gXferMap.end()) {
      if (it->second->xfer.conn != conn)
        return flagcxInvalidArgument;
      record = it->second;
      record->reusable = false;
    }
  }
  if (record)
    waitForP2pRecord(record);
  flagcxResult_t result = flagcxSuccess;
  (void)readEngineTransfer(conn, transferId, &result, false);
  return result;
}

bool flagcxP2pEngineXferStatus(FlagcxP2pConn *conn, uint64_t transferId) {
  if (conn == NULL)
    return true;

  flagcxResult_t result = flagcxSuccess;
  const bool done = readEngineTransfer(conn, transferId, &result, false);
  if (done && result != flagcxSuccess)
    WARN("P2P transfer %llu completed with result=%d",
         (unsigned long long)transferId, (int)result);
  return done;
}

bool flagcxP2pEngineSupportsTransferResult() { return true; }

int flagcxP2pEngineTest(FlagcxP2pConn *conn, uint64_t transferId, int *done) {
  if (done == NULL)
    return flagcxInvalidArgument;
  *done = 1;
  if (conn == NULL)
    return flagcxInvalidArgument;

  flagcxResult_t result = flagcxSuccess;
  *done = readEngineTransfer(conn, transferId, &result, true) ? 1 : 0;
  return result;
}

int flagcxP2pEngineGetMetadata(FlagcxP2pEngine *engine, char **metadataStr) {
  if (engine == NULL || metadataStr == NULL)
    return -1;

  // After bootstrap P2P integration, metadata must expose the bootstrap listen
  // port (used by flagcxP2pEngineConnect for the initial handshake), not the
  // RDMA listen port (which is now exchanged during the bootstrap handshake).
  if (engine->bsListenState == NULL || engine->bsListenPort <= 0)
    return -1;

  union flagcxSocketAddress bsAddr;
  std::shared_lock<std::shared_timed_mutex> guard(engine->listenerLock);
  if (engine->stopAccept.load(std::memory_order_acquire) ||
      !engine->bsListenState->p2p ||
      flagcxSocketGetAddr(&engine->bsListenState->p2p->sock, &bsAddr) !=
          flagcxSuccess)
    return -1;
  const std::string rdmaAddr = socketAddrToHostPortString(&bsAddr);
  if (rdmaAddr.empty())
    return -1;

  const std::string result = rdmaAddr + "?" +
                             std::to_string(engine->localGpuIdx) + "?" +
                             std::to_string(engine->notifListenPort);
  *metadataStr = new char[result.length() + 1];
  std::strcpy(*metadataStr, result.c_str());
  return 0;
}

/* ================================================================== */
/*  RPC control-plane service                                         */
/* ================================================================== */

int flagcxP2pEngineGetRpcPort(FlagcxP2pEngine *engine) {
  if (engine == NULL)
    return -1;
  return engine->bsListenState && engine->bsListenPort > 0 &&
                 !engine->stopAccept.load(std::memory_order_acquire)
             ? engine->bsListenPort
             : -1;
}

int flagcxP2pEngineStartRpcServer(FlagcxP2pEngine *engine) {
  if (engine == NULL)
    return -1;
  std::shared_lock<std::shared_timed_mutex> guard(engine->listenerLock);
  if (engine->stopAccept.load(std::memory_order_acquire) ||
      !engine->bsListenState || !engine->bsListenState->p2p ||
      engine->bsListenPort <= 0 ||
      !flagcxP2pListening(engine->bsListenState->p2p->sock.fd) ||
      engine->registrationNetDev < 0 ||
      !engine->listeners[engine->registrationNetDev].listenComm)
    return -1;
  std::lock_guard<std::mutex> lock(engine->rpcThreadMutex);
  if (engine->rpcServerThread.joinable())
    return 0;
  try {
    engine->rpcServerThread = std::thread([engine]() {
      char ipBuf[256];
      int delay = 1;
      while (!engine->stopRpcServer.load(std::memory_order_acquire)) {
        auto status = flagcxP2pAcceptStatus::invalid;
        int remoteGpu = -1;
        FlagcxP2pConn *conn = flagcxP2pEngineAcceptImpl(
            engine, ipBuf, sizeof(ipBuf), &remoteGpu, status);
        if (engine->stopRpcServer.load(std::memory_order_acquire)) {
          if (conn != NULL)
            flagcxP2pEngineConnDestroy(conn);
          break;
        }
        if (status == flagcxP2pAcceptStatus::invalid)
          WARN("P2P RPC listener is unavailable, stopping server");
        flagcxP2pRpcBackoff(status, delay, engine->stopRpcServer);
        if (!conn)
          continue;
        try {
          std::lock_guard<std::mutex> lock(engine->acceptedMutex);
          engine->acceptedConns.push_back(conn);
        } catch (...) {
          WARN("P2P RPC server could not retain accepted connection");
          flagcxP2pEngineConnDestroy(conn);
        }
      }
    });
  } catch (const std::exception &e) {
    WARN("P2P RPC thread creation failed: %s", e.what());
    return -1;
  }
  INFO(FLAGCX_INIT, "NET/%s_P2P : RPC server thread started (port=%d)",
       engine->adaptor->name, flagcxP2pEngineGetRpcPort(engine));
  return 0;
}

FlagcxP2pConn *flagcxP2pEngineGetConn(FlagcxP2pEngine *engine,
                                      const char *session) try {
  if (engine == NULL || session == NULL)
    return NULL;

  const std::string key(session);
  {
    std::lock_guard<std::mutex> lock(engine->sessionMutex);
    std::unordered_map<std::string, FlagcxP2pConn *>::iterator it =
        engine->sessionConns.find(key);
    if (it != engine->sessionConns.end())
      return it->second;
  }

  // Parse "host:port" (split on the last ':' to tolerate IPv6 forms).
  const size_t pos = key.rfind(':');
  if (pos == std::string::npos)
    return NULL;
  std::string host = key.substr(0, pos);
  const int port = atoi(key.substr(pos + 1).c_str());
  if (host.size() >= 2 && host.front() == '[' && host.back() == ']')
    host = host.substr(1, host.size() - 2);

  FlagcxP2pConn *conn =
      flagcxP2pEngineConnect(engine, host.c_str(), -1, port, false);
  if (conn == NULL)
    return NULL;

  std::unique_ptr<FlagcxP2pConn, decltype(&flagcxP2pEngineConnDestroy)>
      candidate(conn, &flagcxP2pEngineConnDestroy);
  std::lock_guard<std::mutex> lock(engine->sessionMutex);
  auto inserted = engine->sessionConns.emplace(key, conn);
  if (inserted.second)
    candidate.release();
  // Release the session lock before closing a duplicate or failed connection.
  return inserted.first->second;
} catch (const std::exception &error) {
  WARN("P2P allocation or setup failure: %s", error.what());
  return nullptr;
}

int flagcxP2pEngineMakeDesc(FlagcxP2pConn *conn, uint64_t remoteVa,
                            uint32_t size, FlagcxP2pRdmaDesc *desc) {
  if (conn == NULL || desc == NULL)
    return -1;
  std::lock_guard<std::mutex> remoteLock(conn->remoteMrMutex);
  const auto *initial =
      flagcxP2pFindRemoteRange(conn->remoteRegions, remoteVa, size);
  if (!initial)
    return -1;
  memset(desc, 0, sizeof(*desc));
  desc->addr = remoteVa;
  desc->size = size;
  if (flagcxP2pDescSetKeys(desc, initial->info.rkeys, initial->info.nKeys) !=
      flagcxSuccess)
    return -1;
  const uint64_t initialOffset = remoteVa - initial->baseAddr;
  desc->idx = initial->mrId;
  if (initialOffset <= initial->size && size <= initial->size - initialOffset) {
    desc->rid = kEmbeddedRkeysRid;
  } else {
    desc->rid = kCachedRkeysRid;
  }
  return 0;
}

int flagcxP2pEngineWriteVectorSync(
    FlagcxP2pConn *conn, const std::vector<FlagcxP2pMr> &mrIds,
    const std::vector<void *> &srcVec, const std::vector<size_t> &sizeVec,
    const std::vector<FlagcxP2pRdmaDesc> &descs) try {
  if (conn == NULL)
    return -1;
  flagcxP2pTransferGuard operation(conn);
  if (!operation)
    return -1;
  const int numIovs = static_cast<int>(srcVec.size());
  if (numIovs <= 0)
    return 0;

  uint64_t transferId = 0;
  const int rc = submitWriteVector(conn, mrIds, srcVec, sizeVec, descs, numIovs,
                                   &transferId, {});
  if (rc != 0 || transferId == 0)
    return rc;

  operation.beginWait();
  const flagcxResult_t transferResult = waitEngineTransfer(conn, transferId);
  return transferResult == flagcxSuccess ? 0 : -1;
} catch (const std::exception &error) {
  WARN("P2P %s failed: %s", __func__, error.what());
  return -1;
}

/* ================================================================== */
/*  C-ABI facade for ctypes(experimental)                             */
/* ================================================================== */
extern "C" {

void *flagcxP2pRpcEngineCreate(void) {
  return reinterpret_cast<void *>(flagcxP2pEngineCreate());
}

void flagcxP2pRpcEngineDestroy(void *engine) {
  flagcxP2pEngineDestroy(reinterpret_cast<FlagcxP2pEngine *>(engine));
}

int flagcxP2pRpcGetPort(void *engine) {
  return flagcxP2pEngineGetRpcPort(reinterpret_cast<FlagcxP2pEngine *>(engine));
}

int flagcxP2pRpcStartServer(void *engine) {
  return flagcxP2pEngineStartRpcServer(
      reinterpret_cast<FlagcxP2pEngine *>(engine));
}

int flagcxP2pRpcRegister(void *engine, uint64_t addr, uint64_t size,
                         uint64_t *mrIdOut) {
  if (mrIdOut == NULL)
    return -1;
  FlagcxP2pMr mrId = 0;
  const int rc = flagcxP2pEngineReg(reinterpret_cast<FlagcxP2pEngine *>(engine),
                                    static_cast<uintptr_t>(addr),
                                    static_cast<size_t>(size), mrId);
  if (rc != 0)
    return rc;
  *mrIdOut = mrId;
  return 0;
}

int flagcxP2pRpcRegisterHost(void *engine, uint64_t addr, uint64_t size,
                             uint64_t *mrIdOut) {
  if (mrIdOut == NULL)
    return -1;
  FlagcxP2pMr mrId = 0;
  const int rc = flagcxP2pEngineRegEx(
      reinterpret_cast<FlagcxP2pEngine *>(engine), static_cast<uintptr_t>(addr),
      static_cast<size_t>(size), FLAGCX_PTR_HOST, mrId);
  if (rc != 0)
    return rc;
  *mrIdOut = mrId;
  return 0;
}

void *flagcxP2pRpcGetConn(void *engine, const char *session) {
  return reinterpret_cast<void *>(flagcxP2pEngineGetConn(
      reinterpret_cast<FlagcxP2pEngine *>(engine), session));
}

int flagcxP2pRpcBatchWriteSync(void *connPtr, int count, const uint64_t *srcVa,
                               const uint64_t *dstVa,
                               const uint64_t *sizes) try {
  FlagcxP2pConn *conn = reinterpret_cast<FlagcxP2pConn *>(connPtr);
  if (conn == NULL || count < 0)
    return -1;
  flagcxP2pTransferGuard operation(conn);
  if (!operation)
    return -1;
  if (count == 0)
    return 0;
  if (srcVa == NULL || dstVa == NULL || sizes == NULL)
    return -1;

  bool hasData = false;
  for (int i = 0; i < count; ++i)
    hasData = hasData || sizes[i] != 0;
  if (!hasData)
    return 0;

  std::vector<void *> srcVec(count);
  std::vector<size_t> sizeVec(count);
  std::vector<FlagcxP2pRdmaDesc> descs(count);

  // Resolve every remote rkey/desc up front. No global lock here: MakeDesc
  // scans the per-conn remoteRegions table, not the global MR registry.
  for (int i = 0; i < count; i++) {
    if (sizes[i] > UINT32_MAX)
      return -1;
    srcVec[i] = reinterpret_cast<void *>(static_cast<uintptr_t>(srcVa[i]));
    sizeVec[i] = static_cast<size_t>(sizes[i]);
    if (flagcxP2pEngineMakeDesc(conn, dstVa[i], static_cast<uint32_t>(sizes[i]),
                                &descs[i]) != 0) {
      WARN("NET/P2P_ENGINE : BatchWriteSync MakeDesc failed for remote VA "
           "0x%llx size %llu",
           (unsigned long long)dstVa[i], (unsigned long long)sizes[i]);
      return -1;
    }
  }

  std::vector<FlagcxP2pMemRegEntry> localEntries(count);
  if (!findMemRegBatch(conn->engine, srcVa, sizes, count,
                       localEntries.data())) {
    WARN("NET/P2P_ENGINE : BatchWriteSync no covering local MR for source VA");
    return -1;
  }
  uint64_t xferId = 0;
  if (conn->isLocal && conn->sameProcess) {
    std::vector<FlagcxP2pMr> mrVec(count);
    for (int i = 0; i < count; ++i)
      mrVec[i] = localEntries[i].mrId;
    if (submitWriteVector(conn, mrVec, srcVec, sizeVec, descs, count, &xferId,
                          {}) != 0)
      return -1;
  } else if (startNetTransfer(conn, srcVec.data(), sizeVec.data(), descs.data(),
                              localEntries.data(), count, true, &xferId) != 0) {
    return -1;
  }
  // Drain can succeed while this caller is waiting. Only the published
  // transfer should retain the source registrations past beginWait().
  localEntries.clear();
  operation.beginWait();
  const flagcxResult_t transferResult = waitEngineTransfer(conn, xferId);
  return transferResult == flagcxSuccess ? 0 : -1;
} catch (const std::exception &error) {
  WARN("P2P %s failed: %s", __func__, error.what());
  return -1;
}

} // extern "C"

std::vector<FlagcxP2pNotifyMsg> flagcxP2pEngineGetNotifs() {
  std::lock_guard<std::mutex> lock(gNotifyMutex);
  std::vector<FlagcxP2pNotifyMsg> result;
  result.swap(gNotifyList);
  return result;
}

int flagcxP2pEngineSendNotif(FlagcxP2pConn *conn,
                             FlagcxP2pNotifyMsg *notifyMsg) {
  if (conn == NULL || notifyMsg == NULL)
    return -1;
  if (conn->sameProcess) {
    std::lock_guard<std::mutex> lock(gNotifyMutex);
    gNotifyList.push_back(*notifyMsg);
    return sizeof(FlagcxP2pNotifyMsg);
  }

  std::lock_guard<std::mutex> controlLock(conn->notifMutex);
  if (!conn->notifSockConnected) {
    return -1;
  }

  FlagcxP2pNotifWireMsg wireMsg;
  memset(&wireMsg, 0, sizeof(wireMsg));
  wireMsg.magic = FLAGCX_P2P_NOTIF_MAGIC;
  wireMsg.payload = *notifyMsg;
  if (!flagcxP2pControl::send(conn->notifSock.fd, &wireMsg, sizeof(wireMsg),
                              conn->engine->stopNotif)) {
    flagcxSocketClose(&conn->notifSock);
    conn->notifSockConnected = false;
    return -1;
  }
  return sizeof(FlagcxP2pNotifyMsg);
}

int flagcxP2pEngineGetIpcInfo(FlagcxP2pEngine *engine, uintptr_t addr,
                              char *ipcBuf, bool *hasIpc) {
  if (engine == NULL || ipcBuf == NULL || hasIpc == NULL)
    return -1;

  *hasIpc = false;
  FlagcxP2pMemRegEntry entry;
  if (!findMemRegForEngine(engine, addr, 1, &entry))
    return -1;

  if (!entry.hasIpc)
    return 0;

  FlagcxP2pIpcInfo info;
  memset(&info, 0, sizeof(info));
  if (entry.ipcHandleSize == 0 ||
      entry.ipcHandleSize > sizeof(info.handleData) ||
      entry.ipcAllocationBase == 0 || addr < entry.baseAddr ||
      addr - entry.baseAddr >= entry.size || addr < entry.ipcAllocationBase)
    return -1;
  memcpy(info.handleData, entry.ipcHandle, entry.ipcHandleSize);
  info.baseAddr = entry.baseAddr;
  info.offset = addr - entry.ipcAllocationBase;
  info.size = entry.size - (addr - entry.baseAddr);
  info.flags = FLAGCX_P2P_IPC_FLAG_CUDA;
  info.handleSize = entry.ipcHandleSize;

  serializeIpcInfo(info, ipcBuf);
  *hasIpc = true;
  return 0;
}

int flagcxP2pEngineUpdateIpcInfo(char *ipcBuf, uintptr_t addr,
                                 uintptr_t baseAddr, size_t size) {
  if (ipcBuf == NULL || addr < baseAddr)
    return -1;

  FlagcxP2pIpcInfo info;
  deserializeIpcInfo(ipcBuf, &info);
  const uintptr_t offset = addr - baseAddr;
  if (offset > info.size || size > info.size - offset ||
      info.offset > UINT64_MAX - offset)
    return -1;
  info.offset += offset;
  info.size = size;
  serializeIpcInfo(info, ipcBuf);
  return 0;
}
