/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * FlagCX net adaptor "barex": collective/C2C transport over the vendor
 * ACCL library (accl::barex) for PPU + vsolar hosts. GPU memory registration
 * goes through ACCL's RegUserMr / XChannel. The currently exposed ACCL API
 * registers a mapped VA and has no DMA-BUF fd/offset entry point. A future
 * ACCL DMA-BUF API can be advertised without changing the common route order.
 *
 * Rendezvous (mirrors ibrc's CTS design): connect sends HELLO{commId}
 * over an XChannel; irecv posts CTS{slot,addr,size,rkeys,seq}; isend
 * answers WriteSingle(imm=slot) and OnImmRecvCall completes the recv
 * (write-with-imm orders payload before the imm). Shared state is mutex-
 * or atomic-guarded (callbacks run on ACCL IO threads).
 *
 * Built with USE_ACCL_BAREX=1 (RDMA registry slot, like USE_UCX) or
 * loaded as a plugin .so (preferred; see the export note below).
 * FLAGCX_IB_DISABLE=1 disables every RDMA-class adaptor, including BAREX.
 ************************************************************************/

#ifdef USE_ACCL_BAREX

#include "adaptor.h"
#include "barex_runtime.h"
#include "bootstrap.h"
#include "debug.h"
#include "flagcx_net.h"
#include "flagcx_net_adaptor.h"
#include "flagcx_p2p.h"
#include "net.h"
#include "net_transport.h"
#include "onesided.h"
#include "param.h"
#include "socket.h"

/* FlagCX's topo.h (pulled in via net.h/comm.h) defines node-type macros
   that collide with accl::barex's device_type enumerators. */
#ifdef CPU
#undef CPU
#endif
#ifdef GPU
#undef GPU
#endif
#ifdef NIC
#undef NIC
#endif
#ifdef NET
#undef NET
#endif
#ifdef PCI
#undef PCI
#endif

#include <accl/barex/barex_types.h>
#include <accl/barex/xchannel.h>
#include <accl/barex/xconfig_util.h>
#include <accl/barex/xconnector.h>
#include <accl/barex/xcontext.h>
#include <accl/barex/xdevice_manager.h>
#include <accl/barex/xlistener.h>
#include <accl/barex/xsimple_mempool.h>
#include <accl/barex/xthreadpool.h>

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits.h>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace barexnet {

using accl::barex::BarexResult;
using accl::barex::BarexResultStrings;
using accl::barex::ContextConfig;
using accl::barex::DoneCallback;
using accl::barex::memp_t;
using accl::barex::rw_memp_t;
using accl::barex::Status;
using accl::barex::TimerTick;
using accl::barex::x_msg_header;
using accl::barex::XChannel;
using accl::barex::XChannelCallback;
using accl::barex::XConfigUtil;
using accl::barex::XConnector;
using accl::barex::XContext;
using accl::barex::XDevice;
using accl::barex::XDeviceManager;
using accl::barex::XListener;
using accl::barex::XSimpleMempool;
using accl::barex::XThreadpool;

FLAGCX_PARAM(BarexSpeed, "BAREX_SPEED", 100000); /* Mbps, for topo costing */
FLAGCX_PARAM(BarexMaxMrBytes, "BAREX_MAX_MR_BYTES", 64LL << 20);

constexpr int kMaxNics = 8;       /* matches ACCL per-NIC rkey fan-out */
constexpr int kMaxRequests = 256; /* proxy keeps <=16 in flight; roomy */
constexpr uint32_t kImmSlotMask = 0x00FFFFFFu; /* imm_data carries 24 bits */
constexpr uintptr_t kCompletedRequest = 1;

static thread_local bool gRuntimeConnectionConfigActive = false;
static thread_local flagcxBarexRuntimeConnectionConfig
    gRuntimeConnectionConfig = {};

static uint32_t barexConnectionChannelCount() {
  return gRuntimeConnectionConfigActive ? gRuntimeConnectionConfig.channels : 1;
}

static const char *bxstr(BarexResult r) {
  auto it = BarexResultStrings.find(r);
  return it == BarexResultStrings.end() ? "UNKNOWN" : it->second;
}

static flagcxResult_t barexResult(BarexResult result) {
  switch (result) {
    case accl::barex::BAREX_SUCCESS:
      return flagcxSuccess;
    case accl::barex::BAREX_ERR_ARG:
    case accl::barex::BAREX_ERR_NPE:
    case accl::barex::BAREX_ERR_ADDRESS:
    case accl::barex::BAREX_ERR_TYPE:
      return flagcxInvalidArgument;
    case accl::barex::BAREX_ERR_QUEUE_FULL:
    case accl::barex::BAREX_ERR_RATE_LIMITED:
      return flagcxInProgress;
    case accl::barex::BAREX_ERR_TCP:
    case accl::barex::BAREX_ERR_TIMEOUT:
    case accl::barex::BAREX_ERR_CHANNEL_STAT:
      return flagcxRemoteError;
    default:
      return flagcxInternalError;
  }
}

static flagcxResult_t barexStatus(Status &status) {
  return status.IsOk() ? flagcxSuccess : barexResult(status.ErrCode());
}

static int barexWorkerCount(const FlagcxP2pGlobalConfig &config) {
  return std::max(1, config.workersPerPool);
}

static void addrSetPort(union flagcxSocketAddress *addr, int port) {
  if (addr->sa.sa_family == AF_INET)
    addr->sin.sin_port = htons(port);
  else if (addr->sa.sa_family == AF_INET6)
    addr->sin6.sin6_port = htons(port);
}

enum BarexMsgType : uint32_t {
  BAREX_MSG_HELLO = 0xB0E10001u,
  BAREX_MSG_CTS = 0xB0E10002u,
};

struct BarexHelloMsg {
  uint32_t type;
  uint32_t pad;
  uint64_t commId;
};
static_assert(sizeof(BarexHelloMsg) == 16,
              "HELLO wire layout must remain compatible");

struct BarexCtsMsg {
  uint32_t type;
  uint32_t slot;
  uint64_t addr;
  uint64_t size;
  uint32_t nKeys;
  uint32_t rkeys[kMaxNics];
  uint32_t seq; /* receiver's post-order index; sender consumes CTS in
                   this order (callbacks may reorder). Former padding. */
};
static_assert(sizeof(BarexCtsMsg) == 64, "CTS wire layout must be stable");

/* Listen handle — must fit the 64-byte flagcxIbHandle buffer the collective
 * path allocates (transport.cc uses sizeof(flagcxIbHandle)) */

struct BarexNetHandle {
  union flagcxSocketAddress connectAddr; /* OOB IP + barex data port */
  uint64_t commId;                       /* demux key for accept side */
  uint32_t state;                        /* connect-side stage */
  uint32_t listenGeometry; /* low 16: device, high 16: channel count */
  void *connectState;      /* connect-side heap state across retries */
  /* Keep <= 56 bytes: transport.cc writes stage.comm at offset 56 after
     bootstrapRecv, landing in this buffer's tail padding. */
};
static_assert(sizeof(BarexNetHandle) <= 56,
              "must not overlap flagcxIbHandle::stage.comm at offset 56");
static_assert(sizeof(BarexNetHandle) <= sizeof(struct flagcxIbHandle),
              "barex listen handle must fit the collective-path buffer");

enum BarexConnectStage : uint32_t {
  BAREX_CONN_INIT = 0,
  BAREX_CONN_CONNECTING = 1,
  BAREX_CONN_HELLO = 2,
};

enum BarexReqState : int {
  BAREX_REQ_FREE = 0,
  BAREX_REQ_PENDING = 1,
  BAREX_REQ_DONE = 2,
  BAREX_REQ_ERROR = 3,
  BAREX_REQ_COMPLETING = 4,
  // Test may detach a retained CTS callback once the immediate arrives.
  BAREX_REQ_WAIT_CTS = 5,
  BAREX_REQ_IMM_RECEIVED = 6,
  BAREX_REQ_CTS_UNKNOWN = 7,
  BAREX_REQ_WAIT_IMM = 8,
  // The final callback copy disappeared without completion. A CTS also
  // requires proof that the peer can no longer write to the receive slot.
  BAREX_REQ_ABANDONED = 9,
  BAREX_REQ_CTS_ABANDONED = 10,
};

enum class BarexLaneClose { Open, Retrying, Retired, Unknown };

enum BarexCommState : int {
  BAREX_COMM_ACTIVE = 0,
  BAREX_COMM_FAILED = 1,
  BAREX_COMM_CLOSING = 2,
  BAREX_COMM_CLOSED = 3,
};

// A retained SDK callback can outlive its communicator. The winner of
// claimed owns the sole right to touch its request slots and callback count.
struct BarexCallbackControl {
  std::atomic<bool> claimed{true};
  virtual void abandon() = 0;
  virtual ~BarexCallbackControl() = default;
};

struct BarexRequest {
  std::atomic<int> state{BAREX_REQ_FREE};
  std::atomic<int> result{flagcxSuccess};
  size_t size = 0;
  bool twoSided = false;
  struct BarexComm *comm = nullptr;
  uint32_t slot = 0;
  std::weak_ptr<BarexCallbackControl> callback;
  XChannel *lane = nullptr;
  const BarexLaneClose *closingLane = nullptr;
  bool uncertain = false;
  // Only the request's poller updates this counter. Close probes immediately.
  static constexpr unsigned kDeathProbeInterval = 64;
  unsigned pendingPolls = 0;
  char *ctsBuffer = nullptr;
  char *abandonedBuffer = nullptr;
  std::shared_ptr<void> abandonedBatch;
};

/* MR registry is runtime-wide and refcounted (regIsGlobal semantics: the
   user-buffer path may register one buffer through several proxy
   connections). */

struct BarexRuntime;

struct BarexMr {
  memp_t mem; /* as returned by RegUserMr: per-NIC ibv_mr map */
  uintptr_t base = 0;
  size_t size = 0;
  accl::barex::device_type dtype = accl::barex::CPU;
  int devId = 0;
  int mrFlags = FLAGCX_NET_MR_FLAG_NONE;
  uint32_t nKeys = 0;
  uint32_t lkeys[kMaxNics] = {0};
  uint32_t rkeys[kMaxNics] = {0};
  int refCount = 0;
  enum State { active, retryable, deferred, quarantined };
  State state = active;
};

struct BarexComm {
  BarexRuntime *runtime = nullptr;
  XChannel *channel = nullptr;
  // Keep the accepted channel alive for IsDead() on an uncertain receive.
  std::shared_ptr<XChannel> recvChannel;
  // Only progress/close inspect this state, never an SDK callback. Destroy
  // transfers the channel to the SDK and forbids even IsDead() afterwards.
  std::mutex recvStopMu;
  std::weak_ptr<XChannel> retiringChannel;
  bool recvStopping = false;
  // A missing CTS strands all later sequence numbers. Keep this signal
  // independent of the failed slot, which Test may have consumed already.
  std::atomic<bool> recvStopRequested{false};
  std::vector<XChannel *> channels;
  // Only the serialized request poller and closer inspect these slots.
  BarexLaneClose sendClose[FLAGCX_BAREX_RUNTIME_MAX_CHANNELS]{};
  std::chrono::steady_clock::time_point nextCloseProbe{};
  uint64_t commId = 0;
  bool isSend = false;
  int connectorDev = 0;
  std::atomic<int> state{BAREX_COMM_ACTIVE};
  std::atomic<int> firstError{flagcxSuccess};

  std::mutex callbackMu;
  std::condition_variable callbackCv;
  size_t activeCallbacks = 0;
  size_t activeSubmissions = 0;

  void beginClose() {
    std::unique_lock<std::mutex> lk(callbackMu);
    state.store(BAREX_COMM_CLOSING, std::memory_order_release);
    // An inline callback may finish before the provider returns to the caller.
    callbackCv.wait(lk, [this] { return activeSubmissions == 0; });
  }

  std::mutex mu; /* guards ctsPending + slot alloc + seq counters */
  /* Sender: CTS keyed by the receiver's post-order seq, consumed strictly
     in order (sendExpectedSeq) so chunk k lands in the buffer posted for
     it regardless of callback delivery order. Receiver: recvSeq stamps. */
  // Only kMaxRequests receives can be outstanding. Use the wire key for
  // lookup and removal even when the local reservation counters wrap past 32
  // bits.
  std::map<uint32_t, BarexCtsMsg> ctsPending;
  // The SDK can retain a CTS after the corresponding receive slot is reused.
  // Key by its still-owned control buffer, never by the reusable slot.
  struct DetachedCts {
    std::weak_ptr<BarexCallbackControl> callback;
    bool abandoned;
  };
  std::map<char *, DetachedCts> detachedCts;
  unsigned missingCtsPolls = 0;
  uint64_t recvSeq = 0;         /* receiver: next CTS seq to stamp */
  uint64_t sendExpectedSeq = 0; /* sender: next CTS seq to consume */
  BarexRequest requests[kMaxRequests];

  BarexRequest *allocRequest() {
    for (int i = 0; i < kMaxRequests; i++) {
      int expected = BAREX_REQ_FREE;
      if (requests[i].state.compare_exchange_strong(expected,
                                                    BAREX_REQ_PENDING)) {
        requests[i].comm = this;
        requests[i].slot = (uint32_t)i;
        requests[i].size = 0;
        requests[i].twoSided = false;
        requests[i].result.store(flagcxSuccess, std::memory_order_relaxed);
        return &requests[i];
      }
    }
    return nullptr;
  }

  bool beginCallback(bool completion = false) {
    std::lock_guard<std::mutex> lk(callbackMu);
    // A successful CTS already authorized the peer to write. A later
    // communicator failure must not discard completion of that receive.
    const int current = state.load(std::memory_order_acquire);
    if (current != BAREX_COMM_ACTIVE &&
        !(completion &&
          (current == BAREX_COMM_FAILED || current == BAREX_COMM_CLOSING)))
      return false;
    activeCallbacks++;
    return true;
  }

  void endCallback() {
    std::lock_guard<std::mutex> lk(callbackMu);
    if (--activeCallbacks == 0)
      callbackCv.notify_all();
  }

  void waitCallbacks() {
    std::unique_lock<std::mutex> lk(callbackMu);
    callbackCv.wait(lk, [this] { return activeCallbacks == 0; });
  }

  void fail(flagcxResult_t result) {
    if (result == flagcxSuccess || result == flagcxInProgress)
      return;
    int expectedError = flagcxSuccess;
    firstError.compare_exchange_strong(expectedError, result,
                                       std::memory_order_acq_rel);
    int expectedState = BAREX_COMM_ACTIVE;
    state.compare_exchange_strong(expectedState, BAREX_COMM_FAILED,
                                  std::memory_order_acq_rel);
  }

  flagcxResult_t submissionStatus() const {
    if (state.load(std::memory_order_acquire) == BAREX_COMM_ACTIVE)
      return flagcxSuccess;
    const int result = firstError.load(std::memory_order_acquire);
    return result == flagcxSuccess ? flagcxInternalError
                                   : static_cast<flagcxResult_t>(result);
  }
};

// A submission and its completion own independent references. No lock is
// held across provider calls, even when they complete synchronously.
struct flagcxBarexSubmission {
  explicit flagcxBarexSubmission(BarexComm *value) : comm(value) {
    if (!comm)
      return;
    std::lock_guard<std::mutex> lk(comm->callbackMu);
    result = comm->submissionStatus();
    if (result == flagcxSuccess)
      ++comm->activeSubmissions;
  }
  flagcxBarexSubmission(const flagcxBarexSubmission &) = delete;
  flagcxBarexSubmission &operator=(const flagcxBarexSubmission &) = delete;

  ~flagcxBarexSubmission();

  BarexComm *comm;
  flagcxResult_t result = flagcxInvalidArgument;
};

struct BarexListenComm {
  BarexRuntime *runtime = nullptr;
  uint64_t commId = 0;
  int dev = 0;
  uint32_t channels = 1;
};

struct BarexConnectState {
  BarexRuntime *runtime = nullptr;
  int connectorDev = -1;
  std::vector<XChannel *> channels;
  uint32_t channelCount = 1;
  uint32_t connectStarted = 0;
  std::atomic<uint32_t> connectDone{0};
  std::atomic<bool> connectFailed{false};
  std::atomic<char *> helloBuffers[FLAGCX_BAREX_RUNTIME_MAX_CHANNELS]{};
  uint32_t helloStarted = 0;
  std::atomic<uint32_t> helloDone{0};
  std::atomic<bool> helloFailed{false};
  BarexComm *comm = nullptr;
  std::atomic<bool> abandoned{false};
  std::atomic<bool> cleanupStarted{false};
  bool cleanupConnect = false;
  std::shared_ptr<BarexConnectState> nextCleanup;
};

// All copies of one SDK callback share this token. Its last owner can run
// under SDK locks, so only signal failure here. The sender keeps a copy
// through Send to distinguish a synchronous rejection from a lost callback.
struct BarexHelloCallback {
  std::shared_ptr<BarexConnectState> state;
  uint32_t lane;

  BarexHelloCallback(const std::shared_ptr<BarexConnectState> &st, uint32_t i)
      : state(st), lane(i) {}
  ~BarexHelloCallback() {
    if (state->helloBuffers[lane].load())
      state->helloFailed.store(true, std::memory_order_release);
  }
};

// A timed-out handle can disappear before channel cleanup finishes. Keep
// ownership in the process-wide runtime, independent of future connect calls.
struct BarexHelloCleanup {
  std::mutex mu;
  std::condition_variable cv;
  std::shared_ptr<BarexConnectState> pending;
  bool stopping = false;
  std::thread worker;

  void run();
  void enqueue(const std::shared_ptr<BarexConnectState> &st) {
    {
      std::lock_guard<std::mutex> lock(mu);
      st->nextCleanup = std::move(pending);
      pending = st;
    }
    cv.notify_one();
  }

  ~BarexHelloCleanup() {
    if (worker.joinable()) {
      {
        std::lock_guard<std::mutex> lock(mu);
        stopping = true;
      }
      cv.notify_one();
      worker.join();
    }
  }
};

struct PendingAccept {
  std::vector<XChannel *> channels;
  uint32_t expectedChannels = 1;
  flagcxResult_t firstError = flagcxSuccess;
  int dev = -1;
  int nicId = -1;
};

class BarexNetCallback; /* fwd */

// Process-wide provider state owned by the BAREX net adaptor. This is not a
// second P2P Engine: scheduling, slicing, aggregation, and transfer progress
// remain in FlagcxP2pEngine.
struct BarexRuntime {
  bool started = false;
  std::vector<XDevice *> devs;
  XSimpleMempool *mempool = nullptr;
  XThreadpool *tpServer = nullptr;
  XThreadpool *tpClient = nullptr;
  // A device is published once, under its own lock. No resize after start.
  std::mutex endpointMu[kMaxNics];
  std::vector<XContext *> serverCtxs;
  std::vector<XContext *> clientCtxs;
  std::vector<XConnector *> connectors; /* one per client ctx: honors dev */
  std::vector<XListener *> listeners;   /* one per server ctx: honors dev */
  std::vector<int> barexPorts;
  union flagcxSocketAddress ifAddr; /* OOB IP for listen handles */

  std::mutex mu; /* guards the three maps below */
  std::unordered_map<uint64_t, PendingAccept> pendingAccepts;
  std::unordered_map<XChannel *, BarexComm *> channelComm;
  std::map<uintptr_t, BarexMr *> mrByBase;

  std::mt19937_64 rng{std::random_device{}()};
  BarexHelloCleanup helloCleanup;
};

static BarexRuntime *gBarexRuntime = nullptr;
static std::mutex gBarexRuntimeMu;

static void barexCompleteRequest(BarexRequest *request, flagcxResult_t result) {
  request->result.store(result, std::memory_order_relaxed);
  request->state.store(result == flagcxSuccess ? BAREX_REQ_DONE
                                               : BAREX_REQ_ERROR,
                       std::memory_order_release);
}

static void barexReleaseRequest(BarexRequest *request) {
  request->callback.reset();
  request->lane = nullptr;
  request->closingLane = nullptr;
  request->uncertain = false;
  request->pendingPolls = 0;
  request->ctsBuffer = nullptr;
  request->abandonedBatch.reset();
  request->size = 0;
  request->result.store(flagcxSuccess, std::memory_order_relaxed);
  request->state.store(BAREX_REQ_FREE, std::memory_order_release);
}

// Unpublished slots belong to the submitting thread. A batch reserves its
// pointer array before taking slots, so rollback itself never allocates.
struct flagcxBarexRequestGuard {
  explicit flagcxBarexRequestGuard(BarexRequest *req)
      : single(req), slots(&single), count(1) {}
  flagcxBarexRequestGuard(BarexRequest **requests, int n)
      : slots(requests), count(n) {}
  flagcxBarexRequestGuard(const flagcxBarexRequestGuard &) = delete;
  flagcxBarexRequestGuard &operator=(const flagcxBarexRequestGuard &) = delete;
  ~flagcxBarexRequestGuard() {
    for (int i = 0; i < count; ++i)
      barexReleaseRequest(slots[i]);
  }
  void publish() { count = 0; }

  BarexRequest *single = nullptr;
  BarexRequest **slots;
  int count;
};

// Conflicting submit and callback results, or a status conversion failure,
// cannot tell us whether the peer saw the CTS.
enum class BarexCompletion { known, unknown, abandoned };

static void barexCompleteCts(BarexRequest *req, flagcxResult_t status,
                             BarexCompletion completion) {
  if (completion == BarexCompletion::unknown || status == flagcxSuccess) {
    // Preserve the original error until the immediate or channel retirement.
    req->result.store(status, std::memory_order_relaxed);
    int expected = BAREX_REQ_WAIT_CTS;
    const int next = completion == BarexCompletion::unknown
                         ? BAREX_REQ_CTS_UNKNOWN
                         : BAREX_REQ_WAIT_IMM;
    if (req->state.compare_exchange_strong(expected, next))
      return;
    // The immediate arrived first. The slot has not been returned to Test.
    if (expected != BAREX_REQ_IMM_RECEIVED)
      return;
  } else if (req->state.load(std::memory_order_acquire) !=
             BAREX_REQ_IMM_RECEIVED) {
    req->comm->recvStopRequested.store(true, std::memory_order_release);
  }
  barexCompleteRequest(req, status);
}

// Close() still permits remote writes. For a lost CTS, stop the accepted
// channel once all submissions have returned. Keep all receive buffers pinned
// until the SDK drops its shared channel or previously confirmed DEAD.
static bool barexReceiveChannelDead(BarexComm *comm,
                                    bool stop = false) noexcept {
  try {
    std::lock_guard<std::mutex> lock(comm->recvStopMu);
    if (comm->recvStopping)
      return comm->retiringChannel.expired();
    if (!comm->recvChannel)
      return false;
    if (comm->recvChannel->IsDead())
      return true;
    if (!stop)
      return false;
    {
      std::lock_guard<std::mutex> lk(comm->callbackMu);
      if (comm->activeSubmissions || comm->state.load() == BAREX_COMM_ACTIVE)
        return false;
    }
    auto channel = std::move(comm->recvChannel);
    comm->retiringChannel = channel;
    comm->recvStopping = true;
    // Remove the raw routing key while the channel is still alive. A later
    // allocation can reuse this address before the old comm is closed.
    {
      std::lock_guard<std::mutex> lk(comm->runtime->mu);
      auto &bindings = comm->runtime->channelComm;
      auto it = bindings.find(channel.get());
      if (it != bindings.end() && it->second == comm)
        bindings.erase(it);
    }
    if (channel->Destroy() != accl::barex::BAREX_SUCCESS)
      WARN("NET/BAREX : uncertain CTS channel teardown, retaining buffers");
  } catch (...) {
    WARN("NET/BAREX : failed to confirm receive channel retirement");
  }
  return false;
}

flagcxBarexSubmission::~flagcxBarexSubmission() {
  if (result != flagcxSuccess)
    return;
  {
    std::lock_guard<std::mutex> lk(comm->callbackMu);
    if (--comm->activeSubmissions)
      return;
    if (comm->state.load(std::memory_order_acquire) == BAREX_COMM_CLOSING) {
      comm->callbackCv.notify_all();
      return; // Close will drive retirement.
    }
    if (comm->isSend ||
        !comm->recvStopRequested.load(std::memory_order_acquire))
      return;
    // A rejected CTS has no published request to drive Test. Keep the comm
    // alive across the unlocked SDK call, even if Close races this handoff.
    ++comm->activeCallbacks;
  }
  (void)barexReceiveChannelDead(comm, true);
  comm->endCallback();
}

// An uncertain CTS remains visible in its slot until an IMM proves delivery
// or the lane stops. Any poller can make progress, even during cancellation.
static void barexProgressReceiveStop(BarexComm *comm) noexcept {
  const int commState = comm->state.load(std::memory_order_acquire);
  if (comm->isSend || commState == BAREX_COMM_ACTIVE)
    return;
  if (comm->recvStopRequested.load(std::memory_order_acquire)) {
    (void)barexReceiveChannelDead(comm, true);
    return;
  }
  for (auto &req : comm->requests) {
    const int state = req.state.load(std::memory_order_acquire);
    // After a failure (including a detached CTS callback failure), Test
    // cannot detach another delivered CTS. Its callback may need Destroy.
    // Keep waiting for a late IMM on ordinary receives until close.
    if (state == BAREX_REQ_IMM_RECEIVED ||
        (commState == BAREX_COMM_CLOSING && state == BAREX_REQ_WAIT_CTS) ||
        state == BAREX_REQ_CTS_UNKNOWN || state == BAREX_REQ_CTS_ABANDONED) {
      (void)barexReceiveChannelDead(comm, true);
      return;
    }
  }
}

static void barexReleaseCtsBuffer(BarexComm *comm, char *buffer) noexcept {
  try {
    if (comm->runtime->mempool->ReleaseBuffer(buffer, accl::barex::CPU) !=
        accl::barex::BAREX_SUCCESS)
      comm->fail(flagcxSystemError);
  } catch (...) {
    comm->fail(flagcxSystemError);
  }
}

// Test only sees a published request after Send returned. The callback claims
// first, then takes mu to check for detachment before touching the slot.
static void barexDetachDeliveredCts(BarexRequest *req) noexcept {
  auto *comm = req->comm;
  auto callback = req->callback.lock();
  if (!callback || !req->ctsBuffer)
    return;
  try {
    std::lock_guard<std::mutex> lock(comm->mu);
    if (callback->claimed.load() || comm->state.load() != BAREX_COMM_ACTIVE)
      return;
    if (comm->detachedCts.size() < kMaxRequests &&
        comm->detachedCts
            .emplace(req->ctsBuffer, BarexComm::DetachedCts{callback, false})
            .second) {
      barexCompleteRequest(req, flagcxSuccess);
      return;
    }
  } catch (...) {
    // Keep the slot and its callback paired if tracking failed.
  }
  comm->fail(flagcxSystemError);
  comm->recvStopRequested.store(true, std::memory_order_release);
}

// Stop the channel before reclaiming control buffers without a callback.
// A successful claim after the fence prevents a late SDK copy from accessing
// the communicator. A callback already running owns its own cleanup.
static bool barexCloseDetachedCts(BarexComm *comm) {
  {
    std::lock_guard<std::mutex> lock(comm->mu);
    if (comm->detachedCts.empty())
      return true;
  }
  if (!barexReceiveChannelDead(comm, true))
    return false;
  for (;;) {
    char *buffer;
    bool claimed = false;
    {
      std::lock_guard<std::mutex> lock(comm->mu);
      if (comm->detachedCts.empty())
        return true;
      auto it = comm->detachedCts.begin();
      buffer = it->first;
      if (!it->second.abandoned) {
        auto callback = it->second.callback.lock();
        if (!callback || callback->claimed.exchange(true))
          return false;
        claimed = true;
      }
      comm->detachedCts.erase(it);
    }
    barexReleaseCtsBuffer(comm, buffer);
    if (claimed)
      comm->endCallback();
  }
}

// Never call the SDK from destruction of its callback (possibly under SDK
// locks). Test or close must confirm local quiescence on the actual lane.
// A drained send queue alone says nothing about a peer authorized by CTS.
static bool barexRetireAbandoned(BarexRequest *req, int state) noexcept {
  auto *comm = req->comm;
  {
    std::lock_guard<std::mutex> lk(comm->callbackMu);
    if (comm->activeSubmissions)
      return false;
  }
  if (state == BAREX_REQ_CTS_ABANDONED) {
    if (!barexReceiveChannelDead(comm, true))
      return false;
  } else if (req->closingLane) {
    if (*req->closingLane != BarexLaneClose::Retired)
      return false;
  } else {
    try {
      if (req->abandonedBuffer) {
        // The IMM arrived before the CTS callback disappeared. Only the
        // local control send remains, unless a sibling stopped the lane.
        std::lock_guard<std::mutex> lock(comm->recvStopMu);
        if (comm->recvStopping) {
          if (!comm->retiringChannel.expired())
            return false;
        } else if (!comm->recvChannel ||
                   (!comm->recvChannel->IsDead() &&
                    !comm->recvChannel->NoInflightWorkRequest()))
          return false;
      } else if (!req->lane ||
                 (!req->lane->IsDead() && !req->lane->NoInflightWorkRequest()))
        return false;
    } catch (...) {
      return false;
    }
  }
  if (req->abandonedBuffer) {
    barexReleaseCtsBuffer(comm, req->abandonedBuffer);
    req->abandonedBuffer = nullptr;
  }
  // Close may have to retry a later slot. Publish the terminal error now
  // so both Close and Test skip this cleanup on subsequent visits.
  barexCompleteRequest(req, flagcxSystemError);
  return true;
}

static void barexCompleteData(BarexRequest *req, flagcxResult_t status,
                              BarexCompletion completion,
                              const std::shared_ptr<void> &batch = {}) {
  if (completion != BarexCompletion::abandoned) {
    barexCompleteRequest(req, status);
    return;
  }
  req->abandonedBatch = batch;
  req->state.store(BAREX_REQ_ABANDONED, std::memory_order_release);
}

// The submitter holds a reference until the synchronous result is known.
// Rejection, completion, abandonment and the last copy's destructor race
// for one claim. Late SDK copies can only inspect that claim after close.
template <typename Complete>
struct BarexCallback final : BarexCallbackControl {
  BarexComm *comm;
  Complete complete;

  BarexCallback(BarexComm *c, Complete fn) : comm(c), complete(std::move(fn)) {}
  ~BarexCallback() override { abandon(); }

  void abandon() override {
    if (!claimed.exchange(true)) {
      comm->fail(flagcxSystemError);
      // Transfer batch pins to the slots. An SDK copy can outlive the comm.
      auto notify = std::move(complete);
      notify(flagcxSystemError, BarexCompletion::abandoned);
      comm->endCallback();
    }
  }

  // The second arrival publishes. An inline callback cannot report success
  // until the synchronous submit has also succeeded. Neither side waits.
  std::atomic<bool> arrived{false};
  flagcxResult_t submitted = flagcxSuccess;
  flagcxResult_t completed = flagcxSystemError;
  BarexCompletion completion = BarexCompletion::known;

  void arrive() {
    if (!arrived.exchange(true, std::memory_order_acq_rel))
      return;
    if (submitted != flagcxSuccess) {
      // The peer may already have observed a successful CTS. An ambiguous
      // completion must wait for the immediate or a receive-channel fence.
      completed = submitted;
      completion = BarexCompletion::unknown;
    }
    if (completed != flagcxSuccess)
      comm->fail(completed);
    complete(completed, completion);
    comm->endCallback();
  }

  void finish(Status &status) {
    if (claimed.exchange(true))
      return;
    try {
      completed = barexStatus(status);
    } catch (...) {
      completion = BarexCompletion::unknown;
    }
    if (completed == flagcxInProgress)
      completed = flagcxInternalError;
    arrive();
  }
};

template <typename Submit, typename Complete>
static flagcxResult_t barexSubmit(BarexComm *comm, BarexRequest **slots,
                                  int count, XChannel *lane, Submit submit,
                                  Complete complete) {
  auto callback =
      std::make_shared<BarexCallback<Complete>>(comm, std::move(complete));
  DoneCallback done = [callback](Status status) { callback->finish(status); };
  if (!comm->beginCallback())
    return comm->submissionStatus();
  callback->claimed.store(false);

  flagcxResult_t result = flagcxSuccess;
  bool uncertain = false;
  try {
    result = barexResult(submit(std::move(done)));
  } catch (...) {
    uncertain = true;
    result = flagcxSystemError;
  }
  if (result != flagcxSuccess) {
    if (!uncertain && !callback->claimed.exchange(true)) {
      // Rejection before any callback: the caller still owns all slots.
      comm->fail(result);
      comm->endCallback();
      return result;
    }
    // A callback raced a rejection, or Submit threw after accepting work.
    // Publishing a retry here could post the same transfer twice.
    callback->submitted =
        result == flagcxInProgress ? flagcxInternalError : result;
    comm->fail(callback->submitted);
    if (uncertain && !lane)
      callback->abandon();
  }
  if (!callback->claimed.load()) {
    for (int i = 0; i < count; ++i) {
      slots[i]->lane = lane;
      slots[i]->callback = callback;
      slots[i]->uncertain = uncertain;
    }
  }
  callback->arrive();
  return flagcxSuccess;
}

// A live lane can retain a callback after a throwing data submission. With
// submissions stopped, use the same local DMA fence as barexRetireAbandoned.
// An idle queue alone cannot cancel an ordinary callback or a receive.
static void barexCancelStoppedCallback(BarexRequest &req) noexcept {
  auto callback = req.callback.lock();
  if (!callback || callback->claimed.load())
    return;
  if (req.closingLane) {
    if (*req.closingLane == BarexLaneClose::Retired)
      callback->abandon();
    return;
  }
  try {
    const bool uncertainData = req.lane && req.uncertain;
    if (uncertainData) {
      std::lock_guard<std::mutex> lk(req.comm->callbackMu);
      if (req.comm->activeSubmissions)
        return;
    }
    const bool stopped =
        req.lane ? req.lane->IsDead() ||
                       (uncertainData && req.lane->NoInflightWorkRequest())
                 : barexReceiveChannelDead(req.comm);
    if (stopped)
      callback->abandon();
  } catch (...) {
    // No confirmation. Keep the callback and its request alive for retry.
  }
}

template <typename Submit>
static flagcxResult_t barexSubmitSingle(BarexRequest *req, XChannel *channel,
                                        Submit submit) {
  return barexSubmit(req->comm, &req, 1, channel, submit,
                     [req](flagcxResult_t result, BarexCompletion completion) {
                       barexCompleteData(req, result, completion);
                     });
}

class BarexNetCallback : public XChannelCallback {
public:
  explicit BarexNetCallback(BarexRuntime *runtime) : runtime_(runtime) {}

  void OnRecvCall(XChannel *channel, char *buf, size_t len,
                  x_msg_header header) override {
    (void)header;
    if (buf == nullptr || len < sizeof(uint32_t))
      return;
    uint32_t type = 0;
    memcpy(&type, buf, sizeof(type));

    if (type == BAREX_MSG_HELLO && len >= sizeof(BarexHelloMsg)) {
      BarexHelloMsg hello;
      memcpy(&hello, buf, sizeof(hello));
      uint32_t channelCount = 0;
      uint32_t lane = 0;
      const flagcxResult_t geometryResult =
          flagcxBarexRuntimeDecodeHelloGeometry(hello.pad, &channelCount,
                                                &lane);
      bool accepted = false;
      {
        std::lock_guard<std::mutex> lk(runtime_->mu);
        auto it = runtime_->pendingAccepts.find(hello.commId);
        if (it != runtime_->pendingAccepts.end() &&
            channel->GetLocalNicId() == it->second.nicId &&
            geometryResult == flagcxSuccess &&
            channelCount == it->second.expectedChannels &&
            lane < it->second.channels.size() &&
            it->second.channels[lane] == nullptr) {
          it->second.channels[lane] = channel;
          accepted = true;
        } else if (it != runtime_->pendingAccepts.end()) {
          it->second.firstError = geometryResult == flagcxSuccess
                                      ? flagcxRemoteError
                                      : geometryResult;
        }
      }
      if (!accepted) {
        WARN("NET/BAREX : rejected HELLO commId 0x%llx geometry=0x%x",
             (unsigned long long)hello.commId, hello.pad);
        channel->Destroy();
      }
      return;
    }

    if (type == BAREX_MSG_CTS && len >= sizeof(BarexCtsMsg)) {
      BarexCtsMsg cts;
      memcpy(&cts, buf, sizeof(cts));
      BarexComm *comm = nullptr;
      {
        std::lock_guard<std::mutex> lk(runtime_->mu);
        auto it = runtime_->channelComm.find(channel);
        if (it != runtime_->channelComm.end() && it->second->beginCallback())
          comm = it->second;
      }
      if (comm == nullptr) {
        WARN("NET/BAREX : CTS on unbound channel %p", (void *)channel);
        return;
      }
      try {
        std::lock_guard<std::mutex> lk(comm->mu);
        if (!comm->ctsPending.emplace(cts.seq, cts).second)
          comm->fail(flagcxRemoteError);
      } catch (...) {
        comm->fail(flagcxSystemError);
      }
      // Dropping the last reference can allow close to delete comm.
      comm->endCallback();
      return;
    }

    WARN("NET/BAREX : unknown ctrl message type 0x%x len %zu", type, len);
  }

  void OnImmRecvCall(XChannel *channel, uint32_t imm) override {
    BarexComm *comm = nullptr;
    {
      std::lock_guard<std::mutex> lk(runtime_->mu);
      auto it = runtime_->channelComm.find(channel);
      if (it != runtime_->channelComm.end() &&
          it->second->beginCallback(/*completion=*/true))
        comm = it->second;
    }
    if (comm == nullptr)
      return;
    const uint32_t slot = imm & kImmSlotMask;
    if (slot >= kMaxRequests) {
      comm->endCallback();
      return;
    }
    BarexRequest *req = &comm->requests[slot];
    // Write-with-imm orders the payload first. Let the last of the CTS
    // callback and immediate publish the terminal state exactly once.
    int expected = BAREX_REQ_WAIT_CTS;
    if (!req->state.compare_exchange_strong(expected, BAREX_REQ_IMM_RECEIVED)) {
      if (expected == BAREX_REQ_CTS_ABANDONED)
        req->state.compare_exchange_strong(expected, BAREX_REQ_ABANDONED);
      else if ((expected == BAREX_REQ_WAIT_IMM ||
                expected == BAREX_REQ_CTS_UNKNOWN) &&
               req->state.compare_exchange_strong(expected,
                                                  BAREX_REQ_COMPLETING))
        barexCompleteRequest(req, static_cast<flagcxResult_t>(req->result.load(
                                      std::memory_order_relaxed)));
    }
    comm->endCallback();
  }

private:
  BarexRuntime *runtime_;
};

/* Cheap probe used by init()/devices(): device list only, no contexts. */
static flagcxResult_t barexProbeDevices(int *ndev) {
  /* Align ACCL's NIC indexing with FLAGCX_IB_HCA so rkey vectors agree
     between peers (same seeding as the P2P-engine ACCL transport). */
  const char *hca = flagcxGetEnv("FLAGCX_IB_HCA");
  if (hca != nullptr && flagcxGetEnv("ACCL_USE_NICS") == nullptr) {
    setenv("ACCL_USE_NICS", hca, 0);
    INFO(FLAGCX_INIT | FLAGCX_NET,
         "NET/BAREX : ACCL_USE_NICS=%s (from FLAGCX_IB_HCA)", hca);
  }
  XDeviceManager *mgr = nullptr;
  if (XDeviceManager::Singleton(mgr) != accl::barex::BAREX_SUCCESS ||
      mgr == nullptr)
    return flagcxInternalError;
  std::vector<XDevice *> devs = mgr->AllDevices();
  if (devs.empty() || (int)devs.size() > kMaxNics)
    return flagcxInternalError;
  if (ndev != nullptr)
    *ndev = (int)devs.size();
  return flagcxSuccess;
}

// The v1 plugin ABI has no shutdown hook. Retain exactly one reference to
// the DSO containing this runtime before starting any process-lifetime work,
// even if a later SDK initialization step fails. A statically linked copy
// in the main executable cannot be unloaded.
static bool barexPinRuntime() {
  Dl_info info{};
  if (!dladdr(&gBarexRuntime, &info) || !info.dli_fname)
    return false;
  if (dlopen(info.dli_fname, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD))
    return true;
  struct stat self {
  }, image{};
  return stat("/proc/self/exe", &self) == 0 &&
         stat(info.dli_fname, &image) == 0 && self.st_dev == image.st_dev &&
         self.st_ino == image.st_ino;
}

// Registration needs the full device list and mempool, but no I/O contexts.
static flagcxResult_t barexRuntimeStart(BarexRuntime **out) {
  std::lock_guard<std::mutex> lk(gBarexRuntimeMu);
  if (gBarexRuntime != nullptr && gBarexRuntime->started) {
    *out = gBarexRuntime;
    return flagcxSuccess;
  }

  auto *runtime = gBarexRuntime != nullptr ? gBarexRuntime : new BarexRuntime();
  gBarexRuntime = runtime;

  XDeviceManager *mgr = nullptr;
  if (XDeviceManager::Singleton(mgr) != accl::barex::BAREX_SUCCESS ||
      mgr == nullptr) {
    WARN("NET/BAREX : XDeviceManager unavailable");
    return flagcxInternalError;
  }
  runtime->devs = mgr->AllDevices();
  if (runtime->devs.empty() || runtime->devs.size() > kMaxNics) {
    WARN("NET/BAREX : invalid device count %zu", runtime->devs.size());
    return flagcxInternalError;
  }

  static const bool pinned = barexPinRuntime();
  if (!pinned) {
    WARN("NET/BAREX : cannot retain runtime library");
    return flagcxSystemError;
  }

  // Reserve the cleanup worker before allocating SDK resources. The SDK
  // client pool must be free to complete the requests being retired.
  if (!runtime->helloCleanup.worker.joinable()) {
    try {
      runtime->helloCleanup.worker =
          std::thread(&BarexHelloCleanup::run, &runtime->helloCleanup);
    } catch (...) {
      WARN("NET/BAREX : cannot start HELLO cleanup worker");
      return flagcxSystemError;
    }
  }

  if (!runtime->mempool) {
    XSimpleMempool *pool = nullptr;
    BarexResult r =
        XSimpleMempool::NewInstance(pool, "flagcx-net-barex", runtime->devs);
    if (r != accl::barex::BAREX_SUCCESS || !pool) {
      WARN("NET/BAREX : mempool: %s", bxstr(r));
      return flagcxInternalError;
    }
    runtime->mempool = pool;
  }
  const int workers = barexWorkerCount(flagcxP2pGlobalConfig());
  auto ensurePool = [workers](XThreadpool *&pool, const char *name) {
    if (pool)
      return true;
    XThreadpool *created = nullptr;
    if (XThreadpool::NewInstance(created, workers, name) !=
            accl::barex::BAREX_SUCCESS ||
        !created)
      return false;
    pool = created;
    return true;
  };
  if (!ensurePool(runtime->tpServer, "flagcx-barex-server") ||
      !ensurePool(runtime->tpClient, "flagcx-barex-client")) {
    WARN("NET/BAREX : cannot create callback thread pools");
    return flagcxInternalError;
  }

  const size_t count = runtime->devs.size();
  runtime->serverCtxs.resize(count);
  runtime->clientCtxs.resize(count);
  runtime->listeners.resize(count);
  runtime->connectors.resize(count);
  runtime->barexPorts.resize(count);

  /* OOB IP for handles: same interface bootstrap uses */
  bootstrapNetInit();
  union flagcxSocketAddress *ifAddr = bootstrapGetNetIfAddr();
  if (ifAddr == nullptr) {
    WARN("NET/BAREX : no OOB interface");
    return flagcxInternalError;
  }
  memcpy(&runtime->ifAddr, ifAddr, sizeof(runtime->ifAddr));

  runtime->started = true;
  INFO(FLAGCX_INIT | FLAGCX_NET,
       "NET/BAREX : runtime up with %zu available devices",
       runtime->devs.size());
  *out = runtime;
  return flagcxSuccess;
}

// The SDK factories take an output reference. Clean up partially started
// objects in reverse order, including failed port attempts.
template <typename T>
struct BarexStaged {
  BarexStaged() = default;
  BarexStaged(const BarexStaged &) = delete;
  BarexStaged &operator=(const BarexStaged &) = delete;
  T *ptr = nullptr;
  ~BarexStaged() {
    if (ptr) {
      ptr->Shutdown();
      ptr->WaitStop();
      delete ptr;
    }
  }
  T *release() {
    T *result = ptr;
    ptr = nullptr;
    return result;
  }
};

static flagcxResult_t barexEnsureEndpoint(BarexRuntime *runtime, int dev) {
  if (dev < 0 || dev >= static_cast<int>(runtime->devs.size()))
    return flagcxInvalidArgument;
  std::lock_guard<std::mutex> lock(runtime->endpointMu[dev]);
  if (runtime->listeners[dev])
    return flagcxSuccess;

  // Never hold the callback map lock while starting or stopping SDK objects.
  XDevice *device = runtime->devs[dev];
  ContextConfig cfg = XConfigUtil::DefaultContextConfig();
  auto start = [&](XContext *&ctx, XThreadpool *pool) {
    return XContext::NewInstance(ctx, cfg, new BarexNetCallback(runtime),
                                 device, runtime->mempool,
                                 pool) == accl::barex::BAREX_SUCCESS &&
           ctx && ctx->Start() == accl::barex::BAREX_SUCCESS;
  };
  BarexStaged<XContext> server, client;
  if (!start(server.ptr, runtime->tpServer) ||
      !start(client.ptr, runtime->tpClient)) {
    WARN("NET/BAREX : cannot start contexts on dev %d", dev);
    return flagcxInternalError;
  }

  BarexStaged<XConnector> connector;
  if (XConnector::NewInstance(connector.ptr, 2, accl::barex::TIMER_3S,
                              {client.ptr}) != accl::barex::BAREX_SUCCESS ||
      !connector.ptr) {
    WARN("NET/BAREX : cannot create connector on dev %d", dev);
    return flagcxInternalError;
  }
  const int base = 19000 + (getpid() % 4096) + dev * 96;
  for (int attempt = 0; attempt < 32; ++attempt) {
    const int port = base + attempt * 3;
    BarexStaged<XListener> listener;
    if (XListener::NewInstance(listener.ptr, 2, port, accl::barex::TIMER_3S,
                               {server.ptr}) != accl::barex::BAREX_SUCCESS ||
        !listener.ptr || listener.ptr->Listen() != accl::barex::BAREX_SUCCESS)
      continue;
    runtime->serverCtxs[dev] = server.release();
    runtime->clientCtxs[dev] = client.release();
    runtime->connectors[dev] = connector.release();
    runtime->barexPorts[dev] = port;
    runtime->listeners[dev] = listener.release();
    INFO(FLAGCX_INIT | FLAGCX_NET, "NET/BAREX : endpoint ready dev=%d port=%d",
         dev, port);
    return flagcxSuccess;
  }
  WARN("NET/BAREX : no free data port for dev %d", dev);
  return flagcxInternalError;
}

static flagcxResult_t barexInit() {
  if (flagcxParamIbDisable()) {
    INFO(FLAGCX_INIT | FLAGCX_NET, "NET/BAREX : disabled by FLAGCX_IB_DISABLE");
    return flagcxInternalError; /* registry falls through to next slot */
  }
  return barexProbeDevices(nullptr);
}

static flagcxResult_t barexDevices(int *ndev) {
  return barexProbeDevices(ndev);
}

static uint64_t barexNicGuid(const char *name, const char *pciPath) {
  uint64_t hash = 14695981039346656037ULL;
  const char *parts[2] = {name, pciPath};
  for (const char *part : parts) {
    for (const unsigned char *byte =
             reinterpret_cast<const unsigned char *>(part);
         *byte != '\0'; ++byte) {
      hash ^= *byte;
      hash *= 1099511628211ULL;
    }
    hash ^= 0xff;
    hash *= 1099511628211ULL;
  }
  return hash == 0 ? 1 : hash;
}

static flagcxResult_t barexGetProperties(int dev, void *props) {
  if (props == nullptr || dev < 0 || dev >= kMaxNics)
    return flagcxInvalidArgument;
  auto *p = static_cast<flagcxNetProperties_v1_t *>(props);
  memset(p, 0, sizeof(*p));

  static char devName[kMaxNics][64];
  static char pciPath[kMaxNics][PATH_MAX];
  static bool propertiesReady[kMaxNics] = {};
  static std::mutex propertiesMu;
  XDeviceManager *mgr = nullptr;
  if (XDeviceManager::Singleton(mgr) != accl::barex::BAREX_SUCCESS ||
      mgr == nullptr)
    return flagcxInternalError;
  std::vector<XDevice *> devs = mgr->AllDevices();
  if (dev >= (int)devs.size())
    return flagcxInvalidArgument;

  std::lock_guard<std::mutex> lk(propertiesMu);
  if (!propertiesReady[dev]) {
    snprintf(devName[dev], sizeof(devName[dev]), "%s",
             devs[dev]->GetName().c_str());
    char sysfsPath[PATH_MAX];
    snprintf(sysfsPath, sizeof(sysfsPath), "/sys/class/infiniband/%s/device",
             devName[dev]);
    char *resolved = realpath(sysfsPath, nullptr);
    if (resolved == nullptr) {
      WARN("NET/BAREX : cannot resolve PCI path for %s (%s)", devName[dev],
           sysfsPath);
      return flagcxSystemError;
    }
    snprintf(pciPath[dev], sizeof(pciPath[dev]), "%s", resolved);
    free(resolved);
    propertiesReady[dev] = true;
  }
  p->name = devName[dev];
  p->pciPath = pciPath[dev];
  // NIC identity must remain stable when processes enumerate devices in a
  // different order. PXN reserves zero for an unknown identity.
  p->guid = barexNicGuid(devName[dev], pciPath[dev]);
  p->ptrSupport = FLAGCX_PTR_HOST | FLAGCX_PTR_CUDA;
  p->regIsGlobal = 1; /* MRs live in the runtime-wide mempool */
  p->speed = (int)flagcxParamBarexSpeed();
  p->port = 1;
  p->latency = 0;
  p->maxComms = 65536;
  p->maxRecvs = 1; /* proxy path always posts irecv(n=1) */
  p->netDeviceType = FLAGCX_NET_DEVICE_HOST;
  p->netDeviceVersion = FLAGCX_NET_DEVICE_INVALID_VERSION;
  return flagcxSuccess;
}

static void
barexCloseConnectorChannels(BarexRuntime *runtime, int connectorDev,
                            const std::vector<XChannel *> &channels) {
  if (runtime == nullptr || connectorDev < 0 ||
      connectorDev >= static_cast<int>(runtime->connectors.size()))
    return;
  for (XChannel *channel : channels) {
    if (channel == nullptr)
      continue;
    try {
      BarexResult result = runtime->connectors[connectorDev]->CloseChannel(
          channel, [channel](Status status) {
            try {
              if (!status.IsOk())
                WARN("NET/BAREX : CloseChannel failed: %s",
                     status.ErrMsg().c_str());
            } catch (...) {
              WARN("NET/BAREX : cannot read CloseChannel status");
            }
            try {
              channel->Destroy();
            } catch (...) {
              WARN("NET/BAREX : channel destruction threw");
            }
          });
      // Match the existing BAREX lifetime contract: a synchronous failure does
      // not authorize Destroy(), because CloseChannel may still be cleaning the
      // channel and no completion callback is guaranteed.
      if (result != accl::barex::BAREX_SUCCESS)
        WARN("NET/BAREX : CloseChannel sync error: %s", bxstr(result));
    } catch (...) {
      WARN("NET/BAREX : CloseChannel threw with unknown ownership");
    }
  }
}

// Send only auto-releases on success. Own the buffer on both outcomes,
// including inline completion and synchronous rejection.
static void barexCompleteHello(const std::shared_ptr<BarexConnectState> &st,
                               uint32_t lane, bool success) {
  char *buffer = st->helloBuffers[lane].exchange(nullptr);
  if (!buffer)
    return;
  try {
    if (st->runtime->mempool->ReleaseBuffer(buffer, accl::barex::CPU) !=
        accl::barex::BAREX_SUCCESS)
      success = false;
  } catch (...) {
    success = false;
  }
  if (!success)
    st->helloFailed.store(true, std::memory_order_release);
  st->helloDone.fetch_add(1, std::memory_order_release);
}

// CloseAndDeleteChannel is a local-only teardown. Until it succeeds the SDK
// can still own the HELLO payload. A late completion may race the final
// exchange in barexCompleteHello, but never touches the channel or comm.
static bool barexRetireHellos(const std::shared_ptr<BarexConnectState> &st) {
  auto *connector = st->runtime->connectors[st->connectorDev];
  bool retry = false;
  for (uint32_t lane = 0; lane < st->helloStarted; ++lane) {
    XChannel *&channel = st->channels[lane];
    if (!channel)
      continue;
    try {
      const auto result = connector->CloseAndDeleteChannel(channel);
      if (result == accl::barex::BAREX_SUCCESS) {
        channel = nullptr;
        barexCompleteHello(st, lane, false);
        continue;
      }
      if (result == accl::barex::BAREX_ERR_CHANNEL_STAT) {
        retry = true;
        continue;
      }
      WARN("NET/BAREX : HELLO channel cleanup failed: %s", bxstr(result));
    } catch (...) {
      WARN("NET/BAREX : HELLO channel cleanup threw");
    }
    // Only CHANNEL_STAT guarantees that the raw handle can be retried.
    // With unknown ownership, leave the buffer pinned for a late callback.
    channel = nullptr;
  }
  return !retry;
}

static void
barexFinishAbandonedConnect(const std::shared_ptr<BarexConnectState> &state);

void BarexHelloCleanup::run() {
  for (;;) {
    std::shared_ptr<BarexConnectState> batch;
    {
      std::unique_lock<std::mutex> lock(mu);
      cv.wait(lock, [this] { return stopping || pending; });
      if (stopping)
        return;
      batch = std::move(pending);
    }
    // Give every connection a turn even if one lane stays busy.
    bool retry = false;
    while (batch) {
      auto st = std::move(batch);
      batch = std::move(st->nextCleanup);
      if (st->cleanupConnect) {
        st->cleanupConnect = false;
        barexFinishAbandonedConnect(st);
      } else if (!barexRetireHellos(st)) {
        enqueue(st);
        retry = true;
      }
    }
    if (retry)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}

static void
barexCleanupAbandonedConnect(const std::shared_ptr<BarexConnectState> &state,
                             bool fromCallback = false) {
  // Pair the last completion with abandonment. At least one side observes
  // the other even when reset races the final callback destructor.
  if (!state || !state->abandoned.load() ||
      state->connectDone.load() < state->connectStarted)
    return;

  bool expected = false;
  if (!state->cleanupStarted.compare_exchange_strong(expected, true,
                                                     std::memory_order_acq_rel))
    return;

  if (fromCallback) {
    state->cleanupConnect = true;
    state->runtime->helloCleanup.enqueue(state);
    return;
  }
  barexFinishAbandonedConnect(state);
}

static void
barexFinishAbandonedConnect(const std::shared_ptr<BarexConnectState> &state) {
  if (state->comm != nullptr) {
    state->comm->state.store(BAREX_COMM_CLOSING, std::memory_order_release);
    if (state->runtime != nullptr) {
      std::lock_guard<std::mutex> lk(state->runtime->mu);
      auto &bindings = state->runtime->channelComm;
      for (XChannel *channel : state->comm->channels) {
        auto it = bindings.find(channel);
        if (it != bindings.end() && it->second == state->comm)
          bindings.erase(it);
      }
    }
    state->comm->waitCallbacks();
    // Each lane has exactly one close owner. Only unresolved sends need
    // confirmed deletion. Completed lanes retain normal peer notification.
    bool defer = false;
    for (uint32_t lane = 0; lane < state->helloStarted; ++lane) {
      if (state->helloBuffers[lane].load()) {
        state->comm->channels[lane] = nullptr;
        defer = true;
      } else {
        state->channels[lane] = nullptr;
      }
    }
    barexCloseConnectorChannels(state->runtime, state->connectorDev,
                                state->comm->channels);
    delete state->comm;
    state->comm = nullptr;
    if (defer) {
      state->runtime->helloCleanup.enqueue(state);
      return;
    }
  } else {
    barexCloseConnectorChannels(state->runtime, state->connectorDev,
                                state->channels);
  }
  state->channels.clear();
}

// All SDK copies share a single completion. Losing the last copy counts as
// failure. No channel teardown is performed under a callback's SDK locks.
struct BarexConnectCallback {
  std::shared_ptr<BarexConnectState> state;
  uint32_t lane;
  std::atomic<bool> finished{false};

  BarexConnectCallback(const std::shared_ptr<BarexConnectState> &st, uint32_t i)
      : state(st), lane(i) {}
  void finish(XChannel *channel) {
    if (finished.exchange(true))
      return;
    if (channel)
      state->channels[lane] = channel;
    else
      state->connectFailed.store(true);
    ++state->connectDone;
    barexCleanupAbandonedConnect(state, true);
  }
  ~BarexConnectCallback() { finish(nullptr); }
};

static flagcxResult_t barexListen(int dev, void *opaqueHandle,
                                  void **listenComm) try {
  if (opaqueHandle == nullptr || listenComm == nullptr)
    return flagcxInvalidArgument;
  *listenComm = nullptr;
  BarexRuntime *e = nullptr;
  FLAGCXCHECK(barexRuntimeStart(&e));
  FLAGCXCHECK(barexEnsureEndpoint(e, dev));

  BarexNetHandle pendingHandle{};
  auto *handle = &pendingHandle;
  memcpy(&handle->connectAddr, &e->ifAddr, sizeof(handle->connectAddr));
  addrSetPort(&handle->connectAddr, e->barexPorts[dev]);

  const auto channels = barexConnectionChannelCount();
  FLAGCXCHECK(flagcxBarexRuntimeEncodeListenGeometry(
      static_cast<uint32_t>(dev), channels, &handle->listenGeometry));
  std::unique_ptr<BarexListenComm> lc(new BarexListenComm());
  lc->runtime = e;
  lc->dev = dev;
  lc->channels = channels;
  {
    std::lock_guard<std::mutex> lk(e->mu);
    do {
      lc->commId = e->rng();
    } while (lc->commId == 0 || e->pendingAccepts.count(lc->commId) != 0);
    PendingAccept pending;
    pending.dev = dev;
    pending.nicId = e->devs[dev]->GetId();
    pending.expectedChannels = lc->channels;
    pending.channels.resize(pending.expectedChannels, nullptr);
    e->pendingAccepts[lc->commId] = std::move(pending);
  }
  handle->commId = lc->commId;
  handle->state = BAREX_CONN_INIT;
  handle->connectState = nullptr;

  memcpy(opaqueHandle, handle, sizeof(*handle));
  *listenComm = lc.release();
  return flagcxSuccess;
} catch (const std::bad_alloc &) {
  return flagcxSystemError;
} catch (...) {
  return flagcxInternalError;
}

/* Non-blocking, resumable: *sendComm stays NULL until the channel is up
   and HELLO delivered; state lives in the handle across retries. */
static flagcxResult_t barexConnectImpl(int dev, void *opaqueHandle,
                                       void **sendComm) {
  if (opaqueHandle == nullptr || sendComm == nullptr)
    return flagcxInvalidArgument;
  *sendComm = nullptr;
  BarexRuntime *e = nullptr;
  FLAGCXCHECK(barexRuntimeStart(&e));
  FLAGCXCHECK(barexEnsureEndpoint(e, dev));
  auto *handle = static_cast<BarexNetHandle *>(opaqueHandle);
  uint32_t remoteChannelCount = 0;
  uint32_t remoteDev = 0;
  FLAGCXCHECK(flagcxBarexRuntimeDecodeListenGeometry(
      handle->listenGeometry, &remoteDev, &remoteChannelCount));
  const uint32_t localChannelCount = barexConnectionChannelCount();
  if (remoteDev >= kMaxNics ||
      flagcxBarexRuntimeValidateChannelCount(remoteChannelCount) !=
          flagcxSuccess ||
      localChannelCount != remoteChannelCount) {
    WARN("NET/BAREX : incompatible Engine geometry local channels=%u remote "
         "channels=%u remote dev=%u",
         localChannelCount, remoteChannelCount, remoteDev);
    return flagcxRemoteError;
  }

  if (handle->state == BAREX_CONN_INIT) {
    auto st = std::make_shared<BarexConnectState>();
    st->runtime = e;
    st->connectorDev = dev;
    st->channelCount = localChannelCount;
    st->channels.resize(localChannelCount, nullptr);
    handle->connectState = new std::shared_ptr<BarexConnectState>(st);

    char ip[64] = {0};
    if (handle->connectAddr.sa.sa_family == AF_INET) {
      inet_ntop(AF_INET, &handle->connectAddr.sin.sin_addr, ip, sizeof(ip));
    } else {
      inet_ntop(AF_INET6, &handle->connectAddr.sin6.sin6_addr, ip, sizeof(ip));
    }
    const int port = ntohs(handle->connectAddr.sa.sa_family == AF_INET
                               ? handle->connectAddr.sin.sin_port
                               : handle->connectAddr.sin6.sin6_port);

    XConnector *con = e->connectors[dev];
    for (uint32_t lane = 0; lane < localChannelCount; ++lane) {
      auto callback = std::make_shared<BarexConnectCallback>(st, lane);
      ++st->connectStarted;
      BarexResult r = con->Connect(std::string(ip), port,
                                   [callback](XChannel *ch, Status status) {
                                     bool ok = false;
                                     try {
                                       ok = status.IsOk();
                                     } catch (...) {
                                     }
                                     callback->finish(ok ? ch : nullptr);
                                   });
      if (r != accl::barex::BAREX_SUCCESS) {
        WARN("NET/BAREX : Connect(%s:%d) lane %u sync error: %s", ip, port,
             lane, bxstr(r));
        st->connectFailed.store(true);
        callback->finish(nullptr);
        break;
      }
    }
    handle->state = BAREX_CONN_CONNECTING;
    return flagcxSuccess; /* in progress */
  }

  auto *holder =
      static_cast<std::shared_ptr<BarexConnectState> *>(handle->connectState);
  if (holder == nullptr || *holder == nullptr)
    return flagcxInternalError;
  std::shared_ptr<BarexConnectState> st = *holder;

  if (handle->state == BAREX_CONN_CONNECTING) {
    if (st->connectDone.load(std::memory_order_acquire) < st->connectStarted)
      return flagcxSuccess;
    if (st->connectFailed.load(std::memory_order_acquire) ||
        st->connectStarted != st->channelCount) {
      WARN("NET/BAREX : channel connect failed (commId 0x%llx)",
           (unsigned long long)handle->commId);
      st->abandoned.store(true);
      barexCleanupAbandonedConnect(st);
      delete holder;
      handle->connectState = nullptr;
      return flagcxInternalError;
    }

    std::unique_ptr<BarexComm> pending(new BarexComm());
    auto *comm = pending.get();
    comm->runtime = e;
    comm->channels = st->channels;
    comm->channel = comm->channels.front();
    comm->commId = handle->commId;
    comm->isSend = true;
    comm->connectorDev = dev;
    // Reset owns the fully initialized comm before the first map allocation.
    st->comm = pending.release();
    {
      std::lock_guard<std::mutex> lk(e->mu);
      for (size_t i = 0; i < comm->channels.size(); ++i) {
        if (!e->channelComm.emplace(comm->channels[i], comm).second) {
          comm->channels[i] = st->channels[i] = nullptr;
          st->connectFailed.store(true);
        }
      }
    }
    if (st->connectFailed.load()) {
      st->abandoned.store(true);
      barexCleanupAbandonedConnect(st);
      delete holder;
      handle->connectState = nullptr;
      return flagcxInternalError;
    }

    for (uint32_t lane = 0; lane < st->channelCount; ++lane) {
      XChannel *ch = comm->channels[lane];
      DoneCallback done;
      std::shared_ptr<BarexHelloCallback> callback;
      try {
        callback = std::make_shared<BarexHelloCallback>(st, lane);
        done = [callback](Status status) {
          bool success = false;
          try {
            success = status.IsOk();
          } catch (...) {
          }
          barexCompleteHello(callback->state, callback->lane, success);
        };
      } catch (...) {
        st->helloFailed.store(true, std::memory_order_release);
        break;
      }
      memp_t msg;
      if (e->mempool->AllocBuffer(msg, sizeof(BarexHelloMsg), accl::barex::CPU,
                                  ch->GetLocalNicId(),
                                  0) != accl::barex::BAREX_SUCCESS) {
        WARN("NET/BAREX : HELLO buffer alloc failed for lane %u", lane);
        st->helloFailed.store(true, std::memory_order_release);
        break;
      }
      BarexHelloMsg hello = {};
      hello.type = BAREX_MSG_HELLO;
      hello.commId = handle->commId;
      if (flagcxBarexRuntimeEncodeHelloGeometry(st->channelCount, lane,
                                                &hello.pad) != flagcxSuccess) {
        e->mempool->ReleaseBuffer(msg.buf, accl::barex::CPU);
        st->helloFailed.store(true, std::memory_order_release);
        break;
      }
      memcpy(msg.buf, &hello, sizeof(hello));
      msg.buf_len = sizeof(hello);
      x_msg_header hdr = {};
      st->helloBuffers[lane].store(msg.buf);
      st->helloStarted++;
      BarexResult r;
      try {
        r = ch->Send(std::move(msg), /*auto_release=*/false, hdr,
                     std::move(done), true);
      } catch (...) {
        // Submission may have succeeded. Only completion or deletion
        // authorizes returning this buffer to the pool.
        st->helloFailed.store(true, std::memory_order_release);
        break;
      }
      if (r != accl::barex::BAREX_SUCCESS) {
        WARN("NET/BAREX : HELLO lane %u send sync error: %s", lane, bxstr(r));
        // An inline callback may already have claimed the buffer.
        st->helloFailed.store(true, std::memory_order_release);
        barexCompleteHello(st, lane, false);
        break;
      }
    }
    handle->state = BAREX_CONN_HELLO;
    return flagcxSuccess; /* in progress */
  }

  const bool pending =
      st->helloDone.load(std::memory_order_acquire) < st->helloStarted;
  if (st->helloFailed.load(std::memory_order_acquire) ||
      st->helloStarted != st->channelCount) {
    WARN("NET/BAREX : HELLO delivery failed");
    st->abandoned.store(true);
    barexCleanupAbandonedConnect(st);
    delete holder;
    handle->connectState = nullptr;
    return flagcxInternalError;
  }
  if (pending)
    return flagcxSuccess;
  *sendComm = st->comm;
  st->comm = nullptr;
  delete holder;
  handle->connectState = nullptr;
  INFO(FLAGCX_NET, "NET/BAREX : sendComm up (commId 0x%llx)",
       (unsigned long long)handle->commId);
  return flagcxSuccess;
}

static flagcxResult_t barexResetConnect(void *opaqueHandle) {
  if (opaqueHandle == nullptr)
    return flagcxInvalidArgument;
  auto *handle = static_cast<BarexNetHandle *>(opaqueHandle);
  auto *holder =
      static_cast<std::shared_ptr<BarexConnectState> *>(handle->connectState);
  if (holder == nullptr) {
    handle->state = BAREX_CONN_INIT;
    return flagcxSuccess;
  }

  std::shared_ptr<BarexConnectState> state = *holder;
  handle->connectState = nullptr;
  handle->state = BAREX_CONN_INIT;
  delete holder;
  if (state != nullptr) {
    state->abandoned.store(true);
    barexCleanupAbandonedConnect(state);
  }
  return flagcxSuccess;
}

static flagcxResult_t barexConnect(int dev, void *opaqueHandle,
                                   void **sendComm) try {
  return barexConnectImpl(dev, opaqueHandle, sendComm);
} catch (const std::bad_alloc &) {
  barexResetConnect(opaqueHandle);
  return flagcxSystemError;
} catch (...) {
  barexResetConnect(opaqueHandle);
  return flagcxInternalError;
}

/* Non-blocking: ready once the connector's HELLO bound a channel. */
static flagcxResult_t barexAccept(void *listenComm, void **recvComm) {
  if (recvComm == nullptr)
    return flagcxInvalidArgument;
  *recvComm = nullptr;
  auto *lc = static_cast<BarexListenComm *>(listenComm);
  if (lc == nullptr)
    return flagcxInternalError;
  BarexRuntime *e = lc->runtime;
  const int dev = lc->dev;
  const uint64_t id = lc->commId;
  // Until publication this attempt owns the entire lane set. Unwind only
  // after releasing the map lock, even if binding a later lane fails.
  auto discard = [](BarexComm *comm) noexcept {
    for (auto *channel : comm->channels) {
      if (!channel)
        continue;
      try {
        channel->Destroy();
      } catch (...) {
        WARN("NET/BAREX : failed to destroy unaccepted channel");
      }
    }
    delete comm;
  };
  std::unique_ptr<BarexComm, decltype(discard)> comm(nullptr, discard);
  try {
    {
      std::lock_guard<std::mutex> lk(e->mu);
      auto it = e->pendingAccepts.find(id);
      if (it == e->pendingAccepts.end())
        return flagcxInternalError;
      if (it->second.firstError != flagcxSuccess)
        return it->second.firstError;
      auto &lanes = it->second.channels;
      if (lanes.empty())
        return flagcxInternalError;
      if (std::find(lanes.begin(), lanes.end(), nullptr) != lanes.end())
        return flagcxSuccess;

      comm.reset(new BarexComm());
      comm->runtime = e;
      comm->commId = id;
      // Allocate replacement slots before taking ownership. Subsequent
      // HELLOs on this listener belong to a different accept attempt.
      comm->channels.resize(lanes.size(), nullptr);
      comm->channels.swap(lanes);
      // Never destroy a previously bound channel or the same lane twice.
      auto &channels = comm->channels;
      bool invalid = false;
      for (auto lane = channels.begin(); lane != channels.end(); ++lane) {
        if (e->channelComm.count(*lane) ||
            std::find(channels.begin(), lane, *lane) != lane) {
          *lane = nullptr;
          invalid = true;
        }
      }
      if (invalid)
        return flagcxInternalError;
      comm->channel = channels.front();
    }

    // Without a retained handle a missing immediate can never be retired.
    if (!e->serverCtxs[dev]->GetSharedChannel(comm->recvChannel,
                                              comm->channel) ||
        !comm->recvChannel)
      return flagcxSystemError;

    std::lock_guard<std::mutex> lk(e->mu);
    size_t bound = 0;
    auto rollback = [&] {
      while (bound)
        e->channelComm.erase(comm->channels[--bound]);
    };
    try {
      for (auto *&channel : comm->channels) {
        if (!e->channelComm.emplace(channel, comm.get()).second) {
          // Another binding took this channel while the lock was released.
          channel = nullptr;
          rollback();
          return flagcxInternalError;
        }
        ++bound;
      }
    } catch (...) {
      rollback();
      throw;
    }
    *recvComm = comm.release();
  } catch (...) {
    return flagcxSystemError;
  }
  INFO(FLAGCX_NET, "NET/BAREX : recvComm up (commId 0x%llx)",
       (unsigned long long)id);
  return flagcxSuccess;
}

// CloseChannel needs its callback to destroy the channel. A data callback
// may itself be retained until destruction, so retire those lanes locally.
// The caller has stopped submissions and serializes this with Test.
static flagcxResult_t barexProgressSendClose(BarexComm *comm) {
  if (!comm->isSend)
    return flagcxSuccess;
  // An ambiguous deletion makes the lane unqueryable. Probe every pending
  // callback first, including siblings that share the same lane.
  for (auto &req : comm->requests) {
    if (!req.lane)
      continue;
    if (req.state.load() == BAREX_REQ_PENDING)
      barexCancelStoppedCallback(req);
    const int state = req.state.load();
    if (state == BAREX_REQ_ABANDONED)
      barexRetireAbandoned(&req, state);
  }
  auto *runtime = comm->runtime;
  if (!runtime || comm->connectorDev < 0 ||
      comm->connectorDev >= static_cast<int>(runtime->connectors.size()))
    return flagcxSuccess;
  auto *connector = runtime->connectors[comm->connectorDev];
  bool retry = false;
  for (size_t i = 0; i < comm->channels.size(); ++i) {
    XChannel *&channel = comm->channels[i];
    if (!channel)
      continue;
    auto &close = comm->sendClose[i];
    if (close == BarexLaneClose::Open) {
      bool needsClose = false;
      for (auto &req : comm->requests) {
        if (req.lane != channel)
          continue;
        // A dropped callback can leave DMA outstanding even when no other
        // request on this lane is waiting for a callback.
        const int state = req.state.load();
        if (state == BAREX_REQ_PENDING || state == BAREX_REQ_ABANDONED) {
          needsClose = true;
          break;
        }
      }
      if (!needsClose)
        continue;
      // Detach every slot on this lane, including abandoned batch members,
      // before a synchronous SDK callback can drop the last reference.
      for (auto &req : comm->requests) {
        if (req.lane == channel) {
          req.closingLane = &close;
          req.lane = nullptr;
        }
      }
      if (comm->channel == channel)
        comm->channel = nullptr;
      std::lock_guard<std::mutex> lock(runtime->mu);
      auto it = runtime->channelComm.find(channel);
      if (it != runtime->channelComm.end() && it->second == comm)
        runtime->channelComm.erase(it);
    }
    // Only CHANNEL_STAT guarantees that another attempt is safe.
    close = BarexLaneClose::Unknown;
    try {
      const auto result = connector->CloseAndDeleteChannel(channel);
      if (result == accl::barex::BAREX_ERR_CHANNEL_STAT) {
        close = BarexLaneClose::Retrying;
        retry = true;
        continue;
      }
      if (result == accl::barex::BAREX_SUCCESS)
        close = BarexLaneClose::Retired;
    } catch (...) {
      // Leave the slots pinned for a late callback.
    }
    channel = nullptr;
    if (close == BarexLaneClose::Unknown) {
      WARN("NET/BAREX : cannot confirm send channel %zu deletion", i);
      comm->fail(flagcxSystemError);
      continue;
    }
    for (auto &req : comm->requests)
      if (req.closingLane == &close)
        barexCancelStoppedCallback(req);
  }
  return retry ? flagcxInProgress : flagcxSuccess;
}

// Permit normal completions and queued submissions to drain first. Neither
// elapsed time nor an idle queue authorizes us to release a successful post.
// Only an SDK completion or confirmed channel retirement can do that.
static void barexProgressP2pDrain(BarexComm *comm, bool madeProgress) {
  using Clock = std::chrono::steady_clock;
  const auto now = Clock::now();
  const bool closing = comm->state.load() == BAREX_COMM_CLOSING;
  if (!closing && (madeProgress || comm->nextCloseProbe == Clock::time_point{}))
    comm->nextCloseProbe = now + std::chrono::seconds(1);
  if (now < comm->nextCloseProbe)
    return;
  if (!closing) {
    // Give busy lanes and failed probes a fresh grace period.
    comm->nextCloseProbe = now + std::chrono::seconds(1);
    // Batch members can share a lane. An idle result is valid only for this
    // pass.
    XChannel *probed[FLAGCX_BAREX_RUNTIME_MAX_CHANNELS];
    size_t nProbed = 0;
    bool abandoned = false;
    for (auto &req : comm->requests) {
      auto *lane = req.lane;
      if (!lane)
        continue;
      const int state = req.state.load();
      // No callback can arrive for this slot. Still give pending siblings
      // their normal idle check before starting channel shutdown.
      if (state == BAREX_REQ_ABANDONED) {
        abandoned = true;
        continue;
      }
      if (state != BAREX_REQ_PENDING)
        continue;
      size_t i = 0;
      while (i < nProbed && probed[i] != lane)
        ++i;
      if (i < nProbed)
        continue;
      if (nProbed == FLAGCX_BAREX_RUNTIME_MAX_CHANNELS)
        return;
      try {
        if (!lane->NoInflightWorkRequest())
          return;
      } catch (...) {
        return;
      }
      probed[nProbed++] = lane;
    }
    if (!nProbed && !abandoned)
      return;
    comm->beginClose();
  }
  barexProgressSendClose(comm);
  comm->nextCloseProbe = Clock::now() + std::chrono::milliseconds(10);
}

static flagcxResult_t barexCloseComm(BarexComm *comm) {
  if (comm == nullptr)
    return flagcxSuccess;
  BarexRuntime *e = comm->runtime;
  comm->beginClose();
  if (comm->isSend) {
    if (barexProgressSendClose(comm) == flagcxInProgress)
      return flagcxInProgress;
  } else {
    barexProgressReceiveStop(comm);
    if (!barexCloseDetachedCts(comm))
      return flagcxInProgress;
    for (auto &req : comm->requests) {
      const int state = req.state.load(std::memory_order_acquire);
      if (state == BAREX_REQ_PENDING || state == BAREX_REQ_WAIT_CTS ||
          state == BAREX_REQ_IMM_RECEIVED)
        barexCancelStoppedCallback(req);
    }
  }
  {
    std::lock_guard<std::mutex> lock(comm->callbackMu);
    if (comm->activeCallbacks)
      return flagcxInProgress;
  }
  // A callback may have requested a stop since the first probe.
  barexProgressReceiveStop(comm);
  for (auto &req : comm->requests) {
    const int state = req.state.load(std::memory_order_acquire);
    if ((state == BAREX_REQ_ABANDONED || state == BAREX_REQ_CTS_ABANDONED) &&
        !barexRetireAbandoned(&req, state))
      return flagcxInProgress;
    if (state == BAREX_REQ_CTS_UNKNOWN || state == BAREX_REQ_WAIT_IMM) {
      bool stop = false;
      if (!comm->isSend && state == BAREX_REQ_WAIT_IMM) {
        // Allow a late IMM. Expiry only requests channel shutdown, never
        // authorizes releasing a buffer the peer may still write to.
        using Clock = std::chrono::steady_clock;
        const auto now = Clock::now();
        if (comm->nextCloseProbe == Clock::time_point{})
          comm->nextCloseProbe = now + std::chrono::seconds(1);
        stop = now >= comm->nextCloseProbe;
      }
      if (!barexReceiveChannelDead(comm, stop))
        return flagcxInProgress;
    }
  }
  if (e != nullptr && !comm->channels.empty()) {
    {
      std::lock_guard<std::mutex> lk(e->mu);
      for (XChannel *channel : comm->channels) {
        auto it = e->channelComm.find(channel);
        if (it != e->channelComm.end() && it->second == comm)
          e->channelComm.erase(it);
      }
    }
    if (comm->isSend && comm->connectorDev >= 0 &&
        comm->connectorDev < (int)e->connectors.size())
      barexCloseConnectorChannels(e, comm->connectorDev, comm->channels);
  }
  /* Completion/receive callbacks retain the comm explicitly.  The channel
     close callback does not reference it, so a failed asynchronous close
     cannot keep closeSend() blocked or cause a use-after-free. */
  comm->waitCallbacks();
  comm->channel = nullptr;
  comm->channels.clear();
  comm->state.store(BAREX_COMM_CLOSED, std::memory_order_release);
  delete comm;
  return flagcxSuccess;
}

static flagcxResult_t barexCloseSend(void *sendComm) {
  return barexCloseComm(static_cast<BarexComm *>(sendComm));
}

static flagcxResult_t barexCloseRecv(void *recvComm) {
  return barexCloseComm(static_cast<BarexComm *>(recvComm));
}

static flagcxResult_t barexCloseListen(void *listenComm) {
  auto *lc = static_cast<BarexListenComm *>(listenComm);
  if (lc == nullptr)
    return flagcxSuccess;
  std::vector<XChannel *> pendingChannels;
  {
    std::lock_guard<std::mutex> lk(lc->runtime->mu);
    auto it = lc->runtime->pendingAccepts.find(lc->commId);
    if (it != lc->runtime->pendingAccepts.end()) {
      pendingChannels.swap(it->second.channels);
      lc->runtime->pendingAccepts.erase(it);
    }
  }
  for (auto it = pendingChannels.begin(); it != pendingChannels.end(); ++it) {
    if (!*it || std::find(pendingChannels.begin(), it, *it) != it)
      continue;
    try {
      (*it)->Destroy();
    } catch (...) {
      WARN("NET/BAREX : pending channel destruction threw");
    }
  }
  delete lc;
  return flagcxSuccess;
}

// Called under runtime->mu. A returned error leaves the handle with the
// caller. An exception gives no ownership guarantee, so keep a tombstone
// blocking overlapping registrations and never call the SDK again for it.
static flagcxResult_t barexReleaseMr(BarexRuntime *e, BarexMr *mr,
                                     BarexMr::State onFailure) noexcept {
  mr->state = BarexMr::quarantined;
  try {
    const auto result =
        e->mempool->DeregUserMr(reinterpret_cast<void *>(mr->base), mr->dtype);
    if (result == accl::barex::BAREX_SUCCESS)
      return flagcxSuccess;
    mr->state = onFailure;
    WARN("NET/BAREX : DeregUserMr(%p) failed: %s", (void *)mr->base,
         bxstr(result));
    return barexResult(result);
  } catch (...) {
    WARN("NET/BAREX : DeregUserMr(%p) threw", (void *)mr->base);
    return flagcxSystemError;
  }
}

static flagcxResult_t barexRegMr(void *comm, void *data, size_t size, int type,
                                 int mrFlags, void **mhandle) {
  (void)comm;
  if (mhandle == nullptr)
    return flagcxInvalidArgument;
  *mhandle = nullptr;
  if (data == nullptr || size == 0 ||
      (type != FLAGCX_PTR_HOST && type != FLAGCX_PTR_CUDA))
    return flagcxInvalidArgument;
  const int64_t maxMrBytes = flagcxParamBarexMaxMrBytes();
  if (type == FLAGCX_PTR_CUDA && maxMrBytes > 0 &&
      size > static_cast<uint64_t>(maxMrBytes)) {
    // flagcxNetMrInfo carries one key per NIC, not one key per address chunk.
    // Until the common MR contract can describe chunked registrations, reject
    // windows larger than the vsolar single-MR limit instead of advertising
    // keys that cover only a prefix of the allocation.
    WARN("NET/BAREX : GPU MR %p size %zu exceeds single-registration limit "
         "%lld (FLAGCX_BAREX_MAX_MR_BYTES)",
         data, size, (long long)maxMrBytes);
    return flagcxNotSupported;
  }
  BarexRuntime *e = nullptr;
  FLAGCXCHECK(barexRuntimeStart(&e));

  // Make forward progress on handles explicitly relinquished by the generic
  // Engine. A direct adaptor caller that received a deregistration error still
  // owns its handle, so it is never eligible for this automatic retry.
  (void)flagcxBarexRuntimeDrainDeferredMrs();

  const uintptr_t base = (uintptr_t)data;
  if (size > std::numeric_limits<uintptr_t>::max() - base)
    return flagcxInvalidArgument;
  const uintptr_t end = base + size;
  const accl::barex::device_type dtype =
      (type == FLAGCX_PTR_CUDA) ? accl::barex::GPU : accl::barex::CPU;
  int devId = 0;
  if (dtype == accl::barex::GPU && deviceAdaptor != nullptr &&
      deviceAdaptor->getDevice != nullptr) {
    FLAGCXCHECK(deviceAdaptor->getDevice(&devId));
  }

  /* RegUserMr/DeregUserMr use (base, dtype) as identity. Keep lookup and
     physical registration serialized so duplicate registrations cannot race. */
  std::unique_lock<std::mutex> lk(e->mu);
  for (const auto &entry : e->mrByBase) {
    BarexMr *existing = entry.second;
    if (existing == nullptr)
      continue;
    const uintptr_t existingEnd = existing->base + existing->size;
    if (existing->state != BarexMr::active) {
      if (base < existingEnd && existing->base < end)
        return flagcxInternalError;
      continue;
    }
    const bool compatible = existing->dtype == dtype &&
                            existing->devId == devId &&
                            existing->mrFlags == mrFlags;
    if (base >= existing->base && end <= existingEnd) {
      if (!compatible)
        return flagcxInvalidArgument;
      existing->refCount++;
      *mhandle = existing;
      return flagcxSuccess;
    }
    if (base < existingEnd && existing->base < end) {
      WARN("NET/BAREX : partially overlapping MR [%p,%p) conflicts with "
           "existing [%p,%p)",
           data, (void *)end, (void *)existing->base, (void *)existingEnd);
      return flagcxInvalidArgument;
    }
  }

  // Reserve the registry node before acquiring SDK ownership. A rollback
  // (including one that throws) must not need another allocation.
  std::unique_ptr<BarexMr> pending(new BarexMr());
  auto *mr = pending.get();
  mr->base = base;
  mr->size = size;
  mr->dtype = dtype;
  mr->devId = devId;
  mr->mrFlags = mrFlags;
  mr->refCount = 1;
  auto inserted = e->mrByBase.emplace(base, mr);
  if (!inserted.second)
    return flagcxInternalError;
  BarexResult r;
  try {
    r = e->mempool->RegUserMr(mr->mem, data, size, dtype, devId);
  } catch (...) {
    mr->state = BarexMr::quarantined;
    pending.release();
    return flagcxSystemError;
  }
  if (r != accl::barex::BAREX_SUCCESS) {
    e->mrByBase.erase(inserted.first);
    WARN("NET/BAREX : RegUserMr(%p,%zu,%s,dev%d) failed: %s", data, size,
         dtype == accl::barex::GPU ? "GPU" : "CPU", devId, bxstr(r));
    return barexResult(r);
  }
  pending.release();
  for (auto &kv : mr->mem.mrs) {
    const int nic = kv.first;
    if (nic < 0 || nic >= kMaxNics || kv.second == nullptr)
      continue;
    mr->lkeys[nic] = kv.second->lkey;
    mr->rkeys[nic] = kv.second->rkey;
    if ((uint32_t)(nic + 1) > mr->nKeys)
      mr->nKeys = nic + 1;
  }
  if (mr->nKeys == 0) {
    if (barexReleaseMr(e, mr, BarexMr::deferred) == flagcxSuccess) {
      e->mrByBase.erase(inserted.first);
      delete mr;
    }
    return flagcxInternalError;
  }
  *mhandle = mr;
  return flagcxSuccess;
}

static flagcxResult_t barexDeregMr(void *comm, void *mhandle) {
  (void)comm;
  auto *mr = static_cast<BarexMr *>(mhandle);
  if (mr == nullptr)
    return flagcxSuccess;
  BarexRuntime *e = gBarexRuntime;
  if (e == nullptr)
    return flagcxInternalError;
  std::lock_guard<std::mutex> lk(e->mu);
  auto it = e->mrByBase.find(mr->base);
  if (it == e->mrByBase.end() || it->second != mr || mr->refCount <= 0)
    return flagcxInvalidArgument;
  if (mr->refCount > 1) {
    mr->refCount--;
    return flagcxSuccess;
  }
  if (mr->state != BarexMr::active && mr->state != BarexMr::retryable)
    return flagcxInvalidArgument;
  const auto result = barexReleaseMr(e, mr, BarexMr::retryable);
  if (result != flagcxSuccess)
    return result;
  e->mrByBase.erase(it);
  delete mr;
  return flagcxSuccess;
}

static flagcxResult_t barexDrainDeferredMrs(BarexRuntime *e) {
  if (e == nullptr)
    return flagcxSuccess;

  std::lock_guard<std::mutex> lk(e->mu);
  flagcxResult_t firstError = flagcxSuccess;
  for (auto it = e->mrByBase.begin(); it != e->mrByBase.end();) {
    BarexMr *mr = it->second;
    if (mr == nullptr || mr->state != BarexMr::deferred) {
      ++it;
      continue;
    }
    if (mr->refCount != 1) {
      if (firstError == flagcxSuccess)
        firstError = flagcxInternalError;
      ++it;
      continue;
    }

    const auto result = barexReleaseMr(e, mr, BarexMr::deferred);
    if (result != flagcxSuccess) {
      if (firstError == flagcxSuccess)
        firstError = result;
      ++it;
      continue;
    }
    delete mr;
    it = e->mrByBase.erase(it);
  }
  return firstError;
}

static flagcxResult_t barexDeferMr(BarexRuntime *e, void *mhandle) {
  auto *mr = static_cast<BarexMr *>(mhandle);
  if (e == nullptr || mr == nullptr)
    return flagcxInvalidArgument;

  std::lock_guard<std::mutex> lk(e->mu);
  auto it = e->mrByBase.find(mr->base);
  if (it == e->mrByBase.end() || it->second != mr || mr->refCount != 1 ||
      mr->state != BarexMr::retryable)
    return flagcxInvalidArgument;
  mr->state = BarexMr::deferred;
  return flagcxSuccess;
}

static flagcxResult_t barexGetMrInfo(void *mhandle,
                                     struct flagcxNetMrInfo *info) {
  if (mhandle == nullptr || info == nullptr)
    return flagcxInvalidArgument;
  auto *mr = static_cast<BarexMr *>(mhandle);
  if (mr->state != BarexMr::active || mr->nKeys == 0 ||
      mr->nKeys > FLAGCX_NET_MAX_MR_KEYS)
    return flagcxInternalError;
  memset(info, 0, sizeof(*info));
  info->nKeys = mr->nKeys;
  memcpy(info->lkeys, mr->lkeys, mr->nKeys * sizeof(uint32_t));
  memcpy(info->rkeys, mr->rkeys, mr->nKeys * sizeof(uint32_t));
  return flagcxSuccess;
}

// Keep a rejected CTS available for retry. If a later reservation has
// already advanced the sequence, fail the communicator instead of pairing
// the wrong send and receive. No lock is held across the SDK call.
struct flagcxBarexCtsGuard {
  flagcxBarexCtsGuard(BarexComm *c, uint64_t number, bool sending)
      : comm(c), seq(number), send(sending) {}
  flagcxBarexCtsGuard(const flagcxBarexCtsGuard &) = delete;
  flagcxBarexCtsGuard &operator=(const flagcxBarexCtsGuard &) = delete;
  ~flagcxBarexCtsGuard() {
    if (published && !send)
      return;
    if (buffer)
      barexReleaseCtsBuffer(comm, buffer);
    std::lock_guard<std::mutex> lock(comm->mu);
    if (published) {
      comm->ctsPending.erase(static_cast<uint32_t>(seq));
      return;
    }
    auto &next = send ? comm->sendExpectedSeq : comm->recvSeq;
    if (next == seq + 1)
      next = seq;
    else {
      comm->fail(flagcxInternalError);
      if (!send)
        comm->recvStopRequested.store(true, std::memory_order_release);
    }
  }

  BarexComm *comm;
  uint64_t seq;
  bool send;
  bool published = false;
  char *buffer = nullptr;
};

static flagcxResult_t barexIsend(void *sendComm, void *data, size_t size,
                                 int tag, void *mhandle, void *phandle,
                                 void **request) try {
  (void)tag; /* always 0 on the proxy path */
  (void)phandle;
  *request = nullptr;
  auto *comm = static_cast<BarexComm *>(sendComm);
  auto *mr = static_cast<BarexMr *>(mhandle);
  if (comm == nullptr || mr == nullptr)
    return flagcxInternalError;
  flagcxBarexSubmission submission(comm);
  if (submission.result != flagcxSuccess)
    return submission.result;

  BarexCtsMsg cts;
  BarexRequest *req = nullptr;
  uint64_t seq;
  {
    std::unique_lock<std::mutex> lk(comm->mu);
    /* Consume CTS in receiver post order (seq == chunk index). If the
       expected seq hasn't arrived, leave sendExpectedSeq and let the proxy
       retry — never pair a chunk with a different CTS. */
    auto it =
        comm->ctsPending.find(static_cast<uint32_t>(comm->sendExpectedSeq));
    if (it == comm->ctsPending.end()) {
      // No request exists for Test to probe. The submission guard keeps the
      // lane alive while the SDK runs outside the sequence lock.
      if (++comm->missingCtsPolls % BarexRequest::kDeathProbeInterval == 0) {
        lk.unlock();
        try {
          if (comm->channel->IsDead()) {
            comm->fail(flagcxRemoteError);
            return comm->submissionStatus();
          }
        } catch (...) {
          // An inconclusive probe must not consume a CTS or fail a live lane.
        }
      }
      return flagcxSuccess;
    }
    comm->missingCtsPolls = 0;
    req = comm->allocRequest();
    if (req == nullptr)
      return flagcxSuccess; /* request pool exhausted — retry (keep CTS) */
    cts = it->second;
    seq = comm->sendExpectedSeq++;
  }
  flagcxBarexRequestGuard guard(req);
  flagcxBarexCtsGuard reservation(comm, seq, true);

  /* Clamp to the posted recv size (ibrc semantics: send truncates). */
  const size_t wsize = size < cts.size ? size : (size_t)cts.size;
  req->size = wsize;
  req->twoSided = true;

  const int peerNic = comm->channel->GetPeerNicId();
  const uint32_t rkey =
      (peerNic >= 0 && (uint32_t)peerNic < cts.nKeys && peerNic < kMaxNics)
          ? cts.rkeys[peerNic]
          : cts.rkeys[0];

  /* interior pointer inside the registered region: memp_t.buf may sit
     past .base; WriteSingle resolves the lkey from .mrs per NIC */
  memp_t payload = mr->mem;
  payload.buf = static_cast<char *>(data);
  payload.buf_len = wsize;

  const auto result =
      barexSubmitSingle(req, comm->channel, [&](DoneCallback done) {
        return comm->channel->WriteSingle(std::move(payload), cts.addr, rkey,
                                          true, cts.slot & kImmSlotMask,
                                          std::move(done), true, UINT64_MAX);
      });
  if (result != flagcxSuccess)
    return result;
  reservation.published = true;
  guard.publish();
  *request = req;
  return flagcxSuccess;
} catch (const std::bad_alloc &) {
  return flagcxSystemError;
} catch (...) {
  return flagcxInternalError;
}

static flagcxResult_t barexIrecv(void *recvComm, int n, void **data,
                                 size_t *sizes, int *tags, void **mhandles,
                                 void **phandles, void **request) try {
  (void)tags;
  (void)phandles;
  *request = nullptr;
  auto *comm = static_cast<BarexComm *>(recvComm);
  if (comm == nullptr || n != 1 || data == nullptr || sizes == nullptr ||
      mhandles == nullptr)
    return flagcxInternalError;
  auto *mr = static_cast<BarexMr *>(mhandles[0]);
  if (mr == nullptr)
    return flagcxInternalError;
  flagcxBarexSubmission submission(comm);
  if (submission.result != flagcxSuccess)
    return submission.result;
  BarexRuntime *e = comm->runtime;

  BarexRequest *req = nullptr;
  uint64_t seq = 0;
  {
    std::lock_guard<std::mutex> lk(comm->mu);
    req = comm->allocRequest();
    if (req != nullptr)
      seq = comm->recvSeq++; /* stamp in post order (same lock as alloc) */
  }
  if (req == nullptr)
    return flagcxSuccess; /* pool exhausted — proxy re-posts */
  flagcxBarexRequestGuard guard(req);
  flagcxBarexCtsGuard reservation(comm, seq, false);
  req->size = sizes[0];
  req->twoSided = true;

  BarexCtsMsg cts;
  memset(&cts, 0, sizeof(cts));
  cts.type = BAREX_MSG_CTS;
  cts.slot = req->slot;
  cts.addr = (uint64_t)(uintptr_t)data[0];
  cts.size = sizes[0];
  cts.nKeys = mr->nKeys;
  cts.seq = (uint32_t)seq;
  memcpy(cts.rkeys, mr->rkeys, sizeof(cts.rkeys));

  memp_t msg;
  if (e->mempool->AllocBuffer(msg, sizeof(BarexCtsMsg), accl::barex::CPU,
                              comm->channel->GetLocalNicId(),
                              0) != accl::barex::BAREX_SUCCESS) {
    WARN("NET/BAREX : CTS buffer alloc failed");
    return flagcxInternalError;
  }
  reservation.buffer = msg.buf;
  memcpy(msg.buf, &cts, sizeof(cts));
  msg.buf_len = sizeof(cts);
  x_msg_header hdr;
  memset(&hdr, 0, sizeof(hdr));

  // Send only auto-releases on success. Keep ownership explicit for both
  // outcomes, including an inline completion before Send returns.
  char *buffer = reservation.buffer;
  req->ctsBuffer = buffer;
  req->state.store(BAREX_REQ_WAIT_CTS, std::memory_order_release);
  const auto result = barexSubmit(
      comm, &req, 1, nullptr,
      [&](DoneCallback done) {
        return comm->channel->Send(std::move(msg), false, hdr, std::move(done),
                                   true);
      },
      [comm, req, buffer](flagcxResult_t status, BarexCompletion completion) {
        {
          std::unique_lock<std::mutex> lock(comm->mu);
          auto it = comm->detachedCts.find(buffer);
          if (it != comm->detachedCts.end()) {
            if (completion == BarexCompletion::abandoned) {
              it->second.abandoned = true;
            } else {
              comm->detachedCts.erase(it);
              lock.unlock();
              barexReleaseCtsBuffer(comm, buffer);
            }
            return;
          }
        }
        if (completion == BarexCompletion::abandoned) {
          req->abandonedBuffer = buffer;
          int expected = BAREX_REQ_WAIT_CTS;
          if (!req->state.compare_exchange_strong(expected,
                                                  BAREX_REQ_CTS_ABANDONED) &&
              expected == BAREX_REQ_IMM_RECEIVED)
            req->state.store(BAREX_REQ_ABANDONED, std::memory_order_release);
          return;
        }
        barexReleaseCtsBuffer(comm, buffer);
        barexCompleteCts(req, status, completion);
      });
  if (result != flagcxSuccess) {
    // Backpressure can retry the rolled-back sequence. A failed communicator
    // cannot post it again, even if this was the last reservation.
    if (result != flagcxInProgress)
      comm->recvStopRequested.store(true, std::memory_order_release);
    return result;
  }
  reservation.published = true;
  guard.publish();
  *request = req;
  return flagcxSuccess;
} catch (const std::bad_alloc &) {
  return flagcxSystemError;
} catch (...) {
  return flagcxInternalError;
}

/* Transitional PPU compatibility behavior.

   BAREX write-with-imm orders the payload before the completing immediate, so
   this sentinel preserves the existing transport-completion pipeline and PPU
   CI behavior. That ordering does NOT by itself prove that NIC-written memory
   is visible to a subsequent PPU kernel. Consequently flagcxNetBarex advertises
   no GDR flush capability, and a forced visibility requirement must be rejected
   before reaching this callback.

   TODO: replace this no-op with an ACCL/PPU visibility primitive or an ACCL-
   owned self-loopback RDMA READ, then advertise capability only after an
   RDMA-completion -> immediate-kernel-consumer hardware test passes. */
static flagcxResult_t barexIflush(void *recvComm, int n, void **data,
                                  int *sizes, void **mhandles, void **request) {
  (void)recvComm;
  (void)n;
  (void)data;
  (void)sizes;
  (void)mhandles;
  *request = (void *)0x1;
  return flagcxSuccess;
}

static flagcxResult_t barexTestImpl(void *request, int *done, int *sizes,
                                    bool reportPendingError) {
  if (done == nullptr)
    return flagcxInvalidArgument;
  *done = 0;
  if (request == nullptr ||
      reinterpret_cast<uintptr_t>(request) == kCompletedRequest) {
    if (sizes != nullptr)
      sizes[0] = 0;
    *done = 1;
    return flagcxSuccess;
  }
  auto *req = static_cast<BarexRequest *>(request);
  barexProgressReceiveStop(req->comm);
  int st = req->state.load(std::memory_order_acquire);
  if ((st == BAREX_REQ_PENDING || st == BAREX_REQ_WAIT_CTS ||
       st == BAREX_REQ_IMM_RECEIVED) &&
      (req->uncertain || req->comm->state.load() != BAREX_COMM_ACTIVE ||
       ++req->pendingPolls % BarexRequest::kDeathProbeInterval == 0)) {
    // A successful submission can lose its lane without changing comm state.
    // Probe periodically so Test can retire it before teardown reaches Close.
    barexCancelStoppedCallback(*req);
    st = req->state.load(std::memory_order_acquire);
    if (st == BAREX_REQ_IMM_RECEIVED && !req->uncertain) {
      barexDetachDeliveredCts(req);
      st = req->state.load(std::memory_order_acquire);
    }
  }
  if (st == BAREX_REQ_ABANDONED || st == BAREX_REQ_CTS_ABANDONED) {
    // Only shared P2P can report the abandonment before DMA stops. The
    // RMA proxy treats a test error as permission to release the request.
    if (!barexRetireAbandoned(req, st))
      return reportPendingError ? flagcxSystemError : flagcxSuccess;
    st = BAREX_REQ_ERROR;
  }
  // A peer may disconnect after a successful CTS without a local error.
  // Only confirmed channel death can substitute for a missing immediate.
  if (st == BAREX_REQ_CTS_UNKNOWN || st == BAREX_REQ_WAIT_IMM) {
    if (!barexReceiveChannelDead(req->comm) ||
        !req->state.compare_exchange_strong(st, BAREX_REQ_COMPLETING))
      return flagcxSuccess;
    const auto error = st == BAREX_REQ_CTS_UNKNOWN
                           ? static_cast<flagcxResult_t>(
                                 req->result.load(std::memory_order_relaxed))
                           : flagcxSystemError;
    req->comm->fail(error);
    barexCompleteRequest(req, error);
    st = BAREX_REQ_ERROR;
  }
  // Shared P2P can report an ambiguous submit or close while the SDK
  // still owns the data callback and the request must keep its MR pinned.
  if (reportPendingError && st == BAREX_REQ_PENDING &&
      ((req->uncertain && (req->lane || req->closingLane)) ||
       (req->closingLane && *req->closingLane == BarexLaneClose::Unknown)))
    return flagcxSystemError;
  if (st == BAREX_REQ_PENDING || st == BAREX_REQ_COMPLETING ||
      st == BAREX_REQ_WAIT_CTS || st == BAREX_REQ_IMM_RECEIVED)
    return flagcxSuccess;
  if (st != BAREX_REQ_DONE && st != BAREX_REQ_ERROR)
    return flagcxInternalError;
  const flagcxResult_t result =
      static_cast<flagcxResult_t>(req->result.load(std::memory_order_relaxed));
  // The callback is terminal in both states. Report its error separately from
  // physical retirement so cancellation can release the consumed request.
  *done = 1;
  if (sizes != nullptr)
    sizes[0] = (int)req->size;
  barexReleaseRequest(req);
  return result;
}

static flagcxResult_t barexTest(void *request, int *done, int *sizes) {
  return barexTestImpl(request, done, sizes, false);
}

static flagcxResult_t barexPrepareOneSided(
    BarexComm *comm, XChannel *channel,
    const struct flagcxOneSideHandleInfo *localInfo, int localRank,
    uint64_t localOffset, const struct flagcxOneSideHandleInfo *remoteInfo,
    int remoteRank, uint64_t remoteOffset, size_t size, memp_t *localMem,
    uint64_t *remoteAddress, uint32_t *remoteRkey) {
  if (comm == nullptr || channel == nullptr || localInfo == nullptr ||
      remoteInfo == nullptr || localMem == nullptr ||
      remoteAddress == nullptr || remoteRkey == nullptr ||
      localInfo->localMrHandle == nullptr)
    return flagcxInvalidArgument;
  struct flagcxNetResolvedRange localRange = {};
  struct flagcxNetResolvedRange remoteRange = {};
  FLAGCXCHECK(flagcxNetResolveOneSideRange(localInfo, localRank, localOffset,
                                           size, &localRange));
  FLAGCXCHECK(flagcxNetResolveOneSideRange(remoteInfo, remoteRank, remoteOffset,
                                           size, &remoteRange));
  if (size > std::numeric_limits<uint32_t>::max())
    return flagcxInvalidArgument;
  flagcxResult_t submissionStatus = comm->submissionStatus();
  if (submissionStatus != flagcxSuccess)
    return submissionStatus;
  const int localNic = channel->GetLocalNicId();
  const int peerNic = channel->GetPeerNicId();
  const struct flagcxNetMrInfo &remoteMrInfo = *remoteRange.mrInfo;
  if (localNic < 0 || localNic >= kMaxNics || peerNic < 0 ||
      peerNic >= kMaxNics || (uint32_t)peerNic >= remoteMrInfo.nKeys ||
      remoteMrInfo.rkeys[peerNic] == 0)
    return flagcxInvalidArgument;

  auto *mr = static_cast<BarexMr *>(localInfo->localMrHandle);
  const uintptr_t localAddress = localRange.address;
  if (localAddress < mr->base || localAddress - mr->base > mr->size ||
      size > mr->size - (localAddress - mr->base))
    return flagcxInvalidArgument;
  auto mrIt = mr->mem.mrs.find(localNic);
  if (mrIt == mr->mem.mrs.end() || mrIt->second == nullptr)
    return flagcxInvalidArgument;
  *localMem = mr->mem;
  localMem->buf = reinterpret_cast<char *>(localAddress);
  localMem->buf_len = size;
  localMem->mr = mrIt->second;
  *remoteAddress = remoteRange.address;
  *remoteRkey = remoteMrInfo.rkeys[peerNic];
  return flagcxSuccess;
}

static flagcxResult_t barexSelectOneSidedChannel(BarexComm *comm,
                                                 XChannel **channel,
                                                 uint32_t *lane) {
  if (comm == nullptr || channel == nullptr || lane == nullptr ||
      comm->channels.empty())
    return flagcxInvalidArgument;
  struct flagcxNetSubmitContext context = {};
  uint64_t orderingKey = 0;
  if (flagcxNetGetSubmitContext(&context) == flagcxSuccess &&
      (context.flags & FLAGCX_NET_SUBMIT_INDEPENDENT) != 0)
    orderingKey = context.orderingKey;
  FLAGCXCHECK(flagcxBarexRuntimeSelectLane(
      static_cast<uint32_t>(comm->channels.size()), orderingKey, lane));
  *channel = comm->channels[*lane];
  return *channel == nullptr ? flagcxInternalError : flagcxSuccess;
}

static void barexRecordOneSidedLane(uint32_t lane) {
  if (lane >= 64)
    return;
  struct flagcxNetSubmitContext context = {};
  if (flagcxNetGetSubmitContext(&context) == flagcxSuccess &&
      context.laneMask != nullptr)
    __atomic_fetch_or(context.laneMask, 1ULL << lane, __ATOMIC_RELAXED);
}

static rw_memp_t barexMakeRw(const memp_t &localMem, uint64_t remoteAddress,
                             uint32_t remoteRkey, size_t size) {
  rw_memp_t rw;
  rw.data = localMem;
  rw.r_addr = remoteAddress;
  rw.r_key = remoteRkey;
  rw.r_ttl_ms = UINT64_MAX;
  rw.sg.addr = reinterpret_cast<uint64_t>(localMem.buf);
  rw.sg.length = static_cast<uint32_t>(size);
  rw.sg.lkey = localMem.mr->lkey;
  return rw;
}

static flagcxResult_t barexIput(void *sendComm, uint64_t srcOff,
                                uint64_t dstOff, size_t size, int srcRank,
                                int dstRank, void **srcHandles,
                                void **dstHandles, void **request) try {
  if (request == nullptr)
    return flagcxInvalidArgument;
  *request = nullptr;
  auto *comm = static_cast<BarexComm *>(sendComm);
  flagcxBarexSubmission submission(comm);
  if (submission.result != flagcxSuccess)
    return submission.result;
  auto *srcInfo =
      reinterpret_cast<const struct flagcxOneSideHandleInfo *>(srcHandles);
  auto *dstInfo =
      reinterpret_cast<const struct flagcxOneSideHandleInfo *>(dstHandles);
  memp_t localMem;
  uint64_t remoteAddress = 0;
  uint32_t remoteRkey = 0;
  XChannel *channel = nullptr;
  uint32_t lane = 0;
  FLAGCXCHECK(barexSelectOneSidedChannel(comm, &channel, &lane));
  FLAGCXCHECK(barexPrepareOneSided(comm, channel, srcInfo, srcRank, srcOff,
                                   dstInfo, dstRank, dstOff, size, &localMem,
                                   &remoteAddress, &remoteRkey));

  BarexRequest *req = comm->allocRequest();
  if (req == nullptr)
    return flagcxInProgress;
  req->size = size;
  if (size == 0) {
    barexCompleteRequest(req, flagcxSuccess);
    *request = req;
    return flagcxSuccess;
  }
  flagcxBarexRequestGuard guard(req);
  const auto result = barexSubmitSingle(req, channel, [&](DoneCallback done) {
    return channel->WriteSingle(std::move(localMem), remoteAddress, remoteRkey,
                                false, 0, std::move(done), true, UINT64_MAX);
  });
  if (result != flagcxSuccess)
    return result;
  guard.publish();
  barexRecordOneSidedLane(lane);
  *request = req;
  return flagcxSuccess;
} catch (const std::bad_alloc &) {
  return flagcxSystemError;
} catch (...) {
  return flagcxInternalError;
}

static flagcxResult_t barexIget(void *sendComm, uint64_t srcOff,
                                uint64_t dstOff, size_t size, int srcRank,
                                int dstRank, void **srcHandles,
                                void **dstHandles, void **request) try {
  if (request == nullptr)
    return flagcxInvalidArgument;
  *request = nullptr;
  auto *comm = static_cast<BarexComm *>(sendComm);
  flagcxBarexSubmission submission(comm);
  if (submission.result != flagcxSuccess)
    return submission.result;
  auto *srcInfo =
      reinterpret_cast<const struct flagcxOneSideHandleInfo *>(srcHandles);
  auto *dstInfo =
      reinterpret_cast<const struct flagcxOneSideHandleInfo *>(dstHandles);
  memp_t localMem;
  uint64_t remoteAddress = 0;
  uint32_t remoteRkey = 0;
  XChannel *channel = nullptr;
  uint32_t lane = 0;
  FLAGCXCHECK(barexSelectOneSidedChannel(comm, &channel, &lane));
  FLAGCXCHECK(barexPrepareOneSided(comm, channel, dstInfo, dstRank, dstOff,
                                   srcInfo, srcRank, srcOff, size, &localMem,
                                   &remoteAddress, &remoteRkey));

  BarexRequest *req = comm->allocRequest();
  if (req == nullptr)
    return flagcxInProgress;
  req->size = size;
  if (size == 0) {
    barexCompleteRequest(req, flagcxSuccess);
    *request = req;
    return flagcxSuccess;
  }
  flagcxBarexRequestGuard guard(req);
  const auto result = barexSubmitSingle(req, channel, [&](DoneCallback done) {
    return channel->ReadSingle(std::move(localMem), remoteAddress, remoteRkey,
                               std::move(done), true, UINT64_MAX);
  });
  if (result != flagcxSuccess)
    return result;
  guard.publish();
  barexRecordOneSidedLane(lane);
  *request = req;
  return flagcxSuccess;
} catch (const std::bad_alloc &) {
  return flagcxSystemError;
} catch (...) {
  return flagcxInternalError;
}

static flagcxResult_t
barexIputBatch(void *sendComm, int count, const uint64_t *srcOffs,
               const uint64_t *dstOffs, const size_t *sizes, int srcRank,
               int dstRank, void **srcHandles, void **dstHandles,
               void **requests, int *posted) try {
  if (posted == nullptr)
    return flagcxInvalidArgument;
  *posted = 0;
  if (count < 0 || count > kMaxRequests || (count > 0 && requests == nullptr))
    return flagcxInvalidArgument;
  for (int i = 0; i < count; ++i)
    requests[i] = nullptr;
  if (count == 0)
    return flagcxSuccess;
  if (sendComm == nullptr || srcOffs == nullptr || dstOffs == nullptr ||
      sizes == nullptr || srcHandles == nullptr || dstHandles == nullptr)
    return flagcxInvalidArgument;

  auto *comm = static_cast<BarexComm *>(sendComm);
  flagcxBarexSubmission submission(comm);
  if (submission.result != flagcxSuccess)
    return submission.result;
  auto *srcInfo =
      reinterpret_cast<const struct flagcxOneSideHandleInfo *>(srcHandles);
  auto *dstInfo =
      reinterpret_cast<const struct flagcxOneSideHandleInfo *>(dstHandles);
  XChannel *channel = nullptr;
  uint32_t lane = 0;
  FLAGCXCHECK(barexSelectOneSidedChannel(comm, &channel, &lane));
  auto allData = std::make_shared<std::vector<rw_memp_t>>();
  allData->reserve(count);
  for (int i = 0; i < count; ++i) {
    memp_t localMem;
    uint64_t remoteAddress = 0;
    uint32_t remoteRkey = 0;
    FLAGCXCHECK(barexPrepareOneSided(
        comm, channel, srcInfo, srcRank, srcOffs[i], dstInfo, dstRank,
        dstOffs[i], sizes[i], &localMem, &remoteAddress, &remoteRkey));
    allData->push_back(
        barexMakeRw(localMem, remoteAddress, remoteRkey, sizes[i]));
  }

  auto acceptedRequests = std::make_shared<std::vector<BarexRequest *>>();
  acceptedRequests->reserve(count);
  int accepted = 0;
  for (; accepted < count; ++accepted) {
    BarexRequest *req = comm->allocRequest();
    if (req == nullptr)
      break;
    req->size = sizes[accepted];
    acceptedRequests->push_back(req);
  }
  if (accepted == 0)
    return flagcxInProgress;

  flagcxBarexRequestGuard guard(acceptedRequests->data(), accepted);
  allData->resize(accepted);
  const auto result = barexSubmit(
      comm, acceptedRequests->data(), accepted, channel,
      [&](DoneCallback done) {
        return channel->WriteBatch(allData, std::move(done), true);
      },
      [acceptedRequests, allData](flagcxResult_t status,
                                  BarexCompletion completion) {
        for (auto *req : *acceptedRequests)
          barexCompleteData(req, status, completion, allData);
      });
  if (result != flagcxSuccess)
    return result;
  guard.publish();

  struct flagcxNetPostResult post = {};
  FLAGCXCHECK(flagcxNetPostResultInit(&post, count, accepted,
                                      accepted == count ? flagcxSuccess
                                                        : flagcxInProgress));
  for (int i = 0; i < post.accepted; ++i)
    requests[i] = (*acceptedRequests)[i];
  barexRecordOneSidedLane(lane);
  *posted = post.accepted;
  return post.result;
} catch (const std::bad_alloc &) {
  return flagcxSystemError;
} catch (...) {
  return flagcxInternalError;
}

static flagcxResult_t barexTestBatch(void **requests, int nRequests,
                                     int *doneFlags, int *doneCount) {
  if (nRequests > kMaxRequests)
    return flagcxInvalidArgument;
  return flagcxNetTestBatchCommon(requests, nRequests, doneFlags, doneCount,
                                  barexTest);
}

static flagcxResult_t
barexIgetBatch(void *sendComm, int count, const uint64_t *srcOffs,
               const uint64_t *dstOffs, const size_t *sizes, int srcRank,
               int dstRank, void *const *srcHandles, void *const *dstHandles,
               void **request) try {
  if (request == nullptr)
    return flagcxInvalidArgument;
  *request = nullptr;
  if (count <= 0 || count > kMaxRequests || sendComm == nullptr ||
      srcOffs == nullptr || dstOffs == nullptr || sizes == nullptr ||
      srcHandles == nullptr || dstHandles == nullptr)
    return flagcxInvalidArgument;

  auto *comm = static_cast<BarexComm *>(sendComm);
  flagcxBarexSubmission submission(comm);
  if (submission.result != flagcxSuccess)
    return submission.result;
  auto *srcInfo =
      reinterpret_cast<const struct flagcxOneSideHandleInfo *>(srcHandles);
  auto *dstInfo =
      reinterpret_cast<const struct flagcxOneSideHandleInfo *>(dstHandles);
  XChannel *channel = nullptr;
  uint32_t lane = 0;
  FLAGCXCHECK(barexSelectOneSidedChannel(comm, &channel, &lane));
  auto data = std::make_shared<std::vector<rw_memp_t>>();
  data->reserve(count);
  size_t totalSize = 0;
  for (int i = 0; i < count; ++i) {
    if (sizes[i] > std::numeric_limits<size_t>::max() - totalSize)
      return flagcxInvalidArgument;
    memp_t localMem;
    uint64_t remoteAddress = 0;
    uint32_t remoteRkey = 0;
    FLAGCXCHECK(barexPrepareOneSided(
        comm, channel, dstInfo, dstRank, dstOffs[i], srcInfo, srcRank,
        srcOffs[i], sizes[i], &localMem, &remoteAddress, &remoteRkey));
    data->push_back(barexMakeRw(localMem, remoteAddress, remoteRkey, sizes[i]));
    totalSize += sizes[i];
  }

  BarexRequest *req = comm->allocRequest();
  if (req == nullptr)
    return flagcxInProgress;
  req->size = totalSize;
  if (totalSize == 0) {
    barexCompleteRequest(req, flagcxSuccess);
    *request = req;
    return flagcxSuccess;
  }
  flagcxBarexRequestGuard guard(req);
  const auto result = barexSubmit(
      comm, &req, 1, channel,
      [&](DoneCallback done) {
        return channel->ReadBatch(data, std::move(done), true);
      },
      [req, data](flagcxResult_t status, BarexCompletion completion) {
        barexCompleteData(req, status, completion, data);
      });
  if (result != flagcxSuccess)
    return result;
  guard.publish();
  barexRecordOneSidedLane(lane);
  *request = req;
  return flagcxSuccess;
} catch (const std::bad_alloc &) {
  return flagcxSystemError;
} catch (...) {
  return flagcxInternalError;
}

static flagcxResult_t barexGetDevFromName(char *name, int *dev) {
  if (name == nullptr || dev == nullptr)
    return flagcxInvalidArgument;
  XDeviceManager *mgr = nullptr;
  if (XDeviceManager::Singleton(mgr) != accl::barex::BAREX_SUCCESS ||
      mgr == nullptr)
    return flagcxSystemError;
  std::vector<XDevice *> devs = mgr->AllDevices();
  for (size_t i = 0; i < devs.size(); i++) {
    if (devs[i]->GetName() == name) {
      *dev = (int)i;
      return flagcxSuccess;
    }
  }
  return flagcxSystemError;
}

} // namespace barexnet

flagcxResult_t flagcxBarexRuntimeSetConnectionConfig(
    const struct flagcxBarexRuntimeConnectionConfig *config) {
  if (config == nullptr ||
      flagcxBarexRuntimeValidateChannelCount(config->channels) != flagcxSuccess)
    return flagcxInvalidArgument;
  barexnet::gRuntimeConnectionConfig = *config;
  barexnet::gRuntimeConnectionConfigActive = true;
  return flagcxSuccess;
}

void flagcxBarexRuntimeClearConnectionConfig(void) {
  barexnet::gRuntimeConnectionConfig = {};
  barexnet::gRuntimeConnectionConfigActive = false;
}

flagcxResult_t flagcxBarexRuntimeResetConnect(void *opaqueHandle) {
  return barexnet::barexResetConnect(opaqueHandle);
}

// The proxy serializes cancellation with Test, which still owns the request.
// Stop new submissions before retiring channels that may retain callbacks.
__attribute__((visibility("hidden"))) void
flagcxBarexCancelRequest(void *request, flagcxResult_t reason) {
  auto *comm = static_cast<barexnet::BarexRequest *>(request)->comm;
  comm->fail(reason);
  if (!comm->isSend) {
    comm->recvStopRequested.store(true, std::memory_order_release);
    return;
  }

  // Unlike beginClose(), leave the worker free to progress other requests
  // while a submitter is still using a lane. Retry on the next visit.
  {
    std::lock_guard<std::mutex> lock(comm->callbackMu);
    if (comm->activeSubmissions)
      return;
    comm->state.store(barexnet::BAREX_COMM_CLOSING, std::memory_order_release);
  }
  // Closing bypasses the normal drain grace period but keeps its retry delay.
  barexnet::barexProgressP2pDrain(comm, false);
}

flagcxResult_t flagcxBarexRuntimeP2pTest(void *request, int *done, int *sizes) {
  return barexnet::barexTestImpl(request, done, sizes, true);
}

void flagcxBarexRuntimeProgressSendClose(void *sendComm, bool madeProgress) {
  if (sendComm)
    barexnet::barexProgressP2pDrain(
        static_cast<barexnet::BarexComm *>(sendComm), madeProgress);
}

flagcxResult_t flagcxBarexRuntimeDeferMr(void *mhandle) {
  return barexnet::barexDeferMr(barexnet::gBarexRuntime, mhandle);
}

flagcxResult_t flagcxBarexRuntimeDrainDeferredMrs(void) {
  return barexnet::barexDrainDeferredMrs(barexnet::gBarexRuntime);
}

size_t flagcxBarexRuntimeMrSegmentSize(int type) {
  if (type != FLAGCX_PTR_CUDA)
    return std::numeric_limits<size_t>::max();
  const int64_t limit = barexnet::flagcxParamBarexMaxMrBytes();
  return limit > 0 ? static_cast<size_t>(limit)
                   : std::numeric_limits<size_t>::max();
}

flagcxResult_t flagcxBarexRuntimeGetCommChannels(void *opaqueComm,
                                                 uint32_t *channels) {
  if (opaqueComm == nullptr || channels == nullptr)
    return flagcxInvalidArgument;
  auto *comm = static_cast<barexnet::BarexComm *>(opaqueComm);
  if (comm->channels.empty() ||
      comm->channels.size() > FLAGCX_BAREX_RUNTIME_MAX_CHANNELS)
    return flagcxInternalError;
  *channels = static_cast<uint32_t>(comm->channels.size());
  return flagcxSuccess;
}

/* BAREX has no remote atomic primitive, so iputSignal remains an optional
   unsupported capability. */
struct flagcxNetAdaptor flagcxNetBarex = {
    // Basic functions
    "BAREX", barexnet::barexInit, barexnet::barexDevices,
    barexnet::barexGetProperties,

    // Setup functions
    barexnet::barexListen, barexnet::barexConnect, barexnet::barexAccept,
    barexnet::barexCloseSend, barexnet::barexCloseRecv,
    barexnet::barexCloseListen,

    // Memory region functions
    barexnet::barexRegMr,
    NULL, // ACCL currently has no API that consumes a DMA-BUF fd
    barexnet::barexDeregMr,

    // Two-sided functions
    barexnet::barexIsend, barexnet::barexIrecv, barexnet::barexIflush,
    barexnet::barexTest,

    // One-sided functions
    barexnet::barexIput, barexnet::barexIget,
    NULL, // iputSignal

    // Device name lookup
    barexnet::barexGetDevFromName,

    // Optional batch helpers and MR metadata
    barexnet::barexIputBatch, barexnet::barexTestBatch,
    barexnet::barexIgetBatch, barexnet::barexGetMrInfo,

    // ACCL RegUserMr cannot currently pin VMM allocations, and ACCL exposes
    // no API that consumes a DMA-BUF fd. Ordinary GPU MR remains supported.
    FLAGCX_VMM_MR_CAP_NONE, FLAGCX_NET_ADAPTOR_INTERNAL_NONE,
    FLAGCX_NET_GDR_FLUSH_NONE,
    0, // No provider-forced visibility boundary.
    barexnet::barexResetConnect,
    nullptr, // closeListen discards incomplete accepted channels
};

/* Keep the external plugin ABI at v1. The complete one-sided and batch
   interface above is available through the build-selected flagcxNetBarex
   adaptor; v1 cannot describe getMrInfo or the batch callbacks. */
extern "C" {
struct flagcxNetAdaptor_v1 flagcxNetAdaptorPlugin_v1
    __attribute__((visibility("default"))) = {
        "BAREX",
        barexnet::barexInit,
        barexnet::barexDevices,
        barexnet::barexGetProperties,
        barexnet::barexListen,
        barexnet::barexConnect,
        barexnet::barexAccept,
        barexnet::barexCloseSend,
        barexnet::barexCloseRecv,
        barexnet::barexCloseListen,
        barexnet::barexRegMr,
        NULL,
        barexnet::barexDeregMr,
        barexnet::barexIsend,
        barexnet::barexIrecv,
        barexnet::barexIflush,
        barexnet::barexTest,
        NULL, // iput
        NULL, // iget
        NULL, // iputSignal
        barexnet::barexGetDevFromName,
};
}

#endif // USE_ACCL_BAREX
