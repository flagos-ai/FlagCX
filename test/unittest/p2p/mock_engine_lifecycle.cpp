// Simulate topology, device events and data-plane callbacks in a separate
// process. The shared engine uses their production listeners, RPC and registry.
#include "adaptor.h"
#include "bootstrap.h"
#include "debug.h"
#include "flagcx_mr_registry.h"
#include "flagcx_p2p.h"
#include "ib_common.h"
#include "ib_retrans.h"
#include "ibvwrap.h"
#include "mem_alloc_registry.h"
#include "p2p_control.h"
#include "p2p_engine_core.h"
#include "p2p_engine_transport.h"
#include "p2p_ipc_cleanup.h"
#include "p2p_mr_owners.h"
#include "p2p_topo.h"
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <functional>
#include <future>
#include <new>
#include <sys/resource.h>
#include <sys/socket.h>
#if defined(__GLIBC__)
#include <malloc.h>
#if __GLIBC_PREREQ(2, 33)
#define FLAGCX_TEST_MALLINFO2
#endif
#endif
#include <thread>
#include <unistd.h>

// Older glibc dlsym can resolve the incompatible GLIBC_2.2.5 condvar ABI.
static void *nextCondWait(const char *name) {
#if defined(__GLIBC__) && defined(__x86_64__)
  return dlvsym(RTLD_NEXT, name, "GLIBC_2.3.2");
#else
  return dlsym(RTLD_NEXT, name);
#endif
}

// Delay the RPC caller's wakeup after beginWait(), without holding the
// transfer mutex. Other threads still use the normal condition wait.
static thread_local bool rpcCaller;
static std::atomic<bool> rpcWaiting{false}, resumeRpc{false};
extern "C" int pthread_cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex) {
  static auto wait = reinterpret_cast<decltype(&pthread_cond_wait)>(
      nextCondWait("pthread_cond_wait"));
  if (!rpcCaller)
    return wait(cond, mutex);
  rpcWaiting = true;
  const int rc = wait(cond, mutex);
  pthread_mutex_unlock(mutex);
  while (!resumeRpc)
    sched_yield();
  pthread_mutex_lock(mutex);
  return rc;
}

// Observe the actual worker wait, independent of host CPU load.
static thread_local bool pollingWorker;
static std::atomic<unsigned> workerWaits{0};
extern "C" int pthread_cond_timedwait(pthread_cond_t *cond,
                                      pthread_mutex_t *mutex,
                                      const timespec *deadline) {
  static auto wait = reinterpret_cast<decltype(&pthread_cond_timedwait)>(
      nextCondWait("pthread_cond_timedwait"));
  if (pollingWorker)
    ++workerWaits;
  return wait(cond, mutex, deadline);
}

static void expectWorkerWait() {
  const auto before = workerWaits.load();
  const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (workerWaits.load() == before) {
    assert(std::chrono::steady_clock::now() < limit);
    sched_yield();
  }
}

// Pause a real sorted lookup only after the registry read lock is released.
static thread_local std::function<void(uint64_t)> afterLookup;
flagcxResult_t flagcxMrRegistryLookupById(flagcxMrRegistry *reg, uint64_t id,
                                          flagcxMrEntry *entry,
                                          flagcxMrExtension *exts[]) {
  static auto lookup = reinterpret_cast<decltype(&flagcxMrRegistryLookupById)>(
      dlsym(RTLD_NEXT, "flagcxMrRegistryLookupById"));
  assert(lookup);
  auto result = lookup(reg, id, entry, exts);
  if (result == flagcxSuccess && afterLookup)
    afterLookup(id);
  return result;
}

extern struct flagcxNetAdaptor flagcxNetIb;
static auto &provider = flagcxNetIb;

// Limit fault injection to the submitting thread or one dynamic MR reply.
static std::atomic<bool> failMrResponse{false};
static thread_local bool buildingResponse;
static thread_local int failAfter = -1;
// Arm the allocator only after the submitting thread has read the entire
// MR reply header, including when TCP splits the header across reads.
static thread_local bool failMrReplyBody;
extern "C" ssize_t recv(int fd, void *buf, size_t len, int flags) {
  const ssize_t n = recvfrom(fd, buf, len, flags, nullptr, nullptr);
  if (failMrResponse && n > 0 && len == 4096)
    buildingResponse = true; // Notification thread's input buffer.
  if (failMrReplyBody && n > 0 && static_cast<size_t>(n) == len) {
    failMrReplyBody = false;
    failAfter = 0;
  }
  return n;
}

// Interpose the external-lock accessor to fail only the snapshot allocation
// on the connecting thread. Other registry users see the original behavior.
static thread_local bool failSnapshot;
flagcxMrEntry *flagcxMrRegistryEntries(flagcxMrRegistry *reg) {
  if (!reg || !reg->count)
    return nullptr;
  if (failSnapshot) {
    failSnapshot = false;
    failAfter = 0;
  }
  return reg->entries;
}

void *operator new(size_t bytes) {
  if (buildingResponse && bytes == 64 && failMrResponse.exchange(false)) {
    buildingResponse = false; // First FlagcxP2pMemRegWire.
    throw std::bad_alloc();
  }
  if (failAfter >= 0 && failAfter-- == 0)
    throw std::bad_alloc();
  if (void *p = malloc(bytes ? bytes : 1))
    return p;
  throw std::bad_alloc();
}
void *operator new(size_t bytes, const std::nothrow_t &) noexcept {
  try {
    return ::operator new(bytes);
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void *p, const std::nothrow_t &) noexcept { free(p); }
void operator delete(void *p) noexcept { free(p); }
void operator delete(void *p, size_t) noexcept { free(p); }

// Use this executable's private owner tables to inject failure at each
// allocation in both index updates, including the first MR for an engine.
static void exerciseOwnerIndexFailures() {
  int ids[2] = {};
  auto *a = reinterpret_cast<FlagcxP2pEngine *>(&ids[0]);
  auto *b = reinterpret_cast<FlagcxP2pEngine *>(&ids[1]);
  for (int n = 0; n < 64; ++n) {
    failAfter = n;
    try {
      assert(publishMrOwner(1, a, 0, 0, FLAGCX_PTR_HOST, {}));
      failAfter = -1;
      break;
    } catch (const std::bad_alloc &) {
      failAfter = -1;
      assert(engineMrs().empty() && mrOwners().empty());
    }
  }
  assert(engineOwnsMr(a, 1));
  assert(!publishMrOwner(1, b, 0, 0, FLAGCX_PTR_HOST, {}));
  assert(!engineMrs().count(b));
  for (int n = 0; n < 64; ++n) {
    failAfter = n;
    try {
      assert(retainMrOwner(1, b, 0, 0, FLAGCX_PTR_HOST));
      failAfter = -1;
      break;
    } catch (const std::bad_alloc &) {
      failAfter = -1;
      assert(!engineMrs().count(b) && !mrOwners().at(1).refs.count(b));
      assert(engineOwnsMr(a, 1));
    }
  }
  assert(engineOwnsMr(b, 1));
  bool last = false;
  flagcxP2pMrRef ref{};
  failAfter = 0;
  assert(releaseMrOwner(1, b, &last) && !last);
  assert(releaseMrOwner(1, a, &last) && last);
  restoreMrOwner(1, a);
  assert(engineOwnedMrs(a, &ref, 1) == 1 && ref.id == 1 && ref.count == 1);
  assert(releaseMrOwner(1, a, &last) && last);
  retireMr(1);
  assert(failAfter == 0 && engineMrs().empty() && mrOwners().empty());
  failAfter = -1;
}

static int registrations, releases;
static bool completed;
static bool failTransfer, failSync;
// The submitting thread probes its new private stream before the first copy.
// Progress on a different thread always sees a submitted stream.
static thread_local bool emptyStream;
static bool failProvider;
static int streams, events;

int flagcxP2pEngineRegEx(FlagcxP2pEngine *, uintptr_t, size_t, int,
                         FlagcxP2pMr &);

// The private v3 adaptor reads the peer address from this prefix.
struct mockComm {
  int dev;
  flagcxIbNetCommDevBase base;
  flagcxIbQp qps[kFlagcxP2pMaxQpsPerEngine];
  flagcxSocket sock;
};

flagcxResult_t flagcxIbEngineGetCommAddress(void *, flagcxSocketAddress *addr) {
  *addr = flagcxIbIfAddr;
  return flagcxSuccess;
}
static bool failDereg;

struct mockMr {
  uintptr_t base;
  uint32_t lkey, rkey;
};

static int topoMode;
static bool testIbPort;
static int expectedNetDev = 1;
static std::atomic<int> topoQueries{0};
flagcxResult_t flagcxP2pTopoInit(flagcxNetAdaptor *, flagcxP2pTopoManager **mgr,
                                 bool *unavailable) {
  *unavailable = !topoMode;
  *mgr = nullptr;
  if (!topoMode)
    return flagcxNotSupported;
  if (topoMode == 1)
    return flagcxSystemError;
  *mgr = static_cast<flagcxP2pTopoManager *>(calloc(1, sizeof(**mgr)));
  if (*mgr && topoMode == 2)
    (*mgr)->nGpus = 1; // A real lookup failure, not an empty topology.
  if (topoMode == 3) {
    // Device 2 is fastest. If excluded, device 1 beats the first listener
    // (0). Node order differs from device order to test mask indexing.
    assert(*mgr);
    (*mgr)->nGpus = 1;
    auto &server = (*mgr)->topoServer;
    server = static_cast<flagcxTopoServer *>(calloc(1, sizeof(*server)));
    assert(server);
    server->nodes[APU].count = 1;
    server->nodes[NET].count = 3;
    auto &paths = server->nodes[APU].nodes[0].paths[NET];
    paths = static_cast<flagcxTopoPath *>(calloc(3, sizeof(*paths)));
    assert(paths);
    for (int i = 0; i < 3; ++i) {
      server->nodes[NET].nodes[i].net.dev = 2 - i;
      paths[i].bw = 30 - 10 * i;
      paths[i].type = PATH_PIX;
    }
  }
  return *mgr ? flagcxSuccess : flagcxSystemError;
}

flagcxResult_t flagcxP2pTopoGetNetDevFiltered(flagcxP2pTopoManager *mgr,
                                              int gpuDev, const bool *eligible,
                                              int nDevs, int *dev) {
  ++topoQueries;
  if (topoMode == 2)
    return flagcxSystemError;
  return flagcxTopoGetLocalNetFiltered(mgr->topoServer, gpuDev, eligible, nDevs,
                                       dev);
}

flagcxResult_t flagcxIbEngineRegMr(int dev, void *data, size_t, int, int,
                                   void **out) {
  if (topoMode)
    assert(dev == expectedNetDev);
  if (failProvider) {
    *out = nullptr;
    return flagcxSystemError;
  }
  *out = new mockMr{reinterpret_cast<uintptr_t>(data), 17,
                    static_cast<uint32_t>(19 + registrations)};
  ++registrations;
  return flagcxSuccess;
}

flagcxResult_t flagcxIbEngineDeregMr(void *mr) {
  if (failDereg) {
    failDereg = false;
    return flagcxSystemError;
  }
  __atomic_fetch_add(&releases, 1, __ATOMIC_RELAXED);
  delete static_cast<mockMr *>(mr);
  return flagcxSuccess;
}

static int countFds() {
  auto *dir = opendir("/proc/self/fd");
  assert(dir);
  int n = 0;
  while (readdir(dir))
    ++n;
  closedir(dir);
  return n;
}

static void exerciseRpc(FlagcxP2pEngine *engine) {
  using namespace flagcxP2pControl;
  flagcxBootstrapHandle handle{};
  handle.magic = FLAGCX_SOCKET_MAGIC;
  handle.addr = *bootstrapGetNetIfAddr();
  int port = flagcxP2pEngineGetRpcPort(engine);
  assert(port > 0);
  if (handle.addr.sa.sa_family == AF_INET)
    handle.addr.sin.sin_port = htons(port);
  else
    handle.addr.sin6.sin6_port = htons(port);
  bootstrapState *client = nullptr;
  assert(bootstrapP2pConnect(&handle, handle.magic, nullptr, &client) ==
         flagcxSuccess);
  auto hello = protocolHello(kProtocolLegacy, kProtocolIbrc);
  ProtocolHello reply{};
  assert(bootstrapExchange(client, 0, kProtocolTag, &hello, sizeof(hello),
                           &reply, sizeof(reply)) == flagcxSuccess);
  assert(!protocolCompatible(hello, reply));
  bootstrapClose(client);
  assert(bootstrapP2pConnect(&handle, handle.magic, nullptr, &client) ==
         flagcxSuccess);
  // Leave a compatible peer connected but silent before tag 4. The next
  // control request must complete without closing the stalled peer first.
  bootstrapState *pausedPeer = client;
  hello = protocolHello(kProtocolShared, kProtocolIbrc);
  assert(bootstrapExchange(pausedPeer, 0, kProtocolTag, &hello, sizeof(hello),
                           &reply, sizeof(reply)) == flagcxSuccess);
  assert(protocolCompatible(hello, reply));
  assert(bootstrapP2pConnect(&handle, handle.magic, nullptr, &client) ==
         flagcxSuccess);
  char request[] = "GET";
  assert(bootstrapSend(client, 0, kTag, request, 3) == flagcxSuccess);
  pollfd readable{client->p2p->sock.fd, POLLIN, 0};
  assert(poll(&readable, 1, 4000) == 1 && (readable.revents & POLLIN));
  bootstrapClose(pausedPeer);
  int header[2] = {};
  assert(flagcxSocketRecv(&client->p2p->sock, header, sizeof(header)) ==
         flagcxSuccess);
  char response[256] = {};
  assert(header[0] == kTag && header[1] > 0 &&
         header[1] < int(sizeof(response)));
  assert(flagcxSocketRecv(&client->p2p->sock, response, header[1]) ==
         flagcxSuccess);
  assert(strstr(response, "\"status\":0"));
  bootstrapClose(client);
}

// Fail each allocation on the submitting thread up to and including
// publication. Successful retries must still be observable exactly once.
static void exerciseSubmissionFailures(FlagcxP2pConn *conn, FlagcxP2pMr mr,
                                       char *src, char *dst,
                                       FlagcxP2pRdmaDesc desc) {
  const uint64_t from = reinterpret_cast<uintptr_t>(src);
  const uint64_t to = reinterpret_cast<uintptr_t>(dst);
  const uint64_t bytes = 1;
  __atomic_store_n(&completed, true, __ATOMIC_RELEASE);
  enum Operation { Read, Write, ReadVector, WriteVector, WriteSync, RpcWrite };
  for (auto op : {Read, Write, ReadVector, WriteVector, WriteSync, RpcWrite}) {
    const bool read = op == Read || op == ReadVector;
    const bool sync = op == WriteSync || op == RpcWrite;
    bool succeeded = false;
    for (int n = 0; n < 64; ++n) {
      // Pass lvalues so the injector also catches argument copies.
      std::vector<FlagcxP2pMr> ids{mr};
      std::vector<void *> data{src};
      std::vector<size_t> sizes{bytes};
      std::vector<FlagcxP2pRdmaDesc> descs{desc};
      *src = read ? 0 : 25;
      *dst = read ? 25 : 0;
      uint64_t id = UINT64_MAX;
      int rc = -1;
      failAfter = n;
      switch (op) {
        case Read:
          rc = flagcxP2pEngineRead(conn, mr, src, bytes, desc, &id);
          break;
        case Write:
          rc = flagcxP2pEngineWrite(conn, mr, src, bytes, desc, &id);
          break;
        case ReadVector:
          rc = flagcxP2pEngineReadVector(conn, ids, data, sizes, descs, 1, &id);
          break;
        case WriteVector:
          rc =
              flagcxP2pEngineWriteVector(conn, ids, data, sizes, descs, 1, &id);
          break;
        case WriteSync:
          rc = flagcxP2pEngineWriteVectorSync(conn, ids, data, sizes, descs);
          break;
        case RpcWrite:
          rc = flagcxP2pRpcBatchWriteSync(conn, 1, &from, &to, &bytes);
          break;
      }
      const bool injected = failAfter < 0;
      failAfter = -1;
      if (rc != 0) {
        assert(injected && (sync || id == 0));
        assert(!streams && !events);
        continue;
      }
      if (!sync) {
        assert(id && id != UINT64_MAX);
        int done = 0;
        while (!done)
          assert(flagcxP2pEngineTest(conn, id, &done) == flagcxSuccess);
        assert(flagcxP2pEngineTest(conn, id, &done) == flagcxInvalidArgument);
      }
      assert(*src == 25 && *dst == 25 && !streams && !events);
      if (!injected) {
        assert(n > 0);
        succeeded = true;
        break;
      }
    }
    assert(succeeded);
  }
  // Drop all vector storage while the event is pending. Only the registered
  // buffers must outlive the asynchronous read.
  __atomic_store_n(&completed, false, __ATOMIC_RELEASE);
  *src = 0;
  *dst = 42;
  uint64_t id = 0;
  {
    const std::vector<FlagcxP2pMr> ids{mr};
    const std::vector<void *> data{src};
    const std::vector<size_t> sizes{bytes};
    const std::vector<FlagcxP2pRdmaDesc> descs{desc};
    assert(!flagcxP2pEngineReadVector(conn, ids, data, sizes, descs, 1, &id));
  }
  int done = 0;
  assert(id && !flagcxP2pEngineTest(conn, id, &done) && !done);
  __atomic_store_n(&completed, true, __ATOMIC_RELEASE);
  while (!done)
    assert(!flagcxP2pEngineTest(conn, id, &done));
  assert(*src == 42 && !streams && !events);
  *src = *dst = 0;
  __atomic_store_n(&completed, false, __ATOMIC_RELEASE);
}

static void exerciseThrowingIpcSubmission(FlagcxP2pConn *conn, FlagcxP2pMr mr,
                                          char *src, FlagcxP2pRdmaDesc dst) {
  auto &device = *deviceAdaptor;
  const auto select = device.setDevice;
  const auto createStream = device.streamCreate;
  const auto createEvent = device.eventCreate;
  const auto copy = device.deviceMemcpy;
  const auto record = device.eventRecord;
  const auto sync = device.streamSynchronize;
  static int syncs;
  device.streamSynchronize = [](flagcxStream_t) {
    if (emptyStream)
      return flagcxSuccess;
    assert(streams == 1 && events == 1);
    ++syncs;
    return flagcxSuccess;
  };
  auto expectFailure = [&](int expectedSyncs) {
    uint64_t id = UINT64_MAX;
    syncs = 0;
    assert(flagcxP2pEngineWrite(conn, mr, src, 1, dst, &id) == -1);
    assert(!id && !streams && !events && syncs == expectedSyncs);
  };
  device.setDevice = [](int) -> flagcxResult_t { throw flagcxSystemError; };
  expectFailure(0);
  device.setDevice = select;
  device.streamCreate = [](flagcxStream_t *) -> flagcxResult_t {
    throw std::bad_alloc();
  };
  expectFailure(0);
  device.streamCreate = createStream;
  device.eventCreate = [](flagcxEvent_t *,
                          flagcxEventType_t) -> flagcxResult_t {
    throw "event creation failed";
  };
  expectFailure(0);
  device.eventCreate = createEvent;
  // A throwing copy may already have enqueued work, even on the first IOV.
  device.deviceMemcpy = [](void *, void *, size_t, flagcxMemcpyType_t,
                           flagcxStream_t, void *) -> flagcxResult_t {
    emptyStream = false;
    throw flagcxSystemError;
  };
  expectFailure(1);
  device.deviceMemcpy = [](void *, void *, size_t, flagcxMemcpyType_t,
                           flagcxStream_t, void *) {
    emptyStream = false;
    return flagcxSystemError;
  };
  expectFailure(1);
  device.deviceMemcpy = copy;
  device.eventRecord = [](flagcxEvent_t, flagcxStream_t) -> flagcxResult_t {
    throw flagcxSystemError;
  };
  expectFailure(1);
  device.eventRecord = record;
  device.streamSynchronize = sync;
}

// A device operation can be unsupported even when Drain itself is supported.
static void exerciseDrainProgressError(FlagcxP2pEngine *engine,
                                       FlagcxP2pConn *conn,
                                       FlagcxP2pRdmaDesc dst) {
  char src = 0;
  uint64_t mr, id = 0, denied = UINT64_MAX;
  assert(!flagcxP2pRpcRegisterHost(engine, reinterpret_cast<uintptr_t>(&src), 1,
                                   &mr));
  const auto eventQuery = deviceAdaptor->eventQuery;
  const auto streamQuery = deviceAdaptor->streamQuery;
  deviceAdaptor->eventQuery = [](flagcxEvent_t) { return flagcxNotSupported; };
  deviceAdaptor->streamQuery = [](flagcxStream_t) {
    return __atomic_load_n(&completed, __ATOMIC_ACQUIRE) ? flagcxSuccess
                                                         : flagcxInProgress;
  };
  assert(!flagcxP2pEngineWrite(conn, mr, &src, 1, dst, &id) && id);
  flagcxResult_t status;
  while ((status = flagcxP2pEngineConnDrain(conn)) == flagcxInProgress)
    sched_yield();
  assert(status == flagcxUnhandledDeviceError);
  assert(flagcxP2pEngineDrain(engine) == flagcxUnhandledDeviceError);
  assert(flagcxP2pEngineWrite(conn, mr, &src, 1, dst, &denied) && !denied);
  int done = 0;
  assert(!flagcxP2pEngineTest(conn, id, &done) && !done);
  assert(streams == 1 && events == 1);
  __atomic_store_n(&completed, true, __ATOMIC_RELEASE);
  int result;
  do {
    result = flagcxP2pEngineTest(conn, id, &done);
  } while (!done);
  assert(result == flagcxNotSupported && !streams && !events);
  assert(flagcxP2pEngineConnDrain(conn) == flagcxSuccess);
  assert(flagcxP2pEngineDrain(engine) == flagcxSuccess);
  deviceAdaptor->eventQuery = eventQuery;
  deviceAdaptor->streamQuery = streamQuery;
  __atomic_store_n(&completed, false, __ATOMIC_RELEASE);
  flagcxP2pEngineMrDestroy(engine, mr);
}

// A completed transfer must not leave temporary MR references on a
// synchronous caller's stack, even if that caller has not resumed yet.
static void exerciseRpcDrain(FlagcxP2pEngine *engine, FlagcxP2pEngine *other,
                             FlagcxP2pConn *conn, uint64_t to, bool local) {
  char src[64]{};
  const uint64_t from = reinterpret_cast<uintptr_t>(src), bytes = 1;
  uint64_t mr, shared, replacement;
  assert(!flagcxP2pRpcRegisterHost(engine, from, sizeof(src), &mr));
  assert(!flagcxP2pRpcRegisterHost(other, from, sizeof(src), &shared));
  assert(shared == mr);
  const int before = releases;
  auto iput = provider.iput;
  auto test = provider.test;
  provider.iput = [](void *, uint64_t, uint64_t, size_t, int, int, void **,
                     void **, void **request) {
    *request = &completed;
    return flagcxSuccess;
  };
  provider.test = [](void *request, int *done, int *) {
    assert(request == &completed);
    *done = __atomic_load_n(&completed, __ATOMIC_ACQUIRE);
    return flagcxSuccess;
  };
  rpcWaiting = resumeRpc = false;
  auto call = std::async(std::launch::async, [&] {
    rpcCaller = true;
    int rc = flagcxP2pRpcBatchWriteSync(conn, 1, &from, &to, &bytes);
    rpcCaller = false;
    return rc;
  });
  while (!rpcWaiting)
    assert(call.wait_for(std::chrono::milliseconds(1)) ==
           std::future_status::timeout);
  auto drain = [&] {
    return local ? flagcxP2pEngineConnDrain(conn)
                 : flagcxP2pEngineDrain(engine);
  };
  assert(drain() == flagcxInProgress);
  assert(streams == int(local) && events == int(local));
  __atomic_store_n(&completed, true, __ATOMIC_RELEASE);
  flagcxResult_t status;
  while ((status = drain()) == flagcxInProgress)
    sched_yield();
  assert(status == flagcxSuccess);
  flagcxP2pEngineMrDestroy(engine, mr);
  assert(releases == before);
  flagcxP2pEngineMrDestroy(other, shared);
  assert(__atomic_load_n(&releases, __ATOMIC_ACQUIRE) == before + 1);
  assert(!flagcxP2pRpcRegisterHost(other, from, sizeof(src), &replacement));
  assert(replacement != mr);
  resumeRpc = true;
  assert(!call.get());
  assert(releases == before + 1);
  flagcxP2pEngineMrDestroy(other, replacement);
  assert(releases == before + 2);
  __atomic_store_n(&completed, false, __ATOMIC_RELEASE);
  provider.iput = iput;
  provider.test = test;
}

// Use a mock QP fence since the connection itself is a mockComm.
static std::atomic<int> flushFences{0};
flagcxResult_t flagcxIbEngineQuiesceRecvFlush(void *) {
  ++flushFences;
  return flagcxSuccess;
}

// Exercise the actual receive pool without a NIC. A full pool must not
// cause another data READ or let the caller observe premature completion.
static void exerciseFlushPressure(FlagcxP2pEngine *engine, FlagcxP2pConn *conn,
                                  FlagcxP2pRdmaDesc dst) {
  static flagcxIbRecvComm recv{};
  static flagcxIbMrHandle handle{};
  static ibv_mr region{};
  static std::atomic<int> reads{0}, attempts{0}, posted{0};
  static std::atomic<bool> available{false};
  static std::atomic<int> flushPolls{0};
  static auto flush = provider.iflush;
  static auto test = provider.test;
  const auto get = provider.iget;
  const auto batch = provider.igetBatch;
  const auto requirements = deviceAdaptor->gdrFlushRequirements;
  deviceAdaptor->gdrFlushRequirements = FLAGCX_GDR_READ_REQUIRES_FLUSH;
  char data[8]{};
  uint64_t mr;
  assert(!flagcxP2pEngineRegEx(engine, reinterpret_cast<uintptr_t>(data),
                               sizeof(data), FLAGCX_PTR_CUDA, mr));
  ibv_context context{};
  ibv_qp qp{};
  context.ops.post_send = [](ibv_qp *, ibv_send_wr *wr, ibv_send_wr **) {
    assert(wr->opcode == IBV_WR_RDMA_READ && !wr->next);
    ++posted;
    return 0;
  };
  qp.context = &context;
  recv.base.ready = recv.base.ndevs = recv.flushEnabled = 1;
  recv.flushInit.state = FLAGCX_IB_LAZY_INIT_READY;
  recv.devs[0].gpuFlush.qp.qp = &qp;
  handle.mrs[0] = &region;
  for (auto &req : recv.base.reqs)
    req.type = FLAGCX_NET_IB_REQ_FLUSH;
  provider.igetBatch = nullptr;
  provider.iget = [](void *, uint64_t, uint64_t, size_t, int, int, void **,
                     void **, void **request) {
    ++reads;
    *request = &reads;
    return flagcxSuccess;
  };
  provider.iflush = [](void *, int n, void **data, int *sizes, void **,
                       void **request) {
    if (available)
      recv.base.reqs[0].type = FLAGCX_NET_IB_REQ_UNUSED;
    void *mr = &handle;
    auto rc = flush(&recv, n, data, sizes, &mr, request);
    assert(rc == flagcxSuccess || (rc == flagcxInProgress && !*request));
    ++attempts;
    return rc;
  };
  provider.test = [](void *request, int *done, int *sizes) {
    if (request == &reads) {
      *done = 1;
      return flagcxSuccess;
    }
    assert(request == recv.base.reqs);
    if (++flushPolls <= 3) {
      *done = 0;
      return flagcxInProgress;
    }
    assert(flagcxIbCommonRecordDataCompletion(&recv.base, 0, 0,
                                              flagcxSuccess) == flagcxSuccess);
    return test(request, done, sizes);
  };
  uint64_t id = 0;
  int done = 0;
  assert(!flagcxP2pEngineRead(conn, mr, data, 1, dst, &id) && id);
  while (attempts < 2)
    sched_yield();
  assert(!flagcxP2pEngineTest(conn, id, &done) && !done && !posted);
  available = true;
  do {
    assert(!flagcxP2pEngineTest(conn, id, &done));
  } while (!done);
  assert(reads == 1 && posted == 1 && flushPolls == 4 && !flushFences);
  recv.flushEnabled = 0;
  provider.iflush = [](void *, int n, void **data, int *sizes, void **handles,
                       void **request) {
    return flush(&recv, n, data, sizes, handles, request);
  };
  assert(!flagcxP2pEngineRead(conn, mr, data, 1, dst, &id) && id);
  int result;
  do {
    result = flagcxP2pEngineTest(conn, id, &done);
  } while (!done);
  assert(result == flagcxNotSupported && reads == 2 && posted == 1);
  // A provider cannot relinquish the request and still return pending.
  provider.iflush = [](void *, int, void **, int *, void **, void **req) {
    *req = &posted;
    return flagcxSuccess;
  };
  provider.test = [](void *req, int *done, int *) {
    *done = 1;
    return req == &reads ? flagcxSuccess : flagcxInProgress;
  };
  assert(!flagcxP2pEngineRead(conn, mr, data, 1, dst, &id) && id);
  do {
    result = flagcxP2pEngineTest(conn, id, &done);
  } while (!done);
  assert(result == flagcxInternalError && flushFences == 1);
  provider.iget = get;
  provider.igetBatch = batch;
  provider.iflush = flush;
  provider.test = test;
  deviceAdaptor->gdrFlushRequirements = requirements;
  flagcxP2pEngineMrDestroy(engine, mr);
}

// Run in a fresh process so transfer 6 reproduces the two-port partial write.
static void exerciseMergedPortDescriptors() {
  setenv("FLAGCX_P2P_SLICE_SIZE", "1", 1);
  setenv("FLAGCX_P2P_FRAGMENT_LIMIT", "0", 1);
  flagcxIbMergedDevs[0].ndevs = 2;
  flagcxIbMergedDevs[0].devs[1] = 1;
  auto *a = flagcxP2pEngineCreate();
  auto *c = flagcxP2pEngineCreate();
  assert(a && c);
  char *metadata = nullptr;
  assert(!flagcxP2pEngineGetMetadata(c, &metadata));
  std::string host(metadata);
  delete[] metadata;
  host.resize(host.find('?'));
  host.resize(host.rfind(':'));
  auto connect = [&](bool local, FlagcxP2pConn **receiver) {
    auto accepting = std::async(std::launch::async, [c] {
      char ip[256]{};
      int gpu = -1;
      return flagcxP2pEngineAccept(c, ip, sizeof(ip), &gpu);
    });
    auto *sender = flagcxP2pEngineConnect(a, host.c_str(), 0,
                                          flagcxP2pEngineGetRpcPort(c), local);
    *receiver = accepting.get();
    assert(sender && *receiver);
    return sender;
  };
  FlagcxP2pConn *localPeer, *netPeer;
  auto *local = connect(true, &localPeer);
  auto *network = connect(false, &netPeer);

  // Two slices per IOV distinguish the slice index from the descriptor index.
  constexpr int count = 8, width = 2;
  char data[count * width]{}, target[count * width]{};
  char wire[FLAGCX_P2P_DESC_SIZE]{};
  uint64_t first, remote;
  const auto getInfo = provider.getMrInfo;
  provider.getMrInfo = [](void *, flagcxNetMrInfo *info) {
    info->nKeys = 2;
    info->lkeys[0] = 17;
    info->lkeys[1] = 18;
    info->rkeys[0] = 27;
    info->rkeys[1] = 28;
    return flagcxSuccess;
  };
  assert(!flagcxP2pRpcRegisterHost(a, reinterpret_cast<uintptr_t>(data),
                                   sizeof(data), &first));
  assert(!flagcxP2pRpcRegisterHost(c, reinterpret_cast<uintptr_t>(target),
                                   sizeof(target), &remote));
  provider.getMrInfo = getInfo;
  assert(!flagcxP2pEnginePrepareDesc(c, remote, target, sizeof(target), wire));
  FlagcxP2pRdmaDesc full{};
  flagcxP2pDeserializeRdmaDesc(wire, &full);
  assert(full.nmsgs == 2 && full.rkey == 27);
  std::vector<void *> buffers;
  std::vector<FlagcxP2pRdmaDesc> descs;
  for (int i = 0; i < count; ++i) {
    buffers.push_back(data + i * width);
    auto desc = i % 2 ? full : FlagcxP2pRdmaDesc{};
    desc.addr = full.addr + i * width;
    desc.size = width;
    desc.rkey = full.rkey;
    descs.push_back(desc);
  }
  uint64_t id = 0;
  auto wrong = descs[0];
  wrong.rkey = 28; // The second port's key is not a legacy key.
  assert(flagcxP2pEngineWrite(local, first, data, 1, wrong, &id) == -1);
  wrong = full;
  wrong.padding[0] ^= 1;
  assert(flagcxP2pEngineRead(local, first, data, 1, wrong, &id) == -1);

  // Use the real IBRC lane and key selection, replacing only verbs I/O.
  static flagcxIbSendComm comm{};
  static auto put = provider.iput;
  static auto get = provider.iget;
  static auto test = provider.test;
  ibv_context context{};
  ibv_qp qps[8]{};
  enum Format { Mixed, Full, Legacy };
  static Format format;
  static unsigned posts, lanes;
  context.ops.post_send = [](ibv_qp *qp, ibv_send_wr *wr, ibv_send_wr **) {
    flagcxNetSubmitContext op{};
    assert(flagcxNetGetSubmitContext(&op) == flagcxSuccess);
    assert(wr->sg_list->length == 1 && op.sequence == posts);
    ++posts;
    const bool legacy =
        format == Legacy || (format == Mixed && op.sequence / width % 2 == 0);
    assert(op.flags ==
           (legacy ? FLAGCX_NET_SUBMIT_DATA
                   : FLAGCX_NET_SUBMIT_DATA | FLAGCX_NET_SUBMIT_INDEPENDENT));
    const auto key =
        legacy ? 0 : flagcxP2pEngineOrderingKey(op.groupId, op.sequence);
    assert(op.orderingKey == key);
    const auto expected = key % 8;
    assert(qp->qp_num == expected);
    lanes |= 1u << expected;
    assert(wr->wr.rdma.rkey == 27 + expected % 2);
    auto *src = reinterpret_cast<char *>(wr->sg_list->addr);
    auto *dst = reinterpret_cast<char *>(wr->wr.rdma.remote_addr);
    if (wr->opcode == IBV_WR_RDMA_READ)
      std::swap(src, dst);
    *dst = *src;
    return 0;
  };
  comm.base.ready = comm.base.isSend = 1;
  comm.base.ndevs = 2;
  comm.base.nqps = 8;
  for (int i = 0; i < comm.base.nqps; ++i) {
    qps[i].context = &context;
    qps[i].qp_num = i;
    comm.base.qps[i] = {&qps[i], i % 2, i % 2};
  }
  provider.iput = [](void *, uint64_t from, uint64_t to, size_t n, int s, int d,
                     void **src, void **dst, void **req) {
    return put(&comm, from, to, n, s, d, src, dst, req);
  };
  provider.iget = [](void *, uint64_t from, uint64_t to, size_t n, int s, int d,
                     void **src, void **dst, void **req) {
    return get(&comm, from, to, n, s, d, src, dst, req);
  };
  provider.test = [](void *request, int *done, int *sizes) {
    auto *req = static_cast<flagcxIbRequest *>(request);
    assert(flagcxIbCommonRecordDataCompletion(&comm.base, req - comm.base.reqs,
                                              req->events[1] ? 1 : 0,
                                              flagcxSuccess) == flagcxSuccess);
    return test(request, done, sizes);
  };
  for (auto *conn : {network, local}) {
    for (auto kind : {Mixed, Full, Legacy}) {
      format = kind;
      const int bytes = kind == Mixed ? count * width : width;
      for (bool write : {false, true}) {
        posts = lanes = 0;
        for (int i = 0; i < bytes; ++i) {
          data[i] = write ? 42 + i : 0;
          target[i] = write ? 0 : 42 + i;
        }
        if (kind == Mixed) {
          auto submit =
              write ? flagcxP2pEngineWriteVector : flagcxP2pEngineReadVector;
          assert(!submit(conn, std::vector<FlagcxP2pMr>(count, first), buffers,
                         std::vector<size_t>(count, width), descs, count, &id,
                         {}));
        } else {
          auto desc = kind == Legacy ? descs.front() : full;
          desc.size = bytes;
          auto submit = write ? flagcxP2pEngineWrite : flagcxP2pEngineRead;
          assert(!submit(conn, first, data, bytes, desc, &id));
        }
        int done = 0;
        while (!done)
          assert(flagcxP2pEngineTest(conn, id, &done) == flagcxSuccess);
        assert(!memcmp(data, target, bytes));
        if (conn == network) {
          assert(posts == unsigned(bytes));
          if (kind == Legacy) {
            assert(lanes == 1);
            if (write)
              assert(id == 6 && target[0] == 42 && target[1] == 43);
          } else {
            assert(lanes & (lanes - 1)); // More than one QP.
            if (kind == Mixed)
              assert(lanes & 0xaa); // A v5 IOV used the second port.
          }
        }
      }
    }
  }
  provider.iput = put;
  provider.iget = get;
  provider.test = test;
  flagcxP2pEngineMrDestroy(a, first);
  flagcxP2pEngineMrDestroy(c, remote);
  for (auto *conn : {network, netPeer, local, localPeer})
    flagcxP2pEngineConnDestroy(conn);
  flagcxP2pEngineDestroy(a);
  flagcxP2pEngineDestroy(c);
  assert(registrations == releases);
}

// Feed the shared worker through IBRC's real pool, holding completions until
// the second transfer has seen both a partial post and a zero-post retry.
static void exerciseRequestPressure(FlagcxP2pConn *conn, FlagcxP2pMr mr,
                                    char *src, FlagcxP2pRdmaDesc dst) {
  static flagcxIbSendComm comm{};
  static std::atomic<int> posted{0}, blocked{0};
  static std::atomic<bool> release{false};
  static auto iput = provider.iput;
  static auto test = provider.test;
  ibv_context context{};
  ibv_qp qp{};
  context.ops.post_send = [](ibv_qp *, ibv_send_wr *wr, ibv_send_wr **) {
    assert(wr && !wr->next && wr->sg_list->length == 1);
    memcpy(reinterpret_cast<void *>(wr->wr.rdma.remote_addr),
           reinterpret_cast<void *>(wr->sg_list->addr), 1);
    ++posted;
    return 0;
  };
  qp.context = &context;
  comm.base.ready = comm.base.ndevs = comm.base.nqps = 1;
  comm.base.isSend = true;
  comm.base.qps[0].qp = &qp;
  provider.iput = [](void *, uint64_t from, uint64_t to, size_t bytes,
                     int local, int remote, void **source, void **target,
                     void **request) {
    auto rc =
        iput(&comm, from, to, bytes, local, remote, source, target, request);
    if (rc == flagcxInProgress) {
      assert(!*request);
      ++blocked;
    }
    return rc;
  };
  provider.test = [](void *request, int *done, int *sizes) {
    if (!release.load()) {
      *done = 0;
      return flagcxSuccess;
    }
    auto index = static_cast<flagcxIbRequest *>(request) - comm.base.reqs;
    assert(flagcxIbCommonRecordDataCompletion(&comm.base, index, 0,
                                              flagcxSuccess) == flagcxSuccess);
    return test(request, done, sizes);
  };

  auto submit = [&](int start, int count) {
    std::vector<void *> data;
    std::vector<FlagcxP2pRdmaDesc> descs;
    for (int i = start; i < start + count; ++i) {
      src[i] = static_cast<char>(1 + i % 127);
      data.push_back(src + i);
      auto desc = dst;
      desc.addr += i;
      desc.size = 1;
      descs.push_back(desc);
    }
    uint64_t id = 0;
    assert(!flagcxP2pEngineWriteVector(
        conn, std::vector<FlagcxP2pMr>(count, mr), data,
        std::vector<size_t>(count, 1), descs, count, &id));
    assert(id);
    return id;
  };
  constexpr int firstCount = MAX_REQUESTS - 1;
  assert(dst.size >= firstCount + 2);
  auto *target = reinterpret_cast<char *>(dst.addr);
  memset(target, 0, firstCount + 2);
  const auto first = submit(0, firstCount);
  while (posted < firstCount)
    sched_yield();
  const auto second = submit(firstCount, 2);
  while (blocked < 2)
    sched_yield();
  assert(posted == MAX_REQUESTS && !target[MAX_REQUESTS]);
  assert(flagcxP2pEngineConnDrain(conn) == flagcxInProgress);
  int done = 0;
  for (auto id : {first, second})
    assert(flagcxP2pEngineTest(conn, id, &done) == flagcxSuccess && !done);
  release = true;
  flagcxResult_t rc;
  while ((rc = flagcxP2pEngineConnDrain(conn)) == flagcxInProgress)
    sched_yield();
  assert(rc == flagcxSuccess && posted == firstCount + 2);
  assert(!memcmp(src, target, firstCount + 2));
  for (auto id : {first, second})
    assert(flagcxP2pEngineTest(conn, id, &done) == flagcxSuccess && done);
  provider.iput = iput;
  provider.test = test;
}

// Same-process IPC bypasses import. Exercise mapping cleanup with two
// synthetic imports and a provider that consumes a handle before throwing.
static void exerciseMappingCleanup() {
  struct {
    std::vector<void *> openedIpcPtrs;
    flagcxEvent_t event = nullptr;
    flagcxStream_t stream = nullptr;
  } xfer;
  int handles[2]{};
  xfer.openedIpcPtrs = {&handles[0], &handles[1]};
  auto close = deviceAdaptor->ipcMemHandleClose;
  deviceAdaptor->ipcMemHandleClose = [](void *ptr) -> flagcxResult_t {
    auto *consumed = static_cast<int *>(ptr);
    assert(!*consumed);
    *consumed = 1;
    throw flagcxSystemError;
  };
  assert(cleanupIpcXfer(&xfer) == flagcxUnhandledDeviceError);
  assert(handles[0] == 1 && handles[1] == 1 && xfer.openedIpcPtrs.empty());
  auto open = deviceAdaptor->ipcMemHandleOpen;
  static int imported[2], index, failAt, mode;
  deviceAdaptor->ipcMemHandleOpen = [](flagcxIpcMemHandle_t,
                                       void **out) -> flagcxResult_t {
    assert(!*out);
    const int i = index++;
    if (i == failAt && mode == 0)
      throw std::bad_alloc();
    *out = &imported[i];
    if (i != failAt)
      return flagcxSuccess;
    if (mode == 1)
      throw std::bad_alloc();
    return flagcxSystemError;
  };
  deviceAdaptor->ipcMemHandleClose = [](void *ptr) {
    assert(++*static_cast<int *>(ptr) == 1);
    return flagcxSuccess;
  };
  for (failAt = 0; failAt < 2; ++failAt) {
    for (mode = 0; mode < 3; ++mode) {
      imported[0] = imported[1] = index = 0;
      for (int i = 0; i <= failAt; ++i)
        assert(flagcxP2pOpenIpcMapping(xfer, nullptr) == (i != failAt));
      assert(cleanupIpcXfer(&xfer) == flagcxSuccess);
      assert(imported[0] == (failAt == 1 || mode != 0));
      assert(imported[1] == (failAt == 1 && mode != 0));
    }
  }
  deviceAdaptor->ipcMemHandleOpen = open;
  deviceAdaptor->ipcMemHandleClose = close;

  // A normal failure may be retried once. A throw must never be retried.
  int calls = 0;
  void *handle = &calls;
  auto retryClose = +[](void *ptr) -> flagcxResult_t {
    if (++*static_cast<int *>(ptr) == 1)
      return flagcxSystemError;
    throw flagcxUnhandledDeviceError;
  };
  assert(releaseIpcHandle(handle, retryClose, true, "test close") ==
         flagcxSystemError);
  assert(!handle && calls == 2);
  handle = &calls;
  assert(releaseIpcHandle(handle, retryClose, true, "test close") ==
         flagcxUnhandledDeviceError);
  assert(!handle && calls == 3);
}

// Zero-byte members complete without ever being counted as submitted.
static void exercisePollingWithoutAllocation() {
  int ready = 0;
  flagcxP2pTransferBackend backend{};
  backend.context = &ready;
  backend.post = [](void *ctx, const flagcxP2pTransferOp *, uint32_t count,
                    void **requests, flagcxTransportPostResult *post) {
    assert(count == 1);
    requests[0] = ctx;
    return flagcxTransportPostResultInit(post, 1, 1, flagcxSuccess);
  };
  backend.test = [](void *, void *request, int *done) {
    *done = *static_cast<int *>(request);
    return flagcxSuccess;
  };
  flagcxP2pTransferOp ops[2]{};
  ops[0].size = 1;
  flagcxP2pTransfer transfer;
  flagcxP2pTransferStatus status{};
  assert(flagcxP2pTransferInit(&transfer, &backend, ops, 2, 2, 2, 1, 0) ==
         flagcxSuccess);
  assert(flagcxP2pTransferProgress(&transfer, &status) == flagcxSuccess);
  assert(status.submitted == 1 && status.inFlight == 1);
  for (ready = 0; ready <= 1; ++ready) {
    failAfter = 0;
    const auto result = flagcxP2pTransferProgress(&transfer, &status);
    assert(failAfter == 0);
    failAfter = -1;
    assert(result == flagcxSuccess && status.result == flagcxSuccess);
    assert(status.done == ready && status.releaseAllowed == ready);
  }
  assert(flagcxP2pTransferReset(&transfer) == flagcxSuccess);
}

// Interpose only in this isolated host executable. Each discovery case starts
// a fresh process so no reset of the process-wide IB registry is required.
static std::atomic<int> enumerations{0};
static std::promise<void> enumerating, resumeEnumeration;
static bool discoveryError;

#ifdef USE_IBUC
extern flagcxNetAdaptor flagcxNetIbuc;
static bool retransSupported = true, populateDevice;
static int orderingProbes;
bool flagcxIbRetransUdSupported() { return retransSupported; }
int flagcxIbRelaxedOrderingCapable() {
  ++orderingProbes;
  return 1;
}
#endif

flagcxResult_t flagcxWrapIbvSymbols() { return flagcxSuccess; }
flagcxResult_t flagcxWrapIbvForkInit() { return flagcxSuccess; }
flagcxResult_t flagcxWrapIbvGetDeviceList(ibv_device ***list, int *count) {
  assert(++enumerations == 1);
  enumerating.set_value();
  resumeEnumeration.get_future().wait();
  *list = nullptr;
  *count = 0;
#ifdef USE_IBUC
  // Simulate discovery of a usable port without opening a verbs device.
  if (populateDevice) {
    flagcxNIbDevs = flagcxNMergedIbDevs = 1;
    flagcxIbMergedDevs[0].ndevs = 1;
    flagcxIbMergedDevs[0].devs[0] = 0;
  }
#endif
  return discoveryError ? flagcxSystemError : flagcxSuccess;
}

static void exerciseDiscovery(bool error) {
  discoveryError = error;
  setenv("FLAGCX_IB_DISABLE", "0", 1);
  auto first = provider.init, second = provider.init;
#ifdef USE_IBUC
  retransSupported = false;
  assert(flagcxNetIbuc.init() == flagcxNotSupported && !enumerations);
  retransSupported = true;
  second = flagcxNetIbuc.init;
  if (error || populateDevice)
    std::swap(first, second);
#endif
  std::atomic<int> started{0}, returned{0};
  std::vector<std::thread> callers;
  for (int i = 0; i < 16; ++i) {
    callers.emplace_back([&, i] {
      ++started;
      auto result = (i % 2 ? second : first)();
      ++returned;
      assert(result == (error ? flagcxInternalError : flagcxSuccess));
    });
    if (!i)
      enumerating.get_future().wait();
  }
  while (started.load() != 16)
    std::this_thread::yield();
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  assert(!returned.load());
  resumeEnumeration.set_value();
  for (auto &caller : callers)
    caller.join();
  assert(first() == (error ? flagcxInternalError : flagcxSuccess));
  assert(second() == (error ? flagcxInternalError : flagcxSuccess));
  assert(enumerations == 1 && returned == 16);
#ifdef USE_IBUC
  if (populateDevice) {
    assert(orderingProbes == 1 && flagcxIbRelaxedOrderingEnabled == 1);
    return;
  }
#endif
  int count = -1;
  if (!error)
    assert(provider.devices(&count) == flagcxSuccess && !count);
  else {
    assert(provider.devices(&count) == flagcxInternalError && count == -1);
    flagcxNetProperties_t props{};
    assert(provider.getProperties(0, &props) == flagcxInternalError);
    char name[] = "missing";
    assert(provider.getDevFromName(name, &count) == flagcxInternalError);
  }
}

static void exerciseRegistrationProbe(flagcxDeviceAdaptor &device) {
  auto *engine = flagcxP2pEngineCreate();
  assert(engine);
  char probe[64]{};
  const auto addr = reinterpret_cast<uintptr_t>(probe);
  const auto before = registrations;
  static int calls, throwAt;
  device.getPointerType = [](const void *, int *type) {
    *type = FLAGCX_PTR_CUDA;
    return flagcxSuccess;
  };
  device.getAddressRange = [](const void *ptr, void **base, size_t *size) {
    if (++calls == throwAt)
      throw flagcxSystemError;
    *base = const_cast<void *>(ptr);
    *size = sizeof(probe);
    return flagcxSuccess;
  };
  uint64_t id = UINT64_MAX;
  auto reject = [&](int n) {
    calls = 0;
    throwAt = n;
    assert(flagcxP2pRpcRegister(engine, addr, sizeof(probe), &id) == -1);
    assert(calls == n && id == UINT64_MAX && registrations == before);
  };
  reject(1); // Only the allocation identity probe runs.
  static int creates, gets, frees;
  static char bytes[16]{};
  device.ipcMemHandleCreate = [](flagcxIpcMemHandle_t *handle, size_t *size) {
    ++creates;
    *handle = reinterpret_cast<flagcxIpcMemHandle_t>(bytes);
    *size = sizeof(bytes);
    return flagcxSuccess;
  };
  device.ipcMemHandleGet = [](flagcxIpcMemHandle_t, void *) {
    ++gets;
    return flagcxSuccess;
  };
  device.ipcMemHandleFree = [](flagcxIpcMemHandle_t) {
    ++frees;
    return flagcxSuccess;
  };
  reject(1);
  calls = throwAt = 0;
  for (int i = 0; i < 100; ++i) {
    uint64_t current = 0;
    assert(!flagcxP2pRpcRegister(engine, addr, sizeof(probe), &current));
    if (!i)
      id = current;
    assert(id == current && id && id != UINT64_MAX);
  }
  assert(calls == 100 && creates == 1 && gets == 1 && frees == 1);
  assert(registrations == before + 1);
  // Even a cache hit has to validate the current allocation.
  throwAt = calls + 1;
  uint64_t failed = UINT64_MAX;
  assert(flagcxP2pRpcRegister(engine, addr, sizeof(probe), &failed) == -1);
  assert(failed == UINT64_MAX && calls == throwAt && creates == 1);
  for (int i = 0; i < 100; ++i)
    flagcxP2pEngineMrDestroy(engine, id);
  assert(releases == registrations);

  // Legacy devices still need IPC export for classification on every call.
  const auto flags = device.internalFlags;
  device.internalFlags |= FLAGCX_DEVICE_ADAPTOR_INTERNAL_LEGACY_V1;
  const auto query = device.getPointerType;
  device.getPointerType = nullptr;
  uint64_t duplicate = 0;
  assert(!flagcxP2pRpcRegister(engine, addr, sizeof(probe), &id));
  assert(!flagcxP2pRpcRegister(engine, addr, sizeof(probe), &duplicate));
  assert(duplicate == id && registrations == before + 2);
  assert(calls == 103 && creates == 3 && gets == 3 && frees == 3);
  flagcxP2pEngineMrDestroy(engine, id);
  flagcxP2pEngineMrDestroy(engine, duplicate);
  device.internalFlags = flags;
  device.getPointerType = query;
  device.getAddressRange = [](const void *, void **, size_t *) {
    return flagcxNotSupported;
  };
  assert(!flagcxP2pRpcRegister(engine, addr, sizeof(probe), &id));
  assert(id && id != UINT64_MAX && registrations == before + 3);
  flagcxP2pEngineMrDestroy(engine, id);
  assert(releases == registrations);
  device.ipcMemHandleCreate = nullptr;
  device.ipcMemHandleGet = nullptr;
  device.ipcMemHandleFree = nullptr;
  device.getAddressRange = nullptr;
  device.getPointerType = nullptr;
  flagcxP2pEngineDestroy(engine);
}

static void exerciseThrowingAddressTrace(flagcxDeviceAdaptor &device) {
  // Change the process-wide trace settings only while no engines are live.
  const auto level = flagcxDebugLevel;
  const auto mask = flagcxDebugMask;
  flagcxDebugLevel = FLAGCX_LOG_TRACE;
  flagcxDebugMask = FLAGCX_P2P;
  auto *engine = flagcxP2pEngineCreate();
  assert(engine);
  static int calls;
  auto getRange = device.getAddressRange;
  device.getAddressRange = [](const void *, void **,
                              size_t *) -> flagcxResult_t {
    ++calls;
    throw std::bad_alloc();
  };
  const int before = registrations;
  char probe[64] = {}, desc[FLAGCX_P2P_DESC_SIZE] = {};
  uint64_t id = 0;
  assert(!flagcxP2pRpcRegisterHost(engine, reinterpret_cast<uintptr_t>(probe),
                                   sizeof(probe), &id));
  device.getAddressRange = getRange;
  assert(calls == 1 && id && registrations == before + 1);
  assert(!flagcxP2pEnginePrepareDesc(engine, id, probe, sizeof(probe), desc));
  flagcxP2pEngineMrDestroy(engine, id);
  assert(releases == before + 1);
  assert(flagcxP2pEnginePrepareDesc(engine, id, probe, 1, desc) != 0);
  flagcxP2pEngineDestroy(engine);
  flagcxDebugMask = mask;
  flagcxDebugLevel = level;
}

static void exerciseSocketFailure() {
  // Exercise the real IBRC connect path before installing the mock provider.
  flagcxIbHandle h{};
  h.connectAddr.sin.sin_family = AF_INET;
  h.connectAddr.sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  h.magic = FLAGCX_SOCKET_MAGIC;
  rlimit original{};
  assert(!getrlimit(RLIMIT_NOFILE, &original));
  auto limit = original;
  limit.rlim_cur = 0;
  assert(!setrlimit(RLIMIT_NOFILE, &limit));
#ifdef FLAGCX_TEST_MALLINFO2
  auto live = [] {
    auto usage = mallinfo2();
    return usage.uordblks + usage.hblkhd;
  };
  size_t baseline = 0;
#endif
  for (int i = 0; i <= 12; ++i) {
    void *comm = nullptr;
    assert(provider.connect(0, &h, &comm) == flagcxSystemError);
    assert(!comm && !h.stage.comm);
    assert(flagcxIbEngineResetConnect(&h) == flagcxSuccess);
    assert(flagcxIbEngineResetConnect(&h) == flagcxSuccess);
#ifdef FLAGCX_TEST_MALLINFO2
    if (!i)
      baseline = live();
    assert(live() < baseline + sizeof(flagcxIbSendComm));
#endif
  }
  assert(!setrlimit(RLIMIT_NOFILE, &original));
}

static void exerciseAcceptRollback() {
  // Simulate a legacy sender requesting an SRQ over the real IBRC metadata
  // channel. Reject it after geometry negotiation but before touching verbs.
  flagcxIbEngineConnectionConfig config{2, -1, 4096, -1, 7};
  assert(flagcxIbEngineSetConnectionConfig(&config) == flagcxSuccess);
  flagcxNMergedIbDevs = 2;
  flagcxIbMergedDevs[0].ndevs = 1;
  flagcxIbMergedDevs[1].ndevs = 2;
  char frame[FLAGCX_NET_HANDLE_MAXSIZE]{};
  assert(flagcxIbEngineOffer(0, frame) == flagcxSuccess);
  flagcxIbEngineGeometry g{};
  memcpy(&g, frame + flagcxIbEngineGeometryOffset, sizeof(g));
  config.qpsPerConn = 4;
  assert(flagcxIbEngineSetConnectionConfig(&config) == flagcxSuccess);
  assert(flagcxIbEngineNegotiate(1, frame) == flagcxSuccess);
  flagcxIbIfAddr.sin.sin_family = AF_INET;
  flagcxIbIfAddr.sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  const int baseline = countFds();
  flagcxIbHandle handle{};
  void *listener = nullptr, *out = nullptr;
  assert(!provider.listen(1, &handle, &listener));
  auto &stage = static_cast<flagcxIbListenComm *>(listener)->stage;
  flagcxIbConnectionMetadata remote{};
  remote.ndevs = 1;
  remote.nqps = 2;
  remote.splitDataOnQps = g.split;
  remote.retransEnabled = 1;
  const int listening = countFds();
  for (int i = 0; i < 6; ++i) {
    flagcxSocket peer{};
    assert(!flagcxSocketInit(&peer, &handle.connectAddr, handle.magic,
                             flagcxSocketTypeNetIb));
    assert(!flagcxSocketConnect(&peer));
    if (i == 5) {
      // Close the listener with an accepted socket and partial metadata.
      assert(!flagcxSocketSend(&peer, &remote, 1));
      while (!stage.offset)
        assert(!provider.accept(listener, &out) && !out);
      assert(stage.comm && stage.buffer);
      assert(!provider.closeListen(listener));
    } else {
      assert(!flagcxSocketSend(&peer, &remote, sizeof(remote)));
      flagcxResult_t rc;
      do {
        rc = provider.accept(listener, &out);
      } while (!rc && !out);
      assert(rc == flagcxNotSupported && !out);
      assert(!stage.comm && !stage.buffer && !stage.offset);
    }
    pollfd readable{peer.fd, POLLIN, 0};
    assert(poll(&readable, 1, 2000) == 1);
    char byte;
    assert(recv(peer.fd, &byte, 1, 0) == 0);
    assert(!flagcxSocketClose(&peer));
    assert(countFds() == (i == 5 ? baseline : listening));
  }
  flagcxIbEngineClearConnectionConfig();
}

// A compatible hello followed by a short tag-4 frame must fail before either
// data-plane callback. The caller reuses both engines for a valid handshake.
static void exerciseShortHandles(FlagcxP2pEngine *a, FlagcxP2pEngine *b,
                                 const std::string &host) {
  using namespace flagcxP2pControl;
  flagcxBootstrapHandle handle{};
  bootstrapState *listener = nullptr;
  assert(!bootstrapP2pListen(FLAGCX_SOCKET_MAGIC, nullptr, &handle, &listener));
  const int port = handle.addr.sa.sa_family == AF_INET
                       ? ntohs(handle.addr.sin.sin_port)
                       : ntohs(handle.addr.sin6.sin6_port);
  flagcxBootstrapHandle target{};
  const auto addr = hostPort(host.c_str(), flagcxP2pEngineGetRpcPort(b));
  assert(!flagcxSocketGetAddrFromString(&target.addr, addr.c_str()));

  for (bool outbound : {false, true}) {
    auto result = std::async(std::launch::async, [&] {
      if (outbound)
        return flagcxP2pEngineConnect(a, host.c_str(), 0, port, true);
      char ip[256]{};
      int gpu = -1;
      return flagcxP2pEngineAccept(b, ip, sizeof(ip), &gpu);
    });
    bootstrapState *peer = nullptr;
    if (outbound)
      assert(!bootstrapP2pAcceptTimed(listener, &peer, 2000));
    else
      assert(!bootstrapP2pConnectTimed(&target, FLAGCX_SOCKET_MAGIC, nullptr,
                                       &peer, 2000));
    auto hello = protocolHello(kProtocolShared, kProtocolIbrc);
    ProtocolHello reply{};
    assert(!bootstrapExchange(peer, 0, kProtocolTag, &hello, sizeof(hello),
                              &reply, sizeof(reply)));
    assert(protocolCompatible(hello, reply));
    char frame[FLAGCX_NET_HANDLE_MAXSIZE]{};
    if (outbound)
      assert(!bootstrapP2pRecvExact(peer, 4, frame, sizeof(frame)));
    assert(!bootstrapSend(peer, 0, 4, frame, flagcxIbEngineGeometryOffset));
    assert(!result.get());
    assert(!bootstrapClose(peer));
  }
  assert(!bootstrapClose(listener));
}

static void exerciseHandshake() {
  flagcxNIbDevs = flagcxNMergedIbDevs = 2;
  flagcxIbMergedDevs[1].ndevs = 2;
  flagcxIbMergedDevs[1].devs[0] = 1;
  flagcxIbMergedDevs[1].devs[1] = 0;
  auto configure = [](int qps) {
    flagcxIbEngineConnectionConfig config{qps, -1, 4096, -1, 7};
    assert(flagcxIbEngineSetConnectionConfig(&config) == flagcxSuccess);
  };
  for (int a : {0, 1})
    for (int b : {0, 1}) {
      for (int other : {2, 4}) {
        char frame[FLAGCX_NET_HANDLE_MAXSIZE]{};
        configure(other);
        assert(flagcxIbEngineOffer(b, frame) == flagcxSuccess);
        configure(4);
        assert(flagcxIbEngineNegotiate(a, frame) == flagcxSuccess);
        assert(flagcxIbEngineOffer(a, frame) == flagcxSuccess);
        flagcxIbEngineGeometry g{};
        memcpy(&g, frame + flagcxIbEngineGeometryOffset, sizeof(g));
        assert(g.ports == (a == b ? a + 1u : 1u) &&
               g.qpsPerPort == unsigned(other));
        g.split ^= 1;
        memcpy(frame + flagcxIbEngineGeometryOffset, &g, sizeof(g));
        assert(flagcxIbEngineNegotiate(a, frame) == flagcxInvalidUsage);
        memset(frame, 0, sizeof(frame));
        assert(flagcxIbEngineNegotiate(a, frame) == flagcxSuccess);
        flagcxIbEngineClearConnectionConfig();
      }
    }

  provider.devices = [](int *n) {
    *n = 3;
    return flagcxSuccess;
  };
  flagcxNIbDevs = flagcxNMergedIbDevs = 3;
  for (int i = 0; i < 3; ++i) {
    flagcxIbMergedDevs[i].ndevs = 1;
    flagcxIbMergedDevs[i].devs[0] = i;
    flagcxIbDevs[i].portNum = 1;
  }
  static bool failListen[3]{};
  static auto listenDev = provider.listen;
  provider.listen = [](int dev, void *handle, void **out) {
    if (failListen[dev]) {
      *out = nullptr;
      return flagcxSystemError;
    }
    return listenDev(dev, handle, out);
  };
  topoMode = 1;
  assert(!flagcxP2pEngineCreate());
  const int baselineFds = countFds();
  topoMode = 2;
  assert(!flagcxP2pEngineCreate());
  assert(countFds() == baselineFds);
  topoMode = 3;
  char data[64]{};
  uint64_t id = 0;
  if (testIbPort) {
    topoMode = 4;
    assert(!flagcxP2pEngineCreate()); // Host-only still honors the IB port.
    topoMode = 3;
    assert(!flagcxP2pEngineCreate()); // No listener on port 2 yet.
    flagcxIbDevs[0].portNum = flagcxIbDevs[1].portNum = 2;
    failListen[0] = failListen[1] = true;
    assert(!flagcxP2pEngineCreate()); // Device 2 is on the wrong port.
    failListen[0] = failListen[1] = false;
  } else {
    expectedNetDev = 2;
    for (bool failSlowest : {false, true}) {
      failListen[0] = failSlowest;
      auto *engine = flagcxP2pEngineCreate();
      assert(engine);
      assert(!flagcxP2pRpcRegisterHost(
          engine, reinterpret_cast<uintptr_t>(data), sizeof(data), &id));
      flagcxP2pEngineDestroy(engine);
    }
    failListen[0] = failListen[1] = failListen[2] = true;
    assert(!flagcxP2pEngineCreate());
    // Keep the fastest listener down through registration and both roles.
    failListen[0] = failListen[1] = false;
  }
  expectedNetDev = 1;
  topoQueries = 0;
  auto *a = flagcxP2pEngineCreate();
  auto *b = flagcxP2pEngineCreate();
  assert(a && b);
  assert(topoQueries == 2);
  assert(!flagcxP2pRpcRegisterHost(a, reinterpret_cast<uintptr_t>(data),
                                   sizeof(data), &id));
  static std::atomic<int> dataCalls{0};
  static auto connect = provider.connect;
  provider.connect = [](int dev, void *handle, void **out) {
    ++dataCalls;
    assert(dev == expectedNetDev);
    return connect(dev, handle, out);
  };
  static auto accept = provider.accept;
  provider.accept = [](void *listener, void **out) {
    ++dataCalls;
    assert(static_cast<flagcxIbListenComm *>(listener)->dev == expectedNetDev);
    return accept(listener, out);
  };
  char *metadata = nullptr;
  assert(!flagcxP2pEngineGetMetadata(b, &metadata));
  std::string host(metadata);
  delete[] metadata;
  host.resize(host.find('?'));
  host.resize(host.rfind(':'));
  exerciseShortHandles(a, b, host);
  assert(dataCalls == 0);
  auto accepting = std::async(std::launch::async, [b] {
    char ip[256]{};
    int gpu = -1;
    return flagcxP2pEngineAccept(b, ip, sizeof(ip), &gpu);
  });
  auto *sender = flagcxP2pEngineConnect(a, host.c_str(), 0,
                                        flagcxP2pEngineGetRpcPort(b), true);
  auto *receiver = accepting.get();
  assert(sender && receiver && topoQueries == 2);
  assert(dataCalls == 4);
  static int sends, recvs;
  provider.closeSend = [](void *p) {
    if (++sends == 1)
      return flagcxSystemError;
    delete static_cast<mockComm *>(p);
    return flagcxSuccess;
  };
  provider.closeRecv = [](void *p) {
    if (++recvs == 1)
      return flagcxInProgress;
    delete static_cast<mockComm *>(p);
    return flagcxSuccess;
  };
  flagcxP2pEngineConnDestroy(sender);
  flagcxP2pEngineConnDestroy(receiver);
  flagcxP2pEngineDestroy(a);
  flagcxP2pEngineDestroy(b);
  assert(sends == 3 && recvs == 3 && registrations == releases);
  assert(countFds() == baselineFds);
}

static thread_local int currentGpu;
static flagcxResult_t readGpu(int *gpu) {
  *gpu = currentGpu;
  return flagcxSuccess;
}

static flagcxResult_t selectGpu(int gpu) {
  currentGpu = gpu;
  return flagcxSuccess;
}

static void exerciseHostOnly(flagcxDeviceAdaptor &device, FlagcxP2pEngine *a,
                             bool gpuPeer) {
  char src[16] = "abcdefgh", dst[16] = "12345678", other[16]{};
  const auto addr = reinterpret_cast<uintptr_t>(src);
  uint64_t local = 0, remote = 0, id = UINT64_MAX;
  assert(!flagcxP2pRpcRegisterHost(a, addr, sizeof(src), &local));

  // Exercise a host-only peer and a peer that can also register GPU memory.
  const auto count = device.getDeviceCount;
  const auto get = device.getDevice;
  const auto set = device.setDevice;
  if (gpuPeer) {
    device.getDeviceCount = [](int *n) {
      *n = 1;
      return flagcxSuccess;
    };
    device.getDevice = readGpu;
    device.setDevice = selectGpu;
  }
  auto *b = flagcxP2pEngineCreate();
  assert(b);
  assert(!flagcxP2pRpcRegisterHost(b, reinterpret_cast<uintptr_t>(dst),
                                   sizeof(dst), &remote));
  auto describe = [b](uint64_t mr, void *ptr) {
    char bytes[FLAGCX_P2P_DESC_SIZE]{};
    assert(!flagcxP2pEnginePrepareDesc(b, mr, ptr, 4, bytes));
    FlagcxP2pRdmaDesc desc{};
    flagcxP2pDeserializeRdmaDesc(bytes, &desc);
    return desc;
  };
  auto first = describe(remote, dst + 1);
  auto second = describe(remote, dst + 5);
  char *metadata = nullptr;
  assert(!flagcxP2pEngineGetMetadata(b, &metadata));
  std::string host(metadata);
  delete[] metadata;
  host.resize(host.find('?'));
  host.resize(host.rfind(':'));
  auto accepting = std::async(std::launch::async, [b] {
    char ip[256]{};
    int gpu = -1;
    return flagcxP2pEngineAccept(b, ip, sizeof(ip), &gpu);
  });
  auto *sender = flagcxP2pEngineConnect(a, host.c_str(), 0,
                                        flagcxP2pEngineGetRpcPort(b), true);
  auto *receiver = accepting.get();
  assert(sender && receiver && flagcxP2pEngineConnIsLocal(sender));
  assert(!flagcxP2pEngineWrite(sender, local, src + 2, 4, first, &id));
  assert(!id && !strcmp(dst, "1cdef678"));
  assert(!flagcxP2pEngineRead(sender, local, src, 3, second, &id));
  assert(!id && !strcmp(src, "678defgh"));
  assert(!flagcxP2pEngineWriteVector(sender, {local, local}, {src, src + 6},
                                     {2, 2}, {first, second}, 2, &id));
  assert(!id && !strcmp(dst, "167efgh8"));
  assert(!flagcxP2pEngineReadVector(sender, {local, local}, {src, src + 6},
                                    {2, 2}, {second, first}, 2, &id));
  assert(!id && !strcmp(src, "gh8def67"));
  auto invalid = second;
  invalid.size = 1;
  assert(flagcxP2pEngineWriteVector(sender, {local, local}, {src, src + 6},
                                    {2, 2}, {first, invalid}, 2, &id));
  assert(!id && !strcmp(dst, "167efgh8"));
  if (gpuPeer) {
    uint64_t gpu = 0;
    assert(!flagcxP2pEngineRegEx(b, reinterpret_cast<uintptr_t>(other),
                                 sizeof(other), FLAGCX_PTR_CUDA, gpu));
    auto mixed = describe(gpu, other);
    assert(flagcxP2pEngineWriteVector(sender, {local, local}, {src, src + 6},
                                      {2, 2}, {first, mixed}, 2, &id));
    assert(!id && !strcmp(dst, "167efgh8") && !other[0]);
    assert(!flagcxP2pEngineWriteVector(sender, {local, local}, {src, src + 6},
                                       {2, 0}, {first, mixed}, 2, &id));
    assert(!id && !strcmp(dst, "1ghefgh8") && !other[0]);
  }
  assert(!streams && !events);
  flagcxP2pEngineConnDestroy(sender);
  flagcxP2pEngineConnDestroy(receiver);
  flagcxP2pEngineDestroy(b);
  device.getDeviceCount = count;
  device.getDevice = get;
  device.setDevice = set;
  flagcxP2pEngineMrDestroy(a, local);

  static int queries;
  queries = 0;
  device.getPointerType = [](const void *, int *type) {
    ++queries;
    *type = FLAGCX_PTR_HOST;
    return flagcxSuccess;
  };
  assert(!flagcxP2pEngineReg(a, addr, sizeof(src), local));
  flagcxP2pEngineMrDestroy(a, local);
  assert(!flagcxP2pRpcRegister(a, addr, sizeof(src), &local));
  flagcxP2pEngineMrDestroy(a, local);
  assert(queries == 2);
  const int before = registrations;
  local = UINT64_MAX;
  static int result;
  device.getPointerType = [](const void *, int *out) {
    *out = result;
    return result < 0 ? flagcxNotSupported : flagcxSuccess;
  };
  for (int type : {FLAGCX_PTR_CUDA, 0, -1}) {
    result = type;
    assert(flagcxP2pEngineReg(a, addr, sizeof(src), local));
    assert(flagcxP2pRpcRegister(a, addr, sizeof(src), &local));
  }
  device.getPointerType = nullptr;
  assert(flagcxP2pEngineReg(a, addr, sizeof(src), local));
  assert(local == UINT64_MAX && registrations == before);
}

static void exerciseDeviceScope(flagcxDeviceAdaptor &device) {
  const auto baseline = countFds();
  const auto registry = flagcxGlobalMrRegistry;
  device.getDeviceCount = [](int *n) {
    *n = 2;
    return flagcxSuccess;
  };
  device.getDevice = [](int *) { return flagcxUnhandledDeviceError; };
  assert(!flagcxP2pRpcEngineCreate());
  device.getDevice = [](int *) -> flagcxResult_t { throw flagcxSystemError; };
  assert(!flagcxP2pRpcEngineCreate());
  assert(flagcxGlobalMrRegistry == registry);

  char data[64]{};
  const auto addr = reinterpret_cast<uintptr_t>(data);
  uint64_t mr = 0;
  device.getDevice = readGpu;
  device.setDevice = selectGpu;
  currentGpu = 2;
  assert(!flagcxP2pEngineCreate());
  currentGpu = 0;
  auto *engine = flagcxP2pEngineCreate();
  assert(engine);
  auto registration = std::async(std::launch::async, [&] {
    currentGpu = 1;
    uint64_t id = 0;
    assert(!flagcxP2pRpcRegisterHost(engine, addr, sizeof(data), &id));
    assert(currentGpu == 1);
    flagcxP2pEngineMrDestroy(engine, id);
  });
  registration.get();
  assert(currentGpu == 0);
  currentGpu = 1;
  const auto before = registrations;
  device.setDevice = [](int id) {
    currentGpu = id;
    return id == 0 ? flagcxUnhandledDeviceError : flagcxSuccess;
  };
  assert(flagcxP2pRpcRegisterHost(engine, addr, sizeof(data), &mr));
  assert(currentGpu == 1 && registrations == before);
  device.setDevice = selectGpu;
  failProvider = true;
  assert(flagcxP2pRpcRegisterHost(engine, addr, sizeof(data), &mr));
  failProvider = false;
  assert(currentGpu == 1);
  assert(!flagcxP2pRpcRegisterHost(engine, addr, sizeof(data), &mr));
  assert(currentGpu == 1);
  flagcxP2pEngineDestroy(engine);
  assert(currentGpu == 1);
  engine = flagcxP2pEngineCreate();
  assert(engine);
  char *metadata = nullptr;
  assert(!flagcxP2pEngineGetMetadata(engine, &metadata));
  assert(strstr(metadata, "?1?"));
  delete[] metadata;
  currentGpu = 0;
  device.setDevice = [](int id) -> flagcxResult_t {
    currentGpu = id;
    if (id == 1)
      throw flagcxSystemError;
    return flagcxSuccess;
  };
  flagcxP2pRpcEngineDestroy(engine);
  assert(currentGpu == 0 && flagcxGlobalMrRegistry == registry);

  // Test both a real zero-GPU result and the missing-PCI-callback path.
  device.getDeviceCount = [](int *n) {
    *n = 0;
    return flagcxSuccess;
  };
  device.getDevice = [](int *) -> flagcxResult_t { abort(); };
  device.setDevice = [](int) -> flagcxResult_t { abort(); };
  expectedNetDev = 0;
  for (int mode : {4, 0}) {
    topoMode = mode;
    engine = flagcxP2pEngineCreate();
    assert(engine);
    assert(!flagcxP2pRpcRegisterHost(engine, addr, sizeof(data), &mr));
    flagcxP2pEngineMrDestroy(engine, mr);
    assert(
        flagcxP2pEngineRegEx(engine, addr, sizeof(data), FLAGCX_PTR_CUDA, mr));
    exerciseHostOnly(device, engine, mode == 0);
    flagcxP2pEngineDestroy(engine);
  }
  expectedNetDev = 1;
  device.getDeviceCount = nullptr;
  device.getDevice = nullptr;
  device.setDevice = nullptr;
  assert(countFds() == baseline && flagcxGlobalMrRegistry == registry);
  assert(registrations == releases);
  registrations = releases = 0;
}

int main(int argc, char **argv) {
  testIbPort = argc == 2 && !strcmp(argv[1], "--ib-port");
  if (testIbPort)
    setenv("FLAGCX_P2P_IB_PORT", "2", 1);
  else
    unsetenv("FLAGCX_P2P_IB_PORT");
  const bool handshake =
      testIbPort || (argc == 2 && !strcmp(argv[1], "--handshake"));
  if (handshake) {
    exerciseSocketFailure();
    exerciseAcceptRollback();
  }
  const bool merged = argc == 2 && !strcmp(argv[1], "--merged-ports");
  if (argc == 2 && !handshake && !merged) {
#ifdef USE_IBUC
    if (!strcmp(argv[1], "--ibuc-first")) {
      populateDevice = true;
      exerciseDiscovery(false);
      return 0;
    }
#endif
    assert(!strcmp(argv[1], "--empty-ib") || !strcmp(argv[1], "--failed-ib"));
    exerciseDiscovery(!strcmp(argv[1], "--failed-ib"));
    return 0;
  }
  if (getenv("FLAGCX_TEST_MR_FAILURES"))
    exerciseOwnerIndexFailures();
  exercisePollingWithoutAllocation();
  assert(flagcxP2pEngineDrain(nullptr) == flagcxInvalidArgument);
  assert(flagcxP2pEngineConnDrain(nullptr) == flagcxInvalidArgument);
  unsetenv("FLAGCX_P2P_TRANSPORT");
  unsetenv("FLAGCX_GDR_READ_REQUIRES_FLUSH");
  setenv("FLAGCX_P2P_CONNECT_TIMEOUT", "1", 1);
  setenv("FLAGCX_P2P_WORKERS_PER_POOL", "1", 1);
  setenv("FLAGCX_P2P_MAX_REQUESTS", "256", 1);
  setenv("FLAGCX_P2P_MAX_WR_PER_POST", "256", 1);
  static flagcxDeviceAdaptor device{};
  deviceAdaptor = &device;
  device.streamCreate = [](flagcxStream_t *out) {
    __atomic_fetch_add(&streams, 1, __ATOMIC_RELAXED);
    emptyStream = true;
    *out = reinterpret_cast<flagcxStream_t>(&device);
    return flagcxSuccess;
  };
  device.streamDestroy = [](flagcxStream_t) {
    __atomic_fetch_sub(&streams, 1, __ATOMIC_RELAXED);
    return flagcxSuccess;
  };
  device.streamSynchronize = [](flagcxStream_t) {
    if (emptyStream)
      return flagcxSuccess;
    if (failSync) {
      failSync = false;
      // Even the rollback path has no heap left.
      failAfter = 0;
      return flagcxSystemError;
    }
    return flagcxSuccess;
  };
  device.eventCreate = [](flagcxEvent_t *out, flagcxEventType_t) {
    __atomic_fetch_add(&events, 1, __ATOMIC_RELAXED);
    *out = reinterpret_cast<flagcxEvent_t>(&completed);
    return flagcxSuccess;
  };
  device.eventDestroy = [](flagcxEvent_t) {
    __atomic_fetch_sub(&events, 1, __ATOMIC_RELAXED);
    return flagcxSuccess;
  };
  device.eventRecord = [](flagcxEvent_t, flagcxStream_t) {
    if (failTransfer)
      failAfter = 0;
    return flagcxSuccess;
  };
  device.eventQuery = [](flagcxEvent_t) {
    return __atomic_load_n(&completed, __ATOMIC_ACQUIRE) ? flagcxSuccess
                                                         : flagcxInProgress;
  };
  device.deviceMemcpy = [](void *dst, void *src, size_t size,
                           flagcxMemcpyType_t, flagcxStream_t, void *) {
    emptyStream = false;
    memcpy(dst, src, size);
    return flagcxSuccess;
  };
  flagcxNMergedIbDevs = 1;
  flagcxIbMergedDevs[0].ndevs = 1;
  flagcxIbMergedDevs[0].devs[0] = 0;
  flagcxIbIfAddr.sin.sin_family = AF_INET;
  flagcxIbIfAddr.sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  provider.init = [] { return flagcxSuccess; };
  provider.devices = [](int *n) {
    *n = 1;
    return flagcxSuccess;
  };
  provider.connect = [](int, void *, void **out) {
    *out = new mockComm{};
    return flagcxSuccess;
  };
  provider.accept = [](void *, void **out) {
    auto *comm = new mockComm{};
    comm->sock.addr = flagcxIbIfAddr;
    *out = comm;
    return flagcxSuccess;
  };
  provider.closeSend = provider.closeRecv = [](void *comm) {
    delete static_cast<mockComm *>(comm);
    return flagcxSuccess;
  };
  provider.getMrInfo = [](void *mr, flagcxNetMrInfo *info) {
    info->nKeys = 1;
    info->lkeys[0] = 17;
    info->rkeys[0] = static_cast<mockMr *>(mr)->rkey;
    return flagcxSuccess;
  };
  provider.regMr = [](void *, void *p, size_t n, int t, int flags, void **out) {
    return flagcxIbEngineRegMr(0, p, n, t, flags, out);
  };
  provider.deregMr = [](void *, void *mr) { return flagcxIbEngineDeregMr(mr); };

  assert(bootstrapNetInit() == flagcxSuccess);
  if (merged) {
    exerciseMergedPortDescriptors();
    return 0;
  }
  if (handshake) {
    exerciseHandshake();
    return 0;
  }
  auto saved = flagcxIbIfAddr;
  int busy = socket(AF_INET, SOCK_STREAM, 0);
  assert(busy >= 0);
  socklen_t length = sizeof(flagcxIbIfAddr.sin);
  assert(bind(busy, &flagcxIbIfAddr.sa, length) == 0);
  assert(listen(busy, 1) == 0);
  assert(getsockname(busy, &flagcxIbIfAddr.sa, &length) == 0);
  int baseline = countFds();
  for (int i = 0; i < 100; ++i) {
    char opaque[FLAGCX_NET_HANDLE_MAXSIZE] = {};
    void *out = opaque;
    assert(provider.listen(0, opaque, &out) != flagcxSuccess);
    assert(!out);
  }
  assert(countFds() == baseline);
  close(busy);
  flagcxIbIfAddr = saved;
  exerciseDeviceScope(device);
  auto creating = std::async(std::launch::async, flagcxP2pEngineCreate);
  auto *b = flagcxP2pEngineCreate();
  auto *a = creating.get();
  auto *c = flagcxP2pEngineCreate();
  assert(a && b && c);
  if (getenv("FLAGCX_TEST_MR_FAILURES")) {
    char probe[512] = {};
    auto address = reinterpret_cast<uintptr_t>(probe);
    failAfter = 0;
    assert(!flagcxP2pEngineCreate());
    failAfter = -1;
    uint64_t failedId = UINT64_MAX;
    failProvider = true;
    assert(flagcxP2pRpcRegisterHost(a, address, sizeof(probe), &failedId));
    failProvider = false;
    auto savedInfo = provider.getMrInfo;
    provider.getMrInfo = [](void *, flagcxNetMrInfo *) -> flagcxResult_t {
      throw std::bad_alloc();
    };
    assert(flagcxP2pEngineRegEx(a, address, sizeof(probe), FLAGCX_PTR_HOST,
                                failedId) == -1);
    assert(failedId == UINT64_MAX && registrations == releases);
    provider.getMrInfo = savedInfo;
    int failures = 0;
    for (int n = 0; n < 64; ++n) {
      uint64_t id = UINT64_MAX;
      failAfter = n;
      int rc =
          flagcxP2pEngineRegEx(a, address, sizeof(probe), FLAGCX_PTR_HOST, id);
      failAfter = -1;
      if (rc == 0) {
        flagcxP2pEngineMrDestroy(a, id);
        assert(registrations == releases);
        break;
      }
      ++failures;
      assert(id == UINT64_MAX && registrations == releases);
      assert(!flagcxP2pRpcRegisterHost(b, address, sizeof(probe), &id));
      flagcxP2pEngineMrDestroy(b, id);
      assert(registrations == releases);
    }
    assert(failures > 1 && failures < 64);
    // An address returned by a later allocation must not inherit the old keys.
    flagcxMemAllocationInfo info{probe, sizeof(probe), flagcxMemCCL,
                                 flagcxMemAllocBackendNative, false};
    info.devicePlusOne = 1;
    assert(globalMemAllocRegistry.insert(info) == flagcxSuccess);
    uint64_t original = 0, stale = UINT64_MAX;
    assert(!flagcxP2pEngineRegEx(a, address, sizeof(probe), FLAGCX_PTR_CUDA,
                                 original));
    assert(flagcxP2pEngineRegEx(b, address + 1, sizeof(probe), FLAGCX_PTR_CUDA,
                                stale));
    assert(globalMemAllocRegistry.erase(probe) == flagcxSuccess);
    assert(globalMemAllocRegistry.insert(info) == flagcxSuccess);
    assert(flagcxP2pEngineRegEx(b, address, sizeof(probe), FLAGCX_PTR_CUDA,
                                stale));
    assert(stale == UINT64_MAX);
    flagcxP2pEngineMrDestroy(a, original);
    assert(!flagcxP2pEngineRegEx(b, address, sizeof(probe), FLAGCX_PTR_CUDA,
                                 stale));
    assert(original != stale);
    flagcxP2pEngineMrDestroy(b, stale);
    assert(globalMemAllocRegistry.erase(probe) == flagcxSuccess);
    assert(registrations == releases);
    registrations = releases = 0;
  }
  char data[1024] = {}, other[1024] = {}, desc[FLAGCX_P2P_DESC_SIZE] = {};
  uint64_t first, duplicate, shared, independent;
  auto addr = reinterpret_cast<uintptr_t>(data);
  assert(!flagcxP2pRpcRegisterHost(a, addr, sizeof(data), &first));
  assert(!flagcxP2pRpcRegisterHost(a, addr, sizeof(data), &duplicate));
  assert(!flagcxP2pRpcRegisterHost(b, addr, sizeof(data), &shared));
  assert(!flagcxP2pRpcRegisterHost(b, reinterpret_cast<uintptr_t>(other),
                                   sizeof(other), &independent));
  uint64_t rejected = UINT64_MAX;
  device.getPointerType = [](const void *, int *type) {
    *type = FLAGCX_PTR_CUDA;
    return flagcxSuccess;
  };
  assert(flagcxP2pEngineReg(c, addr, sizeof(data), rejected) != 0);
  assert(rejected == UINT64_MAX);
  device.getPointerType = nullptr;
  flagcxIbMergedDevs[0].ndevs = 2;
  flagcxIbMergedDevs[0].devs[1] = 1;
  assert(flagcxP2pRpcRegisterHost(c, addr, sizeof(data), &rejected) != 0);
  flagcxIbMergedDevs[0].ndevs = 1;
  assert(registrations == 2 && first == duplicate && first == shared);
  assert(flagcxP2pEnginePrepareDesc(c, first, data, 1, desc) != 0);
  flagcxP2pEngineMrDestroy(c, first);
  assert(flagcxP2pEngineStartRpcServer(a) == 0);
  assert(flagcxP2pEngineStartRpcServer(a) == 0);
  exerciseRpc(a);
  char target[1024] = {};
  uint64_t remote;
  assert(!flagcxP2pEngineRegEx(c, reinterpret_cast<uintptr_t>(target),
                               sizeof(target), FLAGCX_PTR_CUDA, remote));
  assert(!flagcxP2pEnginePrepareDesc(c, remote, target, sizeof(target), desc));
  FlagcxP2pRdmaDesc dst{};
  flagcxP2pDeserializeRdmaDesc(desc, &dst);
  auto acceptPeer = [c] {
    char ip[256] = {};
    int gpu = -1;
    return flagcxP2pEngineAccept(c, ip, sizeof(ip), &gpu);
  };
  char *metadata = nullptr;
  assert(!flagcxP2pEngineGetMetadata(c, &metadata));
  std::string host(metadata);
  delete[] metadata;
  host.resize(host.find('?'));
  host.resize(host.rfind(':'));
  if (getenv("FLAGCX_TEST_MR_FAILURES") && getenv("FLAGCX_MR_SORTED_LOOKUP") &&
      !strcmp(getenv("FLAGCX_MR_SORTED_LOOKUP"), "1")) {
    assert(!flagcxMrRegistryReadGuard(nullptr).locked());
    // A segmented descriptor can outgrow the number of registered regions.
    std::vector<uint64_t> segments(1);
    segments.resize(segments.capacity());
    try {
      flagcxMrRegistryReadGuard guard(flagcxGlobalMrRegistry);
      assert(guard.locked());
      failAfter = 0;
      segments.push_back(1);
      assert(false);
    } catch (const std::bad_alloc &) {
      assert(failAfter == -1);
    }
    auto rejected = std::async(std::launch::async, acceptPeer);
    failSnapshot = true;
    assert(!flagcxP2pEngineConnect(a, host.c_str(), 0,
                                   flagcxP2pEngineGetRpcPort(c), true));
    assert(!failSnapshot && failAfter == -1);
    assert(!rejected.get());
    std::async(std::launch::async, [b] {
      auto *lock = &flagcxGlobalMrRegistry->rwlock;
      assert(!pthread_rwlock_trywrlock(lock));
      assert(!pthread_rwlock_unlock(lock));
      char fresh[32]{};
      uint64_t id = 0;
      assert(!flagcxP2pRpcRegisterHost(b, reinterpret_cast<uintptr_t>(fresh),
                                       sizeof(fresh), &id));
      flagcxP2pEngineMrDestroy(b, id);
    }).get();
  }
  // Publish both registration orders in the connection's initial snapshot.
  const bool hash = !getenv("FLAGCX_MR_SORTED_LOOKUP") ||
                    !strcmp(getenv("FLAGCX_MR_SORTED_LOOKUP"), "0");
  char regions[2][8192]{};
  uint64_t wide[2]{}, narrow[2]{};
  if (hash) {
    for (int i = 0; i < 2; ++i) {
      const auto base = reinterpret_cast<uintptr_t>(regions[i]);
      for (int j = 0; j < 2; ++j) {
        if (i == j)
          assert(
              !flagcxP2pRpcRegisterHost(c, base, sizeof(regions[i]), &wide[i]));
        else
          assert(!flagcxP2pRpcRegisterHost(c, base + 4096, 32, &narrow[i]));
      }
    }
  }
  auto accept = std::async(std::launch::async, acceptPeer);
  auto *sender = flagcxP2pEngineConnect(a, host.c_str(), 0,
                                        flagcxP2pEngineGetRpcPort(c), true);
  assert(sender);
  auto *receiver = accept.get();
  assert(receiver);
  currentGpu = 1;
  device.getDevice = readGpu;
  device.setDevice = selectGpu;
  // ReadVector borrows its vectors. Reuse an input element for the ID and
  // check actual data, as a zero-length read would also report success.
  {
    __atomic_store_n(&completed, true, __ATOMIC_RELEASE);
    std::vector<FlagcxP2pMr> ids{first};
    std::vector<size_t> sizes{1};
    for (uint64_t *out : {&ids[0], &sizes[0]}) {
      ids[0] = first;
      sizes[0] = 1;
      target[0] = 67;
      data[0] = 12;
      assert(!flagcxP2pEngineReadVector(sender, ids, {data}, sizes, {dst}, 1,
                                        out));
      int done = 0;
      while (!done)
        assert(!flagcxP2pEngineTest(sender, *out, &done));
      assert(data[0] == 67 && currentGpu == 1);
    }
    assert(flagcxP2pEngineReadVector(sender, ids, {}, sizes, {dst}, 1,
                                     &sizes[0]) == -1);
    assert(!sizes[0]);
    data[0] = target[0] = 0;
    __atomic_store_n(&completed, false, __ATOMIC_RELEASE);
  }
  if (getenv("FLAGCX_TEST_MR_FAILURES"))
    exerciseSubmissionFailures(sender, first, data, target, dst);
  exerciseThrowingIpcSubmission(sender, first, data, dst);
  assert(currentGpu == 1);
  device.getDevice = nullptr;
  device.setDevice = nullptr;
  enum DrainCase { LocalRpc, RemoteRpc, UnsupportedQuery };
  for (auto scenario : {LocalRpc, RemoteRpc, UnsupportedQuery}) {
    const bool local = scenario != RemoteRpc;
    auto *owner = flagcxP2pEngineCreate();
    assert(owner);
    auto accepting = std::async(std::launch::async, acceptPeer);
    auto *writer = flagcxP2pEngineConnect(owner, host.c_str(), 0,
                                          flagcxP2pEngineGetRpcPort(c), local);
    auto *reader = accepting.get();
    assert(writer && reader);
    if (scenario == UnsupportedQuery)
      exerciseDrainProgressError(owner, writer, dst);
    else
      exerciseRpcDrain(owner, b, writer, dst.addr, local);
    flagcxP2pEngineConnDestroy(writer);
    flagcxP2pEngineConnDestroy(reader);
    flagcxP2pEngineDestroy(owner);
  }
  // A transient error followed by a busy stream must not trigger a
  // blocking synchronization or release the copy prematurely.
  static int attempts;
  static bool recovered;
  auto savedQuery = device.eventQuery;
  auto savedSync = device.streamSynchronize;
  device.eventQuery = [](flagcxEvent_t) {
    const int n = __atomic_add_fetch(&attempts, 1, __ATOMIC_RELEASE);
    if (__atomic_load_n(&recovered, __ATOMIC_ACQUIRE))
      return flagcxSuccess;
    return n == 1 ? flagcxUnhandledDeviceError : flagcxSystemError;
  };
  device.streamQuery = [](flagcxStream_t) {
    if (emptyStream)
      return flagcxSuccess;
    return __atomic_load_n(&attempts, __ATOMIC_ACQUIRE) < 3 ? flagcxSystemError
                                                            : flagcxInProgress;
  };
  device.streamSynchronize = [](flagcxStream_t) -> flagcxResult_t { abort(); };
  uint64_t failedId;
  assert(!flagcxP2pEngineWrite(sender, first, data, 1, dst, &failedId));
  int done = 0;
  while (__atomic_load_n(&attempts, __ATOMIC_ACQUIRE) < 2) {
    int rc = flagcxP2pEngineTest(sender, failedId, &done);
    assert(!done && rc == flagcxSuccess);
    sched_yield();
  }
  assert(!flagcxP2pEngineXferStatus(sender, failedId));
  assert(__atomic_load_n(&streams, __ATOMIC_ACQUIRE) == 1);
  assert(__atomic_load_n(&events, __ATOMIC_ACQUIRE) == 1);
  __atomic_store_n(&recovered, true, __ATOMIC_RELEASE);
  int rc;
  do {
    rc = flagcxP2pEngineTest(sender, failedId, &done);
  } while (!done);
  assert(rc == flagcxUnhandledDeviceError && !streams && !events);
  assert(flagcxP2pEngineTest(sender, failedId, &done) == flagcxInvalidArgument);
  // A failed event may also retire via a successful private stream query.
  recovered = false;
  device.streamQuery = [](flagcxStream_t) { return flagcxSuccess; };
  assert(!flagcxP2pEngineWrite(sender, first, data, 1, dst, &failedId));
  do {
    rc = flagcxP2pEngineTest(sender, failedId, &done);
  } while (!done);
  assert(rc == flagcxSystemError && !streams && !events);

  // Only Test is used here. No blocking caller can take over the failed copy.
  // Fail the first retirement thread allocation and verify the worker retries.
  auto acceptingRecovery = std::async(std::launch::async, acceptPeer);
  auto *recoveringSender = flagcxP2pEngineConnect(
      a, host.c_str(), 0, flagcxP2pEngineGetRpcPort(c), true);
  auto *recoveringReceiver = acceptingRecovery.get();
  assert(recoveringSender && recoveringReceiver);
  static std::atomic<int> failedPolls{0}, syncCalls{0}, recoveringPolls{0};
  static std::thread::id pollingThread, retirementThread;
  static std::promise<void> unblock;
  static auto resumeRetirement = unblock.get_future().share();
  device.streamQuery = nullptr;
  auto createNormalEvent = device.eventCreate;
  static thread_local bool recovering;
  device.eventCreate = [](flagcxEvent_t *out, flagcxEventType_t) {
    __atomic_fetch_add(&events, 1, __ATOMIC_RELAXED);
    *out = recovering ? reinterpret_cast<flagcxEvent_t>(&recoveringPolls)
                      : reinterpret_cast<flagcxEvent_t>(&completed);
    return flagcxSuccess;
  };
  device.eventQuery = [](flagcxEvent_t event) {
    if (event == reinterpret_cast<flagcxEvent_t>(&recoveringPolls))
      return ++recoveringPolls <= 3 ? flagcxSystemError : flagcxSuccess;
    const int n = ++failedPolls;
    if (n == 1) {
      pollingThread = std::this_thread::get_id();
      pollingWorker = true;
    }
    if (n == 3)
      failAfter = 0;
    return n == 1 ? flagcxUnhandledDeviceError : flagcxSystemError;
  };
  device.streamSynchronize = [](flagcxStream_t) {
    if (emptyStream)
      return flagcxSuccess;
    assert(std::this_thread::get_id() != pollingThread);
    if (++syncCalls == 1)
      retirementThread = std::this_thread::get_id();
    assert(retirementThread == std::this_thread::get_id());
    resumeRetirement.wait();
    return flagcxSuccess;
  };
  uint64_t pending[2]{};
  const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  for (int i = 0; i < 2; ++i) {
    if (i == 1) {
      // The first connection still owns the only retirement thread. A
      // second connection on the same Engine recovers on its fourth poll.
      expectWorkerWait();
      auto independent = dst;
      independent.addr += 2;
      independent.size -= 2;
      uint64_t id = 0;
      recovering = true;
      assert(!flagcxP2pEngineWrite(recoveringSender, first, data + 2, 1,
                                   independent, &id));
      recovering = false;
      do {
        rc = flagcxP2pEngineTest(recoveringSender, id, &done);
        assert(std::chrono::steady_clock::now() < limit);
        sched_yield();
      } while (!done);
      assert(rc == flagcxSystemError && recoveringPolls == 4);
      flagcxP2pEngineConnDestroy(recoveringSender);
      flagcxP2pEngineConnDestroy(recoveringReceiver);
      assert(syncCalls == 1 && events == 1 && streams == 1);
      assert(!flagcxP2pEngineTest(sender, pending[0], &done) && !done);
    }
    auto localDst = dst;
    localDst.addr += i;
    localDst.size -= i;
    assert(!flagcxP2pEngineWrite(sender, first, data + i, 1, localDst,
                                 &pending[i]));
    do {
      assert(!flagcxP2pEngineTest(sender, pending[i], &done) && !done);
      assert(std::chrono::steady_clock::now() < limit);
      sched_yield();
    } while (!syncCalls.load());
  }
  assert(syncCalls == 1 && streams == 2 && events == 2);
  unblock.set_value();
  for (int i = 0; i < 2; ++i) {
    do {
      rc = flagcxP2pEngineTest(sender, pending[i], &done);
      assert(std::chrono::steady_clock::now() < limit);
    } while (!done);
    assert(rc == (i ? flagcxSystemError : flagcxUnhandledDeviceError));
    assert(flagcxP2pEngineTest(sender, pending[i], &done) ==
           flagcxInvalidArgument);
  }
  assert(syncCalls == 2 && !streams && !events);
  device.eventCreate = createNormalEvent;

  // ConnDestroy must wait for an already-owned asynchronous retirement.
  auto acceptingClose = std::async(std::launch::async, acceptPeer);
  auto *closingSender = flagcxP2pEngineConnect(
      a, host.c_str(), 0, flagcxP2pEngineGetRpcPort(c), true);
  auto *closingReceiver = acceptingClose.get();
  assert(closingSender && closingReceiver);
  static std::promise<void> enteredSync, finishSync;
  device.streamSynchronize = [](flagcxStream_t) {
    if (emptyStream)
      return flagcxSuccess;
    assert(retirementThread == std::this_thread::get_id());
    enteredSync.set_value();
    finishSync.get_future().wait();
    return flagcxSuccess;
  };
  assert(!flagcxP2pEngineWrite(closingSender, first, data, 1, dst, &failedId));
  enteredSync.get_future().wait();
  auto closing = std::async(std::launch::async, [closingSender] {
    flagcxP2pEngineConnDestroy(closingSender);
  });
  assert(closing.wait_for(std::chrono::milliseconds(5)) ==
         std::future_status::timeout);
  assert(events == 1 && streams == 1);
  finishSync.set_value();
  closing.get();
  assert(!events && !streams);
  flagcxP2pEngineConnDestroy(closingReceiver);
  device.eventQuery = savedQuery;
  device.streamSynchronize = savedSync;

  // Only the shared worker fails selection. Test never takes ownership,
  // so the retirement thread must reselect the device and finish the copy.
  auto selectDevice = device.setDevice;
  auto selectQuery = device.streamQuery;
  device.streamQuery = [](flagcxStream_t) {
    return emptyStream ? flagcxSuccess : flagcxInProgress;
  };
  device.streamSynchronize = nullptr;
  static std::atomic<int> selections{0}, retiredSelections{0};
  device.setDevice = [](int) {
    if (std::this_thread::get_id() == pollingThread) {
      int n = ++selections;
      if (n == 2)
        throw std::bad_alloc();
      if (n == 3)
        return flagcxInProgress;
      return n == 1 ? flagcxSystemError : flagcxUnhandledDeviceError;
    }
    if (std::this_thread::get_id() == retirementThread)
      ++retiredSelections;
    return flagcxSuccess;
  };
  __atomic_store_n(&completed, true, __ATOMIC_RELEASE);
  assert(!flagcxP2pEngineWrite(sender, first, data, 1, dst, &failedId));
  const auto selectLimit =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);
  do {
    rc = flagcxP2pEngineTest(sender, failedId, &done);
    assert(std::chrono::steady_clock::now() < selectLimit);
    sched_yield();
  } while (!done);
  assert(rc == flagcxSystemError && selections == 6 && retiredSelections == 1);
  assert(!events && !streams);
  __atomic_store_n(&completed, false, __ATOMIC_RELEASE);
  device.setDevice = selectDevice;
  device.streamQuery = selectQuery;
  device.streamSynchronize = savedSync;

  // Start destruction only after both background threads have failed.
  // Exercise device selection and query-only completion independently.
  for (bool queryOnly : {false, true}) {
    auto accepting = std::async(std::launch::async, acceptPeer);
    auto *out = flagcxP2pEngineConnect(a, host.c_str(), 0,
                                       flagcxP2pEngineGetRpcPort(c), true);
    auto *in = accepting.get();
    assert(out && in);
    char byte = 7;
    uint64_t mr = 0;
    assert(!flagcxP2pRpcRegisterHost(a, reinterpret_cast<uintptr_t>(&byte), 1,
                                     &mr));
    const int before = releases;
    static std::atomic<int> failures{0}, queries{0};
    static thread_local bool submitted;
    failures = queries = 0;
    submitted = false;
    auto record = device.eventRecord;
    device.eventRecord = [](flagcxEvent_t, flagcxStream_t) {
      submitted = true;
      return flagcxSuccess;
    };
    static const auto threadStatus = [] {
      if (std::this_thread::get_id() == pollingThread)
        return flagcxSystemError;
      if (std::this_thread::get_id() == retirementThread) {
        ++failures;
        return flagcxUnhandledDeviceError;
      }
      // A synchronous waiter may claim the record directly from idle.
      // Require it to let retirement try before it can make progress.
      if (submitted && failures < flagcxP2pIpcWait::queryErrorLimit)
        return flagcxSystemError;
      return flagcxSuccess;
    };
    static const auto confirm = [] {
      assert(submitted && streams == 1 && events == 1);
      ++queries;
      return flagcxSuccess;
    };
    if (queryOnly) {
      device.eventQuery = nullptr;
      device.streamSynchronize = nullptr;
      device.streamQuery = [](flagcxStream_t) {
        if (emptyStream)
          return flagcxSuccess;
        const auto result = threadStatus();
        return result == flagcxSuccess ? confirm() : result;
      };
    } else {
      device.setDevice = [](int) { return threadStatus(); };
      device.eventQuery = [](flagcxEvent_t) { return confirm(); };
    }
    assert(!flagcxP2pEngineWrite(out, mr, &byte, 1, dst, &failedId));
    flagcxP2pEngineMrDestroy(a, mr);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (failures < flagcxP2pIpcWait::queryErrorLimit) {
      assert(std::chrono::steady_clock::now() < deadline);
      sched_yield();
    }
    assert(!queries && releases == before && streams == 1 && events == 1);
    assert(flagcxP2pEngineConnDrain(out) == flagcxSystemError);
    assert(!flagcxP2pEngineTest(out, failedId, &done) && !done);
    flagcxP2pEngineConnDestroy(out);
    assert(queries == 1 && releases == before + 1 && !streams && !events);
    flagcxP2pEngineConnDestroy(in);
    failures = 0;
    submitted = false;
    assert(flagcxP2pEngineWriteVectorSync(sender, {first}, {data}, {1},
                                          {dst}) == -1);
    assert(failures >= flagcxP2pIpcWait::queryErrorLimit);
    assert(queries == 2 && !streams && !events);
    device.eventRecord = record;
    device.eventQuery = savedQuery;
    device.setDevice = selectDevice;
    device.streamQuery = selectQuery;
    device.streamSynchronize = savedSync;
  }

  // Only Test is polling. Both threads fail first, then only the worker
  // recovers. The retirement thread must return the pinned record to it.
  {
    static std::atomic<int> polls{0}, failedRetirements{0};
    static std::atomic<bool> workerRecovered{false};
    device.eventQuery = nullptr;
    device.streamSynchronize = nullptr;
    device.streamQuery = [](flagcxStream_t) {
      if (emptyStream)
        return flagcxSuccess;
      if (std::this_thread::get_id() == pollingThread) {
        const bool recovered = workerRecovered.load();
        ++polls;
        return recovered ? flagcxSuccess : flagcxSystemError;
      }
      assert(std::this_thread::get_id() == retirementThread);
      ++failedRetirements;
      return flagcxUnhandledDeviceError;
    };
    char byte = 42;
    uint64_t mr = 0;
    assert(!flagcxP2pRpcRegisterHost(a, reinterpret_cast<uintptr_t>(&byte), 1,
                                     &mr));
    const int before = releases;
    assert(!flagcxP2pEngineWrite(sender, mr, &byte, 1, dst, &failedId));
    flagcxP2pEngineMrDestroy(a, mr);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (failedRetirements < 2 * flagcxP2pIpcWait::queryErrorLimit) {
      assert(!flagcxP2pEngineTest(sender, failedId, &done) && !done);
      assert(std::chrono::steady_clock::now() < deadline);
      sched_yield();
    }
    assert(releases == before && events == 1 && streams == 1);
    const int beforeRecovery = polls;
    workerRecovered = true;
    do {
      rc = flagcxP2pEngineTest(sender, failedId, &done);
      assert(std::chrono::steady_clock::now() < deadline);
      sched_yield();
    } while (!done);
    assert(polls > beforeRecovery && rc == flagcxSystemError);
    assert(releases == before + 1 && !events && !streams);
    assert(flagcxP2pEngineTest(sender, failedId, &done) ==
           flagcxInvalidArgument);
  }

  // A synchronous waiter must not keep taking a failed retirement back
  // when the original worker is the only thread that can confirm completion.
  {
    static std::atomic<int> callerFailures{0}, retirementFailures{0};
    static std::atomic<int> workerCompletions{0};
    device.eventQuery = nullptr;
    device.streamSynchronize = nullptr;
    device.streamQuery = [](flagcxStream_t) {
      if (emptyStream)
        return flagcxSuccess;
      if (std::this_thread::get_id() == pollingThread) {
        if (callerFailures >= flagcxP2pIpcWait::queryErrorLimit &&
            retirementFailures >= flagcxP2pIpcWait::queryErrorLimit) {
          ++workerCompletions;
          return flagcxSuccess;
        }
        return flagcxSystemError;
      }
      if (std::this_thread::get_id() == retirementThread) {
        ++retirementFailures;
        return flagcxUnhandledDeviceError;
      }
      ++callerFailures;
      return flagcxSystemError;
    };
    auto sync = std::async(std::launch::async, [&] {
      return flagcxP2pEngineWriteVectorSync(sender, {first}, {data}, {1},
                                            {dst});
    });
    assert(sync.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
    assert(sync.get() == -1 && workerCompletions == 1 && !streams && !events);
  }

  // A query-only adaptor can fail on the worker and still confirm completion
  // on the retirement thread. Test must keep the MR pinned until then.
  device.eventQuery = nullptr;
  device.streamSynchronize = nullptr;
  static std::atomic<int> workerQueries{0}, retirementQueries{0};
  device.streamQuery = [](flagcxStream_t) {
    if (emptyStream)
      return flagcxSuccess;
    if (std::this_thread::get_id() == pollingThread)
      return ++workerQueries == 1 ? flagcxSystemError
                                  : flagcxUnhandledDeviceError;
    assert(std::this_thread::get_id() == retirementThread);
    ++retirementQueries;
    return __atomic_load_n(&completed, __ATOMIC_ACQUIRE) ? flagcxSuccess
                                                         : flagcxInProgress;
  };
  char source = 42;
  uint64_t sourceMr = 0;
  assert(!flagcxP2pRpcRegisterHost(a, reinterpret_cast<uintptr_t>(&source), 1,
                                   &sourceMr));
  const int beforeQuery = releases;
  assert(!flagcxP2pEngineWrite(sender, sourceMr, &source, 1, dst, &failedId));
  flagcxP2pEngineMrDestroy(a, sourceMr);
  const auto queryLimit =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);
  do {
    assert(!flagcxP2pEngineTest(sender, failedId, &done) && !done);
    assert(std::chrono::steady_clock::now() < queryLimit);
    sched_yield();
  } while (!retirementQueries.load());
  assert(workerQueries >= flagcxP2pIpcWait::queryErrorLimit);
  assert(releases == beforeQuery && streams == 1 && events == 1);
  __atomic_store_n(&completed, true, __ATOMIC_RELEASE);
  do {
    rc = flagcxP2pEngineTest(sender, failedId, &done);
    assert(std::chrono::steady_clock::now() < queryLimit);
    sched_yield();
  } while (!done);
  assert(rc == flagcxSystemError && releases == beforeQuery + 1);
  assert(!streams && !events);
  __atomic_store_n(&completed, false, __ATOMIC_RELEASE);
  device.eventQuery = savedQuery;
  device.streamQuery = selectQuery;
  device.streamSynchronize = savedSync;
  target[0] = 0;

  // Retire the second IOV, then reuse its VA. Neither IOV may be submitted
  // if the old ID cannot be pinned after the metadata lookup.
  char retiringData[64] = {27};
  const auto retiringAddr = reinterpret_cast<uintptr_t>(retiringData);
  uint64_t oldId, newId;
  assert(
      !flagcxP2pRpcRegisterHost(a, retiringAddr, sizeof(retiringData), &oldId));
  std::promise<void> queried, resume;
  auto paused = queried.get_future();
  auto ready = resume.get_future();
  data[0] = 19;
  auto write = std::async(std::launch::async, [&] {
    if (!hash) {
      afterLookup = [&](uint64_t mr) {
        if (mr == oldId) {
          queried.set_value();
          ready.wait();
        }
      };
    } else {
      queried.set_value();
      ready.wait();
    }
    uint64_t id = 0;
    auto second = dst;
    second.addr += 64;
    second.size = 64;
    return flagcxP2pEngineWriteVector(sender, {first, oldId},
                                      {data, retiringData}, {64, 64},
                                      {dst, second}, 2, &id, {});
  });
  assert(paused.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
  flagcxP2pEngineMrDestroy(a, oldId);
  assert(
      !flagcxP2pRpcRegisterHost(a, retiringAddr, sizeof(retiringData), &newId));
  assert(oldId != newId);
  resume.set_value();
  assert(write.get() != 0);
  assert(target[0] == 0 && target[64] == 0);
  flagcxP2pEngineMrDestroy(a, newId);
  if (hash) {
    for (int i = 0; i < 2; ++i) {
      const auto base = reinterpret_cast<uintptr_t>(regions[i]);
      FlagcxP2pRdmaDesc expected{}, actual{};
      assert(!flagcxP2pEnginePrepareDesc(c, wide[i], regions[i], 64, desc));
      flagcxP2pDeserializeRdmaDesc(desc, &expected);
      for (uint64_t offset : {5000, 4096, 4104}) {
        const uint64_t to = base + offset, bytes = 64;
        assert(!flagcxP2pEngineMakeDesc(sender, to, bytes, &actual));
        assert(actual.rkey == expected.rkey);
        data[0] = 39;
        assert(!flagcxP2pRpcBatchWriteSync(sender, 1, &addr, &to, &bytes));
        assert(regions[i][offset] == 39);
        actual.rkey ^= 0x80000000u;
        uint64_t id;
        assert(flagcxP2pEngineWrite(sender, first, data, bytes, actual, &id));
      }
      assert(flagcxP2pEngineMakeDesc(sender, base + 8191, 2, &actual));
      flagcxP2pEngineMrDestroy(c, narrow[i]);
      flagcxP2pEngineMrDestroy(c, wide[i]);
    }
  }
  // A batch source can also match two local registrations. Only the original
  // registration contains the full request.
  if (!getenv("FLAGCX_MR_SORTED_LOOKUP") ||
      !strcmp(getenv("FLAGCX_MR_SORTED_LOOKUP"), "0")) {
    const uint64_t src = addr + 64;
    const uint64_t to = reinterpret_cast<uintptr_t>(target);
    const uint64_t bytes = 64;
    uint64_t shortMr;
    assert(!flagcxP2pRpcRegisterHost(a, src, 8, &shortMr));
    data[64] = 37;
    __atomic_store_n(&completed, true, __ATOMIC_RELEASE);
    assert(!flagcxP2pRpcBatchWriteSync(sender, 1, &src, &to, &bytes));
    __atomic_store_n(&completed, false, __ATOMIC_RELEASE);
    assert(target[0] == 37);
    flagcxP2pEngineMrDestroy(a, shortMr);
  }
  uint64_t transfer;
  if (getenv("FLAGCX_TEST_MR_FAILURES")) {
    failTransfer = failSync = true;
    assert(flagcxP2pEngineWrite(sender, first, data, sizeof(data), dst,
                                &transfer) != 0);
    assert(failAfter == 0 && !failSync);
    failAfter = -1;
    failTransfer = false;
    assert(!transfer && !streams && !events);

    auto createEvent = device.eventCreate;
    device.eventCreate = [](flagcxEvent_t *out, flagcxEventType_t) {
      *out = nullptr;
      assert(streams == 1);
      return flagcxSystemError;
    };
    transfer = UINT64_MAX;
    assert(flagcxP2pEngineWrite(sender, first, data, 1, dst, &transfer));
    assert(!transfer && !streams && !events);
    device.eventCreate = createEvent;

    // This interposed provider consumes handles even on failure. Never
    // retry it. Report the first error after releasing both resources.
    auto destroyEvent = device.eventDestroy;
    auto destroyStream = device.streamDestroy;
    device.eventDestroy = [](flagcxEvent_t) {
      assert(__atomic_fetch_sub(&events, 1, __ATOMIC_RELAXED) == 1);
      return flagcxUnhandledDeviceError;
    };
    device.streamDestroy = [](flagcxStream_t) {
      assert(__atomic_fetch_sub(&streams, 1, __ATOMIC_RELAXED) == 1);
      return flagcxSystemError;
    };
    __atomic_store_n(&completed, true, __ATOMIC_RELEASE);
    assert(!flagcxP2pEngineWrite(sender, first, data, 1, dst, &transfer));
    int cleanupDone = 0, cleanupResult;
    do {
      cleanupResult = flagcxP2pEngineTest(sender, transfer, &cleanupDone);
    } while (!cleanupDone);
    assert(cleanupResult == flagcxUnhandledDeviceError && !streams && !events);
    assert(flagcxP2pEngineTest(sender, transfer, &cleanupDone) ==
           flagcxInvalidArgument);
    __atomic_store_n(&completed, false, __ATOMIC_RELEASE);
    device.eventDestroy = destroyEvent;
    device.streamDestroy = destroyStream;

    auto copy = device.deviceMemcpy;
    auto record = device.eventRecord;
    auto syncStream = device.streamSynchronize;
    auto pollStream = device.streamQuery;
    device.streamSynchronize = nullptr;
    device.streamQuery = nullptr;
    device.deviceMemcpy = [](void *, void *, size_t, flagcxMemcpyType_t,
                             flagcxStream_t,
                             void *) -> flagcxResult_t { abort(); };
    transfer = UINT64_MAX;
    assert(flagcxP2pEngineWrite(sender, first, data, 1, dst, &transfer));
    assert(!transfer && !streams && !events);
    // Non-null stubs do not establish a usable rollback path. The copy
    // callback still aborts if any of these submissions reaches it.
    auto rejectBeforeCopy = [&] {
      transfer = UINT64_MAX;
      assert(flagcxP2pEngineWrite(sender, first, data, 1, dst, &transfer) ==
             -1);
      assert(!transfer && !streams && !events);
    };
    device.streamQuery = [](flagcxStream_t) { return flagcxNotSupported; };
    rejectBeforeCopy();
    device.streamSynchronize = device.streamQuery;
    rejectBeforeCopy();
    device.streamQuery = nullptr;
    rejectBeforeCopy();
    device.streamQuery = [](flagcxStream_t) -> flagcxResult_t {
      throw flagcxSystemError;
    };
    rejectBeforeCopy();
    device.deviceMemcpy = copy;
    // Losing stream support after a successful probe requires a new tail.
    // No query of the failed event is permitted before record succeeds.
    static int records, tailQueries;
    device.streamQuery = [](flagcxStream_t) {
      return emptyStream ? flagcxSuccess : flagcxNotSupported;
    };
    device.eventRecord = [](flagcxEvent_t, flagcxStream_t) {
      return ++records == 1 ? flagcxSystemError : flagcxSuccess;
    };
    device.eventQuery = [](flagcxEvent_t) {
      assert(records == 2 && streams == 1 && events == 1);
      ++tailQueries;
      return flagcxSuccess;
    };
    transfer = UINT64_MAX;
    assert(flagcxP2pEngineWrite(sender, first, data, 1, dst, &transfer) == -1);
    assert(!transfer && !streams && !events && tailQueries == 1);
    device.eventQuery = savedQuery;
    // A working synchronize hook is sufficient even with a query stub.
    device.streamQuery = [](flagcxStream_t) { return flagcxNotSupported; };
    device.streamSynchronize = syncStream;
    device.eventRecord = [](flagcxEvent_t, flagcxStream_t) {
      return flagcxSystemError;
    };
    failSync = true;
    assert(flagcxP2pEngineWrite(sender, first, data, 1, dst, &transfer));
    assert(!failSync && !transfer && !streams && !events);
    failAfter = -1;

    // A failed event record leaves a copy in flight. Repeated throwing
    // queries must reach the synchronization fallback without releasing it.
    static int queryAttempts, syncAttempts;
    device.streamQuery = [](flagcxStream_t) -> flagcxResult_t {
      if (emptyStream)
        return flagcxSuccess;
      ++queryAttempts;
      throw flagcxUnhandledDeviceError;
    };
    device.streamSynchronize = [](flagcxStream_t) {
      assert(streams == 1 && events == 1);
      if (++syncAttempts == 1)
        throw std::bad_alloc();
      return flagcxSuccess;
    };
    device.eventDestroy = [](flagcxEvent_t) -> flagcxResult_t {
      assert(syncAttempts == 2 && events == 1);
      --events;
      throw std::bad_alloc();
    };
    device.streamDestroy = [](flagcxStream_t) -> flagcxResult_t {
      assert(!events && streams == 1);
      --streams;
      throw flagcxSystemError;
    };
    transfer = UINT64_MAX;
    assert(flagcxP2pEngineWrite(sender, first, data, 1, dst, &transfer));
    assert(!transfer && queryAttempts >= 3 && syncAttempts == 2);
    assert(!streams && !events);
    device.eventDestroy = destroyEvent;
    device.streamDestroy = destroyStream;
    device.eventRecord = record;

    // The asynchronous path preserves the first query exception even when
    // the stream confirms completion immediately.
    device.eventQuery = [](flagcxEvent_t) -> flagcxResult_t {
      throw std::bad_alloc();
    };
    device.streamQuery = [](flagcxStream_t) { return flagcxSuccess; };
    assert(!flagcxP2pEngineWrite(sender, first, data, 1, dst, &transfer));
    do {
      rc = flagcxP2pEngineTest(sender, transfer, &done);
    } while (!done);
    assert(rc == flagcxSystemError && !streams && !events);
    device.eventQuery = savedQuery;
    exerciseMappingCleanup();

    // The second copy throws after the first is queued. Hold the private
    // stream busy while draining both owners and running a separate engine.
    auto accepting = std::async(std::launch::async, acceptPeer);
    auto *rollbackSender = flagcxP2pEngineConnect(
        b, host.c_str(), 0, flagcxP2pEngineGetRpcPort(c), true);
    auto *rollbackReceiver = accepting.get();
    assert(rollbackSender && rollbackReceiver);
    static int retries;
    static bool released;
    static std::atomic<bool> stallRollback{false};
    static thread_local int copies;
    device.deviceMemcpy = [](void *dst, void *src, size_t size,
                             flagcxMemcpyType_t, flagcxStream_t, void *) {
      emptyStream = false;
      if (++copies == 2)
        throw flagcxSystemError;
      memcpy(dst, src, size);
      return flagcxSuccess;
    };
    device.streamSynchronize = [](flagcxStream_t) {
      assert(stallRollback && copies == 2);
      return flagcxNotSupported;
    };
    static auto savedRecord = record;
    device.eventRecord = [](flagcxEvent_t event, flagcxStream_t stream) {
      if (copies == 2 && stallRollback)
        return flagcxSystemError;
      return savedRecord(event, stream);
    };
    device.streamQuery = [](flagcxStream_t) {
      if (emptyStream)
        return flagcxSuccess;
      if (copies == 2 && stallRollback &&
          !__atomic_load_n(&released, __ATOMIC_ACQUIRE))
        return flagcxNotSupported;
      if (__atomic_add_fetch(&retries, 1, __ATOMIC_RELEASE) == 1)
        throw std::bad_alloc();
      return __atomic_load_n(&released, __ATOMIC_ACQUIRE) ? flagcxSuccess
                                                          : flagcxInProgress;
    };
    auto writing = std::async(std::launch::async, [&] {
      auto second = dst;
      ++second.addr;
      --second.size;
      uint64_t id = UINT64_MAX;
      assert(flagcxP2pEngineWriteVector(rollbackSender, {shared, shared},
                                        {data, data + 1}, {1, 1}, {dst, second},
                                        2, &id, {}) != 0);
      assert(!id && copies == 2);
    });
    while (__atomic_load_n(&retries, __ATOMIC_ACQUIRE) < 2)
      assert(writing.wait_for(std::chrono::milliseconds(1)) ==
             std::future_status::timeout);
    assert(streams == 1 && events == 1);
    assert(flagcxP2pEngineConnDrain(rollbackSender) == flagcxInProgress);
    assert(flagcxP2pEngineDrain(b) == flagcxInProgress);
    stallRollback = true;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (flagcxP2pEngineConnDrain(rollbackSender) == flagcxInProgress ||
           flagcxP2pEngineDrain(b) == flagcxInProgress) {
      assert(std::chrono::steady_clock::now() < deadline);
      sched_yield();
    }
    assert(flagcxP2pEngineConnDrain(rollbackSender) ==
           flagcxUnhandledDeviceError);
    assert(flagcxP2pEngineDrain(b) == flagcxUnhandledDeviceError);
    assert(streams == 1 && events == 1);
    auto destroying = std::async(std::launch::async, [&] {
      flagcxP2pEngineConnDestroy(rollbackSender);
    });
    assert(destroying.wait_for(std::chrono::milliseconds(5)) ==
           std::future_status::timeout);
    auto third = dst;
    third.addr += 2;
    third.size -= 2;
    data[2] = 31;
    assert(!flagcxP2pEngineWrite(sender, first, data + 2, 1, third, &transfer));
    __atomic_store_n(&completed, true, __ATOMIC_RELEASE);
    while (!flagcxP2pEngineXferStatus(sender, transfer))
      sched_yield();
    __atomic_store_n(&completed, false, __ATOMIC_RELEASE);
    assert(target[2] == 31 && streams == 1 && events == 1);
    __atomic_store_n(&released, true, __ATOMIC_RELEASE);
    writing.get();
    destroying.get();
    assert(!streams && !events && flagcxP2pEngineDrain(b) == flagcxSuccess);
    flagcxP2pEngineConnDestroy(rollbackReceiver);
    device.eventRecord = record;
    device.deviceMemcpy = copy;
    device.streamSynchronize = syncStream;
    device.streamQuery = pollStream;
  }
  const int priorReleases = __atomic_load_n(&releases, __ATOMIC_ACQUIRE);
  assert(registrations - priorReleases == 3);
  data[0] = 42;
  assert(
      !flagcxP2pEngineWrite(sender, first, data, sizeof(data), dst, &transfer));
  assert(transfer && !flagcxP2pEngineXferStatus(sender, transfer));
  int testDone = 0;
  assert(!flagcxP2pEngineTest(sender, 0, &testDone) && testDone);
  assert(!flagcxP2pEngineTest(sender, transfer, &testDone) && !testDone);
  assert(flagcxP2pEngineTest(sender, UINT64_MAX, &testDone) ==
             flagcxInvalidArgument &&
         testDone);
  assert(flagcxP2pEngineTest(receiver, transfer, &testDone) ==
             flagcxInvalidArgument &&
         testDone);
  // Only the current, still pending transfer owns a stream and an event.
  assert(__atomic_load_n(&streams, __ATOMIC_RELAXED) == 1);
  assert(__atomic_load_n(&events, __ATOMIC_RELAXED) == 1);
  // Randomize the order of independent owners while A -> C is still pending.
  unsigned seed =
      getenv("FLAGCX_TEST_SEED") ? atoi(getenv("FLAGCX_TEST_SEED")) : 1;
  std::vector<FlagcxP2pEngine *> retiring{b};
  if (getenv("FLAGCX_TEST_SEED")) {
    for (int i = 0; i < 2; ++i) {
      auto *extra = flagcxP2pEngineCreate();
      assert(extra);
      uint64_t id;
      assert(!flagcxP2pRpcRegisterHost(extra, addr, sizeof(data), &id) &&
             id == first);
      retiring.push_back(extra);
    }
  }
  auto closeB = std::async(std::launch::async, [&] {
    while (!retiring.empty()) {
      auto index = rand_r(&seed) % retiring.size();
      flagcxP2pEngineDestroy(retiring[index]);
      retiring.erase(retiring.begin() + index);
    }
  });
  for (int i = 0; i < 100; ++i)
    assert(!flagcxP2pEnginePrepareDesc(a, first, data, sizeof(data), desc));
  closeB.get();
  assert(__atomic_load_n(&releases, __ATOMIC_ACQUIRE) == priorReleases + 1);
  assert(!flagcxP2pEngineXferStatus(sender, transfer));
  flagcxP2pEngineMrDestroy(c, remote);
  assert(__atomic_load_n(&releases, __ATOMIC_ACQUIRE) == priorReleases + 1);
  __atomic_store_n(&completed, true, __ATOMIC_RELEASE);
  do {
    assert(!flagcxP2pEngineTest(sender, transfer, &testDone));
  } while (!testDone);
  assert(flagcxP2pEngineTest(sender, transfer, &testDone) ==
             flagcxInvalidArgument &&
         testDone);
  assert(target[0] == 42);
  // A page-covering IB registration can outlive a logical registration.
  // Reuse its key at the same address, including the old handshake snapshot.
  const auto oldRemote = remote;
  const auto stale = dst;
  static uint32_t retainedKey = dst.rkey;
  auto getInfo = provider.getMrInfo;
  provider.getMrInfo = [](void *, flagcxNetMrInfo *info) {
    info->nKeys = 1;
    info->lkeys[0] = 17;
    info->rkeys[0] = retainedKey;
    return flagcxSuccess;
  };
  assert(!flagcxP2pEngineRegEx(c, reinterpret_cast<uintptr_t>(target),
                               sizeof(target), FLAGCX_PTR_CUDA, remote));
  assert(!flagcxP2pEnginePrepareDesc(c, remote, target, sizeof(target), desc));
  flagcxP2pDeserializeRdmaDesc(desc, &dst);
  provider.getMrInfo = getInfo;
  assert(remote != oldRemote && dst.rkey == stale.rkey);
  FlagcxP2pRdmaDesc snapshot{};
  assert(!flagcxP2pEngineMakeDesc(sender, stale.addr, 1, &snapshot));
  assert(snapshot.idx == oldRemote && stale.idx == oldRemote &&
         dst.idx == remote);
  // Legacy IBRC peers exchanged only addr, size and rkey. A subrange
  // still has to match the current registration and its single key.
  FlagcxP2pRdmaDesc legacy{};
  legacy.addr = dst.addr + 1;
  legacy.size = 1;
  legacy.rkey = dst.rkey;
  data[1] = 36;
  target[1] = 0;
  assert(!flagcxP2pEngineWrite(sender, first, data + 1, 1, legacy, &transfer));
  while (!flagcxP2pEngineXferStatus(sender, transfer))
    sched_yield();
  assert(target[1] == 36);
  data[1] = 0;
  assert(!flagcxP2pEngineRead(sender, first, data + 1, 1, legacy, &transfer));
  while (!flagcxP2pEngineXferStatus(sender, transfer))
    sched_yield();
  assert(data[1] == 36);

  target[0] = 71;
  auto missingId = dst;
  missingId.idx = 0;
  auto wrongKey = dst;
  wrongKey.rkey ^= 0x80000000u;
  auto wrongLegacyKey = legacy;
  wrongLegacyKey.addr = dst.addr;
  wrongLegacyKey.rkey ^= 0x80000000u;
  auto outside = legacy;
  outside.addr = dst.addr + dst.size;
  auto missingGeneration = legacy;
  missingGeneration.nmsgs = 1;
  auto missingKeyCount = missingId;
  missingKeyCount.nmsgs = 0;
  for (auto invalid : {stale, snapshot, missingId, wrongKey, wrongLegacyKey,
                       outside, missingGeneration, missingKeyCount}) {
    transfer = UINT64_MAX;
    assert(flagcxP2pEngineWrite(sender, first, data, 1, invalid, &transfer) ==
           -1);
    assert(!transfer && target[0] == 71);
    transfer = UINT64_MAX;
    assert(flagcxP2pEngineRead(sender, first, data, 1, invalid, &transfer) ==
           -1);
    assert(!transfer && data[0] == 42);
  }
  auto subrange = dst;
  assert(!flagcxP2pEngineUpdateDesc(subrange, dst.addr + 1, 1));
  assert(subrange.idx == remote);
  // A stale second descriptor must prevent even the first copy.
  data[1] = 43;
  target[1] = 72;
  transfer = UINT64_MAX;
  assert(flagcxP2pEngineWriteVector(sender, {first, first}, {data + 1, data},
                                    {1, 1}, {subrange, stale}, 2, &transfer,
                                    {}) == -1);
  assert(!transfer && target[1] == 72 && target[0] == 71);
  transfer = UINT64_MAX;
  assert(flagcxP2pEngineReadVector(sender, {first, first}, {data + 1, data},
                                   {1, 1}, {subrange, stale}, 2, &transfer,
                                   {}) == -1);
  assert(!transfer && data[1] == 43 && data[0] == 42);
  assert(flagcxP2pEngineWriteVector(sender, {first, first}, {data + 1, data},
                                    {1, 1}, {legacy, wrongLegacyKey}, 2,
                                    &transfer, {}) == -1);
  assert(!transfer && target[1] == 72 && target[0] == 71);
  assert(
      !flagcxP2pEngineWrite(sender, first, data + 1, 1, subrange, &transfer));
  while (!flagcxP2pEngineXferStatus(sender, transfer))
    sched_yield();
  assert(target[1] == 43);
  assert(
      !flagcxP2pEngineRead(sender, first, data, sizeof(data), dst, &transfer));
  while (!flagcxP2pEngineXferStatus(sender, transfer))
    sched_yield();
  assert(data[0] == 71);
  auto pressureAccept = std::async(std::launch::async, acceptPeer);
  auto *pressureSender = flagcxP2pEngineConnect(
      a, host.c_str(), 0, flagcxP2pEngineGetRpcPort(c), false);
  auto *pressureReceiver = pressureAccept.get();
  assert(pressureSender && pressureReceiver);
  // All-zero writes still validate every MR, but never need an IPC mapping
  // or a stream, even for a CUDA destination.
  {
    char wire[FLAGCX_P2P_IPC_INFO_SIZE] = {};
    const uint32_t one = 1;
    memcpy(wire + 96, &one, sizeof(one));  // CUDA flag
    memcpy(wire + 100, &one, sizeof(one)); // handle size
    const auto open = device.ipcMemHandleOpen;
    device.ipcMemHandleOpen = [](flagcxIpcMemHandle_t, void **) {
      assert(false && "zero-byte write opened an IPC handle");
      return flagcxSystemError;
    };
    uint64_t id = UINT64_MAX;
    for (auto *conn : {pressureSender, sender}) {
      for (const auto &ipc :
           {std::vector<char *>{}, std::vector<char *>{nullptr},
            std::vector<char *>{wire}}) {
        id = UINT64_MAX;
        assert(!flagcxP2pEngineWriteVector(conn, {first}, {data}, {0, 1}, {dst},
                                           1, &id, ipc));
        assert(!id);
        assert(flagcxP2pEngineWriteVector(conn, {first, remote}, {data, data},
                                          {0, 0}, {dst, dst}, 2, &id,
                                          ipc) == -1);
        assert(!id);
        assert(flagcxP2pEngineWriteVector(conn, {first}, {target}, {0}, {dst},
                                          1, &id, ipc) == -1);
        assert(flagcxP2pEngineWriteVector(conn, {first}, {data}, {0}, {}, 1,
                                          &id, ipc) == -1);
      }
      assert(
          !flagcxP2pEngineWriteVectorSync(conn, {first}, {data}, {0}, {dst}));
    }
    device.ipcMemHandleOpen = open;
    assert(!flagcxP2pEngineWriteVector(sender, {first, first}, {data, data + 1},
                                       {0, 1}, {dst, dst}, 2, &id, {}));
    assert(id);
    while (!flagcxP2pEngineXferStatus(sender, id))
      sched_yield();
    assert(target[0] == data[1]);
  }
  exerciseFlushPressure(a, pressureSender, dst);
  exerciseRequestPressure(pressureSender, first, data, dst);
  flagcxP2pEngineConnDestroy(pressureSender);
  flagcxP2pEngineConnDestroy(pressureReceiver);
  flagcxP2pEngineMrDestroy(a, first);
  assert(!flagcxP2pEnginePrepareDesc(a, duplicate, data, 1, desc));
  flagcxP2pEngineMrDestroy(a, duplicate);
  assert(flagcxP2pEnginePrepareDesc(a, duplicate, data, 1, desc) != 0);
  assert(!flagcxP2pRpcRegisterHost(c, addr, sizeof(data), &first));
  assert(__atomic_load_n(&releases, __ATOMIC_ACQUIRE) == priorReleases + 4);
  // Force the TCP notification path even though both mock peers live here.
  // The accepted socket must no longer observe the listener's abort flag.
  auto notified = std::async(std::launch::async, acceptPeer);
  auto *client = flagcxP2pEngineConnect(a, host.c_str(), 0,
                                        flagcxP2pEngineGetRpcPort(c), false);
  auto *server = notified.get();
  assert(client && server);
  auto *peer = flagcxP2pEngineCreate();
  assert(peer);
  auto otherAccept = std::async(std::launch::async, acceptPeer);
  auto *otherSender = flagcxP2pEngineConnect(
      peer, host.c_str(), 0, flagcxP2pEngineGetRpcPort(c), true);
  auto *otherReceiver = otherAccept.get();
  assert(otherSender && otherReceiver);
  auto netAccept = std::async(std::launch::async, acceptPeer);
  auto *faultSender = flagcxP2pEngineConnect(
      peer, host.c_str(), 0, flagcxP2pEngineGetRpcPort(c), false);
  auto *faultReceiver = netAccept.get();
  assert(faultSender && faultReceiver);
  auto readAccept = std::async(std::launch::async, acceptPeer);
  auto *reader = flagcxP2pEngineConnect(peer, host.c_str(), 0,
                                        flagcxP2pEngineGetRpcPort(c), false);
  auto *readPeer = readAccept.get();
  assert(reader && readPeer);
  auto extra = std::async(std::launch::async, acceptPeer);
  auto *drainSender = flagcxP2pEngineConnect(
      a, host.c_str(), 0, flagcxP2pEngineGetRpcPort(c), true);
  auto *drainReceiver = extra.get();
  assert(drainSender && drainReceiver);
  // The outbound IBRC handshake still needs the server to connect back
  // to a's notification listener. Force the TCP path even in this process.
  flagcxP2pEngineStopAccept(a);
  flagcxP2pEngineStopAccept(a);
  auto lateAccept = std::async(std::launch::async, acceptPeer);
  auto *lateSender = flagcxP2pEngineConnect(
      a, host.c_str(), 0, flagcxP2pEngineGetRpcPort(c), false);
  auto *lateReceiver = lateAccept.get();
  assert(lateSender && lateReceiver);
  flagcxP2pEngineConnDestroy(lateSender);
  flagcxP2pEngineConnDestroy(lateReceiver);
  flagcxP2pEngineStopAccept(c);
  assert(!acceptPeer());
  // Existing connections can still use buffers registered after admission
  // stops.
  char lateSource[64] = {83}, lateTarget[64] = {};
  uint64_t lateLocal, lateRemote;
  assert(!flagcxP2pRpcRegisterHost(a, reinterpret_cast<uintptr_t>(lateSource),
                                   sizeof(lateSource), &lateLocal));
  assert(!flagcxP2pEngineRegEx(c, reinterpret_cast<uintptr_t>(lateTarget),
                               sizeof(lateTarget), FLAGCX_PTR_CUDA,
                               lateRemote));
  assert(!flagcxP2pEnginePrepareDesc(c, lateRemote, lateTarget,
                                     sizeof(lateTarget), desc));
  flagcxP2pDeserializeRdmaDesc(desc, &dst);
  assert(!flagcxP2pEngineWrite(sender, lateLocal, lateSource,
                               sizeof(lateSource), dst, &transfer));
  while (!flagcxP2pEngineXferStatus(sender, transfer))
    sched_yield();
  assert(lateTarget[0] == 83);
  if (getenv("FLAGCX_TEST_MR_FAILURES")) {
    // Force a dynamic lookup for a region registered after the handshake.
    auto query = dst;
    query.rid = UINT32_C(0xacc10002); // Cached rkeys on the v5 wire.
    query.idx = UINT64_MAX;
    uint64_t id = UINT64_MAX;
    assert(flagcxP2pEngineWrite(client, lateLocal, lateSource, 1, query, &id) ==
           -1);
    assert(!id);
    // A negative reply has no body and leaves the socket usable. An unread
    // positive reply must instead disable both queries and notifications.
    query.idx = lateRemote;
    id = UINT64_MAX;
    failMrResponse = true;
    assert(flagcxP2pEngineWrite(client, lateLocal, lateSource, 1, query, &id) ==
           -1);
    assert(!failMrResponse && !id);
    // The next query must still receive a complete positive reply header.
    id = UINT64_MAX;
    failMrReplyBody = true;
    assert(flagcxP2pEngineWrite(client, lateLocal, lateSource, 1, query, &id) ==
           -1);
    assert(!failMrReplyBody && failAfter == -1 && !id);
    FlagcxP2pNotifyMsg msg{};
    assert(flagcxP2pEngineSendNotif(client, &msg) == -1);
    assert(flagcxP2pEngineWrite(client, lateLocal, lateSource, 1, query, &id) ==
           -1);
    assert(!id);
  }
  // Stop a producer after enqueue and before publishing the ID. Closing
  // admission must neither miss this transfer nor reject its publication.
  static std::promise<void> recording, publish;
  static bool failSelect, resumeCopies, syncSubmitted;
  static thread_local bool healthy;
  static int healthyEvent;
  device.eventCreate = [](flagcxEvent_t *out, flagcxEventType_t) {
    __atomic_fetch_add(&events, 1, __ATOMIC_RELAXED);
    *out = healthy ? reinterpret_cast<flagcxEvent_t>(&healthyEvent)
                   : reinterpret_cast<flagcxEvent_t>(&completed);
    return flagcxSuccess;
  };
  device.setDevice = [](int) {
    return __atomic_load_n(&failSelect, __ATOMIC_ACQUIRE)
               ? flagcxUnhandledDeviceError
               : flagcxSuccess;
  };
  device.eventRecord = [](flagcxEvent_t, flagcxStream_t) {
    recording.set_value();
    publish.get_future().wait();
    __atomic_store_n(&failSelect, true, __ATOMIC_RELEASE);
    return flagcxSuccess;
  };
  static std::promise<void> synchronizing, waiterSync, allowSync;
  static auto syncAllowed = allowSync.get_future().share();
  static std::atomic<int> blockedSyncs{0};
  device.streamQuery = [](flagcxStream_t) {
    return emptyStream ? flagcxSuccess : flagcxSystemError;
  };
  device.streamSynchronize = [](flagcxStream_t) {
    if (++blockedSyncs == 1)
      synchronizing.set_value();
    else
      waiterSync.set_value();
    syncAllowed.wait();
    return flagcxSuccess;
  };
  device.eventQuery = [](flagcxEvent_t event) {
    // Verify the two engines really share a worker.
    if (event == reinterpret_cast<flagcxEvent_t>(&healthyEvent)) {
      assert(pollingWorker);
      return flagcxSuccess;
    }
    return __atomic_load_n(&resumeCopies, __ATOMIC_ACQUIRE)
               ? flagcxSuccess
               : flagcxUnhandledDeviceError;
  };
  auto submitting = std::async(std::launch::async, [&] {
    return flagcxP2pEngineWrite(drainSender, lateLocal, lateSource, 1, dst,
                                &transfer);
  });
  recording.get_future().wait();
  assert(flagcxP2pEngineConnDrain(drainSender) == flagcxInProgress);
  uint64_t denied = 0;
  assert(flagcxP2pEngineWrite(drainSender, lateLocal, lateSource, 1, dst,
                              &denied));
  publish.set_value();
  assert(!submitting.get() && transfer);
  while ((rc = flagcxP2pEngineConnDrain(drainSender)) == flagcxInProgress)
    sched_yield();
  assert(rc == flagcxUnhandledDeviceError);
  assert(!flagcxP2pEngineXferStatus(drainSender, transfer));
  __atomic_store_n(&failSelect, false, __ATOMIC_RELEASE);
  // Occupy the retirement slot before the next synchronous caller arrives.
  synchronizing.get_future().wait();

  // A second connection can submit a synchronous write. Its error must
  // remain observable by Drain while the synchronous caller is waiting.
  device.eventRecord = [](flagcxEvent_t, flagcxStream_t) {
    __atomic_store_n(&syncSubmitted, true, __ATOMIC_RELEASE);
    return flagcxSuccess;
  };
  auto syncWrite = std::async(std::launch::async, [&] {
    auto offset = dst;
    ++offset.addr;
    --offset.size;
    return flagcxP2pEngineWriteVectorSync(sender, {lateLocal}, {lateSource + 1},
                                          {1}, {offset});
  });
  while (!__atomic_load_n(&syncSubmitted, __ATOMIC_ACQUIRE))
    sched_yield();
  while ((rc = flagcxP2pEngineConnDrain(sender)) == flagcxInProgress)
    sched_yield();
  assert(rc == flagcxUnhandledDeviceError);
  waiterSync.get_future().wait();
  // Both retirement and the synchronous waiter own records. A new
  // submission below must wake the worker and progress independently.
  expectWorkerWait();
  assert(events == 2 && streams == 2);
  // A pending network record must not mask a fault on a different connection.
  static bool netReady;
  provider.iput = [](void *, uint64_t, uint64_t, size_t, int, int, void **,
                     void **, void **request) {
    *request = &netReady;
    return flagcxSuccess;
  };
  provider.test = [](void *request, int *done, int *) {
    assert(request == &netReady);
    *done = __atomic_load_n(&netReady, __ATOMIC_ACQUIRE);
    return flagcxSuccess;
  };
  uint64_t netId = 0;
  auto remoteOffset = dst;
  remoteOffset.addr += 3;
  remoteOffset.size -= 3;
  assert(!flagcxP2pEngineWrite(client, lateLocal, lateSource + 3, 1,
                               remoteOffset, &netId));
  assert(netId);
  assert(flagcxP2pEngineDrain(a) == flagcxUnhandledDeviceError);
  assert(flagcxP2pEngineRead(client, lateLocal, lateSource, 1, dst, &denied));
  assert(flagcxP2pEngineReadVector(client, {lateLocal}, {lateSource}, {1},
                                   {dst}, 1, &denied));
  assert(flagcxP2pEngineWriteVector(client, {lateLocal}, {lateSource}, {1},
                                    {dst}, 1, &denied));
  const uint64_t from = reinterpret_cast<uintptr_t>(lateSource), to = dst.addr,
                 one = 1;
  assert(flagcxP2pRpcBatchWriteSync(sender, 1, &from, &to, &one));
  assert(!denied && !flagcxP2pEngineXferStatus(drainSender, transfer));

  // Engine A is stalled. The other engine still makes progress on the same
  // worker and can independently retire a successful ID after Drain.
  healthy = true;
  uint64_t otherMr, healthyId;
  assert(!flagcxP2pRpcRegisterHost(peer, reinterpret_cast<uintptr_t>(other),
                                   sizeof(other), &otherMr));
  auto offset = dst;
  offset.addr += 2;
  offset.size -= 2;
  other[0] = 92;
  assert(!flagcxP2pEngineWrite(otherSender, otherMr, other, 1, offset,
                               &healthyId));
  do {
    assert(!flagcxP2pEngineTest(otherSender, healthyId, &done));
  } while (!done);
  assert(lateTarget[2] == 92);
  assert(flagcxP2pEngineDrain(a) == flagcxUnhandledDeviceError);
  // Both queries still fail. A waiting caller and the retirement worker
  // must never complete the same transfer twice.
  allowSync.set_value();
  assert(syncWrite.get() != 0);
  while (flagcxP2pEngineConnDrain(drainSender) != flagcxSuccess)
    sched_yield();
  assert(blockedSyncs == 2);
  __atomic_store_n(&resumeCopies, true, __ATOMIC_RELEASE);
  assert(flagcxP2pEngineDrain(a) == flagcxInProgress);
  assert(!flagcxP2pEngineXferStatus(client, netId));
  __atomic_store_n(&netReady, true, __ATOMIC_RELEASE);
  while ((rc = flagcxP2pEngineDrain(a)) == flagcxInProgress)
    sched_yield();
  assert(rc == flagcxSuccess);
  assert(!flagcxP2pEngineTest(client, netId, &done) && done);
  assert(flagcxP2pEngineDrain(a) == flagcxSuccess);
  assert(flagcxP2pEngineConnDrain(drainSender) == flagcxSuccess);
  assert(flagcxP2pEngineTest(drainSender, transfer, &done) ==
             flagcxUnhandledDeviceError &&
         done);
  assert(flagcxP2pEngineTest(drainSender, transfer, &done) ==
         flagcxInvalidArgument);
  assert(!events && !streams);
  flagcxP2pEngineConnDestroy(drainSender);
  flagcxP2pEngineConnDestroy(drainReceiver);
  flagcxP2pEngineConnDestroy(sender);
  flagcxP2pEngineMrDestroy(a, lateLocal);
  flagcxP2pEngineConnDestroy(receiver);
  FlagcxP2pNotifyMsg msg{};
  strcpy(msg.name, "accepted-after-stop");
  assert(flagcxP2pEngineSendNotif(server, &msg) ==
         static_cast<int>(sizeof(msg)));
  // Closing immediately can deliver FIN alongside the final readable frame.
  flagcxP2pEngineConnDestroy(server);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  for (;;) {
    auto received = flagcxP2pEngineGetNotifs();
    if (!received.empty()) {
      assert(!strcmp(received.front().name, msg.name));
      break;
    }
    assert(std::chrono::steady_clock::now() < deadline);
    usleep(1000);
  }
  flagcxP2pEngineConnDestroy(client);
  assert(flagcxP2pEngineStartRpcServer(a) != 0);
  flagcxP2pEngineDestroy(a);
  // The surviving engine still owns the worker and can submit a new copy.
  other[0] = 93;
  assert(!flagcxP2pEngineWrite(otherSender, otherMr, other, 1, offset,
                               &healthyId));
  do {
    assert(!flagcxP2pEngineTest(otherSender, healthyId, &done));
  } while (!done);
  assert(lateTarget[2] == 93);

  // An exception while polling leaves the accepted request alive. Drain
  // must expose the failure. Another connection must reject new work
  // before starting another device copy.
  static std::atomic<bool> permitCompletion{false};
  static std::promise<void> pollingAfterExit;
  // Two reads on a sibling connection share just one flush credit. The
  // worker fails on a third transfer while the second read needs that slot.
  static std::atomic<bool> releaseFlush{false}, busyFlush{false};
  static std::atomic<int> flushPosts{0}, flushDone{0}, readPosts{0};
  static int readToken, flushToken;
  device.gdrFlushRequirements = FLAGCX_GDR_READ_REQUIRES_FLUSH;
  provider.igetBatch = nullptr;
  provider.iget = [](void *, uint64_t, uint64_t, size_t, int, int, void **,
                     void **, void **request) {
    ++readPosts;
    *request = &readToken;
    return flagcxSuccess;
  };
  provider.iflush = [](void *, int, void **, int *, void **, void **request) {
    if (flushPosts != flushDone) {
      busyFlush = true;
      *request = nullptr;
      return flagcxInProgress;
    }
    ++flushPosts;
    *request = &flushToken;
    return flagcxSuccess;
  };
  provider.test = [](void *request, int *done, int *) {
    if (request == &readToken) {
      *done = 1;
      return flagcxSuccess;
    }
    if (request == &flushToken) {
      *done = releaseFlush.load();
      if (*done)
        ++flushDone;
      return flagcxSuccess;
    }
    static std::atomic<int> polls{0};
    assert(request == &netReady);
    const int n = ++polls;
    if (n == 1)
      throw std::bad_alloc();
    if (n == 2)
      pollingAfterExit.set_value();
    *done = permitCompletion.load();
    return flagcxSuccess;
  };
  device.eventQuery = [](flagcxEvent_t) { return flagcxSuccess; };
  char readData[2]{};
  FlagcxP2pMr readMr;
  assert(!flagcxP2pEngineRegEx(peer, reinterpret_cast<uintptr_t>(readData),
                               sizeof(readData), FLAGCX_PTR_CUDA, readMr));
  uint64_t readIds[2]{};
  for (int i = 0; i < 2; ++i) {
    assert(!flagcxP2pEngineRead(reader, readMr, readData + i, 1, dst,
                                &readIds[i]) &&
           readIds[i]);
    while (!flushPosts)
      sched_yield();
  }
  while (!busyFlush)
    sched_yield();
  assert(!flagcxP2pEngineWrite(faultSender, otherMr, other, 1, remoteOffset,
                               &netId));
  // No Drain, synchronous wait or Destroy may be needed to resume polling.
  assert(pollingAfterExit.get_future().wait_for(std::chrono::seconds(3)) ==
         std::future_status::ready);
  assert(!flagcxP2pEngineTest(reader, readIds[0], &done) && !done);
  releaseFlush = true;
  for (auto id : readIds) {
    do {
      rc = static_cast<flagcxResult_t>(flagcxP2pEngineTest(reader, id, &done));
      if (!done)
        assert(rc == flagcxSuccess);
    } while (!done);
    assert(rc == flagcxInternalError);
    assert(flagcxP2pEngineTest(reader, id, &done) == flagcxInvalidArgument);
  }
  assert(readPosts == 2 && flushPosts == 2 && flushDone == 2);
  flagcxP2pEngineConnDestroy(reader);
  flagcxP2pEngineConnDestroy(readPeer);
  flagcxP2pEngineMrDestroy(peer, readMr);
  while ((rc = flagcxP2pEngineConnDrain(faultSender)) == flagcxInProgress)
    sched_yield();
  assert(rc == flagcxInternalError);
  assert(!flagcxP2pEngineTest(faultSender, netId, &done) && !done);
  denied = UINT64_MAX;
  other[0] = 94;
  assert(flagcxP2pEngineWrite(otherSender, otherMr, other, 1, offset, &denied));
  assert(lateTarget[2] == 93);
  assert(!denied && !events && !streams);
  assert(flagcxP2pEngineDrain(peer) == flagcxInternalError);
  auto destroy = std::async(std::launch::async,
                            [&] { flagcxP2pEngineConnDestroy(faultSender); });
  assert(destroy.wait_for(std::chrono::milliseconds(5)) ==
         std::future_status::timeout);
  // The failed group is still referenced, with an accepted operation that
  // cannot retire yet. Fresh peers on the same NIC must make progress.
  auto *initiator = flagcxP2pEngineCreate();
  auto *exposed = flagcxP2pEngineCreate();
  assert(initiator && exposed);
  auto accepting = std::async(std::launch::async, [exposed] {
    char ip[256] = {};
    int gpu = -1;
    return flagcxP2pEngineAccept(exposed, ip, sizeof(ip), &gpu);
  });
  auto *fresh = flagcxP2pEngineConnect(
      initiator, host.c_str(), 0, flagcxP2pEngineGetRpcPort(exposed), true);
  auto *incoming = accepting.get();
  assert(fresh && incoming);
  char fromByte = 73, toByte = 0;
  FlagcxP2pMr fromMr, toMr;
  assert(!flagcxP2pRpcRegisterHost(
      initiator, reinterpret_cast<uintptr_t>(&fromByte), 1, &fromMr));
  assert(!flagcxP2pEngineRegEx(exposed, reinterpret_cast<uintptr_t>(&toByte), 1,
                               FLAGCX_PTR_CUDA, toMr));
  assert(!flagcxP2pEnginePrepareDesc(exposed, toMr, &toByte, 1, desc));
  flagcxP2pDeserializeRdmaDesc(desc, &dst);
  device.eventRecord = [](flagcxEvent_t, flagcxStream_t) {
    return flagcxSuccess;
  };
  device.streamQuery = nullptr;
  device.streamSynchronize = savedSync;
  device.eventQuery = savedQuery;
  __atomic_store_n(&completed, false, __ATOMIC_RELEASE);
  uint64_t freshId = 0;
  assert(!flagcxP2pEngineWrite(fresh, fromMr, &fromByte, 1, dst, &freshId));
  // Draining the target does not fence writes issued by the initiator.
  assert(flagcxP2pEngineConnDrain(incoming) == flagcxSuccess);
  assert(flagcxP2pEngineDrain(exposed) == flagcxSuccess);
  assert(!flagcxP2pEngineTest(fresh, freshId, &done) && !done);
  assert(flagcxP2pEngineDrain(initiator) == flagcxInProgress);
  __atomic_store_n(&completed, true, __ATOMIC_RELEASE);
  while ((rc = flagcxP2pEngineDrain(initiator)) == flagcxInProgress)
    sched_yield();
  assert(rc == flagcxSuccess && toByte == fromByte);
  assert(!flagcxP2pEngineTest(fresh, freshId, &done) && done);
  assert(destroy.wait_for(std::chrono::milliseconds(0)) ==
         std::future_status::timeout);
  permitCompletion.store(true);
  destroy.get();
  assert(flagcxP2pEngineDrain(peer) == flagcxSuccess);
  flagcxP2pEngineConnDestroy(faultReceiver);
  flagcxP2pEngineConnDestroy(otherSender);
  flagcxP2pEngineConnDestroy(otherReceiver);
  flagcxP2pEngineDestroy(peer);
  flagcxP2pEngineMrDestroy(c, lateRemote);
  assert(!flagcxP2pEnginePrepareDesc(c, first, data, 1, desc));
  flagcxP2pEngineDestroy(c);
  flagcxP2pEngineConnDestroy(fresh);
  flagcxP2pEngineConnDestroy(incoming);
  flagcxP2pEngineDestroy(initiator);
  flagcxP2pEngineDestroy(exposed);
  assert(__atomic_load_n(&releases, __ATOMIC_ACQUIRE) == registrations);
  exerciseRegistrationProbe(device);
  exerciseThrowingAddressTrace(device);
  assert(__atomic_load_n(&streams, __ATOMIC_RELAXED) == 0);
  assert(__atomic_load_n(&events, __ATOMIC_RELAXED) == 0);
}
