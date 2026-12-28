// A pending request can progress only at the provider's completion primitive.
// The test process exits immediately after observing the target call.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

enum flagcxDeviceMemoryOrder_t {
  flagcxDeviceMemoryOrderAcquire,
  flagcxDeviceMemoryOrderAcqRel
};
using flagcxDevMemoryOrder_t = flagcxDeviceMemoryOrder_t;
using flagcxDevContext_t = int;
using flagcxDevCoopKind_t = int;
using CompletionWord = uint64_t;
using flagcxResult_t = int;
enum { flagcxSuccess, flagcxFifoIdxProduced, flagcxFifoIdxCompleted };
static uint64_t fifo[3] = {0, 11, 10};
static unsigned pending = 3; // two peers
static bool noDrain, noFence, cluster, notReady, noContext;
static int syncs, systemFence, deviceFence, cacheSteps, orderingOnly;
static void require(bool condition) {
  if (!condition)
    std::abort();
}
static void complete(unsigned peers = 3) {
  require((pending & peers) == peers);
  if (!noDrain)
    pending &= ~peers;
}
struct Group {
  int _impl;
  int size() const { return cluster ? 16 : 1; }
  int threadRank() const { return 0; }
  void sync() const { ++syncs; }
};
struct flagcxCoopAny {
  Group _base;
};
flagcxCoopAny flagcxMakeCoopFromKind(int kind) {
  require(kind == 7);
  return {{kind}};
}
struct Intrin {
  static void threadfenceSystem() {
    if (!noFence)
      ++systemFence;
  }
  static void threadfenceDevice() {
    if (!noFence)
      ++deviceFence;
  }
  static void spinBackoff(int iteration) {
    require(iteration == 0 && !noDrain);
    complete();
    fifo[flagcxFifoIdxCompleted] = fifo[flagcxFifoIdxProduced];
  }
};
struct Atomic {
  static CompletionWord load(CompletionWord *word, int order) {
    require(order == flagcxDeviceMemoryOrderAcquire);
    return *word;
  }
  static int toNativeOrder(int order) { return order; }
};
int toNccl(Group group) { return group._impl; }
int toPccl(Group group) { return group._impl; }
int toEccl(Group group) { return group._impl; }
int toEccl(int order) { return order; }
struct Gin {
  void flush(int group, int order) const {
    require(group == 7 && order == flagcxDeviceMemoryOrderAcqRel);
    complete();
  }
};
void nvshmem_quiet() { complete(); }
void nvshmem_fence() { ++orderingOnly; }
void dushmem_quiet() { complete(); }
namespace flagcxXshmemDevice {
void quietCore(int peer) {
  require(!cluster);
  complete(1u << peer);
}
void quietCluster(int peer) {
  require(cluster);
  complete(1u << peer);
}
#define FLAGCX_BLOCK_DIM_X 16
#define FLAGCX_THREAD_IDX_X 0
#include "scope.inc"
void fence() { ++orderingOnly; }
} // namespace flagcxXshmemDevice
#define __CCE_IS_AICORE__ 1
void asc_dcci_entire_out() { require(cacheSteps++ == 0); }
void asc_dcci_entire_all() { require(cacheSteps++ == 1); }
void aclshmemQuiet() {
  require(cacheSteps == 2);
  complete();
}

struct ProxyProvider {
  static int fifoTerminalStatus(uint64_t *) { return flagcxSuccess; }
  static bool fifoWordBefore(CompletionWord lhs, CompletionWord rhs) {
    return lhs < rhs;
  }
#include "proxy.inc"
  static int drain(void *buffer) {
    return noDrain ? flagcxSuccess : fifoFlush(buffer);
  }
};
using DefaultNetContext = int;
using PlatformTag = int;
#define FLAGCX_DEVICE_INLINE_FUNC
#define FLAGCX_DEVICE_TRAP() std::abort()
struct Gda {
  struct State {
    unsigned nranks;
    int contexts;
  };
  struct xpu_netio_flush_async_op_t {
    unsigned peer, flags, wait;
  };
  struct xpu_netio_request_t {
    unsigned peer;
  };
  static State view(int) { return {2, 1}; }
  static bool ready(State) { return true; }
  static int sharingFlags(int, State) { return 0; }
  static int waitControl(State) { return 0; }
  static int xpu_netio_flush_async(int, xpu_netio_flush_async_op_t *op,
                                   xpu_netio_request_t *req) {
    req->peer = op->peer;
    return 0;
  }
  static bool wait(State, int, const xpu_netio_request_t &req) {
    complete(1u << req.peer);
    return true;
  }
  template <class NetT, class Coop>
#include "gda.inc"
};
template <class>
struct DefaultNetDispatch {
  template <class Op, class Net>
  static void call(int ctx, const Net &net, Group group, int order) {
    auto value = static_cast<flagcxDeviceMemoryOrder_t>(order);
#ifdef MODEL_GDA
    Gda::flush(ctx, net, group, value);
#else
    Op::proxy(ctx, net, group, value);
#endif
  }
};
struct DeviceAPI {
  using Intrin = ::Intrin;
  struct Net {
    void *fifoBuffer = fifo;
    struct {
      int nRanks;
    } _dc{2};
    Gin _gin;
    int context() const { return 1; }
#define fifoFlush drain
#include "dispatch.inc"
#undef fifoFlush
#include "provider.inc"
  };
};
struct flagcxDevNet : DeviceAPI::Net {
  bool isDataTransportReady() const { return !notReady; }
  template <class Coop>
#include "wrapper.inc"
};
struct flagcxDevComm {
  struct Base {
    bool isOneSidedTransportReady() const { return !notReady; }
  } _commBase;
};
bool flagcxDevCommHasNetContexts(const flagcxDevComm &) { return !noContext; }
#define FLAGCX_IR_GLOBAL_PTR
#ifdef MODEL_IPC
#define FLAGCX_DEVICE_HAS_NET_TRANSPORT 0
#else
#define FLAGCX_DEVICE_HAS_NET_TRANSPORT 1
#endif
#define FLAGCX_IR_NET_DECL(name, ptr, ctx)                                     \
  require((ctx) == 1);                                                         \
  flagcxDevNet name
#define FLAGCX_IR_NET_REF(net) net
#include "ir.inc"

int main(int argc, char **argv) {
  require(argc == 3);
  bool ir = !std::strcmp(argv[1], "S26");
  noDrain = !std::strcmp(argv[2], "no-drain");
  noFence = !std::strcmp(argv[2], "no-fence");
  cluster = !std::strcmp(argv[2], "cluster");
  notReady = !std::strcmp(argv[2], "not-ready");
  noContext = !std::strcmp(argv[2], "no-context");
  const auto order = !std::strcmp(argv[2], "acquire")
                         ? flagcxDeviceMemoryOrderAcquire
                         : flagcxDeviceMemoryOrderAcqRel;
  flagcxDevComm dc;
  flagcxDevNet net;
#if defined(MODEL_NVSHMEM) || defined(MODEL_XSHMEM)
  // Acquire is ordering only. It must leave the same request outstanding.
  if (ir)
    flagcxDevFlush(&dc, 1, 7, flagcxDeviceMemoryOrderAcquire);
  else
    net.flush(flagcxMakeCoopFromKind(7));
  require(pending == 3 && orderingOnly == 1);
  systemFence = 0;
#endif
  require(pending == 3);
  if (std::strcmp(argv[2], "bypass")) {
    if (ir)
      flagcxDevFlush(&dc, 1, 7, order);
    else
      net.flush(flagcxMakeCoopFromKind(7), order);
  }
#ifndef MODEL_IPC
  if (notReady || noContext) {
    require(ir && systemFence == 1 && !deviceFence && pending == 3 && !syncs);
    return 0;
  }
#ifdef MODEL_PROXY
  require((pending == 0) ==
          (fifo[flagcxFifoIdxProduced] == fifo[flagcxFifoIdxCompleted]));
#endif
  if (pending) {
    std::fputs("pending request\n", stderr);
    return 42;
  }
#if !defined(MODEL_NCCL) && !defined(MODEL_PPU_PCCL) && !defined(MODEL_ECCL)
  require(syncs == 2);
#endif
  bool fenced = systemFence == 1 && !deviceFence;
#else
  bool fenced = deviceFence == 1 && !systemFence && pending == 3;
#endif
  if (ir && !fenced) {
    std::fputs("missing fence\n", stderr);
    return 42;
  }
}
