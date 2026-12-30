"""Exercise the actual GDA adapter control flow with a CPU SDK test double.

These tests need neither CUDA nor a NIC. They check collective participation,
descriptor validation and asynchronous completion ownership, not NIC ordering.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")

HARNESS = r"""
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#define FLAGCX_DEVICE_INLINE_FUNC
#define __device__
#define FLAGCX_DEVICE_TRAP() assert(false)
enum { flagcxDeviceMemoryOrderAcquire, flagcxDeviceMemoryOrderAcqRel };
using flagcxDeviceMemoryOrder_t = int;
using flagcxDeviceScope_t = int;
enum { flagcxDevNetResourceSharingThread, flagcxDevNetResourceSharingBlock,
       flagcxDevNetResourceSharingDevice };
enum { XPU_NETIO_SHARING_THREAD = 1, XPU_NETIO_SHARING_CTA = 2 };
enum { XPU_NETIO_OP_FLAG_SHARING_THREAD = 1, XPU_NETIO_OP_FLAG_SHARING_CTA = 2,
       XPU_NETIO_OP_FLAG_SHARING_GPU = 4, XPU_NETIO_OP_FLAG_RELEASE_SYSTEM = 8 };
enum { XPU_NETIO_ATOMIC_OPCODE_ADD };
enum { XPU_NETIO_INLINE_VALUE_CAPACITY = 16 };
enum xpu_netio_status_t { XPU_NETIO_SUCCESS, XPU_NETIO_INVALID_ARGUMENT,
                        XPU_NETIO_ABORTED, XPU_NETIO_TIMEOUT,
                        XPU_NETIO_PROVIDER_ERROR, XPU_NETIO_UNSUPPORTED };
enum class xpu_netio_write_scope { thread, warp, block };
struct Region { uint64_t address = 1, length = 4096; };
struct DeviceContext { uint64_t sharing_bits = 0, max_transfer_bytes = 128; };
struct xpu_netio_wait_control_t {
  uint64_t timeout_ns = 0;
  const uint32_t *abort_flag = nullptr;
};
struct xpu_netio_write_op_t {
  int peer = 0;
  unsigned flags = 0;
  Region local, remote;
  uint64_t local_offset = 0, remote_offset = 0, bytes = 0;
  xpu_netio_wait_control_t wait;
};
struct xpu_netio_atomic_op_t {
  int peer = 0, opcode = 0, operand_size = 0, fetch = 0;
  unsigned flags = 0;
  Region remote, result;
  uint64_t remote_offset = 0, operand = 0, result_offset = 0;
  xpu_netio_wait_control_t wait;
};
struct xpu_netio_inline_op_t {
  int peer = 0;
  unsigned flags = 0, value_size = 0;
  Region remote;
  uint64_t remote_offset = 0;
  uint8_t value[XPU_NETIO_INLINE_VALUE_CAPACITY]{};
  xpu_netio_wait_control_t wait;
};
struct xpu_netio_flush_async_op_t {
  int peer = 0;
  unsigned flags = 0;
  xpu_netio_wait_control_t wait;
};
struct xpu_netio_request_t { int peer = 0; uint64_t end = 0; };
using xpu_netio_request_wait_op_t = xpu_netio_wait_control_t;
struct flagcxXpuNetioDeviceWindow { Region local; const Region *remote; uint64_t bytes; };
struct flagcxXpuNetioDeviceContext {
  const DeviceContext *contexts;
  const Region *signalRemote;
  Region atomicResults;
  uint32_t *errorFlag;
  const uint32_t *abortFlag;
  uint64_t timeoutNs;
  uint32_t rank, nranks, signalCount, userSignalCount;
};
struct DefaultNetContext {
  void *handle;
  int resourceSharingMode = flagcxDevNetResourceSharingDevice;
  bool useGda = true;
};
struct flagcxDevNet_None {};
struct flagcxDevNet_SignalInc { int signal; };
struct flagcxDevNet_SignalAdd { int signal; uint64_t value; };
struct UnsupportedAction {};
struct Team { int nRanks = 2, rank = 0, stride = 1; };
// ACTUAL_RANGE
struct Window {
  void *netDeviceHandle = nullptr;
  size_t limit = SIZE_MAX;
  bool validRange(size_t off, size_t bytes, int) const {
    return off <= limit && bytes <= limit - off;
  }
};
struct Net {
  struct { int intraRank = 0, intraSize = 1; } _dc;
  int rank = 0;
  int teamRankToWorld(Team team, int peer) const {
    return rank + (peer - team.rank) * team.stride;
  }
  template<class T> bool isSignal(T) const { return false; }
  bool isSignal(flagcxDevNet_SignalInc) const { return true; }
  bool isSignal(flagcxDevNet_SignalAdd) const { return true; }
  template<class T> int getSignalIdx(T) const { return 0; }
  int getSignalIdx(flagcxDevNet_SignalInc a) const { return a.signal; }
  int getSignalIdx(flagcxDevNet_SignalAdd a) const { return a.signal; }
  template<class T> uint64_t getSignalValue(T) const { return 0; }
  uint64_t getSignalValue(flagcxDevNet_SignalInc) const { return 1; }
  uint64_t getSignalValue(flagcxDevNet_SignalAdd a) const { return a.value; }
};
struct Atomic {
  static uint32_t load(uint32_t *p, int) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
  }
  static void compareExchange(uint32_t *p, uint32_t &expected, uint32_t value, int) {
    __atomic_compare_exchange_n(p, &expected, value, false,
                                __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
  }
};
// A reusable all-reduce/barrier lets an invalid lane vote without stranding
// the other participants, and detects accidental leader-only SDK batch calls.
struct Group {
  explicit Group(unsigned n) : count(n) {}
  const unsigned count;
  unsigned arrived = 0, generation = 0;
  bool vote = true, result = true;
  std::mutex mutex;
  std::condition_variable changed;
  bool all(bool valid) {
    std::unique_lock<std::mutex> lock(mutex);
    const unsigned before = generation;
    vote &= valid;
    if (++arrived == count) {
      result = vote;
      vote = true;
      arrived = 0;
      ++generation;
      changed.notify_all();
    } else {
      changed.wait(lock, [&] { return generation != before; });
    }
    return result;
  }
};
thread_local Group *group = nullptr;
thread_local unsigned lane = 0;
struct Dim3 { unsigned x, y, z; };
thread_local Dim3 threadIdx{0, 0, 0};
constexpr Dim3 blockDim{512, 1, 1};
int __ffs(unsigned value) { return __builtin_ffs(static_cast<int>(value)); }
unsigned warpMembership() {
  return group->count == 32 ? ~0u : (1u << group->count) - 1;
}
unsigned __ballot_sync(unsigned mask, bool predicate) {
  assert(mask == ~0u && predicate);
  return warpMembership();
}
struct CoopBlock {
  unsigned threadRank() const { return lane; }
  void sync() { group->all(true); }
};
struct CoopWarp : CoopBlock {};
struct CoopThread {
  unsigned threadRank() const { return 0; }
  void sync() {}
};
struct TestApi {
  using CoopWarp = ::CoopWarp;
  using CoopBlock = ::CoopBlock;
  using CoopThread = ::CoopThread;
};
struct xpu_netio_device_platform {
  static bool warpAll(bool valid, unsigned mask) {
    assert(mask == warpMembership());
    return group->all(valid);
  }
  static bool blockAll(bool valid) { return group->all(valid); }
};
struct Queue {
  std::atomic<unsigned> posted{0}, completed{0}, writes{0}, signals{0}, inlines{0};
  std::atomic<uint64_t> signalValue{0};
} queues[2];
std::atomic<unsigned> waits{0};
unsigned pendingPolls = 0;
bool stallCompletion = false, abortAfterPoll = false;
std::mutex pendingMutex;
std::condition_variable pendingChanged;
xpu_netio_status_t postStatus = XPU_NETIO_SUCCESS, waitStatus = XPU_NETIO_SUCCESS;
bool validRange(const Region &region, uint64_t offset, uint64_t bytes) {
  return offset <= region.length && bytes <= region.length - offset &&
      offset <= UINT64_MAX - region.address &&
      bytes <= UINT64_MAX - (region.address + offset);
}
xpu_netio_status_t testPostWrite(
    const DeviceContext *ctx, const xpu_netio_write_op_t *op,
    xpu_netio_request_t *) {
  if (postStatus != XPU_NETIO_SUCCESS) return postStatus;
  if (op->bytes > ctx->max_transfer_bytes) return XPU_NETIO_INVALID_ARGUMENT;
  if (!validRange(op->local, op->local_offset, op->bytes) ||
      !validRange(op->remote, op->remote_offset, op->bytes))
    return XPU_NETIO_INVALID_ARGUMENT;
  ++queues[op->peer].writes;
  ++queues[op->peer].posted;
  return XPU_NETIO_SUCCESS;
}
template<class Coop>
xpu_netio_status_t xpu_netio_post_atomic_cooperative(
    const DeviceContext *, const xpu_netio_atomic_op_t *op,
    xpu_netio_request_t *, Coop) {
  if (postStatus != XPU_NETIO_SUCCESS) return postStatus;
  ++queues[op->peer].signals;
  queues[op->peer].signalValue += op->operand;
  ++queues[op->peer].posted;
  return XPU_NETIO_SUCCESS;
}
template<class Coop>
xpu_netio_status_t xpu_netio_post_inline_cooperative(
    const DeviceContext *, const xpu_netio_inline_op_t *op,
    xpu_netio_request_t *, Coop) {
  if (postStatus != XPU_NETIO_SUCCESS) return postStatus;
  if (!validRange(op->remote, op->remote_offset, op->value_size))
    return XPU_NETIO_INVALID_ARGUMENT;
  ++queues[op->peer].inlines;
  ++queues[op->peer].posted;
  return XPU_NETIO_SUCCESS;
}
template<xpu_netio_write_scope Scope>
xpu_netio_status_t xpu_netio_post_write(
    const DeviceContext *ctx, const xpu_netio_write_op_t *op,
    xpu_netio_request_t *request, const xpu_netio_atomic_op_t *signal) {
  if constexpr (Scope != xpu_netio_write_scope::thread)
    if (!group->all(op->bytes <= ctx->max_transfer_bytes))
      return XPU_NETIO_INVALID_ARGUMENT;
  auto status = testPostWrite(ctx, op, request);
  if (status == XPU_NETIO_SUCCESS && signal)
    status = xpu_netio_post_atomic_cooperative(ctx, signal, request, 0);
  return status;
}
xpu_netio_status_t xpu_netio_flush_async(
    const DeviceContext *, const xpu_netio_flush_async_op_t *op,
    xpu_netio_request_t *request) {
  assert(op->wait.timeout_ns != 0 && op->wait.abort_flag != nullptr);
  request->peer = op->peer;
  request->end = queues[op->peer].posted;
  return XPU_NETIO_SUCCESS;
}
xpu_netio_status_t xpu_netio_request_wait(
    const DeviceContext *, xpu_netio_request_t *request,
    const xpu_netio_request_wait_op_t *control) {
  ++waits;
  if (waitStatus != XPU_NETIO_SUCCESS) return waitStatus;
  assert(control->timeout_ns != 0 && control->abort_flag != nullptr);
  if (stallCompletion) {
    for (uint64_t elapsed = 0; elapsed < control->timeout_ns; ++elapsed) {
      {
        std::unique_lock<std::mutex> lock(pendingMutex);
        ++pendingPolls;
        if (abortAfterPoll && pendingPolls == 1) {
          pendingChanged.notify_one();
          pendingChanged.wait(lock, [&] {
            return __atomic_load_n(control->abort_flag, __ATOMIC_ACQUIRE) != 0;
          });
        }
      }
      if (__atomic_load_n(control->abort_flag, __ATOMIC_ACQUIRE))
        return XPU_NETIO_ABORTED;
    }
    return XPU_NETIO_TIMEOUT;
  }
  queues[request->peer].completed = request->end;
  return XPU_NETIO_SUCCESS;
}
struct Adapter {
  using Api = TestApi;
  using Net = ::Net;
  using Team = ::Team;
  using Window = ::Window;
  using Atomic = ::Atomic;
  // ACTUAL_ADAPTER_METHODS
};
struct Fixture {
  DeviceContext sdk;
  Region regions[2];
  uint32_t error = 0, abort = 0;
  flagcxXpuNetioDeviceWindow window{{}, regions, 4096};
  flagcxXpuNetioDeviceContext state{&sdk, regions, {}, &error, nullptr,
                                   1000000, 0, 2, 3, 1};
  DefaultNetContext ctx{&state};
  Net net;
  Team team;
  Window win{&window};
  Fixture() {
    for (auto &q : queues) {
      q.posted = q.completed = q.writes = q.signals = q.inlines = 0;
      q.signalValue = 0;
    }
    waits = 0;
    pendingPolls = 0;
    stallCompletion = abortAfterPoll = false;
    postStatus = waitStatus = XPU_NETIO_SUCCESS;
  }
  template<class F> void run(unsigned count, F call) {
    Group coop(count);
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < count; ++i)
      threads.emplace_back([&, i] {
        group = &coop;
        lane = threadIdx.x = i;
        call(i);
      });
    for (auto &thread : threads) thread.join();
  }
  template<class Coop = CoopBlock, class RA = flagcxDevNet_SignalInc,
           class LA = flagcxDevNet_None>
  void put(Window dst, Window src, int peer = 1, size_t dstOff = 0,
           size_t srcOff = 0, size_t bytes = 16, RA ra = {0}, LA la = {}) {
    Adapter::put(ctx, net, team, peer, dst, dstOff, src, srcOff, bytes,
                 ra, la, Coop{}, flagcxDevNet_None{}, 0, 0);
  }
};
void independent() {
  for (unsigned n : {17u, 32u, 64u}) {
    Fixture f;
    f.run(n, [&](unsigned i) { f.put(f.win, f.win, 1, i * 16, i * 16); });
    assert(!f.error && queues[1].writes == n && queues[1].signals == n);
    assert(queues[1].signalValue == n && waits == 0);
    f.run(n, [&](unsigned i) { f.put(f.win, f.win, 1, i * 16, i * 16); });
    assert(queues[1].writes == 2 * n && queues[1].signalValue == 2 * n);
  }
  Fixture f;
  f.run(32, [&](unsigned i) { f.put<CoopWarp>(f.win, f.win, 1, i * 16, i * 16); });
  assert(!f.error && queues[1].writes == 32 && queues[1].signalValue == 32);
}
// Model the facade at the IR boundary and run the real adapter beneath it.
enum flagcxCoopKind_t { FLAGCX_COOP_THREAD, FLAGCX_COOP_WARP, FLAGCX_COOP_BLOCK,
                        FLAGCX_COOP_TILE_SPAN, FLAGCX_COOP_LANES, UNKNOWN };
using flagcxDevSignal_t = int;
using flagcxDevCounter_t = int;
struct flagcxDevNet_CounterInc { int counter; };
using flagcxTeamKind_t = int;
bool flagcxValidTeamKind(int kind) { return kind == 0; }
struct flagcxDevComm {
  struct { bool isOneSidedTransportReady() const { return true; } } _commBase;
};
namespace DeviceAPI { using Platform = TestApi; using Window = ::Window; }
template<class> using DefaultNetProvider = Adapter;
Team flagcxMakeTeamFromKind(const flagcxDevComm &, int) { return {}; }
using flagcxTeam = Team;
using flagcxDevMem = Window;
using flagcxCoopThread = CoopThread;
struct Any {};
Any flagcxMakeCoopFromKind(flagcxCoopKind_t) { return {}; }
struct flagcxDevNet {
  Fixture &f;
  DefaultNetContext context() const { return f.ctx; }
  bool usesGda() const { return f.ctx.useGda; }
  bool isValid() const { return f.ctx.handle != nullptr; }
  template<class RA, class LA, class Coop>
  void put(Team team, int peer, Window dst, size_t d, Window src, size_t s,
           size_t n, RA ra, LA la, Coop coop) const {
    if (!f.ctx.useGda) {
      assert((std::is_same<Coop, Any>::value));
      ++queues[peer].posted;
      return;
    }
    Adapter::put(f.ctx, f.net, team, peer, dst, d, src, s, n, ra, la, coop,
                 flagcxDevNet_None{}, 0, 0);
  }
};
#define FLAGCX_USE_XPU_NETIO
#define __CUDACC__
#define FLAGCX_IR_EXTERN_C
#define FLAGCX_IR_GLOBAL_PTR
#undef FLAGCX_DEVICE_TRAP
struct InvalidKind {};
#define FLAGCX_DEVICE_TRAP() throw InvalidKind{}
void flagcxRejectDeviceOperation() { FLAGCX_DEVICE_TRAP(); }
// ACTUAL_IR_PUT
void irPut() {
  flagcxDevComm comm;
  for (auto kind : {FLAGCX_COOP_THREAD, FLAGCX_COOP_WARP, FLAGCX_COOP_BLOCK,
                    FLAGCX_COOP_TILE_SPAN, FLAGCX_COOP_LANES, UNKNOWN}) {
    for (int action = 0; action < 6; ++action) {
      Fixture f;
      flagcxDevNet net{f};
      auto put = [&]() {
#define PUT_ARGS &net, &comm, 0, 1, &f.win, 16, &f.win, 32, 16, kind
        switch (action) {
          case 0: flagcxDevNetPutS(PUT_ARGS); break;
          case 1: flagcxDevNetPutS_RSigInc(PUT_ARGS, 0); break;
          case 2: flagcxDevNetPutS_RSigAdd(PUT_ARGS, 0, 3); break;
          case 3: flagcxDevNetPutS_LCtrInc(PUT_ARGS, 0); break;
          case 4: flagcxDevNetPutS_RSigInc_LCtrInc(PUT_ARGS, 0, 0); break;
          case 5: flagcxDevNetPutS_RSigAdd_LCtrInc(PUT_ARGS, 0, 3, 0); break;
        }
#undef PUT_ARGS
      };
      if (kind >= FLAGCX_COOP_TILE_SPAN) {
        for (bool gda : {true, false}) {
          f.ctx.useGda = gda;
          try { put(); assert(false); } catch (InvalidKind &) {}
          assert(!queues[1].posted);
        }
        continue;
      }
      f.run(kind == FLAGCX_COOP_THREAD ? 1 : kind == FLAGCX_COOP_WARP ? 32 : 64,
            [&](unsigned) { put(); });
      if (kind != FLAGCX_COOP_THREAD) {
        assert(f.error == XPU_NETIO_UNSUPPORTED && !queues[1].posted);
      } else if (action >= 3) {
        assert(f.error == XPU_NETIO_INVALID_ARGUMENT && !queues[1].posted);
      } else {
        assert(!f.error && queues[1].writes == 1);
        assert(queues[1].signalValue == (action == 2 ? 3u : unsigned(action)));
      }
      f.ctx.useGda = false;
      auto before = queues[1].posted.load();
      put();
      assert(queues[1].posted == before + 1);
    }
  }
}
// The SDK scope batches independent requests. Replacing an erased IR
// group with a native Warp or Block would repeat the same notification.
void sameAddress() {
  struct Erased {};
  Fixture f;
  f.put<Erased>(f.win, f.win);
  assert(f.error == XPU_NETIO_UNSUPPORTED && !queues[1].posted);
  Fixture warp;
  warp.run(32, [&](unsigned) { warp.put<CoopWarp>(warp.win, warp.win); });
  assert(!warp.error && queues[1].writes == 32 && queues[1].signalValue == 32);
  Fixture block;
  block.run(64, [&](unsigned) { block.put<CoopBlock>(block.win, block.win); });
  assert(!block.error && queues[1].writes == 64 && queues[1].signalValue == 64);
}
void invalid() {
  for (int test = 0; test < 12; ++test) {
    Fixture f;
    Window dst = f.win, src = f.win;
    int peer = 1;
    size_t srcOff = 0, dstOff = 0;
    if (test == 0) src = {};
    if (test == 1) dst = {};
    if (test == 2) f.window.remote = nullptr;
    if (test == 3) peer = -1;
    if (test == 4) peer = 2;
    if (test == 5) srcOff = 4090;
    if (test == 6) dstOff = 4090;
    if (test == 7) dstOff = SIZE_MAX;
    if (test == 8) f.net.rank = 2; // Valid team peer, invalid world peer.
    f.run(17, [&](unsigned) {
      if (test == 9)
        f.put<CoopBlock>(dst, src, peer, 0, 0, 16, flagcxDevNet_SignalInc{1});
      else if (test == 10)
        f.put<CoopBlock>(dst, src, peer, 0, 0, 16, UnsupportedAction{});
      else if (test == 11)
        f.put<CoopBlock>(dst, src, peer, 0, 0, 16,
                         flagcxDevNet_SignalInc{0}, UnsupportedAction{});
      else f.put(dst, src, peer, dstOff, srcOff);
    });
    assert(f.error == XPU_NETIO_INVALID_ARGUMENT);
    assert(queues[0].posted == 0 && queues[1].posted == 0);
  }
}
template<class Coop> void batchCases(unsigned n) {
  for (int test = 0; test < 13; ++test) {
    Fixture f;
    if (test == 9) { f.abort = 1; f.state.abortFlag = &f.abort; }
    if (test == 10) f.error = XPU_NETIO_PROVIDER_ERROR;
    f.run(n, [&](unsigned i) {
      Window src = f.win, dst = f.win;
      auto badWindow = f.window;
      Region targets[] = {f.regions[0], f.regions[1]};
      int peer = 1, signal = 0;
      size_t offset = i * 16, bytes = 16;
      if (i + 1 == n) {
        if (test == 1) src = {};
        if (test == 2) dst = {};
        if (test == 3) { badWindow.remote = nullptr; dst.netDeviceHandle = &badWindow; }
        if (test == 4) peer = 2;
        if (test == 5) signal = 1;
        if (test == 6) offset = SIZE_MAX;
        if (test == 7) bytes = 129; // Rejected by the SDK, after the adapter vote.
        if (test == 8) peer = -1;
        if (test == 11) src.limit = offset;
        if (test == 12) {
          targets[1].length = offset;
          badWindow.remote = targets;
          dst.netDeviceHandle = &badWindow;
        }
      }
      Adapter::put(f.ctx, f.net, f.team, peer, dst, offset, src, offset,
                   bytes, flagcxDevNet_SignalInc{signal}, flagcxDevNet_None{},
                   Coop{}, flagcxDevNet_None{}, 0, 0);
    });
    if (test == 0) {
      assert(!f.error && queues[1].writes == n && queues[1].signals == n);
    } else {
      auto error = test == 9 ? XPU_NETIO_ABORTED : test == 10
          ? XPU_NETIO_PROVIDER_ERROR : XPU_NETIO_INVALID_ARGUMENT;
      assert(f.error == error && queues[0].posted == 0 && queues[1].posted == 0);
    }
  }
}
void batch() { batchCases<CoopBlock>(17); batchCases<CoopWarp>(32); batchCases<CoopWarp>(16); }
// Run the Unified IR vote and the actual inline posting code. Route and
// descriptor selection are fixed to NET so only per-lane bounds vary.
template<class Coop>
void unifiedValues(unsigned n, flagcxCoopKind_t coopKind) {
  for (int test = 0; test < 5; ++test) {
    Fixture f;
    f.win.limit = f.window.bytes = f.window.local.length = 32;
    f.regions[1].length = 128;
    flagcxDevComm comm{};
    flagcxDevNet candidate{f};
    f.run(n, [&](unsigned i) {
      const size_t dstOffset = test == 1 && i == n-1 ? 121 :
                               test == 2 && i == 0 ? 121 :
                               test == 3 && i == n-1 ? SIZE_MAX : 120;
      auto dst = f.win;
      if (test == 4 && i == n-1) dst.netDeviceHandle = nullptr;
      if (!flagcxValidateGdaIrWrite<true>(comm, candidate, coopKind, true,
                                          false, &dst, 1, dstOffset))
        return;
      Adapter::putValue(f.ctx, f.net, f.team, 1, f.win, dstOffset, uint64_t{42},
                        flagcxDevNet_SignalInc{0}, Coop{}, flagcxDevNet_None{}, 0, 0);
    });
    if (test == 0)
      assert(!f.error && queues[1].inlines == 1 && queues[1].signals == 1);
    else
      assert(f.error == XPU_NETIO_INVALID_ARGUMENT && !queues[1].posted);
  }
}
void unifiedPreflight() {
  unifiedValues<CoopWarp>(32, FLAGCX_COOP_WARP);
  unifiedValues<CoopBlock>(64, FLAGCX_COOP_BLOCK);
  for (unsigned n : {1u, 17u, 32u, 64u}) {
    for (int test = 0; test < 4; ++test) {
      Fixture f;
      f.run(n, [&](unsigned i) {
        bool valid = test < 2 || i + 1 != n;
        bool direct = test == 0 || test == 2;
        if (Adapter::validateIrWrite(f.ctx, valid, direct, test == 2,
                                     n == 17 || n == 32, n == 64))
          ++queues[1].posted;
      });
      bool supported = n == 1 || test == 0 || test == 2;
      assert(f.error == (!supported ? XPU_NETIO_UNSUPPORTED :
                        test >= 2 ? XPU_NETIO_INVALID_ARGUMENT : XPU_NETIO_SUCCESS));
      assert(queues[1].posted == (supported && test < 2 ? n : 0));
    }
  }
}
template<class Coop> void executionScope() {
  Fixture f;
  f.run(32, [&](unsigned i) {
    Adapter::put(f.ctx, f.net, f.team, 1, f.win, i * 16, f.win, i * 16,
                 16, flagcxDevNet_SignalInc{0}, flagcxDevNet_None{},
                 Coop{}, flagcxDevNet_None{}, 0, 0);
  });
  assert(!f.error && queues[1].writes == 32 && queues[1].signals == 32);
  assert(queues[1].signalValue == 32 && waits == 0);
}
void executionScopes() {
  executionScope<CoopThread>();
  executionScope<CoopWarp>();
  executionScope<CoopBlock>();
}
void selfFlush() {
  for (unsigned rank : {0u, 1u}) {
    Fixture f;
    f.state.rank = f.net.rank = rank;
    f.team.rank = rank;
    f.run(32, [&](unsigned) {
      if (lane == 0) f.put<CoopThread>(f.win, f.win, rank);
      Adapter::putValue(f.ctx, f.net, f.team, rank, f.win, 16, uint64_t{42},
                        flagcxDevNet_SignalInc{0}, CoopBlock{},
                        flagcxDevNet_None{}, 0, 0);
      if (lane == 0) Adapter::postSignal(f.ctx, f.state, rank, 0, 1);
    });
    assert(!f.error && queues[rank].posted == 5 && queues[rank].completed == 0);
    assert(queues[rank].writes == 1 && queues[rank].inlines == 1);
    assert(queues[rank].signals == 3 && waits == 0);
    f.run(32, [&](unsigned) { Adapter::flush(f.ctx, f.net, CoopBlock{}, 0); });
    assert(!f.error && queues[rank].completed == 5 && waits == 2);
  }
}
void sameNode() {
  for (int test = 0; test < 7; ++test) {
    Fixture f;
    f.net._dc.intraSize = 2;
    f.win.limit = f.window.bytes = f.window.local.length = test == 2 ? 128 : 32;
    f.regions[1].length = test == 2 ? 32 : 128;
    f.run(17, [&](unsigned i) {
      if (test == 0 || test == 2 || test == 3) {
        size_t dst = test == 2 ? (i == 16 ? 24 : 0) : 64;
        f.put(f.win, f.win, 1, dst, test == 3 && i == 16 ? 24 : 0);
      } else if (test == 6) {
        // Only four bytes remain. GDA supports this width, unlike Proxy.
        Adapter::putValue(f.ctx, f.net, f.team, 1, f.win, 124, uint32_t{42},
                          flagcxDevNet_SignalInc{0}, CoopBlock{},
                          flagcxDevNet_None{}, 0, 0);
      } else {
        size_t off = test == 1 ? 64 : test == 4 ? 120 : 121;
        Adapter::putValue(f.ctx, f.net, f.team, 1, f.win, off, uint64_t{42},
                          flagcxDevNet_SignalInc{0}, CoopBlock{},
                          flagcxDevNet_None{}, 0, 0);
      }
    });
    if (test == 0) {
      assert(!f.error && queues[1].writes == 17 && queues[1].signals == 17);
    } else if (test == 1 || test == 4 || test == 6) {
      assert(!f.error && queues[1].inlines == 1 && queues[1].signals == 1);
    } else {
      assert(f.error == XPU_NETIO_INVALID_ARGUMENT && !queues[1].posted);
    }
  }
}
void errors() {
  for (uint64_t offset : {uint64_t{4090}, UINT64_MAX}) {
    Fixture f;
    f.run(17, [&](unsigned) {
      Adapter::putValue(f.ctx, f.net, f.team, 1, f.win, offset, uint64_t{42},
                        flagcxDevNet_SignalInc{0}, CoopBlock{},
                        flagcxDevNet_None{}, 0, 0);
    });
    assert(f.error == XPU_NETIO_INVALID_ARGUMENT && queues[1].posted == 0);
  }
  {
    Fixture f;
    // FlagCX's logical Window may be smaller than the SDK's registered MR.
    f.window.bytes = 8;
    f.run(17, [&](unsigned) { f.put(f.win, f.win); });
    assert(f.error == XPU_NETIO_INVALID_ARGUMENT && queues[1].posted == 0);
  }
  for (auto status : {XPU_NETIO_TIMEOUT, XPU_NETIO_PROVIDER_ERROR}) {
    Fixture f;
    f.run(17, [&](unsigned) { f.put(f.win, f.win, 0); });
    waitStatus = status;
    f.run(17, [&](unsigned) { Adapter::flush(f.ctx, f.net, CoopBlock{}, 0); });
    assert(f.error == status && queues[0].completed == 0);
  }
  Fixture f;
  postStatus = XPU_NETIO_PROVIDER_ERROR;
  f.run(17, [&](unsigned) { f.put(f.win, f.win); });
  assert(f.error == XPU_NETIO_PROVIDER_ERROR && queues[1].signals == 0);
}
void stalledFlush(bool abort) {
  Fixture f;
  f.state.abortFlag = &f.abort;
  f.state.timeoutNs = 3;
  f.put<CoopThread>(f.win, f.win, 0);
  stallCompletion = true;
  abortAfterPoll = abort;
  std::thread aborter;
  if (abort) {
    aborter = std::thread([&] {
      std::unique_lock<std::mutex> lock(pendingMutex);
      pendingChanged.wait(lock, [] { return pendingPolls != 0; });
      __atomic_store_n(&f.abort, 1u, __ATOMIC_RELEASE);
      pendingChanged.notify_one();
    });
  }
  f.run(17, [&](unsigned) { Adapter::flush(f.ctx, f.net, CoopBlock{}, 0); });
  if (abort) aborter.join();
  assert(f.error == (abort ? XPU_NETIO_ABORTED : XPU_NETIO_TIMEOUT));
  assert(pendingPolls == (abort ? 1 : f.state.timeoutNs));
  assert(waits == 1 && queues[0].completed == 0);
}
int main(int argc, char **argv) {
  assert(argc == 2);
  if (!std::strcmp(argv[1], "independent")) independent();
  else if (!std::strcmp(argv[1], "ir")) irPut();
  else if (!std::strcmp(argv[1], "same-address")) sameAddress();
  else if (!std::strcmp(argv[1], "invalid")) invalid();
  else if (!std::strcmp(argv[1], "batch")) batch();
  else if (!std::strcmp(argv[1], "unified")) unifiedPreflight();
  else if (!std::strcmp(argv[1], "scopes")) executionScopes();
  else if (!std::strcmp(argv[1], "self-flush")) selfFlush();
  else if (!std::strcmp(argv[1], "same-node")) sameNode();
  else if (!std::strcmp(argv[1], "errors")) errors();
  else if (!std::strcmp(argv[1], "abort-wait")) stalledFlush(true);
  else if (!std::strcmp(argv[1], "timeout-wait")) stalledFlush(false);
  else assert(false);
}
"""


@unittest.skipUnless(CXX, "C++ compiler required")
class GdaAdapterRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        directory = Path(cls.directory.name)
        header = (ROOT / "flagcx/adaptor/include/device_api/devnet/"
                  "nvidia_xpu_netio_gda.h").read_text()
        methods = header[header.index("  // Sharing describes all callers"):
                         header.index("  template <typename Coop, typename Desc>\n"
                                      "  FLAGCX_DEVICE_INLINE_FUNC static void\n"
                                      "  signal(")]
        start = header.index("  // bindDevMem accepts")
        methods += header[start:header.index("#if defined(__CUDACC__)", start)]
        ir_check = header.index("  FLAGCX_DEVICE_INLINE_FUNC static bool\n  validIrValueDestination")
        methods += header[ir_check:header.index("#endif", ir_check)]
        source = directory / "adapter.cpp"
        scalar = (ROOT / "bindings/ir/flagcx_device_scalar_ir_impl.h").read_text()
        start = scalar.index("// A non-Ex transfer has no mask")
        put = scalar[start:scalar.index("\n}", start) + 2] + "\n"
        start = scalar.index("template <typename RA", scalar.index("Category 12:"))
        put += scalar[start:scalar.rindex("/* ===", start, scalar.index("Category 13:"))]
        common = (ROOT / "flagcx/adaptor/include/device_api/comm_traits.h").read_text()
        start = common.index("flagcxValidRange(")
        bounds = "bool " + common[start:common.index("\n}", start) + 2]
        source.write_text(HARNESS.replace("// ACTUAL_RANGE", bounds)
                          .replace("// ACTUAL_ADAPTER_METHODS", methods)
                          .replace("// ACTUAL_IR_PUT", put))
        cls.binary = directory / "adapter"
        result = subprocess.run(
            [CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror",
             "-fsanitize=address,undefined", "-pthread", str(source),
             "-o", str(cls.binary)], capture_output=True, text=True)
        if result.returncode:
            raise AssertionError(result.stderr)

    def run_case(self, name):
        result = subprocess.run([str(self.binary), name], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_each_caller_posts_its_own_write_and_signal(self):
        self.run_case("independent")

    def test_ir_put_has_one_logical_request(self):
        self.run_case("ir")

    def test_erasure_and_same_address_batch_counts(self):
        self.run_case("same-address")

    def test_invalid_descriptors_and_actions_do_not_post(self):
        self.run_case("invalid")

    def test_independent_batch_and_invalid_lane_participation(self):
        self.run_case("batch")

    def test_unified_group_preflight(self):
        self.run_case("unified")

    def test_thread_and_warp_put_scopes(self):
        self.run_case("scopes")

    def test_self_put_inline_and_signal_are_drained(self):
        self.run_case("self-flush")

    def test_same_node_gda_uses_target_registration(self):
        self.run_case("same-node")

    def test_post_and_completion_errors(self):
        self.run_case("errors")

    def test_flush_observes_abort_raised_during_wait(self):
        self.run_case("abort-wait")

    def test_flush_times_out_if_completion_never_arrives(self):
        self.run_case("timeout-wait")


if __name__ == "__main__":
    unittest.main()
