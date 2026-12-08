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

#define FLAGCX_DEVICE_INLINE_DECORATOR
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
enum { XPU_NETIO_QUEUE_HINT_NONE, XPU_NETIO_ATOMIC_OPCODE_ADD };
enum { XPU_NETIO_INLINE_VALUE_CAPACITY = 16 };
enum xpu_netio_status_t { XPU_NETIO_SUCCESS, XPU_NETIO_INVALID_ARGUMENT,
                        XPU_NETIO_ABORTED, XPU_NETIO_TIMEOUT,
                        XPU_NETIO_PROVIDER_ERROR };
enum class xpu_netio_batch_scope { warp, block };
struct Region { uint64_t address = 1, length = 4096; };
struct DeviceContext { uint64_t sharing_bits = 0, max_transfer_bytes = 128; };
struct WaitControl { uint64_t timeout_ns = 0; const uint32_t *abort_flag = nullptr; };
struct xpu_netio_write_op_t {
  int peer = 0, queue_hint = 0;
  unsigned flags = 0;
  Region local, remote;
  uint64_t local_offset = 0, remote_offset = 0, bytes = 0;
  WaitControl wait;
};
struct xpu_netio_atomic_op_t {
  int peer = 0, queue_hint = 0, opcode = 0, operand_size = 0, fetch = 0;
  unsigned flags = 0;
  Region remote, result;
  uint64_t remote_offset = 0, operand = 0, result_offset = 0;
  WaitControl wait;
};
struct xpu_netio_inline_op_t {
  int peer = 0, queue_hint = 0;
  unsigned flags = 0, value_size = 0;
  Region remote;
  uint64_t remote_offset = 0;
  uint8_t value[XPU_NETIO_INLINE_VALUE_CAPACITY]{};
  WaitControl wait;
};
struct xpu_netio_flush_async_op_t {
  int peer = 0, queue_hint = 0;
  unsigned flags = 0;
  WaitControl wait;
};
struct xpu_netio_request_t { int peer = 0; uint64_t end = 0; };
using xpu_netio_request_wait_op_t = WaitControl;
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
};
struct flagcxDevNet_None {};
struct flagcxDevNet_SignalInc { int signal; };
struct flagcxDevNet_SignalAdd { int signal; uint64_t value; };
struct UnsupportedAction {};
struct Team { int nRanks = 2, rank = 0, stride = 1; };
struct Window { void *netDeviceHandle = nullptr; };
struct Net {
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
unsigned __activemask() { return group->count == 32 ? ~0u : (1u << group->count) - 1; }
struct CoopBlock {
  unsigned threadRank() const { return lane; }
  void sync() { group->all(true); }
};
struct CoopWarp : CoopBlock {};
struct TestApi { using CoopWarp = ::CoopWarp; using CoopBlock = ::CoopBlock; };
struct xpu_netio_device_platform {
  static bool warpAll(bool valid, unsigned) { return group->all(valid); }
  static bool blockAll(bool valid) { return group->all(valid); }
};
struct Queue {
  std::atomic<unsigned> posted{0}, completed{0}, writes{0}, signals{0}, inlines{0};
  std::atomic<uint64_t> signalValue{0};
} queues[2];
std::atomic<unsigned> waits{0};
xpu_netio_status_t postStatus = XPU_NETIO_SUCCESS, waitStatus = XPU_NETIO_SUCCESS;
template<class Coop>
xpu_netio_status_t xpu_netio_post_write_cooperative(
    const DeviceContext *ctx, const xpu_netio_write_op_t *op,
    xpu_netio_request_t *, Coop) {
  if (postStatus != XPU_NETIO_SUCCESS) return postStatus;
  if (op->bytes > ctx->max_transfer_bytes) return XPU_NETIO_INVALID_ARGUMENT;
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
  ++queues[op->peer].inlines;
  ++queues[op->peer].posted;
  return XPU_NETIO_SUCCESS;
}
template<xpu_netio_batch_scope Scope>
xpu_netio_status_t xpu_netio_post_write_batch(
    const DeviceContext *ctx, const xpu_netio_write_op_t *op,
    const xpu_netio_atomic_op_t *signal) {
  if (!group->all(op->bytes <= ctx->max_transfer_bytes))
    return XPU_NETIO_INVALID_ARGUMENT;
  xpu_netio_request_t request;
  auto status = xpu_netio_post_write_cooperative(ctx, op, &request, 0);
  if (status == XPU_NETIO_SUCCESS && signal)
    status = xpu_netio_post_atomic_cooperative(ctx, signal, &request, 0);
  return status;
}
xpu_netio_status_t xpu_netio_flush_async(
    const DeviceContext *, const xpu_netio_flush_async_op_t *op,
    xpu_netio_request_t *request) {
  request->peer = op->peer;
  request->end = queues[op->peer].posted;
  return XPU_NETIO_SUCCESS;
}
xpu_netio_status_t xpu_netio_request_wait(
    const DeviceContext *, xpu_netio_request_t *request,
    const xpu_netio_request_wait_op_t *) {
  ++waits;
  if (waitStatus == XPU_NETIO_SUCCESS)
    queues[request->peer].completed = request->end;
  return waitStatus;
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
    postStatus = waitStatus = XPU_NETIO_SUCCESS;
  }
  template<class F> void run(unsigned count, F call) {
    Group coop(count);
    std::vector<std::thread> threads;
    for (unsigned i = 0; i < count; ++i)
      threads.emplace_back([&, i] { group = &coop; lane = i; call(i); });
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
void collective() {
  for (unsigned n : {17u, 32u, 64u}) {
    Fixture f;
    f.run(n, [&](unsigned) { f.put(f.win, f.win); });
    assert(!f.error && queues[1].writes == 1 && queues[1].signals == 1);
    assert(queues[1].signalValue == 1 && waits == 0);
    f.run(n, [&](unsigned) { f.put(f.win, f.win); });
    assert(queues[1].writes == 2 && queues[1].signalValue == 2);
  }
  Fixture f;
  f.run(32, [&](unsigned) { f.put<CoopWarp>(f.win, f.win); });
  assert(!f.error && queues[1].writes == 1 && queues[1].signalValue == 1);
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
  for (int test = 0; test < 11; ++test) {
    Fixture f;
    if (test == 9) { f.abort = 1; f.state.abortFlag = &f.abort; }
    if (test == 10) f.error = XPU_NETIO_PROVIDER_ERROR;
    f.run(n, [&](unsigned i) {
      Window src = f.win, dst = f.win;
      auto badWindow = f.window;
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
      }
      Adapter::putBatch(f.ctx, f.net, f.team, peer, dst, offset, src, offset,
                        bytes, flagcxDevNet_SignalInc{signal}, Coop{});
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
void selfFlush() {
  for (unsigned rank : {0u, 1u}) {
    Fixture f;
    f.state.rank = f.net.rank = rank;
    f.team.rank = rank;
    f.run(32, [&](unsigned) {
      f.put(f.win, f.win, rank);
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
void errors() {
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
int main(int argc, char **argv) {
  assert(argc == 2);
  if (!std::strcmp(argv[1], "collective")) collective();
  else if (!std::strcmp(argv[1], "invalid")) invalid();
  else if (!std::strcmp(argv[1], "batch")) batch();
  else if (!std::strcmp(argv[1], "self-flush")) selfFlush();
  else if (!std::strcmp(argv[1], "errors")) errors();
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
        batch = header[header.index("  // Internal independent-request path"):
                       header.index("#endif\n\nprivate:")]
        methods = header[header.index("  // Sharing describes all callers"):
                         header.index("  template <typename Coop, typename Desc>\n"
                                      "  FLAGCX_DEVICE_INLINE_DECORATOR static void\n"
                                      "  signal(")]
        source = directory / "adapter.cpp"
        source.write_text(HARNESS.replace("// ACTUAL_ADAPTER_METHODS", batch + methods))
        cls.binary = directory / "adapter"
        subprocess.run([CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-fsanitize=address,undefined", "-pthread", str(source),
                        "-o", str(cls.binary)], check=True, capture_output=True,
                       text=True)

    def run_case(self, name):
        result = subprocess.run([str(self.binary), name], capture_output=True,
                                text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_collective_put_posts_once(self):
        self.run_case("collective")

    def test_invalid_descriptors_and_actions_do_not_post(self):
        self.run_case("invalid")

    def test_independent_batch_and_invalid_lane_participation(self):
        self.run_case("batch")

    def test_self_put_inline_and_signal_are_drained(self):
        self.run_case("self-flush")

    def test_post_and_completion_errors(self):
        self.run_case("errors")


if __name__ == "__main__":
    unittest.main()
