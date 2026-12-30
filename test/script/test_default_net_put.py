"""Exercise the real Proxy put implementation with independent thread callers."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")


HOST_PLATFORM = r"""
#include "flagcx.h"
#include "device_api/platform_traits.h"
#include "flagcx_kernel_core.h"
#include <cassert>
#include <cstring>
#include <initializer_list>
static int copies;
struct MusaPlatform {};
template<> struct PlatformTraits<MusaPlatform> : PlatformTraits<DefaultPlatform> {
  struct Intrin : PlatformTraits<DefaultPlatform>::Intrin {
    static void threadfenceSystem() {}
    static void threadfenceDevice() {}
    static void coopCopyBytes(void *dst, const void *src, size_t n, int, int) {
      ++copies;
      std::memcpy(dst, src, n);
    }
  };
};
#define USE_MUSA_ADAPTOR
#define __device__
#define __global__
#include "device_api/comm_traits.h"
// Model the GDA Window layout without requiring a CUDA SDK.
#include "device_api/devnet/default_net_gda_policy.h"
template<> struct DefaultNetProviderPolicy<MusaPlatform> : DefaultNetGdaPolicy {};
template<> struct DefaultNetProvider<MusaPlatform> : DefaultNetProvider<DefaultPlatform> {
  static bool validDestination(const void *handle, int rank, uint32_t nranks,
                               size_t off, size_t bytes) {
    return rank >= 0 && unsigned(rank) < nranks && handle &&
        flagcxValidRange(off,bytes,static_cast<const size_t *>(handle)[rank]);
  }
};
#define FLAGCX_USE_XPU_NETIO
#undef FLAGCX_IR_EXTERN_C
#define FLAGCX_IR_EXTERN_C extern "C"
#undef FLAGCX_CHECK_DEVICE_CC
#define FLAGCX_CHECK_DEVICE_CC 1
#undef FLAGCX_DEVICE_TRAP
#define FLAGCX_DEVICE_TRAP() __builtin_unreachable()
#define FLAGCX_DEPRECATED(msg)
"""


@unittest.skipUnless(CXX, "C++ compiler required")
class DefaultNetPut(unittest.TestCase):
    def test_thread_callers_keep_their_requests_and_actions(self):
        source = (ROOT / "flagcx/adaptor/include/device_api/"
                  "default_comm_traits.h").read_text()
        start = source.rindex("    template <", 0,
                              source.index("    proxyPut("))
        method = source[start:source.index("    // ---- One-sided: get", start)]
        harness = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#define FLAGCX_DEVICE_INLINE_FUNC
using flagcxDeviceScope_t = int;
struct Team {};
struct Window { int getMrIndex() const { return 0; } };
struct None {};
struct Signal { unsigned value; bool fuse; };
struct Counter {};
struct Coop {
  unsigned lane;
  unsigned *syncs;
  unsigned threadRank() const { return lane; }
  void sync() const { ++*syncs; }
};
struct Net {
  mutable unsigned writes = 0, signals = 0, counters = 0, lastValue = 0;
  int teamRankToWorld(Team, int peer) const { return peer; }
  size_t toDataOffset(Window, size_t offset) const { return offset; }
  bool canFuseSignal(Signal a) const { return a.fuse; }
  bool canFuseSignal(None) const { return false; }
  bool isSignal(Signal) const { return true; }
  bool isSignal(None) const { return false; }
  unsigned getSignalIdx(Signal) const { return 0; }
  unsigned getSignalIdx(None) const { return 0; }
  unsigned getSignalValue(Signal a) const { return a.value; }
  unsigned getSignalValue(None) const { return 0; }
  bool isCounter(Counter) const { return true; }
  bool isCounter(None) const { return false; }
  unsigned getCounterIdx(Counter) const { return 0; }
  unsigned getCounterIdx(None) const { return 0; }
  void validateCompletionValue(unsigned) const {}
  template<class... T> void enqueueFifoPut(T...) const { ++writes; }
  void enqueueFifoPutSignal(size_t, size_t, size_t, unsigned, uint32_t value,
                            int, int, int) const {
    ++writes; ++signals; lastValue = value;
  }
  void enqueueFifoSignalAction(Signal a, int, int) const {
    ++signals; lastValue = a.value;
  }
  void enqueueFifoSignalAction(None, int, int) const { assert(false); }
  template<class... T> void enqueueFifoSignal(T...) const { ++counters; }
""" + method + r"""
};
int main() {
  for (unsigned lanes : {1u, 17u, 32u, 64u}) {
    Net net;
    unsigned syncs = 0;
    for (unsigned lane = 0; lane < lanes; ++lane) {
      Coop coop{0, &syncs};
      net.proxyPut(Team{}, 1, Window{}, lane * 16, Window{}, lane * 16,
                    16, Signal{1, true}, None{}, coop, None{}, 0, 0);
      net.proxyPut(Team{}, 1, Window{}, lane * 16, Window{}, lane * 16,
                    16, Signal{2, false}, Counter{}, coop, None{}, 0, 0);
      net.proxyPut(Team{}, 1, Window{}, lane * 16, Window{}, lane * 16,
                    16, None{}, None{}, coop, None{}, 0, 0);
    }
    assert(net.writes == lanes * 3 && net.signals == lanes * 2);
    assert(net.counters == lanes && net.lastValue == 2 && syncs == lanes * 6);
    Coop leader{0, &syncs};
    net.proxyPut(Team{}, 1, Window{}, 0, Window{}, 0, 0, Signal{1, true},
                 Counter{}, leader, None{}, 0, 0);
    net.proxyPut(Team{}, 1, Window{}, 0, Window{}, 0, 0, None{},
                 Counter{}, leader, None{}, 0, 0);
    assert(net.writes == lanes * 3 && net.signals == lanes * 2 + 1);
    assert(net.counters == lanes + 2 && syncs == lanes * 6 + 4);
  }
}
"""
        harness = harness.replace("#include <cstdint>",
                                  "#include <cstdint>\n#include <initializer_list>")
        with tempfile.TemporaryDirectory() as directory:
            cpp = Path(directory) / "proxy.cpp"
            binary = Path(directory) / "proxy"
            cpp.write_text(harness)
            result = subprocess.run(
                [CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                 "-fsanitize=address,undefined", str(cpp), "-o", str(binary)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([str(binary)], capture_output=True,
                                    text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_proxy_registration_requires_published_kernel_connections(self):
        backend = (ROOT / "flagcx/adaptor/device_api/default_dev_api_backend.cc").read_text()
        helper = backend[backend.index("static bool defaultProxyMrUsable"):
                         backend.index("static flagcxResult_t defaultDevApiMemCreate")]
        traits = (ROOT / "flagcx/adaptor/include/device_api/comm_traits.h").read_text()
        start = traits.index("flagcxValidRange(")
        bounds = traits[start:traits.index("\n}", start) + 2]
        harness = r"""
#include "onesided_types.h"
#include "flagcx_kernel_core.h"
#include <cassert>
struct flagcxNetMrInfo {};
struct Proxy { struct { int contextCount; } kernelState; };
struct flagcxHeteroComm {
  flagcxOneSideHandleInfo **oneSideHandles;
  int oneSideHandleCount, rank, nRanks;
  Proxy *proxyState;
};
bool """ + bounds + "\n" + helper + r"""
int main() {
  Proxy proxy{{2}};
  flagcxHeteroComm comm{nullptr, 0, 1, 2, &proxy};
  unsigned char data[64] = {};
  uintptr_t base = reinterpret_cast<uintptr_t>(data);
  auto usable = [&](size_t size) {
    return defaultProxyMrUsable(&comm, 1, base, data + 56, size);
  };
  assert(!usable(8));
  flagcxOneSideHandleInfo owner{}, mr{};
  flagcxOneSideHandleInfo *slots[129] = {&owner, &mr};
  void *peers[] = {data, data};
  void **send[] = {peers, peers, nullptr};
  owner.contextSendComms = send;
  owner.nContexts = 3;
  owner.nRanks = mr.nRanks = 2;
  comm.oneSideHandles = slots;
  comm.oneSideHandleCount = 2;
  uintptr_t bases[] = {0, base};
  size_t sizes[] = {128, sizeof(data)};
  flagcxNetMrInfo keys[2];
  mr.baseVas = bases;
  mr.regionSizes = sizes;
  mr.mrInfos = keys;
  mr.localMrHandle = data;
  assert(!usable(8)); // The RMA row does not count as a kernel connection.
  send[2] = peers;
  assert(usable(8) && !usable(9) && !usable(SIZE_MAX));
  assert(!defaultProxyMrUsable(&comm, 1, base + 1, data + 1, 8));
  assert(!defaultProxyMrUsable(&comm, 2, base, data, 8));
  slots[127] = slots[128] = &mr;
  comm.oneSideHandleCount = 129;
  assert(defaultProxyMrUsable(&comm, 127, base, data, 8));
  assert(!defaultProxyMrUsable(&comm, 128, base, data, 8));
  // Numeric addresses only. The registration extends beyond 4 GiB.
  if (sizeof(uintptr_t) > 4) {
    sizes[1] = SIZE_MAX - base;
    auto last = reinterpret_cast<void *>(base + UINT32_MAX);
    auto beyond = reinterpret_cast<void *>(base + UINT32_MAX + 1);
    assert(defaultProxyMrUsable(&comm, 127, base, last, 8));
    assert(!defaultProxyMrUsable(&comm, 127, base, beyond, 1));
    sizes[1] = sizeof(data);
  }
  owner.nContexts = 2;
  assert(!usable(8));
  owner.nContexts = 3;
  mr.localMrHandle = nullptr;
  assert(!usable(8));
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "registration"
            subprocess.run([CXX, "-std=c++11", "-x", "c++", "-",
                            "-DFLAGCX_DEVICE_COMPILE=1",
                            "-I", str(ROOT / "flagcx/include"),
                            "-I", str(ROOT / "flagcx/adaptor/include"),
                            "-I", str(ROOT / "flagcx/core/include"), "-o", str(exe)],
                           input=harness, text=True, check=True)
            subprocess.run([str(exe)], check=True)

    def test_unified_window_and_completion_preflight(self):
        # The MUSA rejection path returns to the caller, so the test can
        # observe data, notifications and provider submissions after rejection.
        harness = HOST_PLATFORM + r"""
#include "flagcx_device_wrapper_impl.h"
#include "device_ir.h"

// Instantiate the real Direct path against backends with no independent
// counter primitive. Signal-only writes may still use the peer mapping.
using M = CompletionMechanism;
template<M Signal, M Counter>
struct Backend {
  using Completion = PutCompletion<Signal, Counter>;
};
template<class B>
void checkBackendPut() {
  using Count = flagcxDirectActions<B, flagcxDevNet_CounterInc>;
  static_assert(Count::backendPut, "Put must own the local counter");
  static_assert(!flagcxDirectActions<B, flagcxDevNet_None>::backendPut,
                "a remote signal alone does not require a backend Put");
  B b;
  Count actions{b, flagcxTeam{}};
  // Instantiate the discarded path without requiring B::completeCounter.
  if (!Count::backendPut)
    applyPutActions(actions, 0, flagcxDevNet_None{}, flagcxDevNet_CounterInc{0});
}

int main() {
  checkBackendPut<Backend<M::Vendor, M::Vendor>>();
  checkBackendPut<Backend<M::SingleWriter, M::SingleWriter>>();
  static_assert(!flagcxDirectActions<Backend<M::Vendor, M::Atomic>,
      flagcxDevNet_CounterInc>::backendPut, "SHMEM with local atomics");
  static_assert(!flagcxDirectActions<flagcxDevNet,
      flagcxDevNet_CounterInc>::backendPut, "Default local counter");
  flagcxDevComm dc;
  auto &c = dc._commBase;
  c.rank = 5; c.nRanks = 8; c.intraSize = 4; c.intraRank = 1;
  {
    // A missing last peer must reject the whole arrival before any publication.
    auto local = dc;
    uint64_t epoch = 0, inboxes[4][4] = {};
    uint64_t *peers[] = {inboxes[0], inboxes[1], inboxes[2], nullptr};
    local._commBase.nBarriers = 1;
    local._commBase.epochBuffer = &epoch;
    local._commBase.barrierPeers = peers;
    auto arrive = [&] {
      flagcxDevBarrierArrive(&local, FLAGCX_TEAM_INTRA, 0, 0, FLAGCX_COOP_THREAD,
                             flagcxDeviceMemoryOrderRelease, flagcxDeviceScopeSystem);
    };
    arrive();
    assert(!inboxes[0][1] && !inboxes[2][1] && !epoch);
    peers[3] = inboxes[3];
    arrive();
    assert(inboxes[0][1] == 1 && inboxes[2][1] == 1 && inboxes[3][1] == 1);
    assert(!inboxes[1][1] && !epoch);
  }
  assert(flagcxTeamRankToWorld(dc, flagcxTeamInter(dc), 0) == 1);
  assert(flagcxTeamRankToWorld(dc, flagcxTeamIntra(dc), 2) == 6);
  c.teamRank = -1;
  assert(flagcxTeamRankToWorld(dc, flagcxTeamInter(dc), 0) == -1);
  assert(flagcxTeamRankToWorld(dc, flagcxTeamWorld(dc), 6) == 6);
  c.teamRank = 1;
  {
    // A bound Window can have either a direct mapping or only a GDA handle.
    flagcxDevMem mem{};
    auto &win = mem._winBase;
    win.intraSize = 4;
    win.viewSize = 32;
    size_t lengths[8] = {};
    lengths[6] = 128;
    win.netDeviceHandle = lengths;
    flagcxTransfer transfer{};
    using Route = flagcxTransferRoute;
    auto resolve = [&](size_t offset, size_t src, flagcxDeviceMemoryAccessIntent_t intent) {
      return flagcxResolveTransfer(transfer, dc, FLAGCX_TEAM_WORLD, 6, mem,
          offset, &mem, src, 16, intent, flagcxDeviceScopeSystem,
          flagcxDeviceMemoryOrderRelease);
    };
    const auto write = flagcxDeviceMemoryAccessIntentWriteOnly;
    assert(resolve(64, 0, write) == Route::Net);
    assert(resolve(64, 24, write) == Route::Reject);
    assert(resolve(64, 0, flagcxDeviceMemoryAccessIntentReadOnly) == Route::Reject);
    uint64_t slots[4][16] = {};
    void *peers[] = {slots[0], slots[1], slots[2], slots[3]};
    win.ipcBasePtrs = peers;
    DeviceAPI::SymPeerLayout limits[] = {{0,32}, {0,32}, {0,32}, {0,32}};
    win.symPeerLayouts = limits;
    win.intraRank = 1;
    assert(resolve(64, 0, write) == Route::Reject);
    assert(resolve(16, 0, write) == Route::Direct);
    win.mode = DeviceAPI::SYMMETRIC;
    win.flatBasePtr = slots;
    win.allocSize = sizeof(slots[0]);
    assert(resolve(64, 0, write) == Route::Reject);
    assert(resolve(16, 0, write) == Route::Direct);
    limits[2].userSize = 128;
    slots[1][0] = 37;
    for (auto mode : {DeviceAPI::ASYMMETRIC,DeviceAPI::SYMMETRIC}) {
      win.mode = mode;
      assert(resolve(64, 0, write) == Route::Direct);
      assert(transfer.remote == &slots[2][8]);
      assert(!flagcxGetIntraPointer(mem,64,2));
      assert(resolve(64, 24, write) == Route::Reject);
      assert(resolve(113, 0, write) == Route::Reject);
      slots[2][8] = 0;
      flagcxDevPut(&dc,&mem,64,&mem,0,16,FLAGCX_TEAM_WORLD,6,0,
                   FLAGCX_COOP_THREAD,flagcxDeviceScopeSystem,flagcxDeviceMemoryOrderRelaxed);
      assert(slots[2][8] == 37);
      slots[2][15] = 0;
      auto value = [&](size_t off) {
        flagcxDevPutValue(&dc,&mem,off,88,FLAGCX_TEAM_INTRA,2,0,
                         FLAGCX_COOP_THREAD,flagcxDeviceScopeSystem,flagcxDeviceMemoryOrderRelaxed);
      };
      value(121);
      assert(slots[2][15] == 0);
      value(120);
      assert(slots[2][15] == 88);
      lengths[6] = 32;
      assert(resolve(64, 0, write) == Route::Reject);
      lengths[6] = 128;
    }
    win.mode = DeviceAPI::ASYMMETRIC;
    win.ipcBasePtrs = nullptr;
    assert(resolve(64, 0, write) == Route::Net);
    copies = 0;
  }
  {
    flagcxDevComm reverse{};
    reverse._commBase.nRanks = 4;
    reverse._commBase.rank = 3;
    for (int i = 0; i < 4; ++i)
      assert(flagcxTeamRankToWorld(reverse, flagcxTeam(4,0,-1), i) == 3-i);
    assert(flagcxTeamRankToWorld(reverse,flagcxTeam(2,0,-2),1) == 1);
    assert(flagcxTeamRankToWorld(reverse,flagcxTeam(2,0,0),1) == -1);
    assert(flagcxTeamRankToWorld(reverse,flagcxTeam(2,-1,1),1) == -1);
    assert(flagcxTeamRankToWorld(reverse,flagcxTeam(3,0,INT32_MIN),2) == -1);
    assert(flagcxTeamRankToWorld(reverse,flagcxTeam(2,0,-1),2) == -1);
  }
  {
    unsigned char flat[4][96] = {}, multicast[96] = {};
    DeviceAPI::SymPeerLayout slots[] = {{0,64}, {8,64}, {16,64}, {0,64}};
    flagcxDevMem base{};
    auto &w = base._winBase;
    w.mode = DeviceAPI::SYMMETRIC;
    w.intraSize = 4; w.intraRank = 1;
    w.flatBasePtr = flat; w.allocSize = sizeof(flat[0]);
    w.symPeerLayouts = slots;
    w.viewSize = 64;
    // Multicast bindings share a user offset, but not necessarily a size.
    DeviceAPI::SymPeerLayout mcLimits[] = {{8,64},{8,64},{8,64},{8,64}};
    auto mc = base;
    auto &m = mc._winBase;
    m.symPeerLayouts = mcLimits;
    m.mcBasePtr = multicast + 8; // Already adjusted for the registration.
    for (int shortest : {0,2,3}) {
      mcLimits[shortest].userSize = 32;
      assert(flagcxGetMulticastPointer(mc,31,dc) == multicast + 39);
      assert(!flagcxGetMulticastPointer(mc,32,dc));
      assert(!flagcxGetMulticastPointer(mc,32,flagcxMulticastHandle{}));
      m.viewOffset = 40;
      m.viewSize = 8;
      assert(!flagcxGetMulticastPointer(mc,0,dc));
      assert(flagcxGetLocalPointer(mc,0) == flat[1]+48);
      assert(!flagcxGetIntraPointer(mc,0,shortest));
      m.viewOffset = 0;
      m.viewSize = 64;
      mcLimits[shortest].userSize = 64;
    }
    m.symPeerLayouts = nullptr; // Legacy flat window.
    assert(flagcxGetMulticastPointer(mc,63,dc) == multicast + 71);
    m.symPeerLayouts = mcLimits;
    auto mcView = mc;
    mcView._winBase.viewOffset = 32;
    mcView._winBase.viewSize = 8;
    flagcxSymPtr<unsigned char> mx(mc,0), my(mcView,0);
    auto view = base;
    view._winBase.viewOffset = 32;
    view._winBase.viewSize = 8;
    flagcxSymPtr<unsigned char> x(base, 0), y(view, 0), copy(view, 0);
    assert(x != y && y == copy);
    assert(y.localPtr() == x.localPtr() + 32 && y.localPtr() == flat[1] + 40);
    assert(y.peerPtr(flagcxTeamWorld(dc), 6) == flat[2] + 48);
    assert(y.intraPtr(2) == x.intraPtr(2) + 32);
    assert(my.multicastPtr(dc) == mx.multicastPtr(dc) + 32);
    *(my + 7).multicastPtr(dc) = 41;
    assert(multicast[47] == 41 && multicast[15] == 0);
    assert(!(my + 8).multicastPtr(dc) && !(y + 8).localPtr());
    assert(!(y + 8).peerPtr(flagcxTeamWorld(dc), 6));
    assert(view._winBase.validRange(8, 0, 2));
    assert(!view._winBase.validRange(1, 8, 2));
    assert(!view._winBase.validRange(8, 1, -1));
    // The surrounding VMM and IPC mappings both have ample space.
    // Only the subview can prevent access to the neighbouring bytes.
    unsigned char local[64] = {}, other[64] = {};
    void *peers[] = {nullptr,local,other,nullptr};
    auto ipcView = view;
    ipcView._winBase.mode = DeviceAPI::ASYMMETRIC;
    ipcView._winBase.ipcBasePtrs = peers;
    for (auto *v : {&view,&ipcView}) {
      auto *p = static_cast<unsigned char *>(flagcxGetIntraPointer(*v,0,2));
      p[8] = 33;
      assert(!flagcxGetIntraPointer(*v,8,2));
      flagcxDevPutValue(&dc,v,8,77,FLAGCX_TEAM_WORLD,6,0,FLAGCX_COOP_THREAD,
                        flagcxDeviceScopeDevice,flagcxDeviceMemoryOrderRelaxed);
      flagcxDevPut(&dc,v,8,v,0,8,FLAGCX_TEAM_WORLD,6,0,FLAGCX_COOP_THREAD,
                   flagcxDeviceScopeDevice,flagcxDeviceMemoryOrderRelaxed);
      assert(p[8] == 33 && copies == 0);
    }
    slots[2].userSize = 39;
    assert(!(y + 7).intraPtr(2));
    slots[2].userSize = 64;
    assert(!flagcxGetMulticastPointer(mcView, SIZE_MAX, dc));
    mcView._winBase.mcBasePtr = reinterpret_cast<void *>(UINTPTR_MAX - 31);
    assert(!flagcxGetMulticastPointer(mcView, 0, dc));
    mcView._winBase.mcBasePtr = nullptr;
    assert(!flagcxGetMulticastPointer(mcView, 0, dc));
  }
  uint64_t storage[4][4] = {}, signal = 0, counter = 0;
  uint64_t *signals[] = {nullptr, nullptr, &signal, nullptr};
  c.signalCount = dc._signalCount = c.counterCount = dc._counterCount = 1;
  c.signalPeerPtrs = signals; c.useP2pSignals = 1;
  uint64_t proxyCounter = 0;
  c.signalBuffer = &signal; c.counterBuffer = &proxyCounter;
  c.directCounterBuffer = &counter;
  c.contextCount = dc._contextCount = 1;
  flagcxDevNet net(dc, 0);
  flagcxDevMem mem{};
  auto &win = mem._winBase;
  win.intraSize = 4; win.intraRank = 1;
  win.mode = DeviceAPI::SYMMETRIC;
  win.flatBasePtr = storage; win.allocSize = sizeof(storage[0]);
  DeviceAPI::SymPeerLayout layout[] = {{0,8}, {8,8}, {16,8}, {0,8}};
  win.symPeerLayouts = layout;
  win.viewSize = 8;
  // A wrapped rank * stride would alias rank zero even with valid view bounds.
  assert(flagcxValidByteProduct(0, SIZE_MAX));
  assert(!flagcxValidByteProduct(0, 0));
  assert(flagcxValidByteProduct(2, SIZE_MAX / 2));
  assert(!flagcxValidByteProduct(2, SIZE_MAX / 2 + 1));
  auto wrapped = win;
  wrapped.allocSize = SIZE_MAX / 2 + 1;
  assert(wrapped.validRange(0, 1, 0));
  assert(!wrapped.validRange(0, 1, 2));
  assert(!wrapped.getIntraPointer(0, 2));
  auto &src = storage[1][1];
  auto &dst = storage[2][2];
  src = 7;
  assert(flagcxGetPeerPointerWithAccess(mem,0,flagcxTeamWorld(dc),6,
      flagcxDeviceMemoryAccessIntentWriteOnly) == &dst);
  assert(flagcxGetIntraPointerWithAccess(mem,0,2,
      flagcxDeviceMemoryAccessIntentReadOnly) == &dst);
  assert(!flagcxGetIntraPointerWithAccess(mem,0,2,
      static_cast<flagcxDeviceMemoryAccessIntent_t>(3)));
  for (auto legacy : {flagcxDevPeerAccessReadOnly,flagcxDevPeerAccessWriteOnly,
                      flagcxDevPeerAccessReadWrite,static_cast<flagcxDevPeerAccess_t>(3)}) {
    void *expected = int(legacy) == 3 ? nullptr : &dst;
    assert(flagcxGetPeerPointerWithAccess(mem,0,flagcxTeamWorld(dc),6,legacy) == expected);
    assert(flagcxGetIntraPointerWithAccess(mem,0,2,legacy) == expected);
    assert(flagcxGetPeerPointerWithAccess(mem,0,2,legacy) == expected);
  }
  assert(!flagcxGetPeerPointer(mem,0,flagcxTeamWorld(dc),8));
  assert(!flagcxGetIntraPointer(mem,SIZE_MAX,2));
  assert(!flagcxGetIntraPointer(mem,0,-1));
#define PARAMS FLAGCX_TEAM_WORLD,6,7,FLAGCX_COOP_THREAD,flagcxDeviceScopeSystem,flagcxDeviceMemoryOrderAcqRel
#define PUT &dc,&mem,0,&mem,0,8,PARAMS
  flagcxDevPut(PUT);
  assert(dst == 7 && copies == 1);
  dst = 13;
  flagcxDevGet(PUT);
  assert(src == 13 && copies == 2);
  flagcxDevPutValue(&dc,&mem,0,42,PARAMS);
  assert(dst == 42);
  // Missing context or action resources must reject before payload stores.
  flagcxDevPut_RSigInc(PUT,0);
  flagcxDevPutValue_RSigInc(&dc,&mem,0,33,PARAMS,0);
  dc._netContexts = &net;
  // A reserved barrier slot exists physically, but user Signal operations
  // must reject it before touching the proxy or the direct signal array.
  uint64_t slots[] = {0, 77};
  signals[2] = slots;
  net._dc.signalCount = 2;
  net._dc.signalBuffer = slots;
  for (auto id : {1u, UINT32_MAX}) {
    flagcxDevSignalInc(&dc,FLAGCX_TEAM_INTRA,2,id,0,FLAGCX_COOP_THREAD,
                       flagcxDeviceScopeSystem);
    flagcxDevSignalAdd(&dc,FLAGCX_TEAM_INTRA,2,id,5,0,FLAGCX_COOP_THREAD,
                       flagcxDeviceScopeSystem);
    flagcxDevWaitSignal(&dc,id,1,64,0,FLAGCX_COOP_THREAD,flagcxDeviceMemoryOrderAcquire);
    assert(!flagcxDevReadSignal(&dc,id,64,0,flagcxDeviceMemoryOrderAcquire));
  }
  assert(!slots[0] && slots[1] == 77);
  signals[2] = &signal;
  net = flagcxDevNet(dc, 0);
  flagcxDevPut_RSigAdd_LCtrInc(PUT,0,3,1);
  flagcxDevPut_RSigInc_LCtrInc(PUT,1,0);
  signals[2] = nullptr;
  flagcxDevPut_RSigInc(PUT,0);
  // An IPC mapping alone is insufficient. A misaligned word or a failed
  // atomic agreement must reject before copying when no Net route exists.
  signals[2] = reinterpret_cast<uint64_t *>(reinterpret_cast<char *>(&signal) + 1);
  flagcxDevPut_RSigInc(PUT,0);
  signals[2] = &signal;
  net._dc.useP2pSignals = 0;
  flagcxDevPut_RSigInc(PUT,0);
  net._dc.useP2pSignals = 1;
  c.directCounterBuffer = reinterpret_cast<uint64_t *>(reinterpret_cast<char *>(&counter) + 1);
  flagcxDevPut_LCtrInc(PUT,0);
  c.directCounterBuffer = &counter;
  net._dc.directCounterBuffer = nullptr;
  flagcxDevPut_RSigInc_LCtrInc(PUT,0,0);
  net._dc.directCounterBuffer = &counter;
  assert(dst == 42 && copies == 2 && !counter && !signal);
  flagcxDevPut_RSigInc(PUT,0);
  flagcxDevPut_RSigAdd(PUT,0,3);
  flagcxDevPut_LCtrInc(PUT,0);
  flagcxDevPut_RSigInc_LCtrInc(PUT,0,0);
  flagcxDevPut_RSigAdd_LCtrInc(PUT,0,5,0);
  assert(dst == 13 && copies == 7 && counter == 3 && signal == 10);
  flagcxDevPutValue_RSigInc(&dc,&mem,0,44,PARAMS,0);
  flagcxDevPutValue_RSigAdd(&dc,&mem,0,45,PARAMS,0,2);
  assert(dst == 45 && signal == 13);
  flagcxDevPut_RSigInc(&dc,&mem,8,&mem,8,0,PARAMS,0);
  assert(signal == 14 && copies == 7);
  flagcxDevPut(&dc,&mem,1,&mem,0,8,PARAMS);
  flagcxDevGet(&dc,&mem,0,&mem,1,8,PARAMS);
  flagcxDevPut(&dc,&mem,0,&mem,SIZE_MAX,8,PARAMS);
  flagcxDevPutValue(&dc,&mem,1,100,PARAMS);
  flagcxDevPut(&dc,&mem,0,&mem,0,8,static_cast<flagcxDevTeamKind_t>(3),2,0,
               FLAGCX_COOP_THREAD,flagcxDeviceScopeDevice,flagcxDeviceMemoryOrderRelaxed);
  layout[2].userOffset = 15;
  flagcxDevPutValue(&dc,&mem,0,100,PARAMS);
  layout[2].userOffset = 16;
  assert(dst == 45 && src == 13 && copies == 7 && !storage[2][1] && !storage[2][3]);
  // INTRA peer 2 and WORLD peer 6 both address local slot 2.
#define INTRA FLAGCX_TEAM_INTRA,2,0,FLAGCX_COOP_THREAD,flagcxDeviceScopeSystem,flagcxDeviceMemoryOrderAcqRel
  assert(flagcxGetPeerPointer(mem,0,flagcxTeamIntra(dc),2) == &dst);
  assert(flagcxGetPeerPointer(mem,0,flagcxTeam(4,2,-1),1) == &dst);
  assert(!flagcxGetPeerPointer(mem,0,flagcxTeamInter(dc),0));
  flagcxDevPut(&dc,&mem,0,&mem,0,8,INTRA);
  assert(dst == 13);
  flagcxDevPutValue(&dc,&mem,0,45,INTRA);
  flagcxDevGet(&dc,&mem,0,&mem,0,8,INTRA);
  flagcxDevSignalInc(&dc,FLAGCX_TEAM_INTRA,2,0,0,FLAGCX_COOP_THREAD,
                     flagcxDeviceScopeSystem);
  assert(dst == 45 && src == 45 && copies == 9 && signal == 15);
  // No direct mapping. Check missing descriptors, MR, capability, and
  // one submission per legitimate operation with the actual Proxy FIFO.
  uint64_t fifo[flagcxFifoIdxData + 3 * 8] = {};
  fifo[flagcxFifoIdxCapacity] = 8;
  c.fifoBuffers[0] = fifo; c.netOneSidedReady = 1;
  net = flagcxDevNet(dc, 0);
  win.mode = DeviceAPI::ASYMMETRIC;
  win.ipcBasePtrs = nullptr;
  win.rawPtr = &src;
  win.mrBase = reinterpret_cast<uintptr_t>(&src);
  win.mrIndex = -1;
  mem._rawPtr = &src;
  assert(flagcxGetLocalPointer(mem,7) == reinterpret_cast<char *>(&src) + 7);
  assert(!flagcxGetLocalPointer(mem,8));
  flagcxDevPut(PUT);
  win.mrIndex = 0;
  dc._netContexts = nullptr;
  flagcxDevGet(PUT);
  flagcxDevPutValue(&dc,&mem,0,7,PARAMS);
  dc._netContexts = &net;
  {
    // Both allocations have space, but WORLD 6 registered only eight bytes.
    struct Storage { uint64_t guard, data[8]; };
    Storage a{3, {7, 11}}, b{5, {13, 17}};
    auto &local = a.data;
    auto &peer = b.data;
    void *peers[] = {nullptr, local, peer, nullptr};
    DeviceAPI::SymPeerLayout limits[] = {{0,0}, {0,64}, {0,8}, {0,0}};
    flagcxDevMem buf = mem;
    auto &w = buf._winBase;
    w.ipcBasePtrs = peers;
    w.symPeerLayouts = limits;
    buf._rawPtr = w.rawPtr = local;
    w.mrBase = reinterpret_cast<uintptr_t>(local);
    w.viewSize = sizeof(local);
    assert(w.validRange(0,8,2) && !w.validRange(0,9,2));
    assert(w.validRange(8,0,2) && !w.validRange(9,0,2));
    assert(!flagcxGetIntraPointer(buf,8,2));
    assert(flagcxGetIntraPointer(buf,8,1) == local + 1);
    flagcxDevPut(&dc,&buf,0,&buf,0,8,PARAMS);
    assert(peer[0] == 7 && peer[1] == 17);
    peer[0] = 19;
    flagcxDevGet(&dc,&buf,0,&buf,0,8,PARAMS);
    assert(local[0] == 19 && local[1] == 11);
    local[0] = 23;
    for (size_t n : {9u,16u}) {
      flagcxDevPut_RSigInc_LCtrInc(&dc,&buf,0,&buf,0,n,PARAMS,0,0);
      flagcxDevGet(&dc,&buf,0,&buf,0,n,PARAMS);
    }
    flagcxDevPutValue_RSigInc(&dc,&buf,8,31,PARAMS,0);
    net.put(flagcxTeamWorld(dc),6,buf,0,buf,0,16);
    net.get(flagcxTeamWorld(dc),6,buf,0,buf,0,16);
    w.viewOffset = 4;
    w.viewSize -= 4;
    assert(w.validRange(0,4,2) && !w.validRange(0,5,2));
    assert(flagcxGetIntraPointer(buf,3,2) == reinterpret_cast<char *>(peer)+7);
    assert(!flagcxGetIntraPointer(buf,4,2));
    assert(!w.validRange(SIZE_MAX,1,2));
    flagcxDevPutValue_RSigInc(&dc,&buf,0,37,PARAMS,0);
    assert(a.guard == 3 && b.guard == 5);
    assert(peer[0] == 19 && peer[1] == 17 && local[0] == 23 && local[1] == 11);
    assert(signal == 15 && counter == 3 && !fifo[flagcxFifoIdxProduced]);
    assert(copies == 11);
    w.symPeerLayouts = nullptr;
    assert(!w.validRange(0,1,2) && !flagcxGetIntraPointer(buf,0,2));
  }
  // An overflowing IPC address must not fall through to a ready Proxy.
  void *ipc[4] = {nullptr, &src, reinterpret_cast<void *>(UINTPTR_MAX - 3), nullptr};
  DeviceAPI::SymPeerLayout ipcBounds[] = {{0,0}, {0,8}, {0,8}, {0,0}};
  win.ipcBasePtrs = ipc;
  win.symPeerLayouts = ipcBounds;
  flagcxDevPut(PUT);
  flagcxDevGet(PUT);
  win.ipcBasePtrs = nullptr;
  win.symPeerLayouts = nullptr;
  flagcxDevPutValue(&dc,&mem,0,7,PARAMS);
  assert(!fifo[flagcxFifoIdxProduced]);
  flagcxDevPut(PUT);
  flagcxDevGet(PUT);
  c.netPutValueReady = 1;
  net = flagcxDevNet(dc, 0);
  flagcxDevPutValue(&dc,&mem,0,7,PARAMS);
  assert(fifo[flagcxFifoIdxProduced] == 3 && copies == 11 && dst == 45);
  // INTER peer 0 on rank 5 must submit every command to WORLD rank 1.
#define INTER FLAGCX_TEAM_INTER,0,0,FLAGCX_COOP_THREAD,flagcxDeviceScopeSystem,flagcxDeviceMemoryOrderAcqRel
  c.netSignalReady = 1;
  net = flagcxDevNet(dc, 0);
  {
    uint64_t entries[flagcxFifoIdxData + 3 * 16] = {};
    entries[flagcxFifoIdxCapacity] = 16;
    auto &produced = entries[flagcxFifoIdxProduced];
    auto check = [&](unsigned i, flagcxDevicePrim prim, unsigned type) {
      assert(i < produced);
      auto control = entries[flagcxFifoIdxData + 3*i + 2];
      assert(((control >> flagcxDeviceTriggerOffPrim) &
              flagcxTriggerMask(flagcxDeviceTriggerBitsPrim)) == prim);
      if (prim == flagcxDevicePrimSignal)
        assert(((control >> flagcxDeviceTriggerOffBufferType) &
                flagcxTriggerMask(flagcxDeviceTriggerBitsBufferType)) == type);
    };
    // Cache the Net before data registration, with only a local counter.
    auto saved = c;
    c.fifoBuffers[0] = entries;
    c.netOneSidedReady = c.netSignalReady = c.netPutValueReady = 0;
    c.signalCount = dc._signalCount = 0;
    c.signalBuffer = nullptr;
    net = flagcxDevNet(dc, 0);
    flagcxDevPut(&dc,&mem,0,&mem,0,8,INTER);
    assert(produced == 1);
    check(0, flagcxDevicePrimPut, 0);
    flagcxDevPut_LCtrInc(&dc,&mem,0,&mem,0,8,INTER,0);
    assert(produced == 3);
    check(1, flagcxDevicePrimPut, 0);
    check(2, flagcxDevicePrimSignal, 1);
    flagcxDevPut_LCtrInc(&dc,&mem,8,&mem,8,0,INTER,0);
    assert(produced == 4);
    check(3, flagcxDevicePrimSignal, 1);
    flagcxDevPut_LCtrInc(&dc,&mem,0,&mem,0,8,INTER,1);
    flagcxDevPut_RSigInc(&dc,&mem,0,&mem,0,8,INTER,0);
    flagcxDevPut_RSigInc_LCtrInc(&dc,&mem,0,&mem,0,8,INTER,0,0);
    flagcxDevPutValue(&dc,&mem,0,7,INTER);
    auto unregistered = mem;
    unregistered._winBase.mrIndex = -1;
    flagcxDevPut_LCtrInc(&dc,&unregistered,0,&mem,0,8,INTER,0);
    c.counterBuffer = nullptr;
    net = flagcxDevNet(dc, 0);
    flagcxDevPut_LCtrInc(&dc,&mem,0,&mem,0,8,INTER,0);
    assert(produced == 4);

    c = saved;
    dc._signalCount = c.signalCount;
    c.fifoBuffers[0] = entries;
    net = flagcxDevNet(dc, 0);
#if SIZE_MAX > UINT32_MAX
    // Only metadata and FIFO entries are accessed, never the 4 GiB payload.
    const size_t end = size_t(UINT32_MAX) + 1;
    auto big = mem;
    auto &w = big._winBase;
    w.viewSize = end;
    flagcxDevPut(&dc,&big,end,&big,end,0,INTER);
    flagcxDevGet(&dc,&big,end,&big,end,0,INTER);
    assert(net.validProxyWindow(w,end,0,1) && produced == 4);
    flagcxDevPut_RSigInc(&dc,&big,end,&big,0,0,INTER,0);
    flagcxDevPut_LCtrInc(&dc,&big,0,&big,end,0,INTER,0);
    flagcxDevPut_RSigInc_LCtrInc(&dc,&big,end,&big,end,0,INTER,0,0);
    assert(produced == 8);
    check(4, flagcxDevicePrimSignal, 0);
    check(5, flagcxDevicePrimSignal, 1);
    check(6, flagcxDevicePrimSignal, 0);
    check(7, flagcxDevicePrimSignal, 1);
    flagcxDevPut_RSigInc(&dc,&big,end+1,&big,0,0,INTER,0);
    w.viewSize = end + 1;
    flagcxDevPut(&dc,&big,end,&big,0,1,INTER);
    size_t limits[] = {end,end-1,end,end,end,end,end,end};
    w.mrPeerCount = 8;
    w.mrPeerLimits = limits;
    flagcxDevPut_RSigInc(&dc,&big,end,&big,0,0,INTER,0);
    assert(produced == 8);
    limits[1] = end;
    flagcxDevPut(&dc,&big,end-1,&big,0,1,INTER);
    assert(produced == 9);
    check(8, flagcxDevicePrimPut, 0);
    w.mrIndex = 128;
    assert(!net.validProxyWindow(w,end,0,1));
#endif
    c = saved;
    net = flagcxDevNet(dc, 0);
  }
  {
    // INTER 0 maps to WORLD 1. A short registration there must not
    // restrict transfers to WORLD 2 or affect the local operand on rank 5.
    auto remote = mem;
    auto local = mem;
    unsigned char data[64] = {};
    size_t limits[] = {64,8,64,64,64,64,64,64};
    auto &r = remote._winBase;
    auto &l = local._winBase;
    r.mrBase = l.mrBase = uintptr_t(data);
    r.rawPtr = l.rawPtr = data;
    r.viewSize = l.viewSize = sizeof(data);
    r.mrPeerLimits = l.mrPeerLimits = limits;
    r.mrPeerCount = l.mrPeerCount = 8;
    uint64_t entries[flagcxFifoIdxData + 3 * 8] = {};
    entries[flagcxFifoIdxCapacity] = 8;
    c.fifoBuffers[0] = entries;
    net = flagcxDevNet(dc, 0);
    flagcxDevPut_RSigInc_LCtrInc(&dc,&remote,0,&local,0,16,INTER,0,0);
    flagcxDevGet(&dc,&remote,0,&local,0,16,INTER);
    flagcxDevPutValue_RSigInc(&dc,&remote,1,7,INTER,0);
    flagcxDevPut(&dc,&remote,1,&local,0,8,INTER);
    flagcxDevGet(&dc,&remote,1,&local,0,8,INTER);
    limits[5] = 8;
    net.put(flagcxTeamWorld(dc),2,remote,0,local,1,8);
    net.get(flagcxTeamWorld(dc),2,remote,0,local,1,8);
    limits[5] = 64;
    assert(entries[flagcxFifoIdxProduced] == 0);
    assert(net.validProxyWindow(r,8,0,1));
    assert(!net.validProxyWindow(r,9,0,1));
    assert(!net.validProxyWindow(r,0,1,8));
    assert(!net.validProxyWindow(r,0,1,-1));
    r.mrPeerLimits = nullptr;
    assert(!net.validProxyWindow(r,0,1,1));
    r.mrPeerLimits = limits;
    // The local operand is allowed beyond WORLD 1's eight-byte limit.
    flagcxDevPut(&dc,&remote,0,&local,16,8,INTER);
    flagcxDevGet(&dc,&remote,0,&local,16,8,INTER);
    flagcxDevPutValue(&dc,&remote,0,7,INTER);
    assert(entries[flagcxFifoIdxProduced] == 3);
    net.put(flagcxTeamWorld(dc),2,remote,0,local,0,16);
    net.get(flagcxTeamWorld(dc),2,remote,0,local,0,16);
    assert(entries[flagcxFifoIdxProduced] == 5);
    r.rawPtr = data + 4;
    r.viewSize -= 4;
    flagcxDevPut(&dc,&remote,0,&local,0,5,INTER);
    flagcxDevGet(&dc,&remote,0,&local,0,5,INTER);
    flagcxDevPutValue(&dc,&remote,0,7,INTER);
    assert(entries[flagcxFifoIdxProduced] == 5);
    flagcxDevPut(&dc,&remote,0,&local,0,4,INTER);
    flagcxDevGet(&dc,&remote,0,&local,0,4,INTER);
    assert(entries[flagcxFifoIdxProduced] == 7);
    flagcxDevPut_RSigInc(&dc,&remote,5,&local,0,0,INTER,0);
    assert(entries[flagcxFifoIdxProduced] == 7);
    flagcxDevPut_RSigInc(&dc,&remote,4,&local,0,0,INTER,0);
    assert(entries[flagcxFifoIdxProduced] == 8);
    auto control = entries[flagcxFifoIdxData + 3*7 + 2];
    assert(((control >> flagcxDeviceTriggerOffPrim) & 15) == flagcxDevicePrimSignal);
    assert(((control >> flagcxDeviceTriggerOffPeerRank) &
            flagcxTriggerMask(flagcxDeviceTriggerBitsPeerRank)) == 1);
    c.fifoBuffers[0] = fifo;
    net = flagcxDevNet(dc, 0);
  }
  for (size_t off : {0u, 8u}) {
    flagcxDevPut(&dc,&mem,off,&mem,off,0,INTER);
    flagcxDevGet(&dc,&mem,off,&mem,off,0,INTER);
  }
  flagcxDevPut_RSigInc_LCtrInc(&dc,&mem,9,&mem,0,0,INTER,0,0);
  assert(fifo[flagcxFifoIdxProduced] == 3);
  flagcxDevPut_RSigInc(&dc,&mem,8,&mem,0,8,INTER,0);
  flagcxDevGet(&dc,&mem,0,&mem,8,8,INTER);
  flagcxDevPutValue_RSigInc(&dc,&mem,1,11,INTER,0);
  assert(fifo[flagcxFifoIdxProduced] == 3);
  flagcxDevPut(&dc,&mem,0,&mem,0,8,INTER);
  flagcxDevGet(&dc,&mem,0,&mem,0,8,INTER);
  flagcxDevPutValue(&dc,&mem,0,7,INTER);
  flagcxDevSignalInc(&dc,FLAGCX_TEAM_INTER,0,0,0,FLAGCX_COOP_THREAD,
                     flagcxDeviceScopeSystem);
  assert(fifo[flagcxFifoIdxProduced] == 7 && signal == 15);
  for (int i = 0; i < 7; ++i) {
    auto control = fifo[flagcxFifoIdxData + 3*i + 2];
    auto peer = (control >> flagcxDeviceTriggerOffPeerRank) &
                flagcxTriggerMask(flagcxDeviceTriggerBitsPeerRank);
    assert(peer == (i < 3 ? 6 : 1));
  }
  c.teamRank = -1;
  net = flagcxDevNet(dc, 0);
  flagcxDevPut(&dc,&mem,0,&mem,0,8,INTER);
  flagcxDevSignalInc(&dc,FLAGCX_TEAM_INTER,0,0,0,FLAGCX_COOP_THREAD,
                     flagcxDeviceScopeSystem);
  assert(fifo[flagcxFifoIdxProduced] == 7);
  // A negative stride also translates through the real Proxy dispatch.
  net.put(flagcxTeam(4,0,-1), 2, mem, 0, mem, 0, 8);
  assert(fifo[flagcxFifoIdxProduced] == 8);
  auto last = fifo[flagcxFifoIdxData + 3*7 + 2];
  assert(((last >> flagcxDeviceTriggerOffPeerRank) &
          flagcxTriggerMask(flagcxDeviceTriggerBitsPeerRank)) == 3);

  {
    auto boundary = win;
    boundary.mrBase = 4096;
    boundary.rawPtr = reinterpret_cast<void *>(boundary.mrBase + UINT32_MAX);
    boundary.mrIndex = 127;
    assert(net.validProxyWindow(boundary,0,1,5));
    assert(!net.validProxyWindow(boundary,1,1,5));
    boundary.mrIndex = 128;
    assert(!net.validProxyWindow(boundary,0,1,5));
  }
  // Exercise both IR families with the real Default Proxy FIFO.
  for (int mapping : {0,1,2}) {
    uint64_t entries[flagcxFifoIdxData + 3*4] = {};
    entries[flagcxFifoIdxCapacity] = 4;
    c.fifoBuffers[0] = entries;
    flagcxDevNet transport(dc, 0);
    flagcxDevMem buf{};
    auto &w = buf._winBase;
    w.intraRank = 1;
    w.intraSize = 4;
    w.viewSize = 8;
    w.rawPtr = &storage[1][1];
    void *peers[] = {nullptr, storage[1], nullptr, nullptr};
    DeviceAPI::SymPeerLayout limits[] = {{0,0},{0,16},{0,0},{0,0}};
    if (mapping) {
      w.viewOffset = 8;
      w.symPeerLayouts = limits;
      if (mapping == 1) w.ipcBasePtrs = peers;
      else {
        w.mode = DeviceAPI::SYMMETRIC;
        w.flatBasePtr = storage;
        w.allocSize = sizeof(storage[0]);
      }
    }
    flagcxCoopAny thread = flagcxCoopThread{};
    entries[flagcxFifoIdxTerminalStatus] = flagcxRemoteError;
    entries[flagcxFifoIdxProducerState] =
        flagcxFifoProducerClosedMask<DeviceAPI::CompletionWord>();
    assert(flagcxDevNetSendS(&transport,FLAGCX_COOP_THREAD,&buf,0,1,flagcxUint8,6)
           == flagcxRemoteError);
    assert(flagcxDevNetRecv(&transport,&thread,&buf,0,1,flagcxUint8,6)
           == flagcxRemoteError);
    assert(flagcxDevNetWaitS(&transport,FLAGCX_COOP_THREAD) == flagcxRemoteError);
    assert(flagcxDevNetTerm(&transport,&thread) == flagcxRemoteError);
    assert(!entries[flagcxFifoIdxProduced]);
    entries[flagcxFifoIdxTerminalStatus] = 0;
    entries[flagcxFifoIdxProducerState] = 0;
    for (bool send : {false,true}) {
      auto post = [&](size_t off, size_t count, flagcxDataType_t type, int peer = 6) {
        return send ? flagcxDevNetSendS(&transport, FLAGCX_COOP_THREAD, &buf,
                                        off, count, type, peer)
                    : flagcxDevNetRecv(&transport, &thread, &buf,
                                       off, count, type, peer);
      };
      auto before = entries[flagcxFifoIdxProduced];
      auto *slot = entries + flagcxFifoIdxData + before*3;
      assert(post(8,1,flagcxUint8) == flagcxInvalidArgument);
      assert(post(5,1,flagcxInt32) == flagcxInvalidArgument);
      assert(post(9,0,flagcxInt32) == flagcxInvalidArgument);
      assert(post(0,1,flagcxNumTypes) == flagcxInvalidArgument);
      assert(post(0,SIZE_MAX,flagcxInt64) == flagcxInvalidArgument);
      assert(post(0,1,flagcxUint8,8) == flagcxInvalidArgument);
      if (mapping) {
        limits[1].userSize = 15;
        assert(post(4,1,flagcxInt32) == flagcxInvalidArgument);
        limits[1].userSize = 16;
      } else {
        w.rawPtr = nullptr;
        assert(post(0,1,flagcxInt32) == flagcxInvalidUsage);
        w.rawPtr = &storage[1][1];
      }
      assert(entries[flagcxFifoIdxProduced] == before && !slot[0] && !slot[2]);
      assert(post(4,1,flagcxInt32) == flagcxSuccess);
      assert(slot[0] == uintptr_t(w.rawPtr) + 4 && uint32_t(slot[2]) == 1);
      assert(((slot[2] >> flagcxDeviceTriggerOffPrim) & 15) ==
             (send ? flagcxDevicePrimSend : flagcxDevicePrimRecv));
      assert(post(8,0,flagcxInt32) == flagcxSuccess);
      assert(slot[3] == uintptr_t(w.rawPtr) && uint32_t(slot[5]) == 0);
      assert(entries[flagcxFifoIdxProduced] == before + 2);
    }
  }
  // A narrow sequence wraps within a full-width local Shadow allocation.
  uint64_t narrow = UINT32_MAX;
  flagcxCompletion::SignalShadow<uint32_t> progress{&narrow};
  progress.increase(2);
  assert(narrow == 1 && progress.loadShadow() == 1);
  // Each context has one user slot followed by two private barrier slots.
  uint64_t queue[flagcxFifoIdxData + 3*16] = {};
  queue[flagcxFifoIdxCapacity] = 16;
  uint64_t completions[6] = {0,11,12,0,14,15}, shadows[6] = {};
  signals[2] = completions;
  c.signalBuffer = completions; c.shadowBuffer = shadows;
  c.contextCount = dc._contextCount = 2;
  c.fifoBuffers[0] = c.fifoBuffers[1] = queue;
  c.teamRank = 1; c.nTeamRanks = 2;
  c.interBarrierCount = 1; c.barrierSignalBase = 1; c.signalCount = 3;
  flagcxDevNet nets[] = {flagcxDevNet(dc,0), flagcxDevNet(dc,1)};
  dc._netContexts = nets;
  auto &ctx = nets[1];
  // The Proxy has a fixed eight-byte wire payload, even for a narrow T.
  // Neither data nor the trailing Signal may be queued on rejection.
  auto world = flagcxTeamWorld(dc);
  assert(!flagcxDevNetGetFromCommS(nullptr,0));
  assert(!flagcxDevNetReadCounterS(nullptr,0,32,flagcxDeviceMemoryOrderRelaxed));
  assert(!flagcxDevNetReadSignal(nullptr,0,32,flagcxDeviceMemoryOrderRelaxed));
  flagcxDevNetWaitCounterS(nullptr,FLAGCX_COOP_THREAD,0,1,32,flagcxDeviceMemoryOrderRelaxed);
  flagcxDevNetIncreaseSignalShadow(nullptr,0,1);
  flagcxDevNetGetS(&ctx,&dc,FLAGCX_TEAM_WORLD,1,nullptr,0,&mem,0,8,FLAGCX_COOP_THREAD);
  flagcxDevNetSignalSigIncS(&ctx,nullptr,FLAGCX_TEAM_WORLD,1,FLAGCX_COOP_THREAD,0);
  flagcxDevNetPutValueS_RSigInc(&ctx,&dc,FLAGCX_TEAM_WORLD,1,nullptr,0,77,FLAGCX_COOP_THREAD,0);
  flagcxDevNetPutValueS(&ctx,&dc,FLAGCX_TEAM_WORLD,1,&mem,0,77,FLAGCX_COOP_LANES);
  flagcxDevNetPutValueS(&ctx,&dc,(flagcxTeamKind_t)3,1,&mem,0,77,FLAGCX_COOP_THREAD);
  flagcxDevNetPut(&ctx,&world,1,&mem,0,&mem,0,8,nullptr);
  flagcxDevNetGet(&ctx,&world,1,&mem,0,&mem,0,8,nullptr);
  flagcxDevNetPutValue(&ctx,nullptr,1,&mem,0,77,nullptr);
  assert(!queue[flagcxFifoIdxProduced]);
  ctx.putValue(world,1,mem,4,uint32_t{17},flagcxDevNet_SignalInc{0});
  ctx.putValue(world,1,mem,0,uint32_t{42});
  ctx.proxyPutValue(world._teamBase,1,mem._winBase,0,uint32_t{42},
                    flagcxDevNet_SignalInc{0}, DeviceAPI::CoopThread{},
                    flagcxDevNet_None{},flagcxDeviceScopeThread,
                    flagcxDeviceScopeDevice);
  ctx.putValue(world,1,mem,6,uint16_t{42});
  ctx.putValue(world,1,mem,7,uint8_t{42});
  ctx.putValue(world,1,mem,1,uint64_t{42});
  ctx.putValue(world,1,mem,SIZE_MAX,uint64_t{42});
  assert(!queue[flagcxFifoIdxProduced]);
  for (unsigned id : {1u,2u,UINT32_MAX}) {
    ctx.signal(flagcxTeamWorld(dc),6,flagcxDevNet_SignalInc{id});
    flagcxDevNetSignalSigAddS(&ctx,&dc,FLAGCX_TEAM_WORLD,1,FLAGCX_COOP_THREAD,id,3);
    flagcxDevNetPutS_RSigInc(&ctx,&dc,FLAGCX_TEAM_WORLD,1,&mem,0,&mem,0,8,
                             FLAGCX_COOP_THREAD,id);
    flagcxDevNetPutValueS_RSigInc(&ctx,&dc,FLAGCX_TEAM_WORLD,1,&mem,0,77,
                                  FLAGCX_COOP_THREAD,id);
    flagcxDevPut_RSigInc(&dc,&mem,0,&mem,0,8,INTER,id);
    assert(!ctx.getSignalPtr(id) && !ctx.getSignalShadowPtr(id));
    ctx.increaseSignalShadow(id,1);
    assert(ctx.readSignal(id) == 0);
    ctx.resetSignal(id);
    ctx.waitSignal(flagcxCoopThread{}, id, 0);
    uint64_t before = 99, delta = 99;
    ctx.waitSignalFollowShadow(flagcxCoopThread{},id,uint64_t{0},&before,&delta);
    assert(before == 99 && delta == 99);
  }
  assert(!queue[flagcxFifoIdxProduced] && !shadows[4] && !shadows[5]);
  assert(completions[4] == 14 && completions[5] == 15);
  ctx.signal(flagcxTeamWorld(dc),6,flagcxDevNet_SignalInc{0});
  assert(completions[3] == 1 && !completions[0]);
  assert(ctx.readSignal(0, 64) == 1);
  assert(ctx.readSignal(0, 0) == 0 && ctx.readSignal(0, 65) == 0);
  assert(ctx.getSignalShadowPtr(0) == shadows+3);
  ctx.increaseSignalShadow(0, 3);
  assert(shadows[3] == 3 && completions[3] == 1);
  completions[3] = 5;
  ctx.waitSignalMeetShadow(flagcxCoopThread{}, 0);
  assert(shadows[3] == 3 && ctx.readSignal(0) == 5);
  uint64_t oldShadow = 0, consumed = 0;
  ctx.waitSignalFollowShadow(flagcxCoopThread{}, 0, uint64_t{1}, &oldShadow, &consumed);
  assert(oldShadow == 3 && consumed == 2 && shadows[3] == 5);
  ctx.resetSignal(0);
  assert(!completions[3] && !shadows[3] && !shadows[0] && !shadows[4]);
  completions[3] = 1;
  ctx.signal(flagcxTeamWorld(dc),1,flagcxDevNet_SignalInc{0});
  assert(queue[flagcxFifoIdxProduced] == 1);
  c.barrierSignalBase = 0; c.signalCount = 2;
  flagcxDevNet(dc,0).signal(flagcxTeamWorld(dc),1,flagcxDevNet_SignalInc{0});
  assert(queue[flagcxFifoIdxProduced] == 1);
  ctx.putValue(world,1,mem,0,UINT64_MAX);
  assert(queue[flagcxFifoIdxProduced] == 2);
  assert(queue[flagcxFifoIdxData + 3 + 1] == UINT64_MAX);
  ctx.putValue(world,1,mem,0,uint64_t{17},flagcxDevNet_SignalInc{0});
  assert(queue[flagcxFifoIdxProduced] == 4);
  assert(queue[flagcxFifoIdxData + 6 + 1] == 17);
  auto signalControl = queue[flagcxFifoIdxData + 9 + 2];
  assert(((signalControl >> flagcxDeviceTriggerOffPrim) &
          flagcxTriggerMask(flagcxDeviceTriggerBitsPrim)) == flagcxDevicePrimSignal);
}
"""
        api = ROOT / "flagcx/adaptor/include/device_api"
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "window"
            paths = (ROOT / "flagcx/include", api.parent, api, ROOT / "bindings/ir",
                     ROOT / "test/kernel/include")
            result = subprocess.run(
                [CXX, "-std=c++11", "-x", "c++", "-", "-O2",
                 "-fsanitize=address,undefined", "-fno-sanitize-recover=undefined",
                 "-DFLAGCX_DEVICE_COMPILE=1", "-D__clang_llvm_bitcode_lib__",
                 "-DFLAGCX_COMM_TRAITS_DEFAULT", *[f"-I{p}" for p in paths],
                 "-o", str(exe)], input=harness, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            subprocess.run([str(exe)], check=True, timeout=15)


if __name__ == "__main__":
    unittest.main()
