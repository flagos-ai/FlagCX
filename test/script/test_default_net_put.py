"""Exercise the real Proxy put implementation with independent thread callers."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")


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
  flagcxOneSideHandleInfo *slots[] = {&owner, &mr};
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
                            "-I", str(ROOT / "flagcx/core/include"), "-o", str(exe)],
                           input=harness, text=True, check=True)
            subprocess.run([str(exe)], check=True)

    def test_unified_window_and_completion_preflight(self):
        # The MUSA rejection path returns to the caller, so the test can
        # observe data, notifications and provider submissions after rejection.
        harness = r"""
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
#define FLAGCX_USE_XPU_NETIO
#undef FLAGCX_IR_EXTERN_C
#define FLAGCX_IR_EXTERN_C
#undef FLAGCX_CHECK_DEVICE_CC
#define FLAGCX_CHECK_DEVICE_CC 1
#undef FLAGCX_DEVICE_TRAP
#define FLAGCX_DEVICE_TRAP() __builtin_unreachable()
#define FLAGCX_DEPRECATED(msg)
#include "flagcx_device_wrapper_impl.h"

int main() {
  flagcxDevComm dc;
  auto &c = dc._commBase;
  c.rank = 5; c.nRanks = 8; c.intraSize = 4; c.intraRank = 1;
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
    win.netDeviceHandle = &mem;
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
    win.intraRank = 1;
    assert(resolve(64, 0, write) == Route::Reject);
    assert(resolve(16, 0, write) == Route::Direct);
    win.mode = DeviceAPI::SYMMETRIC;
    win.flatBasePtr = slots;
    win.allocSize = sizeof(slots[0]);
    assert(resolve(64, 0, write) == Route::Reject);
    assert(resolve(16, 0, write) == Route::Direct);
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
    w.mcBasePtr = multicast + 8; // Already adjusted for the registration.
    auto view = base;
    view._winBase.viewOffset = 32;
    view._winBase.viewSize = 8;
    flagcxSymPtr<unsigned char> x(base, 0), y(view, 0), copy(view, 0);
    assert(x != y && y == copy);
    assert(y.localPtr() == x.localPtr() + 32 && y.localPtr() == flat[1] + 40);
    assert(y.peerPtr(flagcxTeamWorld(dc), 6) == flat[2] + 48);
    assert(y.intraPtr(2) == x.intraPtr(2) + 32);
    assert(y.multicastPtr(dc) == x.multicastPtr(dc) + 32);
    *(y + 7).multicastPtr(dc) = 41;
    assert(multicast[47] == 41 && multicast[15] == 0);
    assert(!(y + 8).multicastPtr(dc) && !(y + 8).localPtr());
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
    assert(!flagcxGetMulticastPointer(view, SIZE_MAX, dc));
    view._winBase.mcBasePtr = reinterpret_cast<void *>(UINTPTR_MAX - 31);
    assert(!flagcxGetMulticastPointer(view, 0, dc));
    view._winBase.mcBasePtr = nullptr;
    assert(!flagcxGetMulticastPointer(view, 0, dc));
  }
  uint64_t storage[4][4] = {}, signal = 0, counter = 0;
  uint64_t *signals[] = {nullptr, nullptr, &signal, nullptr};
  c.signalCount = dc._signalCount = c.counterCount = dc._counterCount = 1;
  c.signalPeerPtrs = signals; c.useP2pSignals = 1;
  c.signalBuffer = &signal; c.counterBuffer = &counter;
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
  auto &src = storage[1][1];
  auto &dst = storage[2][2];
  src = 7;
  assert(flagcxGetPeerPointerWithAccess(mem,0,flagcxTeamWorld(dc),6,
      flagcxDeviceMemoryAccessIntentWriteOnly) == &dst);
  assert(flagcxGetIntraPointerWithAccess(mem,0,2,
      flagcxDeviceMemoryAccessIntentReadOnly) == &dst);
  assert(!flagcxGetIntraPointerWithAccess(mem,0,2,
      static_cast<flagcxDeviceMemoryAccessIntent_t>(3)));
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
  flagcxDevPut_RSigAdd_LCtrInc(PUT,0,3,1);
  flagcxDevPut_RSigInc_LCtrInc(PUT,1,0);
  signals[2] = nullptr;
  flagcxDevPut_RSigInc(PUT,0);
  signals[2] = &signal;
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
  // An overflowing IPC address must not fall through to a ready Proxy.
  void *ipc[4] = {nullptr, &src, reinterpret_cast<void *>(UINTPTR_MAX - 3), nullptr};
  win.ipcBasePtrs = ipc;
  flagcxDevPut(PUT);
  flagcxDevGet(PUT);
  win.ipcBasePtrs = nullptr;
  flagcxDevPutValue(&dc,&mem,0,7,PARAMS);
  assert(!fifo[flagcxFifoIdxProduced]);
  flagcxDevPut(PUT);
  flagcxDevGet(PUT);
  c.netPutValueReady = 1;
  net = flagcxDevNet(dc, 0);
  flagcxDevPutValue(&dc,&mem,0,7,PARAMS);
  assert(fifo[flagcxFifoIdxProduced] == 3 && copies == 9 && dst == 45);
  // INTER peer 0 on rank 5 must submit every command to WORLD rank 1.
#define INTER FLAGCX_TEAM_INTER,0,0,FLAGCX_COOP_THREAD,flagcxDeviceScopeSystem,flagcxDeviceMemoryOrderAcqRel
  c.netSignalReady = 1;
  net = flagcxDevNet(dc, 0);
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
  assert(ctx.getSignalShadowPtr(0) == shadows+3);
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
            paths = (ROOT / "flagcx/include", api.parent, api, ROOT / "bindings/ir")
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
