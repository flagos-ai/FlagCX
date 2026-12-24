"""Check the device Coop boundaries with C++11 shims, without a vendor SDK."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

API = Path(__file__).resolve().parents[2] / "flagcx/adaptor/include/device_api"
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")

PRELUDE = r"""
#include <cassert>
#include <cstdint>
#include <stddef.h>
#include <type_traits>
#define FLAGCX_DEVICE_INLINE_FUNC
#define FLAGCX_HOST_DEVICE_INLINE_FUNC
#define FLAGCX_DEVICE_API_DEPRECATED(x)
#define FLAGCX_THREAD_IDX_X (::core)
#define FLAGCX_BLOCK_DIM_X cores
#define FLAGCX_DEVICE_SYNC_THREADS() (++syncs)
#define __builtin_trap() throw Rejected{}
int core = 0, cores = 16, syncs = 0;
using flagcxLaneMask_t = uint64_t;
template<class> struct PlatformTraits;
struct Rejected {};
template<class F> void reject(F call) {
  try { call(); } catch (Rejected &) { return; }
  assert(false && "unsupported group was accepted");
}
"""


@unittest.skipUnless(CXX, "C++ compiler required")
class CoopConversionTest(unittest.TestCase):
    def compile_and_run(self, source):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "probe"
            result = subprocess.run(
                [CXX, "-std=c++11", "-I", str(API), "-x", "c++", "-", "-o", str(binary)],
                input=PRELUDE + source, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            subprocess.run([str(binary)], check=True, timeout=15)

    def test_xshmem_empty_get_entry_points(self):
        # Instantiate the public interfaces using the SDK-free host shims.
        # This exercises the generic IR implementations, not the reduced
        # symbol set exported by the XPU bitcode compiler.
        source = r"""
#include <cassert>
#include "device_utils.h"
#undef FLAGCX_CHECK_DEVICE_CC
#define FLAGCX_CHECK_DEVICE_CC 1
#undef FLAGCX_DEVICE_TRAP
struct Rejected {};
#define FLAGCX_DEVICE_TRAP() throw Rejected{}
#define __builtin_trap() throw Rejected{}
#define __clang_llvm_bitcode_lib__
#include "device_api/flagcx_device_core.h"
#undef __clang_llvm_bitcode_lib__
#include "flagcx_device_wrapper_impl.h"
int main() {
  flagcxDevComm dc{};
  auto &c = dc._commBase;
  int map[] = {0,1};
  c.intraRank = c.rank = 0;
  c.intraSize = c.nRanks = 2;
  c.devStateHandle = &dc;
  c.intraPeMap = map;
  dc._contextCount = 1;
  flagcxDevNet net(dc, 0);
  dc._netContexts = &net;
  flagcxDevMem mem{};
  unsigned char data[12] = {};
  auto &w = mem._winBase;
  w.allocSize = sizeof(data);
  w.rawPtr = w.symBase = data;
  w.intraPeMap = map;
  w.intraSize = 2;
  for (int api=0; api<3; ++api) {
    auto get = [&](int peer, size_t s, size_t d, size_t n) {
      if (api==0)
        net.get(flagcxTeamIntra(dc),peer,mem,s,mem,d,n,flagcxCoopThread{});
      else if (api==1)
        flagcxDevNetGetS(&net,&dc,FLAGCX_TEAM_INTRA,peer,&mem,s,&mem,d,n,FLAGCX_COOP_THREAD);
      else
        flagcxDevGet(&dc,&mem,s,&mem,d,n,FLAGCX_TEAM_INTRA,peer,0,FLAGCX_COOP_THREAD,
                     flagcxDeviceScopeDevice,flagcxDeviceMemoryOrderRelaxed);
    };
    for (int end=0; end<4; ++end)
      get(0,end&1 ? 12:0,end&2 ? 12:0,0);
    for (int bad=0; bad<4; ++bad) {
      try {
        get(bad == 0, bad==1 ? 13:12, bad==2 ? 13:12, bad==3);
        assert(false);
      } catch (const Rejected &) {}
    }
  }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            sdk = Path(tmp) / "xshmem"
            sdk.mkdir()
            (sdk / "xshmem.h").write_text(
                "typedef int xshmem_team_t; enum { XSHMEM_TEAM_INVALID, XSHMEM_TEAM_WORLD };")
            (sdk / "xshmemx.h").touch()
            exe = Path(tmp) / "get"
            root = API.parents[3]
            includes = [tmp, API, API.parent, root / "flagcx/include", root / "bindings/ir"]
            subprocess.run(
                [CXX, "-std=c++14", "-fsanitize=address,undefined",
                 "-D__global_ptr__=", "-D__device__=", "-D__global__=",
                 "-DFLAGCX_DEVICE_COMPILE", "-DUSE_KUNLUNXIN_ADAPTOR",
                 "-DFLAGCX_COMM_TRAITS_SHMEM", *[f"-I{i}" for i in includes],
                 "-x", "c++", "-", "-o", str(exe)], input=source, text=True, check=True)
            subprocess.run([str(exe)], check=True, timeout=15)

    def test_xpu_byte_copy_terminates_at_32_bit_limit(self):
        unified = (API.parents[3] / "bindings/ir/flagcx_device_unified_ir_impl.h").read_text()
        copy = unified[unified.index("#if !defined(USE_NVIDIA_ADAPTOR)"):
                       unified.index("// DefaultBackend owns the completion-word width")]
        self.compile_and_run(r"""
#include <cstddef>
#define FLAGCX_SIMT_WIDTH 16
#define FLAGCX_DEVICE_THREAD_FENCE()
#define FLAGCX_DEVICE_GLOBAL_PTR
enum flagcxDeviceScope_t {flagcxDeviceScopeSystem};
using flagcxDeviceMemoryOrder_t = int;
#define FLAGCX_DEVICE_GLOBAL_PTR_CAST(T, ptr) (ptr)
#define FLAGCX_IR_GLOBAL_PTR_CAST(T, ptr) (ptr)
// Model the xpu3 device ABI without allocating a multi-GiB buffer.
#define size_t uint32_t
#include "kunlunxin_platform_traits.h"
using DeviceAPI = PlatformTraits<KunlunxinPlatform>;
using flagcxDevCoopKind_t = int;
struct flagcxCoopAny {
  int threadRank() const { return core; }
  int size() const { return cores; }
};
flagcxCoopAny flagcxMakeCoopFromKind(int) { return {}; }
#define __xpu__
""" + copy + r"""
#undef size_t
struct Source { char operator[](uint64_t) const { return 1; } };
struct Sink {
  uint64_t *next;
  char value;
  char &operator[](uint64_t i) {
    assert(i == *next);
    *next += cores;
    return value;
  }
};
int main() {
  auto check = [](uint32_t bytes, int rank, int stride) {
    core = rank;
    cores = stride;
    uint64_t next = rank;
    flagcxCoopMemcpy(0, Sink{&next, 0}, Source{}, bytes, true);
    assert(next >= bytes && (next == uint64_t(rank) || next - stride < bytes));
  };
  for (int rank = 0; rank < 16; ++rank) {
    check(0, rank, 16);
    check(16, rank, 16);
    check(17, rank, 16);
    // Reach the final 32-bit increment in four iterations.
    check(0xfffffffcu, rank, 1 << 30);
    check(UINT32_MAX, rank, 1 << 30);
  }
}
""")

    def test_xpu_cluster_membership_before_put_and_quiet(self):
        shmem = (API / "xshmem_comm_traits.h").read_text()
        selection = shmem[shmem.index("template <typename Coop>\nFLAGCX_DEVICE_INLINE_FUNC bool usesCluster"):
                          shmem.index("} // namespace flagcxXshmemDevice")]
        put = shmem[shmem.index("    // ---- One-sided: put ----"):
                    shmem.index("    // ---- One-sided: signal ----")]
        get_start = shmem.index("    // ---- One-sided: get ----")
        put += shmem[get_start:shmem.index("  private:", get_start)]
        aligned = shmem[shmem.index("    FLAGCX_DEVICE_INLINE_FUNC bool isAligned"):
                        shmem.index("    getLocalPointer(size_t offset)")].rsplit(
                            "    FLAGCX_DEVICE_INLINE_FUNC", 1)[0]
        self.compile_and_run(r"""
#define FLAGCX_SIMT_WIDTH 16
#define FLAGCX_DEVICE_THREAD_FENCE()
#define FLAGCX_DEVICE_GLOBAL_PTR
#define FLAGCX_DEVICE_GLOBAL_PTR_CAST(T, ptr) reinterpret_cast<T *>(ptr)
enum flagcxDeviceScope_t {flagcxDeviceScopeSystem};
using flagcxDeviceMemoryOrder_t = int;
#include "kunlunxin_platform_traits.h"
using P = PlatformTraits<KunlunxinPlatform>;
using Intrin = P::Intrin;
int clusterQuiet = 0, coreQuiet = 0, lookups = 0;
bool pending = false, fenced = false;
int issued = 0, visible = 0;
void drain() {
  if (pending) assert(fenced);
  visible = issued;
  pending = false;
}
void quietCluster(int) { ++clusterQuiet; drain(); }
void quietCore(int) { ++coreQuiet; drain(); }
namespace flagcxXshmemDevice {
void threadFence() { fenced = true; }
uint64_t offset;
int translations = 0;
uint64_t symmetricOffset(void *ptr) {
  ++translations;
  return offset + (reinterpret_cast<uintptr_t>(ptr) & 7u);
}
""" + selection + r"""
}
using flagcxXshmemDevice::quietForCoop;
using Team = int;
enum { flagcxDeviceMemoryAccessIntentWriteOnly, flagcxDeviceMemoryAccessIntentReadOnly };
struct Window {
  void *symBase;
  void *rawPtr;
""" + aligned + r"""
  bool validRange(size_t off, size_t bytes, int) const {
    return symBase && off <= 12 && bytes <= 12 - off;
  }
  void *getPeerPointer(size_t d, int, int, int) {
    ++lookups;
    return validRange(d,1,0) ? (char *)symBase + d : nullptr;
  }
  void *getLocalPointer(size_t s) {
    ++lookups;
    return validRange(s,1,0) ? (char *)rawPtr + s : nullptr;
  }
};
void flagcxRejectDeviceOperation() { throw Rejected{}; }
int collective = 0, remote = 0, local = 0;
struct Net {
  struct Comm { int nRanks = 2; } _dc;
  int resolvePE(Comm, int, int peer) const { return peer; }
  bool supportsGet(Team, int peer) const { return peer == 0; }
  // Zero selects an enabled action in this mock.
  void remoteActionImpl(int, int action) const {
    assert(!pending && visible == issued);
    remote += action == 0;
  }
  void localActionImpl(int action) const {
    assert(!pending && visible == issued);
    local += action == 0;
  }
  void putImpl(Comm, float *, float *, size_t, int, int, int) const { ++collective; }
  template<class... T> bool putValueSignal(T...) const { assert(false); return false; }
""" + put + r"""
};
int main() {
  for (core = 0; core < cores; ++core) {
    quietForCoop(P::CoopThread{}, 0);
    quietForCoop(P::CoopAny(P::CoopWarp{}), 0);
    quietForCoop(P::CoopBlock{}, 0);
    quietForCoop(P::CoopTileSpan(0, 1, 0), 0);
    quietForCoop(P::CoopLanes{}, 0);
    reject([] { quietForCoop(P::CoopTile<8>{}, 0); });
    reject([] { quietForCoop(P::CoopAny(P::CoopTile<32>{}), 0); });
    reject([] { P::CoopTile<32>{}.sync(); });
    reject([] { P::CoopAny(P::CoopTile<32>{}).sync(); });
    reject([] { P::CoopTileSpan(1, 1, 0).sync(); });
    reject([] { P::CoopLanes(0).sync(); });
  }
  core = 3;
  P::CoopLanes lanes(0x29);
  assert(lanes.laneMask() == lanes.getLmask() && lanes.threadRank() == 1);
  reject([&] { quietForCoop(lanes, 0); });
  reject([] { P::CoopLanes(1).sync(); });
  assert(syncs == 0 && coreQuiet == 16 && clusterQuiet == 64);
  core = 0;
  Net net{};
  alignas(8) uint32_t src[] = {9, 7, 8}, dst[] = {0, 0, 0};
  Window from{src, src}, to{dst, dst};
  auto store = [&](P::CoopAny group, size_t bytes) {
    net.put(0, 1, to, 4, from, 4, bytes, 0, 0, group, 0,
            flagcxDeviceScopeSystem, flagcxDeviceScopeSystem);
  };
  // An invalid group must be rejected before the first peer store, even
  // on the unaligned fallback where the first sync follows that store.
  reject([&] { store(P::CoopTile<8>{}, 3); });
  reject([&] { store(P::CoopLanes(0x29), 4); });
  reject([&] { store(P::CoopTile<32>{}, 4); });
  assert(!dst[1] && !remote && !local && !collective && !syncs);
  store(P::CoopThread{}, 4);
  assert(dst[1] == 7 && coreQuiet == 17 && remote == 1 && local == 1);
  dst[1] = 0;
  store(P::CoopBlock{}, 4);
  assert(collective == 1 && !dst[1]);
  flagcxXshmemDevice::offset = (1ull << 31) - 8;
  // Aligned eight-byte write starting four bytes below the 2 GiB limit.
  net.put(0, 1, to, 4, from, 4, 8, 0, 0, P::CoopBlock{}, 0,
          flagcxDeviceScopeSystem, flagcxDeviceScopeSystem);
  assert(collective == 1 && dst[1] == 7);
  dst[1] = 0;
  flagcxXshmemDevice::offset = 1ull << 31;
  store(P::CoopBlock{}, 4);
  assert(collective == 1 && dst[1] == 7 && !dst[0] && !dst[2]);
  assert(clusterQuiet == 66 && remote == 3 && local == 3);
  flagcxXshmemDevice::offset = 0;
  alignas(8) unsigned char a[24] = {}, b[24] = {};
  Window shifted{a+1,a+1}, input{b+1,b+1};
  assert(!shifted.isAligned(0,8) && shifted.isAligned(7,8));
  auto value = [&](size_t off) {
    net.putValue(0,1,shifted,off,uint64_t{42},0,P::CoopThread{},0,
                 flagcxDeviceScopeSystem,flagcxDeviceScopeSystem);
  };
  reject([&] { value(0); });
  assert(!a[1] && remote == 3);
  value(7);
  assert(a[8] == 42 && remote == 4);
  b[1] = 31; b[4] = 42;
  auto copy = [&](size_t d, size_t s) {
    net.put(0,1,shifted,d,input,s,4,0,0,P::CoopBlock{},0,
            flagcxDeviceScopeSystem,flagcxDeviceScopeSystem);
  };
  copy(0,0); assert(a[1] == 31);
  copy(3,0); assert(a[4] == 31);
  copy(0,3); assert(a[1] == 42 && collective == 1);
  copy(3,3); assert(collective == 2);
  const int before = lookups, translations = flagcxXshmemDevice::translations;
  auto empty = [&](P::CoopAny group, int peer, size_t d, size_t s, int actions) {
    net.put(0,peer,to,d,from,s,0,!(actions & 1),!(actions & 2),group,0,
            flagcxDeviceScopeSystem,flagcxDeviceScopeSystem);
  };
  for (int block = 0; block < 2; ++block) {
    for (int actions = 0; actions < 4; ++actions) {
      for (int end = 1; end <= 3; ++end) {
        int r = remote, l = local, c = coreQuiet, b = clusterQuiet;
        ++issued; pending = true; fenced = false;
        for (core = 0; core < (block ? cores : 1); ++core) {
          auto group = block ? P::CoopAny(P::CoopBlock{}) : P::CoopAny(P::CoopThread{});
          empty(group,1,(end & 1) ? 12 : 0,(end & 2) ? 12 : 0,actions);
        }
        core = 0;
        assert(!pending && fenced && remote == r + (actions & 1));
        assert(local == l + (actions >> 1));
        assert(coreQuiet == c + !block && clusterQuiet == b + (block ? cores : 0));
      }
    }
  }
  int r = remote, l = local, q = coreQuiet + clusterQuiet;
  Window invalid{};
  reject([&] {
    net.put(0,1,to,0,invalid,0,0,0,0,P::CoopThread{},0,
            flagcxDeviceScopeSystem,flagcxDeviceScopeSystem);
  });
  reject([&] { empty(P::CoopThread{},1,13,0,3); });
  reject([&] { empty(P::CoopThread{},1,0,13,3); });
  reject([&] { empty(P::CoopThread{},-1,0,0,3); });
  reject([&] { empty(P::CoopThread{},2,0,0,3); });
  reject([&] { empty(P::CoopTile<8>{},1,0,0,3); });
  assert(lookups == before && collective == 2 && remote == r && local == l);
  assert(translations == flagcxXshmemDevice::translations && q == coreQuiet + clusterQuiet);
  reject([&] {
    net.put(0,1,to,12,from,0,1,0,0,P::CoopThread{},0,
            flagcxDeviceScopeSystem,flagcxDeviceScopeSystem);
  });
  assert(remote == r && local == l && collective == 2);
  assert(!dst[0] && dst[1] == 7 && !dst[2]);
  const int initialLookups = lookups;
  for (int end = 0; end < 4; ++end) {
    int initialSyncs = syncs;
    fenced = false;
    net.get(0,0,from,(end & 1) ? 12 : 0,to,(end & 2) ? 12 : 0,0,P::CoopBlock{});
    assert(fenced && syncs == initialSyncs + 2);
  }
  net.get(0,0,from,12,to,12,0,P::CoopAny(P::CoopThread{}));
  reject([&] { net.get(0,1,from,0,to,0,0,P::CoopThread{}); });
  reject([&] { net.get(0,-1,from,12,to,0,0,P::CoopThread{}); });
  reject([&] { net.get(0,0,from,13,to,0,0,P::CoopThread{}); });
  reject([&] { net.get(0,0,from,0,to,13,0,P::CoopThread{}); });
  reject([&] { net.get(0,0,invalid,0,to,0,0,P::CoopThread{}); });
  reject([&] { net.get(0,0,from,0,to,0,0,P::CoopTile<8>{}); });
  assert(initialLookups == lookups && !dst[0] && dst[1] == 7 && !dst[2]);
  reject([&] { net.get(0,0,from,12,to,0,1,P::CoopThread{}); });
  net.get(0,0,from,0,to,0,4,P::CoopThread{});
  assert(dst[0] == src[0]);
}
""")


    @unittest.skipUnless("clang" in str(CXX), "Clang address spaces required")
    def test_directional_windows_and_xpu_ir_offset(self):
        common = (API / "comm_traits.h").read_text()
        helpers = common[common.index("// Window queries"):common.index("// Primary template")]
        def window(backend):
            source = (API / f"{backend}_comm_traits.h").read_text()
            return source[source.index("  struct Window {"):source.index("  // ---- Comm ----")]
        unified = (API.parents[3] / "bindings/ir/flagcx_device_unified_ir_impl.h").read_text()
        route = unified[unified.index("enum class flagcxTransferRoute"):
                        unified.index("static FLAGCX_DEVICE_INLINE_FUNC bool flagcxValidAction")]
        views = (API.parents[3] / "bindings/ir/kunlunxin/ir_views.h").read_text()
        view = views[views.index("struct KlxMemView"):views.index("// flagcxMakeTeamFromKind")]
        self.compile_and_run(r"""
#include "flagcx_device_enums.h"
#define FLAGCX_DEVICE_GLOBAL_PTR __attribute__((address_space(1)))
#define FLAGCX_IR_GLOBAL_RETURN_PTR FLAGCX_DEVICE_GLOBAL_PTR
#define FLAGCX_IR_GLOBAL_PTR FLAGCX_DEVICE_GLOBAL_PTR
#define FLAGCX_IR_OFFSET_TYPE int64_t
#define FLAGCX_IR_EXTERN_C
using Global = FLAGCX_DEVICE_GLOBAL_PTR void *;
struct Team { int nRanks, rank, stride; };
struct Multimem {};
int lastPe = -1;
namespace flagcxXshmemDevice {
int myPe() { return 5; }
uint64_t symmetricOffset(Global ptr) { return (uintptr_t)ptr - 0x100000000ull; }
Global peerWritePtr(Global p, int pe) { lastPe = pe; return p; }
}
Global aclshmemPeerWord(Global p, int pe) { lastPe = pe; return p; }
""" + helpers + r"""
namespace Xpu {
""" + window("xshmem") + r"""
}
#define __CCE_IS_AICORE__
namespace Ascend {
""" + window("aclshmem") + r"""
}
struct Mem { Xpu::Window _winBase; };
using KlxMemPtr = const Mem FLAGCX_DEVICE_GLOBAL_PTR *;
""" + view + r"""
#define __xpu__
#define FLAGCX_COMM_TRAITS_SHMEM
using flagcxDevMem = Mem;
using flagcxTeam = Team;
struct flagcxDevComm {
  int getIntraRank() const { return 1; }
  int getIntraSize() const { return 3; }
};
bool flagcxDevCommHasNetContexts(flagcxDevComm) { return false; }
bool flagcxValidTeamKind(flagcxDevTeamKind_t kind) { return kind == FLAGCX_TEAM_INTRA; }
Team flagcxMakeTeamFromKind(flagcxDevComm,flagcxDevTeamKind_t) { return {3,1,1}; }
int flagcxTeamRankToWorld(flagcxDevComm,Team,int p) { return p; }
int flagcxTeamRankToIntra(flagcxDevComm,Team,int p) { return p; }
Global flagcxGetPeerPointerWithAccess(Mem m,size_t d,Team t,int p,
                                      flagcxDeviceMemoryAccessIntent_t intent) {
  return m._winBase.getPeerPointer(d,t,p,intent);
}
Global flagcxGetLocalPointer(Mem m,size_t d) { return m._winBase.getLocalPointer(d); }
""" + route + r"""
int main() {
  FLAGCX_DEVICE_GLOBAL_PTR char *base = (FLAGCX_DEVICE_GLOBAL_PTR char *)0x100000000ull;
  const auto ro = flagcxDeviceMemoryAccessIntentReadOnly;
  const auto wo = flagcxDeviceMemoryAccessIntentWriteOnly;
  const auto rw = flagcxDeviceMemoryAccessIntentReadWrite;
  Team team{3,1,1};
  int table[] = {7,5,2};
  Xpu::Window x{base, 8, base, (FLAGCX_DEVICE_GLOBAL_PTR int *)table, 1, 3};
  static_assert(std::is_same<decltype(x.getLocalPointer(0)),Global>::value, "lost AS1");
  assert(!x.getPeerPointer(0,team,0,ro));
  assert(x.getPeerPointer(1,team,1,ro) == base+1);
  assert(x.getPeerPointer(7,team,2,wo) == base+7 && lastPe == 2);
  assert(!x.getIntraPointer(0,0,rw));
  assert(!x.getIntraPointer(8,1,wo));
  assert(!x.getPeerPointer(1,team,3,wo));
  assert(!x.getPeerPointer(1,team,-1,wo));
  x.symBase = base + 1;
  assert(!x.isAligned(0,8) && x.isAligned(7,8) && x.isAligned(3,4));
  Mem shifted{x};
  shifted._winBase.rawPtr = base+1;
  shifted._winBase.allocSize = 32;
  flagcxTransfer transfer{};
  auto resolve = [&](size_t d, const Mem *local, size_t s, size_t n) {
    return flagcxResolveTransfer(transfer,{},FLAGCX_TEAM_INTRA,2,shifted,d,
                                 local,s,n,wo,flagcxDeviceScopeDevice,
                                 flagcxDeviceMemoryOrderRelaxed);
  };
  using Route = flagcxTransferRoute;
  assert(resolve(0,nullptr,0,8) == Route::Reject);
  assert(resolve(7,nullptr,0,8) == Route::Direct && transfer.remote == base+8);
  assert(resolve(0,&shifted,3,4) == Route::Direct && transfer.byteCopy);
  assert(resolve(3,&shifted,0,4) == Route::Direct && transfer.byteCopy);
  assert(resolve(3,&shifted,3,3) == Route::Direct && transfer.byteCopy);
  assert(resolve(3,&shifted,3,4) == Route::Direct && !transfer.byteCopy);
  x.symBase = base;
  Mem mem{x};
  const int64_t offset = (int64_t{1} << 32) + 12;
  mem._winBase.allocSize = offset + 1;
  KlxMemView v{(KlxMemPtr)&mem};
  assert(v.intraPointer(offset,0) == base + offset && lastPe == 7);
  assert(!v.intraPointer(-1,0) && !v.intraPointer(offset+1,0));
  assert(!v.intraPointer(0,-1) && !v.intraPointer(0,3));
  mem._winBase.intraPeMap = nullptr;
  assert(!v.intraPointer(0,0));
  char plain[8]{};
  Ascend::Window a{base,8,base,plain,5,1,3};
  static_assert(std::is_same<decltype(a.getLocalPointer(0)),void*>::value, "plain local");
  assert(a.getLocalPointer(3) == plain+3);
  assert(a.getPeerGmPointer(7,team,2,ro) == base+7 && lastPe == 6);
  assert(a.getIntraGmPointer(0,0,ro) == base && lastPe == 4);
  assert(!a.getPeerGmPointer(8,team,2,ro));
  assert(!a.getPeerGmPointer(0,team,2,wo));
  assert(!a.getIntraGmPointer(0,2,rw));
  assert(!a.getPeerPointer(0,team,2,ro));
}
""")

    def test_enflame_singleton_and_fixed_cta(self):
        platform = (API / "enflame_platform_traits.h").read_text()
        tile = platform[platform.index("  template <int N>\n  struct CoopTile"):
                        platform.index("  struct CoopTileSpan")]
        traits = (API / "eccl_comm_traits.h").read_text()
        convert = traits[traits.index("  // GIN consumes"):traits.index("  // ---- Action type")]
        self.compile_and_run(tile + r"""
struct ecclCoopCta {
  int size() const { return cores; }
  int thread_rank() const { return core; }
};
struct ecclCoopThread {};
struct ecclCoopAny {};
struct API {
  struct CoopBlock {
    ecclCoopCta _impl;
    int threadRank() const { return _impl.thread_rank(); }
    int size() const { return _impl.size(); }
  };
  struct CoopThread { ecclCoopThread _impl; };
  struct CoopAny { ecclCoopAny _impl; };
""" + convert + r"""
};
int main() {
  API::CoopThread t;
  API::CoopBlock b;
  API::CoopAny a;
  assert(&API::toEccl(t) == &t._impl && &API::toEccl(b) == &b._impl);
  assert(&API::toEccl(a) == &a._impl);
  for (core = 0; core < cores; ++core) {
    API::checkBarrierCoop(b);
    CoopThread single;
    assert(single.size() == 1 && single.threadRank() == 0 && single.laneMask() == 1);
    single.sync();
    reject([&] { API::checkBarrierCoop(single); });
    reject([] { CoopWarp{}.sync(); });
    reject([] { CoopTile<32>{}.threadRank(); });
  }
  assert(!syncs);
}
""")

    def test_nccl_stateless_aliases_and_stateful_groups(self):
        traits = (API / "nccl_comm_traits.h").read_text()
        start = traits.index("  using CoopBlock =")
        groups = traits[start:traits.index("#endif", start)]
        convert = traits[traits.index("  // Stateful groups"):traits.index("  // ---- Action type")]
        platform = (API / "platform_traits.h").read_text()
        erased = platform[platform.index("// Some backends and external groups"):
                          platform.index("// Only exact, contiguous tile")]
        follow = traits[traits.index("    // NCCL broadcasts"):traits.index("    // --- Shadow manipulation")]
        barriers = traits[traits.index("// ---- Barrier<NcclBackend, flagcxTeamTagIntra"):
                          traits.index("#endif // FLAGCX_CHECK_DEVICE_CC", traits.index("// ---- Barrier<NcclBackend, flagcxTeamTagIntra"))]
        self.compile_and_run(r"""
#define USE_NVIDIA_ADAPTOR
#define FLAGCX_DEVICE_TRAP() throw Rejected{}
""" + erased + r"""
#include <utility>
#include <new>
#define FLAGCX_DEVICE_TRAP() throw Rejected{}
struct NvidiaPlatform {};
template<> struct PlatformTraits<NvidiaPlatform> {
  struct CoopBlock {
    int threadRank() const { return core; }
    int size() const { return cores; }
    void sync() { ++syncs; }
  };
  template<int N> struct CoopTile {
    int threadRank() const { return core % N; }
    int size() const { return N; }
    void sync() { ++syncs; }
  };
  struct Atomic { static int toNativeOrder(int x) { return x; } };
  using CoopThread = CoopTile<1>;
  using CoopWarp = CoopTile<32>;
  using CoopAny = PlatformCoop;
};
struct ncclCoopCta {
  int thread_rank() const { return core; }
  int size() const { return cores; }
  void sync() { ++syncs; }
};
template<int N> struct ncclCoopTile {
  int thread_rank() const { return core % N; }
  int size() const { return N; }
  void sync() { ++syncs; }
};
int barrierId = -1;
unsigned lastMask = 0;
struct ncclCoopWarpSpan {
  unsigned first:8, count:8, id:8;
  ncclCoopWarpSpan(int f, int n, int i):first(f), count(n), id(i) {}
  int thread_rank() const { return core - 32 * first; }
  int size() const { return count * 32; }
  void sync() { ++syncs; barrierId = id; }
};
struct ncclCoopLanes {
  uint32_t lmask;
  int thread_rank() const { return __builtin_popcount(lmask & ((1u << (core%32)) - 1)); }
  int size() const { return __builtin_popcount(lmask); }
  void sync() { ++syncs; lastMask = lmask; }
};
// Deliberately no ncclCoopAny declaration, as in NCCL 2.32.7.
struct NcclBackend {};
template<class> struct CommTraits;
template<> struct CommTraits<NcclBackend> {
  struct Intrin {
    static constexpr int simtWidth = 32;
    static int lane() { return core % 32; }
    static uint64_t fullMask() { return 0xffffffffu; }
    static void validateMask(uint64_t mask) { if (mask >> 32) throw Rejected{}; }
  };
  struct Comm { struct { int lsaBarrier; } _impl; };
  struct Multimem { int _impl; };
  using Team = int;
""" + groups + convert + r"""
  using Atomic = PlatformTraits<NvidiaPlatform>::Atomic;
  using flagcxDevSignal_t = int;
  using flagcxDeviceMemoryOrder_t = int;
  struct Net {
    struct {
      struct { int railGinBarrier; } comm;
      void waitSignalFollowShadow(ncclCoopTile<32>, int, int, int *, int *, int, int) const {
        ++syncs;
      }
    } _gin;
""" + follow + r"""
  };
};
using API = CommTraits<NcclBackend>;
template<class G> auto canFollow(int) -> decltype(
    API::Net{}.waitSignalFollowShadow(std::declval<G>(), 0, 1, (int*)0, (int*)0, 32, 0),
    std::true_type{});
template<class> std::false_type canFollow(...);
static_assert(!decltype(canFollow<API::CoopAny>(0))::value, "erased broadcast is unsupported");
int ncclTeamLsa(API::Comm) { return 0; }
struct ncclTeamTagWorld {};
struct ncclTeamTagRail {};
struct flagcxTeamTagIntra {};
struct flagcxTeamTagInter {};
struct flagcxTeamTagWorld {};
using flagcxDeviceMemoryOrder_t = int;
constexpr int flagcxDeviceMemoryOrderAcqRel = 0;
enum class flagcxDevNetFenceLevel { Relaxed };
int flagcxToNcclGinFenceLevel(flagcxDevNetFenceLevel) { return 0; }
template<class, class, class> struct Barrier;
int wantRank, wantSize, created, destroyed, arrived, waited, synced;
template<class G> struct Session {
  G stored;
  void *alignment;
  void check(G g) {
    assert(g.size() == wantSize && g.thread_rank() == wantRank);
    g.sync();
  }
  template<class... Args> Session(G g, Args...):stored(g) { ++created; check(stored); }
  ~Session() { ++destroyed; check(stored); }
  void arrive(G g, int) { check(g); ++arrived; }
  void wait(G g, int) { check(g); ++waited; }
  void sync(G g, int, int=0) { check(g); ++synced; }
};
template<class G> using ncclLsaBarrierSession = Session<G>;
template<class G> using ncclGinBarrierSession = Session<G>;
template<class G> using ncclBarrierSession = Session<G>;
""" + barriers + r"""
template<class G> struct Public { G _base; };
template<class G> void exercise(G g, int rank, int size) {
  using Intra = Barrier<NcclBackend,flagcxTeamTagIntra,G>;
  using Inter = Barrier<NcclBackend,flagcxTeamTagInter,G>;
  using World = Barrier<NcclBackend,flagcxTeamTagWorld,G>;
  static_assert(!std::is_copy_constructible<Intra>::value &&
                !std::is_copy_constructible<Inter>::value &&
                !std::is_copy_constructible<World>::value, "sessions must retain their owner");
  API::Net net{};
  API::Comm comm{};
  wantRank=rank; wantSize=size;
  created=destroyed=arrived=waited=synced=syncs=0;
  { Inter noPeers(g,net,comm,0,0,0); noPeers.sync(); }
  { Intra b(g,comm,0,0); b.arrive(); b.wait(); b.sync(); }
  { Inter b(g,net,comm,0,0,2); b.sync(); }
  { World b(g,flagcxTeamTagWorld{},net,comm,0,false,2); b.sync(); }
  { World b(g,flagcxTeamTagInter{},net,comm,0,false,2); b.sync(); }
  { World b(g,flagcxTeamTagIntra{},net,comm,0,false,0); b.sync(); }
  assert(created==5 && destroyed==5 && arrived==1 && waited==1 && synced==5 && syncs==17);
}
template<class G> void both(G group, int rank, int size) {
  exercise(group,rank,size);
  exercise(Public<G>{group},rank,size);
  API::CoopAny any(group);
  exercise(any,rank,size);
  exercise(Public<API::CoopAny>{any},rank,size);
}
int main() {
  cores = 128;
  int before = 0, delta = 0;
  API::Net{}.waitSignalFollowShadow(API::CoopWarp{}, 0, 1, &before, &delta, 32, 0);
  assert(syncs == 1);
  static_assert(std::is_same<API::CoopWarp, PlatformTraits<NvidiaPlatform>::CoopWarp>::value, "");
  core = 47;
  both(API::CoopThread{},0,1);
  both(API::CoopTile<8>{},7,8);
  both(API::CoopWarp{},15,32);
  both(API::CoopBlock{},47,128);
  both(API::CoopTileSpan(1,2,3),15,64);
  assert(barrierId==3);
  both(API::CoopTileSpan(1,1,14),15,32);
  reject([] { API::CoopTileSpan(1,1,15); });
  reject([] { API::CoopTileSpan(1,1,256); });
  cores = 48;
  reject([] { API::CoopLanes(0xffffffffu); });
  both(API::CoopLanes(0x8001u),1,2);
  cores = 128;
  core = 5;
  both(API::CoopLanes(0x80000029u),2,4);
  assert(lastMask==0x80000029u);
  reject([] { API::CoopLanes(1ull << 32); });
}
""")
