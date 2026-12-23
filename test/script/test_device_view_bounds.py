"""Run host layout and vendor Window checks without an accelerator SDK."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2] / "flagcx"
API = ROOT / "adaptor/include/device_api"
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")


def section(path, first, following):
    source = path.read_text()
    start = source.index(first)
    return source[start:source.index(following, start)]


@unittest.skipUnless(CXX, "C++ compiler required")
class DeviceViewBounds(unittest.TestCase):
    def run_cpp(self, code):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "check"
            result = subprocess.run(
                [CXX, "-std=c++17", "-x", "c++", "-", "-o", str(exe),
                 "-fsanitize=address,undefined", "-fno-sanitize-recover=all"],
                input=code, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            subprocess.run([str(exe)], check=True, timeout=15)

    def test_all_nodes_see_the_same_layout(self):
        check = section(ROOT / "flagcx.cc", "static void flagcxCheckRankLayout",
                        "static flagcxResult_t flagcxCommInitRankInternal")
        policy = section(ROOT / "adaptor/flagcx_device.cc",
                         "static flagcxResult_t flagcxCheckDeviceTopology",
                         "static flagcxResult_t\nflagcxDevCommCreateInternal")
        self.run_cpp(r"""
#include <cassert>
#include <cstdint>
#include <unordered_set>
#include <vector>
struct Comm { int nranks, rank; bool hasNonContiguousRanks, hasUnequalNodeSizes; };
using flagcxComm_t = Comm *;
enum flagcxResult_t { flagcxSuccess, flagcxNotSupported };
enum { flagcxDevApiDefault, vendor };
struct Backend { int kind; } backend, *devApiBackend = &backend;
#define WARN(...)
""" + check + policy + r"""
int main() {
  Comm comm{};
  auto test = [&](std::vector<uint64_t> hosts, bool contiguous, bool inter) {
    comm.nranks = hosts.size();
    for (comm.rank = 0; comm.rank < comm.nranks; ++comm.rank) {
      flagcxCheckRankLayout(&comm, hosts.data());
      backend.kind = flagcxDevApiDefault;
      assert((flagcxCheckDeviceTopology(&comm, false) == flagcxSuccess) == contiguous);
      assert((flagcxCheckDeviceTopology(&comm, true) == flagcxSuccess) == inter);
      backend.kind = vendor;
      assert(flagcxCheckDeviceTopology(&comm, true) == flagcxSuccess);
    }
  };
  test({1,1,1,1}, true, true);
  test({1,1,2,2}, true, true);
  test({2,2,1,1}, true, true);
  test({1,2,1,2}, false, false);
  test({1,1,2,3,2,3}, false, false);
  test({1,1,2,2,2}, true, false);
  test({1,1,2,2,2,2}, true, false);
}
""")

    def test_shmem_signal_validates_resolved_pe_before_sync(self):
        helpers = section(API / "comm_traits.h", "template <typename Team>\n"
                          "FLAGCX_HOST_DEVICE_INLINE_FUNC bool flagcxValidTeamPeer",
                          "static FLAGCX_HOST_DEVICE_INLINE_FUNC bool\nflagcxValidRange")
        scalar = section(ROOT.parent / "bindings/ir/flagcx_device_scalar_ir_impl.h",
                         "flagcxDevNetSignalSigIncS(", "/* ===")
        for tag in ("xshmem", "aclshmem", "nvshmem", "dushmem"):
            source = (API / (tag + "_comm_traits.h")).read_text()
            sig = source.index("void signal(Team team, int peer")
            start = source.rindex("    template <", 0, sig)
            signal = source[start:source.index("\n    }", sig) + 6]
            pos = source.rindex("int resolvePE(", 0, start)
            resolver = source[source.rindex("\n", 0, pos):source.index("\n    }", pos) + 6]
            with self.subTest(backend=tag):
                self.run_cpp(r"""
#include <cassert>
#include <cstdint>
#include <initializer_list>
#define FLAGCX_HOST_DEVICE_INLINE_FUNC
#define FLAGCX_DEVICE_INLINE_FUNC
#define FLAGCX_IR_GLOBAL_PTR
#define FLAGCX_IR_EXTERN_C
using flagcxDeviceScope_t = int;
using flagcxDevSignal_t = uint32_t;
using flagcxCoopKind_t = int;
using flagcxTeamKind_t = int;
struct flagcxDevNet_SignalInc { unsigned signal; };
struct flagcxDevNet_SignalAdd { unsigned signal; uint64_t value; };
struct Team { int nRanks, rank, stride; };
using flagcxTeam = Team;
struct Comm { int rank, nRanks, intraRank, intraSize; int *intraPeMap; };
using flagcxDevComm = Comm;
int syncs, posts, rejected;
uint64_t slots[8] = {0,0,0,17};
struct flagcxCoopAny {
  void sync() const { ++syncs; }
  int threadRank() const { return 0; }
};
Team flagcxMakeTeamFromKind(Comm c, int) { return {c.intraSize,c.intraRank,1}; }
flagcxCoopAny flagcxMakeCoopFromKind(int) { return {}; }
void flagcxRejectDeviceOperation() { ++rejected; }
""" + helpers + r"""
struct Net {
  Comm _dc;
  // Model the transport at its call boundary, including the XSHMEM
  // sent-ticket lookup that aliases the final receive slot for PE -1.
  void remoteActionImpl(int pe, flagcxDevNet_SignalInc) const {
    ++posts; ++slots[_dc.nRanks + pe];
  }
  void remoteActionImpl(int pe, flagcxDevNet_SignalAdd ra) const {
    ++posts; slots[_dc.nRanks + pe] += ra.value;
  }
  template<class A> void signalImpl(int pe, A a) const { remoteActionImpl(pe,a); }
""" + resolver + signal + r"""
  template<class A> void signal(Team t, int p, A a, flagcxCoopAny coop) const {
    signal(t,p,a,coop,0,0,0);
  }
};
using flagcxDevNet = Net;
void
""" + scalar + r"""
int main() {
  int map[] = {0,3};
  Comm dc{0,4,0,2,map};
  Net net{dc};
  for (int peer : {-1,2}) {
    flagcxDevNetSignalSigIncS(&net,&dc,0,peer,0,0);
    flagcxDevNetSignalSigAddS(&net,&dc,0,peer,0,0,5);
  }
  net.signal(Team{2,0,4},1,flagcxDevNet_SignalInc{0},flagcxCoopAny{});
  assert(rejected == 5);
  const bool mapped = """ + ("true" if tag == "xshmem" else "false") + r""";
  if (mapped) {
    for (int invalid : {-1,4}) {
      map[1] = invalid;
      flagcxDevNetSignalSigIncS(&net,&dc,0,1,0,0);
    }
    assert(rejected == 7);
    map[1] = 3;
  }
  assert(!syncs && !posts);
  for (int i=0; i<8; ++i) assert(slots[i] == (i==3 ? 17 : 0));
  flagcxDevNetSignalSigAddS(&net,&dc,0,1,0,0,5);
  assert(posts == 1 && syncs == 2 && slots[mapped ? 7 : 5] == 5);
}
""")

    def test_vendor_views(self):
        helpers = section(API / "comm_traits.h", "// Window queries",
                          "// Primary template")
        local = section(API / "flagcx_device_core.h",
                        "FLAGCX_DEVICE_INLINE_FUNC auto flagcxGetLocalPointer(",
                        "FLAGCX_DEVICE_INLINE_FUNC auto\nflagcxGetMulticastPointer")
        create = section(ROOT / "adaptor/device_api/vendor_dev_mem.h",
                         "static flagcxResult_t flagcxVendorDevMemCreate", "#endif")
        for tag in ("nccl", "eccl", "ppu_pccl"):
            with self.subTest(backend=tag):
                window = section(API / (tag + "_comm_traits.h"),
                                 "  struct Window {", "  // ---- Comm:")
                self.run_cpp(r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <new>
#include <initializer_list>
#define FLAGCX_HOST_DEVICE_INLINE_FUNC
#define FLAGCX_DEVICE_INLINE_FUNC
#define FLAGCX_CHECK_DEVICE_CC 1
#define FLAGCX_COMM_TRAITS_CCL
enum flagcxDeviceMemoryAccessIntent_t {
  flagcxDeviceMemoryAccessIntentReadOnly, flagcxDeviceMemoryAccessIntentWriteOnly,
  flagcxDeviceMemoryAccessIntentReadWrite
};
""" + helpers + r"""
struct Team { int nRanks, rank, stride; };
struct Multimem { int _impl; };
using sdkTeam_t = Team;
using sdkWindow_t = void *;
void *sdkGetLocalPointer(void *p, size_t off) {
  assert(off < 64);
  return static_cast<char *>(p) + off;
}
void *sdkGetLsaPointer(void *p, size_t off, int) { return sdkGetLocalPointer(p, off); }
void *sdkGetPeerPointer(void *p, size_t off, Team, int) { return sdkGetLocalPointer(p, off); }
void *sdkGetMultimemPointer(void *p, size_t off, int) { return sdkGetLocalPointer(p, off); }
namespace DeviceAPI {
""" + window.replace(tag.split("_")[-1], "sdk") + r"""
}
struct flagcxDevMem { DeviceAPI::Window _winBase; void *_rawPtr; };
enum flagcxResult_t { flagcxSuccess, flagcxInvalidArgument, flagcxInvalidUsage,
                      flagcxSystemError };
enum { FLAGCX_WIN_SYMMETRIC = 1 };
struct Native { void *base; };
struct Registration { bool isSymmetricDefault; Native *vendorBase;
                      void *userBase; unsigned winFlags; };
struct Comm { int localRank; };
struct View { bool isSymmetric, hasWindow; Registration *winHandle;
              int intraRank; void *window; };
using flagcxComm_t = Comm *;
using flagcxWindow_t = Registration *;
using flagcxDevMem_t = View *;
""" + create + local + r"""
int main() {
  char storage[64] = {};
  Native native{storage};
  Registration reg{false, &native, storage, FLAGCX_WIN_SYMMETRIC};
  View view{};
  for (bool registered : {true, false}) {
    assert(flagcxVendorDevMemCreate(nullptr, storage + 56, 8,
           registered ? &reg : nullptr, &view) == flagcxSuccess);
    flagcxDevMem mem{*static_cast<DeviceAPI::Window *>(view.window), storage + 56};
    auto &w = mem._winBase;
    assert(w.validRange(7, 1, 0) && w.validRange(8, 0, 0));
    assert(!w.validRange(8, 1, 0) && !w.validRange(1, 8, 0));
    assert(!w.validRange(SIZE_MAX, 1, 0) && !w.validRange(1, SIZE_MAX, 0));
    assert(flagcxGetLocalPointer(mem, 7) == storage + 63);
    assert(!flagcxGetLocalPointer(mem, 8));
    assert(!w.getIntraPointer(8, 0) && !w.getPeerPointer(8, Team{1,0,1}, 0));
    assert(!w.getMulticastPointer(8, Multimem{}));
    if (registered) {
      assert(w.getPeerPointer(7, Team{1,0,1}, 0) == storage + 63);
      w._viewOffset = SIZE_MAX - 3;
      assert(!w.validRange(3, 1, 0) && !w.validRange(4, 0, 0));
    }
    assert(flagcxVendorDevMemDestroy(nullptr, &view) == flagcxSuccess);
  }
}
""")
