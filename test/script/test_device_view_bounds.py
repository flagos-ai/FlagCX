"""Run host layout and vendor Window checks without an accelerator SDK."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2] / "flagcx"
API = ROOT / "adaptor/include/device_api"
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")


def definition(source, declaration):
    """Isolate one definition for SDK shims without depending on adjacent code."""
    source = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
    start = re.search(declaration, source)
    if not start:
        raise AssertionError(f"missing declaration {declaration}")
    depth = 0
    for brace in re.finditer(r"[{}]", source[start.start():]):
        depth += 1 if brace.group() == "{" else -1
        if not depth:
            return source[start.start():start.start() + brace.end()] + "\n"
    raise AssertionError(f"unterminated definition {declaration}")


@unittest.skipUnless(CXX, "C++ compiler required")
class DeviceViewBounds(unittest.TestCase):
    def run_cpp(self, code):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "check"
            result = subprocess.run(
                [CXX, "-std=c++17", "-x", "c++", "-", "-o", str(exe),
                 "-DFLAGCX_DEVICE_COMPILE", "-I", str(ROOT / "include"),
                 "-I", str(API.parent), "-I", str(API),
                 "-fsanitize=address,undefined", "-fno-sanitize-recover=all"],
                input=code, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            subprocess.run([str(exe)], check=True, timeout=15)

    def test_all_nodes_see_the_same_layout(self):
        check = definition((ROOT / "flagcx.cc").read_text(),
                           r"static\s+void\s+flagcxCheckRankLayout\s*\(")
        policy = definition((ROOT / "adaptor/flagcx_device.cc").read_text(),
                            r"static\s+flagcxResult_t\s+flagcxCheckDeviceRequirements\s*\(")
        self.run_cpp(r"""
#include <cassert>
#include <cstdint>
#include <unordered_set>
#include <vector>
#include "device_utils.h"
struct flagcxDevCommRequirements {
  int interBarrierCount, interSignalCount, interCounterCount;
  bool interForceEnable;
};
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
      assert((flagcxCheckDeviceRequirements(&comm) == flagcxSuccess) == contiguous);
      flagcxDevCommRequirements reqs{};
      assert((flagcxCheckDeviceRequirements(&comm, &reqs) == flagcxSuccess) == contiguous);
      reqs.interBarrierCount = 1;
      assert((flagcxCheckDeviceRequirements(&comm, &reqs) == flagcxSuccess) == inter);
      backend.kind = vendor;
      assert(flagcxCheckDeviceRequirements(&comm, &reqs) == flagcxSuccess);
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
        ir = (ROOT.parent / "bindings/ir/flagcx_device_scalar_ir_impl.h").read_text()
        scalar = "".join(definition(ir, rf"void\s+flagcxDevNetSignalSig{op}S\s*\(")
                         for op in ("Inc", "Add"))
        for tag in ("xshmem", "aclshmem", "nvshmem", "dushmem"):
            traits = (API / (tag + "_comm_traits.h")).read_text()
            net = definition(traits, r"struct\s+Net\s*\{")
            resolver = definition(net, r"(?:static\s+)?FLAGCX_DEVICE_INLINE_FUNC\s+int\s+resolvePE\s*\(")
            if tag == "xshmem":
                resolve = definition(traits, r"template <class Ptr, class Team>\s+static FLAGCX_DEVICE_INLINE_FUNC int resolve\(")
                resolver = "struct XshmemTicket {" + resolve + "};" + resolver
            signal = definition(net, r"template\s*<[^>]+>\s*FLAGCX_DEVICE_INLINE_FUNC\s+void\s+signal\s*\(")
            with self.subTest(backend=tag):
                self.run_cpp(r"""
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include "flagcx.h"
#include "device_api/comm_traits.h"
namespace mock {
using flagcxCoopKind_t = int;
using flagcxTeamKind_t = int;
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
bool flagcxValidTeamKind(int k) { return k == 0; }
bool flagcxValidateTransferKind(int k) { return k == 0; }
struct Net {
  Comm _dc;
  // Model the transport at its call boundary, including the XSHMEM
  // sent-ticket lookup that aliases the final receive slot for PE -1.
  void publishSignal(int pe, flagcxDevNet_SignalInc) const {
    ++posts; ++slots[_dc.nRanks + pe];
  }
  void publishSignal(int pe, flagcxDevNet_SignalAdd ra) const {
    ++posts; slots[_dc.nRanks + pe] += ra.value;
  }
  template<class A> void signalImpl(int pe, A a) const { publishSignal(pe,a); }
""" + resolver + signal + r"""
  template<class A> void signal(Team t, int p, A a, flagcxCoopAny coop) const {
    signal(t,p,a,coop,0,flagcxDeviceScopeSystem,flagcxDeviceScopeSystem);
  }
};
using flagcxDevNet = Net;
""" + scalar + r"""
void check() {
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
}
int main() { mock::check(); }
""")

    def test_vendor_views(self):
        local = definition((API / "flagcx_device_core.h").read_text(),
                           r"auto\s+flagcxGetLocalPointer\s*\(")
        host = (ROOT / "adaptor/device_api/vendor_dev_mem.h").read_text()
        create = "".join(definition(host, rf"static\s+flagcxResult_t\s+flagcxVendorDevMem{op}\s*\(")
                         for op in ("Create", "Destroy"))
        for tag in ("nccl", "eccl", "ppu_pccl"):
            with self.subTest(backend=tag):
                window = definition((API / (tag + "_comm_traits.h")).read_text(),
                                    r"struct\s+Window\s*\{") + ";"
                self.run_cpp(r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <new>
#include <initializer_list>
#include "flagcx.h"
#include "device_api/comm_traits.h"
#undef FLAGCX_CHECK_DEVICE_CC
#define FLAGCX_CHECK_DEVICE_CC 1
#define FLAGCX_COMM_TRAITS_CCL
namespace mock {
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
void check() {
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
}
int main() { mock::check(); }
""")
