"""Check the device Coop boundaries with host C++ shims, without a vendor SDK."""
import os
from pathlib import Path
import re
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


def declarations(path, first, following):
    """Keep SDK-dependent shims scoped to declarations, independent of comments."""
    source = path.read_text()

    def locate(signature, start=0):
        pattern = r"\s+".join(map(re.escape, signature.split()))
        match = re.compile(pattern).search(source, start)
        if not match:
            raise AssertionError(f"{path}: missing {signature}")
        return match.start()

    start = locate(first)
    return source[start:locate(following, start)]


@unittest.skipUnless(CXX, "C++ compiler required")
class CoopConversionTest(unittest.TestCase):
    def compile_and_run(self, source):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "probe"
            result = subprocess.run(
                [CXX, "-std=c++11", "-I", str(API), "-I", str(API.parent), "-x", "c++", "-", "-o", str(binary)],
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
        self.run_xshmem(source)

    def run_xshmem(self, source):
        with tempfile.TemporaryDirectory() as tmp:
            sdk = Path(tmp) / "xshmem"
            sdk.mkdir()
            (sdk / "xshmem.h").write_text(
                "typedef int xshmem_team_t; enum { XSHMEM_TEAM_INVALID, XSHMEM_TEAM_WORLD };")
            (sdk / "xshmemx.h").touch()
            kernel = Path(tmp) / "xpu/kernel"
            kernel.mkdir(parents=True)
            (kernel / "xtdk.h").touch()
            (kernel / "xtdk_io.h").touch()
            exe = Path(tmp) / "probe"
            root = API.parents[3]
            includes = [tmp, API, API.parent, root / "flagcx/include", root / "bindings/ir"]
            subprocess.run(
                [CXX, "-std=c++14", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                 "-D__global_ptr__=", "-D__device__=", "-D__global__=",
                 "-DFLAGCX_DEVICE_COMPILE", "-DUSE_KUNLUNXIN_ADAPTOR",
                 "-DFLAGCX_COMM_TRAITS_SHMEM", *[f"-I{i}" for i in includes],
                 "-x", "c++", "-", "-o", str(exe)], input=source, text=True, check=True)
            subprocess.run([str(exe)], check=True, timeout=15)

    def test_xpu_contiguous_copy_and_32_bit_limit(self):
        self.compile_and_run(r"""
#include <cstddef>
#define FLAGCX_SIMT_WIDTH 16
#define FLAGCX_DEVICE_THREAD_FENCE()
#define FLAGCX_DEVICE_GLOBAL_PTR
#define FLAGCX_ADAPTOR_DEVICE_UTILS_H_
#include "atomic_traits.h"
#define FLAGCX_DEVICE_GLOBAL_PTR_CAST(T, ptr) ((T *)(ptr))
// Model the xpu3 device ABI without allocating a multi-GiB buffer.
namespace xpu3 {
using size_t = uint32_t;
template<class> struct PlatformTraits;
#include "kunlunxin_platform_traits.h"
}
using Intrin = xpu3::PlatformTraits<xpu3::KunlunxinPlatform>::Intrin;
struct Source { char operator[](uint64_t) const { return 1; } };
struct Sink {
  uint64_t *next;
  char value;
  char &operator[](uint64_t i) {
    assert(i == *next);
    ++*next;
    return value;
  }
};
int main() {
  uint32_t src[65];
  for (unsigned i = 0; i < 65; ++i) src[i] = 0x12340000u + i;
  for (int size = 1; size <= 16; ++size) {
    for (uint32_t count = 0; count <= 65; ++count) {
      uint32_t dst[67] = {};
      uint32_t next = 0;
      for (int rank = 0; rank < size; ++rank) {
        Intrin::coopCopyBytes(dst + 1, src, count * 4, rank, size);
        next += count / size + (uint32_t(rank) < count % size);
        // Each core extends the copied prefix and leaves the guards alone.
        assert(dst[0] == 0);
        for (unsigned i = 0; i <= count; ++i)
          assert(dst[i + 1] == (i < next ? src[i] : 0));
      }
      assert(next == count);
    }
  }
  // Run the non-writers first so duplicate byte stores cannot go unnoticed.
  alignas(4) char input[72];
  for (int i = 0; i < 72; ++i) input[i] = char(i + 1);
  for (int s = 0; s < 4; ++s) {
    for (int d = 0; d < 4; ++d) {
      for (int n = 0; n <= 65; ++n) {
        alignas(4) char output[76] = {};
        for (int rank = 15; rank >= 0; --rank) {
          char *out = output + 4 + d;
          if (s == 0 && d == 0 && n % 4)
            Intrin::coopCopyBytes(out, input, n, rank, 16);
          else
            Intrin::coopCopyUnaligned(out, input + s, n, rank, 16);
          for (int i = 0; i < 76; ++i) {
            int j = i - 4 - d;
            bool copied = rank == 0 && j >= 0 && j < n;
            assert(output[i] == (copied ? input[s + j] : 0));
          }
        }
      }
    }
  }
  // Exercise the last few cores without allocating or walking 4 GiB.
  const int size = 1 << 30;
  for (uint64_t count = 0xfffffffcu; count <= UINT32_MAX; ++count) {
    uint64_t next = uint64_t(size - 4) * 4;
    for (int rank = size - 4; rank < size; ++rank)
      Intrin::coopCopyContiguous(Sink{&next, 0}, Source{}, count, rank, size);
    assert(next == count);
  }
}
""")

    def test_xpu_cluster_membership_before_put_and_quiet(self):
        views = (API.parents[3] / "bindings/ir/kunlunxin/ir_views.h").read_text()
        # The SDK init intrinsic is kernel-only. Compile the two real adapter
        # paths side by side, sharing the same host memory and mock SDK.
        adapters = views[views.index("using KlxCommPtr"):views.index("// One bind per kernel")]
        wrapper = (API.parents[3] / "bindings/ir/flagcx_device_wrapper_impl.h").read_text()
        adapters += wrapper[wrapper.index("FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC void\nflagcxIntraBarrierArriveS"):
                            wrapper.index("#elif FLAGCX_CHECK_DEVICE_CC")]
        source = r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <sys/mman.h>
#include <initializer_list>
#include "device_utils.h"
#undef FLAGCX_CHECK_DEVICE_CC
#define FLAGCX_CHECK_DEVICE_CC 1
#undef FLAGCX_DEVICE_TRAP
#undef FLAGCX_THREAD_IDX_X
#undef FLAGCX_BLOCK_DIM_X
#undef FLAGCX_DEVICE_SYNC_THREADS
#define FLAGCX_DEVICE_TRAP() throw Rejected{}
#define __builtin_trap() throw Rejected{}
#define FLAGCX_THREAD_IDX_X (::core)
#define FLAGCX_BLOCK_DIM_X cores
#define FLAGCX_DEVICE_SYNC_THREADS() (++syncs)
int core = 0, cores = 16, syncs = 0;
struct Rejected {};
template<class F> void reject(F call) {
  try { call(); } catch (Rejected &) { return; }
  assert(false && "invalid operation was accepted");
}
#include "device_api/platform_traits.h"

// Mock the SDK below the production Window, Net, and completion paths.
#define __xpu__
#define __shared_ptr__
#define assert_device assert
enum { XSHMEMI_LOCAL_BUF_LEN, XSHMEMI_THREADGROUP_CLUSTER,
       XSHMEMI_THREADGROUP_CORE, XSHMEM_SIGNAL_SET, XSHMEM_SIGNAL_ADD, XSHMEM_CMP_GE };
int clusterQuiet, coreQuiet, collective, lookups, translations;
bool pending, fenced;
uint64_t remote, *localCounter, beforeQuiet;
struct xshmemi_device_host_state_t {
  int my_pe;
  char *heap_base;
  char **peer_heap_base_remote_p2p;
} state;
auto get_xshmemi_device_state() { ++translations; return &state; }
void *get_xshmemi_local_buf() { return nullptr; }
int xshmem_my_pe() { return 0; }
int nPes = 2;
int xshmem_n_pes() { return nPes; }
int mapCopies;
void GM2LM(const void *src, void *dst, size_t n) {
  ++lookups;
  if (n == 4 * sizeof(int)) ++mapCopies;
  memcpy(dst, src, n);
}
uint64_t *lateTicket, *watchedShadow;
int acquired;
void mfence() {
  fenced = true;
  if (watchedShadow) {
    assert(*watchedShadow == 0);
    if (++acquired == 1) ++*lateTicket;
  }
}
unsigned quietPeers;
uint64_t *watchedTicket, quietSnapshots[2], *sentCursor, sentSnapshots[2];
unsigned numSnapshots;
template<int Scope> void xshmemi_quiet(int pe) {
  if (watchedTicket) {
    assert(numSnapshots < 2);
    sentSnapshots[numSnapshots] = *sentCursor;
    quietSnapshots[numSnapshots++] = *watchedTicket;
  }
  if (pe >= 0 && pe < 32) quietPeers |= 1u << pe;
  if (pending) assert(fenced && *localCounter == beforeQuiet);
  pending = false;
  ++(Scope == XSHMEMI_THREADGROUP_CLUSTER ? clusterQuiet : coreQuiet);
}
uint64_t *barrierState;
long barrierWords;
unsigned notified;
void xshmemx_signal_op(uint64_t *ptr, uint64_t ticket, int op, int pe) {
  if (barrierState) {
    assert(op == XSHMEM_SIGNAL_SET);
    const auto offset = ptr - barrierState;
    assert(offset > 0 && offset < barrierWords);
    notified |= 1u << pe;
    if (pe == 0) *ptr = ticket;
    return;
  }
  assert(!pending && pe == 1 && op == XSHMEM_SIGNAL_SET);
  remote = ticket;
}
void xshmemx_float_put_nbi_cluster(float *, float *, size_t, int) { ++collective; }
void xshmem_signal_wait_until(uint64_t *, int, uint64_t) { assert(false); }
void xshmem_fence() { assert(false); }
void xshmem_barrier_all() { assert(false); }
#define __clang_llvm_bitcode_lib__
#include "device_api/flagcx_device_core.h"
#undef __clang_llvm_bitcode_lib__
#include "flagcx_device_wrapper_impl.h"
using P = PlatformTraits<KunlunxinPlatform>;
using flagcxXshmemDevice::quietForCoop;
using Window = DeviceAPI::Window;
#undef FLAGCX_IR_EXTERN_C
#define FLAGCX_IR_EXTERN_C
namespace ir {
""" + adapters + r"""
}
int main() {
  // Exercise the real Unified IR dispatch for unaligned 4-byte multiples too.
  alignas(8) unsigned char source[72], dest[72];
  for (size_t i = 0; i < sizeof(source); ++i) source[i] = i + 1;
  for (size_t n = 0; n <= 65; ++n) {
    memset(dest, 0, sizeof(dest));
    for (core = 0; core < cores; ++core)
      flagcxCoopMemcpy(FLAGCX_COOP_BLOCK, dest+1, source+3, n, true);
    assert(!memcmp(dest+1, source+3, n) && !dest[0] && !dest[n+1]);
  }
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
  DeviceAPI::Team team{2,0,1};
  DeviceAPI::Comm dc{};
  int map[] = {0,1};
  uint64_t signals[FLAGCX_XSHMEM_SIGNAL_SLOTS(2)] = {};
  uint64_t counters[FLAGCX_XSHMEM_SIGNAL_SLOTS(2)] = {}, shadow = 0;
  dc.devStateHandle = &dc;
  dc.intraSize = dc.nRanks = 2;
  dc.intraPeMap = map;
  dc.signalBuffer = signals;
  dc.counterBuffer = counters;
  dc.signalCount = dc.counterCount = 1;
  dc.shadowBuffer = &shadow;
  auto &local = counters[2 * dc.nRanks];
  localCounter = &local;
  DeviceAPI::Net net(dc, 0);
  flagcxDevNet_SignalInc signal{0};
  flagcxDevNet_CounterInc count{0};
  flagcxDevNet_None none;
  // Reserve virtual space for the SDK's signed 32-bit offset boundary.
  // Only the final page is touched. Both simulated peers share its mapping.
  const size_t limit = size_t{1} << 31;
  char *heap = static_cast<char *>(mmap(nullptr, limit + 128, PROT_NONE,
                                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  assert(heap != MAP_FAILED);
  assert(mprotect(heap + limit, 128, PROT_READ | PROT_WRITE) == 0);
  char *peers[] = {heap,heap};
  state.peer_heap_base_remote_p2p = peers;
  auto setOffset = [&](size_t offset) {
    state.heap_base = peers[1] = heap + limit - offset;
  };
  setOffset(0);
  auto window = [&](void *ptr) { return Window{ptr, 12, ptr, map, 0, 2}; };
  auto dst = reinterpret_cast<uint32_t *>(heap + limit);
  auto src = dst + 4;
  src[0] = 9; src[1] = 7; src[2] = 8;
  Window from = window(src), to = window(dst);
  auto store = [&](P::CoopAny group, size_t bytes) {
    net.put(team, 1, to, 4, from, 4, bytes, signal, count, group, 0,
            flagcxDeviceScopeSystem, flagcxDeviceScopeSystem);
  };
  // An invalid group must be rejected before the first peer store, even
  // on the unaligned fallback where the first sync follows that store.
  reject([&] { store(P::CoopTile<8>{}, 3); });
  reject([&] { store(P::CoopLanes(0x29), 4); });
  reject([&] { store(P::CoopTile<32>{}, 4); });
  assert(!dst[1] && !remote && !local && !collective && !syncs);
  store(P::CoopThread{}, 4);
  assert(dst[1] == 7 && coreQuiet == 18 && remote == 1 && local == 1);
  dst[1] = 0;
  store(P::CoopBlock{}, 4);
  assert(collective == 1 && !dst[1]);
  setOffset(limit - 8);
  // Aligned eight-byte write starting four bytes below the 2 GiB limit.
  net.put(team, 1, to, 4, from, 4, 8, signal, count, P::CoopBlock{}, 0,
          flagcxDeviceScopeSystem, flagcxDeviceScopeSystem);
  assert(collective == 1 && dst[1] == 7);
  dst[1] = 0;
  setOffset(limit);
  store(P::CoopBlock{}, 4);
  assert(collective == 1 && dst[1] == 7 && !dst[0] && !dst[2]);
  assert(clusterQuiet == 67 && remote == 4 && local == 4);
  setOffset(0);
  auto a = heap + limit + 32, b = a + 24;
  Window shifted = window(a+1), input = window(b+1);
  assert(!shifted.isAligned(0,8) && shifted.isAligned(7,8));
  auto value = [&](size_t off) {
    net.putValue(team,1,shifted,off,uint64_t{42},signal,P::CoopThread{},0,
                 flagcxDeviceScopeSystem,flagcxDeviceScopeSystem);
  };
  reject([&] { value(0); });
  assert(!a[1] && remote == 4);
  value(7);
  assert(a[8] == 42 && remote == 5);
  b[1] = 31; b[4] = 42;
  auto copy = [&](size_t d, size_t s) {
    net.put(team,1,shifted,d,input,s,4,signal,count,P::CoopBlock{},0,
            flagcxDeviceScopeSystem,flagcxDeviceScopeSystem);
  };
  copy(0,0); assert(a[1] == 31);
  copy(3,0); assert(a[4] == 31);
  copy(0,3); assert(a[1] == 42 && collective == 1);
  copy(3,3); assert(collective == 2);
  const int before = lookups, initialTranslations = translations;
  auto empty = [&](P::CoopAny group, int peer, size_t d, size_t s, int actions) {
    auto put = [&](auto ra, auto la) {
      net.put(team,peer,to,d,from,s,0,ra,la,group,0,
              flagcxDeviceScopeSystem,flagcxDeviceScopeSystem);
    };
    if (actions == 0) put(none,none);
    if (actions == 1) put(signal,none);
    if (actions == 2) put(none,count);
    if (actions == 3) put(signal,count);
  };
  for (int block = 0; block < 2; ++block) {
    for (int actions = 0; actions < 4; ++actions) {
      for (int end = 1; end <= 3; ++end) {
        auto r = remote, l = local;
        int c = coreQuiet, b = clusterQuiet;
        beforeQuiet = l;
        pending = true; fenced = false;
        for (core = 0; core < (block ? cores : 1); ++core) {
          auto group = block ? P::CoopAny(P::CoopBlock{}) : P::CoopAny(P::CoopThread{});
          empty(group,1,(end & 1) ? 12 : 0,(end & 2) ? 12 : 0,actions);
        }
        core = 0;
        assert(!pending && fenced && remote == r + (actions & 1));
        assert(local == l + (actions >> 1));
        assert(coreQuiet == c + !block + (actions & 1) && clusterQuiet == b + (block ? cores : 0));
      }
    }
  }
  auto r = remote, l = local;
  int q = coreQuiet + clusterQuiet;
  Window invalid{};
  reject([&] {
    net.put(team,1,to,0,invalid,0,0,signal,count,P::CoopThread{},0,
            flagcxDeviceScopeSystem,flagcxDeviceScopeSystem);
  });
  reject([&] { empty(P::CoopThread{},1,13,0,3); });
  reject([&] { empty(P::CoopThread{},1,0,13,3); });
  reject([&] { empty(P::CoopThread{},-1,0,0,3); });
  reject([&] { empty(P::CoopThread{},2,0,0,3); });
  reject([&] { empty(P::CoopTile<8>{},1,0,0,3); });
  assert(lookups == before && collective == 2 && remote == r && local == l);
  assert(initialTranslations == translations && q == coreQuiet + clusterQuiet);
  reject([&] {
    net.put(team,1,to,12,from,0,1,signal,count,P::CoopThread{},0,
            flagcxDeviceScopeSystem,flagcxDeviceScopeSystem);
  });
  assert(remote == r && local == l && collective == 2);
  assert(!dst[0] && dst[1] == 7 && !dst[2]);
  const int initialLookups = lookups;
  for (int end = 0; end < 4; ++end) {
    int initialSyncs = syncs;
    fenced = false;
    net.get(team,0,from,(end & 1) ? 12 : 0,to,(end & 2) ? 12 : 0,0,P::CoopBlock{});
    assert(fenced && syncs == initialSyncs + 2);
  }
  net.get(team,0,from,12,to,12,0,P::CoopAny(P::CoopThread{}));
  reject([&] { net.get(team,1,from,0,to,0,0,P::CoopThread{}); });
  reject([&] { net.get(team,-1,from,12,to,0,0,P::CoopThread{}); });
  reject([&] { net.get(team,0,from,13,to,0,0,P::CoopThread{}); });
  reject([&] { net.get(team,0,from,0,to,13,0,P::CoopThread{}); });
  reject([&] { net.get(team,0,invalid,0,to,0,0,P::CoopThread{}); });
  reject([&] { net.get(team,0,from,0,to,0,0,P::CoopTile<8>{}); });
  assert(initialLookups == lookups && !dst[0] && dst[1] == 7 && !dst[2]);
  reject([&] { net.get(team,0,from,12,to,0,1,P::CoopThread{}); });
  net.get(team,0,from,0,to,0,4,P::CoopThread{});
  assert(dst[0] == src[0]);
  // Cross 2 GiB with two words per core. The store fallback must use
  // contiguous ranges too, even when both addresses are word aligned.
  setOffset(limit - 4);
  cores = 4;
  auto in = dst + 16;
  for (int i = 0; i < 8; ++i) { dst[i] = 0; in[i] = i + 1; }
  Window outWin = window(dst), inWin = window(in);
  outWin.allocSize = inWin.allocSize = 32;
  for (core = 0; core < cores; ++core) {
    net.put(team,1,outWin,0,inWin,0,32,none,none,P::CoopBlock{},0,
            flagcxDeviceScopeSystem,flagcxDeviceScopeSystem);
    for (int i = 0; i < 8; ++i)
      assert(dst[i] == (i < 2 * (core + 1) ? in[i] : 0));
  }
  assert(collective == 2);
  cores = 16;
  core = 0;
  state.peer_heap_base_remote_p2p = nullptr;
  assert(munmap(heap, limit + 128) == 0);

  // A receiver reset snapshots arrivals, leaving the sender's ticket intact.
  auto ticket = XshmemTicket::at(&dc, 0, 0);
  assert(ticket.base == signals && net.getSignalShadowPtr(0) == &shadow);
  assert(!XshmemTicket::at(&dc, 0, 1).base);
  const auto acquire = flagcxDeviceMemoryOrderAcquire;
  auto read = [&] { return net.readSignal(0, 64, acquire); };
  for (int generation = 0; generation < 4; ++generation) {
    const auto sent = signals[3];
    net.resetSignal(0);
    assert(!read() && !shadow && signals[3] == sent);
    ticket.publish(1, 1);
    ticket.publish(1, 1);
    assert(remote == sent + 2);
    ticket.publish(1, 3);
    ticket.publish(1, 3);
    assert(remote == sent + 8);
    signals[0] += 3;
    const auto replay = signals[1] + 5;
    signals[1] = replay;
    assert(read() == 8);
    signals[1] = replay;
    assert(read() == 8);
    uint64_t before = 0, delta = 0;
    net.waitSignalFollowShadow(P::CoopThread{}, 0, uint64_t(2), &before, &delta, 64, acquire);
    assert(before == 0 && delta == 8 && shadow == 8);
    net.waitSignalFollowShadow(P::CoopThread{}, 0, uint64_t(0), &before, &delta, 64, acquire);
    assert(before == 8 && delta == 0);
    net.resetCounter(0);
    assert(net.readCounter(0, 56, acquire) == 0 && read() == 8);
    net.resetSignal(0);
    signals[1] = replay;
    assert(read() == 0);
  }
  // The first acquire belongs to wait. A ticket arriving just afterwards
  // can only be included if the new snapshot is acquired before publication.
  ++signals[0];
  lateTicket = signals + 1;
  watchedShadow = &shadow;
  uint64_t oldShadow, arrived;
  net.waitSignalFollowShadow(P::CoopThread{}, 0, uint64_t(1), &oldShadow,
                             &arrived, 64, acquire);
  watchedShadow = nullptr;
  assert(acquired == 2 && !oldShadow && arrived == 2 && shadow == 2);
  fenced = false;
  net.waitSignalFollowShadow(P::CoopThread{}, 0, uint64_t(0), &oldShadow,
                             &arrived, 64, flagcxDeviceMemoryOrderRelaxed);
  assert(!fenced && oldShadow == 2 && !arrived);
  net.resetSignal(0);
  flagcxDevComm descriptor;
  descriptor._commBase = dc;
  descriptor._contextCount = 1;
  const auto sentBefore = signals[3];
  ir::flagcxDevSignalInc(&descriptor, FLAGCX_TEAM_INTRA, 1, 0, 3,
                          FLAGCX_COOP_THREAD, flagcxDeviceScopeSystem);
  assert(remote == sentBefore + 1);
  ticket.publish(1, 3);
  ir::flagcxDevSignalAdd(&descriptor, FLAGCX_TEAM_WORLD, 1, 0, 3, 0,
                          FLAGCX_COOP_THREAD, flagcxDeviceScopeSystem);
  assert(remote == sentBefore + 7);
  signals[1] += 4;
  ir::flagcxDevWaitSignal(&descriptor, 0, 4, 64, 0, FLAGCX_COOP_THREAD, acquire);
  assert(read() == 4 && ir::klxSignalState(&descriptor, 3, 0).ticket.value() == 4);
  net.increaseSignalShadow(0, 4);
  net.waitSignalMeetShadow(P::CoopThread{}, 0, 64, acquire);
  fenced = false;
  ir::flagcxDevWaitSignalMeetShadow(&descriptor, 3, 0, 64, FLAGCX_COOP_THREAD, acquire);
  assert(fenced && shadow == 4);
  net.resetCounter(0);
  assert(shadow == 4 && read() == 4);
  descriptor._commBase.shadowBuffer = nullptr;
  DeviceAPI::Net missing(descriptor._commBase, 0);
  reject([&] { missing.resetSignal(0); });
  reject([&] { ir::flagcxDevWaitSignalMeetShadow(&descriptor, 0, 0, 64,
                                                 FLAGCX_COOP_THREAD, acquire); });
  assert(shadow == 4 && read() == 4);
  reject([&] { ir::flagcxDevSignalInc(&descriptor, FLAGCX_TEAM_INTRA, 1, 1, 0,
                                       FLAGCX_COOP_THREAD, flagcxDeviceScopeSystem); });
  reject([&] { ir::flagcxDevWaitSignal(&descriptor, 0, 4, 64, 0, FLAGCX_COOP_THREAD,
                                       flagcxDeviceMemoryOrderRelease); });
  assert(remote == sentBefore + 7 && read() == 4);
  for (int ranks : {1,2,FLAGCX_XSHMEM_MAX_PES}) {
    const int words = 2*ranks + 2;
    static uint64_t samples[4*3*(2*FLAGCX_XSHMEM_MAX_PES+2)+2] = {};
    static uint64_t mirrors[4*3] = {};
    auto &c = descriptor._commBase;
    c.nRanks = ranks;
    c.signalCount = 3;
    c.signalBuffer = samples+1;
    c.shadowBuffer = mirrors;
    for (int contexts = 1; contexts <= 4; ++contexts) {
      descriptor._contextCount = contexts;
      for (int ctx = 0; ctx < contexts; ++ctx) {
        for (unsigned slot : {0u,2u}) {
          auto view = ir::klxSignalState(&descriptor, ctx+contexts, slot);
          DeviceAPI::Net native(c, ctx);
          const int idx = ctx*3 + slot;
          assert(view.ticket.base == samples+1+idx*words);
          assert(view.shadow == mirrors+idx && view.shadow == native.getSignalShadowPtr(slot));
          assert(view.ticket.baseline() == view.ticket.base + words-1);
          *view.shadow = 0;
          native.increaseSignalShadow(slot, 3);
          assert(view.progress().loadShadow() == 3);
        }
      }
    }
  }
  static uint64_t planes[FLAGCX_XSHMEM_BARRIER_STATE_WORDS] = {};
#if defined(__arch_xpu3__)
  // The same mapped transport must cover public INTRA Signal and its IR
  // entry without altering the local receive value or Shadow.
  uint64_t destSignals[FLAGCX_XSHMEM_SIGNAL_SLOTS(2)] = {};
  char *signalHeaps[] = {reinterpret_cast<char *>(signals),
                         reinterpret_cast<char *>(destSignals)};
  state.heap_base = signalHeaps[0];
  state.peer_heap_base_remote_p2p = signalHeaps;
  descriptor._commBase = dc;
  const auto initialSent = signals[3], initialValue = read(), initialShadow = shadow;
  net.signal(team, 1, signal, P::CoopThread{}, 0,
             flagcxDeviceScopeSystem, flagcxDeviceScopeSystem);
  ir::flagcxDevSignalAdd(&descriptor, FLAGCX_TEAM_INTRA, 1, 0, 3, 0,
                          FLAGCX_COOP_THREAD, flagcxDeviceScopeSystem);
  assert(destSignals[0] == initialSent + 4 && signals[3] == initialSent + 4);
  assert(read() == initialValue && shadow == initialShadow);
  state.peer_heap_base_remote_p2p = nullptr;
#endif
  barrierState = dc.gridSyncState = planes;
  constexpr auto arrivedOffset = FLAGCX_XSHMEM_BARRIER_ARRIVED;
  auto *arrivals = planes + arrivedOffset;
  barrierWords = sizeof(planes) / sizeof(planes[0]);
  using Bar = DeviceAPI::Barrier<flagcxTeamTagIntra, P::CoopThread>;
  const unsigned last = FLAGCX_DEVICE_CTA_COUNT - 1;
  const unsigned base = last * FLAGCX_XSHMEM_BARRIER_SLOTS;
  for (unsigned generation = 1; generation <= 4; ++generation) {
    Bar(P::CoopThread{}, dc, team, last).arrive(flagcxDeviceMemoryOrderRelease);
    assert(planes[base] == generation && arrivals[base] == generation);
    assert(planes[0] == 0 && arrivals[base+1] == generation - 1);
    arrivals[base+1] = generation;
    Bar(P::CoopThread{}, dc, team, last).wait(flagcxDeviceMemoryOrderAcquire);
  }
  Bar(P::CoopThread{}, dc, team, 0).arrive(flagcxDeviceMemoryOrderRelease);
  assert(planes[0] == 1 && planes[base] == 4);
  arrivals[1] = 1;
  Bar(P::CoopThread{}, dc, team, 0).wait(flagcxDeviceMemoryOrderAcquire);
  for (unsigned index : {last+1, UINT32_MAX})
    reject([&] { Bar(P::CoopThread{}, dc, team, index).sync(flagcxDeviceMemoryOrderAcqRel); });
  // The local pair is PE 0 and 2. World and local channel 0 must not
  // touch each other's generation even when reusing the same storage.
  dc.nRanks = 4;
  map[1] = 2;
  notified = 0;
  Bar(P::CoopThread{}, dc, team, 0).arrive(flagcxDeviceMemoryOrderRelease);
  assert(notified == 4 && planes[0] == 2 && arrivals[0] == 2);
  arrivals[2] = 1;
  Bar(P::CoopThread{}, dc, team, 0).wait(flagcxDeviceMemoryOrderAcquire);
  using World = DeviceAPI::Barrier<flagcxTeamTagWorld, P::CoopThread>;
  const auto world = 2 * FLAGCX_XSHMEM_BARRIER_STATE_STRIDE;
  arrivals[world+1] = arrivals[world+2] = arrivals[world+3] = 1;
  notified = 0;
  World(P::CoopThread{}, flagcxTeamTagWorld{}, net, dc, 0, false, 0).sync();
  assert(notified == 14 && arrivals[world] == 1 && planes[world] == 1 && planes[0] == 2);
  // PE 2 is local rank 1, but its strided INTER team starts at PE 0.
  dc.rank = 2;
  dc.intraRank = 1;
  using Inter = DeviceAPI::Barrier<flagcxTeamTagInter, P::CoopThread>;
  const auto inter = FLAGCX_XSHMEM_BARRIER_STATE_STRIDE;
  DeviceAPI::Team strided{2,1,2};
  arrivals[inter] = arrivals[inter+2] = 1;
  notified = 0;
  Inter(P::CoopThread{}, net, dc, strided, 0).sync();
  assert(notified == 1 && planes[inter] == 1 && planes[world] == 1);
  arrivals[inter] = arrivals[inter+2] = 2;
  notified = 0;
  World(P::CoopThread{}, flagcxTeamTagInter{}, net, dc, 0, false, 0).sync();
  assert(notified == 1 && planes[inter] == 2 && planes[0] == 2);
  dc.rank = dc.intraRank = 0;

  // The XPU bitcode view must use the same PE map and channel as the C++ path.
  descriptor._commBase = dc;
  notified = 0;
  const unsigned idx = 3;
  const auto off = idx * FLAGCX_XSHMEM_BARRIER_SLOTS;
  reject([&] { ir::flagcxIntraBarrierArriveS(&descriptor, FLAGCX_COOP_THREAD, idx,
                                             false, flagcxDeviceMemoryOrderAcquire); });
  reject([&] { ir::flagcxIntraBarrierSyncS(&descriptor, FLAGCX_COOP_THREAD, idx,
                                           false, flagcxDeviceMemoryOrderSeqCst); });
  assert(!notified && !planes[off]);
  ir::flagcxDevBarrierArrive(&descriptor, FLAGCX_TEAM_INTRA, idx, 0, FLAGCX_COOP_THREAD,
                             flagcxDeviceMemoryOrderRelease, flagcxDeviceScopeSystem);
  assert(notified == 4 && arrivals[off] == 1 && planes[off] == 1 && planes[0] == 2);
  arrivals[off+2] = 1;
  reject([&] { ir::flagcxIntraBarrierWaitS(&descriptor, FLAGCX_COOP_THREAD, idx,
                                           false, flagcxDeviceMemoryOrderRelease); });
  ir::flagcxDevBarrierWait(&descriptor, FLAGCX_TEAM_INTRA, idx, 0, FLAGCX_COOP_THREAD,
                           flagcxDeviceMemoryOrderAcquire, flagcxDeviceScopeSystem);

  // The only remote member is PE 2. Count data quiet separately from
  // the one mandatory quiet following the remote ticket SET.
  const auto initialQuiet = coreQuiet;
  arrivals[off+2] = 2;
  ir::flagcxIntraRendezvousS(&descriptor, FLAGCX_COOP_THREAD, idx, false,
                              flagcxDeviceMemoryOrderAcqRel);
  assert(coreQuiet == initialQuiet + 1 && arrivals[off] == 2);
  arrivals[off+2] = 3;
  ir::flagcxIntraBarrierRemoteSyncS(&descriptor, FLAGCX_COOP_THREAD, idx, false,
                                    flagcxDeviceMemoryOrderAcqRel);
  assert(coreQuiet == initialQuiet + 3 && arrivals[off] == 3);
  arrivals[off+2] = 4;
  ir::flagcxIntraBarrierSyncS(&descriptor, FLAGCX_COOP_THREAD, idx, false,
                              flagcxDeviceMemoryOrderRelaxed);
  assert(coreQuiet == initialQuiet + 6 && arrivals[off] == 4);

  // Non-contiguous world PEs. Both inner factors and the strided outer
  // factor must address only their own members, in team-relative order.
  auto sub = dc;
  int permuted[] = {4, 0, 6, 2};
  sub.intraSize = 4;
  sub.nRanks = 8;
  sub.intraPeMap = permuted;
  // INTRA rank 1 is PE 0. For distance 1 its target is PE 6 and
  // its incoming writer is PE 4. Ready and Done travel opposite ways.
  sub.intraRank = 1;
  sub.rank = 0;
  descriptor._commBase = sub;
  const unsigned stripe = 4;
  const auto stripeBase = stripe * FLAGCX_XSHMEM_BARRIER_SLOTS;
  const auto consumed = stripeBase + FLAGCX_XSHMEM_BARRIER_CONSUMED;
  auto exchange = [&](int distance, unsigned done) {
    ir::flagcxIntraPeerExchangeS(&descriptor, FLAGCX_COOP_THREAD, stripe,
                                 distance, done);
  };
  notified = quietPeers = 0;
  reject([&] { exchange(0, 0); });
  reject([&] { exchange(4, 0); });
  reject([&] { exchange(1, 2); });
  assert(!notified && !quietPeers);
#if defined(__arch_xpu3__)
  // Only PE 4 and PE 6 are remote partners. A missing mapping must
  // reject the phase before reserving a ticket or issuing a quiet.
  static uint64_t writer[FLAGCX_XSHMEM_BARRIER_STATE_WORDS] = {};
  static uint64_t target[FLAGCX_XSHMEM_BARRIER_STATE_WORDS] = {};
  char *remoteHeaps[9] = {};
  nPes = 8;
  state.heap_base = reinterpret_cast<char *>(planes);
  state.peer_heap_base_remote_p2p = remoteHeaps;
  reject([&] { exchange(1, 0); });
  assert(!planes[stripeBase+4] && !quietPeers);
  remoteHeaps[4] = reinterpret_cast<char *>(writer);
  remoteHeaps[6] = reinterpret_cast<char *>(target);
  const uint64_t epoch = uint64_t(1) << 32;
  planes[stripeBase+4] = planes[stripeBase+6] = epoch;
  const auto inbox = stripeBase + arrivedOffset;
  // Validate even an unrelated PE before sending. A fresh map is read
  // for each phase and a bad descriptor cannot consume a ticket.
  int invalidMap[4] = {4, 0, 6, 8};
  descriptor._commBase.intraPeMap = invalidMap;
  reject([&] { exchange(1, 0); });
  descriptor._commBase = sub;
  assert(planes[stripeBase+4] == epoch && !quietPeers);
  const int priorCopies = mapCopies;
  sentCursor = planes + stripeBase + 4;
  watchedTicket = writer + inbox;
#endif
  const int priorQuiet = coreQuiet;
  arrivals[stripeBase+6] = 1;
  exchange(1, 0);
#if defined(__arch_xpu3__)
  assert(!notified && quietPeers == (1u << 4));
  assert(mapCopies == priorCopies + 1 && planes[stripeBase+4] == epoch+1);
  assert(numSnapshots == 1 && quietSnapshots[0] == epoch+1);
  assert(writer[inbox] == epoch+1 && !target[inbox]);
  numSnapshots = 0;
  assert(sentSnapshots[0] == epoch+1);
  sentCursor = planes + stripeBase + 6;
  watchedTicket = target + inbox;
#else
  assert(notified == (1u << 4) && quietPeers == notified);
#endif
  assert(coreQuiet == priorQuiet + 1 && planes[consumed+6] == 1);
  notified = quietPeers = 0;
  arrivals[stripeBase+4] = 1;
  exchange(1, 1);
#if defined(__arch_xpu3__)
  assert(!notified && quietPeers == (1u << 6));
  // Data quiet must precede Done. The second quiet drains the new ticket.
  assert(mapCopies == priorCopies + 2 && planes[stripeBase+6] == epoch+1);
  assert(numSnapshots == 2 && !quietSnapshots[0] && quietSnapshots[1] == epoch+1);
  assert(sentSnapshots[0] == epoch && sentSnapshots[1] == epoch+1);
  assert(target[inbox] == epoch+1 && writer[inbox] == epoch+1);
  watchedTicket = nullptr;
#else
  assert(notified == (1u << 6) && quietPeers == notified);
#endif
  assert(coreQuiet == priorQuiet + 3 && planes[consumed+4] == 1);
  assert(!planes[stripeBase] && !planes[stripeBase+2]);
#if defined(__arch_xpu3__)
  // Simulate all block members and check that only the leader drains
  // the target. The last member consumes exactly one incoming ticket.
  const int priorClusterQuiet = clusterQuiet, priorSyncs = syncs;
  for (int done : {0, 1}) {
    arrivals[stripeBase+(done ? 4 : 6)] = 2;
    for (core = 0; core < cores; ++core)
      ir::flagcxIntraPeerExchangeS(&descriptor, FLAGCX_COOP_BLOCK, stripe,
                                   1, done);
    core = 0;
  }
  assert(syncs == priorSyncs + 4 * cores && clusterQuiet == priorClusterQuiet);
  assert(coreQuiet == priorQuiet + 6 && !notified);
  assert(writer[inbox] == epoch+2 && target[inbox] == epoch+2);
  assert(planes[consumed+4] == 2 && planes[consumed+6] == 2);

  // A full INTRA rendezvous must publish to both mapped peers and use
  // the SET fallback for PE 2. A second arrival from 4 cannot replace 6.
  const unsigned full = 5 * FLAGCX_XSHMEM_BARRIER_SLOTS;
  arrivals[full+4] = 2;
  arrivals[full+6] = arrivals[full+2] = 1;
  notified = quietPeers = 0;
  ir::flagcxIntraRendezvousS(&descriptor, FLAGCX_COOP_THREAD, 5, false,
                              flagcxDeviceMemoryOrderAcqRel);
  assert(notified == (1u << 2));
  assert(quietPeers == ((1u << 2) | (1u << 4) | (1u << 6)));
  assert(writer[full+arrivedOffset] == 1 && target[full+arrivedOffset] == 1);
  for (int pe : permuted)
    assert(planes[full+FLAGCX_XSHMEM_BARRIER_CONSUMED+pe] == 1);

  // Full cluster sync drains all four destinations before any arrival,
  // including the self copy. No caller can spend a future round's ticket.
  const auto startQuiet = coreQuiet, startSync = syncs;
  const unsigned fullBlock = 6 * FLAGCX_XSHMEM_BARRIER_SLOTS;
  notified = quietPeers = 0;
  arrivals[fullBlock+4] = 2;
  arrivals[fullBlock+6] = arrivals[fullBlock+2] = 1;
  for (core = 0; core < cores; ++core)
    ir::flagcxIntraBarrierSyncS(&descriptor, FLAGCX_COOP_BLOCK, 6, false,
                                 flagcxDeviceMemoryOrderAcqRel);
  core = 0;
  assert(coreQuiet == startQuiet + 4 + 3 && syncs == startSync + 3 * cores);
  assert(notified == (1u << 2));
  assert(quietPeers == ((1u << 0) | (1u << 2) | (1u << 4) | (1u << 6)));
  assert(writer[fullBlock+arrivedOffset] == 1 && target[fullBlock+arrivedOffset] == 1);
  for (int pe : permuted)
    assert(planes[fullBlock+FLAGCX_XSHMEM_BARRIER_CONSUMED+pe] == 1);
  assert(shadow == initialShadow && read() == initialValue);

  // One core short of three per member must fall back to the full
  // cluster quiet, without losing any cursor on the same channel.
  const int savedCores = cores, fallbackQuiet = clusterQuiet;
  cores = 3 * sub.intraSize - 1;
  arrivals[fullBlock+6] = arrivals[fullBlock+2] = 2;
  for (core = 0; core < cores; ++core)
    ir::flagcxIntraBarrierSyncS(&descriptor, FLAGCX_COOP_BLOCK, 6, false,
                                 flagcxDeviceMemoryOrderAcqRel);
  assert(clusterQuiet == fallbackQuiet + cores * sub.intraSize);
  for (int pe : permuted)
    assert(planes[fullBlock+FLAGCX_XSHMEM_BARRIER_CONSUMED+pe] == 2);
  assert(writer[fullBlock+arrivedOffset] == 2 && target[fullBlock+arrivedOffset] == 2);
  core = 0;
  cores = savedCores;

  // Larger teams retain the global map and validate the last member too.
  int largeMap[] = {4, 0, 6, 2, 1, 3, 5, 7, 9};
  descriptor._commBase.intraPeMap = largeMap;
  descriptor._commBase.nRanks = descriptor._commBase.intraSize = nPes = 9;
  const int beforeLarge = mapCopies;
  reject([&] { exchange(1, 0); });
  largeMap[8] = 8;
  arrivals[stripeBase+6] = 3;
  exchange(1, 0);
  assert(writer[inbox] == epoch+3 && planes[consumed+6] == 3);
  assert(mapCopies == beforeLarge);
  state.peer_heap_base_remote_p2p = nullptr;
  nPes = 8;
#endif
  descriptor._commBase = dc;

  for (int group : {0,1}) {
    sub.intraRank = group * 2 + 1;
    sub.rank = permuted[sub.intraRank];
    DeviceAPI::Team pair{2,1,1};
    const int channel = group + 1;
    uint64_t *row = planes + channel * FLAGCX_XSHMEM_BARRIER_SLOTS;
    notified = 0;
    Bar bar({}, sub, pair, channel);
    assert(bar.state && bar.pe(0) == permuted[group*2] && bar.pe(1) == sub.rank);
    bar.arrive(flagcxDeviceMemoryOrderRelease);
    assert(notified == (1u << bar.pe(0)) && row[sub.rank] == 1);
    assert(row[arrivedOffset+sub.rank] == 1);
    row[arrivedOffset+bar.pe(0)] = 1;
    Bar({}, sub, pair, channel).wait(flagcxDeviceMemoryOrderAcquire);
  }
  Bar outer({}, sub, DeviceAPI::Team{2,1,2}, 3);
  assert(outer.state && outer.pe(0) == 0 && outer.pe(1) == 2);
  Bar reversed({}, sub, DeviceAPI::Team{2,0,-1}, 3);
  assert(reversed.state && reversed.pe(0) == 2 && reversed.pe(1) == 6);
  notified = 0;
  for (auto bad : {DeviceAPI::Team{2,0,1}, DeviceAPI::Team{2,1,0},
                   DeviceAPI::Team{3,2,INT32_MAX}})
    reject([&] { Bar({}, sub, bad, 3).arrive(flagcxDeviceMemoryOrderRelease); });
  assert(!notified && planes[off] == 4);
  sub.intraSize = 2;
  sub.rank = 6;
  const auto channel = inter + FLAGCX_XSHMEM_BARRIER_SLOTS;
  arrivals[channel+4] = arrivals[channel+6] = 1;
  Inter({}, net, sub, DeviceAPI::Team{2,1,2}, 1).sync();
  assert(notified == 16 && planes[channel+6] == 1);
  notified = 0;
  reject([&] { Inter({}, net, sub, DeviceAPI::Team{2,1,1}, 1).sync(); });
  assert(!notified && planes[channel+6] == 1);
  auto strong = [&](flagcxDevNetFenceLevel f) {
    reject([&] { World(P::CoopThread{}, flagcxTeamTagWorld{}, net, dc,
                       0, false, 0).sync(flagcxDeviceMemoryOrderAcqRel, f); });
    assert(planes[world] == 1);
  };
  strong(flagcxDevNetFenceLevel::Put);
  strong(flagcxDevNetFenceLevel::Get);
  strong(flagcxDevNetFenceLevel::Put | flagcxDevNetFenceLevel::Get);
  dc.gridSyncState = nullptr;
  reject([&] { Bar(P::CoopThread{}, dc, team, 0).sync(flagcxDeviceMemoryOrderAcqRel); });
}
"""
        self.run_xshmem(source)
        self.run_xshmem("#define __arch_xpu3__ 1\n" + source)

    @unittest.skipUnless("clang" in str(CXX), "Clang address spaces required")
    def test_directional_windows_and_xpu_ir_offset(self):
        helpers = declarations(API / "comm_traits.h",
                               "static FLAGCX_HOST_DEVICE_INLINE_FUNC bool flagcxValidAccessIntent",
                               "template <typename Impl> struct CommTraits")

        def window(backend):
            return declarations(API / f"{backend}_comm_traits.h",
                                "struct Window {", "struct Comm {")

        ir = API.parents[3] / "bindings/ir"
        route = declarations(ir / "flagcx_device_unified_ir_impl.h",
                             "enum class flagcxTransferRoute",
                             "template <class Action>\nstatic FLAGCX_DEVICE_INLINE_FUNC bool flagcxValidAction")
        view = declarations(ir / "kunlunxin/ir_views.h", "struct KlxMemView",
                            "static FLAGCX_DEVICE_INLINE_FUNC flagcxTeam klxTeamFromKind")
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
        tile = declarations(API / "enflame_platform_traits.h",
                            "template <int N> struct CoopTile", "struct CoopTileSpan")
        convert = declarations(API / "eccl_comm_traits.h",
                               "FLAGCX_DEVICE_INLINE_FUNC static ecclCoopCta &toEccl",
                               "FLAGCX_DEVICE_INLINE_FUNC static ecclGin_None")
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
        traits = API / "nccl_comm_traits.h"
        groups = declarations(traits, "using CoopBlock =", "#endif")
        convert = declarations(traits, "FLAGCX_DEVICE_INLINE_FUNC static ncclCoopWarpSpan &",
                               "FLAGCX_DEVICE_INLINE_FUNC static ncclGin_None")
        erased = declarations(API / "platform_traits.h",
                              "template <typename Coop> FLAGCX_DEVICE_INLINE_FUNC auto platformLaneMask",
                              "template <typename Coop> struct PlatformTileWidth")
        follow = declarations(traits, "template <typename Uint>",
                              "FLAGCX_DEVICE_INLINE_FUNC uint64_t * getSignalShadowPtr")
        barriers = declarations(traits, "template <typename Coop> struct Barrier<NcclBackend,",
                                "#endif")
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
