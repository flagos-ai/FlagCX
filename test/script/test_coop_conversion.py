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
#define FLAGCX_DEVICE_INLINE_DECORATOR
#define FLAGCX_HOST_DEVICE_INLINE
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

    def test_xpu_cluster_membership_before_put_and_quiet(self):
        shmem = (API / "xshmem_comm_traits.h").read_text()
        selection = shmem[shmem.index("template <typename Coop>\nXSHMEM_DEVICE_INLINE bool usesCluster"):
                          shmem.index("} // namespace flagcxXshmemDevice")]
        put = shmem[shmem.index("    // ---- One-sided: put ----"):
                    shmem.index("    // ---- One-sided: putValue ----")]
        self.compile_and_run(r"""
#define FLAGCX_SIMT_WIDTH 16
#define FLAGCX_DEVICE_THREAD_FENCE()
#define FLAGCX_DEVICE_GLOBAL_PTR
#define FLAGCX_DEVICE_GLOBAL_PTR_CAST(T, ptr) reinterpret_cast<T *>(ptr)
#define XSHMEM_DEVICE_INLINE
enum flagcxDeviceScope_t {flagcxDeviceScopeSystem};
using flagcxDeviceMemoryOrder_t = int;
#include "kunlunxin_platform_traits.h"
using P = PlatformTraits<KunlunxinPlatform>;
int clusterQuiet = 0, coreQuiet = 0;
void quietCluster(int) { ++clusterQuiet; }
void quietCore(int) { ++coreQuiet; }
namespace flagcxXshmemDevice {
void threadFence() {}
uint64_t offset;
uint64_t symmetricOffset(void *) { return offset; }
""" + selection + r"""
}
using flagcxXshmemDevice::quietForCoop;
#define XSHMEM_FGP
using Team = int;
enum { flagcxDevPeerAccessWriteOnly };
struct Window {
  void *symBase;
  void *rawPtr;
  void *getPeerPointer(size_t d, int, int, int) { return (char *)symBase + d; }
  void *getLocalPointer(size_t s) { return (char *)rawPtr + s; }
};
int collective = 0, remote = 0, local = 0;
struct Net {
  int _dc;
  int resolvePE(int, int, int peer) const { return peer; }
  void remoteActionImpl(int, int) const { ++remote; }
  void localActionImpl(int) const { ++local; }
  void putImpl(int, float *, float *, size_t, int, int, int) const { ++collective; }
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
  uint32_t src[] = {9, 7, 8}, dst[] = {0, 0, 0};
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
  flagcxXshmemDevice::offset = 1ull << 31;
  store(P::CoopBlock{}, 4);
  assert(collective == 1 && dst[1] == 7 && !dst[0] && !dst[2]);
  assert(clusterQuiet == 65 && remote == 2 && local == 2);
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
        erased = platform[platform.index("struct PlatformCoop {"):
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
