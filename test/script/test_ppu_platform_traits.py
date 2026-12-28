"""Compile PPU traits without NVIDIA headers; SDK shims check API wiring only.

GPU intrinsics and memory visibility are exercised by device_api_traits.cu on
PPU CI. These host shims cannot validate HGGC lowering or device execution.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter


ROOT = Path(__file__).resolve().parents[2]
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")

RUNTIME = r"""
#pragma once
#include <cstdint>
#define __host__
#define __device__
#define __global__
#define __shared__
#define __forceinline__ inline
#define __constant__
struct Dim { unsigned x; Dim(unsigned value = 0) : x(value) {} };
static Dim threadIdx, blockIdx, blockDim{128}, gridDim{1};
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) {
  return uint4{x, y, z, w};
}
inline unsigned __ppu_read_laneid() { return threadIdx.x % 32; }
inline unsigned __ppu_read_lanemask_lt() { return (1u << __ppu_read_laneid()) - 1; }
static unsigned activeLanes = 0xffffffffu;
static bool uniform = true;
inline unsigned __activemask() { return activeLanes; }
inline bool __all_sync(unsigned mask, bool value) {
  if (mask != activeLanes) __builtin_trap();
  return uniform && value;
}
inline unsigned __popc(unsigned x) { return __builtin_popcount(x); }
static unsigned warpSyncCalls, blockSyncCalls, namedSyncCalls, lastWarpMask;
static int lastBarrierId, lastBarrierCount;
static unsigned bulkLoadCgCalls, bulkLoadCvCalls, bulkStoreCalls, remoteBulkStoreCalls;
inline uint4 __ppu_global_ldcg_bulk_b32x4(const void *base) {
  ++bulkLoadCgCalls;
  const unsigned *p = static_cast<const unsigned *>(base);
  const unsigned lane = __ppu_read_laneid();
  return make_uint4(p[lane], p[32 + lane], p[64 + lane], p[96 + lane]);
}
inline uint4 __ppu_global_ldcv_bulk_b32x4(const void *base) {
  ++bulkLoadCvCalls;
  const unsigned *p = static_cast<const unsigned *>(base);
  const unsigned lane = __ppu_read_laneid();
  return make_uint4(p[lane], p[32 + lane], p[64 + lane], p[96 + lane]);
}
inline void __ppu_global_stcg_bulk_b32x4(void *base, uint4 v) {
  ++bulkStoreCalls;
  unsigned *p = static_cast<unsigned *>(base);
  const unsigned lane = __ppu_read_laneid();
  p[lane] = v.x;
  p[32 + lane] = v.y;
  p[64 + lane] = v.z;
  p[96 + lane] = v.w;
}
inline void __ppu_remote_store_bulk_ncp_b32x4(void *base, uint4 v) {
  ++remoteBulkStoreCalls;
  unsigned *p = static_cast<unsigned *>(base);
  const unsigned lane = __ppu_read_laneid();
  p[lane] = v.x;
  p[32 + lane] = v.y;
  p[64 + lane] = v.z;
  p[96 + lane] = v.w;
}
inline void __ppu_remote_store_bulk_ncp_b32x4(void *base, uint4 v, int) {
  __ppu_remote_store_bulk_ncp_b32x4(base, v);
}
inline void __syncwarp(unsigned mask = 0xffffffffu) {
  ++warpSyncCalls; lastWarpMask = mask;
}
inline void __barrier_sync_count(int id, int count) {
  ++namedSyncCalls; lastBarrierId = id; lastBarrierCount = count;
}
inline void __syncthreads() { ++blockSyncCalls; }
inline void __threadfence_system() {}
inline void __threadfence() {}
inline void __threadfence_block() {}
inline uint64_t clock64() { static uint64_t ticks = 0; return ++ticks; }
inline unsigned __shfl_sync(unsigned, unsigned value, int) { return value; }
"""

ATOMIC = r"""
#pragma once
#include <atomic>
namespace hggc {
using std::memory_order;
using std::memory_order_relaxed;
using std::memory_order_acquire;
using std::memory_order_release;
using std::memory_order_acq_rel;
using std::memory_order_seq_cst;
enum thread_scope { thread_scope_system, thread_scope_device,
                    thread_scope_block, thread_scope_thread };
static thread_scope last_scope;
static int weak_failures = 0;
static uint64_t concurrent_value = 0;
inline int orderCode(memory_order order) {
  switch (order) {
    case memory_order_relaxed: return __ATOMIC_RELAXED;
    case memory_order_acquire: return __ATOMIC_ACQUIRE;
    case memory_order_release: return __ATOMIC_RELEASE;
    case memory_order_acq_rel: return __ATOMIC_ACQ_REL;
    default: return __ATOMIC_SEQ_CST;
  }
}
template <class T, thread_scope S> struct atomic_ref {
  T *p;
  explicit atomic_ref(T &value): p(&value) { last_scope = S; }
  T load(memory_order o) { return __atomic_load_n(p, orderCode(o)); }
  void store(T v, memory_order o) { __atomic_store_n(p, v, orderCode(o)); }
  T fetch_add(T v, memory_order o) { return __atomic_fetch_add(p, v, orderCode(o)); }
  T fetch_sub(T v, memory_order o) { return __atomic_fetch_sub(p, v, orderCode(o)); }
  T fetch_or(T v, memory_order o) {
    if (S == thread_scope_system) __builtin_trap();
    return __atomic_fetch_or(p, v, orderCode(o));
  }
  T fetch_and(T v, memory_order o) {
    if (S == thread_scope_system) __builtin_trap();
    return __atomic_fetch_and(p, v, orderCode(o));
  }
  T exchange(T v, memory_order o) { return __atomic_exchange_n(p, v, orderCode(o)); }
  bool compare_exchange_strong(T &e, T d, memory_order o) {
    memory_order f = o == memory_order_release ? memory_order_relaxed :
                    o == memory_order_acq_rel ? memory_order_acquire : o;
    return __atomic_compare_exchange_n(p, &e, d, false, orderCode(o), orderCode(f));
  }
  bool compare_exchange_weak(T &e, T d, memory_order s, memory_order f) {
    if (weak_failures > 0) {
      --weak_failures;
      __atomic_store_n(p, static_cast<T>(concurrent_value), __ATOMIC_RELAXED);
      e = __atomic_load_n(p, __ATOMIC_RELAXED);
      return false;
    }
    return __atomic_compare_exchange_n(p, &e, d, true, orderCode(s), orderCode(f));
  }
};
}
"""

PRELUDE = r"""
#include "device_utils.h"
struct InvalidCoop {};
#undef FLAGCX_DEVICE_TRAP
#define FLAGCX_DEVICE_TRAP() throw InvalidCoop{}
#include "device_api/platform_traits.h"
#include <cassert>
#include <type_traits>
#ifdef FLAGCX_NVIDIA_PLATFORM_TRAITS_H_
#error PPU must not include NVIDIA platform traits
#endif
#ifdef FLAGCX_NVIDIA_PTX_MEMORY_H_
#error PPU must not include NVIDIA PTX memory helpers
#endif
using P = PlatformTraits<PpuPlatform>;
static_assert(!std::is_same<P::CoopAny, PlatformCoop>::value, "PPU direct-dispatch CoopAny");
static_assert(std::is_standard_layout<P::CoopAny>::value &&
              std::is_trivially_copyable<P::CoopAny>::value, "CoopAny value semantics");
static_assert(sizeof(P::CoopAny) == 24 && alignof(P::CoopAny) == 8, "CoopAny ABI");
static_assert(sizeof(PlatformCompletionWord<PpuPlatform>::type) == 8, "completion width");
"""


@unittest.skipUnless(CXX, "C++ compiler required")
class PpuPlatformTraitsTest(unittest.TestCase):
    def compile_source(self, source, *, native=False, run=True, expect_success=True, extra_flags=()):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "hggc.h").write_text("")
            (tmp / "hggc_runtime.h").write_text("")
            if native:
                (tmp / "hggc_runtime.h").write_text(RUNTIME)
                (tmp / "hggc").mkdir()
                (tmp / "hggc/atomic").write_text(ATOMIC)
            cpp = tmp / "test.cpp"
            cpp.write_text(PRELUDE + source)
            cmd = [CXX, "-std=c++11", "-Wall", "-Wextra",
                   "-DUSE_PPU_ADAPTOR", f"-I{tmp}",
                   f"-I{ROOT / 'flagcx/adaptor/include'}",
                   f"-I{ROOT / 'flagcx/include'}",
                   f"-I{ROOT / 'flagcx/core/include'}",
                   *extra_flags,
                   str(cpp), "-o", str(tmp / "test")]
            if native:
                # Native HGGC marker without __CUDACC__: test detection of the
                # independent PPU branch, not NVIDIA-compatible preprocessing.
                cmd.insert(1, "-D__HGGCCC__")
            result = subprocess.run(cmd, text=True, capture_output=True)
            if not expect_success:
                self.assertNotEqual(result.returncode, 0, "unsupported contract compiled")
                return result.stderr
            self.assertEqual(result.returncode, 0, result.stderr)
            if run:
                executed = subprocess.run([str(tmp / "test")], text=True, capture_output=True)
                self.assertEqual(executed.returncode, 0, executed.stderr)
            return result.stderr

    def test_host_header_and_portable_operations(self):
        self.compile_source(r"""
int main() {
  P::CoopAny any(P::CoopThread{});
  assert(any.threadRank() == 0 && any.size() == 1);
  any.sync();
  P::CoopAny noop;
  assert(noop.threadRank() == 0 && noop.size() == 1);
  noop.sync();
  assert(P::Intrin::fullMask() == 0xffffffffull);
  assert(P::Intrin::byteSwap(uint32_t{0x12345678}) == 0x78563412u);
  assert(P::Intrin::funnelShiftRight(uint32_t{0x11223344}, uint32_t{0x55667788}, 8) == 0x88112233u);
  assert((P::Intrin::funnelShiftRight<uint64_t, flagcxDeviceFunnelShiftClamp>(1, 2, 64) == 2));
  assert(P::Clock::elapsedNs(100, 1600, 1500000) == 1000);
  assert(P::Clock::elapsedTicks(UINT64_MAX - 2, 4) == 7);
  assert(P::Clock::elapsedNs(0, 2000000, 1000000) == 2000000);
  uint32_t a = 42, b = 0;
  P::Intrin::copy<uint32_t, Scalar, Scalar, flagcxDeviceMemoryLocal, flagcxDeviceMemoryLocal>(&b, &a);
  assert(b == a);
}
""")

    def test_hggc_marker_and_atomic_contract(self):
        self.compile_source(r"""
#ifndef FLAGCX_PPU_DEVICE_COMPILE
#error Native HGGC must select PPU device definitions
#endif
template <typename T, flagcxDeviceScope_t Scope>
void checkAtomics() {
  T word = 0;
  P::Atomic::store<T, Scope>(&word, T{7}, flagcxDeviceMemoryOrderRelease);
  assert((P::Atomic::load<T, Scope>(&word, flagcxDeviceMemoryOrderAcquire) == 7));
  assert(hggc::last_scope == P::Atomic::toNativeScope(Scope));
  assert((P::Atomic::fetchAdd<T, Scope>(&word, T{2}, flagcxDeviceMemoryOrderRelaxed) == 7));
  assert((P::Atomic::fetchSub<T, Scope>(&word, T{1}, flagcxDeviceMemoryOrderSeqCst) == 9));
  assert((P::Atomic::fetchOr<T, Scope>(&word, T{1}, flagcxDeviceMemoryOrderSeqCst) == 8));
  assert((P::Atomic::fetchAnd<T, Scope>(&word, T{7}, flagcxDeviceMemoryOrderSeqCst) == 9));
  assert((P::Atomic::exchange<T, Scope>(&word, T{3}, flagcxDeviceMemoryOrderAcqRel) == 1));
  T expected = 0;
  assert((!P::Atomic::compareExchange<T, Scope>(&word, expected, T{5}, flagcxDeviceMemoryOrderAcqRel)));
  assert(expected == 3);
  assert((P::Atomic::compareExchange<T, Scope>(&word, expected, T{5}, flagcxDeviceMemoryOrderAcqRel)));
  assert((P::Atomic::fetchMax<T, Scope>(&word, T{11}, flagcxDeviceMemoryOrderAcqRel) == 5));
  assert((P::Atomic::fetchMax<T, Scope>(&word, T{2}, flagcxDeviceMemoryOrderRelaxed) == 11));
  assert(word == 11);
}
int main() {
  checkAtomics<uint32_t, flagcxDeviceScopeThread>();
  checkAtomics<uint32_t, flagcxDeviceScopeBlock>();
  checkAtomics<uint32_t, flagcxDeviceScopeDevice>();
  checkAtomics<uint32_t, flagcxDeviceScopeSystem>();
  checkAtomics<uint64_t, flagcxDeviceScopeThread>();
  checkAtomics<uint64_t, flagcxDeviceScopeBlock>();
  checkAtomics<uint64_t, flagcxDeviceScopeDevice>();
  checkAtomics<uint64_t, flagcxDeviceScopeSystem>();
  assert(P::Atomic::toNativeScope(flagcxDeviceScopeThread) == hggc::thread_scope_thread);
  assert(P::Atomic::toNativeScope(flagcxDeviceScopeBlock) == hggc::thread_scope_block);
  assert(P::Atomic::toNativeScope(flagcxDeviceScopeDevice) == hggc::thread_scope_device);
  assert(P::Atomic::toNativeScope(flagcxDeviceScopeSystem) == hggc::thread_scope_system);
  assert(P::Atomic::toNativeOrder(flagcxDeviceMemoryOrderAcquire) == hggc::memory_order_acquire);
  assert(P::Atomic::toNativeOrder(flagcxDeviceMemoryOrderRelease) == hggc::memory_order_release);
  assert(P::Atomic::toNativeOrder(flagcxDeviceMemoryOrderAcqRel) == hggc::memory_order_acq_rel);
  assert(P::Atomic::toNativeOrder(flagcxDeviceMemoryOrderRelaxed) == hggc::memory_order_relaxed);
  assert(P::Atomic::toNativeOrder(flagcxDeviceMemoryOrderSeqCst) == hggc::memory_order_seq_cst);
  for (unsigned lane = 0; lane < 32; ++lane) {
    threadIdx.x = lane;
    assert(P::Intrin::lane() == int(lane));
    assert(P::Intrin::lanemaskLt() == ((uint64_t{1} << lane) - 1));
    P::CoopTile<8> tile;
    assert(tile.threadRank() == int(lane % 8));
    assert(tile.laneMask() == (uint64_t{0xff} << (lane & ~7)));
  }
  alignas(16) unsigned char src[129], dst[129] = {};
  for (int i = 0; i < 129; ++i) src[i] = static_cast<unsigned char>(i + 1);
  for (int rank = 0; rank < 32; ++rank)
    P::Intrin::copyBytesStridedImpl(dst + 1, src + 1, 127, rank, 32);
  for (int i = 1; i < 128; ++i) assert(src[i] == dst[i]);
  assert(dst[0] == 0 && dst[128] == 0);
}
""", native=True)

    def test_coop_any_tiles_and_block_preserve_calling_thread_semantics(self):
        self.compile_source(r"""
void resetSync() { warpSyncCalls = blockSyncCalls = namedSyncCalls = 0; }
template <int N> void checkTile() {
  threadIdx.x = 0;
  P::CoopTile<N> group;
  P::CoopAny original(group), copied(original), assigned;
  assigned = original;
  for (unsigned tid = 0; tid < 128; ++tid) {
    threadIdx.x = tid;
    assert(copied.threadRank() == int(tid % N) && copied.size() == N);
    assert(assigned.threadRank() == group.threadRank() && assigned.size() == group.size());
    resetSync();
    copied.sync();
    assert(blockSyncCalls == 0 && namedSyncCalls == 0);
    assert(warpSyncCalls == (N > 1 ? 1u : 0u));
    if (N > 1) {
      unsigned base = (tid % 32) / N * N;
      assert(lastWarpMask == (((uint64_t{1} << N) - 1) << base));
    }
  }
}
int main() {
  checkTile<1>(); checkTile<2>(); checkTile<4>();
  checkTile<8>(); checkTile<16>(); checkTile<32>();
  threadIdx.x = 0;
  P::CoopAny original(P::CoopBlock{}), copied(original), assigned;
  assigned = original;
  for (unsigned tid = 0; tid < 128; ++tid) {
    threadIdx.x = tid;
    assert(copied.threadRank() == int(tid) && assigned.threadRank() == int(tid));
    assert(copied.size() == 128 && assigned.size() == 128);
    resetSync(); copied.sync();
    assert(blockSyncCalls == 1 && warpSyncCalls == 0 && namedSyncCalls == 0);
  }
  blockDim.x = 256; threadIdx.x = 145;
  assert(copied.threadRank() == 145 && copied.size() == 256);
  P::CoopAny noop;
  assigned = noop;
  resetSync(); assigned.sync();
  assert(assigned.threadRank() == 0 && assigned.size() == 1);
  assert(blockSyncCalls == 0 && warpSyncCalls == 0 && namedSyncCalls == 0);
}
""", native=True)

    def test_coop_any_lane_masks_and_named_barrier_parameters(self):
        self.compile_source(r"""
void resetSync() { warpSyncCalls = blockSyncCalls = namedSyncCalls = 0; }
int main() {
  const uint64_t masks[] = {0, 1, 0xffff, 0x55555555, 0x80000001, 0xffffffff};
  for (uint64_t mask : masks) {
    threadIdx.x = 0;
    P::CoopLanes group(mask);
    P::CoopAny original(group), copied(original), assigned;
    assigned = original;
    for (unsigned tid = 0; tid < 128; ++tid) {
      threadIdx.x = tid;
      int rank = __builtin_popcountll(mask & ((uint64_t{1} << (tid % 32)) - 1));
      assert(copied.threadRank() == rank && assigned.threadRank() == group.threadRank());
      assert(copied.size() == __builtin_popcountll(mask));
      assert(platformGroupMask(&copied,0) == mask);
      resetSync(); assigned.sync();
      assert(warpSyncCalls == 1 && lastWarpMask == mask);
      assert(blockSyncCalls == 0 && namedSyncCalls == 0);
    }
  }
  for (int first = 0; first < 3; ++first) {
    for (int tiles = 1; tiles <= 4 - first; ++tiles) {
      for (int id = 0; id <= 14; ++id) {
        threadIdx.x = 0;
        P::CoopTileSpan group(first, tiles, id);
        P::CoopAny original(group), copied(original), assigned;
        assigned = original;
        for (int tid = first * 32; tid < (first + tiles) * 32; ++tid) {
          threadIdx.x = tid;
          assert(copied.threadRank() == tid - first * 32 && copied.size() == tiles * 32);
          assert(assigned.threadRank() == group.threadRank() && assigned.size() == group.size());
          assert(platformGroupMask(&assigned,0) == 0);
          resetSync(); assigned.sync();
          assert(namedSyncCalls == 1 && lastBarrierId == 1 + id && lastBarrierCount == tiles * 32);
          assert(blockSyncCalls == 0 && warpSyncCalls == 0);
        }
      }
    }
  }
}
""", native=True)

    def test_vendor_barriers_preserve_coop_through_session_lifetime(self):
        # Extract production groups and all three specializations. The PCCL
        # shim records dispatch only; it does not simulate device barriers.
        traits = (ROOT / "flagcx/adaptor/include/device_api/ppu_pccl_comm_traits.h").read_text()
        groups = traits.split("  // ---- CoopBlock:", 1)[1].split(
            "#endif // FLAGCX_CHECK_DEVICE_CC", 1)[0]
        core = (ROOT / "flagcx/adaptor/include/device_api/flagcx_device_core.h").read_text()
        conversion = traits[traits.index("  // GIN consumes"):traits.index("  // ---- Action type")]
        public_groups = core.split("// ---- 6a.", 1)[1].split(
            "// ---- 6h. Free functions ----", 1)[0]
        barriers = traits.split("// PCCL 2.2.0 only supports Relaxed fences;", 1)[1].split(
            "#define FLAGCX_DEVICE_API_VENDOR", 1)[0]
        shim = r"""
#include <new>
#include <utility>
#include <vector>
#include <initializer_list>
template<class F> void expectInvalidCoop(F f) {
  try { f(); } catch (InvalidCoop &) { return; }
  assert(false && "invalid public group accepted");
}
struct SyncState {
  unsigned warp, block, named, mask;
  int id, count;
  bool operator==(SyncState const &s) const {
    return warp == s.warp && block == s.block && named == s.named &&
           mask == s.mask && id == s.id && count == s.count;
  }
};
void resetSync() {
  warpSyncCalls = blockSyncCalls = namedSyncCalls = lastWarpMask = 0;
  lastBarrierId = lastBarrierCount = 0;
}
SyncState syncState() {
  return {warpSyncCalls, blockSyncCalls, namedSyncCalls, lastWarpMask,
          lastBarrierId, lastBarrierCount};
}
template <typename Base> struct NativeGroup {
  Base group;
  NativeGroup() = default;
  template <typename... Args> explicit NativeGroup(Args... args): group(args...) {}
  int thread_rank() const { return group.threadRank(); }
  int size() const { return group.size(); }
  uint32_t laneMask() const { return static_cast<uint32_t>(group.laneMask()); }
  void sync() { group.sync(); }
};
using pcclCoopCta = NativeGroup<P::CoopBlock>;
template <int N> using pcclCoopTile = NativeGroup<P::CoopTile<N>>;
using pcclCoopWarpSpan = NativeGroup<P::CoopTileSpan>;
struct pcclCoopLanes: NativeGroup<P::CoopLanes> {
  uint32_t lmask;
  explicit pcclCoopLanes(uint32_t mask): NativeGroup(mask), lmask(mask) {}
};
struct pcclCoopAny {
  P::CoopAny group;
  pcclCoopAny() = default;
  template <typename G> pcclCoopAny(G g): group(g.group) {}
  int thread_rank() const { return group.threadRank(); }
  int size() const { return group.size(); }
  void sync() { group.sync(); }
};
struct pcclTeam_t {};
struct pcclDevComm { int lsaBarrier = 0, railGinBarrier = 0; };
struct pcclGin { pcclDevComm comm; };
struct pcclMultimemHandle_t {};
struct pcclTeamTagWorld {};
struct pcclTeamTagRail {};
pcclTeam_t pcclTeamLsa(pcclDevComm const &) { return {}; }
enum class pcclGinFenceLevel { Relaxed };
enum class flagcxDevNetFenceLevel { Relaxed, Put, Get };
struct flagcxTeamTagIntra {};
struct flagcxTeamTagInter {};
struct flagcxTeamTagWorld {};
struct Event { int kind, op, size, rank; SyncState sync; };
std::vector<Event> events;
template <typename G> void record(int kind, int op, G group) {
  resetSync(); group.sync();
  events.push_back({kind, op, group.size(), group.thread_rank(), syncState()});
}
template <typename G, int Kind> struct alignas(alignof(G)) SessionShim {
  G group;
  // Make storage requirements depend on the actual native coop type.
  char padding[48 + sizeof(G)];
  template <typename... Args> SessionShim(G g, Args...): group(g) {
    assert(reinterpret_cast<uintptr_t>(this) % alignof(SessionShim) == 0);
    record(Kind, 0, group);
  }
  ~SessionShim() { record(Kind, 4, group); }
  void arrive(G g, hggc::memory_order) { record(Kind, 1, g); }
  void wait(G g, hggc::memory_order) { record(Kind, 2, g); }
  void sync(G g, hggc::memory_order, pcclGinFenceLevel = pcclGinFenceLevel::Relaxed) {
    record(Kind, 3, g);
  }
};
template <typename G> struct pcclLsaBarrierSession: SessionShim<G, 0> {
  using SessionShim<G, 0>::SessionShim;
};
template <typename G> struct pcclGinBarrierSession: SessionShim<G, 1> {
  using SessionShim<G, 1>::SessionShim;
};
template <typename G> struct pcclBarrierSession: SessionShim<G, 2> {
  using SessionShim<G, 2>::SessionShim;
};
struct PpuPcclBackend {};
template <typename Backend> struct CommTraits;
template <typename Backend, typename Tag, typename Coop> struct Barrier;
template <> struct CommTraits<PpuPcclBackend> {
  using Intrin = P::Intrin;
  using Atomic = P::Atomic;
  struct Comm { pcclDevComm _impl; };
  struct Team { operator pcclTeam_t() const { return {}; } };
  struct Net { pcclGin _gin; };
  struct Multimem {};
"""
        checks = r"""
void checkEvents(int kind, std::initializer_list<int> ops, int size, int rank,
                 SyncState expected) {
  assert(events.size() == ops.size());
  unsigned i = 0;
  for (int op : ops) {
    Event const &e = events[i++];
    assert(e.kind == kind && e.op == op && e.size == size && e.rank == rank);
    assert(e.sync == expected);
  }
  events.clear();
}
template <typename G> void checkGroup(G group, int size, int rank) {
  assert(group.size() == size && group.threadRank() == rank);
  resetSync(); group.sync();
  SyncState expected = syncState();
  using API = CommTraits<PpuPcclBackend>;
  auto &native = API::toPccl(group._base);
  assert(&native == &group._base._impl);
  assert(native.thread_rank() == rank && native.size() == size);
  resetSync(); native.sync();
  assert(syncState() == expected);
  API::Comm comm;
  API::Net net;
  API::Team team;
  {
    Barrier<PpuPcclBackend, flagcxTeamTagIntra, G> b(group, comm, team, 0);
    b.arrive(); b.wait(); b.sync();
  }
  checkEvents(0, {0, 1, 2, 3, 4}, size, rank, expected);
  {
    Barrier<PpuPcclBackend, flagcxTeamTagInter, G> b(group, net, comm, team, 0, 3);
    b.sync();
  }
  checkEvents(1, {0, 3, 4}, size, rank, expected);
  {
    Barrier<PpuPcclBackend, flagcxTeamTagWorld, G> b(
        group, flagcxTeamTagWorld{}, net, comm, 0, false, 3);
    b.sync();
  }
  checkEvents(2, {0, 3, 4}, size, rank, expected);
  {
    Barrier<PpuPcclBackend, flagcxTeamTagWorld, G> b(
        group, flagcxTeamTagIntra{}, net, comm, 0, false, 0);
    b.sync();
  }
  checkEvents(0, {0, 3, 4}, size, rank, expected);
  {
    Barrier<PpuPcclBackend, flagcxTeamTagWorld, G> b(
        group, flagcxTeamTagInter{}, net, comm, 0, false, 3);
    b.sync();
  }
  checkEvents(2, {0, 3, 4}, size, rank, expected);
}
template <typename G> void checkTypedAndAny(G group, int size, int rank) {
  checkGroup(group, size, rank);
  checkGroup(flagcxCoopAny(group), size, rank);
}
int main() {
  {
    Barrier<PpuPcclBackend, flagcxTeamTagIntra, flagcxCoopAny> inactive;
    Barrier<PpuPcclBackend, flagcxTeamTagInter, flagcxCoopAny> noPeers;
    noPeers.sync();
  }
  assert(events.empty());
  for (unsigned tid : {32u, 47u}) {
    threadIdx.x = tid;
    checkTypedAndAny(flagcxCoopThread{}, 1, 0);
    checkTypedAndAny(flagcxCoopWarp{}, 32, tid % 32);
    checkTypedAndAny(flagcxCoopTile<8>{}, 8, tid % 8);
    checkTypedAndAny(flagcxCoopBlock{}, 128, tid);
  }
  threadIdx.x = 32;
  expectInvalidCoop([] { flagcxCoopTileSpan(0, 1, 0); });
  expectInvalidCoop([] { flagcxCoopTileSpan(1, 0, 0); });
  expectInvalidCoop([] { flagcxCoopTileSpan(1, 4, 0); });
  expectInvalidCoop([] { flagcxCoopTileSpan(1, 1, 256); });
  expectInvalidCoop([] { flagcxCoopTileSpan(1, 1, 16); });
  expectInvalidCoop([] { flagcxCoopTileSpan(1, 1, 15); });
  expectInvalidCoop([] { P::CoopTileSpan(1, 1, 15); });
  expectInvalidCoop([] { P::CoopTileSpan(1, 1, -1); });
  checkTypedAndAny(flagcxCoopTileSpan(1, 1, 14), 32, 0);
  expectInvalidCoop([] { flagcxCoopLanes(0); });
  expectInvalidCoop([] { flagcxCoopLanes(2); });
  for (unsigned lane : {0u, 3u, 31u}) {
    threadIdx.x = 32 + lane;
    checkTypedAndAny(flagcxCoopLanes(0x80000009u), 3,
                    __builtin_popcount(0x80000009u & ((1u << lane) - 1)));
  }
  for (unsigned tid : {32u, 65u}) {
    threadIdx.x = tid;
    checkTypedAndAny(flagcxCoopTileSpan(1, 2, 3), 64, tid - 32);
  }
  blockDim.x = 48;
  alignas(16) unsigned char src[512], dst[512] = {};
  for (auto &x : src) x = 17;
  for (unsigned tid = 32; tid < 48; ++tid) {
    threadIdx.x = tid;
    expectInvalidCoop([] { flagcxCoopWarp{}; });
    expectInvalidCoop([] { flagcxCoopLanes(0xffffffffu); });
    expectInvalidCoop([] { P::CoopLanes(0x10001u); });
    checkTypedAndAny(flagcxCoopTile<8>{}, 8, tid % 8);
    flagcxCoopAny tail(flagcxCoopLanes(0xffffu));
    P::CoopOps::copy(tail, dst, src, 512);
  }
  for (auto x : dst) assert(x == 17);
}
"""
        self.compile_source(
            shim + "  // ---- CoopBlock:" + groups + conversion + "\n};\n"
            "using DeviceAPI = CommTraits<PpuPcclBackend>;\n"
            "// ---- 6a." + public_groups +
            "// PCCL 2.2.0 only supports Relaxed fences;" + barriers + checks,
            native=True,
        )

    def test_invalid_orders_never_enter_native_ref(self):
        self.compile_source(r"""
#include <initializer_list>
int main() {
  using A = P::Atomic;
  uint64_t word = 17;
  int rejected = 0;
  hggc::last_scope = hggc::thread_scope_thread;
  for (auto order : {flagcxDeviceMemoryOrderRelease, flagcxDeviceMemoryOrderAcqRel,
                     flagcxDeviceMemoryOrderWeak}) {
    try { A::load(&word, order); } catch (InvalidCoop &) { ++rejected; }
  }
  for (auto order : {flagcxDeviceMemoryOrderAcquire, flagcxDeviceMemoryOrderAcqRel,
                     flagcxDeviceMemoryOrderWeak}) {
    try { A::store(&word, uint64_t{0}, order); } catch (InvalidCoop &) { ++rejected; }
  }
  try { A::fetchAdd(&word, uint64_t{1}, flagcxDeviceMemoryOrderWeak); }
  catch (InvalidCoop &) { ++rejected; }
  assert(rejected == 7 && word == 17 && hggc::last_scope == hggc::thread_scope_thread);
  hggc::weak_failures = 1;
  hggc::concurrent_value = 42;
  assert(A::fetchMax(&word, uint64_t{22}, flagcxDeviceMemoryOrderRelease) == 42);
  assert(word == 42 && hggc::weak_failures == 0);
}
""", native=True)

    def test_sdk_probe_and_default_backend_compile_with_native_api_shims(self):
        # Compile all device test bodies and the actual PPU default backend;
        # launch syntax/runtime execution still require the real PPU SDK.
        source = (ROOT / "test/kernel/ppu/device_api_traits.cu").read_text()
        source = source.split("#define SDK_CHECK", 1)[0]
        self.compile_source(source + "\nint main() {}\n", native=True, run=False)

    def test_two_sided_leader_reports_terminal_error(self):
        # The shim executes only the leader. The threaded FIFO test checks
        # result delivery to non-leaders and isolation between subgroups.
        self.compile_source(r"""
#define FLAGCX_DEVICE_COMPILE
#include "device_api/comm_traits.h"
int main() {
  DeviceAPI::Comm c{};
  uint64_t queue[flagcxFifoIdxData+3]={};
  queue[flagcxFifoIdxTerminalStatus] = flagcxRemoteError;
  queue[flagcxFifoIdxProducerState] = flagcxFifoProducerClosedMask<DeviceAPI::CompletionWord>();
  c.contextCount=1;
  c.fifoBuffers[0] = queue;
  DeviceAPI::Net n(c,0);
  threadIdx.x=32;
  assert(n.term(P::CoopWarp{})==flagcxRemoteError);
  assert(n.wait(P::CoopAny(P::CoopLanes(7)))==flagcxRemoteError);
  assert(n.wait(P::CoopAny(P::CoopTileSpan(1,2,1)))==flagcxRemoteError);
  threadIdx.x=0;
  assert(n.wait(P::CoopBlock{})==flagcxRemoteError);
}
""", native=True)

    def test_system_bitwise_atomics_retry_after_competing_update(self):
        self.compile_source(r"""
template <typename T> void checkRetry() {
  T word = 1;
  hggc::weak_failures = 1;
  hggc::concurrent_value = 16;
  assert(P::Atomic::fetchOr(&word, T{8}, flagcxDeviceMemoryOrderSeqCst) == 16);
  assert(word == 24);
  word = 15;
  hggc::weak_failures = 1;
  hggc::concurrent_value = 7;
  assert(P::Atomic::fetchAnd(&word, T{6}, flagcxDeviceMemoryOrderAcqRel) == 7);
  assert(word == 6);
  assert(P::Atomic::fetchOr(&word, T{0}, flagcxDeviceMemoryOrderRelease) == 6);
  assert(P::Atomic::fetchAnd(&word, T{6}, flagcxDeviceMemoryOrderAcquire) == 6);
}
int main() { checkRetry<uint32_t>(); checkRetry<uint64_t>(); }
""", native=True)

    def test_warp_bulk_intrin_coop_ops_and_ir_wrappers(self):
        self.compile_source(r"""
#undef FLAGCX_IR_EXTERN_C
#define FLAGCX_IR_EXTERN_C extern "C"
#define __clang_llvm_bitcode_lib__
#include <initializer_list>
#include "ppu/bulk_ir.h"
#include "flagcx_device_wrapper_impl.h"
static void resetBulkCounts() {
  bulkLoadCgCalls = bulkLoadCvCalls = bulkStoreCalls = remoteBulkStoreCalls = 0;
}
template <typename F>
static void runWarp(F fn) {
  for (unsigned lane = 0; lane < 32; ++lane) {
    threadIdx.x = lane;
    fn();
  }
}
int main() {
  alignas(512) unsigned char src[1200];
  alignas(512) unsigned char dst[1200];
  for (size_t i = 0; i < sizeof(src); ++i)
    src[i] = static_cast<unsigned char>((i * 37u + 11u) & 0xffu);

  // 1. Exact 512B multiple via CoopOps::copy<Global, Global>(CoopWarp): bulk only.
  for (auto &b : dst) b = 0;
  resetBulkCounts();
  runWarp([&] {
    P::CoopOps::copy<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryGlobal>(
        P::CoopWarp{}, dst, src, 1024);
  });
  assert(bulkLoadCgCalls == 64 && bulkLoadCvCalls == 0 &&
         bulkStoreCalls == 64 && remoteBulkStoreCalls == 0);
  for (size_t i = 0; i < 1024; ++i) assert(dst[i] == src[i]);
  assert(dst[1024] == 0);

  // 2. 512B aligned + 47B tail: 1 bulk chunk + strided tail fallback.
  for (auto &b : dst) b = 0;
  resetBulkCounts();
  runWarp([&] {
    P::CoopOps::copyBytes<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryGlobal>(
        P::CoopWarp{}, dst, src, 559);
  });
  assert(bulkLoadCgCalls == 32 && bulkStoreCalls == 32);
  for (size_t i = 0; i < 559; ++i) assert(dst[i] == src[i]);
  assert(dst[559] == 0);

  // 3. Receive + Remote via CoopOps::copy<Global, Global, true, true>(CoopWarp).
  for (auto &b : dst) b = 0;
  resetBulkCounts();
  runWarp([&] {
    P::CoopOps::copy<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryGlobal, true, true>(
        P::CoopWarp{}, dst, src, 512);
  });
  assert(bulkLoadCgCalls == 0 && bulkLoadCvCalls == 32 &&
         bulkStoreCalls == 0 && remoteBulkStoreCalls == 32);
  for (size_t i = 0; i < 512; ++i) assert(dst[i] == src[i]);

  // 4. Typed CoopOps::copy<uint32_t, Scalar, Scalar, Global, Global>(CoopWarp).
  for (auto &b : dst) b = 0;
  resetBulkCounts();
  runWarp([&] {
    P::CoopOps::copy<uint32_t, Scalar, Scalar, flagcxDeviceMemoryGlobal,
                     flagcxDeviceMemoryGlobal>(
        P::CoopWarp{}, reinterpret_cast<uint32_t *>(dst),
        reinterpret_cast<const uint32_t *>(src), 128);
  });
  assert(bulkLoadCgCalls == 32 && bulkStoreCalls == 32);
  for (size_t i = 0; i < 512; ++i) assert(dst[i] == src[i]);

  // 5. Unaligned Global pointers, non-warp Coop, and Scratchpad fall back cleanly.
  for (auto &b : dst) b = 0;
  resetBulkCounts();
  runWarp([&] {
    P::CoopOps::copyBytes<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryGlobal>(
        P::CoopWarp{}, dst + 16, src + 16, 512);
  });
  assert(bulkLoadCgCalls == 0 && bulkStoreCalls == 0);
  for (size_t i = 0; i < 512; ++i) assert(dst[16 + i] == src[16 + i]);
  assert(dst[0] == 0 && dst[528] == 0);

  for (auto &b : dst) b = 0;
  resetBulkCounts();
  for (unsigned tid = 0; tid < 128; ++tid) {
    threadIdx.x = tid;
    P::CoopOps::copy<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryGlobal>(
        P::CoopBlock{}, dst, src, 512);
  }
  assert(bulkLoadCgCalls == 0 && bulkStoreCalls == 0);
  for (size_t i = 0; i < 512; ++i) assert(dst[i] == src[i]);

  for (auto &b : dst) b = 0;
  resetBulkCounts();
  runWarp([&] {
    P::CoopOps::copy<flagcxDeviceMemoryScratchpad, flagcxDeviceMemoryGlobal>(
        P::CoopWarp{}, dst, src, 512);
  });
  assert(bulkLoadCgCalls == 0 && bulkStoreCalls == 0);
  for (size_t i = 0; i < 512; ++i) assert(dst[i] == src[i]);

  // 6. Triton/IR wrappers route through CoopOps::copy(CoopWarp).
  const int64_t dstAddr = reinterpret_cast<int64_t>(dst);
  const int64_t srcAddr = reinterpret_cast<int64_t>(src);
  for (auto &b : dst) b = 0;
  resetBulkCounts();
  runWarp([&] { flagcxCoopWarpCopy(dstAddr, srcAddr); });
  assert(bulkLoadCgCalls == 32 && bulkStoreCalls == 32 &&
         bulkLoadCvCalls == 0 && remoteBulkStoreCalls == 0);
  for (size_t i = 0; i < 512; ++i) assert(dst[i] == src[i]);

  for (auto &b : dst) b = 0;
  resetBulkCounts();
  runWarp([&] { flagcxCoopWarpCopyRecv(dstAddr, srcAddr); });
  assert(bulkLoadCvCalls == 32 && bulkStoreCalls == 32 &&
         bulkLoadCgCalls == 0 && remoteBulkStoreCalls == 0);
  for (size_t i = 0; i < 512; ++i) assert(dst[i] == src[i]);

  for (auto &b : dst) b = 0;
  resetBulkCounts();
  runWarp([&] { flagcxCoopWarpCopyRemote(dstAddr, srcAddr); });
  assert(bulkLoadCgCalls == 32 && remoteBulkStoreCalls == 32 &&
         bulkLoadCvCalls == 0 && bulkStoreCalls == 0);
  for (size_t i = 0; i < 512; ++i) assert(dst[i] == src[i]);

  for (auto &b : dst) b = 0;
  resetBulkCounts();
  runWarp([&] { flagcxCoopWarpCopyRecvRemote(dstAddr, srcAddr); });
  assert(bulkLoadCvCalls == 32 && remoteBulkStoreCalls == 32 &&
         bulkLoadCgCalls == 0 && bulkStoreCalls == 0);
  for (size_t i = 0; i < 512; ++i) assert(dst[i] == src[i]);
  for (auto &b : dst) b = 0;
  resetBulkCounts();
  runWarp([&] {
    flagcxCoopWarpAlignedStoreRemote(dstAddr, flagcxCoopWarpAlignedLoadLo(srcAddr),
                                     flagcxCoopWarpAlignedLoadHi(srcAddr));
    flagcxCoopWarpAlignedStore(dstAddr + 512, flagcxCoopWarpAlignedLoadRecvLo(srcAddr),
                               flagcxCoopWarpAlignedLoadRecvHi(srcAddr));
  });
  assert(bulkLoadCgCalls == 64 && bulkLoadCvCalls == 64 &&
         bulkStoreCalls == 32 && remoteBulkStoreCalls == 32);
  for (unsigned i = 0; i < 1024; ++i) assert(dst[i] == src[i % 512]);
  for (auto &b : dst) b = 0;
  resetBulkCounts();
  runWarp([&] {
    flagcxCoopWarpAlignedCopyRemote(dstAddr, srcAddr);
    flagcxCoopWarpAlignedCopyRecv(dstAddr + 512, srcAddr + 512);
  });
  assert(bulkLoadCgCalls == 32 && bulkLoadCvCalls == 32 &&
         bulkStoreCalls == 32 && remoteBulkStoreCalls == 32);
  for (unsigned i = 0; i < 1024; ++i) assert(dst[i] == src[i]);
  // A load followed by computation and two stores is not a memcpy.
  for (unsigned offset : {0u, 1u, 16u}) {
    for (auto &b : dst) b = 0;
    resetBulkCounts();
    runWarp([&] {
      const int64_t lo = flagcxCoopWarpLoadRecvLo(srcAddr + offset);
      const int64_t hi = flagcxCoopWarpLoadRecvHi(srcAddr + offset);
      const int64_t mask = static_cast<int64_t>(threadIdx.x + 1);
      flagcxCoopWarpStore(dstAddr + offset, lo ^ mask, hi ^ (mask << 32));
      flagcxCoopWarpStoreRemote(dstAddr + offset + 512, lo, hi);
    });
    assert(bulkLoadCvCalls == (offset ? 0 : 64));
    assert(bulkStoreCalls == (offset ? 0 : 32));
    assert(remoteBulkStoreCalls == (offset ? 0 : 32));
    for (unsigned i = 0; i < 512; ++i) {
      const unsigned word = i / 4, j = word / 32;
      const unsigned mask = i % 4 == 0 && (j == 0 || j == 3) ? word % 32 + 1 : 0;
      assert(dst[offset+i] == (src[offset+i] ^ mask));
      assert(dst[offset+512+i] == src[offset+i]);
    }
  }
  for (int mode = 0; mode < 2; ++mode) {
    uniform = mode != 0;
    activeLanes = mode ? 0xffffu : 0xffffffffu;
    resetBulkCounts();
    for (auto &b : dst) b = 0;
    runWarp([&] {
      if (!(activeLanes & (1u << threadIdx.x))) return;
      auto lo = flagcxCoopWarpLoadLo(srcAddr);
      auto hi = flagcxCoopWarpLoadHi(srcAddr);
      flagcxCoopWarpStoreRemote(dstAddr, lo, hi);
      flagcxCoopWarpCopy(dstAddr + 512, srcAddr);
    });
    assert(!bulkLoadCgCalls && !remoteBulkStoreCalls && !bulkStoreCalls);
    for (unsigned i = 0; i < 512; ++i) {
      const bool present = activeLanes & (1u << ((i / 4) % 32));
      assert(dst[i] == (present ? src[i] : 0));
      assert(dst[i+512] == src[i]);
    }
  }
  activeLanes = 0xffffffffu;
  resetBulkCounts();
  runWarp([&] {
    const auto v = P::CoopOps::load<Bulk16, Vector4, flagcxDeviceMemoryGlobal>(
        P::CoopWarp{}, reinterpret_cast<const Bulk16 *>(src) + threadIdx.x);
    P::CoopOps::store<Bulk16, Vector4, flagcxDeviceMemoryGlobal>(
        P::CoopWarp{}, reinterpret_cast<Bulk16 *>(dst) + threadIdx.x, v);
  });
  assert(!bulkLoadCgCalls && !bulkStoreCalls);
  for (unsigned i = 0; i < 512; ++i) assert(dst[i] == src[i]);

  flagcxDevComm comm;
  comm._commBase.rank = comm._commBase.intraRank = 0;
  comm._commBase.nRanks = comm._commBase.intraSize = 2;
  flagcxDevMem mem{};
  void *peers[] = {src, dst};
  DeviceAPI::SymPeerLayout layout[] = {{0,1024}, {0,1024}};
  auto &window = mem._winBase;
  window.mode = DeviceAPI::ASYMMETRIC;
  window.intraSize = 2;
  window.intraRank = 0;
  window.ipcBasePtrs = peers;
  window.symPeerLayouts = layout;
  window.viewSize = 1024;
  for (int peer : {0, 1}) {
    auto target = peer ? dst + 512 : src + 512;
    for (unsigned i = 0; i < 512; ++i) target[i] = 0;
    resetBulkCounts();
    runWarp([&] {
      flagcxDevPut(&comm, &mem, 512, &mem, 0, 512, FLAGCX_TEAM_INTRA, peer, 0,
                   FLAGCX_COOP_WARP, flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelaxed);
    });
    assert(bulkLoadCgCalls == 32 && bulkStoreCalls == (peer ? 0 : 32));
    assert(remoteBulkStoreCalls == (peer ? 32 : 0));
    for (unsigned i = 0; i < 512; ++i) assert(target[i] == src[i]);
  }
  resetBulkCounts();
  runWarp([&] {
    flagcxDevGet(&comm, &mem, 512, &mem, 512, 512, FLAGCX_TEAM_INTRA, 1, 0,
                 FLAGCX_COOP_WARP, flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelaxed);
  });
  assert(bulkLoadCgCalls == 32 && bulkStoreCalls == 32 && !remoteBulkStoreCalls);
  resetBulkCounts();
  for (unsigned tid = 0; tid < 128; ++tid) {
    threadIdx.x = tid;
    flagcxCoopMemcpy(FLAGCX_COOP_BLOCK, dst, src, 512);
  }
  assert(!bulkLoadCgCalls && !bulkStoreCalls && !remoteBulkStoreCalls);
}
""", native=True, extra_flags=("-D__HGGC_ARCH__=100", f"-I{ROOT / 'bindings/ir'}",
                             f"-I{ROOT / 'flagcx/adaptor/include/device_api'}"))

    def test_unsupported_contracts_fail_to_compile(self):
        cases = [
            ("int main() { return P::Clock::elapsedNs(0, 10); }", "deleted"),
            ("int main() { unsigned x = 0; P::Intrin::load<unsigned, Scalar, flagcxDeviceMemoryGlobal, flagcxDeviceMemoryOrderWeak, flagcxDeviceScopeSystem, flagcxDeviceMemoryAccessKindMmio>(&x); }", "MMIO"),
            ("int main() { P::CoopOps::AsyncCopyBatch b; P::CoopOps::copyAsync(P::CoopThread{}, b, (int*)0, (int*)0, 1); }", "not supported"),
            ("int main() { unsigned char a[512], b[512]; P::CoopOps::copyBytes<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryGlobal, false, true>(P::CoopBlock{}, b, a, 512); }", "CoopWarp"),
            ("int main() { unsigned char a[512], b[512]; P::CoopOps::copyBytes<flagcxDeviceMemoryScratchpad, flagcxDeviceMemoryGlobal, true, false>(P::CoopWarp{}, b, a, 512); }", "Global"),
        ]
        for source, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic):
                error = self.compile_source(source, run=False, expect_success=False)
                self.assertIn(diagnostic, error)

    def test_traits_probe_is_built_by_ppu_ci(self):
        result = subprocess.run(
            ["make", "-n", "-B", "-C", str(ROOT / "test/kernel/ppu"),
             "device_api_traits_run", "USE_PPU=1", "COMPILE_KERNEL=1"],
            text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("device_api_traits.cu", result.stdout)
        self.assertIn("-DUSE_PPU_ADAPTOR", result.stdout)
        self.assertIn("/bin/test_device_api_traits", result.stdout)
        for case in ("--atomic", "TEST_WIDTH", "--reject-broadcast trap", "for op in broadcast reduce"):
            self.assertIn(case, result.stdout)


class PpuKernelBuildRegressionTest(unittest.TestCase):
    """真实 Makefile 配合伪编译器验证增量构建，不依赖 PPU SDK。"""

    launchers = (
        "test_device_api_intra", "test_device_api_inter",
        "test_device_ir_intra", "test_device_ir_inter",
        "test_device_ir_unified_intra", "test_device_ir_unified_inter",
    )

    def setUp(self):
        self.maxDiff = None
        self.make = shutil.which("make")
        if not self.make:
            self.skipTest("需要 GNU Make")
        version = subprocess.check_output([self.make, "--version"], universal_newlines=True)
        if "GNU Make" not in version:
            self.skipTest("需要 GNU Make")
        # Make 3.81 使用秒级时间戳，普通源码更新需要隔开时间窗口。
        self.clock_delay = 1.05 if "GNU Make 3.81" in version else 0
        build = ROOT / "build"
        build.mkdir(exist_ok=True)
        self.sandbox = tempfile.TemporaryDirectory(
            prefix="ppu-make-check-", dir=os.environ.get("PPU_MAKE_TEST_TMPDIR", str(build))
        )
        self.addCleanup(self.sandbox.cleanup)
        self.root = Path(self.sandbox.name)
        self.project = self.root / "project"
        for name in (
            "test/make.inc", "makefiles/ppu.mk", "makefiles/device_api_backend.mk",
            "makefiles/device_api_backend_compat.mk", "test/kernel/Makefile",
            "test/kernel/ppu/Makefile", "test/unittest/device_api/Makefile",
            "test/kernel/include/device_kernel_dependencies.mk",
        ):
            target = self.project / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text((ROOT / name).read_text())
        sources = [
            "test/tools.cc", "test/kernel/ppu/device_api.cu",
            "test/kernel/ppu/device_ir.cu", "test/kernel/ppu/device_api_traits.cu",
            "test/kernel/ppu/gdr_visibility.cu",
            "test/kernel/include/device_api.h", "test/kernel/include/device_ir.h",
            "test/kernel/include/device_signal_test_layout.h",
            "test/kernel/include/flush_completion.h",
            "test/kernel/include/flush_completion_kernel.h",
            "flagcx/include/flagcx_kernel_core.h",
            "flagcx/core/include/global_comm.h",
            "flagcx/core/include/dev_comm_state.h",
            "flagcx/adaptor/include/device_api/flagcx_device_internal.h",
            "test/kernel/include/device_barrier_probe.h",
            "test/kernel/include/device_coop_test.h",
            "test/kernel/include/device_atomic_probe.h",
            "test/kernel/include/device_launch_status.h",
            "test/kernel/include/device_ir_barrier.cuh",
            "test/fixtures/device_api_test_session.hpp",
            "test/unittest/device_api/device_api_barrier.h",
            "test/unittest/device_api/device_api_inter_topology.h",
            "test/kernel/include/gdr_visibility_test.h",
            "test/kernel/include/gdr_visibility_test_kernel.cuh",
            "test/include/device_signal_test.h",
            "test/unittest/device_api/device_api_report.h",
            "test/unittest/device_api/device_api_test_buffer.h",
            "test/unittest/device_api/flush_completion.hpp",
            "flagcx/adaptor/include/device_utils.h",
        ] + ["test/unittest/device_api/" + name + ".cpp" for name in self.launchers]
        for name in sources:
            path = self.project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        include = self.root / "pccl/include"
        include.mkdir(parents=True)
        (include / "pccl_device.h").touch()
        self.log = self.root / "compiler.jsonl"
        self.compiler = self.root / "fake-compiler"
        self.alternate_compiler = self.root / "fake-compiler-alt"
        compiler_source = f"#!{sys.executable}\n" + '''\
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
output = Path(args[args.index("-o") + 1]).resolve()
entry = {"output": str(output), "args": args}
fd = os.open(os.environ["PPU_FAKE_COMPILER_LOG"], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
os.write(fd, (json.dumps(entry) + "\\n").encode())
os.close(fd)
if os.environ.get("PPU_FAKE_COMPILER_FAIL") == output.name:
    sys.exit(1)
if "-c" in args:
    assert any(Path(arg).suffix in (".cu", ".cpp", ".cc") for arg in args), args
else:
    for arg in args:
        assert not arg.endswith(".config") and "config_force" not in arg, args
        if arg.endswith(".o"):
            assert Path(arg).is_file(), args
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(entry))
'''
        for compiler in (self.compiler, self.alternate_compiler):
            compiler.write_text(compiler_source)
            compiler.chmod(0o700)
        self.env = {
            key: value for key, value in os.environ.items()
            if not key.startswith("USE_") and key not in (
                "MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES", "DEVICE_API_BACKEND",
                "PPU_HGCC_ARCH", "DEVICE_BITCODE_ARCH", "FORCE_DEFAULT_PATH",
            )
        }
        self.env["PPU_FAKE_COMPILER_LOG"] = str(self.log)

    def _entries(self):
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def _build(self, scope, config=None, targets=None, success=True, delay=True):
        if delay:
            time.sleep(self.clock_delay)
        parent = scope == "parent"
        directory = "test/unittest/device_api" if parent else "test/kernel/ppu"
        # 父级自定义 BUILDDIR 不得泄漏到共享 kernel 的输出路径。
        kernel_build = self.project / "test/kernel/ppu/build"
        values = {
            "USE_PPU": "1", "COMPILE_KERNEL": "1", "DEVICE_API_BACKEND": "default",
            "PPU_HGCC_ARCH": "ppu_10", "HGGC_BIN": str(self.compiler),
            "CXX": str(self.compiler), "PCCL_HOME": str(self.root / "pccl"),
            "PPU_SDK_ROOT": str(self.root / "sdk"),
            "MPI_HOME": str(self.root / "mpi"),
            "BUILDDIR": str(self.root / "host" if parent else kernel_build),
        }
        values.update(config or {})
        before = len(self._entries())
        result = subprocess.run(
            [self.make, "--no-print-directory", "-j4", "-C", str(self.project / directory)]
            + [f"{key}={value}" for key, value in values.items()]
            + (targets if targets is not None else ["mpi" if parent else "all"]),
            env=self.env, universal_newlines=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=60,
        )
        self.last_output = result.stdout
        if success:
            self.assertEqual(result.returncode, 0, result.stdout)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
        return self._entries()[before:]

    def _assert_outputs(self, entries, names):
        outputs = Counter(Path(entry["output"]).name for entry in entries)
        self.assertEqual(outputs, Counter(names), f"实际输出：{dict(outputs)}\n{self.last_output}")

    def _assert_backend(self, entries, vendor):
        wanted = "-DFLAGCX_COMM_TRAITS_CCL" if vendor else "-DFLAGCX_COMM_TRAITS_DEFAULT"
        unwanted = "-DFLAGCX_COMM_TRAITS_DEFAULT" if vendor else "-DFLAGCX_COMM_TRAITS_CCL"
        for entry in entries:
            if Path(entry["output"]).suffix == ".o" or "test_device_api_traits" in entry["output"]:
                self.assertIn("-DUSE_PPU_ADAPTOR", entry["args"])
                self.assertIn(wanted, entry["args"])
                self.assertNotIn(unwanted, entry["args"])

    def _traits_target(self):
        return str(self.project / "test/kernel/ppu/build/bin/test_device_api_traits")

    def _parent_outputs(self):
        return ["device_api.o", "device_ir.o", "tools.o"] + [
            name + ".o" for name in self.launchers
        ] + list(self.launchers)

    def test_leaf_backend_round_trip(self):
        targets = ["all", "gdr_visibility.o", self._traits_target()]
        for vendor in (0, 1, 0):
            config = {"DEVICE_API_BACKEND": "ccl" if vendor else "default"}
            entries = self._build("leaf", config, targets)
            self._assert_outputs(entries, ["device_api.o", "device_ir.o", "gdr_visibility.o",
                                           "test_device_api_traits"])
            self._assert_backend(entries, vendor)
            self.assertEqual(self._build("leaf", config, targets), [])

    def test_leaf_compiler_flags_architecture_and_includes(self):
        self._build("leaf")
        for key, value in (
            ("PPU_HGCC_ARCH", "ppu_15"),
            ("HGGC_BIN", str(self.alternate_compiler)),
            ("HGGC_COMPILE_FLAGS", "-x hg -std=c++17 -c -O2"),
            ("FLAGCX_INCLUDES", "-I/ppu-test-extra-include"),
            ("DEVICE_COMPILER_GENCODE", "-arch=ppu_15"),
            ("ADAPTOR_DEFINE", "-DUSE_PPU_ADAPTOR -DFLAGCX_COMM_TRAITS_DEFAULT -DTEST_CONFIG"),
        ):
            with self.subTest(variable=key):
                self._assert_outputs(self._build("leaf", {key: value}),
                                     ["device_api.o", "device_ir.o"])
                self.assertEqual(self._build("leaf", {key: value}), [])
                self._assert_outputs(self._build("leaf"), ["device_api.o", "device_ir.o"])

    def test_standalone_traits_configuration_and_link_changes(self):
        targets = [self._traits_target()]
        self._build("leaf", targets=targets)
        for config in (
            {"DEVICE_API_BACKEND": "ccl"}, {"PPU_HGCC_ARCH": "ppu_15"},
            {"HGGC_BIN": str(self.alternate_compiler)},
            {"FLAGCX_INCLUDES": "-I/ppu-test-extra-include"},
            {"DEVICE_COMPILER_GENCODE": "-arch=ppu_15"},
            {"ADAPTOR_DEFINE": "-DUSE_PPU_ADAPTOR -DFLAGCX_COMM_TRAITS_DEFAULT -DTEST_CONFIG"},
            {"DEVICE_LINK": "-L/ppu-test-lib -ltest-runtime"},
        ):
            with self.subTest(config=config):
                self._assert_outputs(self._build("leaf", config, targets), ["test_device_api_traits"])
                self.assertEqual(self._build("leaf", config, targets), [])
                self._assert_outputs(self._build("leaf", targets=targets), ["test_device_api_traits"])

    def test_link_only_changes_do_not_recompile_kernel_objects(self):
        targets = ["all", self._traits_target()]
        self._build("leaf", targets=targets)
        config = {"DEVICE_LINK": "-ltest-runtime"}
        self._assert_outputs(self._build("leaf", config, targets), ["test_device_api_traits"])
        self.assertEqual(self._build("leaf", config, targets), [])

    def test_partial_leaf_build_preserves_each_object_configuration(self):
        self._build("leaf")
        self._assert_outputs(self._build("leaf", {"DEVICE_API_BACKEND": "ccl"}, ["device_api.o"]),
                             ["device_api.o"])
        self._assert_outputs(self._build("leaf"), ["device_api.o"])
        self.assertEqual(self._build("leaf"), [])

    def test_parent_backend_round_trip(self):
        for vendor in (0, 1, 0):
            config = {"DEVICE_API_BACKEND": "ccl" if vendor else "default"}
            entries = self._build("parent", config)
            self._assert_outputs(entries, self._parent_outputs())
            self._assert_backend(entries, vendor)
            self.assertEqual(self._build("parent", config), [])

    def test_parent_configuration_changes(self):
        self._build("parent")
        for config, device_changed in (
            ({"PPU_HGCC_ARCH": "ppu_15"}, True),
            ({"HGGC_BIN": str(self.alternate_compiler)}, True),
            ({"CXXFLAGS": "-std=c++17 -O2 -DCOMPILE_KERNEL"}, False),
            ({"CXX": str(self.alternate_compiler)}, False),
            ({"FLAGCX_LINK": "-lflagcx-test-link"}, False),
        ):
            with self.subTest(config=config):
                names = self._parent_outputs()
                if not device_changed:
                    names = [name for name in names if name not in ("device_api.o", "device_ir.o")]
                self._assert_outputs(self._build("parent", config), names)
                self.assertEqual(self._build("parent", config), [])
                self._assert_outputs(self._build("parent"), names)

    def test_parent_rechecks_standalone_kernel_configuration(self):
        self._build("parent")
        self._assert_outputs(self._build("leaf", {"DEVICE_API_BACKEND": "ccl"}),
                             ["device_api.o", "device_ir.o"])
        entries = self._build("parent")
        self._assert_outputs(entries, ["device_api.o", "device_ir.o"] + list(self.launchers))
        self._assert_backend(entries, False)
        self.assertEqual(self._build("parent"), [])

    def test_parent_detects_kernel_source_change(self):
        self._build("parent")
        time.sleep(self.clock_delay)
        (self.project / "test/kernel/ppu/device_api.cu").write_text("// 触发源码更新\n")
        self._assert_outputs(self._build("parent"),
                             ["device_api.o", "test_device_api_intra", "test_device_api_inter"])
        self.assertEqual(self._build("parent"), [])

    def test_failed_kernel_compilation_is_retried_without_delay(self):
        self._build("leaf", delay=False)
        config = {"DEVICE_API_BACKEND": "ccl"}
        self.env["PPU_FAKE_COMPILER_FAIL"] = "device_api.o"
        self._build("leaf", config, success=False, delay=False)
        self.env.pop("PPU_FAKE_COMPILER_FAIL")
        self._assert_outputs(self._build("leaf", config, delay=False), ["device_api.o"])
        self.assertEqual(self._build("leaf", config, delay=False), [])

    def test_failed_traits_build_is_retried_without_delay(self):
        targets = [self._traits_target()]
        self._build("leaf", targets=targets, delay=False)
        config = {"DEVICE_API_BACKEND": "ccl"}
        self.env["PPU_FAKE_COMPILER_FAIL"] = "test_device_api_traits"
        self._build("leaf", config, targets, success=False, delay=False)
        self.env.pop("PPU_FAKE_COMPILER_FAIL")
        self._assert_outputs(self._build("leaf", config, targets, delay=False), ["test_device_api_traits"])
        self.assertEqual(self._build("leaf", config, targets, delay=False), [])

    def test_failed_configuration_switch_can_return_to_previous_backend(self):
        for target, name in (("device_api.o", "device_api.o"),
                             (self._traits_target(), "test_device_api_traits")):
            with self.subTest(target=target):
                self._build("leaf", targets=[target], delay=False)
                self.env["PPU_FAKE_COMPILER_FAIL"] = name
                self._build("leaf", {"DEVICE_API_BACKEND": "ccl"}, [target],
                            success=False, delay=False)
                self.env.pop("PPU_FAKE_COMPILER_FAIL")
                self._assert_outputs(self._build("leaf", targets=[target], delay=False), [name])
                self.assertEqual(self._build("leaf", targets=[target], delay=False), [])

    def test_makefile_changes_invalidate_outputs(self):
        targets = ["all", self._traits_target()]
        self._build("leaf", targets=targets)
        time.sleep(self.clock_delay)
        path = self.project / "test/kernel/ppu/Makefile"
        path.write_text(path.read_text() + "\n# 模拟构建规则更新\n")
        self._assert_outputs(self._build("leaf", targets=targets),
                             ["device_api.o", "device_ir.o", "test_device_api_traits"])
        self.assertEqual(self._build("leaf", targets=targets), [])

    def test_parent_fast_backend_switch_relinks_without_config_inputs(self):
        for vendor in (0, 1, 0):
            config = {"DEVICE_API_BACKEND": "ccl" if vendor else "default"}
            entries = self._build("parent", config, delay=False)
            self._assert_outputs(entries, self._parent_outputs())
            self._assert_backend(entries, vendor)
            self.assertEqual(self._build("parent", config, delay=False), [])


if __name__ == "__main__":
    unittest.main()
