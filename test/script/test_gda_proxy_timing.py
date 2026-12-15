"""Check the real benchmark kernel's timing boundary without CUDA or a NIC."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")


@unittest.skipUnless(CXX, "C++ compiler required")
class GdaProxyTiming(unittest.TestCase):
    def test_actual_kernel_excludes_copy_barriers_and_validation(self):
        source = (ROOT / "test/kernel/nvidia/gda_proxy_benchmark.cu").read_text()
        kernel_start = source.index("void alltoall(")
        helpers = source[source.index("namespace {") + len("namespace {"):
                         source.rfind("template <typename Coop>", 0,
                                      kernel_start)]
        kernel = source[source.index("void alltoall("):
                        source.index("} // namespace")]
        kernel = helpers + "template<typename Coop>\n" + kernel
        # The extracted host fixture cannot use CUDA's nonportable "l" constraint.
        cuda_constraint = '"l"(checksum)'
        self.assertEqual(kernel.count(cuda_constraint), 1)
        kernel = kernel.replace(cuda_constraint, '"r"(checksum)', 1)
        harness = r"""
#include <cassert>
#define FLAGCX_DEVICE_INLINE_DECORATOR
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <type_traits>
static uint64_t ticks, reads, loads, barriers, writes, warmLoads, checkedLoads;
static uint64_t selfWrites, peerWrites, notifications, copies;
static bool validating, waited, flushed;
struct NvidiaPlatform {};
template<class> struct PlatformTraits {
  struct Clock {
    static uint64_t now() { assert(!validating); ++reads; return ticks; }
    static uint64_t elapsedNs(uint64_t a, uint64_t b) { return b - a; }
  };
};
enum { Scalar, flagcxDeviceMemoryGlobal, flagcxDeviceMemoryOrderWeak,
       flagcxDeviceMemoryOrderAcqRel, flagcxDeviceMemoryOrderRelaxed };
struct Thread {};
struct flagcxCoopBlock {
  int _base = 0;
  unsigned threadRank() const { return 0; }
  unsigned size() const { return 1; }
  void sync() { ++ticks; }
};
struct flagcxCoopThread {};
struct flagcxCoopWarp : flagcxCoopBlock {};
struct flagcxDevNet_None {};
enum class GdaProxyPutScope { Thread, Warp, Block };
struct flagcxDevNet_SignalInc { int slot; };
struct flagcxDevMem {
  uint8_t *data;
  int _winBase = 0;
  void *getRawPtr() const { return data; }
};
struct flagcxDevComm {
  bool gda;
  int getRank() const { return 0; }
  int getSize() const { return 2; }
};
struct Team { int _teamBase = 0; };
using flagcxTeam = Team;
Team flagcxTeamWorld(flagcxDevComm) { return {}; }
struct Context { bool useGda; };
struct flagcxDevNet {
  bool gda;
  flagcxDevNet(flagcxDevComm c, int) : gda(c.gda) {}
  Context context() const { return {gda}; }
  uint64_t readSignal(int) { return 0; }
  void notify(flagcxDevNet_None) {}
  void notify(flagcxDevNet_SignalInc) { ++notifications; }
  template<class RA, class LA, class Coop>
  void put(Team, int peer, flagcxDevMem, size_t, flagcxDevMem, size_t, size_t,
           RA ra, LA, Coop coop) {
    ticks += 10; ++writes; notify(ra);
    if (peer == 0) ++selfWrites; else ++peerWrites;
    if constexpr (!std::is_same<Coop, flagcxCoopThread>::value) coop.sync();
  }
  template<class... Args> void signal(Args...) { ticks += 3; ++notifications; }
  void waitSignal(flagcxCoopBlock coop, int, uint64_t expected) {
    assert(notifications == expected);
    coop.sync(); ticks += 20; waited = true; coop.sync();
  }
  void flush(flagcxCoopBlock coop) {
    coop.sync(); assert(waited); ticks += 30; flushed = true; coop.sync();
  }
};
namespace DeviceAPI {
using CoopThread = Thread;
struct CoopOps {
  static void copy(int, uint8_t *dst, const uint8_t *src, size_t bytes) {
    assert(reads == 0 && barriers == 0 && !waited && !flushed);
    ++copies; ticks += 500; std::memcpy(dst, src, bytes);
  }
  template<class T, int, int, int> static T load(Thread, const uint8_t *p) {
    assert(validating);
    if (waited) {
      assert(flushed && barriers == 1);
      ++checkedLoads;
    } else {
      assert(!flushed && barriers == 0);
      ++warmLoads;
    }
    ++loads; ticks += 100; return *p;
  }
};
struct Atomic {
  static void fetchAdd(uint64_t *p, uint64_t v, int) { *p += v; }
};
}
struct flagcxTeamTagWorld {};
enum class flagcxDevNetFenceLevel { Relaxed };
template<class, class> struct flagcxDevBarrier {
  flagcxDevBarrier(flagcxCoopBlock, flagcxTeamTagWorld, flagcxDevNet &, int) {}
  void sync(int, flagcxDevNetFenceLevel) {
    flagcxCoopBlock{}.sync();
    if (barriers++) assert(flushed && (!validating || reads == 0));
    ticks += 1000;
    flagcxCoopBlock{}.sync();
  }
};
""" + kernel + r"""
template<class Coop> void run() {
  for (bool gda : {false, true})
    for (bool chunk : {false, true}) {
      uint8_t send[32]{}, recv[32]{};
      ticks = reads = loads = barriers = writes = warmLoads = checkedLoads = 0;
      selfWrites = peerWrites = notifications = copies = 0;
      validating = waited = flushed = false;
      uint64_t elapsed = 0;
      alltoall<Coop>({send}, {recv}, 16, 8, {gda}, nullptr, chunk, &elapsed);
      // Only remote puts are timed; self copy and rank barriers are excluded.
      assert(elapsed == 77u + (chunk ? 0u : 3u) +
          (std::is_same_v<Coop, flagcxCoopWarp> ? 2u : 0u));
      assert(reads == 2 && loads == 0 && writes == 2 && barriers == 2);
      assert(copies == 1 && selfWrites == 0 && peerWrites == 2);
      assert(ticks > elapsed + 2500);
      ticks = reads = loads = barriers = writes = warmLoads = checkedLoads = 0;
      selfWrites = peerWrites = notifications = copies = 0;
      validating = true; waited = flushed = false;
      uint64_t wrong = 0;
      alltoall<Coop>({send}, {recv}, 16, 8, {gda}, &wrong, chunk, nullptr);
      assert(reads == 0 && loads == 64 && writes == 2 && barriers == 2);
      assert(copies == 1 && selfWrites == 0 && peerWrites == 2);
      assert(warmLoads == 32 && checkedLoads == 32);
      assert(wrong > 0); // Deliberately absent remote payload is detected.
    }
}
int main() {
  run<flagcxCoopThread>();
  run<flagcxCoopWarp>();
  run<flagcxCoopBlock>();
}
"""
        with tempfile.TemporaryDirectory() as directory:
            cpp = Path(directory) / "timing.cpp"
            binary = Path(directory) / "timing"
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


if __name__ == "__main__":
    unittest.main()
