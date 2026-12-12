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
#define FLAGCX_DEVICE_INLINE_DECORATOR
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


if __name__ == "__main__":
    unittest.main()
