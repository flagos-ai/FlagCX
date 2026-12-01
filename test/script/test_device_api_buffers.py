"""Host checks for Unified IR buffer bounds and asynchronous readback."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "test/unittest/device_api"
CXX = shutil.which(os.environ.get("CXX", "c++"))


@unittest.skipUnless(CXX, "A host C++ compiler is required")
class DeviceApiBufferTest(unittest.TestCase):
    def compile_and_run(self, source, *flags):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            cpp = directory / "check.cpp"
            binary = directory / "check"
            cpp.write_text(source)
            build = subprocess.run(
                [CXX, "-std=c++11", "-Wall", "-Wextra", "-Werror",
                 "-I", str(TESTS), *flags, str(cpp), "-o", str(binary)],
                capture_output=True, text=True,
            )
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True,
                                 timeout=10)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_unified_capacity_covers_existing_payloads_and_scalar_slots(self):
        source = r'''
#include "device_api_test_buffer.h"
#include <cassert>
#include <cstring>
#include <vector>
int main() {
  const size_t limit = std::numeric_limits<size_t>::max();
#ifdef FLAGCX_ASCEND_PUTVALUE_LINE_STRIDE
  const size_t stride = 128;
#else
  const size_t stride = sizeof(uint64_t);
#endif
  for (size_t ranks : {size_t(4), size_t(128)})
    for (size_t tagCombos : {size_t(6), size_t(9)})
      for (size_t groups : {size_t(6), size_t(18)})
        for (size_t ctas : {size_t(1), size_t(4)})
          for (size_t maximum : {size_t(1), size_t(2), size_t(3), size_t(4),
                                 size_t(5), size_t(16), size_t(32), size_t(64),
                                 size_t(128), size_t(1024), size_t(1) << 30}) {
            const size_t capacity =
                deviceApiUnifiedBufferSize(maximum, ranks, tagCombos, groups, ctas);
            assert(capacity >= groups * maximum);
            assert(capacity >= groups * ctas * sizeof(float));
            assert(capacity >= ranks * tagCombos * sizeof(float));
            assert(capacity >= ctas * 12 * sizeof(uint64_t) && capacity >= 6 * stride);
            assert(capacity % sizeof(float) == 0);
            if (maximum <= 1024) {
              std::vector<unsigned char> memory(capacity + 32, 0xAB);
              // Existing S18B clears/copies six strided slots, including padding.
              std::memset(memory.data() + 16, 0xAA, 6 * stride);
              for (size_t i = 0; i < 16; ++i)
                assert(memory[i] == 0xAB && memory[16 + capacity + i] == 0xAB);
            }
          }
  assert(deviceApiUnifiedBufferSize(size_t(16) << 20, 4, 9) ==
         18 * (size_t(16) << 20));
  assert(deviceApiUnifiedBufferSize(limit / 18 + 1, 4, 9) == 0);
  assert(deviceApiUnifiedBufferSize(16, limit, 9) == 0);
  assert(deviceApiUnifiedBufferSize(16, 4, limit) == 0);
  assert(deviceApiUnifiedBufferSize(16, 0, 9) == 0);
  assert(deviceApiUnifiedBufferSize(16, 4, 9, 0, 4) == 0);
  assert(deviceApiUnifiedBufferSize(16, 4, 9, 6, 0) == 0);
  assert(deviceApiUnifiedBufferSize(16, 4, 9, 6, limit) == 0);
  assert(deviceApiUnifiedBufferSize(limit / 6 + 1, 4, 9, 6, 4) == 0);
  assert(deviceApiUnifiedBufferSize(size_t(16) << 20, 4, 9, 6, 4) ==
         (size_t(96) << 20));
  assert(deviceApiUnifiedBufferSize(size_t(1) << 30, 4, 9, 6, 4) ==
         (size_t(6) << 30));
}
'''
        for flags in ((), ("-DFLAGCX_ASCEND_PUTVALUE_LINE_STRIDE",)):
            with self.subTest(flags=flags):
                self.compile_and_run(source, *flags)

    def test_actual_barrier_readbacks_wait_for_async_copies(self):
        # Execute each real S16 host oracle. The device copy remains queued
        # until streamSynchronize, matching the asynchronous adaptor contract.
        for name in ("intra", "inter"):
            source = (TESTS / f"test_device_ir_unified_{name}.cpp").read_text()
            cursor = 0
            for form in ("sync", "arrive_wait"):
                with self.subTest(team=name, form=form):
                    copy = source.index("devHandle->deviceMemcpy(hostResults", cursor)
                    start = source.rfind("resources.check(", 0, copy)
                    oracle = source.index("for (int i = 0; i < 4; i++)", copy)
                    end = source.index("{", oracle) + 1
                    depth = 1
                    while depth:
                        depth += (source[end] == "{") - (source[end] == "}")
                        end += 1
                    cursor = end
                    block = source[start:end]
                    self.compile_and_run(r'''
#include <cstring>
#include <functional>
#include <vector>
#include <cassert>
enum { flagcxMemcpyDeviceToHost };
struct Handle {
  std::vector<std::function<void()>> pending;
  int deviceMemcpy(void *dst, void *src, size_t size, int, void *) {
    pending.push_back([=] { std::memcpy(dst, src, size); });
    return 0;
  }
  int streamSynchronize(void *) {
    for (auto &copy : pending) copy();
    pending.clear();
    return 0;
  }
};
struct Resources { void check(int result) { assert(result == 0); } };
int main() {
  Resources resources;
  Handle handle;
  Handle *devHandle = &handle;
  void *stream = nullptr;
  int devResults[4] = {1, 1, 1, 1}, hostResults[4] = {};
  bool s16Pass = true;
''' + block + r'''
  return s16Pass ? 0 : 1;
}
''')

    def test_actual_ascend_late_and_tail_readbacks_wait_for_async_copies(self):
        source = (TESTS / "test_device_ir_unified_intra.cpp").read_text()
        late = source.index("flagcxResult_t readbackStatus = flagcxSuccess;")
        checked = source.index("resources.check(readbackStatus);", late)
        late_end = source.index("if (!s18bOk)", checked)
        tail = source.index("unsigned char tailHost[kSubwordTailBytes];")
        tail_end = source.index("// The 2-byte value", tail)
        model = r'''
#include <cstring>
#include <functional>
#include <vector>
#include <cassert>
#include <cstdint>
enum { flagcxMemcpyDeviceToHost, flagcxSuccess = 0 };
using flagcxResult_t = int;
void usleep(unsigned) {}
struct Handle {
  std::vector<std::function<void()>> pending;
  int deviceMemcpy(void *dst, void *src, size_t size, int, void *) {
    pending.push_back([=] { std::memcpy(dst, src, size); }); return 0;
  }
  int streamSynchronize(void *) {
    for (auto &copy : pending) {
      copy();
    }
    pending.clear();
    return 0;
  }
};
struct Resources { void check(int result) { assert(result == 0); } };
int main() {
  Handle handle; Handle *devHandle = &handle; Resources resources;
  void *stream = nullptr;
'''
        with self.subTest(readback="late"):
            self.compile_and_run(model + r'''
  constexpr size_t kPutValueStrideBytes = 128;
  uint64_t device[96], hostRecvV[96] = {};
  std::memset(device, 0x5A, sizeof(device));
  void *recvBuff = device; bool s18bOk = false;
''' + source[late:late_end] + r'''
  assert(handle.pending.empty());
  assert(std::memcmp(hostRecvV, device, sizeof(device)) == 0);
}
''')
        with self.subTest(readback="tail"):
            self.compile_and_run(model + r'''
  constexpr size_t kSubwordTailBytes = 14;
  unsigned char device[kSubwordTailBytes];
  std::memset(device, 0x5A, sizeof(device)); void *tailBuff = device;
''' + source[tail:tail_end] + r'''
  assert(handle.pending.empty());
  assert(std::memcmp(tailHost, device, sizeof(device)) == 0);
}
''')


if __name__ == "__main__":
    unittest.main()
