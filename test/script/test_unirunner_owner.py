"""Check communicator host ownership independently of GPU completion."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class UniRunnerOwnerTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('c++'), 'C++ compiler required')
    def test_competing_host_calls_retain_only_their_own_lease(self):
        source = r'''
#include "uni_runner_owner.h"
#include <atomic>
#include <cassert>
#include <thread>
int main() {
  uint32_t shared = 0, other = 0;
  std::atomic<int> ready{0};
  std::atomic<bool> release{false};
  std::thread host([&] {
    uniRunnerHostGuard dag(shared);
    assert(dag && dag.owns(shared) && !dag.owns(other));
    ready.store(1);
    // GPU work may already be drained; this host still owns the plan.
    while (!release.load()) std::this_thread::yield();
  });
  while (!ready.load()) std::this_thread::yield();
  for (int i = 0; i < 100; ++i) {
    uniRunnerHostGuard rejected(shared), independent(other);
    assert(!rejected && !rejected.owns(shared) && independent);
  }
  assert(__atomic_load_n(&shared, __ATOMIC_ACQUIRE) == 1);
  release.store(true); host.join();
  assert(shared == 0 && other == 0);
  { uniRunnerHostGuard next(shared); assert(next); }
  assert(shared == 0);
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            cpp = Path(tmp)/'owner.cc'; exe = Path(tmp)/'owner'
            cpp.write_text(source)
            cmd = ['c++', '-std=c++17', '-pthread',
                   '-I'+str(ROOT/'flagcx/runner/include'), str(cpp), '-o', str(exe)]
            if os.environ.get('FLAGCX_TEST_ASAN'):
                cmd[1:1] = ['-fsanitize=address', '-g']
            built = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            ran = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
            self.assertEqual(ran.returncode, 0, ran.stderr)


if __name__ == '__main__':
    unittest.main()
