"""Exercise the host benchmark Makefile without an accelerator SDK."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(shutil.which("make"), "GNU make is required")
class PerfDispatchBuildTest(unittest.TestCase):
    def test_incremental_ci_header_rebuild(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            host = root / "test/perf/host_api"
            host.mkdir(parents=True)
            for name in ("test/perf/host_api/Makefile", "test/make.inc",
                         "test/p2p_mode.mk",
                         "makefiles/enflame.mk", "makefiles/device_api_backend.mk",
                         "makefiles/device_api_backend_compat.mk"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, root / name)
            for name in ("test/tools.cc", "test/perf_common.cc", "test/include/perf_ci.h",
                         "test/include/perf_common.h"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).touch()
            for name in ("test_allreduce.cpp", "test_allgather.cpp", "perf_alltoall_check.h",
                         "perf_reduce_check.h"):
                (host / name).touch()

            # Record each invocation and leave its compile flags in the target.
            (host / "compiler.sh").write_text("""\
flags="$*"
while [ "$1" != -o ]; do shift; done
echo "$2" >> calls
echo "$flags" > "$2"
""")
            calls = host / "calls"
            targets = [host / "build/bin" / name for name in ("perf_allreduce", "perf_allgather")]

            def make(*args):
                calls.write_text("")
                subprocess.run(["make", "-j2", "USE_ENFLAME=1", "CXX=sh compiler.sh",
                                f"PROJECT_ROOT={root}", f"BUILDDIR={host / 'build'}",
                                *args], cwd=host, check=True,
                               stdout=subprocess.DEVNULL)
                return calls.read_text().splitlines()

            self.assertCountEqual(make(), list(map(str, targets)))
            self.assertEqual(make(), [])
            for name in ("test/include/perf_ci.h", "test/include/perf_common.h"):
                self.assertCountEqual(make("-W", str(root / name)), list(map(str, targets)))
            make("clean")
            self.assertFalse((host / "build").exists())
            self.assertCountEqual(make(), list(map(str, targets)))


if __name__ == "__main__":
    unittest.main()
