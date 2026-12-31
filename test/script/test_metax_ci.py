"""Hardware-free checks for the MetaX perf CI gates."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock


PREFLIGHT = Path(__file__).resolve().parents[2] / ".github/scripts/ci/check_metax_devices.py"


def load_preflight():
    spec = importlib.util.spec_from_file_location("metax_preflight_test", PREFLIGHT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MetaXPreflightTest(unittest.TestCase):
    def test_native_count_below_four_fails_perf(self):
        preflight = load_preflight()
        with mock.patch.object(sys, "argv", [str(PREFLIGHT), "perf"]), \
             mock.patch.object(preflight, "runtime_device_count", return_value=3), \
             mock.patch.object(preflight, "check_mccl_alltoall"), \
             mock.patch.object(preflight.shutil, "which", return_value=None):
            self.assertEqual(preflight.main(), 1)

    def test_missing_mccl_alltoall_fails_perf(self):
        preflight = load_preflight()
        with mock.patch.object(sys, "argv", [str(PREFLIGHT), "perf"]), \
             mock.patch.object(preflight, "runtime_device_count", return_value=4), \
             mock.patch.object(preflight, "check_mccl_alltoall",
                               side_effect=RuntimeError("symbol missing")), \
             mock.patch.object(preflight.shutil, "which", return_value=None):
            self.assertEqual(preflight.main(), 1)


class MetaXPerfSuiteTest(unittest.TestCase):
    def test_platform_skips_reductions_only_for_homo(self):
        for mode in ("homo", "hybrid", "unirunner"):
            result = subprocess.run(
                [sys.executable, str(PREFLIGHT.parent / "ignore_test.py"), "perf", mode],
                env={**os.environ, "FLAGCX_CI_PLATFORM": "metax"}, check=True,
                capture_output=True, text=True)
            self.assertEqual(result.stdout.split(), ["allreduce", "reducescatter"] if mode == "homo" else [])


if __name__ == "__main__":
    unittest.main()
