"""Exercise public lifecycle selection and rank-complete XML gating without SDKs."""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(shutil.which("timeout"), "GNU timeout is required")
class LifecycleCiTest(unittest.TestCase):
    def test_public_lifecycle_stays_enabled_with_compat_finalize(self):
        case = 'FlagCXCollTest.FinalizeThenDestroy'
        for platform in ('ascend', 'mthreads', 'enflame', 'kunlunxin'):
            with self.subTest(platform=platform):
                result = subprocess.run(
                    ['bash', '-c', 'source "$1"; python3 "$2" gtest runner',
                     'bash', str(ROOT / f'.github/scripts/set_env/{platform}.sh'),
                     str(ROOT / '.github/scripts/common/ignore_test.py')],
                    env={**os.environ, 'FLAGCX_CI_IGNORE_TEST': json.dumps(yaml.safe_load(
                        (ROOT / f'.github/configs/{platform}.yml').read_text())['ignore_test'])},
                    text=True, capture_output=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn(case, result.stdout)

    def run_wrapper(self, mode="pass", inherited="*", selected="*", strict_umask=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launcher = root / "mpirun"
            launcher.write_text('''#!/usr/bin/env python3
import os, subprocess, sys
n = int(sys.argv[2])
for rank in range(n):
    if os.getenv('TEST_XML_MODE') == 'missing' and rank == 1:
        continue
    result = subprocess.run(sys.argv[3:], env={**os.environ, 'OMPI_COMM_WORLD_RANK': str(rank)})
    if result.returncode:
        sys.exit(result.returncode)
''')
            launcher.chmod(0o755)
            binary = root / "runner_mpi_tests"
            binary.write_text('''#!/usr/bin/env python3
import os, sys
from pathlib import Path
print('FILTER ' + ' '.join(sys.argv[1:]), flush=True)
report = os.getenv('GTEST_OUTPUT', '')
if report:
    skipped = os.getenv('TEST_XML_MODE') == 'skip' and os.getenv('OMPI_COMM_WORLD_RANK') == '1'
    case = '<testcase name="FinalizeThenDestroy" status="run" result="%s"/>' % ('skipped' if skipped else 'completed')
    Path(report.removeprefix('xml:')).write_text('<testsuites><testsuite name="FlagCXCollTest">' + case + '</testsuite></testsuites>')
    Path(report.removeprefix('xml:')).chmod(0o600)
if os.getenv('TEST_XML_MODE') == 'fail':
    sys.exit(7)
'''.replace("report.removeprefix('xml:')", "report[4:]"))
            binary.chmod(0o755)
            command = ["bash", str(ROOT / ".github/scripts/common/run_mpi_with_timeout.sh"),
                       "-np", "2", str(binary), "--gtest_filter=" + selected]
            if strict_umask:
                command = ["bash", "-c", 'umask 077; exec "$@"', "bash"] + command
            result = subprocess.run(
                command,
                env={**os.environ, "FLAGCX_CI_MPIRUN": str(launcher),
                     "FLAGCX_CI_LOG_DIR": str(root / "logs"),
                     "FLAGCX_CI_TEST_DIAGNOSTICS_AFTER": "0",
                     "GTEST_FILTER": inherited, "TEST_XML_MODE": mode},
                text=True, capture_output=True, timeout=20,
            )
            if strict_umask:
                reports = list((root / "logs/runner-lifecycle").glob("results.*/rank-*.xml"))
                self.assertTrue(reports, result.stderr)
                for report in reports:
                    self.assertEqual(report.stat().st_mode & 0o777, 0o644)
                    for parent in (root / "logs", report.parent.parent, report.parent):
                        self.assertEqual(parent.stat().st_mode & 0o777, 0o755)
            return result

    def test_every_rank_must_report_success(self):
        self.assertEqual(self.run_wrapper().returncode, 0)
        for mode in ("missing", "skip"):
            with self.subTest(mode=mode):
                self.assertNotEqual(self.run_wrapper(mode).returncode, 0)

    def test_platform_exclusion_survives_an_explicit_pxn_filter(self):
        case = "FlagCXCollTest.FinalizeThenDestroy"
        result = self.run_wrapper("missing", "*-" + case, case)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--gtest_filter=" + case + "-" + case, result.stdout)
        self.assertNotIn("expected 2 lifecycle XML", result.stderr)

    def test_lifecycle_artifacts_are_readable_and_preserve_failure_status(self):
        for mode, expected in (("pass", 0), ("fail", 7), ("missing", 1)):
            with self.subTest(mode=mode):
                result = self.run_wrapper(mode, strict_umask=True)
                self.assertEqual(result.returncode, expected, result.stderr)


if __name__ == "__main__":
    unittest.main()
