"""Exercise public lifecycle selection and rank-complete XML gating without SDKs."""
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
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
                     str(ROOT / '.github/scripts/ci/ignore_test.py')],
                    env={**os.environ, 'FLAGCX_CI_IGNORE_TEST': json.dumps(yaml.safe_load(
                        (ROOT / f'.github/configs/{platform}.yml').read_text())['ignore_test'])},
                    text=True, capture_output=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn(case, result.stdout)

    def run_wrapper(self, mode="pass", inherited="*", selected="*", strict_umask=False, experimental=False, retry=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            launcher = root / "mpirun"
            launcher.write_text('''#!/usr/bin/env python3
import os, subprocess, sys
from pathlib import Path
n = int(sys.argv[2])
first = Path(__file__).with_name("first")
fail_first = os.getenv("FLAGCX_CI_TEST_MAX_ATTEMPTS") == "2" and not first.exists()
if fail_first:
    first.touch()
    os.environ["TEST_XML_MODE"] = "pass"
if os.getenv("TEST_XML_MODE") == "empty":
    sys.exit(0)
for rank in range(n):
    if os.getenv('TEST_XML_MODE') == 'missing' and rank == 1:
        continue
    result = subprocess.run(sys.argv[3:], env={**os.environ, 'OMPI_COMM_WORLD_RANK': str(rank)})
    if result.returncode:
        sys.exit(result.returncode)
if fail_first:
    sys.exit(7)
''')
            launcher.chmod(0o755)
            binary = root / ("runner_unirunner_experimental_mpi_tests" if experimental else "runner_mpi_tests")
            binary.write_text('''#!/usr/bin/env python3
import os, sys
from pathlib import Path
print('FILTER ' + ' '.join(sys.argv[1:]), flush=True)
report = os.getenv('GTEST_OUTPUT', '')
if report:
    skipped = os.getenv('TEST_XML_MODE') == 'skip' and os.getenv('OMPI_COMM_WORLD_RANK') == '1'
    case = '<testcase name="FinalizeThenDestroy" status="run" result="%s"/>' % ('skipped' if skipped else 'completed')
    if os.getenv('TEST_XML_MODE') == 'duplicate':
        case += case
    if os.getenv('TEST_XML_MODE') == 'absent' or '-FlagCXCollTest.FinalizeThenDestroy' in ' '.join(sys.argv):
        case = ''
    Path(report.removeprefix('xml:')).write_text('<testsuites><testsuite name="FlagCXCollTest">' + case + '</testsuite></testsuites>')
    if os.getenv('TEST_XML_MODE') == 'malformed':
        Path(report.removeprefix('xml:')).write_text('<testsuites>')
    Path(report.removeprefix('xml:')).chmod(0o600)
if os.getenv('TEST_XML_MODE') == 'fail':
    sys.exit(7)
'''.replace("report.removeprefix('xml:')", "report[4:]"))
            binary.chmod(0o755)
            scripts = ROOT / ".github/scripts/ci"
            if mode == "cancel-check":
                for name in ("run_mpi_with_timeout.sh", "timeout_helper.py", "timeouts.sh",
                             "run_with_timeout.sh", "run_gtest_rank_xml.sh"):
                    (root / name).symlink_to(scripts / name)
                (root / "check_required_gtests.py").write_text(
                    "import os, signal, time\nos.kill(os.getppid(), signal.SIGTERM)\n"
                    "time.sleep(2)\nprint('validator finished')\n")
                scripts = root
            command = ["bash", str(scripts / "run_mpi_with_timeout.sh"),
                       "-np", "4" if experimental else "2", str(binary), "--gtest_filter=" + selected]
            if strict_umask:
                command = ["bash", "-c", 'umask 077; exec "$@"', "bash"] + command
            summary = root / "summary.md"
            result = subprocess.run(
                command,
                env={**os.environ, "FLAGCX_CI_MPIRUN": str(launcher), "GITHUB_STEP_SUMMARY": str(summary),
                     "FLAGCX_CI_LOG_DIR": str(root / "logs"),
                     "FLAGCX_CI_TEST_DIAGNOSTICS_AFTER": "off",
                     "FLAGCX_CI_TEST_MAX_ATTEMPTS": "2" if retry else "1",
                     "GTEST_FILTER": inherited, "TEST_XML_MODE": mode},
                text=True, capture_output=True, timeout=20,
            )
            report = summary.read_text() if summary.exists() else ""
            recovered = retry and result.returncode == 0
            self.assertEqual("passed on retry" in result.stdout, recovered)
            self.assertEqual("passed on retry" in report, recovered)
            if recovered:
                first_log, = (root / "logs").glob("*/attempt-1.log")
                self.assertIn(f"First attempt log:** {first_log}", report)
            if strict_umask:
                kind = "runner-experimental" if experimental else "runner-lifecycle"
                reports = list((root / "logs" / kind).glob("results.*/attempt-*/rank-*.xml"))
                self.assertTrue(reports, result.stderr)
                for report in reports:
                    self.assertEqual(report.stat().st_mode & 0o777, 0o644)
                    for parent in (root / "logs", root / "logs" / kind, report.parent.parent, report.parent):
                        self.assertEqual(parent.stat().st_mode & 0o777, 0o755)
                if retry:
                    first, = (root / "logs" / kind).glob("results.*/attempt-1")
                    second = first.parent / "attempt-2"
                    self.assertTrue(second.is_dir())
                    self.assertEqual(len(list(first.glob("rank-*.xml"))), 4 if experimental else 2)
                    if mode == "empty":
                        self.assertEqual(list(second.iterdir()), [])
                    elif mode == "missing":
                        self.assertFalse((second / "rank-1.xml").exists())
            return result

    def test_cancel_xml_runner_reaps_launcher_without_retry(self):
        for experimental in (False, True):
            for sig, group in ((signal.SIGINT, False), (signal.SIGTERM, False), (signal.SIGTERM, True)):
                with self.subTest(experimental=experimental, sig=sig, group=group), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    launcher = root / "mpirun"
                    launcher.write_text("""#!/bin/bash
echo $$ >> calls
sleep 2
exit 7
""")
                    launcher.chmod(0o755)
                    name = "runner_unirunner_experimental_mpi_tests" if experimental else "runner_mpi_tests"
                    case = "AllGatherInsideGroup" if experimental else "FinalizeThenDestroy"
                    env = dict(os.environ, FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_MPIRUN=str(launcher),
                               FLAGCX_CI_TEST_MAX_ATTEMPTS="2", FLAGCX_CI_MPI_KILL_AFTER="0.5s",
                               FLAGCX_CI_MPI_DIAGNOSTICS_AFTER="off", GTEST_FILTER="*")
                    proc = subprocess.Popen(
                        ["bash", str(ROOT / ".github/scripts/ci/run_mpi_with_timeout.sh"),
                         "-np", "4", name, "--gtest_filter=FlagCXCollTest." + case],
                        env=env, cwd=tmp, start_new_session=True, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True)
                    calls = root / "calls"
                    try:
                        deadline = time.monotonic() + 6
                        while not (calls.exists() and calls.stat().st_size):
                            if proc.poll() is not None or time.monotonic() > deadline:
                                self.fail("MPI launcher did not start")
                            time.sleep(0.02)
                        if group:
                            os.killpg(proc.pid, sig)
                        else:
                            proc.send_signal(sig)
                        output, _ = proc.communicate(timeout=7)
                        self.assertEqual(proc.returncode, 128 + sig, output)
                        self.assertNotIn("retrying once", output)
                        self.assertNotIn("expected 4 runner-", output)
                        self.assertNotIn("passed on retry", output)
                        self.assertEqual(len(calls.read_text().splitlines()), 1)
                        with self.assertRaises(ProcessLookupError):
                            os.kill(int(calls.read_text()), 0)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                            proc.communicate(timeout=6)

    def test_cancel_xml_check_suppresses_retry_success_and_publishes_permissions(self):
        result = self.run_wrapper("cancel-check", selected="FlagCXCollTest.FinalizeThenDestroy",
                                  experimental=True, retry=True, strict_umask=True)
        self.assertEqual(result.returncode, 143, result.stderr)
        self.assertNotIn("validator finished", result.stdout)

    def test_retry_checks_only_last_attempt_xml(self):
        for experimental in (True, False):
            for mode, expected in (("missing", 1), ("empty", 1), ("pass", 0), ("skip", 1),
                                   ("absent", 1), ("duplicate", 1), ("malformed", 1), ("fail", 7)):
                with self.subTest(experimental=experimental, mode=mode):
                    result = self.run_wrapper(mode, selected="FlagCXCollTest.FinalizeThenDestroy",
                                              experimental=experimental, strict_umask=True, retry=True)
                    self.assertEqual(result.returncode, expected, result.stderr)

    def test_experimental_requires_all_selected_cases_on_four_ranks(self):
        case = "FlagCXCollTest.FinalizeThenDestroy"
        for mode, selected, expected in (("pass", case, 0), ("skip", case, 1),
                                         ("missing", case, 1), ("duplicate", case, 1), ("fail", case, 7),
                                         ("pass", case + ":FlagCXCollTest.AllGatherGemm", 1)):
            with self.subTest(mode=mode, selected=selected):
                result = self.run_wrapper(mode, selected=selected, experimental=True)
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_experimental_exclusions_do_not_change_required_cases(self):
        case = "FlagCXCollTest.FinalizeThenDestroy"
        for exclusion, expected in (("CoverageSupplemental.*", 0), (case, 1)):
            with self.subTest(exclusion=exclusion):
                result = self.run_wrapper("pass", "*-" + exclusion, case, experimental=True)
                self.assertEqual(result.returncode, expected, result.stderr)
                self.assertIn("--gtest_filter=" + case + "-" + exclusion, result.stdout)
                if expected:
                    self.assertIn("expected once, found 0", result.stderr)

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
