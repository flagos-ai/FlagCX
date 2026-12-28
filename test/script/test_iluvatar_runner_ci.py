"""Exercise complete runner coverage, timeout diagnostics and failures."""

import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github/scripts/ci"


def require_linux(reason):
    """Let a developer machine skip, but never let CI skip.

    Hardware CI runs Linux, so a missing prerequisite there is a real defect
    rather than a platform difference. Raising keeps these cases from quietly
    turning green on the runners that actually gate the merge.
    """
    if reason and sys.platform.startswith("linux"):
        raise AssertionError(f"Linux CI must satisfy this prerequisite: {reason}")
    return reason


def timeout_wrapper_unsupported():
    """Report why run_with_timeout.sh cannot run here, or None when it can.

    Skip with a stated reason instead of failing: an unexplained red result on
    a developer machine teaches everyone to ignore this file, which costs more
    coverage than the skip does.
    """
    reason = None
    if shutil.which("timeout") is None:
        reason = "GNU timeout is not installed (macOS ships no coreutils timeout)"
    else:
        probe = subprocess.run(
            ["bash", "-c", "exec {fd}>/dev/null"], capture_output=True, text=True
        )
        if probe.returncode != 0:
            reason = (
                "run_with_timeout.sh needs the automatic file-descriptor "
                "allocation added in Bash 4.1; this bash is older"
            )
    return require_linux(reason)


def requires_proc():
    """collect_process_stacks.py reads /proc, which only Linux provides."""
    if Path("/proc").is_dir():
        return None
    return require_linux("/proc is not available")


class IluvatarRunnerCiTest(unittest.TestCase):
    def script(self, path, body):
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
        path.chmod(0o755)
        return path

    def test_sendrecv_and_alltoall_run_in_every_mode(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        for mode, pxn in (("HOMO", "0"), ("HYBRID", "0"), ("HYBRID", "1")):
            with self.subTest(mode=mode, pxn=pxn):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    binary = self.script(root / "runner_mpi_tests", '''
[[ "$1" == --gtest_list_tests ]]
printf 'FlagCXCollTest.\n  SendRecv\n  AlltoAll\n  AllReduce\nOtherSuite.\n  SendRecv\n'
''')
                    launcher = self.script(root / "mpirun", '''
printf '%s\n' "$*" >> "$COMMAND_LOG"
printf '[  PASSED  ] 1 test.\n'
''')
                    run_env = {**os.environ, "BASH_ENV": "",
                               "FLAGCX_CI_MPI_LABEL": "arbitrary stage label",
                               "FLAGCX_CI_MPIRUN": str(launcher),
                               "FLAGCX_CI_LOG_DIR": str(root / "logs"),
                               "COMMAND_LOG": str(root / "calls")}
                    run_env.pop("FLAGCX_CI_SENDRECV_SYNC_BEFORE_D2H", None)
                    if mode == "HYBRID":
                        run_env["FLAGCX_CI_SENDRECV_SYNC_BEFORE_D2H"] = "1"
                    result = subprocess.run(
                        ["bash", str(CI / "run_iluvatar_runner_mpi.sh"),
                         "-x", f"FLAGCX_CI_EXPECT_RUNNER_MODE={mode}",
                         "-x", f"FLAGCX_CI_EXPECT_PXN={pxn}", str(binary)],
                        env=run_env,
                        capture_output=True, text=True, timeout=10,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    calls = (root / "calls").read_text()
                    for case in ("FlagCXCollTest.SendRecv",
                                 "FlagCXCollTest.AlltoAll",
                                 "FlagCXCollTest.AllReduce", "OtherSuite.SendRecv"):
                        self.assertIn(f"--gtest_filter={case}", calls)
                    if mode == "HYBRID":
                        self.assertIn(
                            "-x FLAGCX_CI_SENDRECV_SYNC_BEFORE_D2H=1", calls
                        )
                    else:
                        self.assertNotIn("FLAGCX_CI_SENDRECV_SYNC_BEFORE_D2H", calls)
                    self.assertIn("executed=4 result=0", result.stdout)
                    self.assertNotIn("SKIPPED", result.stdout)
                    self.assertFalse((root / "logs/iluvatar-runner-quarantine.tsv").exists())

    def test_target_case_failure_is_propagated(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        for include_failure in (False, True):
            with self.subTest(include_failure=include_failure):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    listing = "FlagCXCollTest.\\n  SendRecv\\n"
                    if include_failure:
                        listing += "  AllReduce\\n"
                    binary = self.script(root / "runner_mpi_tests",
                                         "printf '" + listing + "'\n")
                    launcher = self.script(root / "mpirun", '''
printf '%s\n' "$*" >> "$COMMAND_LOG"
exit 7
''')
                    result = subprocess.run(
                        ["bash", str(CI / "run_iluvatar_runner_mpi.sh"),
                         "-x", "FLAGCX_CI_EXPECT_RUNNER_MODE=HYBRID", str(binary)],
                        env={**os.environ, "BASH_ENV": "",
                             "FLAGCX_CI_MPIRUN": str(launcher),
                             "FLAGCX_CI_LOG_DIR": str(root / "logs"),
                             "COMMAND_LOG": str(root / "calls")},
                        capture_output=True, text=True, timeout=10,
                    )
                    self.assertEqual(result.returncode, 7,
                                     result.stdout + result.stderr)
                    calls = (root / "calls").read_text()
                    self.assertEqual(calls.count("--gtest_filter=FlagCXCollTest.SendRecv"), 1)
                    self.assertEqual(calls.count("--gtest_filter=FlagCXCollTest.AllReduce"),
                                     1 if include_failure else 0)

    def test_skipped_target_case_fails_even_when_mpi_exits_zero(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = self.script(root / "runner_mpi_tests", '''
[[ "$1" == --gtest_list_tests ]]
printf 'FlagCXCollTest.\n  SendRecv\n'
''')
            launcher = self.script(root / "mpirun", '''
printf '[  SKIPPED ] FlagCXCollTest.SendRecv\n'
''')
            result = subprocess.run(
                ["bash", str(CI / "run_iluvatar_runner_mpi.sh"), str(binary)],
                env={**os.environ, "BASH_ENV": "", "FLAGCX_CI_MPIRUN": str(launcher),
                     "FLAGCX_CI_LOG_DIR": str(root / "logs")},
                capture_output=True, text=True, timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("exited successfully without a passing GTest case",
                          result.stderr)

    def test_proxy_summary_tracks_reuse_delayed_release_and_missing_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            def report():
                return subprocess.run(
                    [sys.executable, str(CI / "summarize_iluvatar_proxy.py"), directory],
                    capture_output=True, text=True,
                )

            def write(rank, stages):
                trace = Path(directory) / f"proxy-{rank}.log"
                trace.write_text("".join(
                    f"IPROXY rank={rank} op=0xf conn=0xa stage={stage} cleanup=0\n"
                    for stage in stages
                ))

            immediate = ["queued", "ready", "retire-enter", "check", "release-enter",
                         "release-return", "unlinked", "retired"]
            delayed = ["queued", "ready", "retire-enter", "check", "unlinked",
                       "deferred", "retry", "release-return", "retired"]
            for rank in range(3):
                write(rank, immediate)
            self.assertNotEqual(report().returncode, 0)
            write(3, immediate + delayed)
            result = report()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("| 3 | proxy-3.log | 2 | 2 | 1 | 1 | 2 | 0 |", result.stdout)
            for stages in (["queued"], delayed[:-2]):
                write(3, immediate + stages)
                result = report()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("previous rank=3 op=0xf conn=0xa stage=retired", result.stdout)
                self.assertIn(f"pending  rank=3 op=0xf conn=0xa stage={stages[-1]}", result.stdout)

    def test_platform_has_no_runner_quarantine(self):
        platform = (ROOT / ".github/scripts/set_env/iluvatar.sh").read_text()
        runner = (CI / "run_runner_mpi.sh").read_text()
        self.assertNotIn("FLAGCX_CI_ILUVATAR_QUARANTINE", platform)
        self.assertNotIn("FLAGCX_CI_ILUVATAR_QUARANTINE", runner)

    def test_timeout_does_not_hide_failures_or_prevent_later_cases(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        reason = requires_proc()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = self.script(root / "runner_mpi_tests", '''
[[ "$1" == --gtest_list_tests ]]
printf 'FlagCXCollTest.\n  AllGather\n  SendRecv\n  AllReduce\n'
''')
            launcher = self.script(root / "mpirun", '''
printf '%s\n' "$*" >> "$COMMAND_LOG"
case "$*" in
  *FlagCXCollTest.AllGather*) exit 7 ;;
  *FlagCXCollTest.SendRecv*) exec sleep 10 ;;
esac
''')
            result = subprocess.run(
                ["bash", str(CI / "run_iluvatar_runner_mpi.sh"),
                 "-np", "4", str(binary)],
                env={**os.environ, "BASH_ENV": "", "COMMAND_LOG": str(root / "calls"),
                     "FLAGCX_CI_MPIRUN": str(launcher),
                     "FLAGCX_CI_LOG_DIR": str(root / "logs"),
                     # Allow the Python stack collector to start on busy hosts.
                     # The fake SendRecv sleeps for 10s and must still time out.
                     "FLAGCX_CI_RUNNER_SENDRECV_TIMEOUT": "2s",
                     "FLAGCX_CI_RUNNER_DIAGNOSTICS_AFTER": "0.03"},
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
            calls = (root / "calls").read_text().splitlines()
            self.assertEqual(sum("AllGather" in line for line in calls), 1)
            self.assertEqual(sum("SendRecv" in line for line in calls), 1)
            self.assertEqual(sum("AllReduce" in line for line in calls), 1)
            self.assertIn("FlagCXCollTest.SendRecv result=124", result.stdout)
            stacks = list((root / "logs").rglob("*-stacks.log"))
            self.assertEqual(len(stacks), 1)
            self.assertIn("Pre-timeout workload diagnostics", stacks[0].read_text())
            self.assertIn("name=sleep", stacks[0].read_text())

    def test_every_suite_is_discovered_and_each_case_is_bounded(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = self.script(root / "runner_mpi_tests", '''
[[ "$1" == --gtest_list_tests ]]
printf 'FlagCXCollTest.\n  AllReduce\nRunnerResult.\n  KeepsResult\n'
''')
            launcher = self.script(root / "mpirun", '''
printf '%s\n' "$*" >> "$COMMAND_LOG"
''')
            result = subprocess.run(
                ["bash", str(CI / "run_iluvatar_runner_mpi.sh"),
                 "-np", "4", str(binary)],
                env={**os.environ, "BASH_ENV": "", "COMMAND_LOG": str(root / "calls"),
                     "FLAGCX_CI_MPIRUN": str(launcher),
                     "FLAGCX_CI_LOG_DIR": str(root / "logs"),
                     "FLAGCX_CI_RUNNER_PER_TEST_TIMEOUT": "7m"},
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            # A suite other than FlagCXCollTest must not be dropped silently.
            self.assertIn("FlagCXCollTest.AllReduce result=0", result.stdout)
            self.assertIn("RunnerResult.KeepsResult result=0", result.stdout)
            # Each case carries its own bound instead of the 20m suite default.
            self.assertEqual(result.stdout.count("timeout=7m"), 2)

    def test_stage_budget_stops_the_stage_and_names_the_cases_left(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = self.script(root / "runner_mpi_tests", '''
[[ "$1" == --gtest_list_tests ]]
printf 'FlagCXCollTest.\n  Slow\nRunnerResult.\n  NeverReached\n'
''')
            launcher = self.script(root / "mpirun", '''
printf '%s\n' "$*" >> "$COMMAND_LOG"
[[ "$*" != *Slow* ]] || sleep 6
''')
            # Leave startup/discovery headroom; Slow must exceed the budget.
            result = subprocess.run(
                ["bash", str(CI / "run_iluvatar_runner_mpi.sh"),
                 "-np", "4", str(binary)],
                env={**os.environ, "BASH_ENV": "", "COMMAND_LOG": str(root / "calls"),
                     "FLAGCX_CI_MPIRUN": str(launcher),
                     "FLAGCX_CI_LOG_DIR": str(root / "logs"),
                     "FLAGCX_CI_RUNNER_STAGE_BUDGET": "5",
                     "FLAGCX_CI_MPI_KILL_AFTER": "0.1s"},
                capture_output=True, text=True, timeout=20,
            )
            # Running out of budget is a failure, never a quiet pass.
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("mode cumulative budget exhausted", result.stderr)
            self.assertIn("did not run: RunnerResult.NeverReached", result.stderr)
            calls = (root / "calls").read_text().splitlines()
            self.assertTrue(any("Slow" in line for line in calls))
            self.assertFalse(any("NeverReached" in line for line in calls))

    def test_explicit_filter_is_used_for_discovery_and_preserved(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = self.script(root / "runner_mpi_tests", '''
[[ "$1" == --gtest_list_tests ]]
[[ "$2" == --gtest_filter=FlagCXCollTest.All*:FlagCXCollTest.SendRecv-FlagCXCollTest.AllGather ]]
printf 'FlagCXCollTest.\n  AllReduce\n'
''')
            launcher = self.script(root / "mpirun", '''
printf '%s\n' "$*" >> "$COMMAND_LOG"
''')
            result = subprocess.run(
                ["bash", str(CI / "run_iluvatar_runner_mpi.sh"),
                 "-np", "4", str(binary),
                 "--gtest_filter=FlagCXCollTest.All*:FlagCXCollTest.SendRecv-FlagCXCollTest.AllGather"],
                env={**os.environ, "BASH_ENV": "", "GTEST_FILTER": "unrelated.*",
                     "FLAGCX_CI_MPIRUN": str(launcher),
                     "FLAGCX_CI_LOG_DIR": str(root / "logs"),
                     "COMMAND_LOG": str(root / "calls")},
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            calls = (root / "calls").read_text().splitlines()
            self.assertEqual(len(calls), 1)
            self.assertIn("--gtest_filter=FlagCXCollTest.AllReduce", calls[0])
            self.assertNotIn("AllGather", calls[0])

    def test_timeout_result_is_not_changed_to_success_by_later_pass(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = self.script(root / "runner_mpi_tests", '''
[[ "$2" == --gtest_filter=*-CoverageSupplemental.* ]]
printf 'FlagCXCollTest.\n  SendRecv\n  AllReduce\n'
''')
            launcher = self.script(root / "mpirun", '''
[[ "$*" != *SendRecv* ]] || exec sleep 10
''')
            result = subprocess.run(
                ["bash", str(CI / "run_iluvatar_runner_mpi.sh"), str(binary)],
                env={**os.environ, "BASH_ENV": "", "GTEST_FILTER": "*-CoverageSupplemental.*",
                     "FLAGCX_CI_MPIRUN": str(launcher),
                     "FLAGCX_CI_LOG_DIR": str(root / "logs"),
                     "FLAGCX_CI_RUNNER_SENDRECV_TIMEOUT": "0.2s",
                     "FLAGCX_CI_RUNNER_DIAGNOSTICS_AFTER": "10"},
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 124, result.stdout + result.stderr)
            self.assertIn("FlagCXCollTest.AllReduce result=0", result.stdout)

    def test_explicit_timeout_wrapper_retry_reports_flaky(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            command = self.script(root / "flaky", '''
if [[ ! -f "$ATTEMPT_MARKER" ]]; then
  touch "$ATTEMPT_MARKER"
  exit 7
fi
''')
            result = subprocess.run(
                ["bash", str(CI / "run_with_timeout.sh"), str(command)],
                env={**os.environ, "BASH_ENV": "", "ATTEMPT_MARKER": str(root / "first"),
                     "FLAGCX_CI_TEST_MAX_ATTEMPTS": "2",
                     "FLAGCX_CI_LOG_DIR": str(root / "logs")},
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("classify as flaky", result.stdout)

    def test_stack_collector_does_not_inspect_unrelated_processes(self):
        reason = requires_proc()
        if reason:
            self.skipTest(reason)
        child = subprocess.Popen(["bash", "-c", "sleep 10 & echo $!; wait"], stdout=subprocess.PIPE, text=True)
        worker = int(child.stdout.readline())
        unrelated = subprocess.Popen(["sleep", "10"])
        try:
            result = subprocess.run(
                [sys.executable, str(CI / "collect_process_stacks.py"),
                 "--pid", str(child.pid), "--delay", "0"],
                capture_output=True, text=True, timeout=5,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"PID {worker} ", result.stdout)
            self.assertNotIn(f"\nPID {child.pid} ", result.stdout)
            self.assertNotIn(f"PID {unrelated.pid} ", result.stdout)
        finally:
            os.kill(worker, signal.SIGTERM)
            child.stdout.close()
            unrelated.terminate()
            child.wait()
            unrelated.wait()


if __name__ == "__main__":
    unittest.main()
