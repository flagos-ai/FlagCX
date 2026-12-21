"""Host-only tests for regular perf cancellation."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

if __package__:
    from .perf_test_common import (
        CI, PLAN_ID, PerfTestCase, build_report_writer, fake_perf_driver, plan, planned_driver,
        results, run_perf, timeout_wrapper_unsupported
    )
else:
    from perf_test_common import (
        CI, PLAN_ID, PerfTestCase, build_report_writer, fake_perf_driver, plan, planned_driver,
        results, run_perf, timeout_wrapper_unsupported
    )


class PerfCancellationTest(PerfTestCase):
    def test_expired_budget_prevents_launch_and_preserves_missing_operations(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, FLAGCX_CI_PLATFORM="cuda", FLAGCX_CI_IGNORE_TEST="{}",
                FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_MODE_DEADLINE="1"), \
                patch.object(run_perf, "Popen") as launch, contextlib.redirect_stdout(io.StringIO()):
            plan.initialize("cuda")
            self.assertEqual(run_perf.run("cuda", "unirunner", "default", Path(tmp)), 124)
            launch.assert_not_called()
            reports = list(plan.directory("cuda").rglob("result.json"))
            self.assertEqual(len(reports), 7)
            for path in reports:
                self.assertEqual(json.loads(path.read_text())["status"], "NOT_RUN")

    def test_watchdog_and_command_exit_are_distinct(self):
        for rc, watchdog, status in ((124, True, "TIMEOUT"), (124, False, "FAIL"), (78, False, "FAIL"),
                                     (130, False, "FAIL"), (143, False, "FAIL"), (-15, False, "FAIL")):
            with tempfile.TemporaryDirectory() as tmp, patch.dict(
                    os.environ, FLAGCX_CI_PLATFORM="cuda", FLAGCX_CI_IGNORE_TEST="{}",
                    FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_MODE_DEADLINE="9999999999",
                    FLAGCX_CI_MPI_TIMEOUT="15m"), contextlib.redirect_stdout(io.StringIO()):
                plan.initialize("cuda")
                (Path(tmp) / "perf_allgather").touch(mode=0o755)

                def timeout(args, env):
                    attempt = Path(env["FLAGCX_CI_LOG_DIR"]) / "attempt"
                    attempt.mkdir()
                    identity = plan.Invocation("cuda", "hybrid/default/allgather", env["FLAGCX_CI_PERF_PLAN_ID"])
                    (attempt / "attempt-1.log").write_text(
                        f"[ATTEMPT] {identity.label}\n[PERF STAGE] phase=measure bytes=134217728")
                    (attempt / "watchdog-attempt-1.log").write_text(
                        "timeout: sending signal TERM to command 'bash'" if watchdog else "")
                    if watchdog:
                        for name in ("timeout.log", "timeout-expired-1.log"):
                            (attempt / name).write_text(
                                "configured=15m effective=900s source=invocation kill_after=30s "
                                "checked_at=9999999000 workload=- suite=- mode=9999999999 "
                                f"{identity.label}")
                    process = MagicMock()
                    process.__enter__.return_value.wait.return_value = rc
                    return process

                with patch.object(run_perf, "Popen", side_effect=timeout):
                    self.assertEqual(run_perf.run("cuda", "hybrid", "default", Path(tmp)),
                                     1 if rc in (78, 130, 143, -15) else rc)
                group = plan.directory("cuda") / "hybrid/default"
                self.assertEqual(len(list(group.glob("*/result.json"))), 10)
                report = json.loads((group / "allgather/result.json").read_text())
                self.assertEqual(report["exit"], 143 if rc == -15 else rc)
                self.assertEqual(report["status"], status)
                if watchdog:
                    self.assertEqual((report["watchdog_scope"], report["timeout_source"]), ("mpi", "invocation"))
                else:
                    self.assertNotIn("watchdog_scope", report)
                self.assertEqual(report["last_stage"], "measure")
                self.assertEqual(report["last_bytes"], 134217728)

    def test_launcher_stderr_is_not_watchdog_input(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sitecustomize.py").write_text("""import sys
if sys.argv[0].endswith("timeout_helper.py") and sys.argv[1:2] == ["launch"]:
    print("launcher diagnostic with TERM", file=sys.stderr, flush=True)
""")
            env = dict(os.environ, PYTHONPROFILEIMPORTTIME="1", PYTHONPATH=tmp,
                       FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_TEST_TIMEOUT="5s",
                       FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off")
            proc = subprocess.run(["bash", str(CI / "run_with_timeout.sh"), "cat"],
                                  input="payload\n", env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, 0, proc.stderr[-1000:])
            self.assertIn("launcher diagnostic with TERM", proc.stderr)
            log, = root.glob("*/watchdog-attempt-1.log")
            self.assertEqual(log.read_bytes(), b"")
            self.assertEqual((log.parent / "attempt-1.log").read_text(), "payload\n")
            self.assertFalse((log.parent / "timeout-expired-1.log").exists())

    def test_cancel_after_exec_before_parent_reads_launch_sample(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        # Hold the parent just before it reads the sample. Only cancel after
        # the payload has started, including a silent isolated retry.
        inject = """
set -T
# Bash 4.3 loses BASH_SOURCE in a DEBUG trap that calls a function.
trap '
  if [[ $BASHPID == $$ && $BASH_COMMAND == "read -r checked_at "* && $attempt == "$TARGET" ]]; then
    trap - DEBUG
    for ((i=0; i<500; i++)); do
      [[ -e ran ]] && break
      sleep 0.01
    done
    kill -TERM "$BASHPID"
  fi
' DEBUG
source "$@"
"""
        payload = """
if [[ $TARGET == 2 && ! -f first ]]; then
  echo first-failure
  touch first
  exit 9
fi
if [[ $TARGET == 1 ]]; then echo started; fi
touch ran
exec sleep 10
"""
        for target in ("1", "2"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                env = dict(os.environ, TARGET=target, FLAGCX_CI_LOG_DIR=tmp,
                           FLAGCX_CI_TEST_TIMEOUT="15s", FLAGCX_CI_TEST_MAX_ATTEMPTS=target,
                           FLAGCX_CI_TEST_KILL_AFTER="0.2s")
                args = ["bash", "-c", inject, "bash", str(CI / "run_with_timeout.sh")]
                if target == "2":
                    args.extend(["--isolate-attempts", "cuda-perf-attempts"])
                proc = subprocess.run(args + ["bash", "-c", payload], env=env, cwd=root,
                                      capture_output=True, text=True, timeout=12)
                self.assertEqual(proc.returncode, 143, proc.stderr)
                self.assertTrue((root / "ran").exists(), proc.stderr)
                with patch.dict(os.environ, env):
                    selected = results.validation_root("cuda")
                if target == "2":
                    self.assertEqual(selected, root / "cuda-perf-attempts/attempt-2")
                    first, = selected.parent.glob("attempt-1/*/attempt-1.log")
                    self.assertEqual(first.read_text().strip(), "first-failure")
                log, = selected.glob("*/attempt-1.log")
                self.assertEqual(log.read_text().strip(), "started" if target == "1" else "")
                self.assertTrue(log.with_name("watchdog-attempt-1.log").is_file())

    def test_watchdog_startup_counts_against_deadlines(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Simulate a second of observer initialization and another opening
            # the log. Retries share the original absolute deadline.
            (root / "sitecustomize.py").write_text("""import os, sys, time
from pathlib import Path
clock = Path("clock")
time.time = lambda: float(clock.read_text())
def advance():
    clock.write_text(str(int(clock.read_text()) + 1))
if sys.argv[-1].endswith(".log"):
    advance()
def on_open(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)) and "watchdog-attempt-" in os.fsdecode(args[0]):
        if Path("fail-init").exists():
            raise OSError("simulated monitor log failure")
        advance()
sys.addaudithook(on_open)
""")
            env = dict(os.environ, PYTHONPATH=tmp,
                       FLAGCX_CI_TEST_TIMEOUT="10s", FLAGCX_CI_TEST_MAX_ATTEMPTS="2",
                       FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off",
                       FLAGCX_CI_ATTEMPT_CONTEXT=plan.Invocation("cuda", "homo/default/reduce", PLAN_ID).label)

            def run(label, *options, command=("touch", "ran")):
                (root / "clock").write_text("100")
                env["FLAGCX_CI_LOG_DIR"] = str(root / label)
                return subprocess.run(["bash", str(CI / "run_with_timeout.sh"), *options, *command],
                                      cwd=root, env=env, text=True, capture_output=True, timeout=10)

            deadlines = {"mode": "MODE", "suite": "TEST", "workload": "WORKLOAD"}
            for field in deadlines.values():
                env[f"FLAGCX_CI_{field}_DEADLINE"] = "120"
            for name, field in deadlines.items():
                with self.subTest(source=name):
                    env[f"FLAGCX_CI_{field}_DEADLINE"] = "101.5"
                    proc = run(name)
                    env[f"FLAGCX_CI_{field}_DEADLINE"] = "120"
                    self.assertEqual(proc.returncode, 124, proc.stderr)
                    self.assertFalse((root / "ran").exists())
                    attempt, = (root / name).iterdir()
                    marker, = attempt.iterdir()
                    self.assertEqual(marker.name, "budget-exhausted-1.log")
                    self.assertIn(f"source={name} ", marker.read_text())
                    self.assertEqual(float(marker.read_text().split("checked_at=")[1].split()[0]), 102)

            # Move the simulated clock during duration parsing, after the
            # monitor is ready but before the command can start.
            awk = root / "awk"
            awk.write_text(f"""#!/usr/bin/env bash
if [[ "$2" == duration=* ]]; then echo 104 >clock; fi
exec "{shutil.which('awk')}" "$@"
""")
            awk.chmod(0o755)
            original_path = env["PATH"]
            env["PATH"] = tmp + os.pathsep + original_path
            env["FLAGCX_CI_MODE_DEADLINE"] = "103"
            proc = run("late")
            self.assertEqual(proc.returncode, 124, proc.stderr)
            self.assertFalse((root / "ran").exists())
            attempt, = (root / "late").iterdir()
            marker, = attempt.iterdir()
            self.assertEqual(marker.name, "budget-exhausted-1.log")
            env["FLAGCX_CI_MODE_DEADLINE"] = "107"
            proc = run("shortened", command=("true",))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            log, = (root / "shortened").glob("*/timeout.log")
            self.assertIn("effective=3.000000s source=mode", log.read_text())
            self.assertEqual(float(log.read_text().split("checked_at=")[1].split()[0]), 104)
            env["PATH"] = original_path

            env["FLAGCX_CI_MODE_DEADLINE"] = "101"
            context = env.pop("FLAGCX_CI_ATTEMPT_CONTEXT")
            proc = run("manual", "--isolate-attempts", "isolated")
            self.assertEqual(proc.returncode, 124, proc.stderr)
            self.assertFalse((root / "isolated/last-attempt").exists())
            self.assertFalse((root / "isolated/attempt-1").exists())

            env["FLAGCX_CI_MODE_DEADLINE"] = "103"
            proc = run("retry", "--isolate-attempts", "retries",
                       command=("bash", "-c", "echo first-failure; exit 9"))
            self.assertEqual(proc.returncode, 124, proc.stderr)
            self.assertEqual((root / "retries/last-attempt").read_text().strip(), "1")
            self.assertFalse((root / "retries/attempt-2").exists())
            first, = (root / "retries/attempt-1").glob("*/attempt-1.log")
            self.assertEqual(first.read_text().strip(), "first-failure")

            env["FLAGCX_CI_ATTEMPT_CONTEXT"] = context
            env["FLAGCX_CI_MODE_DEADLINE"] = "105"
            (root / "fail-init").touch()
            proc = run("failed")
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse((root / "ran").exists())
            self.assertFalse(list((root / "failed").glob("*/*.log")))
            (root / "fail-init").unlink()

            proc = run("partial")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((root / "ran").exists())
            log, = (root / "partial").glob("*/timeout.log")
            self.assertIn("effective=3.000000s source=mode", log.read_text())
            self.assertEqual(float(log.read_text().split("checked_at=")[1].split()[0]), 102)

    def test_wrapper_confirms_only_real_timeout_after_wait(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        # The timeout process is the group leader and the direct parent.
        interrupt = """import os, signal, time
pid = os.getppid()
assert pid == os.getpgrp()
signal.signal(signal.SIGTERM, lambda *_: os._exit(124))
os.kill(pid, signal.SIGTERM)
time.sleep(8)
"""
        for command, limit, code, expired in (
            (["bash", "-c", "exit 124"], "5s", 124, False),
            (["bash", "-c", "exit 137"], "5s", 137, False),
            ([sys.executable, "-c", interrupt], "5s", 124, False),
            (["sleep", "8"], "0.5s", 124, True),
            (["bash", "-c", "trap '' TERM; exec sleep 8"], "0.5s", 137, True),
        ):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ, FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_TEST_TIMEOUT=limit,
                           FLAGCX_CI_TEST_KILL_AFTER="0.3s", FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off",
                           FLAGCX_CI_TEST_MAX_ATTEMPTS="1",
                           FLAGCX_CI_ATTEMPT_CONTEXT=plan.Invocation("cuda", "homo/default/reduce", PLAN_ID).label)
                result = subprocess.run(["bash", str(CI / "run_with_timeout.sh"), *command],
                                        env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, code, result.stderr)
                attempt, = Path(tmp).iterdir()
                marker = attempt / "timeout-expired-1.log"
                self.assertEqual(marker.exists(), expired)
                if expired:
                    self.assertEqual(marker.read_text(), (attempt / "timeout.log").read_text())

    def test_pending_async_check_is_bounded_by_watchdog(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = build_report_writer(root, "sendrecv")
            key = "homo/default/sendrecv"
            case = plan.inventory("cuda", {})[key]
            _, env = run_perf.build_command(plan.Invocation("cuda", key, PLAN_ID), case, root, binary)
            # Allow the newly compiled fixture to start before timing out the stuck query.
            limit = 2
            env.update(ASYNC_FAULT="pending", FLAGCX_CI_TEST_TIMEOUT=f"{limit}s",
                       FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off", FLAGCX_CI_TEST_KILL_AFTER="1s")
            proc = subprocess.run(["bash", str(CI / "run_with_timeout.sh"), str(binary)],
                                  env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, 124, proc.stderr)
            info, expired = run_perf.inspect_execution_evidence(
                root, dict(plan.timeout_policy("cuda"), invocation_seconds=limit, mpi_kill_after_seconds=1),
                invocation=plan.Invocation("cuda", key, PLAN_ID))
            self.assertTrue(expired)
            self.assertEqual(info.get("last_stage"), "async-check", proc.stdout + proc.stderr)
            self.assertEqual((root / "rank-2.jsonl").read_text(), "")

    def test_mpi_exit_143_still_runs_all_modes(self):
        key = "homo/default/allgather"
        with planned_driver("cuda", FAIL_KEY=key, FAIL_CODE="143") as (root, base, cmd):
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            self.assertEqual(proc.returncode, 1, proc.stderr)
            launched = (root / "launched").read_text().splitlines()
            self.assertEqual(launched[0], key)
            self.assertCountEqual(launched, plan.inventory("cuda", {}).keys())
            report = json.loads((base / key / "result.json").read_text())
            self.assertEqual((report["status"], report["exit"]), ("FAIL", 143))
            self.assertEqual(sum(json.loads(p.read_text())["status"] == "PASS"
                                 for p in base.rglob("result.json")), 26)

    def test_cancel_during_mpi_creation(self):
        key = "homo/default/allgather"
        case = plan.inventory("cuda", {})[key]
        for sig in (signal.SIGINT, signal.SIGTERM):
            for fail in (False, True):
                with self.subTest(sig=sig, fail=fail), tempfile.TemporaryDirectory() as tmp, \
                        patch.dict(os.environ, FLAGCX_CI_MPI_TIMEOUT="15m",
                                   FLAGCX_CI_MODE_DEADLINE=str(time.time() + 60)), \
                        patch.object(run_perf, "cancel_status", None):
                    children = []

                    def start(*args, **kwargs):
                        if not fail:
                            children.append(subprocess.Popen(["sleep", "5"]))
                        run_perf.cancel(sig, None)
                        run_perf.cancel(signal.SIGTERM if sig == signal.SIGINT else signal.SIGINT, None)
                        if fail:
                            raise OSError("creation failed")
                        return children[0]

                    try:
                        with patch.object(run_perf, "Popen", start), self.assertRaises(SystemExit) as stopped:
                            run_perf.execute(plan.Invocation("cuda", key, PLAN_ID), Path(tmp), case, Path("binary"),
                                             {"plan_id": PLAN_ID}, {"invocation_seconds": 900})
                        self.assertEqual(stopped.exception.code, 128 + sig)
                        self.assertFalse(run_perf.starting_mpi)
                        self.assertFalse((Path(tmp) / "launch.json").exists())
                        if not fail:
                            self.assertEqual(children[0].returncode, -signal.SIGTERM)
                    finally:
                        for child in children:
                            if child.poll() is None:
                                child.kill()
                                child.wait()

    def test_driver_cancellation_stops_active_mpi(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(sig=sig), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cmd, env = fake_perf_driver(root, "cuda")
                ready = root / "launched"
                Path(env["FLAGCX_CI_MPIRUN"]).write_text(
                    """#!/bin/bash
trap 'trap "" TERM; echo stopped >> "$LAUNCH_LOG"; exit 0' TERM
echo ready >> "$LAUNCH_LOG"
while true; do sleep 0.1; done
""")
                with patch.dict(os.environ, env, FLAGCX_CI_MPI_KILL_AFTER="1s", FLAGCX_CI_PERF_TIMEOUT="10s"):
                    plan.initialize("cuda")
                    with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) as proc:
                        deadline = time.monotonic() + 10
                        while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                            time.sleep(0.05)
                        proc.send_signal(sig)
                        _, err = proc.communicate(timeout=10)
                        self.assertEqual(proc.returncode, 128 + sig, err)
                    self.assertEqual(ready.read_text().splitlines(), ["ready", "stopped"])
                    self.assertEqual(len(list(plan.directory("cuda").rglob("launch.json"))), 1)


if __name__ == "__main__":
    unittest.main()
