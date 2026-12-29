"""Host-only tests for regular perf cancellation."""
import contextlib
import errno
import io
import runpy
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
        CI, PLAN_ID, TIMER_EXIT_HOOK, PerfTestCase, build_report_writer, fake_perf_driver, plan, planned_driver,
        results, run_perf, timeout_wrapper_unsupported
    )
else:
    from perf_test_common import (
        CI, PLAN_ID, TIMER_EXIT_HOOK, PerfTestCase, build_report_writer, fake_perf_driver, plan, planned_driver,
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
                                     (130, False, "FAIL"), (143, False, "FAIL"), (125, False, "FAIL"),
                                     (-15, False, "FAIL"), (-9, False, "FAIL")):
            with tempfile.TemporaryDirectory() as tmp, patch.dict(
                    os.environ, FLAGCX_CI_PLATFORM="cuda", FLAGCX_CI_IGNORE_TEST="{}",
                    FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_MODE_DEADLINE="9999999999",
                    FLAGCX_CI_MPI_TIMEOUT="15m"), contextlib.redirect_stdout(io.StringIO()):
                plan.initialize("cuda")
                (Path(tmp) / "perf_allgather").touch(mode=0o755)

                def timeout(args, env, pass_fds):
                    if rc >= 0:
                        os.write(pass_fds[0], f"complete {rc}\n".encode())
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
                    expected = 1 if rc in (78, 125, 130, 143) else rc
                    self.assertEqual(run_perf.run("cuda", "hybrid", "default", Path(tmp)),
                                     125 if rc < 0 else expected)
                group = plan.directory("cuda") / "hybrid/default"
                self.assertEqual(len(list(group.glob("*/result.json"))), 1 if rc < 0 else 10)
                report = json.loads((group / "allgather/result.json").read_text())
                self.assertEqual(report["exit"], 128 - rc if rc < 0 else rc)
                self.assertEqual(report["status"], status)
                if rc < 0:
                    self.assertIn("cleanup unconfirmed", report["reason"])
                    continue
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
  if [[ $BASHPID == $$ && $BASH_COMMAND == "read -r "*" checked_at duration "* && $attempt == "$TARGET" ]]; then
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
                env = dict(os.environ, TARGET=target, PWD=tmp, FLAGCX_CI_LOG_DIR=tmp,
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

    def test_stalled_watchdog_startup_is_bounded_and_reaped(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        for phase in ("invocation", "mode"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                # Keep the pipe open without sending ready or the clock sample.
                (root / "sitecustomize.py").write_text("""import os, signal, sys, time
if sys.argv[0].endswith("timeout_helper.py") and sys.argv[1] == "launch":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with open("helper.pid", "w") as out:
        print(os.getpid(), file=out)
    time.sleep(4)
    open("escaped", "w").close()
""")
                env = dict(os.environ, PYTHONPATH=tmp, FLAGCX_CI_LOG_DIR=tmp,
                           FLAGCX_CI_TEST_TIMEOUT="2s", FLAGCX_CI_TEST_KILL_AFTER="0.3s",
                           FLAGCX_CI_TEST_MAX_ATTEMPTS="2", FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off",
                           FLAGCX_CI_TEST_DEADLINE="", FLAGCX_CI_WORKLOAD_DEADLINE="",
                           FLAGCX_CI_MODE_DEADLINE="", FLAGCX_CI_ATTEMPT_CONTEXT="test")
                if phase == "mode":
                    env.update(FLAGCX_CI_TEST_TIMEOUT="30s", FLAGCX_CI_MODE_DEADLINE=str(time.time() + 2))
                proc = subprocess.run(["bash", str(CI / "run_with_timeout.sh"), "touch", "ran"],
                                      cwd=tmp, env=env, text=True, capture_output=True, timeout=10)
                self.assertEqual(proc.returncode, 124, proc.stderr)
                self.assertNotIn("retrying once", proc.stderr)
                self.assertFalse((root / "escaped").exists())
                self.assertFalse((root / "ran").exists())
                self.assertFalse(list(root.rglob("timeout-expired-*.log")))
                with self.assertRaises(ProcessLookupError):
                    os.kill(int((root / "helper.pid").read_text()), 0)

    def test_shutdown_bounds_full_pipe_and_sampler(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        for target in ("tee", "sampler", "cancel"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                env = dict(os.environ, FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_TEST_TIMEOUT="1s",
                           FLAGCX_CI_TEST_KILL_AFTER="0.4s", FLAGCX_CI_TEST_MAX_ATTEMPTS="1",
                           FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="auto", PYTHONPATH=tmp)
                # A stopped reader leaves no space for even one more diagnostic.
                if target == "tee":
                    (root / "tee").write_text("#!/bin/sh\necho $$ > stalled\nexec sleep 5\n")
                    (root / "tee").chmod(0o755)
                    env["PATH"] = tmp + os.pathsep + env["PATH"]
                    command = "import os; os.write(1, b'x' * 4194304)"
                else:
                    (root / "sitecustomize.py").write_text("""import os, signal, sys, time
if sys.argv[0].endswith("collect_process_stacks.py"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with open("stalled", "w") as f:
        print(os.getpid(), file=f)
    time.sleep(5)
""")
                    command = "import time; time.sleep(0.35)"
                if target == "cancel":
                    command = "import os, signal, time; os.kill(int(os.environ['WRAPPER']), signal.SIGTERM); time.sleep(5)"
                start = time.monotonic()
                proc = subprocess.run(["bash", "-c", 'export WRAPPER=$$; exec bash "$@"', "bash",
                                       str(CI / "run_with_timeout.sh"), sys.executable, "-c", command],
                                      cwd=tmp, env=env, text=True, capture_output=True, timeout=9)
                self.assertLess(time.monotonic() - start, 3.5, proc.stderr)
                self.assertEqual(proc.returncode, {"tee": 124, "cancel": 143}.get(target, 0), proc.stderr)
                if target == "tee":
                    self.assertIn("log drain failed", proc.stderr)
                pid = root / "stalled"
                if target != "cancel" or pid.exists():
                    with self.assertRaises(ProcessLookupError):
                        os.kill(int(pid.read_text()), 0)

    def test_mode_timeout_bounds_driver_and_allows_later_modes(self):
        with planned_driver("cuda", FLAGCX_CI_PERF_MODE_BUDGET="1s",
                            FLAGCX_CI_TEST_KILL_AFTER="0.3s") as (root, base, cmd):
            (root / "ci/run_perf.py").write_text("""import os, signal, sys, time
with open(os.environ["LAUNCH_LOG"], "a") as f:
    print(sys.argv[1], file=f)
if sys.argv[1] == "homo":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(5)
""")
            start = time.monotonic()
            proc = subprocess.run(cmd, text=True, capture_output=True, timeout=10)
            self.assertLess(time.monotonic() - start, 4, proc.stderr)
            self.assertEqual(proc.returncode, 124, proc.stderr)
            self.assertEqual((root / "launched").read_text().splitlines(), ["homo", "hybrid", "hybrid", "unirunner", "unirunner"])
            self.assertIn("homo/default", (base / "mode-timeouts.log").read_text())

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux child subreaper")
    def test_mode_driver_death_reaps_detached_workers_before_next_mode(self):
        with planned_driver("cuda", FLAGCX_CI_TEST_KILL_AFTER="0.6s") as (root, base, cmd):
            (root / "ci/run_perf.py").write_text("""import os, signal, sys, time
from pathlib import Path
if sys.argv[1] == "homo":
    if os.fork() == 0:
        os.setsid()
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        Path("pid").write_text(str(os.getpid()))
        time.sleep(5)
        os._exit(0)
    while not Path("pid").exists():
        time.sleep(0.01)
    os.kill(os.getpid(), signal.SIGKILL)
with open("next", "a") as f:
    print(sys.argv[1], Path("/proc", Path("pid").read_text()).exists(), file=f)
""")
            proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=9)
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual((root / "next").read_text().splitlines(),
                             ["hybrid False"] * 2 + ["unirunner False"] * 2, proc.stderr)

    def test_slow_attempt_publication_never_starts_or_retries(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sitecustomize.py").write_text("""import sys, time
def pause(event, args):
    if event == "os.rename" and str(args[0]).endswith("last-attempt.tmp"):
        open("publishing", "w").close()
        time.sleep(2.4)
sys.addaudithook(pause)
""")
            env = dict(os.environ, PYTHONPATH=tmp, FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_TEST_TIMEOUT="0.7s",
                       FLAGCX_CI_TEST_KILL_AFTER="0.4s", FLAGCX_CI_TEST_MAX_ATTEMPTS="2")
            start = time.monotonic()
            proc = subprocess.run(["bash", str(CI / "run_with_timeout.sh"), "--isolate-attempts",
                                   "runs", "touch", "ran"], cwd=root, env=env, capture_output=True, text=True, timeout=7)
            self.assertLess(time.monotonic() - start, 2.3, proc.stderr)
            self.assertEqual(proc.returncode, 124, proc.stderr)
            self.assertTrue((root / "publishing").exists())
            self.assertFalse((root / "runs/last-attempt").exists())
            self.assertFalse((root / "ran").exists())
            self.assertFalse(list(root.rglob("timeout-expired-*.log")))
            self.assertNotIn("retrying once", proc.stderr)

    def test_mpi_log_drain_failure_stops_perf_and_preserves_command_status(self):
        key = "homo/default/allgather"
        for code in (0, 7):
            with self.subTest(code=code), planned_driver(
                    "cuda", FAIL_KEY=key, FAIL_CODE=str(code)) as (root, base, cmd):
                tee = root / "tee"
                tee.write_text(f'#!/bin/sh\n"{shutil.which("tee")}" "$@"\nexit 1\n')
                tee.chmod(0o755)
                env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"])
                proc = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=15)
                self.assertEqual(proc.returncode, 125, proc.stderr)
                self.assertIn("log drain failed", proc.stderr)
                self.assertEqual((root / "launched").read_text().splitlines(), [key])
                self.assertEqual((base / "cleanup-failed").read_text().strip(), "homo/default")
                result = json.loads((base / key / "result.json").read_text())
                self.assertEqual((result["status"], result["exit"]), ("FAIL", code or 1))
                self.assertIn("cleanup unconfirmed", result["reason"])

    def test_kill_leaves_time_for_log_drain_and_retry(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tee = root / "tee"
            tee.write_text(f'#!/bin/sh\n"{shutil.which("tee")}" "$@" || exit $?\nsleep 0.12\n')
            tee.chmod(0o755)
            env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"], FLAGCX_CI_LOG_DIR=tmp,
                       FLAGCX_CI_TEST_TIMEOUT="0.75s", FLAGCX_CI_TEST_MAX_ATTEMPTS="2",
                       FLAGCX_CI_TEST_KILL_AFTER="0.4s", FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off")
            proc = subprocess.run(["bash", str(CI / "run_with_timeout.sh"), "bash", "-c",
                                   "test -f first && exit 0; touch first; trap '' TERM; exec sleep 6"],
                                  cwd=root, env=env, capture_output=True, text=True, timeout=7)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("retrying once", proc.stderr)
            log, = root.glob("*/watchdog-attempt-1.log")
            self.assertIn("KILL", log.read_text())
            self.assertTrue(log.with_name("timeout-expired-1.log").exists())

    def test_supervisor_lost_between_spawn_and_sample_stops_perf(self):
        for phase in ("authorized", "spawned", "sampled", "unwritable"):
            with self.subTest(phase=phase), planned_driver(
                    "enflame", FLAGCX_CI_MPI_KILL_AFTER="0.4s", FLAGCX_CI_TEST_KILL_AFTER="0.8s"
            ) as (root, base, cmd):
                (root / "sitecustomize.py").write_text("""import os, signal, subprocess, sys
if sys.argv[1:2] == ["launch"] and "/allgather/" in sys.argv[8]:
    phase = os.environ["FAULT_PHASE"]
    spawn, write = subprocess.Popen, os.write
    def lose_supervisor(*args, **kwargs):
        if phase == "authorized":
            os.kill(os.getpid(), signal.SIGKILL)
        child = spawn(*args, **kwargs)
        with open("worker", "w") as out:
            print(child.pid, file=out)
        if phase == "spawned":
            os.kill(os.getpid(), signal.SIGKILL)
        return child
    def lose_after_sample(fd, data):
        n = write(fd, data)
        if fd == 3 and len(data.split()) == 4:
            if phase == "unwritable":
                # Even root cannot create the diagnostic file over a directory.
                os.mkdir(os.path.join(os.path.dirname(sys.argv[8]), "cleanup-failed"))
            os.kill(os.getpid(), signal.SIGKILL)
        return n
    subprocess.Popen, os.write = lose_supervisor, lose_after_sample
""")
                (root / "mpirun").write_text(
                    '#!/bin/sh\ncase "$FLAGCX_CI_LOG_DIR" in */allgather) exec sleep 4 ;; esac\nexit 7\n')
                env = dict(os.environ, FAULT_PHASE=phase,
                           PYTHONPATH=str(root) + os.pathsep + os.getenv("PYTHONPATH", ""))
                proc = subprocess.run(cmd, env=env, cwd=root, text=True, capture_output=True, timeout=12)
                self.assertEqual(proc.returncode, 125, proc.stderr)
                self.assertEqual(len(list(base.rglob("launch.json"))), 1)
                markers = [p for p in base.glob("*/*/*/*/cleanup-failed") if p.is_file()]
                self.assertEqual(len(markers), int(phase != "unwritable"))
                if phase == "unwritable":
                    self.assertIn("cannot record cleanup failure", proc.stderr)
                self.assertEqual((base / "cleanup-failed").read_text().strip(), "homo/default")
                self.assertFalse(list(base.rglob("timeout-expired-*.log")))
                self.assertEqual((root / "worker").exists(), phase != "authorized")
                if phase != "authorized" and sys.platform.startswith("linux"):
                    with self.assertRaises(ProcessLookupError):
                        os.kill(int((root / "worker").read_text()), 0)

    def test_group_exiting_between_term_and_cont_requires_confirmation(self):
        remaining = runpy.run_path(str(CI / "timeout_helper.py"))["remaining"]
        with patch.dict(remaining.__globals__, LINUX=False), patch.object(
                os, "killpg", side_effect=[None, PermissionError(), PermissionError(), ProcessLookupError()]):
            notified = set()
            self.assertTrue(remaining(123, signal.SIGTERM, notified))
            self.assertTrue(remaining(123, signal.SIGKILL, notified))
            self.assertFalse(remaining(123, signal.SIGKILL, notified))

    def test_stop_status_survives_result_and_stderr_failures(self):
        cases = {f"homo/default/{op}": dict(runner="HOMO", exclusion=None)
                 for op in ("allgather", "sendrecv")}
        inventory = dict(plan_id=PLAN_ID, runner_ip="192.0.2.4", timeout_policy={}, cases=cases)
        for code in (125, 130, 143):
            for fault in ("none", "once", "always", "both"):
                with self.subTest(code=code, fault=fault), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    for op in ("allgather", "sendrecv"):
                        (root / f"perf_{op}").touch(mode=0o755)

                    def stop(identity, folder, case, binary, result, policy):
                        if code == 125:
                            raise ChildProcessError("cleanup unconfirmed")
                        result.update(status="FAIL", reason="wrapper cancelled", exit=code)
                        return code

                    full = OSError(errno.ENOSPC, "disk full")

                    def publish(path, result):
                        if fault in ("always", "both") or (fault == "once" and save.call_count == 1):
                            raise full
                        plan.write_json(path, result)

                    with patch.dict(os.environ, clear=True), patch.object(run_perf, "directory", return_value=root), \
                            patch.object(run_perf, "load_verified_plan", return_value=inventory), \
                            patch.object(run_perf, "execute", side_effect=stop) as execute, \
                            patch.object(run_perf, "write_json", side_effect=publish) as save, \
                            patch.object(os, "write", side_effect=full if fault == "both" else None) as diagnostic:
                        self.assertEqual(run_perf.run("cuda", "homo", "default", root), code)
                    execute.assert_called_once()
                    save.assert_called_once()
                    self.assertEqual((root / "homo/default/allgather/result.json").exists(), fault == "none")
                    self.assertFalse((root / "homo/default/sendrecv").exists())
                    if fault != "none":
                        diagnostic.assert_called_once()
                        self.assertEqual(diagnostic.call_args.args[0], 2)
                        self.assertIn(b"disk full", diagnostic.call_args.args[1])

    def test_unwritable_result_stops_later_modes(self):
        for code in (125, 130, 143):
            with self.subTest(code=code), planned_driver("cuda") as (root, base, cmd):
                # Block atomic result publication even as root. The missing
                # acknowledgement for 125 must also stop the mode scheduler.
                wrapper = root / "ci/run_mpi_with_timeout.sh"
                wrapper.write_text("""#!/usr/bin/env python3
import os, sys
from pathlib import Path
code = int(os.environ["STOP_CODE"])
(Path(os.environ["FLAGCX_CI_LOG_DIR"]) / "result.tmp").mkdir()
if code != 125:
    os.write(int(os.environ["FLAGCX_CI_COMPLETION_FD"]), f"cancelled {code}\\n".encode())
sys.exit(code)
""")
                proc = subprocess.run(cmd, env=dict(os.environ, STOP_CODE=str(code)), cwd=root,
                                      text=True, capture_output=True, timeout=15)
                self.assertEqual(proc.returncode, code, proc.stderr)
                self.assertIn("result.tmp", proc.stderr)
                self.assertEqual(list(base.rglob("launch.json")), [base / "homo/default/allgather/launch.json"])
                self.assertFalse((base / "hybrid").exists() or (base / "unirunner").exists())
                self.assertEqual((base / "cleanup-failed").is_file(), code == 125)
                self.assertEqual(results.validate("cuda"), 1)
                output = Path(os.environ["GITHUB_OUTPUT"])
                self.assertFalse(output.exists() and "coverage=" in output.read_text())

    def test_inner_cancel_stops_platform(self):
        for target in ("$PPID", "$WRAPPER_PID"):
            with self.subTest(target=target), planned_driver("enflame") as (root, base, cmd):
                wrapper = root / "ci/run_with_timeout.sh"
                wrapper.write_text(wrapper.read_text().replace(
                    "set -euo pipefail", "set -euo pipefail\nexport WRAPPER_PID=$$", 1))
                (root / "mpirun").write_text(f'#!/bin/sh\nset -eu\nkill -TERM "{target}"\nexec sleep 5\n')
                proc = subprocess.run(cmd, cwd=root, text=True, capture_output=True, timeout=10)
                self.assertEqual(proc.returncode, 143, proc.stderr)
                record, = base.rglob("result.json")
                self.assertIn("cancelled", json.loads(record.read_text())["reason"])
                self.assertFalse(list(base.rglob("timeout-expired-*.log")))

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux child subreaper")
    def test_marker_open_cannot_block_supervision(self):
        for name in ("timeout.log", "cleanup-failed", "ready"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                env = dict(os.environ, STALL=name, PYTHONPATH=tmp, FLAGCX_CI_LOG_DIR=tmp,
                           FLAGCX_CI_TEST_TIMEOUT="1s", FLAGCX_CI_TEST_KILL_AFTER="0.4s",
                           FLAGCX_CI_ATTEMPT_CONTEXT="test", FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off")
                if name == "ready":
                    env["FLAGCX_CI_SUITE_CONTROL"] = tmp
                    (root / "ready").touch()
                (root / "sitecustomize.py").write_text("""import os, sys
from pathlib import Path
if sys.argv[1:2] == ["launch"] and os.environ["STALL"] != "ready":
    os.mkfifo(Path(sys.argv[8]).parent / os.environ["STALL"])
""")
                payload = """import os, signal
if os.environ["STALL"] == "cleanup-failed":
    os.kill(os.getppid(), signal.SIGKILL)
if os.environ["STALL"] == "ready":
    os.mkfifo("ready")
"""
                proc = subprocess.run(["bash", CI / "run_with_timeout.sh", sys.executable, "-S", "-c", payload],
                                      cwd=tmp, env=env, capture_output=True, text=True, timeout=3)
                self.assertEqual(proc.returncode, 125, proc.stderr)
                self.assertTrue(any(p.is_fifo() for p in root.rglob(name)))

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux child subreaper")
    def test_standalone_wrapper_reaps_after_supervision_loss(self):
        # No outer mode or container supervisor is available to collect orphans.
        payload = """import os, signal, time
from pathlib import Path
parent = os.getppid()
guard = int(Path(f'/proc/{parent}/stat').read_text().rsplit(')', 1)[1].split()[1])
if os.environ['TARGET'] == 'guard':
    assert b'timeout_helper.py' in Path(f'/proc/{guard}/cmdline').read_bytes()
signal.signal(signal.SIGTERM, signal.SIG_IGN)
if not os.fork():
    os.setsid()
    if os.fork():
        os._exit(0)
    Path('rank').write_text(str(os.getpid()))
else:
    os.wait()
    while not Path('rank').exists():
        time.sleep(0.01)
    Path('worker').write_text(str(os.getpid()))
    if os.environ['TARGET'].startswith('stop'):
        Path('timer').write_text(str(parent))
        target = os.environ['TARGET']
        os.kill(guard if 'guard' in target else parent, signal.SIGSTOP)
        if 'cancel' in target:
            wrapper = int(Path(f'/proc/{guard}/stat').read_text().rsplit(')', 1)[1].split()[1])
            os.kill(wrapper, signal.SIGTERM)
    else:
        os.kill(parent if os.environ['TARGET'] == 'supervisor' else guard, signal.SIGKILL)
time.sleep(12)
"""
        for target in ("supervisor", "guard", "stop", "stop-cancel", "stop-mode",
                       "stop-guard-cancel", "stop-guard-cancel-mode"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                env = dict(os.environ, TARGET=target, FLAGCX_CI_TEST_MAX_ATTEMPTS="2",
                           FLAGCX_CI_TEST_KILL_AFTER="0.6s", FLAGCX_CI_TEST_TIMEOUT="1s",
                           FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off", FLAGCX_CI_LOG_DIR=tmp)
                try:
                    cmd = ["bash", CI / "run_with_timeout.sh", sys.executable, "-c", payload]
                    if target.endswith("-mode"):
                        cmd, extra = fake_perf_driver(root, "cuda")
                        env.update(extra, FLAGCX_CI_PERF_MODE_BUDGET="1s")
                        (root / "perf/cuda").mkdir(parents=True)
                        (root / "ci/run_perf.py").write_text(payload)
                    with (root / "output").open("w") as log:
                        proc = subprocess.run(cmd, cwd=tmp, env=env, stdout=log, stderr=log, timeout=6)
                    output = (root / "output").read_text()
                    self.assertEqual(proc.returncode, 143 if "cancel" in target else 125, output)
                    self.assertNotIn("retrying once", output)
                    if "cancel" not in target:
                        self.assertTrue(list(root.rglob("cleanup-failed")), output)
                    for name in ("worker", "rank", "timer"):
                        if not (root / name).exists():
                            self.assertEqual(name, "timer")
                            continue
                        with self.assertRaises(ProcessLookupError, msg=name):
                            os.kill(int((root / name).read_text()), 0)
                finally:
                    for marker in (root / "worker", root / "rank", root / "timer"):
                        if marker.exists():
                            with contextlib.suppress(ProcessLookupError):
                                os.kill(int(marker.read_text()), signal.SIGKILL)

    def test_launch_filesystem_steps_share_startup_deadline(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        for stage in (".preparing-", ".attempt.pipe", ".pipe.start", "/ready", "rollback"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                name = "mv" if stage == ".preparing-" else "rm"
                tool = root / name
                tool.write_text(f"""#!/bin/bash
if [[ "$STALL" == rollback ]]; then
  if [[ "$*" == */ready ]]; then /bin/rm "$@"; exit 1; fi
  STALL=attempt-1.log
fi
if [[ "$*" == *"$STALL"* && ! -f stalled ]]; then
  touch stalled
  sleep 2
  touch escaped
fi
exec "{shutil.which(name)}" "$@"
""")
                tool.chmod(0o755)
                (root / "ready").touch()
                env = dict(os.environ, PATH=f"{tmp}:{os.environ['PATH']}", STALL=stage,
                           FLAGCX_CI_SUITE_CONTROL=tmp, FLAGCX_CI_LOG_DIR=tmp,
                           FLAGCX_CI_TEST_TIMEOUT="0.8s", FLAGCX_CI_TEST_KILL_AFTER="0.4s",
                           FLAGCX_CI_MODE_DEADLINE=str(time.time() + 30),
                           FLAGCX_CI_ATTEMPT_CONTEXT="identity", FLAGCX_CI_TEST_MAX_ATTEMPTS="2")
                args = ["--isolate-attempts", "attempts"] if name == "mv" else []
                with (root / "ack").open("w") as ack:
                    env["FLAGCX_CI_COMPLETION_FD"] = str(ack.fileno())
                    proc = subprocess.run(["bash", CI / "run_with_timeout.sh", *args, "touch", "ran"],
                                          env=env, cwd=root, pass_fds=(ack.fileno(),),
                                          capture_output=True, text=True, timeout=5)
                self.assertTrue((root / "stalled").exists(), proc.stderr)
                rollback = stage == "rollback"
                self.assertEqual(proc.returncode, 125 if rollback else 124, proc.stderr)
                self.assertFalse((root / "escaped").exists() or (root / "ran").exists())
                self.assertEqual((root / "ack").read_text(), "" if rollback else "complete 124\n")
                self.assertEqual((root / "ready").exists(), not rollback)
                self.assertFalse(list(root.rglob("timeout-expired-*.log")))

    def test_expiry_after_permit_restores_unstarted_attempt(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        for offset in (10, 90):
            with self.subTest(offset=offset), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                # Advance only the helper clock after consuming the permit.
                (root / "sitecustomize.py").write_text("""import contextlib, os, sys, time
if sys.argv[1:2] == ['launch']:
    original, now = os.fdopen, time.time
    @contextlib.contextmanager
    def opened(fd, *args, **kwargs):
        with original(fd, *args, **kwargs) as f:
            yield f
        if fd == 4:
            time.time = lambda: now() + float(os.environ['OFFSET'])
    os.fdopen = opened
""")
                (root / "ready").touch()
                with (root / "ack").open("w") as ack:
                    env = dict(os.environ, OFFSET=str(offset), PYTHONPATH=tmp, FLAGCX_CI_LOG_DIR=tmp,
                               FLAGCX_CI_SUITE_CONTROL=tmp, FLAGCX_CI_ATTEMPT_CONTEXT="identity",
                               FLAGCX_CI_COMPLETION_FD=str(ack.fileno()), FLAGCX_CI_TEST_TIMEOUT="5s",
                               FLAGCX_CI_MODE_DEADLINE=str(time.time() + 60))
                    proc = subprocess.run(["bash", CI / "run_with_timeout.sh", "touch", "ran"], env=env,
                                          cwd=tmp, pass_fds=(ack.fileno(),), capture_output=True, timeout=8)
                self.assertEqual(proc.returncode, 124, proc.stderr)
                self.assertEqual((root / "ack").read_text(), "complete 124\n")
                self.assertFalse((root / "ran").exists())
                self.assertTrue((root / "ready").exists())
                self.assertEqual(bool(list(root.rglob("budget-exhausted-*.log"))), offset == 90)
                self.assertFalse(list(root.rglob("timeout-expired-*.log")))

    def test_preparation_stalls_cannot_launch_workload(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        for stage in ("fifo", "address", "plan"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                ci = root / ".github/scripts/ci"
                ci.mkdir(parents=True)
                shutil.copy(CI / "timeouts.sh", ci)
                (ci / "perf_plan.py").write_text("""import os, sys, time
if os.environ['STALL'] == ('address' if '--runner-ip' in sys.argv else 'plan'):
    time.sleep(5)
    open('escaped', 'w').close()
print('192.0.2.1 explicit')
""")
                fifo = root / "mkfifo"
                fifo.write_text('#!/bin/sh\nsleep 5\ntouch escaped\n')
                fifo.chmod(0o755)
                env = dict(os.environ, FLAGCX_CI_TEST_TIMEOUT="0.7s", FLAGCX_CI_WORKLOAD_TIMEOUT="0.7s",
                           FLAGCX_CI_LOG_DIR=tmp, PATH=tmp + os.pathsep + os.environ["PATH"],
                           GITHUB_WORKSPACE=tmp, STALL=stage)
                args = ([CI / "run_with_timeout.sh", "touch", "ran"] if stage == "fifo" else
                        [CI / "run_hardware_workload.sh", "enflame", "perf", "env", ""])
                proc = subprocess.run(["bash", *args], env=env, cwd=root, text=True, capture_output=True, timeout=4)
                self.assertEqual(proc.returncode, 124, proc.stderr)
                self.assertFalse((root / "ran").exists() or (root / "escaped").exists())

    def test_term_reaches_foreground_worker_before_kill(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "worker.py").write_text("""import signal, sys, time
def stop(*args):
    print('worker flushed', flush=True)
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
time.sleep(8)
""")
            env = dict(os.environ, FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_TEST_TIMEOUT="1s",
                       FLAGCX_CI_TEST_KILL_AFTER="1s", FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off")
            proc = subprocess.run(["bash", CI / "run_with_timeout.sh", "bash", "-c",
                                   "trap 'echo parent-stopped; exit 0' TERM; python3 worker.py; exit 1"],
                                  cwd=root, env=env, capture_output=True, text=True, timeout=6)
            self.assertEqual(proc.returncode, 124, proc.stderr)
            self.assertIn("worker flushed", proc.stdout)
            self.assertIn("parent-stopped", proc.stdout)

    def test_control_pipe_timeout_is_local_to_first_mode(self):
        with planned_driver("cuda", FLAGCX_CI_PERF_MODE_BUDGET="1.5s") as (root, base, cmd):
            fifo = root / "mkfifo"
            fifo.write_text("""#!/bin/bash
if [[ ! -f stalled ]]; then
  touch stalled
  "$REAL_FIFO" "$3"
  sleep 5
fi
exec "$REAL_FIFO" "$@"
""")
            fifo.chmod(0o755)
            (root / "ci/run_perf.py").write_text(
                'import sys\nwith open("runs", "a") as log: print(sys.argv[1], file=log)\n')
            env = dict(os.environ, REAL_FIFO=shutil.which("mkfifo"), PATH=f"{root}:{os.environ['PATH']}")
            proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(proc.returncode, 124, proc.stderr)
            self.assertEqual((root / "runs").read_text().splitlines(), ["hybrid", "hybrid", "unirunner", "unirunner"])
            self.assertIn("homo/default source=mode", (base / "mode-timeouts.log").read_text())

    def test_mode_expiry_before_mpi_permit_is_incomplete(self):
        for stage in ("mkdir", "fifo", "ready"):
            with self.subTest(stage=stage), planned_driver(
                    "enflame", FLAGCX_CI_PERF_MODE_BUDGET="2s") as (root, base, cmd):
                tool = root / ("mkdir" if stage == "mkdir" else "mkfifo")
                real = shutil.which(tool.name)
                tool.write_text(f"""#!/bin/bash
if [[ "$*" == *allgather* ]]; then touch stalled; sleep 6; fi
exec "{real}" "$@"
""")
                tool.chmod(0o755)
                if stage == "ready":
                    tool.unlink()
                    (root / "sitecustomize.py").write_text(
                        'import time, sys\nif sys.argv[1:2] == ["launch"]:\n'
                        '    open("stalled", "w").close()\n    time.sleep(6)\n')
                env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}",
                           PYTHONPATH=f"{root}:{os.getenv('PYTHONPATH', '')}")
                proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=15)
                self.assertEqual(proc.returncode, 124, proc.stderr)
                self.assertTrue((root / "stalled").exists())
                self.assertFalse((root / "launched").exists())
                for _ in range(2):
                    self.assertEqual(results.validate("enflame"), 1)
                    self.assertFalse((base / "homo/default/allgather/result.json").exists())
                    errors = json.loads((base / "summary.json").read_text())["errors"]
                    self.assertTrue(any("homo/default/allgather: INCOMPLETE" in e for e in errors))
                    self.assertTrue(any("mode budget exceeded" in e for e in errors))

    def test_setup_cancellation_reaps_nested_command(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(sig=sig), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                tool = root / "mkdir"
                tool.write_text("#!/bin/bash\ntrap '' TERM\ntouch stalled\nsleep 5\ntouch escaped\n")
                tool.chmod(0o755)
                env = dict(os.environ, PATH=f"{tmp}:{os.environ['PATH']}", FLAGCX_CI_LOG_DIR=tmp,
                           FLAGCX_CI_TEST_KILL_AFTER="0.5s")
                with subprocess.Popen(["bash", CI / "run_with_timeout.sh", "touch", "ran"], cwd=root,
                                      env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
                    end = time.monotonic() + 4
                    while not (root / "stalled").exists() and time.monotonic() < end:
                        time.sleep(0.01)
                    self.assertTrue((root / "stalled").exists())
                    proc.send_signal(sig)
                    proc.communicate(timeout=3)
                    self.assertEqual(proc.returncode, 128 + sig)
                self.assertFalse((root / "escaped").exists() or (root / "ran").exists())

    def test_retry_setup_timeout_keeps_only_published_attempt(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tool = root / "mktemp"
            tool.write_text('#!/bin/bash\nif [[ -f ran ]]; then sleep 6; fi\nexec "$REAL_TEMP" "$@"\n')
            tool.chmod(0o755)
            env = dict(os.environ, REAL_TEMP=shutil.which("mktemp"), PATH=f"{tmp}:{os.environ['PATH']}",
                       FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_TEST_MAX_ATTEMPTS="2",
                       FLAGCX_CI_TEST_TIMEOUT="1.5s", FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off")
            proc = subprocess.run(["bash", CI / "run_with_timeout.sh", "--isolate-attempts",
                                   "cuda-perf-attempts", "bash", "-c", "echo ran >> ran; exit 7"],
                                  env=env, cwd=root, capture_output=True, text=True, timeout=8)
            self.assertEqual(proc.returncode, 124, proc.stderr)
            self.assertEqual((root / "ran").read_text(), "ran\n")
            with patch.dict(os.environ, FLAGCX_CI_LOG_DIR=tmp):
                self.assertEqual(results.validation_root("cuda"), root / "cuda-perf-attempts/attempt-1")
            self.assertFalse(list((root / "cuda-perf-attempts").glob(".preparing-*")))

    def test_mode_startup_cannot_consume_next_budget(self):
        with planned_driver("cuda", FLAGCX_CI_PERF_MODE_BUDGET="1s",
                            FLAGCX_CI_TEST_KILL_AFTER="0.3s") as (root, base, cmd):
            (root / "sitecustomize.py").write_text("""import signal, sys, time
if sys.argv[1:2] == ["mode"] and "homo" in sys.argv:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    open("stall", "w").close()
    time.sleep(3)
    open("escaped", "w").close()
""")
            (root / "ci/run_perf.py").write_text("""import sys
with open("runs", "a") as log:
    print(sys.argv[1], file=log)
""")
            env = dict(os.environ, PYTHONPATH=str(root) + os.pathsep + os.getenv("PYTHONPATH", ""))
            proc = subprocess.run(cmd, env=env, cwd=root, text=True, capture_output=True, timeout=9)
            self.assertEqual(proc.returncode, 124, proc.stderr)
            self.assertTrue((root / "stall").exists())
            self.assertFalse((root / "escaped").exists())
            self.assertEqual((root / "runs").read_text().splitlines(), ["hybrid", "hybrid", "unirunner", "unirunner"])
            self.assertIn("homo/default", (base / "mode-timeouts.log").read_text())

    def test_completion_precedes_late_clock_and_hung_supervisor_exit_is_bounded(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        for fault, code in (("late", 0), ("late", 7), ("shutdown", 0)):
            with self.subTest(fault=fault, code=code), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "sitecustomize.py").write_text(TIMER_EXIT_HOOK + """import subprocess
if sys.argv[1:2] == ["launch"]:
    wait = subprocess.Popen.wait
    def observe_return(self, *args, **kwargs):
        rc = wait(self, *args, **kwargs)
        with open("observed", "w") as out:
            print(time.monotonic(), file=out)
        if os.environ["FAULT"] == "late":
            # Return after the invocation deadline, within the cleanup grace.
            time.sleep(1.55)
        return rc
    subprocess.Popen.wait = observe_return
def before_exit():
    if os.environ["FAULT"] == "shutdown":
        time.sleep(3)
""")
                env = dict(os.environ, PYTHONPATH=tmp, FAULT=fault, FLAGCX_CI_LOG_DIR=tmp,
                           FLAGCX_CI_TEST_TIMEOUT="1.5s", FLAGCX_CI_TEST_KILL_AFTER="0.6s",
                           FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off", FLAGCX_CI_TEST_MAX_ATTEMPTS="1")
                proc = subprocess.run(["bash", str(CI / "run_with_timeout.sh"), sys.executable, "-c",
                                       f"import time; time.sleep(0.08); exit({code})"], env=env, cwd=root,
                                      capture_output=True, text=True, timeout=6)
                self.assertEqual(proc.returncode, code if fault == "late" else 125, proc.stderr)
                # Exclude setup, including Python startup under emulation.
                observed = float((root / "observed").read_text())
                self.assertLess(time.monotonic() - observed, 2.5)
                self.assertFalse(list(root.rglob("timeout-expired-*.log")))
                self.assertNotIn("TERM", next(root.rglob("watchdog-attempt-1.log")).read_text())

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux child subreaper")
    def test_orphan_and_stalled_tee_share_one_grace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tee = root / "tee"
            tee.write_text(f'#!/bin/sh\n"{shutil.which("tee")}" "$@" || exit $?\nexec sleep 7\n')
            tee.chmod(0o755)
            env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"], FLAGCX_CI_LOG_DIR=tmp,
                       FLAGCX_CI_TEST_TIMEOUT="7s", FLAGCX_CI_TEST_KILL_AFTER="1.6s",
                       FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off", FLAGCX_CI_TEST_MAX_ATTEMPTS="1")
            proc = subprocess.run(["bash", str(CI / "run_with_timeout.sh"), sys.executable, "-c", """
import os, signal, time
from pathlib import Path
if not os.fork():
    os.setsid()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path("ready").touch()
    time.sleep(7)
    os._exit(0)
while not Path("ready").exists():
    time.sleep(0.01)
Path("end").write_text(str(time.monotonic()))
"""], cwd=root, env=env, text=True, capture_output=True, timeout=10)
            self.assertLess(time.monotonic() - float((root / "end").read_text()), 2.3, proc.stderr)
            self.assertIn("log drain failed", proc.stderr)
            self.assertNotEqual(proc.returncode, 0)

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
if sys.argv[1:2] == ["launch"]:
    advance()
def on_open(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)) and "watchdog-attempt-" in os.fsdecode(args[0]):
        if Path("fail-init").exists():
            raise OSError("simulated watchdog log failure")
        advance()
        if os.getenv("LATE"):
            advance()
            advance()
sys.addaudithook(on_open)
""")
            # Make the wrapper and the supervisor see the same test clock.
            (root / "clock.sh").write_text("unset EPOCHREALTIME\ndate() { cat clock; }\n")
            env = dict(os.environ, PYTHONPATH=tmp, PWD=tmp, BASH_ENV=str(root / "clock.sh"),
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

            # Advance the simulated clock again during log setup.
            env["LATE"] = "1"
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
            del env["LATE"]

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

    def test_cancel_during_watchdog_cleanup_suppresses_retry(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        payload = """import os, signal, time
from pathlib import Path
if Path('timer').exists():
    Path('retried').touch()
else:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path('timer').write_text(str(os.getppid()))
    time.sleep(8)
"""
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(sig=sig), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                env = dict(os.environ, FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_TEST_TIMEOUT="1s",
                           FLAGCX_CI_TEST_KILL_AFTER="1s", FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off",
                           FLAGCX_CI_TEST_MAX_ATTEMPTS="2")
                with subprocess.Popen(["bash", CI / "run_with_timeout.sh", sys.executable, "-c", payload],
                                      cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
                    end = time.monotonic() + 5
                    while proc.poll() is None and time.monotonic() < end:
                        if any("deadline expired: TERM" in p.read_text() for p in root.rglob("watchdog-attempt-1.log")):
                            break
                        time.sleep(0.01)
                    else:
                        self.fail("watchdog did not report expiry")
                    os.kill(int((root / "timer").read_text()), sig)
                    _, err = proc.communicate(timeout=6)
                self.assertEqual(proc.returncode, 128 + sig, err)
                self.assertFalse((root / "retried").exists())
                self.assertFalse(list(root.rglob("timeout-expired-*.log")))
                watchdog, = root.rglob("watchdog-attempt-1.log")
                self.assertIn("forwarded: " + sig.name[3:], watchdog.read_text())

    def test_cancel_during_log_drain_stops_suite_even_without_marker(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(sig=sig), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "ready").touch()
                tee = root / "tee"
                tee.write_text(f"""#!/bin/sh
"{shutil.which('tee')}" "$@"
touch draining
exec sleep 7
""")
                tee.chmod(0o755)
                env = dict(os.environ, PATH=f"{tmp}:{os.environ['PATH']}", FLAGCX_CI_LOG_DIR=tmp,
                           FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off", FLAGCX_CI_TEST_TIMEOUT="4s",
                           FLAGCX_CI_TEST_KILL_AFTER="0.7s", FLAGCX_CI_SUITE_CONTROL=tmp)
                with subprocess.Popen(["bash", CI / "run_with_timeout.sh", "true"], cwd=root, env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
                    end = time.monotonic() + 5
                    while not (root / "draining").exists() and proc.poll() is None and time.monotonic() < end:
                        time.sleep(0.01)
                    self.assertTrue((root / "draining").exists())
                    time.sleep(0.1)
                    proc.send_signal(sig)
                    _, err = proc.communicate(timeout=5)
                self.assertEqual(proc.returncode, 128 + sig, err)
                self.assertFalse((root / "ready").exists())
                check = subprocess.run(["bash", "-c", 'source "$1"; flagcx_ci_check_suite; touch next',
                                        "bash", CI / "timeouts.sh"], env=env, cwd=root, capture_output=True)
                self.assertIn(check.returncode, (125, 128 + sig))
                self.assertFalse((root / "next").exists())

    def test_wrapper_confirms_only_real_timeout_after_wait(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        interrupt = """import os, signal, time
pid = os.getppid()
signal.signal(signal.SIGTERM, lambda *_: os._exit(int(sys.argv[1])))
os.kill(pid, signal.SIGTERM)
time.sleep(8)
"""
        for command, limit, code, expired in (
            (["bash", "-c", "exit 124"], "5s", 124, False),
            (["bash", "-c", "exit 137"], "5s", 137, False),
            *(([sys.executable, "-c", interrupt, str(rc)], "5s", 143, False) for rc in (0, 7, 124)),
            (["sleep", "8"], "0.5s", 124, True),
            (["bash", "-c", "trap '' TERM; exec sleep 8"], "0.5s", 137, True),
        ):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ, FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_TEST_TIMEOUT=limit,
                           FLAGCX_CI_TEST_KILL_AFTER="0.3s", FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off",
                           FLAGCX_CI_TEST_MAX_ATTEMPTS="2" if interrupt in command else "1",
                           FLAGCX_CI_ATTEMPT_CONTEXT=plan.Invocation("cuda", "homo/default/reduce", PLAN_ID).label)
                result = subprocess.run(["bash", str(CI / "run_with_timeout.sh"), *command],
                                        env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, code, result.stderr)
                attempt, = Path(tmp).iterdir()
                self.assertNotIn("retrying once", result.stderr)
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
                                 for p in base.rglob("result.json")), len(launched) - 1)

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
