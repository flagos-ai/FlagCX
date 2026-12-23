"""Registry retries must not hide image or hardware workload failures."""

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

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / ".github/scripts/ci/run_hardware_container.sh"
REGISTRY_TIMEOUT = (
    'Error response from daemon: Get "https://harbor.baai.ac.cn/v2/": '
    "net/http: request canceled while waiting for connection "
    "(Client.Timeout exceeded while awaiting headers)"
)
FAKE_COMMAND = """import json, os, pathlib, signal, subprocess, sys, time
root = pathlib.Path(os.environ['FAKE_ROOT'])
command = pathlib.Path(sys.argv[0]).name
with (root / 'calls.jsonl').open('a') as log:
    log.write(json.dumps([command, *sys.argv[1:]]) + '\\n')
if command == 'docker' and os.getenv('STALL_CLEANUP'):
    stage = 'after' if (root / 'workload-started').exists() else 'before'
    if ((sys.argv[1:3] == ['container', 'rm'] and os.getenv('STALL_CLEANUP') == stage)
            or (sys.argv[1] == 'run' and os.getenv('STALL_CLEANUP') == 'owner')):
        time.sleep(12)
if command == 'sleep':
    if os.environ.get('CANCEL_STAGE') == 'backoff':
        os.kill(int(os.environ['TEST_CONTAINER_LAUNCHER_PID']), signal.SIGINT)
        time.sleep(2)
        print('backoff completed', flush=True)
    sys.exit(0)
if command == 'timeout':
    arguments = sys.argv[1:]
    if (os.getenv('DELAY_RETRY_MARKER') and 'bash' in arguments
            and any(a.endswith('/cleanup-deadline') for a in arguments)):
        time.sleep(0.3)
    if arguments[-3:-1] == ['docker', 'pull'] and not os.getenv('PULL_PID'):
        docker = pathlib.Path(sys.argv[0]).with_name('docker')
        result = subprocess.run([str(docker), *arguments[-2:]])
        if os.environ.get('CANCEL_STAGE') == 'pull':
            os.kill(int(os.environ['TEST_CONTAINER_LAUNCHER_PID']), signal.SIGTERM)
            time.sleep(2)
            print('pull completed', flush=True)
        counter = root / 'timeout-pull-count'
        attempt = int(counter.read_text()) if counter.exists() else 0
        counter.write_text(str(attempt + 1))
        statuses = json.loads(os.environ['TIMEOUT_PULL_STATUSES'])
        if attempt < len(statuses):
            time.sleep(float(os.environ['TIMEOUT_PULL_DELAY']))
            sys.exit(statuses[attempt])
        sys.exit(result.returncode)
    os.execv(os.environ['REAL_TIMEOUT'], [os.environ['REAL_TIMEOUT'], *arguments])
if command == 'id':
    print(os.environ['LOG_TEST_UID' if sys.argv[1] == '-u' else 'LOG_TEST_GID'])
    sys.exit(0)
if sys.argv[1] == 'pull':
    if os.getenv('PULL_PID'):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        pathlib.Path(os.environ['PULL_PID']).write_text(str(os.getpid()))
        os.kill(int(os.environ['TEST_CONTAINER_LAUNCHER_PID']), signal.SIGTERM)
        time.sleep(8)
    counter = root / 'pull-count'
    attempt = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(attempt + 1))
    errors = json.loads(os.environ['PULL_ERRORS'])
    if attempt < len(errors):
        print(errors[attempt], file=sys.stderr)
        sys.exit(int(os.environ.get('PULL_ERROR_STATUS', 17)))
elif sys.argv[1:3] == ['container', 'run']:
    (root / 'workload-started').touch()
    if os.environ.get('TEST_PERF_PLAN'):
        assert 'FLAGCX_CI_IGNORE_TEST' in sys.argv
        os.environ.pop('FLAGCX_CI_CONFIG_DIR', None)
        mount = next(arg for arg in sys.argv if arg.endswith(':/ci-logs'))
        assert mount == os.environ['FLAGCX_CI_LOG_DIR'] + ':/ci-logs'
        command = [sys.executable, '-B', os.environ['TEST_PERF_PLAN'], 'cuda']
        if 'TEST_FIRST_FAILURE' not in os.environ:
            os.execv(sys.executable, command)
        logs = pathlib.Path(os.environ['FLAGCX_CI_LOG_DIR'])
        first = logs.name == 'attempt-1'
        failure = os.environ['TEST_FIRST_FAILURE']
        if first and failure in ('cleanup', 'ordinary125'):
            if failure == 'cleanup':
                marker = logs / 'perf/cuda/homo/default/allgather/attempt/cleanup-failed'
                marker.parent.mkdir(parents=True)
                marker.touch()
            sys.exit(125)
        if first and failure == 'before':
            sys.exit(17)
        if 'FLAGCX_CI_PERF_ATTEMPT' in os.environ:
            (logs / 'workload.pending').unlink()
        if first and failure == 'log-drain':
            os.environ['PATH'] = os.environ['GITHUB_WORKSPACE'] + os.pathsep + os.environ['PATH']
            os.execvp('bash', ['bash', os.environ['TEST_WORKLOAD'], 'cuda', 'perf', '', ''])
        status = subprocess.call(command)
        if status:
            sys.exit(status)
        if first and failure == 'partial':
            report = logs / 'perf/cuda/homo/default/allgather/rank-0.jsonl'
            report.parent.mkdir(parents=True)
            report.write_text('partial')
        status = 17 if first and failure else int(os.environ['WORKLOAD_STATUS'])
        if first and failure == 'unconfirmed':
            # The inner wrapper could not publish cleanup-failed.
            sys.exit(125)
        if first and failure == 'missing':
            sys.exit(status)
        folder = logs / 'perf/cuda'
        plan_id = json.loads((folder / 'plan.json').read_text())['plan_id']
        (folder / 'workload.tmp').write_text(f'{plan_id} {status}\\n')
        subprocess.check_call(command[:-1] + ['--finish', 'cuda', plan_id, str(status)])
        if first and failure == 'stale':
            record = folder / 'workload.json'
            data = json.loads(record.read_text())
            data['plan_id'] = 'stale'
            record.write_text(json.dumps(data))
        sys.exit(status)
    if os.environ.get('STOP_WRAPPER'):
        host = int(os.environ['TEST_CONTAINER_LAUNCHER_PID'])
        child = int(pathlib.Path(f'/proc/{host}/task/{host}/children').read_text().split()[0])
        assert b'run_with_timeout.sh' in pathlib.Path(f'/proc/{child}/cmdline').read_bytes()
        os.kill(child, signal.SIGSTOP)
        os.kill(host, signal.SIGTERM)
        # Release a broken implementation too, so a failed test leaves no stopped process.
        time.sleep(2)
        print('manual resume required', flush=True)
        os.kill(child, signal.SIGCONT)
    if os.environ.get('WORKLOAD_SIGNAL'):
        # The direct parent is GNU timeout, not the container launcher.
        os.kill(int(os.environ['TEST_CONTAINER_LAUNCHER_PID']),
                getattr(signal, 'SIG' + os.environ['WORKLOAD_SIGNAL']))
        # Keep running until the parent actually forwards cancellation.
        if os.getenv('KEEP_RUNNING'):
            time.sleep(2)
            print("workload finished after cancellation", flush=True)
    sys.exit(int(os.environ['WORKLOAD_STATUS']))
elif sys.argv[1] == 'run':
    sys.exit(int(os.environ['RESTORE_STATUS']))
elif sys.argv[1:3] == ['container', 'rm'] and (root / 'workload-started').exists():
    sys.exit(int(os.environ['CLEANUP_STATUS']))
elif sys.argv[1:3] == ['container', 'ls'] and os.environ['CONTAINER_PRESENT'] == '1':
    print('remaining-container')
"""


class HardwareContainerPullTest(unittest.TestCase):
    def run_container(self, errors=(), workload_status=0, *, timeout_pull_statuses=(),
                      workload_deadline=None, timeout_pull_delay=0, restore_status=0,
                      cleanup_status=0, container_present=True, owner=None,
                      workload_signal="", log_directory=None, workload="unittest",
                      environment_overrides=None, platform="cuda", script=SCRIPT):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            for name in ("docker", "sleep", "id", "timeout"):
                command = bin_dir / name
                command.write_text(f"#!{sys.executable}\n" + FAKE_COMMAND)
                command.chmod(0o755)
            environment = os.environ.copy()
            environment.update(
                PATH=f"{bin_dir}:{environment['PATH']}",
                REAL_TIMEOUT=shutil.which("timeout"),
                FAKE_ROOT=str(root),
                PULL_ERRORS=json.dumps(errors),
                TIMEOUT_PULL_STATUSES=json.dumps(timeout_pull_statuses),
                TIMEOUT_PULL_DELAY=str(timeout_pull_delay),
                WORKLOAD_STATUS=str(workload_status),
                RESTORE_STATUS=str(restore_status),
                CLEANUP_STATUS=str(cleanup_status),
                CONTAINER_PRESENT="1" if container_present else "0",
                LOG_TEST_UID=str(owner[0] if owner else os.getuid()),
                LOG_TEST_GID=str(owner[1] if owner else os.getgid()),
                WORKLOAD_SIGNAL=workload_signal,
                FLAGCX_CI_IMAGE="registry.example/flagcx:qualified",
                FLAGCX_CI_DOCKER_ARGS="--network=host",
                FLAGCX_CI_SET_ENV=".github/scripts/set_env/cuda.sh",
                FLAGCX_CI_LOG_DIR=str(log_directory or root / "logs"),
                FLAGCX_CI_RUNNER_IP="192.0.2.30",
                GITHUB_STEP_SUMMARY=str(root / "summary.md"),
                GITHUB_OUTPUT=str(root / "output"),
            )
            environment.pop("FLAGCX_CI_IGNORE_TEST", None)
            environment.pop("FLAGCX_CI_CONFIG_DIR", None)
            environment.update(environment_overrides or {})
            workload_args = [workload, "device_api"] if workload == "unittest" else [workload]
            if workload_deadline is not None:
                environment["FLAGCX_CI_WORKLOAD_DEADLINE"] = str(workload_deadline)
            result = subprocess.run(
                ["bash", "-c", 'export TEST_CONTAINER_LAUNCHER_PID=$$; exec bash "$@"',
                 "container-launcher", str(script), platform, *workload_args],
                env=environment,
                capture_output=True,
                text=True,
                timeout=10,
            )
            calls = [
                json.loads(line)
                for path in root.glob("calls.jsonl") for line in path.read_text().splitlines()
            ]
            logs = {
                path.name: path.read_text()
                for path in Path(environment["FLAGCX_CI_LOG_DIR"]).glob("image-pull-attempt-*.log")
            }
            summary = (root / "summary.md").read_text() if (root / "summary.md").exists() else ""
            return result, calls, logs, summary

    def test_successful_pull_starts_the_workload_once(self):
        controls = {"FLAGCX_CI_UNIRUNNER_SLICED_AR_MAX_BYTES": "128M"}
        controls.update({f"FLAGCX_CI_{name}_SLICED_AR_MAX_BYTES": "32M"
                         for name in ("CUDA", "HYGON", "PPU", "MUSA", "METAX")})
        timeouts = dict(FLAGCX_CI_PERF_TIMEOUT="20m", FLAGCX_CI_PERF_MODE_BUDGET="22m",
                        FLAGCX_CI_MPI_KILL_AFTER="8s", FLAGCX_CI_TEST_KILL_AFTER="12s")
        for workload in ("unittest", "perf", "perf-test-experimental"):
            with self.subTest(workload=workload):
                result, calls, logs, summary = self.run_container(
                    workload=workload, environment_overrides={**controls, **timeouts})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(sum(call[:2] == ["docker", "pull"] for call in calls), 1)
                runs = [call for call in calls if call[:3] == ["docker", "container", "run"]]
                self.assertEqual(len(runs), 1)
                for name in ("FLAGCX_CI_CHECKOUT_SHA", "FLAGCX_CI_REQUESTED_REF",
                             "FLAGCX_CI_RUNNER_IP", "FLAGCX_CI_IP_SOURCE"):
                    self.assertEqual(name in runs[0], workload == "perf")
                for name, value in timeouts.items():
                    self.assertEqual(f"{name}={value}" in runs[0], workload == "perf")
                for name in controls:
                    self.assertEqual(name in runs[0], workload == "perf-test-experimental")
                self.assertFalse(any(call[0] == "sleep" for call in calls))
                self.assertEqual(len(logs), 1)
                self.assertIn("succeeded on attempt 1/3", summary)

    def test_perf_publishes_host_address_even_if_image_pull_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            env = dict(GITHUB_OUTPUT=str(output), GITHUB_ACTIONS="true", RUNNER_NAME="192.0.2.31",
                       FLAGCX_CI_RUNNER_IP="")
            result, calls, _, _ = self.run_container(errors=["unauthorized"], workload="perf",
                                                     environment_overrides=env)
            self.assertEqual(result.returncode, 17, result.stderr)
            self.assertFalse(any(call[:3] == ["docker", "container", "run"] for call in calls))
            self.assertEqual(output.read_text().splitlines(), ["runner_ip=192.0.2.31", "ip_source=runner-name"])

    def test_local_perf_passes_selected_config_as_json(self):
        with tempfile.TemporaryDirectory(prefix="custom perf ") as tmp:
            root = Path(tmp)
            policy = {"perf": [
                dict(mode="hybrid", operations=["*"], status="BLOCKED", reason="no hardware",
                     evidence="fixture", restore_when="available"),
                dict(mode="homo", operations=["sendrecv"], status="TEMP_SKIP", reason="test",
                     evidence="fixture", restore_when="fixed", owner="test", expires="2099-01-01")]}
            (root / "cuda.yml").write_text(json.dumps({"ignore_test": policy}))
            env = dict(FLAGCX_CI_CONFIG_DIR=tmp, FLAGCX_CI_RUNNER_IP="192.0.2.31", GITHUB_ACTIONS="false",
                       FLAGCX_CI_CHECKOUT_SHA="", FLAGCX_CI_REQUESTED_REF="",
                       TEST_PERF_PLAN=str(SCRIPT.with_name("perf_plan.py")))
            for name in ("custom", "explicit"):
                if name == "explicit":
                    env["FLAGCX_CI_IGNORE_TEST"] = "{}"
                logs = root / name
                result, _, _, _ = self.run_container(workload="perf", log_directory=logs, environment_overrides=env)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                cases = json.loads((logs / "perf/cuda/plan.json").read_text())["cases"]
                excluded = {key: case["exclusion"]["status"] for key, case in cases.items() if case["exclusion"]}
                expected = {}
                if name == "custom":
                    expected = {key: "BLOCKED" for key in cases if key.startswith("hybrid/")}
                    expected["homo/default/sendrecv"] = "TEMP_SKIP"
                self.assertEqual(excluded, expected)

    def test_invalid_perf_config_stops_before_docker(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(FLAGCX_CI_CONFIG_DIR=tmp, FLAGCX_CI_RUNNER_IP="192.0.2.31")
            for raw, yaml in ((None, None), (None, "{"), (None, "ignore_test: []"),
                              (None, "ignore_test: {perf: [invalid]}"), ("", "{}"), ("{", "{}")):
                with self.subTest(raw=raw, yaml=yaml):
                    if yaml is not None:
                        (Path(tmp) / "cuda.yml").write_text(yaml)
                    if raw is not None:
                        env["FLAGCX_CI_IGNORE_TEST"] = raw
                    result, calls, _, _ = self.run_container(workload="perf", environment_overrides=env)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotIn("docker", [call[0] for call in calls])

    def test_local_perf_uses_new_log_roots_but_rejects_explicit_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(RUNNER_TEMP=tmp, FLAGCX_CI_LOG_DIR="", GITHUB_ACTIONS="false",
                       FLAGCX_CI_CHECKOUT_SHA="", FLAGCX_CI_REQUESTED_REF="",
                       FLAGCX_CI_IGNORE_TEST="{}", FLAGCX_CI_RUNNER_IP="192.0.2.30",
                       TEST_PERF_PLAN=str(SCRIPT.with_name("perf_plan.py")))
            roots = []
            for _ in range(2):
                result, calls, _, _ = self.run_container(workload="perf", environment_overrides=env)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                run = next(c for c in calls if c[:3] == ["docker", "container", "run"])
                directory = Path(next(a for a in run if a.endswith(":/ci-logs")).split(":")[0])
                self.assertEqual(directory.parent, Path(tmp).resolve() / "flagcx-ci-attempts")
                self.assertIn(f"Perf results directory: {directory}", result.stdout)
                self.assertTrue(list(directory.glob("*/attempt-1.log")))
                roots.append(directory)
            self.assertNotEqual(*roots)
            for directory in roots:
                self.assertTrue((directory / "perf/cuda/plan.json").is_file())
            env["FLAGCX_CI_LOG_DIR"] = str(roots[0])
            evidence = roots[0] / "perf/cuda/plan.json"
            original = evidence.read_bytes()
            result, _, _, _ = self.run_container(workload="perf", environment_overrides=env)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Refusing to reuse existing perf evidence", result.stderr)
            self.assertEqual(evidence.read_bytes(), original)

    def test_manual_perf_retries_isolate_containers_and_keep_first_evidence(self):
        for failure, status in (("", 0), ("before", 0), ("partial", 0), ("after", 23)):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory(prefix="perf retry ") as tmp:
                logs = Path(tmp).resolve()
                env = dict(GITHUB_ACTIONS="false", FLAGCX_CI_CHECKOUT_SHA="", FLAGCX_CI_REQUESTED_REF="",
                           FLAGCX_CI_TEST_MAX_ATTEMPTS="2", FLAGCX_CI_IGNORE_TEST="{}",
                           FLAGCX_CI_RUNNER_IP="192.0.2.30", TEST_FIRST_FAILURE=failure,
                           TEST_PERF_PLAN=str(SCRIPT.with_name("perf_plan.py")))
                result, calls, _, summary = self.run_container(
                    workload="perf", log_directory=logs, workload_status=status, environment_overrides=env)
                self.assertEqual(result.returncode, status, result.stdout + result.stderr)
                runs = [c for c in calls if c[:3] == ["docker", "container", "run"]]
                count = 2 if failure else 1
                self.assertEqual(len(runs), count)
                attempts = logs / "cuda-perf-attempts"
                self.assertEqual((attempts / "last-attempt").read_text().strip(), str(count))
                deadlines = set()
                for number, run in enumerate(runs, 1):
                    child = attempts / f"attempt-{number}"
                    self.assertIn(f"{child}:/ci-logs", run)
                    self.assertIn("FLAGCX_CI_TEST_MAX_ATTEMPTS=1", run)
                    deadlines.add(next(v for v in run if v.startswith("FLAGCX_CI_WORKLOAD_DEADLINE=")))
                    self.assertEqual(len(list(child.glob("cuda_container.*/attempt-1.log"))), 1)
                self.assertEqual(len(deadlines), 1)
                first = attempts / "attempt-1/perf/cuda"
                second = attempts / "attempt-2/perf/cuda"
                self.assertEqual((second / "plan.json").exists(), bool(failure))
                if failure and not status:
                    self.assertIn("passed on retry 1", summary)
                    self.assertIn(str(next((attempts / "attempt-1").glob("cuda_container.*/attempt-1.log"))), summary)
                if failure == "partial":
                    self.assertNotEqual(json.loads((first / "plan.json").read_text())["plan_id"],
                                        json.loads((second / "plan.json").read_text())["plan_id"])
                    self.assertEqual(next(first.rglob("rank-0.jsonl")).read_text(), "partial")
                    self.assertFalse(list(second.rglob("rank-*.jsonl")))
                    again, calls, _, _ = self.run_container(workload="perf", log_directory=logs,
                                                           environment_overrides=env)
                    self.assertNotEqual(again.returncode, 0)
                    self.assertIn("Refusing to reuse existing perf attempts", again.stderr)
                    self.assertFalse(any(call[0] == "docker" for call in calls))

    def test_blocked_perf_retry_summary_preserves_cleanup_and_host_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp).resolve()
            summary = logs / "blocked-summary"
            os.mkfifo(summary)
            env = dict(GITHUB_ACTIONS="false", GITHUB_STEP_SUMMARY=str(summary),
                       FLAGCX_CI_TEST_MAX_ATTEMPTS="2", FLAGCX_CI_IGNORE_TEST="{}",
                       FLAGCX_CI_WORKLOAD_TIMEOUT="6s", FLAGCX_CI_TEST_KILL_AFTER="2s",
                       FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off", TEST_FIRST_FAILURE="before",
                       TEST_PERF_PLAN=str(SCRIPT.with_name("perf_plan.py")))
            try:
                result, calls, _, _ = self.run_container(
                    workload="perf", log_directory=logs, environment_overrides=env)
            finally:
                # Release a blocked writer even if the outer test times out.
                os.close(os.open(summary, os.O_RDONLY | os.O_NONBLOCK))
            receipt = logs / "cuda-perf-attempts/attempt-2/perf/cuda/workload.json"
            self.assertEqual(json.loads(receipt.read_text())["exit"], 0)
            self.assertEqual(result.returncode, 124, result.stderr)
            self.assertIn("retry report timed out", result.stderr)
            self.assertNotIn("passed on retry", result.stdout)
            actions = [c[2] for c in calls if c[:2] == ["docker", "container"]]
            self.assertEqual(actions, ["rm", "run", "rm", "run", "rm"])
            self.assertEqual(sum(c[:2] == ["docker", "run"] for c in calls), 1)
            self.assertIn(" 2 exit=124 workload=124 cleanup=0 owner=0",
                          (logs / "cuda-perf-host").read_text())

    def test_perf_host_exit_is_published_after_cleanup(self):
        for workload, cleanup, owner, expected in ((0, 0, 0, 0), (23, 0, 0, 23),
                                                    (0, 41, 0, 1), (0, 0, 31, 1)):
            with tempfile.TemporaryDirectory() as tmp, self.subTest(exit=expected, cleanup=cleanup, owner=owner):
                env = dict(TEST_PERF_PLAN=str(SCRIPT.with_name("perf_plan.py")), TEST_FIRST_FAILURE="",
                           FLAGCX_CI_IGNORE_TEST="{}", GITHUB_ACTIONS="false")
                proc, _, _, _ = self.run_container(workload="perf", log_directory=Path(tmp),
                                                   workload_status=workload, cleanup_status=cleanup,
                                                   restore_status=owner, environment_overrides=env)
                self.assertEqual(proc.returncode, expected, proc.stderr)
                token = json.loads((Path(tmp) / "perf/cuda/plan.json").read_text())["host_run"]
                stamp = (Path(tmp) / "cuda-perf-host").read_text().strip()
                self.assertEqual(stamp, f"{token} single exit={expected} workload={workload} "
                                        f"cleanup={int(bool(cleanup))} owner={owner}")

    def test_ascend_after_inventory_runs_only_after_log_handoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Use the launcher's real finish trap with a private lock and
            # simulated diagnostics, without touching a runner's device lock.
            script = root / "run_hardware_container.sh"
            source = SCRIPT.read_text().replace("/var/lock/flagcx-ascend-ci.lock", str(root / "lock"))
            script.write_text(source.replace("flagcx_ci_run_interruptible flock", 'flagcx_ci_run_interruptible "$script_dir/flock"'))
            for name in ("timeouts.sh", "run_with_timeout.sh", "timeout_helper.py",
                         "perf_plan.py", "perf_execution.py", "ignore_test.py"):
                (root / name).symlink_to(SCRIPT.with_name(name))
            inventory = root / "ascend_rdma_host_inventory.sh"
            inventory.write_text("""if [[ -f "$FAKE_ROOT/workload-started" ]]; then
  echo '["inventory"]' >>"$FAKE_ROOT/calls.jsonl"
  python3 -c 'import time; time.sleep(6)'
fi
""")
            (root / "flock").write_text("#!/bin/sh\nexit 0\n")
            (root / "flock").chmod(0o755)
            proc, calls, _, _ = self.run_container(
                platform="ascend", script=script, workload="perf", workload_status=7,
                environment_overrides=dict(FLAGCX_CI_IGNORE_TEST="{}", FLAGCX_CI_TEST_KILL_AFTER="2s",
                                           FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off"))
            self.assertEqual(proc.returncode, 7, proc.stderr)
            events = [c[:3] for c in calls if c[0] in ("docker", "inventory")]
            self.assertEqual(events[-3:], [["docker", "container", "rm"], ["docker", "run", "--rm"], ["inventory"]])

    def test_container_cleanup_deadlines(self):
        for stage in ("before", "after", "owner", "retry"):
            with self.subTest(stage=stage):
                retry = stage == "retry"
                env = dict(FLAGCX_CI_WORKLOAD_TIMEOUT="3s" if stage == "before" else "20s",
                           FLAGCX_CI_TEST_KILL_AFTER="1s", FLAGCX_CI_TEST_MAX_ATTEMPTS="2" if retry else "1",
                           DELAY_RETRY_MARKER="1" if retry else "",
                           STALL_CLEANUP="after" if retry else stage, FLAGCX_CI_IGNORE_TEST="{}")
                proc, calls, _, _ = self.run_container(workload="perf", workload_status=7 if retry else 0,
                                                       environment_overrides=env)
                self.assertNotEqual(proc.returncode, 0)
                actions = [c[2] for c in calls if c[:2] == ["docker", "container"]]
                self.assertEqual(actions.count("run"), int(stage != "before"), proc.stderr)
                self.assertEqual(actions.count("rm"), 1 if stage == "before" else 2, proc.stderr)
                self.assertEqual(any(c[:2] == ["docker", "run"] for c in calls), stage == "owner")
                if retry:
                    self.assertEqual(proc.returncode, 7)
                    self.assertIn("refusing container retry", proc.stderr)
                    cleanup, = (c for c in calls if c[0] == "timeout" and "--before-perf-retry" in c)
                    self.assertLessEqual(float(cleanup[cleanup.index("bash") - 1].rstrip("s")), 0.75)

    def test_inner_log_drain_failure_vetoes_manual_docker_retry(self):
        if __package__:
            from .perf_test_common import fake_perf_driver
        else:
            from perf_test_common import fake_perf_driver
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, settings = fake_perf_driver(root, "cuda")
            scripts = root / ".github/scripts"
            scripts.mkdir(parents=True)
            (scripts / "ci").symlink_to(root / "ci", target_is_directory=True)
            (root / "ci/run_cuda_workload.sh").write_text(
                'exec bash "$GITHUB_WORKSPACE/ci/run_perf_modes.sh" "$GITHUB_WORKSPACE"\n')
            tee = root / "tee"
            tee.write_text(f'#!/bin/sh\n"{shutil.which("tee")}" "$@" || exit $?\n'
                           'case "$*" in */homo/default/allgather/*) exit 1 ;; esac\n')
            tee.chmod(0o755)
            env = dict(GITHUB_ACTIONS="false", FLAGCX_CI_CHECKOUT_SHA="", FLAGCX_CI_REQUESTED_REF="",
                       FLAGCX_CI_TEST_MAX_ATTEMPTS="2", FLAGCX_CI_IGNORE_TEST="{}",
                       TEST_FIRST_FAILURE="log-drain", TEST_PERF_PLAN=str(root / "ci/perf_plan.py"),
                       TEST_WORKLOAD=str(root / "ci/run_hardware_workload.sh"), GITHUB_WORKSPACE=tmp,
                       FLAGCX_CI_MPIRUN=settings["FLAGCX_CI_MPIRUN"], LAUNCH_LOG=settings["LAUNCH_LOG"],
                       FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off")
            result, calls, _, summary = self.run_container(
                workload="perf", log_directory=root / "logs", environment_overrides=env)
            self.assertEqual(result.returncode, 125, result.stderr)
            self.assertEqual((root / "launched").read_text().splitlines(), ["homo/default/allgather"])
            self.assertEqual(sum(c[:3] == ["docker", "container", "run"] for c in calls), 1)
            self.assertNotIn("flaky", summary.lower())
            self.assertFalse(list((root / "logs").rglob("workload.json")))

    def test_manual_retry_requires_container_and_workload_cleanup(self):
        for failure, cleanup, expected_runs in (("cleanup", 0, 1), ("before", 1, 1), ("ordinary125", 0, 2),
                                                ("unconfirmed", 0, 1), ("missing", 0, 1), ("stale", 0, 1)):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                env = dict(GITHUB_ACTIONS="false", FLAGCX_CI_CHECKOUT_SHA="", FLAGCX_CI_REQUESTED_REF="",
                           FLAGCX_CI_TEST_MAX_ATTEMPTS="2", FLAGCX_CI_IGNORE_TEST="{}",
                           TEST_FIRST_FAILURE=failure, TEST_PERF_PLAN=str(SCRIPT.with_name("perf_plan.py")))
                proc, calls, _, summary = self.run_container(workload="perf", log_directory=Path(tmp),
                                                            cleanup_status=cleanup, environment_overrides=env)
                actions = [c[2] for c in calls if c[:2] == ["docker", "container"]]
                self.assertEqual(actions.count("run"), expected_runs, proc.stderr)
                if expected_runs == 1:
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertNotIn("flaky", summary.lower())
                    self.assertFalse((Path(tmp) / "cuda-perf-attempts/attempt-2").exists())
                else:
                    self.assertEqual(actions, ["rm", "run", "rm", "run", "rm"])
                    self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_observed_harbor_timeout_retries_and_preserves_the_failure_log(self):
        result, calls, logs, summary = self.run_container([REGISTRY_TIMEOUT])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(REGISTRY_TIMEOUT, logs["image-pull-attempt-1.log"])
        self.assertEqual(len(logs), 2)
        self.assertIn(["sleep", "5"], calls)
        self.assertEqual(sum(call[:3] == ["docker", "container", "run"] for call in calls), 1)
        self.assertIn("::warning::Image pull attempt 1/3 failed", result.stderr)
        self.assertIn("succeeded on attempt 2/3", summary)

    def test_silent_timeout_retries_and_succeeds(self):
        result, calls, logs, summary = self.run_container(timeout_pull_statuses=[124])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(logs), 2)
        self.assertEqual(logs["image-pull-attempt-1.log"], "")
        self.assertIn(["sleep", "5"], calls)
        self.assertIn("succeeded on attempt 2/3", summary)

    def test_deadline_limited_timeout_records_summary_without_sleeping(self):
        result, calls, logs, summary = self.run_container(
            timeout_pull_statuses=[124], workload_deadline=time.time() + 3)
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertEqual(len(logs), 1)
        self.assertFalse(any(call[0] == "sleep" for call in calls))
        self.assertNotIn("retrying in", result.stderr)
        self.assertIn("workload budget too short to retry", summary)

    def test_pull_consumes_remaining_budget(self):
        result, calls, logs, summary = self.run_container(
            timeout_pull_statuses=[124], workload_deadline=time.time() + 3,
            timeout_pull_delay=3)
        self.assertEqual(result.returncode, 124, result.stderr)
        self.assertEqual(len(logs), 1)
        self.assertFalse(any(call[0] == "sleep" for call in calls))
        self.assertNotIn("retrying in", result.stderr)
        self.assertIn("workload budget exhausted", summary)

    def test_release_pull_timeout_retries_even_with_only_progress_in_log(self):
        env = {"FLAGCX_EXPECT_TORCH": "2.13.0", "PULL_ERROR_STATUS": "124"}
        result, calls, logs, _ = self.run_container(
            ["layer: Download complete"], workload="torch-api", environment_overrides=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(logs), 2)
        self.assertEqual(sum(call[:2] == ["docker", "pull"] for call in calls), 2)
        result, _, logs, _ = self.run_container(
            ["unauthorized"], workload="torch-api", environment_overrides=env)
        self.assertEqual(result.returncode, 124)
        self.assertEqual(len(logs), 1)

    def test_other_workloads_keep_existing_pull_policy(self):
        result, calls, _, _ = self.run_container(
            ["layer: Download complete"], environment_overrides={"PULL_ERROR_STATUS": "124"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sum(call[:2] == ["docker", "pull"] for call in calls), 2)

    def test_expired_deadline_prevents_pull(self):
        result, calls, _, _ = self.run_container(
            workload="torch-api", workload_deadline=1)
        self.assertEqual(result.returncode, 124)
        self.assertFalse(any(call[:2] == ["docker", "pull"] for call in calls))

    def test_persistent_registry_outage_fails_without_starting_a_container(self):
        result, calls, logs, summary = self.run_container([REGISTRY_TIMEOUT] * 3)
        self.assertEqual(result.returncode, 17)
        self.assertEqual(len(logs), 3)
        self.assertEqual(
            [call for call in calls if call[0] == "sleep"],
            [["sleep", "5"], ["sleep", "10"]],
        )
        self.assertFalse(any(call[:3] == ["docker", "container", "run"] for call in calls))
        self.assertFalse(any(call[:2] == ["docker", "run"] for call in calls))
        self.assertIn("failed on attempt 3/3 (exit=17)", summary)

    def test_permanent_image_errors_do_not_retry_or_use_a_cached_image(self):
        for error in (
            "unauthorized: authentication required",
            "unauthorized: authentication required after timeout",
            "manifest unknown",
            "invalid reference format",
            "unexpected unclassified failure",
        ):
            with self.subTest(error=error):
                result, calls, logs, summary = self.run_container([error])
                self.assertEqual(result.returncode, 17)
                self.assertEqual(len(logs), 1)
                self.assertFalse(any(call[0] == "sleep" for call in calls))
                self.assertFalse(any(call[:3] == ["docker", "container", "run"] for call in calls))
                self.assertFalse(any(call[:2] == ["docker", "run"] for call in calls))
                self.assertIn("failed on attempt 1/3", summary)

    def test_workload_failure_is_propagated_without_repeating_it(self):
        result, calls, _, _ = self.run_container(workload_status=23)
        self.assertEqual(result.returncode, 23)
        self.assertEqual(sum(call[:2] == ["docker", "pull"] for call in calls), 1)
        self.assertEqual(sum(call[:3] == ["docker", "container", "run"] for call in calls), 1)
        self.assertFalse(any(call[0] == "sleep" for call in calls))

    def test_log_handoff_uses_host_ids_and_only_log_and_helper_mounts(self):
        for owner in ((1234, 5678), (0, 0)):
            with self.subTest(owner=owner):
                result, calls, _, _ = self.run_container(owner=owner)
                self.assertEqual(result.returncode, 0, result.stderr)
                helper = next(call for call in calls if call[:2] == ["docker", "run"])
                for option in ("--rm", "--pull=never", "--runtime=runc", "--network=none", "--user=root"):
                    self.assertIn(option, helper)
                self.assertNotIn("--privileged", helper)
                self.assertEqual(helper[-3:], ["/ci-logs", *map(str, owner)])
                mounts = [helper[i + 1] for i, value in enumerate(helper) if value == "--volume"]
                self.assertEqual(len(mounts), 2)
                self.assertTrue(any(m.endswith("/logs:/ci-logs") for m in mounts))
                self.assertTrue(any(m.endswith("/restore_ci_log_owner.sh:/restore_ci_log_owner.sh:ro") for m in mounts))
                main_index = next(i for i, c in enumerate(calls) if c[:3] == ["docker", "container", "run"])
                self.assertIn("--network=host", calls[main_index])
                helper_index = calls.index(helper)
                self.assertTrue(any(c[:3] == ["docker", "container", "rm"]
                                    for c in calls[main_index + 1:helper_index]))

    def test_workload_status_survives_successful_or_failed_handoff(self):
        for workload_status in (0, 1, 19, 124, 137):
            for restore_status in (0, 31):
                with self.subTest(workload=workload_status, restore=restore_status):
                    result, calls, _, _ = self.run_container(
                        workload_status=workload_status, restore_status=restore_status)
                    self.assertEqual(result.returncode, workload_status or (1 if restore_status else 0), result.stderr)
                    self.assertEqual(sum(c[:2] == ["docker", "run"] for c in calls), 1)
                    if restore_status:
                        self.assertIn("ownership restoration failed (exit=31)", result.stderr)

    def test_live_container_prevents_handoff_and_preserves_prior_failure(self):
        for workload_status in (0, 19):
            with self.subTest(workload_status=workload_status):
                result, calls, _, _ = self.run_container(
                    workload_status=workload_status, cleanup_status=41)
                self.assertEqual(result.returncode, workload_status or 1, result.stderr)
                self.assertFalse(any(c[:2] == ["docker", "run"] for c in calls))
                self.assertIn("container may still be running", result.stderr)

    def test_auto_removed_container_still_hands_off_logs(self):
        result, calls, _, _ = self.run_container(cleanup_status=1, container_present=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sum(c[:2] == ["docker", "run"] for c in calls), 1)

    def test_interrupts_keep_signal_status_and_hand_off_logs(self):
        for name, status in (("INT", 130), ("TERM", 143)):
            with self.subTest(signal=name):
                result, calls, _, _ = self.run_container(workload_signal=name)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertEqual(sum(c[:3] == ["docker", "container", "run"]
                                     for c in calls), 1)
                self.assertEqual(sum(c[:2] == ["docker", "run"] for c in calls), 1)
                self.assertNotIn("watchdog expired", result.stderr)

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires /proc")
    def test_cancel_resumes_stopped_wrapper_before_host_cleanup(self):
        result, calls, logs, _ = self.run_container(
            environment_overrides={"STOP_WRAPPER": "1", "FLAGCX_CI_TEST_KILL_AFTER": "1s"})
        self.assertEqual(result.returncode, 143, result.stderr)
        self.assertNotIn("manual resume required", result.stdout + "".join(logs.values()))
        self.assertEqual(sum(c[:3] == ["docker", "container", "rm"] for c in calls), 2)
        self.assertEqual(sum(c[:2] == ["docker", "run"] for c in calls), 1)

    def test_cancelled_pull_and_backoff_stop_before_container(self):
        for stage, status in (("pull", 143), ("backoff", 130)):
            with self.subTest(stage=stage):
                result, calls, logs, _ = self.run_container(
                    [REGISTRY_TIMEOUT], environment_overrides={"CANCEL_STAGE": stage})
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertNotIn(stage + " completed", result.stdout + "".join(logs.values()))
                self.assertEqual(sum(c[:2] == ["docker", "pull"] for c in calls), 1)
                self.assertFalse(any(c[:3] == ["docker", "container", "run"] for c in calls))
                self.assertFalse(any(c[:2] == ["docker", "run"] for c in calls))

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires /proc")
    def test_cancelled_pull_escalates_to_timeout_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "pull.pid"
            result, calls, _, _ = self.run_container(
                environment_overrides={"PULL_PID": str(pid_file), "FLAGCX_CI_TEST_KILL_AFTER": "1s"})
            pid = int(pid_file.read_text())
            try:
                state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
            except FileNotFoundError:
                pass
            else:
                if state != "Z":
                    os.kill(pid, signal.SIGKILL)
                    self.fail("Docker pull client survived cancellation")
            self.assertEqual(result.returncode, 143, result.stderr)
            self.assertFalse(any(c[:3] == ["docker", "container", "run"] for c in calls))

    def test_cancelled_manual_perf_does_not_retry(self):
        result, calls, _, _ = self.run_container(
            workload="perf", workload_signal="TERM", workload_status=7,
            environment_overrides={"FLAGCX_CI_TEST_MAX_ATTEMPTS": "2", "KEEP_RUNNING": "1",
                                   "FLAGCX_CI_TEST_KILL_AFTER": "0.5s"})
        self.assertEqual(result.returncode, 143, result.stderr)
        self.assertNotIn("workload finished after cancellation", result.stdout)
        self.assertNotIn("retrying once", result.stderr)
        self.assertEqual(sum(c[:2] == ["docker", "run"] for c in calls), 1)
        self.assertEqual(sum(c[:3] == ["docker", "container", "run"] for c in calls), 1)

    def test_workspace_and_ancestor_log_roots_are_rejected(self):
        for path in (REPO_ROOT, REPO_ROOT.parent, Path("/")):
            with self.subTest(path=path):
                result, calls, _, _ = self.run_container(log_directory=path)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("dedicated directory", result.stderr)
                self.assertFalse(any(call[0] == "docker" for call in calls))


if __name__ == "__main__":
    unittest.main()
