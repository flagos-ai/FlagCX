"""Check the regular perf launch contract independently of MPI availability."""
import json
import os
from pathlib import Path
import sys
import subprocess
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

if __package__:
    from .test_iluvatar_runner_ci import timeout_wrapper_unsupported
else:
    from test_iluvatar_runner_ci import timeout_wrapper_unsupported

CI = Path(__file__).resolve().parents[2] / ".github/scripts/ci"
sys.path.insert(0, str(CI))
import check_perf_results as results
import perf_execution as execution
import perf_plan as plan
import run_perf
sys.path.pop(0)


class PerfLaunchEvidenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan_id = "b" * 64
        self.policy = plan.timeout_policy("cuda")
        self.key = "hybrid/default/reduce"
        self.invocation = execution.Invocation("cuda", self.key, self.plan_id)
        self.header = "[ATTEMPT] " + self.invocation.label + "\n"
        self.case = plan.inventory("cuda", {})[self.key]
        self.folder = self.root / "perf/cuda" / self.key
        self.folder.mkdir(parents=True)
        self.binary = self.root / "perf_reduce"
        self.args, _ = run_perf.invocation("cuda", self.key, self.case, self.folder, self.binary, self.plan_id)

    def check_command(self, args):
        (self.folder / "argv.json").write_text(json.dumps(args))
        results.validate_argv("cuda", self.folder, self.key, self.case, self.plan_id)

    def test_invocation_id_separates_platform_mode_variant_and_operation(self):
        self.assertEqual(self.invocation.id, execution.Invocation("cuda", self.key, self.plan_id).id)
        for change in (dict(platform="metax"), dict(key="homo/default/reduce"),
                       dict(key="hybrid/default/gather"), dict(plan_id="a" * 64)):
            self.assertNotEqual(self.invocation.id, self.invocation._replace(**change).id)
        default = execution.Invocation("ascend", "unirunner/default/sendrecv", self.plan_id)
        self.assertNotEqual(default.id, default._replace(key="unirunner/forced-net/sendrecv").id)

    def test_container_paths_and_optional_exports(self):
        self.check_command(self.args)
        with patch.dict(os.environ, LD_LIBRARY_PATH="/workspace/build/lib", FLAGCX_DEBUG="INFO"):
            args, _ = run_perf.invocation("cuda", self.key, self.case,
                                          Path("/ci-logs/perf/cuda") / self.key, self.binary, self.plan_id)
        self.check_command(args)

    def test_wrong_or_duplicate_arguments(self):
        for flag, wrong in (("-np", "2"), ("-b", "1M"), ("-e", "128M"), ("-f", "4"),
                            ("-v", "0"), ("-w", "3"), ("-n", "1"), ("-d", "float16"),
                            ("-r", "1"), ("-o", "max")):
            args = self.args.copy()
            args[args.index(flag) + 1] = wrong
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                self.check_command(args)
        split = self.args.index("--")
        for old, wrong in ((self.args[0], "mpirun"), (str(self.binary), "perf_gather"),
                           (str(CI / "run_perf_rank.py"), "other.py"),
                           ("FLAGCX_CI_EXPECT_API_RUNNER=HYBRID", "FLAGCX_CI_EXPECT_API_RUNNER=UNI"),
                           ("FLAGCX_CI_PERF_VARIANT=default", "FLAGCX_CI_PERF_VARIANT=forced-net")):
            args = self.args.copy()
            args[args.index(old)] = wrong
            with self.subTest(option=old), self.assertRaises(ValueError):
                self.check_command(args)
        for args in ([], self.args[:split], self.args + ["-v", "0"],
                     self.args[:4] + ["-np", "2"] + self.args[4:],
                     self.args[:split] + ["FLAGCX_USE_HETERO_COMM=1"] + self.args[split:]):
            with self.subTest(command=args), self.assertRaises(ValueError):
                self.check_command(args)

    def make_logs(self):
        attempt = self.folder / "attempt.123456"
        attempt.mkdir()
        (attempt / "timeout.log").write_text(
            f"configured=15m effective=900.000000s source=invocation kill_after=30s {self.invocation.label}\n")
        (attempt / "attempt-1.log").write_text(self.header + "".join(
            f"[PERF STAGE] phase=measure bytes={size}\n" for size in self.case["sizes"]))
        (attempt / "watchdog-attempt-1.log").touch()
        return attempt

    def test_attempt_header_still_binds_older_v3_logs_to_the_invocation(self):
        attempt = self.make_logs()
        path = attempt / "attempt-1.log"
        previous = path.read_text().replace("[ATTEMPT]", "[PERF ATTEMPT]")
        path.write_text(previous)
        self.assertEqual(len(list(execution.stages(attempt, self.invocation))), len(self.case["sizes"]))
        path.write_text(previous.replace(self.invocation.id, "f" * 64))
        with self.assertRaisesRegex(ValueError, "invocation header"):
            list(execution.stages(attempt, self.invocation))

    def test_deadline_scopes_include_variant_and_parent_presence(self):
        seen = {}
        first = dict(workload="8000", mode="2500")
        results.check_shared_deadlines(seen, "unirunner/default", first)
        results.check_shared_deadlines(seen, "unirunner/forced-net", dict(first, mode="4100"))
        results.check_shared_deadlines(seen, "hybrid/default", dict(first, mode="1200"))
        for parent, changed in (("workload", dict(mode="2500")), ("suite", dict(first, suite="7000"))):
            with self.subTest(parent=parent), self.assertRaisesRegex(ValueError, parent):
                results.check_shared_deadlines(seen, "homo/default", changed)

    def check_attempt(self, deadlines=None, policy=None):
        return results.validate_attempt_logs(self.folder, self.case, policy or self.policy,
                                             deadlines or {}, self.invocation)

    def test_timeout_fields_and_budget_clipping(self):
        path = self.make_logs() / "timeout.log"

        self.check_attempt()
        for configured, actual, kill in (("900s", "900s", ".5m"), ("60m", "3600s", "30s"),
                                         ("5m", "300s", "30s"), ("15m", "900s", "5s")):
            path.write_text(f"configured={configured} effective={actual} source=invocation "
                            f"kill_after={kill} {self.invocation.label}")
            if configured == "900s":
                self.check_attempt()
            else:
                with self.subTest(configured=configured), self.assertRaises(ValueError):
                    self.check_attempt()
        with patch.dict(os.environ, FLAGCX_CI_PERF_TIMEOUT="20m", FLAGCX_CI_MPI_KILL_AFTER=".1s"):
            policy = plan.timeout_policy("cuda")
        path.write_text(f"configured=20m effective=1200s source=invocation kill_after=.1s {self.invocation.label}")
        self.check_attempt(policy=policy)
        for source in ("mode", "suite", "workload"):
            deadlines = dict(mode="200", workload="400", suite="300")
            deadlines[source] = "102.75"
            path.write_text(f"configured=15m effective=2.750000s source={source} kill_after=30s "
                            "checked_at=100 workload={workload} suite={suite} mode={mode}".format(**deadlines)
                            + " " + self.invocation.label)
            self.check_attempt(deadlines)
        valid = path.read_text()
        for old, bad in (("15m", "nan"), ("15m", "0"), ("2.750000s", "91s"), ("2.750000s", "1s"),
                         ("2.750000s", "-1"), ("source=workload", "source=unknown"),
                         ("source=workload", "source=invocation"), ("source=workload", "source=mode"),
                         ("kill_after=30s", ""), ("30s", "0s"), ("mode=200", "mode=201"),
                         ("checked_at=100", "checked_at=101"), (valid[valid.index(" checked_at"):], "")):
            path.write_text(valid.replace(old, bad))
            with self.subTest(value=bad), self.assertRaises(ValueError):
                self.check_attempt(deadlines)
        path.write_text(valid.replace("mode=200", "mode=1601"))
        with self.assertRaisesRegex(ValueError, "exceeds"):
            self.check_attempt(dict(deadlines, mode="1601"))

    def test_policy_changes_block_launch(self):
        self.assertEqual(plan.timeout_policy("ascend")["workload_seconds"], 155 * 60)
        self.assertEqual(self.policy["workload_seconds"], 130 * 60)
        for key in self.policy:
            invalid = dict(self.policy)
            invalid[key] += 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "timeout_policy"):
                plan.validate_timeout_policy("cuda", dict(timeout_policy=invalid))

    def test_attempt_requires_one_header_and_one_measure_per_size(self):
        path = self.make_logs() / "attempt-1.log"
        original = path.read_text()
        header, *measurements = original.splitlines(keepends=True)
        other = self.invocation._replace(key="hybrid/default/allgather")
        for name, content in (
            ("foreign header", header + f"[ATTEMPT] {other.label}\n" + "".join(measurements)),
            ("repeated header", original + header),
            ("joined header", original.rstrip() + header),
            ("legacy header", original + header.replace("[ATTEMPT]", "[PERF ATTEMPT]")),
            ("duplicate size", original + measurements[0]),
            ("joined size", original.rstrip() + measurements[0]),
            ("missing size", header + "".join(measurements[1:])),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                path.write_text(content)
                self.check_attempt()

    def test_missing_measurements_watchdog_and_mixed_attempts(self):
        attempt = self.make_logs()
        expiry = attempt / "timeout-expired-1.log"
        expiry.write_text((attempt / "timeout.log").read_text())
        with self.assertRaises(ValueError):
            self.check_attempt()
        expiry.unlink()
        for name, content in (("attempt-1.log", ""), ("attempt-1.log", "[PERF STAGE] phase=measure bytes=134217728"),
                              ("watchdog-attempt-1.log", "sending signal TERM")):
            path = attempt / name
            original = path.read_text()
            path.write_text(content)
            with self.subTest(log=name), self.assertRaises(ValueError):
                self.check_attempt()
            path.write_text(original)
        for name in ("attempt-2.log", "watchdog-attempt-2.log", "timeout-expired-2.log",
                     "attempt-2-stacks.log", "diagnostics-attempt-2.log"):
            extra = attempt / name
            extra.write_text("[ATTEMPT] foreign invocation\n")
            with self.subTest(log=name), self.assertRaisesRegex(ValueError, "retry"):
                self.check_attempt()
            extra.unlink()
        second = self.folder / "attempt.other"
        second.mkdir()
        (attempt / "timeout.log").rename(second / "timeout.log")
        with self.assertRaisesRegex(ValueError, "one attempt"):
            self.check_attempt()

    def launch_record(self):
        record = dict(self.invocation.record(self.case, "192.0.2.4"),
                      launcher_started=True, started_at=123.45, deadlines={"mode": "1300"})
        plan.write_json(self.folder / "launch.json", record)
        return record

    def recover(self):
        return execution.recover_result("cuda", self.root, self.key, self.case, "192.0.2.4", self.policy, self.plan_id)

    def test_forwarded_term_during_grace_is_not_an_mpi_timeout(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        # Force KILL after the original deadline, even though TERM arrived early.
        launcher = self.root / "mpirun"
        launcher.write_text(f"#!{sys.executable}\n" + """import os, signal, time
pid = os.getppid()
assert pid == os.getpgrp()
signal.signal(signal.SIGTERM, signal.SIG_IGN)
os.kill(pid, signal.SIGTERM)
time.sleep(10)
""")
        launcher.chmod(0o755)
        result = self.invocation.record(self.case, "192.0.2.4")
        with patch.dict(os.environ, FLAGCX_CI_MPIRUN=str(launcher), FLAGCX_CI_MPI_TIMEOUT="2s",
                        FLAGCX_CI_PERF_TIMEOUT="2s", FLAGCX_CI_MPI_KILL_AFTER="2.2s",
                        FLAGCX_CI_MPI_DIAGNOSTICS_AFTER="off", FLAGCX_CI_MODE_DEADLINE=str(time.time() + 60),
                        FLAGCX_CI_WORKLOAD_DEADLINE="", FLAGCX_CI_TEST_DEADLINE=""):
            self.policy = plan.timeout_policy("cuda")
            run_perf.execute("cuda", self.folder, self.key, self.case, self.binary, result, self.policy)
            recovered = self.recover()
        watchdog, = self.folder.glob("*/watchdog-attempt-1.log")
        self.assertIn("TERM", watchdog.read_text())
        self.assertIn("KILL", watchdog.read_text())
        self.assertEqual((result["exit"], result["status"], recovered["status"]), (137, "FAIL", "FAIL"))
        self.assertFalse((watchdog.parent / "timeout-expired-1.log").exists())

    def test_missing_launch_and_invalid_metadata(self):
        record = self.launch_record()
        self.assertEqual(execution.read_launch(self.folder, self.invocation, self.case, "192.0.2.4"), record)
        for change in (dict(key="wrong"), dict(runner_ip="192.0.2.5"), dict(expected="UNI"),
                       dict(invocation_id="c" * 64), dict(evidence_version=1), dict(launcher_started=1),
                       dict(started_at=0), dict(started_at="invalid")):
            plan.write_json(self.folder / "launch.json", dict(record, **change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                execution.read_launch(self.folder, self.invocation, self.case, "192.0.2.4")

    def test_recovery_never_infers_pass_or_exit_status(self):
        self.assertEqual(self.recover()["status"], "NOT_RUN")
        self.check_command(self.args)
        self.assertEqual(self.recover()["status"], "NOT_RUN")
        self.launch_record()
        self.assertEqual(self.recover()["status"], "FAIL")
        attempt = self.make_logs()
        for phase in ("warmup-small", "warmup-large", "measure", "verify"):
            (attempt / "attempt-1.log").write_text(
                self.header + f"[PERF STAGE] phase=measure bytes=134217728\n[PERF STAGE] phase={phase} bytes=1073741824\n")
            result = self.recover()
            self.assertEqual((result["status"], result["last_stage"], result["last_bytes"]),
                             ("FAIL", phase, 1 << 30))
        (self.folder / "launch.json").unlink()
        (attempt / "timeout.log").write_text("partial")
        self.assertEqual(self.recover()["status"], "FAIL")
        (attempt / "attempt-1.log").unlink()
        (attempt / "watchdog-attempt-1.log").unlink()
        for rank in range(4):
            (self.folder / f"rank-{rank}.jsonl").touch()
            result = self.recover()
            self.assertEqual(result["rank_reports_present"], list(range(rank + 1)))
            self.assertEqual(result["status"], "FAIL")
            self.assertTrue(result["recovered"])
            self.assertNotIn("exit", result)
            self.assertNotIn("actual", result)

    def test_mpi_timeout_requires_watchdog_evidence(self):
        self.launch_record()
        attempt = self.make_logs()
        (attempt / "timeout.log").write_text(
            "configured=15m effective=900.000000s source=invocation kill_after=30s "
            f"checked_at=130 workload=- suite=- mode=1300 {self.invocation.label}")
        log = attempt / "watchdog-attempt-1.log"
        for message in ("", "exit 124", "timeout: failed to run command"):
            log.write_text(message)
            self.assertEqual(self.recover()["status"], "FAIL")
        log.write_text("timeout: sending signal TERM to command 'bash'")
        self.assertEqual(self.recover()["status"], "FAIL")
        (attempt / "timeout-expired-1.log").write_text((attempt / "timeout.log").read_text())
        result = self.recover()
        self.assertEqual(result["status"], "TIMEOUT")
        self.assertEqual(result["timeout_source"], "invocation")
        self.assertEqual(result["watchdog_scope"], "mpi")
        self.assertEqual(result["configured_timeout"], "15m")
        self.assertEqual(result["effective_timeout"], "900.000000s")
        (attempt / "attempt-1.log").write_bytes(b"")
        self.assertEqual(self.recover()["status"], "FAIL")
        (attempt / "attempt-1.log").write_text(self.header)
        (attempt / "timeout-expired-1.log").write_text(
            "configured=60m effective=3600s source=invocation kill_after=30s")
        self.assertEqual(self.recover()["status"], "FAIL")
        (attempt / "timeout.log").write_text((attempt / "timeout-expired-1.log").read_text())
        self.assertEqual(self.recover()["status"], "FAIL")

    def load_result(self):
        metadata = dict(platform="cuda", runner_ip="192.0.2.4", plan_id=self.plan_id, timeout_policy=self.policy)
        with patch.dict(os.environ, FLAGCX_CI_LOG_DIR=str(self.root)):
            return results.load_result(self.folder, metadata, self.key, self.case)

    def timeout_logs(self):
        self.launch_record()
        attempt = self.make_logs()
        (attempt / "watchdog-attempt-1.log").write_text("timeout: sending signal TERM")
        for name in ("timeout.log", "timeout-expired-1.log"):
            (attempt / name).write_text(
                "configured=15m effective=900s source=invocation kill_after=30s "
                f"checked_at=130 workload=- suite=- mode=1300 {self.invocation.label}")
        return attempt

    def test_truncated_rank_tail_keeps_timeout_and_diagnostics(self):
        attempt = self.timeout_logs()
        row = json.dumps(dict(plan_id=self.plan_id, invocation_id=self.invocation.id,
                              rank=1, verified=True, elapsed=1.5, operation="reduce")).encode()
        path = self.folder / "rank-1.jsonl"
        for cut in range(1, len(row)):
            with self.subTest(cut=cut):
                path.write_bytes((row + b"\n") * 3 + row[:cut])
                report = self.recover()
                self.assertEqual(report["status"], "TIMEOUT")
                self.assertEqual(report["truncated_rank_reports"], [dict(rank=1, line=4, complete_records=3)])
        original = path.read_bytes()
        second = self.folder / "rank-3.jsonl"
        second.write_bytes(row[:-3] + b"\xe4\xb8")
        saved = self.load_result()
        self.assertEqual(saved["watchdog_scope"], "mpi")
        self.assertEqual(saved["truncated_rank_reports"][1], dict(rank=3, line=1, complete_records=0))
        self.assertEqual(saved, self.load_result())
        # A timeout already persisted by the driver remains immutable.
        saved.pop("recovered")
        saved.pop("truncated_rank_reports")
        saved["exit"] = 124
        result_path = self.folder / "result.json"
        plan.write_json(result_path, saved)
        self.assertEqual(len(self.load_result()["truncated_rank_reports"]), 2)
        self.assertEqual(json.loads(result_path.read_text()), saved)
        self.assertEqual(path.read_bytes(), original)
        (attempt / "timeout-expired-1.log").unlink()
        self.assertEqual(self.recover()["status"], "FAIL")
        with self.assertRaisesRegex(ValueError, "unconfirmed timeout"):
            self.load_result()

    def test_corrupt_or_foreign_reports_do_not_recover(self):
        self.timeout_logs()
        row = json.dumps(dict(plan_id=self.plan_id, invocation_id=self.invocation.id, rank=0)).encode()
        path = self.folder / "rank-0.jsonl"
        path.write_bytes(row)
        self.assertNotIn("truncated_rank_reports", self.recover())
        for bad in (row[:-1] + b"\n", row[:12] + b"\n" + row, b"garbage", row[:-1] + b"???",
                    row + b"\xe4", row[:-1] + b"\xe4", row[:-1] + b"\xff",
                    row.replace(self.plan_id.encode(), b"x" * 64)[:30],
                    row.replace(self.invocation.id.encode(), b"0" * 64)[:-20],
                    row.replace(self.invocation.id.encode(), b"0" * 64) + b"\n" + row[:10]):
            path.write_bytes(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.load_result()
            self.assertFalse((self.folder / "result.json").exists())
            self.assertEqual(path.read_bytes(), bad)

    def test_other_operation_logs_cannot_confirm_or_recover_timeout(self):
        attempt = self.timeout_logs()
        other = execution.Invocation("cuda", "hybrid/default/allgather", self.plan_id)
        for name in ("attempt-1.log", "timeout.log", "timeout-expired-1.log"):
            path = attempt / name
            original = path.read_text()
            for replacement in (other.label, self.invocation.label.replace(self.invocation.id, other.id)):
                with self.subTest(name=name, replacement=replacement):
                    path.write_text(original.replace(self.invocation.label, replacement))
                    with self.assertRaisesRegex(ValueError, "invocation"):
                        self.load_result()
                    self.assertFalse((self.folder / "result.json").exists())
                    path.write_text(original)
        saved = self.load_result()
        path = attempt / "attempt-1.log"
        path.write_text(path.read_text().replace(self.invocation.label, other.label))
        with self.assertRaisesRegex(ValueError, "invocation"):
            self.load_result()
        self.assertEqual(json.loads((self.folder / "result.json").read_text()), saved)

    def test_mixed_headers_prevent_recovery_even_with_outer_timeout(self):
        launch = self.launch_record()
        plan.write_json(self.folder / "launch.json", dict(launch, deadlines=dict(mode="1300", workload="150")))
        path = self.make_logs() / "attempt-1.log"
        original = path.read_text()
        other = self.invocation._replace(key="hybrid/default/allgather")
        path.write_text(original + f"[ATTEMPT] {other.label}\n")
        result = self.folder / "result.json"
        with self.assertRaisesRegex(ValueError, "invocation"):
            self.load_result()
        self.assertFalse(result.exists())

        outer = self.root / "cuda_perf.abcdef"
        outer.mkdir()
        (outer / "attempt-1.log").write_text(
            f"[PERF START] cuda 192.0.2.4 {self.key} started_at=123.45 "
            f"plan_id={self.plan_id} invocation_id={self.invocation.id} expected=HYBRID\n")
        (outer / "watchdog-attempt-1.log").write_text("timeout: sending signal TERM")
        (outer / "timeout-expired-1.log").write_text(
            "configured=130m effective=50s source=workload kill_after=30s checked_at=100 workload=150 suite=- mode=-")
        with self.assertRaisesRegex(ValueError, "invocation"):
            self.load_result()
        self.assertFalse(result.exists())

        # The wrapper reserves the log before the launch header is written.
        path.write_bytes(b"")
        self.assertEqual(self.recover()["watchdog_scope"], "perf")
        path.write_text("[ATTEMPT] truncated")
        with self.assertRaisesRegex(ValueError, "invocation"):
            self.recover()
        path.write_text(original)
        with tempfile.TemporaryDirectory(dir=self.folder) as second:
            for header in (original, f"[ATTEMPT] {other.label}\n"):
                (Path(second) / "attempt-1.log").write_text(header)
                with self.subTest(header=header), self.assertRaisesRegex(ValueError, "one attempt directory"):
                    self.load_result()
                self.assertFalse(result.exists())
        self.assertEqual(self.load_result()["watchdog_scope"], "perf")
        saved = result.read_bytes()
        # An independent outer timeout must not hide mixed inner identities.
        timeout = path.with_name("timeout.log")
        good = timeout.read_text()
        foreign = good.replace(self.invocation.label, other.label)
        for record in (good + foreign, foreign + good, good + good,
                       foreign.rstrip() + good, good.rstrip() + good):
            timeout.write_text(record)
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, "invocation"):
                self.load_result()
            self.assertEqual(result.read_bytes(), saved)
        timeout.write_text(good)
        with tempfile.TemporaryDirectory(dir=self.folder) as second:
            (Path(second) / "attempt-1.log").write_text(original)
            with self.assertRaisesRegex(ValueError, "one attempt directory"):
                self.load_result()
            self.assertEqual(result.read_bytes(), saved)
        path.write_text(original.rstrip() + f"[PERF ATTEMPT] {self.invocation.label}\n")
        with self.assertRaisesRegex(ValueError, "invocation"):
            self.load_result()
        self.assertEqual(result.read_bytes(), saved)

    def test_retry_artifacts_prevent_timeout_recovery(self):
        attempt = self.timeout_logs()
        result = self.folder / "result.json"
        for name in ("attempt-2.log", "watchdog-attempt-2.log", "timeout-expired-2.log"):
            extra = attempt / name
            extra.write_text("[ATTEMPT] foreign invocation\n")
            with self.subTest(log=name), self.assertRaisesRegex(ValueError, "retry"):
                self.load_result()
            self.assertFalse(result.exists())
            extra.unlink()
        self.assertEqual(self.load_result()["watchdog_scope"], "mpi")
        saved = result.read_bytes()
        (attempt / "attempt-2.log").write_text(self.header)
        with self.assertRaisesRegex(ValueError, "retry"):
            self.load_result()
        self.assertEqual(result.read_bytes(), saved)

    def test_saved_timeout_rechecks_mpi_logs_and_scope(self):
        attempt = self.timeout_logs()
        watchdog = attempt / "watchdog-attempt-1.log"
        marker = attempt / "timeout-expired-1.log"
        limit = marker.read_text()
        result_path = self.folder / "result.json"
        recovered = self.load_result()
        self.assertEqual(recovered["status"], "TIMEOUT")
        self.assertEqual(self.load_result(), recovered)
        saved = dict(recovered, exit=124)
        del saved["recovered"]
        plan.write_json(result_path, saved)
        self.assertEqual(self.load_result(), saved)
        stale = dict(saved, last_stage="stale", last_bytes=1, rank_reports_present=[0],
                     truncated_rank_reports=[dict(rank=0, line=1, complete_records=0)])
        plan.write_json(result_path, stale)
        self.assertEqual(self.load_result(), saved)
        self.assertEqual(json.loads(result_path.read_text()), stale)
        log = attempt / "attempt-1.log"
        original_log = log.read_bytes()
        log.write_text(self.header)
        current = self.load_result()
        self.assertNotIn("last_stage", current)
        self.assertNotIn("last_bytes", current)
        log.write_bytes(original_log)
        for update in (dict(exit=7), dict(watchdog_scope="container"), dict(timeout_source="mode"),
                       dict(invocation_id="c" * 64), dict(evidence_version=1),
                       dict(effective_timeout="1s"), dict(plan_id="a" * 64)):
            with self.subTest(update=update):
                plan.write_json(result_path, dict(saved, **update))
                with self.assertRaises(ValueError):
                    self.load_result()
        plan.write_json(result_path, saved)
        original = result_path.read_bytes()
        for path, replacement in ((watchdog, None), (watchdog, ""), (watchdog, "exit 124"),
                                  (marker, None), (marker, limit.replace("15m", "20m")),
                                  (attempt / "timeout.log", None), (self.folder / "launch.json", None)):
            with self.subTest(path=path, replacement=replacement):
                before = path.read_bytes()
                if replacement is None:
                    path.unlink()
                else:
                    path.write_text(replacement)
                with self.assertRaisesRegex(ValueError, "unconfirmed timeout"):
                    self.load_result()
                self.assertEqual(result_path.read_bytes(), original)
                path.write_bytes(before)

    def test_prelaunch_budget_marker_and_conflicting_evidence(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        # The driver has already passed its budget check. Use deadlines in
        # the past at the wrapper boundary so the test has no timing race.
        env = dict(os.environ, FLAGCX_CI_TEST_TIMEOUT="15m", FLAGCX_CI_TEST_MAX_ATTEMPTS="1",
                   FLAGCX_CI_ATTEMPT_CONTEXT=self.invocation.label)
        for source in execution.DEADLINES:
            with self.subTest(source=source):
                limits = {name: "1" if name == source else "9999999999" for name in execution.DEADLINES}
                for name, field in execution.DEADLINES.items():
                    env[f"FLAGCX_CI_{field}_DEADLINE"] = limits[name]
                folder = self.root / source
                env["FLAGCX_CI_LOG_DIR"] = str(folder)
                proc = subprocess.run(["bash", str(CI / "run_with_timeout.sh"), "touch", str(folder / "ran")],
                                      env=env, text=True, capture_output=True)
                self.assertEqual(proc.returncode, 124, proc.stderr)
                self.assertFalse((folder / "ran").exists())
                info = execution.read_budget_exhaustion(folder, limits, self.invocation)
                self.assertEqual((info["status"], info["timeout_source"]), ("NOT_RUN", source))
                marker, = folder.glob("*/budget-exhausted-1.log")
                original = marker.read_text()
                for invalid in ("partial", original.replace(self.plan_id, "c" * 64),
                                original.replace(self.invocation.id, "a" * 64),
                                original.replace("source=" + source, "source=invalid"),
                                original.replace(source + "=1", source + "=2")):
                    marker.write_text(invalid)
                    with self.assertRaises(ValueError):
                        execution.read_budget_exhaustion(folder, limits, self.invocation)
                marker.write_text(original)
                for path in (folder / "rank-1.jsonl", marker.parent / "attempt-1.log",
                             marker.parent / "timeout-expired-1.log"):
                    path.touch()
                    with self.assertRaisesRegex(ValueError, "conflicting"):
                        execution.read_budget_exhaustion(folder, limits, self.invocation)
                    path.unlink()

    def test_wrapper_expiration_at_launch_and_recovery(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        result = self.invocation.record(self.case, "192.0.2.4")
        launcher = self.root / "mpirun"
        launcher.write_text('#!/bin/sh\ntouch "$0.ran"\nexit 9\n')
        launcher.chmod(0o755)
        with patch.dict(os.environ, FLAGCX_CI_MPIRUN=str(launcher), FLAGCX_CI_MPI_TIMEOUT="15m",
                        FLAGCX_CI_MODE_DEADLINE="130", FLAGCX_CI_WORKLOAD_DEADLINE="",
                        FLAGCX_CI_TEST_DEADLINE=""):
            run_perf.execute("cuda", self.folder, self.key, self.case, self.binary, result, self.policy)
        self.assertFalse((self.root / "mpirun.ran").exists())
        marker, = self.folder.glob("*/budget-exhausted-1.log")
        self.assertEqual((result["status"], result["timeout_source"], result["exit"]), ("NOT_RUN", "mode", 124))
        path = self.folder / "result.json"
        plan.write_json(path, result)
        self.assertEqual(self.load_result(), result)
        path.unlink()
        recovered = self.load_result()
        for field in ("status", "timeout_source", "budget_checked_at"):
            self.assertEqual(recovered[field], result[field])
        self.assertTrue(recovered["recovered"])
        self.assertEqual(self.load_result(), recovered)
        marker.unlink()
        with self.assertRaisesRegex(ValueError, "unconfirmed pre-launch"):
            self.load_result()

    def test_mpi_start_must_precede_effective_expiry(self):
        launch = self.launch_record()
        attempt = self.make_logs()
        (attempt / "watchdog-attempt-1.log").write_text("timeout: sending signal TERM")
        for source in ("invocation", "mode", "suite", "workload"):
            limits = dict(mode="1300", workload="2000", suite="1500")
            if source != "invocation":
                limits[source] = "300"
            end = 1030 if source == "invocation" else 300
            for name in ("timeout.log", "timeout-expired-1.log"):
                (attempt / name).write_text(
                    f"configured=15m effective={end - 130}s source={source} kill_after=30s "
                    "checked_at=130 workload={workload} suite={suite} mode={mode} ".format(**limits)
                    + self.invocation.label)
            # The parent can record Popen's return after the wrapper checks the budget.
            for started in (123, 131, end, end + 1):
                with self.subTest(source=source, started=started):
                    plan.write_json(self.folder / "launch.json", dict(launch, started_at=started, deadlines=limits))
                    self.assertEqual(self.recover()["status"], "TIMEOUT" if started < end else "FAIL")

    def test_expired_launch_cannot_confirm_saved_or_live_mpi_timeout(self):
        self.timeout_logs()
        saved = self.load_result()
        self.assertEqual(saved["status"], "TIMEOUT")
        path = self.folder / "launch.json"
        plan.write_json(path, dict(json.loads(path.read_text()), started_at=1100))
        with self.assertRaisesRegex(ValueError, "unconfirmed timeout"):
            self.load_result()
        self.assertEqual(json.loads((self.folder / "result.json").read_text()), saved)

        result = self.invocation.record(self.case, "192.0.2.4")
        with patch.dict(os.environ, FLAGCX_CI_MPI_TIMEOUT="15m", FLAGCX_CI_MODE_DEADLINE="1300",
                        FLAGCX_CI_WORKLOAD_DEADLINE="", FLAGCX_CI_TEST_DEADLINE=""), \
                patch.object(run_perf.time, "time", return_value=1100), patch.object(run_perf, "Popen") as proc:
            proc.return_value.__enter__.return_value.wait.return_value = 124
            run_perf.execute("cuda", self.folder, self.key, self.case, self.binary, result, self.policy)
        self.assertEqual(result["status"], "FAIL")

    def test_recovery_rejects_unrelated_mode_deadline(self):
        launch = self.launch_record()
        attempt = self.make_logs()
        (attempt / "watchdog-attempt-1.log").write_text("timeout: sending signal TERM")
        for name in ("timeout.log", "timeout-expired-1.log"):
            (attempt / name).write_text(
                "configured=15m effective=10s source=mode kill_after=30s "
                f"checked_at=130 workload=- suite=- mode=140 {self.invocation.label}")
        for deadline, status in (("140", "TIMEOUT"), ("150", "FAIL")):
            plan.write_json(self.folder / "launch.json", dict(launch, deadlines={"mode": deadline}))
            result = self.recover()
            self.assertEqual(result["status"], status)
            if status == "TIMEOUT":
                self.assertEqual((result["watchdog_scope"], result["timeout_source"]), ("mpi", "mode"))

    def test_outer_timeout_is_scoped_to_active_launch(self):
        launch = self.launch_record()
        marker = (f"[PERF START] cuda 192.0.2.4 {self.key} started_at=123.45 "
                  f"plan_id={self.plan_id} invocation_id={self.invocation.id} expected=HYBRID\n")
        for label in ("container", "perf"):
            outer = self.root / f"cuda_{label}.abcdef"
            outer.mkdir()
            (outer / "watchdog-attempt-1.log").write_text("timeout: sending signal TERM to command 'bash'")
            log = outer / "attempt-1.log"
            log.write_text(marker)
            self.assertEqual(self.recover()["status"], "FAIL")
            for source in ("workload", "suite", "mode"):
                with self.subTest(label=label, source=source):
                    deadlines = dict(workload="7899.5", suite="-", mode="-")
                    deadlines[source] = "150"
                    inherited = dict(workload=deadlines["workload"], mode="1300")
                    if label == "perf" and source != "workload":
                        inherited[source] = deadlines[source]
                    plan.write_json(self.folder / "launch.json", dict(launch, deadlines=inherited))
                    (outer / "timeout-expired-1.log").write_text(
                        f"configured=130m effective=50s source={source} kill_after=30s "
                        "checked_at=100 workload={workload} suite={suite} mode={mode}".format(**deadlines))
                    result = self.recover()
                    self.assertEqual(result["status"], "TIMEOUT")
                    self.assertEqual(result["effective_timeout"], "50s")
                    self.assertEqual(result["timeout_source"], source)
                    self.assertEqual(result["watchdog_scope"], label)
                    plan.write_json(self.folder / "result.json", result)
                    self.assertEqual(self.load_result(), result)
            for other in (marker.replace(self.invocation.id, "0" * 64),
                          marker.replace(self.plan_id, "c" * 64), marker.replace("123.45", "123.4"), marker + "[PERF EXIT] cuda ...\n",
                          marker + "[PERF RESULT] cuda ...\n", marker + marker.replace("reduce", "allgather")):
                log.write_text(other)
                self.assertEqual(self.recover()["status"], "FAIL")
                with self.assertRaisesRegex(ValueError, "unconfirmed timeout"):
                    self.load_result()
            next_key = "hybrid/default/allgather"
            later = execution.recover_result("cuda", self.root, next_key,
                                             plan.inventory("cuda", {})[next_key], "192.0.2.4", self.policy, self.plan_id)
            self.assertEqual(later["status"], "NOT_RUN")

    def test_outer_mode_deadline_precedes_mode_initialization(self):
        launch = dict(self.launch_record(), deadlines=dict(workload="150", mode="1300"))
        plan.write_json(self.folder / "launch.json", launch)
        for label in ("container", "perf"):
            outer = self.root / f"cuda_{label}.abcdef"
            outer.mkdir()
            (outer / "watchdog-attempt-1.log").write_text("timeout: sending signal TERM")
            (outer / "attempt-1.log").write_text(
                f"[PERF START] cuda 192.0.2.4 {self.key} started_at=123.45 "
                f"plan_id={self.plan_id} invocation_id={self.invocation.id} expected=HYBRID\n")
            marker = outer / "timeout-expired-1.log"
            for mode in ("1600", "1601", "3700"):
                with self.subTest(label=label, mode=mode):
                    suffix = f"effective=50s source=workload kill_after=30s checked_at=100 workload=150 suite=- mode={mode}"
                    marker.write_text("configured=130m " + suffix)
                    recovered = self.load_result()
                    self.assertEqual(recovered["status"], "TIMEOUT")
                    self.assertEqual(recovered["watchdog_scope"], label)
                    self.assertEqual(self.load_result(), recovered)
                    (self.folder / "result.json").unlink()
                    mpi = f"configured=15m {suffix} {self.invocation.label}"
                    if mode == "1600":
                        execution.parse_timeout(mpi, self.policy, invocation=self.invocation)
                    else:
                        with self.assertRaisesRegex(ValueError, "mode deadline exceeds"):
                            execution.parse_timeout(mpi, self.policy, invocation=self.invocation)
            marker.unlink()

    def test_outer_timeout_requires_matching_budgets_and_active_window(self):
        launch = self.launch_record()
        deadlines = dict(workload="7800", suite="400", mode="300")
        plan.write_json(self.folder / "launch.json", dict(launch, deadlines=deadlines))
        marker = (f"[PERF START] cuda 192.0.2.4 {self.key} started_at=123.45 "
                  f"plan_id={self.plan_id} invocation_id={self.invocation.id} expected=HYBRID\n")
        for label in ("container", "perf"):
            outer = self.root / f"cuda_{label}.abcdef"
            outer.mkdir()
            (outer / "attempt-1.log").write_text(marker)
            (outer / "watchdog-attempt-1.log").write_text("timeout: sending signal TERM")
            expiry = outer / "timeout-expired-1.log"
            # Each line fits the policy in isolation, but cannot describe this launch.
            for record in (
                "7800s source=invocation kill_after=30s",
                "10s source=workload kill_after=30s checked_at=100 workload=110 suite=400 mode=-",
                "300s source=suite kill_after=30s checked_at=100 workload=7799 suite=400 mode=-",
                "300s source=suite kill_after=30s checked_at=100 workload=- suite=400 mode=-",
                "301s source=suite kill_after=30s checked_at=100 workload=7800 suite=401 mode=-",
                "7700s source=workload kill_after=30s checked_at=100 workload=7800 suite=- mode=-",
                "270s source=suite kill_after=30s checked_at=130 workload=7800 suite=400 mode=-",
                "10s source=mode kill_after=30s checked_at=100 workload=7800 suite=400 mode=110",
            ):
                with self.subTest(label=label, record=record):
                    expiry.write_text("configured=130m effective=" + record)
                    self.assertEqual(self.recover()["status"], "FAIL")
            expiry.write_text("configured=130m effective=300s source=suite kill_after=30s "
                              "checked_at=100 workload=7800 suite=400 mode=500")
            self.assertEqual(self.recover()["watchdog_scope"], label)
            expiry.unlink()

        attempt = self.make_logs()
        (attempt / "watchdog-attempt-1.log").write_text("timeout: sending signal TERM")
        for name in ("timeout.log", "timeout-expired-1.log"):
            (attempt / name).write_text("configured=15m effective=170s source=mode kill_after=30s "
                                        f"checked_at=130 workload=7800 suite=400 mode=300 {self.invocation.label}")
        expiry.write_text("configured=130m effective=10s source=workload kill_after=30s "
                          "checked_at=100 workload=110 suite=400 mode=-")
        result = self.recover()
        self.assertEqual((result["status"], result["watchdog_scope"]), ("TIMEOUT", "mpi"))

    def test_zero_exit_without_all_ranks_never_publishes_pass(self):
        attempt = self.make_logs()
        (attempt / "timeout.log").write_text(
            "configured=15m effective=900s source=invocation kill_after=30s "
            f"checked_at=100 workload=- suite=- mode=1300 {self.invocation.label}")
        for rank in range(3):
            (self.folder / f"rank-{rank}.jsonl").touch()
        result = self.invocation.record(self.case, "192.0.2.4")
        with patch.dict(os.environ, FLAGCX_CI_MPI_TIMEOUT="15m", FLAGCX_CI_MODE_DEADLINE="1300",
                        FLAGCX_CI_WORKLOAD_DEADLINE="", FLAGCX_CI_TEST_DEADLINE=""), \
                patch.object(run_perf.time, "time", return_value=101), patch.object(run_perf, "Popen") as launch:
            launch.return_value.__enter__.return_value.wait.return_value = 0
            with self.assertRaisesRegex(ValueError, "expected four rank reports"):
                run_perf.execute("cuda", self.folder, self.key, self.case, self.binary, result, self.policy)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["rank_reports_present"], [0, 1, 2])
        self.assertNotIn("actual", result)

    def test_zero_exit_without_timeout_wrapper_fails_at_launch(self):
        self.binary.touch(mode=0o755)
        with patch.dict(os.environ, FLAGCX_CI_LOG_DIR=str(self.root / "logs"), FLAGCX_CI_MPI_TIMEOUT="15m",
                        FLAGCX_CI_RUNNER_IP="192.0.2.4", FLAGCX_CI_IGNORE_TEST="{}",
                        FLAGCX_CI_CHECKOUT_SHA="a" * 40, FLAGCX_CI_REQUESTED_REF="a" * 40,
                        FLAGCX_CI_MODE_DEADLINE="9999999999"), \
                patch.object(run_perf, "Popen") as launch, \
                patch.object(results, "samples") as samples:
            plan.initialize("cuda")
            launch.return_value.__enter__.return_value.wait.return_value = 0
            self.assertEqual(run_perf.run("cuda", "hybrid", "default", self.root), 1)
            launch.assert_called_once()
            samples.assert_not_called()
            result = json.loads((plan.directory("cuda") / self.key / "result.json").read_text())
        self.assertEqual(result["status"], "FAIL")
        self.assertNotIn("actual", result)
        self.assertIn("attempt directory", result["reason"])


if __name__ == "__main__":
    unittest.main()
