"""Host-only tests for regular perf results."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

if __package__:
    from .perf_test_common import (
        perf_evidence,
        PLAN_ID, TIMER_EXIT_HOOK, PerfTestCase, ROOT, build_report_writer, config, fake_perf_driver, plan,
        planned_driver, results, run_perf
    )
else:
    from perf_test_common import (
        perf_evidence,
        PLAN_ID, TIMER_EXIT_HOOK, PerfTestCase, ROOT, build_report_writer, config, fake_perf_driver, plan,
        planned_driver, results, run_perf
    )


class PerfResultsTest(PerfTestCase):
    def test_validation_does_not_reserve_operation_directories(self):
        with planned_driver("enflame") as (root, base, cmd):
            self.assertEqual(results.validate("enflame"), 1)
            self.assertFalse(list(base.glob("*/*/*")))
            launcher = root / "mpirun"
            launcher.write_text(launcher.read_text().replace('exec "$@"', """touch running
while [[ ! -e release ]]; do sleep 0.05; done
exec "$@"\n"""))
            with (root / "log").open("w") as log, subprocess.Popen(
                    cmd, cwd=root, stdout=log, stderr=log) as proc:
                try:
                    end = time.monotonic() + 10
                    while not (root / "running").exists() and proc.poll() is None and time.monotonic() < end:
                        time.sleep(0.05)
                    self.assertTrue((root / "running").exists())
                    self.assertEqual(results.validate("enflame"), 1)
                    self.assertFalse(list(base.rglob("result.json")))
                    self.assertEqual(len(list(base.glob("*/*/*"))), 1)
                finally:
                    (root / "release").touch()
                self.assertEqual(proc.wait(timeout=60), 0, (root / "log").read_text()[-1000:])
            self.assertEqual(results.validate("enflame"), 0)
            self.assertEqual(len(list(base.rglob("result.json"))), 44)

    def test_directory_links_cannot_supply_valid_evidence_or_receive_summary(self):
        with planned_driver("enflame") as (root, base, cmd):
            subprocess.run(cmd, check=True, capture_output=True, timeout=60)
            self.assertEqual(results.validate("enflame"), 0)
            operation = base / "homo/default/allgather"
            attempt, = [path for path in operation.iterdir() if path.is_dir()]
            target = root / "relocated"
            for path in (base.parent, base, base / "homo", operation.parent, operation, attempt):
                with self.subTest(path=path.relative_to(root)):
                    path.rename(target)
                    path.symlink_to(target, target_is_directory=True)
                    try:
                        summaries = list(target.rglob("summary.json"))
                        for summary in summaries:
                            summary.write_text("untouched")
                        (root / "outputs").write_text("")
                        self.assertEqual(results.validate("enflame"), 1)
                        self.assertEqual((root / "outputs").read_text(), "")
                        for summary in summaries:
                            self.assertEqual(summary.read_text(), "untouched")
                    finally:
                        path.unlink()
                        target.rename(path)
            self.assertEqual(results.validate("enflame"), 0)
            attempt.rename(target)
            attempt.symlink_to(root / "missing", target_is_directory=True)
            self.assertEqual(results.validate("enflame"), 1)

    def test_validation_rejects_special_files_without_blocking(self):
        with planned_driver("enflame") as (root, base, _):
            folder = base / "homo/default/allgather"
            (folder / "attempt").mkdir(parents=True)
            os.mkfifo(base / "summary.tmp")
            for name in ("attempt/timeout.log", "attempt/watchdog-attempt-1.log", "attempt/attempt-1.log",
                         "rank-0.jsonl", "launch.json", "result.json"):
                path = folder / name
                for link in (False, True):
                    with self.subTest(name=name, link=link):
                        if link:
                            path.symlink_to(os.devnull)
                        else:
                            os.mkfifo(path)
                        proc = subprocess.run([sys.executable, root / "ci/check_perf_results.py", "enflame"],
                                              capture_output=True, text=True, timeout=5)
                        self.assertEqual(proc.returncode, 1, proc.stderr)
                        self.assertIn("regular file", proc.stdout)
                        self.assertTrue(path.is_symlink() if link else path.is_fifo())
                        path.unlink()
            self.assertTrue((base / "summary.tmp").is_fifo())
            self.assertFalse((root / "outputs").exists())

    def test_direct_perf_requires_completed_workload(self):
        for rc in (0, 7, 143):
            with self.subTest(rc=rc), tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                root = Path(tmp)
                _, env = fake_perf_driver(root, "enflame")
                scripts = root / ".github/scripts"
                scripts.mkdir(parents=True)
                (scripts / "ci").symlink_to(root / "ci", target_is_directory=True)
                (root / "ci/run_enflame_workload.sh").write_text("""
set -eu
bash ci/run_perf_modes.sh "$PWD"
touch done
while [[ ! -e release ]]; do sleep 0.05; done
exit "$LATE_EXIT"
""")
                env.update(GITHUB_WORKSPACE=tmp, LATE_EXIT=str(rc), FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="off")
                with patch.dict(os.environ, env), (root / "log").open("w") as log:
                    os.environ.pop("FLAGCX_CI_PERF_RUN_OUTCOME", None)
                    proc = subprocess.Popen(["bash", "ci/run_hardware_workload.sh", "enflame", "perf", "", ""],
                                            cwd=root, stdout=log, stderr=log)
                    try:
                        end = time.monotonic() + 60
                        while not (root / "done").exists() and proc.poll() is None and time.monotonic() < end:
                            time.sleep(0.05)
                        self.assertTrue((root / "done").exists(), (root / "log").read_text()[-1000:])
                        self.assertEqual(results.validate("enflame"), 1)
                        self.assertNotIn("coverage=", (root / "outputs").read_text() if (root / "outputs").exists() else "")
                        if rc == 143:
                            proc.terminate()
                        else:
                            (root / "release").touch()
                        self.assertEqual(proc.wait(timeout=10), rc, (root / "log").read_text()[-1000:])
                    finally:
                        if proc.poll() is None:
                            proc.terminate()
                            proc.wait(timeout=10)
                    self.assertEqual(results.validate("enflame"), int(rc != 0))
                    if rc:
                        continue
                    base = plan.directory("enflame")
                    receipt = base / "workload.json"
                    record = json.loads(receipt.read_text())
                    for bad in ("{", json.dumps(dict(record, plan_id="stale")),
                                json.dumps(dict(record, exit=False)), json.dumps(dict(record, cleanup_confirmed=False))):
                        receipt.write_text(bad)
                        self.assertEqual(results.validate("enflame"), 1)
                    plan.write_json(receipt, record)
                    operation = base / "homo/default/allgather"
                    for name, field in (("rank-0.jsonl", "actual"), ("result.json", "runner")):
                        path = operation / name
                        original = path.read_text()
                        if name.endswith("jsonl"):
                            first, rest = original.split("\n", 1)
                            path.write_text(json.dumps(dict(json.loads(first), actual="HybridRunner")) + "\n" + rest)
                        else:
                            plan.write_json(path, dict(json.loads(original), runner="HybridRunner"))
                        self.assertEqual(results.validate("enflame"), 1, field)
                        path.write_text(original)
                    self.assertEqual(results.validate("enflame"), 0)

    def test_manual_validation_requires_matching_final_host_success(self):
        with planned_driver("enflame", FLAGCX_CI_PERF_HOST_RUN="run-A") as (root, base, cmd):
            subprocess.run(cmd, capture_output=True, check=True)
            metadata = plan.load_verified_plan("enflame")
            plan.write_json(base / "workload.json", plan.workload_result(metadata, 0))
            marker = root / "enflame-perf-host"
            output = root / "coverage"
            success = "run-A single exit=0 workload=0 cleanup=0 owner=0"
            with patch.dict(os.environ, GITHUB_OUTPUT=str(output)):
                for value in (None, "pending run-A", success.replace("run-A", "run-B"),
                              success.replace("single", "2"), success.replace("exit=0", "exit=23"),
                              success.replace("owner=0", "owner=31"), success.replace("cleanup=0", "cleanup=1")):
                    if value:
                        marker.write_text(value)
                    self.assertEqual(results.validate("enflame"), 1, value)
                    self.assertFalse(output.exists())
                marker.write_text(success)
                self.assertEqual(results.validate("enflame"), 0)
                self.assertIn("coverage=", output.read_text())

    def test_excluded_cases_forbid_all_execution_evidence(self):
        for platform, key, status in (("enflame", "hybrid/default/allgather", "BLOCKED"),
                                      ("ascend", "hybrid/default/reduce", "TEMP_SKIP"),
                                      ("kunlunxin", "homo/default/gather", "UNSUPPORTED")):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                case = plan.inventory(platform, config(platform))[key]
                ip = "192.0.2.4"
                invocation = plan.Invocation(platform, key, PLAN_ID)
                record = dict(invocation.record(case, ip), status=status, reason=case["exclusion"]["reason"])
                plan.write_json(folder / "result.json", record)
                results.validate_exclusion(folder, case, ip, record, invocation)
                for change in (dict(expected="HOST"), dict(actual=case["runner"]), dict(exit=0),
                               dict(last_stage="measure"), dict(bytes=0), dict(reason="different")):
                    with self.subTest(change=change), self.assertRaises(ValueError):
                        results.validate_exclusion(folder, case, ip, dict(record, **change), invocation)
                for name in ("argv.json", "launch.json", "rank-0.jsonl", "timeout.log",
                             "watchdog-attempt-1.log", "attempt-1.log"):
                    (folder / name).touch()
                    with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unexpected artifacts"):
                        results.validate_exclusion(folder, case, ip, record, invocation)
                    (folder / name).unlink()
                (folder / "attempt.abcdef").mkdir()
                with self.assertRaisesRegex(ValueError, "unexpected artifacts"):
                    results.validate_exclusion(folder, case, ip, record, invocation)

    def test_invalid_plan_preserves_all_evidence(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, FLAGCX_CI_IGNORE_TEST="{}", FLAGCX_CI_LOG_DIR=tmp,
                FLAGCX_CI_RUNNER_IP="192.0.2.4", GITHUB_RUN_ID="21", GITHUB_RUN_ATTEMPT="2",
                GITHUB_STEP_SUMMARY=str(Path(tmp) / "step.md"), GITHUB_OUTPUT=str(Path(tmp) / "outputs")), \
                contextlib.redirect_stdout(io.StringIO()):
            plan.initialize("cuda")
            base = plan.directory("cuda")
            path = base / "plan.json"
            original = json.loads(path.read_text())
            (base / "summary.json").write_text('{"status":"PASS"}')
            evidence = base / "homo/default/sendrecv"
            evidence.mkdir(parents=True)
            (evidence / "result.json").write_text('{"status":"FAIL"}')

            def snapshot():
                return {p: p.read_bytes() if p.is_file() else None for p in base.rglob("*")}

            invalid = {key: json.dumps({**original, key: value}) for key, value in (
                ("timeout_policy", dict(original["timeout_policy"], invocation_seconds=3600)),
                ("version", 6), ("platform", "ppu"), ("cases", {}),
                ("nonce", "f" * 32), ("plan_id", "bad"),
                ("checkout_sha", "b" * 40), ("requested_ref", "b" * 40), ("event_sha", "f" * 40),
                ("run_id", "20"), ("attempt", "1"), ("runner_ip", None), ("runner_name", None))}
            invalid.update(missing=None, malformed="{", wrong_type="[]",
                           changed_id=json.dumps(dict(original, plan_id="f" * 64)),
                           missing_id=json.dumps({k: v for k, v in original.items() if k != "plan_id"}),
                           changed_ip=json.dumps(dict(original, runner_ip="192.0.2.5")),
                           loopback=json.dumps(dict(original, runner_ip="127.0.0.1")),
                           missing_field=json.dumps({k: v for k, v in original.items() if k != "attempt"}),
                           invalid_checkout=json.dumps(original))
            for field, value in (("async_check_policy", "allow_not_supported"), ("runner", "UNI"),
                                 ("sizes", [1 << 27]), ("iterations", 1), ("warmup", 5.0),
                                 ("root", False), ("expected_transport", "NET")):
                altered = json.loads(path.read_text())
                altered["cases"]["homo/default/reduce"][field] = value
                invalid[field] = json.dumps(altered)
            altered = json.loads(path.read_text())
            case = altered["cases"].pop("unirunner/default/sendrecv")
            invalid["missing_case"] = json.dumps(altered)
            invalid["extra_case"] = json.dumps(dict(original, cases={**original["cases"], "homo/default/extra": case}))
            for reason, data in invalid.items():
                if data is None:
                    path.unlink()
                else:
                    path.write_text(data)
                before = snapshot()
                env = {"FLAGCX_CI_CHECKOUT_SHA": ""} if reason == "invalid_checkout" else {}
                with self.subTest(reason=reason), patch.dict(os.environ, env), \
                        patch.object(run_perf, "Popen") as launch, contextlib.redirect_stderr(io.StringIO()), \
                        patch.object(results, "load_result") as load, patch.object(results, "write_json") as write:
                    self.assertEqual(run_perf.run("cuda", "hybrid", "default", Path(tmp)), os.EX_CONFIG)
                    launch.assert_not_called()
                    self.assertEqual(results.validate("cuda"), 1)
                    load.assert_not_called()
                    write.assert_not_called()
                    self.assertEqual(snapshot(), before)
            self.assertFalse((Path(tmp) / "outputs").exists())
            self.assertIn("FAIL", (Path(tmp) / "step.md").read_text())

    def test_missing_results_are_incomplete_even_with_timeout_logs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, FLAGCX_CI_IGNORE_TEST="{}", FLAGCX_CI_LOG_DIR=tmp,
                FLAGCX_CI_RUNNER_IP="192.0.2.4", GITHUB_STEP_SUMMARY=""), contextlib.redirect_stdout(io.StringIO()):
            plan.initialize("cuda")
            base = plan.directory("cuda")
            group = base / "homo/default"
            (group / "allgather").mkdir(parents=True)
            (group / "allgather/rank-0.jsonl").touch()
            attempt = group / "sendrecv/attempt"
            attempt.mkdir(parents=True)
            plan_id = plan.load_verified_plan("cuda")["plan_id"]
            identity = plan.Invocation("cuda", "homo/default/sendrecv", plan_id)
            (attempt / "attempt-1.log").write_text(f"[ATTEMPT] {identity.label}\n")
            plan.write_json(group / "sendrecv/launch.json", dict(
                identity.record(plan.inventory("cuda", {})[identity.key], "192.0.2.4"),
                launcher_started=True, started_at=100, deadlines={"mode": "1300"}))
            (group / "sendrecv/rank-2.jsonl").write_bytes(b'{"plan_id":"')
            (attempt / "watchdog-attempt-1.log").write_text("timeout: sending signal TERM")
            for name in ("timeout.log", "timeout-expired-1.log"):
                (attempt / name).write_text("configured=15m effective=900s source=invocation kill_after=30s "
                                            f"checked_at=100 workload=- suite=- mode=1300 {identity.label}")
            self.assertEqual(results.validate("cuda"), 1)
            self.assertFalse(list(base.rglob("result.json")))
            summary = json.loads((base / "summary.json").read_text())
            for op in ("allreduce", "allgather", "sendrecv"):
                self.assertTrue(any(f"homo/default/{op}: INCOMPLETE" in e for e in summary["errors"]))
            self.assertEqual(summary["status"], "FAIL")
            self.assertEqual((group / "sendrecv/rank-2.jsonl").read_bytes(), b'{"plan_id":"')

    def test_gate_rejects_reset_deadlines_even_when_launch_and_timeout_logs_agree(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            cmd, env = fake_perf_driver(root, "enflame")
            now = time.time()
            env.update(FLAGCX_CI_WORKLOAD_DEADLINE=str(now + 6000),
                       FLAGCX_CI_TEST_DEADLINE=str(now + 4000))
            with patch.dict(os.environ, env):
                plan.initialize("enflame")
                subprocess.run(cmd, check=True, capture_output=True, text=True)
                base = plan.directory("enflame")
                folder = base / "homo/default/sendrecv"
                launch = folder / "launch.json"
                log, = folder.glob("*/timeout.log")
                original = launch.read_text()
                timeout = log.read_text()
                self.assertEqual(results.validate("enflame"), 0)
                for field in ("mode", "workload", "suite"):
                    with self.subTest(field=field):
                        record = json.loads(original)
                        deadlines = record["deadlines"]
                        old = deadlines[field]
                        updated = str(float(old) + 1)
                        text = timeout
                        if field == "mode":
                            # Launch after the original mode deadline, with a fresh budget.
                            checked = timeout.split("checked_at=")[1].split()[0]
                            text = text.replace(checked, str(float(checked) + 1600))
                            updated = str(float(old) + 1600)
                        deadlines[field] = updated
                        plan.write_json(launch, record)
                        log.write_text(text.replace(field + "=" + old, field + "=" + updated))
                        self.assertEqual(results.validate("enflame"), 1)
                        summary = json.loads((base / "summary.json").read_text())
                        self.assertEqual(len(summary["errors"]), 1)
                        self.assertIn(f"inconsistent {field} deadline", summary["errors"][0])
                        self.assertEqual(summary["groups"]["homo/default"]["passed"], 7)
                launch.write_text(original)
                log.write_text(timeout)
                self.assertEqual(results.validate("enflame"), 0)

    def test_stage_logging_precedes_timing_barrier_in_both_loops(self):
        source = (ROOT / "test/perf_common.cc").read_text()
        sequence = ('perfStage(ctx, "measure", actualSize); '
                    'MPI_Barrier(MPI_COMM_WORLD); ctx.tim.reset();')
        self.assertEqual(" ".join(source.split()).count(sequence), 2)

    def test_shared_measurements_across_ranks_and_grouped_apis(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for op in ("sendrecv", "reduce"):
                key = "homo/default/" + op
                case = plan.inventory("cuda", {})[key]
                apis = ("send", "recv", "groupStart", "groupEnd") if op == "sendrecv" else (op,)
                for rank in range(4):
                    with (folder / f"rank-{rank}.jsonl").open("w") as out:
                        for i, size in enumerate(case["sizes"]):
                            elapsed = (i + 1) * .01 + rank * 1e-13
                            bw = size / 1e9 / elapsed
                            for api in apis:
                                sent, received, count = perf_evidence.payload(api, size, rank, case["root"])
                                row = dict(plan_id=PLAN_ID, invocation_id=plan.Invocation("cuda", key, PLAN_ID).id,
                                           operation=op, api=api, rank=rank, device=rank, device_valid=True,
                                           configured_runner="HOMO", variant="default", clusters=1, cluster_id=0,
                                           comm_type="HOMO", dtype=None if api.startswith("group") else "float32",
                                           red_op="sum" if op == "reduce" else None, iterations=20,
                                           use_hetero_comm=0, cluster_split=None, p2p_disabled=False,
                                           peer={"send": (rank+1)%4, "recv": (rank-1)%4}.get(api, -1),
                                           async_check="PASS", async_query_result=0, async_error=0,
                                           verified=True, root=case["root"], bytes=size, input_bytes=sent,
                                           output_bytes=received, count=count, elapsed=elapsed, alg_bw=bw, bus_bw=bw)
                                print(json.dumps(row), file=out)
                perf_evidence.samples(folder, case, plan.Invocation("cuda", key, PLAN_ID))
                path = folder / "rank-2.jsonl"
                original = path.read_text()
                for changed in (None, *apis):
                    rows = [json.loads(line) for line in original.splitlines()]
                    for row in rows:
                        if changed is None or row["api"] == changed:
                            row["elapsed"] *= 2
                            row["alg_bw"] /= 2
                            row["bus_bw"] /= 2
                            self.assertTrue(perf_evidence.valid_metrics(row, op))
                    path.write_text("\n".join(json.dumps(row) for row in rows))
                    with self.subTest(op=op, api=changed), self.assertRaisesRegex(
                            ValueError, "rank=2 api=.*inconsistent elapsed"):
                        perf_evidence.samples(folder, case, plan.Invocation("cuda", key, PLAN_ID))

    def test_renamed_binary_cannot_claim_another_operation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = build_report_writer(root, "allgather").rename(root / "perf_alltoall")
            key = "homo/default/alltoall"
            case = plan.inventory("cuda", {})[key]
            args, env = run_perf.build_command(plan.Invocation("cuda", key, PLAN_ID), case, root, binary)
            proc = subprocess.run(args[args.index("python3"):], env=env, capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("compiled=allgather requested=alltoall", proc.stderr)
            self.assertFalse(list(root.glob("rank-*.jsonl")))

    def test_cpp_collective_argument_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            for key, case in plan.inventory("cuda", {}).items():
                if not key.startswith("hybrid/") or key.endswith("/sendrecv"):
                    continue
                with self.subTest(key=key):
                    folder = Path(tmp) / key
                    folder.mkdir(parents=True)
                    binary = Path(tmp) / ("perf_" + key.split("/")[-1])
                    if not binary.exists():
                        build_report_writer(Path(tmp), key.split("/")[-1])
                    _, env = run_perf.build_command(plan.Invocation("cuda", key, PLAN_ID), case, folder, binary)
                    subprocess.run([str(binary)], env=env, check=True, capture_output=True)
                    perf_evidence.samples(folder, case, plan.Invocation("cuda", key, PLAN_ID))

    def test_cpp_rejects_missing_or_invalid_invocation_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = build_report_writer(root, "sendrecv")
            key = "homo/default/sendrecv"
            _, env = run_perf.build_command(plan.Invocation("cuda", key, PLAN_ID), plan.inventory("cuda", {})[key], root, binary)
            for field, message in (("FLAGCX_CI_PERF_PLAN_ID", "plan_id"),
                                   ("FLAGCX_CI_PERF_INVOCATION_ID", "invocation_id"),
                                   ("FLAGCX_CI_PERF_OPERATION_KEY", "operation key")):
                for value in (None, "", "a" * 63, "A" * 64, "g" * 64, "homo/default/reduce"):
                    with self.subTest(field=field, value=value):
                        changed = env.copy()
                        if value is None:
                            del changed[field]
                        else:
                            changed[field] = value
                        proc = subprocess.run([str(binary)], env=changed, capture_output=True, text=True)
                        self.assertNotEqual(proc.returncode, 0)
                        self.assertIn(message, proc.stderr)
                        self.assertFalse(list(root.glob("rank-*.jsonl")))

    def test_sendrecv_checks_heterogeneous_edges_after_measurement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = build_report_writer(root, "sendrecv")
            for key, case in plan.inventory("cuda", {}).items():
                if not key.endswith("/sendrecv"):
                    continue
                mode, variant, _ = key.split("/")
                identity = plan.Invocation("cuda", key, PLAN_ID)
                for fault in ("", "WRONG_LOCAL_SEND", "MISSING_CROSS_RECV"):
                    with self.subTest(key=key, fault=fault):
                        folder = root / key / (fault or "valid")
                        folder.mkdir(parents=True)
                        _, env = run_perf.build_command(identity, case, folder, binary)
                        if fault:
                            env[fault] = "1"
                        proc = subprocess.run([str(binary)], env=env, capture_output=True, text=True)
                        if ((fault == "WRONG_LOCAL_SEND" and mode == "unirunner") or
                                (fault == "MISSING_CROSS_RECV" and mode != "homo")):
                            self.assertNotEqual(proc.returncode, 0)
                            self.assertIn("invalid SendRecv connector", proc.stderr)
                            continue
                        self.assertEqual(proc.returncode, 0, proc.stderr)
                        perf_evidence.samples(folder, case, identity)
                        if fault or mode == "homo":
                            continue
                        path = folder / "rank-0.jsonl"
                        rows = [json.loads(line) for line in path.read_text().splitlines()]
                        recv = next(row for row in rows if row["api"] == "recv")
                        self.assertEqual(recv["peer_transport"], "NET" if variant == "forced-net" else "P2P")
                        recv.pop("peer_transport")
                        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                        with self.assertRaises(ValueError):
                            perf_evidence.samples(folder, case, identity)

    def test_read_cpp_sendrecv_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            binary = build_report_writer(folder, "sendrecv")
            key = "hybrid/default/sendrecv"
            case = plan.inventory("cuda", {})[key]
            _, env = run_perf.build_command(plan.Invocation("cuda", key, PLAN_ID), case, folder, binary)
            subprocess.run([str(binary)], env=env, check=True, capture_output=True)
            perf_evidence.samples(folder, case, plan.Invocation("cuda", key, PLAN_ID))
            for fault in ("INVALID_DEVICE", "DUPLICATE_DEVICE"):
                out = folder / fault
                out.mkdir()
                result = subprocess.run([str(binary)], capture_output=True,
                                        env={**env, fault: "1", "FLAGCX_CI_SAMPLE_DIR": str(out)})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"invalid logical device mapping", result.stderr)
            rows = [json.loads(line) for line in (folder / "rank-1.jsonl").read_text().splitlines()]
            volumes = {row["api"]: (row["input_bytes"], row["output_bytes"]) for row in rows[:4]}
            self.assertEqual(volumes, {"send": (128 << 20, 0), "recv": (0, 128 << 20),
                                       "groupStart": (0, 0), "groupEnd": (0, 0)})
            key = "unirunner/forced-net/sendrecv"
            case = plan.inventory("ascend", config("ascend"))[key]
            net = folder / "forced-net"
            net.mkdir()
            _, env = run_perf.build_command(plan.Invocation("ascend", key, PLAN_ID), case, net, binary)
            subprocess.run([str(binary)], env=env, check=True, capture_output=True)
            perf_evidence.samples(net, case, plan.Invocation("ascend", key, PLAN_ID))
            for fault, message in (("FLAGCX_USE_HOST_COMM", b"unexpected effective perf environment"),
                                   ("FLAGCX_CLUSTER_SPLIT_LIST", b"unexpected effective perf environment"),
                                   ("FLAGCX_CI_EXPECT_ASYNC_POLICY", b"invalid async check policy"),
                                   ("FLAGCX_CI_EXPECT_PEER_TRANSPORT", b"unexpected perf transport configuration"),
                                   ("FLAGCX_C2C_ALGO", b"unexpected C2C"),
                                   ("FLAGCX_C2C_FUTURE", b"key=FLAGCX_C2C_FUTURE"),
                                   ("FLAGCX_UNIRUNNER_GROUPSIZE", b"key=FLAGCX_UNIRUNNER_GROUPSIZE"),
                                   ("FLAGCX_UNIRUNNER_FUTURE", b"unexpected UniRunner")):
                out = folder / fault
                out.mkdir()
                result = subprocess.run([str(binary)], capture_output=True,
                                        env={**env, fault: "1", "FLAGCX_CI_SAMPLE_DIR": str(out)})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

            for name, value in (("FLAGCX_IB_PCI_RELAXED_ORDERING", "0"),
                                ("FLAGCX_CI_EXPECT_PEER_TRANSPORT", "P2P")):
                with self.subTest(init_override=name):
                    out = folder / ("init-" + name)
                    out.mkdir()
                    proc = subprocess.run([str(binary)], capture_output=True,
                                          env={**env, "INIT_OVERRIDE": name, "OVERRIDE_VALUE": value,
                                               "FLAGCX_CI_SAMPLE_DIR": str(out)})
                    self.assertIn(b"initializing fixture communicator", proc.stdout)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(b"unexpected perf transport configuration", proc.stderr)
                    self.assertFalse(list(out.glob("rank-*.jsonl")))

    def test_async_check_before_writing_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = build_report_writer(root, "sendrecv")
            key = "homo/default/sendrecv"
            for platform in ("cuda", "kunlunxin"):
                case = plan.inventory(platform, config(platform))[key]
                for fault in ("success", "progress", "remote", "query_error", "unsupported", "async_unsupported"):
                    with self.subTest(platform=platform, fault=fault):
                        folder = root / (platform + "-" + fault)
                        folder.mkdir()
                        _, env = run_perf.build_command(plan.Invocation(platform, key, PLAN_ID), case, folder, binary)
                        proc = subprocess.run([str(binary)], env={**env, "ASYNC_FAULT": fault}, timeout=5,
                                              capture_output=True, text=True)
                        unsupported = platform == "kunlunxin" and fault == "unsupported"
                        if fault in ("success", "progress") or unsupported:
                            self.assertEqual(proc.returncode, 0, proc.stderr)
                            perf_evidence.samples(folder, case, plan.Invocation(platform, key, PLAN_ID))
                            self.assertIn("phase=async-check", proc.stdout)
                            row = json.loads((folder / "rank-0.jsonl").read_text().splitlines()[0])
                            self.assertEqual(row["async_check"], "NOT_SUPPORTED" if unsupported else "PASS")
                        else:
                            self.assertNotEqual(proc.returncode, 0)
                            self.assertIn("[PERF ASYNC ERROR]", proc.stderr)
                            rank = 0 if fault == "unsupported" else 2
                            self.assertIn(f"rank={rank}", proc.stderr)
                            self.assertEqual((folder / f"rank-{rank}.jsonl").read_text(), "")

            folder = root / "kunlunxin-unsupported"
            case = plan.inventory("kunlunxin", config("kunlunxin"))[key]
            with self.assertRaises(ValueError):
                perf_evidence.samples(folder, plan.inventory("cuda", {})[key], plan.Invocation("kunlunxin", key, PLAN_ID))
            path = folder / "rank-2.jsonl"
            lines = path.read_text().splitlines()
            for field in ("async_check", "async_query_result", "async_error"):
                row = json.loads(lines[0])
                del row[field]
                path.write_text("\n".join([json.dumps(row), *lines[1:]]))
                with self.subTest(missing=field), self.assertRaises(ValueError):
                    perf_evidence.samples(folder, case, plan.Invocation("kunlunxin", key, PLAN_ID))
            passed = (root / "kunlunxin-success/rank-2.jsonl").read_text().splitlines()
            for count in (1, 4, len(lines)):
                path.write_text("\n".join(passed[:count] + lines[count:]))
                with self.subTest(mixed=count), self.assertRaises(ValueError):
                    perf_evidence.samples(folder, case, plan.Invocation("kunlunxin", key, PLAN_ID))

    def test_local_plans_have_independent_identities(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, clear=True, PATH=os.environ["PATH"],
                FLAGCX_CI_RUNNER_IP="192.0.2.4", FLAGCX_CI_IGNORE_TEST="{}"):
            plans = []
            for i in range(2):
                os.environ["FLAGCX_CI_LOG_DIR"] = str(Path(tmp) / str(i))
                plan.initialize("cuda")
                plans.append(plan.load_verified_plan("cuda"))
            self.assertNotEqual(plans[0].pop("plan_id"), plans[1].pop("plan_id"))
            self.assertNotEqual(plans[0].pop("nonce"), plans[1].pop("nonce"))
            self.assertEqual(*plans)

    def test_full_cuda_evidence_cannot_move_between_runs_or_operations(self):
        with planned_driver("cuda", GITHUB_RUN_ID="11", GITHUB_RUN_ATTEMPT="1") as (root, base, cmd):
            first = plan.load_verified_plan("cuda")
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertEqual(results.validate("cuda"), 0)
            summary = json.loads((base / "summary.json").read_text())
            self.assertEqual(summary["plan_id"], first["plan_id"])
            self.assertEqual((summary["run_id"], summary["attempt"]), ("11", "1"))
            self.assertEqual(summary["evidence_version"], 3)
            target = base / "homo/default/allreduce"
            source = base / "homo/default/allgather"
            target_attempt, = [path for path in target.iterdir() if path.is_dir()]
            source_attempt, = [path for path in source.iterdir() if path.is_dir()]
            target_attempt.rename(root / "backup")
            source_attempt.rename(target_attempt)
            self.assertEqual(results.validate("cuda"), 1)
            target_attempt.rename(source_attempt)
            (root / "backup").rename(target_attempt)
            for name in ("attempt-1.log", "timeout.log", "rank-0.jsonl", "argv.json", "launch.json", "result.json"):
                with self.subTest(replaced=name):
                    path = next(target.rglob(name))
                    original = path.read_bytes()
                    path.write_bytes(next(source.rglob(name)).read_bytes())
                    self.assertEqual(results.validate("cuda"), 1)
                    if name == "rank-0.jsonl":
                        path.write_bytes(original[:-12])
                        self.assertEqual(results.validate("cuda"), 1)
                    path.write_bytes(original)
            self.assertEqual(results.validate("cuda"), 0)
            # Keep every operation intact. Only change the independently valid plan.
            for i, change in enumerate(({}, {"GITHUB_RUN_ID": "12"}, {"GITHUB_RUN_ATTEMPT": "2"},
                                        {"FLAGCX_CI_CHECKOUT_SHA": "b" * 40, "FLAGCX_CI_REQUESTED_REF": "b" * 40})):
                with self.subTest(change=change), patch.dict(os.environ, change):
                    with patch.dict(os.environ, FLAGCX_CI_LOG_DIR=str(root / str(i))):
                        plan.initialize("cuda")
                        other = plan.load_verified_plan("cuda")
                    self.assertNotEqual(first["plan_id"], other["plan_id"])
                    plan.write_json(base / "plan.json", other)
                    self.assertEqual(plan.load_verified_plan("cuda"), other)
                    self.assertEqual(results.validate("cuda"), 1)
                    summary = json.loads((base / "summary.json").read_text())
                    self.assertEqual(sum(g["failed"] for g in summary["groups"].values()), 44)
                    self.assertIn("plan_id mismatch", summary["errors"][0])
            plan.write_json(base / "plan.json", first)
            folder = base / "homo/default/sendrecv"
            for name in ("argv.json", "launch.json", "result.json", "rank-2.jsonl", "timeout.log"):
                path = next(folder.rglob(name))
                original = path.read_text()
                for limit in (1, -1) if name.startswith("rank") else (1,):
                    with self.subTest(name=name, limit=limit):
                        altered = original.replace(first["plan_id"], other["plan_id"], limit)
                        self.assertNotEqual(original, altered)
                        path.write_text(altered)
                        self.assertEqual(results.validate("cuda"), 1)
                        self.assertEqual(path.read_text(), altered)
                        if name != "result.json":
                            result_path = folder / "result.json"
                            record = result_path.read_bytes()
                            result_path.unlink()
                            self.assertEqual(results.validate("cuda"), 1)
                            self.assertFalse(result_path.exists())
                            result_path.write_bytes(record)
                        path.write_text(original)
            self.assertEqual(results.validate("cuda"), 0)

    def test_sendrecv_override_matches_launch_and_rank_reports(self):
        with planned_driver("cuda", FLAGCX_CI_HETERO_SENDRECV_MAX_BYTES="0.5G") as (_, base, cmd):
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            key = "unirunner/default/sendrecv"
            folder = base / key
            case = json.loads((base / "plan.json").read_text())["cases"][key]
            self.assertEqual(case["end"], "512M")
            args = json.loads((folder / "argv.json").read_text())
            self.assertEqual(args[args.index("-e") + 1], "512M")
            # Equivalent spellings in the container and on the host must produce the same plan.
            os.environ["FLAGCX_CI_HETERO_SENDRECV_MAX_BYTES"] = "512m"
            self.assertEqual(results.validate("cuda"), 0)
            for rank in range(4):
                lines = (folder / f"rank-{rank}.jsonl").read_text().splitlines()
                self.assertEqual({json.loads(line)["bytes"] for line in lines}, {128 << 20, 256 << 20, 512 << 20})
            report = folder / "rank-3.jsonl"
            rows = [json.loads(line) for line in report.read_text().splitlines()]
            for malformed in ([row for row in rows if row["bytes"] != (512 << 20)],
                              rows + [dict(rows[-1], bytes=1 << 30)]):
                report.write_text("".join(json.dumps(row) + "\n" for row in malformed))
                self.assertEqual(results.validate("cuda"), 1)
                errors = json.loads((base / "summary.json").read_text())["errors"]
                self.assertIn(f"{key}: rank 3 incomplete or duplicate measurements", errors[0])

    def test_forced_net_rejects_substitution_and_wrong_settings(self):
        with planned_driver("ascend") as (_, base, cmd):
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            cases = json.loads((base / "plan.json").read_text())["cases"]
            plan_id = plan.load_verified_plan("ascend")["plan_id"]
            forced = base / "unirunner/forced-net"
            files = list(forced.glob("*/rank-*.jsonl"))
            self.assertEqual(len(files), 28)
            originals = {f: f.read_text() for f in files}
            for f in files:
                shutil.copyfile(base / "unirunner/default" / f.relative_to(forced), f)
            self.assertEqual(results.validate("ascend"), 1)
            for f in files:
                f.write_text(originals[f])

            key = "unirunner/forced-net/alltoall"
            path = base / key / "rank-0.jsonl"
            lines = originals[path].splitlines()
            first = json.loads(lines[0])
            for bad in ({"p2p_disabled": False}, {"cluster_split": None}, {"use_hetero_comm": 0},
                        {"configured_runner": "HYBRID"}, {"transport": {"expected": "NET"}}):
                row = dict(first, **bad)
                path.write_text("\n".join([json.dumps(row)] + lines[1:]))
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    perf_evidence.samples(path.parent, cases[key], plan.Invocation("ascend", key, plan_id))
            path.write_text(originals[path])
            self.assertEqual(results.validate("ascend"), 0)

    def test_killed_supervisor_rejects_complete_rank_reports_and_stops_platform(self):
        with planned_driver("enflame") as (root, base, cmd):
            (root / "sitecustomize.py").write_text(TIMER_EXIT_HOOK + """
def before_exit():
    if "/allgather/" in sys.argv[8]:
        os.kill(os.getpid(), signal.SIGKILL)
""")
            env = dict(os.environ, PYTHONPATH=str(root) + os.pathsep + os.getenv("PYTHONPATH", ""))
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 125, proc.stderr)
            self.assertIn("watchdog completion unconfirmed", proc.stderr)
            self.assertEqual(len(list(base.rglob("launch.json"))), 1)
            folder = base / "homo/default/allgather"
            self.assertEqual(len(list(folder.glob("rank-*.jsonl"))), 4)
            self.assertEqual(next(folder.glob("*/watchdog-attempt-1.log")).read_bytes(), b"")
            self.assertEqual(json.loads((folder / "result.json").read_text())["status"], "FAIL")
            self.assertEqual(results.validate("enflame"), 1)
            summary = json.loads((base / "summary.json").read_text())
            self.assertGreaterEqual(summary["groups"]["homo/default"]["failed"], 1)

    def test_oversized_integer_metrics_are_invalid(self):
        row = dict(bytes=10**9, elapsed=1, alg_bw=1, bus_bw=1)
        self.assertTrue(perf_evidence.valid_metrics(row, "broadcast"))
        for field in ("elapsed", "alg_bw", "bus_bw"):
            with self.subTest(field=field):
                self.assertFalse(perf_evidence.valid_metrics({**row, field: 10**400}, "broadcast"))

    def test_oversized_metrics_preserve_later_operations_and_failure_summary(self):
        with planned_driver("enflame") as (root, base, cmd):
            binary = root / "perf_allgather"
            binary.write_text(binary.read_text().replace("elapsed=1,", "elapsed=10**400,"))
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1, proc.stderr)
            group = base / "homo/default"
            failed = json.loads((group / "allgather/result.json").read_text())
            self.assertEqual(failed["status"], "FAIL")
            self.assertIn("invalid rank 0 sample", failed["reason"])
            self.assertEqual(json.loads((group / "sendrecv/result.json").read_text())["status"], "PASS")

            # Damage a previously passing report before the independent final check.
            path = group / "sendrecv/rank-0.jsonl"
            rows = path.read_text().splitlines()
            rows[0] = json.dumps({**json.loads(rows[0]), "bus_bw": 10**400})
            path.write_text("\n".join(rows))
            self.assertEqual(results.validate("enflame"), 1)
            summary = json.loads((base / "summary.json").read_text())
            self.assertEqual(summary["status"], "FAIL")
            self.assertEqual(summary["groups"]["homo/default"]["failed"], 2)

    def test_full_mode_driver_and_corrupted_evidence(self):
        with planned_driver("metax", FLAGCX_CI_PERF_TIMEOUT="20m", FLAGCX_CI_MPI_KILL_AFTER="10s",
                            FLAGCX_CI_PERF_MODE_BUDGET="10m") as (root, base, cmd):
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertEqual(results.validate("metax"), 0)
            self.assertEqual(json.loads((base / "summary.json").read_text())["status"], "PARTIAL")
            record = json.loads((base / "homo/default/sendrecv/result.json").read_text())
            self.assertEqual(record["timeout_source"], "mode")
            self.assertEqual(record["configured_timeout"], "20m")
            self.assertEqual(record["kill_after"], "10s")
            pending = base / "homo/default/sendrecv/launch.pending"
            pending.touch()
            self.assertEqual(results.validate("metax"), 1)
            self.assertIn("pre-launch evidence", (base / "summary.json").read_text())
            pending.unlink()
            # All operations can be complete when a mode times out publishing its summary.
            marker = base / "mode-timeouts.log"
            marker.write_text("[PERF TIMEOUT] homo/default")
            self.assertEqual(results.validate("metax"), 1)
            self.assertIn("homo/default", json.loads((base / "summary.json").read_text())["errors"][0])
            marker.unlink()
            marker = base / "cleanup-failed"
            marker.write_text("unirunner/default")
            self.assertEqual(results.validate("metax"), 1)
            self.assertIn("cleanup unconfirmed", json.loads((base / "summary.json").read_text())["errors"][0])
            marker.unlink()
            for stage in ("perf", "container"):
                outer = Path(os.environ["FLAGCX_CI_LOG_DIR"]) / f"metax_{stage}.ABCDEF"
                outer.mkdir()
                for name in ("cleanup-failed", "timeout-expired-1.log"):
                    (outer / name).touch()
                    self.assertEqual(results.validate("metax"), 1)
                    self.assertEqual(json.loads((base / "summary.json").read_text())["status"], "FAIL")
                    (outer / name).unlink()
                # This is a direct run. Remove the simulated host layout too.
                outer.rmdir()
            with patch.dict(os.environ, FLAGCX_CI_PERF_RUN_OUTCOME="failure"):
                self.assertEqual(results.validate("metax"), 1)
            for field in ("watchdog_scope", "budget_checked_at", "truncated_rank_reports"):
                with self.assertRaisesRegex(ValueError, field):
                    results.validate_pass_record(dict(record, **{field: None}), {"runner": record["configured_runner"]})
            self.assertEqual(results.validate("metax"), 0)
            # The gate reads the plan again after all launches have finished.
            plan_path = base / "plan.json"
            saved = plan_path.read_bytes()
            plan_id = json.loads(saved)["plan_id"]
            changed = json.loads(saved)
            changed["cases"]["hybrid/default/sendrecv"]["runner"] = "HOST"
            plan.write_json(plan_path, changed)
            evidence = {p: p.read_bytes() for p in base.rglob("result.json")}
            self.assertEqual(results.validate("metax"), 1)
            self.assertEqual({p: p.read_bytes() for p in base.rglob("result.json")}, evidence)
            plan_path.write_bytes(saved)
            argv = base / "homo/default/sendrecv/argv.json"
            original = argv.read_text()
            argv.write_text(original.replace("FLAGCX_CI_EXPECT_ASYNC_POLICY=required",
                                             "FLAGCX_CI_EXPECT_ASYNC_POLICY=allow_not_supported"))
            self.assertEqual(results.validate("metax"), 1)
            argv.write_text(original)
            with patch.dict(os.environ, FLAGCX_CI_REQUESTED_REF="b" * 40,
                            FLAGCX_CI_CHECKOUT_SHA="b" * 40):
                self.assertEqual(results.validate("metax"), 1)
            for op, changes in (
                    ("allreduce", {"input_bytes": 0, "output_bytes": 0, "count": 0}),
                    ("allreduce", {"runner": "HYBRID"}), ("allreduce", {"iterations": 19}),
                    ("allreduce", {"use_hetero_comm": 1}), ("allreduce", {"cluster_split": 4}),
                    ("allreduce", {"red_op": "max"}), ("allgather", {"red_op": "sum"}),
                    ("sendrecv", {"peer": 0}), ("sendrecv", {"dtype": "uint8"}),
                    ("alltoallv", {"sendcounts": [0, 1 << 24, 0, 0]}),
                    ("alltoallv", {"recvcounts": [1 << 24, False, 0, 0]}),
                    ("alltoallv", {"sdispls": [0, 0, 0, 0]}), ("alltoallv", {"rdispls": []}),
                    ("alltoallv", {"input_bytes": 1 << 27}), ("alltoall", {"count": 1}),
                    ("gather", {"root": 2}), ("scatter", {"input_bytes": 1 << 27}),
                    ("sendrecv", {"output_bytes": 1 << 27}), ("reduce", {"device_valid": False}),
                    ("allreduce", {"device": 0}), ("allreduce", {"device": 4}),
                    ("allreduce", {"async_query_result": 2}), ("allreduce", {"async_error": 6}),
                    ("sendrecv", {"async_error": False}), ("allgather", {"async_check": "NOT_SUPPORTED"}),
                    ("broadcast", {"elapsed": 0}), ("allgather", {"alg_bw": float("nan")}),
                    ("allreduce", {"bus_bw": float("inf")}), ("reduce", {"alg_bw": 9}),
                    ("reducescatter", {"bus_bw": 9})):
                key = "hybrid/default/" + op
                path = base / key / "rank-2.jsonl"
                original = path.read_text()
                rows = original.splitlines()
                rows[0] = json.dumps({**json.loads(rows[0]), **changes})
                path.write_text("\n".join(rows))
                with self.subTest(op=op, changes=changes), self.assertRaises(ValueError):
                    perf_evidence.samples(path.parent, plan.inventory("metax", config("metax"))[key],
                                    plan.Invocation("metax", key, plan_id))
                path.write_text(original)
            target = base / "hybrid/default/sendrecv/rank-2.jsonl"
            original = target.read_text()
            for bad in (original.replace("HYBRID", "UNI"), original + original, "",
                        original.replace('"verified": true', '"verified": false'),
                        "\n".join(row for row in original.splitlines() if '"recv"' not in row)):
                target.write_text(bad)
                self.assertEqual(results.validate("metax"), 1)
            target.unlink()
            self.assertEqual(results.validate("metax"), 1)
            os.environ.update(FLAGCX_CI_LOG_DIR=str(root / "negative"), FAIL_KEY="homo/default/allgather")
            plan.initialize("metax")
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 7, proc.stderr)
            self.assertIn("unirunner/default/sendrecv", proc.stdout)
            self.assertEqual(results.validate("metax"), 1)


if __name__ == "__main__":
    unittest.main()
