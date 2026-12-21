"""Host-only regular perf planning, dispatch evidence and completion tests."""
from collections import Counter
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

import yaml

if __package__:
    from .test_iluvatar_runner_ci import timeout_wrapper_unsupported
else:
    from test_iluvatar_runner_ci import timeout_wrapper_unsupported

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github/scripts/ci"
PLAN_ID = "a" * 64
TRANSPORT_OVERRIDES = {
    "FLAGCX_DEVICE_ADAPTOR_PLUGIN": "unused-device.so",
    "FLAGCX_CCL_ADAPTOR_PLUGIN": "unused-ccl.so",
    "FLAGCX_NET_ADAPTOR_PLUGIN": "unused-net.so",
    "FLAGCX_PXN_DISABLE": "0",
    "FLAGCX_TOPO_DETECTION_DISABLE": "1",
    "FLAGCX_TOPO_FILE": "/tmp/foreign-topology.xml",
    "FLAGCX_INTERSERVER_ROUTE_FILE": "/tmp/foreign-routes.xml",
    "FLAGCX_NET_CHUNK_SIZE": "8388608",
    "FLAGCX_NET_BUFFER_SIZE": "16777216",
    "FLAGCX_P2P_CHUNK_SIZE": "8388608",
    "FLAGCX_P2P_BUFFER_SIZE": "16777216",
    "FLAGCX_RUNTIME_PROXY": "1",
    "FLAGCX_IB_QPS_PER_CONNECTION": "2",
    "FLAGCX_IB_SPLIT_DATA_ON_QPS": "1",
    "FLAGCX_GDR_READ_REQUIRES_FLUSH": "1",
    "FLAGCX_GDR_WRITE_REQUIRES_FLUSH": "0",
    "FLAGCX_GDR_FLUSH_DISABLE": "1",
    "FLAGCX_P2P_SCHEDULE_DISABLE": "1",
    "FLAGCX_IBUC_SPLIT_DATA_ON_QPS": "1",
}
sys.path.insert(0, str(CI))
import perf_plan as plan
import check_perf_results as results
import ignore_test
import run_perf
import run_perf_rank
sys.path.pop(0)


def config(platform):
    return yaml.safe_load((ROOT / f".github/configs/{platform}.yml").read_text()).get("ignore_test", {})


def build_report_writer(folder, operation):
    if not shutil.which("c++"):
        raise unittest.SkipTest("requires a C++ compiler")
    binary = folder / ("perf_" + operation)
    subprocess.run(["c++", "-std=c++11", f'-DFIXTURE_OPERATION="{operation}"',
                    "-I", str(ROOT / "test/include"),
                    str(Path(__file__).with_name("perf_report_fixture.cpp")), "-o", str(binary)], check=True)
    return binary


class PerfModesTest(unittest.TestCase):
    def setUp(self):
        # Simulate a PR head that differs from the event commit.
        environment = patch.dict(os.environ, GITHUB_ACTIONS="true", GITHUB_SHA="e" * 40,
                                 FLAGCX_CI_RUNNER_IP="192.0.2.4",
                                 FLAGCX_CI_REQUESTED_REF="a" * 40, FLAGCX_CI_CHECKOUT_SHA="a" * 40)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("FLAGCX_CI_HETERO_SENDRECV_MAX_BYTES", None)

    def test_matrix_and_workflow(self):
        registry = yaml.safe_load((ROOT / ".github/configs/platforms.yml").read_text())
        self.assertEqual(set(plan.PLATFORMS), set(registry["platforms"]))
        jobs = yaml.safe_load((ROOT / ".github/workflows/test.yml").read_text())["jobs"]
        needs = set(jobs["perf_complete"]["needs"])
        self.assertEqual(needs, {j for j in jobs if j.startswith("perf-test-")} |
                         {"load-hardware-container-configs"})
        self.assertEqual(len(needs), 15)
        totals = Counter()
        for platform in plan.PLATFORMS:
            with self.subTest(platform=platform):
                name = "perf-test-" + platform
                self.assertIn(name, needs)
                self.assertEqual("perf-test-experimental-" + platform in needs,
                                 platform in plan.EXPERIMENTAL)
                self.assertIn("run_perf_modes.sh", (CI / f"run_{platform}_workload.sh").read_text())
                job = jobs[name]
                steps = job["steps"]
                capture = next(i for i, step in enumerate(steps) if step.get("name") == "Record perf checkout")
                self.assertEqual(steps[capture - 1]["uses"], "actions/checkout@v7")
                git = 'git -c "safe.directory=$GITHUB_WORKSPACE"'
                self.assertIn(f"{git} rev-parse --verify HEAD", steps[capture]["run"])
                self.assertEqual(job["timeout-minutes"], 165 if platform in plan.EXTRAS else 140)
                check = next(s for s in job["steps"] if s.get("id") == "perf_check")
                self.assertIn('check_perf_results.py "$FLAGCX_CI_PLATFORM"', check["run"])
                self.assertEqual(job["env"]["FLAGCX_CI_PLATFORM"], platform)
                self.assertEqual(job["env"]["FLAGCX_CI_IGNORE_TEST"],
                                 "${{ needs.load-hardware-container-configs.outputs.%s_ignore_test }}" % platform)
                self.assertEqual(steps[capture - 1]["id"], "checkout")
                self.assertEqual(steps[capture]["id"], "revision")
                run = next(s for s in steps if s.get("id") == "perf_run")
                self.assertLess(capture, steps.index(run))
                self.assertLess(steps.index(run), steps.index(check))
                self.assertEqual(check["if"], "always() && steps.checkout.outcome == 'success' "
                                             "&& steps.revision.outcome == 'success'")
                for name in ("runner_ip", "ip_source"):
                    self.assertEqual(check["env"]["FLAGCX_CI_" + name.upper()],
                                     "${{ steps.perf_run.outputs." + name + " }}")
                upload = next(s for s in steps if s.get("uses", "").startswith("actions/upload-artifact"))
                self.assertEqual(upload["if"], "always()")
                artifact = upload["with"]["name"].replace("${{ env.FLAGCX_CI_PLATFORM }}", platform)
                self.assertEqual(artifact, "attempts-perf-test-" + platform + "-${{ github.run_attempt }}")
                cases = plan.inventory(platform, config(platform))
                self.assertEqual(len(cases), {"ascend": 34, "kunlunxin": 29}.get(platform, 27))
                for mode, n in (("homo", 10), ("hybrid", 10), ("unirunner", 7)):
                    self.assertEqual(sum(k.startswith(mode + "/default/") for k in cases), n)
                for key, case in cases.items():
                    mode, variant, op = key.split("/")
                    if mode == "unirunner":
                        self.assertNotIn(op, ("allreduce", "reducescatter", "reduce"))
                    if variant == "default":
                        totals[(case["exclusion"] or {}).get("status", mode)] += 1
                    elif not case["exclusion"]:
                        totals["extra"] += 1
                    if platform in ("kunlunxin", "enflame") and mode != "homo":
                        self.assertEqual(case["exclusion"]["status"], "BLOCKED")
                    if platform == "metax" and op in ("allreduce", "reducescatter"):
                        self.assertEqual(bool(case["exclusion"]), mode == "homo")

        self.assertEqual(totals, {"homo": 85, "hybrid": 67, "unirunner": 49, "extra": 9,
                                  "BLOCKED": 34, "TEMP_SKIP": 7, "UNSUPPORTED": 1})

    def test_revision_step_rejects_stale_or_invalid_head(self):
        jobs = yaml.safe_load((ROOT / ".github/workflows/test.yml").read_text())["jobs"]
        for platform in ("cuda", "enflame"):
            steps = jobs["perf-test-" + platform]["steps"]
            script = next(s["run"] for s in steps if s.get("id") == "revision")
            for actual, requested, ok in (("a" * 40, "a" * 40, True), ("b" * 40, "a" * 40, False),
                                          ("short", "short", False), ("", "a" * 40, False)):
                with self.subTest(platform=platform, actual=actual), tempfile.TemporaryDirectory() as tmp:
                    output = Path(tmp) / "env"
                    env = dict(os.environ, GITHUB_ENV=str(output), FLAGCX_CI_REQUESTED_REF=requested, HEAD_SHA=actual)
                    proc = subprocess.run(["bash", "-ec", 'git() { echo "$HEAD_SHA"; }\n' + script],
                                          env=env, capture_output=True, text=True)
                    self.assertEqual(proc.returncode == 0, ok, proc.stderr)
                    self.assertEqual(output.exists(), ok)
                    if ok:
                        self.assertEqual(output.read_text().strip(), "FLAGCX_CI_CHECKOUT_SHA=" + actual)

    def test_standalone_perf_uses_explicit_platform(self):
        for platform, required in (("enflame", 8), ("kunlunxin", 11)):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as tmp:
                env = dict(PATH=os.environ["PATH"], FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_RUNNER_IP="192.0.2.4")
                subprocess.run([sys.executable, "-B", str(CI / "perf_plan.py"), platform],
                               env=env, check=True, capture_output=True)
                base = Path(tmp) / "perf" / platform
                cases = json.loads((base / "plan.json").read_text())["cases"]
                self.assertEqual(cases, plan.inventory(platform, config(platform)))
                self.assertEqual(sum(not c["exclusion"] for c in cases.values()), required)
                # A conflicting environment must still validate the same plan.
                # No runs exist, so the gate should report incomplete execution.
                env.update(FLAGCX_CI_PLATFORM="cuda", FLAGCX_ADAPTOR="nvidia")
                validator = subprocess.run([sys.executable, "-B", str(CI / "check_perf_results.py"), platform],
                                           env=env, text=True, capture_output=True)
                self.assertEqual(validator.returncode, 1, validator.stderr)
                summary = json.loads((base / "summary.json").read_text())
                self.assertEqual(sum(group["required"] for group in summary["groups"].values()), required)
                self.assertEqual(summary["status"], "FAIL")

    def test_platform_config_priority_and_missing_yaml(self):
        with patch.dict(os.environ, {"FLAGCX_ADAPTOR": "klx"}, clear=True):
            self.assertEqual(ignore_test.config(), config("kunlunxin"))
            os.environ["FLAGCX_CI_PLATFORM"] = "enflame"
            self.assertEqual(ignore_test.config(), config("enflame"))
            self.assertEqual(ignore_test.config("kunlunxin"), config("kunlunxin"))
            with tempfile.TemporaryDirectory() as tmp:
                os.environ["FLAGCX_CI_CONFIG_DIR"] = tmp
                self.assertEqual(ignore_test.config(), {})
                with self.assertRaisesRegex(FileNotFoundError, "enflame.yml"):
                    ignore_test.config("enflame")
                os.environ["FLAGCX_CI_IGNORE_TEST"] = "{}"
                self.assertEqual(ignore_test.config("enflame"), {})
                os.environ["FLAGCX_CI_IGNORE_TEST"] = "{"
                with self.assertRaisesRegex(SystemExit, "Invalid FLAGCX_CI_IGNORE_TEST"):
                    ignore_test.config("enflame")

    def test_kunlunxin_no_mpi_for_unsupported_completion(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, FLAGCX_CI_PLATFORM="kunlunxin", FLAGCX_CI_LOG_DIR=tmp,
                FLAGCX_CI_IGNORE_TEST=json.dumps(config("kunlunxin"))), \
                patch.object(run_perf, "Popen") as launch, contextlib.redirect_stdout(io.StringIO()):
            plan.initialize("kunlunxin")
            base = plan.directory("kunlunxin")
            cases = json.loads((base / "plan.json").read_text())["cases"]
            self.assertEqual(sum(not c["exclusion"] for c in cases.values()), 11)
            for op in plan.OPERATIONS["homo"]:
                (Path(tmp) / ("perf_" + op)).touch(mode=0o755)
            for mode, count in (("hybrid", 10), ("unirunner", 7)):
                self.assertEqual(run_perf.run("kunlunxin", mode, "default", Path(tmp)), 0)
                reports = list((base / mode).rglob("result.json"))
                self.assertEqual(len(reports), count)
                for path in reports:
                    result = json.loads(path.read_text())
                    self.assertEqual(result["status"], "BLOCKED")
                    self.assertIn("cudaLaunchHostFunc", result["reason"])
            launch.assert_not_called()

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

    def test_ci_uses_checkout_instead_of_event_sha(self):
        provenance = plan.revision()
        self.assertEqual(provenance["checkout_sha"], "a" * 40)
        self.assertEqual(provenance["event_sha"], "e" * 40)
        for values in (dict(FLAGCX_CI_CHECKOUT_SHA="b" * 40), dict(FLAGCX_CI_CHECKOUT_SHA=""),
                       dict(FLAGCX_CI_REQUESTED_REF=""), dict(FLAGCX_CI_CHECKOUT_SHA="a",
                                                              FLAGCX_CI_REQUESTED_REF="a")):
            with patch.dict(os.environ, values), self.assertRaises(ValueError):
                plan.revision()

    def test_removed_exclusion_stops_all_modes_before_mpi(self):
        for platform, key, status in (
                ("enflame", "hybrid/default/sendrecv", "BLOCKED"),
                ("kunlunxin", "hybrid/default/sendrecv", "BLOCKED"),
                ("kunlunxin", "homo/default/gather", "UNSUPPORTED"),
                ("enflame", "homo/default/scatter", "TEMP_SKIP")):
            with self.subTest(platform=platform, key=key), tempfile.TemporaryDirectory() as tmp, \
                    patch.dict(os.environ, FLAGCX_CI_PLATFORM=platform, FLAGCX_CI_LOG_DIR=tmp,
                               FLAGCX_CI_RUNNER_IP="192.0.2.4", FLAGCX_CI_MPI_TIMEOUT="15m",
                               FLAGCX_CI_MODE_DEADLINE="9999999999",
                               FLAGCX_CI_IGNORE_TEST=json.dumps(config(platform))):
                plan.initialize(platform)
                base = plan.directory(platform)
                path = base / "plan.json"
                altered = json.loads(path.read_text())
                case = altered["cases"][key]
                self.assertEqual(case["exclusion"]["status"], status)
                case["exclusion"] = None
                plan.write_json(path, altered)
                for op in plan.OPERATIONS["homo"]:
                    (Path(tmp) / ("perf_" + op)).touch(mode=0o755)
                errors = io.StringIO()
                with patch.object(run_perf, "Popen") as launch, contextlib.redirect_stderr(errors):
                    self.assertEqual(run_perf.run(platform, key.split("/")[0], "default", Path(tmp)), os.EX_CONFIG)
                    launch.assert_not_called()
                self.assertIn(f"{key}.exclusion", errors.getvalue())
                self.assertIn(status, errors.getvalue())
                self.assertEqual(list(base.iterdir()), [path])

    def test_driver_uses_plan_groups_and_resets_each_budget(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("perf_plan.py", "run_perf_modes.sh", "perf_execution.py", "ignore_test.py", "timeouts.sh"):
                shutil.copy(CI / name, root)
            # Advance a deterministic clock after each mode.
            with (root / "timeouts.sh").open("a") as f:
                f.write('\nflagcx_ci_now() { cat clock; }\n')
            (root / "run_perf.py").write_text("""import os, sys
from pathlib import Path
assert sys.stdin.read() == "", "mode inherited the remaining perf groups"
clock = Path("clock")
print(*sys.argv[1:3], os.environ["FLAGCX_CI_MPI_TIMEOUT"], os.environ["FLAGCX_CI_MODE_DEADLINE"])
clock.write_text(str(int(clock.read_text()) + 1))
""")
            for platform in ("cuda", "ascend", "kunlunxin", "invalid"):
                (root / "clock").write_text("100")
                env = dict(os.environ, FLAGCX_CI_PLATFORM=platform, FLAGCX_CI_PERF_TIMEOUT="7s",
                           FLAGCX_CI_PERF_MODE_BUDGET="10s", FLAGCX_CI_MODE_DEADLINE="")
                proc = subprocess.run(["bash", "run_perf_modes.sh", tmp], cwd=root, env=env,
                                      capture_output=True, text=True)
                if platform == "invalid":
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertEqual(proc.stdout, "")
                    continue
                self.assertEqual(proc.returncode, 0, proc.stderr)
                groups = dict.fromkeys(key.rsplit("/", 1)[0] for key in plan.inventory(platform, config(platform)))
                self.assertEqual(proc.stdout.splitlines(), [
                    f"{group.replace('/', ' ')} 7s {110+i}.000000" for i, group in enumerate(groups)])

    def test_invalid_later_mode_prevents_first_launch_and_stops_driver(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, FLAGCX_CI_PLATFORM="enflame", FLAGCX_CI_LOG_DIR=tmp,
                FLAGCX_CI_IGNORE_TEST=json.dumps(config("enflame")), FLAGCX_CI_RUNNER_IP="192.0.2.4"):
            plan.initialize("enflame")
            base = plan.directory("enflame")
            path = base / "plan.json"
            data = json.loads(path.read_text())
            key = "unirunner/default/sendrecv"
            data["cases"][key]["exclusion"]["reason"] = "changed"
            plan.write_json(path, data)
            proc = subprocess.run(["bash", str(CI / "run_perf_modes.sh"), tmp],
                                  text=True, capture_output=True, check=False)
            self.assertEqual(proc.returncode, os.EX_CONFIG, proc.stderr)
            self.assertEqual(proc.stderr.count("[PERF PLAN ERROR]"), 1)
            self.assertIn(f"{key}.exclusion.reason", proc.stderr)
            self.assertEqual(list(base.iterdir()), [path])

    def test_broken_local_yaml_stops_driver_and_preserves_evidence(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, FLAGCX_CI_PLATFORM="cuda", FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_CONFIG_DIR=tmp,
                GITHUB_STEP_SUMMARY=str(Path(tmp) / "step.md"), GITHUB_OUTPUT=""):
            os.environ.pop("FLAGCX_CI_IGNORE_TEST", None)
            path = Path(tmp) / "cuda.yml"
            path.write_text("ignore_test: {}\n")
            plan.initialize("cuda")
            base = plan.directory("cuda")
            (base / "existing.log").write_text("keep")
            before = {p.name: p.read_bytes() for p in base.iterdir()}
            for invalid in ("ignore_test: [", "", "[]", "ignore_test: []"):
                with self.subTest(invalid=invalid):
                    path.write_text(invalid)
                    proc = subprocess.run(["bash", str(CI / "run_perf_modes.sh"), tmp],
                                          text=True, capture_output=True, timeout=15)
                    self.assertEqual(proc.returncode, os.EX_CONFIG, proc.stderr)
                    self.assertEqual(proc.stderr.count("[PERF PLAN ERROR]"), 1)
                    self.assertIn(str(path), proc.stderr)
                    summary = Path(tmp) / "step.md"
                    summary.write_text("")
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(results.validate("cuda"), 1)
                    self.assertIn("FAIL", summary.read_text())
                    self.assertIn(str(path), summary.read_text())
                    self.assertEqual({p.name: p.read_bytes() for p in base.iterdir()}, before)

    def test_local_yaml_ruby_fallback_rejects_invalid_policy(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, FLAGCX_CI_CONFIG_DIR=tmp, FLAGCX_CI_LOG_DIR=tmp):
            os.environ.pop("FLAGCX_CI_IGNORE_TEST", None)
            path = Path(tmp) / "cuda.yml"
            path.write_text("ignore_test: {}\n")
            plan.initialize("cuda")
            with patch.dict(sys.modules, yaml=None):
                with patch.object(subprocess, "check_output", side_effect=subprocess.CalledProcessError(1, "ruby")):
                    with self.assertRaisesRegex(ValueError, "cuda.yml"):
                        plan.load_verified_plan("cuda")
                if shutil.which("ruby"):
                    self.assertEqual(ignore_test.config("cuda"), {})
                    for invalid in ("ignore_test: [", "", "[]"):
                        path.write_text(invalid)
                        with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "cuda.yml"):
                            plan.load_verified_plan("cuda")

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
                        patch.object(results, "recover_result") as recover, patch.object(results, "write_json") as write:
                    self.assertEqual(run_perf.run("cuda", "hybrid", "default", Path(tmp)), os.EX_CONFIG)
                    launch.assert_not_called()
                    self.assertEqual(results.validate("cuda"), 1)
                    recover.assert_not_called()
                    write.assert_not_called()
                    self.assertEqual(snapshot(), before)
            self.assertFalse((Path(tmp) / "outputs").exists())
            self.assertIn("FAIL", (Path(tmp) / "step.md").read_text())

    def test_rejected_host_cannot_be_recovered_without_step_output(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, FLAGCX_CI_IGNORE_TEST="{}", FLAGCX_CI_LOG_DIR=tmp,
                RUNNER_NAME="192.0.2.5", GITHUB_STEP_SUMMARY="", GITHUB_OUTPUT=""), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            plan.initialize("cuda")
            base = plan.directory("cuda")
            path = base / "plan.json"
            plan.write_json(path, dict(json.loads(path.read_text()), runner_ip="192.0.2.5"))
            original = path.read_bytes()
            with patch.object(run_perf, "Popen") as launch:
                self.assertEqual(run_perf.run("cuda", "homo", "default", Path(tmp)), os.EX_CONFIG)
                launch.assert_not_called()
            # The next Actions step has neither the workload environment nor a
            # trustworthy address from the plan or the current network namespace.
            del os.environ["FLAGCX_CI_RUNNER_IP"]
            for ip in (None, "", "unknown", "127.0.0.1"):
                if ip is not None:
                    os.environ["FLAGCX_CI_RUNNER_IP"] = ip
                with self.subTest(ip=ip), patch.object(results, "recover_result") as recover, \
                        patch.object(results, "write_json") as write:
                    self.assertEqual(results.validate("cuda"), 1)
                    recover.assert_not_called()
                    write.assert_not_called()
                    self.assertEqual(list(base.iterdir()), [path])
                    self.assertEqual(path.read_bytes(), original)
                    with self.assertRaisesRegex(ValueError, "expected runner_ip"):
                        plan.initialize("ppu")
                    self.assertFalse(plan.directory("ppu").exists())

    def test_local_bad_ip_can_retry_in_same_log_root(self):
        for platform, settings in (("cuda", {"FLAGCX_CI_RUNNER_IP": "127.0.0.1"}),
                                   ("cuda", {}), ("enflame", {}),
                                   ("enflame", {"FLAGCX_CI_MAPPED_IP": "bad", "RUNNER_NAME": "192.0.2.3"})):
            with self.subTest(platform=platform, settings=settings), tempfile.TemporaryDirectory() as tmp, \
                    patch.dict(os.environ, settings, clear=True, FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_IGNORE_TEST="{}"), \
                    patch.object(plan.socket, "socket", side_effect=OSError):
                with self.assertRaisesRegex(ValueError, "Cannot resolve perf runner IP"):
                    plan.initialize(platform)
                self.assertFalse(plan.directory(platform).exists())
                os.environ["FLAGCX_CI_RUNNER_IP"] = "192.0.2.4"
                plan.initialize(platform)
                self.assertEqual(plan.load_verified_plan(platform)["runner_ip"], "192.0.2.4")
                with self.assertRaises(FileExistsError):
                    plan.initialize(platform)

    def test_local_perf_log_creation_failure_stops_before_planning(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts = Path(tmp) / ".github/scripts/ci"
            scripts.mkdir(parents=True)
            shutil.copy(CI / "timeouts.sh", scripts)
            (scripts / "perf_plan.py").write_text("from pathlib import Path\nPath('planned').touch()\n")
            mktemp = Path(tmp) / "mktemp"
            mktemp.write_text("#!/bin/sh\nexit 17\n")
            mktemp.chmod(0o755)
            env = dict(os.environ, GITHUB_WORKSPACE=tmp, PATH=tmp + os.pathsep + os.environ["PATH"])
            env.pop("FLAGCX_CI_LOG_DIR", None)
            proc = subprocess.run(["bash", str(CI / "run_hardware_workload.sh"), "cuda", "perf", "", ""],
                                  env=env, cwd=tmp, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 17, proc.stderr)
            self.assertFalse((Path(tmp) / "planned").exists())

    def test_job_container_publishes_ip_before_workload_failure(self):
        for platform, name, mapped, source in (("kunlunxin", "192.0.2.7", "", "runner-name"),
                                                ("enflame", "worker", "192.0.2.8", "runner-map"),
                                                ("enflame", "worker", "", None)):
            with self.subTest(platform=platform, source=source), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "output"
                env = dict(os.environ, GITHUB_OUTPUT=str(output), GITHUB_WORKSPACE=tmp,
                           FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_RUNNER_IP="", RUNNER_NAME=name,
                           FLAGCX_CI_MAPPED_IP=mapped, FLAGCX_CI_IGNORE_TEST=json.dumps(config(platform)))
                # Stop at the outer watchdog, without invoking a hardware handler.
                scripts = Path(tmp) / ".github/scripts/ci"
                shutil.copytree(CI, scripts)
                (scripts / "run_with_timeout.sh").write_text("exit 19\n")
                proc = subprocess.run(["bash", str(scripts / "run_hardware_workload.sh"), platform,
                                       "perf", "", ""], env=env, capture_output=True, text=True)
                path = Path(tmp) / "perf" / platform / "plan.json"
                if not source:
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertFalse(output.exists())
                    self.assertFalse(path.exists())
                    continue
                self.assertEqual(proc.returncode, 19, proc.stderr)
                values = dict(line.split("=", 1) for line in output.read_text().splitlines())
                self.assertEqual(values, dict(runner_ip=mapped or name, ip_source=source))
                with patch.dict(os.environ, FLAGCX_CI_LOG_DIR=tmp, RUNNER_NAME="other",
                                FLAGCX_CI_RUNNER_IP=values["runner_ip"], FLAGCX_CI_IP_SOURCE=values["ip_source"]):
                    self.assertEqual(plan.load_verified_plan(platform), json.loads(path.read_text()))
                    os.environ["FLAGCX_CI_IP_SOURCE"] = "other"
                    with self.assertRaisesRegex(ValueError, "ip_source"):
                        plan.load_verified_plan(platform)

    def test_manual_perf_gate_never_falls_back_to_an_earlier_attempt(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            cmd, env = fake_perf_driver(root, "enflame")
            attempts = root / "enflame-perf-attempts"
            marker = attempts / "last-attempt"
            with patch.dict(os.environ, env):
                for number in (1, 2):
                    child = attempts / f"attempt-{number}"
                    child.mkdir(parents=True)
                    if number == 2:
                        self.assertEqual(results.validate("enflame"), 1)  # stale marker
                    marker.write_text(str(number))
                    self.assertEqual(results.validate("enflame"), 1)  # no plan
                    with patch.dict(os.environ, FLAGCX_CI_LOG_DIR=str(child)):
                        plan.initialize("enflame")
                        subprocess.run(cmd, check=True, capture_output=True, text=True)
                    self.assertEqual(results.validate("enflame"), 0)
                    self.assertTrue((child / "perf/enflame/summary.json").exists())
                report = "perf/enflame/homo/default/allgather/rank-0.jsonl"
                (child / report).unlink()
                self.assertEqual(results.validate("enflame"), 1)
                self.assertTrue((attempts / "attempt-1" / report).exists())
                marker.unlink()
                self.assertEqual(results.validate("enflame"), 1)

    def test_manual_perf_recovers_second_container_timeout(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                os.environ, FLAGCX_CI_IGNORE_TEST="{}", FLAGCX_CI_LOG_DIR=tmp,
                GITHUB_STEP_SUMMARY=""), contextlib.redirect_stdout(io.StringIO()):
            attempts = Path(tmp) / "cuda-perf-attempts"
            first, second = attempts / "attempt-1", attempts / "attempt-2"
            first.mkdir(parents=True)
            (attempts / "last-attempt").write_text("2")
            with patch.dict(os.environ, FLAGCX_CI_LOG_DIR=str(second)):
                plan.initialize("cuda")
                metadata = plan.load_verified_plan("cuda")
            key = "homo/default/allgather"
            operation = second / "perf/cuda" / key
            operation.mkdir(parents=True)
            identity = plan.Invocation("cuda", key, metadata["plan_id"])
            plan.write_json(operation / "launch.json", dict(
                identity.record(metadata["cases"][key], metadata["runner_ip"]), launcher_started=True,
                started_at=101, deadlines={"workload": "150", "mode": "1300"}))
            outer = second / "cuda_container.test"
            outer.mkdir()
            (outer / "watchdog-attempt-1.log").write_text("timeout: sending signal TERM")
            (outer / "timeout-expired-1.log").write_text(
                "configured=130m effective=50s source=workload kill_after=30s checked_at=100 workload=150 suite=- mode=-")
            (outer / "attempt-1.log").write_text(
                f"[PERF START] cuda {metadata['runner_ip']} {key} started_at=101 "
                f"plan_id={identity.plan_id} invocation_id={identity.id} expected=HOMO")
            self.assertEqual(results.validate("cuda"), 1)
            result = json.loads((operation / "result.json").read_text())
            self.assertEqual((result["status"], result["watchdog_scope"]), ("TIMEOUT", "container"))
            self.assertFalse(list(first.iterdir()))

    def test_matching_plan_recovers_interrupted_operations(self):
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
            for op, status in (("allreduce", "NOT_RUN"), ("allgather", "FAIL"), ("sendrecv", "TIMEOUT")):
                row = json.loads((group / op / "result.json").read_text())
                self.assertTrue(row["recovered"])
                self.assertEqual(row["status"], status)
            summary = json.loads((base / "summary.json").read_text())
            self.assertEqual(summary["status"], "FAIL")
            self.assertTrue(any("truncated_rank_reports" in error for error in summary["errors"]))
            self.assertTrue(any("timeout_source=invocation watchdog_scope=mpi" in error
                                for error in summary["errors"]))

    def test_sendrecv_size_override(self):
        name = "FLAGCX_CI_HETERO_SENDRECV_MAX_BYTES"
        default = plan.inventory("ascend", config("ascend"))
        for raw, end, last in (("", "1G", 30), ("256m", "256M", 28), ("256M", "256M", 28),
                               ("0.5G", "512M", 29), (".5g", "512M", 29), ("384M", "384M", 28),
                               ("268435456", "256M", 28), ("131072k", "128M", 27),
                               ("128.5 M", "131584K", 27), ("134217729", "134217729", 27)):
            with self.subTest(raw=raw), patch.dict(os.environ, {name: raw}):
                cases = plan.inventory("ascend", config("ascend"))
                for key, case in cases.items():
                    if key in ("unirunner/default/sendrecv", "unirunner/forced-net/sendrecv"):
                        self.assertEqual(case["end"], end)
                        self.assertEqual(case["sizes"], [1 << n for n in range(27, last + 1)])
                        args = plan.benchmark_args(key, case)
                        self.assertEqual(args[args.index("-e") + 1], end)
                    else:
                        self.assertEqual(case, default[key])
        for raw in ("64M", "2G", "-1G", "NaN", "Inf", "256MB", "134217727", "1073741825"):
            with self.subTest(raw=raw), patch.dict(os.environ, {name: raw}), self.assertRaises(ValueError):
                plan.inventory("cuda", {})
        for platform in ("kunlunxin", "enflame"):
            rules = config(platform)
            expected = plan.inventory(platform, rules)
            with patch.dict(os.environ, {name: "invalid"}):
                self.assertEqual(plan.inventory(platform, rules), expected)

    def test_job_container_mounts_match_platform_configs(self):
        for file, jobs in (("test.yml", ("perf-test-enflame", "perf-test-kunlunxin")),
                           ("unit_tests_common.yml", ("unit_test_enflame", "kunlunxin_unit_test"))):
            workflow = yaml.safe_load((ROOT / ".github/workflows" / file).read_text())
            for platform, name in zip(("enflame", "kunlunxin"), jobs):
                platform_config = yaml.safe_load((ROOT / f".github/configs/{platform}.yml").read_text())
                volumes = platform_config.get("job_container_volumes", platform_config["docker_volumes"])
                mounts = workflow["jobs"][name]["container"]["volumes"]
                self.assertEqual(len(mounts), len(volumes))
                for index, mount in enumerate(mounts):
                    self.assertIn(f"container_volumes)[{index}]", mount)

    def test_enflame_git_bootstrap(self):
        commands = []
        for filename, job_name in (("test.yml", "perf-test-enflame"),
                                   ("unit_tests_common.yml", "unit_test_enflame")):
            workflow = yaml.safe_load((ROOT / ".github/workflows" / filename).read_text())
            steps = workflow["jobs"][job_name]["steps"]
            commands.append(next(step["run"] for step in steps if step.get("name", "").startswith("Install Git")))
        self.assertEqual(*commands)
        for version, manager, install, expected in (
                ("2.40.1", None, "unused", 0), ("2.17", "dnf", "2.18", 0),
                (None, "apt-get", "2.41.0", 0), (None, "yum", "2.18", 0),
                (None, None, "unused", 1), (None, "apt-get", "failure", 17),
                ("2.15", "dnf", "2.16", 1)):
            with self.subTest(version=version, manager=manager, install=install), \
                    tempfile.TemporaryDirectory() as tmp:
                git = Path(tmp) / "git"
                if version:
                    git.write_text(f"#!/bin/sh\necho git version {version}\n")
                    git.chmod(0o755)
                if manager:
                    tool = Path(tmp) / manager
                    tool.write_text("""#!/bin/sh
if [ "$1" = update ]; then exit 0; fi
if [ "$INSTALL" = failure ]; then exit 17; fi
printf '#!/bin/sh\necho git version %s\n' "$INSTALL" > "$PATH/git"
"$CHMOD" +x "$PATH/git"
""")
                    tool.chmod(0o755)
                result = subprocess.run([shutil.which("bash"), "-eo", "pipefail", "-c", commands[0]],
                                        env=dict(PATH=tmp, INSTALL=install, CHMOD=shutil.which("chmod")),
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_host_address_and_budget_defaults(self):
        with patch.dict(os.environ, {"RUNNER_NAME": "worker"}, clear=True):
            self.assertEqual(plan.runner_ip("enflame")[0], "unknown")
            with patch.object(plan.socket, "socket") as sock:
                sock.return_value.__enter__.return_value.getsockname.return_value = ("192.0.2.7", 1234)
                self.assertEqual(plan.runner_ip("kunlunxin"), ("192.0.2.7", "host-route"))
                os.environ.update(FLAGCX_CI_RUNNER_IP="192.0.2.7", FLAGCX_CI_IP_SOURCE="host-route")
                sock.reset_mock()
                self.assertEqual(plan.configured_runner_address("kunlunxin"), ("192.0.2.7", "host-route"))
                sock.assert_not_called()
            os.environ["FLAGCX_CI_RUNNER_IP"] = "127.0.0.1"
            self.assertEqual(plan.runner_ip("cuda")[0], "unknown")
            os.environ["FLAGCX_CI_MAPPED_IP"] = "192.0.2.39"
            del os.environ["FLAGCX_CI_RUNNER_IP"]
            self.assertEqual(plan.runner_ip("enflame"), ("192.0.2.39", "runner-map"))
            os.environ["FLAGCX_CI_RUNNER_IP"] = "192.0.2.38"
            self.assertEqual(plan.runner_ip("enflame")[0], "192.0.2.38")
        command = """
source "$1"
for args in 'perf cuda' 'perf enflame' 'perf ascend' 'perf kunlunxin' \
            'unittest cuda' 'perf-test-experimental cuda' 'torch-api cuda'; do
    flagcx_ci_workload_limit $args
done
"""
        env = {k: v for k, v in os.environ.items() if not k.startswith("FLAGCX_CI_")}
        limits = subprocess.check_output(["bash", "-c", command, "bash", str(CI / "timeouts.sh")],
                                         text=True, env=env)
        self.assertEqual(limits.split(), ["130m", "130m", "155m", "155m", "45m", "60m", "60m"])

    def test_invalid_rules(self):
        rule = config("metax")["perf"][0]
        for owner in (None, "", "   ", True, 123, ["team"], {"team": "test"}):
            with self.subTest(owner=owner), self.assertRaisesRegex(ValueError, "owner"):
                plan.inventory("cuda", {"perf": [dict(rule, owner=owner)]})
        for invalid in ([rule, rule], [dict(rule, reason="")], [dict(rule, reason=None)],
                        [dict(rule, evidence=123)], [dict(rule, restore_when=[])], [dict(rule, mode="unirunner")],
                        [dict(rule, operations=["*"])], [dict(rule, expires="2000-01-01")],
                        [dict(rule, operations=["typo"])], {"modes": ["heterogeneous"]}):
            with self.assertRaises(ValueError):
                plan.inventory("cuda", {"perf": invalid})

    def test_rank_env_and_platform_parameters(self):
        polluted = dict(TRANSPORT_OVERRIDES,
                        FLAGCX_CI_PERF_PLAN_ID="stale", FLAGCX_CI_PERF_INVOCATION_ID="bad",
                        FLAGCX_CI_PERF_OPERATION_KEY="wrong", FLAGCX_USE_HOST_COMM="1", FLAGCX_USE_HETERO_COMM="1",
                        FLAGCX_CI_EXPECT_ASYNC_POLICY="allow_not_supported",
                        FLAGCX_CLUSTER_SPLIT_LIST="4", FLAGCX_P2P_DISABLE="1",
                        FLAGCX_CI_PXN_RANKS_PER_NODE="3",
                        FLAGCX_FORCE_NET_SOCKET="1", FLAGCX_IB_DISABLE="1",
                        FLAGCX_UNIRUNNER_ALGO="4", FLAGCX_UNIRUNNER_NSLICES="99",
                        FLAGCX_CI_EXPECT_UNIRUNNER_KERNEL="1", FLAGCX_CI_PERF_VERIFY="0",
                        FLAGCX_VMM_ENABLE="1", FLAGCX_P2P_TRANSPORT="bad", FLAGCX_HOSTID="host1")
        with patch.dict(os.environ, polluted):
            for platform in plan.PLATFORMS:
                for key, case in plan.inventory(platform, config(platform)).items():
                    mode, variant, op = key.split("/")
                    args, env = run_perf.invocation(platform, key, case, Path("/tmp/dir"), Path("binary"), PLAN_ID)
                    self.assertEqual(args[1:4], ["-np", "4", "--allow-run-as-root"])
                    self.assertEqual(env["FLAGCX_CI_PERF_PLAN_ID"], PLAN_ID)
                    self.assertEqual(env["FLAGCX_CI_PERF_OPERATION_KEY"], key)
                    self.assertEqual(env["FLAGCX_CI_PERF_INVOCATION_ID"], plan.Invocation(platform, key, PLAN_ID).id)
                    self.assertEqual(env["FLAGCX_USE_HOST_COMM"], "0")
                    self.assertEqual(env["FLAGCX_USE_HETERO_COMM"], str(int(mode == "unirunner")))
                    self.assertEqual(env.get("FLAGCX_CLUSTER_SPLIT_LIST"), None if mode == "homo" else "2")
                    self.assertEqual(env.get("FLAGCX_MEM_ENABLE"), None if mode == "homo" else "1")
                    self.assertIn("FLAGCX_CI_EXPECT_API_RUNNER=" + case["runner"], args)
                    policy = ("allow_not_supported" if platform == "kunlunxin" and mode == "homo"
                              else "required")
                    self.assertEqual(case["async_check_policy"], policy)
                    self.assertEqual(env["FLAGCX_CI_EXPECT_ASYNC_POLICY"], policy)
                    self.assertIn("FLAGCX_CI_EXPECT_ASYNC_POLICY=" + policy, args)
                    self.assertIn("FLAGCX_CI_PERF_VARIANT=" + variant, args)
                    self.assertEqual(env.get("FLAGCX_CI_EXPECT_PEER_TRANSPORT"),
                                     "NET" if variant == "forced-net" else None)
                    for var in (*TRANSPORT_OVERRIDES, "FLAGCX_UNIRUNNER_ALGO", "FLAGCX_UNIRUNNER_NSLICES",
                                "FLAGCX_HOSTID", "FLAGCX_CI_EXPECT_UNIRUNNER_KERNEL",
                                "FLAGCX_CI_PXN_RANKS_PER_NODE", "FLAGCX_FORCE_NET_SOCKET"):
                        self.assertNotIn(var, env)
                    self.assertEqual(args[args.index("-v") + 1], "1")
                    self.assertEqual(args[args.index("-b") + 1], "1M" if variant == "documented" else "128M")
                    self.assertEqual(args[args.index("-e") + 1], "1G")
                    self.assertEqual("-r" in args, op in plan.ROOTED)
                    self.assertEqual("-o" in args, op in plan.REDUCTIONS)
                    if platform == "iluvatar":
                        self.assertEqual(env["FLAGCX_VMM_ENABLE"], "0")
                    self.assertEqual(env.get("FLAGCX_IB_DISABLE"), "0" if platform == "ppu" else None)
                    self.assertEqual(env.get("FLAGCX_P2P_TRANSPORT"),
                                     "accl" if platform == "ppu" and mode != "homo" else None)
                    self.assertEqual(env.get("FLAGCX_P2P_DISABLE") == "1", variant == "forced-net")
                    self.assertEqual("FLAGCX_CI_ATTEMPT_FAILURE_HOOK" in env, variant == "forced-net")

    def test_rank_cleans_late_mpi_overrides_before_exec(self):
        controls = {"FLAGCX_C2C_ALGO": "XML_INPUT", "FLAGCX_UNIRUNNER_ALGO": "7"}
        platform_env = dict(FLAGCX_DMABUF_ENABLE="0", FLAGCX_IB_HCA="mlx5_0", FLAGCX_SOCKET_IFNAME="eth0")
        late = dict(controls, **TRANSPORT_OVERRIDES, **platform_env,
                    FLAGCX_CI_PERF_PLAN_ID="stale", FLAGCX_CI_PERF_INVOCATION_ID="bad",
                    FLAGCX_CI_PERF_OPERATION_KEY="wrong", FLAGCX_C2C_ALGO_EXPORT_PATH="/external", FLAGCX_C2C_FUTURE="1",
                    FLAGCX_UNIRUNNER_GROUPSIZE="1", FLAGCX_UNIRUNNER_NSLICES="40",
                    FLAGCX_UNIRUNNER_FUTURE="1", FLAGCX_CI_EXPECT_UNIRUNNER_KERNEL="1",
                    FLAGCX_CI_EXPECT_API_RUNNER="HOST", FLAGCX_CLUSTER_SPLIT_LIST="4",
                    FLAGCX_CI_EXPECT_ASYNC_POLICY="allow_not_supported",
                    FLAGCX_P2P_DISABLE="invalid", FLAGCX_P2P_TRANSPORT="invalid",
                    FLAGCX_CI_PXN_RANKS_PER_NODE="3",
                    FLAGCX_FORCE_NET_SOCKET="1", FLAGCX_IB_DISABLE="1",
                    OMPI_COMM_WORLD_RANK="2", XPU_VISIBLE_DEVICES="4,5,6,7")
        probe = ("import json, os; print(json.dumps({k: os.getenv(k) for k in "
                 + repr(list(late)) + "}))")
        for platform, variant, mode in (("cuda", "default", "homo"), ("ppu", "default", "homo"),
                                        ("ppu", "default", "hybrid"), ("ppu", "default", "unirunner"),
                                        ("cuda", "default", "unirunner"), ("ascend", "forced-net", "unirunner")):
            key = f"{mode}/{variant}/allgather"
            case = plan.inventory(platform, {})[key]
            with self.subTest(platform=platform, key=key), patch.dict(
                    os.environ, controls, PATH=os.environ["PATH"], clear=True):
                args, env = run_perf.invocation(platform, key, case, Path("/tmp/test"), Path(sys.executable), PLAN_ID)
                self.assertTrue(controls.keys().isdisjoint(env))
                self.assertNotIn("FLAGCX_CI_EXPECT_RUNNER_MODE", env)
                command = args[args.index("python3"):args.index("--") + 2]
                output = subprocess.check_output(command + ["-c", probe], env={**env, **late}, text=True)
                expected = {k: env.get(k) for k in late}
                expected.update(platform_env, OMPI_COMM_WORLD_RANK="2", XPU_VISIBLE_DEVICES="4,5,6,7")
                self.assertEqual(json.loads(output), expected)

    def test_transport_overrides_are_unset_for_both_boolean_values(self):
        for value in ("0", "1"):
            with self.subTest(value=value), patch.dict(os.environ, dict.fromkeys(TRANSPORT_OVERRIDES, value)), \
                    patch.object(run_perf_rank.os, "execve") as execute:
                self.assertTrue(TRANSPORT_OVERRIDES.keys().isdisjoint(run_perf_rank.clean_environment()))
                run_perf_rank.main(["--", "perf_allgather"])
                env = execute.call_args[0][2]
                self.assertTrue(TRANSPORT_OVERRIDES.keys().isdisjoint(env))
                self.assertTrue(TRANSPORT_OVERRIDES.keys() <= set(env["FLAGCX_CI_PERF_UNSET"].split(",")))

    def test_gate_requires_every_selected_job_and_mode(self):
        configs = {p + "_ignore_test": json.dumps(config(p)) for p in plan.PLATFORMS}
        needs = {"load-hardware-container-configs": {"result": "success", "outputs": configs}}
        for platform in plan.PLATFORMS:
            groups = {}
            for key, case in plan.inventory(platform, config(platform)).items():
                group = groups.setdefault(key.rsplit("/", 1)[0], dict(passed=0, required=0, excluded=0))
                if case["exclusion"]:
                    group["excluded"] += 1
                else:
                    group["passed"] += 1
                    group["required"] += 1
            needs["perf-test-" + platform] = {"result": "success", "outputs": {"coverage": json.dumps(groups)}}
            if platform in plan.EXPERIMENTAL:
                needs["perf-test-experimental-" + platform] = {"result": "success"}
        with patch.object(results, "publish") as publish:
            self.assertEqual(results.gate(["ascend"], needs), 0)
            self.assertIn("| ascend | 10/10 | 7/10 | 7/7 | — |", publish.call_args[0][0])
            invalid = json.loads(configs["ascend_ignore_test"])
            invalid["perf"][0]["owner"] = "   "
            with patch.dict(configs, ascend_ignore_test=json.dumps(invalid)), self.assertRaisesRegex(ValueError, "owner"):
                results.gate(["ascend"], needs)
            outputs = needs["perf-test-ascend"]["outputs"]
            coverage = json.loads(outputs["coverage"])
            coverage["hybrid/default"]["passed"] -= 1
            with patch.dict(outputs, coverage=json.dumps(coverage)), self.assertRaises(ValueError):
                results.gate(["ascend"], needs)
            self.assertEqual(results.gate(["enflame"], needs), 0)
            self.assertIn("| enflame | 8/10 | BLOCKED | BLOCKED | — |", publish.call_args[0][0])
            self.assertEqual(results.gate(["kunlunxin", "enflame"], needs), 0)
            self.assertEqual(results.gate(list(plan.PLATFORMS), needs), 0)
            self.assertEqual(results.gate([], {}), 0)
            for key in needs:
                for status in ("failure", "skipped", "cancelled"):
                    with patch.dict(needs[key], result=status), self.assertRaises(ValueError):
                        results.gate(list(plan.PLATFORMS), needs)
            with patch.dict(needs["load-hardware-container-configs"], result="failure"), self.assertRaises(ValueError):
                results.gate(["enflame"], needs)
            for outputs in ({}, {"coverage": ""}):
                with patch.dict(needs["perf-test-enflame"], outputs=outputs), \
                        self.assertRaisesRegex(ValueError, "missing perf validation output"):
                    results.gate(["enflame"], needs)
            outputs = needs["perf-test-enflame"]["outputs"]
            coverage = json.loads(outputs["coverage"])
            for group, invalid in (("homo/default", dict(passed=0, required=0, excluded=10)),
                                   ("homo/default", dict(passed=7, required=8, excluded=2)),
                                   ("hybrid/default", dict(passed=10, required=10)),
                                   ("unirunner/default", dict(passed=7, required=7))):
                with patch.dict(outputs, coverage=json.dumps({**coverage, group: invalid})), \
                        self.assertRaises(ValueError):
                    results.gate(["enflame"], needs)
            del coverage["hybrid/default"]
            with patch.dict(outputs, coverage=json.dumps(coverage)), self.assertRaises(ValueError):
                results.gate(["enflame"], needs)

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
if sys.argv[0] == "-c" and "DURATION" in sys.argv:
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
cancel_after_exec() {
  if [[ $BASHPID == $$ && $BASH_COMMAND == 'read -r checked_at '* && $attempt == "$TARGET" ]]; then
    trap - DEBUG
    for ((i=0; i<500; i++)); do
      [[ -e ran ]] && break
      sleep 0.01
    done
    kill -TERM "$BASHPID"
  fi
}
trap cancel_after_exec DEBUG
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
                                sent, received, count = results.payload(api, size, rank, case["root"])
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
                results.samples(folder, case, plan.Invocation("cuda", key, PLAN_ID))
                path = folder / "rank-2.jsonl"
                original = path.read_text()
                for changed in (None, *apis):
                    rows = [json.loads(line) for line in original.splitlines()]
                    for row in rows:
                        if changed is None or row["api"] == changed:
                            row["elapsed"] *= 2
                            row["alg_bw"] /= 2
                            row["bus_bw"] /= 2
                            self.assertTrue(results.valid_metrics(row, op))
                    path.write_text("\n".join(json.dumps(row) for row in rows))
                    with self.subTest(op=op, api=changed), self.assertRaisesRegex(
                            ValueError, "rank=2 api=.*inconsistent elapsed"):
                        results.samples(folder, case, plan.Invocation("cuda", key, PLAN_ID))

    @unittest.skipUnless(shutil.which("c++"), "requires a C++ compiler")
    def test_rank_rejects_selectors_reintroduced_by_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = build_report_writer(root, "allgather")
            key = "homo/default/allgather"
            case = plan.inventory("cuda", {})[key]
            args, env = run_perf.invocation("cuda", key, case, root, binary, PLAN_ID)
            command = args[args.index("python3"):]
            for name, value in (("FLAGCX_CLUSTER_SPLIT_LIST", "2"), ("FLAGCX_CI_PXN_RANKS_PER_NODE", "3"),
                                ("FLAGCX_FORCE_NET_SOCKET", "1"), ("FLAGCX_IB_DISABLE", "1"),
                                *TRANSPORT_OVERRIDES.items()):
                with self.subTest(name=name):
                    injected = dict(env, CONFIG_OVERRIDE=name, OVERRIDE_VALUE=value)
                    proc = subprocess.run(command, env=injected, text=True, capture_output=True)
                    self.assertNotEqual(proc.returncode, 0)
                    self.assertIn(f"unexpected config key={name}", proc.stderr)
            proc = subprocess.run(command, env=dict(env, INIT_OVERRIDE="FLAGCX_USE_HETERO_COMM"),
                                  text=True, capture_output=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("unexpected effective perf environment", proc.stderr)
            self.assertFalse(list(root.glob("rank-*.jsonl")))
            inherited = dict(env, FLAGCX_CLUSTER_SPLIT_LIST="2", FLAGCX_CI_EXPECT_UNIRUNNER_KERNEL="1")
            subprocess.run(command, env=inherited, check=True, capture_output=True)
            results.samples(root, case, plan.Invocation("cuda", key, PLAN_ID))

    def test_regular_perf_rejects_unplanned_expectations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = build_report_writer(root, "allgather")
            for mode, suffix, value in (
                    ("homo", "UNIRUNNER_KERNEL", "1"), ("hybrid", "UNIRUNNER_KERNEL", "0"),
                    ("unirunner", "RUNNER_MODE", "HYBRID"), ("homo", "STREAM_VALUE", "0"),
                    ("hybrid", "LOCAL_P2P", "1"), ("unirunner", "PEER_TRANSPORT", "NET"),
                    ("homo", "API_RUNNER_EXTRA", "1"), ("hybrid", "FUTURE", "")):
                name = "FLAGCX_CI_EXPECT_" + suffix
                key = mode + "/default/allgather"
                case = plan.inventory("cuda", {})[key]
                args, env = run_perf.invocation("cuda", key, case, root, binary, PLAN_ID)
                command = args[args.index("python3"):]
                for stage in ("CONFIG_OVERRIDE", "INIT_OVERRIDE"):
                    with self.subTest(mode=mode, name=name, stage=stage):
                        proc = subprocess.run(command, env={**env, stage: name, "OVERRIDE_VALUE": value},
                                              text=True, capture_output=True)
                        self.assertNotEqual(proc.returncode, 0)
                        self.assertIn("key=" + name, proc.stderr)
                        self.assertIn("unexpected CI expectation", proc.stderr)
                        self.assertEqual("initializing fixture communicator" in proc.stdout,
                                         stage == "INIT_OVERRIDE")
                        self.assertFalse(list(root.glob("rank-*.jsonl")))

            # Experimental jobs still use the original expectation variables.
            subprocess.run([str(binary)], env={"FLAGCX_CI_EXPECT_RUNNER_MODE": "HYBRID",
                                               "FLAGCX_CI_EXPECT_UNIRUNNER_KERNEL": "1"}, check=True)

    def test_renamed_binary_cannot_claim_another_operation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = build_report_writer(root, "allgather").rename(root / "perf_alltoall")
            key = "homo/default/alltoall"
            case = plan.inventory("cuda", {})[key]
            args, env = run_perf.invocation("cuda", key, case, root, binary, PLAN_ID)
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
                    binary = build_report_writer(Path(tmp), key.split("/")[-1])
                    _, env = run_perf.invocation("cuda", key, case, folder, binary, PLAN_ID)
                    subprocess.run([str(binary)], env=env, check=True, capture_output=True)
                    results.samples(folder, case, plan.Invocation("cuda", key, PLAN_ID))

    def test_cpp_rejects_missing_or_invalid_invocation_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = build_report_writer(root, "sendrecv")
            key = "homo/default/sendrecv"
            _, env = run_perf.invocation("cuda", key, plan.inventory("cuda", {})[key], root, binary, PLAN_ID)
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

    def test_read_cpp_sendrecv_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            binary = build_report_writer(folder, "sendrecv")
            key = "hybrid/default/sendrecv"
            case = plan.inventory("cuda", {})[key]
            _, env = run_perf.invocation("cuda", key, case, folder, binary, PLAN_ID)
            subprocess.run([str(binary)], env=env, check=True, capture_output=True)
            results.samples(folder, case, plan.Invocation("cuda", key, PLAN_ID))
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
            _, env = run_perf.invocation("ascend", key, case, net, binary, PLAN_ID)
            subprocess.run([str(binary)], env=env, check=True, capture_output=True)
            results.samples(net, case, plan.Invocation("ascend", key, PLAN_ID))
            for fault, message in (("FLAGCX_USE_HOST_COMM", b"unexpected effective perf environment"),
                                   ("FLAGCX_CLUSTER_SPLIT_LIST", b"unexpected effective perf environment"),
                                   ("FLAGCX_CI_EXPECT_ASYNC_POLICY", b"invalid async check policy"),
                                   ("FLAGCX_CI_EXPECT_PEER_TRANSPORT", b"missing forced NET configuration"),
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
                    self.assertIn(b"missing forced NET configuration", proc.stderr)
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
                        _, env = run_perf.invocation(platform, key, case, folder, binary, PLAN_ID)
                        proc = subprocess.run([str(binary)], env={**env, "ASYNC_FAULT": fault}, timeout=5,
                                              capture_output=True, text=True)
                        unsupported = platform == "kunlunxin" and fault == "unsupported"
                        if fault in ("success", "progress") or unsupported:
                            self.assertEqual(proc.returncode, 0, proc.stderr)
                            results.samples(folder, case, plan.Invocation(platform, key, PLAN_ID))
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
                results.samples(folder, plan.inventory("cuda", {})[key], plan.Invocation("kunlunxin", key, PLAN_ID))
            path = folder / "rank-2.jsonl"
            lines = path.read_text().splitlines()
            for field in ("async_check", "async_query_result", "async_error"):
                row = json.loads(lines[0])
                del row[field]
                path.write_text("\n".join([json.dumps(row), *lines[1:]]))
                with self.subTest(missing=field), self.assertRaises(ValueError):
                    results.samples(folder, case, plan.Invocation("kunlunxin", key, PLAN_ID))
            passed = (root / "kunlunxin-success/rank-2.jsonl").read_text().splitlines()
            for count in (1, 4, len(lines)):
                path.write_text("\n".join(passed[:count] + lines[count:]))
                with self.subTest(mixed=count), self.assertRaises(ValueError):
                    results.samples(folder, case, plan.Invocation("kunlunxin", key, PLAN_ID))

    def test_pending_async_check_is_bounded_by_watchdog(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = build_report_writer(root, "sendrecv")
            key = "homo/default/sendrecv"
            case = plan.inventory("cuda", {})[key]
            _, env = run_perf.invocation("cuda", key, case, root, binary, PLAN_ID)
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
                    self.assertEqual(sum(g["failed"] for g in summary["groups"].values()), 27)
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

    def test_ascend_skips_only_hybrid_reductions(self):
        skipped = {"hybrid/default/" + op for op in ("allreduce", "reducescatter", "reduce")}
        with planned_driver("ascend") as (root, base, cmd):
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            cases = json.loads((base / "plan.json").read_text())["cases"]
            self.assertCountEqual((root / "launched").read_text().splitlines(), set(cases) - skipped)
            for key in skipped:
                report = json.loads((base / key / "result.json").read_text())
                self.assertEqual(report["status"], "TEMP_SKIP")
                self.assertIn("deviceMemset", report["reason"])
            self.assertEqual(results.validate("ascend"), 0)
            summary = json.loads((base / "summary.json").read_text())
            self.assertEqual(summary["status"], "PARTIAL")
            self.assertEqual(summary["groups"]["hybrid/default"], dict(required=7, passed=7, excluded=3))
            missing = base / "hybrid/default/allgather/result.json"
            missing.unlink()
            for _ in range(2):
                self.assertEqual(results.validate("ascend"), 1)
                recovered = json.loads(missing.read_text())
                self.assertTrue(recovered["recovered"])
                self.assertEqual(recovered["rank_reports_present"], [0, 1, 2, 3])
                self.assertEqual(recovered["status"], "FAIL")
                self.assertEqual(recovered["last_bytes"], 1 << 30)
                self.assertNotIn("actual", recovered)
                self.assertNotIn("exit", recovered)
                summary = json.loads((base / "summary.json").read_text())
                self.assertIn("last_stage=measure", summary["errors"][0])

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
                    results.samples(path.parent, cases[key], plan.Invocation("ascend", key, plan_id))
            path.write_text(originals[path])
            self.assertEqual(results.validate("ascend"), 0)

    def test_enflame_runs_only_eight_homo_operations(self):
        required = {"allreduce", "reducescatter", "reduce", "allgather", "alltoall",
                    "alltoallv", "broadcast", "sendrecv"}
        with planned_driver("enflame") as (root, base, cmd):
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            launches = (root / "launched").read_text().splitlines()
            self.assertCountEqual(launches, ["homo/default/" + op for op in required])
            self.assertEqual(proc.stdout.count("[PERF START]"), 8)
            reports = list(base.rglob("result.json"))
            self.assertEqual(len(reports), 27)
            for path in reports:
                mode, _, op = path.parent.relative_to(base).parts
                row = json.loads(path.read_text())
                if mode == "homo" and op in required:
                    self.assertEqual((row["status"], row["configured_runner"]), ("PASS", "HOMO"))
                else:
                    self.assertEqual(row["status"], "TEMP_SKIP" if mode == "homo" else "BLOCKED")
                    self.assertTrue(row["reason"])
                    self.assertFalse((path.parent / "argv.json").exists())
            self.assertEqual(results.validate("enflame"), 0)
            summary = json.loads((base / "summary.json").read_text())
            self.assertEqual(summary["status"], "PARTIAL")
            self.assertEqual(summary["plan_id"], json.loads((base / "plan.json").read_text())["plan_id"])
            outputs = Path(os.environ["GITHUB_OUTPUT"]).read_text().splitlines()
            self.assertEqual([line.split("=")[0] for line in outputs], ["coverage"])
            self.assertEqual(json.loads(outputs[0].split("=", 1)[1]), summary["groups"])
            self.assertEqual(summary["groups"]["homo/default"], dict(required=8, passed=8, excluded=2))
            # An interrupted operation may have no result.json at all.
            for artifact in ("", "launch.json", "argv.json", "rank-0.jsonl", "attempt/attempt-1.log"):
                with self.subTest(unplanned=artifact), tempfile.TemporaryDirectory(dir=base / "hybrid") as variant:
                    extra = Path(variant) / "allgather"
                    extra.mkdir()
                    if artifact:
                        (extra / artifact).parent.mkdir(exist_ok=True)
                        (extra / artifact).touch()
                    self.assertEqual(results.validate("enflame"), 1)
                    errors = json.loads((base / "summary.json").read_text())["errors"]
                    self.assertIn(str(extra.relative_to(base)), errors[0])
            with tempfile.TemporaryDirectory(dir=base) as misplaced:
                (Path(misplaced) / "result.json").touch()
                self.assertEqual(results.validate("enflame"), 1)
            self.assertEqual(results.validate("enflame"), 0)
            conflict = base / "hybrid/default/allgather/rank-0.jsonl"
            conflict.touch()
            self.assertEqual(results.validate("enflame"), 1)
            conflict.unlink()
            case_dir = base / "homo/default/allgather"
            result_path = case_dir / "result.json"
            original_result = json.loads(result_path.read_text())
            # Keep all rank and launch evidence valid while altering just
            # the final record. The gate must exclude this case from PASS.
            missing = object()
            for field, value in (("expected", missing), ("expected", "UNI"), ("actual", "UNI"),
                                 ("configured_runner", "UNI"),
                                 ("last_stage", missing), ("last_stage", "invalid"),
                                 ("last_bytes", missing), ("last_bytes", original_result["last_bytes"] + 1),
                                 ("last_bytes", float(original_result["last_bytes"])),
                                 ("rank_reports_present", missing), ("rank_reports_present", []),
                                 ("rank_reports_present", [0, 1, 2]), ("rank_reports_present", [0, 1, 2, 2]),
                                 ("rank_reports_present", [False, 1, 2, 3]),
                                 ("rank_reports_present", [0, 1.0, 2, 3]),
                                 ("exit", False), ("exit", 0.0), ("exit", "0"), ("recovered", True),
                                 ("recovered", 0), ("recovered", None), ("reason", "MPI failed")):
                with self.subTest(field=field, value=value):
                    changed = dict(original_result)
                    if value is missing:
                        del changed[field]
                    else:
                        changed[field] = value
                    plan.write_json(result_path, changed)
                    self.assertEqual(results.validate("enflame"), 1)
                    failed = json.loads((base / "summary.json").read_text())
                    self.assertEqual(failed["groups"]["homo/default"]["passed"], 7)
                    self.assertIn("PASS", failed["errors"][0])
                    self.assertIn(field, failed["errors"][0])
            plan.write_json(result_path, dict(original_result, recovered=False))
            self.assertEqual(results.validate("enflame"), 0)
            plan.write_json(result_path, original_result)
            for name in ("argv.json", "launch.json", "timeout.log", "attempt-1.log", "watchdog-attempt-1.log"):
                path = next(case_dir.rglob(name))
                original = path.read_bytes()
                path.unlink()
                with self.subTest(missing=name):
                    self.assertEqual(results.validate("enflame"), 1)
                    errors = json.loads((base / "summary.json").read_text())["errors"]
                    self.assertIn(name, errors[0])
                path.write_bytes(original)
            self.assertEqual(results.validate("enflame"), 0)
            for path, field, wrong in ((case_dir / "result.json", "kill_after", "5s"),
                                       (case_dir / "launch.json", "started_at", 9999999999),
                                       (case_dir / "launch.json", "deadlines", {"mode": "1"})):
                original = path.read_text()
                path.write_text(json.dumps({**json.loads(original), field: wrong}))
                self.assertEqual(results.validate("enflame"), 1)
                path.write_text(original)
            for mode, total in (("hybrid", 10), ("unirunner", 7)):
                self.assertEqual(summary["groups"][mode + "/default"], dict(required=0, excluded=total))
            for key in ("hybrid/default/allreduce", "homo/default/gather", "homo/default/sendrecv"):
                path = base / key / "result.json"
                original = path.read_text()
                path.unlink()
                self.assertEqual(results.validate("enflame"), 1)
                path.write_text(original)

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
                            run_perf.execute("cuda", Path(tmp), key, case, Path("binary"),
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
                    results.samples(path.parent, plan.inventory("metax", config("metax"))[key],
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


@contextlib.contextmanager
def planned_driver(platform, **overrides):
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        root = Path(tmp)
        cmd, env = fake_perf_driver(root, platform)
        with patch.dict(os.environ, env, **overrides):
            plan.initialize(platform)
            yield root, plan.directory(platform), cmd


def fake_perf_driver(root, platform):
    reason = timeout_wrapper_unsupported()
    if reason:
        raise unittest.SkipTest(reason)
    scripts = root / "ci"
    shutil.copytree(CI, scripts)
    for op in plan.OPERATIONS["homo"]:
        binary = root / ("perf_" + op)
        binary.write_text(FAKE_PERF)
        binary.chmod(0o755)
    # Keep both timeout wrappers and the rank entry point. One fake benchmark
    # writes all four reports so these tests need no MPI installation.
    launcher = root / "mpirun"
    launcher.write_text("""#!/bin/bash
set -eu
[[ "$1 $2 $3" == "-np 4 --allow-run-as-root" ]]
shift 3
while [[ "$1" == -x ]]; do shift 2; done
# Open MPI can consume stdin to forward it to rank zero.
cat >/dev/null
export FLAGCX_UNIRUNNER_GROUPSIZE=1 FLAGCX_C2C_LATE_OPTION=1
exec "$@"
""")
    launcher.chmod(0o755)
    env = dict(FLAGCX_CI_PLATFORM=platform, FLAGCX_CI_IGNORE_TEST=json.dumps(config(platform)),
               FLAGCX_CI_RUNNER_IP="192.0.2.44", FLAGCX_CI_LOG_DIR=str(root),
               FLAGCX_CI_MPIRUN=str(launcher), FLAGCX_CI_MPI_DIAGNOSTICS_AFTER="off",
               GITHUB_STEP_SUMMARY=str(root / "summary.md"), GITHUB_OUTPUT=str(root / "outputs"),
               LAUNCH_LOG=str(root / "launched"))
    return ["bash", str(scripts / "run_perf_modes.sh"), str(root)], env


FAKE_PERF = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
assert not any(k.startswith(("FLAGCX_UNIRUNNER_", "FLAGCX_C2C_")) for k in os.environ)
folder = Path(os.environ['FLAGCX_CI_SAMPLE_DIR'])
with open(os.environ['LAUNCH_LOG'], 'a') as launches:
    print('/'.join(folder.parts[-3:]), file=launches)
if str(folder).endswith(os.getenv('FAIL_KEY', 'no-failure')):
    sys.exit(int(os.getenv('FAIL_CODE', '7')))
op = folder.name
runner = os.environ['FLAGCX_CI_EXPECT_API_RUNNER']
unsupported = os.environ['FLAGCX_CI_EXPECT_ASYNC_POLICY'] == 'allow_not_supported'
variant = os.environ['FLAGCX_CI_PERF_VARIANT']
apis = ['groupStart', 'send', 'recv', 'groupEnd'] if op == 'sendrecv' else [op]
iterations = int(sys.argv[sys.argv.index('-n')+1])
def arg_bytes(option):
    value = sys.argv[sys.argv.index(option) + 1]
    units = {'K': 1024, 'M': 1024**2, 'G': 1024**3}
    return int(value[:-1]) * units[value[-1]] if value[-1] in units else int(value)

def sizes():
    size, end = arg_bytes('-b'), arg_bytes('-e')
    factor = int(sys.argv[sys.argv.index('-f') + 1])
    assert size > 0 and factor > 1
    while size <= end:
        yield size
        size *= factor

for rank in range(4):
    with (folder / f'rank-{rank}.jsonl').open('w') as out:
        for size in sizes():
            if rank == 0:
                print(f"[PERF STAGE] phase=measure bytes={size}")
            for api in apis:
                chunk = size // 4
                source = size if rank == 0 else 0
                sent, received, elements_bytes = {
                    "allreduce": (size, size, size), "reduce": (size, source, size),
                    "alltoall": (size, size, chunk), "alltoallv": (size//2, size//2, size//2),
                    "gather": (chunk, source, chunk), "allgather": (chunk, size, chunk),
                    "scatter": (source, chunk, chunk), "reducescatter": (size, chunk, chunk),
                    "broadcast": (source, size, size), "send": (size, 0, size), "recv": (0, size, size),
                    "groupStart": (0, 0, 0), "groupEnd": (0, 0, 0),
                }[api]
                bw = size / 1e9
                factor = dict(allreduce=1.5, sendrecv=1, broadcast=1, reduce=1).get(op, .75)
                extra = {}
                if api == 'alltoallv':
                    block = size // 8
                    counts = [block if i == (rank ^ 2) else 0 for i in range(4)]
                    offsets = [(i + 1 - rank % 2) // 2 * block for i in range(4)]
                    extra.update(sendcounts=counts, recvcounts=counts, sdispls=offsets, rdispls=offsets)
                print(json.dumps(dict(plan_id=os.environ["FLAGCX_CI_PERF_PLAN_ID"],
                      invocation_id=os.environ["FLAGCX_CI_PERF_INVOCATION_ID"], rank=rank, device=rank,
                      device_valid=True, operation=op, api=api, configured_runner=runner,
                      comm_type='HOMO' if runner == 'HOMO' else 'HYBRID',
                      dtype=None if api.startswith('group') else 'float32',
                      red_op='sum' if op in ('reduce', 'allreduce', 'reducescatter') else None,
                      use_hetero_comm=int(os.environ["FLAGCX_USE_HETERO_COMM"]),
                      cluster_split=2 if os.environ.get("FLAGCX_CLUSTER_SPLIT_LIST") == "2" else None,
                      p2p_disabled=os.environ.get("FLAGCX_P2P_DISABLE") == "1",
                      peer={'send': (rank+1)%4, 'recv': (rank-1)%4}.get(api, -1),
                      cluster_id=0 if runner == 'HOMO' else rank // 2,
                      clusters=1 if runner == 'HOMO' else 2, root=0 if '-r' in sys.argv else -1,
                      bytes=size, input_bytes=sent, output_bytes=received, count=elements_bytes//4,
                      iterations=iterations, verified=True, elapsed=1, alg_bw=bw, bus_bw=bw*factor,
                      async_check='NOT_SUPPORTED' if unsupported else 'PASS',
                      async_query_result=9 if unsupported else 0, async_error=None if unsupported else 0,
                      variant=variant, **extra)), file=out)
'''


if __name__ == "__main__":
    unittest.main()
