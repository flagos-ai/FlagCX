"""Host-only tests for regular perf workflow."""
from collections import Counter
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import yaml

if __package__:
    from .perf_test_common import (
        CI, PerfTestCase, ROOT, config, fake_perf_driver, plan, results, run_perf, timeout_wrapper_unsupported
    )
else:
    from perf_test_common import (
        CI, PerfTestCase, ROOT, config, fake_perf_driver, plan, results, run_perf, timeout_wrapper_unsupported
    )


class PerfWorkflowTest(PerfTestCase):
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
                self.assertRegex(steps[capture - 1]["uses"], r"^actions/checkout@[0-9a-f]{40}\Z")
                git = 'git -c "safe.directory=$GITHUB_WORKSPACE"'
                self.assertIn(f"{git} rev-parse --verify HEAD", steps[capture]["run"])
                self.assertEqual(job["timeout-minutes"], 140 if platform in ("kunlunxin", "enflame") else 190)
                check = next(s for s in job["steps"] if s.get("id") == "perf_check")
                self.assertIn('check_perf_results.py "$FLAGCX_CI_PLATFORM"', check["run"])
                self.assertEqual(job["env"]["FLAGCX_CI_PLATFORM"], platform)
                self.assertEqual(job["env"]["FLAGCX_CI_IGNORE_TEST"],
                                 "${{ needs.load-hardware-container-configs.outputs.%s_ignore_test }}" % platform)
                self.assertEqual(steps[capture - 1]["id"], "checkout")
                self.assertEqual(steps[capture]["id"], "revision")
                run = next(s for s in steps if s.get("id") == "perf_run")
                if "container" not in job:
                    self.assertIn(platform + " perf", run["run"].replace('"$FLAGCX_CI_PLATFORM"', platform))
                    for env, output in (("IMAGE", "ci_image"), ("DOCKER_ARGS", "docker_args"), ("SET_ENV", "set_env")):
                        self.assertEqual(job["env"]["FLAGCX_CI_" + env],
                                         "${{ needs.load-hardware-container-configs.outputs.%s_%s }}" % (platform, output))
                    self.assertEqual(job["env"]["FLAGCX_CI_CONTAINER_NAME"],
                                     "flagcx-%s-perf-${{ github.run_id }}-${{ github.run_attempt }}" % platform)
                    cleanup = next(step for step in steps if step.get("name") == "Cleanup perf container")
                    self.assertEqual(cleanup["if"], "always()")
                    self.assertIn("timeout --signal=KILL", cleanup["run"])
                    self.assertIn('"$FLAGCX_CI_CONTAINER_NAME"', cleanup["run"])
                    self.assertLess(steps.index(run), steps.index(cleanup))
                    self.assertLess(steps.index(cleanup), steps.index(check))
                self.assertLess(capture, steps.index(run))
                self.assertLess(steps.index(run), steps.index(check))
                self.assertEqual(check["if"], "always() && steps.checkout.outcome == 'success' "
                                             "&& steps.revision.outcome == 'success'")
                self.assertEqual(check["env"]["FLAGCX_CI_PERF_RUN_OUTCOME"], "${{ steps.perf_run.outcome }}")
                for name in ("runner_ip", "ip_source"):
                    self.assertEqual(check["env"]["FLAGCX_CI_" + name.upper()],
                                     "${{ steps.perf_run.outputs." + name + " }}")
                upload = next(s for s in steps if s.get("uses", "").startswith("actions/upload-artifact"))
                self.assertEqual(upload["if"], "always()")
                artifact = upload["with"]["name"].replace("${{ env.FLAGCX_CI_PLATFORM }}", platform)
                self.assertEqual(artifact, "attempts-perf-test-" + platform + "-${{ github.run_attempt }}")
                cases = plan.inventory(platform, config(platform))
                self.assertEqual(Counter(k.rsplit("/", 1)[0] for k in cases),
                                 {"homo/default": 10, "hybrid/default": 10, "hybrid/forced-net": 10,
                                  "unirunner/default": 7, "unirunner/forced-net": 7})
                for key, case in cases.items():
                    mode, variant, op = key.split("/")
                    if mode == "unirunner":
                        self.assertNotIn(op, ("allreduce", "reducescatter", "reduce"))
                    totals[(case["exclusion"] or {}).get("status", mode + "/" + variant)] += 1
                    if platform in ("kunlunxin", "enflame") and mode != "homo":
                        self.assertEqual(case["exclusion"]["status"], "BLOCKED")
                    if platform == "metax" and op in ("allreduce", "reducescatter"):
                        self.assertEqual(bool(case["exclusion"]), mode == "homo")

        self.assertEqual(totals, {"homo/default": 85, "hybrid/default": 67, "hybrid/forced-net": 67,
                                  "unirunner/default": 49, "unirunner/forced-net": 49,
                                  "BLOCKED": 68, "TEMP_SKIP": 10, "UNSUPPORTED": 1})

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
        for platform, required in (("enflame", 8), ("kunlunxin", 9)):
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

    def test_ci_uses_checkout_instead_of_event_sha(self):
        provenance = plan.revision()
        self.assertEqual(provenance["checkout_sha"], "a" * 40)
        self.assertEqual(provenance["event_sha"], "e" * 40)
        for values in (dict(FLAGCX_CI_CHECKOUT_SHA="b" * 40), dict(FLAGCX_CI_CHECKOUT_SHA=""),
                       dict(FLAGCX_CI_REQUESTED_REF=""), dict(FLAGCX_CI_CHECKOUT_SHA="a",
                                                              FLAGCX_CI_REQUESTED_REF="a")):
            with patch.dict(os.environ, values), self.assertRaises(ValueError):
                plan.revision()

    def test_rejected_host_requires_step_output(self):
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
                with self.subTest(ip=ip), patch.object(results, "load_result") as load, \
                        patch.object(results, "write_json") as write:
                    self.assertEqual(results.validate("cuda"), 1)
                    load.assert_not_called()
                    write.assert_not_called()
                    self.assertEqual(list(base.iterdir()), [path])
                    self.assertEqual(path.read_bytes(), original)
                    with self.assertRaisesRegex(ValueError, "expected runner_ip|Cannot resolve perf runner IP"):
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
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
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
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)
        for platform, name, mapped, source in (("kunlunxin", "192.0.2.7", "", "runner-name"),
                                                ("enflame", "worker", "192.0.2.8", "runner-map"),
                                                ("enflame", "worker", "", "runner-name-only"),
                                                ("enflame", "worker", "127.0.0.1", None)):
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
                ip = "unknown" if source == "runner-name-only" else mapped or name
                self.assertEqual(values, dict(runner_ip=ip, ip_source=source))
                with patch.dict(os.environ, FLAGCX_CI_LOG_DIR=tmp, RUNNER_NAME=name,
                                FLAGCX_CI_RUNNER_IP=values["runner_ip"], FLAGCX_CI_IP_SOURCE=values["ip_source"]):
                    self.assertEqual(plan.load_verified_plan(platform), json.loads(path.read_text()))
                    if source == "runner-name-only":
                        with patch.dict(os.environ, RUNNER_NAME="other"), self.assertRaisesRegex(ValueError, "runner_name"):
                            plan.load_verified_plan(platform)
                    os.environ["FLAGCX_CI_IP_SOURCE"] = "other"
                    with self.assertRaisesRegex(ValueError, "ip_source|invalid configured address"):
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
                    if number == 1:
                        first = child / "enflame_container.ABCDEF"
                        first.mkdir()
                        (first / "timeout-expired-1.log").touch()
                        self.assertEqual(results.validate("enflame"), 1)
                report = "perf/enflame/homo/default/allgather/rank-0.jsonl"
                (child / report).unlink()
                self.assertEqual(results.validate("enflame"), 1)
                self.assertTrue((attempts / "attempt-1" / report).exists())
                marker.unlink()
                self.assertEqual(results.validate("enflame"), 1)

    def test_manual_perf_reports_second_container_timeout(self):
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
                "configured=180m effective=50s source=workload kill_after=30s checked_at=100 workload=150 suite=- mode=-")
            (outer / "attempt-1.log").write_text(
                f"[PERF START] cuda {metadata['runner_ip']} {key} started_at=101 "
                f"plan_id={identity.plan_id} invocation_id={identity.id} expected=HOMO")
            self.assertEqual(results.validate("cuda"), 1)
            self.assertFalse((operation / "result.json").exists())
            errors = json.loads((second / "perf/cuda/summary.json").read_text())["errors"]
            self.assertIn("outer watchdog: cuda_container.test/timeout-expired-1.log", errors)
            self.assertTrue(any(f"{key}: INCOMPLETE" in e for e in errors))
            self.assertFalse(list(first.iterdir()))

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
        self.assertEqual(limits.split(), ["180m", "130m", "180m", "130m", "45m", "60m", "60m"])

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
            self.assertIn("| ascend | 10/10 | 7/7 (3 excluded) | 7/7 (3 excluded) | 7/7 | 7/7 | — |", publish.call_args[0][0])
            invalid = json.loads(configs["ascend_ignore_test"])
            invalid["perf"][0]["owner"] = "   "
            with patch.dict(configs, ascend_ignore_test=json.dumps(invalid)), self.assertRaisesRegex(ValueError, "owner"):
                results.gate(["ascend"], needs)
            outputs = needs["perf-test-ascend"]["outputs"]
            coverage = json.loads(outputs["coverage"])
            group = coverage["hybrid/default"]
            for key, value in (("passed", 7.0), ("required", 7.0), ("excluded", 3.0),
                               ("failed", False), ("failed", -1)):
                with patch.dict(group, {key: value}), patch.dict(outputs, coverage=json.dumps(coverage)), \
                        self.assertRaises(ValueError):
                    results.gate(["ascend"], needs)
            coverage["hybrid/default"]["passed"] -= 1
            with patch.dict(outputs, coverage=json.dumps(coverage)), self.assertRaises(ValueError):
                results.gate(["ascend"], needs)
            self.assertEqual(results.gate(["enflame"], needs), 0)
            self.assertIn("| enflame | 8/8 (2 excluded) | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — |", publish.call_args[0][0])
            self.assertEqual(results.gate(["kunlunxin", "enflame"], needs), 0)
            self.assertIn("| kunlunxin | 9/9 (1 excluded) | BLOCKED | BLOCKED | BLOCKED | BLOCKED | — |",
                          publish.call_args[0][0])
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
            for platform in ("cuda", "enflame"):
                outputs = needs["perf-test-" + platform]["outputs"]
                for name in ("hybrid/default", "hybrid/forced-net", "unirunner/forced-net"):
                    coverage = json.loads(outputs["coverage"])
                    del coverage[name]
                    with patch.dict(outputs, coverage=json.dumps(coverage)), self.assertRaises(ValueError):
                        results.gate([platform], needs)


if __name__ == "__main__":
    unittest.main()
