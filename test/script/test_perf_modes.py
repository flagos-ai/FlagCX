"""Host-only tests for regular perf modes."""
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

if __package__:
    from .perf_test_common import (
        perf_evidence,
        CI, PLAN_ID, PerfTestCase, TRANSPORT_OVERRIDES, build_report_writer, config,
        ignore_test, plan, planned_driver, results, run_perf, run_perf_rank,
        timeout_wrapper_unsupported
    )
else:
    from perf_test_common import (
        perf_evidence,
        CI, PLAN_ID, PerfTestCase, TRANSPORT_OVERRIDES, build_report_writer, config,
        ignore_test, plan, planned_driver, results, run_perf, run_perf_rank,
        timeout_wrapper_unsupported
    )


class PerfModesTest(PerfTestCase):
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
            self.assertEqual({key for key, case in cases.items() if not case["exclusion"]},
                             {f"homo/default/{op}" for op in plan.OPERATIONS["homo"] if op != "gather"})
            for op in plan.OPERATIONS["homo"]:
                (Path(tmp) / ("perf_" + op)).touch(mode=0o755)
            for mode, variant in plan.execution_groups("kunlunxin"):
                if mode == "homo":
                    continue
                count = len(plan.OPERATIONS[mode])
                self.assertEqual(run_perf.run("kunlunxin", mode, variant, Path(tmp)), 0)
                reports = list((base / mode / variant).rglob("result.json"))
                self.assertEqual(len(reports), count)
                for path in reports:
                    result = json.loads(path.read_text())
                    self.assertEqual(result["status"], "BLOCKED")
                    self.assertIn("cudaLaunchHostFunc", result["reason"])
            launch.assert_not_called()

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
            for name in ("perf_plan.py", "run_perf_modes.sh", "perf_execution.py", "ignore_test.py",
                         "timeouts.sh", "timeout_helper.py"):
                shutil.copy(CI / name, root)
            # Advance a deterministic clock after each mode.
            with (root / "timeouts.sh").open("a") as f:
                f.write('\nflagcx_ci_now() { cat clock; }\n')
            (root / "sitecustomize.py").write_text(
                "import time\nfrom pathlib import Path\ntime.time = lambda: float(Path('clock').read_text())\n")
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
                           FLAGCX_CI_PERF_MODE_BUDGET="10s", FLAGCX_CI_MODE_DEADLINE="", PYTHONPATH=tmp)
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

    def test_linked_mode_or_variant_prevents_writes_before_launch(self):
        for relative in ("homo", "homo/default"):
            with self.subTest(relative=relative), planned_driver("cuda") as (root, base, cmd):
                external = root / "external"
                external.mkdir()
                link = base / relative
                link.parent.mkdir(exist_ok=True)
                link.symlink_to(external, target_is_directory=True)
                proc = subprocess.run(cmd, text=True, capture_output=True, timeout=15)
                self.assertEqual(proc.returncode, os.EX_CONFIG, proc.stderr)
                self.assertFalse((root / "launched").exists())
                self.assertEqual(list(external.iterdir()), [])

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
                    args, env = run_perf.build_command(plan.Invocation(platform, key, PLAN_ID), case, Path("/tmp/dir"), Path("binary"))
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
                                     None if mode == "homo" else ("NET" if variant == "forced-net" else "P2P"))
                    for var in (*TRANSPORT_OVERRIDES, "FLAGCX_UNIRUNNER_ALGO", "FLAGCX_UNIRUNNER_NSLICES",
                                "FLAGCX_HOSTID", "FLAGCX_CI_EXPECT_UNIRUNNER_KERNEL",
                                "FLAGCX_CI_PXN_RANKS_PER_NODE", "FLAGCX_FORCE_NET_SOCKET"):
                        if platform == "mthreads" and var == "FLAGCX_DMABUF_ENABLE":
                            self.assertEqual(env[var], "0")
                            self.assertIn("FLAGCX_DMABUF_ENABLE=0", args)
                        else:
                            self.assertNotIn(var, env)
                    self.assertEqual(args[args.index("-v") + 1], "1")
                    self.assertEqual(args[args.index("-b") + 1], "128M")
                    self.assertEqual(args[args.index("-e") + 1], "1G")
                    self.assertEqual("-r" in args, op in plan.ROOTED)
                    self.assertEqual("-o" in args, op in plan.REDUCTIONS)
                    if platform == "iluvatar":
                        self.assertEqual(env["FLAGCX_VMM_ENABLE"], "0")
                    self.assertEqual(env.get("FLAGCX_IB_DISABLE"), "0" if platform == "ppu" else None)
                    self.assertEqual(env.get("FLAGCX_P2P_TRANSPORT"),
                                     "accl" if platform == "ppu" and mode != "homo" else None)
                    self.assertEqual(env.get("FLAGCX_P2P_DISABLE") == "1", variant == "forced-net")
                    ascend_net = platform == "ascend" and variant == "forced-net"
                    self.assertEqual("FLAGCX_CI_ATTEMPT_FAILURE_HOOK" in env, ascend_net)
                    self.assertEqual(env.get("FLAGCX_IB_PCI_RELAXED_ORDERING"), "1" if ascend_net else None)

    def test_rank_cleans_late_mpi_overrides_before_exec(self):
        controls = {"FLAGCX_C2C_ALGO": "XML_INPUT", "FLAGCX_UNIRUNNER_ALGO": "7"}
        platform_env = dict(FLAGCX_IB_HCA="mlx5_0", FLAGCX_SOCKET_IFNAME="eth0")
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
                                        ("cuda", "default", "unirunner"), ("ascend", "forced-net", "unirunner"),
                                        ("mthreads", "default", "homo"), ("mthreads", "default", "hybrid"),
                                        ("mthreads", "default", "unirunner")):
            key = f"{mode}/{variant}/allgather"
            case = plan.inventory(platform, {})[key]
            with self.subTest(platform=platform, key=key), patch.dict(
                    os.environ, controls, PATH=os.environ["PATH"], clear=True):
                args, env = run_perf.build_command(plan.Invocation(platform, key, PLAN_ID), case, Path("/tmp/test"), Path(sys.executable))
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

    @unittest.skipUnless(shutil.which("c++"), "requires a C++ compiler")
    def test_rank_rejects_selectors_reintroduced_by_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = build_report_writer(root, "allgather")
            key = "homo/default/allgather"
            case = plan.inventory("cuda", {})[key]
            args, env = run_perf.build_command(plan.Invocation("cuda", key, PLAN_ID), case, root, binary)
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
            perf_evidence.samples(root, case, plan.Invocation("cuda", key, PLAN_ID))

    def test_regular_perf_rejects_unplanned_expectations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = build_report_writer(root, "allgather")
            for mode, suffix, value in (
                    ("homo", "UNIRUNNER_KERNEL", "1"), ("hybrid", "UNIRUNNER_KERNEL", "0"),
                    ("unirunner", "RUNNER_MODE", "HYBRID"), ("homo", "STREAM_VALUE", "0"),
                    ("hybrid", "LOCAL_P2P", "1"), ("homo", "PEER_TRANSPORT", "NET"),
                    ("homo", "API_RUNNER_EXTRA", "1"), ("hybrid", "FUTURE", "")):
                name = "FLAGCX_CI_EXPECT_" + suffix
                key = mode + "/default/allgather"
                case = plan.inventory("cuda", {})[key]
                args, env = run_perf.build_command(plan.Invocation("cuda", key, PLAN_ID), case, root, binary)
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

    def test_ascend_skips_only_hybrid_reductions(self):
        skipped = {f"hybrid/{variant}/{op}" for variant in ("default", "forced-net")
                   for op in ("allreduce", "reducescatter", "reduce")}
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
                self.assertFalse(missing.exists())
                summary = json.loads((base / "summary.json").read_text())
                self.assertIn("hybrid/default/allgather: INCOMPLETE", summary["errors"][0])
                self.assertIn("rank_reports_present=[0, 1, 2, 3]", summary["errors"][0])
                self.assertIn(f"last_bytes={1 << 30}", summary["errors"][0])
                self.assertIn("last_stage=measure", summary["errors"][0])

    def test_enflame_runs_only_eight_homo_operations(self):
        required = {"allreduce", "reducescatter", "reduce", "allgather", "alltoall",
                    "alltoallv", "broadcast", "sendrecv"}
        with planned_driver("enflame") as (root, base, cmd):
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            launches = (root / "launched").read_text().splitlines()
            self.assertCountEqual(launches, ["homo/default/" + op for op in required])
            self.assertEqual(proc.stdout.count("[PERF START]"), 8)
            reports = list(base.rglob("result.json"))
            self.assertEqual(len(reports), 44)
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
                for variant in ("default", "forced-net"):
                    self.assertEqual(summary["groups"][f"{mode}/{variant}"], dict(required=0, excluded=total))
            for key in ("hybrid/default/allreduce", "homo/default/gather", "homo/default/sendrecv"):
                path = base / key / "result.json"
                original = path.read_text()
                path.unlink()
                self.assertEqual(results.validate("enflame"), 1)
                path.write_text(original)


if __name__ == "__main__":
    unittest.main()
