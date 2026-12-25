import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github/scripts/ci"


class AscendCiTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("timeout"), "GNU timeout is required")
    def test_inherited_gtest_policy_applies_only_to_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = {**os.environ, "BASH_ENV": "",
                   "FLAGCX_CI_REQUIRE_GTEST_PASS": "1",
                   "FLAGCX_CI_LOG_DIR": tmp,
                   "FLAGCX_CI_TEST_TIMEOUT": "10s"}
            build = subprocess.run(
                ["bash", "-c", '''
set -euo pipefail
source "$1/timeouts.sh"
for phase in build build-tests preflight import torch-build torch-coverage; do
  flagcx_ci_run "$phase" true
done
[[ "$FLAGCX_CI_REQUIRE_GTEST_PASS" == 1 ]]
''', "bash", str(CI)], env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            for output, expected in (("", 1),
                                     ("[  SKIPPED ] one test", 1),
                                     ("[  PASSED  ] 1 test.", 0)):
                with self.subTest(output=output):
                    runtime = subprocess.run(
                        ["bash", str(CI / "run_with_timeout.sh"),
                         "printf", "%s\\n", output], env=env,
                        capture_output=True, text=True, timeout=20)
                    self.assertEqual(runtime.returncode, expected,
                                     runtime.stdout + runtime.stderr)

    def script(self, path, body):
        path.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
        path.chmod(0o755)
        return path

    def test_kernel_config_tracks_each_successful_ascend_build(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiler = self.script(root / "bisheng", r'''
while [[ "$1" != -o ]]; do shift; done
out=$2
echo "${out##*/}" >> "$BUILD_LOG"
echo partial > "$out"
if [[ "${out##*/}" == "$FAIL_OBJECT" ]]; then exit 7; fi
echo "$*" > "$out"
''')
            log = root / "commands"
            objects = ["device_api.o", "device_ir.o"]
            env = {k: v for k, v in os.environ.items() if not k.startswith("USE_")
                   and k not in ("MAKEFLAGS", "MAKEOVERRIDES", "BASH_ENV")}

            def build(backend, target="all", fail="", sdk="sdk", soc="Ascend910_9382"):
                log.write_text("")
                result = subprocess.run(
                    ["make", "-k", "-j2", "USE_ASCEND=1", "COMPILE_KERNEL=1", target,
                     f"DEVICE_COMPILER={compiler}", f"BUILDDIR={root}",
                     f"DEVICE_API_BACKEND={backend}", f"DEVICE_HOME={root / sdk}",
                     f"ASCEND_SOC={soc}", f"SHMEM_HOME={root / 'shmem'}"],
                    cwd=ROOT / "test/kernel/ascend", capture_output=True, text=True,
                    env={**env, "BUILD_LOG": str(log), "FAIL_OBJECT": fail}, timeout=20)
                self.assertEqual(result.returncode, 2 if fail else 0,
                                 result.stdout + result.stderr)
                built = sorted(log.read_text().splitlines())
                for name in built:
                    obj = root / "obj" / name
                    if name == fail:
                        self.assertFalse(obj.exists())
                        self.assertFalse(Path(str(obj) + ".config").exists())
                    else:
                        self.assertIn(obj.with_suffix(".asc").name, obj.read_text().split())
                        self.assertIn("-DFLAGCX_COMM_TRAITS_" + backend.upper(),
                                      obj.read_text())
                return built

            self.assertEqual(build("default"), objects)
            self.assertEqual(build("default"), [])
            for obj in objects:
                self.assertEqual(build("shmem", obj), [obj])
            self.assertEqual(build("shmem"), [])
            self.assertEqual(build("default"), objects)
            for obj in objects:
                with self.subTest(failed=obj):
                    self.assertEqual(build("shmem", fail=obj), objects)
                    self.assertEqual(build("shmem"), [obj])
                    self.assertEqual(build("shmem"), [])
                    self.assertEqual(build("default", obj, fail=obj), [obj])
                    self.assertEqual(build("shmem"), [obj])
                    self.assertEqual(build("default"), objects)
            self.assertEqual(build("default", sdk="sdk2"), objects)
            self.assertEqual(build("default", sdk="sdk2", soc="Ascend910B"), objects)
            self.assertEqual(build("default", sdk="sdk2", soc="Ascend910B"), [])

    def test_traits_build_is_standalone_and_tracks_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compiler = self.script(root / "compiler", r"""
echo "$*" >> "$BUILD_LOG"
while [[ "$1" != -o ]]; do shift; done
case "$2" in
  *.o) touch "$2" ;;
  *) printf '%s\n' '#!/bin/sh' 'exit "${PROBE_STATUS:-0}"' > "$2"
     chmod +x "$2" ;;
esac
""")
            log = root / "commands"

            def make(goal, *, backend="default", soc="Ascend910_9382", status=0):
                log.write_text("")
                result = subprocess.run(
                    ["make", goal, "USE_ASCEND=1", "COMPILE_KERNEL=1",
                     f"DEVICE_COMPILER={compiler}", f"CXX={compiler}",
                     f"BUILDDIR={root}", f"DEVICE_HOME={root / 'sdk'}",
                     f"DEVICE_API_BACKEND={backend}", f"ASCEND_SOC={soc}"],
                    cwd=ROOT / "test/kernel/ascend", capture_output=True, text=True,
                    env={**os.environ, "MAKEFLAGS": "", "BASH_ENV": "",
                         "BUILD_LOG": str(log), "PROBE_STATUS": str(status)}, timeout=20)
                should_fail = backend != "default" or (goal == "device_api_traits_run" and status)
                self.assertEqual(result.returncode, 2 if should_fail else 0, result.stdout + result.stderr)
                if backend != "default":
                    self.assertIn("require DEVICE_API_BACKEND=default", result.stderr)
                return log.read_text().splitlines()

            compile_cmd, link = make("device_api_traits_build", status=7)
            self.assertIn("device_api_traits.asc", compile_cmd.split())
            self.assertIn("-DFLAGCX_COMM_TRAITS_DEFAULT", compile_cmd)
            self.assertIn("-lascendcl", link.split())
            self.assertNotIn("-lshmem", link.split())
            self.assertEqual(make("device_api_traits_run"), [])
            self.assertEqual(make("device_api_traits_run", status=7), [])
            changed, _ = make("device_api_traits_run", soc="Ascend910B")
            self.assertIn("--npu-soc=Ascend910B", changed)
            self.assertEqual(make("device_api_traits_build", backend="shmem"), [])

    def test_traits_use_default_with_or_without_shmem(self):
        for ready in (True, False):
            with self.subTest(ready=ready), tempfile.TemporaryDirectory() as tmp:
                platform, env = self.ascend_environment(Path(tmp), shmem=ready)
                result = subprocess.run(
                    ["bash", "-eu", "-c", """
source "$1"
flagcx_ci_configure_suite device_api_traits
[[ "$FLAGCX_CI_DEVICE_API_BACKEND" == default ]]
[[ " ${FLAGCX_CI_PROJECT_MAKE_ARGS[*]} " == *" COMPILE_KERNEL=1 "* ]]
[[ " ${FLAGCX_CI_TEST_MAKE_ARGS[*]} " == *" COMPILE_KERNEL=1 "* ]]
""", "bash", str(platform)], env=env, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)

    def ascend_environment(self, tmp, *, shmem):
        scripts = tmp / "scripts"
        (scripts / "set_env").mkdir(parents=True)
        (scripts / "ci").mkdir()
        platform = scripts / "set_env/ascend.sh"
        shutil.copy2(ROOT / ".github/scripts/set_env/ascend.sh", platform)
        shutil.copy2(CI / "rdma_static_preflight.sh",
                     scripts / "ci/rdma_static_preflight.sh")
        if shmem:
            shutil.copy2(CI / "check_shmem.sh", scripts / "ci/check_shmem.sh")
        else:
            # Model the detector's failure even on runners with SHMEM installed.
            self.script(scripts / "ci/check_shmem.sh", "exit 1\n")
        sdk = tmp / "shmem"
        (sdk / "include/device").mkdir(parents=True)
        (sdk / "include/shmem.h").touch()
        (sdk / "lib").mkdir()
        (sdk / "lib/libshmem.so").touch()
        return platform, {**os.environ, "BASH_ENV": "", "SHMEM_HOME": str(sdk),
                          "GITHUB_STEP_SUMMARY": str(tmp / "summary"),
                          "FLAGCX_CI_ASCEND_SHMEM": "1"}

    def test_device_api_suites_enable_detected_shmem(self):
        with tempfile.TemporaryDirectory() as tmp:
            platform, env = self.ascend_environment(Path(tmp), shmem=True)
            for suite in ("device_api", "device_api_unified_ir"):
                with self.subTest(suite=suite):
                    result = subprocess.run(
                        ["bash", "-eu", "-c", '''
source "$1"
flagcx_ci_configure_suite "$2"
echo "backend:$FLAGCX_CI_DEVICE_API_BACKEND"
printf 'ranks:%s legacy-ir:%s\\n' "$UNIFIED_IR_NP" "$FLAGCX_CI_DEVICE_API_IR"
printf 'sdk:%s\\n' "$SHMEM_HOME"
''', "bash", str(platform), suite],
                        env=env, capture_output=True, text=True, timeout=10,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("backend:shmem", result.stdout.splitlines())
                    self.assertIn("ranks:4 legacy-ir:0", result.stdout)
                    self.assertIn(f"sdk:{env['SHMEM_HOME']}", result.stdout)
                    self.assertIn("cann-shmem backend enabled", result.stderr)

    def test_detected_shmem_is_scoped_to_device_api_suites(self):
        # A detected wheel must not flip the whole matrix to the shmem
        # backend: the other suites grade default-backend contracts, and the
        # symmem VMM cases skip themselves under FLAGCX_TEST_ALLOCATOR_SHMEM.
        with tempfile.TemporaryDirectory() as tmp:
            platform, env = self.ascend_environment(Path(tmp), shmem=True)
            for suite in ("core", "rma", "symmem", "p2p", "device_api_host"):
                with self.subTest(suite=suite):
                    result = subprocess.run(
                        ["bash", "-eu", "-c", '''
source "$1"
flagcx_ci_configure_suite "$2"
echo "backend:${FLAGCX_CI_DEVICE_API_BACKEND:-}"
printf 'project:%s\\n' "${FLAGCX_CI_PROJECT_MAKE_ARGS[*]}"
printf 'tests:%s\\n' "${FLAGCX_CI_TEST_MAKE_ARGS[*]}"
''', "bash", str(platform), suite],
                        env=env, capture_output=True, text=True, timeout=10,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("backend:", result.stdout.splitlines())
                    self.assertIn("project:USE_ASCEND=1\n", result.stdout)
                    self.assertNotIn("DEVICE_API_BACKEND=shmem", result.stdout)

    def run_unified_ir(self, tmp, failed_label=""):
        platform, env = self.ascend_environment(tmp, shmem=True)
        scripts = tmp / ".github/scripts/ci"
        scripts.mkdir(parents=True)
        shutil.copy2(CI / "ignore_test.py", scripts / "ignore_test.py")
        (tmp / "test/unittest/device_api").mkdir(parents=True)
        capture = tmp / "calls.jsonl"
        mpi = tmp / "mpi"
        mpi.write_text(f"#!{sys.executable}\n" + '''
import json, os, sys
with open(os.environ["CAPTURE"], "a") as out:
    out.write(json.dumps({"label": os.environ["FLAGCX_CI_MPI_LABEL"],
                         "args": sys.argv[1:]}) + "\\n")
sys.exit(7 if os.environ["FLAGCX_CI_MPI_LABEL"] == os.environ["FAIL_LABEL"] else 0)
''')
        mpi.chmod(0o755)
        source = (CI / "run_unit_test.sh").read_text()
        functions = source[source.index("flagcx_ci_backend() {"):
                           source.index("if ! declare -p FLAGCX_CI_IBUC_ENV")]
        functions += source[source.index("flagcx_ci_device_api_intra_only() {"):
                           source.index("run_suite() {")]
        command = '''set -euo pipefail
source "$ENV_SCRIPT"
flagcx_ci_configure_suite "$SUITE"
''' + functions + '\nrun_device_api_unified_ir\n'
        env = {key: value for key, value in env.items()
               if not key.startswith("FLAGCX_CI_") and key != "UNIFIED_IR_NP"}
        env.update(ENV_SCRIPT=str(platform), SET_ENV_SCRIPT=str(platform),
                   PROJECT_ROOT=str(tmp), SUITE="device_api_unified_ir",
                   FLAGCX_CI_ASCEND_SHMEM="1",
                   FLAGCX_CI_DEVICE_API_SHMEM_INTRANODE_ONLY="0",
                   FLAGCX_CI_IGNORE_TEST="{}", FLAGCX_CI_DEVICE_API_MPI_RUNNER=str(mpi),
                   CAPTURE=str(capture), FAIL_LABEL=failed_label)
        result = subprocess.run(["bash", "-c", command], env=env,
                                capture_output=True, text=True, timeout=15)
        calls = [json.loads(line) for line in capture.read_text().splitlines()] \
            if capture.exists() else []
        return result, calls

    def test_unified_ir_shmem_runs_the_four_shared_matrix_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, calls = self.run_unified_ir(Path(tmp))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("cann-shmem backend enabled", result.stderr)
        self.assertEqual([call["label"] for call in calls], [
            "unified IR intra", "unified IR inter",
            "unified IR intra forced fallback", "unified IR inter forced fallback"])
        for call in calls:
            inter = " inter" in call["label"]
            forced = "forced fallback" in call["label"]
            apps = [[]]
            for arg in call["args"]:
                if arg == ":":
                    apps.append([])
                else:
                    apps[-1].append(arg)
            self.assertEqual(len(apps), 2 if inter else 1)
            for node, app in enumerate(apps):
                self.assertEqual(app.count("-np"), 1)
                self.assertEqual(app[app.index("-np") + 1], "2" if inter else "4")
                self.assertIn("build/bin/test_device_ir_unified_" +
                              ("inter" if inter else "intra"), app)
                for setting in ("FLAGCX_GDA_ENABLE=0", "FLAGCX_USE_HETERO_COMM=0",
                                "FLAGCX_VMM_ENABLE=1"):
                    self.assertEqual(app.count(setting), 1)
                contexts = (2 if inter else 1) if forced else 4
                self.assertEqual([arg for arg in app if arg.startswith("FLAGCX_TEST_CONTEXTS=")],
                                 [f"FLAGCX_TEST_CONTEXTS={contexts}"])
                for setting in ("FLAGCX_TEST_SIGNAL_SKEW=256", "FLAGCX_TEST_SIGNAL_REPEATS=2"):
                    self.assertEqual(app.count(setting), int(forced))
                self.assertEqual(app.count("FLAGCX_DEVICE_ONE_SIDED_FORCE_NET=1"),
                                 int(forced))
                self.assertEqual(app[-8:], ["-b", "1K", "-e",
                                           "2K" if forced else "16M",
                                           "-f", "2", "-R", "1"])
                if inter:
                    for setting in ("FLAGCX_HOSTID", "NCCL_HOSTID"):
                        self.assertIn(f"{setting}=node{node}", app)

    def test_unified_ir_shmem_inter_failures_propagate(self):
        for label, count in (("unified IR inter", 2),
                             ("unified IR inter forced fallback", 4)):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                result, calls = self.run_unified_ir(Path(tmp), label)
                self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
                self.assertEqual(len(calls), count)
                self.assertEqual(calls[-1]["label"], label)

    def test_device_api_suites_require_detected_shmem(self):
        # MC952 review P2: these suites certify the cann-shmem backend, so a
        # missing or disabled runtime fails before the build instead of
        # producing a green job that grades only the IPC-gated cases.
        for detected, enabled in ((False, "1"), (True, "0")):
            with self.subTest(detected=detected, enabled=enabled):
                with tempfile.TemporaryDirectory() as tmp:
                    platform, env = self.ascend_environment(Path(tmp), shmem=detected)
                    env["FLAGCX_CI_ASCEND_SHMEM"] = enabled
                    for suite in ("device_api", "device_api_unified_ir"):
                        result = subprocess.run(
                            ["bash", "-eu", "-c", '''
source "$1"
rc=0
flagcx_ci_configure_suite "$2" || rc=$?
printf 'rc:%s\\n' "$rc"
printf 'project:%s\\n' "${FLAGCX_CI_PROJECT_MAKE_ARGS[*]}"
printf 'tests:%s\\n' "${FLAGCX_CI_TEST_MAKE_ARGS[*]}"
printf 'ranks:%s legacy-ir:%s\\n' "$UNIFIED_IR_NP" "$FLAGCX_CI_DEVICE_API_IR"
''', "bash", str(platform), suite],
                            env=env, capture_output=True, text=True, timeout=10,
                        )
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn("rc:1", result.stdout)
                        for stage in ("project", "tests"):
                            self.assertIn(f"{stage}:USE_ASCEND=1\n", result.stdout)
                        self.assertNotIn("DEVICE_API_BACKEND=shmem", result.stdout)
                        self.assertNotIn("COMPILE_KERNEL=1", result.stdout)
                        self.assertIn("ranks:1 legacy-ir:0", result.stdout)
                        self.assertIn("requires cann-shmem", result.stderr)
                        summary = Path(env["GITHUB_STEP_SUMMARY"])
                        if enabled == "1":
                            self.assertIn("::warning title=Ascend shmem backend not exercised",
                                          result.stderr)
                            self.assertIn("cann-shmem runtime not found", summary.read_text())
                        else:
                            self.assertNotIn("cann-shmem backend enabled", result.stderr)
                            self.assertFalse(summary.exists())

    def test_missing_shmem_does_not_block_metadata_or_unrelated_suites(self):
        with tempfile.TemporaryDirectory() as tmp:
            platform, env = self.ascend_environment(Path(tmp), shmem=False)
            result = subprocess.run(
                ["bash", "-eu", "-c", '''
source "$1"
flagcx_ci_configure_suite core
printf '%s\\n' "${FLAGCX_CI_PROJECT_MAKE_ARGS[*]}"
''', "bash", str(platform)],
                env=env, capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "USE_ASCEND=1\n")

    def test_rma_runner_and_symmem_use_shared_suite_runner(self):
        result = subprocess.run(
            ["bash", "-c",
             'set -e; source "$1"; '
             'if declare -F flagcx_ci_run_suite_override >/dev/null; then '
             'exit 1; fi',
             "bash", str(ROOT / ".github/scripts/set_env/ascend.sh")],
            env={**os.environ, "BASH_ENV": ""},
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_runner_isolates_collectives_and_preserves_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            binary = self.script(tmp / "runner_mpi_tests", '''
[[ "$1" == --gtest_list_tests ]]
if [[ "$2" == --gtest_filter=FlagCXCollTest.AllReduce ]]; then
  printf 'FlagCXCollTest.\n  AllReduce\n'
else
  printf 'FlagCXCollTest.\n  AllGather\n  AllReduce\n'
fi
''')
            launcher = self.script(tmp / "mpirun", '''
printf '%s\n' "$*" >> "$COMMAND_LOG"
[[ "$*" != *FlagCXCollTest.AllGather* ]] || exit 7
''')
            log = tmp / "commands"
            env = {**os.environ, "BASH_ENV": "", "COMMAND_LOG": str(log),
                   "FLAGCX_CI_MPIRUN": str(launcher), "FLAGCX_CI_LOG_DIR": str(tmp)}
            result = subprocess.run(
                ["bash", str(CI / "run_ascend_runner_mpi.sh"), "-np", "4", str(binary)],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
            self.assertIn("FlagCXCollTest.AllGather", log.read_text())
            self.assertIn("FlagCXCollTest.AllReduce", log.read_text())
            self.assertNotIn("OtherTest", log.read_text())
            log.unlink()
            result = subprocess.run(
                ["bash", str(CI / "run_ascend_runner_mpi.sh"), "-np", "4", str(binary),
                 "--gtest_filter=FlagCXCollTest.AllReduce"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(log.read_text().splitlines()), 1)

    def test_runner_skips_only_the_affected_ascend_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ci = tmp / "ci"
            ci.mkdir()
            shutil.copy2(CI / "run_ascend_runner_mpi.sh",
                         ci / "run_ascend_runner_mpi.sh")
            shutil.copy2(CI / "ignore_test.py", ci / "ignore_test.py")
            for shared in ("run_runner_mpi.sh", "timeouts.sh"):
                shutil.copy2(CI / shared, ci / shared)
            self.script(ci / "run_mpi_with_timeout.sh",
                        'printf "%s\\n" "$*" >> "$COMMAND_LOG"\n')
            tools = tmp / "tools"
            tools.mkdir()
            self.script(tools / "timeout", 'shift 2\nexec "$@"\n')
            binary = self.script(tmp / "runner_mpi_tests", '''
[[ "$1" == --gtest_list_tests ]]
printf 'FlagCXCollTest.\n  AllGather\n  AllReduce\n  AlltoAllvAsymmetric\n  Reduce\n  ReduceScatter\n'
''')
            log = tmp / "commands"
            env = {**os.environ, "BASH_ENV": "", "COMMAND_LOG": str(log),
                   "PATH": f"{tools}:{os.environ['PATH']}",
                   "FLAGCX_CI_IGNORE_TEST": (
                       '{"runner":[{"test":"FlagCXCollTest.AlltoAllvAsymmetric",'
                       '"modes":["runner default"],"reason":"HCCL failure"},'
                       '{"test":"FlagCXCollTest.AllReduce",'
                       '"modes":["runner heterogeneous","runner forced NET"],'
                       '"reason":"C2C failure"},'
                       '{"test":"FlagCXCollTest.Reduce",'
                       '"modes":["runner heterogeneous","runner forced NET"],'
                       '"reason":"C2C failure"},'
                       '{"test":"FlagCXCollTest.ReduceScatter",'
                       '"modes":["runner heterogeneous","runner forced NET"],'
                       '"reason":"C2C failure"}]}'
                   )}
            for label in ("runner default", "runner heterogeneous",
                          "runner forced NET"):
                with self.subTest(label=label):
                    log.write_text("")
                    result = subprocess.run(
                        ["bash", str(ci / "run_ascend_runner_mpi.sh"),
                         "-np", "4", str(binary)],
                        env={**env, "FLAGCX_CI_MPI_LABEL": label},
                        capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, 0,
                                     result.stdout + result.stderr)
                    commands = log.read_text()
                    self.assertIn("FlagCXCollTest.AllGather", commands)
                    self.assertNotIn("OtherTest", commands)
                    if label == "runner default":
                        self.assertNotIn("FlagCXCollTest.AlltoAllvAsymmetric",
                                         commands)
                        for test in ("AllReduce", "Reduce", "ReduceScatter"):
                            self.assertIn(f"FlagCXCollTest.{test}", commands)
                    else:
                        self.assertIn("FlagCXCollTest.AlltoAllvAsymmetric",
                                      commands)
                        for test in ("AllReduce", "Reduce", "ReduceScatter"):
                            self.assertNotIn(f"FlagCXCollTest.{test}", commands)
                    self.assertIn("Skipping", result.stdout)

    def test_rma_unit_failure_does_not_hide_ipc_or_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            scripts = tmp / ".github/scripts/ci"
            scripts.mkdir(parents=True)
            for name in ("ignore_test.py", "timeouts.sh"):
                shutil.copyfile(CI / name, scripts / name)
            self.script(scripts / "run_with_timeout.sh", 'exec "$@"\n')
            self.script(scripts / "run_ascend_diagnostics.sh", """
test -f "$FLAGCX_CI_SUITE_CONTROL/ready"
echo "$FLAGCX_CI_SUITE_CONTROL" > "$COMMAND_LOG.control"
""")
            self.script(
                scripts / "filter_supplemental_tests.sh",
                'printf "%s\\n" "$1"\n',
            )
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            self.script(bin_dir / "cmake", 'exit 0\n')
            self.script(bin_dir / "make", '''
printf '%s\n' "$*" >> "$COMMAND_LOG"
[[ "$*" != *run-unit* ]] || exit 7
[[ "$*" != *run-mpi-ipc* ]] || exit 8
''')
            platform = self.script(tmp / "ascend.sh", '''
FLAGCX_CI_PROJECT_MAKE_ARGS=(USE_ASCEND=1)
FLAGCX_CI_TEST_MAKE_ARGS=(USE_ASCEND=1)
export MPI_HOME=/nonexistent
flagcx_ci_validate_rdma() { return 0; }
''')
            log = tmp / "commands"
            result = subprocess.run(
                ["bash", str(CI / "run_unit_test.sh"), str(platform), "rma"],
                env={**os.environ, "BASH_ENV": "", "GITHUB_WORKSPACE": str(tmp),
                     "COMMAND_LOG": str(log), "PATH": f"{bin_dir}:{os.environ['PATH']}"},
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("run-mpi-ipc", log.read_text())
            self.assertIn("run-mpi-net", log.read_text())
            self.assertIn("unit=7 IPC=8 network=0", result.stderr)
            control = Path((tmp / "commands.control").read_text().strip())
            self.assertFalse(control.exists())

    def test_check_shmem_finds_the_python_wheel_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            site = tmp / "site"
            package = site / "shmem"
            (package / "include" / "device").mkdir(parents=True)
            (package / "include" / "shmem.h").write_text("")
            (package / "libshmem.so").write_text("")
            (package / "version.info").write_text(
                "SHMEM Version : 1.6.0\nCANN Version : 9.0.0\n")
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            # The wheel is found through site.getsitepackages(), so the fake
            # python3 is what points the probe at the temporary tree. The fake
            # bisheng keeps the device-compile gate out of this layout test.
            self.script(bin_dir / "python3", f'printf "%s\\n" "{site.as_posix()}"\n')
            self.script(bin_dir / "bisheng", 'exit 0\n')
            env = {**os.environ, "BASH_ENV": "",
                   "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}
            for name in ("SHMEM_HOME", "DEVICE_HOME"):
                env.pop(name, None)
            result = subprocess.run(
                ["bash", str(CI / "check_shmem.sh")],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(Path(result.stdout.strip()), package)
            self.assertIn("CANN Version : 9.0.0", result.stderr)

    @unittest.skipUnless(shutil.which("make"), "GNU make is required")
    def test_strict_shmem_build_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            sdk = Path(tmp) / "shmem"
            for directory, variable in ((".", "INCLUDEDIR"),
                                        ("test/kernel/ascend", "ALL_INCLUDES"),
                                        ("bindings/ir/ascend", "CLANG_FLAGS")):
                for strict in ("0", "1"):
                    with self.subTest(directory=directory, strict=strict):
                        result = subprocess.run([
                            "make", "-s", "-f", "Makefile", "-f", "-", "show-includes",
                            "USE_ASCEND=1", "COMPILE_KERNEL=1", "DEVICE_API_BACKEND=shmem",
                            f"SHMEM_HOME={sdk}", f"BUILDDIR={tmp}/build",
                            "DEVICE_COMPILER=/bin/true", "BISHENG=/bin/true"],
                            cwd=ROOT / directory, env=dict(os.environ, FLAGCX_SHMEM_STRICT=strict),
                            input=f'show-includes:\n\t@echo "$({variable})"\n',
                            capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        paths = result.stdout.replace("-I", " ").split()
                        for path in ("include/device", "src/device", "src"):
                            self.assertIn(str(sdk / path), paths)
                        self.assertEqual("shmem_compat" in result.stdout, strict == "0")

    def test_strict_shmem_excludes_repo_and_requires_native_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp)
            (package / "include/device").mkdir(parents=True)
            (package / "include/shmem.h").touch()
            (package / "libshmem.so").touch()
            engine = package / "src/device/gm2gm/engine"
            engine.mkdir(parents=True)
            (engine / "shmem_device_udma.hpp").touch()
            log = package / "args"
            self.script(package / "bisheng", f'echo "$*" > "{log}"\nexit 1\n')
            env = {**os.environ, "BASH_ENV": "", "FLAGCX_SHMEM_STRICT": "1",
                   "SHMEM_HOME": tmp, "DEVICE_HOME": tmp,
                   "PATH": f"{tmp}{os.pathsep}{os.environ['PATH']}"}
            cmd = ["bash", str(CI / "check_shmem.sh")]
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing shmemi_host_device_constant.h", result.stderr)
            self.assertFalse(log.exists())
            (package / "src/host_device").mkdir()
            (package / "src/host_device/shmemi_host_device_constant.h").touch()
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(f"-I{package}/src/device", log.read_text())
            self.assertNotIn("shmem_compat", log.read_text())

    def test_check_shmem_requires_a_device_compilable_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            site = tmp / "site"
            package = site / "shmem"
            (package / "include" / "device").mkdir(parents=True)
            (package / "include" / "shmem.h").write_text("")
            (package / "libshmem.so").write_text("")
            (package / "version.info").write_text("SHMEM Version : 1.6.0\n")
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            self.script(bin_dir / "python3", f'printf "%s\\n" "{site.as_posix()}"\n')
            log = tmp / "bisheng.log"
            log.write_text("")
            # The probe compiles through the vendor roots and then the
            # shmem_compat fallback, so its argv is the contract under test.
            self.script(bin_dir / "bisheng",
                        'printf "%s\\n" "$*" >> "$BISHENG_LOG"\n'
                        'exit "${FAKE_BISHENG_RC:-0}"\n')
            env = {**os.environ, "BASH_ENV": "",
                   "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                   "BISHENG_LOG": str(log)}
            for name in ("SHMEM_HOME", "DEVICE_HOME"):
                env.pop(name, None)
            result = subprocess.run(
                ["bash", str(CI / "check_shmem.sh")],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            argv = log.read_text()
            self.assertIn(f"-I{package}/src/device", argv)
            self.assertIn(
                f"-I{ROOT}/flagcx/adaptor/shmem/shmem_compat/src/device", argv)
            self.assertIn("shmem_compat fallback", result.stderr)
            result = subprocess.run(
                ["bash", str(CI / "check_shmem.sh")],
                env={**env, "FAKE_BISHENG_RC": "1"},
                capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("cannot compile a device translation unit",
                          result.stderr)

    def shmem_harness(self, tmp):
        scripts = tmp / ".github/scripts"
        (scripts / "set_env").mkdir(parents=True)
        (scripts / "ci").mkdir()
        for name in ("check_shmem.sh", "rdma_static_preflight.sh"):
            shutil.copy2(CI / name, scripts / "ci" / name)
        shutil.copyfile(ROOT / ".github/scripts/set_env/ascend.sh",
                        scripts / "set_env/ascend.sh")
        return scripts / "set_env/ascend.sh"

    def run_configure_suite(self, env_script, suite, env):
        return subprocess.run(
            ["bash", "-c",
             'set -euo pipefail; source "$1"; flagcx_ci_configure_suite "$2"; '
             'printf "P:%s\\n" "${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}"; '
             'printf "T:%s\\n" "${FLAGCX_CI_TEST_MAKE_ARGS[@]}"; '
             'echo "DEVICE_API_BACKEND=${FLAGCX_CI_DEVICE_API_BACKEND:-}"; '
             'echo "NP:${UNIFIED_IR_NP:-}"; '
             'echo "API_INTER:${FLAGCX_CI_DEVICE_API_INTER:-}"; '
             'echo "IR_INTER:${FLAGCX_CI_DEVICE_IR_INTER:-}"',
             "bash", str(env_script), suite],
            env=env, capture_output=True, text=True,
        )

    def test_device_api_suites_require_cann_shmem(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            env_script = self.shmem_harness(tmp)
            site = tmp / "site"
            package = site / "shmem"
            (package / "include" / "device").mkdir(parents=True)
            (package / "include" / "shmem.h").write_text("")
            (package / "libshmem.so").write_text("")
            (package / "version.info").write_text("CANN Version : 9.0.0\n")
            found_bin = tmp / "found-bin"
            found_bin.mkdir()
            self.script(found_bin / "python3",
                        f'printf "%s\\n" "{site.as_posix()}"\n')
            self.script(found_bin / "bisheng", 'exit 0\n')
            missing_bin = tmp / "missing-bin"
            missing_bin.mkdir()
            self.script(missing_bin / "python3",
                        'printf "%s\\n" "/nonexistent-site"\n')
            base = {k: v for k, v in os.environ.items()
                    if k not in ("SHMEM_HOME", "FLAGCX_CI_ASCEND_SHMEM",
                                 "FLAGCX_CI_ASCEND_SHMEM_READY")}
            base.update(BASH_ENV="", DEVICE_HOME=str(tmp), CCL_HOME=str(tmp))
            missing = {**base, "PATH": f"{missing_bin}:{os.environ['PATH']}"}
            for suite in ("device_api", "device_api_unified_ir"):
                with self.subTest(suite=suite, case="missing"):
                    result = self.run_configure_suite(env_script, suite, missing)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("requires cann-shmem", result.stderr)
                    self.assertNotIn("DEVICE_API_BACKEND=shmem", result.stdout)
                with self.subTest(suite=suite, case="disabled"):
                    result = self.run_configure_suite(
                        env_script, suite,
                        {**missing, "FLAGCX_CI_ASCEND_SHMEM": "0"})
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("requires cann-shmem", result.stderr)
                    self.assertNotIn("DEVICE_API_BACKEND=shmem", result.stdout)
            found = {**base, "PATH": f"{found_bin}:{os.environ['PATH']}"}
            for suite in ("device_api", "device_api_unified_ir"):
                with self.subTest(suite=suite, case="found"):
                    result = self.run_configure_suite(env_script, suite, found)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    for prefix in ("P:", "T:"):
                        self.assertIn(prefix + "COMPILE_KERNEL=1", result.stdout)
                    self.assertIn("NP:4", result.stdout)
                    self.assertIn("API_INTER:1", result.stdout)
                    self.assertIn("IR_INTER:0", result.stdout)
                    self.assertIn("DEVICE_API_BACKEND=shmem", result.stdout)

    def test_diagnostic_replay_respects_suite_stop(self):
        for suite in ("p2p", "symmem"):
            for status, count in ((7, 2), (125, 1), (130, 1), (143, 1)):
                with self.subTest(suite=suite, status=status), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    (root / "attempt-1.log").write_text("SIGSEGV")
                    (root / "ready").touch()
                    shutil.copy(CI / "run_ascend_diagnostics.sh", root)
                    shutil.copy(CI / "timeouts.sh", root)
                    self.script(root / "gdb", "exit 1")
                    for wrapper in ("run_with_timeout.sh", "run_mpi_with_timeout.sh"):
                        self.script(root / wrapper, """
echo replay >> calls
if [[ "$STATUS" != 7 ]]; then
    rm -f "$FLAGCX_CI_SUITE_CONTROL/ready"
    if [[ "$STATUS" != 125 ]]; then touch "$FLAGCX_CI_SUITE_CONTROL/cancelled-$STATUS"; fi
fi
exit "$STATUS"
""")
                    env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", STATUS=str(status),
                               GITHUB_WORKSPACE=tmp, FLAGCX_CI_LOG_DIR=tmp, FLAGCX_CI_SUITE_CONTROL=tmp)
                    result = subprocess.run(["bash", "run_ascend_diagnostics.sh", suite], cwd=root,
                                            env=env, capture_output=True, text=True, timeout=5)
                    self.assertEqual(result.returncode, status, result.stderr)
                    self.assertEqual((root / "calls").read_text().splitlines(), ["replay"] * count)

    def test_no_crash_does_not_start_debugger(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                ["bash", str(CI / "run_ascend_diagnostics.sh"), "p2p"],
                env={**os.environ, "BASH_ENV": "", "FLAGCX_CI_LOG_DIR": tmp, "GITHUB_WORKSPACE": str(ROOT)},
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("No SIGSEGV", result.stdout)
            self.assertEqual(list(Path(tmp).iterdir()), [])



if __name__ == "__main__":
    unittest.main()
