"""Check effective host build arguments and isolated device-library CI builds."""

import json
import fnmatch
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github/scripts/common"
PLATFORMS = yaml.safe_load(
    (ROOT / ".github/configs/platforms.yml").read_text())["platforms"]
ASCEND_HELPER = "flagcx/adaptor/kernel/ascend/device_api_host_helpers.asc"

FAKE_MAKE = r'''
import json, os
from pathlib import Path
import sys
args = sys.argv[1:]
with open(os.environ["BUILD_MODE_LOG"], "a") as log:
    log.write(json.dumps({"args": args, "kernel": os.getenv("COMPILE_KERNEL"),
                          "gtest": os.getenv("FLAGCX_CI_REQUIRE_GTEST_PASS"),
                          "diagnostics": os.getenv("FLAGCX_CI_TEST_DIAGNOSTICS_AFTER")}) + "\n")
if os.getenv("FAIL_MAKE_TARGET") in args:
    sys.exit(7)
output = next((arg.split("=", 1)[1] for arg in args if arg.startswith("BUILDDIR=")), "")
if not output:
    sys.exit(0)
sources = os.environ["SELECTED_SOURCES"]
if "print_var" in args:
    mode = next(arg for arg in args if arg.startswith("COMPILE_KERNEL="))
    print("COMPILE_KERNEL: " + os.getenv("PRINT_KERNEL", mode.split("=", 1)[1]))
    print("DEVSRCFILES: " + sources)
elif "all" in args:
    output = Path(output)
    if os.getenv("MISSING_ARTIFACT") != "object":
        for source in sources.split():
            obj = output / "obj" / Path(source).with_suffix(".o")
            obj.parent.mkdir(parents=True, exist_ok=True)
            obj.write_bytes(b"device object")
    if os.getenv("MISSING_ARTIFACT") != "library":
        library = output / "lib/libflagcx.so"
        library.parent.mkdir(parents=True, exist_ok=True)
        library.write_bytes(b"linked library")
'''


class DeviceApiBuildModesTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.scripts = self.root / ".github/scripts/common"
        self.scripts.mkdir(parents=True)
        for name in ("run_unit_test.sh", "run_hardware_workload.sh",
                     "run_device_library_build.sh", "timeouts.sh", "ignore_test.py",
                     "filter_supplemental_tests.sh"):
            shutil.copy2(CI / name, self.scripts / name)
        self.executable(self.scripts / "run_with_timeout.sh", 'exec "$@"\n')
        self.tools = self.root / "tools"
        self.tools.mkdir()
        self.executable(self.tools / "make", FAKE_MAKE, sys.executable)
        self.executable(self.tools / "cmake", "exit 0\n")
        self.executable(self.tools / "nproc", "echo 1\n")
        mpi_bin = self.root / "mpi/bin"
        mpi_bin.mkdir(parents=True)
        self.executable(mpi_bin / "mpirun", "exit 0\n")
        self.log = self.root / "make.jsonl"
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith("FLAGCX_CI_") and key not in (
                        "BASH_ENV", "GTEST_FILTER", "MAKEFLAGS", "MAKEOVERRIDES")}
        self.env.update(
            GITHUB_WORKSPACE=str(self.root),
            PATH=f"{self.tools}:{os.environ['PATH']}",
            MPI_HOME=str(self.root / "mpi"),
            DEVICE_HOME=str(self.root / "sdk"),
            CCL_HOME=str(self.root / "sdk"),
            FLAGCX_CI_ASCEND_SHMEM="0",
            FLAGCX_CI_COVERAGE="0",
            FLAGCX_CI_WORKLOAD_BOUNDED="1",
            FLAGCX_CI_LOG_DIR=str(self.root / "logs"),
            BUILD_MODE_LOG=str(self.log),
            SELECTED_SOURCES=ASCEND_HELPER,
        )

    def executable(self, destination, body, interpreter="/bin/bash"):
        destination.write_text(f"#!{interpreter}\n" + body)
        destination.chmod(0o755)

    def platform(self, name, extra=""):
        directory = self.root / "platforms"
        directory.mkdir(exist_ok=True)
        script = directory / f"{name}.sh"
        original = ROOT / f".github/scripts/set_env/{name}.sh"
        script.write_text(
            f"source {shlex.quote(str(original))}\n"
            f"export PATH={shlex.quote(str(self.tools))}:$PATH\n"
            "flagcx_ci_prepare() { :; }\n"
            "flagcx_ci_validate_rdma() { :; }\n"
            "FLAGCX_CI_ASCEND_SHMEM_READY=1\n" + extra)
        return script

    def run_script(self, script, *args, **environment):
        return subprocess.run(
            ["bash", str(self.scripts / script), *map(str, args)],
            env={**self.env, **environment}, text=True, capture_output=True, timeout=20)

    def records(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_all_host_suites_build_library_and_tests_with_explicit_zero(self):
        for platform in PLATFORMS:
            with self.subTest(platform=platform):
                self.log.unlink(missing_ok=True)
                result = self.run_script("run_unit_test.sh", self.platform(platform),
                                         "device_api_host", COMPILE_KERNEL="1")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                records = self.records()
                self.assertEqual(len(records), 4, records)
                self.assertIn("unit", records[1]["args"])
                self.assertIn("run-unit", records[2]["args"])
                self.assertIn("signal-kernel-test", records[3]["args"])
                for record in records:
                    modes = [arg for arg in record["args"]
                             if arg.startswith("COMPILE_KERNEL=")]
                    self.assertEqual(modes, ["COMPILE_KERNEL=0"])
                    self.assertEqual(record["kernel"], "0")
                    self.assertNotIn("USE_SHMEM=1", record["args"])
                    if platform in ("cuda", "iluvatar", "metax"):
                        self.assertIn("FORCE_DEFAULT_PATH=1", record["args"])
                    if platform == "ppu" and "run-unit" in record["args"]:
                        self.assertEqual(record["diagnostics"], "2")

    def test_host_conflicts_fail_before_any_build(self):
        for stage in ("PROJECT", "TEST"):
            with self.subTest(stage=stage):
                script = self.platform("cuda", f"FLAGCX_CI_{stage}_MAKE_ARGS+=(COMPILE_KERNEL=1)\n")
                result = self.run_script("run_unit_test.sh", script, "device_api_host")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("conflicting argument: COMPILE_KERNEL=1", result.stderr)
                self.assertFalse(self.log.exists())

    def test_duplicate_zero_arguments_are_normalized(self):
        script = self.platform("cuda", """
FLAGCX_CI_PROJECT_MAKE_ARGS+=(COMPILE_KERNEL=0 COMPILE_KERNEL=0)
FLAGCX_CI_TEST_MAKE_ARGS+=(COMPILE_KERNEL=0 COMPILE_KERNEL=0)
""")
        result = self.run_script("run_unit_test.sh", script, "device_api_host")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for record in self.records():
            self.assertEqual(record["args"].count("COMPILE_KERNEL=0"), 1)

    def test_existing_device_suites_keep_kernel_and_backend_settings(self):
        for platform in PLATFORMS:
            if platform == "enflame":  # Device SDK coverage belongs to a later PR.
                continue
            suites = ["device_api", "device_api_unified_ir"]
            if platform == "hygon":
                suites += ["device_api_shmem", "device_api_unified_ir_shmem"]
            for suite in suites:
                with self.subTest(platform=platform, suite=suite):
                    result = subprocess.run(
                        ["bash", "-eu", "-c", '''
source "$1"
flagcx_ci_configure_suite "$2"
printf 'project:%s\\n' "${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}"
printf 'test:%s\\n' "${FLAGCX_CI_TEST_MAKE_ARGS[@]}"
''', "bash", str(self.platform(platform)), suite],
                        env=self.env, text=True, capture_output=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    for stage in ("project", "test"):
                        args = [line.split(":", 1)[1] for line in result.stdout.splitlines()
                                if line.startswith(stage + ":")]
                        self.assertIn("COMPILE_KERNEL=1", args)
                        self.assertNotIn("COMPILE_KERNEL=0", args)
                        if platform in ("ascend", "kunlunxin") or suite.endswith("_shmem"):
                            self.assertIn("USE_SHMEM=1", args)

    def library_build(self, **environment):
        script = self.platform("ascend", """
flagcx_ci_prepare() { exit 91; }
flagcx_ci_validate_rdma() { exit 92; }
flagcx_ci_configure_suite() { exit 93; }
flagcx_ci_skip_suite() { exit 94; }
""")
        return self.run_script("run_hardware_workload.sh", "ascend", "device-library-build",
                               script, "", FLAGCX_CI_REQUIRE_GTEST_PASS="1", **environment)

    def test_compile_only_workload_builds_fresh_default_backend_without_runtime_hooks(self):
        for _ in range(2):
            result = self.library_build()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Device library build passed:", result.stdout)
        records = self.records()
        self.assertEqual(len(records), 4)
        build_dirs = set()
        for record in records:
            args = record["args"]
            for expected in ("USE_ASCEND=1", "USE_SHMEM=0", "COMPILE_KERNEL=1"):
                self.assertIn(expected, args)
            self.assertIsNone(record["gtest"])
            self.assertNotIn("mpi", args)
            build_dirs.add(next(arg for arg in args if arg.startswith("BUILDDIR=")))
        self.assertEqual(len(build_dirs), 2)

    def test_compile_only_workload_rejects_empty_or_wrong_source_selection(self):
        for sources in ("", "   ", "unrelated/device.asc"):
            with self.subTest(sources=sources):
                result = self.library_build(SELECTED_SOURCES=sources)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("Device library build passed:", result.stdout)

    def test_compile_only_workload_rejects_wrong_mode_and_missing_artifacts(self):
        for environment, expected in (
                ({"PRINT_KERNEL": "0"}, "requires COMPILE_KERNEL=1"),
                ({"MISSING_ARTIFACT": "object"}, "Missing compiled device object"),
                ({"MISSING_ARTIFACT": "library"}, "Missing linked device-enabled library")):
            with self.subTest(environment=environment):
                result = self.library_build(**environment)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected, result.stderr)

    def test_make_failures_propagate_through_compile_only_workload(self):
        for target in ("print_var", "all"):
            with self.subTest(target=target):
                result = self.library_build(FAIL_MAKE_TARGET=target)
                self.assertEqual(result.returncode, 7, result.stdout + result.stderr)

    def test_container_accepts_compile_workload_without_a_suite(self):
        script = CI / "run_hardware_container.sh"
        for suite, expected in ((None, "FLAGCX_CI_IMAGE"),
                                ("device_api_host", "does not accept a unit-test suite")):
            with self.subTest(suite=suite):
                args = ["bash", str(script), "ascend", "device-library-build"]
                if suite is not None:
                    args.append(suite)
                result = subprocess.run(args, env=self.env, text=True,
                                        capture_output=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected, result.stderr)
                self.assertNotIn("Unknown hardware workload", result.stderr)

    def test_ascend_device_suite_builds_both_backends_before_running_tests(self):
        (self.root / "test/unittest/device_api").mkdir(parents=True)
        self.executable(self.scripts / "run_mpi_with_timeout.sh", "exit 0\n")
        script = self.platform("ascend")
        result = self.run_script("run_unit_test.sh", script, "device_api",
                                 FLAGCX_CI_REQUIRE_GTEST_PASS="1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        records = self.records()
        self.assertEqual(len(records), 4, records)
        for record in records[:2]:
            self.assertIn("USE_SHMEM=0", record["args"])
            self.assertIn("COMPILE_KERNEL=1", record["args"])
            self.assertIsNone(record["gtest"])
            self.assertTrue(any(arg.startswith("BUILDDIR=") for arg in record["args"]))
        for record in records[2:]:
            self.assertIn("USE_SHMEM=1", record["args"])
            self.assertIn("COMPILE_KERNEL=1", record["args"])
            self.assertNotIn("USE_SHMEM=0", record["args"])
            self.assertIsNone(record["gtest"])
        self.assertIn("mpi", records[3]["args"])

    def test_ascend_extra_default_build_is_scoped_to_ordinary_device_api(self):
        script = self.platform("ascend")
        for suite, coverage in (("device_api_host", "0"), ("device_api_unified_ir", "0"),
                                ("device_api", "1")):
            with self.subTest(suite=suite, coverage=coverage):
                result = subprocess.run(
                    ["bash", "-eu", "-c", 'source "$1"; flagcx_ci_before_build_project "$2" "$1"',
                     "bash", str(script), suite], env={**self.env, "FLAGCX_CI_COVERAGE": coverage},
                    capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertFalse(self.log.exists())

    def test_ascend_default_compile_failure_stops_device_suite(self):
        script = self.platform("ascend")
        result = self.run_script("run_unit_test.sh", script, "device_api", FAIL_MAKE_TARGET="all")
        self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
        self.assertEqual(len(self.records()), 2)
        self.assertTrue(all("USE_SHMEM=0" in row["args"] for row in self.records()))

    def test_workflow_uses_device_suites_and_defers_enflame(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/unit_tests_common.yml").read_text())
        self.assertNotIn("device_library_build", workflow["jobs"])
        job = workflow["jobs"]["unit_test"]
        self.assertIn("matrix", job["strategy"])
        step = next(step for step in job["steps"] if step.get("id") == "workload")
        self.assertIn("run_hardware_container.sh", step["run"])
        self.assertIn("unittest", step["run"])
        self.assertTrue(any(step.get("if") == "always()" and
                            step.get("uses", "").startswith("actions/upload-artifact@")
                            for step in job["steps"]))
        registry = yaml.safe_load((ROOT / ".github/configs/platforms.yml").read_text())
        self.assertTrue(any(
            fnmatch.fnmatch(".github/scripts/common/run_device_library_build.sh", pattern)
            for pattern in registry["shared_paths_watch"]))


if __name__ == "__main__":
    unittest.main()
