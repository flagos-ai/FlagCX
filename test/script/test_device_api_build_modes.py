"""Check effective host build arguments and isolated device-library CI builds."""

import json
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
CI = ROOT / ".github/scripts/ci"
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
                          "timeout": os.getenv("FLAGCX_CI_TEST_TIMEOUT"),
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



class DeviceQualifierTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("clang++"), "Clang preprocessor required")
    def test_native_and_exported_pointer_qualifiers(self):
        # Only the vendor includes are stubbed. Expand the actual public
        # header separately for each compiler pass, including the CAST target.
        devices = {
            "NVIDIA": "__CUDACC__", "PPU": "__HGGCCC__", "DU": "__HIPCC__",
            "ENFLAME": "__TOPSCC__", "MUSA": "__MUSACC__", "KUNLUNXIN": "__xpu__",
            "METAX": "__MACACC__", "ILUVATAR": "FLAGCX_ILUVATAR_DEVICE_COMPILE",
            "ASCEND": "__CCE_IS_AICORE__",
        }
        header = ROOT / "flagcx/adaptor/include/device_utils.h"
        probe = r"""
#include "device_utils.h"
#define STRING_(...) #__VA_ARGS__
#define STRING(...) STRING_(__VA_ARGS__)
native STRING(FLAGCX_DEVICE_GLOBAL_PTR)
param STRING(FLAGCX_IR_GLOBAL_PTR)
result STRING(FLAGCX_IR_GLOBAL_RETURN_PTR)
cast STRING(FLAGCX_IR_GLOBAL_PTR_CAST(void, p))
offset STRING(FLAGCX_IR_OFFSET_TYPE)
descriptor STRING(FLAGCX_DEVICE_REQUIRES_LOCAL_NET_DESCRIPTOR)
"""
        pairs = (("HOST_DECORATOR", "HOST_FUNC"), ("DEVICE_DECORATOR", "DEVICE_FUNC"),
                 ("GLOBAL_DECORATOR", "GLOBAL_FUNC"),
                 ("DEVICE_INLINE_DECORATOR", "DEVICE_INLINE_FUNC"),
                 ("HOST_DEVICE_INLINE", "HOST_DEVICE_INLINE_FUNC"),
                 ("DEVICE_CONSTANT_DECORATOR", "CONSTANT_MEMORY"),
                 ("SHARED_DECORATOR", "SCRATCHPAD_MEMORY"))
        for old, new in pairs:
            probe += f"{old} STRING(FLAGCX_{old})\n{new} STRING(FLAGCX_{new})\n"
        with tempfile.TemporaryDirectory() as tmp:
            for line in header.read_text().splitlines():
                if line.startswith("#include ") and "stdint.h" not in line:
                    stub = Path(tmp) / line.split()[1][1:-1]
                    stub.parent.mkdir(parents=True, exist_ok=True)
                    stub.touch()
            for device, marker in devices.items():
                for mode in ("host", "native", "bitcode"):
                    with self.subTest(device=device, mode=mode):
                        flags = [f"-DUSE_{device}_ADAPTOR"]
                        if mode != "host":
                            flags.append(f"-D{marker}")
                        if mode == "bitcode":
                            flags.append("-D__clang_llvm_bitcode_lib__")
                        output = subprocess.check_output(
                            ["clang++", "-std=c++11", "-E", "-P", "-x", "c++",
                             "-I", tmp, "-I", str(header.parent), *flags, "-"],
                            input=probe, text=True)
                        values = dict(line.split(' "', 1) for line in output.splitlines()
                                      if ' "' in line and line.endswith('"'))
                        values = {key: value[:-1] for key, value in values.items()}
                        xpu = device == "KUNLUNXIN" and mode != "host"
                        gm = device == "ASCEND" and mode != "host"
                        as1 = ((device == "ILUVATAR" and mode != "host") or
                               (xpu and mode == "bitcode"))
                        param = "__attribute__((address_space(1)))" if as1 else ""
                        result = param or ("__global_ptr__" if xpu else "")
                        self.assertEqual(values["native"], "__gm__" if gm else
                                         "__global_ptr__" if xpu else "")
                        self.assertEqual(values["param"], param)
                        self.assertEqual(values["result"], result)
                        self.assertEqual(values["cast"].replace(" ", ""),
                                         f"(({result}void*)(p))")
                        self.assertEqual(values["descriptor"], str(int(xpu)))
                        self.assertEqual(values["offset"],
                                         "int64_t" if xpu and as1 else "size_t")
                        for old, new in pairs:
                            self.assertNotEqual(values[new], "FLAGCX_" + new)
                            self.assertEqual(values[old], values[new])


class PerfBackendBuildTest(unittest.TestCase):
    def test_parallel_backend_switch_and_retry(self):
        # Run the actual perf dispatcher and NVIDIA leaf against a compiler
        # that logs every rebuild and can leave a partial output on failure.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "include").mkdir()
            (root / "include/nccl_device.h").touch()
            (root / "include/nccl.h").write_text(
                "#define NCCL_MAJOR 2\n#define NCCL_MINOR 29\n")
            compiler = root / "compiler"
            compiler.write_text("""#!/bin/sh
set -eu
while [ "$1" != -o ]; do
  if [ "$1" = -MF ]; then : > "$2"; fi
  shift
done
name=${2##*/}
echo "$name" >> "$BUILD_LOG"
echo partial > "$2"
if [ "$name" = "$FAIL_OUTPUT" ]; then exit 1; fi
echo complete > "$2"
""")
            compiler.chmod(0o755)
            log = root / "log"
            bins = ["perf_allreduce_intranode", "perf_multi_fifo"]
            args = ["make", "-j4", "USE_NVIDIA=1", "COMPILE_KERNEL=1",
                    f"CCL_HOME={root}", f"BUILDDIR={root}",
                    f"KERNEL_OBJ_DIR={root}/kernels/obj", f"DEVICE_COMPILER={compiler}",
                    f"CXX={compiler}", *(str(root / "bin" / b) for b in bins)]

            def build(backend, *extra, fail=""):
                log.write_text("")
                result = subprocess.run(
                    [*args, f"DEVICE_API_BACKEND={backend}", *extra],
                    cwd=ROOT / "test/perf/device_api", text=True, capture_output=True,
                    env=dict(os.environ, BUILD_LOG=str(log), FAIL_OUTPUT=fail), timeout=45)
                self.assertEqual(result.returncode == 0, not fail,
                                 result.stdout + result.stderr)
                return log.read_text().splitlines()

            for backend in ("ccl", "default", "ccl", "shmem", "default"):
                with self.subTest(backend=backend):
                    expected = ["device_api.o", *bins]
                    if backend == "shmem":
                        expected.extend(["dlink_api.o", "nvshmem_state_sync.o"])
                    self.assertCountEqual(build(backend), expected)
                    self.assertEqual(build(backend), [])
                    if backend == "shmem":
                        build(backend, "SHMEM_HOME=/other/sdk", fail="dlink_api.o")
                        retry = build(backend, "SHMEM_HOME=/other/sdk")
                        self.assertIn("dlink_api.o", retry)
                        self.assertNotIn("device_api.o", retry)
                        self.assertTrue(set(bins).issubset(retry))
                        self.assertEqual(build(backend, "SHMEM_HOME=/other/sdk"), [])
            self.assertCountEqual(build("default", "DEVICE_LINK=-lchanged"), bins)
            self.assertCountEqual(build("default", "DEVICE_HOME=/new/sdk"),
                                  ["device_api.o", *bins])
            self.assertCountEqual(build("default", "DEVICE_HOME=/new/sdk",
                                        "CCL_HOME=/new/ccl"), ["device_api.o", *bins])
            build("ccl", fail="device_api.o")
            self.assertCountEqual(build("ccl"), ["device_api.o", *bins])
            build("default", fail=bins[0])
            self.assertIn(bins[0], build("default"))

            # Switching DU must refresh the separately compiled host objects
            # without introducing NVSHMEM's dlink or state-sync objects.
            (root / "lib").mkdir()
            (root / "lib/libdushmem_device.a").touch()
            args.remove("USE_NVIDIA=1")
            args.extend(["USE_DU=1", f"SHMEM_HOME={root}"])
            for backend in ("default", "shmem", "default"):
                with self.subTest(platform="du", backend=backend):
                    self.assertCountEqual(build(backend), [
                        "tools.o", "device_api.o", *(b + ".o" for b in bins), *bins])
                    self.assertEqual(build(backend), [])
            self.assertCountEqual(build("default", "DEVICE_LINK=-lchanged"), bins)


class DeviceApiBuildModesTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.scripts = self.root / ".github/scripts/ci"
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
        # Keep MUSA's MPI discovery from prepending /usr/bin ahead of fake make.
        mpi_bin = self.root / "mpi/bin"
        mpi_bin.mkdir(parents=True)
        self.executable(mpi_bin / "mpirun", "exit 1\n")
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
                self.assertIn("unit-build", records[1]["args"])
                self.assertNotIn("unit", records[1]["args"])
                self.assertIn("run-unit", records[2]["args"])
                self.assertIn("signal-kernel-test", records[3]["args"])
                for record in records:
                    modes = [arg for arg in record["args"]
                             if arg.startswith("COMPILE_KERNEL=")]
                    self.assertEqual(modes, ["COMPILE_KERNEL=0"])
                    self.assertEqual(record["kernel"], "0")
                    self.assertNotIn("DEVICE_API_BACKEND=shmem", record["args"])
                    if platform in ("cuda", "iluvatar", "metax"):
                        self.assertIn("DEVICE_API_BACKEND=default", record["args"])
                    if platform == "ppu" and "run-unit" in record["args"]:
                        self.assertEqual(record["diagnostics"], "2")

    def test_default_host_suite_selects_completion_tests(self):
        # Exercise the real Makefile. In particular, Enflame has no full
        # cleanup fixture but must still build and run the Net preflight test.
        for platform in ("NVIDIA", "PPU", "DU", "MUSA", "METAX", "ILUVATAR",
                         "ASCEND", "KUNLUNXIN", "ENFLAME"):
            with self.subTest(platform=platform):
                commands = subprocess.run(
                    ["make", "-nB", "run-unit", f"USE_{platform}=1",
                     "DEVICE_API_BACKEND=default", "COMPILE_KERNEL=0"],
                    cwd=ROOT / "test/unittest/device_api", check=True,
                    capture_output=True, text=True).stdout
                no_net = platform in ("ASCEND", "KUNLUNXIN", "ENFLAME")
                self.assertEqual("test_default_net_requirements.cpp -o" in commands, no_net)
                self.assertEqual("-DFLAGCX_TEST_DEFAULT_NO_NET" in commands, no_net)
                self.assertEqual("test_dev_comm_cleanup.cpp -o" in commands,
                                 platform != "ENFLAME")
                self.assertRegex(commands, r"GTEST_DEATH_TEST_STYLE=threadsafe .*/test_dev_comm_cleanup")

    def test_symmem_signal_preflight_matches_backend(self):
        for platform, backend, no_net in (
                ("ASCEND", "default", True), ("ASCEND", "shmem", False),
                ("KUNLUNXIN", "default", True), ("KUNLUNXIN", "shmem", False),
                ("ENFLAME", "default", True), ("ENFLAME", "ccl", False),
                ("NVIDIA", "default", False), ("DU", "default", False),
                ("PPU", "default", False), ("MUSA", "default", False),
                ("METAX", "default", False), ("ILUVATAR", "default", False)):
            with self.subTest(platform=platform, backend=backend):
                commands = subprocess.run(
                    ["make", "-nB", "all", f"USE_{platform}=1",
                     f"DEVICE_API_BACKEND={backend}"],
                    cwd=ROOT / "test/unittest/symmem", check=True,
                    capture_output=True, text=True).stdout
                compile_cmd = next(line for line in commands.splitlines()
                                   if "coll_sym_register.cpp -o" in line)
                self.assertEqual("-DFLAGCX_TEST_DEFAULT_NO_NET" in compile_cmd, no_net)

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
            if platform in ("cuda", "ppu", "ascend", "hygon", "metax", "iluvatar", "mthreads"):
                suites.append("device_api_traits")
            if platform == "hygon":
                suites += ["device_api_shmem", "device_api_unified_ir_shmem"]
            for suite in suites:
                with self.subTest(platform=platform, suite=suite):
                    result = subprocess.run(
                        ["bash", "-eu", "-c", '''
source "$1"
flagcx_ci_configure_suite "$2"
echo "backend:$FLAGCX_CI_DEVICE_API_BACKEND"
printf 'project:%s\\n' "${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}"
printf 'test:%s\\n' "${FLAGCX_CI_TEST_MAKE_ARGS[@]}"
''', "bash", str(self.platform(platform)), suite],
                        env=self.env, text=True, capture_output=True, timeout=10)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    shmem = (suite.endswith("_shmem") or
                             platform in ("ascend", "kunlunxin"))
                    backend = "shmem" if shmem else "default"
                    self.assertIn(f"backend:{backend}", result.stdout.splitlines())
                    for stage in ("project", "test"):
                        args = [line.split(":", 1)[1] for line in result.stdout.splitlines()
                                if line.startswith(stage + ":")]
                        self.assertIn("COMPILE_KERNEL=1", args)
                        self.assertNotIn("COMPILE_KERNEL=0", args)
                        self.assertFalse(any(a.startswith("DEVICE_API_BACKEND") for a in args))

    def test_traits_suite_builds_and_runs_selected_platform(self):
        for platform, directory, target in (
            ("cuda", "nvidia", "device_api_traits_gpu_ci"),
            ("ppu", "ppu", "device_api_traits_run"),
            ("ascend", "ascend", "device_api_traits_run"),
            ("hygon", "du", "device_api_traits_run"),
            ("metax", "maca", "device_api_traits_run"),
            ("iluvatar", "iluvatar", "device_api_traits_run"),
            ("mthreads", "musa", "device_api_traits_run"),
        ):
            script = self.platform(platform)
            backend = "shmem" if platform == "ascend" else "default"
            for fail in ("", "device_api_traits_build", target):
                with self.subTest(platform=platform, fail=fail):
                    self.log.unlink(missing_ok=True)
                    result = self.run_script("run_unit_test.sh", script, "device_api_traits",
                                             FAIL_MAKE_TARGET=fail)
                    self.assertEqual(result.returncode == 0, not fail, result.stdout + result.stderr)
                    calls = [r["args"] for r in self.records()]
                    expected = ["device_api_traits_build"]
                    if fail != expected[0]:
                        expected.append(target)
                    self.assertEqual(len(calls), 1 + len(expected), calls)
                    for args in calls:
                        self.assertIn("COMPILE_KERNEL=1", args)
                        self.assertIn(f"DEVICE_API_BACKEND={backend}", args)
                    for args, goal in zip(calls[1:], expected):
                        self.assertEqual(args[:3],
                                         ["-C", str(self.root / "test/kernel" / directory), goal])

    def test_cuda_device_api_mpi_build_timeout(self):
        for suite in ("device_api", "device_api_unified_ir"):
            with self.subTest(suite=suite):
                self.log.unlink(missing_ok=True)
                # Stop after recording the test build, before launching MPI.
                result = self.run_script("run_unit_test.sh", self.platform("cuda"),
                                         suite, FAIL_MAKE_TARGET="mpi")
                self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
                self.assertEqual([r["timeout"] for r in self.records()], ["15m", "10m"])

    def test_cuda_build_test_timeout_precedence_and_scope(self):
        common = {"FLAGCX_CI_BUILD_TEST_TIMEOUT": "675s"}
        cuda = {"FLAGCX_CI_CUDA_BUILD_TEST_TIMEOUT": "725s"}
        for platform, overrides, expected in (
            ("cuda", {}, "10m"),
            ("cuda", common, "675s"),
            ("cuda", {**common, **cuda}, "725s"),
            ("ppu", cuda, "10m"),
            ("ascend", {**common, **cuda}, "675s"),
        ):
            with self.subTest(platform=platform, overrides=overrides):
                self.log.unlink(missing_ok=True)
                result = self.run_script("run_unit_test.sh", self.platform(platform),
                                         "device_api_traits", **overrides)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                # Project build, traits build, traits execution.
                self.assertEqual([r["timeout"] for r in self.records()],
                                 ["15m", expected, expected])

    def test_unknown_traits_platform_fails_before_build(self):
        script = self.platform("cuda")
        unknown = script.rename(script.with_name("unknown.sh"))
        result = self.run_script("run_unit_test.sh", unknown, "device_api_traits")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("Unsupported traits platform: unknown", result.stderr)
        self.assertFalse(self.log.exists())

    def test_device_backend_overrides_inherited_makeflags_and_matches_mpi(self):
        # Use real Make in both directories, including a recursive kernel build.
        suite_dir = self.root / "test/unittest/device_api"
        suite_dir.mkdir(parents=True)
        self.executable(self.tools / "make", 'exec "$REAL_MAKE" "$@"\n')
        for directory in (self.root, suite_dir):
            (directory / "Makefile").write_text(
                'all mpi mpi-api mpi-unified-ir kernel:\n'
                '\t@echo "$@ $(origin DEVICE_API_BACKEND) $(DEVICE_API_BACKEND) $(CI_KEEP)" >> "$(BUILD_MODE_LOG)"\n'
                'mpi mpi-api mpi-unified-ir: kernel-build\n'
                'kernel-build:\n'
                '\t@$(MAKE) kernel\n')
        for runner in ("run_mpi_with_timeout.sh", "run_device_api_checked.py"):
            self.executable(self.scripts / runner, 'echo "$@" >> "$MPI_LOG"\n')
        mpi_log = self.root / "mpi.log"
        for suite in ("device_api", "device_api_unified_ir"):
            for backend in ("default", "shmem", "ccl"):
                entry = suite + ("_shmem" if backend == "shmem" else "")
                with self.subTest(suite=entry, backend=backend):
                    script = self.platform("hygon")
                    if backend == "ccl":
                        # Exercise the runtime contract without enabling a CUDA CCL job.
                        script = self.platform("cuda", """
flagcx_ci_configure_suite() {
  FLAGCX_CI_DEVICE_API_BACKEND=ccl
  FLAGCX_CI_PROJECT_MAKE_ARGS+=(COMPILE_KERNEL=1)
  FLAGCX_CI_TEST_MAKE_ARGS+=(COMPILE_KERNEL=1)
}
""")
                    self.log.write_text("")
                    mpi_log.write_text("")
                    inherited = "shmem" if backend == "default" else "default"
                    result = self.run_script(
                        "run_unit_test.sh", script, entry, REAL_MAKE=shutil.which("make"),
                        DEVICE_API_BACKEND="ccl" if backend == "shmem" else backend,
                        MPI_LOG=str(mpi_log),
                        MAKEFLAGS=f"-s -- DEVICE_API_BACKEND={inherited} CI_KEEP=yes")
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    goal = "mpi"
                    if backend == "default":
                        goal = "mpi-api" if suite == "device_api" else "mpi-unified-ir"
                    targets = ["all", "kernel", goal]
                    self.assertCountEqual(self.log.read_text().splitlines(),
                                          [f"{target} command line {backend} yes"
                                           for target in targets])
                    calls = mpi_log.read_text().splitlines()
                    self.assertTrue(calls)
                    expected = ("1", "0", "asymmetric") if backend == "default" else (
                        "0", "1", "symmetric")
                    for call in calls:
                        for app in call.split(" : "):
                            for name, value in zip(("FLAGCX_USE_HETERO_COMM", "FLAGCX_VMM_ENABLE",
                                                    "FLAGCX_TEST_WIN_MODE"), expected):
                                self.assertEqual([a for a in app.split() if a.startswith(name + "=")],
                                                 [f"{name}={value}"])

    def test_invalid_device_backend_stops_before_make_or_mpi(self):
        self.executable(self.scripts / "run_mpi_with_timeout.sh", 'touch "$BUILD_MODE_LOG"\n')
        cases = [
            ("device_api", "", "", "Missing or invalid"),
            ("device_api", "unknown", "", "Missing or invalid"),
            ("device_api_shmem", "default", "", "Inconsistent"),
            ("device_api_unified_ir_shmem", "ccl", "", "Inconsistent"),
            ("device_api_traits", "shmem", "", "Inconsistent"),
        ]
        for stage in ("PROJECT", "TEST"):
            for arg in ("DEVICE_API_BACKEND=default", "DEVICE_API_BACKEND:=shmem",
                        " DEVICE_API_BACKEND +=ccl", "DEVICE_API_BACKEND?=default",
                        "FORCE_DEFAULT_PATH=0", "FORCE_DEFAULT_PATH=1", "USE_SHMEM=0",
                        "PPU_VENDOR_DEVICE_API=1", "ENFLAME_DEVICE_API=1"):
                cases.append(("device_api", "default",
                              f'FLAGCX_CI_{stage}_MAKE_ARGS+=("{arg}")', "Unexpected"))
        for suite, backend, extra, error in cases:
            with self.subTest(suite=suite, backend=backend, extra=extra):
                choice = f"FLAGCX_CI_DEVICE_API_BACKEND={backend}" if backend else ":"
                script = self.platform("cuda", f"""
flagcx_ci_configure_suite() {{
  {choice}
  {extra}
}}
""")
                result = self.run_script("run_unit_test.sh", script, suite,
                                         FLAGCX_CI_DEVICE_API_BACKEND="default")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
                self.assertFalse(self.log.exists())

    def library_build(self, **environment):
        script = self.platform("ascend", """
flagcx_ci_prepare() { exit 91; }
flagcx_ci_validate_rdma() { exit 92; }
flagcx_ci_configure_suite() { exit 93; }
flagcx_ci_skip_suite() { exit 94; }
""")
        return self.run_script("run_hardware_workload.sh", "ascend", "device-library-build",
                               script, "", FLAGCX_CI_REQUIRE_GTEST_PASS="1", **environment)

    def test_compile_only_workload_builds_fresh_shmem_backend_without_runtime_hooks(self):
        for _ in range(2):
            result = self.library_build()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Device library build passed:", result.stdout)
        records = self.records()
        self.assertEqual(len(records), 4)
        build_dirs = set()
        for record in records:
            args = record["args"]
            for expected in ("USE_ASCEND=1", "DEVICE_API_BACKEND=shmem", "COMPILE_KERNEL=1"):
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

    def test_ascend_device_suite_builds_isolated_shmem_library_before_running_tests(self):
        (self.root / "test/unittest/device_api").mkdir(parents=True)
        mpi_log = self.root / "mpi.log"
        self.executable(self.scripts / "run_mpi_with_timeout.sh", 'echo "$@" >> "$MPI_LOG"\n')
        script = self.platform("ascend")
        result = self.run_script("run_unit_test.sh", script, "device_api",
                                 MPI_LOG=str(mpi_log),
                                 MAKEFLAGS="DEVICE_API_BACKEND=ccl", DEVICE_API_BACKEND="ccl",
                                 FLAGCX_CI_REQUIRE_GTEST_PASS="1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        records = self.records()
        self.assertEqual(len(records), 4, records)
        for record in records[:2]:
            self.assertIn("DEVICE_API_BACKEND=shmem", record["args"])
            self.assertIn("COMPILE_KERNEL=1", record["args"])
            self.assertIsNone(record["gtest"])
            self.assertTrue(any(arg.startswith("BUILDDIR=") for arg in record["args"]))
        for record in records[2:]:
            self.assertIn("DEVICE_API_BACKEND=shmem", record["args"])
            self.assertIn("COMPILE_KERNEL=1", record["args"])
            self.assertNotIn("DEVICE_API_BACKEND=default", record["args"])
            self.assertIsNone(record["gtest"])
        self.assertIn("mpi", records[3]["args"])
        for arg in ("FLAGCX_USE_HETERO_COMM=0", "FLAGCX_VMM_ENABLE=1",
                    "FLAGCX_TEST_WIN_MODE=symmetric"):
            self.assertIn(arg, mpi_log.read_text().split())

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

    def test_ascend_shmem_compile_failure_stops_device_suite(self):
        script = self.platform("ascend")
        result = self.run_script("run_unit_test.sh", script, "device_api", FAIL_MAKE_TARGET="all")
        self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
        self.assertEqual(len(self.records()), 2)
        self.assertTrue(all("DEVICE_API_BACKEND=shmem" in row["args"] for row in self.records()))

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
        self.assertIn(".github/scripts/ci/run_device_library_build.sh",
                      registry["shared_paths_watch"])


if __name__ == "__main__":
    unittest.main()
