import ast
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
from unittest.mock import patch

if __package__:
    from .test_iluvatar_runner_ci import timeout_wrapper_unsupported
else:
    from test_iluvatar_runner_ci import timeout_wrapper_unsupported

REPO_ROOT = Path(__file__).resolve().parents[2]
HANDLER = REPO_ROOT / ".github/scripts/ci/run_kunlunxin_workload.sh"


def load_kunlunxin_ignore_config():
    return yaml.safe_load(
        (REPO_ROOT / ".github/configs/kunlunxin.yml").read_text()
    )["ignore_test"]


class KunlunXinUnitDispatchTest(unittest.TestCase):
    def test_ignore_config_is_owned_by_platform_yaml(self):
        config = (REPO_ROOT / ".github/configs/kunlunxin.yml").read_text()
        self.assertIn("ignore_test:", config)
        self.assertTrue(load_kunlunxin_ignore_config()["phases"])

    def test_unified_ir_includes_s16(self):
        config = load_kunlunxin_ignore_config()
        env = {
            **os.environ,
            "FLAGCX_CI_IGNORE_TEST": json.dumps(config),
        }
        helper = REPO_ROOT / ".github/scripts/ci/ignore_test.py"
        s16 = subprocess.run(
            [sys.executable, str(helper), "case", "device_api_unified_ir", "S16"],
            env=env, check=True, capture_output=True, text=True,
        )
        s17 = subprocess.run(
            [sys.executable, str(helper), "case", "device_api_unified_ir", "S17"],
            env=env, check=True, capture_output=True, text=True,
        )
        self.assertEqual(s16.stdout, "\n")
        self.assertEqual(s17.stdout, "\n")
        self.assertFalse(any(
            entry.get("suite") == "device_api_unified_ir"
            and entry.get("name") == "whole-suite"
            for entry in config["phases"]
        ))

    def test_device_group_and_heap_size_can_be_overridden(self):
        result = subprocess.run(
            ["bash", "-c", 'set -euo pipefail; source "$1"; '
             'printf "%s\\n" "$FLAGCX_ADAPTOR" "$XSHMEM_SYMMETRIC_SIZE"; '
             'printf "%s\\n" "${FLAGCX_CI_UNIFIED_IR_MPI_ARGS[@]}"',
             "bash", str(REPO_ROOT / ".github/scripts/set_env/kunlunxin.sh")],
            env={**os.environ, "FLAGCX_CI_KUNLUNXIN_DEVICES": "0,1,2,3",
                 "XSHMEM_SYMMETRIC_SIZE": "8589934592"},
            check=True, capture_output=True, text=True,
        )
        self.assertEqual(
            result.stdout.splitlines(),
            ["klx", "8589934592", "-x", "XPU_VISIBLE_DEVICES=0,1,2,3"],
        )

    def run_mock_suite(self, suite, failed_label, *, unified_ir_platform=None,
                       extra_env=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ci = root / ".github/scripts/ci"
            ci.mkdir(parents=True)
            for name in ("run_unit_test.sh", "filter_supplemental_tests.sh",
                         "ignore_test.py", "timeouts.sh"):
                shutil.copyfile(REPO_ROOT / ".github/scripts/ci" / name, ci / name)
            symmem_script = root / "test/script/symmem_test.sh"
            symmem_script.parent.mkdir(parents=True)
            shutil.copyfile(REPO_ROOT / "test/script/symmem_test.sh", symmem_script)
            binaries = root / "bin"
            binaries.mkdir()
            probe = (
                '#!/bin/bash\n'
                'label=${FLAGCX_CI_MPI_LABEL:-${FLAGCX_CI_TEST_LABEL:-build}}\n'
                'if [[ $label == *"-engine perf "* ]]; then\n'
                '  printf "%s|%s|%s\\n" "$label" "${LD_LIBRARY_PATH%%:*}" "$*" >> "$CALL_LOG"\n'
                'else\n'
                '  printf "%s|%s\\n" "$label" "$*" >> "$CALL_LOG"\n'
                'fi\n'
                'if [[ "$label" == "$FAIL_LABEL" ]]; then exit 7; fi\n'
            )
            for executable in (binaries / "make", binaries / "cmake",
                               ci / "run_mpi_with_timeout.sh",
                               ci / "run_device_api_checked.py",
                               ci / "run_runner_mpi.sh",
                               root / "test/unittest/symmem/build/bin/symmem_unit_tests"):
                executable.parent.mkdir(parents=True, exist_ok=True)
                executable.write_text(probe)
                executable.chmod(0o755)
            (ci / "run_with_timeout.sh").write_text('#!/bin/bash\nexec "$@"\n')
            (ci / "run_with_timeout.sh").chmod(0o755)
            platform = root / "kunlunxin.sh"
            (root / "test/unittest" / suite).mkdir(parents=True, exist_ok=True)
            platform.write_text(
                'MPI_HOME="$GITHUB_WORKSPACE/mpi"\n'
                'FLAGCX_CI_PROJECT_MAKE_ARGS=(USE_KUNLUNXIN=1)\n'
                'FLAGCX_CI_TEST_MAKE_ARGS=(USE_KUNLUNXIN=1)\n'
                'FLAGCX_CI_TEST_BOTH_P2P_ENGINES=${FLAGCX_CI_TEST_BOTH_P2P_ENGINES:-1}\n'
                'if [[ -n "${TEST_P2P_OVERRIDE:-}" ]]; then\n'
                '  FLAGCX_CI_PROJECT_MAKE_ARGS+=(USE_SHARED_P2P_ENGINE="$TEST_P2P_OVERRIDE")\n'
                '  FLAGCX_CI_TEST_MAKE_ARGS+=(USE_SHARED_P2P_ENGINE="$TEST_P2P_OVERRIDE")\n'
                'fi\n'
                'FLAGCX_CI_RUNNER_NP=4\n'
                'FLAGCX_CI_NODE_NP=4\n'
                'FLAGCX_CI_INTRA_NP=4\n'
                'FLAGCX_CI_KUNLUNXIN_DEVICES=${FLAGCX_CI_KUNLUNXIN_DEVICES:-0,1,2,3}\n'
                'export XSHMEM_SYMMETRIC_SIZE=8589934592\n'
                'FLAGCX_CI_NODE1_MPI_ARGS=(-x FLAGCX_HOSTID=node0)\n'
                'FLAGCX_CI_NODE2_MPI_ARGS=(-x FLAGCX_HOSTID=node1)\n'
                'export FLAGCX_ADAPTOR=klx\n'
                'flagcx_ci_validate_rdma() { return 0; }\n'
            )
            if unified_ir_platform is not None:
                platform = root / f"{unified_ir_platform}.sh"
                platform.write_text(
                    'source "$REAL_PLATFORM_ENV"\n'
                    'flagcx_ci_prepare() { :; }\n'
                    'flagcx_ci_validate_rdma() { :; }\n'
                    'flagcx_ci_build_suite_override() { FLAGCX_CI_BUILD_SUITE_OVERRIDE_HANDLED=0; }\n'
                    'flagcx_ci_run_suite_override() { FLAGCX_CI_RUN_SUITE_OVERRIDE_HANDLED=0; }\n'
                )
                (root / 'test/unittest/device_api').mkdir(parents=True, exist_ok=True)
            config = load_kunlunxin_ignore_config()
            log = root / "calls"
            env = {**os.environ, "GITHUB_WORKSPACE": str(root),
                   "PATH": f"{binaries}:{os.environ['PATH']}",
                   "CALL_LOG": str(log), "FAIL_LABEL": failed_label,
                   "FLAGCX_CI_COVERAGE": "0", "GTEST_FILTER": "*",
                   "FLAGCX_CI_IGNORE_TEST": json.dumps(config)}
            if unified_ir_platform is not None:
                env.update(
                    REAL_PLATFORM_ENV=str(REPO_ROOT / f'.github/scripts/set_env/{unified_ir_platform}.sh'),
                    MPI_HOME=str(root / 'mpi'),
                    FLAGCX_CI_IGNORE_TEST=json.dumps(yaml.safe_load(
                        (REPO_ROOT / f'.github/configs/{unified_ir_platform}.yml').read_text()
                    )['ignore_test']),
                    FLAGCX_CI_DEVICE_API_SHMEM_INTRANODE_ONLY='0',
                    FLAGCX_CI_KUNLUNXIN_DEVICES='0,1,2,3',
                    XSHMEM_SYMMETRIC_SIZE='8589934592',
                )
            env.pop('DEVICE_API_BACKEND', None)
            env.pop("USE_SHARED_P2P_ENGINE", None)
            env.pop("FLAGCX_CI_TEST_BOTH_P2P_ENGINES", None)
            if extra_env and 'DEVICE_API_BACKEND' in extra_env:
                with platform.open('a') as script:
                    script.write('flagcx_ci_configure_suite() {\n'
                                 ' FLAGCX_CI_DEVICE_API_BACKEND=$DEVICE_API_BACKEND\n'
                                 '}\n')
            env.update(extra_env or {})
            result = subprocess.run(
                ["bash", str(ci / "run_unit_test.sh"), str(platform), suite],
                cwd=root, env=env, capture_output=True, text=True, timeout=15,
            )
            return result, log.read_text()

    def test_unified_ir_dispatches_backend_appropriate_window_modes(self):
        for platform, hetero, vmm, expected_labels in (
            ('kunlunxin', '0', '1', ['unified IR intra']),
            ('cuda', '1', '0', ['unified IR intra', 'unified IR inter',
                                'unified IR intra forced fallback',
                                'unified IR inter forced fallback']),
        ):
            with self.subTest(platform=platform):
                result, calls = self.run_mock_suite(
                    'device_api_unified_ir', '', unified_ir_platform=platform)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                mpi_calls = [(label, shlex.split(args))
                             for label, args in (line.split('|', 1) for line in calls.splitlines())
                             if label.startswith('unified IR ')]
                self.assertEqual([label for label, _ in mpi_calls], expected_labels)
                for label, args in mpi_calls:
                    contexts = args.count(':') + 1
                    for name, value in (('FLAGCX_USE_HETERO_COMM', hetero),
                                        ('FLAGCX_VMM_ENABLE', vmm)):
                        settings = [arg for arg in args if arg.startswith(name + '=')]
                        self.assertEqual(settings, [f'{name}={value}'] * contexts)
                    if platform == 'kunlunxin':
                        self.assertEqual(args[args.index('-np') + 1], '4')
                        self.assertIn('XPU_VISIBLE_DEVICES=0,1,2,3', args)
                        self.assertIn('XSHMEM_SYMMETRIC_SIZE', args)
                        self.assertFalse(any(arg.startswith('FLAGCX_CI_UNIFIED_IR_SKIP_S16')
                                             for arg in args))
                        self.assertEqual(args[-8:], ['-b', '1M', '-e', '4M', '-f', '2', '-R', '1'])
                    self.assertEqual('FLAGCX_DEVICE_ONE_SIDED_FORCE_NET=1' in args,
                                     'forced fallback' in label)

    def test_unified_ir_shmem_backend_uses_homo_windows(self):
        # Exercise SHMEM window settings with both intra and inter launchers.
        result, calls = self.run_mock_suite(
            'device_api_unified_ir', '', unified_ir_platform='cuda',
            extra_env={'DEVICE_API_BACKEND': 'shmem'})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        mpi_calls = [(label, shlex.split(args))
                     for label, args in (line.split('|', 1) for line in calls.splitlines())
                     if label.startswith('unified IR ')]
        self.assertEqual([label for label, _ in mpi_calls],
                         ['unified IR intra', 'unified IR inter',
                          'unified IR intra forced fallback',
                          'unified IR inter forced fallback'])
        for label, args in mpi_calls:
            contexts = args.count(':') + 1
            for name, value in (('FLAGCX_USE_HETERO_COMM', '0'),
                                ('FLAGCX_VMM_ENABLE', '1')):
                settings = [arg for arg in args if arg.startswith(name + '=')]
                self.assertEqual(settings, [f'{name}={value}'] * contexts)

    def test_device_api_shmem_backend_uses_homo_symmetric_windows(self):
        # Same contract for the legacy device_api launchers: a shmem build
        # requires the homo comm, symmetric windows and VMM; the default
        # backend keeps hetero + asymmetric + no VMM.
        for extra, hetero, vmm, win_mode in (
            (None, '1', '0', 'asymmetric'),
            ({'DEVICE_API_BACKEND': 'shmem'}, '0', '1', 'symmetric'),
            ({'DEVICE_API_BACKEND': 'ccl'}, '0', '1', 'symmetric'),
        ):
            with self.subTest(shmem_backend=extra is not None):
                result, calls = self.run_mock_suite(
                    'device_api', '', unified_ir_platform='cuda', extra_env=extra)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                mpi_calls = [(label, shlex.split(args))
                             for label, args in (line.split('|', 1) for line in calls.splitlines())
                             if label.startswith('device_api ')]
                self.assertEqual([label for label, _ in mpi_calls],
                                 ['device_api intra', 'device_api inter'])
                for label, args in mpi_calls:
                    contexts = args.count(':') + 1
                    for name, value in (('FLAGCX_USE_HETERO_COMM', hetero),
                                        ('FLAGCX_VMM_ENABLE', vmm),
                                        ('FLAGCX_TEST_WIN_MODE', win_mode)):
                        settings = [arg for arg in args if arg.startswith(name + '=')]
                        self.assertEqual(settings, [f'{name}={value}'] * contexts)

    def test_unified_ir_failure_reaches_ci(self):
        for platform in ('kunlunxin', 'cuda'):
            with self.subTest(platform=platform):
                result, calls = self.run_mock_suite(
                    'device_api_unified_ir', 'unified IR intra',
                    unified_ir_platform=platform)
                self.assertEqual(result.returncode, 7, result.stdout + result.stderr)
                self.assertIn('unified IR intra|', calls)
                self.assertNotIn('unified IR inter|', calls)

    def test_restored_phases_succeed_when_commands_succeed(self):
        for suite in ("symmem", "p2p", "rma", "runner"):
            with self.subTest(suite=suite):
                result, _ = self.run_mock_suite(suite, "no matching label")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_hardware_mpi_phases_are_not_blanket_skipped(self):
        config = load_kunlunxin_ignore_config()
        skipped_phases = {
            (entry["suite"], entry["name"])
            for entry in config.get("phases", [])
        }
        for phase in (
        ):
            with self.subTest(phase=phase):
                self.assertNotIn(phase, skipped_phases)

        excluded_gtests = {
            test
            for entry in config.get("gtest", [])
            for test in entry.get("tests", [])
        }
        self.assertIn(
            "FlagcxP2pEngineReadTest.ReadsWholeRegisteredGpuBufferAfterMetadataHandshake",
            excluded_gtests,
        )
        self.assertNotIn("DevicePtrArgs.DevCommFreeDevicePtrNull", excluded_gtests)
        self.assertNotIn("DevicePtrArgs.DevMemFreeDevicePtrNull", excluded_gtests)

    def test_kunlunxin_skips_unavailable_rma_symmem_and_runner_mpi_phases(self):
        config = load_kunlunxin_ignore_config()
        skipped_phases = {
            (entry["suite"], entry["name"]): entry["reason"]
            for entry in config.get("phases", [])
        }
        for phase in (
            ("p2p", "p2p-write-mpi"),
            ("rma", "rma-mpi"),
            ("symmem", "symmem-mpi"),
            ("runner", "runner-mpi"),
        ):
            with self.subTest(phase=phase):
                self.assertTrue(skipped_phases.get(phase))

        env = {
            **os.environ,
            "FLAGCX_CI_IGNORE_TEST": json.dumps(config),
        }
        helper = REPO_ROOT / ".github/scripts/ci/ignore_test.py"
        for suite, phase in skipped_phases:
            if (suite, phase) not in {
                ("rma", "rma-mpi"),
                ("symmem", "symmem-mpi"),
                ("runner", "runner-mpi"),
            }:
                continue
            with self.subTest(suite=suite, phase=phase):
                result = subprocess.run(
                    [sys.executable, str(helper), "phase", suite, phase],
                    env=env, check=True, capture_output=True, text=True,
                )
                self.assertTrue(result.stdout.strip())

    def test_p2p_mode_reaches_all_make_invocations(self):
        for both in (0, 1):
            for inherited in (None, "0", "1"):
                with self.subTest(both=both, inherited=inherited):
                    env = {"FLAGCX_CI_TEST_BOTH_P2P_ENGINES": str(both),
                           "FLAGCX_CI_IGNORE_TEST": "{}"}
                    if inherited is not None:
                        env["USE_SHARED_P2P_ENGINE"] = inherited
                    if both and inherited == "0":
                        env["TEST_P2P_OVERRIDE"] = "0"
                    result, calls = self.run_mock_suite("p2p", "", extra_env=env)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    commands = [s for s in calls.splitlines() if "USE_KUNLUNXIN=1" in s]
                    modes = ["1", "0"] if both else [inherited or "1"]
                    self.assertEqual(len(commands), 5 * len(modes), calls)
                    perf = [s.split("|") for s in calls.splitlines() if "-engine perf " in s]
                    expected = []
                    for i, mode in enumerate(modes):
                        group = commands[4*i:4*i+4] + [commands[4*len(modes)+i]]
                        for command in group:
                            options = [arg for arg in command.split()
                                       if arg.startswith("USE_SHARED_P2P_ENGINE=")]
                            self.assertEqual(options, [f"USE_SHARED_P2P_ENGINE={mode}"], command)
                            self.assertEqual("build-p2p-legacy" in command, i == 1)
                        label = "shared" if mode == "1" else "legacy"
                        self.assertIn(f"p2p {label}-engine unit tests|", group[2])
                        self.assertIn(f"p2p {label}-engine WRITE MPI tests|", group[3])
                        build = "build-p2p-legacy" if i else "build"
                        self.assertTrue(group[4].endswith(f"/host_api/{build}/bin/perf_p2p_engine"))
                        for op in (["write", "read"] if mode == "1" else ["write"]):
                            expected.append((f"p2p {label}-engine perf {op}", build, op))
                    self.assertEqual(len(perf), len(expected))
                    for (actual, lib, command), (label, build, op) in zip(perf, expected):
                        self.assertEqual(actual, label)
                        self.assertTrue(lib.endswith(f"/{build}/lib"))
                        self.assertIn(f"-x FLAGCX_P2P_PERF_OP={op} ", command)
                        self.assertIn(f"/host_api/{build}/bin/perf_p2p_engine ", command)

    def test_cuda_p2p_compare_keeps_unit_libraries_separate(self):
        for optimized in ("1", "0"):
            result, calls = self.run_mock_suite(
                "p2p", "", unified_ir_platform="cuda",
                extra_env={"FLAGCX_CI_P2P_HOST_COMPARE": optimized})
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(calls.count("p2p-host-compare"), int(optimized))
            perf = [s.split("|") for s in calls.splitlines() if "-engine perf " in s]
            self.assertEqual(len(perf), 3)
            for label, lib, command in perf:
                engine = "shared" if "shared" in label else "legacy"
                build = "build" if engine == "shared" else "build-p2p-legacy"
                if optimized == "1":
                    build = f"build/p2p-compare/{engine}"
                self.assertTrue(lib.endswith(f"/{build}/lib"), lib)
                self.assertIn(f"/host_api/{build}/bin/perf_p2p_engine ", command)
            for line in calls.splitlines():
                if "-engine unit tests" in line or "WRITE MPI tests" in line:
                    self.assertNotIn("p2p-compare", line)

    def test_mpi_phase_skips_do_not_launch_mpi_commands(self):
        for suite, forbidden_labels in (
            ("p2p", ("p2p legacy-engine WRITE MPI tests", "p2p shared-engine WRITE MPI tests")),
            ("rma", ("rma IPC MPI tests", "rma network MPI tests")),
            ("symmem", ("symmem IPC + NET", "symmem local IPC + NET fallback")),
            ("runner", ("runner default", "runner heterogeneous", "runner forced NET")),
        ):
            with self.subTest(suite=suite):
                result, calls = self.run_mock_suite(suite, "no matching label")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                for label in forbidden_labels:
                    self.assertNotIn(f"{label}|", calls)
                if suite == "p2p":
                    for engine in ("shared", "legacy"):
                        self.assertIn(f"p2p {engine}-engine unit tests|", calls)
                else:
                    self.assertIn(f"{suite} unit tests|", calls)

    def test_socket_interface_default_is_scoped_to_p2p(self):
        env_script = REPO_ROOT / ".github/scripts/set_env/kunlunxin.sh"
        with tempfile.TemporaryDirectory() as ccl_home:
            for name in ("include", "so"):
                (Path(ccl_home) / name).mkdir()
            for suite, configured, expected in (
                ("p2p", None, "^lo,docker,br-,veth"),
                ("p2p", "", "^lo,docker,br-,veth"),
                ("p2p", "=bond0", "=bond0"),
                ("core", None, "unset"),
                ("core", "=bond0", "=bond0"),
            ):
                with self.subTest(suite=suite, configured=configured):
                    env = {**os.environ, "CCL_HOME": ccl_home}
                    env.pop("FLAGCX_SOCKET_IFNAME", None)
                    if configured is not None:
                        env["FLAGCX_SOCKET_IFNAME"] = configured
                    result = subprocess.run(
                        ["bash", "-c", """
source "$1"
mpicxx() { :; }
mpirun() { :; }
xpu-smi() { :; }
flagcx_ci_prepare "$2" >/dev/null
bash -c 'echo "${FLAGCX_SOCKET_IFNAME-unset}"'
""", "bash", str(env_script), suite],
                        env=env, check=True, capture_output=True, text=True,
                    )
                    self.assertEqual(result.stdout.strip(), expected)

    def test_non_device_suites_leave_shmem_disabled(self):
        env_script = REPO_ROOT / ".github/scripts/set_env/kunlunxin.sh"
        for suite in ("core", "device_api_host"):
            with self.subTest(suite=suite):
                subprocess.run(
                    ["bash", "-eu", "-c", """
unset FLAGCX_CI_DEVICE_API_BACKEND
source "$1"
flagcx_ci_configure_suite "$2"
[[ -z ${FLAGCX_CI_DEVICE_API_BACKEND:-} ]]
for arg in "${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}" "${FLAGCX_CI_TEST_MAKE_ARGS[@]}"; do
  [[ "$arg" != COMPILE_KERNEL=1 && "$arg" != DEVICE_API_BACKEND=shmem ]]
done
""", "bash", str(env_script), suite], check=True,
                )

    def test_other_platform_build_hook_receives_directory_and_make_arguments(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            scripts = root / ".github/scripts/ci"
            scripts.mkdir(parents=True)
            for name in ("run_unit_test.sh", "filter_supplemental_tests.sh", "ignore_test.py", "timeouts.sh"):
                shutil.copyfile(REPO_ROOT / ".github/scripts/ci" / name, scripts / name)
            (scripts / "run_with_timeout.sh").write_text('#!/bin/bash\n"$@"\n')
            (scripts / "run_with_timeout.sh").chmod(0o755)
            platform = root / "metax.sh"
            platform.write_text(
                'MPI_HOME="$GITHUB_WORKSPACE/mpi"\n'
                'FLAGCX_CI_PROJECT_MAKE_ARGS=(USE_METAX=1)\n'
                'FLAGCX_CI_TEST_MAKE_ARGS=(USE_METAX=1)\n'
                'flagcx_ci_build_suite_override() {\n'
                '  [[ $# -eq 3 ]] || return 41\n'
                '  [[ "$2" == "$GITHUB_WORKSPACE/test/unittest/core" ]] || return 42\n'
                '  [[ "$3" == USE_METAX=1 ]] || return 43\n'
                '  echo build-hook >> "$CALL_LOG"\n'
                '  FLAGCX_CI_BUILD_SUITE_OVERRIDE_HANDLED=1\n'
                '}\n'
            )
            binaries = root / "bin"
            binaries.mkdir()
            for name in ("cmake", "make"):
                command = binaries / name
                command.write_text(f'#!/bin/bash\necho {name} "$@" >> "$CALL_LOG"\n')
                command.chmod(0o755)
            log = root / "calls.log"
            env = os.environ.copy()
            env.update(GITHUB_WORKSPACE=str(root), CALL_LOG=str(log),
                       PATH=f"{binaries}:{env['PATH']}", FLAGCX_CI_COVERAGE="0",
                       FLAGCX_CI_IGNORE_TEST="{}")
            result = subprocess.run(
                ["bash", str(scripts / "run_unit_test.sh"), str(platform), "core"],
                env=env, capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            calls = log.read_text()
            self.assertEqual(calls.count("build-hook\n"), 1)
            self.assertIn("run-unit USE_METAX=1", calls)


class KunlunXinWorkloadTest(unittest.TestCase):
    def run_workload(self, workload, *, sdk=True, make_status=0):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            scripts = root / ".github/scripts/ci"
            scripts.mkdir(parents=True)
            handler = scripts / HANDLER.name
            shutil.copyfile(HANDLER, handler)
            shutil.copyfile(REPO_ROOT / ".github/scripts/ci/timeouts.sh", scripts / "timeouts.sh")
            (scripts / "run_with_timeout.sh").write_text('#!/bin/bash\nexec "$@"\n')
            shutil.copyfile(REPO_ROOT / ".github/scripts/ci/ignore_test.py",
                            scripts / "ignore_test.py")
            (root / "platform.sh").write_text(
                "FLAGCX_CI_PROJECT_MAKE_ARGS=(USE_KUNLUNXIN=1)\n"
                "FLAGCX_CI_TEST_MAKE_ARGS=(USE_KUNLUNXIN=1)\n"
                "FLAGCX_CI_KUNLUNXIN_DEVICES=${FLAGCX_CI_KUNLUNXIN_DEVICES:-0,1,2,3}\n"
                'DEVICE_HOME="$GITHUB_WORKSPACE/xpu"\n'
                "flagcx_ci_prepare() { :; }\n"
                "flagcx_ci_validate_rdma() { :; }\n"
            )
            # Deliberately provide no XTDK compiler or toolchain finder.
            # These host workloads must reach their build/test commands.
            for name in ("run_perf_modes.sh", "perf_plan.py", "perf_execution.py", "timeout_helper.py"):
                shutil.copyfile(REPO_ROOT / ".github/scripts/ci" / name, scripts / name)
            (scripts / "run_mpi_with_timeout.sh").write_text(
                '#!/bin/bash\nprintf "mpi %s\\n" "$*" >> "$CALL_LOG"\n'
            )
            (scripts / "run_mpi_with_timeout.sh").chmod(0o755)
            torch_script = root / "test/script/torch_api_test.sh"
            torch_script.parent.mkdir(parents=True)
            helper = root / ".github/scripts/ci/ignore_test.py"
            torch_script.write_text(
                f'ops=$("{sys.executable}" "{helper}" torch homogeneous)\n'
                '[[ " $ops " != *" gather "* ]] || export FLAGCX_TORCH_SKIP_GATHER=1\n'
                f'reason=$("{sys.executable}" "{helper}" phase torch-api heterogeneous)\n'
                '[[ -z "$reason" ]] || export FLAGCX_SKIP_HETERO=1\n'
                'echo "torch-tests skip-gather=${FLAGCX_TORCH_SKIP_GATHER:-0} '
                'skip-hetero=${FLAGCX_SKIP_HETERO:-0}" >> "$CALL_LOG"\n'
            )
            binaries = root / "bin"
            binaries.mkdir()
            (binaries / "make").write_text(
                '#!/bin/bash\nprintf "make %s\\n" "$*" >> "$CALL_LOG"\n'
                f"exit {make_status}\n"
            )
            (binaries / "python3").write_text(
                '#!/bin/bash\n'
                f'if [[ "${{1:-}}" == */ignore_test.py ]]; then exec "{sys.executable}" "$@"; fi\n'
                f'if [[ "$1" == -c || "$2" == */perf_plan.py || "$2" == */timeout_helper.py ]]; then exec "{sys.executable}" "$@"; fi\n'
                'if [[ "$2" == */run_perf.py ]]; then echo "perf $3 $4" >> "$CALL_LOG"; exit 0; fi\n'
                'printf "python %s\\n" "$*" >> "$CALL_LOG"\n'
                'printf "CPATH=%s\\nLIBRARY_PATH=%s\\nHOST_CXXFLAGS=%s\\n" '
                '"${CPATH:-}" "${LIBRARY_PATH:-}" "${HOST_CXXFLAGS:-}" '
                '>> "$CALL_LOG"\n'
                'if [[ "${1:-}" == - ]]; then '
                'printf "VISIBLE=%s|%s\\n" "${CUDA_VISIBLE_DEVICES:-}" '
                '"${XPU_VISIBLE_DEVICES:-}" >> "$CALL_LOG"; cat >/dev/null; fi\n'
            )
            for executable in binaries.iterdir():
                executable.chmod(0o755)
            include = root / "cuda/include"
            include.mkdir(parents=True)
            if sdk:
                (include / "cuda.h").touch()
                (include / "cuda_fp16.h").touch()
            log = root / "calls.log"
            env = os.environ.copy()
            env.update(
                GITHUB_WORKSPACE=str(root),
                FLAGCX_CI_SET_ENV="platform.sh", FLAGCX_CI_PLATFORM="kunlunxin",
                CUDA_HOME=str(root / "cuda"),
                PATH=f"{binaries}:{env['PATH']}",
                CALL_LOG=str(log),
                CPATH="/existing/include",
                LIBRARY_PATH="/existing/lib",
                HOST_CXXFLAGS="-O2",
                FLAGCX_CI_IGNORE_TEST=(
                    '{"phases":[{"suite":"perf","name":"heterogeneous",'
                    '"reason":"runtime unsupported"},'
                    '{"suite":"torch-api","name":"heterogeneous",'
                    '"reason":"runtime unsupported"}],'
                    '"torch":{"operations":["gather"],'
                    '"modes":["homogeneous","heterogeneous"]}}'
                ),
            )
            result = subprocess.run(
                ["bash", str(handler), workload],
                cwd=root,
                env=env,
                text=True,
                capture_output=True,
                timeout=10,
            )
            return result, log.read_text() if log.exists() else "", str(root)

    def test_host_perf_does_not_require_xtdk(self):
        reason = timeout_wrapper_unsupported()
        if reason:
            self.skipTest(reason)

        result, calls, _ = self.run_workload("perf", sdk=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        builds = [line for line in calls.splitlines() if line.startswith("make ")]
        self.assertEqual(len(builds), 2)
        for build in builds:
            self.assertIn("DEVICE_API_BACKEND=shmem", build.split())
        self.assertEqual([line for line in calls.splitlines() if line.startswith("perf ")],
                         ["perf homo default", "perf hybrid default", "perf hybrid forced-net",
                          "perf unirunner default", "perf unirunner forced-net"])

    def test_perf_build_failure_is_not_hidden(self):
        result, calls, _ = self.run_workload("perf", make_status=23)
        self.assertEqual(result.returncode, 23)
        self.assertNotIn("perf homo", calls)

    def test_torch_build_uses_sdk_and_compatibility_runtime_without_xtdk(self):
        result, calls, root = self.run_workload("torch-api")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"CPATH={root}/cuda/include:/existing/include\n", calls)
        self.assertIn(
            f"LIBRARY_PATH=/usr/local/xcudart/lib:{root}/xpu/so:"
            f"{root}/xpu/lib:/existing/lib\n",
            calls,
        )
        self.assertIn("HOST_CXXFLAGS=-O2 -include cstddef\n", calls)
        self.assertIn("python setup.py build_ext --inplace\n", calls)
        self.assertIn("torch-tests skip-gather=1 skip-hetero=1\n", calls)

    def test_torch_uses_configured_kunlunxin_device_group(self):
        result, calls, _ = self.run_workload("torch-api")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("VISIBLE=0,1,2,3|0,1,2,3\n", calls)

        with patch.dict(os.environ, {"FLAGCX_CI_KUNLUNXIN_DEVICES": "4,5,6,7"}):
            result, calls, _ = self.run_workload("torch-api")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("VISIBLE=4,5,6,7|4,5,6,7\n", calls)

    def test_missing_cuda_headers_fail_before_torch_build(self):
        result, calls, _ = self.run_workload("torch-api", sdk=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("KunlunXin Torch build requires", result.stderr)
        self.assertNotIn("python setup.py", calls)
        self.assertNotIn("torch-tests", calls)

    def test_torch_gather_skip_is_explicit_and_opt_in(self):
        source = (REPO_ROOT / "plugin/torch/example/example.py").read_text()
        tree = ast.parse(source)
        gather = next(node for node in tree.body
                      if isinstance(node, ast.FunctionDef) and node.name == "test_gather")
        module = ast.fix_missing_locations(ast.Module(body=[gather], type_ignores=[]))

        class TorchProbe:
            @staticmethod
            def rand(*args, **kwargs):
                raise RuntimeError("gather reached accelerator path")

        namespace = {"os": os, "torch": TorchProbe, "WORLD_SIZE": 2, "local_device": "cuda:0"}
        exec(compile(module, "example.py", "exec"), namespace)
        from unittest.mock import patch
        with patch.dict(os.environ, {"FLAGCX_TORCH_SKIP_GATHER": "1"}):
            namespace["test_gather"]()
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "accelerator path"):
                namespace["test_gather"]()


if __name__ == "__main__":
    unittest.main()
