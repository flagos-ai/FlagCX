"""Check the five platform scripts against their shared UniRunner acceptance list."""

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import yaml


ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github/scripts/common"


def ci_script(name):
    common = CI / name
    if common.is_file():
        return common
    return next((candidate for parent in (CI.parent / "ci", CI.parent / "platform_support") for candidate in parent.glob("*/" + name)))

MPI = r'''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
values = {}
i = 0
while i < len(args):
    arg = args[i]
    if arg == '-x':
        key, separator, value = args[i+1].partition('=')
        values[key] = value if separator else os.environ.get(key, '')
        i += 2
    elif arg == '-np':
        values['np'] = args[i+1]
        i += 2
    elif arg == '--allow-run-as-root':
        i += 1
    else:
        break
command = args[i:]
label = os.environ.get('FLAGCX_CI_MPI_LABEL', '')
with open(os.environ['INVOCATIONS'], 'a') as output:
    output.write(json.dumps({'env': values, 'command': command, 'label': label,
                             'perf_op': os.environ.get('FLAGCX_P2P_PERF_OP'),
                             'mpi_timeout': os.environ.get('FLAGCX_CI_MPI_TIMEOUT')}) + '\n')
if label == os.environ.get('FAIL_LABEL'):
    sys.exit(19)
# No algorithm/launcher logs or XML: acceptance uses the MPI/GTest return code.
'''


class MetaXUniRunnerCiTest(unittest.TestCase):
    def run_matrix(self, platform="metax", **overrides):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        project = Path(temporary.name)
        scripts = project / ".github/scripts/common"
        scripts.mkdir(parents=True)
        for name in (f"run_{platform}_perf_experimental.sh", "run_unirunner_perf_experimental.sh"):
            shutil.copyfile(ci_script(name), scripts / name)
        (scripts / "timeouts.sh").write_text(
            'FLAGCX_CI_PERF_TIMEOUT=10m\n'
            'nproc() { echo 4; }\n'
            'flagcx_ci_run() { printf "%s\\n" "$*" >> "$BUILDS"; }\n'
        )
        gpu_check = project / "test/script/_gpu_check.sh"
        gpu_check.parent.mkdir(parents=True)
        gpu_check.write_text('wait_for_gpu() { :; }\n')
        launcher = scripts / "run_mpi_with_timeout.sh"
        launcher.write_text(MPI)
        launcher.chmod(0o755)
        env = os.environ.copy()
        for name in list(env):
            if name.startswith("FLAGCX_CI_") and name.endswith("_SLICED_AR_MAX_BYTES"):
                del env[name]
        env.update(
            GITHUB_WORKSPACE=str(project),
            FLAGCX_CI_LOG_DIR=str(project / "logs"),
            MPI_HOME="/fake/mpi",
            MACA_VISIBLE_DEVICES="0,2,4,6",
            FLAGCX_CI_MUSA_DEVICES="0,1,2,3",
            FLAGCX_CI_HYGON_FOUR_GPU_DEVICES="0,1,2,3",
            FLAGCX_CI_HYGON_CONNECTED_HCAS="shca_0,shca_1",
            FLAGCX_CI_PPU_FOUR_GPU_DEVICES="0,1,2,3",
            FLAGCX_IB_HCA="bnxt_roce0,bnxt_roce2",
            FLAGCX_UNIRUNNER_ALGO="12",
            INVOCATIONS=str(project / "invocations.jsonl"),
            BUILDS=str(project / "builds.log"),
            **overrides,
        )
        if platform == "metax":
            env["unirunner_sliced_ar_mpi_timeout"] = "30m"
        build_platform = {"cuda": "NVIDIA", "hygon": "DU", "ppu": "PPU",
                          "mthreads": "MUSA", "metax": "METAX"}[platform]
        command = (
            f'FLAGCX_CI_PROJECT_MAKE_ARGS=(USE_{build_platform}=1 COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1); '
            'FLAGCX_CI_TEST_MAKE_ARGS=("${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}"); '
            'FLAGCX_CI_NODE1_MPI_ARGS=(-x CUDA_VISIBLE_DEVICES=0,1 -x FLAGCX_HOSTID=node0); '
            'FLAGCX_CI_NODE2_MPI_ARGS=(-x CUDA_VISIBLE_DEVICES=2,3 -x FLAGCX_HOSTID=node1); '
            f'source "$GITHUB_WORKSPACE/.github/scripts/common/run_{platform}_perf_experimental.sh"'
        )
        completed = subprocess.run(["bash", "-c", command], env=env, text=True,
                                   capture_output=True, timeout=30)
        capture = project / "invocations.jsonl"
        calls = [json.loads(line) for line in capture.read_text().splitlines()] if capture.exists() else []
        return completed, calls, project

    def test_complete_matrix_and_allocation_build_flags(self):
        labels = {"cuda": "CUDA", "hygon": "Hygon", "ppu": "PPU", "mthreads": "MUSA", "metax": "MetaX"}
        filters = [
            "FlagCXCollTest.AllGatherGemm:FlagCXCollTest.AllGatherGemmConvergesRankLocalSizeFailure",
            "FlagCXCollTest.GemmReduceScatter:FlagCXCollTest.GemmReduceScatterConvergesRankLocalSizeFailure",
            "FlagCXCollTest.UniRunnerDagAlgorithmsRejectOuterGroup:FlagCXCollTest.UniRunnerIpcPreparationErrorConverges",
            "FlagCXCollTest.AllGatherInsideGroup",
        ]
        for platform, label in labels.items():
            legacy = f"FLAGCX_CI_{'MUSA' if platform == 'mthreads' else platform.upper()}_SLICED_AR_MAX_BYTES"
            for controls, upper in (({}, "64M"), ({legacy: "32M"}, "32M"),
                                    ({"FLAGCX_CI_UNIRUNNER_SLICED_AR_MAX_BYTES": "16M", legacy: "32M"}, "16M")):
                with self.subTest(platform=platform, controls=controls):
                    completed, calls, project = self.run_matrix(platform, **controls)
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    self.assertEqual(len(calls), 20 if platform == "cuda" else 9)
                    common = calls[:9]
                    self.assertEqual([call["env"].get("FLAGCX_UNIRUNNER_ALGO") for call in common],
                                     ["9", "11", None, "8", "2", "2", "4", "7", "6"])
                    for call in common:
                        self.assertTrue(call["label"].startswith(label + " experimental "))
                        self.assertEqual(call["env"]["np"], "4")
                        for key, expected in (("FLAGCX_CI_EXPECT_RUNNER_MODE", "HYBRID"),
                                              ("FLAGCX_CI_EXPECT_UNIRUNNER_KERNEL", "1"),
                                              ("FLAGCX_CI_EXPECT_STREAM_VALUE", "1"),
                                              ("FLAGCX_CI_EXPECT_LOCAL_P2P", "1"),
                                              ("FLAGCX_CUSTOM_OP_ENABLE", "0")):
                            self.assertEqual(call["env"][key], expected)
                    for call, selected in zip(common[:4], filters):
                        self.assertEqual(Path(call["command"][0]).name, "runner_unirunner_experimental_mpi_tests")
                        self.assertEqual(call["command"][1:], ["--gtest_filter=" + selected])
                    for call, binary, begin, end, warmup, iterations in zip(
                            common[4:], ["perf_allreduce", "perf_ipc_rebind", "perf_allreduce", "perf_allgather", "perf_allreduce"],
                            ["64K", "4K", "40", "64K", "64K"], ["4M", "4K", "40", "4M", upper],
                            ["2", "0", "1", "2", "20"], ["5", "1", "1", "5", "200"]):
                        command = call["command"]
                        self.assertEqual(Path(command[0]).name, binary)
                        for key, expected in (("-v", "1"), ("-d", "float32"), ("-b", begin),
                                              ("-e", end), ("-w", warmup), ("-n", iterations)):
                            self.assertEqual(command.count(key), 1)
                            self.assertEqual(command[command.index(key) + 1], expected)
                        if binary != "perf_allgather":
                            self.assertEqual(command[command.index("-o") + 1], "sum")
                    self.assertEqual(common[7]["env"]["FLAGCX_UNIRUNNER_GROUPSIZE"], "1")
                    for key, expected in (("GROUPSIZE", "4"), ("NSLICES", "4"), ("LOCAL_NSLICES", "2"),
                                          ("NREDSLICES", "0"), ("REDSLICESIZE", "1048576"),
                                          ("MAX_BLOCKS", "64"), ("MAX_THREADS", "512")):
                        self.assertEqual(common[8]["env"]["FLAGCX_UNIRUNNER_" + key], expected)
                    if platform == "metax":
                        self.assertEqual(common[8]["mpi_timeout"], "30m")
                        self.assertEqual(common[7]["mpi_timeout"], "10m")
                    builds = (project / "builds.log").read_text()
                    self.assertIn("COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1", builds)
                    self.assertIn("unirunner-experimental", builds)
                    self.assertFalse(list(project.rglob("rank-*.xml")))
                    self.assertFalse(list(project.rglob("results.tsv")))
                    if platform == "cuda":
                        self.assertEqual([Path(c["command"][0]).name for c in calls[9:]], [
                            "perf_allreduce", "perf_sendrecv", "perf_sendrecv", "perf_alltoall", "perf_alltoall",
                            "perf_put", "perf_get", "perf_allreduce_intranode", "perf_internode_onesided",
                            "perf_p2p_engine", "perf_p2p_engine"])
                        self.assertEqual([c["perf_op"] for c in calls[-2:]], ["write", "read"])
                    elif platform == "ppu":
                        self.assertEqual(common[0]["env"]["FLAGCX_P2P_TRANSPORT"], "accl")
                        self.assertEqual(common[0]["env"]["FLAGCX_CI_EXPECT_NET_ADAPTOR"], "BAREX")
                    elif platform == "metax":
                        self.assertEqual(common[0]["env"]["FLAGCX_SIGNAL_HOST_ENABLE"], "0")
                        self.assertEqual(common[0]["env"]["MACA_VISIBLE_DEVICES"], "0,2,4,6")

    def test_failed_invocation_blocks_remaining_gpu_submissions(self):
        labels = ("AllGatherGemm", "GemmReduceScatter", "group and IPC errors",
                  "P2pAG outer group", "IpcRingAR", "IPC buffer rebinding",
                  "RingAG uneven count", "GroupedAG", "SlicedAR")
        platforms = {"cuda": "CUDA", "hygon": "Hygon", "ppu": "PPU",
                     "mthreads": "MUSA", "metax": "MetaX"}
        for platform, prefix in platforms.items():
            for count, label in enumerate(labels, 1):
                with self.subTest(platform=platform, label=label):
                    completed, calls, _ = self.run_matrix(
                        platform, FAIL_LABEL=f"{prefix} experimental {label}")
                    self.assertEqual(completed.returncode, 19, completed.stderr)
                    self.assertEqual(len(calls), count)

    def test_experimental_preflight_does_not_require_unused_mccl_alltoall(self):
        spec = importlib.util.spec_from_file_location("metax_preflight", CI.parent / "platform_support/metax/check_metax_devices.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for workload, expected, calls in (("perf-test-experimental", 0, 0), ("perf", 1, 1)):
            with self.subTest(workload=workload), \
                    mock.patch("sys.argv", ["preflight", workload]), \
                    mock.patch.object(module, "runtime_device_count", return_value=4), \
                    mock.patch.object(module.shutil, "which", return_value=None), \
                    mock.patch.object(module, "check_mccl_alltoall", side_effect=RuntimeError("missing")) as check, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(module.main(), expected)
                self.assertEqual(check.call_count, calls)

    def test_workflow_requires_experimental_and_always_uploads(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/performance_tests_common.yml").read_text())
        jobs = workflow["jobs"]
        job = jobs["perf-test-experimental-metax"]
        self.assertIn("'metax'", job["if"])
        self.assertIn("perf-test-experimental-metax", jobs["perf_complete"]["needs"])
        self.assertIn("METAX_EXPERIMENTAL_RESULT", jobs["perf_complete"]["env"])
        uploads = [step for step in job["steps"]
                   if step.get("uses", "").startswith("actions/upload-artifact@")]
        self.assertEqual(len(uploads), 1)
        self.assertEqual(uploads[0]["if"], "always()")

if __name__ == "__main__":
    unittest.main()
