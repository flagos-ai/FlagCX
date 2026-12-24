"""Exercise lifecycle CI orchestration without a device or GNU timeout."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github/scripts/ci/run_torch_lifecycle.sh"


class TorchLifecycleCiTest(unittest.TestCase):
    def run_script(self, *, skip="", failure=0, operations=(), config=None, devices=4,
                   uni=False, log_root=None, runner_failure=0, hetero_skip_ops="",
                   adaptor="auto", backend="flagos"):
        with tempfile.TemporaryDirectory(prefix="flagcx-lifecycle-ci-") as temp:
            root = Path(temp)
            ci = root / ".github/scripts/ci"
            ci.mkdir(parents=True)
            shutil.copy(SCRIPT, ci / SCRIPT.name)
            shutil.copy(SCRIPT.with_name("local_torchrun.sh"), ci)
            shutil.copy(ROOT / ".github/scripts/ci/ignore_test.py", ci / "ignore_test.py")
            runner = ci / "run_with_timeout.sh"
            runner.write_text('#!/usr/bin/env bash\nexec "$@"\n')
            runner.chmod(0o755)
            python = root / "python"
            python.write_text(
                f"#!{sys.executable}\n"
                "import json, os, subprocess, sys\n"
                "if sys.argv[1].endswith('ignore_test.py'):\n"
                "    sys.exit(subprocess.call([sys.executable, *sys.argv[1:]]))\n"
                "elif '--device-count' in sys.argv:\n"
                "    print('FLAGCX_DEVICE_COUNT=' + os.environ['TEST_DEVICES'])\n"
                "    print('path string is NULL')\n"
                "else:\n"
                "    with open(os.environ['TEST_LOG'], 'a') as output:\n"
                "        output.write(json.dumps({'args': sys.argv[1:], "
                "'host': os.getenv('FLAGCX_USE_HOST_COMM'), "
                "'hetero': os.getenv('FLAGCX_USE_HETERO_COMM'), "
                "'transport': os.getenv('FLAGCX_P2P_TRANSPORT'), 'vmm': os.getenv('FLAGCX_VMM_ENABLE'), "
                "'split': os.getenv('FLAGCX_CLUSTER_SPLIT_LIST'), "
                "'queue': os.getenv('TASK_QUEUE_ENABLE'), 'blocking': os.getenv('ASCEND_LAUNCH_BLOCKING'), "
                "'wait': os.getenv('FLAGCX_BLOCKING_WAIT'), "
                "'backend': os.getenv('FLAGCX_TORCH_BACKEND')}) + '\\n')\n"
                "    if sys.argv[-1] != 'homo':\n"
                "        with open(os.environ['FLAGCX_DEBUG_FILE'].replace('%p', str(os.getpid())), 'w') as f:\n"
                "            f.write('native runner evidence')\n"
                "        sys.exit(int(os.environ['TEST_RUNNER_FAILURE']))\n"
                "    sys.exit(int(os.environ['TEST_FAILURE']))\n"
            )
            python.chmod(0o755)
            log = root / "log"
            if config is None:
                config = {"torch": {"modes": ["heterogeneous"],
                                    "operations": list(operations)},
                          "phases": [{"suite": "torch-api", "name": "heterogeneous",
                                      "reason": skip}]}
            environment = dict(os.environ, GITHUB_WORKSPACE=str(root),
                               PYTHON_BIN=str(python), TEST_LOG=str(log),
                               TEST_FAILURE=str(failure), TEST_RUNNER_FAILURE=str(runner_failure), TEST_DEVICES=str(devices), FLAGCX_SKIP_HETERO="0",
                               FLAGCX_CI_IGNORE_TEST=json.dumps(config),
                               FLAGCX_TORCH_HETERO_SKIP_OPS=hetero_skip_ops,
                               FLAGCX_TORCH_BACKEND=backend, FLAGCX_ADAPTOR=adaptor,
                               TASK_QUEUE_ENABLE="0", ASCEND_LAUNCH_BLOCKING="1", FLAGCX_BLOCKING_WAIT="1",
                               FLAGCX_P2P_TRANSPORT="accl", FLAGCX_VMM_ENABLE="0",
                               FLAGCX_CLUSTER_SPLIT_LIST="99")
            environment.pop("FLAGCX_USE_HETERO_COMM", None)
            if log_root is not None:
                environment["FLAGCX_CI_LOG_DIR"] = str(log_root)
            if uni:
                environment["FLAGCX_USE_HETERO_COMM"] = "1"
            result = subprocess.run(["bash", str(ci / SCRIPT.name)],
                                    env=environment, text=True,
                                    capture_output=True, timeout=10)
            entries = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            return result, entries

    def test_ascend_queue_enabled_only_for_vendor_homogeneous(self):
        for adaptor, backend in (("ascend", "vendor"), ("ascend", "flagos"), ("nvidia", "vendor")):
            result, entries = self.run_script(adaptor=adaptor, backend=backend)
            self.assertEqual(result.returncode, 0, result.stderr)
            enabled = adaptor == "ascend" and backend == "vendor"
            inherited = ("0", "1", "1")
            self.assertEqual([(e["queue"], e["blocking"], e["wait"]) for e in entries],
                             [("1", "0", "0") if enabled else inherited, inherited, inherited, inherited])

    def test_both_modes_preserve_runtime_and_isolate_environment(self):
        result, entries = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(entries), 4)
        self.assertIsNone(entries[0]["hetero"])
        self.assertIsNone(entries[0]["split"])
        self.assertEqual(entries[1]["hetero"], "1")
        self.assertEqual(entries[1]["host"], "0")
        self.assertIsNone(entries[0]["transport"])
        self.assertEqual(entries[1]["transport"], "accl")
        self.assertEqual(entries[1]["vmm"], "0")
        self.assertIsNone(entries[1]["split"])
        for entry in entries:
            self.assertEqual(entry["backend"], "flagos")
            self.assertIn("--nproc_per_node=4", entry["args"])
            self.assertEqual("--ddp" in entry["args"], entry["args"][-1] in ("homo", "hybrid"))
            mode_index = entry["args"].index("--submission-mode")
            self.assertEqual(entry["args"][mode_index + 1], "coordinated")

    def test_four_rank_host_and_hybrid_coverage(self):
        result, entries = self.run_script(devices=2)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("four visible devices, found 2", result.stderr)
        self.assertEqual(entries, [])
        result, entries = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([e["args"][-1] for e in entries], ["homo", "uni", "host", "hybrid"])
        result, entries = self.run_script(devices=4, uni=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(entries[1]["args"][-1], "uni")
        self.assertEqual(entries[2]["args"][-1], "host")
        self.assertEqual(entries[2]["hetero"], "0")
        self.assertEqual(entries[2]["host"], "1")
        self.assertEqual(entries[2]["split"], "2")
        self.assertIn("--nproc_per_node=4", entries[2]["args"])
        self.assertEqual(entries[3]["args"][-1], "hybrid")
        self.assertEqual(entries[3]["host"], "0")
        for entry in entries:
            self.assertIn("--nnodes=1", entry["args"])
            self.assertIn("--rdzv-backend=c10d", entry["args"])
            self.assertIn("--rdzv-endpoint=127.0.0.1:0", entry["args"])
            self.assertIn("--local-addr=127.0.0.1", entry["args"])
            self.assertNotIn("--standalone", entry["args"])
            self.assertFalse(any(arg.startswith(("--master_port", "--master-port"))
                                 for arg in entry["args"]))
        self.assertEqual(entries[3]["hetero"], "0")
        self.assertEqual(entries[3]["split"], "2")
        self.assertIn("--nproc_per_node=4", entries[3]["args"])
        self.assertIn("--ddp", entries[3]["args"])

    def test_native_logs_survive_only_the_failed_job(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "ci-logs"
            result, _ = self.run_script(log_root=root, runner_failure=23)
            self.assertEqual(result.returncode, 23)
            retained, = root.glob("torch-lifecycle.*/rank-*.log")
            self.assertEqual(retained.read_text(), "native runner evidence")
            result, _ = self.run_script(log_root=root)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(list(root.iterdir()), [retained.parent])

    def test_device_test_failure_is_not_swallowed(self):
        result, entries = self.run_script(failure=23)
        self.assertEqual(result.returncode, 23)
        self.assertEqual(len(entries), 1)

    def test_skipped_mode_is_reported_as_unvalidated(self):
        result, entries = self.run_script(skip="runtime unavailable")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(entries), 1)
        self.assertIn("not validated: runtime unavailable", result.stdout)

    def test_unsupported_operation_exclusions_do_not_look_like_full_coverage(self):
        config = yaml.safe_load((ROOT / ".github/configs/ascend.yml").read_text())["ignore_test"]
        result, entries = self.run_script(config=config)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([e["args"][-1] for e in entries], ["homo", "uni"])
        self.assertIn("not validated: configured operation exclusions", result.stdout)
        self.assertIn("reduce,allreduce,reducescatter", result.stdout)

    def test_standalone_operation_override_replaces_platform_exclusions(self):
        for configured, override, expected in (
            ("sendrecv", "reduce, AllReduce ", ["uni"]),
            ("allreduce", "sendrecv", ["uni", "host", "hybrid"]),
        ):
            with self.subTest(override=override):
                result, entries = self.run_script(
                    operations=[configured], devices=4, hetero_skip_ops=override)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(entries[0]["args"][-1], "homo")
                self.assertEqual([entry["args"][-1] for entry in entries[1:]], expected)

    def test_single_relevant_operation_is_excluded(self):
        for operation in ("reducescatter", "scatter", "broadcast", "sendrecv"):
            with self.subTest(operation=operation):
                result, entries = self.run_script(operations=[operation])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(entries), 3 if operation == "reducescatter" else 4)
                self.assertEqual(entries[1]["args"][-1], "uni")
                self.assertEqual(entries[2]["args"][-1], "host")
                for entry in entries[1:]:
                    self.assertIn(f"--exclude-ops={operation}", entry["args"])

    def test_four_rank_collectives_run_when_only_p2p_is_excluded(self):
        result, entries = self.run_script(operations=["sendrecv"], devices=4)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(entries), 4)
        self.assertEqual(entries[3]["args"][-1], "hybrid")
        self.assertIn("--collectives-only", entries[3]["args"])
        self.assertNotIn("--ddp", entries[3]["args"])

    def test_unrelated_operations_do_not_disable_lifecycle(self):
        result, entries = self.run_script(operations=["reduce", "alltoall"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(entries), 4)
        self.assertIn("--exclude-ops=reduce,alltoall", entries[2]["args"])


if __name__ == "__main__":
    unittest.main()
