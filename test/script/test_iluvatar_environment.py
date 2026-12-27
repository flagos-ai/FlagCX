"""Keep the runner's physical GPU allocation throughout Iluvatar CI."""

import os
from pathlib import Path
import subprocess
import unittest

import yaml

import test_hardware_container_pull as container_tests

ROOT = Path(__file__).resolve().parents[2]
SET_ENV = ROOT / ".github/scripts/set_env/iluvatar.sh"


class IluvatarEnvironmentTest(unittest.TestCase):
    def environment(self, allocation=None):
        environment = os.environ.copy()
        environment.pop("CUDA_VISIBLE_DEVICES", None)
        if allocation is not None:
            environment["CUDA_VISIBLE_DEVICES"] = allocation
        return subprocess.run(
            ["bash", "-c", '''set -euo pipefail
source "$1"
printf '%s\\n' "$COREX_VISIBLE_DEVICES" "$CUDA_VISIBLE_DEVICES" \
  "$FLAGCX_CI_PXN_VISIBLE_DEVICES"
printf '%s\\n' "${FLAGCX_CI_NODE1_MPI_ARGS[*]}" \
  "${FLAGCX_CI_NODE2_MPI_ARGS[*]}"
''', "iluvatar-environment", str(SET_ENV)],
            env=environment, text=True, capture_output=True, timeout=10)

    def assert_allocation(self, allocation, expected):
        result = self.environment(allocation)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[:3], ["all", expected, expected])
        devices = expected.split(",")
        for node, pair in enumerate((devices[:2], devices[2:])):
            self.assertEqual(
                lines[node + 3],
                "-x COREX_VISIBLE_DEVICES=all "
                f"-x CUDA_VISIBLE_DEVICES={','.join(pair)} "
                f"-x FLAGCX_HOSTID=node{node} -x NCCL_HOSTID=node{node}")

    def test_unset_allocation_retains_original_topology(self):
        self.assert_allocation(None, "4,5,14,15")

    def test_runner_allocation_and_order_reach_both_nodes_and_pxn(self):
        for allocation in ("8,9,10,11", "11,8,10,9"):
            with self.subTest(allocation=allocation):
                self.assert_allocation(allocation, allocation)

    def test_empty_or_invalid_allocation_fails_without_substitution(self):
        for allocation in ("", "all", "0,1,2", "0,1,2,3,4", "0,1,2,x",
                           "0,1,2,2", "0,1,2,02"):
            with self.subTest(allocation=allocation):
                result = self.environment(allocation)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("four distinct physical indices", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_container_arguments_inherit_restricted_runner_allocation(self):
        config = yaml.safe_load((ROOT / ".github/configs/iluvatar.yml").read_text())
        result, calls, _, _ = container_tests.HardwareContainerPullTest().run_container(
            environment_overrides={
                "CUDA_VISIBLE_DEVICES": "8,9,10,11",
                "FLAGCX_CI_DOCKER_ARGS": "\n".join(config["docker_options"]),
                "FLAGCX_CI_SET_ENV": config["set_env"],
            })
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        runs = [call for call in calls if call[:3] == ["docker", "container", "run"]]
        self.assertEqual(len(runs), 1)
        self.assertEqual([arg for arg in runs[0] if "CUDA_VISIBLE_DEVICES" in arg],
                         ["--env=CUDA_VISIBLE_DEVICES"])


if __name__ == "__main__":
    unittest.main()
