"""Check the scope of the CoreX fixed-count AllToAll quarantine without a GPU."""
import ast
import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import yaml

ROOT = Path(__file__).resolve().parents[2]


class IluvatarTorchAlltoall(unittest.TestCase):
    def run_alltoall(self, skipped):
        source = ast.parse((ROOT / "plugin/torch/example/example.py").read_text())
        function = next(node for node in source.body
                        if isinstance(node, ast.FunctionDef) and node.name == "test_alltoall")
        torch, dist = MagicMock(), MagicMock()
        torch.cuda.is_available.return_value = True
        namespace = dict(torch=torch, dist=dist, WORLD_SIZE=4, MY_RANK=0,
                         FLAGCX_GROUP1=object(), skipped_operations=lambda: set(skipped))
        exec(compile(ast.Module(body=[function], type_ignores=[]), "example.py", "exec"), namespace)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            namespace["test_alltoall"]()
        return dist, output.getvalue()

    def test_default_keeps_all_three_calls(self):
        dist, output = self.run_alltoall([])
        self.assertEqual(dist.all_to_all.call_count, 1)
        self.assertEqual(dist.all_to_all_single.call_count, 2)
        self.assertTrue(dist.all_to_all_single.call_args_list[0].kwargs["async_op"])
        dist.all_to_all_single.return_value.wait.assert_called_once()
        self.assertNotIn("[SKIP]", output)

    def test_quarantine_keeps_list_and_split_count_calls(self):
        config = yaml.safe_load((ROOT / ".github/configs/iluvatar.yml").read_text())["ignore_test"]["torch"]
        self.assertEqual(config["modes"], ["heterogeneous"])
        self.assertEqual(config["operations"], ["alltoall_single_no_splits", "pair_teardown"])
        self.assertTrue(config["reason"])
        dist, output = self.run_alltoall(config["operations"])
        self.assertEqual(dist.all_to_all.call_count, 1)
        self.assertEqual(dist.all_to_all_single.call_count, 1)
        self.assertEqual(len(dist.all_to_all_single.call_args.args), 4)
        dist.all_to_all_single.return_value.wait.assert_not_called()
        self.assertIn("[SKIP]", output)

    def test_pair_teardown_can_be_skipped_without_skipping_operations(self):
        source = ast.parse((ROOT / "plugin/torch/example/example.py").read_text())
        function = next(node for node in source.body
                        if isinstance(node, ast.FunctionDef) and node.name == "test_all")
        skipped = {"pair_teardown"}
        calls = {name: MagicMock() for name in (
            "test_broadcast", "test_reduce", "test_allreduce", "test_sendrecv",
            "test_allgather", "test_reducescatter", "test_gather", "test_scatter",
            "test_alltoall", "test_pair_teardown")}
        namespace = dict(skipped_operations=lambda: skipped, **calls)
        exec(compile(ast.Module(body=[function], type_ignores=[]), "example.py", "exec"), namespace)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            namespace["test_all"]()
        for name in ("test_broadcast", "test_reduce", "test_allreduce", "test_sendrecv",
                     "test_allgather", "test_reducescatter", "test_gather", "test_scatter",
                     "test_alltoall"):
            calls[name].assert_called_once()
        calls["test_pair_teardown"].assert_not_called()
        self.assertIn("[SKIP] PyTorch API operation pair_teardown", output.getvalue())
