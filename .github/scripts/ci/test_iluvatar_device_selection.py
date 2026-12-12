"""Device selection regression checks; no GPU or driver required."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "device_selector", Path(__file__).with_name("check_iluvatar_device.py")
)
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)


def report(used):
    return '\n'.join(
        f'| {i} Iluvatar BI-V150 | 0000:00:00.0 |\n| N/A | {m}MiB / 32768MiB |'
        for i, m in enumerate(used)
    )


class DeviceSelection(unittest.TestCase):
    def select(self, text, allowed="all", bad=()):
        output, errors = io.StringIO(), io.StringIO()
        def probe(args, *, env, **kwargs):
            self.assertIn("15s", args)
            self.assertIn("--kill-after=3s", args)
            gpu = int(env["CUDA_VISIBLE_DEVICES"])
            return subprocess.CompletedProcess(args, 137 if gpu in bad else 0)
        with patch.object(sys, "argv", ["selector", "--report"]), \
                patch.object(sys, "stdin", io.StringIO(text)), \
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=allowed), \
                patch.object(selector.subprocess, "run", side_effect=probe) as run, \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = selector.main()
        return status, output.getvalue().strip(), run.call_count

    def test_busy_and_hung_devices_are_excluded(self):
        result = self.select(report([17500] * 4 + [146, 17500, 17500, 17500] + [68] * 4), bad={4})
        self.assertEqual(result, (0, "8,9,10,11", 5))

    def test_explicit_device_scope_is_preserved(self):
        self.assertEqual(self.select(report([68] * 12), allowed="8,9,10,11"), (0, "8,9,10,11", 4))

    def test_insufficient_devices_fail_without_partial_selection(self):
        status, text, _ = self.select(report([68] * 4), bad={1})
        self.assertEqual((status, text), (1, ""))

    def test_malformed_report_fails(self):
        self.assertEqual(self.select("no device report"), (1, "", 0))

    def test_duplicate_rows_cannot_fill_device_count(self):
        self.assertEqual(self.select(report([68]) * 5)[0], 1)


if __name__ == "__main__":
    unittest.main()
