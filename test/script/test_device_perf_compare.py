from pathlib import Path
import runpy
import tempfile
import unittest

compare = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                             "perf/device_api/compare.py"))["compare"]


class DevicePerformance(unittest.TestCase):
    def test_repeated_runs_preserve_metric_and_workload(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp) / "old", Path(tmp) / "new"
            lines = """# samples
128 4.0 1 PASS
256 2 3 4 PASS
ctx= 2   512 bytes  3.000 us  7.123 GB/s  PASS
FIFO AlltoAll 128 bytes; 1.234 us; 2.345 GB/s; PASS
Window AlltoAll 128 bytes; 1.234 us; 2.345 GB/s; PASS
128 64 32 4.0 5.0 6.0 0.1 PASS 2 thread
"""
            old.write_text(lines)
            new.write_text(lines.replace("128 4.0", "128 5.0"))
            rows = list(compare([old, old], [old, new]))
            self.assertEqual(len(rows), 15)
            self.assertEqual(rows[0]["candidate"]["p95"], 5)
            self.assertEqual(rows[0]["change_percent"], 12.5)
            for bad in ("", lines * 2, lines.replace("PASS", "FAIL"),
                        lines.replace("thread", "warp"), lines.replace("4.0", "NaN")):
                new.write_text(bad)
                with self.assertRaises(ValueError):
                    list(compare([old], [new]))
