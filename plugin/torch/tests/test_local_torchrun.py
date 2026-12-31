"""Exercise the hardware CI launcher with a real two-process Gloo collective."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class LocalTorchrunTest(unittest.TestCase):
    def test_loopback_rendezvous(self):
        launcher = Path(__file__).resolve().parents[3] / ".github/scripts/ci/local_torchrun.sh"
        with tempfile.TemporaryDirectory() as folder:
            worker = Path(folder) / "worker.py"
            worker.write_text(
                "import os, torch, torch.distributed as dist\n"
                "assert os.environ['MASTER_ADDR'] == '127.0.0.1'\n"
                "dist.init_process_group('gloo')\n"
                "assert dist.get_world_size() == 2\n"
                "value = torch.tensor(dist.get_rank() + 1)\n"
                "dist.all_reduce(value)\n"
                "assert value.item() == 3\n"
                "dist.destroy_process_group()\n"
            )
            subprocess.run(
                ["bash", "-ec", 'source "$1"; local_torchrun "$2" 2; exec "${torchrun[@]}" "$3"',
                 "local-torchrun", str(launcher), sys.executable, str(worker)],
                env={**os.environ, "GLOO_SOCKET_IFNAME": "lo", "OMP_NUM_THREADS": "1"},
                check=True, timeout=90,
            )
