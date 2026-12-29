"""Shared fixtures for host-only regular perf tests."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import yaml

if __package__:
    from .test_iluvatar_runner_ci import timeout_wrapper_unsupported
else:
    from test_iluvatar_runner_ci import timeout_wrapper_unsupported

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github/scripts/ci"
PLAN_ID = "a" * 64
TRANSPORT_OVERRIDES = {
    "FLAGCX_COMM_ID": "192.0.2.9:12345",
    "FLAGCX_DEVICE_ADAPTOR_PLUGIN": "unused-device.so",
    "FLAGCX_CCL_ADAPTOR_PLUGIN": "unused-ccl.so",
    "FLAGCX_NET_ADAPTOR_PLUGIN": "unused-net.so",
    "FLAGCX_PXN_DISABLE": "0",
    "FLAGCX_TOPO_DETECTION_DISABLE": "1",
    "FLAGCX_TOPO_FILE": "/tmp/foreign-topology.xml",
    "FLAGCX_INTERSERVER_ROUTE_FILE": "/tmp/foreign-routes.xml",
    "FLAGCX_NET_CHUNK_SIZE": "8388608",
    "FLAGCX_NET_BUFFER_SIZE": "16777216",
    "FLAGCX_P2P_CHUNK_SIZE": "8388608",
    "FLAGCX_P2P_BUFFER_SIZE": "16777216",
    "FLAGCX_RUNTIME_PROXY": "1",
    "FLAGCX_IB_QPS_PER_CONNECTION": "2",
    "FLAGCX_IB_SPLIT_DATA_ON_QPS": "1",
    "FLAGCX_DMABUF_ENABLE": "1",
    "FLAGCX_GDR_READ_REQUIRES_FLUSH": "1",
    "FLAGCX_GDR_WRITE_REQUIRES_FLUSH": "0",
    "FLAGCX_GDR_FLUSH_DISABLE": "1",
    "FLAGCX_P2P_SCHEDULE_DISABLE": "1",
    "FLAGCX_IBUC_SPLIT_DATA_ON_QPS": "1",
}
sys.path.insert(0, str(CI))
import perf_plan as plan
import check_perf_results as results
import perf_evidence
import ignore_test
import run_perf
import run_perf_rank
sys.path.pop(0)


# Inject loss/delay after the private completion write but before exit.
# Forked Linux timers bypass interpreter teardown, including atexit hooks.
TIMER_EXIT_HOOK = """
import os, signal, sys, time
if sys.argv[0].endswith("timeout_helper.py") and sys.argv[1:2] == ["launch"]:
    write = os.write
    def write_then_stop(fd, data):
        n = write(fd, data)
        if fd == 3 and data.startswith((b"complete ", b"timeout ", b"cancelled ")):
            before_exit()
        return n
    os.write = write_then_stop
"""


def config(platform):
    return yaml.safe_load((ROOT / f".github/configs/{platform}.yml").read_text()).get("ignore_test", {})


def build_report_writer(folder, operation):
    if not shutil.which("c++"):
        raise unittest.SkipTest("requires a C++ compiler")
    binary = folder / ("perf_" + operation)
    subprocess.run(["c++", "-std=c++11", f'-DFIXTURE_OPERATION="{operation}"',
                    "-I", str(ROOT / "test/include"),
                    str(Path(__file__).with_name("perf_report_fixture.cpp")), "-o", str(binary)], check=True)
    return binary


class PerfTestCase(unittest.TestCase):
    def setUp(self):
        # Simulate a PR head that differs from the event commit.
        environment = patch.dict(os.environ, GITHUB_ACTIONS="true", GITHUB_SHA="e" * 40,
                                 FLAGCX_CI_RUNNER_IP="192.0.2.4",
                                 FLAGCX_CI_REQUESTED_REF="a" * 40, FLAGCX_CI_CHECKOUT_SHA="a" * 40)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("FLAGCX_CI_HETERO_SENDRECV_MAX_BYTES", None)

@contextlib.contextmanager
def planned_driver(platform, **overrides):
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        root = Path(tmp)
        cmd, env = fake_perf_driver(root, platform)
        with patch.dict(os.environ, env, **overrides):
            plan.initialize(platform)
            yield root, plan.directory(platform), cmd


def fake_perf_driver(root, platform):
    reason = timeout_wrapper_unsupported()
    if reason:
        raise unittest.SkipTest(reason)
    scripts = root / "ci"
    shutil.copytree(CI, scripts)
    for op in plan.OPERATIONS["homo"]:
        binary = root / ("perf_" + op)
        binary.write_text(FAKE_PERF)
        binary.chmod(0o755)
    # Keep both timeout wrappers and the rank entry point. One fake benchmark
    # writes all four reports so these tests need no MPI installation.
    launcher = root / "mpirun"
    launcher.write_text("""#!/bin/bash
set -eu
[[ "$1 $2 $3" == "-np 4 --allow-run-as-root" ]]
shift 3
while [[ "$1" == -x ]]; do shift 2; done
# Open MPI can consume stdin to forward it to rank zero.
cat >/dev/null
export FLAGCX_UNIRUNNER_GROUPSIZE=1 FLAGCX_C2C_LATE_OPTION=1
exec "$@"
""")
    launcher.chmod(0o755)
    env = dict(FLAGCX_CI_PLATFORM=platform, FLAGCX_CI_IGNORE_TEST=json.dumps(config(platform)),
               FLAGCX_CI_RUNNER_IP="192.0.2.44", FLAGCX_CI_LOG_DIR=str(root),
               FLAGCX_CI_MPIRUN=str(launcher), FLAGCX_CI_MPI_DIAGNOSTICS_AFTER="off",
               GITHUB_STEP_SUMMARY=str(root / "summary.md"), GITHUB_OUTPUT=str(root / "outputs"),
               LAUNCH_LOG=str(root / "launched"))
    return ["bash", str(scripts / "run_perf_modes.sh"), str(root)], env


FAKE_PERF = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
assert not any(k.startswith(("FLAGCX_UNIRUNNER_", "FLAGCX_C2C_")) for k in os.environ)
folder = Path(os.environ['FLAGCX_CI_SAMPLE_DIR'])
with open(os.environ['LAUNCH_LOG'], 'a') as launches:
    print('/'.join(folder.parts[-3:]), file=launches)
if str(folder).endswith(os.getenv('FAIL_KEY', 'no-failure')):
    sys.exit(int(os.getenv('FAIL_CODE', '7')))
op = folder.name
runner = os.environ['FLAGCX_CI_EXPECT_API_RUNNER']
unsupported = os.environ['FLAGCX_CI_EXPECT_ASYNC_POLICY'] == 'allow_not_supported'
variant = os.environ['FLAGCX_CI_PERF_VARIANT']
apis = ['groupStart', 'send', 'recv', 'groupEnd'] if op == 'sendrecv' else [op]
iterations = int(sys.argv[sys.argv.index('-n')+1])
def arg_bytes(option):
    value = sys.argv[sys.argv.index(option) + 1]
    units = {'K': 1024, 'M': 1024**2, 'G': 1024**3}
    return int(value[:-1]) * units[value[-1]] if value[-1] in units else int(value)

def sizes():
    size, end = arg_bytes('-b'), arg_bytes('-e')
    factor = int(sys.argv[sys.argv.index('-f') + 1])
    assert size > 0 and factor > 1
    while size <= end:
        yield size
        size *= factor

for rank in range(4):
    with (folder / f'rank-{rank}.jsonl').open('w') as out:
        for size in sizes():
            if rank == 0:
                print(f"[PERF STAGE] phase=measure bytes={size}")
            for api in apis:
                chunk = size // 4
                source = size if rank == 0 else 0
                sent, received, elements_bytes = {
                    "allreduce": (size, size, size), "reduce": (size, source, size),
                    "alltoall": (size, size, chunk), "alltoallv": (size//2, size//2, size//2),
                    "gather": (chunk, source, chunk), "allgather": (chunk, size, chunk),
                    "scatter": (source, chunk, chunk), "reducescatter": (size, chunk, chunk),
                    "broadcast": (source, size, size), "send": (size, 0, size), "recv": (0, size, size),
                    "groupStart": (0, 0, 0), "groupEnd": (0, 0, 0),
                }[api]
                bw = size / 1e9
                factor = dict(allreduce=1.5, sendrecv=1, broadcast=1, reduce=1).get(op, .75)
                extra = {}
                if api in ('send', 'recv'):
                    peer = (rank + (1 if api == 'send' else -1)) % 4
                    if runner == 'UNI' or (runner == 'HYBRID' and rank // 2 != peer // 2):
                        extra['peer_transport'] = os.environ['FLAGCX_CI_EXPECT_PEER_TRANSPORT']
                if api == 'alltoallv':
                    block = size // 8
                    counts = [block if i == (rank ^ 2) else 0 for i in range(4)]
                    offsets = [(i + 1 - rank % 2) // 2 * block for i in range(4)]
                    extra.update(sendcounts=counts, recvcounts=counts, sdispls=offsets, rdispls=offsets)
                print(json.dumps(dict(plan_id=os.environ["FLAGCX_CI_PERF_PLAN_ID"],
                      invocation_id=os.environ["FLAGCX_CI_PERF_INVOCATION_ID"], rank=rank, device=rank,
                      device_valid=True, operation=op, api=api, configured_runner=runner,
                      comm_type='HOMO' if runner == 'HOMO' else 'HYBRID',
                      dtype=None if api.startswith('group') else 'float32',
                      red_op='sum' if op in ('reduce', 'allreduce', 'reducescatter') else None,
                      use_hetero_comm=int(os.environ["FLAGCX_USE_HETERO_COMM"]),
                      cluster_split=2 if os.environ.get("FLAGCX_CLUSTER_SPLIT_LIST") == "2" else None,
                      p2p_disabled=os.environ.get("FLAGCX_P2P_DISABLE") == "1",
                      peer={'send': (rank+1)%4, 'recv': (rank-1)%4}.get(api, -1),
                      cluster_id=0 if runner == 'HOMO' else rank // 2,
                      clusters=1 if runner == 'HOMO' else 2, root=0 if '-r' in sys.argv else -1,
                      bytes=size, input_bytes=sent, output_bytes=received, count=elements_bytes//4,
                      iterations=iterations, verified=True, elapsed=1, alg_bw=bw, bus_bw=bw*factor,
                      async_check='NOT_SUPPORTED' if unsupported else 'PASS',
                      async_query_result=9 if unsupported else 0, async_error=None if unsupported else 0,
                      variant=variant, **extra)), file=out)
'''
