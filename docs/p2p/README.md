# P2P Engine

[FlagCX](../../README.md) / P2P Engine

The P2P Engine moves data between services that manage their own memory
and connect by endpoint. For example, a prefill worker can write KV cache
blocks directly into a decode worker's registered pool. The workers do not
need to join a common FlagCX communicator.

| If you need to… | Start with |
| --- | --- |
| Configure both endpoints or upgrade from legacy v3 | [Engine selection](#engine-selection) |
| Push scattered KV blocks from Python | [Batched writes](#transfer-non-contiguous-kv-blocks) |
| Check transfer results and release buffers safely | [Transfer completion and shutdown](#transfer-completion-and-shutdown) |
| Measure one-sided read and write latency | [C++ benchmark](#benchmark-reads-and-writes) |
| Pull buffers through a NIXL agent | [NIXL integration](#nixl-integration) |
| Send a tensor to a rank in an existing group | [Collective communication](../collective/README.md#supported-operations) |

## Transfer non-contiguous KV blocks

The [Python benchmark](../../test/perf/kv_transfer/kv_transfer_benchmark_noncontig.py)
uses two hosts. The client scatters tagged blocks in its local pool and
writes them to different offsets in the server's pool. The server checks
each destination block against its expected tag.

### Prepare both hosts

Use hosts with working GPU RDMA, mutually reachable addresses, PyTorch with
CUDA support and `pyzmq`. Start with a [source checkout](../getting_started.md#obtain-source-code)
on each host. Install the [Python build dependencies](../../pyproject.toml)
in the active environment first. The installation builds both the native
library and the `flagcx._C` extension needed to import the Python package.

```sh
FLAGCX_ADAPTOR=nvidia python3 -m pip install . --no-build-isolation
export SERVER_IP=192.0.2.10
```

Replace `192.0.2.10` on **both hosts** with the server's reachable IP address.
The server binds its control socket to that address. The default ZMQ port
is `4566`. The engine also advertises its own RPC port during setup.

### Start the receiver

From the repository root on the decode host, run the following command.

```sh
python3 test/perf/kv_transfer/kv_transfer_benchmark_noncontig.py \
  --connector=flagcx --role=server --remote-ip="$SERVER_IP" \
  --pool-gb=1 --block-bytes=8192 --sizes=1M,4M,16M --iters=10
```

### Start the sender

From the repository root on the prefill host, run the matching client.

```sh
python3 test/perf/kv_transfer/kv_transfer_benchmark_noncontig.py \
  --connector=flagcx --role=client --remote-ip="$SERVER_IP" \
  --pool-gb=1 --block-bytes=8192 --sizes=1M,4M,16M --iters=10
```

Keep the pool size, block size, payloads, seed and iteration counts identical.
Each 1 MiB payload contains 128 scattered 8 KiB blocks. The two processes
print latency, bandwidth and work request counts per size. Check for
`VERIFY FAIL` on the server and `Done.` on both hosts. A skipped size
exceeds the pool capacity.

This script exercises `flagcxP2pBatchWriteSync`. The similarly named
[contiguous benchmark](../../test/perf/kv_transfer/kv_transfer_benchmark.py)
uses `flagcxPut` or `flagcxBatchPut` on a communicator for its FlagCX path.
Both benchmarks measure transfers outside the vLLM scheduler.

## How peers connect

The application exchanges a session address and buffer locations through
its control channel. The engine exchanges registration metadata when peers
connect. The KV example uses ZMQ for application messages, while the
[C++ benchmark](../../test/perf/host_api/test_p2p_engine.cpp) uses MPI.

```text
Prefill worker (client)                        Decode worker (server)
Register source pool                           Register destination pool
                                               Start RPC server
                          <------------------  Publish session and pool base
Connect to session        <----------------->  Exchange region metadata
Write blocks              ------------------>  Registered destination ranges
Wait for completion
Notify receiver           ------------------>  Check received blocks
```

Register all participating regions **before the handshake**. Keep both
pools alive until outstanding work has finished and the peers have agreed
that the buffers can be reused. A local completion check alone does not
tell the receiving application when to consume a block.

### C++ interface

The [public header](../../flagcx/include/flagcx_p2p.h) defines the engine,
connection, memory registration and remote descriptor types.

| Step | RPC-based workflow |
| --- | --- |
| Initialize | Select the local device, create an engine with `flagcxP2pEngineCreate` and register buffers with `flagcxP2pEngineReg`. |
| Listen | On the target, call `flagcxP2pEngineStartRpcServer` and publish the host and `flagcxP2pEngineGetRpcPort` result. |
| Connect | Pass `host:rpc_port` to `flagcxP2pEngineGetConn`. The engine owns and caches this connection. |
| Describe | Use `flagcxP2pEngineMakeDesc` with the connection, remote virtual address and byte length. Keep each range inside a registered region. |
| Transfer | Use `flagcxP2pEngineRead` to pull data or `flagcxP2pEngineWrite` to push it. Use `flagcxP2pEngineReadVector` or `flagcxP2pEngineWriteVector` for multiple ranges. |
| Finish | Follow the [shutdown steps](#transfer-completion-and-shutdown) before releasing registrations with `flagcxP2pEngineMrDestroy` and destroying the engine. |

### Python interface

[`FLAGCXLibrary`](../../src/flagcx/api.py) exposes the RPC workflow through
`ctypes`. The Python binding covers synchronous batched writes. The C++
interface also exposes asynchronous reads and writes.

| Caller | Python methods |
| --- | --- |
| Both peers | `flagcxP2pEngineCreate`, `flagcxP2pRegister` or `flagcxP2pRegisterHost` |
| Receiver | `flagcxP2pStartRpcServer`, `flagcxP2pGetRpcPort` |
| Sender | `flagcxP2pGetConn`, `flagcxP2pBatchWriteSync` |
| Either peer using the shared engine | `flagcxP2pEngineConnDrain` for one connection or `flagcxP2pEngineDrain` for the entire engine |
| Both peers | `flagcxP2pEngineDestroy` |

The sender supplies three equal-length lists of source addresses,
destination addresses and byte counts. Item `i` in each list describes
one block. See `FlagCXTransport` in the [KV example](../../test/perf/kv_transfer/kv_transfer_benchmark_noncontig.py)
for pool registration, address exchange and cleanup.

### Transfer completion and shutdown

For asynchronous C++ transfers, check the submission result first. A zero
transfer ID means the operation completed during submission. For a nonzero
ID, call `flagcxP2pEngineSupportsTransferResult()` to choose a polling method.

- **Shared engine** — Call `flagcxP2pEngineTest` and check both its return
  value and `done`. Retry while the result is `flagcxSuccess` and `done` is
  zero. The call consumes a completed ID. A transfer can itself fail with
  `flagcxNotSupported`, so use the capability query to identify the engine.
- **Legacy IBRC and ACCL** — Poll `flagcxP2pEngineXferStatus` for completion.
  It does not report success or failure. `flagcxP2pEngineTest` returns
  `flagcxNotSupported` for nonzero IDs.

The [C++ benchmark](../../test/perf/host_api/test_p2p_engine.cpp) selects
between these polling methods at build time.

To shut down a shared engine safely, coordinate with all peers.

1. Call `flagcxP2pEngineConnDrain` for one connection or `flagcxP2pEngineDrain`
   for the entire engine. Either call permanently stops new local submissions
   in its scope. Retry on `flagcxInProgress`. Success means all locally
   initiated transfers in that scope have finished. In C++, use
   `flagcxP2pEngineTest` to collect any remaining asynchronous results.
2. **Draining the target still allows remote reads and writes.** Before
   deregistering or freeing memory, confirm that every initiator has stopped
   new accesses and finished all outstanding accesses.
3. Release the registrations and destroy any connections you own directly
   before destroying the engine. The engine handles connections returned by
   `flagcxP2pEngineGetConn`.

If progress fails, keep handles and buffers alive. Stop issuing calls, wait
for all callers to exit and use blocking destruction. Legacy builds return
`flagcxNotSupported` for both drain calls.

In Python, retry a drain call on `False`. A return value of `True` confirms
local completion. Unsupported drain calls raise `NotImplementedError`.
`flagcxP2pBatchWriteSync` reports transfer failures through `RuntimeError`.

## Benchmark reads and writes

The [host benchmark](../../test/perf/host_api/test_p2p_engine.cpp) requires
exactly two MPI ranks. Rank 0 owns the target buffer and rank 1 initiates
transfers. With MPI and the NVIDIA SDK installed, run from the repository root.

```sh
make USE_NVIDIA=1
make -C test/perf/host_api USE_NVIDIA=1
FLAGCX_P2P_PERF_OP=both mpirun -np 2 \
  ./test/perf/host_api/build/bin/perf_p2p_engine -b 4K -e 64M -f 2 -n 10
```

Set `FLAGCX_P2P_PERF_OP` to `read`, `write` or `both`. Each row reports
latency and bandwidth for one message size. For network measurements,
place one rank on each RDMA host using your MPI launcher. A run on a
single host can use a local path when the transport and buffers support IPC.

## NIXL integration

The [NIXL v1.1.0 patch](../../plugin/nixl/README.md) adds a `FLAGCX` backend
to that release of NIXL. It supports inter-node RDMA **READ**, including
vector reads and completion notifications. In this example the server owns
the source data and the client pulls it.

1. Apply the patch and build the plugin using the linked instructions.
2. Make `libplugin_FLAGCX.so` discoverable by NIXL and `libflagcx.so`
   available to the dynamic loader on both hosts.
3. Run the [two-host NIXL benchmark](../../test/perf/p2p/benchmark_flagcx.py)
   with `--op-type=read`. Use the same server address and sizes on both hosts.

## Transports and configuration

### Engine selection

The [root Makefile](../../Makefile) defaults to the shared engine with
control protocol v5 (`USE_SHARED_P2P_ENGINE=1`). To use legacy v3, build
both the library and its tests with `USE_SHARED_P2P_ENGINE=0` on both hosts.
Set the flag to `1` to switch back. Upgrade both peers together and reconnect
using the same engine version and transport.

### Transport selection

- **IBRC** is the default and uses RDMA for remote transfers. Check the
  selected device, port and GID when diagnosing registration or connection
  failures.
- **ACCL / BAREX** requires a build with `USE_ACCL_BAREX=1` and runtime
  selection with `FLAGCX_P2P_TRANSPORT=barex` or `FLAGCX_P2P_TRANSPORT=accl`.
  This variable selects only the transport. See the
  [PPU environment](../../.github/scripts/set_env/ppu.sh).
- **Local transfers** depend on peer locality, IPC eligibility and the
  selected backend. The NIXL preview above documents the inter-node path.

Set runtime options before engine initialization. The
[configuration structure](../../flagcx/include/flagcx_p2p.h) documents
`FLAGCX_P2P_IB_PORT`, `FLAGCX_P2P_GID_INDEX`, `FLAGCX_P2P_QPS_PER_CONN`
and the worker and queue settings.

### Peer compatibility

The shared handshake requires both peers to support memory region (MR) IDs
in embedded descriptors. With IBRC, both peers must also advertise their
port and queue pair (QP) configuration and use the same data splitting mode.
They negotiate the smaller QP count per port. If the merged NICs have
different port counts, each peer uses its first port. When PCI topology is
available, select a NIC that supports both registration and connection setup.

### Worker CPU affinity

On Linux, shared IBRC workers use the intersection of their inherited CPU
set and the CPUs local to every port in the merged NIC. All workers in a
pool can use that full set. They keep their inherited affinity if topology
is unavailable, the intersection is empty or setting affinity fails. The
caller's affinity stays unchanged. Set `FLAGCX_DEBUG=INFO` to check placement.

## Platform coverage

The [CI registry](../../.github/configs/platforms.yml) lists active hardware.
A configured P2P suite may skip individual transports or workloads.

- [KunlunXin](../../.github/configs/kunlunxin.yml) excludes selected shared
  engine GPU reads and the MPI write phase.
- [Enflame](../../.github/configs/enflame.yml) skips MPI writes on the
  runner without an active RDMA adapter.
- [PPU](../../.github/configs/ppu.yml) exercises BAREX and excludes
  IBRC-specific cases and the legacy unit phase.

See the [engine tests](../../test/unittest/p2p/) for coverage of handshakes,
registration bounds, transfers and completion.
