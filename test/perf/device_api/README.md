# Device API benchmarks

These benchmarks use Window registration (`-R 2`), which is also the default.
Explicit `-R 0` and `-R 1` are unsupported.

Build the library and benchmarks with the same `DEVICE_API_BACKEND`.
Each benchmark build asks the platform Makefile to check the shared kernel.
NVIDIA and DU record the configuration of each successful build so that
switching backends or retrying a failed build does not require `make clean`.

Select the Window mode before launching the ranks:

| Communication path / backend | `FLAGCX_TEST_WIN_MODE` | Allocation setting |
|---|---|---|
| Hetero / Default | `asymmetric` (default) | Ordinary IPC-exportable allocation; the launcher defaults `FLAGCX_VMM_ENABLE` to `0` if unset |
| Hetero / Default | `symmetric` | Supported symmetric/VMM allocation, normally `FLAGCX_VMM_ENABLE=1` |
| Homo / NCCL or NVSHMEM | `symmetric` (explicit) | `FLAGCX_VMM_ENABLE=1`; vendor-compatible allocation or the SHMEM symmetric heap |

Default backend runs require the hetero communication path
(`FLAGCX_USE_HETERO_COMM=1`), including on machines with identical devices.
Both Default modes prepare NET registration for cross-node peers. A requested
mode is never silently replaced by the other mode.

`FLAGCX_VMM_ENABLE` enables symmetric-memory functionality; it does not select
the requested Window mode. A symmetric request with VMM disabled returns
`flagcxNotSupported`, including on vendor backends. With VMM enabled, ordinary
IPC-exportable buffers can still be registered explicitly as asymmetric.

For example, with a library built for the Default backend:

```sh
FLAGCX_USE_HETERO_COMM=1 FLAGCX_TEST_WIN_MODE=asymmetric FLAGCX_VMM_ENABLE=0 \
  mpirun -np 2 ./build/bin/perf_allreduce_intranode -R 2
```

The benchmarks synchronize local work and converge import teardown results on
their MPI communicator before releasing backing buffers. Cleanup failure keeps
the backing allocations alive. This application-level coordination does not
change the local semantics of `flagcxCommWindowDeregister`.

For the GDA backend, `net.put` submits one independent request per calling
thread. `flagcxCoopThread`, `flagcxCoopWarp` and `flagcxCoopBlock` select the
submission scope. A warp or block call requires every thread in that group to
participate with the same context, peer and action kind; each thread supplies
its own offsets and length. To send one buffer once, select one issuing thread
and pass `flagcxCoopThread`. A successful put posts the request; use the signal
and flush operations for arrival and completion.

`perf_internode_gda_proxy` selects the GDA scope with
`FLAGCX_BENCH_PUT_SCOPE=thread|warp|block`. For `warp` scope, set
`FLAGCX_BENCH_PRODUCERS` to a positive multiple of 32 so every warp is complete.
The default producer count is 1. Proxy mode supports only `thread`
scope in this benchmark: each producer owns a different chunk, while a Proxy
cooperative put submits one request for the group. GDA combines SQ reservations
and publication by scope. The GDA adapter requires the scoped XPU NetIO API
`xpu_netio_post_write<thread|warp|block>`; the former cooperative write and
separate write-batch SDK entry points are removed.

The benchmark copies self data locally before communication. `CommTime`
measures remote puts, `waitSignal` and `flush`, excluding self copy, payload
validation and the first/last rank barriers. `KernelTime` includes the complete
kernel. `NetBW` uses only bytes sent to remote peers. Chunk signaling sends one
notification per put; batch signaling sends one final notification per peer.

## Comparing repeated runs

Keep one successful benchmark invocation per file, including its result rows.
Alternate baseline and candidate on the same devices. Keep ranks, topology,
backend, provider, window mode, CTA count, warmup, repetitions and completion
point fixed. For a vendor comparison use an equivalent operation and the same
completion point. Preserve the launch command and environment with the logs.

```sh
python3 test/perf/device_api/compare.py \
  --baseline before-1.log before-2.log before-3.log \
  --candidate after-1.log after-2.log after-3.log > comparison.json
```

The comparison keeps FIFO and Window modes, contexts, GDA chunk size, producer
count and scope separate. It checks the case set and rejects failed or duplicate
results. Check the external launch settings separately. Output includes the raw
samples, median, nearest-rank p95, median absolute deviation and percentage
change of the median. The percent change is undefined for a zero baseline.
These statistics describe repeated benchmark averages. Per-operation tail
latency, completion throughput and synchronization counts require separate
instrumentation.
