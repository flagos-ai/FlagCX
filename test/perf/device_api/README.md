# Device API benchmarks

These benchmarks use Window registration (`-R 2`), which is also the default.
Explicit `-R 0` and `-R 1` are unsupported.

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

## MUSA paired-window credit check

The device helper posts the receive-window credit before the payload producer runs. The paired sender waits for credit, puts one compact packet into the registered window, signals the receiving CTA and drains its local sends. The next credit follows consumption of that window. Each pair owns two signal IDs in one context and runs one exchange per generation.

Run the check on two nodes with the same number of ranks per node and one GPU per rank. Build FlagCX for MUSA with Device API support first.

~~~sh
make -C test/perf/device_api USE_MUSA=1 COMPILE_KERNEL=1 musa-paired-exchange
FLAGCX_USE_HETERO_COMM=1 FLAGCX_VMM_ENABLE=0 \
  mpirun -np 16 --host NODE0:8,NODE1:8 --map-by ppr:8:node \
    test/perf/device_api/build/bin/perf_musa_paired_exchange
~~~

The check runs an eager exchange followed by seven Graph replays on the same registered buffers. It verifies changing bytes, header-only packets and untouched receive-window tails.
