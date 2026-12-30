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

## KunlunXin TLE AllGather

Run [tle_allgather_xpu.py](tle_allgather_xpu.py) from the repository root in
a FlagTree XPU environment with FlagCX enabled. Tested with [FlagTree PR
2070](https://github.com/flagos-ai/FlagTree/pull/2070) at `04cd5948`, XCCL
and 2, 4 or 8 P800s on one node. Set `FLAGCX_LIB_PATH`, `FLAGCX_INCLUDE_PATH`
and `FLAGCX_BITCODE_PATH` to the matching host library, headers and XPU
device bitcode. The KunlunXin PyTorch plugin registers XCCL as `kccl`.

```sh
export FLAGCX_USE_HETERO_COMM=1 FLAGCX_MEM_ENABLE=1 FLAGCX_VMM_ENABLE=0 FLAGCX_P2P_DISABLE=0
XPU_VISIBLE_DEVICES=2,3 CUDA_VISIBLE_DEVICES=2,3 \
  torchrun --standalone --nproc-per-node=2 test/perf/device_api/tle_allgather_xpu.py --autotune

for dtype in float16 bfloat16 float32
do
  XPU_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    torchrun --standalone --nproc-per-node=8 test/perf/device_api/tle_allgather_xpu.py \
      --autotune --dtype "$dtype" --rounds 3 --iters 5
done
```

For four ranks, set both device lists to `4,5,6,7` and pass
`--nproc-per-node=4`. Each rank contributes an equal number of rows to
the output. Use `--shapes 64x64 4096x4096` to override the five default
output shapes and derive CTA counts from the number of output elements.
TLE transports BF16 as 16-bit words. PyTorch uses the requested dtype.

The benchmark probes peer mappings before making remote writes.

- On fully connected ranks, `direct` launches a device barrier, a push
  kernel and a second barrier. For up to 256 KiB of input per rank,
  `fused` executes both barriers and all stores in one single-CTA kernel.
- For 128 KiB through 8 MiB per rank on a fully connected team,
  `--autotune` also tests `split`. Each remote CTA uses a distinct
  channel for its destination distance and stripe. All ranks launch
  the same grid `(world, stripes)` with one or two stripes. The grid
  must fit in 12 clusters and use at most eight channels. Local CTAs
  only write the self shard. Kernel completion joins the local copies
  with the remote transfers.
- Add `--rendezvous` to tune three additional configurations on these
  same grids. This requires the XPU barrier extensions in both FlagTree
  and the FlagCX device bitcode. Unmodified PR 2070 can run the regular
  benchmark without this option. `ready` uses a transfer-free Pre and
  `sync_remote` for Post. `pipeline` splits Pre into a release arrival
  and an acquire wait around destination address resolution.
  `peer` uses directed Ready/Done exchanges. For each stripe the remote
  program sends Ready to its writer and waits for its target. After the
  copy it drains only that target, sends Done and waits for its writer.
  Kernel completion joins all stripes. The algorithm uses the same cyclic
  distance calculation on every directly connected team.
  Each CTA waits before storing. The input must be disjoint from the symmetric
  output and previous consumers must complete on the launch stream or
  through an event dependency. See the [completion contract](../../../docs/device_api_completion.md).
- For two fully connected groups of four with a link between each rank
  and rank `rank ^ 4`, `paired` first exchanges shards across groups and
  then distributes both shards within each group. Three one-word XCCL
  AllReduces order these two TLE kernels and count toward latency.
  Unsupported peer mappings stop the benchmark.

Each configuration lists the mode, block size in elements, per-core
`buffer_size_limit` in bytes and CTAs per destination. The fixed run
compares 8192/512 to a 128 KiB block with a 2048-byte limit for inputs
of at least 128 KiB per rank. With `--autotune`, all ranks test the same
ordered candidates for each shape, including 512, 1024 and 2048-byte
limits, blocks up to 65536 FP16/BF16 or 32768 FP32 elements, and a
reduced CTA count for grids larger than 12 P800 clusters. Each candidate
must pass a back-to-back buffer reuse test with different inputs. The
winner minimizes the median of three slowest-rank timings, each with two
warmups and five timed calls. Selection applies to the current run only.

The final comparison uses PyTorch `all_gather_into_tensor` as the XCCL
reference and alternates measurement order. Each round warms up five
times and times `--iters` calls (default 10), including final device
completion. Every method checks its last result against a host reference
and verifies an 8192-element guard outside the timed region. Reported
times are the median of the slowest rank per round over `--rounds`
rounds (default 6).

For 256 KiB of FP16 input per rank on two P800s, run the commands below
with the extended FlagTree and FlagCX builds. For four ranks use
`--nproc-per-node=4`, four connected devices and `--shapes 512x1024`.
The second command rotates eight configurations with changing input,
a partial final block and both same-stream and event-ordered consumers.

```sh
export XPU_VISIBLE_DEVICES=2,3 CUDA_VISIBLE_DEVICES=2,3
torchrun --standalone --nproc-per-node=2 test/perf/device_api/tle_allgather_xpu.py \
  --autotune --rendezvous --shapes 256x1024 --rounds 10 --iters 100
torchrun --standalone --nproc-per-node=2 test/perf/device_api/check_tle_allgather_xpu.py
```
