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
the output. Use `--shapes 64x64 4096x4096` to override the seven default
output shapes. With two FP16 ranks these cover 4 KiB, 256 KiB, 512 KiB,
1 MiB, 4 MiB, 16 MiB and 96 MiB per input rank. Explicitly naming a default shape preserves its original
grid. Other shapes derive CTA counts from the number of output elements.
TLE transports BF16 as 16-bit words. PyTorch uses the requested dtype.

The benchmark probes peer mappings before making remote writes.
The same probe reads each device's intra-node rank. If the ranks form
a permutation of the team, the striped push uses the local rank as a
compile-time constant for this context. Without a valid probe it looks
up the rank on the device. Neither path binds input or output tensors.
The push kernel checks divisibility at compile time. Full tiles use
unmasked transfers when the input count is a multiple of the block
size. All other shapes keep bounds checks on loads and stores.

- On fully connected ranks, `direct` launches a device barrier, a push
  kernel and a second barrier. For up to 256 KiB of input per rank,
  `fused` executes both barriers and all stores in one single-CTA kernel.
- On fully connected teams, `--autotune` also tests `split` at every
  size. Each CTA, including the local copy, owns a separate full-team
  barrier channel for its destination distance and stripe. The grid is
  `(world, stripes)` with at most eight channels and at least one tile
  per stripe. Every CTA waits for all ranks on its channel before the
  first store and drains the team before the final barrier completes.
  Different channels can progress independently. Kernel completion joins
  all stripes. The input must be disjoint from the symmetric output.
  Order previous consumers on the launch stream or by event dependency.
- If the XPU launcher advertises `supports_cluster_core_num`, autotuning
  also tests `split32` for whole 64 KiB tiles up to 8 MiB per rank on
  fully connected teams. It uses the same barriers and one stripe with
  32 cores per cluster and 2 KiB per core. Older launchers always start
  64 cores, so they must skip this candidate. The tuning cache records
  the capability.
- For inputs above 8 MiB per rank, `asymmetric` assigns one CTA to the
  entire local shard and two to four stripes to each remote destination.
  The grid uses `(world - 1) * stripes + 1` channels. It is eligible
  only when this fits within eight channels. Each channel uses the same
  full-team Pre and Post barriers as `split`.
- The optional `--rendezvous` adds `pipeline` with split-phase Pre.
  A release arrival and an acquire wait surround the address lookup.
  This requires the XPU barrier extensions in FlagTree and FlagCX and
  no pending transfers at entry. Every rank still participates and Post
  uses ordinary full-team sync. The default search uses ordinary sync
  for both phases. Directed peer exchanges are excluded from both searches
  and cannot be replayed from earlier reports.
  See the [completion contract](../../../docs/device_api_completion.md).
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
reduced CTA count for grids larger than 12 P800 clusters. For striped
transfers consisting of full 128 KiB tiles the search also tries a
4096-byte per-core limit at the same block size and stripe counts.
Every measured candidate must pass a back-to-back buffer reuse test
with different inputs.

1. Screen each striped grid using the largest available block and the
   lowest limit for that block. For each striped mode, test the remaining
   block and limit combinations for the two fastest stripe counts.
   Screen all non-striped configurations. Each screening uses three
   batches of two warmups and five timed calls. Rank candidates by
   median slowest-rank time.
2. Retest the top two and candidates within both 5% and 8 µs of the
   fastest screening time. Rotate the order for six batches of five
   warmups and 40 timed calls. Within both 1% and 0.5 µs of the best
   confirmation median, keep candidates whose median absolute deviation
   is within both 0.5% of the best latency and 0.25 µs of the lowest
   deviation in this group. Prefer fewer stripes, then larger blocks,
   smaller buffers and lower median latency.
3. Cache the winner for identical shapes and baseline grids within
   the current invocation. By default each fresh job searches independently.

For ordinary launches on a fully connected P800 pair, save a search
and reuse its winners on a later run with the same environment.

```sh
export XPU_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
bench=test/perf/device_api/tle_allgather_xpu.py
torchrun --standalone --nproc-per-node=2 "$bench" --autotune --json-output search.json
torchrun --standalone --nproc-per-node=2 "$bench" --autotune --reuse-tuning search.json --json-output replay.json
```

Rank zero reads the optional report and broadcasts a candidate index.
Reuse requires matching hostname, device name and visibility, team size,
route, dtype, launch mode, library versions and build fingerprint. Keep
the hostname stable across containers. Missing files, incompatible
reports and selections outside the current search space trigger a new
search. The report records `reused` for a disk hit and `cache_hit` for
either type of hit. Reuse still checks outputs and guards. Run without
`--reuse-tuning` after a topology or driver change or when using
`--verify-tuning` to retest the finalists.

Add `--prepare` to bind each striped kernel to the exact tensors and
configuration before the warmup loop. A prepared launch still resolves
the current stream on each call. Rebind whenever the input, output,
device, context, or configuration changes. The callable retains its
tensors, so release it before communicator teardown. This measures
repeated calls with fixed buffers and excludes the cost of binding.
It applies to both tuning and final timing. Other routes retain the
ordinary launch path. Omit this option to measure normal JIT dispatch.

Pass `--json-output run.json` to record the configuration, per-batch
slowest-rank averages in microseconds, order, cache hits and rank-zero
search time (including validation and any JIT work). The search is
outside the final comparison. The report includes omitted configurations
in `skipped` and confirmation variability in `mad_us`. Add
`--verify-tuning` to screen every legal candidate and retime all
finalists independently on the first search for each shape. Use
identical batch lengths for latency comparisons.
Keep a copy of `tle_allgather_tuning.py` next to the benchmark when
running outside the checkout.

The final comparison uses PyTorch `all_gather_into_tensor` as the XCCL
reference and rotates measurement order. Each round warms up five
times and times `--iters` calls (default 10), including final device
completion. Every method checks its last result against a host reference
and verifies an 8192-element guard outside the timed region. Reported
times are the median of the slowest rank per round over `--rounds`
rounds (default 6).

Use a FlagTree build that releases its XPU memory pool before tearing
down XSHMEM. Release user references to the pool, symmetric tensors and
their contexts before calling `tle.cleanup_communicator()`. The XSHMEM
backend supports one world per process. Use fresh torchrun workers for
independent launches.

To repeat the FP16 selection on the five standard shapes plus four
intermediate sizes, launch multiple independent jobs. The verification
job retimes the finalists and reuses the selected configuration on the
second occurrence of the same shape.

```sh
export XPU_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
bench=test/perf/device_api/tle_allgather_xpu.py
for i in 1 2 3
do
  torchrun --standalone --nproc-per-node=2 "$bench" --autotune \
    --rounds 6 --iters 10 --json-output "sweep$i.json" \
    --shapes 64x64 256x1024 4096x1024 4096x4096 8192x12288 510x512 514x512 512x1024 1024x1024
done
torchrun --standalone --nproc-per-node=2 "$bench" --autotune \
  --verify-tuning --rounds 6 --iters 40 --json-output verify.json --shapes 256x1024 256x1024
```

For 256 KiB of FP16 input per rank on two P800s, run the commands below
with the extended FlagTree and FlagCX builds. For four ranks use
`--nproc-per-node=4`, four connected devices and `--shapes 512x1024`.
The second command rotates stripe configurations with changing input,
a partial final block and both same-stream and event-ordered consumers.
It also delays each rank in turn and checks the output from an independent
stream before releasing the delayed rank. This test requires the split-phase
extension and concurrent streams. It exercises public signal slots alongside
team barriers and includes a masked transfer just above 8 MiB per rank.

```sh
export XPU_VISIBLE_DEVICES=2,3 CUDA_VISIBLE_DEVICES=2,3
torchrun --standalone --nproc-per-node=2 test/perf/device_api/tle_allgather_xpu.py \
  --autotune --shapes 256x1024 --rounds 10 --iters 100 --json-output run.json
torchrun --standalone --nproc-per-node=2 test/perf/device_api/check_tle_allgather_xpu.py
```
