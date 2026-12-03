# MetaX UniRunner and experimental CI

Build the native shared executor and Default Device API backend with:

```bash
make -j USE_METAX=1 COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1
```

The MACA translation unit includes the same executor implementation used by
CUDA, Hygon/DU and PPU. Runtime device attributes and occupancy determine the
cooperative launch budget; no fixed occupancy or ordinary-launch substitute
is used. Scalar reductions support int8, uint8, int32, uint32, int64, uint64,
FP32 and FP64. FP16/BF16 reductions are rejected before execution. Fused GEMM
uses FP32. The native executor is separate from the Device API bitcode exports;
existing native, Scalar IR, Unified IR and bitcode tests remain required.

## Allocation purposes

The internal latest adaptor appends a `deviceMallocWithFlags` callback,
implemented by all built-in adaptors.
The frozen v1 plugin ABI, public device handle and plugin version are unchanged.
The DAG pool calls the adaptor callback directly;
host semaphore allocation uses the original `deviceMalloc`. Each adaptor
validates purpose bits and delegates `DEFAULT` to its original allocator.
Before publishing an upgraded v1 plugin, the loader installs a compatibility
callback that validates purpose bits and delegates to that plugin's original
allocator with the same arguments. An allocation error is returned without
retrying a different allocator.

| Adaptor | Synchronous device allocation for `UNIRUNNER` |
|---|---|
| MetaX | `mcMalloc` |
| CUDA, Hygon/DU, HIP, PPU, Iluvatar, MUSA, Ascend, MLU, Kunlunxin, TOPS, TSMicro, PTPU | Original `deviceMalloc` |

The first consumer is the local DAG `streamFlagsPool`. This purpose is not
applied to IPC scratch, shared ready/progress or network signal allocations.
MetaX ordinary synchronous device allocations keep finegrained. Host, managed
and asynchronous allocations retain the original path. No HOST SIGNAL or
host-mapped DAG flag pool is introduced. GDR/VMM allocation, SYNC_MEMOPS and
remote-write flush policies are unchanged.

Earlier CI passed baseline memops on `mcMalloc` and rejected the tested
extended-allocation addresses, including finegrained and Default. This is the
reason for the MetaX policy; it does not establish a permanent restriction for
every finegrained address alias or SDK version.

The pool retains its original fields, geometric growth and host-side address
array resizing. Growth does not initialize the replacement device allocation;
each invocation clears its active node words before execution. A single pending
pointer retains a failed rollback allocation and must be retired before another
growth. Existing execution and recovery drains remain required before reset,
replacement or destruction.

## Execution and errors

No new device-control runtime self-test or first-use capability preparation is
performed. MetaX joins the existing CUDA, Hygon/DU, PPU and MUSA initialization
path, including its host-mapped stream-value check. GroupedAG uses the same
compiled-kernel and stream-value conditions on all these platforms. Device
control words are validated through actual algorithm execution. These conditions
do not imply remote-write flush support. SDK allocation, memops, launch and
synchronization errors remain errors, with the existing preparation/error
convergence across ranks. Explicit GroupedAG (algorithm 7) never silently passes
by executing P2pAG instead. Logs identify actual selection, residency budget and
native launchers.

## Experimental CI

The `perf-test-experimental (metax)` job follows the existing L2/L3 platform
routing. It uses four MPI ranks, `MACA_VISIBLE_DEVICES=0,2,4,6`, the selected
MetaX HCAs and `COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1`. Symmem's separate GPU
selection and PXN's GPU/HCA override remain unchanged.

The platform script prepares the MACA build, device selection and network
environment, then sources the [common UniRunner acceptance list](unirunner_ci.md).
It runs the same seven FP32 GTest cases and five verified FP32 perf invocations
as CUDA, Hygon, PPU and MUSA, all with four MPI ranks. The shared list excludes
half-precision rejection tests and does not impose algorithm/launcher-log gates,
per-rank XML validation or a custom invocation result table.

SlicedAR uses 64 KiB–64 MiB, warmup 20 and iterations 200. The common
`FLAGCX_CI_UNIRUNNER_SLICED_AR_MAX_BYTES` takes precedence over the compatible
`FLAGCX_CI_METAX_SLICED_AR_MAX_BYTES` override, then the `64M` default. Both
controls reach the managed test container. Existing deadlines, cleanup, build
and invocation log artifacts, and the platform completion gate remain in use.
Both ordinary and experimental MetaX jobs are required when MetaX is selected.

The existing exclusions remain:

- `DeviceAdaptorTest.StreamWaitWriteValue64`
- `DeviceAdaptorTest.StreamWaitValue64RemoteFlushCapability`
- `RmaTest.IpcGetSameStreamCompletion`

These still use the original allocation policy. Device API intra remains the
IPC visibility acceptance; RDMA probe sources and entry points stay absent.

## Validation

Hardware validation is required before declaring support complete:

1. Build MetaX native and Device API bitcode targets, and the other platform
   builds affected by the latest-adaptor extension.
2. Run adaptor compatibility, core stream-value probe, and runner stream-flag
   pool lifecycle unit tests.
3. Run the experimental job and require every matrix entry to pass with actual
   native launcher evidence for the kernel algorithms.
4. Re-run ordinary MetaX CI, especially Device API intra/native/IR/bitcode and
   communicator lifecycle checks. Check that unsupported remote flush does not
   become advertised as available.

Source and script checks do not establish MACA compilation, cooperative
residency, stream/kernel coherence, IPC visibility or hardware performance.
