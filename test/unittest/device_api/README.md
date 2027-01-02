# Device API regression tests

## Barrier contract and migration

All three teams expose `sync()`. Only INTRA has `arrive()` and `wait()`.
This holds for every constructor of a WORLD session, including a session
constructed with the INTRA tag. Keep the original context, cooperation group,
barrier index and Net fence.

For an adjacent INTER or WORLD Release arrival and Acquire wait with no
work in between, use a single call on the same session.

```cpp
bar.sync(flagcxDeviceMemoryOrderAcqRel, flagcxDevNetFenceLevel::Relaxed);
```

If another rank needs work performed between arrival and wait, move the
dependency to an explicit notification protocol before using a blocking
sync.

Device IR ABI v2 changes the public barrier symbols. Rebuild callers and
device bitcode together. Consumers supporting both versions can select
the declarations using `FLAGCX_DEVICE_IR_ABI_VERSION` in `flagcx_device_enums.h`.
The following changes apply when migrating from v1 to v2.

* Scalar IR removes `flagcxInterBarrierArriveS`, `flagcxInterBarrierWaitS`,
  `flagcxWorldBarrierArriveS` and `flagcxWorldBarrierWaitS`. Use
  `flagcxInterBarrierSyncS` or `flagcxWorldBarrierSyncS`.
* Unified IR takes `teamKind` as the second argument of all three calls.
  Pass `FLAGCX_TEAM_INTRA` to `flagcxDevBarrierArrive` and
  `flagcxDevBarrierWait`. Use `flagcxDevBarrierSync` for INTER and WORLD.
  Validate the team before launching the kernel. Unsupported split calls
  trap where supported and otherwise return without synchronizing.

K8 and K9 check INTRA sync and split separately. On the six SIMT platforms
with independent CTA barriers, payloads of at least 32 bytes also exercise
two peer ticket rounds. In K9, rank 0 calls arrive and writes READY to
rank 1's inbox. Rank 1 observes READY, calls arrive and wait, then writes
ACK to rank 0's inbox. Rank 0 observes ACK before calling wait. Both ranks
poll only their own inboxes and swap roles for the second round. Other
ranks participate in both barriers. The MPI watchdog bounds this protocol.
NVSHMEM arrival only collects local blocks. K9 and the S16 INTRA split case
explicitly skip that backend. Scalar S9 uses two full synchronizations
around a peer read.

The default Device API requires each node's ranks to form one contiguous
interval in the FlagCX communicator. For example, `A A B B` is supported and
`A B A B` returns `flagcxNotSupported` on DevComm and DevMem creation.
Ordinary communicator initialization remains available. INTER teams also
require equal rank counts per node. With unequal counts, an INTER barrier
request fails at DevComm creation. WORLD and INTRA operations that do not
require an INTER barrier are still eligible.

For the Default backend negative case, use two nodes with two GPUs each.
Run `FLAGCX_USE_HETERO_COMM=1 FLAGCX_TEST_INTERLEAVED_RANKS=1 mpirun -np 4 --map-by node --rank-by node ./test_device_api_inter -R 2`
with Open MPI. The test binds by node-local MPI rank, requires interleaved
WORLD ranks, and checks DevMem, combined IPC registration, and both DevComm
entry points immediately after normal communicator initialization.

For the NCCL staging regression, build the NVIDIA CCL backend with custom
AllReduce support and run `FLAGCX_CUSTOM_OP_ENABLE=1 mpirun -np 2 ./test_device_api_intra -R 2`
on one node. The test checks the registered callback and both staged views
after communicator initialization.

INTER tests require at least two logical nodes with the same number of
ranks per node. Within the test communicator, ranks for each node must be
contiguous and ordered by local rank. This matches the peer calculation
`node * intraSize + intraRank`. All ranks validate the mapping before creating
the device communicator. Scalar IR also checks that S1 reports a Net context
and the same intraSize as the host. A failed check stops all ranks before S2.

S16 runs once per MPI invocation, before the payload sweep (through S26 on supported backends).
It runs `max(2, rank count)` rounds per `FLAGCX_TEST_SIGNAL_REPEATS`
repetition so every member takes a turn as the late peer for each index.
Each rank emits one S16 record with `size_bytes=0`, the round count and an
`executed` array of operations observed in every round. Per-operation logs
identify the failed probe. CI checks the array against the team and backend
and rejects missing or duplicate records. NVSHMEM omits only INTRA split
and supplies the reason `nvshmem_local_arrival`. Whole-case skips report
zero rounds, an empty array and an authorized reason. PPU and KunlunXin
intra delivery checks can additionally report Flush SKIP. A delivery
failure still fails the job.

Every platform waits for kernel completion. The host holds back one member
for the four-index launch (`index=-1`) and again for each individual index.
The late member rotates within the node, rail or world. After receiving all
READY messages it polls for DONE messages for 5 ms before launching. An early
DONE proves the whole launch completed prematurely. Individual probes catch
a broken index masked by another index that correctly blocks the kernel.
Scheduling or message delivery delays can exceed the observation window and
hide an error. The MPI watchdog bounds hangs.

On Ascend a rejected kernel launch can leave the result buffer untouched
even when stream synchronization succeeds. Before sending or waiting for
DONE, each active rank reads the four gathered slots and verifies that
every selected index completed. A failed readback or missing marker aborts
the MPI job immediately because a peer may still be blocked in the device
barrier. Grading reuses that snapshot after DONE and checks unselected
slots for stray writes. Inactive rails still check for four zeros.

On the first S16 INTER round, each rail (the same local rank across
nodes) also runs all four indices while other rails do not launch a kernel.
Only the active rail runs the same late-member protocol and must write four
ones. Inactive ranks must retain four zeros.
All hosts complete grading before the next rail starts. A WORLD barrier or
a barrier waiting on another rail cannot complete this probe. With one rail,
only the isolation check is inapplicable. The regular INTER probes still
run. Isolation failures count towards S16_INTER_SYNC and the S16 summary.

The host MPI regression simulates a broken index, a concurrent launch that
skips all four waits, and a failure confined to one isolated rail. It delays
broken single-index and regular concurrent launches by 20 ms after READY.
Only when the mock skips every wait does the late member wait for an actual
DONE before launching. All other probes use the bounded observation window.
The subprocess timeout catches a missing DONE.
Separate four-rank runs deliberately wait on WORLD or crossed peers and
require a timeout during the isolated rail probe.

NVSHMEM and xSHMEM keep all physical blocks participating in grid-wide
synchronization even when only one logical index is selected. Ascend
cann-shmem runs WORLD sync. IPC-only builds keep the cross-rank gate.
The existing KLX CI quarantine still applies. A local WORLD result covers
only that topology.

The standalone host checks can also run without a device SDK.

```bash
make -C test/unittest/device_api USE_NVIDIA=1 barrier-contract-test fifo-completion-test
# Includes 2- and 4-rank protocol tests when mpic++ and mpirun are available.
python3 -m unittest discover -s test/script -p test_device_api_buffers.py
python3 -m unittest discover -s test/script -p test_device_api_session_mpi.py
```

## Default one-sided transfers

- Proxy `putValue<T>` accepts only eight-byte values. A narrower value,
  including a 32-bit integer literal, is rejected before either the write or
  its signal enters the FIFO. Use `uint64_t` only for an eight-byte target.
- Plain Proxy Put/Get can use buffers registered after DevComm creation,
  including when the device pointer was already cached. Create DevMem after
  registration for both buffers. Existing views do not acquire a new MR.
  Flush waits for the selected context. Signals, counters and PutValue still
  require their own resources.
- A GDA NET write uses the destination rank's registered length even on the
  same node with `FLAGCX_DEVICE_ONE_SIDED_FORCE_NET=1`. Local reads and direct
  mappings remain bounded by their views. The synthetic NVIDIA queue tests
  cover both registration length orders through C++, Scalar IR and Unified IR.

## Device API GDA inter tests

The XPU NetIO SDK must already be installed. `GDA_PROVIDER_HOME` points to the
prefix containing matching SDK headers, `libxpu_netio.so` and the MLX5 provider
library. This test does not build or install the SDK.

Build the library and independent GDA executable with identical options:

```bash
export GDA_PROVIDER_HOME=/path/to/xpu-netio-sdk
export LD_LIBRARY_PATH="$GDA_PROVIDER_HOME/lib:$GDA_PROVIDER_HOME/lib64:$PWD/build/lib:${LD_LIBRARY_PATH:-}"

make -j8 USE_NVIDIA=1 COMPILE_KERNEL=1 USE_XPUNETIO=1 \
  GDA_PROVIDER_HOME="$GDA_PROVIDER_HOME" \
  DEVICE_COMPILER_GENCODE='-gencode=arch=compute_90,code=sm_90'

make -C test/unittest/device_api -j8 USE_NVIDIA=1 COMPILE_KERNEL=1 USE_XPUNETIO=1 \
  GDA_PROVIDER_HOME="$GDA_PROVIDER_HOME" \
  DEVICE_COMPILER_GENCODE='-gencode=arch=compute_90,code=sm_90' gda

make -C test/unittest/device_api USE_NVIDIA=1 COMPILE_KERNEL=1 USE_XPUNETIO=1 \
  GDA_PROVIDER_HOME="$GDA_PROVIDER_HOME" \
  DEVICE_COMPILER_GENCODE='-gencode=arch=compute_90,code=sm_90' gda-device-tests run-mpi-gda
```

Set `DEVICE_HOME`, `CCL_HOME` and `MPI_HOME` for non-default CUDA, NCCL and MPI
installations. The initial SDK profile targets NVIDIA SM90 and MLX5. Set
`FLAGCX_XPU_NETIO_DEVICE` to the intended active NIC when necessary; export it
through the MPI node environment as required by the local launcher.

`run-mpi-gda` explicitly sets `FLAGCX_GDA_ENABLE=1` and runs the independent
`test_device_api_gda` program. Its default
configuration uses GPU 0 and GPU 1 as two logical nodes, one MPI rank per node,
and one AlltoAll execution per message size. Override `GDA_NODE0_ENV`,
`GDA_NODE1_ENV`, `GDA_RANKS_PER_NODE` and `GDA_TEST_ARGS` for another topology
or message range.
Logical nodes on one host do not constitute a physical multi-node test.

The build supplies XPUNetIO as its sole GDA candidate. DevComm creation may
fall back collectively to Proxy if GDA is unavailable and cleanup succeeds.
`FLAGCX_GDA_ENABLE=0` skips GDA and uses Proxy. The former
`FLAGCX_DEVNET_ENABLE` name is no longer read; migrate existing settings to
`FLAGCX_GDA_ENABLE`. An unset or empty new variable retains the default `1`.
Ordinary Device API and unified IR test launchers explicitly set it to `0`.
`FLAGCX_DEVNET_TYPE` is no longer used. This GDA test requires a valid GDA
DevComm and fails if Proxy was selected, so a fallback cannot count as a
successful GDA test. K14 invokes `flagcxInterGdaAlltoAllKernel` through
`launchKernelGdaAlltoAll` in `test/kernel/nvidia/device_api_gda.cu`. Each remote chunk uses
`put(SignalInc)`, then the receiver waits for its cumulative indexed signal.
Before flush and the final World Barrier, ordinary GPU loads check the payload
against the same payload pattern used by the ordinary inter test. The host
checks the final payload as well. The test fails on a transport error,
mismatch, or no aligned AlltoAll execution.

Indexed SignalInc/Add, Put/PutValue notifications and 64-bit signal reads/waits
are exercised by the supported inter cases. These signal examples and K14 use
one CTA on the initial GDA profile. K12/K13 also use one CTA and Barrier
channel 0. The integration profile uses one context, three user signals and
zero counters. Counter, Get and
multiple-context cases remain explicit SKIPs. GDA does not provide two-sided
send/recv semantics. Only Relaxed Barrier fences are supported by this adapter.

With `USE_XPUNETIO=1`, `run-unit` additionally runs GDA host-control tests.
The SDK-backed synthetic SQ/CQ and wait/abort tests can be run separately:

```bash
make -C test/kernel/nvidia USE_NVIDIA=1 COMPILE_KERNEL=1 USE_XPUNETIO=1 \
  GDA_PROVIDER_HOME="$GDA_PROVIDER_HOME" \
  DEVICE_COMPILER_GENCODE='-gencode=arch=compute_90,code=sm_90' gda_device_tests
```

This target delegates to `gda-device-tests`: it runs the same executable with
`--synthetic`, then the independent host-control binary. The synthetic SQ/CQ
and wait/abort tests require a GPU but do not exercise NIC DMA.

For healthy Window deregistration, stop submissions, complete network work and
release its DevMem views before all ranks deregister the Window. After a
transport timeout, abort or provider error, all ranks must destroy the GDA
DevComm and retire its QPs before releasing MRs or backing allocations. A
failed teardown retains its handle for cleanup-only retries; it cannot publish
new device views. GDA tests are run manually; the existing CI suites are unchanged.

## Flush coverage

K16 NetFlushCompletion calls the C++ Net method. S26 DevFlushCompletion
calls the Unified IR entry point. Both request AcqRel. DUSHMEM also tests
Acquire. K15 remains reserved.
Use `make -C test/unittest/device_api USE_NVIDIA=1 flush-completion-test`
to run the C++11 host model without a device. The shared Python regression runs it
once per `format-check` job. Platform host suites run separately.

| Transport | Host model | Device observation |
| --- | --- | --- |
| Default Proxy on CUDA, DU, MUSA, MetaX, Iluvatar and PPU | FIFO snapshot, wait and collective synchronization | K16 and S26 on the inter binaries. In PPU's intra-only suites K16 reports SKIP after checking topology and S26 checks IPC delivery. Neither establishes NET completion. |
| CUDA XPU NetIO GDA | Per-peer flush submission and wait | GDA has its own suite. A GDA context cannot satisfy a Proxy probe. |
| NCCL, PCCL, ECCL | GIN flush, cooperative group and memory order | Existing operations exercise delivery where the SDK supports it. |
| NVSHMEM, XSHMEM | Acquire orders only. AcqRel drains. XSHMEM covers core and cluster scopes. | The P800 intra driver separately issues a cluster NBI write for each API and checks delivery. A signed offset outside the supported range skips delivery. |
| DUSHMEM | Acquire and AcqRel both drain | K16 and S26 submit one inline word without a signal. Both memory orders must supply independent evidence for PASS. |
| ACLSHMEM | Cache maintenance precedes quiet | K16 and S26 use a test-only NBI write on the same AI core as Flush. The ordinary Put already calls quiet. |
| Unified IPC | Device fence without NET, system fence with NET, including missing contexts and an unready transport | IPC-only traffic cannot demonstrate FIFO completion. |

The model compiles the production wrappers and provider methods against
controlled transports. It checks successful completion and runs each
fault in a fresh process. Bypassing the target or disabling the drain must
leave work pending. Omitting the IR fence must fail the ordering check.
A timeout, crash or wrong diagnostic fails the test. Model results do not
establish hardware completion for an opaque transport.

The Proxy device probes use one producer on context 0 and a WORLD peer on
another logical node. They record the sequence before a signal-free Put,
require a new request, and sample completed immediately before and after
the target. Cleanup happens after the verdict is stored. Each rank must also
observe an outstanding request when a separate trial bypasses the target.

All Proxy platforms, including MUSA, use the original FIFO implementation.
Each trial allows up to four fresh transfers if completion happens too
early to observe pending work. If any rank still lacks evidence, the case
reports SKIP. A premature normal return with work pending, an invalid route
or a wrong payload fails immediately. Cleanup cannot turn a failure into
a pass.

The SHMEM inter probes transfer exactly four bytes at each selected size.
They sample the entire word through a readable peer mapping before and
after the target and apply the same bypass and retry rules. Missing peer
access limits this check to delivery. PPU IPC and P800 cluster writes also
report delivery separately. A delivery error fails the test. Successful
delivery without independent completion evidence yields SKIP.

K6 and legacy S6 PutFlushSignalComposite validate a combined sequence.
K11 and S11 WaitSignalComposite validate the wait results where available.
WaitSignalFlushSmoke checks termination only. S25 SignalShadowWithFlush
grades the shadow and signal before Flush. None of these cases independently
establishes completion at the first Flush.

## Integration checks

* The C++ facade and explicit Net wrappers use transport even when the peer is
  mapped. Unified IR may use a direct mapping. Both resolve ranks in the same
  world and local coordinates and validate ranges before submitting work.
  Zero-byte writes may carry completion actions. GDA keeps its collective
  checks. A missing mapping may fall back to Net. Invalid input must leave
  payload, Signal, Counter and Shadow unchanged.
* `test/script/test_device_kernel_build.py` exercises native leaf, dispatcher,
  consumer, Traits and GDA builds with substituted tools. The bitcode and wheel
  tests use the same platform matrix. The build records beside objects identify
  successful producer generations. Keep them with the objects when caching.
  For simultaneous jobs using different configurations set both
  `BUILDDIR=/absolute/job/host` and `KERNEL_OBJ_DIR=/absolute/job/kernel/obj`
  on the unit-test make command. Use a separate job directory for each writer.
* `ir_v2_abi.txt` freezes 148 LP64 host-model signatures from a00e0806.
  `test/script/test_device_ir_abi.py` checks declarations, implementation,
  descriptor layout and an independent consumer. The host model uses generic
  pointers. Validate target-specific address spaces with the matching SDK.
* `ir_v2_consumer.cpp` is a link-only probe. Compile with the matching
  device-only flags and the exported include directory. Use the SDK's
  LLVM tools. Check that both operations retain the offset 4294967313 and
  that the linked module has no unresolved public Device API calls.
  For example, with CoreX 5.0.1 set `package` to the absolute build directory
  or the installed `flagcx` package directory and run the following from this
  directory.

```sh
export PATH=/usr/local/corex/bin:$PATH
clang -c -emit-llvm -O1 -std=c++17 -x ivcore --cuda-path=/usr/local/corex \
  --cuda-device-only --cuda-gpu-arch=ivcore11 -I"$package/include" \
  -I/usr/local/corex/include -D__clang_llvm_bitcode_lib__ -DNDEBUG \
  -DUSE_ILUVATAR_ADAPTOR -DFLAGCX_COMM_TRAITS_DEFAULT \
  -DFLAGCX_ILUVATAR_DEVICE_COMPILE=1 ir_v2_consumer.cpp -o consumer.bc
llvm-dis consumer.bc -o - | grep 'call .*@flagcxDev'
llvm-link consumer.bc "$package/lib/libflagcx_device.bc" -o linked.bc
opt --passes=verify linked.bc -disable-output
llvm-dis linked.bc -o linked.ll
if grep '^declare .*@flagcx' linked.ll; then exit 1; fi
```
