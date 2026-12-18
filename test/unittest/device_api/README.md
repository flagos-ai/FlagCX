# Device API regression tests

## Single-device Default Proxy FIFO

The existing `device_api` jobs on CUDA, Hygon, Iluvatar, MetaX, MThreads and
PPU run this executable before MPI only for the Default backend. CI uses
the suite's DEVICE_API_BACKEND selection for both the build and the run.
Explicit FIFO targets reject CCL and SHMEM builds even if a previous
Default build left an executable. The `device_api_host` suite stays
host-only. To reproduce on a CUDA machine with the normal build environment,
run the following commands from the repository root.

```bash
make -j8 USE_NVIDIA=1 COMPILE_KERNEL=1 DEVICE_API_BACKEND=default
make -C test/unittest/device_api USE_NVIDIA=1 COMPILE_KERNEL=1 DEVICE_API_BACKEND=default fifo-publish-test
```

The test uses device 0, one kernel and a private, mapped production FIFO.
`FLAGCX_GDA_ENABLE=0` and `FLAGCX_KERNEL_FIFO_CAPACITY=1` apply only to the
test process. The CPU checks the first successful dequeue of each of 65,536
entries before releasing the slot. The log includes the selected provider,
control counter width and sequence counts. `WAIT_VALID_TIMEOUT` means no
valid entry arrived before the deadline. `DATA_MISMATCH` identifies the
sequence, slot, field and both values. A timeout or mismatch fails the job.
No peer, MPI launch or network transfer is needed by this executable.
The existing suite still performs its platform preflight and MPI tests.

# Device API GDA inter tests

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
