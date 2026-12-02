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
