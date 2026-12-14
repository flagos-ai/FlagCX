# FlagCX Environment Variables

This document provides a comprehensive reference for all environment variables used in FlagCX.

## Table of Contents

- [FlagCX Environment Variables](#flagcx-environment-variables)
  - [Table of Contents](#table-of-contents)
  - [Debug and Logging](#debug-and-logging)
  - [Communication Mode](#communication-mode)
  - [Buffer and Memory](#buffer-and-memory)
  - [Proxy and Runtime](#proxy-and-runtime)
  - [Device API Net](#device-api-net)
  - [Topology Configuration](#topology-configuration)
  - [Tuner Configuration](#tuner-configuration)
  - [HybridRunner Configuration](#hybridrunner-configuration)
  - [UniRunner Configuration](#unirunner-configuration)
  - [Network Configuration](#network-configuration)
    - [InfiniBand (IB) Settings](#infiniband-ib-settings)
    - [IB Retransmission](#ib-retransmission)
    - [Socket Network](#socket-network)
    - [UCX Network](#ucx-network)
    - [Gloo Network](#gloo-network)
  - [Plugin Configuration](#plugin-configuration)
  - [Miscellaneous](#miscellaneous)
  - [Notes](#notes)

---

## Debug and Logging

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_DEBUG` | None | Set debug logging level. Values: VERSION, WARN, INFO, ABORT, TRACE |
| `FLAGCX_DEBUG_SUBSYS` | INIT,ENV | Comma-separated list of debug subsystems. Prefix with ^ to invert. Values: INIT, COLL, P2P, SHM, NET, GRAPH, TUNING, ENV, ALLOC, CALL, PROXY, NVLS, BOOTSTRAP, REG, ALL |
| `FLAGCX_DEBUG_FILE` | stdout | Output file for debug logs. Supports %h (hostname), %p (pid) placeholders |
| `FLAGCX_WARN_ENABLE_DEBUG_INFO` | 0 | When set to 1, enables extended debug info on warnings |
| `FLAGCX_SET_THREAD_NAME` | 0 | When set to 1, enables setting thread names for debugging |

---

## Communication Mode

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_USE_HOST_COMM` | 0 | When set to 1, uses host communication mode |
| `FLAGCX_USE_HETERO_COMM` | 0 | When set to 1, enables uniRunner mode |
| `FLAGCX_COMM_ID` | None | Specifies the communication ID for bootstrap. When set, rank 0 will create the root |
| `FLAGCX_HOSTID` | None | Override the host identifier string for host hashing |
| `FLAGCX_CLUSTER_SPLIT_LIST` | None | Comma-separated list of cluster split counts (e.g., 2,4,8), enabling hybridRunner mode |

---

## Buffer and Memory

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_NET_BUFFER_SIZE` | 67108864 (64MB) | Network buffer size in bytes |
| `FLAGCX_NET_CHUNK_SIZE` | 4194304 (4MB) | Network chunk size in bytes |
| `FLAGCX_P2P_BUFFER_SIZE` | 67108864 (64MB) | P2P buffer size in bytes |
| `FLAGCX_P2P_CHUNK_SIZE` | 16777216 (16MB) | P2P chunk size in bytes |
| `FLAGCX_SEMAPHORE_BUFFER_POOL_CAPACITY` | 32 | Capacity of semaphore buffer pool |
| `FLAGCX_KERNEL_FIFO_CAPACITY` | 128 | Kernel FIFO capacity |
| `FLAGCX_REDUCE_FIFO_CAPACITY` | 128 | Reduce operation FIFO capacity |
| `FLAGCX_MEM_ENABLE` | 0 | When set to 1, enables memory allocation via device adaptor |
| `FLAGCX_VMM_MULTI_SEGMENT_ENABLE` | 0 on Hygon DU; 1 on CUDA, MetaX, and PPU | Permit a native VMM allocation and symmetric window to span multiple physical segments. When disabled, an explicit multi-segment allocation request returns `flagcxNotSupported`; single-segment VMM remains available. |
| `FLAGCX_DMABUF_ENABLE` | 0 | When set to 1, prefer DMA-BUF for eligible device NET memory registration; otherwise use eligible VA routes. Multi-segment VMM can attempt one MR over its full VA range when the device and NET adaptor declare VMM VA support; the provider may still reject that range. |


---

## Proxy and Runtime

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_RUNTIME_PROXY` | 0 | When set to 1, enables runtime proxy mode |
| `FLAGCX_PROGRESS_APPENDOP_FREQ` | 8 | Frequency of append operation in progress loop |
| `FLAGCX_P2P_DISABLE` | 0 | When set to 1, disables intra-node peer transports, including traditional P2P and the RMA IPC fast path |
| `FLAGCX_P2P_SCHEDULE_DISABLE` | 0 | When set to 1, disables P2P scheduling optimization |
| `FLAGCX_DEVICE_FUNC_PATH` | None | Path to device function library for async kernel loading |
| `FLAGCX_RMA_QUEUE_SIZE` | 256 | Per-peer circular buffer depth for the RMA proxy thread. Must be a power of two. Increasing this allows more in-flight RDMA descriptors per peer before the producer blocks |
| `FLAGCX_RMA_BATCH_MAX` | 256 | Maximum number of RDMA PUT descriptors batched into a single `iputBatch` call by the RMA proxy thread. Capped internally at 256. Set to 1 to disable batching and fall back to one-at-a-time `iput` |

---

## Device API Net

The default Device API backend always includes the existing Proxy FIFO path. The build may additionally bind one GDA implementation: `USE_XPUNETIO=1` supplies NVIDIA XPUNetIO GDA; the None binding supplies no GDA candidate. A DevComm selects Proxy or the compiled GDA during creation. Vendor Device API backends retain their own behavior. The CCL adaptor remains independent.

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_GDA_ENABLE` | 1 | `0` skips GDA initialization and uses Proxy. `1` attempts the compiled GDA when Net resources are requested; an unavailable candidate falls back to Proxy only after all ranks confirm successful cleanup. All ranks must agree. |
| `FLAGCX_XPU_NETIO_PROVIDER` | `mlx5` | Internal XPU NetIO SDK provider passed to `xpu_netio_load_provider`. It does not select another FlagCX GDA implementation. |

`FLAGCX_GDA_ENABLE` replaces `FLAGCX_DEVNET_ENABLE`; the old name is no longer read and has no compatibility alias. Replace existing `FLAGCX_DEVNET_ENABLE=0` settings with `FLAGCX_GDA_ENABLE=0` to keep GDA disabled. An unset or empty new variable retains the default `1`.

`FLAGCX_DEVNET_TYPE` has been removed. The GDA implementation is fixed at build time. Missing or incompatible compiled GDA candidates across ranks select Proxy before GDA initialization. Configuration/argument errors and incomplete cleanup remain errors. A DevComm never switches paths after publication or retries an already submitted request through Proxy. An XPUNetIO build still requires its linked SDK shared libraries at process startup; runtime fallback cannot recover a dynamic-loader failure.

The current XPUNetIO MLX5 adapter supports Put, PutValue, Flush, indexed SignalInc/Add and Relaxed Barrier operations. Get, counters, VA signals and multiple contexts remain unsupported. GDA does not offer two-sided `send`/`recv`/`term`/`wait`; unsupported requests do not use Proxy FIFOs. The independent `test_device_api_gda` suite runs its supported cases, including one K14 AlltoAll execution per message size. Ordinary Device API and unified IR test launchers explicitly set `FLAGCX_GDA_ENABLE=0`; `run-mpi-gda` sets it to `1`.

---

## Topology Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_TOPO_FILE` | None | Path to XML topology file for network/GPU topology |
| `FLAGCX_TOPO_DUMP_FILE` | None | Path to dump discovered topology as XML |
| `FLAGCX_INTERSERVER_ROUTE_FILE` | None | Path to inter-server routing configuration file |
| `FLAGCX_TOPO_DETECTION_DISABLE` | 0 | When set to 1, disables topology detection |

---

## Tuner Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_USE_TUNER` | 0 | When set to 1, enables the internal tuner |
| `FLAGCX_USE_COMM_TAG` | None | Specifies a communicator tag to use from config list |
| `FLAGCX_TUNER_SEARCH_NLOOPS` | 5 | Number of loops for tuner search (minimum 5) |
| `FLAGCX_TUNER_CONFIG_ID` | None | Current tuner configuration ID (for FlagScale tuning) |
| `FLAGCX_TUNER_BEST_CONFIG_ID` | None | Best tuner configuration ID (for FlagScale tuning) |
| `FLAGCX_TUNER_DONE` | None | Set to 1 when tuning is complete (set by system) |
| `FLAGCX_TUNE_FILE` | None | Path to tune file |
| `FLAGCX_TUNE_GROUP_IDX` | None | Tune group index |
| `FLAGCX_TUNING_WITH_FLAGSCALE` | 0 | When set to 1, enables tuning with FlagScale |
| `TUNNING_WITH_SINGLE_COMM` | 0 | When set to 1, uses a single communicator for tuning (note: no FLAGCX_ prefix) |

---

## HybridRunner Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_C2C_ALGO` | Sequential | C2C algorithm selection. Values: RING_PIPELINED, XML_INPUT |
| `FLAGCX_C2C_ALGO_EXPORT_PATH` | None | Directory path to export algorithm XML files |
| `FLAGCX_C2C_ALGO_EXPORT_PREFIX` | None | Prefix for exported algorithm XML files |
| `FLAGCX_C2C_ALGO_IMPORT_PATH` | None | Directory path to import algorithm XML files |
| `FLAGCX_C2C_ALGO_IMPORT_PREFIX` | None | Prefix for imported algorithm XML files |
| `FLAGCX_C2C_SEARCH_GRANULARITY` | None | Granularity for C2C algorithm search |

---

## UniRunner Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_P2P_EVENT_POOL_SIZE` | 1024 | Size of P2P event pool |
| `FLAGCX_UNIRUNNER_NSLICES` | 1 | Number of slices for uniRunner |
| `FLAGCX_UNIRUNNER_MAX_THREADS` | 512 | Maximum threads per block for the uniRunner RED/IPC executor kernel; the DAG-derived launch uses a power of two and at least 32 threads |
| `FLAGCX_UNIRUNNER_MAX_BLOCKS` | 32 | Maximum total RED and IPC blocks for a uniRunner launch; the DAG-derived launch may use fewer blocks |
| `FLAGCX_UNIRUNNER_NIPCBLOCKS` | 0 | Legacy IPC block setting; DAG-derived static IPC launches override it |
| `FLAGCX_UNIRUNNER_IPCCHUNKSIZE` | 262144 | IPC transfer chunk size in bytes; static IPC blocks own chunks by chunk index modulo the derived IPC block count |
| `FLAGCX_UNIRUNNER_ALGO` | unset | Selects the algorithm for the benchmark collective. AllReduce: 0 RingAR, 1 GroupedAR, 2 IPC Ring AR, 3 LocRed, 4 RingAG, 5 hierarchical SlicedAR, 6 SlicedAR. AllGather: 7 GroupedAG, 8 P2P. AllGatherGemm: 9 built-in, 10 DSL. GemmReduceScatter: 11 built-in, 12 DSL. Unset preserves each operation's previous default (RingAR, GroupedAG, or built-in). A value for another operation is an error. |
| `FLAGCX_CI_UNIRUNNER_SLICED_AR_MAX_BYTES` | 64M | Common CUDA/Hygon/PPU/MUSA/MetaX experimental SlicedAR upper bound; takes precedence over platform-specific CI overrides |
| `FLAGCX_UNIRUNNER_NREDSLICES` | 0 | Number of reduction slices for uniRunner (0 = auto) |
| `FLAGCX_UNIRUNNER_REDSLICESIZE` | 65536 | Reduction slice size in bytes for uniRunner |

The former `FLAGCX_UNIRUNNER_USE_*` and fused `*_ALGO` selectors no longer
select algorithms. `FLAGCX_UNIRUNNER_ALGO_PATH` still specifies the DSL cache
directory independently of the numeric selector.

UniRunner DAG execution, including the fused collectives and DSL algorithms,
requires a supported native executor built with `COMPILE_KERNEL=1` on every
rank (CUDA, Hygon/DU, PPU, MUSA or MetaX). Other platforms return
`flagcxNotSupported` for these execution paths. AllGather retains its
ordinary P2P fallback when the GroupedAG execution requirements are unavailable;
ordinary P2P operations and the other runners remain available.

When `FLAGCX_USE_HETERO_COMM=1`, UniRunner DAG algorithms reject calls made
between `flagcxGroupStart` and `flagcxGroupEnd` with `flagcxInvalidUsage`.
Use `FLAGCX_UNIRUNNER_ALGO=8` for AllGather inside a user group; the default
GroupedAG algorithm (7) does not switch to P2P automatically in that case.
UniRunner exchanges compiled kernel availability during communicator
initialization. No new device-control self-test or first-use capability
preparation is performed. MetaX shares the existing CUDA, Hygon/DU, PPU and MUSA
initialization and host-semaphore stream-value check, as well as the same
GroupedAG selection conditions.
DAG-control allocation uses the internal `UNIRUNNER` purpose; MetaX maps
synchronous device controls to `mcMalloc`, while ordinary device allocations keep
their finegrained policy. Other platforms retain their existing allocator.
Actual SDK errors propagate, and these allocation policies do not imply
remote-write flush support. Explicit algorithm 7 returns an error if its
execution requirements are absent, rather than passing through algorithm 8.
Stream-value group synchronization remains limited to
DAG-owned groups. Configure the same algorithm and group size on all ranks.
See [common UniRunner CI](unirunner_ci.md) for the shared FP32 acceptance list
and [MetaX UniRunner](metax_unirunner.md) for platform build details.

---

## Network Configuration

### InfiniBand (IB) Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_IB_DISABLE` | 0 | When set to 1, disables InfiniBand |
| `FLAGCX_IB_HCA` | None | Specifies which IB HCA devices to use |
| `FLAGCX_IB_GID_INDEX` | -1 | GID index for IB/RoCE. The default `-1` automatically ranks `ibv_query_gid_ex()` candidates when supported and otherwise uses the legacy probe; a non-negative value selects that index explicitly |
| `FLAGCX_IB_ROCE_VERSION_NUM` | 2 | RoCE version number to use |
| `FLAGCX_IB_TIMEOUT` | 18 | IB timeout value (exponential, actual timeout = 4.096us * 2^value) |
| `FLAGCX_IB_RETRY_CNT` | 7 | Number of IB retry attempts |
| `FLAGCX_IB_PKEY` | 0 | IB partition key index |
| `FLAGCX_IB_USE_INLINE` | 0 | When set to 1, enables inline data for small messages |
| `FLAGCX_IB_SL` | 0 | IB Service Level |
| `FLAGCX_IB_TC` | 0 | IB Traffic Class |
| `FLAGCX_IB_AR_THRESHOLD` | 8192 | Threshold (bytes) above which adaptive routing is enabled |
| `FLAGCX_IB_PCI_RELAXED_ORDERING` | 2 | PCI relaxed ordering mode. 0=off, 1=on, 2=auto |
| `FLAGCX_IB_ADAPTIVE_ROUTING` | -2 | Adaptive routing setting. -2=auto, -1=off, 0+=on with value |
| `FLAGCX_IB_MERGE_VFS` | 1 | When set to 1, merges Virtual Functions |
| `FLAGCX_IB_MERGE_NICS` | 1 | When set to 1, merges multiple NICs into one logical device |
| `FLAGCX_IB_QPS_PER_CONNECTION` | 1 | Number of Queue Pairs per connection |
| `FLAGCX_IB_RD_ATOMIC_DEPTH` | 16 | Requested per-QP RDMA Read/Atomic depth. The effective value is capped by the local HCA and the peer's advertised responder depth |
| `FLAGCX_IB_SPLIT_DATA_ON_QPS` | 0 | When set to 1, splits data across QPs |
| `FLAGCX_IB_ADDR_FAMILY` | None | Address family for IB. Values: AF_IB, AF_INET, AF_INET6 |
| `FLAGCX_IB_ADDR_RANGE` | None | IP address range for IB connections |
| `FLAGCX_GDR_READ_REQUIRES_FLUSH` | -1 | Overrides the device policy for GPUDirect RDMA READ visibility: `-1` uses the platform default, `0` disables the requirement, and `1` forces it. Forcing the requirement fails closed when the selected transport has no READ flush capability |
| `FLAGCX_GDR_WRITE_REQUIRES_FLUSH` | -1 | Overrides the device policy for incoming GPUDirect RDMA WRITE visibility: `-1` uses the platform default, `0` disables the requirement, and `1` forces it. Disabling a platform-required flush is an expert-only unsafe override |
| `FLAGCX_GDR_FLUSH_DISABLE` | 0 | When set to 1, disables GDR flush operations |
| `FLAGCX_IBUC_SPLIT_DATA_ON_QPS` | 0 | When set to 1, splits data across QPs for IBUC |

### IB Retransmission

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_IB_RETRANS_ENABLE` | 0 | When set to 1, enables software retransmission |
| `FLAGCX_IB_RETRANS_TIMEOUT` | 5000 | Minimum RTO timeout in microseconds |
| `FLAGCX_IB_RETRANS_MAX_RETRY` | 10 | Maximum number of retransmission retries |
| `FLAGCX_IB_RETRANS_ACK_INTERVAL` | 16 | ACK interval for retransmission |
| `FLAGCX_IB_MAX_OUTSTANDING` | 16 | Maximum outstanding requests |

### Socket Network

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_SOCKET_FAMILY` | Auto | Socket address family. Values: AF_INET (IPv4), AF_INET6 (IPv6) |
| `FLAGCX_SOCKET_IFNAME` | Auto | Network interface name(s) to use. Prefix with ^ to exclude, = for exact match |
| `FLAGCX_BOOTSTRAP_IDLE_POLL` | 0 | Set to 1 to wait for socket readiness after an empty accept on synchronous, abortable bootstrap listeners. The wait is bounded to 10 ms to check cancellation. Async accept and data-plane polling are unchanged. |
| `FLAGCX_NSOCKS_PERTHREAD` | -2 | Number of sockets per thread (-2=auto) |
| `FLAGCX_SOCKET_NTHREADS` | -2 | Number of socket threads (-2=auto) |
| `FLAGCX_FORCE_NET_SOCKET` | 0 | When set to 1, forces socket network instead of IB |

### UCX Network

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_UCX_DISABLE` | 0 | When set to 1, disables UCX network |
| `FLAGCX_UCX_TLS` | None | UCX transport layers to use. Falls back to UCX_TLS if not set |
| `FLAGCX_UCX_CUDA_DISABLE` | 1 | When set to 1, disables UCX CUDA support |

### Gloo Network

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_GLOO_IB_DISABLE` | 0 | When set to 1, disables IB for Gloo transport |

---

## Plugin Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_DEVICE_ADAPTOR_PLUGIN` | None | Path to device adaptor plugin shared library |
| `FLAGCX_NET_ADAPTOR_PLUGIN` | None | Path to network adaptor plugin shared library |
| `FLAGCX_CCL_ADAPTOR_PLUGIN` | None | Path to CCL adaptor plugin shared library |
| `FLAGCX_TORCH_BACKEND` | `vendor` | Torch plugin backend. `vendor` uses the adaptor's native Torch package; `flagos` uses torch-fl and currently supports only Ascend, Enflame and TsingMicro |
| `FLAGOS_INSTALL_PATH` | None | torch-fl package root containing `include/flagos.h` and `lib/libflagos.so` for `FLAGCX_TORCH_BACKEND=flagos` builds |
| `FLAGOS_INCLUDE_DIR` | None | Explicit directory containing `flagos.h`; overrides the include path derived from `FLAGOS_INSTALL_PATH` |
| `FLAGOS_LIBRARY_DIR` | None | Explicit directory containing `libflagos.so`; overrides the library path derived from `FLAGOS_INSTALL_PATH` |

### Torch Plugin Backends

The Torch plugin supports the following backend matrix:

| Adaptor | `vendor` | `flagos` |
|---------|----------|----------|
| `ascend` | `torch_npu`, device type `npu` | `torch_fl`, device type `flagos` |
| `enflame` | `torch_gcu`, device type `gcu` | `torch_fl`, device type `flagos` |
| `tsm` | `torch_txda`, device type `txda` | `torch_fl`, device type `flagos` |

The default `vendor` mode preserves the existing Torch integration. Select the
same backend when building and running the plugin. For example:

```bash
# Existing vendor integration
FLAGCX_ADAPTOR=ascend FLAGCX_TORCH_BACKEND=vendor \
  pip install . --no-build-isolation

# FlagOS integration
FLAGCX_ADAPTOR=ascend FLAGCX_TORCH_BACKEND=flagos \
  pip install . --no-build-isolation
FLAGCX_TORCH_BACKEND=flagos python your_application.py
```

For a FlagOS build, install `torch_fl` or set `FLAGOS_INSTALL_PATH`. The
`FLAGOS_INCLUDE_DIR` and `FLAGOS_LIBRARY_DIR` variables can override its
individual include and library directories. Selecting `flagos` for another
adaptor fails during configuration instead of falling back to a vendor package.

After building, run the same two-rank smoke test in either mode:

```bash
FLAGCX_TORCH_BACKEND=vendor torchrun --nproc_per_node=2 \
  plugin/torch/tests/distributed_smoke.py --adaptor ascend

FLAGCX_TORCH_BACKEND=flagos torchrun --nproc_per_node=2 \
  plugin/torch/tests/distributed_smoke.py --adaptor ascend
```

Replace `ascend` with `enflame` to test GCU hardware, or with `tsm` to test
TsingMicro hardware.

---

## Miscellaneous

| Variable | Default | Description |
|----------|---------|-------------|
| `FLAGCX_IGNORE_CPU_AFFINITY` | 0 | (Commented out) When set to 1, ignores CPU affinity |

---

## Notes

- Boolean variables generally use 0 for false/disabled and 1 for true/enabled
- Variables with default -2 typically indicate "auto-detect" behavior
- The FLAGCX_ prefix is automatically added to variable names when using the FLAGCX_PARAM macro
- Some variables may only take effect at initialization time
- Debug logging can significantly impact performance; use with caution in production
