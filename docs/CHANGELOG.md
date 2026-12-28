## Unreleased

- **P2P vectored reads** — `flagcxP2pEngineReadVector` now borrows its vector arguments by const reference. Existing binaries keep the original by-value entry point. Rebuild consumers with the matching library to avoid copies, and update explicitly typed function pointers to use the new signature.

- **P2P deployment** — Builds now use the shared engine (control protocol v5) by default. Upgrade both peers together. Shared peers must support embedded MR IDs and, for IBRC, exchange port and QP geometry during connection setup. For v3 peers, rebuild the library and tests with `USE_SHARED_P2P_ENGINE=0` on both sides and reconnect. Changing `FLAGCX_P2P_TRANSPORT` selects a transport within the compiled engine. It cannot switch protocol versions.

- **P2P transfer validation** — Both engines now write the `WriteVector` transfer ID after reading all input vectors, so an overlapping output cannot silently skip a write. Same-process Shared transfers validate the full Embedded or Cached descriptor before copying a shorter requested range.

- **Shared P2P configuration** — The shared engine ignores the Legacy settings `FLAGCX_P2P_SHARD_COUNT`, `FLAGCX_P2P_CQ_DEPTH`, `FLAGCX_P2P_BATCH_POLL_SIZE`, `FLAGCX_P2P_MAX_SGE`, `FLAGCX_P2P_MAX_INLINE`, `FLAGCX_P2P_NOTIF_MAX_PEERS` and `FLAGCX_P2P_DEST_DEV_AFFINITY`. They no longer appear in the shared configuration log.

- **Shared P2P lifecycle** — Independent engines retain their own registrations and in-flight buffers during teardown. Shared engine and connection drain cover locally initiated transfers only. Before freeing registered memory, stop and complete accesses at every initiator. Legacy builds return `flagcxNotSupported` for these two new calls.

## Release History

- **Unreleased — Device API build options**

  - `USE_SHMEM`, `PPU_VENDOR_DEVICE_API` and `ENFLAME_DEVICE_API` remain available with deprecation warnings. Migrate to [`DEVICE_API_BACKEND`](getting_started.md) before these options are removed.

- **Unreleased — Device IR ABI v2 (breaking change)**

  - Check `FLAGCX_DEVICE_IR_ABI_VERSION` in `flagcx_device_enums.h` when targeting multiple versions. The earlier six-argument draft also reported v2. Callers using that draft must switch to the seven-argument entry points and rebuild with matching bitcode.
  - Only INTRA supports split barriers. In Scalar IR, replace `flagcxInterBarrierArriveS` / `flagcxInterBarrierWaitS` with `flagcxInterBarrierSyncS` and `flagcxWorldBarrierArriveS` / `flagcxWorldBarrierWaitS` with `flagcxWorldBarrierSyncS`.
  - Unified IR uses seven arguments for all three barrier operations. Pass `FLAGCX_TEAM_INTRA` as the second argument to `flagcxDevBarrierArrive` and `flagcxDevBarrierWait`. Use `flagcxDevBarrierSync` for INTER and WORLD.
  - NCCL, ECCL and PCCL Window views now preserve the buffer address, displacement and byte length. Default Window views also carry their requested byte length. Rebuild the host library, device bitcode, kernels and callers together for all four backends.
  - Combine adjacent Release and Acquire calls into an AcqRel sync with the same Net fence. If peers depend on work between the calls, use an explicit notification protocol first. See the [barrier migration guide](../test/unittest/device_api/README.md#barrier-contract-and-migration).

- **[2026/06]** Released [v0.13](https://github.com/flagos-ai/FlagCX/releases/tag/v0.13.0):

  - Extends the Device API with symmetric memory, multicast, IR bindings, and an intra-node P2P transport based on the window API.
  - Improves the P2P engine with multi-transfer flow control, noncontiguous KV transfers, registration-pool optimizations, and more robust connection cleanup.
  - Expands hardware and framework support through the Sunrise Torch plugin, runtime vendor detection, an updated DCU adaptor, and a NIXL v1.1.0 integration patch.
  - Adds one-sided and KV transfer benchmarks, symmetric-memory CI coverage, and RPM packaging for RHEL, Rocky Linux, and OpenEuler.

- **[2026/05]** Released [v0.12](https://github.com/flagos-ai/FlagCX/releases/tag/v0.12.0):

  - Collaborates with FlagOS (vLLM-plugin-FL) to provide a unified connector for both homogeneous and heterogeneous prefill-decode disaggregation scenarios.
  - Migrates customAllReduce to the FlagCX Device API, leveraging symmetric memory and multicast capabilities for improved communication performance.
  - Introduces Sunrise support, including ptpuAdaptor and pcclAdaptor integrations.

- **[2026/03]** Released [v0.11](https://github.com/flagos-ai/FlagCX/releases/tag/v0.11.0):

  - Enables kernel-based communication on heterogeneous platforms, including NVIDIA and Hygon.
  - Adds support for both host-side and device-side one-sided communication semantics.
  - Introduces adaptor plugin support, enabling dynamic loading of user-defined Device, CCL, and Net adaptor implementations.

- **[2026/02]** Released [v0.10](https://github.com/flagos-ai/FlagCX/releases/tag/v0.10.0):

  - Implements 11 chip-decoupled collective communication algorithms in uniRunner mode.
  - Refactors Device Intra-/Inter-node API and integrates NCCL Device API support on NVIDIA platforms.
  - Enhances usability with pip install support for FlagCX and an NCCL wrapper plugin for seamless adoption on NVIDIA platforms.

- **[2026/01]** Released [v0.9](https://github.com/flagos-ai/FlagCX/releases/tag/v0.9.0):

  - Adds support for Enflame, including `topsAdaptor` and `ecclAdaptor`.
  - Extends flagcxCCLAdaptor to support symmetric operations.
  - Introduces the NCCL Device API in ncclAdaptor to enable customized AllReduce operations.
  - Refactors `glooAdaptor` to support both TCP and IB transports, with automatic NIC detection.


- **[2025/12]** Released [v0.8](https://github.com/flagos-ai/FlagCX/releases/tag/v0.8.0):

  - Enables intra-node zero-copy to improve data transfer efficiency for small messages.
  - Supports a naive AllReduce implementation in uniRunner mode using a CPU-centric, device-assisted algorithm.
  - Adds one-sided communication primitives via the new APIs flagcxHeteroPut and flagcxHeteroPutSignal.

- **[Unreleased]** Test infrastructure restructure and bug fixes (PR #413):

  - Fixed NCCL group imbalance in `ncclAdaptorGather`/`ncclAdaptorScatter`: errors inside
    `ncclGroupStart()`/`ncclGroupEnd()` no longer skip `ncclGroupEnd()`, preventing deadlocks.
  - Reduced unit-test buffer allocation from 1GB to 4MB per buffer, cutting memory from 32GB to 128MB for 8-rank runs.
  - Improved collective test correctness by using rank-dependent data patterns, catching rank-ordering and single-rank-copy bugs.
  - Added infinite-loop guard in `perfBenchmarkLoop` for `stepFactor <= 1`.
  - Wired `PERF_COMMON_SRC` into `test/perf/host_api/Makefile` build.
  - Removed TRACE-level debug logging from CI workflow.

- **[2025/11]** Released [v0.7](https://github.com/flagos-ai/FlagCX/releases/tag/v0.7.0):

  - Added support to TsingMicro, including device adaptor `tsmicroAdaptor` and CCL adaptor `tcclAdaptor`.
  - Implemented an experimental kernel-free non-reduce collective communication
    (*SendRecv*, *AlltoAll*, *AlltoAllv*, *Broadcast*, *Gather*, *Scatter*, *AllGather*)
    using device-buffer IPC/RDMA.
  - Enabled auto-tuning on NVIDIA, MetaX, and Hygon platforms, achieving 1.02×–1.26× speedups for
    *AllReduce*, *AllGather*, *ReduceScatter*, and *AlltoAll*.
  - Enhanced `flagcxNetAdaptor` with one-sided primitives (`put`, `putSignal`, `waitValue`) and added retransmission support for reliability improvement.

- **[2025/10]** Released [v0.6](https://github.com/flagos-ai/FlagCX/releases/tag/v0.6.0):

  - Implemented device-buffer IPC communication to support intra-node *SendRecv* operations.
  - Introduced _device-initiated, host-launched device-side primitives_, enabling kernel-based communication directly from devices.
  - Enhanced auto-tuning with 50% performance improvement on MetaX platforms for the *AllReduce* operations.

- **[2025/09]** Released [v0.5](https://github.com/flagos-ai/FlagCX/releases/tag/v0.5.0):

  - Added support for AMD GPUs, including a device adaptor `hipAdaptor` and a CCL adaptor `rcclAdaptor`.
  - Introduced `flagcxNetAdaptor` to unify network backends, currently supporting socket, IBRC, UCX and IBUC (experimental).
  - Enabled zero-copy device-buffer RDMA (user-buffer RDMA) to boost performance for small messages.
  - Supported auto-tuning in homogeneous scenarios via `flagcxTuner`.
  - Added test automation in CI/CD for PyTorch APIs.

- **[2025/08]** Released [v0.4](https://github.com/flagos-ai/FlagCX/releases/tag/v0.4.0):

  - Supported heterogeneous training of ERNIE4.5 (Baidu) on NVIDIA and Iluvatar GPUs with Paddle + FlagCX.
  - Improved heterogeneous communication across arbitrary NIC configurations,
    with more robust and flexible deployments.
  - Introduced an experimental network plugin interface with extended supports for IBRC and SOCKET.
    Device buffer registration now can be done via DMA-BUF.
  - Added an InterOp-level DSL to enable customized C2C algorithm design.
  - Provided user documentation under `docs/`.

- **[2025/07]** Released [v0.3](https://github.com/flagos-ai/FlagCX/releases/tag/v0.3.0):

  - Integrated three additional native communication libraries: HCCL (Huawei), MUSACCL (Moore Threads) and MPI.
  - Enhanced heterogeneous collective communication operations with pipeline optimizations. 
  - Introduced _device-side_ functions to enable device-buffer RDMA, complementing the existing _host-side_ functions.
  - Delivered a full-stack open-source solution, FlagScale + FlagCX, for efficient heterogeneous prefilling-decoding disaggregation.

- **[2025/05]** Released [v0.2](https://github.com/flagos-ai/FlagCX/releases/tag/v0.2.0):

  - Integrated 3 additional native communications libraries, including MCCL (Moore Threads), XCCL (Mellanox) and DUCCL (BAAI).
  - Improved 11 heterogeneous collective communication operations with automatic topology detection and
    full support to single-NIC and multi-NIC environments.

- **[2025/04]** Released [v0.1](https://github.com/flagos-ai/FlagCX/releases/tag/v0.1.0):

  - Added 5 native communications libraries including CCL adaptors for 
    NCCL (NVIDIA), IXCCL (Iluvatar), and CNCL (Cambricon), 
    and Host CCL adaptors GLOO and Bootstrap.
  - Supported 11 heterogeneous collective communication operations using the C2C (Cluster-to-Cluster) algorithm.
  - Provided a full-stack open-source solution, FlagScale + FlagCX, for efficient heterogeneous training.
  - Natively integrated into PaddlePaddle [v3.0.0](https://github.com/PaddlePaddle/Paddle/tree/v3.0.0),
    with support for both dynamic and static graphs.


