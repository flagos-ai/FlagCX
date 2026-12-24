[<img width="2182" height="602" alt="github+banner-20260130" src="https://github.com/flagos-ai/FlagCX/blob/main/.github/assets/banner-20260130.png" />](https://flagos.io/)

<div align="right">
  <a href="https://www.linkedin.com/company/flagos-community" target="_blank">
    <img src="./docs/assets/Linkedin.png" alt="LinkIn" width="32" height="32" />
  </a>

  <a href="https://www.youtube.com/@FlagOS_Official" target="_blank">
    <img src="https://github.com/flagos-ai/FlagCX/blob/main/docs/assets/youtube.png" alt="YouTube" width="32" height="32" />
  </a>

  <a href="https://x.com/FlagOS_Official" target="_blank">
    <img src="https://github.com/flagos-ai/FlagCX/blob/main/docs/assets/x.png" alt="X" width="32" height="32" />
  </a>

  <a href="https://www.facebook.com/flagosglobalcommunity/" target="_blank">
    <img src="ihttps://github.com/flagos-ai/FlagCX/blob/main/docs/assets/Facebook.png" alt="Facebook" width="32" height="32" />
  </a>

  <a href="https://discord.com/invite/ubqGuFMTNE" target="_blank">
    <img src="https://github.com/flagos-ai/FlagCX/blob/main/docs/assets/discord.png" alt="Discord" width="32" height="32" />
  </a>
</div>

Have a FlagCX question or want to contribute? [Join the FlagOS Community Slack](https://github.com/flagos-ai/community/blob/main/README.md#slack) and ask in **#community** in English or Chinese.

## About

FlagCX is part of [FlagOS](https://flagos.io/), a fully open-source system software stack
designed to unify the model–system–chip layers and foster an open and collaborative ecosystem.
It enables a "develop once, run anywhere" workflow across diverse AI accelerators,
unlocking hardware performance, eliminating fragmentation among AI chipset-specific software stacks,
and substantially lowering the cost of porting and maintaining AI workloads.

[FlagCX](https://github.com/flagos-ai/FlagCX.git) is a scalable and adaptive cross-chip communication library.
It serves as a platform where developers, researchers, and AI engineers can collaborate on various projects,
contribute to the development of cutting-edge AI solutions, and share their work with the global community.

FlagCX leverages native collective communication libraries to provide full single-chip communication support across platforms.
Beyond its native x-CCL integrations, FlagCX introduces original _device-buffer IPC_ and _device-buffer RDMA_ technologies,
enabling high-performance P2P operations for both cross-chip and single-chip scenarios.
These mechanisms can be seamlessly combined with native x-CCL backends to deliver optimized performance
for cross-chip collective communications.

## Quick Start

Please check the guides on building, testing the software:

<!--TODO(Qiming): Rework the page structure and then the list below.-->
- [Changelog](./docs/CHANGELOG.md)
- [Getting started](./docs/getting_started.md)
- [Environment variables](./docs/environment_variables.md)
- [CI platform matrix and test commands](./.github/CI.md)

The hardware CI matrix currently includes CUDA, Hygon, Iluvatar, MetaX, PPU,
Ascend, and Enflame. Pull requests select platform-specific jobs from changed
paths; see the [CI guide](./.github/CI.md) for labels and manual test commands.

### P2P engine selection

The default build selects the shared P2P engine with control protocol v5.
Both endpoints must use the same engine and transport. Upgrade them together
and reconnect. To connect to a legacy v3 endpoint, build both the library and
its tests with `USE_SHARED_P2P_ENGINE=0`. For example, add that assignment to
your platform's `make` commands. Set it to `1` to return to the shared engine.

The shared engine uses IBRC by default. Updated v5 peers negotiate the smaller
QP count per port and use the first port on both sides when merged port
counts differ. Keep the same data splitting mode on both peers. Earlier v5
peers without this capability require matching QP geometry. When PCI topology
is available, the selected NIC must be usable for both registration and
connection setup.

On Linux, set `FLAGCX_P2P_WORKER_AFFINITY` before creating the first shared
IBRC worker pool. The default (`0`) keeps the inherited CPU affinity.
Mode `1` restricts each worker to the intersection of its inherited CPU set
and the local CPUs of every port in the merged NIC. Mode `2` assigns workers
in pool order to distinct logical CPUs in that intersection, lowest first.
If the intersection has no more CPUs than workers, mode `2` uses mode `1`.
Missing topology, an empty intersection or a failed affinity call leaves the
worker on its inherited CPU set. Check `FLAGCX_DEBUG=INFO` for placement.
The caller's affinity is unchanged. CPU assignments are per pool and do
not reserve physical cores across ranks.

Build with `USE_ACCL_BAREX=1` for
BAREX support and select it at runtime with `FLAGCX_P2P_TRANSPORT=barex`
or `FLAGCX_P2P_TRANSPORT=accl`. This variable cannot switch engine versions.

Use `flagcxP2pEngineConnDrain` for one connection or `flagcxP2pEngineDrain`
for an entire shared engine. Each call permanently stops new local submissions
in that scope. Retry on `flagcxInProgress`. Success confirms that locally
initiated transfers have retired. Check each result with `flagcxP2pEngineTest`.

Draining the target still allows peers to read or write its registered memory.
Before deregistering or freeing buffers, coordinate with every initiator to
stop new accesses and confirm completion of outstanding accesses. On a progress
error keep buffers alive and use blocking destruction after all callers have
exited. Destroy directly owned connections before their engine. Legacy builds
return `flagcxNotSupported` for both drain calls.

## Backend Support

The following table summarizes the currently supported communication backends and their corresponding capabilities.

| Backend       | NCCL        | IXCCL       | CNCL        | MCCL        | XCCL        | DUCCL       | HCCL        | MUSACCL     | RCCL        | TCCL        | ECCL        | PCCL        |
|:--------------|:------------|:------------|:------------|:------------|:------------|:------------|:------------|:------------|:------------|:------------|:------------|:------------|
| Mode          | Homo/Hetero | Homo/Hetero | Homo/Hetero | Homo/Hetero | Homo/Hetero | Homo/Hetero | Homo/Hetero | Homo/Hetero | Homo/Hetero | Homo/Hetero | Homo/Hetero | Homo/Hetero |
| send          | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         |
| recv          | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         |
| broadcast     | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         |
| gather        | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ☓/☓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ☓/☓         |
| scatter       | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/☓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ☓/☓         |
| reduce        | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/☓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         |
| allreduce     | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/☓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         |
| allgather     | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         |
| reducescatter | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/☓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         |
| alltoall      | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ☓/☓         |
| alltoallv     | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/☓         | ✓/✓         | ☓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ☓/☓         |
| group ops     | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         | ✓/✓         |

Note that *Homo* and *Hetero* modes refer to communications among homogeneous and heterogeneous clusters.
All native collective communications libraries can be referenced through the links below (in alphabetic order):

- [CNCL](https://www.cambricon.com/docs/sdk_1.7.0/cncl_1.2.1/user_guide/index.html#), Cambricon Communications Library.
- [DUCCL](https://developer.sourcefind.cn), DU Collective Communications Library.
- [ECCL](https://www.enflame-tech.com), Enflame Collective Communications Library.
- [HCCL](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1alpha003/hccl/hcclug/hcclug_000001.html), Ascend Communications Library.
- [IXCCL](https://www.iluvatar.com/software?fullCode=cpjs-rj-rjz), Iluvatar Corex Collective Communications Library.
- [MCCL](https://developer.metax-tech.com/softnova/metax), Metax Collective Communications Library.
- [MUSACCL](https://docs.mthreads.com/musa-sdk/musa-sdk-doc-online/programming_guide/Chapter08/), Musa Collective Communications Library.
- [NCCL](https://github.com/NVIDIA/nccl), NVIDIA Collective Communications Library.
- [PCCL](https://www.sunrise-ai.com/), Sunrise Collective Communications Library.
- [RCCL](https://github.com/ROCm/rccl), ROCm Communication Collectives Library.
- [TCCL](http://www.tsingmicro.com), TsingMicro Communication Collectives Library.
- [XCCL](WIP), Kunlunxin XPU Collective Communications Library.

Additionally, FlagCX supports three collective communication libraries for host-side communication:

- BOOTSTRAP: Host-side communication library built using the FlagCX `bootstrap` component.
- [GLOO](https://github.com/facebookincubator/gloo): Gloo Collective Communications Library.
- [MPI](https://www.mpich.org): Message Passing Interface (MPI) standard.

### Application Integration

FlagCX integrates with upper-layer applications such as [PyTorch](https://pytorch.org/) and
[PaddlePaddle](https://github.com/PaddlePaddle/).
The table below lists the frameworks supported by FlagCX and their related communication operations,
where the `batch_XXX` and `XXX_coalesced` ops refer to the usage of group primitives.

| Framework                        | PyTorch                      | PaddlePaddle |
| :------------------------------- | :--------------------------- | :----------- |
| send                             | ✓                            | ✓            |
| recv                             | ✓                            | ✓            |
| all_gather                       | ✓                            | ✓            |
| all_gather_into_tensor_coalesced | ✓ (in order, no aggregation) | ☓            |
| all_reduce                       | ✓                            | ✓            |
| all_reduce_coalesced             | ✓ (in order, no aggregation) | ☓            |
| all_to_all                       | ✓                            | ✓            |
| all_to_all_single                | ✓                            | ✓            |
| barrier                          | ✓                            | ✓            |
| batch_isend_irecv                | ✓                            | ✓            |
| broadcast                        | ✓                            | ✓            |
| gather                           | ✓                            | ✓            |
| reduce                           | ✓                            | ✓            |
| reduce_scatter                   | ✓                            | ✓            |
| reduce_scatter_tensor_coalesced  | ✓ (in order, no aggregation) | ☓            |
| scatter                          | ✓                            | ✓            |

Note that PyTorch support is enabled via the FlagCX Torch plugin, which provides native integration with the PyTorch distributed backend.
This plugin has undergone comprehensive validation across diverse communication backends and hardware platforms,
ensuring robust functionality, consistent performance, and compatibility in multi-chip heterogeneous environments.

| FlagCX Backend  | NCCL | IXCCL | CNCL | MCCL | XCCL | DUCCL | HCCL | MUSACCL | RCCL | TCCL | ECCL | PCCL |
| :-------------- | :--- | :---- | :--- | :--- | :--- | :---- | :--- | :------ | :--- | :--- | :--- | :--- |
| PyTorch Support | ✓    | ✓     | ✓    | ✓    | ✓    | ✓     | ✓    | ✓       | ✓    | ✓    |✓    |✓   |

> [!TIP]
> To enable heterogeneous cross-chip communication using the PyTorch DDP FlagCX backend,
> it is recommended to use identical PyTorch versions across all nodes.
> Mismatched versions may lead to initialization failures during process group setup.
> Helpful advice for doing things better or more easily.

### Training Models

After building and testing FlagCX, you can start training models using upper-layer deep learning frameworks
such as [PyTorch](https://pytorch.org) or [PaddlePaddle](https://github.com/PaddlePaddle)
using FlagCX as the communication backend.
We provide detailed user guides for both **homogeneous** and **heterogeneous** training across different hardware platforms.
Please refer to the docs below:  

<!--TODO(Qiming): Revise the directory layout-->
- [Training Models with PyTorch and FlagCX](./docs/user_guide.md).
- [Training Models with Paddle and FlagCX](./docs/paddle/README.md).

## Contribution

<!--TODO(Qiming): Add link to CONTRIBUTING page-->
- We warmly welcome community contributions to help expand and strengthen the validation matrix.

- Join our Discussion Channel

  <img width="204" height="180" alt="开源小助手" src="https://github.com/user-attachments/assets/af9f98be-8176-4039-be4a-7f5b15513ff1" />

## License

This project is licensed under the [Apache License (Version 2.0)](./LICENSE).
