[<img width="2182" height="602" alt="FlagCX" src="./.github/assets/banner-20260130.png" />](https://flagos.io/)

<div align="right">
  <a href="https://www.linkedin.com/company/flagos-community" target="_blank">
    <img src="./docs/assets/Linkedin.png" alt="LinkedIn" width="32" height="32" />
  </a>

  <a href="https://www.youtube.com/@FlagOS_Official" target="_blank">
    <img src="./docs/assets/youtube.png" alt="YouTube" width="32" height="32" />
  </a>

  <a href="https://x.com/FlagOS_Official" target="_blank">
    <img src="./docs/assets/x.png" alt="X" width="32" height="32" />
  </a>

  <a href="https://www.facebook.com/flagosglobalcommunity/" target="_blank">
    <img src="./docs/assets/Facebook.png" alt="Facebook" width="32" height="32" />
  </a>

  <a href="https://discord.com/invite/ubqGuFMTNE" target="_blank">
    <img src="./docs/assets/discord.png" alt="Discord" width="32" height="32" />
  </a>
</div>

Have a FlagCX question or want to contribute? [Join the FlagOS Community Slack](https://github.com/flagos-ai/community/blob/main/README.md#slack) and ask in **#community** in English or Chinese.

## About

**FlagCX** is a cross-chip communication library for distributed AI training
and inference. It is part of [FlagOS](https://flagos.io/), an open-source
software stack for AI accelerators.

Use FlagCX to synchronize workers across accelerator types, transfer KV cache
between inference services, or combine communication and computation in a
Triton kernel with [FlagTree](https://github.com/flagos-ai/FlagTree).

## Architecture

![FlagCX connects distributed training and inference to collectives, prefill and decode services to the P2P Engine, and FlagTree kernels to Device API and TLE across AI accelerators.](./docs/assets/architecture.svg)

## Key Features

### Collective Communication

Run distributed workloads on clusters with one or more accelerator types.

- Synchronize gradients and gather sharded parameters with collective operations.
- Route tokens between mixture-of-experts (MoE) workers with AlltoAllv.
- Integrate with PyTorch and PaddlePaddle or use the host API directly.

[Collective operations and framework support →](./docs/collective/README.md)

### P2P Engine

Move KV cache between prefill and decode workers that connect as independent services.

- Use local IPC where available and one-sided RDMA reads and writes across hosts.
- Batch scattered KV blocks and track asynchronous transfers.
- Use the engine directly or integrate through the NIXL backend patch.

[P2P Engine and KV transfer benchmarks →](./docs/p2p/README.md)

### Device API & TLE

With [FlagTree](https://github.com/flagos-ai/FlagTree), write distributed
Triton kernels using Triton Language Extensions (TLE). FlagCX provides the
device communication primitives that FlagTree links into the kernel.

- Access a peer GPU's memory and synchronize workers from Triton.
- Implement collectives such as AllGather and ReduceScatter.
- Overlap communication with matrix multiplication.

[FlagTree setup, TLE examples and platform requirements →](./docs/tle/README.md)

## Quick Start

[Build and install FlagCX](./docs/getting_started.md#build-and-installation)
for your platform, then choose a first example.

| Goal | Start here |
| --- | --- |
| Run a collective on two devices | [AllReduce benchmark](./docs/collective/README.md#run-an-allreduce-benchmark) |
| Transfer scattered KV blocks between servers | [KV cache benchmark](./docs/p2p/README.md#transfer-non-contiguous-kv-blocks) |
| Run AllGather with FlagTree TLE | [Two-GPU example](./docs/tle/README.md#run-the-two-gpu-example) |

## Hardware Support

The P2P column links to [hardware CI](./.github/CI.md) configurations.
“Device bitcode” identifies a FlagCX build target. Running TLE kernels
also requires a compatible FlagTree backend and runtime.

| Platform | Collective library | P2P Engine | Device API & TLE |
| --- | --- | --- | --- |
| NVIDIA | NCCL | [CI](./.github/configs/cuda.yml) | [FlagTree example](./docs/tle/README.md#run-the-two-gpu-example) |
| Ascend | HCCL | [CI](./.github/configs/ascend.yml) | Device bitcode |
| Hygon | DUCCL | [CI](./.github/configs/hygon.yml) | Device bitcode |
| Iluvatar | IXCCL | [CI](./.github/configs/iluvatar.yml) | Device bitcode |
| MetaX | MCCL | [CI](./.github/configs/metax.yml) | Device bitcode |
| Moore Threads | MUSACCL | [CI](./.github/configs/mthreads.yml) | Device bitcode |
| T-Head PPU | PCCL | [CI with exclusions](./.github/configs/ppu.yml) | Device bitcode |
| KunlunXin | XCCL | [CI with exclusions](./.github/configs/kunlunxin.yml) | Device bitcode |
| Enflame | ECCL | [CI with exclusions](./.github/configs/enflame.yml) | Device bitcode |
| AMD | RCCL | — | — |
| Cambricon | CNCL | — | — |
| Sunrise | PCCL | — | — |
| TsingMicro | TCCL | — | — |

A dash means the repository lists no corresponding CI job or bitcode target.
Check [collective operation coverage](./docs/collective/README.md#backend-support),
[P2P test exclusions](./docs/p2p/README.md#platform-coverage) and
[TLE requirements](./docs/tle/README.md#platform-support) for your platform.

## Ecosystem Integration

| Use case | Integration |
| --- | --- |
| Distributed training | [PyTorch](./docs/user_guide.md) · [PaddlePaddle](./docs/paddle/README.md) |
| Applications using NCCL | [NCCL wrapper](./plugin/nccl/README.md) |
| Disaggregated inference | [NIXL v1.1.0 patch](./plugin/nixl/README.md) · [vLLM KV connector benchmarks](./test/perf/kv_transfer/README.md) |
| Fused kernels | [FlagTree TLE](./docs/tle/README.md#distributed-and-fused-operators) |

## Documentation

- [Build, installation and testing](./docs/getting_started.md)
- [Environment variables](./docs/environment_variables.md)
- [CI platforms and test commands](./.github/CI.md)
- [Changelog](./docs/CHANGELOG.md)

## Contribution

See the [contribution guide](./CONTRIBUTING.md) to report issues, add
platform support or contribute tests. You can also join our discussion channel.

<img width="204" height="180" alt="开源小助手" src="https://github.com/user-attachments/assets/af9f98be-8176-4039-be4a-7f5b15513ff1" />

## License

FlagCX is licensed under the [Apache License 2.0](./LICENSE).
