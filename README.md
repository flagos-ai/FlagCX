[<img width="2182" height="602" alt="FlagCX" src="https://raw.githubusercontent.com/flagos-ai/FlagCX/main/.github/assets/banner-20260130.png" />](https://flagos.io/)

<div align="right">
  <a href="https://www.linkedin.com/company/flagos-community" target="_blank">
    <img src="https://raw.githubusercontent.com/flagos-ai/FlagCX/main/docs/assets/Linkedin.png" alt="LinkedIn" width="32" height="32" />
  </a>

  <a href="https://www.youtube.com/@FlagOS_Official" target="_blank">
    <img src="https://raw.githubusercontent.com/flagos-ai/FlagCX/main/docs/assets/youtube.png" alt="YouTube" width="32" height="32" />
  </a>

  <a href="https://x.com/FlagOS_Official" target="_blank">
    <img src="https://raw.githubusercontent.com/flagos-ai/FlagCX/main/docs/assets/x.png" alt="X" width="32" height="32" />
  </a>

  <a href="https://www.facebook.com/flagosglobalcommunity/" target="_blank">
    <img src="https://raw.githubusercontent.com/flagos-ai/FlagCX/main/docs/assets/Facebook.png" alt="Facebook" width="32" height="32" />
  </a>

  <a href="https://discord.com/invite/ubqGuFMTNE" target="_blank">
    <img src="https://raw.githubusercontent.com/flagos-ai/FlagCX/main/docs/assets/discord.png" alt="Discord" width="32" height="32" />
  </a>
</div>

Have a FlagCX question or want to contribute? [Join the FlagOS Community Slack](https://github.com/flagos-ai/community/blob/main/README.md#slack) and ask in **#community** in English or Chinese.

## About

**FlagCX** is a cross-chip communication library for distributed AI training
and inference. As part of [FlagOS](https://flagos.io/), it gives developers
a common set of communication interfaces across AI accelerators. This lets
teams reuse distributed operators and training code when they move to a new
platform or combine devices from different vendors in one cluster.

FlagCX uses hardware and network topology to plan data transfers. In a
mixed cluster, it can combine native collectives within each vendor's
device group with cross-chip transfers between groups. Devices on the
same node can share buffers through interprocess communication (IPC).
Across nodes, remote direct memory access (RDMA) lets workers transfer
data directly between registered buffers.

FlagCX supports communication from both device kernels and host applications.
With [FlagTree](https://github.com/flagos-ai/FlagTree), developers use Triton
Language Extensions (TLE) to call **Device API** primitives inside a kernel
and overlap communication with computation. On the host, independent
inference services use the **P2P Engine** to exchange key-value (KV) cache
blocks. Workers in a process group use **Collective Communication** to
synchronize gradients, gather parameters and redistribute tokens.

## Architecture

![FlagCX architecture. The User Interface Layer exposes the Device API to FlagTree TLE and the Host API for P2P and collective communication. Both use the Communication Runtime Layer and the Portable Abstraction Layer to access accelerators and networks.](./docs/assets/architecture.svg)

## Key Features

### Device API & TLE

Use FlagTree's Triton Language Extensions (TLE) to write distributed
operators with the communication primitives provided by the FlagCX Device API.

- Access remote memory, transfer data and synchronize devices.
- Define custom communication patterns directly in Triton kernels.
- Fuse communication with computation and overlap transfers with local work.
- Reuse operator code across supported accelerators with platform-specific backends.

[FlagTree setup and TLE programming guide →](./docs/tle/README.md)

### P2P Engine

Transfer KV cache between prefill and decode workers in disaggregated inference.

- Push or pull data with one-sided writes and reads.
- Batch scattered KV blocks and track asynchronous transfers.
- Connect [vLLM](https://github.com/flagos-ai/vllm-plugin-FL/blob/main/examples/disaggregated_serving_xpyd/run_flagcx_connector.md) or [SGLang](https://github.com/flagos-ai/sglang-plugin-FL/blob/main/sglang_fl/disaggregation/README.md) workers through FlagOS plugins.
- Use the engine directly, through [Mooncake Transfer Engine](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/transport/flagcx_transport.md), or with the [NIXL backend patch](./plugin/nixl/README.md).

[P2P Engine and KV transfer benchmarks →](./docs/p2p/README.md)

### Collective Communication

Run the same collective operations on homogeneous and heterogeneous clusters.

- Synchronize gradients with AllReduce and gather sharded parameters with AllGather.
- Route tokens between mixture-of-experts (MoE) workers with AlltoAllv.
- Integrate with [PyTorch](./docs/user_guide.md) and [PaddlePaddle](./docs/paddle/README.md) or use the host API directly.

[Collective operations and framework support →](./docs/collective/README.md)

## Quick Start

[Build and install FlagCX](./docs/getting_started.md#build-and-installation)
for your platform, then choose a first example.

| Goal | Start here |
| --- | --- |
| Run AllGather with FlagTree TLE | [Two-GPU example](./docs/tle/README.md#run-the-two-gpu-example) |
| Transfer scattered KV blocks between servers | [KV cache benchmark](./docs/p2p/README.md#transfer-non-contiguous-kv-blocks) |
| Run a collective on two devices | [AllReduce benchmark](./docs/collective/README.md#run-an-allreduce-benchmark) |

## Hardware Support

✓ Supported &nbsp;&nbsp; — Unconfirmed

| Platform | Device API | P2P Engine | Collective Communication |
| :--- | :---: | :---: | :---: |
| NVIDIA | ✓ | ✓ | ✓ |
| Ascend | ✓ | ✓ | ✓ |
| Hygon | ✓ | ✓ | ✓ |
| Iluvatar | ✓ | ✓ | ✓ |
| MetaX | ✓ | ✓ | ✓ |
| Moore Threads | ✓ | ✓ | ✓ |
| T-Head PPU | ✓ | ✓ | ✓ |
| KunlunXin | ✓ | — | ✓ |
| Enflame | ✓ | ✓ | ✓ |
| AMD | — | — | ✓ |
| Cambricon | — | — | ✓ |
| Sunrise | — | — | ✓ |
| TsingMicro | — | — | ✓ |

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
