# Collective Communication

[FlagCX](../../README.md) / Collective Communication

Use this interface when workers form a process group and address each other
by rank. A training job might reduce gradients with AllReduce, gather sharded
parameters with AllGather, or redistribute tokens with AlltoAllv.

## Run an AllReduce benchmark

Start with a [source checkout and platform SDK](../getting_started.md#build-and-installation).
The following commands use two NVIDIA GPUs on one host and an MPI installation.
Run them from the repository root. Set `MPI_HOME` when MPI is outside the
locations detected by the [test build](../../test/make.inc).

```sh
make USE_NVIDIA=1
make -C test/perf/host_api USE_NVIDIA=1
mpirun -np 2 ./test/perf/host_api/build/bin/perf_allreduce -b 128K -e 64M -f 2
```

The [AllReduce benchmark](../../test/perf/host_api/test_allreduce.cpp) doubles
the message size on each step. Use [the host benchmark options](../getting_started.md#host-api-performance-test)
to vary the payload range and iteration count. Set the rank count with `mpirun -np`.

## Communication model

- **Homogeneous groups** use the platform's native collective library for
  communication between devices of the same type.
- **Heterogeneous groups** can combine native collectives within groups of
  like devices with transfers between different device types. See the
  [heterogeneous test guide](../user_guide.md#heterogeneous-tests-using-flagcx)
  and [communication settings](../environment_variables.md#communication-mode).

## Supported operations

The [host API](../../flagcx/include/flagcx.h) exposes three ways to communicate
through a `flagcxComm_t`.

| Pattern | Example | Coordination |
| --- | --- | --- |
| Collective | `flagcxAllReduce`, `flagcxAlltoAllv` | All participating ranks issue matching collectives. |
| Two-sided | `flagcxSend`, `flagcxRecv` | Peers match the datatype and count. Group interdependent sends and receives with `flagcxGroupStart` and `flagcxGroupEnd`. |
| One-sided | `flagcxGet`, `flagcxPut`, `flagcxBatchPut` | All ranks register memory before transfers. Coordinate remote consumption with the peer. |

The [KV transfer benchmark](../../test/perf/kv_transfer/kv_transfer_benchmark.py)
uses communicator-based Put operations with `--connector=flagcx`. For independent
services that connect by endpoint, see the [P2P Engine guide](../p2p/README.md).

## Backend Support

Each cell lists support for homogeneous and heterogeneous groups, in that order.
For example, `✓/☓` means the operation is available only for a homogeneous group.
This matrix covers communicator operations. See the separate [P2P Engine](../p2p/README.md)
and [TLE](../tle/README.md) guides for other interfaces.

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

### Native collective libraries

The PCCL column describes Sunrise. The [T-Head PPU adaptor](../../flagcx/adaptor/ccl/ppu_pccl_adaptor.cc)
also uses a library named PCCL and has its own [platform tests](../../.github/configs/ppu.yml).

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
- [XCCL](../../flagcx/adaptor/ccl/xccl_adaptor.cc), Kunlunxin XPU Collective Communications Library.

### Host communication libraries

- BOOTSTRAP: Host-side communication library built using the FlagCX `bootstrap` component.
- [GLOO](https://github.com/facebookincubator/gloo): Gloo Collective Communications Library.
- [MPI](https://www.mpich.org): Message Passing Interface (MPI) standard.

## Framework Integration

FlagCX integrates with upper-layer applications such as [PyTorch](https://pytorch.org/) and
[PaddlePaddle](https://github.com/PaddlePaddle/).
The `batch_XXX` and `XXX_coalesced` operations use group primitives.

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

The [FlagCX Torch plugin](../../plugin/torch/) registers FlagCX as a PyTorch
distributed backend. For applications that call NCCL directly, see the
[NCCL wrapper](../../plugin/nccl/README.md) for build and version requirements.

| FlagCX Backend  | NCCL | IXCCL | CNCL | MCCL | XCCL | DUCCL | HCCL | MUSACCL | RCCL | TCCL | ECCL | PCCL |
| :-------------- | :--- | :---- | :--- | :--- | :--- | :---- | :--- | :------ | :--- | :--- | :--- | :--- |
| PyTorch Support | ✓    | ✓     | ✓    | ✓    | ✓    | ✓     | ✓    | ✓       | ✓    | ✓    | ✓    | ✓    |

> [!TIP]
> Use matching PyTorch versions on all nodes for heterogeneous DDP jobs.
> Version mismatches can cause process group initialization to fail.

## Training Models

- [PyTorch setup and training with FlagScale](../user_guide.md)
- [PaddlePaddle training guides by platform](../paddle/README.md)
- [Heterogeneous training on NVIDIA and Iluvatar with PaddlePaddle](../paddle/nvidia_iluvatar_hetero_train.md)

## More benchmarks

Browse the [host benchmarks](../../test/perf/host_api/) for AllGather,
ReduceScatter, Send/Recv, AlltoAllv and one-sided operations. Each
`test_<name>.cpp` builds a `perf_<name>` executable under
`test/perf/host_api/build/bin/`.
