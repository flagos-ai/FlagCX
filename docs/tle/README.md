# Device API & TLE

[FlagCX](../../README.md) / Device API & TLE

Write distributed Triton kernels with [FlagTree](https://github.com/flagos-ai/FlagTree)
and its [Triton Language Extensions (TLE)](https://github.com/flagos-ai/FlagTree/wiki/TLE).
For example, an AllGather kernel can use `tle.remote` to address another
GPU's output and `tl.store` to write a tile into it.

**FlagTree** provides the Python language extensions, compiler and launch
support. **FlagCX** manages communication resources and supplies the Device
API implementation as LLVM bitcode. On NVIDIA, FlagTree links this bitcode
when compiling a distributed kernel. Kernel authors work with `tle` and `tl`
operations directly.

## Distributed and fused operators

Start with a [FlagTree tutorial](https://github.com/flagos-ai/FlagTree/tree/main/python/tutorials/tle)
that matches your communication pattern.

| Goal | FlagTree example |
| --- | --- |
| Write a local shard into each GPU's output | [Intra-node AllGather](https://github.com/flagos-ai/FlagTree/blob/main/python/tutorials/tle/05-intra-node-allgather.py) |
| Coordinate transfers between hosts | [Inter-node AllGather](https://github.com/flagos-ai/FlagTree/blob/main/python/tutorials/tle/06-inter-node-allgather.py) |
| Scatter partial results and reduce them locally | [Intra-node ReduceScatter](https://github.com/flagos-ai/FlagTree/blob/main/python/tutorials/tle/07-intra-node-reduce-scatter.py) |
| Overlap matrix multiplication with communication | [GEMM + ReduceScatter](https://github.com/flagos-ai/FlagTree/blob/main/python/tutorials/tle/09-inter-node-gemm-reduce-scatter.py) and [AllGather + GEMM](https://github.com/flagos-ai/FlagTree/blob/main/python/tutorials/tle/10-inter-node-allgather-gemm.py) |

## Run the two-GPU example

The following steps adapt FlagTree's intra-node AllGather tutorial to two
NVIDIA GPUs. Each rank starts with a `6 × 1003` input. Both ranks should
finish with the same `12 × 1003` output, in rank order.

Use one Python environment for both projects. You need two GPUs with peer
access and symmetric memory support, CUDA, NCCL, CUDA-enabled PyTorch with
`torch.cuda.MemPool`, the [Python build dependencies](../../pyproject.toml)
and a compatible [Clang and LLVM toolchain](../../bindings/ir/nvidia/Makefile).
FlagTree supplies the `triton` Python package. Use an isolated environment
to avoid conflicts with an existing Triton installation.

### 1. Install FlagCX with device bitcode

From the [FlagCX source root](../getting_started.md#obtain-source-code),
replace `sm_90` with your GPUs' architecture and run the following command.

```sh
FLAGCX_ADAPTOR=nvidia FLAGCX_BITCODE_ARCH=sm_90 DEVICE_API_BACKEND=default \
  python3 -m pip install . -v --no-build-isolation
```

The [package build](../../setup.py) includes `flagcx/lib/libflagcx.so`,
`flagcx/lib/libflagcx_device.bc` and `flagcx/include/`. The architecture
setting enables the bitcode and headers. Install this package first so
FlagTree can find the matching [Python wrapper](../../src/flagcx/api.py)
and headers during its build.

### 2. Install FlagTree with FlagCX enabled

The example follows [FlagTree revision `73297b3a`](https://github.com/flagos-ai/FlagTree/tree/73297b3aa8ee37b6024f32c6ad42b77411c4ac91).
Install the system prerequisites in the [FlagTree source installation guide](https://github.com/flagos-ai/FlagTree#install-from-source).
Use the same checkout to build FlagTree and to run its tutorial scripts.

```sh
# From the FlagCX root, clone FlagTree alongside it or use an existing checkout.
cd ..
git clone https://github.com/flagos-ai/FlagTree.git
cd FlagTree
unset FLAGTREE_BACKEND
python3 -m pip install -r python/requirements.txt
USE_FLAGCX=ON python3 -m pip install . -v --no-build-isolation
```

From the **FlagTree root**, check that the active NVIDIA backend found
the FlagCX files and wrapper before launching multiple processes.

```python
import triton
import triton.experimental.tle.language as tle
from triton.backends.nvidia.distributed import flagcx_rt_conf as config

print(triton.__file__)
print(config.shared_lib_path, config.bitcode_path, config.include_path)
assert config.is_available, "Check the FlagCX installation and FlagTree build"
assert tle.communication.enabled, "FlagTree distributed support is disabled"
```

### 3. Launch AllGather and verify the result

Run the Python tutorial directly from the FlagTree root. This sets the
rank count and window mode explicitly for this FlagCX build.

```sh
CUDA_VISIBLE_DEVICES=0,1 M=12 N=1003 \
  FLAGCX_USE_HETERO_COMM=1 FLAGCX_VMM_ENABLE=1 FLAGCX_MEM_ENABLE=1 \
  FLAGCX_LOAD=OFF torchrun --standalone --nproc_per_node=2 \
  python/tutorials/tle/05-intra-node-allgather.py
```

The default Device API backend uses the heterogeneous communication path
even on identical GPUs. FlagTree's [NVIDIA registration path](https://github.com/flagos-ai/FlagTree/blob/main/python/triton/experimental/tle/language/communication.py)
requests a symmetric window, which [requires VMM](../../flagcx/include/flagcx.h).
Keep `FLAGCX_VMM_ENABLE=1` if adapting a launcher that disables it.
`FLAGCX_LOAD=OFF` keeps the direct pointer mode used by this tutorial.

The tutorial compares the results with `torch.distributed.all_gather_into_tensor`.
Check rank 0's log for an exact match on both passes and on back-to-back
calls with new inputs. The first call can tune the configuration. The
second should reuse the selected configuration.

## How the AllGather works

**On the host**, the FlagTree runtime initializes the process group and
FlagCX communicator. Each rank allocates an output tensor from the FlagCX
memory pool, registers it and builds the same device mesh.

```python
# After selecting the local CUDA device on each rank.
import torch
import torch.distributed as dist
import triton.experimental.tle.language as tle

pool = tle.get_mem_pool()
if pool is None:
    raise RuntimeError("FlagCX memory pool unavailable")
with torch.cuda.use_mem_pool(pool):
    output = torch.empty((12, 1003), device="cuda", dtype=torch.float16)
ctx = tle.create_dist_tensor(output)
mesh = tle.device_mesh(tle.MeshConfig(device=dist.get_world_size()))
```

**In the kernel**, the sender's rank determines its slice in every output.
For two GPUs, rank 0 fills rows 0–5 and rank 1 fills rows 6–11. This fragment
shows a tile on the remote branch of a `@triton.jit` kernel. The tutorial
passes `ctx` and `mesh` as compile-time arguments and writes the local
slice through the ordinary output pointer.

```python
# tl is triton.language. BLOCK is a compile-time tile size.
rank = tle.shard_id(mesh, "device", device_dptr=ctx)
peer = 1 - rank
count = 6 * 1003
dst = tle.remote(ctx, shard_id=peer, space="device",
                 dtype=tl.float16, offset=rank * count)
i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
tile = tl.load(input_ptr + i, mask=i < count, other=0.0)
tl.store(dst + i, tile, mask=i < count)
```

The offset here counts **elements**. In direct device mode, the returned
pointer can participate in ordinary Triton loads and stores. To fuse
scaling with communication, store `tile * scale` on both the local and
remote branches and update the reference calculation accordingly.

**Across ranks**, the tutorial launches `tle.distributed_barrier` before
and after copying. The first barrier protects the previous output while
peers finish consuming it. The second makes the new output ready to read.
Keep all ranks in the same launch order, including during autotuning.
Synchronize outstanding work before calling `tle.cleanup_communicator()`
on all ranks.

## How FlagTree uses the FlagCX Device API

The [TLE frontend](https://github.com/flagos-ai/FlagTree/blob/main/python/triton/experimental/tle/language/distributed.py)
expresses the communication pattern. FlagTree lowers these operations and
its [NVIDIA compiler](https://github.com/flagos-ai/FlagTree/blob/main/third_party/nvidia/backend/compiler.py)
links the required [Device IR functions](../../bindings/ir/public_symbols.txt)
from `libflagcx_device.bc`.

| FlagTree operation | FlagCX role on the NVIDIA path |
| --- | --- |
| `tle.get_mem_pool()` | Initialize the communicator and provide a PyTorch allocator backed by FlagCX. |
| `tle.create_dist_tensor(output)` | Register the memory window and prepare [device communicator and memory handles](../../flagcx/include/flagcx_device_api.h). |
| `tle.shard_id(mesh, "device", ...)` | Query the node-local rank through `flagcxDevCommGetIntraRank`. |
| `tle.remote(..., space="device", offset=...)` | Resolve the peer pointer through `flagcxGetIntraPointerC` in direct pointer mode. |
| `tle.distributed_barrier(..., barrier_kind="sync")` | Synchronize the participating team through `flagcxDevBarrierSync`. |

For inter-node copies, `tle.remote(..., space="node")` addresses a world
rank. FlagTree recognizes a load/store copy pattern and uses FlagCX data
transfer operations. See the [inter-node example](https://github.com/flagos-ai/FlagTree/blob/main/python/tutorials/tle/06-inter-node-allgather.py)
for `tle.signal` and `tle.signal_wait` coordination.

## Platform support

The two projects use different names for some backends. The table maps
[FlagCX bitcode targets](../../setup.py) to the [FlagTree build paths that
prepare FlagCX](https://github.com/flagos-ai/FlagTree/blob/main/python/setup_tools/setup_helper.py).
A dash means that the referenced FlagTree setup has no corresponding
FlagCX integration entry. Check each operator on the target runtime.

| Platform | `FLAGCX_ADAPTOR` | `FLAGTREE_BACKEND` | Build and usage notes |
| --- | --- | --- | --- |
| NVIDIA | `nvidia` | Leave unset | The example uses `default`. NCCL and NVSHMEM backends are also available with the required SDKs. |
| Ascend | `ascend` | — | The default bitcode selects the vector module. FlagTree has a separate [Ascend communication runtime](https://github.com/flagos-ai/FlagTree/blob/main/python/triton/experimental/tle/language/dsa/ascend/communication.py). |
| Hygon | `du` | `hcu` | DUSHMEM device symbols require a compatible final link. TLE consumption of the SHMEM build is unverified. |
| KunlunXin | `klx` | `xpu` | Bitcode requires `shmem` with XSHMEM. The [intra-node pointer](../../bindings/ir/flagcx_device_wrapper.h) is write-only here. |
| Enflame | `enflame` | `enflame` | Device kernels and IR require `ccl` with ECCL device headers. |
| T-Head PPU | `ppu` | — | The optional `ccl` backend needs PCCL device headers. |
| Iluvatar | `iluvatar` | `iluvatar` | Use the default Device API backend. |
| MetaX | `metax` | — | FlagCX provides a bitcode build target. |
| Moore Threads | `musa` | `mthreads` | Use the default Device API backend. |

See [backend selection and platform prerequisites](../getting_started.md#choosing-a-device-api-backend)
for SDK paths, architecture examples and SHMEM requirements.

## Troubleshooting

- **TLE is missing or disabled.** Check which `triton` package Python
  imports. Verify that FlagTree was built with `USE_FLAGCX=ON` after the
  FlagCX package was installed. Check for environment settings that turn
  off distributed support, including `USE_DIST` and `USE_TLE_DIST`.
- **The wrong library or bitcode is selected.** Inspect the paths printed
  by the preflight check. [FlagTree discovery](https://github.com/flagos-ai/FlagTree/blob/main/python/triton/experimental/_flagcx_config.py)
  accepts `FLAGCX_LIB_PATH` and `FLAGCX_BITCODE_PATH` as full file paths,
  and `FLAGCX_INCLUDE_PATH` as a directory. Keep all three from one build.
- **Device symbols are missing.** Check that the FlagTree lowering and the
  FlagCX [Device IR ABI](../CHANGELOG.md) agree. In ABI v2 only intra-node
  teams support split barriers. See the [barrier migration guide](../../test/unittest/device_api/README.md#barrier-contract-and-migration).
- **A lower-level test fails.** Use the [Device API and IR tests](../getting_started.md#device-api-correctness-test)
  and [window benchmarks](../../test/perf/device_api/README.md) to isolate
  runtime issues. The [standalone Triton LSA test](../../plugin/interservice/test_triton_lsa.py)
  uses explicit `tl.extern_fn` calls and requires a compiler exposing that
  separate interface. The FlagTree tutorial above uses `tle.remote`.
