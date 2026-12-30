# SPDX-License-Identifier: Apache-2.0
"""Compare a FlagCX TLE push AllGather with PyTorch XCCL on two P800s."""

import argparse
import os
from functools import partial
import statistics
import time

import torch
import torch.distributed as dist
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

# Output rows, columns and CTAs per destination.
CASES = [(64, 64, 1), (256, 1024, 2), (4096, 1024, 4),
         (4096, 4096, 4), (8192, 12288, 6)]
GUARD = 8192


# Adapted from FlagTree's python/tutorials/tle/05-intra-node-allgather.py.
@triton.jit
def _push(src, out, ctx, mesh: tl.constexpr, WORLD: tl.constexpr,
          COUNT: tl.constexpr, BLOCK: tl.constexpr):
    rank = tle.shard_id(mesh, "device", device_dptr=ctx)
    peer = (tl.program_id(0) + rank + 1) % WORLD
    base = rank * COUNT
    if peer != rank:
        dst = tle.remote(ctx, shard_id=peer, space="device",
                         dtype=out.dtype.element_ty, offset=base)
    else:
        dst = out + base
    for tile in range(tl.program_id(1), tl.cdiv(COUNT, BLOCK), tl.num_programs(1)):
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < COUNT
        values = tl.load(src + offsets, mask=mask, other=0.0)
        tl.store(dst + offsets, values, mask=mask)


@triton.jit
def _barrier(ctx, mesh: tl.constexpr):
    tle.distributed_barrier(mesh, device_dptr=ctx, space="device")


def all_gather(src, out, ctx, mesh, config):
    block, limit, ctas = config
    # The first barrier protects consumers of the previous result. The last
    # orders all peer writes before any consumer on the same stream.
    _barrier[(1,)](ctx, mesh, num_warps=4)
    _push[(2, ctas)](src, out, ctx, mesh, 2, src.numel(), block,
                     num_warps=4, buffer_size_limit=limit)
    _barrier[(1,)](ctx, mesh, num_warps=4)


def sync():
    dist.barrier()
    torch.cuda.synchronize()


def measure(fn, out, guard, expected, iters):
    for _ in range(5):
        fn()
    sync()
    out.fill_(-1)
    guard.fill_(-1)
    sync()
    start = time.perf_counter_ns()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    us = (time.perf_counter_ns() - start) / (1000 * iters)
    sync()
    invalid = not torch.equal(out.cpu(), expected) or not guard.cpu().eq(-1).all().item()
    # All ranks must agree on both correctness and the slowest rank's time.
    result = torch.tensor([us, float(invalid)], dtype=torch.float32).cuda()
    dist.all_reduce(result, op=dist.ReduceOp.MAX)
    elapsed, failed = result.cpu().tolist()
    if failed:
        raise RuntimeError(f"AllGather output or guard mismatch for {tuple(out.shape)}")
    return elapsed


def benchmark(pool, args):
    rank = dist.get_rank()
    mesh = tle.device_mesh(tle.MeshConfig(device=2))
    size = max(m * n for m, n, _ in CASES)
    with torch.cuda.use_mem_pool(pool):
        buf = torch.empty(size + GUARD, device="cuda", dtype=torch.float16)
    ctx = tle.create_dist_tensor(buf)
    ref = torch.empty_like(buf)
    for rows, cols, ctas in CASES:
        count = rows * cols // 2
        out = buf[:2 * count].view(rows, cols)
        golden = ref[:2 * count].view(rows, cols)
        configs = {"baseline": (8192, 512, ctas)}
        # Keep a full 2 KiB transfer per core on large contiguous FP16 tiles.
        if count >= 65536:
            configs["large"] = (65536, 2048, ctas)
        times = {key: [] for key in ["xccl", *configs]}
        for rnd in range(args.rounds):
            rng = torch.Generator().manual_seed(rnd)
            expected = torch.randint(0, 1024, (rows, cols), generator=rng).half()
            expected[rows // 2:] += 1024
            src = expected.chunk(2)[rank].cuda()
            order = list(times)
            for key in order if rnd % 2 == 0 else reversed(order):
                if key == "xccl":
                    fn = partial(dist.all_gather_into_tensor, golden, src)
                    storage, target = ref, golden
                else:
                    fn = partial(all_gather, src, out, ctx, mesh, configs[key])
                    storage, target = buf, out
                guard = storage[2 * count:2 * count + GUARD]
                times[key].append(measure(fn, target, guard, expected, args.iters))
        if rank == 0:
            for key, samples in times.items():
                print(f"{rows}x{cols} {key} {configs.get(key, '')} "
                      f"{statistics.median(samples):.2f} us", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    args = parser.parse_args()
    if min(args.rounds, args.iters) < 1:
        parser.error("rounds and iters must be positive")
    if int(os.environ["LOCAL_WORLD_SIZE"]) != 2 or int(os.environ["WORLD_SIZE"]) != 2:
        parser.error("run on one node with two ranks")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    pool = tle.get_mem_pool(backend="kccl")
    if pool is None:
        raise RuntimeError("FlagCX memory pool unavailable")
    benchmark(pool, args)
    torch.cuda.synchronize()
    tle.cleanup_communicator()


if __name__ == "__main__":
    main()
