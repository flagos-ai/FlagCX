# SPDX-License-Identifier: Apache-2.0
"""Compare a FlagCX TLE push AllGather with PyTorch XCCL on peer-connected P800s."""

import argparse
import os
import statistics
import time
from functools import partial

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
          COUNT: tl.constexpr, BLOCK: tl.constexpr, STRIPES: tl.constexpr = 0,
          PRE: tl.constexpr = "sync", POST: tl.constexpr = "sync"):
    CHANNELS: tl.constexpr = (WORLD - 1) * STRIPES
    tl.static_assert(CHANNELS <= 8)
    rank = tle.shard_id(mesh, "device", device_dptr=ctx)
    peer = (tl.program_id(0) + rank + 1) % WORLD
    base = rank * COUNT
    # Each (peer distance, stripe) forms a permutation across the team.
    # Local programs have the last distance and never enter these channels.
    # Each channel has one participant per rank and a constant barrier index.
    index = tl.program_id(0) * tl.num_programs(1) + tl.program_id(1)
    # Pipeline the address lookup with arrival. Wait before the first store.
    if PRE == "rendezvous_arrive":
        for channel in tl.static_range(CHANNELS):
            if index == channel:
                tle.distributed_barrier(mesh, device_dptr=ctx, space="device",
                                        barrier_index=channel, barrier_kind=PRE,
                                        order="release")
    if peer != rank:
        dst = tle.remote(ctx, shard_id=peer, space="device",
                         dtype=out.dtype.element_ty, offset=base)
    else:
        dst = out + base
    start = tl.program_id(1)
    for channel in tl.static_range(CHANNELS):
        if index == channel:
            if PRE == "rendezvous_arrive":
                tle.distributed_barrier(mesh, device_dptr=ctx, space="device",
                                        barrier_index=channel, barrier_kind="wait",
                                        order="acquire")
            elif PRE == "peer_ready":
                # Reverse edge: tell our writer this stripe is available.
                tle.distributed_barrier(mesh, device_dptr=ctx, space="device",
                                        barrier_index=channel, barrier_kind=PRE,
                                        peer_distance=channel // STRIPES + 1)
            else:
                tle.distributed_barrier(mesh, device_dptr=ctx, space="device",
                                        barrier_index=channel, barrier_kind=PRE)
    for tile in range(start, tl.cdiv(COUNT, BLOCK), tl.num_programs(1)):
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < COUNT
        values = tl.load(src + offsets, mask=mask, other=0.0)
        tl.store(dst + offsets, values, mask=mask)
    for channel in tl.static_range(CHANNELS):
        if index == channel:
            if POST == "peer_done":
                # Forward edge: drain our target and wait for our own writer.
                tle.distributed_barrier(mesh, device_dptr=ctx, space="device",
                                        barrier_index=channel, barrier_kind=POST,
                                        peer_distance=channel // STRIPES + 1)
            else:
                tle.distributed_barrier(mesh, device_dptr=ctx, space="device",
                                        barrier_index=channel, barrier_kind=POST)


@triton.jit
def _barrier(ctx, mesh: tl.constexpr):
    tle.distributed_barrier(mesh, device_dptr=ctx, space="device")


@triton.jit
def _fused(src, out, ctx, mesh: tl.constexpr, WORLD: tl.constexpr,
           COUNT: tl.constexpr, BLOCK: tl.constexpr):
    # Only one program participates per rank. A block barrier cannot
    # synchronize the independent CTAs of the regular push grid.
    rank = tle.shard_id(mesh, "device", device_dptr=ctx)
    base = rank * COUNT
    tle.distributed_barrier(mesh, device_dptr=ctx, space="device")
    for tile in range(tl.cdiv(COUNT, BLOCK)):
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < COUNT
        values = tl.load(src + offsets, mask=mask, other=0.0)
        for step in tl.static_range(1, WORLD):
            peer = (rank + step) % WORLD
            dst = tle.remote(ctx, shard_id=peer, space="device",
                             dtype=out.dtype.element_ty, offset=base)
            tl.store(dst + offsets, values, mask=mask)
        tl.store(out + base + offsets, values, mask=mask)
    tle.distributed_barrier(mesh, device_dptr=ctx, space="device")


@triton.jit
def _mapped(flags, ctx):
    peer = tl.program_id(0)
    ptr = tle.remote(ctx, space="device", shard_id=peer, dtype=tl.float16, offset=0)
    tl.store(flags + peer, tl.cast(tl.cast(ptr, tl.uint64) != 0, tl.int32))


def select_route(ctx, world):
    flags = torch.zeros(world, dtype=torch.int32, device="cuda")
    _mapped[(world,)](flags, ctx, num_warps=4)
    matrix = torch.empty(world * world, dtype=torch.int32, device="cuda")
    dist.all_gather_into_tensor(matrix, flags)
    links = matrix.cpu().view(world, world).tolist()
    if all(value == 1 for row in links for value in row):
        return "direct"
    # Two 4-rank cliques with a one-to-one bridge. Never issue a store
    # through a null mapping, including from the all-peer device barrier.
    if world == 8 and all(links[r][p] == 1 for r in range(8) for p in range(8)
                          if r // 4 == p // 4 or p == (r ^ 4)):
        return "paired"
    raise RuntimeError(f"Unsupported XPU peer write topology: {links}")


@triton.jit
def _paired(src, out, ctx, mesh: tl.constexpr, COUNT: tl.constexpr,
            BLOCK: tl.constexpr, FANOUT: tl.constexpr):
    rank = tle.shard_id(mesh, "device", device_dptr=ctx)
    partner = rank ^ 4
    if FANOUT:
        # Each rank owns two unique shards following the paired exchange.
        # Read only local memory, then write to the other three group members.
        peer = (rank // 4) * 4 + (rank + tl.program_id(0) % 3 + 1) % 4
        owner = tl.where(tl.program_id(0) < 3, rank, partner)
        source = out + owner * COUNT
    else:
        peer = partner
        owner = rank
        source = src
    base = owner * COUNT
    dst = tle.remote(ctx, shard_id=peer, space="device",
                     dtype=out.dtype.element_ty, offset=base)
    for tile in range(tl.program_id(1), tl.cdiv(COUNT, BLOCK), tl.num_programs(1)):
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < COUNT
        values = tl.load(source + offsets, mask=mask, other=0.0)
        tl.store(dst + offsets, values, mask=mask)
        if not FANOUT:
            tl.store(out + base + offsets, values, mask=mask)


def sync():
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()


def all_gather(src, out, ctx, mesh, world, config, token):
    mode, block, limit, ctas = config
    # Transport BF16 as opaque 16-bit words and avoid any numeric conversion.
    if src.dtype == torch.bfloat16:
        src = src.view(torch.float16)
        out = out.view(torch.float16)
    count = src.numel()
    opts = dict(num_warps=4, buffer_size_limit=limit)
    if mode == "fused":
        _fused[(1,)](src, out, ctx, mesh, world, count, block, **opts)
    elif mode in ("split", "ready", "pipeline", "peer"):
        pre, post = {
            "split": ("sync", "sync"),
            "ready": ("rendezvous", "sync_remote"),
            "pipeline": ("rendezvous_arrive", "sync_remote"),
            "peer": ("peer_ready", "peer_done"),
        }[mode]
        # Only remote programs enter Post. They never issue a self transfer.
        channels = (world - 1) * ctas
        if channels > 8 or world * ctas > 12:
            raise ValueError("stripe barriers require independent channels in one wave")
        _push[(world, ctas)](src, out, ctx, mesh, world, count, block,
                             ctas, pre, post, **opts)
    elif mode == "paired":
        # A device-wide TLE barrier needs all-to-all peer mappings. XCCL
        # orders a one-word collective on the current stream at each boundary
        # without a device-wide host wait. Only the control word uses XCCL.
        dist.all_reduce(token)
        _paired[(1, ctas)](src, out, ctx, mesh, count, block, False, **opts)
        dist.all_reduce(token)
        _paired[(6, ctas)](src, out, ctx, mesh, count, block, True, **opts)
        dist.all_reduce(token)
    else:
        _barrier[(1,)](ctx, mesh, num_warps=4)
        _push[(world, ctas)](src, out, ctx, mesh, world, count, block, **opts)
        _barrier[(1,)](ctx, mesh, num_warps=4)


def candidates(route, world, count, itemsize, ctas, rendezvous=False):
    # The XPU compiler tiles a block across 64 cores. Fill each per-core
    # buffer with one contiguous segment, up to 2 KiB per core.
    yield route, 8192, 512, ctas
    for limit in (512, 1024, 2048):
        block = 64 * limit // itemsize
        if block <= count:
            yield route, block, limit, min(ctas, triton.cdiv(count, block))
    # Fit the full fanout grid in a single wave on P800 (12 clusters).
    # Six destinations in the paired stage include both local source shards.
    fanout = 6 if route == "paired" else world
    large = 131072 // itemsize
    if count >= large and ctas * fanout > 12:
        yield route, large, 2048, min(12 // fanout, triton.cdiv(count, large))
    if route == "direct" and count * itemsize <= 256 * 1024:
        yield "fused", min(triton.next_power_of_2(count), 131072 // itemsize), 2048, 1

    # All remote participants must fit in one wave and use distinct slots.
    if route == "direct" and large <= count <= 64 * large:
        for stripes in (1, 2):
            if stripes * large > count or stripes * world > 12 or stripes * (world - 1) > 8:
                continue
            yield "split", large, 2048, stripes
            if rendezvous:
                yield "ready", large, 2048, stripes
                yield "pipeline", large, 2048, stripes
                yield "peer", large, 2048, stripes


def check(out, guard, expected, us=0.0):
    invalid = not torch.equal(out.cpu(), expected) or not guard.cpu().eq(-1).all().item()
    # All ranks must agree on both correctness and the slowest rank's time.
    result = torch.tensor([us, float(invalid)], dtype=torch.float32).cuda()
    dist.all_reduce(result, op=dist.ReduceOp.MAX)
    elapsed, failed = result.cpu().tolist()
    if failed:
        raise RuntimeError(f"AllGather output or guard mismatch for {tuple(out.shape)}")
    return elapsed


def measure(fn, out, guard, expected, iters, warmup):
    for _ in range(warmup):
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
    return check(out, guard, expected, us)


def sample(rows, cols, dtype, seed):
    # Values 0..255 are exact in all tested formats. Distinct rank ranges
    # catch incorrect ordering even when different ranks use the same seed.
    rng = torch.Generator().manual_seed(seed)
    expected = torch.randint(0, 32, (rows, cols), generator=rng, dtype=torch.int16)
    for rank, shard in enumerate(expected.chunk(dist.get_world_size())):
        shard.add_(rank * 32)
    expected = expected.to(dtype)
    return expected.chunk(dist.get_world_size())[dist.get_rank()].cuda(), expected


def tune(configs, gather, out, guard):
    rows, cols = out.shape
    src, expected = sample(rows, cols, out.dtype, 101)
    other, changed = sample(rows, cols, out.dtype, 102)
    scores = {}
    for config in configs:
        # Queue a consumer and reuse the output with different data. Do not
        # insert host synchronization between the two collective calls.
        out.fill_(-1)
        guard.fill_(-1)
        gather(src, config)
        snapshot = out.clone()
        gather(other, config)
        sync()
        check(snapshot, guard, expected)
        check(out, guard, changed)
        fn = partial(gather, src, config)
        scores[config] = statistics.median(
            measure(fn, out, guard, expected, 5, 2) for _ in range(3)
        )
        if dist.get_rank() == 0:
            print(f"candidate {rows}x{cols} {config} {scores[config]:.2f} us", flush=True)
    # measure() has already reduced every timing across the entire group.
    return min(scores, key=scores.get)


def benchmark(pool, args):
    rank, world = dist.get_rank(), dist.get_world_size()
    mesh = tle.device_mesh(tle.MeshConfig(device=world))
    dtype = getattr(torch, args.dtype)
    cases = args.shapes or CASES
    size = max(m * n for m, n, _ in cases)
    with torch.cuda.use_mem_pool(pool):
        buf = torch.empty(size + GUARD, device="cuda", dtype=dtype)
    ctx = tle.create_dist_tensor(buf)
    route = select_route(ctx, world)
    token = torch.zeros(1, device="cuda", dtype=torch.float32) if route == "paired" else None
    ref = torch.empty_like(buf)
    if rank == 0:
        print(f"world={world} dtype={dtype} route={route}", flush=True)
    for rows, cols, ctas in cases:
        total = rows * cols
        count = total // world
        out = buf[:total].view(rows, cols)
        golden = ref[:total].view(rows, cols)
        guard = buf[total:total + GUARD]
        configs = list(dict.fromkeys(candidates(
            route, world, count, buf.element_size(), ctas, args.rendezvous)))
        methods = {"baseline": configs[0]}

        def gather(src, config):
            all_gather(src, out, ctx, mesh, world, config, token)

        if args.autotune:
            methods["selected"] = tune(configs, gather, out, guard)
        elif count * buf.element_size() >= 131072:
            methods["large"] = (route, 131072 // buf.element_size(), 2048, ctas)
        times = {key: [] for key in ["xccl", *methods]}
        for rnd in range(args.rounds):
            src, expected = sample(rows, cols, dtype, rnd)
            order = list(times)
            for key in order if rnd % 2 == 0 else reversed(order):
                if key == "xccl":
                    fn = partial(dist.all_gather_into_tensor, golden, src)
                    target, tail = golden, ref[total:total + GUARD]
                else:
                    fn = partial(gather, src, methods[key])
                    target, tail = out, guard
                times[key].append(measure(fn, target, tail, expected, args.iters, 5))
        if rank == 0:
            for key, samples in times.items():
                print(f"{rows}x{cols} {key} {methods.get(key, '')} "
                      f"{statistics.median(samples):.2f} us", flush=True)


def shape(value):
    rows, cols = map(int, value.split("x"))
    if min(rows, cols) < 1 or rows * cols >= 2**31:
        raise argparse.ArgumentTypeError("expected positive MxN with fewer than 2^31 elements")
    return rows, cols, min(6, max(1, triton.cdiv(rows * cols, 65536)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--autotune", action="store_true")
    parser.add_argument("--rendezvous", action="store_true",
                        help="also tune Ready, pipelined Pre and directed peer exchange (requires matching FlagTree and IR)")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--shapes", type=shape, nargs="+", metavar="MxN")
    args = parser.parse_args()
    if args.rendezvous and not args.autotune:
        parser.error("--rendezvous requires --autotune")
    if min(args.rounds, args.iters) < 1:
        parser.error("rounds and iters must be positive")
    world = int(os.environ["WORLD_SIZE"])
    if world not in (2, 4, 8) or world != int(os.environ["LOCAL_WORLD_SIZE"]):
        parser.error("run on one node with 2, 4 or 8 ranks")
    if any(m % world for m, _, _ in args.shapes or CASES):
        parser.error("output rows must be divisible by the number of ranks")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    pool = tle.get_mem_pool(backend="kccl")
    if pool is None:
        raise RuntimeError("FlagCX memory pool unavailable")
    benchmark(pool, args)
    torch.cuda.synchronize()
    tle.cleanup_communicator()


if __name__ == "__main__":
    main()
