# SPDX-License-Identifier: Apache-2.0
"""Compare a FlagCX TLE push AllGather with PyTorch XCCL on peer-connected P800s."""

import argparse
import json
import os
import socket
import statistics
import time
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from tle_allgather_tuning import (
    CONFIRM_ITERS, CONFIRM_ROUNDS, SCREEN_ITERS, SCREEN_ROUNDS,
    fingerprint, read_winners, rotated, select_config, striped_configs,
)

# Output rows, columns and CTAs per destination.
CASES = [(64, 64, 1), (256, 1024, 2), (512, 1024, 6), (1024, 1024, 6),
         (4096, 1024, 4), (4096, 4096, 4), (8192, 12288, 6)]
GUARD = 8192


# Adapted from FlagTree's python/tutorials/tle/05-intra-node-allgather.py.
@triton.jit
def _push(src, out, ctx, mesh: tl.constexpr, WORLD: tl.constexpr,
          COUNT: tl.constexpr, BLOCK: tl.constexpr, STRIPES: tl.constexpr = 0,
          PRE: tl.constexpr = "sync", SINGLE_LOCAL: tl.constexpr = False,
          INTRA_RANK: tl.constexpr = -1):
    CHANNELS: tl.constexpr = (WORLD - 1) * STRIPES + 1 if SINGLE_LOCAL else WORLD * STRIPES
    tl.static_assert(CHANNELS <= 8)
    if INTRA_RANK < 0:
        rank = tle.shard_id(mesh, "device", device_dptr=ctx)
    else:
        tl.static_assert(INTRA_RANK < WORLD)
        rank = INTRA_RANK
    if SINGLE_LOCAL:
        # The final channel owns the complete local shard. Each remote
        # destination has STRIPES channels in a contiguous range.
        index = tl.program_id(0)
        peer = (index // STRIPES + rank + 1) % WORLD
        start = index % STRIPES
        step = tl.where(index == CHANNELS - 1, 1, STRIPES)
    else:
        index = tl.program_id(0) * tl.num_programs(1) + tl.program_id(1)
        peer = (tl.program_id(0) + rank + 1) % WORLD
        start = tl.program_id(1)
        step = tl.num_programs(1)
    base = rank * COUNT
    # Each (distance, stripe) has one CTA on EVERY rank, including the
    # local copy. No CTA may store until its entire team has arrived.
    # STRIPES=0 is reserved for the separate pre/post kernel launches.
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
    for channel in tl.static_range(CHANNELS):
        if index == channel:
            if PRE == "rendezvous_arrive":
                tle.distributed_barrier(mesh, device_dptr=ctx, space="device",
                                        barrier_index=channel, barrier_kind="wait",
                                        order="acquire")
            else:
                tle.distributed_barrier(mesh, device_dptr=ctx, space="device",
                                        barrier_index=channel, barrier_kind=PRE)
    for tile in range(start, tl.cdiv(COUNT, BLOCK), step):
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        # Both bounds are constexpr. Avoid masked XPU transfers when
        # every tile is full, including the last tile of each stripe.
        if COUNT % BLOCK == 0:
            tl.store(dst + offsets, tl.load(src + offsets))
        else:
            mask = offsets < COUNT
            values = tl.load(src + offsets, mask=mask, other=0.0)
            tl.store(dst + offsets, values, mask=mask)
    for channel in tl.static_range(CHANNELS):
        if index == channel:
            # Drain all writes before any rank can leave this channel.
            tle.distributed_barrier(mesh, device_dptr=ctx, space="device",
                                    barrier_index=channel)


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
        if COUNT % BLOCK == 0:
            values = tl.load(src + offsets)
        else:
            mask = offsets < COUNT
            values = tl.load(src + offsets, mask=mask, other=0.0)
        for step in tl.static_range(1, WORLD):
            peer = (rank + step) % WORLD
            dst = tle.remote(ctx, shard_id=peer, space="device",
                             dtype=out.dtype.element_ty, offset=base)
            if COUNT % BLOCK == 0:
                tl.store(dst + offsets, values)
            else:
                tl.store(dst + offsets, values, mask=mask)
        if COUNT % BLOCK == 0:
            tl.store(out + base + offsets, values)
        else:
            tl.store(out + base + offsets, values, mask=mask)
    tle.distributed_barrier(mesh, device_dptr=ctx, space="device")


@triton.jit
def _mapped(flags, ctx, mesh: tl.constexpr, WORLD: tl.constexpr):
    peer = tl.program_id(0)
    if peer == 0:
        rank = tle.shard_id(mesh, "device", device_dptr=ctx)
        tl.store(flags + WORLD, rank)
    ptr = tle.remote(ctx, space="device", shard_id=peer, dtype=tl.float16, offset=0)
    tl.store(flags + peer, tl.cast(tl.cast(ptr, tl.uint64) != 0, tl.int32))


def select_route(ctx, world):
    # Capture the device's intra-node coordinate during the existing mapping
    # probe. It is invariant for the lifetime of this distributed context.
    mesh = tle.device_mesh(tle.MeshConfig(device=world))
    flags = torch.empty(world + 1, dtype=torch.int32, device="cuda")
    _mapped[(world,)](flags, ctx, mesh, world, num_warps=4)
    matrix = torch.empty(world * (world + 1), dtype=torch.int32, device="cuda")
    dist.all_gather_into_tensor(matrix, flags)
    rows = matrix.cpu().view(world, world + 1).tolist()
    links = [row[:-1] for row in rows]
    ranks = [row[-1] for row in rows]
    ctx._ag_intra_rank = ranks[dist.get_rank()] if sorted(ranks) == list(range(world)) else -1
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


def supports_core_selection():
    # Older XPU launchers ignore core_num, which can overrun the last tile.
    return getattr(triton.runtime.driver.active, "supports_cluster_core_num", False)


def all_gather(src, out, ctx, mesh, world, config, token, *, prepare=False):
    """Launch once, or bind a striped push to these exact tensors for replay."""
    mode, block, limit, ctas = config
    narrow = mode == "split32"
    if narrow:
        if not supports_core_selection():
            raise ValueError("split32 requires a launcher that honors core_num")
        mode = "split"
    if mode not in ("direct", "paired", "fused", "split", "pipeline", "asymmetric"):
        raise ValueError(f"unsupported AllGather mode: {mode}")
    if prepare and mode not in ("split", "pipeline", "asymmetric"):
        return partial(all_gather, src, out, ctx, mesh, world, config, token)
    # Transport BF16 as opaque 16-bit words and avoid any numeric conversion.
    if src.dtype == torch.bfloat16:
        src = src.view(torch.float16)
        out = out.view(torch.float16)
    count = src.numel()
    opts = dict(num_warps=4, buffer_size_limit=limit)
    if narrow:
        opts["core_num"] = 32
    if mode == "fused":
        _fused[(1,)](src, out, ctx, mesh, world, count, block, **opts)
    elif mode in ("split", "pipeline", "asymmetric"):
        # All CTAs participate. Channel count also bounds the grid to one
        # resident wave on P800 (8 channels, 12 clusters).
        single = mode == "asymmetric"
        channels = (world - 1) * ctas + 1 if single else world * ctas
        if ctas < 1 or channels > 8:
            raise ValueError("every CTA needs a distinct team barrier channel")
        pre = "rendezvous_arrive" if mode == "pipeline" else "sync"
        rank = getattr(ctx, "_ag_intra_rank", -1)
        args = (src, out, ctx, mesh, world, count, block, ctas, pre, single, rank)
        grid = (channels, 1) if single else (world, ctas)
        if prepare:
            # Keep the full ABI (including constexpr positions and the
            # distributed context). The runner resolves the current stream
            # on each call. Never cache this callable across input changes.
            kernel = _push.warmup(*args, grid=grid, **opts)
            return partial(kernel[(*grid, 1)], *args)
        _push[grid](*args, **opts)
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

    if route == "direct":
        if count > 64 * large:
            for stripes in range(1, 12 // world + 1):
                yield route, large, 2048, stripes
        yield from striped_configs(world, count, itemsize, rendezvous)
        # Use the same 2 KiB per core on a smaller cluster. For full tiles
        # below the multi-stripe regime, try one team channel per rank.
        tile = 65536 // itemsize
        if (world <= 8 and tile <= count <= 64 * large and count % tile == 0
                and supports_core_selection()):
            yield "split32", tile, 2048, 1


def check(out, guard, expected, us=0.0):
    invalid = not torch.equal(out.to(expected.device), expected) or not guard.cpu().eq(-1).all().item()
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


def tune(configs, bind, out, guard, *, exhaustive=False):
    rows, cols = out.shape
    src, expected = sample(rows, cols, out.dtype, 101)
    other, changed = sample(rows, cols, out.dtype, 102)
    def validate(config):
        # Queue a consumer and reuse the output with different data. Do not
        # insert host synchronization between the two collective calls.
        first = bind(src, config)
        second = bind(other, config)
        out.fill_(-1)
        guard.fill_(-1)
        first()
        snapshot = out.clone()
        second()
        sync()
        check(snapshot, guard, expected)
        check(out, guard, changed)

    # Avoid copying a full output to the CPU on every tuning batch.
    # validate() above and the final benchmark still use CPU references.
    device_expected = expected.to(out.device)

    def time_config(config, iters, warmup):
        return measure(bind(src, config), out, guard, device_expected, iters, warmup)

    return select_config(configs, validate, time_config, exhaustive=exhaustive)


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
    # One communicator, mapping, dtype and device group per invocation.
    # Every rank sees the same reduced samples and visits the same cache keys.
    cache = {}
    report = {"world": world, "route": route, "dtype": args.dtype, "warps": 4,
              "rounds": args.rounds, "iters": args.iters, "warmup": 5,
              "prepare": args.prepare,
              "screen": [SCREEN_ROUNDS, SCREEN_ITERS], "confirm": [CONFIRM_ROUNDS, CONFIRM_ITERS],
              "cases": []}
    saved = {}
    if args.autotune and (args.json_output or args.reuse_tuning):
        from triton._C import libtriton
        report["environment"] = {
            "host": socket.gethostname(),
            "device": torch.cuda.get_device_name(),
            "visible": os.getenv("XPU_VISIBLE_DEVICES", os.getenv("CUDA_VISIBLE_DEVICES")),
            "world": world, "route": route, "dtype": args.dtype,
            "prepare": args.prepare, "rendezvous": args.rendezvous,
            "cluster_core_num": supports_core_selection(),
            "torch": str(torch.__version__), "triton": triton.__version__,
            "build": fingerprint([__file__, Path(__file__).with_name("tle_allgather_tuning.py"),
                                  libtriton.__file__, os.getenv("FLAGCX_BITCODE_PATH"),
                                  os.getenv("FLAGCX_LIB_PATH")]),
        }
        if args.reuse_tuning and rank == 0:
            saved = read_winners(args.reuse_tuning, report["environment"])
    for rows, cols, ctas in cases:
        total = rows * cols
        count = total // world
        out = buf[:total].view(rows, cols)
        golden = ref[:total].view(rows, cols)
        guard = buf[total:total + GUARD]
        configs = list(dict.fromkeys(candidates(
            route, world, count, buf.element_size(), ctas, args.rendezvous)))
        methods = {"baseline": configs[0]}

        def bind(src, config):
            if args.prepare:
                return all_gather(src, out, ctx, mesh, world, config, token, prepare=True)
            return partial(all_gather, src, out, ctx, mesh, world, config, token)

        record = {"shape": [rows, cols], "input_bytes": count * buf.element_size()}
        if args.autotune:
            cache_key = (rows, cols, ctas)
            if args.reuse_tuning and cache_key not in cache:
                # Only rank zero reads the file. Broadcast an index into the
                # current legal candidates so no rank launches a stale grid.
                prior = saved.get((rows, cols))
                index = configs.index(prior) if prior in configs else -1
                choice = torch.tensor([index], dtype=torch.int32, device="cuda")
                dist.broadcast(choice, src=0)
                index = choice.item()
                if index >= 0:
                    cache[cache_key] = configs[index]
                    record["reused"] = True
            record["cache_hit"] = cache_key in cache
            if cache_key not in cache:
                start = time.perf_counter()
                selected, details = tune(configs, bind, out, guard, exhaustive=args.verify_tuning)
                tested = {item["config"] for item in details}
                record["skipped"] = [c for c in configs if c not in tested]
                record["search_seconds"] = time.perf_counter() - start
                record["candidates"] = details
                cache[cache_key] = selected
                if rank == 0:
                    for item in details:
                        score = statistics.median(item["screen_us"])
                        print(f"candidate {rows}x{cols} {item['config']} {score:.2f} us", flush=True)
                        if item["confirm_us"]:
                            score = statistics.median(item["confirm_us"])
                            print(f"confirm {rows}x{cols} {item['config']} {score:.2f} us", flush=True)
                if args.verify_tuning:
                    for item in details:
                        if item["confirm_us"] and item["config"] != selected:
                            methods[f"alternate{len(methods)}"] = item["config"]
            methods["selected"] = cache[cache_key]
        elif count * buf.element_size() >= 131072:
            methods["large"] = (route, 131072 // buf.element_size(), 2048, ctas)
        times = {key: [] for key in ["xccl", *methods]}
        orders = []
        for rnd in range(args.rounds):
            src, expected = sample(rows, cols, dtype, rnd)
            order = rotated(list(times), rnd)
            orders.append(order)
            for key in order:
                if key == "xccl":
                    fn = partial(dist.all_gather_into_tensor, golden, src)
                    target, tail = golden, ref[total:total + GUARD]
                else:
                    fn = bind(src, methods[key])
                    target, tail = out, guard
                times[key].append(measure(fn, target, tail, expected, args.iters, 5))
        if rank == 0:
            record.update(configs=methods, samples_us=times, order=orders)
            report["cases"].append(record)
            for key, samples in times.items():
                print(f"{rows}x{cols} {key} {methods.get(key, '')} "
                      f"{statistics.median(samples):.2f} us", flush=True)
    return report if rank == 0 else None


def shape(value):
    rows, cols = map(int, value.split("x"))
    if min(rows, cols) < 1 or rows * cols >= 2**31:
        raise argparse.ArgumentTypeError("expected positive MxN with fewer than 2^31 elements")
    # A filtered run must retain the same baseline grid as the full suite.
    for case in CASES:
        if case[:2] == (rows, cols):
            return case
    return rows, cols, min(6, max(1, triton.cdiv(rows * cols, 65536)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--autotune", action="store_true")
    parser.add_argument("--rendezvous", action="store_true",
                        help="also tune team arrival/wait when there are no outstanding transfers on entry")
    parser.add_argument("--prepare", action="store_true",
                        help="bind striped kernels to each batch before timing repeated calls")
    parser.add_argument("--verify-tuning", action="store_true",
                        help="screen every grid and buffer combination, then independently retime finalists")
    parser.add_argument("--reuse-tuning", type=Path, help="reuse compatible winners from a prior JSON report")
    parser.add_argument("--json-output", type=Path, help="save candidates, batch samples and timing order on rank 0")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--shapes", type=shape, nargs="+", metavar="MxN")
    args = parser.parse_args()
    if args.reuse_tuning and (not args.autotune or args.verify_tuning):
        parser.error("--reuse-tuning requires --autotune without --verify-tuning")
    if args.verify_tuning and not args.autotune:
        parser.error("--verify-tuning requires --autotune")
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
    try:
        report = benchmark(pool, args)
    finally:
        del pool
        tle.cleanup_communicator()
    if report is not None and args.json_output:
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
