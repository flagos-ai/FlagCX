# SPDX-License-Identifier: Apache-2.0
"""Stress TLE AllGather channel reuse on a fully connected P800 team."""

import os
import time

import torch
import torch.distributed as dist
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

import tle_allgather_xpu as ag


@triton.jit
def _signal_round(ctx, mesh: tl.constexpr, WORLD: tl.constexpr, TARGET: tl.constexpr):
    rank = tle.shard_id(mesh, "device", device_dptr=ctx)
    peer = (rank + 1) % WORLD
    tle.signal(ctx, peer, slot_id=0, op="inc", space="intra_node")
    tle.signal(ctx, peer, slot_id=0, op="add", value=2, space="intra_node")
    tle.signal_wait(ctx, slot_id=0, wait_kind="signal", target=TARGET)
    tle.distributed_barrier(mesh, device_dptr=ctx, space="device")


def check_arrival(pool):
    """Hold one rank outside AG until every observer has taken a snapshot."""
    rank, world = dist.get_rank(), dist.get_world_size()
    store = dist.distributed_c10d._get_default_store()
    mesh = ag.tle.device_mesh(ag.tle.MeshConfig(device=world))
    rows, cols = 128 * world, 1024
    size = rows * cols
    with torch.cuda.use_mem_pool(pool):
        buf = torch.empty(size + ag.GUARD, device="cuda", dtype=torch.float16)
    ctx = ag.tle.create_dist_tensor(buf)
    if ag.select_route(ctx, world) != "direct":
        raise RuntimeError("this test requires full peer mappings")
    out, guard = buf[:size].view(rows, cols), buf[size:]
    src, expected = ag.sample(rows, cols, buf.dtype, 11)
    guard.fill_(-1)
    work, observer = torch.cuda.Stream(), torch.cuda.Stream()
    before = torch.empty_like(out)
    progress = torch.zeros(1, device="cuda")
    seen = torch.empty_like(progress)

    def wait_for(keys):
        # A timeout releases the held rank so a blocked observer can fail.
        deadline = time.monotonic() + 5
        while not store.check(keys):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.001)
        return True

    configs = [("split", 65536, 2048, 2), ("pipeline", 65536, 2048, 2),
               ("direct", 65536, 2048, 2), ("fused", 65536, 2048, 1)]
    if (world - 1) * 2 + 1 <= 8:
        configs.append(("asymmetric", 65536, 2048, 2))
    for cfg in configs:
        ag.all_gather(src, out, ctx, mesh, world, cfg, None)
        ag.sync()
        ag.check(out, guard, expected)
        for late in range(world):
            out.fill_(-1)
            progress.zero_()
            ag.sync()
            key = f"pre/{cfg[0]}/{late}/"
            early = [r for r in range(world) if r != late]
            if rank != late:
                with torch.cuda.stream(work):
                    progress.fill_(1)
                    ag.all_gather(src, out, ctx, mesh, world, cfg, None)
                    progress.fill_(2)
                store.set(key + f"issued/{rank}", "yes")
            issued = wait_for([key + f"issued/{r}" for r in early])
            time.sleep(0.03)
            with torch.cuda.stream(observer):
                before.copy_(out)
                seen.copy_(progress)
            observer.synchronize()
            store.set(key + f"seen/{rank}", "yes")
            if rank == late:
                observed = wait_for([key + f"seen/{r}" for r in early])
                store.set(key + "ok", "yes" if issued and observed else "no")
                ag.all_gather(src, out, ctx, mesh, world, cfg, None)
            work.synchronize()
            ag.sync()
            ag.check(out, guard, expected)
            ok = store.get(key + "ok") == b"yes"
            passed = (ok and issued and before.cpu().eq(-1).all().item()
                      and seen.item() == int(rank != late))
            failed = torch.tensor([int(not passed)], device="cuda", dtype=torch.int32)
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            if failed.item():
                raise RuntimeError(f"early store or stalled observer: {cfg}, late rank {late}")
        if rank == 0:
            print(f"PASS {world} ranks, {cfg[0]}, delayed each rank", flush=True)

    # The public cumulative signal slot must coexist with barrier channel 0.
    for target in (3, 6, 9):
        _signal_round[(1,)](ctx, mesh, world, target, num_warps=4)
    ag.sync()
    if rank == 0:
        print(f"PASS {world} ranks, signal inc/add, wait and barrier", flush=True)


def stress(pool, *, aligned=False):
    rank, world = dist.get_rank(), dist.get_world_size()
    mesh = ag.tle.device_mesh(ag.tle.MeshConfig(device=world))
    # Exercise both full transfers and the masked tail with one and two stripes.
    rows, cols = (256 * world, 1024) if aligned else (129 * world, 1025)
    size = rows * cols
    with torch.cuda.use_mem_pool(pool):
        buf = torch.empty(size + ag.GUARD, device="cuda", dtype=torch.float16)
    ctx = ag.tle.create_dist_tensor(buf)
    if ag.select_route(ctx, world) != "direct":
        raise RuntimeError("this test requires full peer mappings")
    out, guard = buf[:size].view(rows, cols), buf[size:]
    configs = [cfg for cfg in ag.candidates("direct", world, size // world, 2, 2, True)
               if cfg[0] in ("split", "pipeline", "split32")]
    if aligned:
        assert any(cfg[0] == "split32" for cfg in configs) == ag.supports_core_selection()
    # Also exercise a masked final tile on the single-local grid.
    if (world - 1) * 2 + 1 <= 8:
        configs.insert(0, ("asymmetric", 65536, 2048, 2))
    teams = [cfg for cfg in configs if cfg[0] == "split"]
    assert {1, 2} <= {cfg[3] for cfg in teams} and len(configs) > len(teams)
    samples = [ag.sample(rows, cols, out.dtype, 300 + i) for i in range(16)]
    snapshots = [torch.empty_like(out) for _ in samples]
    main = torch.cuda.current_stream()
    consumer = torch.cuda.Stream()
    guard.fill_(-1)

    def select(i, mixed):
        return configs[i % len(configs)] if mixed else teams[i % len(teams)]

    for rnd in range(16):
        ag.sync()
        if rnd % world == rank:
            time.sleep(0.003)
        for i, (src, _) in enumerate(samples):
            out.fill_(-1)
            # Alternate ordinary barriers with split arrival/wait.
            mixed = rnd % 4 >= 2
            if rnd % 4 == 3:
                consumer.wait_stream(main)
                with torch.cuda.stream(consumer):
                    ag.all_gather(src, out, ctx, mesh, world, select(i, mixed), None)
                main.wait_stream(consumer)
            else:
                ag.all_gather(src, out, ctx, mesh, world, select(i, mixed), None)
            if rnd % 2:
                consumer.wait_stream(main)
                with torch.cuda.stream(consumer):
                    snapshots[i].copy_(out)
                main.wait_stream(consumer)
            else:
                snapshots[i].copy_(out)
        ag.sync()
        for (_, expected), snapshot in zip(samples, snapshots):
            ag.check(snapshot, guard, expected)
    if rank == 0:
        print(f"PASS {world} ranks, aligned={aligned}, 256 snapshots, same and event-ordered streams", flush=True)


def check_team_sizes(pool):
    """Mix full and split-phase team operations across both tuning boundaries."""
    world = dist.get_world_size()
    mesh = ag.tle.device_mesh(ag.tle.MeshConfig(device=world))
    # Include masked tails above and below the former interval.
    shapes = [(32, 64), (31, 65), (4097, 1024)]
    with torch.cuda.use_mem_pool(pool):
        buf = torch.empty(max(m * n for m, n in shapes) * world + ag.GUARD,
                          device="cuda", dtype=torch.float16)
    ctx = ag.tle.create_dist_tensor(buf)
    if ag.select_route(ctx, world) != "direct":
        raise RuntimeError("this test requires full peer mappings")
    for m, n in shapes:
        count, rows = m * n, world * m
        out = buf[:rows * n].view(rows, n)
        guard = buf[rows * n:rows * n + ag.GUARD]
        configs = list(ag.candidates("direct", world, count, 2, 1, True))
        teams = [c for c in configs if c[0] == "split"]
        assert teams
        # Alternate standalone/fused and striped barriers on channel zero without
        # a host wait. Each result must remain readable by its own consumer.
        full = next((c for c in configs if c[0] == "fused"), configs[0])
        calls = [full, teams[0], teams[-1], full]
        inputs = [ag.sample(rows, n, out.dtype, 700 + i) for i in range(len(calls))]
        snapshots = [torch.empty_like(out) for _ in calls]
        guard.fill_(-1)
        for (src, _), cfg, snapshot in zip(inputs, calls, snapshots):
            out.fill_(-1)
            ag.all_gather(src, out, ctx, mesh, world, cfg, None)
            snapshot.copy_(out)
        ag.sync()
        for (_, expected), snapshot in zip(inputs, snapshots):
            ag.check(snapshot, guard, expected)
        if dist.get_rank() == 0:
            print(f"PASS {world} ranks, {count} elements/rank, mixed barriers", flush=True)


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    try:
        check_arrival(ag.tle.get_mem_pool(backend="kccl"))
        stress(ag.tle.get_mem_pool(backend="kccl"))
        stress(ag.tle.get_mem_pool(backend="kccl"), aligned=True)
        check_team_sizes(ag.tle.get_mem_pool(backend="kccl"))
    finally:
        ag.tle.cleanup_communicator()
