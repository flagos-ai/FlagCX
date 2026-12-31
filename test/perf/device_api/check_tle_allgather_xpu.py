# SPDX-License-Identifier: Apache-2.0
"""Stress TLE AllGather channel reuse on a fully connected P800 team."""

import os
import time

import torch
import torch.distributed as dist

import tle_allgather_xpu as ag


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
               if cfg[0] in ("split", "ready", "pipeline", "peer")]
    peers = [cfg for cfg in configs if cfg[0] == "peer"]
    assert {1, 2} <= {cfg[3] for cfg in peers} and len(configs) > len(peers)
    samples = [ag.sample(rows, cols, out.dtype, 300 + i) for i in range(16)]
    snapshots = [torch.empty_like(out) for _ in samples]
    main = torch.cuda.current_stream()
    consumer = torch.cuda.Stream()
    guard.fill_(-1)

    # Bind before timing-sensitive reuse. Each replay must retain its own
    # input and follow the current stream, even if that stream changes.
    def select(i, mixed):
        return configs[i % len(configs)] if mixed else peers[i % len(peers)]

    prepared = {(i, mixed): ag.all_gather(src, out, ctx, mesh, world, select(i, mixed),
                                          None, prepare=True)
                for i, (src, _) in enumerate(samples) for mixed in (False, True)}
    for rnd in range(16):
        ag.sync()
        if rnd % world == rank:
            time.sleep(0.003)
        for i, (src, _) in enumerate(samples):
            out.fill_(-1)
            # Alternate peer-only runs with channel reuse by full barriers.
            mixed = rnd % 4 >= 2
            if rnd % 8 < 4:
                ag.all_gather(src, out, ctx, mesh, world, select(i, mixed), None)
            elif rnd >= 12:
                consumer.wait_stream(main)
                with torch.cuda.stream(consumer):
                    prepared[i, mixed]()
                main.wait_stream(consumer)
            else:
                prepared[i, mixed]()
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


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    try:
        stress(ag.tle.get_mem_pool(backend="kccl"))
        stress(ag.tle.get_mem_pool(backend="kccl"), aligned=True)
    finally:
        ag.tle.cleanup_communicator()
