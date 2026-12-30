# SPDX-License-Identifier: Apache-2.0
"""Stress TLE AllGather channel reuse on a fully connected P800 team."""

import os
import time

import torch
import torch.distributed as dist

import tle_allgather_xpu as ag


def stress(pool):
    rank, world = dist.get_rank(), dist.get_world_size()
    mesh = ag.tle.device_mesh(ag.tle.MeshConfig(device=world))
    # Per rank: two full tiles and a partial tile. Alternate one and two stripes.
    rows, cols = 129 * world, 1025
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
    assert len(configs) == 8 and len(peers) == 2
    samples = [ag.sample(rows, cols, out.dtype, 300 + i) for i in range(16)]
    snapshots = [torch.empty_like(out) for _ in samples]
    main = torch.cuda.current_stream()
    consumer = torch.cuda.Stream()
    guard.fill_(-1)
    for rnd in range(16):
        ag.sync()
        if rnd % world == rank:
            time.sleep(0.003)
        for i, (src, _) in enumerate(samples):
            out.fill_(-1)
            # Alternate peer-only runs with channel reuse by full barriers.
            if rnd % 4 < 2:
                config = peers[i % len(peers)]
            else:
                config = configs[(rnd + i) % len(configs)]
            ag.all_gather(src, out, ctx, mesh, world, config, None)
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
        print(f"PASS {world} ranks, 256 snapshots, same and event-ordered streams", flush=True)


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    stress(ag.tle.get_mem_pool(backend="kccl"))
    ag.tle.cleanup_communicator()
