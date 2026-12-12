# Copyright (c) 2026 BAAI. All rights reserved.

"""Opt-in MUSA EP16 Graph comparison with fixed, precomputed expert outputs."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
from time import perf_counter_ns

import torch
import torch.distributed as dist
import torch_musa  # noqa: F401
import triton
import triton.language as tl

from transport import (
    EXPERTS_PER_RANK,
    HIDDEN,
    MAX_LOCAL_ROWS,
    NUM_EXPERTS,
    RANKS,
    RESPONSE_BYTES,
    RESPONSE_OFF,
    TILE,
    TOP,
    FlagCX,
    Workspace,
)


@triton.jit
def _seed_reply(
    Slots,
    Replies,
    N: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    source = tl.program_id(0)
    route = tl.program_id(1)
    offset = tl.load(Slots + source * N * K + route)
    if offset >= 0:
        reply = Replies + (source * N * K + offset) * WIDTH + OFFSET
        cols = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
        tl.store(reply.to(tl.pointer_type(tl.bfloat16)) + cols, 1.0, cols < H)


def inputs(rows, rank, frame, recorded_ids=None):
    random = torch.Generator().manual_seed(49 + rank * 101 + frame)
    q = (
        (torch.randint(-16, 17, (rows, HIDDEN), generator=random).float() / 8)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    sf = (1 + torch.randint(0, 5, (rows, HIDDEN // 128), generator=random)).float() / 8
    start = torch.randint(0, NUM_EXPERTS, (rows, 1), generator=random)
    ids = (start + torch.arange(TOP) * (1 if frame == 2 else 13)) % NUM_EXPERTS
    if recorded_ids is not None:
        ids = torch.as_tensor(recorded_ids, dtype=torch.int32)[
            rank * rows : (rank + 1) * rows
        ]
    w = (
        1 + (torch.arange(rows)[:, None] + torch.arange(TOP) * 3 + frame) % 9
    ).float() / 32
    if frame == 3:
        ids[::2] = -1
        w[::2] = 0
    return q, sf, ids.to(torch.int32), w


def reference(data):
    encoded, scales, ids, probability = data
    scaled = encoded.view(torch.float8_e4m3fn).float() * scales.repeat_interleave(
        128, dim=1
    )
    total = torch.zeros_like(scaled)
    for slot in range(TOP):
        value = (scaled + (ids[:, slot, None] % 17) - 8).bfloat16().float()
        total += value * probability[:, slot, None]
    return total.bfloat16()


def validate(comm, workspace, route_fixture):
    rows = workspace.rows
    device = workspace.arena.device
    initial = inputs(rows, comm.rank, 0)
    data = [value.to(device) for value in initial]
    placement = torch.arange(NUM_EXPERTS, dtype=torch.int32, device=device)

    def round_trip():
        workspace.dispatch(*data, placement)
        workspace.example_expert()
        return workspace.combine(data[3])

    def check(want):
        assert torch.equal(
            workspace.output.cpu().view(torch.int16), want.view(torch.int16)
        )

    initial_output = reference(initial)
    round_trip()
    check(initial_output)
    dist.barrier()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph, stream=comm.stream):
        round_trip()
    for frame in (0, 1, 2, 3, 0):
        host = inputs(rows, comm.rank, frame, route_fixture if frame == 1 else None)
        for dest, value in zip(data, host):
            dest.copy_(value)
        if frame:
            permutation = torch.arange(NUM_EXPERTS, dtype=torch.int32).roll(11)
        else:
            permutation = torch.arange(NUM_EXPERTS, dtype=torch.int32)
        placement.copy_(permutation)
        graph.replay()
        check(reference(host))
        assert int((workspace.index >= 0).sum()) == int((host[2] >= 0).sum())
    comm.stream.synchronize()


def measure(fn, stream, rounds):
    dist.barrier()
    for _ in range(3):
        out = fn()
    stream.synchronize()
    assert bool((out == 1).all())
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph, stream=stream, capture_error_mode="relaxed"):
        out = fn()
    elapsed, device_elapsed = [], []
    for _ in range(rounds):
        dist.barrier()
        begin = torch.musa.Event(enable_timing=True)
        end = torch.musa.Event(enable_timing=True)
        start = perf_counter_ns()
        begin.record(stream)
        graph.replay()
        end.record(stream)
        end.synchronize()
        elapsed.append((perf_counter_ns() - start) / 1000)
        device_elapsed.append(begin.elapsed_time(end) * 1000)
    assert bool((out == 1).all())
    rank_max = torch.tensor(
        [elapsed, device_elapsed], dtype=torch.float64, device="cpu"
    )
    dist.all_reduce(rank_max, op=dist.ReduceOp.MAX)
    return {
        kind: dict(
            p50_us=float(samples.quantile(0.5)),
            p95_us=float(samples.quantile(0.95)),
            slowest_rank_samples_us=samples.tolist(),
        )
        for kind, samples in zip(("wall", "device"), rank_max)
    }


def check_fixture(rows, value):
    if len(value) != rows or any(len(row) != TOP for row in value):
        raise ValueError("each route fixture must contain [global rows, Top8] IDs")
    if any(not 0 <= expert < NUM_EXPERTS for token in value for expert in token):
        raise ValueError("performance route IDs must refer to existing experts")


def run(args, rank, stream, device):
    fixtures = json.loads(args.routes.read_text()) if args.routes else {}
    for rows in args.cases:
        if str(rows) in fixtures:
            check_fixture(rows, fixtures[str(rows)])
    prepared = {}
    for rows in args.cases:
        n = rows // RANKS
        q, sf, ids, _ = inputs(n, rank, 1, fixtures.get(str(rows)))
        bf16 = (
            q.view(torch.float8_e4m3fn).float() * sf.repeat_interleave(128, dim=1)
        ).bfloat16()
        prepared[rows] = (
            bf16.to(device),
            ids.to(device),
            torch.full(ids.shape, 0.125, dtype=torch.float32, device=device),
        )
    results = {str(rows): {} for rows in args.cases}
    if not args.verify_only:
        from deep_ep import Buffer
        from sglang.kernels.ops.quantization import fp8_kernel

        cap = max(8, max(args.cases) // RANKS)
        rdma = Buffer.get_low_latency_rdma_size_hint(cap, HIDDEN, RANKS, NUM_EXPERTS)
        native = Buffer(
            dist.group.WORLD,
            num_rdma_bytes=rdma,
            low_latency_mode=True,
            num_qps_per_rank=EXPERTS_PER_RANK,
        )
        for rows, (bf16, ids, weights) in prepared.items():
            reply = torch.ones(
                (EXPERTS_PER_RANK, RANKS * cap, HIDDEN),
                dtype=torch.bfloat16,
                device=device,
            )
            output = torch.empty_like(bf16)
            ids = ids.to(torch.int64)

            def native_step():
                _, _, handle, _, hook = native.low_latency_dispatch(
                    bf16,
                    ids,
                    cap,
                    NUM_EXPERTS,
                    use_fp8=True,
                    round_scale=False,
                    return_recv_hook=True,
                )
                hook()
                out, _, hook = native.low_latency_combine(
                    reply, ids, weights, handle, out=output, return_recv_hook=True
                )
                hook()
                return out

            results[str(rows)]["native"] = measure(native_step, stream, args.rounds)
        del native_step
        stream.synchronize()
        dist.barrier()
        del native
        dist.barrier()

    comm = FlagCX(
        args.libs / "libflagcx_moe_ll_endpoint.so",
        rank,
        int(os.environ["LOCAL_RANK"]),
        stream,
    )
    try:
        for rows, (bf16, ids, weights) in prepared.items():
            n = rows // RANKS
            workspace = Workspace(comm, n, device, args.libs / "libflagcx_moe_ll.so")
            try:
                validate(comm, workspace, fixtures.get(str(rows)))
                if rank == 0:
                    print(f"changed-input Graph passed for B{rows}", flush=True)
                if args.verify_only:
                    continue
                placement = torch.arange(NUM_EXPERTS, dtype=torch.int32, device=device)
                encoded = torch.empty_like(bf16, dtype=torch.float8_e4m3fn)
                scales = torch.empty(
                    (n, HIDDEN // 128), dtype=torch.float32, device=device
                )

                def dispatch_step():
                    fp8_kernel._run_per_token_group_quant_8bit_kernel(
                        bf16,
                        encoded,
                        scales,
                        128,
                        1e-10,
                        fp8_kernel.fp8_min,
                        fp8_kernel.fp8_max,
                        column_major_scales=False,
                        scale_ue8m0=False,
                        fuse_silu_and_mul=False,
                        masked_m=None,
                        enable_v2=None,
                    )
                    workspace.dispatch(
                        encoded.view(torch.uint8), scales, ids, weights, placement
                    )

                dispatch_step()
                _seed_reply[(RANKS, n * TOP, triton.cdiv(HIDDEN, TILE))](
                    workspace.reply_slots,
                    workspace.replies,
                    n,
                    HIDDEN,
                    TOP,
                    RESPONSE_BYTES,
                    RESPONSE_OFF,
                    TILE,
                    num_warps=4,
                )

                def custom_step():
                    dispatch_step()
                    return workspace.combine(weights)

                results[str(rows)]["flagcx"] = measure(custom_step, stream, args.rounds)
            finally:
                workspace.close()
    finally:
        comm.close()
    if rank == 0:
        print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libs", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", type=int, default=[16, 32, 48, 64])
    parser.add_argument("--rounds", type=int, default=33)
    parser.add_argument("--routes", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.rounds < 2 or any(
        rows <= 0 or rows % RANKS or rows > RANKS * MAX_LOCAL_ROWS
        for rows in args.cases
    ):
        parser.error("expected at least two rounds and 1 to 16 equal rows per rank")
    args.libs = args.libs.resolve()
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.musa.set_device(local)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(seconds=150))
    try:
        hosts = [None] * RANKS
        dist.all_gather_object(hosts, socket.gethostname())
        if len(set(hosts)) != 2 or any(len(set(hosts[i : i + 8])) != 1 for i in (0, 8)):
            raise RuntimeError("expected two contiguous eight-rank MUSA hosts")
        stream = torch.musa.Stream()
        with torch.musa.stream(stream):
            run(args, rank, stream, f"musa:{local}")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
