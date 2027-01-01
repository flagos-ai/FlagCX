#!/usr/bin/env python3
# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Correctness and benchmark of the mHC ring operator of ``contrib/dist_op``.

Ported from the ``main`` of FlagTree ``python/tutorials/tle/12-intra-node-rs-mhc-prenorm-big-ag.py``.
Per token count: the communication-only ring (``ring_d``) against a reference that rounds to
BF16 at every hop, the fused operator against a reference mHC on that d (residual, post, comb,
y and the raw GEMM mix), then the time of both, optionally next to the native pipeline
(``all_reduce`` of the full partial sums, then mHC over all rows on every rank).

Run from the FlagCX root on one node::

    NPROC_PER_NODE=8 bash contrib/dist_op/tests/test_rs_mhc_ag.sh

Env: TOKENS (comma list), ITERS, NCHANNELS, RS_NORM_AG_PLATFORM (auto / ppu / hcu / cuda),
BLOCK_M, NUM_WARPS, and on PPU SPLITS, BLOCK_K, GEMM_STAGES,
MAX_GROUPS; NATIVE_BASELINE=1 also times the unfused pipeline; DIST_OP_DIST_BACKEND (nccl).
"""

import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # <FlagCX>/contrib

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import triton  # noqa: E402

from triton.experimental.tle import language as tle  # noqa: E402

from dist_op import HC, MIX, fused_rs_mhc_prenorm_ag  # noqa: E402
from dist_op.rs_mhc_ag import MhcHcuPlatform, MhcPpuPlatform, detect_mhc_platform  # noqa: E402


def _ref_ring_d(mhc, xs):
    # Each row starts at its owner's successor, rounding to BF16 at every hop.
    W, T, _ = xs.shape
    bm = mhc.tile_config(T)[1] if isinstance(mhc.platform, MhcPpuPlatform) else mhc.block_m
    nchan, grid = mhc.launch_shape(T)
    rows = torch.arange(T, device=xs.device)
    chunk = triton.cdiv(T, W)
    owner = rows // chunk
    channel = (rows % chunk // bm % grid) % nchan
    order = mhc.order[channel].long()
    pos = order.argsort(1)[rows, owner]
    d = xs[order[rows, (pos + 1) % W], rows]
    for s in range(2, W + 1):
        d = (d.float() + xs[order[rows, (pos + s) % W], rows].float()).bfloat16()
    return d


def _ref_mhc(d, residual, post, comb, fn, scale, base, w, eps, repeat):
    new = (post[:, :, None] * d.float()[:, None, :] + torch.einsum("tij,tih->tjh", comb, residual.float())).bfloat16()
    nf = new.float().flatten(1)
    mix = nf @ fn.T
    sq = nf.square().sum(1)
    m = mix * torch.rsqrt(sq / nf.shape[1] + eps)[:, None]
    pre = torch.sigmoid(m[:, :4] * scale[0] + base[:4]) + eps
    post = torch.sigmoid(m[:, 4:8] * scale[1] + base[4:8]) * 2
    cm = (m[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4).softmax(-1) + eps
    for i in range(repeat):
        if i:
            cm = cm / (cm.sum(2, keepdim=True) + eps)
        cm = cm / (cm.sum(1, keepdim=True) + eps)
    z = (pre[:, :, None] * new.float()).sum(1)
    inv = torch.rsqrt(z.square().mean(1, keepdim=True) + eps)
    return new, post, cm, (z.bfloat16().float() * inv * w.float()).bfloat16(), mix, sq


def _time(mhc, fn, iters, reset=None):
    # Match the original benchmark: reset outside the window, then median of per-step rank maxima.
    api = mhc.platform.api
    times = []
    for i in range(5 + iters):
        if reset is not None:
            reset()
        api.synchronize()
        dist.barrier()
        a, b = api.Event(enable_timing=True), api.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        api.synchronize()
        if i >= 5:
            times.append(a.elapsed_time(b) * 1e3)
    times = torch.tensor(times, device=mhc.device)
    dist.all_reduce(times, op=dist.ReduceOp.MAX)
    return statistics.median(times.tolist())


def _run(mhc, T, iters, baseline=False):
    W, H, device = mhc.world_size, mhc.hidden_size, mhc.device
    b, e = mhc.row_range(T)
    eps, repeat = 1e-6, 20
    gx = torch.Generator(device=device).manual_seed(123 + mhc.rank)
    x = torch.randn(T, H, generator=gx, device=device).bfloat16()
    xs = [torch.empty_like(x) for _ in range(W)]
    dist.all_gather(xs, x)
    xs = torch.stack(xs)
    g = torch.Generator(device=device).manual_seed(321)
    residual = torch.randn(T, HC, H, generator=g, device=device).bfloat16()
    post = torch.rand(T, HC, generator=g, device=device) * 2
    comb = torch.rand(T, HC, HC, generator=g, device=device)
    fn = torch.randn(MIX, HC * H, generator=g, device=device) * 1e-2
    scale = torch.tensor([0.5, 0.7, 0.9], device=device)
    base = torch.randn(MIX, generator=g, device=device) * 0.1
    w = (1 + 0.1 * torch.randn(H, generator=g, device=device)).bfloat16()
    state = (residual[b:e], post[b:e], comb[b:e])
    local = [t.clone() for t in state]
    y = torch.empty_like(x)

    def reset():
        for dst, src in zip(local, state):
            dst.copy_(src)

    def fused(dump=None):
        mhc(x, *local, fn, scale, base, w, eps, eps, eps, 2.0, repeat, eps, out=y, dump=dump)

    d = mhc.ring_d(x)
    if T < W:
        fused()
        reset()
    dump = torch.empty((e - b, MIX + 1), device=device, dtype=torch.float32)
    fused(dump)
    ref_d = _ref_ring_d(mhc, xs)
    res, po, cm, ref_y, mix, sq = _ref_mhc(ref_d, residual, post, comb, fn, scale, base, w, eps, repeat)
    bad = [(d != ref_d).any()]
    for actual, expected, atol, rtol in (
        (local[0], res[b:e], 0.02, 0.016), (local[1], po[b:e], 0.01, 0.01),
        (local[2], cm[b:e], 0.01, 0.01), (y, ref_y, 0.02, 0.016),
        (dump[:e - b, :MIX], mix[b:e], 0.02, 0.01), (dump[:e - b, MIX], sq[b:e], 0.01, 1e-4),
    ):
        bad.append((~torch.isclose(actual.float(), expected.float(), atol=atol, rtol=rtol)).any())
    failures = torch.stack(bad + [mhc.err[0] != 0]).int()
    dist.all_reduce(failures, op=dist.ReduceOp.MAX)
    if failures.any():
        raise AssertionError(f"T={T} failed [ring_d, residual, post, comb, y, mix, sq, timeout]: {failures.tolist()}")
    ring_us = _time(mhc, lambda: mhc.ring_d(x, out=d), iters)
    fused_us = _time(mhc, fused, iters, reset)
    native_us = None
    if baseline:
        # Native pipeline: all_reduce the full [T, H] partial sum, then every rank runs
        # mhc_post + pre-norm GEMM + mhc_pre (Sinkhorn) + RMSNorm over all T rows
        # (W times the rows owned by the fused kernel), as in the original un-fused path.
        nat_x = torch.empty_like(x)
        nat_res = torch.empty_like(residual)
        nat_post = torch.empty_like(post)
        nat_comb = torch.empty_like(comb)

        def nat_reset():
            nat_x.copy_(x)
            nat_res.copy_(residual)
            nat_post.copy_(post)
            nat_comb.copy_(comb)

        def native():
            dist.all_reduce(nat_x)
            _ref_mhc(nat_x, nat_res, nat_post, nat_comb, fn, scale, base, w, eps, repeat)

        native_us = _time(mhc, native, iters, nat_reset)
    dist.all_reduce(mhc.err)
    if mhc.errors():
        raise RuntimeError(f"T={T} ring timeouts: {mhc.errors()}")
    if mhc.rank == 0:
        extra = f" native={native_us:.1f} us" if native_us is not None else ""
        if isinstance(mhc.platform, MhcHcuPlatform):
            tile = f"three_stage BM={mhc.block_m} AITER_splits={mhc._projection[1].shape[0]}"
        else:
            tile = f"tile={mhc.tile_config(T)}"
        print(f"T={T} PASS {tile} channels/grid={mhc.launch_shape(T)} "
              f"ring_d={ring_us:.1f} us fused={fused_us:.1f} us{extra}", flush=True)


def main():
    platform = detect_mhc_platform(os.environ.get("RS_NORM_AG_PLATFORM", "auto"))
    if not platform.ring_supported:
        raise NotImplementedError(f"{platform.name}: peer memory access is unavailable")
    if os.environ["WORLD_SIZE"] != os.environ["LOCAL_WORLD_SIZE"]:
        raise ValueError("requires a single node")
    local = int(os.environ["LOCAL_RANK"])
    platform.api.set_device(local)
    device = torch.device(platform.device_type, local)
    tokens = [int(t) for t in os.environ.get("TOKENS", "1,512,1024,2048,4096,8192").split(",")]
    iters = int(os.environ.get("ITERS", "20"))
    if min(tokens) < 1 or iters < 1:
        raise ValueError("TOKENS and ITERS must be positive")

    def env_int(name):
        return int(os.environ[name]) if name in os.environ else None

    if not tle.communication.enabled:
        raise RuntimeError("FlagTree TLE requires an installed FlagCX runtime")
    tle.init_communicator(backend=os.environ.get("DIST_OP_DIST_BACKEND", "nccl"))
    try:
        ppu_options = {}
        if isinstance(platform, MhcPpuPlatform):
            ppu_options = dict(splits=env_int("SPLITS"), block_k=env_int("BLOCK_K"),
                               gemm_stages=env_int("GEMM_STAGES"), max_groups=env_int("MAX_GROUPS"))
        mhc = fused_rs_mhc_prenorm_ag(
            device, max(tokens), platform=platform,
            nchannels=env_int("NCHANNELS"),
            block_m=env_int("BLOCK_M"),
            num_warps=env_int("NUM_WARPS"),
            **ppu_options,
        )
        if mhc.rank == 0:
            detail = ("AITER" if isinstance(platform, MhcHcuPlatform)
                      else f"bk={mhc.block_k} stages={mhc.gemm_stages}")
            print(f"{platform.name} W={mhc.world_size} mode=ring peer=tle "
                  f"{detail} rings={mhc.rings}", flush=True)
        baseline = os.environ.get("NATIVE_BASELINE", "0").lower() in ("1", "true", "yes")
        for T in tokens:
            _run(mhc, T, iters, baseline)
    finally:
        tle.cleanup_communicator()


if __name__ == "__main__":
    main()
