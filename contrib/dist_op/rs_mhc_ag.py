# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4 mHC boundary on rings: RS + mhc_post + pre-norm GEMM + mhc_pre (with
the layer RMSNorm) + AG, for pure TP.

Ported from FlagTree ``python/tutorials/tle/12-intra-node-rs-mhc-prenorm-big-ag.py``;
peer addresses come from the TLE context registered for this operator.

Replaces ``x = all_reduce(x); res = mhc_post(x, res, post, comb);
post, comb, y = mhc_pre(res, fn, ..., norm_weight=w)``. Rank r owns rows
[r * chunk, min(T, (r + 1) * chunk)), chunk = ceil(T / W): the four residual streams and
post / comb of those rows stay on it (updated in place), only BF16 y [T, H] is gathered.
DeepSeek-V4 attention indexer/compressors and the MoE router consume the original BF16 y.
W8A8 consumers quantize their inputs downstream.

Ring protocol, slots and flags are the ones of ``rs_norm_ag``; only the row mapping
and the owner step differ. RS/AG use BM-row stripes. On PPU 810E, SPLITS neighboring
pids exchange local post and prenorm results in a cooperative grid. On HCU BW1101,
stream order separates RS + post, AITER split-K projection + square sum, and
mHC pre + RMSNorm + AG. The AITER block selector sets the projection split count.
Owner, per tile:
  A  d = bf16(slot + x); read the 4 old streams, new_j = post_j d + sum_i comb[i, j] res_i,
     write the 4 new streams back
  G  mix[BM, 24] = new[BM, 4H] @ fn^T (tf32/ieee dot), sq = sum(new^2)
  B  pre / post / comb from mix (sigmoid + Sinkhorn), post / comb written back
  C  z = sum_i pre_i new_i (fp32), inv = rsqrt(mean(z^2) + eps),
     y = bf16(bf16(z) * inv * w) -> my out rows + successor's AG slot
mode "d" stops after d (owner writes d instead of y): the ring alone, for tests / bench.

Run from the FlagCX root on one node:
    NPROC_PER_NODE=8 bash contrib/dist_op/tests/test_rs_mhc_ag.sh
TOKENS, ITERS, NCHANNELS and RS_NORM_AG_PLATFORM override the defaults. HCU requires H=4096
and AITER TileLang.
"""

from typing import Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from ._device_ops import _remote_data, _signal, _wait
from ._ring import _RingWorkspace
from .platform import (
    HcuPlatform,
    KunlunPlatform,
    MetaxPlatform,
    MthreadsPlatform,
    Platform,
    PpuPlatform,
    detect_platform,
    phys_ids,
    ppu810e_8gpu_rings,
)

__all__ = ["MhcPpuPlatform", "MhcHcuPlatform", "detect_mhc_platform", "fused_rs_mhc_prenorm_ag", "pad_fn"]

HC = 4
MIX = HC * (2 + HC)  # 24
MIX_PAD = 32
SPLIT_WARPS = 4  # warps of a split-K owner program, see launch_shape
# fn rows in the padded GEMM: comb (16) first, then pre (4) and post (4), then 8 zeros, so
# the [BM, 32] result splits into two [BM, 4, 4] halves
_FN_ORDER = list(range(2 * HC, MIX)) + list(range(2 * HC))


@triton.jit
def _post_row(slot, x, res, post, comb, lr, H: tl.constexpr, BLOCK: tl.constexpr):
    for start in tl.static_range(0, H, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        partial = tl.load(slot + cols, cache_modifier=".cg").to(tl.float32)
        d = (partial + tl.load(x + cols).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        # All four old streams must be read before updating any of them in place.
        r0 = tl.load(res + cols).to(tl.float32)
        r1 = tl.load(res + H + cols).to(tl.float32)
        r2 = tl.load(res + 2 * H + cols).to(tl.float32)
        r3 = tl.load(res + 3 * H + cols).to(tl.float32)
        for j in tl.static_range(4):
            coeff = comb + lr * 16 + j
            value = tl.load(post + lr * 4 + j) * d
            value += tl.load(coeff) * r0
            value += tl.load(coeff + 4) * r1
            value += tl.load(coeff + 8) * r2
            value += tl.load(coeff + 12) * r3
            tl.store(res + j * H + cols, value.to(tl.bfloat16))


@triton.jit
def _y_row(res, weight, out, ag, pre, norm_eps, H: tl.constexpr, BLOCK_H: tl.constexpr):
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    z = tl.zeros((BLOCK_H,), tl.float32)
    for i in tl.static_range(4):
        stream = tl.load(res + i * H + cols, mask=mask, other=0.0, cache_modifier=".cg")
        z += tl.load(pre + i) * stream.to(tl.float32)
    inv = tl.rsqrt(tl.sum(z * z, 0) / H + norm_eps)
    w = tl.load(weight + cols, mask=mask, other=0.0).to(tl.float32)
    y = (z.to(tl.bfloat16).to(tl.float32) * inv * w).to(tl.bfloat16)
    tl.store(out + cols, y, mask=mask)
    tl.store(ag + cols, y, mask=mask)


@triton.jit
def _sinkhorn(cm, eps, REPEAT: tl.constexpr):
    # cm [BM, 4, 4]: softmax over k, + eps, column norm, then REPEAT - 1 row / column rounds
    cm = tl.exp(cm - tl.max(cm, 2)[:, :, None])
    cm = cm / tl.sum(cm, 2)[:, :, None] + eps
    cm = cm / (tl.sum(cm, 1)[:, None, :] + eps)
    for _ in tl.static_range(REPEAT - 1):
        cm = cm / (tl.sum(cm, 2)[:, :, None] + eps)
        cm = cm / (tl.sum(cm, 1)[:, None, :] + eps)
    return cm


@triton.jit
def _ring_peers(dist_ctx: tl.constexpr, order_ptr, pos_ptr, nchan, flag_off, parity, WORLD: tl.constexpr):
    pid = tl.program_id(0)
    c = pid % nchan
    p = tl.load(pos_ptr + c)
    ring = order_ptr + c * WORLD
    rank = tle.shard_id(axis="device", device_dptr=dist_ctx)
    succ = tl.load(ring + (p + 1) % WORLD)
    my_flag = tle.remote(dist_ctx, shard_id=rank, space="device", dtype=tl.int32, offset=flag_off + pid)
    succ_flag = tle.remote(dist_ctx, shard_id=succ, space="device", dtype=tl.int32, offset=flag_off + pid)
    mine = _remote_data(dist_ctx, rank, tl.bfloat16) + parity
    nxt = _remote_data(dist_ctx, succ, tl.bfloat16) + parity
    return rank, ring, p, my_flag, succ_flag, mine, nxt


@triton.jit
def _ring_rs(x, mine, nxt, my_flag, succ_flag, ring, p, err_ptr, num_tokens, chunk, slot,
             fbase, max_spin, WORLD: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    k = tl.load(ring + (p + WORLD - 1) % WORLD)
    b = tl.minimum(k * chunk, num_tokens)
    n = tl.minimum((k + 1) * chunk, num_tokens) - b
    for tile in range(pid, tl.cdiv(n, BM), G):
        for lr in range(tile * BM, tl.minimum((tile + 1) * BM, n)):
            src = x + (b + lr).to(tl.int64) * H
            dst = nxt + lr.to(tl.int64) * H
            for start in tl.static_range(0, H, BLOCK):
                tl.store(dst + start + cols, tl.load(src + start + cols))
    _signal(succ_flag, fbase + 1)

    ok = tl.full((), True, tl.int1)
    for s in range(1, WORLD - 1):
        if ok:
            ok = _wait(my_flag, fbase + s, err_ptr, max_spin)
            if ok:
                k = tl.load(ring + (p + 2 * WORLD - s - 1) % WORLD)
                b = tl.minimum(k * chunk, num_tokens)
                n = tl.minimum((k + 1) * chunk, num_tokens) - b
                for tile in range(pid, tl.cdiv(n, BM), G):
                    for lr in range(tile * BM, tl.minimum((tile + 1) * BM, n)):
                        row = lr.to(tl.int64) * H
                        src = mine + (s - 1) * slot + row
                        dst = nxt + s * slot + row
                        xp = x + (b + lr).to(tl.int64) * H
                        for start in tl.static_range(0, H, BLOCK):
                            partial = tl.load(src + start + cols, cache_modifier=".cg").to(tl.float32)
                            acc = partial + tl.load(xp + start + cols).to(tl.float32)
                            tl.store(dst + start + cols, acc.to(tl.bfloat16))
                _signal(succ_flag, fbase + s + 1)
    if ok:
        ok = _wait(my_flag, fbase + WORLD - 1, err_ptr, max_spin)
    return ok


@triton.jit
def _emit_sum(slot, x, out, ag, H: tl.constexpr, BLOCK: tl.constexpr):
    for start in tl.static_range(0, H, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        partial = tl.load(slot + cols, cache_modifier=".cg").to(tl.float32)
        d = (partial + tl.load(x + cols).to(tl.float32)).to(tl.bfloat16)
        tl.store(out + cols, d)
        tl.store(ag + cols, d)


@triton.jit
def _ring_ag(out, mine, nxt, my_flag, succ_flag, ring, p, err_ptr, num_tokens, chunk, slot,
             fbase, max_spin, WORLD: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    _signal(succ_flag, fbase + WORLD)
    ok = tl.full((), True, tl.int1)
    for t in range(1, WORLD):
        if ok:
            ok = _wait(my_flag, fbase + WORLD - 1 + t, err_ptr, max_spin)
            if ok:
                k = tl.load(ring + (p + WORLD - t) % WORLD)
                b = tl.minimum(k * chunk, num_tokens)
                n = tl.minimum((k + 1) * chunk, num_tokens) - b
                for tile in range(pid, tl.cdiv(n, BM), G):
                    for lr in range(tile * BM, tl.minimum((tile + 1) * BM, n)):
                        row = lr.to(tl.int64) * H
                        src = mine + (WORLD - 2 + t) * slot + row
                        dst = out + (b + lr).to(tl.int64) * H
                        for start in tl.static_range(0, H, BLOCK):
                            v = tl.load(src + start + cols, cache_modifier=".cg")
                            tl.store(dst + start + cols, v)
                            if t < WORLD - 1:
                                tl.store(nxt + (WORLD - 1 + t) * slot + row + start + cols, v)
                if t < WORLD - 1:
                    _signal(succ_flag, fbase + WORLD + t)


_KERNEL_DO_NOT_SPECIALIZE = [
    "num_tokens", "chunk", "slot_elems",
    "par_off", "flag_off", "nchan", "rms_eps", "pre_eps", "sk_eps", "post_mult",
    "norm_eps", "fbase", "max_spin",
]


@triton.jit
def _group_ready(flags, tile, err_ptr, SPLITS: tl.constexpr):
    # Single arrival counter per tile (monotonic, wraps cleanly for power-of-2 SPLITS).
    # Release all threads' writes before counting arrival; spin on one counter instead of
    # polling SPLITS separate slots (which triggers SPLITS full L1 wbinv on 810E).
    f = flags + tile
    tl.debug_barrier()
    old = tl.atomic_add(f, 1, sem="acq_rel", scope="gpu")
    goal = (old & (-SPLITS)) + SPLITS
    seen = old + 1
    # A sibling may have exited after a failed peer wait; only check err_ptr while spinning.
    active = tl.full((), True, tl.int1)
    while active & ((seen - goal) < 0):
        seen = tl.atomic_cas(f, -1, -1, sem="acquire", scope="gpu")
        if (seen - goal) < 0:
            active = tl.atomic_cas(err_ptr, 0, 0, sem="acquire", scope="gpu") == 0
    tl.debug_barrier()
    return (seen - goal) >= 0


@triton.jit(do_not_specialize=_KERNEL_DO_NOT_SPECIALIZE)
def rs_mhc_ag_ring_kernel(
    x_ptr, res_ptr, w_ptr, out_ptr,
    post_ptr,  # [Tl, 4] fp32, in / out
    comb_ptr,  # [Tl, 4, 4] fp32, in / out
    fn_ptr,  # [32, 4H] fp32, rows in _FN_ORDER then zeros
    scale_ptr,  # [3] fp32
    base_ptr,  # [24] fp32
    dump_ptr,  # [Tl, 25] fp32: raw mix (24) and sq, when DUMP
    pre_ptr,  # [max_chunk, 4] fp32 scratch for Step B -> Step C scalar loads
    partial, post_ready, mix_ready,
    dist_ctx: tl.constexpr,
    order_ptr,  # int32 [C, W], ring of every channel
    pos_ptr,  # int32 [C], my position in every ring
    err_ptr,  # int32 [1], wait timeouts
    num_tokens,
    chunk,
    slot_elems,
    par_off,  # BF16 element offset of this call's slot set
    flag_off,  # int32 offset of the flags in the workspace
    nchan,
    rms_eps,
    pre_eps,
    sk_eps,
    post_mult,
    norm_eps,
    fbase,  # flag value at the start of this call (int32, wraps)
    max_spin,
    WORLD: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    REPEAT: tl.constexpr,
    D_ONLY: tl.constexpr,
    DUMP: tl.constexpr,
    SPLITS: tl.constexpr,
    GEMM_STAGES: tl.constexpr,
    DOT_PRECISION: tl.constexpr = "tf32",
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    slot = slot_elems.to(tl.int64)
    rank, ring, p, my_flag, succ_flag, mine, nxt = _ring_peers(
        dist_ctx, order_ptr, pos_ptr, nchan, flag_off, par_off, WORLD)
    if not _ring_rs(x_ptr, mine, nxt, my_flag, succ_flag, ring, p, err_ptr, num_tokens, chunk, slot,
                    fbase, max_spin, WORLD, H, BLOCK, BM):
        return
    mb = tl.minimum(rank * chunk, num_tokens)
    mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
    last = mine + (WORLD - 2) * slot
    ag = nxt + (WORLD - 1) * slot
    rr = tl.arange(0, BM)
    i4 = tl.arange(0, 4)
    col = tl.arange(0, 32)
    orig = tl.where(col < 16, col + 8, tl.where(col < 24, col - 16, 0))  # mix column of col
    GM: tl.constexpr = BM * SPLITS
    split = pid % SPLITS
    group_ok = tl.full((), True, tl.int1)
    for tile in range(pid // SPLITS, tl.cdiv(mn, GM), G // SPLITS):
        r0 = tile * GM + split * BM
        r1 = tl.minimum(r0 + BM, mn)
        if D_ONLY:
            for lr in range(r0, r1):
                g = (mb + lr).to(tl.int64) * H
                row = lr.to(tl.int64) * H
                _emit_sum(last + row, x_ptr + g, out_ptr + g, ag + row, H, BLOCK)
        else:
            for lr in range(r0, r1):
                row = lr.to(tl.int64) * H
                xp = x_ptr + (mb + lr).to(tl.int64) * H
                _post_row(last + row, xp, res_ptr + 4 * row, post_ptr, comb_ptr, lr, H, BLOCK)
            if SPLITS > 1:
                post_ok = _group_ready(post_ready, tile, err_ptr, SPLITS)
            else:
                post_ok = tl.full((), True, tl.int1)
                tl.debug_barrier()

            # G: pre-norm GEMM of the tile, rows r0 + rr
            rows = r0 + rr
            rmask = rows < r1
            grows = tile * GM + tl.arange(0, GM)
            part_mix = tl.full((GM, 32), 0, tl.float32)
            part_sq = tl.full((GM,), 0, tl.float32)
            for k0 in tl.range(0, 4 * H // SPLITS, BK, num_stages=GEMM_STAGES):
                ks = split * (4 * H // SPLITS) + k0 + tl.arange(0, BK)
                a = tl.load(
                    res_ptr + grows[:, None].to(tl.int64) * (4 * H) + ks[None, :],
                    mask=(grows[:, None] < mn) & post_ok, other=0.0, cache_modifier=".cg",
                ).to(tl.float32)
                w = tl.load(fn_ptr + col[None, :] * (4 * H) + ks[:, None])
                part_mix += tl.dot(a, w, input_precision=DOT_PRECISION)
                part_sq += tl.sum(a * a, 1)
            if SPLITS > 1:
                storage = partial + tile.to(tl.int64) * SPLITS * GM * 32
                dst = storage + split * GM * 32 + tl.arange(0, GM) * 32
                packed = tl.where(col[None, :] == 24, part_sq[:, None], part_mix)
                tl.store(dst[:, None] + col[None, :], packed)
                mix_ok = _group_ready(mix_ready, tile, err_ptr, SPLITS)
                tile_ok = post_ok & mix_ok
                group_ok = group_ok & tile_ok
                rmask = rmask & tile_ok
                r1 = tl.where(tile_ok, r1, r0)
                acc = tl.full((BM, 32), 0, tl.float32)
                for j in range(SPLITS):
                    src = storage + j * GM * 32 + (split * BM + rr) * 32
                    acc += tl.load(src[:, None] + col[None, :], mask=rmask[:, None], other=0.0, cache_modifier=".cg")
                sq = tl.sum(tl.where(col[None, :] == 24, acc, 0.0), 1)
            else:
                acc = part_mix
                sq = part_sq
            if DUMP:
                tl.store(dump_ptr + rows[:, None] * 25 + orig[None, :], acc,
                             mask=rmask[:, None] & (col[None, :] < 24))
                tl.store(dump_ptr + rows * 25 + 24, sq, mask=rmask)

            # B: coefficients
            s0 = tl.load(scale_ptr)
            s1 = tl.load(scale_ptr + 1)
            s2 = tl.load(scale_ptr + 2)
            scl = tl.where(orig < 4, s0, tl.where(orig < 8, s1, s2))
            bse = tl.load(base_ptr + orig, mask=col < 24, other=0.0)
            rms = tl.rsqrt(sq / (4 * H) + rms_eps)
            m = (acc * rms[:, None]) * scl[None, :] + bse[None, :]
            cm, pp = tl.split(tl.permute(tl.reshape(m, (BM, 2, 16)), (0, 2, 1)))
            cm = _sinkhorn(tl.reshape(cm, (BM, 4, 4)), sk_eps, REPEAT)
            pp = tl.reshape(pp, (BM, 4, 4))  # [:, 0, :] pre, [:, 1, :] post
            pre = tl.sigmoid(tl.sum(tl.where(i4[None, :, None] == 0, pp, 0.0), 1)) + pre_eps
            post = tl.sigmoid(tl.sum(tl.where(i4[None, :, None] == 1, pp, 0.0), 1)) * post_mult
            tl.store(post_ptr + rows[:, None] * 4 + i4[None, :], post, mask=rmask[:, None])
            cidx = rows[:, None, None] * 16 + i4[None, :, None] * 4 + i4[None, None, :]
            tl.store(comb_ptr + cidx, cm, mask=rmask[:, None, None])
            tl.store(pre_ptr + rows[:, None] * 4 + i4[None, :], pre, mask=rmask[:, None])
            tl.debug_barrier()

            # C: weighted sum + RMSNorm, y -> my out rows and the successor's AG slot
            for lr in range(r0, r1):
                row = lr.to(tl.int64) * H
                out_row = out_ptr + (mb + lr).to(tl.int64) * H
                _y_row(res_ptr + row * 4, w_ptr, out_row, ag + row, pre_ptr + lr * 4, norm_eps, H, BLOCK_H)
    if not group_ok:
        return
    _ring_ag(out_ptr, mine, nxt, my_flag, succ_flag, ring, p, err_ptr, num_tokens, chunk, slot,
             fbase, max_spin, WORLD, H, BLOCK, BM)


@triton.jit(do_not_specialize=["num_tokens", "chunk", "slot_elems", "flag_off", "nchan", "fbase", "max_spin"])
def rs_mhc_post_ring_kernel(
    x_ptr, res_ptr, post_ptr, comb_ptr, dist_ctx: tl.constexpr, order_ptr, pos_ptr, err_ptr,
    num_tokens, chunk, slot_elems, flag_off, nchan, fbase, max_spin,
    WORLD: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr, BM: tl.constexpr, D_ONLY: tl.constexpr = False,
):
    slot = slot_elems.to(tl.int64)
    rank, ring, p, my_flag, succ_flag, mine, nxt = _ring_peers(
        dist_ctx, order_ptr, pos_ptr, nchan, flag_off, 0, WORLD)
    if not _ring_rs(x_ptr, mine, nxt, my_flag, succ_flag, ring, p, err_ptr, num_tokens, chunk, slot,
                    fbase, max_spin, WORLD, H, BLOCK, BM):
        return
    mb = tl.minimum(rank * chunk, num_tokens)
    mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
    last = mine + (WORLD - 2) * slot
    for tile in range(tl.program_id(0), tl.cdiv(mn, BM), tl.num_programs(0)):
        for lr in range(tile * BM, tl.minimum((tile + 1) * BM, mn)):
            g = (mb + lr).to(tl.int64) * H
            row = lr.to(tl.int64) * H
            if D_ONLY:
                # Communication-only mode passes the full output instead of a residual shard.
                _emit_sum(last + row, x_ptr + g, res_ptr + g, nxt + (WORLD - 1) * slot + row, H, BLOCK)
            else:
                _post_row(last + row, x_ptr + g, res_ptr + row * 4, post_ptr, comb_ptr, lr, H, BLOCK)
    if D_ONLY:
        _ring_ag(res_ptr, mine, nxt, my_flag, succ_flag, ring, p, err_ptr, num_tokens, chunk, slot,
                 fbase, max_spin, WORLD, H, BLOCK, BM)


@triton.jit(do_not_specialize=[
    "num_tokens", "chunk", "slot_elems", "flag_off", "nchan",
    "rms_eps", "pre_eps", "sk_eps", "post_mult", "norm_eps", "fbase", "max_spin"
])
def mhc_pre_norm_ag_ring_kernel(
    res_ptr, w_ptr, out_ptr, post_ptr, comb_ptr, mix_ptr, sq_ptr, scale_ptr, base_ptr, dump_ptr, pre_ptr,
    dist_ctx: tl.constexpr, order_ptr, pos_ptr, err_ptr, num_tokens, chunk, slot_elems, flag_off, nchan,
    rms_eps, pre_eps, sk_eps, post_mult, norm_eps, fbase, max_spin,
    WORLD: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr, BM: tl.constexpr,
    SPLITS: tl.constexpr, REPEAT: tl.constexpr, DUMP: tl.constexpr,
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    if tl.atomic_cas(err_ptr, 0, 0, sem="acquire", scope="gpu") != 0:
        return
    slot = slot_elems.to(tl.int64)
    rank, ring, p, my_flag, succ_flag, mine, nxt = _ring_peers(
        dist_ctx, order_ptr, pos_ptr, nchan, flag_off, 0, WORLD)
    mb = tl.minimum(rank * chunk, num_tokens)
    mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
    ag = nxt + (WORLD - 1) * slot
    rr = tl.arange(0, BM)
    i4 = tl.arange(0, 4)
    col = tl.arange(0, 32)
    orig = tl.where(col < 16, col + 8, tl.where(col < 24, col - 16, 0))
    for tile in range(pid, tl.cdiv(mn, BM), G):
        r0 = tile * BM
        r1 = tl.minimum(r0 + BM, mn)
        rows = r0 + rr
        rmask = rows < mn
        # AITER stage 0 stores [split, local token, 24] in pre, post, comb order.
        acc = tl.full((BM, 32), 0, tl.float32)
        sq = tl.full((BM,), 0, tl.float32)
        for j in range(SPLITS):
            off = j * mn + rows
            acc += tl.load(mix_ptr + off[:, None] * 24 + orig[None, :],
                           mask=rmask[:, None] & (col[None, :] < 24), other=0.0)
            sq += tl.load(sq_ptr + off, mask=rmask, other=0.0)
        if DUMP:
            tl.store(dump_ptr + rows[:, None] * 25 + orig[None, :], acc,
                     mask=rmask[:, None] & (col[None, :] < 24))
            tl.store(dump_ptr + rows * 25 + 24, sq, mask=rmask)

        # B: sigmoid + Sinkhorn coefficients
        s0 = tl.load(scale_ptr)
        s1 = tl.load(scale_ptr + 1)
        s2 = tl.load(scale_ptr + 2)
        scl = tl.where(orig < 4, s0, tl.where(orig < 8, s1, s2))
        bse = tl.load(base_ptr + orig, mask=col < 24, other=0.0)
        rms = tl.rsqrt(sq / (4 * H) + rms_eps)
        m = (acc * rms[:, None]) * scl[None, :] + bse[None, :]
        cm, pp = tl.split(tl.permute(tl.reshape(m, (BM, 2, 16)), (0, 2, 1)))
        cm = _sinkhorn(tl.reshape(cm, (BM, 4, 4)), sk_eps, REPEAT)
        pp = tl.reshape(pp, (BM, 4, 4))
        pre = tl.sigmoid(tl.sum(tl.where(i4[None, :, None] == 0, pp, 0.0), 1)) + pre_eps
        post = tl.sigmoid(tl.sum(tl.where(i4[None, :, None] == 1, pp, 0.0), 1)) * post_mult
        tl.store(post_ptr + rows[:, None] * 4 + i4[None, :], post, mask=rmask[:, None])
        cidx = rows[:, None, None] * 16 + i4[None, :, None] * 4 + i4[None, None, :]
        tl.store(comb_ptr + cidx, cm, mask=rmask[:, None, None])
        tl.store(pre_ptr + rows[:, None] * 4 + i4[None, :], pre, mask=rmask[:, None])
        tl.debug_barrier()

        # C: weighted sum + RMSNorm, written to local out and successor AG slot
        for lr in range(r0, r1):
            row = lr.to(tl.int64) * H
            out_row = out_ptr + (mb + lr).to(tl.int64) * H
            _y_row(res_ptr + row * 4, w_ptr, out_row, ag + row, pre_ptr + lr * 4, norm_eps, H, H)
    _ring_ag(out_ptr, mine, nxt, my_flag, succ_flag, ring, p, err_ptr, num_tokens, chunk, slot,
             fbase, max_spin, WORLD, H, BLOCK, BM)


# ---- host side ----


class _MhcBase:
    """Channel policy for mHC rings."""

    def default_nchannels(self, rings) -> int:
        nr = len(rings) if rings else 1
        return max(nr, (28 // nr) * nr)


class MhcCudaPlatform(_MhcBase, Platform):
    """Placeholder: the CUDA fused kernel is not implemented yet."""


class MhcPpuPlatform(_MhcBase, PpuPlatform):
    """PPU 810E: one kernel with split-K owner groups."""

    warp_size = 32
    dot_precision = "tf32"
    default_block_k = 32
    default_gemm_stages = 4

    def default_tile_config(self, H, block_m, splits, num_warps, max_groups):
        nv = H // 8
        splits = (16 if block_m is None and H == 4096 else 1) if splits is None else splits
        block_m = block_m or (8 if splits > 1 else 16)
        default_warps = SPLIT_WARPS if splits > 1 else max(1, min(1024, nv & -nv) // self.warp_size)
        num_warps = default_warps if num_warps is None else num_warps
        max_groups = 4 if max_groups is None else max_groups
        return splits, block_m, num_warps, max_groups

    def validate_tile(self, H, splits, block_m, block_k, num_warps):
        nv = H // 8
        v = num_warps * self.warp_size
        if num_warps < 1 or num_warps & (num_warps - 1) or v > 1024 or nv % v:
            raise ValueError(f"num_warps={num_warps} (warp_size={self.warp_size}) does not tile H={H}")
        if (splits < 1 or splits & (splits - 1) or block_m < 1 or block_m & (block_m - 1)
                or block_k < 16 or block_k & (block_k - 1)
                or 4 * H % (splits * block_k) or splits * block_m < 16):
            raise ValueError(f"invalid owner tile splits={splits} bm={block_m} bk={block_k}")

    def launch_shape(self, comm, num_tokens) -> Tuple[int, int]:
        chunk = (num_tokens + comm.world_size - 1) // comm.world_size
        splits, block_m, _, max_groups = self.tile_config(comm, num_tokens)
        if splits > 1:
            groups = min(
                max_groups, comm.max_programs // splits,
                max(1, triton.cdiv(chunk, block_m * splits)),
            )
            if not groups:
                raise RuntimeError(f"split-K needs at least {splits} resident blocks")
            grid = groups * splits
            return min(grid, comm.nchannels), grid
        tiles = triton.cdiv(chunk, block_m)
        nchan = max(1, min(comm.nchannels, tiles))
        per_chan = max(1, min(comm.max_programs // nchan, triton.cdiv(tiles, nchan)))
        return nchan, nchan * per_chan

    def default_rings(self, world):
        if world == 8 and "810E" in self.api.get_device_name():
            phys = phys_ids(world)
            if set(phys) == set(range(8)):
                return ppu810e_8gpu_rings(phys), "ppu810e_8gpu"
        return super().default_rings(world)

    def is_auto_tile(self, H, block_m, splits, num_warps, max_groups) -> bool:
        return (
            H == 4096 and block_m is None and splits is None
            and num_warps is None and max_groups is None
        )

    def ready_plan(self, max_chunk, auto_tile, splits, block_m):
        if not auto_tile:
            tiles = triton.cdiv(max_chunk, block_m * splits)
            part_elems = tiles * splits * (block_m * splits) * MIX_PAD if splits > 1 else 1
            return part_elems, ((splits, block_m * splits),)
        # Auto tiers: (splits, bm, warps) in {(16,2,8), (16,4,8), (16,8,8), (16,8,4), (8,16,4)}.
        max_part = max(
            triton.cdiv(max_chunk, sp * bm) * sp * (sp * bm) * MIX_PAD
            for sp, bm in ((16, 2), (16, 4), (16, 8), (8, 16))
        )
        return max_part, ((16, 32), (8, 128))

    def tile_config(self, comm, num_tokens) -> Tuple[int, int, int, int]:
        """5 measured 810E tiers in auto mode (H=4096, no explicit tile overrides):
          chunk <=  64 : (16,  2, 8, 2)  GM= 32, grid<=32 (8-warp low-latency small-T)
          chunk <= 128 : (16,  4, 8, 2)  GM= 64, grid<=32
          chunk <= 256 : (16,  8, 8, 2)  GM=128, grid<=32
          chunk <= 896 : (16,  8, 4, 4)  GM=128, grid<=64 (4-warp full-SM mid/large-T)
          chunk >  896 : ( 8, 16, 4, 8)  GM=128, grid<=64 (half split-K barriers & partial traffic)
        """
        if not comm._auto_tile or comm.max_programs < 16:
            return comm.splits, comm.block_m, comm.num_warps, comm.max_groups
        chunk = (num_tokens + comm.world_size - 1) // comm.world_size
        if chunk <= 64:
            return 16, 2, 8, 2
        if chunk <= 128:
            return 16, 4, 8, 2
        if chunk <= 256:
            return 16, 8, 8, 2
        if chunk <= 896:
            return 16, 8, 4, 4
        return 8, 16, 4, 8


class MhcHcuPlatform(_MhcBase, HcuPlatform):
    """Hygon BW1101 (gfx938, 64 CUs, wave64) specialization."""

    warp_size = 64

    def default_nchannels(self, rings) -> int:
        nr = len(rings) if rings else 1
        return max(nr, (64 // nr) * nr)

    def tile_config(self, comm, num_tokens) -> Tuple[int, int, int, int]:
        # One CTA per communication stripe, independent of AITER's K partitioning.
        return 1, comm.block_m, comm.num_warps, comm.max_programs

    def launch_shape(self, comm, num_tokens) -> Tuple[int, int]:
        tiles = triton.cdiv(triton.cdiv(num_tokens, comm.world_size), comm.block_m)
        grid = min(comm.max_programs, max(1, tiles))
        return min(grid, comm.nchannels), grid


class MhcMetaxPlatform(_MhcBase, MetaxPlatform):
    pass


class MhcKunlunPlatform(_MhcBase, KunlunPlatform):
    pass


class MhcMthreadsPlatform(_MhcBase, MthreadsPlatform):
    pass


_MHC_PLATFORMS = {cls.name: cls for cls in (MhcCudaPlatform, MhcPpuPlatform, MhcHcuPlatform, MhcMetaxPlatform,
                                            MhcKunlunPlatform, MhcMthreadsPlatform)}


def detect_mhc_platform(name="auto"):
    if name == "auto":
        name = detect_platform().name
    if name not in _MHC_PLATFORMS:
        raise ValueError(f"unknown platform {name!r}, choose from {tuple(_MHC_PLATFORMS)}")
    return _MHC_PLATFORMS[name]()


def pad_fn(fn: torch.Tensor) -> torch.Tensor:
    """[24, 4H] fp32 -> [32, 4H] in the kernel's row order (comb, pre, post, zeros)."""
    out = torch.zeros(MIX_PAD, fn.shape[1], dtype=torch.float32, device=fn.device)
    out[:MIX] = fn[_FN_ORDER]
    return out


class fused_rs_mhc_prenorm_ag(_RingWorkspace):
    """mHC on the single-node TLE world, with independent ring slots and epochs."""

    def __init__(
        self,
        device: torch.device,
        max_tokens: int,
        hidden_size: int = 4096,
        hc_mult: int = HC,
        rings: Optional[Sequence[Sequence[int]]] = None,
        nchannels: Optional[int] = None,
        max_spin: int = 1 << 22,
        block_m: Optional[int] = None,
        block_k: Optional[int] = None,
        gemm_stages: Optional[int] = None,
        max_groups: Optional[int] = None,
        num_warps: Optional[int] = None,
        splits: Optional[int] = None,
        platform="auto",
        check_errors: bool = False,
    ):
        H, W = hidden_size, dist.get_world_size()
        nv = H // 8
        if hc_mult != HC or H < 256 or H % 256:
            raise ValueError(f"needs hc_mult 4 and H % 256 == 0, got {hc_mult} {H}")
        if isinstance(platform, _MhcBase):
            self.platform = platform
        elif isinstance(platform, Platform):
            self.platform = detect_mhc_platform(platform.name)
        else:
            self.platform = detect_mhc_platform(platform)
        if not self.platform.ring_supported:
            raise NotImplementedError(f"{self.platform.name}: peer memory access is unavailable")
        device = torch.device(device) if not isinstance(device, int) else torch.device(
            self.platform.device_type, device)
        if device.index is None:
            device = torch.device(self.platform.device_type, self.platform.api.current_device())
        self.hidden_size = H
        self.max_tokens = max_tokens
        if isinstance(self.platform, MhcHcuPlatform):
            if any(v is not None for v in (block_k, gemm_stages, splits, max_groups)):
                raise ValueError("block_k, gemm_stages, splits and max_groups are PPU-only; AITER selects HCU splits")
            if H != 4096:
                raise ValueError("HCU mHC requires H=4096 for the AITER projection")
            self.block_m = 16 if block_m is None else block_m
            self.num_warps = 4 if num_warps is None else num_warps
            if self.block_m < 1 or self.block_m & (self.block_m - 1):
                raise ValueError("block_m must be a positive power of two")
            v = self.num_warps * self.platform.warp_size
            if v < 1 or nv % v:
                raise ValueError(f"num_warps={self.num_warps} does not tile H={H}")
            self.rs_post = self.platform.kernel(rs_mhc_post_ring_kernel)
            self.norm_ag = self.platform.kernel(mhc_pre_norm_ag_ring_kernel)
            self._projection = None
        elif isinstance(self.platform, MhcPpuPlatform):
            self.kernel = self.platform.kernel(rs_mhc_ag_ring_kernel)
            self.block_k = self.platform.default_block_k if block_k is None else block_k
            self.gemm_stages = self.platform.default_gemm_stages if gemm_stages is None else gemm_stages
            if self.gemm_stages < 1:
                raise ValueError("gemm_stages must be positive")
            self._auto_tile = self.platform.is_auto_tile(H, block_m, splits, num_warps, max_groups)
            self.splits, self.block_m, self.num_warps, self.max_groups = self.platform.default_tile_config(
                H, block_m, splits, num_warps, max_groups
            )
            if self.max_groups < 1:
                raise ValueError("max_groups must be positive")
            self.platform.validate_tile(H, self.splits, self.block_m, self.block_k, self.num_warps)
        else:
            raise NotImplementedError(f"{self.platform.name}: fused rs+mhc+ag kernel is not implemented")
        if rings is None:
            with self.platform.api.device(device):
                rings, _ = self.platform.default_rings(W)
        self.slot_elems = (max_tokens + W - 1) // W * H
        # With full RS then AG, completing either phase implies every peer entered it
        # and consumed the previous phase. Keep RS and AG slots disjoint.
        if nchannels is None:
            nchannels = self.platform.default_nchannels(rings)
        # The PPU kernel alternates two slot sets from one call to the next; the HCU
        # kernels, with the AITER projection between RS and AG, need one.
        ppu = isinstance(self.platform, MhcPpuPlatform)
        super().__init__(
            self.slot_elems * 2,
            platform=self.platform,
            rings=rings,
            nchannels=nchannels,
            max_spin=max_spin,
            mode="ring",
            device=device,
            parities=2 if ppu else 1,
            check_errors=check_errors,
        )
        max_chunk = self.slot_elems // H
        self.pre_buf = torch.empty((max_chunk, HC), dtype=torch.float32, device=self.device)
        if ppu:
            max_part, ready_specs = self.platform.ready_plan(
                max_chunk, self._auto_tile, self.splits, self.block_m
            )
            self.partial = torch.empty(max_part, dtype=torch.float32, device=self.device)
            self._ready_by_splits = {}
            for sp, min_gm in ready_specs:
                ntiles = max(1, triton.cdiv(max_chunk, min_gm))
                self._ready_by_splits[sp] = (
                    torch.zeros(ntiles, dtype=torch.int32, device=self.device),
                    torch.zeros(ntiles, dtype=torch.int32, device=self.device),
                )
            self._fn_cache = {}

    def tile_config(self, num_tokens: int) -> Tuple[int, int, int, int]:
        """(splits, block_m, num_warps, max_groups) selected for ``num_tokens``."""
        return self.platform.tile_config(self, num_tokens)

    def launch_shape(self, num_tokens: int) -> Tuple[int, int]:
        """(channels, programs) of a call; the same on every rank."""
        return self.platform.launch_shape(self, num_tokens)

    def invalidate_fn_cache(self) -> None:
        """Clear the padded ``fn`` cache.

        Weights created under ``torch.inference_mode()`` do not track ``_version`` and are
        cached by tensor identity to avoid repacking on every inference call. Call this method
        after mutating an inference-mode ``fn`` tensor in place.
        """
        if hasattr(self, "_fn_cache"):
            self._fn_cache.clear()

    def _fn(self, fn: torch.Tensor) -> torch.Tensor:
        # Keep the source alive so allocator reuse across token sizes cannot hit a stale pad.
        # Inference tensors have no _version; cache by (tensor, data_ptr) under the explicit
        # invalidate_fn_cache() contract so inference hot paths avoid repacking every call.
        key = (fn, fn.data_ptr()) if torch.is_inference(fn) else (fn, fn._version)
        if key not in self._fn_cache:
            self._fn_cache = {key: pad_fn(fn)}
        return self._fn_cache[key]

    def _prepare_three_stage(self, rows):
        if self._projection is not None and self._projection[1].shape[1] == rows:
            return self._projection
        from aiter.ops.tilelang.mhc.pre_big_fuse import get_block_info
        from aiter.ops.tilelang.mhc.pre_norm_fn_splitk_kernel import mhc_pre_gemm_sqrsum_splitk_kernel

        block = get_block_info(triton.cdiv(rows, 32) * 32, 16384, self.max_programs)
        splits = block.n_splits_pre
        gemm, _ = mhc_pre_gemm_sqrsum_splitk_kernel(
            24, 16384, split_k=splits, token_block=block.token_block,
            hidden_block=block.hidden_block, round_fn_to_tf32=True,
        )
        mix = torch.empty((splits, rows, MIX), device=self.device, dtype=torch.float32)
        sq = torch.empty((splits, rows), device=self.device, dtype=torch.float32)
        self._projection = gemm, mix, sq
        return self._projection

    def _launch_three_stage(
        self, x, out, res, post, comb, fn, scale, base, w, dump, eps, repeat, *, dump_on, check_errors=None
    ):
        T, H = x.shape
        if any(t.data_ptr() % 16 for t in (x, res, w, out)):
            raise ValueError("x, residual, weight and output require 16-byte alignment")
        with self.platform.api.device(x.device):
            if self.platform.api.is_current_stream_capturing():
                raise RuntimeError("Ring signals require eager execution")
            b, e = self.row_range(T)
            rows = e - b
            gemm, mix, sq = self._prepare_three_stage(max(1, rows))
            grid, ring_args, tile, fbase = self._hcu_launch_args(T)
            # Coordinate cold compilation of AITER TileLang + both Triton stages once per
            # rank-uniform shape/config key before launching rs_post so no rank compiles between
            # stages while peers spin.
            chunk = triton.cdiv(T, self.world_size)
            rem = T - (T // chunk) * chunk
            row_buckets = (triton.cdiv(chunk, 32), triton.cdiv(max(1, rem), 32))
            rs_key = ("mhc_hcu_rs_post", self.world_size, H, self.block_m, self.num_warps)
            ag_key = ("mhc_hcu_norm_ag", self.world_size, H, self.block_m, self.num_warps,
                      row_buckets, repeat, dump_on)
            need_barrier = (rs_key not in self._warmed) or (ag_key not in self._warmed)
            if rs_key not in self._warmed:
                c = self.rs_post.warmup(
                    x, res, post, comb, *ring_args, fbase, self.max_spin,
                    grid=(grid,), **tile,
                )
                _ = c.run
            if ag_key not in self._warmed:
                c = self.norm_ag.warmup(
                    res, w, out, post, comb, mix, sq, scale, base, dump,
                    self.pre_buf, *ring_args, *eps, fbase, self.max_spin,
                    grid=(grid,), SPLITS=mix.shape[0], REPEAT=repeat, DUMP=dump_on,
                    **tile,
                )
                _ = c.run
            if need_barrier:
                # TileLang compiles on first execution; empty ranks must not enter AG while peers compile.
                if rows:
                    gemm(res.view(rows, HC * H), fn, mix, sq)
                dist.barrier()
                self._warmed.add(rs_key)
                self._warmed.add(ag_key)
            self.last_rs_kernel = self.rs_post[(grid,)](
                x, res, post, comb, *ring_args, fbase, self.max_spin,
                **tile,
            )
            if rows:
                gemm(res.view(rows, HC * H), fn, mix, sq)
            self.last_kernel = self.norm_ag[(grid,)](
                res, w, out, post, comb, mix, sq, scale, base, dump,
                self.pre_buf, *ring_args, *eps, fbase, self.max_spin,
                SPLITS=mix.shape[0], REPEAT=repeat, DUMP=dump_on,
                **tile,
            )
            if self.check_errors_on_call if check_errors is None else check_errors:
                self.check_errors()
        return out

    def _hcu_launch_args(self, T):
        W, H = self.world_size, self.hidden_size
        nchan, grid = self.launch_shape(T)
        # RS and AG share one epoch and one stripe-to-peer map, including empty stripes.
        fbase = self.call_args(2 * W - 2, parity=False)["host_base"]
        ring_args = (self.dist_ctx, self.order, self.pos, self.err,
                     T, triton.cdiv(T, W), self.slot_elems, self.flag_off, nchan)
        tile = dict(WORLD=W, H=H, BLOCK=self.num_warps * self.platform.warp_size * 8,
                    BM=self.block_m, num_warps=self.num_warps)
        return grid, ring_args, tile, fbase

    def _launch_ppu(
        self, x, out, res, post, comb, fn, scale, base, w, dump, eps, repeat, *, d_only, dump_on, check_errors=None
    ):
        T, H = x.shape
        W = self.world_size
        splits, block_m, num_warps, _ = self.tile_config(T)
        nchan, grid = self.launch_shape(T)
        if grid > self.max_programs:
            raise ValueError(f"grid={grid} exceeds allocated ring flags ({self.max_programs})")
        post_ready, mix_ready = self._ready_by_splits[splits]
        key = ("mhc_ppu", W, H, splits, block_m, num_warps, self.block_k, self.gemm_stages,
               repeat, d_only, dump_on)
        with self.platform.api.device(x.device):
            capturing = getattr(self.platform.api, "is_current_stream_capturing", None)
            if capturing is not None and capturing():
                raise RuntimeError("Ring signals require eager execution")
            epoch = self.call_args(2 * W - 2)
            parity, fbase = epoch["host_parity"], epoch["host_base"]
            self.last_kernel = self.launch(
                key,
                self.kernel,
                (grid,),
                x, res, w, out, post, comb, fn, scale, base, dump, self.pre_buf,
                self.partial, post_ready, mix_ready,
                self.dist_ctx, self.order, self.pos, self.err,
                T, (T + W - 1) // W, self.slot_elems, parity * (self.parity_bytes // 2), self.flag_off,
                nchan, *eps, fbase, self.max_spin,
                check_errors=check_errors,
                WORLD=W, H=H, BLOCK=num_warps * self.platform.warp_size * 8,
                BLOCK_H=triton.next_power_of_2(H), BM=block_m, BK=self.block_k, REPEAT=repeat,
                D_ONLY=d_only, DUMP=dump_on,
                SPLITS=splits, GEMM_STAGES=self.gemm_stages,
                num_warps=num_warps,
                launch_cooperative_grid=splits > 1,
                DOT_PRECISION=self.platform.dot_precision,
            )
        return out

    def _check(self, x, out):
        T, H = x.shape
        if x.device != self.device or H != self.hidden_size or x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError(f"x must be contiguous [T, {self.hidden_size}] bf16 on {self.device}")
        if T > self.max_tokens:
            raise ValueError(f"{T} tokens > max_tokens {self.max_tokens}")
        if out is None:
            out = torch.empty_like(x)
        elif out.shape != x.shape or out.dtype != torch.bfloat16 or out.device != x.device or not out.is_contiguous():
            raise ValueError(f"bad out {tuple(out.shape)}")
        return out

    def ring_d(
        self, x: torch.Tensor, out: Optional[torch.Tensor] = None, check_errors: Optional[bool] = None
    ) -> torch.Tensor:
        """d = bf16 sum of x over the ranks, through the same ring (RS + AG of d)."""
        out = self._check(x, out)
        if x.shape[0] == 0:
            return out
        if isinstance(self.platform, MhcHcuPlatform):
            if x.data_ptr() % 16 or out.data_ptr() % 16:
                raise ValueError("x and output require 16-byte alignment")
            with self.platform.api.device(x.device):
                if self.platform.api.is_current_stream_capturing():
                    raise RuntimeError("Ring signals require eager execution")
                grid, ring_args, tile, fbase = self._hcu_launch_args(x.shape[0])
                key = ("mhc_hcu_ring_d", self.world_size, self.hidden_size, self.block_m, self.num_warps)
                self.last_kernel = self.launch(
                    key, self.rs_post, (grid,),
                    x, out, None, None, *ring_args, fbase, self.max_spin,
                    check_errors=check_errors, D_ONLY=True,
                    **tile,
                )
            return out
        z = torch.zeros(1, device=x.device, dtype=torch.float32)
        return self._launch_ppu(x, out, x, z, z, z, z, z, x, z, (0.0,) * 5, 1,
                                d_only=True, dump_on=False, check_errors=check_errors)

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        norm_eps: float,
        out: Optional[torch.Tensor] = None,
        dump: Optional[torch.Tensor] = None,
        check_errors: Optional[bool] = None,
    ) -> torch.Tensor:
        """x: [T, H] partial sums. residual [Tl, 4, H] bf16, post [Tl, 4] / comb [Tl, 4, 4]
        fp32 are this rank's rows and get the new values in place. Returns BF16 y [T, H].
        dump: optional [Tl, 25] fp32 receiving the raw GEMM mix (24) and sq.
        All ranks must request dump together, using [0, 25] for empty shards."""
        out = self._check(x, out)
        T, H = x.shape
        b, e = self.row_range(T)
        Tl = e - b
        if tuple(residual.shape) != (Tl, HC, H) or residual.dtype != torch.bfloat16:
            raise ValueError(f"residual must be [{Tl}, 4, {H}] bf16, got {tuple(residual.shape)}")
        if tuple(post.shape) != (Tl, HC) or tuple(comb.shape) != (Tl, HC, HC):
            raise ValueError(f"post must be [{Tl}, 4], comb [{Tl}, 4, 4]")
        if fn.shape != (MIX, HC * H) or fn.dtype != torch.float32:
            raise ValueError(f"fn must be [{MIX}, {HC * H}] fp32")
        if hc_scale.numel() != 3 or hc_base.numel() != MIX or norm_weight.numel() != H:
            raise ValueError(f"expected hc_scale, hc_base and norm_weight with 3, {MIX} and {H} elements respectively")
        for name, t in (("residual", residual), ("post", post), ("comb", comb), ("fn", fn),
                        ("hc_scale", hc_scale), ("hc_base", hc_base), ("norm_weight", norm_weight)):
            if t.device != self.device or not t.is_contiguous():
                raise ValueError(f"{name} must be contiguous and on {self.device}")
        if post.dtype != torch.float32 or comb.dtype != torch.float32:
            raise ValueError("post / comb must be fp32")
        if dump is not None and (dump.dtype != torch.float32 or dump.device != x.device
                                 or not dump.is_contiguous() or dump.ndim != 2
                                 or dump.shape[0] < Tl or dump.shape[1] != MIX + 1):
            raise ValueError(f"dump must be a contiguous [>={Tl}, {MIX + 1}] float32 on {x.device}, "
                             f"got {tuple(dump.shape)} {dump.dtype} on {dump.device}")
        if T == 0:
            return out
        # Empty shards must still join the same DUMP specialization's warmup barrier.
        dump_on = dump is not None
        if dump is None or dump.numel() == 0:
            dump = torch.empty(1, device=x.device, dtype=torch.float32)
        if Tl == 0:  # zero-row owner: any valid addresses, never touched
            residual, post, comb = x, dump, dump
        eps = (rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, norm_eps)
        if isinstance(self.platform, MhcHcuPlatform):
            return self._launch_three_stage(
                x, out, residual, post, comb, fn, hc_scale.float(), hc_base.float(), norm_weight.bfloat16(),
                dump, eps, sinkhorn_repeat, dump_on=dump_on, check_errors=check_errors,
            )
        return self._launch_ppu(
            x, out, residual, post, comb, self._fn(fn), hc_scale.float(), hc_base.float(),
            norm_weight.bfloat16(), dump, eps, sinkhorn_repeat, d_only=False, dump_on=dump_on, check_errors=check_errors,
        )
