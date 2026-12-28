# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4 mHC boundary on rings: RS + mhc_post + pre-norm GEMM + mhc_pre (with
the layer RMSNorm) + AG, for pure TP.

Ported from FlagTree ``python/tutorials/tle/12-intra-node-rs-mhc-prenorm-big-ag.py``;
the kernels are those of the tutorial with the peer access moved to FlagCX (see
``_device_ops``).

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
and AITER TileLang. RS_MHC_PPU_BULK=1 selects FlagCX's PPU 810E warp bulk bitcode (auto, the
default, takes it when it is built); 0 uses vector I/O.
"""

import os
from typing import Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from ._device_ops import (
    PPU_BULK_LIB,
    _bulk_st,
    _ld_hi,
    _ld_lo,
    _ldv_hi,
    _ldv_lo,
    _rbulk_st,
    _signal,
    _wait,
    _warp_copy,
    _warp_copy_recv,
    _warp_copy_recv_remote,
    _warp_copy_remote,
    dev_mem_view,
    peer_addr,
    peer_ptr,
)
from .comm import FusedComm, _require_flagcx_env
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
def _pair_ptr(p):
    # One aligned 16B segment per lane. Keep the two words adjacent for vector I/O.
    ptr = tl.multiple_of(p.to(tl.pointer_type(tl.int64)), 16)
    return ptr[:, None] + tl.arange(0, 2)[None, :]


@triton.jit
def _ld(p, BULK: tl.constexpr, RECV: tl.constexpr = False):
    if BULK:
        if RECV:
            return _ldv_lo(p), _ldv_hi(p)
        else:
            return _ld_lo(p), _ld_hi(p)
    else:
        return tl.split(tl.load(_pair_ptr(p), cache_modifier=".cg"))


@triton.jit
def _st(p, lo, hi, BULK: tl.constexpr, REMOTE: tl.constexpr = False):
    if BULK:
        if REMOTE:
            _rbulk_st(p, lo, hi)
        else:
            _bulk_st(p, lo, hi)
    else:
        tl.store(_pair_ptr(p), tl.join(lo, hi))


@triton.jit
def _cp(dst, src, BULK: tl.constexpr, RECV: tl.constexpr = False, REMOTE: tl.constexpr = False):
    if BULK:
        if RECV:
            if REMOTE:
                _warp_copy_recv_remote(dst, src)
            else:
                _warp_copy_recv(dst, src)
        else:
            if REMOTE:
                _warp_copy_remote(dst, src)
            else:
                _warp_copy(dst, src)
    else:
        lo, hi = _ld(src, False, RECV=RECV)
        _st(dst, lo, hi, False, REMOTE=REMOTE)


@triton.jit
def _unpack_u32(w):
    # int32 holding 2 bf16 -> (f0, f1) fp32 without tl.join (avoids smem convert_layout)
    return (w << 16).to(tl.float32, bitcast=True), (w & -65536).to(tl.float32, bitcast=True)


@triton.jit
def _pack_u32(f0, f1):
    lo = f0.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    hi = f1.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) << 16
    return lo | hi


@triton.jit
def _pack_u64(w0, w1):
    return (w0.to(tl.int64) & 0xFFFFFFFF) | (w1.to(tl.int64) << 32)


@triton.jit
def _add_bf16_u32(a_u32, b_u32):
    a0, a1 = _unpack_u32(a_u32)
    b0, b1 = _unpack_u32(b_u32)
    return _pack_u32(a0 + b0, a1 + b1)


@triton.jit
def _add_pair(a, b):
    a_lo, a_hi = a
    b_lo, b_hi = b
    c0 = _add_bf16_u32(a_lo.to(tl.int32), b_lo.to(tl.int32))
    c1 = _add_bf16_u32((a_lo >> 32).to(tl.int32), (b_lo >> 32).to(tl.int32))
    c2 = _add_bf16_u32(a_hi.to(tl.int32), b_hi.to(tl.int32))
    c3 = _add_bf16_u32((a_hi >> 32).to(tl.int32), (b_hi >> 32).to(tl.int32))
    return _pack_u64(c0, c1), _pack_u64(c2, c3)


@triton.jit
def _post_word(dw, w0, w1, w2, w3, pj, c0, c1, c2, c3):
    d0, d1 = _unpack_u32(dw)
    r00, r01 = _unpack_u32(w0)
    r10, r11 = _unpack_u32(w1)
    r20, r21 = _unpack_u32(w2)
    r30, r31 = _unpack_u32(w3)
    n0 = pj * d0 + c0 * r00 + c1 * r10 + c2 * r20 + c3 * r30
    n1 = pj * d1 + c0 * r01 + c1 * r11 + c2 * r21 + c3 * r31
    return _pack_u32(n0, n1)


@triton.jit
def _post_row(
    slot, xp, rp, post_ptr, comb_ptr, lr, rb, lane, V: tl.constexpr, NT: tl.constexpr, BULK: tl.constexpr
):
    """Step A for one row: returns nothing, writes the 4 new streams over the old ones."""
    pb = post_ptr + lr * 4
    cb = comb_ptr + lr * 16
    step: tl.constexpr = V * 16
    for t in tl.static_range(NT):
        o = t * step + lane
        d_lo, d_hi = _add_pair(_ld(slot + o, BULK, RECV=True), _ld(xp + o, BULK))
        r0_lo, r0_hi = _ld(rp + o, BULK)
        r1_lo, r1_hi = _ld(rp + rb + o, BULK)
        r2_lo, r2_hi = _ld(rp + 2 * rb + o, BULK)
        r3_lo, r3_hi = _ld(rp + 3 * rb + o, BULK)
        d0, d1 = d_lo.to(tl.int32), (d_lo >> 32).to(tl.int32)
        d2, d3 = d_hi.to(tl.int32), (d_hi >> 32).to(tl.int32)
        u00, u01 = r0_lo.to(tl.int32), (r0_lo >> 32).to(tl.int32)
        u02, u03 = r0_hi.to(tl.int32), (r0_hi >> 32).to(tl.int32)
        u10, u11 = r1_lo.to(tl.int32), (r1_lo >> 32).to(tl.int32)
        u12, u13 = r1_hi.to(tl.int32), (r1_hi >> 32).to(tl.int32)
        u20, u21 = r2_lo.to(tl.int32), (r2_lo >> 32).to(tl.int32)
        u22, u23 = r2_hi.to(tl.int32), (r2_hi >> 32).to(tl.int32)
        u30, u31 = r3_lo.to(tl.int32), (r3_lo >> 32).to(tl.int32)
        u32, u33 = r3_hi.to(tl.int32), (r3_hi >> 32).to(tl.int32)
        for j in tl.static_range(4):
            pj = tl.load(pb + j)
            c0 = tl.load(cb + j)
            c1 = tl.load(cb + 4 + j)
            c2 = tl.load(cb + 8 + j)
            c3 = tl.load(cb + 12 + j)
            w0 = _post_word(d0, u00, u10, u20, u30, pj, c0, c1, c2, c3)
            w1 = _post_word(d1, u01, u11, u21, u31, pj, c0, c1, c2, c3)
            w2 = _post_word(d2, u02, u12, u22, u32, pj, c0, c1, c2, c3)
            w3 = _post_word(d3, u03, u13, u23, u33, pj, c0, c1, c2, c3)
            _st(rp + j * rb + o, _pack_u64(w0, w1), _pack_u64(w2, w3), BULK)


@triton.jit
def _y_word(w0, w1, w2, w3, p0, p1, p2, p3):
    a0, a1 = _unpack_u32(w0)
    b0, b1 = _unpack_u32(w1)
    c0, c1 = _unpack_u32(w2)
    d0, d1 = _unpack_u32(w3)
    z0 = p0 * a0 + p1 * b0 + p2 * c0 + p3 * d0
    z1 = p0 * a1 + p1 * b1 + p2 * c1 + p3 * d1
    return z0 * z0 + z1 * z1, _pack_u32(z0, z1)


@triton.jit
def _y_seg(rp, rb, o, p0, p1, p2, p3, BULK: tl.constexpr):
    r0_lo, r0_hi = _ld(rp + o, BULK)
    r1_lo, r1_hi = _ld(rp + rb + o, BULK)
    r2_lo, r2_hi = _ld(rp + 2 * rb + o, BULK)
    r3_lo, r3_hi = _ld(rp + 3 * rb + o, BULK)
    s0, z0 = _y_word(r0_lo.to(tl.int32), r1_lo.to(tl.int32), r2_lo.to(tl.int32), r3_lo.to(tl.int32), p0, p1, p2, p3)
    s1, z1 = _y_word((r0_lo >> 32).to(tl.int32), (r1_lo >> 32).to(tl.int32),
                     (r2_lo >> 32).to(tl.int32), (r3_lo >> 32).to(tl.int32), p0, p1, p2, p3)
    s2, z2 = _y_word(r0_hi.to(tl.int32), r1_hi.to(tl.int32), r2_hi.to(tl.int32), r3_hi.to(tl.int32), p0, p1, p2, p3)
    s3, z3 = _y_word((r0_hi >> 32).to(tl.int32), (r1_hi >> 32).to(tl.int32),
                     (r2_hi >> 32).to(tl.int32), (r3_hi >> 32).to(tl.int32), p0, p1, p2, p3)
    return (s0 + s1) + (s2 + s3), _pack_u64(z0, z1), _pack_u64(z2, z3)


@triton.jit
def _y_scale_word(zw, ww, inv):
    z0, z1 = _unpack_u32(zw)
    w0, w1 = _unpack_u32(ww)
    return _pack_u32(z0 * inv * w0, z1 * inv * w1)


@triton.jit
def _y_emit(z_lo, z_hi, inv, w_addr, out_row, ag_row, o, BULK: tl.constexpr):
    w_lo, w_hi = _ld(w_addr + o, BULK)
    y0 = _y_scale_word(z_lo.to(tl.int32), w_lo.to(tl.int32), inv)
    y1 = _y_scale_word((z_lo >> 32).to(tl.int32), (w_lo >> 32).to(tl.int32), inv)
    y2 = _y_scale_word(z_hi.to(tl.int32), w_hi.to(tl.int32), inv)
    y3 = _y_scale_word((z_hi >> 32).to(tl.int32), (w_hi >> 32).to(tl.int32), inv)
    lo, hi = _pack_u64(y0, y1), _pack_u64(y2, y3)
    _st(out_row + o, lo, hi, BULK)
    _st(ag_row + o, lo, hi, BULK, REMOTE=True)


@triton.jit
def _y_row(
    rp,
    w_addr,
    out_row,
    ag_row,
    rb,
    lane,
    p0,
    p1,
    p2,
    p3,
    H: tl.constexpr,
    V: tl.constexpr,
    NT: tl.constexpr,
    norm_eps,
    BULK: tl.constexpr,
):
    """Step C for one row: weighted sum + RMSNorm, written to local out and succ AG slot."""
    step: tl.constexpr = V * 16
    if NT == 1:
        sq_v, lo0, hi0 = _y_seg(rp, rb, lane, p0, p1, p2, p3, BULK)
        inv = tl.rsqrt(tl.sum(sq_v) / H + norm_eps)
        _y_emit(lo0, hi0, inv, w_addr, out_row, ag_row, lane, BULK)
    elif NT == 2:
        sq_v, lo0, hi0 = _y_seg(rp, rb, lane, p0, p1, p2, p3, BULK)
        sq1, lo1, hi1 = _y_seg(rp, rb, step + lane, p0, p1, p2, p3, BULK)
        sq_v += sq1
        inv = tl.rsqrt(tl.sum(sq_v) / H + norm_eps)
        _y_emit(lo0, hi0, inv, w_addr, out_row, ag_row, lane, BULK)
        _y_emit(lo1, hi1, inv, w_addr, out_row, ag_row, step + lane, BULK)
    elif NT == 4:
        sq_v, lo0, hi0 = _y_seg(rp, rb, lane, p0, p1, p2, p3, BULK)
        sq1, lo1, hi1 = _y_seg(rp, rb, step + lane, p0, p1, p2, p3, BULK)
        sq_v += sq1
        sq2, lo2, hi2 = _y_seg(rp, rb, 2 * step + lane, p0, p1, p2, p3, BULK)
        sq_v += sq2
        sq3, lo3, hi3 = _y_seg(rp, rb, 3 * step + lane, p0, p1, p2, p3, BULK)
        sq_v += sq3
        inv = tl.rsqrt(tl.sum(sq_v) / H + norm_eps)
        _y_emit(lo0, hi0, inv, w_addr, out_row, ag_row, lane, BULK)
        _y_emit(lo1, hi1, inv, w_addr, out_row, ag_row, step + lane, BULK)
        _y_emit(lo2, hi2, inv, w_addr, out_row, ag_row, 2 * step + lane, BULK)
        _y_emit(lo3, hi3, inv, w_addr, out_row, ag_row, 3 * step + lane, BULK)
    else:
        sq_v = tl.zeros((V,), dtype=tl.float32)
        for t in tl.static_range(NT):
            o = t * step + lane
            sq_t, _, _ = _y_seg(rp, rb, o, p0, p1, p2, p3, BULK)
            sq_v += sq_t
        inv = tl.rsqrt(tl.sum(sq_v) / H + norm_eps)
        for t in tl.static_range(NT):
            o = t * step + lane
            _, z_lo, z_hi = _y_seg(rp, rb, o, p0, p1, p2, p3, BULK)
            _y_emit(z_lo, z_hi, inv, w_addr, out_row, ag_row, o, BULK)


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


_KERNEL_DO_NOT_SPECIALIZE = [
    "x_addr", "res_addr", "w_addr", "out_addr", "num_tokens", "chunk", "slot_bytes",
    "par_off", "flag_off", "rank", "nchan", "rms_eps", "pre_eps", "sk_eps", "post_mult",
    "norm_eps", "fbase", "max_spin", "dev_mem_ptr",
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
    x_addr,  # int64 byte addresses, all 16B aligned: [T, H] partial sums
    res_addr,  # [Tl, 4, H] my rows, updated in place
    w_addr,  # [H] norm weight
    out_addr,  # [T, H] y (mode d: d)
    res_ptr,  # the residual again as a tensor, for the GEMM loads
    post_ptr,  # [Tl, 4] fp32, in / out
    comb_ptr,  # [Tl, 4, 4] fp32, in / out
    fn_ptr,  # [32, 4H] fp32, rows in _FN_ORDER then zeros
    scale_ptr,  # [3] fp32
    base_ptr,  # [24] fp32
    dump_ptr,  # [Tl, 25] fp32: raw mix (24) and sq, when DUMP
    pre_ptr,  # [max_chunk, 4] fp32 scratch for Step B -> Step C scalar loads
    partial, post_ready, mix_ready,
    dev_mem_ptr,  # device pointer of the workspace's flagcxDevMem
    order_ptr,  # int32 [C, W], ring of every channel
    pos_ptr,  # int32 [C], my position in every ring
    err_ptr,  # int32 [1], wait timeouts
    num_tokens,
    chunk,
    slot_bytes,
    par_off,  # parity * (2W - 2) * slot_bytes
    flag_off,  # int32 offset of the flags in the workspace
    rank,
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
    V: tl.constexpr,  # threads per program (one 16B per thread); a row of H bf16 is NT tiles of V * 16B
    NT: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    REPEAT: tl.constexpr,
    D_ONLY: tl.constexpr,
    DUMP: tl.constexpr,
    SPLITS: tl.constexpr,
    GEMM_STAGES: tl.constexpr,
    DOT_PRECISION: tl.constexpr = "tf32",
    BULK: tl.constexpr = False,
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    if BULK:
        # All 32 lanes supply the same 512-byte base and one uint4 payload each.
        lane = ((tl.arange(0, V) // 32) * 512).to(tl.int64)
    else:
        lane = (tl.arange(0, V) * 16).to(tl.int64)
    rb: tl.constexpr = H * 2  # bytes of one stream row
    step: tl.constexpr = V * 16  # bytes of one tile across all warps
    sb = slot_bytes.to(tl.int64)
    dev_mem = dev_mem_view(dev_mem_ptr)

    c = pid % nchan
    p = tl.load(pos_ptr + c)
    ring = order_ptr + c * WORLD
    next = tl.load(ring + (p + 1) % WORLD)
    my_flag = peer_ptr(dev_mem, rank, tl.int32, flag_off) + pid
    succ_flag = peer_ptr(dev_mem, next, tl.int32, flag_off) + pid
    mine = peer_addr(dev_mem, rank, par_off)
    nxt = peer_addr(dev_mem, next, par_off)

    # RS step 0: my partial sums of chunk order[p - 1] -> succ slot 0
    k = tl.load(ring + (p + WORLD - 1) % WORLD)
    b = tl.minimum(k * chunk, num_tokens)
    n = tl.minimum((k + 1) * chunk, num_tokens) - b
    for t in range(pid, tl.cdiv(n, BM), G):
        for lr in range(t * BM, tl.minimum(t * BM + BM, n)):
            g = (b + lr).to(tl.int64) * rb
            row = lr.to(tl.int64) * rb
            for j in tl.static_range(NT):
                o = j * step + lane
                _cp(nxt + row + o, x_addr + g + o, BULK, REMOTE=True)
    _signal(succ_flag, fbase + 1)

    # RS steps 1 .. W-2: add my partial sums to the received chunk, pass it on
    ok = tl.full((), True, tl.int1)
    for s in range(1, WORLD - 1):
        if ok:
            ok = _wait(my_flag, fbase + s, err_ptr, max_spin)
            if ok:
                k = tl.load(ring + (p + 2 * WORLD - s - 1) % WORLD)
                b = tl.minimum(k * chunk, num_tokens)
                n = tl.minimum((k + 1) * chunk, num_tokens) - b
                for t in range(pid, tl.cdiv(n, BM), G):
                    for lr in range(t * BM, tl.minimum(t * BM + BM, n)):
                        g = (b + lr).to(tl.int64) * rb
                        row = lr.to(tl.int64) * rb
                        for j in tl.static_range(NT):
                            seg = j * step + lane
                            o = row + seg
                            src = mine + (s - 1) * sb + o
                            xp = x_addr + g + seg
                            lo, hi = _add_pair(_ld(src, BULK, RECV=True), _ld(xp, BULK))
                            _st(nxt + s * sb + o, lo, hi, BULK, REMOTE=True)
                _signal(succ_flag, fbase + s + 1)
    if not ok:
        return

    # owner: the last hop brings the sum of the other W - 1 ranks of my rows
    if not _wait(my_flag, fbase + WORLD - 1, err_ptr, max_spin):
        return
    mb = tl.minimum(rank * chunk, num_tokens)
    mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
    last = mine + (WORLD - 2) * sb
    ag = nxt + (WORLD - 1) * sb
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
                g = (mb + lr).to(tl.int64) * rb
                row = lr.to(tl.int64) * rb
                for j in tl.static_range(NT):
                    seg = j * step + lane
                    o = row + seg
                    xp = x_addr + g + seg
                    lo, hi = _add_pair(_ld(last + o, BULK, RECV=True), _ld(xp, BULK))
                    _st(out_addr + g + seg, lo, hi, BULK)
                    _st(ag + o, lo, hi, BULK, REMOTE=True)
        else:
            # A: mhc_post, the 4 new streams replace the old ones row by row
            for lr in range(r0, r1):
                rp = res_addr + lr.to(tl.int64) * 4 * rb
                xp = x_addr + (mb + lr).to(tl.int64) * rb
                _post_row(last + lr.to(tl.int64) * rb, xp, rp, post_ptr, comb_ptr, lr, rb, lane, V, NT, BULK)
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
                pb = pre_ptr + lr * 4
                p0 = tl.load(pb)
                p1 = tl.load(pb + 1)
                p2 = tl.load(pb + 2)
                p3 = tl.load(pb + 3)
                row = lr.to(tl.int64) * rb
                rp = res_addr + row * 4
                out_row = out_addr + (mb + lr).to(tl.int64) * rb
                _y_row(rp, w_addr, out_row, ag + row, rb, lane, p0, p1, p2, p3, H, V, NT, norm_eps, BULK)
    if not group_ok:
        return
    _signal(succ_flag, fbase + WORLD)

    # AG steps: chunk order[p - t] arrives in slot W - 2 + t; keep it, pass it on
    ag_ok = tl.full((), True, tl.int1)
    for t in range(1, WORLD):
        if ag_ok:
            ag_ok = _wait(my_flag, fbase + WORLD - 1 + t, err_ptr, max_spin)
            if ag_ok:
                k = tl.load(ring + (p + WORLD - t) % WORLD)
                b = tl.minimum(k * chunk, num_tokens)
                n = tl.minimum((k + 1) * chunk, num_tokens) - b
                for tt in range(pid, tl.cdiv(n, BM), G):
                    for lr in range(tt * BM, tl.minimum(tt * BM + BM, n)):
                        g = (b + lr).to(tl.int64) * rb
                        row = lr.to(tl.int64) * rb
                        for j in tl.static_range(NT):
                            seg = j * step + lane
                            o = row + seg
                            dst = out_addr + g + seg
                            src = mine + (WORLD - 2 + t) * sb + o
                            if t < WORLD - 1:
                                lo, hi = _ld(src, BULK, RECV=True)
                                _st(dst, lo, hi, BULK)
                                _st(nxt + (WORLD - 1 + t) * sb + o, lo, hi, BULK, REMOTE=True)
                            else:
                                _cp(dst, src, BULK, RECV=True)
                if t < WORLD - 1:
                    _signal(succ_flag, fbase + WORLD + t)


@triton.jit
def _hcu_ag(out_addr, mine, nxt, my_flag, succ_flag, ring, p, err_ptr, num_tokens, chunk, sb,
            fbase, max_spin, pid, G, lane, WORLD: tl.constexpr, H: tl.constexpr, V: tl.constexpr,
            NT: tl.constexpr, BM: tl.constexpr):
    rb: tl.constexpr = H * 2
    step: tl.constexpr = V * 16
    _signal(succ_flag, fbase + WORLD)

    # AG steps: chunk order[p - t] arrives in slot W - 2 + t; keep it, pass it on
    ag_ok = tl.full((), True, tl.int1)
    for t in range(1, WORLD):
        if ag_ok:
            ag_ok = _wait(my_flag, fbase + WORLD - 1 + t, err_ptr, max_spin)
            if ag_ok:
                k = tl.load(ring + (p + WORLD - t) % WORLD)
                b = tl.minimum(k * chunk, num_tokens)
                n = tl.minimum((k + 1) * chunk, num_tokens) - b
                for tt in range(pid, tl.cdiv(n, BM), G):
                    for lr in range(tt * BM, tl.minimum(tt * BM + BM, n)):
                        g = (b + lr).to(tl.int64) * rb
                        row = lr.to(tl.int64) * rb
                        for j in tl.static_range(NT):
                            seg = j * step + lane
                            o = row + seg
                            lo, hi = _ld(mine + (WORLD - 2 + t) * sb + o, False, RECV=True)
                            _st(out_addr + g + seg, lo, hi, False)
                            if t < WORLD - 1:
                                _st(nxt + (WORLD - 1 + t) * sb + o, lo, hi, False, REMOTE=True)
                if t < WORLD - 1:
                    _signal(succ_flag, fbase + WORLD + t)


@triton.jit(do_not_specialize=[
    "x_addr", "res_addr", "num_tokens", "chunk", "slot_bytes", "flag_off", "rank", "nchan", "fbase", "max_spin",
    "dev_mem_ptr"
])
def rs_mhc_post_ring_kernel(
    x_addr, res_addr, post_ptr, comb_ptr, dev_mem_ptr, order_ptr, pos_ptr, err_ptr,
    num_tokens, chunk, slot_bytes, flag_off, rank, nchan, fbase, max_spin,
    WORLD: tl.constexpr, H: tl.constexpr, V: tl.constexpr, NT: tl.constexpr, BM: tl.constexpr,
    D_ONLY: tl.constexpr = False,
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    lane = (tl.arange(0, V) * 16).to(tl.int64)
    rb: tl.constexpr = H * 2
    step: tl.constexpr = V * 16
    sb = slot_bytes.to(tl.int64)
    dev_mem = dev_mem_view(dev_mem_ptr)

    c = pid % nchan
    p = tl.load(pos_ptr + c)
    ring = order_ptr + c * WORLD
    next = tl.load(ring + (p + 1) % WORLD)
    my_flag = peer_ptr(dev_mem, rank, tl.int32, flag_off) + pid
    succ_flag = peer_ptr(dev_mem, next, tl.int32, flag_off) + pid
    mine = peer_addr(dev_mem, rank, 0)
    nxt = peer_addr(dev_mem, next, 0)

    # RS step 0: my partial sums of chunk order[p - 1] -> succ slot 0
    k = tl.load(ring + (p + WORLD - 1) % WORLD)
    b = tl.minimum(k * chunk, num_tokens)
    n = tl.minimum((k + 1) * chunk, num_tokens) - b
    for t in range(pid, tl.cdiv(n, BM), G):
        for lr in range(t * BM, tl.minimum(t * BM + BM, n)):
            g = (b + lr).to(tl.int64) * rb
            row = lr.to(tl.int64) * rb
            for j in tl.static_range(NT):
                o = j * step + lane
                lo, hi = _ld(x_addr + g + o, False)
                _st(nxt + row + o, lo, hi, False, REMOTE=True)
    _signal(succ_flag, fbase + 1)

    # RS steps 1 .. W-2: add my partial sums to the received chunk, pass it on
    ok = tl.full((), True, tl.int1)
    for s in range(1, WORLD - 1):
        if ok:
            ok = _wait(my_flag, fbase + s, err_ptr, max_spin)
            if ok:
                k = tl.load(ring + (p + 2 * WORLD - s - 1) % WORLD)
                b = tl.minimum(k * chunk, num_tokens)
                n = tl.minimum((k + 1) * chunk, num_tokens) - b
                for t in range(pid, tl.cdiv(n, BM), G):
                    for lr in range(t * BM, tl.minimum(t * BM + BM, n)):
                        g = (b + lr).to(tl.int64) * rb
                        row = lr.to(tl.int64) * rb
                        for j in tl.static_range(NT):
                            seg = j * step + lane
                            o = row + seg
                            lo, hi = _add_pair(_ld(mine + (s - 1) * sb + o, False, RECV=True), _ld(x_addr + g + seg, False))
                            _st(nxt + s * sb + o, lo, hi, False, REMOTE=True)
                _signal(succ_flag, fbase + s + 1)
    if not ok:
        return

    # owner: last hop brings the partial sum of the other W - 1 ranks for my rows
    if not _wait(my_flag, fbase + WORLD - 1, err_ptr, max_spin):
        return
    mb = tl.minimum(rank * chunk, num_tokens)
    mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
    last = mine + (WORLD - 2) * sb
    for tile in range(pid, tl.cdiv(mn, BM), G):
        for lr in range(tile * BM, tl.minimum((tile + 1) * BM, mn)):
            xp = x_addr + (mb + lr).to(tl.int64) * rb
            if D_ONLY:
                # In communication-only mode res_addr is the full output, not a residual shard.
                row = lr.to(tl.int64) * rb
                dst = res_addr + (mb + lr).to(tl.int64) * rb
                for j in tl.static_range(NT):
                    seg = j * step + lane
                    lo, hi = _add_pair(_ld(last + row + seg, False, RECV=True), _ld(xp + seg, False))
                    _st(dst + seg, lo, hi, False)
                    _st(nxt + (WORLD - 1) * sb + row + seg, lo, hi, False, REMOTE=True)
            else:
                rp = res_addr + lr.to(tl.int64) * 4 * rb
                _post_row(last + lr.to(tl.int64) * rb, xp, rp, post_ptr, comb_ptr, lr, rb, lane, V, NT, False)
    if D_ONLY:
        _hcu_ag(res_addr, mine, nxt, my_flag, succ_flag, ring, p, err_ptr, num_tokens, chunk, sb,
                fbase, max_spin, pid, G, lane, WORLD, H, V, NT, BM)


@triton.jit(do_not_specialize=[
    "res_addr", "w_addr", "out_addr", "num_tokens", "chunk", "slot_bytes", "flag_off", "rank", "nchan",
    "rms_eps", "pre_eps", "sk_eps", "post_mult", "norm_eps", "fbase", "max_spin", "dev_mem_ptr"
])
def mhc_pre_norm_ag_ring_kernel(
    res_addr, w_addr, out_addr, post_ptr, comb_ptr, mix_ptr, sq_ptr, scale_ptr, base_ptr, dump_ptr, pre_ptr,
    dev_mem_ptr, order_ptr, pos_ptr, err_ptr, num_tokens, chunk, slot_bytes, flag_off, rank, nchan,
    rms_eps, pre_eps, sk_eps, post_mult, norm_eps, fbase, max_spin,
    WORLD: tl.constexpr, H: tl.constexpr, V: tl.constexpr, NT: tl.constexpr, BM: tl.constexpr,
    SPLITS: tl.constexpr, REPEAT: tl.constexpr, DUMP: tl.constexpr,
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    if tl.atomic_cas(err_ptr, 0, 0, sem="acquire", scope="gpu") != 0:
        return
    lane = (tl.arange(0, V) * 16).to(tl.int64)
    rb: tl.constexpr = H * 2
    sb = slot_bytes.to(tl.int64)
    dev_mem = dev_mem_view(dev_mem_ptr)

    c = pid % nchan
    p = tl.load(pos_ptr + c)
    ring = order_ptr + c * WORLD
    next = tl.load(ring + (p + 1) % WORLD)
    my_flag = peer_ptr(dev_mem, rank, tl.int32, flag_off) + pid
    succ_flag = peer_ptr(dev_mem, next, tl.int32, flag_off) + pid
    mine = peer_addr(dev_mem, rank, 0)
    nxt = peer_addr(dev_mem, next, 0)
    mb = tl.minimum(rank * chunk, num_tokens)
    mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
    ag = nxt + (WORLD - 1) * sb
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
            pb = pre_ptr + lr * 4
            p0 = tl.load(pb)
            p1 = tl.load(pb + 1)
            p2 = tl.load(pb + 2)
            p3 = tl.load(pb + 3)
            row = lr.to(tl.int64) * rb
            rp = res_addr + row * 4
            out_row = out_addr + (mb + lr).to(tl.int64) * rb
            _y_row(rp, w_addr, out_row, ag + row, rb, lane, p0, p1, p2, p3, H, V, NT, norm_eps, False)
    _hcu_ag(out_addr, mine, nxt, my_flag, succ_flag, ring, p, err_ptr, num_tokens, chunk, sb,
            fbase, max_spin, pid, G, lane, WORLD, H, V, NT, BM)


# ---- host side ----


class _MhcBase:
    """Policy of the mHC platforms that depends on how the workspace is reached."""

    def ipc_align(self, comm) -> int:
        return 16

    def default_nchannels(self, rings) -> int:
        nr = len(rings) if rings else 1
        return max(nr, (28 // nr) * nr)


class MhcCudaPlatform(_MhcBase, Platform):
    """Placeholder: the CUDA fused kernel is not implemented yet."""


class MhcPpuPlatform(_MhcBase, PpuPlatform):
    """PPU 810E: one kernel, warp bulk I/O, split-K owner groups."""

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

    def prepare_runtime(self, device):
        mode = os.environ.get("RS_MHC_PPU_BULK", "auto")
        return self.bulk_bitcode(device, mode)

    def ipc_align(self, comm) -> int:
        # warp bulk: one 512B base per warp, on every mapping of the workspace
        return 512 if comm.bulk_lib else 16

    def tensor_align(self, comm) -> int:
        return 512 if comm.bulk_lib else 16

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

    def launch_kwargs(self, comm, splits, num_warps) -> dict:
        return {"DOT_PRECISION": self.dot_precision, "BULK": bool(comm.bulk_lib)}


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


class fused_rs_mhc_prenorm_ag(FusedComm):
    """FlagCX workspace and platform-specific mHC launcher for one TP group.

    The operator is its communicator, as the ring of the tutorial: the slots, the flag
    counter and the channels serve this operator only, and close() releases all of it.
    The group is owned by the caller.

    max_tokens: largest T of a call. Each slot holds ceil(max_tokens / W) rows of H bf16.
    Use one stream and the same collective order on all ranks. For a subgroup pass rings in TP rank order.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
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
        H, W = hidden_size, dist.get_world_size(group)
        nv = H // 8
        if hc_mult != HC or H < 256 or H % 256:
            raise ValueError(f"needs hc_mult 4 and H % 256 == 0, got {hc_mult} {H}")
        # before anything else: both flags are set by the launcher, which starts this process
        _require_flagcx_env()
        if isinstance(platform, _MhcBase):
            self.platform = platform
        elif isinstance(platform, Platform):
            self.platform = detect_mhc_platform(platform.name)
        else:
            self.platform = detect_mhc_platform(platform)
        if not self.platform.ipc_supported:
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
            self.nt = nv // v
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
            self.bulk_lib = self.platform.prepare_runtime(device)
        else:
            raise NotImplementedError(f"{self.platform.name}: fused rs+mhc+ag kernel is not implemented")
        if rings is None:
            if W == dist.get_world_size():
                with self.platform.api.device(device):
                    rings, _ = self.platform.default_rings(W)
            else:
                rings = [list(range(W))]
        self.slot_elems = (max_tokens + W - 1) // W * H
        # With full RS then AG, completing either phase implies every peer entered it
        # and consumed the previous phase. Keep RS and AG slots disjoint.
        if nchannels is None:
            nchannels = self.platform.default_nchannels(rings)
        # The PPU kernel alternates two slot sets from one call to the next; the HCU
        # kernels, with the AITER projection between RS and AG, need one.
        ppu = isinstance(self.platform, MhcPpuPlatform)
        super().__init__(
            (2 * W - 2) * self.slot_elems * 2,
            group=group,
            platform=self.platform,
            rings=rings,
            nchannels=nchannels,
            max_spin=max_spin,
            mode="ring",
            device=device,
            parities=2 if ppu else 1,
            check_errors=check_errors,
        )
        # Warp bulk supplies one 512B base per warp: every mapping of the workspace is checked.
        align = self.platform.ipc_align(self)
        addrs = self.peer_addrs.tolist() + [self.base_addr]
        misaligned = torch.tensor([int(any(a % align for a in addrs))], dtype=torch.int32, device=self.device)
        dist.all_reduce(misaligned, group=self.group)
        if int(misaligned.item()):
            self.close()
            raise ValueError(f"{self.platform.name} workspace mappings must be {align}B aligned")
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
        self, x, out, res, post, comb, fn, scale, base, w, dump, eps, repeat, check_errors=None
    ):
        T, H = x.shape
        if (fn.shape != (MIX, HC * H) or fn.dtype != torch.float32 or not fn.is_contiguous()
                or scale.numel() != 3 or base.numel() != MIX or w.numel() != H):
            raise ValueError("invalid HCU three-stage projection weights")
        if any(t.device != x.device or not t.is_contiguous() for t in (fn, scale, base, w, post, comb, res, dump)):
            raise ValueError("HCU three-stage operands must be contiguous and on the input device")
        if any(t.data_ptr() % 16 for t in (x, res, w, out)):
            raise ValueError("x, residual, weight and output require 16-byte alignment")
        with self.platform.api.device(x.device):
            if self.platform.api.is_current_stream_capturing():
                raise RuntimeError("IPC ring signals require eager execution")
            b, e = self.row_range(T)
            rows = e - b
            gemm, mix, sq = self._prepare_three_stage(max(1, rows))
            grid, ipc, tile, fbase = self._hcu_launch_args(T)
            # Coordinate cold compilation of AITER TileLang + both Triton stages once per
            # rank-uniform shape/config key before launching rs_post so no rank compiles between
            # stages while peers spin.
            dump_on = dump.numel() > 1
            chunk = triton.cdiv(T, self.world_size)
            rem = T - (T // chunk) * chunk
            row_buckets = (triton.cdiv(chunk, 32), triton.cdiv(max(1, rem), 32))
            rs_key = ("mhc_hcu_rs_post", self.world_size, H, self.block_m, self.num_warps)
            ag_key = ("mhc_hcu_norm_ag", self.world_size, H, self.block_m, self.num_warps,
                      row_buckets, repeat, dump_on)
            need_barrier = (rs_key not in self._warmed) or (ag_key not in self._warmed)
            if rs_key not in self._warmed:
                c = self.rs_post.warmup(
                    x.data_ptr(), res.data_ptr(), post, comb, *ipc, fbase, self.max_spin,
                    grid=(grid,), extern_libs=self.extern_libs(), **tile,
                )
                _ = c.run
            if ag_key not in self._warmed:
                c = self.norm_ag.warmup(
                    res.data_ptr(), w.data_ptr(), out.data_ptr(), post, comb, mix, sq, scale, base, dump,
                    self.pre_buf, *ipc, *eps, fbase, self.max_spin,
                    grid=(grid,), SPLITS=mix.shape[0], REPEAT=repeat, DUMP=dump_on,
                    extern_libs=self.extern_libs(), **tile,
                )
                _ = c.run
            if need_barrier:
                dist.barrier(group=self.group)
                self._warmed.add(rs_key)
                self._warmed.add(ag_key)
            self.last_rs_kernel = self.rs_post[(grid,)](
                x.data_ptr(), res.data_ptr(), post, comb, *ipc, fbase, self.max_spin,
                extern_libs=self.extern_libs(), **tile,
            )
            if rows:
                gemm(res.view(rows, HC * H), fn, mix, sq)
            self.last_kernel = self.norm_ag[(grid,)](
                res.data_ptr(), w.data_ptr(), out.data_ptr(), post, comb, mix, sq, scale, base, dump,
                self.pre_buf, *ipc, *eps, fbase, self.max_spin,
                SPLITS=mix.shape[0], REPEAT=repeat, DUMP=dump_on,
                extern_libs=self.extern_libs(), **tile,
            )
            if self.check_errors_on_call if check_errors is None else check_errors:
                self.check_errors()
        return out

    def _hcu_launch_args(self, T):
        W, H = self.world_size, self.hidden_size
        nchan, grid = self.launch_shape(T)
        # RS and AG share one epoch and one stripe-to-peer map, including empty stripes.
        fbase = self.call_args(2 * W - 2, parity=False)["host_base"]
        slot = self.slot_elems * 2
        ipc = (self.dev_mem_dptr, self.order, self.pos, self.err,
               T, triton.cdiv(T, W), slot, self.flag_off, self.rank, nchan)
        tile = dict(WORLD=W, H=H, V=self.num_warps * self.platform.warp_size,
                    NT=self.nt, BM=self.block_m, num_warps=self.num_warps)
        return grid, ipc, tile, fbase

    def _launch_ppu(
        self, x, out, res, post, comb, fn, scale, base, w, dump, eps, repeat, d_only, check_errors=None
    ):
        T, H = x.shape
        W = self.world_size
        splits, block_m, num_warps, _ = self.tile_config(T)
        nchan, grid = self.launch_shape(T)
        if grid > self.max_programs:
            raise ValueError(f"grid={grid} exceeds allocated IPC flags ({self.max_programs})")
        alignment = self.platform.tensor_align(self)
        for t in (x, out, res, w):
            if t.numel() and t.data_ptr() % alignment:
                raise ValueError(f"x, out, residual and norm weight must be {alignment}B aligned")
        slot_bytes = self.slot_elems * 2
        V = num_warps * self.platform.warp_size
        nt = (H // 8) // V
        post_ready, mix_ready = self._ready_by_splits[splits]
        extra = self.platform.launch_kwargs(self, splits, num_warps)
        libs = {PPU_BULK_LIB: self.bulk_lib} if self.bulk_lib else None
        dump_on = dump.numel() > 1
        key = ("mhc_ppu", W, H, splits, block_m, num_warps, self.block_k, self.gemm_stages,
               repeat, d_only, dump_on, bool(self.bulk_lib))
        with self.platform.api.device(x.device):
            capturing = getattr(self.platform.api, "is_current_stream_capturing", None)
            if capturing is not None and capturing():
                raise RuntimeError("IPC ring signals require eager execution")
            epoch = self.call_args(2 * W - 2)
            parity, fbase = epoch["host_parity"], epoch["host_base"]
            self.last_kernel = self.launch(
                key,
                self.kernel,
                (grid,),
                x.data_ptr(), res.data_ptr(), w.data_ptr(), out.data_ptr(),
                res, post, comb, fn, scale, base, dump, self.pre_buf,
                self.partial, post_ready, mix_ready,
                self.dev_mem_dptr, self.order, self.pos, self.err,
                T, (T + W - 1) // W, slot_bytes, parity * (2 * W - 2) * slot_bytes, self.flag_off,
                self.rank, nchan, *eps, fbase, self.max_spin,
                check_errors=check_errors,
                WORLD=W, H=H, V=V, NT=nt, BM=block_m, BK=self.block_k, REPEAT=repeat,
                D_ONLY=d_only, DUMP=dump_on,
                SPLITS=splits, GEMM_STAGES=self.gemm_stages,
                num_warps=num_warps,
                launch_cooperative_grid=splits > 1,
                extern_libs=self.extern_libs(libs),
                **extra,
            )
        return out

    def _check(self, x, out):
        assert not self.closed
        T, H = x.shape
        if H != self.hidden_size or x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError(f"x must be contiguous [T, {self.hidden_size}] bf16")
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
                    raise RuntimeError("IPC ring signals require eager execution")
                grid, ipc, tile, fbase = self._hcu_launch_args(x.shape[0])
                key = ("mhc_hcu_ring_d", self.world_size, self.hidden_size, self.block_m, self.num_warps)
                self.last_kernel = self.launch(
                    key, self.rs_post, (grid,),
                    x.data_ptr(), out.data_ptr(), None, None, *ipc, fbase, self.max_spin,
                    check_errors=check_errors, D_ONLY=True,
                    extern_libs=self.extern_libs(), **tile,
                )
            return out
        z = torch.zeros(1, device=x.device, dtype=torch.float32)
        return self._launch_ppu(x, out, x, z, z, z, z, z, x, z, (0.0,) * 5, 1, True, check_errors=check_errors)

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
        dump: optional [Tl, 25] fp32 receiving the raw GEMM mix (24) and sq."""
        out = self._check(x, out)
        T, H = x.shape
        b, e = self.row_range(T)
        Tl = e - b
        if tuple(residual.shape) != (Tl, HC, H) or residual.dtype != torch.bfloat16:
            raise ValueError(f"residual must be [{Tl}, 4, {H}] bf16, got {tuple(residual.shape)}")
        if tuple(post.shape) != (Tl, HC) or tuple(comb.shape) != (Tl, HC, HC):
            raise ValueError(f"post must be [{Tl}, 4], comb [{Tl}, 4, 4]")
        for t in (residual, post, comb, norm_weight):
            if not t.is_contiguous():
                raise ValueError("tensors must be contiguous")
        if post.dtype != torch.float32 or comb.dtype != torch.float32:
            raise ValueError("post / comb must be fp32")
        if dump is not None and (dump.dtype != torch.float32 or dump.device != x.device
                                 or not dump.is_contiguous() or dump.ndim != 2
                                 or dump.shape[0] < Tl or dump.shape[1] != MIX + 1):
            raise ValueError(f"dump must be a contiguous [>={Tl}, {MIX + 1}] float32 on {x.device}, "
                             f"got {tuple(dump.shape)} {dump.dtype} on {dump.device}")
        if T == 0:
            return out
        if dump is None:
            dump = torch.zeros(1, device=x.device, dtype=torch.float32)
        if Tl == 0:  # zero-row owner: any valid addresses, never touched
            residual, post, comb = x, dump, dump
        eps = (rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, norm_eps)
        if isinstance(self.platform, MhcHcuPlatform):
            return self._launch_three_stage(
                x, out, residual, post, comb, fn, hc_scale.float(), hc_base.float(), norm_weight.bfloat16(),
                dump, eps, sinkhorn_repeat, check_errors=check_errors,
            )
        return self._launch_ppu(
            x, out, residual, post, comb, self._fn(fn), hc_scale.float(), hc_base.float(),
            norm_weight.bfloat16(), dump, eps, sinkhorn_repeat, False, check_errors=check_errors,
        )
