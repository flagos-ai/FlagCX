# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Intra-node fused collectives with norms, on a ``FusedComm``.

Ported from FlagTree ``python/tutorials/tle/10-intra-node-rs-norm-ag.py``; the kernels are
those of the tutorial with the peer access moved to FlagCX (see ``_device_ops``). Two
operations on one shared buffer:

* ``fused_rs_add_rms_norm_ag`` (``rs_norm_ag_kernel``): reduce-scatter + residual add +
  RMSNorm + all-gather for pure TP, replaces ``all_reduce(x); x, residual =
  fused_add_rms_norm(x, residual)``. gather=False stops after the norm (RS + add + RMSNorm,
  every rank keeps its rows).
* ``fused_qkv_norm_ag`` (``qkv_norm_ag_kernel``) and ``fused_qkv_norm_fp8_ag``
  (``qkv_norm_fp8_ag_kernel``): the other end of gather=False for MLA. RMSNorm q / kv of
  the scattered qkv_a output and all-gather it, replaces ``all_gather; q_a_layernorm;
  kv_a_layernorm``.

Rank r owns rows [r * chunk, min(T, (r + 1) * chunk)), chunk = ceil(T / W). Program pid
handles local rows pid, pid + G, ... of every chunk. Two-shot RS sends each partial directly to
its row owner, which sums in fp32, adds the residual and applies RMSNorm. With gather=True
the owner sends its results to every peer. Each sender has a separate data slot per phase
and a single progress flag per pid on the receiver.

On the ring path, channel c is a ring order[c] over the ranks. Program pid belongs to
channel pid % C. Ring position p:
  RS step s = 0 .. W-2   send x + received partial of chunk order[p-s-1] -> succ slot s
  owner                  slot W-2 + my x + residual, RMSNorm, keep the residual
  AG step t = 0 .. W-2   forward my normed chunk (t = 0) or the one received -> succ slot W-1+t
Every send is followed by one flag write on the successor, so the receiver waits for
flag >= base + step. Flags only grow and are written with absolute values, so calls may
launch different grids. The parity of the data slots flips every call: a predecessor that
runs ahead into call n + 1 never touches what call n still reads. Every rank must make the
same calls in the same order on one stream, with the same collective mode.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from ._device_ops import _epoch_begin, _epoch_end, dev_mem_view
from .comm import FusedComm

__all__ = ["fused_rs_add_rms_norm_ag", "fused_qkv_norm_ag", "fused_qkv_norm_fp8_ag"]


# fp8 AG: a row travels as H // 4 int32 words (four e4m3 codes each) plus one int32 (fp32 scale).
@triton.jit
def _quant_row(y, mask, FP8_MAX: tl.constexpr):
    # per-token scale = max(amax, 1e-10) / FP8_MAX
    s = tl.maximum(tl.max(tl.where(mask, tl.abs(y), 0.0)), 1e-10) / FP8_MAX
    return tl.clamp(y / s, -FP8_MAX, FP8_MAX), s


@triton.jit
def _pack_fp8(q, BLOCK_H: tl.constexpr):
    # four codes per int32; the shifted bytes do not overlap, so the sum is an OR
    c4 = tl.reshape(q.to(tl.uint8, bitcast=True).to(tl.int32), (BLOCK_H // 4, 4))
    return tl.sum(c4 << (tl.arange(0, 4) * 8)[None, :], axis=1)


@triton.jit
def _pack_bf16(y, BLOCK_N: tl.constexpr):
    # two 16-bit elements per int32 (little-endian)
    u2 = tl.reshape(y.to(tl.uint16, bitcast=True).to(tl.int32), (BLOCK_N // 2, 2))
    return tl.sum(u2 << (tl.arange(0, 2) * 16)[None, :], axis=1)


@triton.jit
def _quant_row_min_scale(y, mask, FP8_MAX: tl.constexpr, SCALE_MIN: tl.constexpr):
    s = tl.maximum(tl.max(tl.where(mask, tl.abs(y), 0.0)) / FP8_MAX, SCALE_MIN)
    return tl.clamp(y * (1.0 / s), -FP8_MAX, FP8_MAX), s


@triton.jit
def _scatter_qkv_fp8_row(
    q_fp8_32, q_scale_32, kv_32, kpe_32, kw_32, row, v, wc,
    Q4: tl.constexpr, KV2: tl.constexpr, R2: tl.constexpr, KW2: tl.constexpr,
    OFF_KV: tl.constexpr, OFF_KPE: tl.constexpr, OFF_KW: tl.constexpr, OFF_S: tl.constexpr,
    HAS_KW: tl.constexpr,
):
    tl.store(q_fp8_32 + row * Q4 + wc, v, mask=wc < Q4)
    tl.store(kv_32 + row * KV2 + (wc - OFF_KV), v, mask=(wc >= OFF_KV) & (wc < OFF_KPE))
    if R2 > 0:
        tl.store(kpe_32 + row * R2 + (wc - OFF_KPE), v, mask=(wc >= OFF_KPE) & (wc < OFF_KW))
    if HAS_KW:
        tl.store(kw_32 + row * KW2 + (wc - OFF_KW), v, mask=(wc >= OFF_KW) & (wc < OFF_S))
    tl.store(q_scale_32 + row + wc * 0, v, mask=wc == OFF_S)


@triton.jit
def _store_quant_row(q32_ptr, s32_ptr, row, v, wc, H4: tl.constexpr):
    # v: the H4 + 1 words of a received row
    tl.store(q32_ptr + row * H4 + wc, v, mask=wc < H4)
    tl.store(s32_ptr + row + wc * 0, v, mask=wc == H4)


@triton.jit
def _direct_ag_store(y, offsets, mask, rank, dev_mem, ag_pe, se, WORLD: tl.constexpr,
                     PEER_PTR: tl.constexpr, REMOTE_STORE: tl.constexpr):
    for d in range(1, WORLD):
        peer = (rank + d) % WORLD
        dst = PEER_PTR(dev_mem, peer, y.dtype, ag_pe + (d - 1) * se)
        REMOTE_STORE(dst + offsets, y, mask=mask)


@triton.jit
def _direct_ag_finish(out_ptr, mine, flag_ptr, dev_mem, flag_off, rank, ready, num_tokens, chunk, se, cols, mask,
                      err_ptr, max_spin, WORLD: tl.constexpr, WIDTH: tl.constexpr,
                      PEER_PTR: tl.constexpr, RECV_LOAD: tl.constexpr, SIGNAL: tl.constexpr, WAIT: tl.constexpr,
                      q_ptr=None, s_ptr=None, QUANT: tl.constexpr = False, BLOCK_W: tl.constexpr = 1):
    pid = tl.program_id(0)
    flags = pid * (WORLD - 1)
    for d in range(1, WORLD):
        peer = (rank + d) % WORLD
        SIGNAL(PEER_PTR(dev_mem, peer, tl.int32, flag_off + flags + d - 1), ready)
    for d in range(1, WORLD):
        if WAIT(flag_ptr + flags + (d - 1), ready, err_ptr, max_spin):
            owner = (rank + WORLD - d) % WORLD
            begin = tl.minimum(owner * chunk, num_tokens)
            rows = tl.minimum((owner + 1) * chunk, num_tokens) - begin
            for lr in range(pid, rows, tl.num_programs(0)):
                if QUANT:
                    H4: tl.constexpr = WIDTH // 4
                    wc = tl.arange(0, BLOCK_W)
                    r32 = lr.to(tl.int64) * (H4 + 1)
                    v = RECV_LOAD(mine.to(tl.pointer_type(tl.int32)) + (d - 1) * (se // 2) + r32 + wc, mask=wc <= H4)
                    _store_quant_row(q_ptr.to(tl.pointer_type(tl.int32)), s_ptr.to(tl.pointer_type(tl.int32)),
                                     (begin + lr).to(tl.int64), v, wc, H4)
                else:
                    v = RECV_LOAD(mine + (d - 1) * se + lr.to(tl.int64) * WIDTH + cols, mask=mask)
                    tl.store(out_ptr + (begin + lr).to(tl.int64) * WIDTH + cols, v, mask=mask)


@triton.jit
def _ring_ag_finish(out_ptr, mine, nxt, my_flag, succ_flag, ring, p, base, num_tokens, chunk, se, cols, mask,
                    err_ptr, max_spin, WORLD: tl.constexpr, WIDTH: tl.constexpr, RECV_LOAD: tl.constexpr,
                    REMOTE_STORE: tl.constexpr, SIGNAL: tl.constexpr, WAIT: tl.constexpr, q_ptr=None, s_ptr=None,
                    QUANT: tl.constexpr = False, BLOCK_W: tl.constexpr = 1):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    SIGNAL(succ_flag, base + 1)

    ok = tl.full((), True, tl.int1)
    for t in range(1, WORLD):
        if ok:
            ok = WAIT(my_flag, base + t, err_ptr, max_spin)
            if ok:
                k = tl.load(ring + (p + WORLD - t) % WORLD)
                b = tl.minimum(k * chunk, num_tokens)
                n = tl.minimum((k + 1) * chunk, num_tokens) - b
                for lr in range(pid, n, G):
                    if QUANT:
                        H4: tl.constexpr = WIDTH // 4
                        wc = tl.arange(0, BLOCK_W)
                        r32 = lr.to(tl.int64) * (H4 + 1)
                        v = RECV_LOAD(mine.to(tl.pointer_type(tl.int32)) + (t - 1) * (se // 2) + r32 + wc, mask=wc <= H4)
                        _store_quant_row(q_ptr.to(tl.pointer_type(tl.int32)), s_ptr.to(tl.pointer_type(tl.int32)),
                                         (b + lr).to(tl.int64), v, wc, H4)
                        if t < WORLD - 1:
                            REMOTE_STORE(nxt.to(tl.pointer_type(tl.int32)) + t * (se // 2) + r32 + wc, v, mask=wc <= H4)
                    else:
                        row = lr.to(tl.int64) * WIDTH
                        v = RECV_LOAD(mine + (t - 1) * se + row + cols, mask=mask)
                        tl.store(out_ptr + (b + lr).to(tl.int64) * WIDTH + cols, v, mask=mask)
                        if t < WORLD - 1:
                            REMOTE_STORE(nxt + t * se + row + cols, v, mask=mask)
                if t < WORLD - 1:
                    SIGNAL(succ_flag, base + t + 1)


@triton.jit(do_not_specialize=[
    "num_tokens", "chunk", "slot_elems", "parity_elems", "flag_off", "host_parity", "host_base", "rank", "nchan",
    "eps", "max_spin", "dev_mem_ptr"
])
def rs_norm_ag_kernel(
    x_ptr,  # [T, H] partial sums
    res_ptr,  # [rows of this rank, H], updated in place
    w_ptr,  # [H]
    out_ptr,  # [T, H], may alias x; QUANT: [rows of this rank, H]
    q_ptr,  # QUANT: fp8 of the normed rows, [T, H] with DO_AG else [rows of this rank, H]
    s_ptr,  # QUANT: fp32 scale of every row of q
    buf_ptr,  # local data slots (start of the shared buffer), x dtype
    flag_ptr,  # local flags: [pid] for ring, [pid, source slot] for twoshot
    dev_mem_ptr,  # device pointer of the workspace's flagcxDevMem
    order_ptr,  # int32 [C, W], ring of every channel
    pos_ptr,  # int32 [C], my position in every ring
    err_ptr,  # int32 [1], wait timeouts
    num_tokens,
    chunk,
    slot_elems,
    flag_off,  # int32 offset of the flags in the shared buffer
    parity_elems,  # elements of one parity of data slots
    call_state_ptr,  # int32 [4] seq, base, arrivals (graph mode)
    host_parity,  # eager mode: parity and flag base of this call (int32, wraps)
    host_base,
    rank,
    nchan,
    eps,
    max_spin,
    WORLD: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TWO_SHOT: tl.constexpr,
    DO_AG: tl.constexpr,  # False: stop after the norm, out holds only my rows
    QUANT: tl.constexpr,  # per-token fp8 codes + scale of the normed rows, AG'd in place of the rows with DO_AG
    FP8_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,  # QUANT without DO_AG: scale floor of vLLM's per-token fp8 quant
    BLOCK_W: tl.constexpr,  # QUANT: >= H / 4 + 1, the int32 words of a row on the wire
    PEER_PTR: tl.constexpr,
    RECV_LOAD: tl.constexpr,
    REMOTE_STORE: tl.constexpr,
    SIGNAL: tl.constexpr,
    WAIT: tl.constexpr,
    DEVICE_EPOCH: tl.constexpr,  # graph mode
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_H)
    m = cols < H
    dt = x_ptr.dtype.element_ty
    H4: tl.constexpr = H // 4
    dev_mem = dev_mem_view(dev_mem_ptr)

    seq, parity, base = _epoch_begin(call_state_ptr, host_parity, host_base, DEVICE_EPOCH)
    pe = parity.to(tl.int64) * parity_elems
    se = slot_elems.to(tl.int64)
    mine = buf_ptr + pe
    ag_offset = (WORLD - 1) * se
    steps: tl.constexpr = 1 if TWO_SHOT else WORLD - 1

    if TWO_SHOT:
        flags = flag_ptr + pid * (WORLD - 1)
        remote_flag_off = flag_off + pid * (WORLD - 1)

        # Slot d - 1 on a receiver belongs to the source d ranks behind it.
        for d in range(1, WORLD):
            owner = (rank + d) % WORLD
            begin = tl.minimum(owner * chunk, num_tokens)
            rows = tl.minimum((owner + 1) * chunk, num_tokens) - begin
            dst = PEER_PTR(dev_mem, owner, dt, pe + (d - 1) * se)
            for lr in range(pid, rows, G):
                row = lr.to(tl.int64) * H
                v = tl.load(x_ptr + begin.to(tl.int64) * H + row + cols, mask=m)
                REMOTE_STORE(dst + row + cols, v, mask=m)
            SIGNAL(PEER_PTR(dev_mem, owner, tl.int32, remote_flag_off + d - 1), base + 1)

        all_ready = tl.full((), True, tl.int1)
        for slot in range(WORLD - 1):
            all_ready = all_ready & WAIT(flags + slot, base + 1, err_ptr, max_spin)
        if not all_ready:
            return
    else:
        c = pid % nchan
        p = tl.load(pos_ptr + c)
        ring = order_ptr + c * WORLD
        nxt_rank = tl.load(ring + (p + 1) % WORLD)
        my_flag = flag_ptr + pid
        succ_flag = PEER_PTR(dev_mem, nxt_rank, tl.int32, flag_off + pid)
        nxt = PEER_PTR(dev_mem, nxt_rank, dt, pe)

        # RS step 0: my partial sums of chunk order[p - 1] -> succ slot 0
        k = tl.load(ring + (p + WORLD - 1) % WORLD)
        b = tl.minimum(k * chunk, num_tokens)
        n = tl.minimum((k + 1) * chunk, num_tokens) - b
        for lr in range(pid, n, G):
            v = tl.load(x_ptr + (b + lr).to(tl.int64) * H + cols, mask=m)
            REMOTE_STORE(nxt + lr.to(tl.int64) * H + cols, v, mask=m)
        SIGNAL(succ_flag, base + 1)

        # RS steps 1 .. W-2: add my partial sums to the received chunk, pass it on
        ok = tl.full((), True, tl.int1)
        for s in range(1, WORLD - 1):
            if ok:
                ok = WAIT(my_flag, base + s, err_ptr, max_spin)
                if ok:
                    k = tl.load(ring + (p + 2 * WORLD - s - 1) % WORLD)
                    b = tl.minimum(k * chunk, num_tokens)
                    n = tl.minimum((k + 1) * chunk, num_tokens) - b
                    for lr in range(pid, n, G):
                        row = lr.to(tl.int64) * H
                        # written by a peer: bypass L1
                        acc = RECV_LOAD(mine + (s - 1) * se + row + cols, mask=m).to(tl.float32)
                        acc += tl.load(x_ptr + (b + lr).to(tl.int64) * H + cols, mask=m).to(tl.float32)
                        REMOTE_STORE(nxt + s * se + row + cols, acc.to(dt), mask=m)
                    SIGNAL(succ_flag, base + s + 1)
        if not ok:
            return

        # owner: the last hop brings the sum of the other W - 1 ranks of my rows
        if not WAIT(my_flag, base + WORLD - 1, err_ptr, max_spin):
            return

    mb = tl.minimum(rank * chunk, num_tokens)
    mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
    w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
    for lr in range(pid, mn, G):
        row = lr.to(tl.int64) * H
        g = (mb + lr).to(tl.int64) * H
        x = tl.load(x_ptr + g + cols, mask=m, other=0.0).to(tl.float32)
        if TWO_SHOT:
            for slot in range(WORLD - 1):
                x += RECV_LOAD(mine + slot * se + row + cols, mask=m).to(tl.float32)
        else:
            x += RECV_LOAD(mine + (WORLD - 2) * se + row + cols, mask=m).to(tl.float32)
        x += tl.load(res_ptr + row + cols, mask=m, other=0.0).to(tl.float32)
        rrms = 1 / tl.sqrt(tl.sum(x * x) / H + eps)
        tl.store(res_ptr + row + cols, x.to(dt), mask=m)
        y = (x * rrms * w).to(dt)
        if QUANT and not DO_AG:
            tl.store(out_ptr + row + cols, y, mask=m)
            q, sc = _quant_row_min_scale(y.to(tl.float32), m, FP8_MAX, SCALE_MIN)
            tl.store(q_ptr + row + cols, q.to(q_ptr.dtype.element_ty), mask=m)
            tl.store(s_ptr + lr, sc)
        elif QUANT:
            tl.store(out_ptr + row + cols, y, mask=m)
            q, sc = _quant_row(y.to(tl.float32), m, FP8_MAX)
            words = _pack_fp8(q.to(q_ptr.dtype.element_ty), BLOCK_H)
            wi = tl.arange(0, BLOCK_H // 4)
            wm = wi < H4
            r32 = lr.to(tl.int64) * (H4 + 1)
            tl.store(q_ptr.to(tl.pointer_type(tl.int32)) + (mb + lr).to(tl.int64) * H4 + wi, words, mask=wm)
            tl.store(s_ptr + mb + lr, sc)
            scale_word = sc.to(tl.int32, bitcast=True)
            if TWO_SHOT:
                _direct_ag_store(words, r32 + wi, wm, rank, dev_mem, (pe + ag_offset) // 2, se // 2, WORLD,
                                 PEER_PTR, REMOTE_STORE)
                _direct_ag_store(scale_word, r32 + H4, True, rank, dev_mem, (pe + ag_offset) // 2, se // 2, WORLD,
                                 PEER_PTR, REMOTE_STORE)
            else:
                nxt32 = nxt.to(tl.pointer_type(tl.int32)) + ag_offset // 2
                REMOTE_STORE(nxt32 + r32 + wi, words, mask=wm)
                REMOTE_STORE(nxt32 + r32 + H4, scale_word, mask=True)
        elif DO_AG:
            tl.store(out_ptr + g + cols, y, mask=m)
            if TWO_SHOT:
                _direct_ag_store(y, row + cols, m, rank, dev_mem, pe + ag_offset, se, WORLD, PEER_PTR,
                                 REMOTE_STORE)
            else:
                REMOTE_STORE(nxt + ag_offset + row + cols, y, mask=m)
        else:
            tl.store(out_ptr + row + cols, y, mask=m)

    if DO_AG:
        if TWO_SHOT:
            _direct_ag_finish(out_ptr, mine + ag_offset, flag_ptr, dev_mem, flag_off, rank, base + 2, num_tokens,
                              chunk, se, cols, m, err_ptr, max_spin, WORLD, H, PEER_PTR, RECV_LOAD, SIGNAL,
                              WAIT, q_ptr, s_ptr, QUANT, BLOCK_W)
        else:
            _ring_ag_finish(out_ptr, mine + ag_offset, nxt + ag_offset, my_flag, succ_flag, ring, p, base + steps,
                            num_tokens, chunk, se, cols, m, err_ptr, max_spin, WORLD, H, RECV_LOAD, REMOTE_STORE,
                            SIGNAL, WAIT, q_ptr, s_ptr, QUANT, BLOCK_W)
        _epoch_end(call_state_ptr, seq, base, 2 * steps, DEVICE_EPOCH)
    else:
        _epoch_end(call_state_ptr, seq, base, steps, DEVICE_EPOCH)


@triton.jit(do_not_specialize=[
    "num_tokens", "chunk", "slot_elems", "parity_elems", "flag_off", "host_parity", "host_base", "rank", "nchan",
    "q_eps", "kv_eps", "max_spin", "dev_mem_ptr"
])
def qkv_norm_ag_kernel(
    x_ptr,  # [rows of this rank, D] qkv_a output: [q | kv | rest]
    qw_ptr,  # [Q]
    kvw_ptr,  # [KV]
    out_ptr,  # [T, D]
    buf_ptr,  # local data slots (start of the shared buffer), out dtype
    flag_ptr,  # local flags: [pid] for ring, [pid, source slot] for twoshot
    dev_mem_ptr,  # device pointer of the workspace's flagcxDevMem
    order_ptr,  # int32 [C, W], ring of every channel
    pos_ptr,  # int32 [C], my position in every ring
    err_ptr,  # int32 [1], wait timeouts
    num_tokens,
    chunk,
    slot_elems,
    flag_off,
    parity_elems,  # elements of one parity of data slots
    call_state_ptr,  # int32 [4] seq, base, arrivals (graph mode)
    host_parity,  # eager mode: parity and flag base of this call (int32, wraps)
    host_base,
    rank,
    nchan,
    q_eps,
    kv_eps,
    max_spin,
    WORLD: tl.constexpr,
    TWO_SHOT: tl.constexpr,
    D: tl.constexpr,
    Q: tl.constexpr,
    KV: tl.constexpr,
    BLOCK: tl.constexpr,
    PEER_PTR: tl.constexpr,
    RECV_LOAD: tl.constexpr,
    REMOTE_STORE: tl.constexpr,
    SIGNAL: tl.constexpr,
    WAIT: tl.constexpr,
    DEVICE_EPOCH: tl.constexpr,  # graph mode
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    in_row = cols < D
    is_q = cols < Q
    is_kv = (cols >= Q) & (cols < Q + KV)
    dt = out_ptr.dtype.element_ty
    dev_mem = dev_mem_view(dev_mem_ptr)

    seq, parity, base = _epoch_begin(call_state_ptr, host_parity, host_base, DEVICE_EPOCH)
    pe = parity.to(tl.int64) * parity_elems
    se = slot_elems.to(tl.int64)
    mine = buf_ptr + pe
    if not TWO_SHOT:
        c = pid % nchan
        p = tl.load(pos_ptr + c)
        ring = order_ptr + c * WORLD
        nxt_rank = tl.load(ring + (p + 1) % WORLD)
        my_flag = flag_ptr + pid
        succ_flag = PEER_PTR(dev_mem, nxt_rank, tl.int32, flag_off + pid)
        nxt = PEER_PTR(dev_mem, nxt_rank, dt, pe)

    wq = tl.load(qw_ptr + cols, mask=is_q, other=0.0).to(tl.float32)
    wkv = tl.load(kvw_ptr + (cols - Q), mask=is_kv, other=0.0).to(tl.float32)
    w = tl.where(is_q, wq, wkv)

    mb = tl.minimum(rank * chunk, num_tokens)
    mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
    for lr in range(pid, mn, G):
        x = tl.load(x_ptr + lr.to(tl.int64) * D + cols, mask=in_row, other=0.0).to(tl.float32)
        xx = x * x
        rq = 1 / tl.sqrt(tl.sum(tl.where(is_q, xx, 0.0)) / Q + q_eps)
        rkv = 1 / tl.sqrt(tl.sum(tl.where(is_kv, xx, 0.0)) / KV + kv_eps)
        y = tl.where(is_q, x * rq * w, tl.where(is_kv, x * rkv * w, x)).to(dt)
        tl.store(out_ptr + (mb + lr).to(tl.int64) * D + cols, y, mask=in_row)
        if TWO_SHOT:
            _direct_ag_store(y, lr.to(tl.int64) * D + cols, in_row, rank, dev_mem, pe, se, WORLD,
                             PEER_PTR, REMOTE_STORE)
        else:
            REMOTE_STORE(nxt + lr.to(tl.int64) * D + cols, y, mask=in_row)
    if TWO_SHOT:
        _direct_ag_finish(out_ptr, mine, flag_ptr, dev_mem, flag_off, rank, base + 1, num_tokens, chunk, se, cols,
                          in_row, err_ptr, max_spin, WORLD, D, PEER_PTR, RECV_LOAD, SIGNAL, WAIT)
        _epoch_end(call_state_ptr, seq, base, 1, DEVICE_EPOCH)
    else:
        _ring_ag_finish(out_ptr, mine, nxt, my_flag, succ_flag, ring, p, base, num_tokens, chunk, se, cols,
                        in_row, err_ptr, max_spin, WORLD, D, RECV_LOAD, REMOTE_STORE, SIGNAL, WAIT)
        _epoch_end(call_state_ptr, seq, base, WORLD - 1, DEVICE_EPOCH)


@triton.jit(do_not_specialize=[
    "num_tokens", "chunk", "slot_words", "parity_words", "flag_off", "host_parity", "host_base", "rank", "nchan",
    "q_eps", "kv_eps", "max_spin", "dev_mem_ptr"
])
def qkv_norm_fp8_ag_kernel(
    qkv_ptr,  # [rows of this rank, Q + KV + R_PE] bf16/fp16
    kw_ptr,  # [rows of this rank, KW] bf16/fp16 (unused if not HAS_KW)
    qw_ptr,  # [Q]
    kvw_ptr,  # [KV]
    q_fp8_ptr,  # [T, Q] float8_e4m3fn
    q_scale_ptr,  # [T, 1] float32
    kv_ptr,  # [T, KV] dt
    kpe_ptr,  # [T, R_PE] dt
    kw_out_ptr,  # [T, KW] dt (unused if not HAS_KW)
    buf32_ptr,  # local data slots viewed as int32
    flag_ptr,  # local flags: [pid] for ring, [pid, source slot] for twoshot
    dev_mem_ptr,  # device pointer of the workspace's flagcxDevMem
    order_ptr,  # int32 [C, W], ring of every channel
    pos_ptr,  # int32 [C], my position in every ring
    err_ptr,  # int32 [1], wait timeouts
    num_tokens,
    chunk,
    slot_words,  # int32 words per peer slot
    flag_off,
    parity_words,  # int32 words of one parity of data slots
    call_state_ptr,  # int32 [4] seq, base, arrivals (graph mode)
    host_parity,  # eager mode: parity and flag base of this call (int32, wraps)
    host_base,
    rank,
    nchan,
    q_eps,
    kv_eps,
    max_spin,
    WORLD: tl.constexpr,
    TWO_SHOT: tl.constexpr,
    Q: tl.constexpr,
    KV: tl.constexpr,
    R_PE: tl.constexpr,
    KW: tl.constexpr,
    HAS_KW: tl.constexpr,
    ROW_W: tl.constexpr,  # 16B-aligned int32 words per wire row
    BLOCK_Q: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_R2: tl.constexpr,
    BLOCK_KW2: tl.constexpr,
    BLOCK_W: tl.constexpr,
    FP8_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    PEER_PTR: tl.constexpr,
    RECV_LOAD: tl.constexpr,
    REMOTE_STORE: tl.constexpr,
    SIGNAL: tl.constexpr,
    WAIT: tl.constexpr,
    DEVICE_EPOCH: tl.constexpr,  # graph mode
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    dt = kv_ptr.dtype.element_ty
    qt = q_fp8_ptr.dtype.element_ty

    QKV_STRIDE: tl.constexpr = Q + KV + R_PE
    Q4: tl.constexpr = Q // 4
    KV2: tl.constexpr = KV // 2
    R2: tl.constexpr = R_PE // 2
    KW2: tl.constexpr = KW // 2
    OFF_Q: tl.constexpr = 0
    OFF_KV: tl.constexpr = Q4
    OFF_KPE: tl.constexpr = Q4 + KV2
    OFF_KW: tl.constexpr = Q4 + KV2 + R2
    OFF_S: tl.constexpr = Q4 + KV2 + R2 + KW2

    dev_mem = dev_mem_view(dev_mem_ptr)
    seq, parity, base = _epoch_begin(call_state_ptr, host_parity, host_base, DEVICE_EPOCH)
    pe_w = parity.to(tl.int64) * parity_words
    se_w = slot_words.to(tl.int64)
    mine_w = buf32_ptr + pe_w
    if not TWO_SHOT:
        c = pid % nchan
        p = tl.load(pos_ptr + c)
        ring = order_ptr + c * WORLD
        nxt_rank = tl.load(ring + (p + 1) % WORLD)
        my_flag = flag_ptr + pid
        succ_flag = PEER_PTR(dev_mem, nxt_rank, tl.int32, flag_off + pid)
        nxt_w = PEER_PTR(dev_mem, nxt_rank, tl.int32, pe_w)

    q_fp8_32 = q_fp8_ptr.to(tl.pointer_type(tl.int32))
    q_scale_32 = q_scale_ptr.to(tl.pointer_type(tl.int32))
    kv_32 = kv_ptr.to(tl.pointer_type(tl.int32))
    kpe_32 = kpe_ptr.to(tl.pointer_type(tl.int32))
    kw_out_32 = kw_out_ptr.to(tl.pointer_type(tl.int32))
    qkv_32 = qkv_ptr.to(tl.pointer_type(tl.int32))
    kw_in_32 = kw_ptr.to(tl.pointer_type(tl.int32))

    qc = tl.arange(0, BLOCK_Q)
    qm = qc < Q
    qi = tl.arange(0, BLOCK_Q // 4)
    qm4 = qi < Q4
    wq = tl.load(qw_ptr + qc, mask=qm, other=0.0).to(tl.float32)

    kvc = tl.arange(0, BLOCK_KV)
    kvm = kvc < KV
    kvi = tl.arange(0, BLOCK_KV // 2)
    kvm2 = kvi < KV2
    wkv = tl.load(kvw_ptr + kvc, mask=kvm, other=0.0).to(tl.float32)

    ri = tl.arange(0, BLOCK_R2)
    rm = ri < R2
    kwi = tl.arange(0, BLOCK_KW2)
    kwm = kwi < KW2

    mb = tl.minimum(rank * chunk, num_tokens)
    mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
    for lr in range(pid, mn, G):
        lr64 = lr.to(tl.int64)
        g_row = (mb + lr).to(tl.int64)
        r_w = lr64 * ROW_W

        # q_c: FP32 RMSNorm -> per-token FP8 quant
        x_q = tl.load(qkv_ptr + lr64 * QKV_STRIDE + qc, mask=qm, other=0.0).to(tl.float32)
        rq = tl.rsqrt(tl.sum(x_q * x_q) / Q + q_eps)
        q_val, q_sc = _quant_row_min_scale(x_q * rq * wq, qm, FP8_MAX, SCALE_MIN)
        q_words = _pack_fp8(q_val.to(qt), BLOCK_Q)
        sc_word = q_sc.to(tl.int32, bitcast=True)
        tl.store(q_fp8_32 + g_row * Q4 + qi, q_words, mask=qm4)
        tl.store(q_scale_ptr + g_row, q_sc)

        # kv_c: FP32 RMSNorm -> BF16/FP16
        x_kv = tl.load(qkv_ptr + lr64 * QKV_STRIDE + Q + kvc, mask=kvm, other=0.0).to(tl.float32)
        rkv = tl.rsqrt(tl.sum(x_kv * x_kv) / KV + kv_eps)
        kv_words = _pack_bf16((x_kv * rkv * wkv).to(dt), BLOCK_KV)
        tl.store(kv_32 + g_row * KV2 + kvi, kv_words, mask=kvm2)

        # k_pe: passthrough BF16/FP16 as int32 words
        if R2 > 0:
            kpe_words = tl.load(qkv_32 + lr64 * (QKV_STRIDE // 2) + (Q + KV) // 2 + ri, mask=rm)
            tl.store(kpe_32 + g_row * R2 + ri, kpe_words, mask=rm)

        # kw (optional indexer wk_weights_proj): passthrough BF16/FP16 as int32 words
        if HAS_KW:
            kw_words = tl.load(kw_in_32 + lr64 * KW2 + kwi, mask=kwm)
            tl.store(kw_out_32 + g_row * KW2 + kwi, kw_words, mask=kwm)

        if TWO_SHOT:
            for d in range(1, WORLD):
                peer = (rank + d) % WORLD
                dst = PEER_PTR(dev_mem, peer, tl.int32, pe_w + (d - 1) * se_w) + r_w
                REMOTE_STORE(dst + OFF_Q + qi, q_words, mask=qm4)
                REMOTE_STORE(dst + OFF_KV + kvi, kv_words, mask=kvm2)
                if R2 > 0:
                    REMOTE_STORE(dst + OFF_KPE + ri, kpe_words, mask=rm)
                if HAS_KW:
                    REMOTE_STORE(dst + OFF_KW + kwi, kw_words, mask=kwm)
                REMOTE_STORE(dst + OFF_S, sc_word, mask=True)
        else:
            dst = nxt_w + r_w
            REMOTE_STORE(dst + OFF_Q + qi, q_words, mask=qm4)
            REMOTE_STORE(dst + OFF_KV + kvi, kv_words, mask=kvm2)
            if R2 > 0:
                REMOTE_STORE(dst + OFF_KPE + ri, kpe_words, mask=rm)
            if HAS_KW:
                REMOTE_STORE(dst + OFF_KW + kwi, kw_words, mask=kwm)
            REMOTE_STORE(dst + OFF_S, sc_word, mask=True)

    wc = tl.arange(0, BLOCK_W)
    if TWO_SHOT:
        flags = pid * (WORLD - 1)
        for d in range(1, WORLD):
            peer = (rank + d) % WORLD
            SIGNAL(PEER_PTR(dev_mem, peer, tl.int32, flag_off + flags + d - 1), base + 1)
        for d in range(1, WORLD):
            if WAIT(flag_ptr + flags + (d - 1), base + 1, err_ptr, max_spin):
                owner = (rank + WORLD - d) % WORLD
                begin = tl.minimum(owner * chunk, num_tokens)
                rows = tl.minimum((owner + 1) * chunk, num_tokens) - begin
                for lr in range(pid, rows, G):
                    r_w = lr.to(tl.int64) * ROW_W
                    v = RECV_LOAD(mine_w + (d - 1) * se_w + r_w + wc, mask=wc <= OFF_S)
                    _scatter_qkv_fp8_row(q_fp8_32, q_scale_32, kv_32, kpe_32, kw_out_32, (begin + lr).to(tl.int64), v, wc,
                                         Q4, KV2, R2, KW2, OFF_KV, OFF_KPE, OFF_KW, OFF_S, HAS_KW)
        _epoch_end(call_state_ptr, seq, base, 1, DEVICE_EPOCH)
    else:
        SIGNAL(succ_flag, base + 1)
        ok = tl.full((), True, tl.int1)
        for t in range(1, WORLD):
            if ok:
                ok = WAIT(my_flag, base + t, err_ptr, max_spin)
                if ok:
                    k = tl.load(ring + (p + WORLD - t) % WORLD)
                    b = tl.minimum(k * chunk, num_tokens)
                    n = tl.minimum((k + 1) * chunk, num_tokens) - b
                    for lr in range(pid, n, G):
                        r_w = lr.to(tl.int64) * ROW_W
                        v = RECV_LOAD(mine_w + (t - 1) * se_w + r_w + wc, mask=wc <= OFF_S)
                        _scatter_qkv_fp8_row(q_fp8_32, q_scale_32, kv_32, kpe_32, kw_out_32, (b + lr).to(tl.int64), v, wc,
                                             Q4, KV2, R2, KW2, OFF_KV, OFF_KPE, OFF_KW, OFF_S, HAS_KW)
                        if t < WORLD - 1:
                            REMOTE_STORE(nxt_w + t * se_w + r_w + wc, v, mask=wc <= OFF_S)
                    if t < WORLD - 1:
                        SIGNAL(succ_flag, base + t + 1)
        _epoch_end(call_state_ptr, seq, base, WORLD - 1, DEVICE_EPOCH)


# ---- launchers ----


class fused_rs_add_rms_norm_ag:
    """Fused RS and norm with optional AG using the communicator's collective mode.

    gather=True (default): RS + add + RMSNorm + AG, replaces all_reduce + add norm.
    gather=False: RS + add + RMSNorm only, every rank keeps its normed rows.
    quant=True, gather=True: the AG carries per-token float8_e4m3fn codes of the normed rows and
    their fp32 scale, max(amax, 1e-10) / 448, instead of the rows: half the bytes. Returns
    (out, q, scale); out holds only the normed rows of this rank, q is [T, H], scale [T, 1].
    quant=True, gather=False: also quantizes the normed rows of this rank like vLLM's per-token fp8
    quant, scale max(amax / 448, 1 / (448 * 512)), to feed an fp8 GEMM. q is [e - b, H], scale [e - b, 1].
    """

    @staticmethod
    def parity_bytes(world_size: int, max_tokens: int, hidden_size: int, dtype: torch.dtype) -> int:
        # 2W - 2 slots of ceil(max_tokens / W) rows
        elt = torch.empty((), dtype=dtype).element_size()
        return (2 * world_size - 2) * triton.cdiv(max_tokens, world_size) * hidden_size * elt

    def __init__(self, comm: FusedComm, max_tokens: int, hidden_size: int, dtype: torch.dtype = torch.bfloat16):
        W = comm.world_size
        if self.parity_bytes(W, max_tokens, hidden_size, dtype) > comm.parity_bytes:
            raise ValueError("comm buffer too small for this op")
        self.comm, self.hidden_size, self.dtype, self.max_tokens = comm, hidden_size, dtype, max_tokens
        self.slot_elems = triton.cdiv(max_tokens, W) * hidden_size
        self.parity_elems = comm.parity_bytes // torch.empty((), dtype=dtype).element_size()
        self.data = comm.data(dtype)

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor] = None,
        gather: bool = True,
        quant: bool = False,
        q: Optional[torch.Tensor] = None,
        scale: Optional[torch.Tensor] = None,
        check_errors: Optional[bool] = None,
    ):
        """x: [T, H] partial sums, residual: this rank's rows (updated in place).
        gather=True: returns the normed full [T, H], written into x unless `out` is given.
        gather=False: returns the normed rows of this rank [e - b, H], written into
        x[b:e] unless `out` is given.
        quant=True: returns (out [e - b, H], q float8_e4m3fn, scale float32), q / scale hold T rows with
        gather else e - b."""
        comm = self.comm
        T, H = x.shape
        W = comm.world_size
        b, e = comm.row_range(T)
        if H != self.hidden_size or x.dtype != self.dtype:
            raise ValueError(f"expected [*, {self.hidden_size}] {self.dtype}, got {tuple(x.shape)} {x.dtype}")
        if T > self.max_tokens:
            raise ValueError(f"{T} tokens > max_tokens {self.max_tokens}")
        if (tuple(residual.shape) != (e - b, H) or residual.dtype != self.dtype
                or residual.device != x.device):
            raise ValueError(f"residual must hold rows [{b}, {e}) of {self.dtype} on {x.device}, "
                             f"got {tuple(residual.shape)} {residual.dtype}")
        if (tuple(weight.shape) != (H,) or weight.dtype != self.dtype or weight.device != x.device):
            raise ValueError(f"weight must be [{H}] {self.dtype} on {x.device}, "
                             f"got {tuple(weight.shape)} {weight.dtype}")
        if not (x.is_contiguous() and residual.is_contiguous() and weight.is_contiguous()):
            raise ValueError("tensors must be contiguous")
        if quant and not comm.platform.fp8_supported:
            raise NotImplementedError(f"{comm.platform.name}: fp8 quant AG is only enabled on fp8_supported platforms")
        if quant and gather and not (x.element_size() == 2 and H % 4 == 0):
            # a row is H / 4 int32 words + a scale, and has to fit the H 16-bit elements of a slot row
            raise ValueError("quant AG needs a 16-bit x and H % 4 == 0")
        full = gather and not quant
        if out is None:
            out = x if full else x[b:e]
        elif (tuple(out.shape) != ((T, H) if full else (e - b, H)) or out.dtype != self.dtype
              or out.device != x.device or not out.is_contiguous()):
            raise ValueError(f"bad out {tuple(out.shape)} {out.dtype} on {out.device}")
        if quant:
            rows = T if gather else e - b
            q = torch.empty((rows, H), dtype=torch.float8_e4m3fn, device=x.device) if q is None else q
            scale = torch.empty((rows, 1), dtype=torch.float32, device=x.device) if scale is None else scale
            if (tuple(q.shape) != (rows, H) or q.dtype != torch.float8_e4m3fn or q.device != x.device
                    or not q.is_contiguous()):
                raise ValueError(f"q must be a contiguous [{rows}, {H}] float8_e4m3fn on {x.device}")
            if (tuple(scale.shape) != (rows, 1) or scale.dtype != torch.float32 or scale.device != x.device
                    or not scale.is_contiguous()):
                raise ValueError(f"scale must be a contiguous [{rows}, 1] float32 on {x.device}")
        if T == 0:
            return (out, q, scale) if quant else out

        nchan, grid = comm.launch_shape(T)
        steps = 1 if comm.mode == "twoshot" else W - 1
        chunk = triton.cdiv(T, W)
        epoch = comm.call_args(2 * steps if gather else steps)
        BLOCK_H = triton.next_power_of_2(H)
        fp8_max = torch.finfo(torch.float8_e4m3fn).max if quant else 1.0
        num_warps = comm.platform.num_warps(BLOCK_H)
        active = triton.cdiv(T, chunk) if (quant and not gather) else W
        key = ("rs_norm_ag", self.dtype, H, gather, quant, active, comm.mode, comm.cuda_graph, num_warps)
        comm.launch(
            key,
            comm.platform.kernel(rs_norm_ag_kernel),
            (grid, ),
            x,
            residual if residual.numel() else x,
            weight,
            out if out.numel() else x,
            q if quant and q.numel() else x,
            scale if quant and scale.numel() else x,
            self.data,
            comm.flags,
            comm.dev_mem_dptr,
            comm.order,
            comm.pos,
            comm.err,
            check_errors=check_errors,
            num_tokens=T,
            chunk=chunk,
            slot_elems=self.slot_elems,
            parity_elems=self.parity_elems,
            flag_off=comm.flag_off,
            rank=comm.rank,
            nchan=nchan,
            eps=eps,
            max_spin=comm.max_spin,
            WORLD=W,
            H=H,
            BLOCK_H=BLOCK_H,
            DO_AG=gather,
            QUANT=quant,
            FP8_MAX=fp8_max,
            SCALE_MIN=1.0 / (fp8_max * 512.0),
            BLOCK_W=triton.next_power_of_2(H // 4 + 1),
            num_warps=num_warps,
            **epoch,
            **comm.launch_args(),
            extern_libs=comm.extern_libs(),
        )
        return (out, q, scale) if quant else out


class fused_qkv_norm_ag:
    """Launcher of ``qkv_norm_ag_kernel`` on a ``FusedComm``.

    The qkv_a output of MLA attention when its input is scattered: every rank holds the rows
    row_range(T, W, rank) of [T, D] = [q | kv | rest], q has q_dim columns, kv kv_dim.
    RMSNorm q and kv of those rows (rest, e.g. k_pe, is copied as is) and all-gather them.
    """

    @staticmethod
    def parity_bytes(world_size: int, max_tokens: int, row_dim: int, dtype: torch.dtype) -> int:
        # W - 1 slots of ceil(max_tokens / W) rows
        elt = torch.empty((), dtype=dtype).element_size()
        return (world_size - 1) * triton.cdiv(max_tokens, world_size) * row_dim * elt

    def __init__(self, comm: FusedComm, max_tokens: int, q_dim: int, kv_dim: int, row_dim: int,
                 dtype: torch.dtype = torch.bfloat16):
        W = comm.world_size
        if q_dim <= 0 or kv_dim <= 0 or q_dim + kv_dim > row_dim:
            raise ValueError(f"bad split q {q_dim} + kv {kv_dim} of {row_dim}")
        if self.parity_bytes(W, max_tokens, row_dim, dtype) > comm.parity_bytes:
            raise ValueError("comm buffer too small for this op")
        self.comm, self.dtype, self.max_tokens = comm, dtype, max_tokens
        self.q_dim, self.kv_dim, self.row_dim = q_dim, kv_dim, row_dim
        self.slot_elems = triton.cdiv(max_tokens, W) * row_dim
        self.parity_elems = comm.parity_bytes // torch.empty((), dtype=dtype).element_size()
        self.data = comm.data(dtype)

    def __call__(
        self,
        x: torch.Tensor,
        num_tokens: int,
        q_weight: torch.Tensor,
        q_eps: float,
        kv_weight: torch.Tensor,
        kv_eps: float,
        out: Optional[torch.Tensor] = None,
        check_errors: Optional[bool] = None,
    ) -> torch.Tensor:
        """x: [e - b, D] rows of this rank, num_tokens: T of the whole batch (same on every
        rank). Returns [T, D] with q and kv normed, in `out` if given."""
        comm = self.comm
        T, D, W = num_tokens, self.row_dim, comm.world_size
        b, e = comm.row_range(T)
        if tuple(x.shape) != (e - b, D) or x.dtype != self.dtype:
            raise ValueError(f"x must be rows [{b}, {e}) of [*, {D}] {self.dtype}, got {tuple(x.shape)} {x.dtype}")
        if T > self.max_tokens:
            raise ValueError(f"{T} tokens > max_tokens {self.max_tokens}")
        if q_weight.numel() != self.q_dim or kv_weight.numel() != self.kv_dim:
            raise ValueError("weights do not match q_dim / kv_dim")
        if out is None:
            out = torch.empty((T, D), dtype=self.dtype, device=x.device)
        elif (out.dtype != self.dtype or out.device != x.device
              or tuple(out.shape) != (T, D) or not out.is_contiguous()):
            raise ValueError(f"out must be a contiguous [{T}, {D}] {self.dtype} on {x.device}")
        if not (x.is_contiguous() and q_weight.is_contiguous() and kv_weight.is_contiguous()):
            raise ValueError("tensors must be contiguous")
        if T == 0:
            return out

        epoch = comm.call_args(1 if comm.mode == "twoshot" else W - 1)
        nchan, grid = comm.launch_shape(T)
        BLOCK = triton.next_power_of_2(D)
        num_warps = comm.platform.num_warps(BLOCK)
        key = ("qkv_norm_ag", self.dtype, self.q_dim, self.kv_dim, D, comm.mode, comm.cuda_graph, num_warps)
        comm.launch(
            key,
            comm.platform.kernel(qkv_norm_ag_kernel),
            (grid, ),
            x if x.numel() else out,
            q_weight,
            kv_weight,
            out,
            self.data,
            comm.flags,
            comm.dev_mem_dptr,
            comm.order,
            comm.pos,
            comm.err,
            check_errors=check_errors,
            num_tokens=T,
            chunk=triton.cdiv(T, W),
            slot_elems=self.slot_elems,
            parity_elems=self.parity_elems,
            flag_off=comm.flag_off,
            rank=comm.rank,
            nchan=nchan,
            q_eps=q_eps,
            kv_eps=kv_eps,
            max_spin=comm.max_spin,
            WORLD=W,
            D=D,
            Q=self.q_dim,
            KV=self.kv_dim,
            BLOCK=BLOCK,
            num_warps=num_warps,
            **epoch,
            **comm.launch_args(),
            extern_libs=comm.extern_libs(),
        )
        return out


class fused_qkv_norm_fp8_ag:
    """HCU FP8 launcher of ``qkv_norm_fp8_ag_kernel`` on a ``FusedComm``.

    Each rank holds its local rows [b, e) of qkv_a ([e - b, Q + KV + R_pe], 16-bit) and optional
    indexer kw ([e - b, KW], 16-bit). RMSNorm + per-token FP8 quantizes q_c, RMSNorms kv_c (bf16),
    passes k_pe and kw through (bf16), all-gathers them in one 16B-aligned int32 wire row, and
    scatters directly into contiguous per-field outputs (q_fp8, q_scale, kv_out, kpe_out, kw_out).
    """

    @staticmethod
    def row_words(q_dim: int, kv_dim: int, kpe_dim: int, kw_dim: int = 0) -> int:
        raw = q_dim // 4 + kv_dim // 2 + kpe_dim // 2 + kw_dim // 2 + 1
        return triton.cdiv(raw, 4) * 4

    @staticmethod
    def parity_bytes(world_size: int, max_tokens: int, q_dim: int, kv_dim: int, kpe_dim: int,
                     kw_dim: int = 0) -> int:
        rw = fused_qkv_norm_fp8_ag.row_words(q_dim, kv_dim, kpe_dim, kw_dim)
        return (world_size - 1) * triton.cdiv(max_tokens, world_size) * rw * 4

    def __init__(self, comm: FusedComm, max_tokens: int, q_dim: int, kv_dim: int, kpe_dim: int,
                 kw_dim: int = 0, dtype: torch.dtype = torch.bfloat16):
        if not comm.platform.fp8_supported:
            raise NotImplementedError(f"{comm.platform.name}: fused_qkv_norm_fp8_ag is only enabled on fp8_supported platforms")
        W = comm.world_size
        if torch.empty((), dtype=dtype).element_size() != 2:
            raise ValueError(f"fused_qkv_norm_fp8_ag needs a 16-bit dtype, got {dtype}")
        if q_dim <= 0 or kv_dim <= 0 or kpe_dim < 0 or kw_dim < 0:
            raise ValueError(f"bad dims q={q_dim} kv={kv_dim} kpe={kpe_dim} kw={kw_dim}")
        if q_dim % 4 or kv_dim % 2 or kpe_dim % 2 or kw_dim % 2:
            raise ValueError(f"alignment: q%4==0 and kv,kpe,kw%2==0 required, got {q_dim},{kv_dim},{kpe_dim},{kw_dim}")
        if self.parity_bytes(W, max_tokens, q_dim, kv_dim, kpe_dim, kw_dim) > comm.parity_bytes:
            raise ValueError("comm buffer too small for this op")
        self.comm, self.dtype, self.max_tokens = comm, dtype, max_tokens
        self.q_dim, self.kv_dim, self.kpe_dim, self.kw_dim = q_dim, kv_dim, kpe_dim, kw_dim
        self.qkv_dim = q_dim + kv_dim + kpe_dim
        self._row_words = self.row_words(q_dim, kv_dim, kpe_dim, kw_dim)
        self.slot_words = triton.cdiv(max_tokens, W) * self._row_words
        self.parity_words = comm.parity_bytes // 4
        self.data32 = comm.data(torch.int32)

    def __call__(
        self,
        qkv: torch.Tensor,
        num_tokens: int,
        q_weight: torch.Tensor,
        q_eps: float,
        kv_weight: torch.Tensor,
        kv_eps: float,
        kw: Optional[torch.Tensor] = None,
        q_fp8: Optional[torch.Tensor] = None,
        q_scale: Optional[torch.Tensor] = None,
        kv_out: Optional[torch.Tensor] = None,
        kpe_out: Optional[torch.Tensor] = None,
        kw_out: Optional[torch.Tensor] = None,
        check_errors: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        comm = self.comm
        T, W = num_tokens, comm.world_size
        b, e = comm.row_range(T)
        has_kw = self.kw_dim > 0
        if tuple(qkv.shape) != (e - b, self.qkv_dim) or qkv.dtype != self.dtype:
            raise ValueError(f"qkv must be [{e - b}, {self.qkv_dim}] {self.dtype}, got {tuple(qkv.shape)} {qkv.dtype}")
        if has_kw:
            if kw is None or tuple(kw.shape) != (e - b, self.kw_dim) or kw.dtype != self.dtype:
                raise ValueError(f"kw must be [{e - b}, {self.kw_dim}] {self.dtype}")
            if not kw.is_contiguous():
                raise ValueError("kw must be contiguous")
        elif kw is not None:
            raise ValueError("kw provided for op with kw_dim == 0")
        if T > self.max_tokens:
            raise ValueError(f"{T} tokens > max_tokens {self.max_tokens}")
        if q_weight.numel() != self.q_dim or kv_weight.numel() != self.kv_dim:
            raise ValueError("weights do not match q_dim / kv_dim")
        if not (qkv.is_contiguous() and q_weight.is_contiguous() and kv_weight.is_contiguous()):
            raise ValueError("tensors must be contiguous")

        dev = qkv.device
        q_fp8 = torch.empty((T, self.q_dim), dtype=torch.float8_e4m3fn, device=dev) if q_fp8 is None else q_fp8
        q_scale = torch.empty((T, 1), dtype=torch.float32, device=dev) if q_scale is None else q_scale
        kv_out = torch.empty((T, self.kv_dim), dtype=self.dtype, device=dev) if kv_out is None else kv_out
        kpe_out = torch.empty((T, self.kpe_dim), dtype=self.dtype, device=dev) if kpe_out is None else kpe_out
        kw_out = (torch.empty((T, self.kw_dim), dtype=self.dtype, device=dev) if kw_out is None else kw_out) if has_kw else None
        outs = [("q_fp8", q_fp8, (T, self.q_dim), torch.float8_e4m3fn),
                ("q_scale", q_scale, (T, 1), torch.float32),
                ("kv_out", kv_out, (T, self.kv_dim), self.dtype),
                ("kpe_out", kpe_out, (T, self.kpe_dim), self.dtype)]
        if has_kw:
            outs.append(("kw_out", kw_out, (T, self.kw_dim), self.dtype))
        for name, t, shape, dt in outs:
            if tuple(t.shape) != shape or t.dtype != dt or t.device != dev or not t.is_contiguous():
                raise ValueError(f"{name} must be contiguous {shape} {dt} on {dev}, got {tuple(t.shape)} {t.dtype} on {t.device}")
        if T == 0:
            return q_fp8, q_scale, kv_out, kpe_out, kw_out

        epoch = comm.call_args(1 if comm.mode == "twoshot" else W - 1)
        nchan, grid = comm.launch_shape(T)
        BLOCK_Q = triton.next_power_of_2(self.q_dim)
        BLOCK_KV = triton.next_power_of_2(self.kv_dim)
        BLOCK_R2 = triton.next_power_of_2(max(1, self.kpe_dim // 2))
        BLOCK_KW2 = triton.next_power_of_2(max(1, self.kw_dim // 2))
        BLOCK_W = triton.next_power_of_2(self._row_words)
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        scale_min = 1.0 / (fp8_max * 512.0)
        num_warps = comm.platform.num_warps(max(BLOCK_Q, BLOCK_W))
        key = ("qkv_norm_fp8_ag", self.dtype, self.q_dim, self.kv_dim, self.kpe_dim, self.kw_dim,
               comm.mode, comm.cuda_graph, num_warps)

        comm.launch(
            key,
            comm.platform.kernel(qkv_norm_fp8_ag_kernel),
            (grid, ),
            qkv if qkv.numel() else kv_out,
            kw if (has_kw and kw.numel()) else kv_out,
            q_weight,
            kv_weight,
            q_fp8,
            q_scale,
            kv_out,
            kpe_out if kpe_out.numel() else kv_out,
            kw_out if has_kw else kv_out,
            self.data32,
            comm.flags,
            comm.dev_mem_dptr,
            comm.order,
            comm.pos,
            comm.err,
            check_errors=check_errors,
            num_tokens=T,
            chunk=triton.cdiv(T, W),
            slot_words=self.slot_words,
            parity_words=self.parity_words,
            flag_off=comm.flag_off,
            rank=comm.rank,
            nchan=nchan,
            q_eps=q_eps,
            kv_eps=kv_eps,
            max_spin=comm.max_spin,
            WORLD=W,
            Q=self.q_dim,
            KV=self.kv_dim,
            R_PE=self.kpe_dim,
            KW=self.kw_dim,
            HAS_KW=has_kw,
            ROW_W=self._row_words,
            BLOCK_Q=BLOCK_Q,
            BLOCK_KV=BLOCK_KV,
            BLOCK_R2=BLOCK_R2,
            BLOCK_KW2=BLOCK_KW2,
            BLOCK_W=BLOCK_W,
            FP8_MAX=fp8_max,
            SCALE_MIN=scale_min,
            num_warps=num_warps,
            **epoch,
            **comm.launch_args(),
            extern_libs=comm.extern_libs(),
        )
        return q_fp8, q_scale, kv_out, kpe_out, kw_out
