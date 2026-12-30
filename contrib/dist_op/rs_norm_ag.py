# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Intra-node RS + residual add + RMSNorm with optional all-gather.

Adapted from FlagTree's 10-intra-node-rs-norm-ag tutorial.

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

from typing import Optional

import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from ._device_ops import _epoch_begin, _epoch_end, _remote_data, _signal, _wait
from ._ring import _RingWorkspace

__all__ = ["fused_rs_add_rms_norm_ag"]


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
def _quant_row_min_scale(y, mask, FP8_MAX: tl.constexpr, SCALE_MIN: tl.constexpr):
    s = tl.maximum(tl.max(tl.where(mask, tl.abs(y), 0.0)) / FP8_MAX, SCALE_MIN)
    return tl.clamp(y * (1.0 / s), -FP8_MAX, FP8_MAX), s


@triton.jit
def _store_quant_row(q32_ptr, s32_ptr, row, v, wc, H4: tl.constexpr):
    # v: the H4 + 1 words of a received row
    tl.store(q32_ptr + row * H4 + wc, v, mask=wc < H4)
    tl.store(s32_ptr + row + wc * 0, v, mask=wc == H4)


@triton.jit
def _direct_ag_store(y, offsets, mask, rank, dist_ctx: tl.constexpr, ag_pe, se, WORLD: tl.constexpr):
    for d in range(1, WORLD):
        peer = (rank + d) % WORLD
        dst = _remote_data(dist_ctx, peer, y.dtype) + ag_pe + (d - 1) * se
        tl.store(dst + offsets, y, mask=mask)


@triton.jit
def _direct_ag_finish(out_ptr, mine, flag_ptr, dist_ctx: tl.constexpr, flag_off, rank, ready, num_tokens, chunk, se, cols, mask,
                      err_ptr, max_spin, WORLD: tl.constexpr, WIDTH: tl.constexpr,
                      q_ptr=None, s_ptr=None, QUANT: tl.constexpr = False, BLOCK_W: tl.constexpr = 1):
    pid = tl.program_id(0)
    flags = pid * (WORLD - 1)
    for d in range(1, WORLD):
        peer = (rank + d) % WORLD
        _signal(tle.remote(dist_ctx, shard_id=peer, space="device", dtype=tl.int32, offset=flag_off + flags + d - 1), ready)
    for d in range(1, WORLD):
        if _wait(flag_ptr + flags + (d - 1), ready, err_ptr, max_spin):
            owner = (rank + WORLD - d) % WORLD
            begin = tl.minimum(owner * chunk, num_tokens)
            rows = tl.minimum((owner + 1) * chunk, num_tokens) - begin
            for lr in range(pid, rows, tl.num_programs(0)):
                if QUANT:
                    H4: tl.constexpr = WIDTH // 4
                    wc = tl.arange(0, BLOCK_W)
                    r32 = lr.to(tl.int64) * (H4 + 1)
                    v = tl.load(mine + (d - 1) * (se // 2) + r32 + wc, mask=wc < H4 + 1, other=0, cache_modifier=".cg")
                    _store_quant_row(q_ptr.to(tl.pointer_type(tl.int32)), s_ptr.to(tl.pointer_type(tl.int32)),
                                     (begin + lr).to(tl.int64), v, wc, H4)
                else:
                    v = tl.load(mine + (d - 1) * se + lr.to(tl.int64) * WIDTH + cols, mask=mask, other=0.0, cache_modifier=".cg")
                    tl.store(out_ptr + (begin + lr).to(tl.int64) * WIDTH + cols, v, mask=mask)


@triton.jit
def _ring_ag_finish(out_ptr, mine, nxt, my_flag, succ_flag, ring, p, base, num_tokens, chunk, se, cols, mask,
                    err_ptr, max_spin, WORLD: tl.constexpr, WIDTH: tl.constexpr, q_ptr=None, s_ptr=None,
                    QUANT: tl.constexpr = False, BLOCK_W: tl.constexpr = 1):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    _signal(succ_flag, base + 1)

    ok = tl.full((), True, tl.int1)
    for t in range(1, WORLD):
        if ok:
            ok = _wait(my_flag, base + t, err_ptr, max_spin)
            if ok:
                k = tl.load(ring + (p + WORLD - t) % WORLD)
                b = tl.minimum(k * chunk, num_tokens)
                n = tl.minimum((k + 1) * chunk, num_tokens) - b
                for lr in range(pid, n, G):
                    if QUANT:
                        H4: tl.constexpr = WIDTH // 4
                        wc = tl.arange(0, BLOCK_W)
                        r32 = lr.to(tl.int64) * (H4 + 1)
                        v = tl.load(mine + (t - 1) * (se // 2) + r32 + wc, mask=wc < H4 + 1, other=0, cache_modifier=".cg")
                        _store_quant_row(q_ptr.to(tl.pointer_type(tl.int32)), s_ptr.to(tl.pointer_type(tl.int32)),
                                         (b + lr).to(tl.int64), v, wc, H4)
                        if t < WORLD - 1:
                            tl.store(nxt + t * (se // 2) + r32 + wc, v, mask=wc < H4 + 1)
                    else:
                        row = lr.to(tl.int64) * WIDTH
                        v = tl.load(mine + (t - 1) * se + row + cols, mask=mask, other=0.0, cache_modifier=".cg")
                        tl.store(out_ptr + (b + lr).to(tl.int64) * WIDTH + cols, v, mask=mask)
                        if t < WORLD - 1:
                            tl.store(nxt + t * se + row + cols, v, mask=mask)
                if t < WORLD - 1:
                    _signal(succ_flag, base + t + 1)


@triton.jit(do_not_specialize=[
    "num_tokens", "chunk", "slot_elems", "parity_elems", "flag_off", "host_parity", "host_base", "nchan",
    "eps", "max_spin"
])
def rs_norm_ag_kernel(
    x_ptr,  # [T, H] partial sums
    res_ptr,  # [rows of this rank, H], updated in place
    w_ptr,  # [H]
    out_ptr,  # [T, H], may alias x; QUANT: [rows of this rank, H]
    q_ptr,  # QUANT: fp8 of the normed rows, [T, H] with DO_AG else [rows of this rank, H]
    s_ptr,  # QUANT: fp32 scale of every row of q
    flag_ptr,  # local flags: [pid] for ring, [pid, source slot] for twoshot
    dist_ctx: tl.constexpr,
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
    DEVICE_EPOCH: tl.constexpr,  # graph mode
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_H)
    m = cols < H
    dt = x_ptr.dtype.element_ty
    H4: tl.constexpr = H // 4
    rank = tle.shard_id(axis="device", device_dptr=dist_ctx)

    seq, parity, base = _epoch_begin(call_state_ptr, host_parity, host_base, DEVICE_EPOCH)
    pe = parity.to(tl.int64) * parity_elems
    se = slot_elems.to(tl.int64)
    mine = _remote_data(dist_ctx, rank, dt) + pe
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
            dst = _remote_data(dist_ctx, owner, dt) + pe + (d - 1) * se
            for lr in range(pid, rows, G):
                row = lr.to(tl.int64) * H
                v = tl.load(x_ptr + begin.to(tl.int64) * H + row + cols, mask=m)
                tl.store(dst + row + cols, v, mask=m)
            _signal(tle.remote(dist_ctx, shard_id=owner, space="device", dtype=tl.int32, offset=remote_flag_off + d - 1), base + 1)

        all_ready = tl.full((), True, tl.int1)
        for slot in range(WORLD - 1):
            all_ready = all_ready & _wait(flags + slot, base + 1, err_ptr, max_spin)
        if not all_ready:
            return
    else:
        c = pid % nchan
        p = tl.load(pos_ptr + c)
        ring = order_ptr + c * WORLD
        nxt_rank = tl.load(ring + (p + 1) % WORLD)
        my_flag = flag_ptr + pid
        succ_flag = tle.remote(dist_ctx, shard_id=nxt_rank, space="device", dtype=tl.int32, offset=flag_off + pid)
        nxt = _remote_data(dist_ctx, nxt_rank, dt) + pe
        if DO_AG and QUANT:
            nxt32 = _remote_data(dist_ctx, nxt_rank, tl.int32) + (pe + ag_offset) // 2

        # RS step 0: my partial sums of chunk order[p - 1] -> succ slot 0
        k = tl.load(ring + (p + WORLD - 1) % WORLD)
        b = tl.minimum(k * chunk, num_tokens)
        n = tl.minimum((k + 1) * chunk, num_tokens) - b
        for lr in range(pid, n, G):
            v = tl.load(x_ptr + (b + lr).to(tl.int64) * H + cols, mask=m)
            tl.store(nxt + lr.to(tl.int64) * H + cols, v, mask=m)
        _signal(succ_flag, base + 1)

        # RS steps 1 .. W-2: add my partial sums to the received chunk, pass it on
        ok = tl.full((), True, tl.int1)
        for s in range(1, WORLD - 1):
            if ok:
                ok = _wait(my_flag, base + s, err_ptr, max_spin)
                if ok:
                    k = tl.load(ring + (p + 2 * WORLD - s - 1) % WORLD)
                    b = tl.minimum(k * chunk, num_tokens)
                    n = tl.minimum((k + 1) * chunk, num_tokens) - b
                    for lr in range(pid, n, G):
                        row = lr.to(tl.int64) * H
                        # written by a peer: bypass L1
                        acc = tl.load(mine + (s - 1) * se + row + cols, mask=m, other=0.0, cache_modifier=".cg").to(tl.float32)
                        acc += tl.load(x_ptr + (b + lr).to(tl.int64) * H + cols, mask=m).to(tl.float32)
                        tl.store(nxt + s * se + row + cols, acc.to(dt), mask=m)
                    _signal(succ_flag, base + s + 1)
        if not ok:
            return

        # owner: the last hop brings the sum of the other W - 1 ranks of my rows
        if not _wait(my_flag, base + WORLD - 1, err_ptr, max_spin):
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
                x += tl.load(mine + slot * se + row + cols, mask=m, other=0.0, cache_modifier=".cg").to(tl.float32)
        else:
            x += tl.load(mine + (WORLD - 2) * se + row + cols, mask=m, other=0.0, cache_modifier=".cg").to(tl.float32)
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
                _direct_ag_store(words, r32 + wi, wm, rank, dist_ctx, (pe + ag_offset) // 2, se // 2, WORLD)
                _direct_ag_store(scale_word, r32 + H4, None, rank, dist_ctx, (pe + ag_offset) // 2, se // 2, WORLD)
            else:
                tl.store(nxt32 + r32 + wi, words, mask=wm)
                tl.store(nxt32 + r32 + H4, scale_word)
        elif DO_AG:
            tl.store(out_ptr + g + cols, y, mask=m)
            if TWO_SHOT:
                _direct_ag_store(y, row + cols, m, rank, dist_ctx, pe + ag_offset, se, WORLD)
            else:
                tl.store(nxt + ag_offset + row + cols, y, mask=m)
        else:
            tl.store(out_ptr + row + cols, y, mask=m)

    if DO_AG:
        if QUANT:
            ag_mine = _remote_data(dist_ctx, rank, tl.int32) + (pe + ag_offset) // 2
        else:
            ag_mine = mine + ag_offset
        if TWO_SHOT:
            _direct_ag_finish(out_ptr, ag_mine, flag_ptr, dist_ctx, flag_off, rank, base + 2, num_tokens,
                              chunk, se, cols, m, err_ptr, max_spin, WORLD, H, q_ptr, s_ptr, QUANT, BLOCK_W)
        else:
            if QUANT:
                ag_nxt = nxt32
            else:
                ag_nxt = nxt + ag_offset
            _ring_ag_finish(out_ptr, ag_mine, ag_nxt, my_flag, succ_flag, ring, p, base + steps,
                            num_tokens, chunk, se, cols, m, err_ptr, max_spin, WORLD, H, q_ptr, s_ptr, QUANT, BLOCK_W)
        _epoch_end(call_state_ptr, seq, base, 2 * steps, DEVICE_EPOCH)
    else:
        _epoch_end(call_state_ptr, seq, base, steps, DEVICE_EPOCH)


# ---- launchers ----


class fused_rs_add_rms_norm_ag(_RingWorkspace):
    """Fused RS and norm with optional AG on a TLE workspace.

    gather=True (default): RS + add + RMSNorm + AG, replaces all_reduce + add norm.
    gather=False: RS + add + RMSNorm only, every rank keeps its normed rows.
    quant=True, gather=True: the AG carries per-token float8_e4m3fn codes of the normed rows and
    their fp32 scale, max(amax, 1e-10) / 448, instead of the rows: half the bytes. Returns
    (out, q, scale); out holds only the normed rows of this rank, q is [T, H], scale [T, 1].
    quant=True, gather=False: also quantizes the normed rows of this rank like vLLM's per-token fp8
    quant, scale max(amax / 448, 1 / (448 * 512)), to feed an fp8 GEMM. q is [e - b, H], scale [e - b, 1].
    """

    def __init__(self, max_tokens: int, hidden_size: int, dtype: torch.dtype = torch.bfloat16, *,
                 platform="auto", rings=None, nchannels=16, mode=None, max_spin=1 << 22,
                 cuda_graph=False, check_errors=False):
        self.hidden_size, self.dtype, self.max_tokens = hidden_size, dtype, max_tokens
        self.slot_elems = triton.cdiv(max_tokens, torch.distributed.get_world_size()) * hidden_size
        elt = torch.empty((), dtype=dtype).element_size()
        super().__init__(self.slot_elems * elt, platform=platform, rings=rings, nchannels=nchannels,
                         mode=mode, max_spin=max_spin, cuda_graph=cuda_graph, check_errors=check_errors)
        self.parity_elems = self.parity_bytes // elt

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
        T, H = x.shape
        W = self.world_size
        b, e = self.row_range(T)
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
        if quant and not self.platform.fp8_supported:
            raise NotImplementedError(f"{self.platform.name}: fp8 quant AG is only enabled on fp8_supported platforms")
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

        nchan, grid = self.launch_shape(T)
        steps = 1 if self.mode == "twoshot" else W - 1
        chunk = triton.cdiv(T, W)
        epoch = self.call_args(2 * steps if gather else steps)
        BLOCK_H = triton.next_power_of_2(H)
        fp8_max = torch.finfo(torch.float8_e4m3fn).max if quant else 1.0
        num_warps = self.platform.num_warps(BLOCK_H)
        active = triton.cdiv(T, chunk) if (quant and not gather) else W
        key = ("rs_norm_ag", self.dtype, H, gather, quant, active, self.mode, self.cuda_graph, num_warps)
        self.launch(
            key,
            self.platform.kernel(rs_norm_ag_kernel),
            (grid, ),
            x,
            residual if residual.numel() else x,
            weight,
            out if out.numel() else x,
            q if quant and q.numel() else x,
            scale if quant and scale.numel() else x,
            self.flags,
            self.dist_ctx,
            self.order,
            self.pos,
            self.err,
            check_errors=check_errors,
            num_tokens=T,
            chunk=chunk,
            slot_elems=self.slot_elems,
            parity_elems=self.parity_elems,
            flag_off=self.flag_off,
            nchan=nchan,
            eps=eps,
            max_spin=self.max_spin,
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
            TWO_SHOT=self.mode == "twoshot",
        )
        return (out, q, scale) if quant else out
