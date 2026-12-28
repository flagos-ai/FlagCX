#!/usr/bin/env python3
# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Correctness and benchmark of the rs_norm_ag operators of ``contrib/dist_op``.

Ported from the ``main`` of FlagTree ``python/tutorials/tle/10-intra-node-rs-norm-ag.py``.
Every operator is compared with a torch.distributed baseline: the normed rows, the updated
residual and the gathered outputs against references computed from the inputs of all ranks,
then the time per call against ``all_reduce`` + norm and ``all_gather`` + norm.

Run from the FlagCX root on one node with at least two GPUs::

    NPROC_PER_NODE=8 bash contrib/dist_op/tests/test_rs_norm_ag.sh

Env: H (7168), Q / KV / D (1536 / 512 / 2112, DeepSeek-V3 MLA), DTYPE (bf16 / fp16),
TOKENS (comma list for the benchmark), ITERS, NCHANNELS, RS_NORM_AG_PLATFORM (auto / ppu / hcu /
cuda), RS_NORM_AG_MODE (ring / twoshot), RINGS (auto / identity / ppu810e), BENCH (1: also time),
OUT_JSON (write the benchmark there), DIST_OP_DIST_BACKEND (nccl: backend of the baseline),
DIST_OP_MAX_FRAC (1e-5: the share of elements allowed past the tolerance of the ring check; a
16 rank ring rounds at 15 hops and needs more, e.g. 1e-4).
"""

import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # <FlagCX>/contrib

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import triton  # noqa: E402

from dist_op import FusedComm, fused_qkv_norm_ag, fused_qkv_norm_fp8_ag, fused_rs_add_rms_norm_ag  # noqa: E402
from dist_op.platform import detect_platform, phys_ids, ppu810e_rings  # noqa: E402


def _rms(z, w, eps):
    return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps) * w.float()


def _rank_input(r, T, cols, dtype, seed):
    g = torch.Generator("cuda").manual_seed(seed * 1000003 + 7919 * r + T)
    return torch.empty(T, cols, dtype=dtype, device="cuda").uniform_(-1, 1, generator=g)


def _shared_input(T, cols, dtype, seed):
    g = torch.Generator("cuda").manual_seed(seed * 1000003 + T)
    return torch.randn(T, cols, dtype=dtype, device="cuda", generator=g)


def _assert_close(actual, expected, tol=5e-2, max_frac=float(os.environ.get("DIST_OP_MAX_FRAC", 1e-5)),
                  hard=0.25):
    # the ring rounds the partial sum to bf16 at every one of the W - 1 hops, the reference
    # sums in fp32 once: allow a few elements past `tol`, none past `hard`
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    if actual.numel() == 0:  # trailing ranks own no rows
        return
    a, e = actual.float(), expected.float()
    d = (a - e).abs()
    bad = d > tol + tol * e.abs()
    frac = bad.float().mean().item()
    if frac > max_frac or d.max().item() > hard or not torch.isfinite(a).all():
        raise AssertionError(f"mismatch: {bad.sum().item()} / {d.numel()} past {tol}, max abs diff {d.max().item()}")


def _check_rs(op, T, weight, eps, gather, seed):
    comm = op.comm
    W, rank, H, dt = comm.world_size, comm.rank, op.hidden_size, op.dtype
    b, e = comm.row_range(T)
    xs = [_rank_input(r, T, H, dt, seed) for r in range(W)]
    residual_full = _shared_input(T, H, dt, seed)
    # fp32 sum of every rank's x, then add + RMSNorm
    z = torch.stack(xs).float().sum(0) + residual_full.float()
    ref_out, ref_res = _rms(z, weight, eps).to(dt), z[b:e].to(dt)
    x, residual = xs[rank].clone(), residual_full[b:e].clone()
    out = op(x, residual, weight, eps, gather=gather)
    torch.cuda.synchronize()
    _assert_close(out, ref_out if gather else ref_out[b:e])
    _assert_close(residual, ref_res)


def _check_quant(op, T, weight, eps, seed, gather=True):
    comm = op.comm
    W, H, dt = comm.world_size, op.hidden_size, op.dtype
    b, e = comm.row_range(T)
    tag = f"T={T} fp8 {'AG' if gather else 'local'}"
    xs = [_rank_input(r, T, H, dt, seed) for r in range(W)]
    residual_full = _shared_input(T, H, dt, seed)
    x, residual = xs[comm.rank].clone(), residual_full[b:e].clone()
    out, q, scale = op(x, residual, weight, eps, gather=gather, quant=True)
    torch.cuda.synchronize()
    # the normed rows of this rank are what the plain call returns, up to rounding
    z = torch.stack(xs).float().sum(0) + residual_full.float()
    ref_out = _rms(z, weight, eps).to(dt)
    _assert_close(out, ref_out[b:e])
    if gather:
        # every rank must hold exactly what the owner of a row quantized
        q_all = [torch.empty_like(q.view(torch.uint8)) for _ in range(W)]
        s_all = [torch.empty_like(scale) for _ in range(W)]
        dist.all_gather(q_all, q.view(torch.uint8).contiguous())
        dist.all_gather(s_all, scale.contiguous())
        if not all(torch.equal(a, q_all[0]) for a in q_all) or not all(torch.equal(a, s_all[0]) for a in s_all):
            raise AssertionError(f"{tag}: ranks hold different q / scale")
        q, scale = q[b:e], scale[b:e]
    # reference: quantize the normed rows this rank returned, they are what the kernel quantized. A code may differ
    # only where the exact quotient sits on the midpoint of two adjacent codes: the fp32 division of the two
    # implementations then differs by an ulp and the tie goes the other way. +0 and -0 are the same value.
    if out.numel() == 0:  # trailing ranks own no rows
        return
    fmax = torch.finfo(torch.float8_e4m3fn).max
    amax = out.float().abs().amax(-1, keepdim=True)
    if gather:
        ref_s = amax.clamp_min(1e-10) / fmax
        quotient = (out.float() / ref_s).clamp(-fmax, fmax)
    else:
        ref_s = (amax / fmax).clamp_min(1.0 / (fmax * 512.0))
        quotient = (out.float() * (1.0 / ref_s)).clamp(-fmax, fmax)
    ref_q, mine_q = quotient.to(torch.float8_e4m3fn), q
    if (ref_s - scale).abs().div(ref_s).max().item() > 1e-5:
        raise AssertionError(f"{tag}: scale differs from the reference")
    differ = ref_q.float() != mine_q.float()
    rb, gb = ref_q.view(torch.uint8).short(), mine_q.view(torch.uint8).short()
    adjacent = (((rb & 0x7F) - (gb & 0x7F)).abs() == 1) & ((rb ^ gb) & 0x80 == 0)
    midpoint = (ref_q.float() + mine_q.float()) / 2
    on_tie = (quotient - midpoint).abs() <= 1e-6 * midpoint.abs()
    bad = differ & ~(adjacent & on_tie)
    if bad.any():
        raise AssertionError(f"{tag}: {bad.sum().item()} / {mine_q.numel()} codes differ from the reference "
                             f"away from a rounding tie")


def _check_qkv(op, T, qw, kvw, eps, seed):
    comm = op.comm
    b, e = comm.row_range(T)
    Q, KV, D, dt = op.q_dim, op.kv_dim, op.row_dim, op.dtype
    full = _shared_input(T, D, dt, seed)
    ref = full.float().clone()
    ref[:, :Q] = _rms(ref[:, :Q], qw, eps)
    ref[:, Q:Q + KV] = _rms(ref[:, Q:Q + KV], kvw, eps)
    out = op(full[b:e].contiguous(), T, qw, eps, kvw, eps)
    torch.cuda.synchronize()
    # no reduction: every rank must get exactly what the owner normed
    torch.testing.assert_close(out, ref.to(dt), atol=5e-2, rtol=5e-2)


def _check_qkv_fp8(op, T, qw, kvw, eps, seed):
    W = op.comm.world_size
    b, e = op.comm.row_range(T)
    Q, KV, R_PE, KW, dt = op.q_dim, op.kv_dim, op.kpe_dim, op.kw_dim, op.dtype
    full_qkv = _shared_input(T, Q + KV + R_PE, dt, seed)
    full_kw = _shared_input(T, KW, dt, seed + 101) if KW else None
    q_fp8, q_scale, kv_out, kpe_out, kw_out = op(
        full_qkv[b:e].contiguous(), T, qw, eps, kvw, eps,
        kw=full_kw[b:e].contiguous() if KW else None,
    )
    torch.cuda.synchronize()
    tag = f"T={T} KW={KW} qkv norm+fp8+ag"
    checks = [("q_fp8", q_fp8), ("q_scale", q_scale), ("kv_out", kv_out), ("kpe_out", kpe_out)]
    if KW:
        checks.append(("kw_out", kw_out))
    for name, t in checks:
        raw = t.view(torch.uint8).contiguous() if t.dtype == torch.float8_e4m3fn else t.contiguous()
        gathered = [torch.empty_like(raw) for _ in range(W)]
        dist.all_gather(gathered, raw)
        if not all(torch.equal(a, gathered[0]) for a in gathered):
            raise AssertionError(f"{tag}: ranks hold different {name}")
    if T == 0:
        return
    ref_q = _rms(full_qkv[:, :Q].float(), qw, eps)
    ref_kv = _rms(full_qkv[:, Q:Q + KV].float(), kvw, eps).to(dt)
    torch.testing.assert_close(kv_out, ref_kv, atol=5e-2, rtol=5e-2)
    if R_PE and not torch.equal(kpe_out, full_qkv[:, Q + KV:Q + KV + R_PE]):
        raise AssertionError(f"{tag}: kpe mismatch")
    if KW and not torch.equal(kw_out, full_kw):
        raise AssertionError(f"{tag}: kw mismatch")
    fmax = torch.finfo(torch.float8_e4m3fn).max
    smin = 1.0 / (fmax * 512.0)
    ref_s = (ref_q.abs().amax(-1, keepdim=True) / fmax).clamp_min(smin)
    quotient = (ref_q * (1.0 / ref_s)).clamp(-fmax, fmax)
    ref_q8 = quotient.to(torch.float8_e4m3fn)
    if (ref_s - q_scale).abs().div(ref_s).max().item() > 1e-4:
        raise AssertionError(f"{tag}: q_scale differs from reference")
    differ = ref_q8.float() != q_fp8.float()
    rb, gb = ref_q8.view(torch.uint8).short(), q_fp8.view(torch.uint8).short()
    adjacent = (((rb & 0x7F) - (gb & 0x7F)).abs() == 1) & ((rb ^ gb) & 0x80 == 0)
    midpoint = (ref_q8.float() + q_fp8.float()) / 2
    on_tie = (quotient - midpoint).abs() <= 1e-4 * midpoint.abs()
    bad = differ & ~(adjacent & on_tie)
    if bad.any():
        raise AssertionError(f"{tag}: {bad.sum().item()} / {q_fp8.numel()} q_fp8 codes differ away from a rounding tie")


def _bench(fn, iters, reps=7, warmup=5):
    """us per call: median over reps of `iters` back-to-back calls, max over ranks."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        dist.barrier()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3 / iters)
    med = torch.tensor(statistics.median(times), device="cuda")
    dist.all_reduce(med, op=dist.ReduceOp.MAX)
    return med.item()


def _default_rings(platform, world):
    kind = os.environ.get("RINGS", "auto")
    if kind == "auto":
        return platform.default_rings(world)
    if kind == "identity":
        return [list(range(world))], kind
    if kind == "ppu810e" and platform.name == "ppu":
        return ppu810e_rings(phys_ids(world)), kind
    raise ValueError(f"invalid RINGS={kind!r} for {platform.name}")


def _no_timeouts(comm, when):
    errs = torch.tensor(comm.errors(), device="cuda")
    dist.all_reduce(errs)
    if errs.item():
        raise RuntimeError(f"{errs.item()} wait timeouts {when}")


def _check_delayed_rank(op, weight, eps):
    comm = op.comm
    tokens = min(comm.world_size, op.max_tokens)
    b, e = comm.row_range(tokens)
    x = torch.ones(tokens, op.hidden_size, dtype=op.dtype, device=comm.device)
    residual = torch.ones(e - b, op.hidden_size, dtype=op.dtype, device=comm.device)
    out = torch.full_like(x, 2.0)
    kernel = comm.platform.kernel

    class DelayedLaunch:
        def __init__(self, fn):
            self.fn = kernel(fn)
            self.warmup = self.fn.warmup

        def __getitem__(self, grid):
            # Delay after JIT warmup so peers enter their wait loops and time out.
            if comm.rank == 0:
                time.sleep(0.5)
            return self.fn[grid]

    old_spin = comm.max_spin
    comm.max_spin = 64
    comm.platform.kernel = DelayedLaunch
    timed_out = False
    try:
        op(x, residual, weight, eps, out=out, check_errors=True)
    except TimeoutError:
        timed_out = True
    finally:
        comm.platform.kernel = kernel
        comm.max_spin = old_spin
    # Non-delayed ranks abort during RS before touching in-place state or out;
    # the delayed rank aborts during AG without writing stale peer rows.
    clean = out[e:].eq(2).all() if comm.rank == 0 else (residual.eq(1).all() & out.eq(2).all())
    ok = torch.tensor(int(timed_out), device=comm.device, dtype=torch.int32) * clean
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=comm.group)
    if not ok.item():
        raise AssertionError("delayed rank did not abort cleanly on every rank")


def main():
    dist.init_process_group(backend=os.environ.get("DIST_OP_DIST_BACKEND", "nccl"))
    local_rank = int(os.environ["LOCAL_RANK"])
    platform = detect_platform(os.environ.get("RS_NORM_AG_PLATFORM", "auto"))
    platform.api.set_device(local_rank)
    W0 = int(os.environ["WORLD_SIZE"])
    if W0 != int(os.environ.get("LOCAL_WORLD_SIZE", W0)):
        raise ValueError("This test is designed for a single node")
    H = int(os.environ.get("H", "7168"))
    Q, KV, D = (int(os.environ.get(k, v)) for k, v in (("Q", "1536"), ("KV", "512"), ("D", "2112")))
    R_PE = D - Q - KV
    KW = int(os.environ.get("KW", "160"))
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[os.environ.get("DTYPE", "bf16").lower()]
    tokens = [int(t) for t in os.environ.get("TOKENS", "1,8,32,128,512,2048,8192").split(",")]
    iters = int(os.environ.get("ITERS", "20"))
    nchannels = int(os.environ.get("NCHANNELS", "16"))
    bench = os.environ.get("BENCH", "1") != "0"
    T_max = max(tokens)
    eps = 1e-6
    rings, ring_kind = _default_rings(platform, W0)

    pb = max(fused_rs_add_rms_norm_ag.parity_bytes(W0, T_max, H, dtype),
             fused_qkv_norm_ag.parity_bytes(W0, T_max, D, dtype))
    if platform.fp8_supported:
        pb = max(pb, fused_qkv_norm_fp8_ag.parity_bytes(W0, T_max, Q, KV, R_PE, KW))
    comm = FusedComm(
        pb,
        platform=platform,
        rings=rings,
        nchannels=nchannels,
    )
    rank, W = comm.rank, comm.world_size
    log = print if rank == 0 else (lambda *a, **k: None)
    rs = fused_rs_add_rms_norm_ag(comm, T_max, H, dtype)
    qkv = fused_qkv_norm_ag(comm, T_max, Q, KV, D, dtype)
    qkv_fp8 = fused_qkv_norm_fp8_ag(comm, T_max, Q, KV, R_PE, 0, dtype) if platform.fp8_supported else None
    qkv_fp8_kw = fused_qkv_norm_fp8_ag(comm, T_max, Q, KV, R_PE, KW, dtype) if (platform.fp8_supported and KW) else None
    log(f"{platform.name} {platform.api.get_device_name()} W={W} {dtype} H={H} Q/KV/D={Q}/{KV}/{D} max_tokens={T_max} "
        f"peer=flagcx mode={comm.mode} rings={ring_kind}({len(comm.rings)}) "
        f"nchannels={comm.nchannels} SMs={comm.max_programs} buffer={comm.buf.numel() / 2**20:.0f} MiB")

    gw = torch.Generator("cuda").manual_seed(1)
    weight = torch.randn(H, dtype=dtype, device="cuda", generator=gw)
    qw = torch.randn(Q, dtype=dtype, device="cuda", generator=gw)
    kvw = torch.randn(KV, dtype=dtype, device="cuda", generator=gw)

    # odd sizes cover empty trailing ranks; growing then shrinking T changes the grid between
    # calls; the ops interleave on the shared buffer, parity and flags
    sizes = sorted(s for s in {1, W - 1, W + 1, 37, 513, T_max} if 0 < s <= T_max)
    for T in sizes + sizes[::-1]:
        _check_rs(rs, T, weight, eps, gather=True, seed=1)
        _check_qkv(qkv, T, qw, kvw, eps, seed=2)
        _check_rs(rs, T, weight, eps, gather=False, seed=3)
        if platform.fp8_supported:
            _check_quant(rs, T, weight, eps, seed=4)
            _check_quant(rs, T, weight, eps, seed=7, gather=False)
            _check_qkv_fp8(qkv_fp8, T, qw, kvw, eps, seed=5)
            if qkv_fp8_kw is not None:
                _check_qkv_fp8(qkv_fp8_kw, T, qw, kvw, eps, seed=6)
    _no_timeouts(comm, "during the correctness checks")
    fp8_msg = " / rs+norm+fp8 ag / rs+norm+fp8 / qkv norm+fp8+ag" if platform.fp8_supported else ""
    log(f"correctness: rs+norm+ag / qkv norm+ag / rs+norm{fp8_msg}, T={sizes} up and down: pass")

    results = []
    if bench:
        for T in tokens:
            b, e = comm.row_range(T)
            chunk = triton.cdiv(T, W)
            x = _rank_input(rank, T, H, dtype, 9)
            out = torch.empty_like(x)
            out_s = torch.empty(e - b, H, dtype=dtype, device="cuda")
            residual_full = _shared_input(T, H, dtype, 9)
            residual = residual_full[b:e].contiguous()
            xq = _shared_input(T, D, dtype, 10)[b:e].contiguous()
            qkv_out = torch.empty(T, D, dtype=dtype, device="cuda")
            # all_gather needs equal shards: pad to chunk rows
            xq_pad = torch.zeros(chunk, D, dtype=dtype, device="cuda")
            xq_pad[:e - b] = xq
            ag_out = torch.empty(W * chunk, D, dtype=dtype, device="cuda")
            xt = x.clone()  # all_reduce scratch: values blow up over the iterations, time does not

            def dist_ar_norm():
                dist.all_reduce(xt)
                return _rms(xt.float() + residual_full.float(), weight, eps).to(dtype)

            def dist_ag_norm():
                dist.all_gather_into_tensor(ag_out, xq_pad)
                # rank r's shard lands at rows [r * chunk, (r + 1) * chunk): the first T rows are the batch
                y = ag_out[:T].float()
                y[:, :Q] = _rms(y[:, :Q], qw, eps)
                y[:, Q:Q + KV] = _rms(y[:, Q:Q + KV], kvw, eps)
                return y.to(dtype)

            r = {"T": T}
            r["flagcx_rs_norm_ag_us"] = _bench(lambda: rs(x, residual, weight, eps, out=out), iters)
            r["flagcx_rs_norm_us"] = _bench(lambda: rs(x, residual, weight, eps, out=out_s, gather=False), iters)
            r["flagcx_qkv_norm_ag_us"] = _bench(lambda: qkv(xq, T, qw, eps, kvw, eps, out=qkv_out), iters)
            if platform.fp8_supported:
                xkw = _shared_input(T, KW, dtype, 11)[b:e].contiguous() if KW else None
                q_fp8_out = torch.empty(T, Q, dtype=torch.float8_e4m3fn, device="cuda")
                q_sc_out = torch.empty(T, 1, dtype=torch.float32, device="cuda")
                kv_out = torch.empty(T, KV, dtype=dtype, device="cuda")
                kpe_out = torch.empty(T, R_PE, dtype=dtype, device="cuda")
                kw_out = torch.empty(T, KW, dtype=dtype, device="cuda") if KW else None
                r["flagcx_rs_norm_fp8_ag_us"] = _bench(lambda: rs(x, residual, weight, eps, out=out_s, quant=True), iters)
                r["flagcx_qkv_norm_fp8_ag_us"] = _bench(
                    lambda: qkv_fp8(xq, T, qw, eps, kvw, eps, q_fp8=q_fp8_out, q_scale=q_sc_out,
                                    kv_out=kv_out, kpe_out=kpe_out), iters)
                if qkv_fp8_kw is not None:
                    r["flagcx_qkv_kw_norm_fp8_ag_us"] = _bench(
                        lambda: qkv_fp8_kw(xq, T, qw, eps, kvw, eps, kw=xkw, q_fp8=q_fp8_out, q_scale=q_sc_out,
                                           kv_out=kv_out, kpe_out=kpe_out, kw_out=kw_out), iters)
            r["dist_ar_us"] = _bench(lambda: dist.all_reduce(xt), iters)
            r["dist_ar_norm_us"] = _bench(dist_ar_norm, iters)
            r["dist_ag_norm_us"] = _bench(dist_ag_norm, iters)
            results.append(r)
            fp8_rs = (f" | rs+norm+fp8 ag {r['flagcx_rs_norm_fp8_ag_us']:7.1f}" if platform.fp8_supported else "")
            fp8_qkv = (f" fp8 {r['flagcx_qkv_norm_fp8_ag_us']:7.1f}"
                       + (f" +kw {r['flagcx_qkv_kw_norm_fp8_ag_us']:7.1f}" if qkv_fp8_kw is not None else "")
                       if platform.fp8_supported else "")
            log(f"T={T:5d} | rs+norm+ag: flagcx {r['flagcx_rs_norm_ag_us']:7.1f} AR+norm {r['dist_ar_norm_us']:7.1f}"
                f" (AR {r['dist_ar_us']:7.1f}) | rs+norm: flagcx {r['flagcx_rs_norm_us']:7.1f}" + fp8_rs +
                f" | qkv norm+ag: flagcx {r['flagcx_qkv_norm_ag_us']:7.1f}{fp8_qkv} AG+norm {r['dist_ag_norm_us']:7.1f}"
                f"  (us)")
        _no_timeouts(comm, "during the benchmark")

    out_json = os.environ.get("OUT_JSON")
    if rank == 0 and out_json and results:
        meta = {"W": W, "dtype": str(dtype), "H": H, "Q": Q, "KV": KV, "D": D, "iters": iters,
                "gpu": platform.api.get_device_name(), "platform": platform.name, "peer": "flagcx",
                "mode": comm.mode, "rings": ring_kind, "nchannels": comm.nchannels}
        with open(out_json, "w") as f:
            json.dump({"meta": meta, "results": results}, f, indent=1)

    try:
        _check_delayed_rank(rs, weight, eps)
        log("delayed rank: group-wide timeout without publishing stale rows: pass")
    finally:
        comm.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
