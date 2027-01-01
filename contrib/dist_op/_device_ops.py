# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TLE data windows, ring epochs and bounded per-program flags."""

import triton
import triton.language as tl
from triton.experimental.tle import language as tle


@triton.jit
def _epoch_begin(state_ptr, host_parity, host_base, DEVICE_EPOCH: tl.constexpr):
    # (seq, parity, base) of this call: from call_state in graph mode, host scalars otherwise
    if DEVICE_EPOCH:
        seq = tl.load(state_ptr, cache_modifier=".cg")
        base = tl.load(state_ptr + 1, cache_modifier=".cg")
        parity = seq & 1
    else:
        seq = host_parity
        parity = host_parity
        base = host_base
    return seq, parity, base


@triton.jit
def _epoch_end(state_ptr, seq, base, signals, DEVICE_EPOCH: tl.constexpr):
    # graph mode: the last program to arrive advances call_state for the next call. Every
    # program read it at entry, before its arrival, so none of this call sees the new value;
    # the next call is a later kernel on the same stream and does.
    if DEVICE_EPOCH:
        tl.debug_barrier()
        arrived = tl.atomic_add(state_ptr + 2, 1)
        if arrived == tl.num_programs(0) - 1:
            tl.store(state_ptr, seq + 1)
            tl.store(state_ptr + 1, base + signals)
            tl.store(state_ptr + 2, 0)


@triton.jit
def _signal(flag, value):
    # all stores of this program are issued before thread 0 releases the flag
    tl.debug_barrier()
    tl.atomic_xchg(flag, value, sem="release", scope="sys")


@triton.jit
def _wait(flag, target, err_ptr, max_spin):
    # cas(-1, -1) is an acquire read that is not hoisted out of the loop; the
    # difference keeps the compare right across int32 wrap. Fast path avoids
    # touching err_ptr when the flag is already ready.
    i = 0
    v = tl.atomic_cas(flag, -1, -1, sem="acquire", scope="sys")
    active = tl.full((), True, tl.int1)
    while active & ((v - target) < 0) & (i < max_spin):
        if (i & 63) == 0:
            active = tl.atomic_cas(err_ptr, 0, 0, sem="acquire", scope="gpu") == 0
        if active:
            v = tl.atomic_cas(flag, -1, -1, sem="acquire", scope="sys")
            i += 1
    ready = active & ((v - target) >= 0)
    if active & ~ready:
        tl.atomic_add(err_ptr, 1, sem="release", scope="gpu")
    tl.debug_barrier()
    return ready


@triton.jit
def _remote_data(ctx: tl.constexpr, peer, dtype: tl.constexpr):
    # Data uses transfer markers; atomics require actual device pointers.
    # TODO(FlagCX): Implement and export these Device IR calls through CoopOps:
    #   flagcxDevStoreReg: registers -> peer DevMem; flagcxDevLoadReg: peer DevMem -> registers.
    #   flagcxDevPutFromPtr: local tensor -> peer DevMem; flagcxDevGetToPtr: peer DevMem -> local tensor.
    # TODO(FlagTree): Extend device copy matching and LLVM lowering without a new Python API.
    #   Pass ordinary local pointers directly instead of treating them as registered windows.
    #   Lower each register load/store in place, even with intervening math or multiple uses of a load.
    #   Preserve prefix masks, other and .cg; use Bulk16 per lane with WarpStriped4x32 at the target warp width.
    return tle.remote(ctx, shard_id=peer, space="device", dtype=dtype, mode="copy", coopkind="block")
