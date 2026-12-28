# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device side of the fused ops: FlagCX peer pointers, the ring flag protocol and the PPU bulk I/O.

Ported from FlagTree ``python/tutorials/tle/10-intra-node-rs-norm-ag.py`` and
``12-intra-node-rs-mhc-prenorm-big-ag.py``. The kernels reach peer memory through
one hook, ``PEER_PTR(dev_mem, rank, dtype, offset)``. It resolves inside the
kernel through FlagCX Device IR ``flagcxGetIntraPointerC`` from the
``flagcxDevMem`` descriptor of the registered workspace, so no peer address
table, IPC handle or TLE context is passed to the kernel any more. A launch
links the FlagCX device bitcode::

    kernel[grid](..., extern_libs={"flagcx": "<libflagcx_device.bc>"})

Flags keep the protocol of the tutorials: one int32 per program in the tail of
the same registered workspace, reachable through the same hook.

The PPU 810E warp bulk loads and stores are FlagCX's own device bitcode,
``libflagcx_ppu_bulk.bc``: one warp, one common 512B-aligned base, 16B per lane
as two int64. A launch that uses it links it next to the device bitcode.
"""

import triton
import triton.language as tl
from triton.language import core

# Keys of libflagcx_device.bc and libflagcx_ppu_bulk.bc in the launch-time extern_libs.
FLAGCX_LIB = "flagcx"
PPU_BULK_LIB = "flagcx_ppu_bulk"


@core.extern
def flagcx_intra_pointer(dev_mem, byte_offset, peer, _semantic=None):
    """FlagCX Device IR ``flagcxGetIntraPointerC(mem, offset, peer)``: byte `offset` of
    `peer`'s view of the DevMem at the int64 address `dev_mem`, as an int64 address, 0
    when `peer` is not reachable.

    The IR takes and returns generic pointers, ``(ptr, i64, i32) -> ptr``, so the call is
    built with exactly these operand types. A device pointer of another address space, or
    an int32 offset, leaves the call on a same-named declaration whose body is never
    linked in: PPU's compiler stops at ``callee should have been handled before caller``.
    """
    ptr = core.pointer_type(core.int8, 0)
    mem = core.cast(dev_mem, ptr, _semantic=_semantic)
    byte_offset = core.cast(byte_offset, core.int64, _semantic=_semantic)
    peer = core.cast(peer, core.int32, _semantic=_semantic)
    out = core.tensor(
        _semantic.builder.create_extern_elementwise(
            FLAGCX_LIB, "", "flagcxGetIntraPointerC",
            [mem.handle, byte_offset.handle, peer.handle], ptr.to_ir(_semantic.builder), True),
        ptr)
    return _semantic.cast(out, core.int64, None)


@triton.jit
def dev_mem_view(dev_mem_ptr):
    # int64 kernel argument: the address of the workspace's flagcxDevMem descriptor
    return tl.cast(dev_mem_ptr, tl.int64)


@triton.jit
def peer_ptr(dev_mem, rank, dtype: tl.constexpr, offset):
    # element `offset` of `rank`'s registered workspace, as a `dtype` pointer
    addr = flagcx_intra_pointer(dev_mem, tl.cast(offset, tl.int64) * (dtype.primitive_bitwidth // 8),
                                tl.cast(rank, tl.int32))
    return addr.to(tl.pointer_type(dtype))


@triton.jit
def peer_addr(dev_mem, rank, byte_offset):
    # byte address of `byte_offset` in `rank`'s registered workspace, for the kernels
    # that work on int64 addresses
    return flagcx_intra_pointer(dev_mem, tl.cast(byte_offset, tl.int64), tl.cast(rank, tl.int32))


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
def _recv_load(ptr, mask):
    return tl.load(ptr, mask=mask, other=0.0, cache_modifier=".cg")


@triton.jit
def _remote_store(ptr, value, mask):
    tl.store(ptr, value, mask=mask)


# ---- PPU 810E warp bulk I/O: FlagCX libflagcx_ppu_bulk.bc ----
# A full warp supplies one common 512B-aligned base and one uint4 payload per lane,
# passed as the two int64 lo and hi. Word j of lane l is word 32*j + l in memory.

def _ext(name, args, ret, _semantic):
    # is_pure=False: stores have no used result, peer-slot loads must stay after the wait
    sig = (core.int64,) * len(args)
    return core.extern_elementwise("", "", args, {sig: (name, ret)}, is_pure=False, _semantic=_semantic)


@core.extern
def _rbulk_st(p, lo, hi, _semantic=None):
    # 512B to a peer's address
    return _ext("flagcxPpuRemoteBulkStore", [p, lo, hi], core.int32, _semantic)


@core.extern
def _bulk_st(p, lo, hi, _semantic=None):
    return _ext("flagcxPpuBulkStore", [p, lo, hi], core.int32, _semantic)


@core.extern
def _ld_lo(p, _semantic=None):
    return _ext("flagcxPpuBulkLoadLo", [p], core.int64, _semantic)


@core.extern
def _ld_hi(p, _semantic=None):
    return _ext("flagcxPpuBulkLoadHi", [p], core.int64, _semantic)


@core.extern
def _ldv_lo(p, _semantic=None):
    # written by peers: bypass L1
    return _ext("flagcxPpuBulkLoadRecvLo", [p], core.int64, _semantic)


@core.extern
def _ldv_hi(p, _semantic=None):
    return _ext("flagcxPpuBulkLoadRecvHi", [p], core.int64, _semantic)


@core.extern
def _warp_copy(dst, src, _semantic=None):
    # 512B warp copy via PlatformTraits<PpuPlatform>::CoopOps::copyBytes(CoopWarp)
    return _ext("flagcxPpuWarpCopy", [dst, src], core.int32, _semantic)


@core.extern
def _warp_copy_recv(dst, src, _semantic=None):
    return _ext("flagcxPpuWarpCopyRecv", [dst, src], core.int32, _semantic)


@core.extern
def _warp_copy_remote(dst, src, _semantic=None):
    return _ext("flagcxPpuWarpCopyRemote", [dst, src], core.int32, _semantic)


@core.extern
def _warp_copy_recv_remote(dst, src, _semantic=None):
    return _ext("flagcxPpuWarpCopyRecvRemote", [dst, src], core.int32, _semantic)