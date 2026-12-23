# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device-side Triton primitives backed by FlagCX Device API LLVM bitcode.

Replaces hand-rolled IPC pointer tables (`peer_ptr`) and ad-hoc PPU bulk
bitcode with FlagCX's exported device IR symbols:
  - `libflagcx_device.bc`: `flagcxGetIntraPointerC`, `flagcxDevSignalInc`,
    `flagcxDevWaitSignal` (see `bindings/ir/public_symbols.txt`)
  - `libflagcx_ppu_bulk.bc`: `flagcxPpuBulkLoad{Lo,Hi}`,
    `flagcxPpuBulkLoadRecv{Lo,Hi}`, `flagcxPpuBulkStore`,
    `flagcxPpuRemoteBulkStore` (see `bindings/ir/ppu/bulk_ir.h`)
"""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - allow import on CPU-only hosts
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def intra_peer_ptr(dev_mem_ptr, byte_offset, peer_rank, elem_dtype: tl.constexpr):
        """Resolve intra-node peer address via `flagcxGetIntraPointerC`."""
        return tl.extern_fn(
            "flagcxGetIntraPointerC",
            dev_mem_ptr,
            byte_offset.to(tl.uint64),
            peer_rank.to(tl.int32),
            return_type=tl.pointer_type(elem_dtype),
        )

    @triton.jit
    def signal_flag(flag_ptr, value):
        """Release-store a per-pid synchronization flag."""
        tl.atomic_xchg(flag_ptr, value, sem="release", scope="sys")

    @triton.jit
    def wait_flag(flag_ptr, target, err_ptr, max_spin):
        """Acquire-spin until `flag_ptr` reaches `target` (with wrap-safe diff)."""
        spins = 0
        v = tl.atomic_cas(flag_ptr, -1, -1, sem="acquire", scope="sys")
        while (v - target) < 0 and spins < max_spin:
            v = tl.atomic_cas(flag_ptr, -1, -1, sem="acquire", scope="sys")
            spins += 1
        if (v - target) < 0:
            tl.atomic_add(err_ptr, 1)

    # ---- PPU 512B warp-bulk extern wrappers (backed by libflagcx_ppu_bulk.bc) ----
    # TODO(migrate): bind via `core.extern` / `extern_elementwise` matching
    # `bindings/ir/ppu/bulk_ir.h` symbols (`flagcxPpu*`).

__all__ = [
    "intra_peer_ptr",
    "signal_flag",
    "wait_flag",
]
