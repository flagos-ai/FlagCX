# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Intra-node fused RS + mHC post/pre-norm + RMSNorm + AG distributed op.

Migrated target for FlagTree `12-intra-node-rs-mhc-prenorm-big-ag.py`:
  - PPU single-kernel path: `rs_mhc_ag_ring_kernel` (uses `libflagcx_ppu_bulk.bc`)
  - HCU three-stage path:   `rs_mhc_post_ring_kernel`
                            -> AITER split-K projection + sqrsum
                            -> `mhc_pre_norm_ag_ring_kernel`
"""

from __future__ import annotations

from typing import Optional

import torch

from .comm import FusedComm

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - allow import on CPU-only hosts
    triton = None
    tl = None

HC = 4
MIX = HC * (2 + HC)  # 24
MIX_PAD = 32
_FN_ORDER = list(range(2 * HC, MIX)) + list(range(2 * HC))


def pad_fn(fn: torch.Tensor) -> torch.Tensor:
    """Reorder and pad `[24, 4H]` fp32 mHC projection weights to `[32, 4H]`."""
    out = torch.zeros(MIX_PAD, fn.shape[1], dtype=torch.float32, device=fn.device)
    out[:MIX] = fn[_FN_ORDER]
    return out


if triton is not None:

    @triton.jit
    def rs_mhc_ag_ring_kernel(
        x_addr,         # [T, H] bf16 partial sums (16B aligned)
        res_addr,       # [Tl, 4, H] bf16 local residual shard, updated in place
        w_addr,         # [H] bf16 norm weight
        out_addr,       # [T, H] bf16 output y (or d when D_ONLY)
        res_ptr,        # residual tensor view for GEMM loads
        post_ptr,       # [Tl, 4] fp32, updated in place
        comb_ptr,       # [Tl, 4, 4] fp32, updated in place
        fn_ptr,         # [32, 4H] fp32 padded projection weight
        scale_ptr,      # [3] fp32
        base_ptr,       # [24] fp32
        dump_ptr,       # [Tl, 25] fp32 (when DUMP)
        pre_ptr,        # [max_chunk, 4] fp32 scratch
        partial,
        post_ready,
        mix_ready,
        dev_comm_ptr,   # flagcxDevComm device pointer
        dev_mem_ptr,    # flagcxDevMem device pointer (workspace + flags)
        order_ptr,      # [C, W] int32
        pos_ptr,        # [C] int32
        err_ptr,        # [1] int32
        num_tokens,
        chunk,
        slot_bytes,
        par_off,
        flag_off_bytes,
        rank,
        nchan,
        rms_eps,
        pre_eps,
        sk_eps,
        post_mult,
        norm_eps,
        fbase,
        max_spin,
        WORLD: tl.constexpr,
        H: tl.constexpr,
        V: tl.constexpr,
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
        # TODO(migrate): port PPU single-kernel body from
        # FlagTree 12-intra-node-rs-mhc-prenorm-big-ag.py:478
        # using FlagCX `intra_peer_ptr` + `libflagcx_ppu_bulk.bc`.
        pass

    @triton.jit
    def rs_mhc_post_ring_kernel(
        x_addr,         # [T, H] bf16 partial sums
        res_addr,       # [Tl, 4, H] bf16 (or [T, H] out when D_ONLY)
        post_ptr,       # [Tl, 4] fp32
        comb_ptr,       # [Tl, 4, 4] fp32
        dev_comm_ptr,   # flagcxDevComm device pointer
        dev_mem_ptr,    # flagcxDevMem device pointer
        order_ptr,      # [C, W] int32
        pos_ptr,        # [C] int32
        err_ptr,        # [1] int32
        num_tokens,
        chunk,
        slot_bytes,
        par_off,
        flag_off_bytes,
        rank,
        nchan,
        fbase,
        max_spin,
        WORLD: tl.constexpr,
        H: tl.constexpr,
        V: tl.constexpr,
        NT: tl.constexpr,
        BM: tl.constexpr,
        D_ONLY: tl.constexpr = False,
    ):
        # TODO(migrate): port HCU stage-1 body from
        # FlagTree 12-intra-node-rs-mhc-prenorm-big-ag.py:758.
        pass

    @triton.jit
    def mhc_pre_norm_ag_ring_kernel(
        res_addr,       # [Tl, 4, H] bf16
        w_addr,         # [H] bf16 norm weight
        out_addr,       # [T, H] bf16 gathered output y
        post_ptr,       # [Tl, 4] fp32, updated in place
        comb_ptr,       # [Tl, 4, 4] fp32, updated in place
        mix_ptr,        # [SPLITS, Tl, 24] fp32 from stage-2 projection
        sq_ptr,         # [SPLITS, Tl] fp32 from stage-2 projection
        scale_ptr,      # [3] fp32
        base_ptr,       # [24] fp32
        dump_ptr,       # [Tl, 25] fp32 (when DUMP)
        pre_ptr,        # [max_chunk, 4] fp32 scratch
        dev_comm_ptr,   # flagcxDevComm device pointer
        dev_mem_ptr,    # flagcxDevMem device pointer
        order_ptr,      # [C, W] int32
        pos_ptr,        # [C] int32
        err_ptr,        # [1] int32
        num_tokens,
        chunk,
        slot_bytes,
        par_off,
        flag_off_bytes,
        rank,
        nchan,
        rms_eps,
        pre_eps,
        sk_eps,
        post_mult,
        norm_eps,
        fbase,
        max_spin,
        WORLD: tl.constexpr,
        H: tl.constexpr,
        V: tl.constexpr,
        NT: tl.constexpr,
        BM: tl.constexpr,
        SPLITS: tl.constexpr,
        REPEAT: tl.constexpr,
        DUMP: tl.constexpr,
    ):
        # TODO(migrate): port HCU stage-3 body from
        # FlagTree 12-intra-node-rs-mhc-prenorm-big-ag.py:839.
        pass


class fused_rs_mhc_prenorm_ag:
    """Unified launcher for intra-node RS + mHC post/pre-norm + RMSNorm + AG.

    Inputs:
      - `x`: `[T, H]` bf16 partial sums (`H % 256 == 0`; HCU requires `H == 4096`)
      - `residual`: `[Tl, 4, H]` bf16, updated in place
      - `post`: `[Tl, 4]` fp32, updated in place
      - `comb`: `[Tl, 4, 4]` fp32, updated in place
      - `fn`: `[24, 4H]` fp32
      - `hc_scale`: `[3]` fp32, `hc_base`: `[24]` fp32, `norm_weight`: `[H]` bf16
      - scalars: `rms_eps`, `hc_pre_eps`, `hc_sinkhorn_eps`,
        `hc_post_mult_value`, `sinkhorn_repeat`, `norm_eps`
    Outputs:
      - `out`: `[T, H]` bf16 (optional `dump`: `[Tl, 25]` fp32)
    """

    @staticmethod
    def parity_bytes(world_size: int, max_tokens: int, hidden_size: int) -> int:
        chunk = (max_tokens + world_size - 1) // world_size
        return (2 * world_size - 2) * chunk * hidden_size * 2  # bf16

    def __init__(
        self,
        comm: FusedComm,
        max_tokens: int,
        hidden_size: int = 4096,
        hc_mult: int = HC,
        backend: str = "auto",
    ):
        if hc_mult != HC or hidden_size < 256 or hidden_size % 256 != 0:
            raise ValueError(f"requires hc_mult={HC} and hidden_size % 256 == 0, got {hc_mult}, {hidden_size}")
        if self.parity_bytes(comm.world_size, max_tokens, hidden_size) > comm.parity_bytes:
            raise ValueError("FusedComm workspace too small for fused_rs_mhc_prenorm_ag")
        self.comm = comm
        self.max_tokens = max_tokens
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.backend = backend
        self.slot_elems = ((max_tokens + comm.world_size - 1) // comm.world_size) * hidden_size

    def ring_d(self, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Communication-only RS + AG over the same ring (for tests/benchmarks)."""
        raise NotImplementedError("TODO(migrate): wire ring_d dispatch")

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
    ) -> torch.Tensor:
        raise NotImplementedError("TODO(migrate): wire PPU single-kernel / HCU three-stage dispatch")


__all__ = [
    "HC",
    "MIX",
    "MIX_PAD",
    "pad_fn",
    "fused_rs_mhc_prenorm_ag",
]
