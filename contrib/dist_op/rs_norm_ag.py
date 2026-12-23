# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Intra-node fused RS/AG + RMSNorm (+ optional FP8 quant) distributed ops.

Migrated target for FlagTree `10-intra-node-rs-norm-ag.py`:
  1. `rs_norm_ag_kernel`       -> `fused_rs_add_rms_norm_ag`
  2. `qkv_norm_ag_kernel`      -> `fused_qkv_norm_ag`
  3. `qkv_norm_fp8_ag_kernel`  -> `fused_qkv_norm_fp8_ag`
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch

from .comm import FusedComm

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - allow import on CPU-only hosts
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def rs_norm_ag_kernel(
        x_ptr,          # [T, H] partial sums (bf16/fp16)
        res_ptr,        # [Tl, H] local residual shard, updated in place
        w_ptr,          # [H] RMSNorm weight
        out_ptr,        # [T, H] (gather & !quant) or [Tl, H]
        q_ptr,          # [T or Tl, H] float8_e4m3fn (when QUANT)
        s_ptr,          # [T or Tl, 1] float32 scale (when QUANT)
        dev_comm_ptr,   # flagcxDevComm device pointer
        dev_mem_ptr,    # flagcxDevMem device pointer (workspace + flags)
        order_ptr,      # [C, W] int32 ring order
        pos_ptr,        # [C] int32 local position in ring
        err_ptr,        # [1] int32 timeout counter
        call_state_ptr, # [4] int32 graph epoch state
        num_tokens,
        chunk,
        slot_elems,
        flag_off,
        parity_elems,
        host_parity,
        host_base,
        rank,
        nchan,
        eps,
        max_spin,
        WORLD: tl.constexpr,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
        TWO_SHOT: tl.constexpr,
        DO_AG: tl.constexpr,
        QUANT: tl.constexpr,
        FP8_MAX: tl.constexpr,
        SCALE_MIN: tl.constexpr,
        BLOCK_W: tl.constexpr,
        DEVICE_EPOCH: tl.constexpr,
    ):
        # TODO(migrate): port body from FlagTree 10-intra-node-rs-norm-ag.py:277
        # using `intra_peer_ptr(dev_mem_ptr, ...)` from `._device_ops`.
        pass

    @triton.jit
    def qkv_norm_ag_kernel(
        x_ptr,          # [Tl, D] local rows of [q | kv | rest]
        qw_ptr,         # [Q] RMSNorm weight for Q
        kvw_ptr,        # [KV] RMSNorm weight for KV
        out_ptr,        # [T, D] gathered output
        dev_comm_ptr,   # flagcxDevComm device pointer
        dev_mem_ptr,    # flagcxDevMem device pointer
        order_ptr,      # [C, W] int32
        pos_ptr,        # [C] int32
        err_ptr,        # [1] int32
        call_state_ptr, # [4] int32
        num_tokens,
        chunk,
        slot_elems,
        flag_off,
        parity_elems,
        host_parity,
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
        DEVICE_EPOCH: tl.constexpr,
    ):
        # TODO(migrate): port body from FlagTree 10-intra-node-rs-norm-ag.py:454.
        pass

    @triton.jit
    def qkv_norm_fp8_ag_kernel(
        qkv_ptr,        # [Tl, Q + KV + R_PE] bf16/fp16
        kw_ptr,         # [Tl, KW] bf16/fp16 (unused if not HAS_KW)
        qw_ptr,         # [Q]
        kvw_ptr,        # [KV]
        q_fp8_ptr,      # [T, Q] float8_e4m3fn
        q_scale_ptr,    # [T, 1] float32
        kv_ptr,         # [T, KV] bf16/fp16
        kpe_ptr,        # [T, R_PE] bf16/fp16
        kw_out_ptr,     # [T, KW] bf16/fp16
        dev_comm_ptr,   # flagcxDevComm device pointer
        dev_mem_ptr,    # flagcxDevMem device pointer
        order_ptr,      # [C, W] int32
        pos_ptr,        # [C] int32
        err_ptr,        # [1] int32
        call_state_ptr, # [4] int32
        num_tokens,
        chunk,
        slot_words,
        flag_off,
        parity_words,
        host_parity,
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
        ROW_W: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_KV: tl.constexpr,
        BLOCK_R2: tl.constexpr,
        BLOCK_KW2: tl.constexpr,
        BLOCK_W: tl.constexpr,
        FP8_MAX: tl.constexpr,
        SCALE_MIN: tl.constexpr,
        DEVICE_EPOCH: tl.constexpr,
    ):
        # TODO(migrate): port body from FlagTree 10-intra-node-rs-norm-ag.py:545.
        pass


class fused_rs_add_rms_norm_ag:
    """Fused ReduceScatter + residual add + RMSNorm + optional AllGather / FP8 quant.

    Inputs:
      - `x`: `[T, H]` partial sums (bf16/fp16)
      - `residual`: `[Tl, H]` local shard, updated in place
      - `weight`: `[H]`
      - `eps`: float
      - `gather`: bool (True -> full `[T, H]`, False -> local `[Tl, H]`)
      - `quant`: bool (True -> returns `(out [Tl, H], q [T|Tl, H] fp8, scale [T|Tl, 1] fp32)`)
    """

    @staticmethod
    def parity_bytes(world_size: int, max_tokens: int, hidden_size: int, dtype: torch.dtype) -> int:
        elt = torch.empty((), dtype=dtype).element_size()
        chunk = (max_tokens + world_size - 1) // world_size
        return (2 * world_size - 2) * chunk * hidden_size * elt

    def __init__(
        self,
        comm: FusedComm,
        max_tokens: int,
        hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
    ):
        if self.parity_bytes(comm.world_size, max_tokens, hidden_size, dtype) > comm.parity_bytes:
            raise ValueError("FusedComm workspace too small for fused_rs_add_rms_norm_ag")
        self.comm = comm
        self.max_tokens = max_tokens
        self.hidden_size = hidden_size
        self.dtype = dtype
        self.slot_elems = ((max_tokens + comm.world_size - 1) // comm.world_size) * hidden_size
        self.parity_elems = comm.parity_bytes // torch.empty((), dtype=dtype).element_size()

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
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        raise NotImplementedError("TODO(migrate): wire launch to rs_norm_ag_kernel")


class fused_qkv_norm_ag:
    """Fused Q/KV RMSNorm + AllGather for scattered MLA `qkv_a` rows.

    Inputs:
      - `x`: `[Tl, D]` local rows (`[q | kv | rest]`, `D >= Q + KV`)
      - `num_tokens`: global `T`
      - `q_weight`: `[Q]`, `q_eps`: float
      - `kv_weight`: `[KV]`, `kv_eps`: float
    Output:
      - `out`: `[T, D]` with Q and KV normed and `rest` passed through
    """

    @staticmethod
    def parity_bytes(world_size: int, max_tokens: int, row_dim: int, dtype: torch.dtype) -> int:
        elt = torch.empty((), dtype=dtype).element_size()
        chunk = (max_tokens + world_size - 1) // world_size
        return (world_size - 1) * chunk * row_dim * elt

    def __init__(
        self,
        comm: FusedComm,
        max_tokens: int,
        q_dim: int,
        kv_dim: int,
        row_dim: int,
        dtype: torch.dtype = torch.bfloat16,
    ):
        if q_dim <= 0 or kv_dim <= 0 or q_dim + kv_dim > row_dim:
            raise ValueError(f"invalid split q={q_dim}, kv={kv_dim} for row_dim={row_dim}")
        if self.parity_bytes(comm.world_size, max_tokens, row_dim, dtype) > comm.parity_bytes:
            raise ValueError("FusedComm workspace too small for fused_qkv_norm_ag")
        self.comm = comm
        self.max_tokens = max_tokens
        self.q_dim = q_dim
        self.kv_dim = kv_dim
        self.row_dim = row_dim
        self.dtype = dtype
        self.slot_elems = ((max_tokens + comm.world_size - 1) // comm.world_size) * row_dim
        self.parity_elems = comm.parity_bytes // torch.empty((), dtype=dtype).element_size()

    def __call__(
        self,
        x: torch.Tensor,
        num_tokens: int,
        q_weight: torch.Tensor,
        q_eps: float,
        kv_weight: torch.Tensor,
        kv_eps: float,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError("TODO(migrate): wire launch to qkv_norm_ag_kernel")


class fused_qkv_norm_fp8_ag:
    """Fused Q(RMSNorm+FP8) / KV(RMSNorm) / KPE / optional KW AllGather.

    Inputs:
      - `qkv`: `[Tl, Q + KV + R_PE]` (bf16/fp16)
      - `num_tokens`: global `T`
      - `q_weight`: `[Q]`, `q_eps`: float
      - `kv_weight`: `[KV]`, `kv_eps`: float
      - `kw`: optional `[Tl, KW]` (bf16/fp16)
    Outputs:
      - `(q_fp8 [T, Q], q_scale [T, 1], kv_out [T, KV], kpe_out [T, R_PE], kw_out [T, KW] | None)`
    """

    @staticmethod
    def row_words(q_dim: int, kv_dim: int, kpe_dim: int, kw_dim: int = 0) -> int:
        raw = q_dim // 4 + kv_dim // 2 + kpe_dim // 2 + kw_dim // 2 + 1
        return ((raw + 3) // 4) * 4

    @staticmethod
    def parity_bytes(
        world_size: int,
        max_tokens: int,
        q_dim: int,
        kv_dim: int,
        kpe_dim: int,
        kw_dim: int = 0,
    ) -> int:
        rw = fused_qkv_norm_fp8_ag.row_words(q_dim, kv_dim, kpe_dim, kw_dim)
        chunk = (max_tokens + world_size - 1) // world_size
        return (world_size - 1) * chunk * rw * 4

    def __init__(
        self,
        comm: FusedComm,
        max_tokens: int,
        q_dim: int,
        kv_dim: int,
        kpe_dim: int,
        kw_dim: int = 0,
        dtype: torch.dtype = torch.bfloat16,
    ):
        if q_dim <= 0 or kv_dim <= 0 or kpe_dim < 0 or kw_dim < 0:
            raise ValueError(f"invalid dims q={q_dim}, kv={kv_dim}, kpe={kpe_dim}, kw={kw_dim}")
        if q_dim % 4 or kv_dim % 2 or kpe_dim % 2 or kw_dim % 2:
            raise ValueError("alignment requires q_dim % 4 == 0 and kv_dim/kpe_dim/kw_dim % 2 == 0")
        if self.parity_bytes(comm.world_size, max_tokens, q_dim, kv_dim, kpe_dim, kw_dim) > comm.parity_bytes:
            raise ValueError("FusedComm workspace too small for fused_qkv_norm_fp8_ag")
        self.comm = comm
        self.max_tokens = max_tokens
        self.q_dim = q_dim
        self.kv_dim = kv_dim
        self.kpe_dim = kpe_dim
        self.kw_dim = kw_dim
        self.qkv_dim = q_dim + kv_dim + kpe_dim
        self.dtype = dtype
        self._row_words = self.row_words(q_dim, kv_dim, kpe_dim, kw_dim)
        self.slot_words = ((max_tokens + comm.world_size - 1) // comm.world_size) * self._row_words
        self.parity_words = comm.parity_bytes // 4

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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        raise NotImplementedError("TODO(migrate): wire launch to qkv_norm_fp8_ag_kernel")


__all__ = [
    "fused_rs_add_rms_norm_ag",
    "fused_qkv_norm_ag",
    "fused_qkv_norm_fp8_ag",
]
