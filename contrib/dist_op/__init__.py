# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Distributed fused operators built on FlagCX Device API."""

from .comm import FusedComm, row_range
from .rs_mhc_ag import fused_rs_mhc_prenorm_ag, pad_fn
from .rs_norm_ag import (
    fused_qkv_norm_ag,
    fused_qkv_norm_fp8_ag,
    fused_rs_add_rms_norm_ag,
)

__all__ = [
    "FusedComm",
    "row_range",
    "fused_rs_add_rms_norm_ag",
    "fused_qkv_norm_ag",
    "fused_qkv_norm_fp8_ag",
    "fused_rs_mhc_prenorm_ag",
    "pad_fn",
]
