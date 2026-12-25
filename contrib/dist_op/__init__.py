# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Intra-node distributed fused operators of FlagCX.

The operators run Triton kernels in which communication is a direct read or write of a
peer's registered workspace, through FlagCX Device API (``flagcxCommWindowRegister`` +
``flagcxDevMemCreate`` + Device IR ``flagcxGetIntraPointerC``). They stand beside the collectives
of ``flagcx.h``: an explicit entry per operator, not a hook inside a standard collective.

Usage, on one node, with the ranks of the group on one device each::

    export FLAGCX_USE_HETERO_COMM=1
    export FLAGCX_VMM_ENABLE=0
    PYTHONPATH=<FlagCX>/contrib python ...

    import dist_op
    with dist_op.FusedComm(parity_bytes, group=tp_group) as comm:
        rs_norm = dist_op.fused_rs_add_rms_norm_ag(comm, max_tokens, hidden_size)
        y = rs_norm(x, residual, weight, eps)   # all_reduce(x) + fused_add_rms_norm

``parity_bytes`` is the largest ``<op>.parity_bytes(...)`` of the operators sharing the
communicator. Every rank of the group must make the same calls in the same order.

The mHC operator is the exception: ``fused_rs_mhc_prenorm_ag`` owns its communicator, with
the slots and the channels of its own ring::

    with dist_op.fused_rs_mhc_prenorm_ag(tp_group, device, max_tokens) as mhc:
        y = mhc(x, residual, post, comb, fn, hc_scale, hc_base, norm_weight, *eps_and_factors)

The device bitcode is built for the platform, ``make <platform>=1 device_bitcode
DEVICE_BITCODE_ARCH=<arch>``. On BW1101 the arch has to be ``gfx938:xnack-``: the plain
``gfx938`` build carries ``sramecc+``, and the HCU Triton backend assembles with
``-mcpu=gfx938:xnack-`` and rejects it.
"""

from .comm import FusedComm
from .platform import HcuPlatform, Platform, PpuPlatform, detect_platform
from .rs_mhc_ag import HC, MIX, fused_rs_mhc_prenorm_ag, pad_fn
from .rs_norm_ag import fused_qkv_norm_ag, fused_qkv_norm_fp8_ag, fused_rs_add_rms_norm_ag

__all__ = [
    "FusedComm",
    "Platform",
    "PpuPlatform",
    "HcuPlatform",
    "detect_platform",
    "fused_rs_add_rms_norm_ag",
    "fused_qkv_norm_ag",
    "fused_qkv_norm_fp8_ag",
    "fused_rs_mhc_prenorm_ag",
    "pad_fn",
    "HC",
    "MIX",
]
