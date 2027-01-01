# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Intra-node fused operators for a single FlagTree TLE world.

The kernels target TLE copy lowering for ordinary tensor pointers and register
values. These Device IR extensions are declarations only in this revision.

In a dedicated vendor PyTorch environment (also AITER TileLang for HCU mHC),
use ``bash contrib/dist_op/install.sh hcu`` on BW1101 or ``ppu`` on PPU 810E.
Run the two torchrun examples under ``contrib/dist_op/tests``. For an application,
source ``contrib/dist_op/env.sh`` first and put ``contrib`` on PYTHONPATH::

    from triton.experimental.tle import language as tle
    from dist_op import fused_rs_add_rms_norm_ag, fused_rs_mhc_prenorm_ag

    tle.init_communicator()
    try:
        rs = fused_rs_add_rms_norm_ag(max_tokens, hidden_size)
        mhc = fused_rs_mhc_prenorm_ag(device, max_tokens)
        y = rs(x, residual, weight, eps)
    finally:
        tle.cleanup_communicator()

TLE owns the default process group and all registered windows. Construct operators
once in the same order on every rank, then reuse them. Do not initialize a second
process group, pass a TP subgroup, or clean up TLE between operator calls.
"""

from .rs_mhc_ag import HC, MIX, fused_rs_mhc_prenorm_ag, pad_fn
from .rs_norm_ag import fused_rs_add_rms_norm_ag

__all__ = ["fused_rs_add_rms_norm_ag", "fused_rs_mhc_prenorm_ag", "pad_fn", "HC", "MIX"]
