# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for dist_op hot-path warmup, timeout checks and inference_mode weight caching."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch


def _load_ops():
    def jit(fn=None, **kwargs):
        return fn if fn is not None else lambda f: f

    tl = SimpleNamespace(core=SimpleNamespace(extern=jit), constexpr=object)
    triton = SimpleNamespace(
        jit=jit,
        language=tl,
        cdiv=lambda a, b: (a + b - 1) // b,
        next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
    )
    modules = {"triton": triton, "triton.language": tl}
    with patch.dict(sys.modules, modules), patch.object(
        sys, "path", [str(Path(__file__).resolve().parents[2]), *sys.path]
    ):
        import dist_op
        return dist_op


ops = _load_ops()
BF = torch.bfloat16


def _fake_comm(rank=0, check_errors=False):
    comm = object.__new__(ops.FusedComm)
    comm.device = torch.device("cpu")
    comm.platform = Mock(fp8_supported=True)
    comm.platform.api.is_current_stream_capturing.return_value = False
    comm.platform.kernel_args.return_value = {}
    comm.platform.num_warps.return_value = 1
    comm.group, comm.rank, comm.world_size = None, rank, 2
    comm.max_programs = comm.nchannels = 1
    comm.mode, comm.parities, comm.parity_bytes = "ring", 2, 1024
    comm.data_bytes, comm.flag_off = 2048, 512
    comm.buf = torch.empty(comm.data_bytes, dtype=torch.uint8)
    comm.flags = comm.order = comm.pos = comm.call_state = None
    comm.dev_mem_dptr = comm._signals = comm._seq = 0
    comm.closed = comm.cuda_graph = False
    comm.check_errors_on_call = check_errors
    comm._warmed = set()
    comm.err = torch.zeros(1, dtype=torch.int32)
    comm.bitcode_path, comm.max_spin = "test.bc", 1
    return comm


class DistOpHotPathAndInferenceTests(unittest.TestCase):
    def test_cold_warmup_coordinates_once_and_hot_path_has_zero_collectives(self):
        comm = _fake_comm()
        op = ops.fused_rs_add_rms_norm_ag(comm, 2, 256)
        kernel = MagicMock()
        comm.platform.kernel.return_value = kernel
        x = torch.ones(2, 256, dtype=BF)
        res = torch.ones(1, 256, dtype=BF)
        w = torch.ones(256, dtype=BF)

        with patch("torch.distributed.barrier") as barrier, patch("torch.distributed.all_reduce") as all_reduce:
            op(x, res, w, 1e-6)
            op(x, res, w, 1e-6)
            op(x, res, w, 1e-6)

        # Warmup + barrier happen once on cold specialization; hot calls run with zero collectives.
        self.assertEqual(kernel.warmup.call_count, 1)
        self.assertEqual(barrier.call_count, 1)
        self.assertEqual(all_reduce.call_count, 0)
        self.assertEqual(kernel.__getitem__.return_value.call_count, 3)

    def test_optional_and_explicit_timeout_checks(self):
        comm = _fake_comm()
        op = ops.fused_rs_add_rms_norm_ag(comm, 2, 256)
        kernel = MagicMock()
        comm.platform.kernel.return_value = kernel

        def fail_wait(*args, **kwargs):
            comm.err.fill_(1)

        kernel.__getitem__.return_value.side_effect = fail_wait
        x = torch.ones(2, 256, dtype=BF)
        res = torch.ones(1, 256, dtype=BF)
        w = torch.ones(256, dtype=BF)

        with patch("torch.distributed.barrier"):
            # Default async path does not sync/raise on launch; explicit check_errors() surfaces it.
            op(x, res, w, 1e-6)
            with self.assertRaises(TimeoutError):
                comm.check_errors()

            # Per-call check_errors=True raises directly without AllReduce.
            comm.err.zero_()
            with patch("torch.distributed.all_reduce") as all_reduce:
                with self.assertRaises(TimeoutError):
                    op(x, res, w, 1e-6, check_errors=True)
                self.assertEqual(all_reduce.call_count, 0)

    def test_inference_mode_fn_caches_and_invalidates_explicitly(self):
        mhc = object.__new__(ops.fused_rs_mhc_prenorm_ag)
        mhc._fn_cache = {}
        with torch.inference_mode():
            fn = torch.arange(ops.MIX * 64, dtype=torch.float32).view(ops.MIX, 64)
        self.assertTrue(torch.is_inference(fn))

        p1 = mhc._fn(fn)
        p2 = mhc._fn(fn)
        self.assertIs(p1, p2)
        self.assertEqual(tuple(p1.shape), (32, 64))
        self.assertTrue(torch.equal(p1[16], fn[0]))  # _FN_ORDER places row 0 (pre[0]) at row 16

        with torch.inference_mode():
            fn.zero_()
        # Without invalidation, cached pad stays untouched (explicit invalidation contract).
        self.assertIs(mhc._fn(fn), p1)
        mhc.invalidate_fn_cache()
        p3 = mhc._fn(fn)
        self.assertIsNot(p3, p1)
        self.assertTrue(p3.eq(0).all())


if __name__ == "__main__":
    unittest.main()
