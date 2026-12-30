# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU regressions for dist_op hot-path warmup, timeout checks and inference_mode weight caching."""

import os
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch


def _load_ops():
    def jit(fn=None, **kwargs):
        return fn if fn is not None else lambda f: f

    tl = SimpleNamespace(constexpr=object)
    triton = SimpleNamespace(
        jit=jit,
        language=tl,
        cdiv=lambda a, b: (a + b - 1) // b,
        next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
    )
    tle = SimpleNamespace(remote=Mock())
    modules = {"triton": triton, "triton.language": tl, "triton.experimental.tle": SimpleNamespace(language=tle)}
    with patch.dict(sys.modules, modules), patch.object(
        sys, "path", [str(Path(__file__).resolve().parents[2]), *sys.path]
    ):
        import dist_op
        return dist_op


ops = _load_ops()
BF = torch.bfloat16


def _fake_rs(rank=0):
    op = object.__new__(ops.fused_rs_add_rms_norm_ag)
    op.device = torch.device("cpu")
    op.platform = Mock(fp8_supported=True)
    op.platform.api.is_current_stream_capturing.return_value = False
    op.platform.num_warps.return_value = 1
    op.rank, op.world_size = rank, 2
    op.hidden_size, op.max_tokens, op.dtype = 256, 2, BF
    op.max_programs = op.nchannels = 1
    op.mode, op.parities, op.parity_elems = "ring", 2, 512
    op.slot_elems, op.flag_off = 256, 512
    op.flags = op.order = op.pos = op.call_state = None
    op.dist_ctx = object()
    op._signals = op._seq = 0
    op.cuda_graph = op.check_errors_on_call = False
    op._warmed = set()
    op.err = torch.zeros(1, dtype=torch.int32)
    op.max_spin = 1
    return op


class DistOpHotPathAndInferenceTests(unittest.TestCase):
    def test_tle_registers_separate_buffers_and_passes_the_context(self):
        pool, ctx, mhc_ctx = object(), object(), object()
        api = Mock()
        api.current_device.return_value = 0
        api.get_device_properties.return_value.multi_processor_count = 4
        api.use_mem_pool.return_value = nullcontext()
        api.is_current_stream_capturing.return_value = False
        api.device.return_value = nullcontext()
        platform = ops.rs_mhc_ag.MhcHcuPlatform()
        platform.device_type = "cpu"
        kernel, probe = MagicMock(), MagicMock()
        platform.kernel = lambda fn: kernel
        tle = Mock()
        tle.get_mem_pool.return_value = pool
        tle.create_dist_tensor.side_effect = [ctx, mhc_ctx]

        def gather(others, desc):
            for other in others:
                other.copy_(desc)

        with patch.dict(os.environ, LOCAL_WORLD_SIZE="2"), patch.object(torch, "cpu", api), \
                patch.object(ops._ring, "tle", tle), patch.object(ops._ring, "_check_mappings", probe), \
                patch("torch.distributed.get_world_size", return_value=2), \
                patch("torch.distributed.get_rank", return_value=0), \
                patch("torch.distributed.all_gather", side_effect=gather), \
                patch("torch.distributed.all_reduce"), patch("torch.distributed.barrier"):
            rs = ops.fused_rs_add_rms_norm_ag(2, 256, platform=platform)
            api.use_mem_pool.assert_called_once_with(pool)
            tle.create_dist_tensor.assert_called_once_with(rs.buf)
            self.assertIs(probe.__getitem__.return_value.call_args.args[0], ctx)
            rs(torch.ones(2, 256, dtype=BF), torch.ones(1, 256, dtype=BF), torch.ones(256, dtype=BF), 1e-6)
            self.assertIs(kernel.__getitem__.return_value.call_args.args[7], ctx)
            mhc = ops.fused_rs_mhc_prenorm_ag(torch.device("cpu", 0), 2, platform=platform)
            self.assertIsNot(rs.buf, mhc.buf)
            self.assertIs(mhc.dist_ctx, mhc_ctx)
            self.assertIs(probe.__getitem__.return_value.call_args.args[0], mhc_ctx)
            self.assertEqual(tle.create_dist_tensor.call_count, 2)
            tle.cleanup_communicator.assert_not_called()

    def test_cold_warmup_coordinates_once_and_hot_path_has_zero_collectives(self):
        op = _fake_rs()
        kernel = MagicMock()
        op.platform.kernel.return_value = kernel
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
        op = _fake_rs()
        kernel = MagicMock()
        op.platform.kernel.return_value = kernel

        def fail_wait(*args, **kwargs):
            op.err.fill_(1)

        kernel.__getitem__.return_value.side_effect = fail_wait
        x = torch.ones(2, 256, dtype=BF)
        res = torch.ones(1, 256, dtype=BF)
        w = torch.ones(256, dtype=BF)

        with patch("torch.distributed.barrier"):
            # Default async path does not sync/raise on launch; explicit check_errors() surfaces it.
            op(x, res, w, 1e-6)
            with self.assertRaises(TimeoutError):
                op.check_errors()

            # Per-call check_errors=True raises directly without AllReduce.
            op.err.zero_()
            with patch("torch.distributed.all_reduce") as all_reduce:
                with self.assertRaises(TimeoutError):
                    op(x, res, w, 1e-6, check_errors=True)
                self.assertEqual(all_reduce.call_count, 0)

    def test_hcu_projection_compiles_before_first_barrier_only(self):
        for rank in (0, 1):
            mhc = object.__new__(ops.fused_rs_mhc_prenorm_ag)
            mhc.__dict__.update(vars(_fake_rs(rank)))
            mhc.platform.api.device = MagicMock()
            mhc.block_m, mhc.num_warps, mhc.pre_buf = 16, 4, None
            mhc._hcu_launch_args = Mock(return_value=(1, (), {}, 0))
            mhc.rs_post, mhc.norm_ag = MagicMock(), MagicMock()
            events = []
            gemm = Mock(side_effect=lambda *a: events.append("gemm"))
            mhc._prepare_three_stage = Mock(return_value=(gemm, torch.empty(1, 1, 24), torch.empty(1, 1)))
            mhc.rs_post.__getitem__.return_value.side_effect = lambda *a, **kw: events.append("rs")
            mhc.norm_ag.__getitem__.return_value.side_effect = lambda *a, **kw: events.append("ag")
            x = torch.ones(1, 4096, dtype=BF)
            res = torch.ones(1 - rank, 4, 4096, dtype=BF)
            fn = torch.ones(24, 16384)
            with patch("torch.distributed.barrier", side_effect=lambda **kw: events.append("barrier")):
                for _ in range(2):
                    mhc._launch_three_stage(x, x, res, x, x, fn, torch.ones(3), torch.ones(24), x,
                                            torch.ones(1), (0.0,) * 5, 1)
            projection = ["gemm"] if rank == 0 else []
            self.assertEqual(events, projection + ["barrier"] + (["rs"] + projection + ["ag"]) * 2)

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
