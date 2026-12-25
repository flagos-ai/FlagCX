import types
import unittest

import os
import sys
from unittest import mock

from runtime_contract_probe import load_runtime, measured_default_stream, probe


class RuntimeProbeTest(unittest.TestCase):
    def extension(self, rows):
        iterator = iter(rows)
        return types.SimpleNamespace(_pool_stream_info=lambda device: next(iterator))

    def row(self, identity=1, native=4097, **changes):
        row = dict(device="cuda:0", pool_stream_id=identity, native_handle=native,
                   current_stream_id=17, caller_restored=True)
        row.update(changes)
        return row

    def test_requested_backend_matches_loaded_binary(self):
        for requested in ("vendor", "flagos"):
            for actual in ("vendor", "flagos", None):
                binary = types.SimpleNamespace(__file__="stale/_C.so")
                if actual is not None:
                    binary._torch_backend = actual
                modules = dict(torch=mock.Mock(), torch_fl=mock.Mock(),
                               flagcx=types.SimpleNamespace(_C=binary))
                with self.subTest(requested=requested, actual=actual), mock.patch.dict(
                        sys.modules, modules), mock.patch.dict(os.environ):
                    if actual == requested:
                        self.assertIs(load_runtime(requested, "auto")[1], binary)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "stale/_C.so"):
                            load_runtime(requested, "auto")

    def test_runner_requires_native_evidence(self):
        from distributed_lifecycle import verify_allreduce_runner, verify_single_cluster
        log = mock.Mock()
        for runner, message in (("host", "Flagcx timings - GLOO AllReduce: rank 0"),
                                ("uni", "UniRunner actual algorithm=2"),
                                ("hybrid", "Found available plan with communication pattern")):
            log.read_text.return_value = message
            self.assertEqual(verify_allreduce_runner(log, runner), runner)
            log.read_text.return_value = ""
            with self.assertRaises(AssertionError):
                verify_allreduce_runner(log, runner)
        log.read_text.return_value = "Flagcx timings - GLOO AllReduce: rank 0"
        with self.assertRaises(AssertionError):
            verify_allreduce_runner(log, "hybrid")

        log.read_text.return_value = (
            "HomoCommInit rank=2 device=2 homoRank=2 homoRanks=4 "
            "stage=native-comm-init-rank end result=0\n")
        verify_single_cluster(log, 2, 4, "homo")
        with self.assertRaises(AssertionError):
            verify_single_cluster(log, 2, 4, "uni")
        log.read_text.return_value += "rank = 2, nranks = 4, nclusters = 1, clusterId = 0,\n"
        verify_single_cluster(log, 2, 4, "uni")
        with self.assertRaises(AssertionError):
            verify_single_cluster(log, 2, 4, "homo")
        log.read_text.return_value += "UniRunner actual algorithm=8 (P2pAG)"
        with self.assertRaises(AssertionError):
            verify_single_cluster(log, 2, 4, "uni")

    def test_default_measurement_keeps_native_zero_distinct_from_policy(self):
        device = mock.Mock(index=1)
        device.__str__ = mock.Mock(return_value="test:1")
        module = mock.MagicMock()
        extension = mock.Mock()
        for allowed in (True, False):
            extension._current_stream_info.return_value = dict(
                device="test:1", stream_id=0, is_default=True, native_handle=0,
                allows_null_default=allowed)
            with measured_default_stream(extension, module, device) as info:
                self.assertEqual(info["native_handle"], 0)
                self.assertEqual(info["allows_null_default"], allowed)
        self.assertEqual(module.stream.return_value.__exit__.call_count, 2)
        for invalid in (dict(device="test:0", is_default=True),
                        dict(device="test:1", is_default=False)):
            extension._current_stream_info.return_value = invalid
            with self.assertRaisesRegex(AssertionError, "default stream"):
                with measured_default_stream(extension, object(), device):
                    self.fail("Wrong current stream accepted")

    def test_reusable_pool(self):
        rows = [self.row(i % 4 + 1, i % 4 + 4097) for i in range(16)]
        report = probe(types.SimpleNamespace(__version__="test"),
                       self.extension(rows), 0, 16)
        self.assertEqual(report["stream_identities"], 4)
        self.assertEqual(report["native_handles"], 4)
        self.assertTrue(report["caller_restored"])

    def test_reused_stream_id_must_keep_its_handle(self):
        rows = [self.row(7, handle) for handle in (11, 22, 11)]
        with self.assertRaisesRegex(AssertionError, "cuda:0 pool stream 7.*11 to 22"):
            probe(types.SimpleNamespace(), self.extension(rows), 0, len(rows))

    def test_distinct_stream_ids_must_export_distinct_handles(self):
        for identities in ((11, 12, 13, 14), (11, 11, 12)):
            rows = [self.row(identity, 99) for identity in identities]
            with self.subTest(identities=identities), self.assertRaisesRegex(
                    AssertionError, "cuda:0 pool streams 11 and 12.*99"):
                probe(types.SimpleNamespace(__version__="test"), self.extension(rows), 0, len(rows))

    def test_does_not_accept_a_new_native_stream_per_call(self):
        rows = [self.row(i + 1, i + 4097) for i in range(16)]
        with self.assertRaisesRegex(AssertionError, "No pool stream ID reuse"):
            probe(types.SimpleNamespace(__version__="test"), self.extension(rows), 0, 16)

    def test_does_not_accept_default_stream_placeholder(self):
        rows = [self.row(0, 0, current_stream_id=0) for _ in range(16)]
        with self.assertRaisesRegex(AssertionError, "Default-stream"):
            probe(types.SimpleNamespace(__version__="test"), self.extension(rows), 0, 16)

    def test_rejects_one_null_handle_among_reused_streams(self):
        rows = [self.row(), self.row(native=0), self.row()]
        with self.assertRaisesRegex(AssertionError, "null native handle"):
            probe(types.SimpleNamespace(), self.extension(rows), 0, len(rows))

    def test_rejects_consistently_wrong_device(self):
        with self.assertRaisesRegex(AssertionError, "requested device"):
            probe(types.SimpleNamespace(), self.extension([self.row()] * 3), 1, 3)

    def test_caller_stream_must_be_restored(self):
        rows = [self.row(caller_restored=False) for _ in range(16)]
        with self.assertRaisesRegex(AssertionError, "changed the caller"):
            probe(types.SimpleNamespace(__version__="test"), self.extension(rows), 0, 16)

    def test_device_must_be_consistent(self):
        rows = [self.row(device=f"cuda:{i % 2}") for i in range(16)]
        with self.assertRaisesRegex(AssertionError, "inconsistent devices"):
            probe(types.SimpleNamespace(__version__="test"), self.extension(rows), 0, 16)
