"""Check the hardware driver's actual public Torch API contracts on CPU."""
import unittest
from unittest import mock
import warnings
import os
from concurrent.futures import ThreadPoolExecutor
import queue
import threading

from distributed_lifecycle import (check_ascend_native_wait, check_coalesced_allreduce,
                                   check_device_barrier, check_grouped_barriers,
                                   check_homogeneous_gather, host_fallbacks,
                                   initialize_groups, submit_allreduce,
                                   unsupported_host_operations, verify_host_call,
                                   verify_host_operations)


class DistributedLifecycleApiTest(unittest.TestCase):
    def test_homogeneous_gather_honors_platform_exclusion_on_both_ranks(self):
        with mock.patch.dict(os.environ, FLAGCX_TORCH_SKIP_GATHER="1"):
            dist = mock.Mock()
            for rank in (0, 1):
                status = check_homogeneous_gather(None, dist, None, None, rank, 2, None)
                self.assertEqual(status, "skipped: platform exclusion")
            dist.gather.assert_not_called()

    @mock.patch.dict(os.environ, FLAGCX_TORCH_SKIP_GATHER="0")
    def test_homogeneous_gather_checks_root_and_non_root_future(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch unavailable")
        for rank in (0, 1):
            dist = mock.Mock()
            work = dist.gather.return_value

            def gather(source, gather_list, dst, async_op):
                if rank == dst:
                    for peer, tensor in enumerate(gather_list):
                        tensor.fill_(peer + 1)
                else:
                    self.assertIsNone(gather_list)
                    future = torch.futures.Future()
                    future.set_result([torch.ones(1)])
                    work.get_future.return_value = future
                return work

            dist.gather.side_effect = gather
            status = check_homogeneous_gather(torch, dist, "cpu", torch.cpu,
                                              rank, 2, torch.cpu.Stream())
            self.assertEqual(status, "passed")
            dist.gather.assert_called_once()
            work.wait.assert_called_once_with()
            self.assertEqual(work.get_future.call_count, rank)

    def test_host_route_requires_each_operation_and_group_completion(self):
        log = mock.Mock()
        def timing(name):
            return f"Flagcx timings - BOOTSTRAP {name}: rank 1 nranks 4 total 0.50ms\n"

        log.read_text.return_value = timing("AllReduce")
        operations = ["allreduce", "gather", "recv"]
        with self.assertRaisesRegex(AssertionError, "gather"):
            verify_host_operations(log, 1, operations)
        log.read_text.return_value += timing("gather") + timing("Recv")
        with self.assertRaisesRegex(AssertionError, "recv"):
            verify_host_operations(log, 1, operations)
        log.read_text.return_value += timing("Recv")
        with self.assertRaisesRegex(AssertionError, "GroupStart"):
            verify_host_operations(log, 1, operations)
        log.read_text.return_value += "HostRunner GroupStart: depth 1\n"
        with self.assertRaisesRegex(AssertionError, "GroupEnd"):
            verify_host_operations(log, 1, operations)
        log.read_text.return_value += "HostRunner GroupEnd: 2 receives completed"
        self.assertEqual(verify_host_operations(log, 1, operations), "BOOTSTRAP")

    def test_enflame_routes_require_fresh_rank_local_evidence(self):
        routes = host_fallbacks("flagos", "enflame", 2)
        self.assertEqual(routes, {"gather": ("allgather", 1), "scatter": ("broadcast", 2)})
        self.assertEqual(host_fallbacks("flagos", "enflame", 4)["scatter"], ("broadcast", 4))
        self.assertEqual(host_fallbacks("vendor", "enflame", 2), {})
        self.assertEqual(host_fallbacks("flagos", "ascend", 2), {})
        log = mock.Mock()

        def timing(name, rank=0):
            return f"Flagcx timings - MPI {name}: rank {rank} nranks 4 total 0.50ms\n"

        log.read_text.return_value = timing("Broadcast") * 2 + timing("AllGather")
        for op, (native, count) in routes.items():
            with self.assertRaises(AssertionError):
                with verify_host_call(log, 0, "MPI", native, count):
                    log.read_text.return_value += timing(native) * (count - 1) + timing(native, 1)
            with verify_host_call(log, 0, "MPI", native, count):
                log.read_text.return_value += timing(native) * count
            with self.assertRaises(AssertionError):
                with verify_host_call(log, 0, "MPI", op, 1):
                    log.read_text.return_value += timing(native) * count
            with verify_host_call(log, 0, "MPI", op, 1):
                log.read_text.return_value += timing(op)

    def test_host_reducescatter_requires_the_actual_transport(self):
        log = mock.Mock()
        for name in ("MPI", "BOOTSTRAP", "GLOO"):
            log.read_text.return_value = (
                f"Flagcx timings - {name} AllReduce: rank 0 nranks 4 total 0.50ms\n")
            transport = verify_host_operations(log, 0, ["allreduce"])
            unsupported = unsupported_host_operations(transport)
            self.assertEqual(set(unsupported), {"reducescatter"} if name == "GLOO" else set())
            with self.assertRaises(AssertionError):
                verify_host_operations(log, 1, ["allreduce"])
        with self.assertRaises(AssertionError):
            unsupported_host_operations("unknown")
        log.read_text.return_value += "Flagcx timings - MPI AllReduce: rank 0 nranks 4 total 0.50ms\n"
        with self.assertRaises(AssertionError):
            verify_host_operations(log, 0, ["allreduce"])

    def test_ascend_wait_uses_cached_native_stream_before_sync(self):
        calls = mock.Mock()
        torch, dist, acl = calls.torch, calls.dist, calls.acl
        value, result = torch.full.return_value, torch.empty_like.return_value
        value.numel.return_value, value.element_size.return_value = 32, 4
        value.data_ptr.return_value, result.data_ptr.return_value = 100, 200
        work = dist.all_reduce.return_value
        torch.all.return_value = True
        acl.aclrtMemcpyAsync.return_value = 0
        with mock.patch("ctypes.CDLL", return_value=acl):
            for completed in (False, True):
                calls.reset_mock()
                work.is_completed.return_value = completed
                report = check_ascend_native_wait(torch, dist, "npu:0", 45, 0, 3)
                self.assertEqual(report["pending_observed"], not completed)
                calls.assert_has_calls([
                    mock.call.dist.all_reduce().wait(),
                    mock.call.acl.aclrtMemcpyAsync(200, 128, 100, 128, 3, 45),
                    mock.call.torch.npu.current_stream().synchronize(),
                ])
            torch.all.return_value = False
            with self.assertRaisesRegex(AssertionError, "stale all-reduce"):
                check_ascend_native_wait(torch, dist, "npu:0", 45, 0, 3)
            acl.aclrtMemcpyAsync.return_value = 7
            with self.assertRaisesRegex(RuntimeError, "status 7"):
                check_ascend_native_wait(torch, dist, "npu:0", 45, 0, 3)

    def test_grouped_barrier_uses_real_manager_and_preserves_submission_order(self):
        try:
            import torch
            import torch.distributed as dist
            import torch.distributed.distributed_c10d as c10d
        except ImportError:
            self.skipTest("Torch unavailable")
        events = []
        future = torch.futures.Future()
        future.set_result([])
        work = mock.Mock()
        work.get_future.return_value = future
        child = mock.Mock()
        group = mock.Mock()
        group.bound_device_id = torch.device("cpu")
        group._device_types = [torch.device("cpu")]
        group._start_coalescing.side_effect = lambda device: events.append("start")

        def end(device):
            events.append("end")
            return work

        def gather(outputs, inputs, opts=None):
            events.append("gather")
            for peer, output in enumerate(outputs[0]):
                output.fill_(peer + 1)
            return child if opts.asyncOp else None

        def barrier(opts):
            events.append("barrier")
            return child if opts.asyncOp else None

        group._end_coalescing.side_effect = end
        group.allgather.side_effect = gather
        group.barrier.side_effect = barrier
        with mock.patch.object(c10d, "_rank_not_in_group", return_value=False), \
                mock.patch.object(c10d, "_get_default_group", return_value=group), \
                mock.patch.object(dist, "get_rank", return_value=0), \
                warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            check_grouped_barriers(torch, dist, torch.device("cpu"), world=2)
        self.assertEqual(events, ["start", "barrier", "end",
                                  "start", "gather", "barrier", "end",
                                  "start", "barrier", "gather", "end",
                                  "start", "gather", "barrier", "end"])
        self.assertEqual(work.get_future.call_count, 3)
        self.assertEqual(work.wait.call_count, 4)
        child.wait.assert_not_called()
        getattr(c10d._world, "pg_default_device", {}).pop(group, None)

    def test_coalesced_allreduce_consumes_real_public_api_future(self):
        try:
            import torch
            import torch.distributed as dist
            import torch.distributed.distributed_c10d as c10d
        except ImportError:
            self.skipTest("Torch unavailable")
        inputs = [torch.ones(4), torch.ones(8)]
        future = torch.futures.Future()
        future.set_result([torch.full_like(tensor, 3 + 2 * i)
                           for i, tensor in enumerate(inputs)])
        work = mock.Mock()
        work.get_future.return_value = future
        group = mock.Mock()
        group.allreduce_coalesced.return_value = work
        # Keep the real dist.all_reduce_coalesced wrapper. Only communication
        # is mocked, so a Work/Future API mix-up still fails this test.
        with mock.patch.object(c10d, "_rank_not_in_group", return_value=False), \
                mock.patch.object(c10d, "_get_default_group", return_value=group), \
                warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            check_coalesced_allreduce(torch, dist, inputs, expected=3, world=2)
        group.allreduce_coalesced.assert_called_once()
        work.get_future.assert_called_once_with()


class SubmissionProtocolTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Torch unavailable")
        self.torch = torch

    def run_ranks(self, *, mode="coordinated", host_synchronous=False, completed=False):
        rendezvous = threading.Barrier(2)
        mailbox = queue.Queue()
        entered = [threading.Event(), threading.Event()]
        control = object()
        test = self

        import distributed_smoke as smoke

        class Runtime(threading.local):
            def new_group(self, backend, timeout):
                test.assertEqual(backend, "gloo")
                return control

            def destroy_process_group(self, group):
                test.assertIs(group, control)

            def barrier(self, group=None, async_op=False):
                if async_op:
                    return mock.Mock(is_completed=lambda: True)
                test.assertIs(group, control)
                rendezvous.wait(timeout=2)

            def all_reduce(self, value, async_op=False):
                if not async_op:  # communicator warmup
                    return
                entered[self.rank].set()
                if host_synchronous:
                    rendezvous.wait(timeout=2)
                work = mock.Mock()

                def finish():
                    value.fill_(3.0)
                    work.is_completed.return_value = True

                work.is_completed.return_value = completed
                work.get_future.return_value.wait.side_effect = finish
                return work

            def send(self, token, peer, group):
                test.assertEqual(mode, "delayed-peer")
                test.assertIs(group, control)
                test.assertFalse(entered[1].is_set())
                mailbox.put(token.item())

            def recv(self, token, peer, group):
                test.assertEqual(mode, "delayed-peer")
                test.assertIs(group, control)
                token.fill_(mailbox.get(timeout=2))

        runtime = Runtime()

        def run(rank):
            runtime.rank = rank
            if mode is None:
                return smoke.check_work_completion(rank, "cpu")
            return smoke.check_work_completion(rank, "cpu", mode)

        with mock.patch.object(smoke, "dist", runtime), ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(run, rank) for rank in (0, 1)]
            results = [task.result(timeout=3) for task in tasks]
        self.assertTrue(all(event.is_set() for event in entered))
        return results

    def test_smoke_work_completion_cli(self):
        import distributed_smoke as smoke
        modes = (([], "coordinated"), (["--submission-mode", "delayed-peer"], "delayed-peer"))
        for options, expected in modes:
            with self.subTest(mode=expected), mock.patch("sys.argv", ["smoke", "--work-completion", *options]):
                args = smoke.parse_args()
                self.assertTrue(args.work_completion)
                self.assertEqual(args.submission_mode, expected)

    def test_default_allows_both_ranks_to_enter_host_synchronous_submission(self):
        results = self.run_ranks(mode=None, host_synchronous=True, completed=True)
        for report in results:
            self.assertEqual(report, dict(submission_mode="coordinated",
                                          pending_observed=False,
                                          delayed_peer_check="not_run"))

    def test_default_records_pending_without_requiring_it(self):
        for report in self.run_ranks(completed=False):
            self.assertTrue(report["pending_observed"])
            self.assertEqual(report["delayed_peer_check"], "not_run")

    def test_explicit_delayed_peer_checks_before_peer_entry(self):
        with mock.patch.dict(os.environ, FLAGCX_USE_HETERO_COMM="0"):
            for report in self.run_ranks(mode="delayed-peer"):
                self.assertTrue(report["pending_observed"])
                self.assertEqual(report["delayed_peer_check"], "passed")

    def test_delayed_peer_rejects_premature_completion(self):
        with mock.patch.dict(os.environ, FLAGCX_USE_HETERO_COMM="0"), \
                self.assertRaisesRegex(AssertionError, "completion before peer"):
            self.run_ranks(mode="delayed-peer", completed=True)

    def test_delayed_peer_is_rejected_for_known_synchronous_runner(self):
        runtime = mock.Mock()
        with mock.patch.dict(os.environ, FLAGCX_USE_HETERO_COMM="1"), \
                self.assertRaisesRegex(ValueError, "host-synchronous UniRunner"):
            submit_allreduce(self.torch, runtime, object(), 0, object(), "delayed-peer")
        runtime.all_reduce.assert_not_called()


class BarrierRoutingTest(unittest.TestCase):
    def test_public_barrier_routes_to_device_and_control_stays_on_gloo(self):
        try:
            import torch
            import torch.distributed as dist
            import torch.distributed.distributed_c10d as c10d
        except ImportError:
            self.skipTest("Torch unavailable")

        for device_name in ("cuda", "privateuseone"):
            device = torch.device(device_name, 0)
            with self.subTest(device_type=device.type):
                future = torch.futures.Future()
                future.set_result([])
                flagcx_work, gloo_work = mock.Mock(), mock.Mock()
                flagcx_work.get_future.return_value = future
                flagcx_barrier = mock.Mock(return_value=flagcx_work)
                gloo_barrier = mock.Mock(return_value=gloo_work)
                backends = dict(flagcx=flagcx_barrier, gloo=gloo_barrier)

                class Group(c10d.ProcessGroup):
                    def __init__(self, mapping):
                        super().__init__(0, 1)
                        self.mapping = mapping

                    @property
                    def _device_types(self):
                        return [torch.device(device) for device in self.mapping]

                    def barrier(self, opts):
                        return backends[self.mapping[opts.device.type]](opts)

                groups = {}

                def initialize(backend, **options):
                    # Keep Torch's real backend-config parser and barrier
                    # device selection; mock only PG construction/transport.
                    groups["default"] = Group(c10d.BackendConfig(backend).get_device_backend_map())

                def new_group(backend, **options):
                    groups["control"] = Group(c10d.BackendConfig(backend).get_device_backend_map())
                    return groups["control"]

                with mock.patch.object(torch._C, "_get_accelerator", return_value=device, create=True), \
                        mock.patch.object(dist, "init_process_group", side_effect=initialize), \
                        mock.patch.object(dist, "new_group", side_effect=new_group), \
                        mock.patch.object(c10d, "_get_default_group",
                                          side_effect=lambda: groups["default"]):
                    control = initialize_groups(dist, device)
                    check_device_barrier(dist)
                    flagcx_barrier.assert_called_once()
                    self.assertEqual(flagcx_barrier.call_args.args[0].device.type, device.type)
                    gloo_barrier.assert_not_called()
                    flagcx_work.get_future.assert_called_once_with()
                    flagcx_work.wait.assert_called_once_with()
                    # The explicitly selected CPU control group still uses Gloo.
                    dist.barrier(group=control, async_op=True).wait()
                    gloo_barrier.assert_called_once()
                    self.assertEqual(gloo_barrier.call_args.args[0].device.type, "cpu")
                cache = getattr(c10d._world, "pg_default_device", {})
                for group in groups.values():
                    cache.pop(group, None)
