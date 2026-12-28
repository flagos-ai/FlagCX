#pragma once

#include "fixture.hpp"
#include <c10/util/ScopeExit.h>

// A fresh process runs the actual extension binding against the mock SDK.
extern "C" PyObject *PyInit__C();
void testPythonShutdown() {
  using namespace c10d;
  assert(PyImport_AppendInittab("_C", &PyInit__C) == 0);
  Py_Initialize();
  py::module_::import("torch");
  auto ext = py::module_::import("_C");
  auto pg = c10::make_intrusive<flagcxBackend>(c10::make_intrusive<HashStore>(),
                                               0, 1);
  std::vector<at::Tensor> inputs{tensor()};
  auto work = pg->allreduce(inputs);
  auto status = static_cast<flagcxWork *>(work.get())->getFutureResult();
  std::promise<void> entering;
  status->addCallback([&](c10::ivalue::Future &) { entering.set_value(); });
  auto wrappedWork = py::cast(work);
  auto pythonStatus = wrappedWork.attr("get_future_result")();
  auto callback =
      py::module_::import("builtins")
          .attr("eval")("lambda completed: completed.value()", py::dict());
  auto done = pythonStatus.attr("then")(callback);
  c10::intrusive_ptr<Backend> backend = pg;
  auto wrapped = py::cast(backend);
  // Exercise the installed Python entry and real native rollback even when
  // the error is raised on the Python side before the next c10d submit.
  py::dict scope;
  scope["extension"] = ext;
  scope["backend"] = wrapped;
  scope["abandoned_backend"] =
      py::cast(c10::intrusive_ptr<Backend>(c10::make_intrusive<flagcxBackend>(
          c10::make_intrusive<HashStore>(), 0, 1)));
  scope["source"] = py::cast(inputs[0]);
  scope["dest"] = py::cast(tensor());
  auto abandonedInput = tensor();
  auto abandonedStorage = abandonedInput.storage().getWeakStorageImpl();
  scope["abandoned_input"] = py::cast(abandonedInput);
  abandonedInput = at::Tensor();
  scope["null_default"] = exportNullDefault;
  py::exec(R"PY(
import sys
from unittest.mock import Mock
import torch.distributed as dist
import os
import types
assert extension._torch_backend == os.environ["FLAGCX_TORCH_BACKEND"]
if extension._torch_backend == "flagos":
    # DeviceGuard and native export are supplied by the linked C++ fixture.
    sys.modules["torch_fl"] = types.ModuleType("torch_fl")
sys.modules["flagcx._C"] = extension
import flagcx
import torch
# The fixture launches two isolated interpreters. Keep the first import path
# and exercise the same native rollback checks after reload in the second.
if null_default:
    import importlib
    prefix_init = dist.PrefixStore.__init__
    for _ in range(3):
        importlib.reload(flagcx)
        assert dist.PrefixStore.__init__ is prefix_init
        assert dist._coalescing_manager is dist.distributed_c10d._coalescing_manager
    store = dist.HashStore()
    dist.PrefixStore("cuda", store).set("key", "value")
    assert store.check(["flagcx_dev/key"])

    # Use real Torch fallback dispatch without a peer or a device runtime.
    cpu_pg = dist.ProcessGroup(0, 2)
    fake = torch._C._distributed_c10d.FakeProcessGroup
    cpu_backend = (fake._create_internal(0, 2, None)
                   if hasattr(fake, "_create_internal") else fake(0, 2))
    cpu_pg._register_backend(torch.device("cpu"), dist.ProcessGroup.BackendType.CUSTOM, cpu_backend)
    from unittest.mock import patch
    with patch.dict(dist.distributed_c10d._world.pg_group_ranks, {cpu_pg: {0: 0, 1: 1}}):
        op = dist.P2POp(dist.isend, torch.ones(1), 1, group=cpu_pg)
        assert len(dist.batch_isend_irecv([op])) == 1
        with dist._coalescing_manager(group=cpu_pg, async_ops=True) as batch:
            dist.all_reduce(torch.ones(1), group=cpu_pg, async_op=True)
        batch.wait()
stream_info = extension._current_stream_info(source.device.index)
assert stream_info["device"] == str(source.device)
assert stream_info["is_default"] == (stream_info["stream_id"] == 0) == null_default
assert (stream_info["native_handle"] == 0) == null_default
assert stream_info["sync_uses_pool"] == (null_default and not stream_info["allows_null_default"])
assert os.path.samefile(flagcx.__file__, os.environ["FLAGCX_TEST_PACKAGE"])
pg = dist.ProcessGroup(0, 1)
pg._register_backend(source.device, dist.ProcessGroup.BackendType.CUSTOM, backend)
from torch.distributed import _functional_collectives as funcol
if hasattr(funcol, "allow_inflight_collective_as_graph_input_ctx"):
    with funcol.allow_inflight_collective_as_graph_input_ctx():
        size = torch._C._distributed_c10d._get_work_registry_size
        before = size()
        explicit = dist.all_reduce(source, group=pg, async_op=True)
        assert size() == before + 1
        explicit.block_current_stream()
        assert size() == before + 1
        explicit.wait()
        assert size() == before
        dist.all_reduce(source, group=pg, async_op=False)
        waited = torch.ops._c10d_functional.wait_tensor(source)
        assert waited.data_ptr() == source.data_ptr() and size() == before
for operation in (dist.all_gather_into_tensor, dist.reduce_scatter_tensor):
    with dist._coalescing_manager(group=pg, device=source.device, async_ops=True) as manager:
        operation(dest, source, group=pg, async_op=True)
    assert len(manager.works) == 1
    assert manager.works[0].get_future().wait() == []
    manager.wait()
    with dist._coalescing_manager(group=pg, device=source.device):
        operation(dest, source, group=pg)
class BodyError(Exception):
    pass
abandoned = dist.ProcessGroup(0, 1)
rollback_backend = backend
if null_default and dist.is_gloo_available():
    # Exercise the same wrapper as TORCH_DISTRIBUTED_DEBUG=DETAIL.
    wrapper = dist.distributed_c10d._ProcessGroupWrapper
    helper = dist.ProcessGroupGloo(dist.HashStore(), 0, 1)
    abandoned_backend = wrapper(abandoned_backend, helper)
    rollback_backend = wrapper(backend, helper)
abandoned._register_backend(source.device, dist.ProcessGroup.BackendType.CUSTOM, abandoned_backend)
try:
    with dist.distributed_c10d._coalescing_manager(group=abandoned, device=source.device):
        dist.all_gather([dest], abandoned_input, group=abandoned, async_op=True)
        raise BodyError("after native submission")
except BodyError as error:
    assert str(error) == "after native submission"
    assert not getattr(error, "__notes__", ())
else:
    raise AssertionError("coalescing manager swallowed the user's exception")
assert abandoned not in dist.distributed_c10d._world.pg_coalesce_state
del abandoned_input, abandoned, abandoned_backend
with dist._coalescing_manager(group=pg, device=source.device, async_ops=True) as manager:
    try:
        with dist.distributed_c10d._coalescing_manager(group=pg, device=source.device):
            raise AssertionError("nested region should fail at entry")
    except RuntimeError:
        pass
    assert pg in dist.distributed_c10d._world.pg_coalesce_state
    dist.all_gather_into_tensor(dest, source, group=pg, async_op=True)
manager.wait()
del pg, manager
group = Mock()
group._get_backend.return_value = rollback_backend
group._start_coalescing.side_effect = lambda device: rollback_backend._start_coalescing()
operation = Mock(spec=dist.P2POp)
operation.group = group
operation.tensor = Mock()
operation.peer = operation.tag = 0
operation.op = Mock(side_effect=ValueError("bad peer"))
try:
    dist.batch_isend_irecv([operation])
except ValueError as exc:
    assert str(exc) == "bad peer"
else:
    raise AssertionError("batched P2P swallowed the exception")
group._start_coalescing.assert_called_once()
group._end_coalescing.assert_not_called()
if "group_peer" in __import__("inspect").signature(dist.P2POp).parameters:
    from unittest.mock import patch
    ranks = dist.distributed_c10d._world.pg_group_ranks
    with patch.dict(ranks, {group: {1: 0, 3: 1}}):
        send = dist.P2POp(dist.isend, source, group=group, group_peer=1, tag=7)
        recv = dist.P2POp(dist.irecv, dest, peer=3, group=group, tag=9)
    assert send.peer == recv.peer == 3 and send.group_peer == recv.group_peer == 1
    # Keep the actual P2POp canonicalization and observe its dispatch kwargs.
    with patch.object(dist, "isend") as isend, patch.object(dist, "irecv") as irecv:
        send.op, recv.op = isend, irecv
        group._end_coalescing.side_effect = lambda device: backend._end_coalescing()
        dist.batch_isend_irecv([send, recv])
        isend.assert_called_once_with(source, group=group, tag=7, group_dst=1)
        irecv.assert_called_once_with(dest, group=group, tag=9, group_src=1)

assert group not in dist.distributed_c10d._world.pg_coalesce_state
)PY",
           scope);
  assert(allGatherCalls == 4 && reduceScatterCalls == 2);
  pg->startCoalescing(); // the failed Python batch released the native region
  pg->abortCoalescing();
  assert(!abandonedStorage.expired() && commDestroys == 0);
  ready = true;
  assert(ext.attr("retry_pending_cleanup")().cast<int>() == flagcxSuccess);
  assert(abandonedStorage.expired() && commDestroys == 1);
  entering.get_future().wait(); // callback is waiting for the caller's GIL
  expectReleasedGil = true;
  scope.clear();
  backend.reset();
  pg.reset();
  wrapped = py::none(); // release the final Python holder while the callback
                        // needs the GIL
  py::module_::import("gc").attr("collect")();
  expectReleasedGil = false;
  assert(done.attr("wait")().cast<int>() == 0 && commDestroys == 2);
}

void testPythonGroupedRegistrations() {
  using namespace c10d;
  ready = true;
  currentDevice = 1;
  for (bool hetero : {false, true}) {
    if (hetero)
      setenv("FLAGCX_CLUSTER_SPLIT_LIST", "2", 1);
    auto pg = c10::make_intrusive<flagcxBackend>(
        c10::make_intrusive<HashStore>(), 0, 1);
    py::dict scope;
    scope["backend"] = py::cast(c10::intrusive_ptr<Backend>(pg));
    auto input = tensor();
    auto storage = input.storage().getWeakStorageImpl();
    scope["source"] = py::cast(input);
    input = at::Tensor();
    scope["hetero"] = hetero;
    scope["wait_for_batch"] = py::cpp_function([](py::function wait) {
      BarrierProbe probe;
      barrierProbe = &probe;
      auto restore = c10::make_scope_exit([] { barrierProbe = nullptr; });
      wait();
      assert(ready && probe.callerQueries >= 2);
    });
    scope["wait_on_stream"] = py::cpp_function(
        [](py::function wait, py::object result, c10::StreamId stream) {
          std::vector<EventUse> uses;
          const auto previous = std::exchange(currentStream, stream);
          eventTrace = &uses;
          auto restore = c10::make_scope_exit([&] {
            eventTrace = nullptr;
            currentStream = previous;
          });
          wait(result);
          assert(!ready && !uses.empty() && !uses.back().record &&
                 uses.back().stream == stream);
          return reinterpret_cast<uintptr_t>(uses.back().event);
        });
    scope["set_ready"] = py::cpp_function([](bool value) { ready = value; });
    scope["close_pg"] = py::cpp_function([pg] { pg->shutdown(); });
    scope["invalid"] = py::cast(fakeTensor({4}, at::kShort, tensor().device()));
    scope["dest"] = py::cast(tensor());
    py::exec(R"PY(
import torch
import torch.distributed as dist
from torch.distributed import _functional_collectives as funcol
ops = torch.ops._c10d_functional
pg = dist.ProcessGroup(0, 1)
pg._register_backend(source.device, dist.ProcessGroup.BackendType.CUSTOM, backend)
pg.bound_device_id = source.device
c10d = torch._C._distributed_c10d
if hasattr(funcol, "allow_inflight_collective_as_graph_input_ctx"):
    from unittest.mock import patch
    size = c10d._get_work_registry_size
    with patch.dict(dist.distributed_c10d._world.pg_group_ranks, {pg: {0: 0}}):
        batch = [dist.P2POp(dist.isend, source, 0, pg),
                 dist.P2POp(dist.irecv, dest, 0, pg)]
        with funcol.allow_inflight_collective_as_graph_input_ctx():
            before = size()
            for async_ops in (False, True):
                with dist._coalescing_manager(group=pg, device=source.device,
                                              async_ops=async_ops) as manager:
                    dist.all_reduce(source, group=pg, async_op=async_ops)
                if async_ops:
                    assert size() == before + 1
                    manager.wait()
                assert size() == before, "collective child still registered"
            # Reading a child Future closes a prefix without waiting on its Work.
            with dist._coalescing_manager(group=pg, device=source.device, async_ops=True) as manager:
                prefix = dist.all_gather([dest], source, group=pg, async_op=True)
                prefix.get_future()
                dist.all_reduce(source, group=pg, async_op=True)
            assert size() == before + 2
            manager.wait()
            assert size() == before, "closed prefix still registered"
            prefix.wait()
            # A closed prefix may be the only result, or be abandoned by
            # an exception before any further operation is submitted.
            for case in ("normal", "completed", "pending", "dropped"):
                set_ready(case in ("normal", "completed"))
                try:
                    with dist._coalescing_manager(group=pg, device=source.device,
                                                  async_ops=True) as manager:
                        prefix = dist.all_gather([dest], source, group=pg, async_op=True)
                        prefix.get_future()
                        assert size() == before + 1
                        if case == "completed":
                            assert prefix.get_future_result().wait() == 0
                        if case != "normal":
                            raise ValueError("abandon prefix")
                except ValueError as error:
                    assert case != "normal" and str(error) == "abandon prefix"
                    if case == "pending":
                        assert size() == before + 1, "lost pending prefix on rollback"
                        event = wait_on_stream(ops.wait_tensor, dest, 41)
                        assert size() == before
                        assert wait_on_stream(lambda w: w.wait(), prefix, 42) == event
                    elif case == "dropped":
                        del prefix
                        assert size() == before + 1
                        set_ready(True)
                        dist.barrier(group=pg)
                else:
                    assert case == "normal" and size() == before + 1
                    manager.wait()
                finally:
                    set_ready(True)
                assert size() == before
            # A premature P2P wait can still be retried after GroupEnd.
            pg._start_coalescing(source.device)
            early = pg.send([source], 0, 0)
            try:
                early.wait()
                raise AssertionError("Early P2P wait unexpectedly succeeded")
            except RuntimeError as exc:
                assert "before endCoalescing" in str(exc)
            assert size() == before + 1
            pg.recv([dest], 0, 0)
            pg._end_coalescing(source.device).wait()
            assert size() == before
            # An invalid second operation abandons the first child. A
            # separate successful batch on the same storage must survive.
            other, = dist.batch_isend_irecv(batch)
            assert size() == before + 2
            try:
                dist.batch_isend_irecv([batch[0], dist.P2POp(dist.irecv, invalid, 0, pg)])
            except (TypeError, RuntimeError) as exc:
                assert "not supported for FlagCX" in str(exc)
            else:
                raise AssertionError("Unsupported P2P dtype was accepted")
            assert size() == before + 2, "aborted P2P child still registered"
            other.wait()
            assert size() == before
            ops.wait_tensor(source)
            for _ in range(32):
                aggregate, = dist.batch_isend_irecv(batch)
                assert size() == before + 2
                aggregate.wait()
                assert size() == before
                aggregate.wait()
                assert size() == before
            # A wait on one batch must not discard another batch's registrations.
            other, = dist.batch_isend_irecv(batch)
            aggregate, = dist.batch_isend_irecv(batch)
            aggregate.wait()
            assert size() == before + 2
            other.wait()
            assert size() == before
            aggregate, = dist.batch_isend_irecv(batch)
            ops.wait_tensor(source)
            assert size() == before + 1
            aggregate.wait()
            assert size() == before
            aggregate, = dist.batch_isend_irecv(batch)
        aggregate.wait()
        assert size() == before
if hasattr(ops, "batch_p2p_ops"):
    name = "flagcx_graph_p2p"
    c10d._register_process_group(name, pg)
    try:
        # Functional calls register children even outside graph-input mode.
        if hasattr(ops, "isend") and hasattr(ops, "irecv"):
            before = size()
            set_ready(False)
            try:
                with dist._coalescing_manager(group=pg, device=source.device,
                                              async_ops=True) as manager:
                    sent = ops.isend(source, 0, 0, name)
                    received = ops.irecv(dest, 0, 0, name)
                assert size() == before + 3, ("P2P child registrations", before, size())
                if hetero:
                    wait_for_batch(manager.wait)
                    for result in (sent, received, source):
                        ops.wait_tensor(result)
                else:
                    manager.wait()
                    assert size() == before + 3
                    first = wait_on_stream(ops.wait_tensor, sent, 41)
                    assert wait_on_stream(ops.wait_tensor, received, 42) == first
                    assert wait_on_stream(ops.wait_tensor, source, 43) == first
                assert size() == before
            finally:
                set_ready(True)
            try:
                with dist._coalescing_manager(group=pg, device=source.device):
                    ops.isend(source, 0, 0, name)
                    ops.irecv(dest, 0, 0, name)
                    raise ValueError("abandon P2P")
            except ValueError:
                pass
            assert size() == before, ("abandoned P2P", before, size())
        with funcol.allow_inflight_collective_as_graph_input_ctx():
            before = c10d._get_work_registry_size()
            sent, received = ops.batch_p2p_ops(
                ["isend", "irecv"], [0, 0], [0, 0], [source, dest], name)
            assert c10d._get_work_registry_size() > before
            assert ops.wait_tensor(received).data_ptr() == dest.data_ptr()
            ops.wait_tensor(sent)
            ops.wait_tensor(source)
            assert c10d._get_work_registry_size() == before
            set_ready(False)
            try:
                x, y = ops.batch_p2p_ops(
                    ["irecv", "irecv"], [0, 0], [0, 0], [source, dest], name)
                assert c10d._get_work_registry_size() > before
                if hetero:
                    wait_for_batch(lambda: ops.wait_tensor(x))
                    ops.wait_tensor(y)
                else:
                    first = wait_on_stream(ops.wait_tensor, x, 41)
                    assert c10d._get_work_registry_size() > before
                    assert wait_on_stream(ops.wait_tensor, y, 42) == first
                assert c10d._get_work_registry_size() == before
            finally:
                set_ready(True)
        # Leave a functional batch result and a graph-input collective
        # unconsumed. Shutdown must retire both by identity.
        sent, received = ops.batch_p2p_ops(
            ["isend", "irecv"], [0, 0], [0, 0], [source, dest], name)
        ops.wait_tensor(sent)
        # Through 2.14 the dispatcher also registers the receive child.
        remaining = size() - before
        assert remaining in (1, 2), ("unconsumed receive", remaining)
        with funcol.allow_inflight_collective_as_graph_input_ctx():
            other = dist.all_reduce(source, group=pg, async_op=True)
        assert size() == before + remaining + 1, ("missing collective", before, size())
        close_pg()
        assert size() == before, ("shutdown left registrations", before, size())
    finally:
        c10d._unregister_process_group(name)
)PY",
             scope);
    // Keeping an aggregate handle must not keep its child Work outputs alive.
    auto kept = scope.attr("get")("aggregate");
    scope.clear();
    pg->shutdown();
    assert(storage.expired());
    if (hetero)
      unsetenv("FLAGCX_CLUSTER_SPLIT_LIST");
  }
}

void testFailedGraphWait() {
  using namespace c10d;
  currentDevice = 1;
  for (bool timeout : {true, false}) {
    ready = true;
    auto pg = backendWithTimeout(c10::make_intrusive<HashStore>(),
                                 timeout ? 200 : 5000);
    auto source = tensor();
    auto storage = source.storage().getWeakStorageImpl();
    py::dict scope;
    scope["backend"] = py::cast(pg);
    scope["source"] = py::cast(source);
    scope["dest"] = py::cast(tensor());
    scope["timeout"] = py::bool_(timeout);
    // The Python _register_work helper wraps the Work in a PyWorkHolder.
    // Match native ProcessGroup/dispatcher registration by Work identity.
    scope["register_native"] = py::cpp_function(
        [](const at::Tensor &tensor, const c10::intrusive_ptr<Work> &work) {
          c10d::register_work(tensor, work);
        });
    scope["hold"] = py::cpp_function([] { ready = false; });
    scope["fail"] = py::cpp_function([] { nativeError = flagcxRemoteError; });
    source = at::Tensor();
    py::exec(R"PY(
import torch
import torch.distributed as dist
from torch.distributed import _functional_collectives as funcol
from unittest.mock import patch
c10d = torch._C._distributed_c10d
pg = dist.ProcessGroup(0, 1)
pg._register_backend(source.device, dist.ProcessGroup.BackendType.CUSTOM, backend)
if hasattr(funcol, "allow_inflight_collective_as_graph_input_ctx"):
    size = c10d._get_work_registry_size
    before = size()
    with funcol.allow_inflight_collective_as_graph_input_ctx():
        other = dist.all_reduce(source, group=pg, async_op=True)
        other.get_future_result().wait()
        if timeout:
            with dist._coalescing_manager(group=pg, device=source.device, async_ops=True) as manager:
                prefix = dist.all_gather([dest], source, group=pg, async_op=True)
                prefix.get_future()
                assert prefix.get_future_result().wait() == 0
                hold()
                dist.all_reduce(source, group=pg, async_op=True)
            aggregate, = manager.works
        else:
            hold()
            with patch.dict(dist.distributed_c10d._world.pg_group_ranks, {pg: {0: 0}}):
                aggregate, = dist.batch_isend_irecv([dist.P2POp(dist.isend, source, 0, pg),
                                                     dist.P2POp(dist.irecv, dest, 0, pg)])
        assert size() == before + 3
        register_native(source, aggregate)
        assert size() == before + 4
    if not timeout:
        fail()
    # The watchdog must publish the terminal result before the first wait.
    result = aggregate.get_future_result().wait()
    assert result == (1 if timeout else 2), (timeout, result)
    for _ in range(2):
        try:
            aggregate.wait()
            raise AssertionError("Terminal failure was swallowed")
        except RuntimeError as exc:
            if timeout:
                assert "timed out" in str(exc)
        assert size() == before + 1, ("failed group registrations survived wait", timeout, before, size())
    other.wait()
    assert size() == before
    torch.ops._c10d_functional.wait_tensor(source)
)PY",
             scope);
    nativeError = flagcxSuccess;
    scope.clear();
    assert(!storage.expired());
    ready = true;
    if (timeout) {
      pg->shutdown();
      assert(storage.expired());
    }
  }
}

void testPythonSynchronousGroup() {
  using namespace c10d;
  ready = false;
  auto backend = c10::make_intrusive<flagcxBackend>(
      c10::make_intrusive<HashStore>(), 0, 1);
  py::dict scope;
  scope["backend"] = py::cast(c10::intrusive_ptr<Backend>(backend));
  scope["source"] = py::cast(tensor());
  scope["dest"] = py::cast(tensor());
  BarrierProbe probe;
  barrierProbe = &probe;
  const auto before = logEntries.size();
  // Only accelerator discovery needs a stand-in on the CPU wheel. Exercise
  // the real manager, wrappers, dispatcher and backend, including Work.wait.
  py::exec(R"PY(
import torch
import torch.distributed as dist
from unittest.mock import patch
pg = dist.ProcessGroup(0, 1)
pg._register_backend(source.device, dist.ProcessGroup.BackendType.CUSTOM, backend)
pg.bound_device_id = source.device
with patch.object(torch._C, "_get_accelerator", return_value=source.device):
    with dist._coalescing_manager(group=pg, device=source.device):
        dist.all_gather([dest], source, group=pg)
        dist.barrier(group=pg, device_ids=[source.device.index])
)PY",
           scope);
  auto begin = logEntries.begin() + before;
  assert(std::count(begin, logEntries.end(), "groupStart") == 1);
  assert(std::count(begin, logEntries.end(), "groupEnd") == 1);
  assert(groupDepth == 0 && probe.allreduces == 1);
  assert(ready && probe.callerQueries >= 2);
  backend->shutdown();
  barrierProbe = nullptr;
}
