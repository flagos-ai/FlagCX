"""Four-rank real-device lifecycle checks, shared by vendor and FlagOS paths.

Run with torchrun. The C++ mock test covers injected errors and cleanup retry;
this test checks actual device ordering, allocator pressure and framework use.
"""
import argparse
from contextlib import contextmanager
import ctypes
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import re
import sys
import traceback

from runtime_contract_probe import ADAPTORS, load_runtime, measured_default_stream, probe


def check_coalesced_allreduce(torch, dist, inputs, expected, world):
    # This public API returns the result Future, unlike dist.all_reduce.
    completed_outputs = dist.all_reduce_coalesced(inputs, async_op=True).wait()
    if len(completed_outputs) != len(inputs):
        raise AssertionError("Coalesced Future omitted outputs")
    for i, output in enumerate(completed_outputs):
        if not torch.all(output.cpu() == expected + world * i):
            raise AssertionError("Coalesced all-reduce Future failed")


def check_transposed_collectives(torch, dist, device, rank, world, stage):
    # Distinct values expose a raw storage copy mistaken for logical order.
    base = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    source = (base + 10 * rank).to(device).t()
    outputs = [torch.empty_like(source) for _ in range(world)]
    stage(f"transposed all-gather submit shape={tuple(source.shape)} stride={source.stride()}")
    work = dist.all_gather(outputs, source, async_op=True)
    stage("transposed all-gather Work.wait")
    work.wait()
    del work
    for peer, output in enumerate(outputs):
        stage(f"transposed all-gather readback peer={peer}")
        if not torch.equal(output.cpu(), (base + 10 * peer).t()):
            raise AssertionError(f"Transposed all-gather changed element order for peer {peer}")

    stage("transposed scatter allocate output")
    result = torch.empty_like(source)
    actual = scatter_readback(dist, device, result, outputs if rank == 0 else None,
                              stage, grouped=True)
    stage("transposed scatter source readback")
    expected = source.cpu()
    if not torch.equal(actual, expected):
        raise AssertionError("Grouped scatter lost the transposed output layout")
    stage("transposed collectives passed")


def scatter_readback(dist, device, result, inputs, stage, *, grouped):
    layout = "contiguous" if result.is_contiguous() else "transposed"
    stage(f"{layout} scatter root=0 grouped={grouped} shape={tuple(result.shape)} "
          f"stride={result.stride()}")
    if grouped:
        stage(f"{layout} scatter enter group")
        with dist._coalescing_manager(device=device, async_ops=True) as manager:
            stage(f"{layout} scatter submit")
            dist.scatter(result, inputs, src=0, async_op=True)
            stage(f"{layout} scatter exit group")
        stage(f"{layout} scatter manager.wait")
        manager.wait()
    else:
        stage(f"{layout} scatter submit")
        work = dist.scatter(result, inputs, src=0, async_op=True)
        stage(f"{layout} scatter Work.wait")
        work.wait()
    stage(f"{layout} scatter result readback")
    return result.cpu()


def check_klx_scatter(torch, dist, device, rank, world, stage, case):
    # Match the original AllGather outputs without running another collective.
    contiguous = case in ("A", "C")
    grouped = case in ("C", "D")
    stage(f"scatter case={case} contiguous={contiguous} grouped={grouped}")
    base = torch.arange(6, dtype=torch.float32).reshape(2, 3)

    def payload(peer):
        value = (base + 10 * peer).to(device).t()
        return value.contiguous() if contiguous else value

    # An untouched receive buffer must not pass by reusing an input allocation.
    result = torch.full_like(payload(rank), -1)
    inputs = [payload(peer) for peer in range(world)] if rank == 0 else []
    stride = (2, 1) if contiguous else (1, 3)
    for tensor in [result, *inputs]:
        if tensor.stride() != stride:
            raise AssertionError(f"Scatter case={case} expected stride {stride}, got {tensor.stride()}")
    actual = scatter_readback(dist, device, result, inputs or None, stage, grouped=grouped)
    expected = (base + 10 * rank).t()
    if not torch.equal(actual, expected):
        raise AssertionError(f"Scatter case={case} rank={rank}: "
                             f"expected {expected.tolist()}, got {actual.tolist()}")
    stage(f"scatter case={case} values verified")


def check_non_root_gather_future(torch, work, device_module, consumer, source, world):
    # torch_npu can dispatch dist.gather to Backend.allgather. Select the
    # contract from the submitted Work, never from the values under test.
    allgather = False
    if source.device.type == "npu":
        ops = torch._C._distributed_c10d.OpType
        op = work._get_op_type()
        if op not in (int(ops.GATHER), int(ops.ALLGATHER)):
            raise AssertionError(f"Unexpected NPU gather Work type {op}")
        allgather = op == int(ops.ALLGATHER)

    # Consume before Work.wait() can hide a missing Future dependency.
    with device_module.stream(consumer):
        future = work.get_future()
        chained = future.then(lambda f: [v.clone() for v in f.value()])
        copies = [v.clone() for v in future.wait()]
        for path, values in (("wait", copies), ("then", chained.wait())):
            if allgather:
                if len(values) != world:
                    raise AssertionError(f"Gather via AllGather {path} returned {len(values)} of {world} outputs")
                for peer, value in enumerate(values):
                    if (value.shape != source.shape or value.dtype != source.dtype
                            or value.device != source.device or not torch.all(value.cpu() == peer + 1)):
                        raise AssertionError(f"Gather via AllGather {path} returned invalid data for rank {peer}")
            elif len(values) != 1 or values[0].numel() != 1 or values[0].item() != 1:
                raise AssertionError(f"Non-root gather Future {path} returned an invalid placeholder")


def check_homogeneous_gather(torch, dist, device, device_module, rank, world, consumer):
    if os.environ.get("FLAGCX_TORCH_SKIP_GATHER") == "1":
        return "skipped: platform exclusion"
    source = torch.full((32,), rank + 1., device=device)
    outputs = [torch.empty_like(source) for _ in range(world)] if rank == 0 else None
    work = dist.gather(source, gather_list=outputs, dst=0, async_op=True)
    if rank != 0:
        check_non_root_gather_future(torch, work, device_module, consumer, source, world)
    work.wait()
    if rank == 0 and any(not torch.all(t.cpu() == peer + 1)
                         for peer, t in enumerate(outputs)):
        raise AssertionError("Gather returned incorrect data on root")
    return "passed"


def check_uneven_allgather(torch, dist, device, device_module, rank, world, consumer):
    # Every rank is a broadcast root. Check its local slice and all peers.
    expected = [(torch.arange(2 * (peer + 3), dtype=torch.float32) + 10 * peer)
                .reshape(2, peer + 3).t() for peer in range(world)]

    def run(grouped, input_grad, output_grad):
        source = expected[rank].t().contiguous().to(device).t()
        outputs = [torch.empty_like(value, device=device) if peer % 2
                   else torch.empty(value.shape, device=device) for peer, value in enumerate(expected)]
        source.requires_grad_(input_grad)
        outputs[rank].requires_grad_(output_grad)
        if grouped:
            with dist._coalescing_manager(device=device, async_ops=True) as manager:
                work = dist.all_gather(outputs, source, async_op=True)
        else:
            work = dist.all_gather(outputs, source, async_op=True)
        with device_module.stream(consumer):
            future = work.get_future()
            if grouped:
                future = future.then(lambda f: [v.clone() for v in f.value()])
            values = future.wait()
            if len(values) != world or any(not torch.equal(value.cpu(), ref)
                                           for value, ref in zip(values, expected)):
                raise AssertionError("Uneven all-gather returned incorrect root or peer data")
        if grouped:
            manager.wait()
        else:
            work.wait()
        if not torch.is_grad_enabled():
            raise AssertionError("All-gather changed the caller's grad mode")
        for peer, value in enumerate(outputs):
            if value.requires_grad != (peer == rank and output_grad) or value.grad_fn is not None:
                raise AssertionError("All-gather staging changed output autograd metadata")

    with torch.enable_grad():
        for grouped in (False, True):
            run(grouped, False, False)
            run(grouped, True, False)
            run(grouped, True, True)


def submit_allreduce(torch, dist, value, rank, control, submission_mode="coordinated"):
    if submission_mode == "coordinated":
        # All ranks may enter immediately. The core is allowed to block the
        # host during submission, independently of the Python async_op flag.
        work = dist.all_reduce(value, async_op=True)
        pending = not work.is_completed()
    elif submission_mode == "delayed-peer":
        # Explicit opt-in for a verified host-asynchronous native path only.
        if os.getenv("FLAGCX_USE_HETERO_COMM", "0").strip() == "1":
            raise ValueError("delayed-peer cannot gate host-synchronous UniRunner; use coordinated")
        token = torch.zeros(1, dtype=torch.int64)
        if rank % 2 == 0:
            work = dist.all_reduce(value, async_op=True)
            pending = not work.is_completed()
            token.fill_(int(not pending))
            dist.send(token, rank + 1, group=control)
        else:
            dist.recv(token, rank - 1, group=control)
            work = dist.all_reduce(value, async_op=True)
            pending = not work.is_completed()
        if token.item():
            raise AssertionError("Work reported completion before peer submission")
    else:
        raise ValueError(f"Unknown submission mode: {submission_mode}")
    return work, dict(submission_mode=submission_mode, pending_observed=pending,
                      delayed_peer_check="passed" if submission_mode == "delayed-peer" else "not_run")


def check_ascend_native_wait(torch, dist, device, handle, rank, expected):
    """Read on the native default stream immediately after a Torch Work wait."""
    if not handle:
        raise AssertionError("Missing native Ascend consumer stream")
    copy = ctypes.CDLL("libascendcl.so").aclrtMemcpyAsync
    copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                     ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    copy.restype = ctypes.c_int
    device_to_device = 3  # ACL_MEMCPY_DEVICE_TO_DEVICE
    consumer = torch.npu.current_stream(device)
    value = torch.full((1 << 20,), rank + 1.0, device=device)
    result = torch.empty_like(value)
    size = value.numel() * value.element_size()
    args = (result.data_ptr(), size, value.data_ptr(), size, device_to_device, handle)
    work = dist.all_reduce(value, async_op=True)
    pending = not work.is_completed()
    # Looking up the stream here could itself flush the queued wait.
    work.wait()
    status = copy(*args)
    if status:
        raise RuntimeError(f"aclrtMemcpyAsync failed with status {status}")
    consumer.synchronize()
    if not torch.all(result.cpu() == expected):
        raise AssertionError("Native Ascend consumer read stale all-reduce data")
    return dict(pending_observed=pending, task_queue=os.getenv("TASK_QUEUE_ENABLE"),
                launch_blocking=os.getenv("ASCEND_LAUNCH_BLOCKING"))


def initialize_groups(dist, device):
    # A composite PG containing CPU would route the tested barrier to Gloo.
    dist.init_process_group(f"{device.type}:flagcx", timeout=timedelta(seconds=60))
    return dist.new_group(backend="gloo", timeout=timedelta(seconds=60))


def check_device_barrier(dist):
    barrier = dist.barrier(async_op=True)
    if not isinstance(barrier.get_future().wait(), list):
        raise AssertionError("Barrier Future must return TensorList")
    barrier.wait()


def check_grouped_barriers(torch, dist, device, world):
    # List all-gather dispatches immediately. Base/all-reduce fast paths may
    # instead be deferred by the Python manager and would change this order.
    source = torch.full((32,), dist.get_rank() + 1.0, device=device)
    for order in ("barrier-only", "collective-first", "barrier-first"):
        outputs = [torch.empty_like(source) for _ in range(world)]
        with dist._coalescing_manager(device=device, async_ops=True) as manager:
            if order == "collective-first":
                dist.all_gather(outputs, source, async_op=True)
            dist.barrier(async_op=True)
            if order == "barrier-first":
                dist.all_gather(outputs, source, async_op=True)
        if not manager.works:
            raise AssertionError("Grouped barrier omitted the aggregate Work")
        for work in manager.works:
            if work.get_future().wait() != []:
                raise AssertionError("Grouped barrier Future must return an empty TensorList")
        manager.wait()
        if order != "barrier-only":
            rank = dist.get_rank()
            for peer, output in enumerate(outputs):
                observed = output.detach().cpu()
                if not torch.all(observed == peer + 1):
                    sample = observed.reshape(-1)[:8].tolist()
                    raise AssertionError(
                        "Grouped barrier failed: "
                        f"order={order}, rank={rank}, peer={peer}, "
                        f"expected={peer + 1}, sample={sample}, "
                        f"numel={observed.numel()}"
                    )

    outputs = [torch.empty_like(source) for _ in range(world)]
    with dist._coalescing_manager(device=device):
        dist.all_gather(outputs, source)
        dist.barrier()
    rank = dist.get_rank()
    for peer, output in enumerate(outputs):
        observed = output.detach().cpu()
        if not torch.all(observed == peer + 1):
            sample = observed.reshape(-1)[:8].tolist()
            raise AssertionError(
                "Synchronous grouped all_gather produced incorrect output: "
                f"rank={rank}, peer={peer}, expected={peer + 1}, "
                f"sample={sample}, numel={observed.numel()}"
            )


def verify_single_cluster(path, rank, world, runner):
    # Only forced UniRunner initializes a hetero communicator on one cluster.
    data = path.read_text(errors="replace")
    native = rf"HomoCommInit rank={rank} .*homoRanks={world} stage=native-comm-init-rank end result=0"
    hetero = f"rank = {rank}, nranks = {world}, nclusters = 1,"
    if not re.search(native, data) or (hetero in data) != (runner == "uni"):
        raise AssertionError(f"Missing or inconsistent {runner} communicator evidence for rank {rank} in {path}")
    if runner == "uni" and "UniRunner actual algorithm=" in data:
        raise AssertionError(f"Unexpected UniRunner algorithm in P2P-only suite in {path}")


def verify_allreduce_runner(path, expected):
    # Read immediately after the first all-reduce. Other collectives can
    # legitimately select a different runner on the same communicator.
    patterns = {
        "host": r"Flagcx timings - .+ AllReduce: rank ",
        "hybrid": r"(?:No available plan is found, create a new one with|Found available plan with) communication pattern",
        "uni": r"UniRunner actual algorithm=",
    }
    data = path.read_text(errors="replace")
    observed = [name for name, pattern in patterns.items() if re.search(pattern, data)]
    if observed != [expected]:
        raise AssertionError(f"Expected {expected} all-reduce, observed {observed} in {path}")
    return observed[0]


def host_timings(data, rank):
    return re.findall(
        rf"Flagcx timings - (BOOTSTRAP|MPI|GLOO) (\w+): rank {rank} nranks 4 ", data)


@contextmanager
def verify_host_call(path, rank, transport, native_op, count):
    # A previous standalone Broadcast or AllGather cannot satisfy this call.
    start = len(path.read_text(errors="replace"))
    yield
    observed = host_timings(path.read_text(errors="replace")[start:], rank)
    actual = [(name, op.lower()) for name, op in observed]
    expected = [(transport, native_op)] * count
    if actual != expected:
        raise AssertionError(f"Expected {expected}, observed {actual} on rank {rank} in {path}")


def host_fallbacks(backend, adaptor, world):
    if backend == "flagos" and adaptor == "enflame":
        return {"gather": ("allgather", 1), "scatter": ("broadcast", world)}
    return {}


def verify_host_operations(path, rank, operations):
    data = path.read_text(errors="replace")
    # Match the host adaptor, exact operation and rank. A successful
    # all-reduce alone says nothing about routing of the other operations.
    observed = host_timings(data, rank)
    transports = {name for name, _ in observed}
    if len(transports) != 1:
        raise AssertionError(f"Expected one host transport in {path}, found {transports}")
    names = [op.lower() for _, op in observed]
    for op in operations:
        required = 2 if op in ("send", "recv") else 1
        if names.count(op) < required:
            raise AssertionError(f"Missing HostRunner {op} evidence for rank {rank} in {path}")
    if "send" in operations or "recv" in operations:
        if "HostRunner GroupStart: depth 1" not in data:
            raise AssertionError(f"Missing HostRunner GroupStart evidence in {path}")
        receives = 2 if "recv" in operations else 0
        if f"HostRunner GroupEnd: {receives} receives completed" not in data:
            raise AssertionError(f"Missing HostRunner GroupEnd evidence in {path}")
    return transports.pop()


def unsupported_host_operations(transport):
    if transport == "GLOO":
        return {"reducescatter": "GLOO returns flagcxNotSupported"}
    if transport in ("BOOTSTRAP", "MPI"):
        return {}
    raise AssertionError(f"Unknown HostRunner transport {transport}")


def check_uni_operations(torch, dist, backend, device, rank, world, excluded):
    # Use Backend directly. Some vendor wrappers implement gather via AllGather.
    # Keep an explicit list so no reduction, DAG, barrier or raw P2P is submitted.
    operations = ("broadcast", "gather", "scatter", "alltoall", "alltoallv")
    if "alltoall" in excluded:
        excluded.add("alltoallv")
    tested = []
    module = getattr(torch, device.type)
    consumer = module.Stream(device=device)

    def reference(value, size=32):
        return torch.full((size,), float(value), device="cpu")

    def values(value, size=32):
        return torch.full((size,), float(value), device=device)

    def verify(work, expected):
        # Read through the Future on another stream before Work.wait().
        with module.stream(consumer):
            copied = work.get_future().then(lambda f: [t.clone() for t in f.value()]).wait()
            if len(copied) != len(expected):
                raise AssertionError(f"UniRunner {op} returned {len(copied)} outputs")
            for tensor, ref in zip(copied, expected):
                torch.testing.assert_close(tensor.cpu(), ref)
        work.wait()

    root = 1
    for op in operations:
        if op in excluded:
            continue
        if op == "broadcast":
            opts = dist.BroadcastOptions()
            opts.rootRank = root
            data = values(9 if rank == root else -1)
            verify(backend.broadcast([data], opts), [reference(9)])
        elif op == "gather":
            opts = dist.GatherOptions()
            opts.rootRank = root
            outputs = [[values(-1) for _ in range(world)]] if rank == root else []
            expected = ([reference(peer + 1) for peer in range(world)]
                        if rank == root else [reference(1, 1)])
            verify(backend.gather(outputs, [values(rank + 1)], opts), expected)
        elif op == "scatter":
            opts = dist.ScatterOptions()
            opts.rootRank = root
            inputs = [[values(5 + peer) for peer in range(world)]] if rank == root else []
            verify(backend.scatter([values(-1)], inputs, opts), [reference(5 + rank)])
        else:
            splits = [] if op == "alltoall" else [16 if peer == rank else 32 for peer in range(world)]
            sizes = splits or [32] * world
            source = torch.cat([values(10 * rank + peer, size) for peer, size in enumerate(sizes)])
            expected = torch.cat([reference(10 * peer + rank, size)
                                  for peer, size in enumerate(sizes)])
            work = backend.alltoall_base(values(-1, sum(sizes)), source, splits, splits,
                                         dist.AllToAllOptions())
            verify(work, [expected])
        tested.append(op)
    return {"verified": tested, "excluded": sorted(excluded.intersection(operations))}


def check_host_operations(torch, dist, device, rank, path, excluded, backend, adaptor):
    world = dist.get_world_size()
    total = world * (world + 1) // 2
    tested = []
    skipped = {}

    def enabled(name):
        if name in excluded:
            skipped[name] = "platform exclusion"
            return False
        tested.append(name)
        return True

    def values(value, size=32):
        return torch.full((size,), float(value), device=device)

    def check(tensor, expected):
        # Enqueue a consumer on the caller stream before copying to CPU.
        if not torch.all((tensor + 1).cpu() == expected + 1):
            raise AssertionError(f"HostRunner {tested[-1]} returned stale data on rank {rank}")

    # The launcher requires all-reduce for transport identification.
    source = values(rank + 1)
    tested.append("allreduce")
    dist.all_reduce(source, async_op=True).wait()
    check(source, total)
    transport = verify_host_operations(path, rank, tested)
    fallbacks = host_fallbacks(backend, adaptor, world)
    routes = {}

    def trace(op):
        native, count = fallbacks.get(op, (op, 1))
        routes[op] = {native: count}
        return verify_host_call(path, rank, transport, native, count)

    if enabled("reduce"):
        source = values(rank + 1)
        dist.reduce(source, dst=1, async_op=True).wait()
        if rank == 1:
            check(source, total)
    if enabled("broadcast"):
        source = values(9 if rank == 1 else -1)
        with trace("broadcast"):
            dist.broadcast(source, src=1, async_op=True).wait()
        check(source, 9)
    if enabled("gather"):
        output = [values(-1) for _ in range(world)] if rank == 1 else None
        source = values(rank + 1)
        with trace("gather"):
            if device.type == "npu":
                # HostRunner requires a native Gather trace. Exercise it directly
                # as in the UniRunner check, bypassing torch_npu's emulation.
                import flagcx
                native = flagcx._unwrap_backend(dist.group.WORLD._get_backend(device))
                opts = dist.GatherOptions()
                opts.rootRank = 1
                work = native.gather([output] if rank == 1 else [], [source], opts)
            else:
                work = dist.gather(source, gather_list=output, dst=1, async_op=True)
            if rank != 1:
                module = getattr(torch, device.type)
                check_non_root_gather_future(torch, work, module, module.Stream(device=device), source, world)
            work.wait()
        if rank == 1:
            for peer, tensor in enumerate(output):
                check(tensor, peer + 1)
    if enabled("scatter"):
        output = values(-1)
        inputs = [values(5 + peer) for peer in range(world)] if rank == 1 else None
        with trace("scatter"):
            dist.scatter(output, scatter_list=inputs, src=1, async_op=True).wait()
        check(output, rank + 5)
    if enabled("allgather"):
        output = values(-1, 32 * world)
        with trace("allgather"):
            dist.all_gather_into_tensor(output, values(rank + 1), async_op=True).wait()
        for peer, chunk in enumerate(output.split(32)):
            check(chunk, peer + 1)
    unsupported = unsupported_host_operations(transport)
    if "reducescatter" not in unsupported and enabled("reducescatter"):
        output = values(-1)
        dist.reduce_scatter_tensor(output, values(rank + 1, 32 * world), async_op=True).wait()
        check(output, total)
    if enabled("alltoall"):
        output = values(-1, 32 * world)
        dist.all_to_all_single(output, values(rank + 1, 32 * world), async_op=True).wait()
        for peer, chunk in enumerate(output.split(32)):
            check(chunk, peer + 1)
    else:
        excluded.add("alltoallv")
    if enabled("alltoallv"):
        # Symmetric splits match input and output lengths for every pair.
        sizes = [16 if peer == rank else 32 for peer in range(world)]
        output = values(-1, sum(sizes))
        dist.all_to_all_single(output, values(rank + 1, sum(sizes)), sizes, sizes, async_op=True).wait()
        for peer, chunk in enumerate(output.split(sizes)):
            check(chunk, peer + 1)
    if excluded.intersection({"sendrecv", "p2p", "send", "recv"}):
        skipped["sendrecv"] = "platform exclusion"
    else:
        # Blocking MPI and bootstrap require matching order. Receive two
        # different payloads in one group to catch staging aliasing.
        peer = rank ^ 1
        receiver = rank % 2 == 1
        op = dist.irecv if receiver else dist.isend
        tested.append("recv" if receiver else "send")
        tensors = [values(-1 if receiver else v) for v in (17, 29)]
        ops = [dist.P2POp(op, t, peer) for t in tensors]
        for work in dist.batch_isend_irecv(ops):
            work.wait()
        if receiver:
            check(tensors[0], 17)
            check(tensors[1], 29)
    verify_host_operations(path, rank, [op for op in tested if op not in routes])
    if transport == "GLOO" and "sendrecv" not in skipped:
        # The same ordered messages must match across different local group
        # boundaries, including when the receiver uses standalone operations.
        for batch_receiver in (True, False):
            payload = (31 + batch_receiver, 47 + batch_receiver)
            tensors = [values(-1 if receiver else v) for v in payload]
            if receiver == batch_receiver:
                for work in dist.batch_isend_irecv(
                        [dist.P2POp(op, tensor, peer) for tensor in tensors]):
                    work.wait()
            else:
                for tensor in tensors:
                    op(tensor, peer).wait()
            if receiver:
                for tensor, value in zip(tensors, payload):
                    check(tensor, value)
        tested.append("asymmetric_p2p")
    return {"transport": transport, "verified": tested, "skipped": skipped,
            "unsupported": unsupported, "native_routes": routes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptor", choices=ADAPTORS, default="auto")
    parser.add_argument("--backend", choices=("vendor", "flagos"),
                        default=os.getenv("FLAGCX_TORCH_BACKEND", "vendor"))
    parser.add_argument("--ddp", action="store_true")
    parser.add_argument("--submission-mode", choices=("coordinated", "delayed-peer"),
                        default="coordinated",
                        help="Use delayed-peer only for a verified host-asynchronous submission path")
    parser.add_argument("--expect-runner", choices=("homo", "uni", "host", "hybrid"))
    parser.add_argument("--klx-scatter-case", choices=("A", "B", "C", "D"))
    parser.add_argument("--collectives-only", action="store_true")
    parser.add_argument("--exclude-ops", default="")
    args = parser.parse_args()
    runner = args.expect_runner
    if os.getenv("FLAGCX_USE_HETERO_COMM", "0").strip() == "1":
        if runner not in (None, "uni"):
            parser.error("FLAGCX_USE_HETERO_COMM=1 forces UniRunner")
        runner = "uni"
    elif runner == "uni":
        parser.error("UniRunner requires FLAGCX_USE_HETERO_COMM=1")
    if args.klx_scatter_case and (args.adaptor != "klx" or args.backend != "vendor"
                                  or runner != "homo" or args.ddp):
        parser.error("--klx-scatter-case requires the KunlunXin vendor HomoRunner without DDP")
    if args.collectives_only and runner != "hybrid":
        parser.error("--collectives-only requires HybridRunner")
    if (runner in ("uni", "host") or args.collectives_only) and args.ddp:
        parser.error("DDP requires the full HomoRunner or HybridRunner suite")
    if runner in ("uni", "host", "hybrid") and args.submission_mode != "coordinated":
        raise RuntimeError("Heterogeneous lifecycle validation requires coordinated submission")
    torch, extension = load_runtime(args.backend, args.adaptor)
    if args.adaptor == "klx":
        from torch.distributed.elastic.multiprocessing.errors import record
        return record(run_lifecycle)(args, runner, torch, extension)
    return run_lifecycle(args, runner, torch, extension)


def run_lifecycle(args, runner, torch, extension):
    import torch.distributed as dist
    local = int(os.environ["LOCAL_RANK"])
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world != 4:
        raise RuntimeError(f"Unexpected world size {world} for the selected lifecycle suite")

    def stage(name):
        if args.adaptor == "klx":
            print(f"[lifecycle rank={rank} pid={os.getpid()} runner={runner}] {name}",
                  file=sys.stderr, flush=True)

    stage("probe pool streams")
    report = probe(torch, extension, local, 128)
    device = torch.device(report["device"])
    device_module = getattr(torch, device.type)
    device_module.set_device(local)
    stage("initialize process groups")
    control = initialize_groups(dist, device)
    expected = world * (world + 1) / 2

    def check_sync_broadcast(stream_name):
        # HybridRunner only exercises the subset allowed by its operation mask.
        if args.collectives_only:
            return
        data = torch.full((4096,), 13.0 if rank == 0 else -1.0, device=device)
        stage(f"{stream_name} broadcast")
        dist.broadcast(data, src=0, async_op=False)
        stage(f"{stream_name} broadcast readback")
        consumed = data + 1
        if not torch.all(consumed.cpu() == 14):
            raise AssertionError(f"{stream_name} synchronous broadcast was not ordered")

    try:
        if args.expect_runner:
            log = Path(os.environ["FLAGCX_DEBUG_FILE"].replace("%p", str(os.getpid())))
        if args.klx_scatter_case:
            check_klx_scatter(torch, dist, device, rank, world, stage, args.klx_scatter_case)
            verify_single_cluster(log, rank, world, runner)
            return
        if runner == "uni":
            import flagcx
            excluded = set(filter(None, args.exclude_ops.split(",")))
            if args.backend == "flagos" and args.adaptor in ("enflame", "auto"):
                # Avoid the Enflame Gather-to-AllGather fallback on unidentified FlagOS devices.
                excluded.add("gather")
            backend = flagcx._unwrap_backend(dist.group.WORLD._get_backend(device))
            with device_module.stream(device_module.Stream(device=device)):
                results = check_uni_operations(torch, dist, backend, device, rank, world, excluded)
            if not results["verified"]:
                print(f"UniRunner not validated: configured exclusions {results['excluded']}")
            elif args.expect_runner:
                verify_single_cluster(log, rank, world, runner)
            print(json.dumps({"rank": rank, "uni_runner": results}, sort_keys=True))
            return
        if runner == "host":
            with device_module.stream(device_module.Stream(device=device)):
                results = check_host_operations(torch, dist, device, rank, log,
                                                set(args.exclude_ops.split(",")),
                                                extension._torch_backend, args.adaptor)
            print(json.dumps({"rank": rank, "host_runner": results}, sort_keys=True))
            return
        # Warm communicator initialization before either submission protocol.
        stage("select default stream")
        with measured_default_stream(extension, device_module, device) as info:
            report["default_stream"] = info
            if not (info["native_handle"] or info["allows_null_default"] or info["sync_uses_pool"]):
                raise RuntimeError(f"Unqualified null default handle for {args.backend}/{args.adaptor}: {info}")
            warmup = torch.ones(1, device=device)
            stage("default-stream all-reduce")
            dist.all_reduce(warmup, async_op=False)
            stage("default-stream all-reduce readback")
            if (warmup + 1).item() != world + 1:
                raise AssertionError("Default-stream all-reduce produced the wrong sum")
            if runner == "homo":
                stage("verify homogeneous communicator")
                verify_single_cluster(log, rank, world, runner)
            elif runner == "hybrid":
                report["allreduce_runner"] = verify_allreduce_runner(log, runner)
            check_sync_broadcast("Default-stream")
            if args.adaptor == "ascend" and args.backend == "vendor" and runner in (None, "homo"):
                # The async PG uses a non-default pool stream.
                report["ascend_native_wait"] = check_ascend_native_wait(
                    torch, dist, device, info["native_handle"], rank, expected)
        stage("select side stream")
        side = device_module.Stream(device=device)
        with device_module.stream(side):
            side_info = dict(extension._current_stream_info(local))
            if side_info["is_default"] or not side_info["native_handle"] or side_info["device"] != str(device):
                raise AssertionError(f"Invalid non-default caller stream: {side_info}")
            if args.backend == "vendor" and args.adaptor in ("metax", "sunrise"):
                # Compare to the provider's independent Python view of this exact stream.
                attr = "ptpu_stream" if args.adaptor == "sunrise" else "cuda_stream"
                exported = getattr(device_module.current_stream(local), attr, None)
                if exported is not None and side_info["native_handle"] != exported:
                    raise AssertionError(f"Side-stream export differs from Torch: {side_info} vs {exported}")
            value = torch.ones(1, device=device)
            stage("side-stream all-reduce")
            dist.all_reduce(value, async_op=False)
            stage("side-stream all-reduce readback")
            if (value + 1).item() != world + 1:
                raise AssertionError("Side-stream synchronous result was not ordered")
            check_sync_broadcast("Side-stream")
        report["side_stream"] = side_info
        stage("control barrier")
        dist.barrier(group=control)
        stage("async all-reduce")
        value = torch.full((4096,), rank + 1.0, device=device)
        work, submission_report = submit_allreduce(
            torch, dist, value, rank, control, args.submission_mode)
        report.update(submission_report)
        stage("Future callback and allocator reuse")
        future = work.get_future()
        consumer = device_module.Stream(device=device)
        with device_module.stream(consumer):
            chained = future.then(lambda completed: completed.value()[0] + 5)
            result = chained.wait()
            consumed = result * 2
        # No Work.wait or device-wide synchronize before consumption. Drop all
        # other references and force same-sized allocation/reuse on caller C.
        del value, work, future, chained, result
        gc.collect()
        for _ in range(64):
            scratch = torch.empty((4096,), device=device)
            scratch.fill_(-999)
        consumer.synchronize()
        if not torch.all(consumed.cpu() == (expected + 5) * 2):
            raise AssertionError("Future consumer read stale/reused storage")

        # Generic collective batching, including complete output coverage.
        stage("grouped all-gather")
        inputs = [torch.full((32,), rank + i + 1.0, device=device) for i in range(2)]
        outputs = [torch.empty((world * 32,), device=device) for _ in inputs]
        with dist._coalescing_manager(device=device, async_ops=True) as manager:
            for output, input_tensor in zip(outputs, inputs):
                dist.all_gather_into_tensor(output, input_tensor, async_op=True)
        manager.wait()
        for i, output in enumerate(outputs):
            expected_output = torch.cat([
                torch.full((32,), peer + i + 1.0) for peer in range(world)
            ])
            if not torch.equal(output.cpu(), expected_output):
                raise AssertionError("Collective batch returned incomplete output")

        # The AG/RS pattern used by sharded optimizers, with base operations
        # captured by the manager and nested *_coalesced dispatch in C++.
        stage("grouped reduce-scatter")
        rs_inputs = [torch.full((world * 32,), rank + i + 1.0, device=device)
                     for i in range(2)]
        rs_outputs = [torch.empty((32,), device=device) for _ in rs_inputs]
        with dist._coalescing_manager(device=device, async_ops=True) as manager:
            for output, input_tensor in zip(rs_outputs, rs_inputs):
                dist.reduce_scatter_tensor(output, input_tensor, async_op=True)
        manager.wait()
        for i, output in enumerate(rs_outputs):
            if not torch.all(output.cpu() == expected + world * i):
                raise AssertionError("Optimizer-style reduce-scatter batch failed")

        if args.collectives_only:
            report.update(requested_backend=args.backend, compiled_backend=extension._torch_backend,
                          adaptor=args.adaptor, rank=rank, world=world, lifecycle="collectives_passed")
            print(json.dumps(report, sort_keys=True))
            return

        stage("transposed collectives")
        check_transposed_collectives(torch, dist, device, rank, world, stage)
        if runner in (None, "homo"):
            stage("gather")
            report["gather"] = check_homogeneous_gather(
                torch, dist, device, device_module, rank, world, consumer)
        stage("uneven all-gather")
        check_uneven_allgather(torch, dist, device, device_module, rank, world, consumer)

        # List all-gather requires post-copies from a flattened temporary.
        # Exercise its native group boundary rather than just direct buffers.
        stage("grouped all-gather with rebound views")
        backing = [torch.full((2 * inputs[0].numel() + 1,), -1., device=device)
                   for _ in range(world)]
        listed = [buf[1::2] for buf in backing]
        replacements = [torch.full_like(inputs[0], -2) for _ in range(world)]
        with dist._coalescing_manager(device=device, async_ops=True) as manager:
            gather_child = dist.all_gather(listed, inputs[0], async_op=True)
            for output, replacement in zip(listed, replacements):
                output.set_(replacement)
        def check_child(future):
            values = future.value()
            if len(values) != world:
                raise AssertionError("Grouped child Future returned the wrong number of outputs")
            for peer, (value, buf) in enumerate(zip(values, backing)):
                view = buf[1::2]
                if (value.data_ptr() != view.data_ptr() or value.stride() != view.stride()
                        or not torch.all(value.cpu() == peer + 1)):
                    raise AssertionError("Grouped child Future did not return the submitted view")

        with device_module.stream(consumer):
            gather_child.get_future().then(check_child).wait()
        manager.wait()
        for peer, (buf, replacement) in enumerate(zip(backing, replacements)):
            host = buf.cpu()
            if not (torch.all(host[1::2] == peer + 1) and torch.all(host[::2] == -1)
                    and torch.all(replacement.cpu() == -2)):
                raise AssertionError("Grouped all-gather lost the submitted output view")

        # In FlagOS/Enflame this is implemented with grouped broadcasts and
        # a post-copy on each rank. Use multiple elements to check non-root
        # temporary sizing as well as GroupEnd ordering.
        stage("grouped scatter")
        scattered = torch.empty((32,), device=device)
        scatter_sources = ([torch.full((32,), 7 + 4 * peer, device=device,
                                       dtype=scattered.dtype) for peer in range(world)]
                           if rank == 0 else None)
        with dist._coalescing_manager(device=device, async_ops=True) as manager:
            dist.scatter(scattered, scatter_sources, src=0, async_op=True)
        manager.wait()
        if not torch.all(scattered.cpu() == 7 + 4 * rank):
            raise AssertionError("Grouped scatter post-copy or temporary shape failed")

        stage("coalesced all-reduce")
        check_coalesced_allreduce(torch, dist, inputs, expected, world)

        # Pair communicators must remain usable without a world P2P init.
        stage("batched P2P")
        peer = rank ^ 1
        send = torch.full((4096,), rank + 7.0, device=device)
        received = torch.empty_like(send)
        works = dist.batch_isend_irecv([
            dist.P2POp(dist.isend, send, peer),
            dist.P2POp(dist.irecv, received, peer),
        ])
        for work in works:
            work.get_future().wait()
        del send, works, work
        for _ in range(64):
            scratch = torch.empty((4096,), device=device)
            scratch.fill_(-111)
        if not torch.all(received.cpu() == peer + 7):
            raise AssertionError("P2P buffer lifetime/order failed")

        if args.ddp:
            stage("DDP communication hook")
            model = torch.nn.Linear(4, 4, bias=False, device=device)
            ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local])

            def hook(state, bucket):
                return dist.all_reduce(bucket.buffer(), async_op=True).get_future().then(
                    lambda completed: completed.value()[0] / world
                )

            ddp.register_comm_hook(None, hook)
            ddp(torch.full((2, 4), rank + 1.0, device=device)).sum().backward()
            device_module.synchronize()
            for parameter in model.parameters():
                if not torch.all(parameter.grad.cpu() == world + 1):
                    raise AssertionError("DDP Future comm hook failed")

        stage("device barrier")
        check_device_barrier(dist)
        stage("grouped barriers")
        check_grouped_barriers(torch, dist, device, world)
        report.update(backend=extension._torch_backend, requested_backend=args.backend,
                      compiled_backend=extension._torch_backend, adaptor=args.adaptor, rank=rank,
                      lifecycle="passed", ddp=args.ddp)
        print(json.dumps(report, sort_keys=True))
    except Exception:
        # A peer may still be in a collective when teardown starts.
        if args.adaptor == "klx":
            traceback.print_exc()
        raise
    finally:
        stage("destroy control group")
        dist.destroy_process_group(control)
        stage("destroy device group")
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
