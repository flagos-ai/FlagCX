"""Two-rank real-device lifecycle checks, shared by vendor and FlagOS paths.

Run with torchrun. The C++ mock test covers injected errors and cleanup retry;
this test checks actual device ordering, allocator pressure and framework use.
"""
import argparse
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import re

from runtime_contract_probe import ADAPTORS, load_runtime, measured_default_stream, probe


def check_coalesced_allreduce(torch, dist, inputs, expected, world):
    # This public API returns the result Future, unlike dist.all_reduce.
    completed_outputs = dist.all_reduce_coalesced(inputs, async_op=True).wait()
    if len(completed_outputs) != len(inputs):
        raise AssertionError("Coalesced Future omitted outputs")
    for i, output in enumerate(completed_outputs):
        if not torch.all(output.cpu() == expected + world * i):
            raise AssertionError("Coalesced all-reduce Future failed")


def submit_allreduce(torch, dist, value, rank, control, submission_mode="coordinated"):
    if submission_mode == "coordinated":
        # Both ranks may enter immediately. The core is allowed to block the
        # host during submission, independently of the Python async_op flag.
        work = dist.all_reduce(value, async_op=True)
        pending = not work.is_completed()
    elif submission_mode == "delayed-peer":
        # Explicit opt-in for a verified host-asynchronous native path only.
        if os.getenv("FLAGCX_USE_HETERO_COMM", "0").strip() == "1":
            raise ValueError("delayed-peer cannot gate host-synchronous UniRunner; use coordinated")
        token = torch.zeros(1, dtype=torch.int64)
        if rank == 0:
            work = dist.all_reduce(value, async_op=True)
            pending = not work.is_completed()
            token.fill_(int(not pending))
            dist.send(token, 1, group=control)
        else:
            dist.recv(token, 0, group=control)
            work = dist.all_reduce(value, async_op=True)
            pending = not work.is_completed()
        if token.item():
            raise AssertionError("Work reported completion before peer submission")
    else:
        raise ValueError(f"Unknown submission mode: {submission_mode}")
    return work, dict(submission_mode=submission_mode, pending_observed=pending,
                      delayed_peer_check="passed" if submission_mode == "delayed-peer" else "not_run")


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
            for peer, output in enumerate(outputs):
                if not torch.all(output.cpu() == peer + 1):
                    raise AssertionError(f"Grouped barrier failed: {order}")

    outputs = [torch.empty_like(source) for _ in range(world)]
    with dist._coalescing_manager(device=device):
        dist.all_gather(outputs, source)
        dist.barrier()
    for peer, output in enumerate(outputs):
        if not torch.all(output.cpu() == peer + 1):
            raise AssertionError("Synchronous grouped all_gather produced incorrect output")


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptor", choices=ADAPTORS, default="auto")
    parser.add_argument("--backend", choices=("vendor", "flagos"),
                        default=os.getenv("FLAGCX_TORCH_BACKEND", "vendor"))
    parser.add_argument("--ddp", action="store_true")
    parser.add_argument("--submission-mode", choices=("coordinated", "delayed-peer"),
                        default="coordinated",
                        help="Use delayed-peer only for a verified host-asynchronous submission path")
    parser.add_argument("--expect-runner", choices=("host", "hybrid", "uni"))
    args = parser.parse_args()
    torch, extension = load_runtime(args.backend, args.adaptor)
    import torch.distributed as dist
    local = int(os.environ["LOCAL_RANK"])
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    hybrid = args.expect_runner == "hybrid"
    if world != (4 if hybrid else 2):
        raise RuntimeError(f"Unexpected world size {world} for the selected lifecycle suite")
    if hybrid and (args.ddp or args.submission_mode != "coordinated"):
        raise RuntimeError("Four-rank HybridRunner validation requires coordinated collectives")
    report = probe(torch, extension, local, 128)
    device = torch.device(report["device"])
    device_module = getattr(torch, device.type)
    device_module.set_device(local)
    control = initialize_groups(dist, device)
    expected = world * (world + 1) / 2
    try:
        # Warm communicator initialization before either submission protocol.
        with measured_default_stream(extension, device_module, device) as info:
            report["default_stream"] = info
            if not info["native_handle"] and not info["allows_null_default"]:
                raise RuntimeError(f"Unqualified null default handle for {args.backend}/{args.adaptor}: {info}")
            warmup = torch.ones(1, device=device)
            dist.all_reduce(warmup, async_op=False)
            if warmup.item() != world:
                raise AssertionError("Default-stream all-reduce produced the wrong sum")
        if args.expect_runner:
            log = Path(os.environ["FLAGCX_DEBUG_FILE"].replace("%p", str(os.getpid())))
            report["allreduce_runner"] = verify_allreduce_runner(log, args.expect_runner)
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
            dist.all_reduce(value, async_op=False)
            if (value + 1).item() != world + 1:
                raise AssertionError("Side-stream synchronous result was not ordered")
        report["side_stream"] = side_info
        dist.barrier(group=control)
        value = torch.full((4096,), rank + 1.0, device=device)
        work, submission_report = submit_allreduce(
            torch, dist, value, rank, control, args.submission_mode)
        report.update(submission_report)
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

        if hybrid:
            report.update(requested_backend=args.backend, compiled_backend=extension._torch_backend,
                          adaptor=args.adaptor, rank=rank, world=world, lifecycle="collectives_passed")
            print(json.dumps(report, sort_keys=True))
            return

        # List all-gather requires post-copies from a flattened temporary.
        # Exercise its native group boundary rather than just direct buffers.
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
        scattered = torch.empty((32,), device=device)
        scatter_sources = ([torch.full((32,), 7 + 4 * peer, device=device,
                                       dtype=scattered.dtype) for peer in range(world)]
                           if rank == 0 else None)
        with dist._coalescing_manager(device=device, async_ops=True) as manager:
            dist.scatter(scattered, scatter_sources, src=0, async_op=True)
        manager.wait()
        if not torch.all(scattered.cpu() == 7 + 4 * rank):
            raise AssertionError("Grouped scatter post-copy or temporary shape failed")

        check_coalesced_allreduce(torch, dist, inputs, expected, world)

        # Pair communicators must remain usable without a world P2P init.
        peer = 1 - rank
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

        check_device_barrier(dist)
        check_grouped_barriers(torch, dist, device, world)
        report.update(backend=extension._torch_backend, requested_backend=args.backend,
                      compiled_backend=extension._torch_backend, adaptor=args.adaptor, rank=rank,
                      lifecycle="passed", ddp=args.ddp)
        print(json.dumps(report, sort_keys=True))
    finally:
        dist.destroy_process_group(control)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

