"""Two-rank hardware smoke test for vendor and FlagOS Torch backends.

Run this file with torchrun after building the plugin for the selected adaptor
and backend. It intentionally uses the same collective workflow in both modes.
"""

import argparse
import gc
import importlib
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist


_retained_groups = []


VENDOR_PACKAGES = {
    "ascend": ("torch_npu", "npu"),
    "enflame": ("torch_gcu", "gcu"),
    "nvidia": ("torch", "cuda"),
    "tsm": ("torch_txda", "txda"),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adaptor", choices=VENDOR_PACKAGES, required=True)
    parser.add_argument(
        "--coalesced-collectives",
        action="store_true",
        help="exercise Torch coalescing manager, direct start/endCoalescing, "
        "dropped Work, and separate cross-stream Work/Future consumers",
    )
    parser.add_argument(
        "--overlap",
        action="store_true",
        help="check async group close does not serialize independent compute "
        "behind pending communication before Work.wait()",
    )
    parser.add_argument(
        "--p2p-retention",
        action="store_true",
        help="exercise P2P after dropping the caller's send tensor",
    )
    parser.add_argument(
        "--tensor-retention",
        action="store_true",
        help="exercise collectives after dropping their input and Work",
    )
    parser.add_argument(
        "--work-completion",
        action="store_true",
        help="check Ascend/FlagOS device completion before the peer submits",
    )
    parser.add_argument(
        "--retain-group-at-exit",
        action="store_true",
        help="keep a backend reference alive through interpreter shutdown",
    )
    return parser.parse_args()


def resolve_device_type(adaptor):
    backend = os.environ.get("FLAGCX_TORCH_BACKEND", "vendor").strip().lower()
    if backend == "flagos":
        importlib.import_module("torch_fl")
        return "flagos"
    if backend != "vendor":
        raise RuntimeError(f"Unsupported FLAGCX_TORCH_BACKEND={backend!r}")

    package, device_type = VENDOR_PACKAGES[adaptor]
    importlib.import_module(package)
    return device_type


def assert_tensor_equal(actual, expected):
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


def wait_for_collective(work, mode):
    (work.get_future() if mode == "future" else work).wait()


def check_on_side_stream(work, mode, device_module, device, *output_pairs):
    with device_module.stream(device_module.Stream(device=device)):
        wait_for_collective(work, mode)
        copies = [output.clone() for output, _ in output_pairs]
    device_module.synchronize()
    for copy, (_, expected) in zip(copies, output_pairs):
        assert_tensor_equal(copy, expected)


def check_coalesced_collectives(rank, device, device_module, world_size):
    pg = dist.distributed_c10d._get_default_group()
    numel = 4096
    gathered_size = world_size * numel
    rank_sum = world_size * (world_size + 1) / 2.0
    ranks = torch.arange(1, world_size + 1, dtype=torch.float32)
    expected_ag = ranks.repeat_interleave(numel)
    expected_rs = torch.full((numel,), rank_sum)

    def source(size):
        return torch.full((size,), rank + 1.0, device=device)

    # AG uses Torch's fast path. Device-bound RS returns the Work from group close.
    for op, manager_device, in_size, expected in (
        (dist.all_gather_into_tensor, None, numel, expected_ag),
        (dist.reduce_scatter_tensor, device, gathered_size, expected_rs),
    ):
        for mode in ("work", "future"):
            inputs = [source(in_size) for _ in range(2)]
            outputs = [torch.empty(expected.numel(), device=device) for _ in inputs]
            with dist._coalescing_manager(
                group=pg, device=manager_device, async_ops=True
            ) as cm:
                for i in range(len(inputs)):
                    op(outputs[i], inputs[i], group=pg, async_op=True)
            assert len(cm.works) == 1, cm.works
            del inputs
            gc.collect()
            churn_allocator(device, in_size)
            check_on_side_stream(
                cm.works[0], mode, device_module, device,
                (outputs[0], expected), (outputs[1], expected),
            )

    # Broadcast enters the backend immediately, bypassing Torch's fast path.
    for mode in ("work", "future"):
        value = source(numel)
        with dist._coalescing_manager(group=pg, device=device, async_ops=True) as cm:
            dist.broadcast(value, src=0, group=pg, async_op=True)
        assert len(cm.works) == 1 and cm.works[0] is not None, cm.works
        check_on_side_stream(
            cm.works[0], mode, device_module, device, (value, torch.ones(numel))
        )

    for mode in ("work", "future", "drop"):
        ag_in, rs_in = source(numel), source(gathered_size)
        ag_out = torch.empty(gathered_size, device=device)
        rs_out = torch.empty(numel, device=device)
        pg._start_coalescing(device)
        w1 = dist.all_gather_into_tensor(ag_out, ag_in, group=pg, async_op=True)
        w2 = dist.reduce_scatter_tensor(rs_out, rs_in, group=pg, async_op=True)
        assert w1 is None and w2 is None, (w1, w2)
        work = pg._end_coalescing(device)
        assert work is not None
        del ag_in, rs_in
        if mode == "drop":
            del work
        gc.collect()
        churn_allocator(device, gathered_size)
        if mode == "drop":
            device_module.synchronize()
            dist.barrier()
            assert_tensor_equal(ag_out, expected_ag)
            assert_tensor_equal(rs_out, expected_rs)
        else:
            check_on_side_stream(
                work, mode, device_module, device, (ag_out, expected_ag), (rs_out, expected_rs)
            )

    check_group_interleaving(rank, device, device_module)

    pg._start_coalescing(device)
    empty_work = pg._end_coalescing(device)
    assert empty_work is None, empty_work
    probe = source(8)
    dist.all_reduce(probe, group=pg)
    assert_tensor_equal(probe, torch.full((8,), rank_sum))


def check_group_interleaving(rank, device, device_module):
    pg = dist.distributed_c10d._get_default_group()
    size = dist.get_world_size(pg)
    expected_ag = torch.arange(1, size + 1, dtype=torch.float32)

    def source():
        return torch.tensor([rank + 1.0], device=device)

    # The immediate broadcast overwrites the preceding grouped AG's input.
    for mode in ("work", "future"):
        value = source()
        output = value.new_empty(size)
        reopened = torch.empty_like(output)
        pg._start_coalescing(device)
        dist.all_gather_into_tensor(output, value, group=pg, async_op=True)
        try:
            broadcast = dist.broadcast(value, src=0, group=pg, async_op=True)
            check_on_side_stream(
                broadcast, mode, device_module, device, (value, torch.ones(1))
            )
            dist.all_gather_into_tensor(reopened, value, group=pg, async_op=True)
        finally:
            work = pg._end_coalescing(device)
        check_on_side_stream(
            work, mode, device_module, device,
            (output, expected_ag), (reopened, torch.ones(size)),
        )

    # A forced heterogeneous route submits AG without opening a native group.
    splits = os.environ.get("FLAGCX_CLUSTER_SPLIT_LIST", "")
    if int(os.environ.get("FLAGCX_USE_HETERO_COMM", "0")) == 1 or (
        splits and sum(map(int, splits.split(","))) > 1
    ):
        return
    other = dist.new_group(backend=f"{device.type}:flagcx")
    try:
        warm = source()
        dist.all_reduce(warm, group=other)
        assert_tensor_equal(warm, expected_ag.sum().reshape(1))
        value, foreign = source(), source()
        output = value.new_empty(size)
        pg._start_coalescing(device)
        dist.all_gather_into_tensor(output, value, group=pg, async_op=True)
        accepted = []
        try:
            for action in ("start_coalescing", "broadcast"):
                try:
                    if action == "start_coalescing":
                        other._start_coalescing(device)
                    else:
                        dist.broadcast(foreign, src=0, group=other, async_op=True)
                except RuntimeError as exc:
                    assert "another FlagCX process group" in str(exc), str(exc)
                else:
                    accepted.append(action)
                    if action == "start_coalescing":
                        other._end_coalescing(device)
        finally:
            work = pg._end_coalescing(device)
        assert not accepted, f"Second PG accepted {accepted} while first PG owned native group"
        check_on_side_stream(work, "work", device_module, device, (output, expected_ag))
        assert_tensor_equal(foreign, torch.tensor([rank + 1.0]))
        dist.broadcast(foreign, src=0, group=other)
        assert_tensor_equal(foreign, torch.ones(1))
    finally:
        dist.destroy_process_group(other)


def check_pending_compute(work, mode, device, device_module, compute_stream):
    independent = torch.ones((1024,), device=device) * 3.0 + 4.0
    compute_done = device_module.Event()
    compute_done.record(compute_stream)
    probe_stream = device_module.Stream(device=device)
    comm_done = device_module.Event()
    with device_module.stream(probe_stream):
        wait_for_collective(work, mode)
        comm_done.record(probe_stream)

    deadline = time.monotonic() + 5.0
    while not compute_done.query():
        if time.monotonic() > deadline:
            raise AssertionError(
                "Independent compute after async group close "
                "was serialized behind pending communication"
            )
        time.sleep(0.005)
    if comm_done.query():
        raise AssertionError("Communication completion event fired before peer submitted")
    return independent, comm_done


def check_async_overlap(rank, device, device_module, world_size):
    """Hold back rank 1 until rank 0 completes independent compute after group close."""
    pg = dist.distributed_c10d._get_default_group()
    control = dist.new_group(backend="gloo", timeout=timedelta(seconds=60))
    try:
        warm_in = torch.full((8,), rank + 1.0, device=device)
        warm_out = torch.empty(world_size * 8, device=device)
        dist.all_gather_into_tensor(warm_out, warm_in, group=pg)
        device_module.synchronize()
        dist.barrier(group=control)

        numel = 4096
        ranks = torch.arange(1, world_size + 1, dtype=torch.float32)
        expected = ranks.repeat_interleave(numel)
        release = torch.ones(1, dtype=torch.int64)
        for mode in ("work", "future"):
            source = torch.full((numel,), rank + 1.0, device=device)
            output = torch.empty(world_size * numel, device=device)
            if rank == 1:
                dist.recv(release, src=0, group=control)
            try:
                compute_stream = device_module.current_stream(device)
                submit_stream = compute_stream
                if rank == 0 and device.type == "npu":
                    # Ascend submits on the stream active at startCoalescing.
                    submit_stream = device_module.Stream(device=device)
                    submit_stream.wait_stream(compute_stream)
                with device_module.stream(submit_stream):
                    pg._start_coalescing(device)
                    dist.all_gather_into_tensor(output, source, group=pg, async_op=True)
                work = pg._end_coalescing(device)  # Close on the compute stream.
                assert work is not None
                if rank == 0:
                    independent, comm_done = check_pending_compute(
                        work, mode, device, device_module, compute_stream
                    )
            finally:
                if rank == 0:
                    dist.send(release, dst=1, group=control)

            if rank == 0:
                comm_done.synchronize()
                check_on_side_stream(work, mode, device_module, device, (output, expected))
                assert_tensor_equal(independent, torch.full((1024,), 7.0))
            else:
                wait_for_collective(work, mode)
                device_module.synchronize()
                assert_tensor_equal(output, expected)
            dist.barrier(group=control)
    finally:
        dist.destroy_process_group(control)


def churn_allocator(device, numel):
    """Try to reuse storage released by an asynchronous operation."""
    for value in range(32):
        torch.full((numel,), -value, dtype=torch.float32, device=device)


def check_p2p_retention(rank, device, device_module):
    peer = 1 - rank
    numel = 8192

    if rank == 0:
        try:
            dist.isend(torch.ones(1, device=device), dst=2)
        except (RuntimeError, ValueError):
            pass
        else:
            raise AssertionError("An out-of-range P2P peer was accepted")
    dist.barrier()
    send_tensor = torch.full(
        (numel,), rank + 11, dtype=torch.float32, device=device
    )
    recv_tensor = torch.empty_like(send_tensor)
    ops = [
        dist.P2POp(dist.isend, send_tensor, peer),
        dist.P2POp(dist.irecv, recv_tensor, peer),
    ]
    works = dist.batch_isend_irecv(ops)
    del ops, send_tensor
    gc.collect()
    churn_allocator(device, numel)
    for work in works:
        work.wait()
    assert_tensor_equal(
        recv_tensor, torch.full((numel,), peer + 11, dtype=torch.float32)
    )

    dist.barrier()
    if rank == 0:
        memory_allocated = getattr(device_module, "memory_allocated", None)
        baseline = memory_allocated(device.index) if memory_allocated else None
        send_tensor = torch.full(
            (numel,), 29, dtype=torch.float32, device=device
        )
        work = dist.isend(send_tensor, dst=peer)
        del work, send_tensor
        gc.collect()
        churn_allocator(device, numel)
    else:
        recv_tensor = torch.empty(numel, dtype=torch.float32, device=device)
        work = dist.irecv(recv_tensor, src=peer)
        work.wait()
        assert_tensor_equal(
            recv_tensor, torch.full((numel,), 29, dtype=torch.float32)
        )
    dist.barrier()
    if rank == 0 and baseline is not None:
        # No later P2P call should be needed to release a completed send.
        deadline = time.monotonic() + 5
        while memory_allocated(device.index) > baseline + numel:
            if time.monotonic() >= deadline:
                raise AssertionError("Completed P2P tensor remained allocated")
            time.sleep(0.02)


def check_collective_retention(rank, device, device_module, world_size):
    numel = 8192
    source = torch.full((numel,), rank + 31, device=device)
    outputs = [torch.empty_like(source) for _ in range(world_size)]
    work = dist.all_gather(outputs, source, async_op=True)
    del source, work
    gc.collect()
    churn_allocator(device, numel)
    # The Work is intentionally gone. A CPU/Gloo barrier cannot prove that
    # the device stream has finished the collective.
    device_module.synchronize()
    dist.barrier()
    for peer, output in enumerate(outputs):
        assert_tensor_equal(output, torch.full((numel,), peer + 31))


def check_work_completion(rank, device):
    """Separate host submission from device completion with a CPU rendezvous."""
    control = dist.new_group(backend="gloo", timeout=timedelta(seconds=60))
    try:
        # Warm the HCCL communicator before holding back one rank.
        warmup = torch.tensor([rank + 1.0], device=device)
        dist.all_reduce(warmup)
        dist.barrier(group=control)
        value = torch.tensor([rank + 1.0], device=device)
        token = torch.ones(1, dtype=torch.int64)
        if rank == 0:
            work = dist.all_reduce(value, async_op=True)
            # Rank one cannot enter HCCL until this observation is sent.
            completed_early = work.is_completed()
            token.fill_(int(completed_early))
            dist.send(token, dst=1, group=control)
        else:
            dist.recv(token, src=0, group=control)
            work = dist.all_reduce(value, async_op=True)
        work.get_future().wait()
        assert_tensor_equal(value, torch.tensor([3.0]))
        if token.item():
            raise AssertionError("Work reported completion before its peer submitted")
        if not work.is_completed():
            raise AssertionError("Work remained incomplete after get_future().wait()")
        barrier = dist.barrier(async_op=True)
        barrier.wait()
        if not barrier.is_completed():
            raise AssertionError("Barrier remained incomplete after wait()")
    finally:
        dist.destroy_process_group(control)


def main():
    args = parse_args()
    device_type = resolve_device_type(args.adaptor)

    import flagcx  # noqa: F401 - registers the process-group backend

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world_size != 2:
        raise RuntimeError("This smoke test requires exactly two ranks")

    device_module = getattr(torch, device_type)
    device_module.set_device(local_rank)
    device = torch.device(device_type, local_rank)
    dist.init_process_group(
        f"cpu:gloo,{device_type}:flagcx",
        rank=rank,
        world_size=world_size,
    )

    if args.retain_group_at_exit:
        _retained_groups.append(dist.distributed_c10d._get_default_group())

    try:
        value = torch.tensor([rank + 1], dtype=torch.float32, device=device)
        work = dist.all_reduce(value, async_op=True)
        work.wait()
        assert_tensor_equal(value, torch.tensor([3.0]))

        future_value = torch.tensor(
            [rank + 1], dtype=torch.float32, device=device
        )
        future = dist.all_reduce(future_value, async_op=True).get_future()
        future.wait()
        assert_tensor_equal(future_value, torch.tensor([3.0]))

        source = torch.tensor([rank], dtype=torch.int64, device=device)
        gathered = [
            torch.empty_like(source) for _ in range(world_size)
        ]
        work = dist.all_gather(gathered, source, async_op=True)
        churn_allocator(device, world_size)
        work.wait()
        assert_tensor_equal(
            torch.cat(gathered), torch.tensor([0, 1], dtype=torch.int64)
        )

        list_all_to_all_input = [
            torch.tensor(
                [rank * 10 + peer], dtype=torch.float32, device=device
            )
            for peer in range(world_size)
        ]
        list_all_to_all_output = [
            torch.empty(1, dtype=torch.float32, device=device)
            for _ in range(world_size)
        ]
        work = dist.all_to_all(
            list_all_to_all_output,
            list_all_to_all_input,
            async_op=True,
        )
        churn_allocator(device, world_size)
        work.wait()
        assert_tensor_equal(
            torch.cat(list_all_to_all_output),
            torch.tensor([rank, rank + 10], dtype=torch.float32),
        )

        gather_input = torch.tensor(
            [rank + 5], dtype=torch.float32, device=device
        )
        gather_output = (
            [torch.empty_like(gather_input) for _ in range(world_size)]
            if rank == 0
            else None
        )
        work = dist.gather(
            gather_input,
            gather_list=gather_output,
            dst=0,
            async_op=True,
        )
        churn_allocator(device, world_size)
        work.wait()
        if rank == 0:
            assert_tensor_equal(
                torch.cat(gather_output),
                torch.tensor([5, 6], dtype=torch.float32),
            )

        list_reduce_scatter_input = [
            torch.tensor(
                [rank * 10 + peer + 1],
                dtype=torch.float32,
                device=device,
            )
            for peer in range(world_size)
        ]
        list_reduce_scatter_output = torch.empty(
            1, dtype=torch.float32, device=device
        )
        work = dist.reduce_scatter(
            list_reduce_scatter_output,
            list_reduce_scatter_input,
            async_op=True,
        )
        churn_allocator(device, world_size)
        work.wait()
        expected = torch.tensor([12.0 if rank == 0 else 14.0])
        assert_tensor_equal(list_reduce_scatter_output, expected)

        scatter_output = torch.empty(1, dtype=torch.float32, device=device)
        scatter_input = (
            [
                torch.tensor([21 + peer], dtype=torch.float32, device=device)
                for peer in range(world_size)
            ]
            if rank == 0
            else None
        )
        work = dist.scatter(
            scatter_output,
            scatter_list=scatter_input,
            src=0,
            async_op=True,
        )
        churn_allocator(device, world_size)
        work.wait()
        assert_tensor_equal(scatter_output, torch.tensor([21.0 + rank]))

        scatter_input = torch.tensor(
            [rank * 2 + 1, rank * 2 + 2],
            dtype=torch.float32,
            device=device,
        )
        scatter_output = torch.empty(1, dtype=torch.float32, device=device)
        dist.reduce_scatter_tensor(scatter_output, scatter_input)
        expected = torch.tensor([4.0 if rank == 0 else 6.0])
        assert_tensor_equal(scatter_output, expected)

        all_to_all_input = torch.tensor(
            [rank * 10, rank * 10 + 1], dtype=torch.int64, device=device
        )
        all_to_all_output = torch.empty_like(all_to_all_input)
        dist.all_to_all_single(all_to_all_output, all_to_all_input)
        expected = torch.tensor(
            [rank, rank + 10], dtype=torch.int64
        )
        assert_tensor_equal(all_to_all_output, expected)

        barrier = dist.barrier(async_op=True)
        barrier.wait()
        if args.work_completion:
            if args.adaptor != "ascend" or device_type != "flagos":
                raise RuntimeError("--work-completion requires Ascend/FlagOS")
            check_work_completion(rank, device)
        if args.p2p_retention:
            check_p2p_retention(rank, device, device_module)
        if args.tensor_retention:
            check_collective_retention(rank, device, device_module, world_size)
        if args.coalesced_collectives:
            check_coalesced_collectives(rank, device, device_module, world_size)
        if args.overlap:
            if device_type == "flagos" and args.adaptor in ("ascend", "enflame"):
                # Rank 1 cannot submit while rank 0 is in a host-blocking wait.
                if rank == 0:
                    print(f"SKIP: --overlap on {args.adaptor}/FlagOS "
                          "(Work.wait and get_future synchronize the host)")
            else:
                check_async_overlap(rank, device, device_module, world_size)
        if rank == 0:
            print(
                f"PASS: adaptor={args.adaptor} "
                f"backend={os.environ.get('FLAGCX_TORCH_BACKEND', 'vendor')}"
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
