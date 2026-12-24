from contextlib import nullcontext
from datetime import timedelta
import argparse
import os
import sys

# Import the plugin first so it selects the requested PrivateUse1 provider.
import flagcx
import torch
import torch.distributed as dist

(dev_name,) = dist.Backend.backend_capability["flagcx"]
device_module = getattr(torch, dev_name)
local_device = torch.device(dev_name, int(os.environ.get("LOCAL_RANK", "0")))
backend = os.environ.get("FLAGCX_TORCH_BACKEND", "vendor").strip().lower()
if flagcx._C._torch_backend != backend or (backend == "flagos" and dev_name != "flagos"):
    raise RuntimeError(f"Requested {backend}, loaded {flagcx._C._torch_backend} on {dev_name}")

FLAGCX_GROUP1 = None
FLAGCX_GROUP2 = None
FLAGCX_GROUP3 = None
MY_RANK = None
WORLD_SIZE = None
PREV_RANK = None
NEXT_RANK = None

def get_args():
    parser = argparse.ArgumentParser(description='FlagCX PyTorch Plugin ArgumentParser')
    parser.add_argument('-o', '--op',
                        default='all',
                        choices=['broadcast',
                                 'reduce',
                                 'allreduce',
                                 'allgather',
                                 'reducescatter',
                                 'sendrecv',
                                 'gather',
                                 'scatter',
                                 'alltoall',
                                 'all'],
                        help='operation to test (default: all)')
    return parser.parse_args()


# TODO: Change this temporary skip to a hard failure once every CI image,
# especially MetaX, exposes its accelerator through torch.cuda. Until then,
# eager FlagCX initialization would otherwise use an unbound default device.
def skip_if_accelerator_unavailable():
    if not hasattr(device_module, "is_available") or device_module.is_available():
        return False

    if backend == "flagos":
        raise RuntimeError("Requested FlagOS accelerator is unavailable")
    rank = int(os.environ.get("RANK", 0))
    if rank == 0:
        print(
            "[SKIP] FlagCX PyTorch API tests require an available accelerator, "
            f"but torch.{dev_name}.is_available() is False "
            f"(torch={torch.__version__}, device={dev_name}).",
            flush=True,
        )
    return True


def init_pg():
    global FLAGCX_GROUP1, FLAGCX_GROUP2, FLAGCX_GROUP3, MY_RANK, WORLD_SIZE, PREV_RANK, NEXT_RANK

    # Get rank and world_size from environment
    MY_RANK = int(os.environ["RANK"])
    WORLD_SIZE = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    # Heterogeneous FlagCX communicators are initialized eagerly while the
    # process group is constructed, so bind the local device first.
    device_module.set_device(local_rank)

    # Initialize the default flagcx process group
    dist.init_process_group(f"cpu:gloo,{dev_name}:flagcx", rank=MY_RANK, world_size=WORLD_SIZE)
    print(f"ddp backend config is {dist.get_backend_config()}")

    # Create two groups
    ranks = list(range(WORLD_SIZE))
    FLAGCX_GROUP1 = dist.new_group(ranks=ranks, backend=f"cpu:gloo,{dev_name}:flagcx")
    FLAGCX_GROUP2 = dist.new_group(ranks=ranks, backend=f"cpu:gloo,{dev_name}:flagcx")
    print(f"ranks_flagcx: {dist.get_process_group_ranks(FLAGCX_GROUP1)}")

    # Create a group with options; this only works when flagcxBackend has Options defined
    # TODO: confirm with all vendors to see if their torch implementation support backend options
    if flagcx._C is not None and hasattr(flagcx._C, 'ProcessGroupFlagCX') and hasattr(flagcx._C.ProcessGroupFlagCX, 'Options'):
        flagcx_options = flagcx._C.ProcessGroupFlagCX.Options(enable_tuner=True)
        FLAGCX_GROUP3 = dist.new_group(ranks=ranks, backend=f"{dev_name}:flagcx", pg_options=flagcx_options)
        print(f"ranks_flagcx with options: {dist.get_process_group_ranks(FLAGCX_GROUP3)}")

    # Get prev_rank and next_rank
    PREV_RANK = (MY_RANK - 1 + WORLD_SIZE) % WORLD_SIZE
    NEXT_RANK = (MY_RANK + 1) % WORLD_SIZE
    print(f"rank: {MY_RANK}, world_size = {WORLD_SIZE}, prev_rank: {PREV_RANK}, next_rank: {NEXT_RANK}")

def destroy_pg():
    dist.destroy_process_group()
    

def test_broadcast():
    # Create tensors
    x = torch.rand(WORLD_SIZE, device=local_device)

    # Perform broadcast with FLAGCX_GROUP2
    print(f"rank {MY_RANK} before broadcast with FLAGCX_GROUP2: x = {x}")
    dist.broadcast(x, 0, group=FLAGCX_GROUP2)
    print(f"rank {MY_RANK} after broadcast with FLAGCX_GROUP2: x = {x}")

def test_reduce():
    # Create tensors
    x = torch.rand(WORLD_SIZE, device=local_device)
    for i in range(WORLD_SIZE):
        x[i] = i

    # Perform reduce with FLAGCX_GROUP1
    print(f"rank {MY_RANK} before reduce on src rank 0 with FLAGCX_GROUP1: x = {x}")
    dist.reduce(x, 0, op=dist.ReduceOp.SUM, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after reduce on src rank 0 with FLAGCX_GROUP1: x = {x}")

def test_allreduce():
    # Exercise the production plugin on the actual default stream in torch-api-test.
    context = (device_module.stream(device_module.default_stream(local_device))
               if hasattr(device_module, "default_stream") else nullcontext())
    with context:
        info = dict(flagcx._C._current_stream_info(local_device.index))
        if not info["is_default"] or info["device"] != str(local_device):
            raise AssertionError(f"Expected default stream on {local_device}, observed {info}")
        print(f"rank {MY_RANK} default stream ({backend}, torch {torch.__version__}): {info}", flush=True)
        expected = WORLD_SIZE * (WORLD_SIZE + 1) // 2
        for async_op in (False, True):
            result = torch.full((1,), float(MY_RANK + 1), device=local_device)
            work = dist.all_reduce(result, group=FLAGCX_GROUP1, async_op=async_op)
            if async_op:
                work.wait()
            if result.item() != expected:
                raise AssertionError(f"Default-stream all_reduce failed ({async_op=}, {info=})")

    # Create tensors
    x = torch.rand(WORLD_SIZE, device=local_device)
    y = torch.rand(WORLD_SIZE, device=local_device)
    print(f"rank {MY_RANK} before allreduce: x = {x}, y = {y}")
    # Perform allreduce with FLAGCX_GROUP1
    dist.all_reduce(x, op=dist.ReduceOp.MIN, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after allreduce min with FLAGCX_GROUP1: x = {x}")
    dist.all_reduce(y, op=dist.ReduceOp.MAX, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after allreduce max with FLAGCX_GROUP1: y = {y}")
    dist.all_reduce(x, op=dist.ReduceOp.SUM, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after allreduce sum with FLAGCX_GROUP1: x = {x}")

    # Perform all_reduce_coalesced with FLAGCX_GROUP1
    print(f"rank {MY_RANK} before all_reduce_coalesced sync sum with FLAGCX_GROUP1: x = {x}, y = {y}")
    with dist._coalescing_manager(group=FLAGCX_GROUP1):
        dist.all_reduce(x, op=dist.ReduceOp.SUM, group=FLAGCX_GROUP1)
        dist.all_reduce(y, op=dist.ReduceOp.SUM, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after all_reduce_coalesced sync sum with FLAGCX_GROUP1: x = {x}, y = {y}")
    print(f"rank {MY_RANK} before all_reduce_coalesced async sum with FLAGCX_GROUP1: x = {x}, y = {y}")
    with dist._coalescing_manager(group=FLAGCX_GROUP1, async_ops=True)  as cm:
        dist.all_reduce(x, op=dist.ReduceOp.SUM, group=FLAGCX_GROUP1)
        dist.all_reduce(y, op=dist.ReduceOp.SUM, group=FLAGCX_GROUP1)
    cm.wait()
    print(f"rank {MY_RANK} after all_reduce_coalesced async sum with FLAGCX_GROUP1: x = {x}, y = {y}")

def _check_p2p_batch(op_list, y, *, peer=None):
    # A is the regular Future test. B/C change only the wait before readback.
    # D changes only native group timing and keeps A's Future ordering.
    # E/F/G use A's wait order and vary the submit and consumer streams.
    mode = os.environ.get("FLAGCX_TORCH_P2P_DEBUG", "")
    if mode not in ("", "A", "B", "C", "D", "E", "F", "G"):
        raise ValueError("FLAGCX_TORCH_P2P_DEBUG must be A through G or empty")
    if mode == "B" and os.environ.get("FLAGCX_BLOCKING_WAIT") == "1":
        raise ValueError("P2P diagnostic B requires FLAGCX_BLOCKING_WAIT to be disabled")

    def trace(phase):
        if mode:
            target = "" if peer is None else f" peer={peer}"
            sys.stderr.write(f"[P2P rank={MY_RANK} mode={mode}{target}] {phase}\n")
            sys.stderr.flush()

    submit_side = mode in ("E", "G")
    consume_side = mode in ("E", "F")
    check_default = mode in ("A", "B", "C") and os.environ.get("FLAGCX_ADAPTOR") == "nvidia"
    side = None
    if submit_side or consume_side:
        if y.device.type != "cuda":
            raise ValueError(f"P2P diagnostic {mode} requires CUDA")
        # Allocate before submission so F doesn't initialize a stream while
        # the proxy is already progressing.
        side = torch.cuda.Stream(device=y.device)
        if submit_side:
            side.wait_stream(torch.cuda.current_stream(y.device))

    def check_stream(phase, use_side):
        if side is None and not check_default:
            return
        current = torch.cuda.current_stream(y.device)
        default = torch.cuda.default_stream(y.device)
        trace(f"{phase} stream={current.cuda_stream} is_default={current == default}")
        if current != (side if use_side else default) or (use_side and current == default):
            raise AssertionError(f"Unexpected CUDA stream for mode {mode} at {phase}: {current}")

    with torch.cuda.stream(side) if submit_side else nullcontext():
        check_stream("submit", submit_side)
        reqs = _submit_p2p_batch(op_list, mode, trace)

    def wait_work():
        for i, req in enumerate(reqs):
            trace(f"Work.wait begin i={i} timeout={'30s' if mode == 'C' else 'default'}")
            ok = req.wait(timeout=timedelta(seconds=30)) if mode == "C" else req.wait()
            trace(f"Work.wait end i={i} result={ok}")
            if ok is False:
                raise RuntimeError(f"P2P Work.wait failed on rank {MY_RANK}")

    # Future.wait() must establish the dependency itself, including F and G.
    with torch.cuda.stream(side) if consume_side else nullcontext():
        work_first = mode in ("B", "C")
        if work_first:
            check_stream("wait", consume_side)
            wait_work()
        else:
            for i, req in enumerate(reqs):
                trace(f"get_future begin i={i}")
                future = req.get_future()
                trace(f"get_future end i={i}")
                check_stream("wait", consume_side)
                trace(f"Future.wait begin i={i}")
                future.wait()
                trace(f"Future.wait end i={i}")
        check_stream("readback", consume_side)
        trace("y.cpu begin")
        received = y.cpu()
        trace("y.cpu end")
        expected = (torch.full(y.shape, PREV_RANK, dtype=y.dtype) if peer is None
                    else torch.full((8,), peer, dtype=torch.int32))
        torch.testing.assert_close(received, expected)
        if not work_first:
            wait_work()
        trace("verified")


def _submit_p2p_batch(op_list, mode, trace):
    # Limit native tracing to this batch. Only the ring exercises mode D.
    key = "FLAGCX_TORCH_P2P_TRACE"
    previous = os.environ.get(key)
    if mode:
        os.environ[key] = mode
    try:
        trace("batch_isend_irecv begin")
        reqs = dist.batch_isend_irecv(op_list)
        trace(f"batch_isend_irecv returned works={len(reqs)}")
        if not reqs and (mode in ("E", "F", "G") or os.environ.get("FLAGCX_TORCH_P2P_COMPARE") == "1"):
            raise RuntimeError("P2P comparison requires at least one Work to wait on")
        return reqs
    finally:
        if mode:
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous


def test_sendrecv():
    # Create tensors
    x = torch.rand(WORLD_SIZE, device=local_device)
    y = torch.rand(WORLD_SIZE, device=local_device)
    for i in range(WORLD_SIZE):
        x[i] = MY_RANK

    # Perform send and recv with FLAGCX_GROUP2
    print(f"rank {MY_RANK} before batch_isend_irecv with FLAGCX_GROUP2: x = {x}, y = {y}")
    op_send = dist.P2POp(dist.isend, x, NEXT_RANK, group=FLAGCX_GROUP2)
    op_recv = dist.P2POp(dist.irecv, y, PREV_RANK, group=FLAGCX_GROUP2)
    op_list = [op_send, op_recv]
    _check_p2p_batch(op_list, y)
    print(f"rank {MY_RANK} after batch_isend_irecv with FLAGCX_GROUP2: x = {x}, y = {y}")
    if MY_RANK % 2 == 0:
        dist.send(x, NEXT_RANK, group=FLAGCX_GROUP2)
        dist.recv(y, PREV_RANK, group=FLAGCX_GROUP2)
    elif MY_RANK % 2 == 1:
        dist.recv(y, PREV_RANK, group=FLAGCX_GROUP2)
        dist.send(x, NEXT_RANK, group=FLAGCX_GROUP2)
    handle = dist.barrier(group=FLAGCX_GROUP2, async_op=True)
    handle.wait()
    print(f"rank {MY_RANK} after send/recv with FLAGCX_GROUP2: x = {x}, y = {y}")

def test_pair_teardown():
    # Only P2P initializes this backend in homogeneous mode. The main native
    # communicator remains absent, and each rank inserts pairs in a different
    # local order before the common numeric shutdown order is exercised.
    device = torch.device(dev_name, int(os.environ["LOCAL_RANK"]))
    control = dist.new_group(backend="gloo")
    group = dist.new_group(backend=f"cpu:gloo,{dev_name}:flagcx")
    edges = [(a, b) for a in range(WORLD_SIZE) for b in range(a + 1, WORLD_SIZE)]
    edges = edges[1::2] + edges[::2]
    for low, high in edges:
        if MY_RANK in (low, high):
            peer = high if MY_RANK == low else low
            send = torch.full((8,), MY_RANK, device=device, dtype=torch.int32)
            recv = torch.empty_like(send)
            operations = [dist.P2POp(dist.isend, send, peer, group=group),
                          dist.P2POp(dist.irecv, recv, peer, group=group)]
            if (os.environ.get("FLAGCX_TORCH_P2P_DEBUG") in ("B", "C", "E", "F", "G") or
                    os.environ.get("FLAGCX_TORCH_P2P_COMPARE") == "1"):
                # Compare the same wait modes on every edge, including
                # cross-cluster pairs. Capture the caller even without gdb.
                import faulthandler
                faulthandler.dump_traceback_later(35)
                try:
                    _check_p2p_batch(operations, recv, peer=peer)
                finally:
                    faulthandler.cancel_dump_traceback_later()
            else:
                for work in dist.batch_isend_irecv(operations):
                    work.wait()
                torch.testing.assert_close(recv.cpu(), torch.full((8,), peer, dtype=torch.int32))
        dist.barrier(group=control)
    backend = group._get_backend(device)
    # Check rejection on the closed backend without running DETAIL collectives.
    if type(backend) is getattr(dist.distributed_c10d, "_ProcessGroupWrapper", None):
        backend = flagcx._unwrap_backend(backend)
    closed_input = torch.empty(8, device=device)
    flagcx.shutdown_backend(backend)
    for submit in (backend.barrier,
                   lambda: backend.allreduce_coalesced([closed_input])):
        try:
            submit()
        except RuntimeError as error:
            assert "has been shut down" in str(error), str(error)
        else:
            raise AssertionError("Closed FlagCX backend accepted new work")
    # Repeated shutdown must not consume any native owner twice.
    flagcx.shutdown_backend(backend)
    dist.destroy_process_group(group)
    dist.destroy_process_group(control)


def test_allgather():
    # Create tensors
    x = torch.rand(WORLD_SIZE, device=local_device)
    y = torch.rand(WORLD_SIZE, device=local_device)
    z = torch.rand(1, device=local_device)
    z[0] = MY_RANK

    # Perform allgather with FLAGCX_GROUP1
    print(f"rank {MY_RANK} before all_gather_into_tensor with FLAGCX_GROUP1: z = {z}, y = {y}")
    dist.all_gather_into_tensor(y, z, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after all_gather_into_tensor with FLAGCX_GROUP1: z = {z}, y = {y}")
    z_list = list(torch.chunk(x, WORLD_SIZE, dim=0))
    print(f"rank {MY_RANK} before all_gather with FLAGCX_GROUP1: z = {z}, z_list = {z_list}")
    dist.all_gather(z_list, z, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after all_gather with FLAGCX_GROUP1: z = {z}, z_list = {z_list}")
    all_rank_infos = [None] * WORLD_SIZE
    #cur_rank_info = {'rank': MY_RANK, 'device_type': f"cpu:gloo,{dev_name}:flagcx"}
    cur_rank_info = [MY_RANK, MY_RANK+1]
    dist.all_gather_object(all_rank_infos, cur_rank_info, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after all_gather_object with FLAGCX_GROUP1: all_rank_infos = {all_rank_infos}")

    # Perform all_gather_coalesced with FLAGCX_GROUP1
    z1 = torch.rand(1, device=local_device)
    z1[0] = MY_RANK * 10
    print(f"rank {MY_RANK} before all_gather_coalesced sync with FLAGCX_GROUP1: x = {x}, y = {y}, z = {z}, z1 = {z1}")
    with dist._coalescing_manager(group=FLAGCX_GROUP1):
        dist.all_gather_into_tensor(x, z1, group=FLAGCX_GROUP1)
        dist.all_gather_into_tensor(y, z, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after all_gather_coalesced sync with FLAGCX_GROUP1: x = {x}, y = {y}, z = {z}, z1 = {z1}")
    x = torch.rand(WORLD_SIZE, device=local_device)
    y = torch.rand(WORLD_SIZE, device=local_device)
    print(f"rank {MY_RANK} before all_gather_coalesced async with FLAGCX_GROUP1: x = {x}, y = {y}, z = {z}, z1 = {z1}")
    with dist._coalescing_manager(group=FLAGCX_GROUP1, async_ops=True)  as cm:
        dist.all_gather_into_tensor(x, z1, group=FLAGCX_GROUP1)
        dist.all_gather_into_tensor(y, z, group=FLAGCX_GROUP1)
    cm.wait()
    print(f"rank {MY_RANK} after all_gather_coalesced async with FLAGCX_GROUP1: x = {x}, y = {y}, z = {z}, z1 = {z1}")

    # Perform all_gather with different input sizes (using broadcast implementation)
    input_diff_size = torch.rand(MY_RANK + 1, device=local_device)
    for i in range(MY_RANK + 1):
        input_diff_size[i] = MY_RANK + i
    output_diff_size_list = [torch.empty(rank + 1, device=local_device) for rank in range(WORLD_SIZE)]
    print(f"rank {MY_RANK} before all_gather with different sizes with FLAGCX_GROUP1: input_diff_size = {input_diff_size}, output_diff_size_list = {output_diff_size_list}")
    dist.all_gather(output_diff_size_list, input_diff_size, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after all_gather with different sizes with FLAGCX_GROUP1: input_diff_size = {input_diff_size}, output_diff_size_list = {output_diff_size_list}")

def test_reducescatter():
    # Create tensors
    x = torch.rand(WORLD_SIZE, device=local_device)
    y = torch.rand(WORLD_SIZE, device=local_device)
    z = torch.rand(1, device=local_device)
    z1 = torch.rand(1, device=local_device)
    z[0] = 0
    z1[0] = MY_RANK * 10

    # Perform reducescatter with FLAGCX_GROUP1
    for i in range(WORLD_SIZE):
        x[i] = i
    x_list = list(torch.chunk(x, WORLD_SIZE, dim=0))
    print(f"rank {MY_RANK} before reduce_scatter with FLAGCX_GROUP1: x_list = {x_list}, z = {z}")
    dist.reduce_scatter(z, x_list, op=dist.ReduceOp.SUM, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after reduce_scatter with FLAGCX_GROUP1: x_list = {x_list}, z = {z}")
    for i in range(WORLD_SIZE):
        x[i] = MY_RANK
    print(f"rank {MY_RANK} before reduce_scatter_tensor with FLAGCX_GROUP1: x = {x}, z = {z}")
    dist.reduce_scatter_tensor(z, x, op=dist.ReduceOp.MAX, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after reduce_scatter_tensor with FLAGCX_GROUP1: x = {x}, z = {z}")

    # Perform reduce_scatter_coalesced with FLAGCX_GROUP1
    x = torch.rand(WORLD_SIZE, device=local_device)
    y = torch.rand(WORLD_SIZE, device=local_device)
    z[0] = 0
    z1[0] = 0
    print(f"rank {MY_RANK} before reduce_scatter_coalesced sync with FLAGCX_GROUP1: x = {x}, y = {y}, z={z}, z1={z1}")
    with dist._coalescing_manager(group=FLAGCX_GROUP1):
        dist.reduce_scatter_tensor(z, x, op=dist.ReduceOp.SUM, group=FLAGCX_GROUP1)
        dist.reduce_scatter_tensor(z1, y, op=dist.ReduceOp.SUM, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after reduce_scatter_coalesced sync with FLAGCX_GROUP1: x = {x}, y = {y}, z={z}, z1={z1}")
    z[0] = 0
    z1[0] = 0
    print(f"rank {MY_RANK} before reduce_scatter_coalesced async with FLAGCX_GROUP1: x = {x}, y = {y}, z={z}, z1={z1}")
    with dist._coalescing_manager(group=FLAGCX_GROUP1, async_ops=True)  as cm:
        dist.reduce_scatter_tensor(z, x, op=dist.ReduceOp.SUM, group=FLAGCX_GROUP1)
        dist.reduce_scatter_tensor(z1, y, op=dist.ReduceOp.SUM, group=FLAGCX_GROUP1)
    cm.wait()
    print(f"rank {MY_RANK} after reduce_scatter_coalesced async with FLAGCX_GROUP1: x = {x}, y = {y}, z={z}, z1={z1}")


def test_gather():
    if os.environ.get("FLAGCX_TORCH_SKIP_GATHER") == "1":
        print("SKIP gather: backend does not support this collective")
        return
    # Create tensors
    x = torch.rand(WORLD_SIZE, device=local_device)
    x_list = list(torch.chunk(x, WORLD_SIZE, dim=0))
    z = torch.rand(1, device=local_device)
    z[0] = MY_RANK

    # Perform gather with FLAGCX_GROUP1
    print(f"rank {MY_RANK} before gather on dst rank 0 with FLAGCX_GROUP1: z = {z}, x_list = {x_list}")
    if MY_RANK == 0:
        handle = dist.gather(z, x_list, 0, group=FLAGCX_GROUP1, async_op=True)
    else:
        handle = dist.gather(z, None, 0, group=FLAGCX_GROUP1, async_op=True)
    handle.wait()
    print(f"rank {MY_RANK} after gather on dst rank 0 with FLAGCX_GROUP1: z = {z}, x_list = {x_list}")

def test_scatter():
    # Create tensors
    x = torch.rand(WORLD_SIZE, device=local_device)
    x_list = list(torch.chunk(x, WORLD_SIZE, dim=0))
    z = torch.rand(1, device=local_device)
    z[0] = -1

    # Perform scatter with FLAGCX_GROUP2
    print(f"rank {MY_RANK} before scatter from src rank 0 with FLAGCX_GROUP2: z = {z}, x_list = {x_list}")
    if MY_RANK == 0:
        dist.scatter(z, x_list, 0, group=FLAGCX_GROUP2)
    else:
        dist.scatter(z, None, 0, group=FLAGCX_GROUP2)
    print(f"rank {MY_RANK} after scatter from src rank 0 with FLAGCX_GROUP2: z = {z}, x_list = {x_list}")

def test_alltoall():
    # Create tensors
    x = torch.rand(WORLD_SIZE, device=local_device)
    y = torch.rand(WORLD_SIZE, device=local_device)
    for i in range(WORLD_SIZE):
        x[i] = MY_RANK
        y[i] = 0
    list_x = list(torch.chunk(x, WORLD_SIZE, dim=0))
    list_y = list(torch.chunk(y, WORLD_SIZE, dim=0))

    # Perform all_to_all with FLAGCX_GROUP1
    print(f"rank {MY_RANK} before all_to_all with FLAGCX_GROUP1: list_x = {list_x}, list_y = {list_y}")
    dist.all_to_all(list_y, list_x, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after all_to_all with FLAGCX_GROUP1: list_x = {list_x}, list_y = {list_y}")

    # Perform all_to_all_single with FLAGCX_GROUP2
    ## Without output_splits, input_splits
    for i in range(WORLD_SIZE):
        x[i] = MY_RANK
        y[i] = 0
    print(f"rank {MY_RANK} before all_to_all_single with FLAGCX_GROUP1 (no splits): x = {x}, y = {y}")
    handle = dist.all_to_all_single(y, x, group=FLAGCX_GROUP1, async_op=True)
    handle.wait()
    print(f"rank {MY_RANK} after all_to_all_single with FLAGCX_GROUP1 (no splits): x = {x}, y = {y}")

    ## With output_splits, input_splits
    input_splits = []
    output_splits = []
    for i in range(WORLD_SIZE):
        x[i] = MY_RANK
        y[i] = 0
        if MY_RANK % 2 == 0:
            if i % 2 == 0:
                input_splits.append(2)
                output_splits.append(2)
            else:
                input_splits.append(0)
                output_splits.append(0)
        else:
            if i % 2 == 1:
                input_splits.append(2)
                output_splits.append(2)
            else:
                input_splits.append(0)
                output_splits.append(0)
    print(f"rank {MY_RANK} before all_to_all_single with FLAGCX_GROUP1 (with splits): x = {x}, y = {y}")
    dist.all_to_all_single(y, x, output_splits, input_splits, group=FLAGCX_GROUP1)
    print(f"rank {MY_RANK} after all_to_all_single with FLAGCX_GROUP1 (with splits): x = {x}, y = {y}")

def test_all():
    skipped = skipped_operations()
    for name, operation in (
        ("broadcast", test_broadcast), ("reduce", test_reduce),
        ("allreduce", test_allreduce), ("sendrecv", test_sendrecv),
        ("allgather", test_allgather), ("reducescatter", test_reducescatter),
        ("gather", test_gather), ("scatter", test_scatter),
        ("alltoall", test_alltoall),
    ):
        if name in skipped:
            print(f"[SKIP] PyTorch API operation {name} is excluded for this run", flush=True)
            continue
        operation()
    if "sendrecv" not in skipped:
        test_pair_teardown()

dict_op_to_test = {
    "broadcast": test_broadcast,
    "reduce": test_reduce,
    "allreduce": test_allreduce,
    "allgather": test_allgather,
    "reducescatter": test_reducescatter,
    "sendrecv": test_sendrecv,
    "gather": test_gather,
    "scatter": test_scatter,
    "alltoall": test_alltoall,
    "all": test_all
}

def skipped_operations():
    skipped = {
        name.strip().lower()
        for name in os.environ.get("FLAGCX_TORCH_SKIP_OPS", "").split(",")
        if name.strip()
    }
    unknown = skipped - (dict_op_to_test.keys() - {"all"})
    if unknown:
        raise ValueError(f"Unknown PyTorch API operations in FLAGCX_TORCH_SKIP_OPS: {sorted(unknown)}")
    return skipped

if __name__ == "__main__":
    if skip_if_accelerator_unavailable():
        raise SystemExit(0)

    init_pg()

    args = get_args()

    if args.op in skipped_operations():
        print(f"[SKIP] PyTorch API operation {args.op} is excluded for this run", flush=True)
    else:
        dict_op_to_test.get(args.op, test_all)()

    destroy_pg()
    
