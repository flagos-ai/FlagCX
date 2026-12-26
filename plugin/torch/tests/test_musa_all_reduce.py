# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""torchrun --standalone --nproc-per-node=8 -m pytest -q <this file>."""

import ctypes
import os
from contextlib import contextmanager

import pytest
import torch
import torch.distributed as dist

pytestmark = pytest.mark.skipif(
    os.getenv("WORLD_SIZE") != "8", reason="requires eight local MUSA ranks"
)


class IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


@contextmanager
def shared_pointers(runtime, size):
    """Exchange one raw allocation per rank without a framework allocator."""
    local = ctypes.c_void_p()
    assert runtime.musaMalloc(ctypes.byref(local), size) == 0
    assert runtime.musaMemset(local, 0, size) == 0
    handle = IpcHandle()
    assert runtime.musaIpcGetMemHandle(ctypes.byref(handle), local) == 0
    handles = [None] * 8
    dist.all_gather_object(handles, bytes(handle))
    pointers = []
    for rank, raw in enumerate(handles):
        if rank == dist.get_rank():
            pointers.append(local.value)
        else:
            ptr = ctypes.c_void_p()
            assert (
                runtime.musaIpcOpenMemHandle(
                    ctypes.byref(ptr), IpcHandle.from_buffer_copy(raw), 1
                )
                == 0
            )
            pointers.append(ptr.value)
    torch.musa.synchronize()
    dist.barrier()
    try:
        yield torch.tensor(pointers, dtype=torch.int64)
    finally:
        torch.musa.synchronize()
        dist.barrier()
        for rank, address in enumerate(pointers):
            if rank != dist.get_rank():
                assert runtime.musaIpcCloseMemHandle(ctypes.c_void_p(address)) == 0
        dist.barrier()
        assert runtime.musaFree(local) == 0


@pytest.fixture(scope="module")
def tp8():
    pytest.importorskip("torch_musa")
    from flagcx.musa import all_reduce

    torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    runtime = ctypes.CDLL("libmusart.so")
    size = 64 * 10240 * 2
    with shared_pointers(runtime, all_reduce.prepare() + size) as signals:
        with shared_pointers(runtime, size) as buffers:
            yield all_reduce, runtime, signals, buffers
    dist.destroy_process_group()


@pytest.mark.parametrize(
    "rows,width,shot", [(7, 2560, 4), (64, 2560, 2), (64, 10240, 2)]
)
def test_musa_tp8_sum(tp8, rows, width, shot):
    ar, runtime, signals, buffers = tp8
    rank = dist.get_rank()
    meta, local = signals[rank].item(), buffers[rank].item()
    slot = buffers.to("musa")
    out = torch.empty((rows, width), dtype=torch.bfloat16, device="musa")
    x = torch.empty_like(out)
    for phase in range(3):
        x.fill_(rank - 4 + phase)
        out.fill_(float("nan"))
        ar.launch_unregistered(buffers, signals, x, out, meta, local, rank, shot)
        torch.musa.synchronize()
        torch.testing.assert_close(
            out.cpu(), torch.full_like(out.cpu(), 8 * phase - 4), atol=0, rtol=0
        )

    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        ar.launch_registered(slot, signals, out, meta, rank, shot)
    for phase in range(3):
        x.fill_(rank - 3 - phase)
        out.fill_(float("nan"))
        torch.musa.synchronize()
        # Update the input at the registered address before replay.
        assert (
            runtime.musaMemcpy(
                ctypes.c_void_p(local), ctypes.c_void_p(x.data_ptr()), x.nbytes, 3
            )
            == 0
        )
        dist.barrier()
        graph.replay()
        torch.musa.synchronize()
        torch.testing.assert_close(
            out.cpu(), torch.full_like(out.cpu(), 4 - 8 * phase), atol=0, rtol=0
        )
        dist.barrier()
