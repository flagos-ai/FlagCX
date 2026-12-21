# Disable auto load flagcx when load flagcx to
# avoid recursive init when only import flagcx without
# import torch
import os
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
import torch
os.environ.pop('TORCH_DEVICE_BACKEND_AUTOLOAD')

from ._torch_version import validate_torch_version as _validate_torch_version

_validate_torch_version(torch.__version__)

from ._backend_loader import load_torch_device_backend

# Pre-import the device backend (if any) before loading _C.so.
# Loading _C.so dynamically links against the device library (e.g.
# libtorch_npu.so), which can register the accelerator at the C++ level.
# If we don't import the Python package first, PyTorch's auto-loader
# will later try to register the same accelerator again, causing a
# "Two accelerators cannot be used at the same time" error.
load_torch_device_backend()

from contextlib import contextmanager
from functools import wraps
import torch.distributed as dist


def _original_hook(fn):
    # reload() reuses this module's globals while dist still holds our hooks.
    return getattr(fn, "_flagcx_original", fn)


_original_batch_isend_irecv = _original_hook(dist.batch_isend_irecv)
_original_coalescing_manager = _original_hook(dist.distributed_c10d._coalescing_manager)

from . import _C
from ._C import *

# ptpu only: torch_ptpu auto-registers "pccl" for "ptpu" during its import
# so reclaim the slot here for ptpu only.
if "ptpu" in dist.Backend.backend_capability.get("flagcx", []):
    dist.Backend.default_device_backend_map["ptpu"] = "flagcx"

def init():
    pass

def replace_prefix(arg):
    device_list = [
        "cuda", "mlu", "npu", "musa", "txda", "gcu", "flagos", "ptpu"
    ]
    flagcx_prefix = "flagcx_dev"
    if isinstance(arg, str):
        for string in device_list:
            if string in arg:
                arg = arg.replace(string, flagcx_prefix)
    return arg

def replace_device_args(fn):
    @wraps(fn)
    def wrapper_fn(*args, **kwargs):
        if args:
            args = list(args)
            args[1]=replace_prefix(args[1])
        return fn(*args, **kwargs)
    return wrapper_fn

def replace_device(module, fn_name):
    fn = getattr(module, fn_name)
    if fn and _original_hook(fn) is fn:
        wrapper = replace_device_args(fn)
        wrapper._flagcx_original = fn
        setattr(module, fn_name, wrapper)


def _rollback_coalescing(backend, error):
    try:
        # DETAIL forwards normal operations, but the native rollback binding
        # needs the concrete FlagCX backend. Gloo builds expose the wrapper.
        wrapper = getattr(dist.distributed_c10d, "_ProcessGroupWrapper", ())
        while isinstance(backend, wrapper):
            backend = backend.wrapped_pg
        _C._abort_coalescing(backend)
    except BaseException as cleanup_error:
        if hasattr(error, "add_note"):
            error.add_note(f"FlagCX coalescing rollback failed: {cleanup_error}")


class _PendingCollectivesError(ValueError):
    pass


def _batch_isend_irecv(p2p_op_list):
    if not isinstance(p2p_op_list, list) or not p2p_op_list or not all(
        isinstance(p2p_op, dist.P2POp) for p2p_op in p2p_op_list
    ):
        return _original_batch_isend_irecv(p2p_op_list)

    first = p2p_op_list[0]
    pg = first.group if first.group is not None else dist.distributed_c10d._get_default_group()
    device = first.tensor.device
    backend = pg._get_backend(device) if hasattr(pg, "_get_backend") else None
    if backend is None or backend.name() != "flagcx":
        return _original_batch_isend_irecv(p2p_op_list)
    if any(op.group != first.group or op.tensor.device != device for op in p2p_op_list):
        raise ValueError("FlagCX batched P2P requires a single group and device")

    # Direct native grouping bypasses the equivalent check in c10d's manager.
    if dist.distributed_c10d._world.pg_coalesce_state.get(pg):
        raise _PendingCollectivesError(
            "ProcessGroup has non-empty op list at the start of coalescing"
        )

    pg._start_coalescing(device)
    try:
        for op in p2p_op_list:
            if hasattr(op, "group_peer"):
                peer_key = "group_dst" if op.op == dist.isend else "group_src"
                op.op(op.tensor, group=op.group, tag=op.tag, **{peer_key: op.group_peer})
            else:
                op.op(op.tensor, op.peer, op.group, op.tag)
        return [pg._end_coalescing(device)]
    except BaseException as error:
        _rollback_coalescing(backend, error)
        raise


@wraps(_original_coalescing_manager)
@contextmanager
def _coalescing_manager(group=None, device=None, async_ops=False):
    manager = _original_coalescing_manager(group, device, async_ops)
    pg = group if group is not None else dist.distributed_c10d._get_default_group()
    if device is None:
        captures = dist.distributed_c10d._world.pg_coalesce_state
        owns_capture = pg not in captures
        with manager as batch:
            capture = captures.get(pg) if owns_capture else None
            try:
                yield batch
            except _PendingCollectivesError:
                # c10d skips its pop on exceptional exit. Each unwinding
                # manager can only discard the capture created at its entry.
                if capture is not None and captures.get(pg) is capture:
                    captures.pop(pg, None)
                raise
        return
    backend = pg._get_backend(device)
    if backend is None or backend.name() != "flagcx":
        with manager as batch:
            yield batch
        return

    # Torch uses this list to capture operations before dispatch. Remember its
    # identity so a failed nested entry cannot discard the enclosing region.
    captures = dist.distributed_c10d._world.pg_coalesce_state
    new_capture = []
    capture = captures.setdefault(pg, new_capture)
    entered = False
    try:
        with manager as batch:
            entered = True
            yield batch
    except BaseException as error:
        current = captures.get(pg)
        if entered and (current is capture or current is None):
            _rollback_coalescing(backend, error)
        if (entered or capture is new_capture) and captures.get(pg) is capture:
            captures.pop(pg, None)
        raise


_coalescing_manager._flagcx_original = _original_coalescing_manager
dist._coalescing_manager = _coalescing_manager
dist.distributed_c10d._coalescing_manager = _coalescing_manager

# A lightweight hook to support batch_isend_irecv in PyTorch 2.7 and newer
_batch_isend_irecv._flagcx_original = _original_batch_isend_irecv
dist.batch_isend_irecv = _batch_isend_irecv
replace_device(dist.distributed_c10d.PrefixStore, "__init__")
