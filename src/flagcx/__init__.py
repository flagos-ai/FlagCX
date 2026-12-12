# Disable auto load flagcx when load flagcx to
# avoid recursive init when only import flagcx without
# import torch
import os
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
import torch
os.environ.pop('TORCH_DEVICE_BACKEND_AUTOLOAD')

from ._backend_loader import load_torch_device_backend

# Pre-import the device backend (if any) before loading _C.so.
# Loading _C.so dynamically links against the device library (e.g.
# libtorch_npu.so), which can register the accelerator at the C++ level.
# If we don't import the Python package first, PyTorch's auto-loader
# will later try to register the same accelerator again, causing a
# "Two accelerators cannot be used at the same time" error.
load_torch_device_backend()

from functools import wraps
import torch.distributed as dist
_original_batch_isend_irecv = dist.batch_isend_irecv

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
    if fn:
        setattr(module, fn_name, replace_device_args(fn))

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

    pg._start_coalescing(device)
    try:
        for op in p2p_op_list:
            if hasattr(op, "group_peer"):
                peer_key = "group_dst" if op.op == dist.isend else "group_src"
                op.op(op.tensor, group=op.group, tag=op.tag, **{peer_key: op.group_peer})
            else:
                op.op(op.tensor, op.peer, op.group, op.tag)
        return [pg._end_coalescing(device)]
    except BaseException:
        _C._abort_coalescing(backend)
        raise

# A lightweight hook to support batch_isend_irecv in PyTorch 2.7 and newer
torch.distributed.batch_isend_irecv = _batch_isend_irecv
replace_device(dist.distributed_c10d.PrefixStore, "__init__")
