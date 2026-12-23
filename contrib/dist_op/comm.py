# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin FlagCX Device API workspace and topology wrapper for intra-node fused ops.

FlagCX owns communicator init, symmetric/IPC window registration, peer pointer
mapping (`flagcxGetIntraPointerC`), and device-side signaling (`flagcxDevSignalInc`
/ `flagcxDevWaitSignal`). This module only holds what FlagCX does not manage:
  - Per-op double-buffered workspace allocated via `flagcxMemAlloc`
  - Algorithm ring routing tables (`order`, `pos`)
  - Double-buffer parity / CUDA Graph epoch state (`call_state`)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

import flagcx.api as _flagcx_api
from flagcx.api import (
    FLAGCX_UNIQUE_ID_BYTES,
    FLAGCX_WIN_COLL_SYMMETRIC,
    FLAGCXLibrary,
    flagcxDevCommRequirements,
)

__all__ = [
    "FusedComm",
    "resolve_device_bitcode",
    "resolve_ppu_bulk_bitcode",
    "row_range",
]


def row_range(num_tokens: int, world_size: int, rank: int) -> Tuple[int, int]:
    """Return [begin, end) rows owned by `rank` under chunk = ceil(T / W)."""
    chunk = (num_tokens + world_size - 1) // world_size
    return min(num_tokens, rank * chunk), min(num_tokens, (rank + 1) * chunk)


def _wrap_i32(v: int) -> int:
    return ((v + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def _search_bitcode(filename: str, env_var: str) -> str:
    env_path = os.environ.get(env_var)
    if env_path:
        return env_path
    pkg_lib = Path(_flagcx_api.__file__).resolve().parent / "lib" / filename
    if pkg_lib.is_file():
        return str(pkg_lib)
    repo_lib = Path(__file__).resolve().parents[2] / "build" / "lib" / filename
    if repo_lib.is_file():
        return str(repo_lib)
    return str(repo_lib)


def resolve_device_bitcode() -> str:
    """Locate `libflagcx_device.bc` for Triton `extern_libs`."""
    return _search_bitcode("libflagcx_device.bc", "FLAGCX_BITCODE_PATH")


def resolve_ppu_bulk_bitcode() -> str:
    """Locate `libflagcx_ppu_bulk.bc` for PPU bulk Triton `extern_libs`."""
    return _search_bitcode("libflagcx_ppu_bulk.bc", "FLAGCX_PPU_BULK_BITCODE_PATH")


class FusedComm:
    """Caller-owned TP group + FlagCX DevComm/DevMem + double-buffer workspace.

    Lifecycle note: `group` is owned by the caller (e.g. vLLM/SGLang).
    `close()` only releases resources created by this object and never destroys
    the caller's ProcessGroup.
    """

    def __init__(
        self,
        parity_bytes: int,
        group: Optional[dist.ProcessGroup] = None,
        device: Optional[torch.device] = None,
        mode: str = "ring",
        rings: Optional[Sequence[Sequence[int]]] = None,
        nchannels: int = 16,
        max_spin: int = 1 << 22,
        cuda_graph: bool = False,
        window_flags: int = FLAGCX_WIN_COLL_SYMMETRIC,
        bitcode_path: Optional[str] = None,
    ):
        if mode not in ("ring", "twoshot"):
            raise ValueError(f"mode must be 'ring' or 'twoshot', got {mode!r}")

        self.group = group
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        if self.world_size < 2:
            raise ValueError("FusedComm requires world_size >= 2")

        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device)
        )
        self.mode = mode
        self.max_spin = max_spin
        self.cuda_graph = bool(cuda_graph)
        self.window_flags = window_flags
        self.bitcode_path = bitcode_path or resolve_device_bitcode()

        self._seq = 0
        self._signals = 0
        self.closed = False

        # Ring routing tables (default: sequential ring; platform topology can override).
        if rings is None:
            rings = [list(range(self.world_size))]
        self.rings: List[List[int]] = [list(r) for r in rings]
        for r in self.rings:
            if sorted(r) != list(range(self.world_size)):
                raise ValueError(f"ring {r} is not a permutation of 0..{self.world_size - 1}")

        self.max_programs = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.nchannels = max(1, min(nchannels, self.max_programs))
        order = [self.rings[c % len(self.rings)] for c in range(self.nchannels)]
        self.order = torch.tensor(order, dtype=torch.int32, device=self.device)
        self.pos = torch.tensor([r.index(self.rank) for r in order], dtype=torch.int32, device=self.device)

        # Workspace geometry: 2 parities of data slots + optional per-pid flag tail.
        self.parity_bytes = ((parity_bytes + 511) // 512) * 512
        self.data_bytes = 2 * self.parity_bytes
        flags_per_pid = self.world_size - 1 if self.mode == "twoshot" else 1
        self.flag_off = self.data_bytes // 4
        self.total_bytes = self.data_bytes + self.max_programs * flags_per_pid * 4

        self.err = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.call_state = torch.zeros(4, dtype=torch.int32, device=self.device)

        # FlagCX handles populated by `_init_flagcx_resources`.
        self.lib: Optional[FLAGCXLibrary] = None
        self.comm = None
        self.win = None
        self.dev_comm = None
        self.dev_mem = None
        self.dev_comm_dptr: int = 0
        self.dev_mem_dptr: int = 0
        self._buf_ptr = None
        self.buf: Optional[torch.Tensor] = None

        self._init_flagcx_resources()

    def _init_flagcx_resources(self) -> None:
        """Init FlagCX comm, allocate workspace via flagcxMemAlloc, register window & DevMem."""
        self.lib = FLAGCXLibrary()

        # 1. Exchange unique_id inside caller's group.
        if self.rank == 0:
            unique_id = self.lib.flagcxGetUniqueId()
            id_bytes = bytes(unique_id.internal)
        else:
            id_bytes = b"\x00" * FLAGCX_UNIQUE_ID_BYTES

        id_tensor = torch.frombuffer(bytearray(id_bytes), dtype=torch.uint8).to(self.device)
        src_rank = dist.get_global_rank(self.group, 0) if self.group is not None else 0
        dist.broadcast(id_tensor, src=src_rank, group=self.group)
        if self.rank != 0:
            unique_id = self.lib.unique_id_from_bytes(id_tensor.cpu().numpy().tobytes())

        # 2. Init FlagCX communicator.
        self.comm = self.lib.flagcxCommInitRank(self.world_size, unique_id, self.rank)

        # 3. Allocate workspace via flagcxMemAlloc and register symmetric/IPC window.
        self._buf_ptr = self.lib.flagcxMemAlloc(self.total_bytes)
        buf_addr = int(self._buf_ptr.value)
        self.win = self.lib.flagcxCommWindowRegister(
            self.comm, buf_addr, self.total_bytes, flags=self.window_flags
        )

        # 4. Create DevComm and DevMem; export device pointers for Triton kernels.
        reqs = flagcxDevCommRequirements()
        reqs.intraMulticast = False
        reqs.intraBarrierCount = 0
        reqs.interContextCount = 1
        reqs.interSignalCount = self.max_programs * (self.world_size - 1 if self.mode == "twoshot" else 1)
        self.dev_comm = self.lib.flagcxDevCommCreate(self.comm, reqs)
        self.dev_mem = self.lib.flagcxDevMemCreate(self.comm, buf_addr, self.total_bytes, self.win)

        self.dev_comm_dptr = int(self.lib.flagcxDevCommGetDevicePtr(self.dev_comm).value)
        self.dev_mem_dptr = int(self.lib.flagcxDevMemGetDevicePtr(self.dev_mem).value)

        # Zero-init workspace before any peer can write or signal.
        self.buf = _as_raw_tensor(buf_addr, self.total_bytes, self.device)
        self.buf.zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)

    def data(self, dtype: torch.dtype) -> torch.Tensor:
        """View the local data-slot portion of the workspace as `dtype`."""
        assert self.buf is not None and not self.closed
        return self.buf[: self.data_bytes].view(dtype)

    def flags(self) -> torch.Tensor:
        """View the local flag-tail portion of the workspace as int32."""
        assert self.buf is not None and not self.closed
        return self.buf[self.data_bytes :].view(torch.int32)

    def extern_libs(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """Return `extern_libs` dict for Triton kernel launch."""
        libs = {"libflagcx_device": self.bitcode_path}
        if extra:
            libs.update(extra)
        return libs

    def call_args(self, signals: int) -> dict:
        """Return parity / flag-base arguments for the next kernel invocation."""
        if self.cuda_graph:
            return dict(
                call_state_ptr=self.call_state,
                host_parity=0,
                host_base=0,
                DEVICE_EPOCH=True,
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("capturing a FusedComm(cuda_graph=False) call; set cuda_graph=True")
        parity, base = self._seq & 1, _wrap_i32(self._signals)
        self._seq += 1
        self._signals += signals
        return dict(
            call_state_ptr=self.call_state,
            host_parity=parity,
            host_base=base,
            DEVICE_EPOCH=False,
        )

    def row_range(self, num_tokens: int) -> Tuple[int, int]:
        return row_range(num_tokens, self.world_size, self.rank)

    def launch_shape(self, num_tokens: int) -> Tuple[int, int]:
        """Return (nchan, grid) identical across all ranks for `num_tokens`."""
        chunk = (num_tokens + self.world_size - 1) // self.world_size
        nchan = max(1, min(self.nchannels, chunk))
        per_chan = max(1, min(self.max_programs // nchan, (chunk + nchan - 1) // nchan))
        return nchan, nchan * per_chan

    def errors(self) -> int:
        return int(self.err.item())

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        if self.lib is not None:
            if self.dev_mem is not None:
                self.lib.flagcxDevMemFreeDevicePtr(self.dev_mem)
                self.lib.flagcxDevMemDestroy(self.comm, self.dev_mem)
            if self.dev_comm is not None:
                self.lib.flagcxDevCommFreeDevicePtr(self.dev_comm)
                self.lib.flagcxDevCommDestroy(self.comm, self.dev_comm)
            if self.win is not None:
                self.lib.flagcxCommWindowDeregister(self.comm, self.win)
            if self._buf_ptr is not None:
                self.lib.flagcxMemFree(self._buf_ptr)
            if self.comm is not None:
                self.lib.flagcxCommDestroy(self.comm)
        self.buf = None
        self.dev_comm = self.dev_mem = self.win = self.comm = self._buf_ptr = None
        self.dev_comm_dptr = self.dev_mem_dptr = 0

    def __enter__(self) -> "FusedComm":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class _RawDeviceBuffer:
    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "data": (ptr, False),
            "shape": (nbytes,),
            "typestr": "|u1",
            "version": 3,
        }


def _as_raw_tensor(ptr: int, nbytes: int, device: torch.device) -> torch.Tensor:
    t = torch.as_tensor(_RawDeviceBuffer(ptr, nbytes), device=device)
    if t.data_ptr() != ptr:
        raise RuntimeError("workspace tensor must alias flagcxMemAlloc buffer")
    return t
