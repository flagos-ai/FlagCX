# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FlagCX communicator and shared workspace of the intra-node fused ops.

Ported from FlagTree ``RingComm`` (``python/tutorials/tle/10-intra-node-rs-norm-ag.py``).
FlagCX owns what the tutorial did by hand:

  - the communicator and its bootstrap (``flagcxCommInitRank``),
  - the workspace allocation (``flagcxMemAlloc``),
  - the peer mapping of the workspace (``flagcxCommWindowRegister`` with
    ``FLAGCX_WIN_ASYMMETRIC``, then ``flagcxDevMemCreate``), which the kernels
    resolve through FlagCX Device IR ``flagcxGetIntraPointerC``.

What stays here is the part of the protocol that belongs to the ops: the
geometry of the ring slots, the ring orders of the topology, and the parity and
flag base of every call.

One buffer per process: 2 parities of ``parity_bytes`` data slots, then one flag
per pid (ring) or per pid and remote source (twoshot). Ops share the parity and
the flag counter: any mix of calls is safe as long as every rank makes the same
calls in the same order. ``cuda_graph`` keeps (parity, base) on the device so
calls can be captured; False (default) passes them as host scalars and refuses
capture.

FlagCX's Default Device API backend maps peers through IPC of ordinary device
memory. A heterogeneous communicator and non-VMM memory are both selected when
the first FlagCX communicator of the process is created, so the launcher has to
export, before anything else creates one::

    export FLAGCX_USE_HETERO_COMM=1
    export FLAGCX_VMM_ENABLE=0
"""

import importlib.util
import os
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from ._device_ops import FLAGCX_LIB, dev_mem_view, flagcx_intra_pointer, peer_ptr
from .platform import Platform, detect_platform

__all__ = ["FusedComm", "device_bitcode_path", "ppu_bulk_bitcode_path", "row_range", "wrap_i32"]

_REPO = Path(__file__).resolve().parents[2]
_LIBRARY = None


def _load_flagcx_api():
    """``flagcx.api``, the ctypes wrapper of libflagcx.so: the installed package when there is one.

    A source checkout with a plain ``make`` build has no ``flagcx._C`` extension, which the
    package ``__init__`` imports; ``api.py`` itself needs nothing but the shared library, so it
    is loaded from the source tree then.
    """
    try:
        import flagcx.api

        return flagcx.api
    except ImportError:
        source = _REPO / "src" / "flagcx" / "api.py"
        if not source.is_file():
            raise
    spec = importlib.util.spec_from_file_location("flagcx.api", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_API = _load_flagcx_api()
FLAGCX_UNIQUE_ID_BYTES = _API.FLAGCX_UNIQUE_ID_BYTES
FLAGCX_WIN_ASYMMETRIC = _API.FLAGCX_WIN_ASYMMETRIC
FLAGCXLibrary = _API.FLAGCXLibrary


def row_range(num_tokens: int, world_size: int, rank: int) -> Tuple[int, int]:
    """[begin, end) rows of `rank`, chunk = ceil(T / W); trailing ranks may own 0 rows."""
    chunk = (num_tokens + world_size - 1) // world_size
    return min(num_tokens, rank * chunk), min(num_tokens, (rank + 1) * chunk)


def wrap_i32(v: int) -> int:
    return (v + 2**31) % 2**32 - 2**31


def _bitcode_path(filename: str, env_var: str) -> str:
    """Locate a FlagCX device bitcode library: the env override, then the installed package
    (``flagcx/lib``), then the source tree (``build/lib``), then ``FLAGCX_PATH``."""
    env_path = os.environ.get(env_var)
    if env_path:
        return env_path
    candidates = [
        Path(_API.__file__).resolve().parent / "lib" / filename,
        _REPO / "build" / "lib" / filename,
    ]
    root = os.environ.get("FLAGCX_PATH")
    if root:
        candidates += [Path(root) / "lib" / filename, Path(root) / "build" / "lib" / filename]
    for path in candidates:
        if path.is_file():
            return str(path)
    raise FileNotFoundError(
        f"Cannot find {filename}. Build the FlagCX device bitcode (``make device_bitcode "
        f"DEVICE_BITCODE_ARCH=<arch>``) or point {env_var} at it. Searched:\n"
        + "".join(f"  - {path}\n" for path in candidates))


def device_bitcode_path() -> str:
    """Path of ``libflagcx_device.bc``, the FlagCX Device IR linked into every fused kernel."""
    return _bitcode_path("libflagcx_device.bc", "FLAGCX_BITCODE_PATH")


def ppu_bulk_bitcode_path() -> str:
    """Path of ``libflagcx_ppu_bulk.bc``, the PPU 810E warp bulk I/O of FlagCX."""
    return _bitcode_path("libflagcx_ppu_bulk.bc", "FLAGCX_PPU_BULK_BITCODE_PATH")


def _require_flagcx_env() -> None:
    if os.environ.get("FLAGCX_USE_HETERO_COMM") != "1":
        raise RuntimeError(
            "The fused ops need FLAGCX_USE_HETERO_COMM=1: FlagCX's Default Device API maps peers "
            "only on a heterogeneous communicator, and that is chosen when flagcxCommInitRank "
            "runs. Export it in the launcher.")
    if os.environ.get("FLAGCX_VMM_ENABLE") != "0":
        raise RuntimeError(
            "The fused ops need FLAGCX_VMM_ENABLE=0: peers are reached through IPC of ordinary "
            "device memory, which a VMM allocation cannot export. FlagCX reads the flag when it "
            "initializes. Export it in the launcher.")


def _library() -> FLAGCXLibrary:
    global _LIBRARY
    if _LIBRARY is None:
        _LIBRARY = FLAGCXLibrary()
    return _LIBRARY


class _RawDeviceBuffer:
    """Zero-copy torch view of raw device memory."""

    def __init__(self, ptr, nbytes):
        self.__cuda_array_interface__ = {"data": (ptr, False), "shape": (nbytes, ), "typestr": "|u1", "version": 3}


def _as_raw_tensor(ptr: int, nbytes: int, device: torch.device) -> torch.Tensor:
    tensor = torch.as_tensor(_RawDeviceBuffer(ptr, nbytes), device=device)
    if tensor.data_ptr() != ptr:
        raise RuntimeError("the workspace tensor must alias the flagcxMemAlloc allocation")
    return tensor


@triton.jit
def _probe_peer_pointers(dev_mem_ptr, addr_ptr, last_byte, WORLD: tl.constexpr):
    # One program: the address of the first word of every peer's view of the workspace, 0
    # when the peer is not mapped or its last word does not resolve.
    dev_mem = dev_mem_view(dev_mem_ptr)
    for peer in range(WORLD):
        first = peer_ptr(dev_mem, peer, tl.int32, 0)
        last = flagcx_intra_pointer(dev_mem, last_byte, peer)
        mapped = ((first.to(tl.int64) != 0) & (last.to(tl.int64) != 0)).to(tl.int64)
        tl.store(addr_ptr + peer, first.to(tl.int64) * mapped)


class FusedComm:
    """FlagCX communicator, shared workspace and ring channels of every fused op of one group.

    `group` is owned by the caller: it boots the FlagCX communicator and nothing else is
    asked of it, and close() never destroys it. Creation runs collectives on `group`: call
    it on every rank of the group, with the device of this rank current. All ranks of the
    group must be on one node, with the same SM count.

    rings: rank orders, one per distinct ring (default from the platform); nchannels: channels
    per call, the rings repeat to fill them. mode: "ring" or "twoshot" (default from
    RS_NORM_AG_MODE, else the platform). parities: data-slot sets in the workspace, 2 so that
    consecutive calls never share slots; a ring whose phases already order the calls asks for 1.

    After creation ``base_addr`` is the address of the workspace and ``peer_addrs[r]`` the
    address of rank r's workspace as this rank sees it, 0 for an unmapped rank.
    """

    def __init__(
        self,
        parity_bytes: int,
        group: Optional[dist.ProcessGroup] = None,
        platform="auto",
        rings: Optional[Sequence[Sequence[int]]] = None,
        nchannels: int = 16,
        max_spin: int = 1 << 22,
        cuda_graph: bool = False,
        mode: Optional[str] = None,
        device: Optional[torch.device] = None,
        parities: int = 2,
        check_errors: bool = False,
    ):
        # before anything else: both flags are set by the launcher, which starts this process
        _require_flagcx_env()
        if parities not in (1, 2):
            raise ValueError(f"parities must be 1 or 2, got {parities}")
        self.parities = parities
        self.platform = platform if isinstance(platform, Platform) else detect_platform(platform)
        if not self.platform.ipc_supported:
            raise NotImplementedError(f"{self.platform.name}: peer flag atomics have not been validated")
        self.mode = os.environ.get("RS_NORM_AG_MODE", self.platform.default_mode) if mode is None else mode
        if self.mode not in ("ring", "twoshot"):
            raise ValueError(f"mode must be ring or twoshot, got {self.mode!r}")
        if not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before creating a FusedComm")
        self.group = group
        W, rank = dist.get_world_size(group), dist.get_rank(group)
        if W < 2:
            raise ValueError("needs at least 2 ranks")
        self.world_size, self.rank = W, rank
        self.max_spin = max_spin
        self.device = (
            torch.device(self.platform.device_type, self.platform.api.current_device())
            if device is None else torch.device(device)
        )
        self.cuda_graph = bool(cuda_graph)
        self.check_errors_on_call = bool(check_errors)
        self._warmed = set()
        self._seq = 0
        self._signals = 0
        self.closed = False

        # a program waits on the same pid of its predecessor: every program of the grid
        # must be resident at once, so at most one per SM
        self.max_programs = self.platform.api.get_device_properties(self.device).multi_processor_count
        self.nchannels = max(1, min(nchannels, self.max_programs))
        if rings is None:
            rings, self.ring_kind = self.platform.default_rings(W)
        else:
            self.ring_kind = "custom"
        rings = [list(r) for r in rings]
        if not rings:
            raise ValueError("at least one ring is required")
        for r in rings:
            if sorted(r) != list(range(W)):
                raise ValueError(f"ring {r} is not a permutation of the {W} ranks")
        order = [rings[c % len(rings)] for c in range(self.nchannels)]
        self.rings = rings
        self.order = torch.tensor(order, dtype=torch.int32, device=self.device)
        self.pos = torch.tensor([r.index(rank) for r in order], dtype=torch.int32, device=self.device)

        self.parity_bytes = triton.cdiv(parity_bytes, 512) * 512
        self.data_bytes = self.parities * self.parity_bytes
        flags_per_pid = W - 1 if self.mode == "twoshot" else 1
        self.flag_off = self.data_bytes // 4
        self.total_bytes = self.data_bytes + self.max_programs * flags_per_pid * 4

        self.err = torch.zeros(1, dtype=torch.int32, device=self.device)
        # graph mode: seq, flag base, programs arrived; local, every rank advances its own copy
        self.call_state = torch.zeros(4, dtype=torch.int32, device=self.device)

        # FlagCX handles, all created by _init_flagcx
        self.lib: Optional[FLAGCXLibrary] = None
        self.comm = None
        self.win = None
        self.dev_mem = None
        self.dev_mem_dptr = 0
        self.base_addr = 0
        self._buf_ptr = None
        self.buf: Optional[torch.Tensor] = None
        self.flags: Optional[torch.Tensor] = None
        self.peer_addrs: Optional[torch.Tensor] = None
        self.bitcode_path = device_bitcode_path()
        self._agreed_failure = False
        try:
            self._init_flagcx()
        except Exception:
            self._release(sync=self._agreed_failure)
            raise

    def _init_flagcx(self) -> None:
        """Boot the FlagCX communicator on the group and map the workspace on every peer."""
        api = self.platform.api

        # one geometry for the whole group: a rank with other SM counts, rings or slot sizes
        # would pair its programs with the wrong peers
        desc = torch.tensor([self.max_programs, self.nchannels, self.data_bytes, self.flag_off],
                            dtype=torch.int64, device=self.device)
        others = [torch.empty_like(desc) for _ in range(self.world_size)]
        dist.all_gather(others, desc, group=self.group)
        if any(not torch.equal(other, desc) for other in others):
            raise RuntimeError("ranks have different SM counts, rings or slot sizes")

        self.lib = _library()

        # Rank 0 of the group mints the FlagCX unique id; the caller's group carries it.
        rank0 = dist.get_global_rank(self.group, 0) if self.group is not None else 0
        if self.rank == 0:
            unique_id = self.lib.flagcxGetUniqueId()
            id_bytes = bytes(unique_id.internal)
        else:
            id_bytes = b"\x00" * FLAGCX_UNIQUE_ID_BYTES
        id_tensor = torch.frombuffer(bytearray(id_bytes), dtype=torch.uint8).to(self.device)
        dist.broadcast(id_tensor, src=rank0, group=self.group)
        if self.rank != 0:
            unique_id = self.lib.unique_id_from_bytes(id_tensor.cpu().numpy().tobytes())
        del id_tensor

        with api.device(self.device):
            self.comm = self.lib.flagcxCommInitRank(self.world_size, unique_id, self.rank)
            self._buf_ptr = self.lib.flagcxMemAlloc(self.total_bytes)
            addr = self._buf_ptr.value
            self.win = self.lib.flagcxCommWindowRegister(self.comm, addr, self.total_bytes,
                                                         flags=FLAGCX_WIN_ASYMMETRIC)
            self.dev_mem = self.lib.flagcxDevMemCreate(self.comm, addr, self.total_bytes, self.win)
            self.dev_mem_dptr = self.lib.flagcxDevMemGetDevicePtr(self.dev_mem).value
        self.base_addr = addr
        self.buf = _as_raw_tensor(addr, self.total_bytes, self.device)
        self.flags = self.buf[self.data_bytes:].view(torch.int32)

        # every flag is zero before any peer can signal into it
        self.buf.zero_()
        api.synchronize(self.device)
        dist.barrier(group=self.group)

        # The kernels compile against the FlagCX device bitcode and address peers through it:
        # check both on one program before a fused op can hang on a null peer pointer.
        self.peer_addrs = torch.zeros(self.world_size, dtype=torch.int64, device=self.device)
        _probe_peer_pointers[(1, )](self.dev_mem_dptr, self.peer_addrs, self.total_bytes - 4,
                                    WORLD=self.world_size, extern_libs=self.extern_libs())
        api.synchronize(self.device)
        missing = [r for r, addr in enumerate(self.peer_addrs.tolist()) if addr == 0]
        # one rank without peer mappings is a broken group: every rank has to see it
        failed = torch.tensor([int(bool(missing))], dtype=torch.int32, device=self.device)
        dist.all_reduce(failed, group=self.group)
        if int(failed.item()):
            self._agreed_failure = True
            detail = f"FlagCX maps no peer memory for ranks {missing}" if missing else \
                "another rank of the group could not map its peers"
            raise RuntimeError(
                f"rank {self.rank}: {detail}. All ranks of the group must be on one node "
                f"({self.platform.name}, bitcode {self.bitcode_path}).")

    def data(self, dtype: torch.dtype) -> torch.Tensor:
        """The local data slots of the workspace, as `dtype`."""
        return self.buf[: self.data_bytes].view(dtype)

    def call_args(self, signals: int, parity: bool = True) -> dict:
        """Kernel args locating the next call, which signals `signals` times.

        parity: the call places its slots by the returned parity, which a workspace with a
        single parity cannot provide."""
        if parity and self.parities < 2:
            raise ValueError("this workspace has a single parity: only a call that ignores it fits")
        if self.cuda_graph:
            return dict(call_state_ptr=self.call_state, host_parity=0, host_base=0, DEVICE_EPOCH=True)
        capturing = getattr(self.platform.api, "is_current_stream_capturing", None)
        if capturing is not None and capturing():
            raise RuntimeError("capturing a FusedComm(cuda_graph=False) call: its replays would reuse the "
                               "parity and flag base of the capture; create it with cuda_graph=True")
        parity, base = self._seq & 1, wrap_i32(self._signals)
        self._seq += 1
        self._signals += signals
        return dict(call_state_ptr=self.call_state, host_parity=parity, host_base=base, DEVICE_EPOCH=False)

    def row_range(self, num_tokens: int) -> Tuple[int, int]:
        return row_range(num_tokens, self.world_size, self.rank)

    def launch_shape(self, num_tokens: int) -> Tuple[int, int]:
        """(channels, programs) of a call with `num_tokens`; the same on every rank."""
        chunk = (num_tokens + self.world_size - 1) // self.world_size
        nchan = max(1, min(self.nchannels, chunk))
        per_chan = max(1, min(self.max_programs // nchan, triton.cdiv(chunk, nchan)))
        return nchan, nchan * per_chan

    def errors(self) -> int:
        """Wait timeouts so far (syncs the device)."""
        return int(self.err.item())

    def check_errors(self) -> None:
        """Raise TimeoutError if any wait on this rank has timed out (syncs the device)."""
        n = self.errors()
        if n:
            raise TimeoutError(f"rank {self.rank}: {n} wait timeout(s) in fused op")

    def ensure_warmed(self, key, kernel, grid, *args, prepare=None, **kwargs) -> None:
        """Coordinate cold JIT compilation across the group once per specialization key.

        Hot calls hit ``key in self._warmed`` with no host sync or collective.
        """
        if key in self._warmed:
            return
        capturing = getattr(self.platform.api, "is_current_stream_capturing", None)
        if capturing is not None and capturing():
            raise RuntimeError("warm up the fused op eagerly before stream capture")
        if prepare is not None:
            prepare()
        compiled = kernel.warmup(*args, grid=grid, **kwargs)
        _ = compiled.run
        dist.barrier(group=self.group)
        self._warmed.add(key)

    def launch(self, key, kernel, grid, *args, prepare=None, check_errors: Optional[bool] = None, **kwargs):
        """Warm up once per specialization key, launch asynchronously, and optionally check timeouts."""
        if key not in self._warmed:
            self.ensure_warmed(key, kernel, grid, *args, prepare=prepare, **kwargs)
        result = kernel[grid](*args, **kwargs)
        if self.check_errors_on_call if check_errors is None else check_errors:
            self.check_errors()
        return result

    def launch_args(self) -> dict:
        """Constexpr callbacks of every kernel: the collective, the peer access and the flag ops."""
        return dict(TWO_SHOT=self.mode == "twoshot", PEER_PTR=peer_ptr, **self.platform.kernel_args())

    def extern_libs(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """`extern_libs` of every launch: the FlagCX device bitcode, plus `extra`."""
        libs = {FLAGCX_LIB: self.bitcode_path}
        if extra:
            libs.update(extra)
        return libs

    def close(self) -> None:
        """Release the workspace and the FlagCX communicator. Collective on the group."""
        if self.closed:
            return
        self.closed = True
        self.platform.api.synchronize(self.device)
        self._release(sync=True)

    def _release(self, sync: bool) -> None:
        lib = self.lib
        self.buf = self.flags = self.peer_addrs = None
        if lib is None:
            return
        if self.dev_mem is not None:
            dev_mem, self.dev_mem = self.dev_mem, None
            if sync:
                dist.barrier(group=self.group)
                lib.flagcxDevMemDestroy(self.comm, dev_mem)
            else:
                lib.flagcxDevMemFreeDevicePtr(dev_mem)
        if self.win is not None and sync:
            lib.flagcxCommWindowDeregister(self.comm, self.win)
        self.win = None
        # CommDestroy talks to the peers and closes what is left of their imports of the
        # workspace: after a failed creation they may not have a communicator
        if self.comm is not None and sync:
            lib.flagcxCommDestroy(self.comm)
            self.comm = None
        # last: the workspace outlives every mapping of it
        if self._buf_ptr is not None:
            lib.flagcxMemFree(self._buf_ptr)
            self._buf_ptr = None
        self.dev_mem_dptr = self.base_addr = 0

    def __enter__(self) -> "FusedComm":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
