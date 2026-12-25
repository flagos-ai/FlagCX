# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host runtime policy per platform, shared by the fused ops.

Ported from FlagTree ``python/tutorials/tle/10-intra-node-rs-norm-ag.py``. A
platform holds what is still platform specific once FlagCX owns the workspace
and the peer mapping: the default collective mode, FP8 support, the ring orders
of the topology, the warp count per program and the launch environment of a
kernel.
"""

import os
from pathlib import Path
from typing import List, Sequence

import torch
import triton

from ._device_ops import _recv_load, _remote_store, _signal, _wait

__all__ = ["Platform", "PpuPlatform", "HcuPlatform", "detect_platform", "ppu810e_rings", "phys_ids"]


def ppu810e_rings(phys_ids: Sequence[int]) -> List[List[int]]:
    """pccl's 810E rings restricted to the PPUs of the group (rank i = phys_ids[i]).
    Keeps the rings whose every hop is still an ICN link; returns rank-space rings."""
    import yaml

    path = Path(__file__).resolve().parent / "config" / "topology" / "ppu810e.yml"
    with path.open(encoding="utf-8") as f:
        topology = yaml.safe_load(f)
    neighbors = topology["icn_neighbors"]
    where = {d: i for i, d in enumerate(phys_ids)}
    rings, fallback = [], []
    for full in topology["rings"]:
        r = [d for d in full if d in where]
        ok = all(r[(i + 1) % len(r)] in neighbors[r[i]] for i in range(len(r)))
        (rings if ok else fallback).append([where[d] for d in r])
    return rings or fallback


def phys_ids(world: int) -> List[int]:
    """Physical device IDs of the first `world` ranks, from CUDA_VISIBLE_DEVICES."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    return [int(d) for d in vis.split(",")][:world] if vis else list(range(world))


class _EnvScopedKernel:
    """kernel[grid](...) with one env var set while it launches (and compiles), restored after.
    The env var, unlike triton.knobs, enters the disk cache key, so a binary built without
    the setting is never reused."""

    def __init__(self, fn, key, value):
        self.fn, self.key, self.value = fn, key, value

    def __getitem__(self, grid):
        launch = self.fn[grid]

        def run(*args, **kwargs):
            old = os.environ.get(self.key)
            os.environ[self.key] = self.value
            try:
                return launch(*args, **kwargs)
            finally:
                if old is None:
                    del os.environ[self.key]
                else:
                    os.environ[self.key] = old

        return run


class Platform:
    """Host runtime policy and device callbacks. The CUDA defaults are the NVIDIA path."""

    name = "cuda"
    default_mode = "twoshot"
    device_type = "cuda"
    ipc_supported = True
    fp8_supported = False

    @property
    def api(self):
        return getattr(torch, self.device_type)

    def default_rings(self, world):
        return [list(range(world))], "identity"

    def num_warps(self, block):
        return min(16, max(4, block // 256))

    def kernel(self, fn):
        return fn

    def kernel_args(self):
        """Constexpr callbacks of a launch that no platform overrides yet."""
        return dict(RECV_LOAD=_recv_load, REMOTE_STORE=_remote_store, SIGNAL=_signal, WAIT=_wait)


class PpuPlatform(Platform):
    name = "ppu"
    default_mode = "ring"

    def default_rings(self, world):
        if "810E" in self.api.get_device_name():
            return ppu810e_rings(phys_ids(world)), "ppu810e"
        return super().default_rings(world)

    def bulk_bitcode(self, device, mode="auto"):
        """Path of FlagCX's PPU warp bulk bitcode (``libflagcx_ppu_bulk.bc``), on an 810E.

        mode "0": None, ordinary vector I/O. "1": the bitcode, and an error off an 810E or
        when it is not built. "auto" (default): the bitcode when it is built, else None.
        """
        from .comm import ppu_bulk_bitcode_path

        if mode not in ("auto", "0", "1"):
            raise ValueError(f"PPU bulk mode must be auto, 0 or 1, got {mode!r}")
        if mode == "0":
            return None
        if "810E" not in self.api.get_device_name(device):
            if mode == "1":
                raise RuntimeError("PPU bulk requires an 810E target")
            return None
        try:
            return ppu_bulk_bitcode_path()
        except FileNotFoundError:
            if mode == "1":
                raise
            return None


class HcuPlatform(Platform):
    name, device_type = "hcu", "hip"
    default_mode = "ring"
    fp8_supported = True

    def num_warps(self, block):
        # BW1101 uses 64 lanes per wave: four waves give 256 threads per program.
        return 4

    def kernel(self, fn):
        # Buffer ops break these kernels on the AMD backend
        return _EnvScopedKernel(fn, "AMDGCN_USE_BUFFER_OPS", "0")


class MetaxPlatform(Platform):
    name = "metax"
    default_mode = "ring"
    ipc_supported = False  # Native host IPC ABI has not been validated.


class KunlunPlatform(Platform):
    name = "xpu"
    default_mode = "ring"
    # XPU3's default CreateGM2LM pass rejects our release/sys atomic_xchg.
    ipc_supported = False


class MthreadsPlatform(Platform):
    name, device_type = "mthreads", "musa"
    default_mode = "ring"
    ipc_supported = False  # Native host IPC ABI has not been validated.


_PLATFORMS = {cls.name: cls for cls in (Platform, PpuPlatform, HcuPlatform, MetaxPlatform, KunlunPlatform,
                                        MthreadsPlatform)}


def detect_platform(name="auto"):
    if name == "auto":
        try:
            from triton._flagtree_backend import FLAGTREE_BACKEND
        except ImportError:
            FLAGTREE_BACKEND = None
        name = FLAGTREE_BACKEND or ""
        if not name:
            target = triton.runtime.driver.active.get_current_target().backend
            if target == "cuda" and "PPU" in torch.cuda.get_device_name().upper():
                name = "ppu"
            else:
                name = target
        name = {"hip": "hcu", "amd": "hcu", "maca": "metax", "musa": "mthreads", "nvidia": "cuda"}.get(name, name)
    if name not in _PLATFORMS:
        raise ValueError(f"unknown platform {name!r}; choose the platform from {tuple(_PLATFORMS)}")
    return _PLATFORMS[name]()
