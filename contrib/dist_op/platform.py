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
import shlex
import sys
import textwrap
from pathlib import Path
from typing import List, Sequence

import torch
import triton

from ._device_ops import _recv_load, _remote_store, _signal, _wait

__all__ = ["Platform", "PpuPlatform", "HcuPlatform", "detect_platform", "ppu810e_rings",
           "ppu810e_8gpu_rings", "phys_ids"]


def _load_ppu810e_topology():
    import yaml

    path = Path(__file__).resolve().parent / "config" / "topology" / "ppu810e.yml"
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def ppu810e_rings(phys_ids: Sequence[int]) -> List[List[int]]:
    """pccl's 810E rings restricted to the PPUs of the group (rank i = phys_ids[i]).
    Keeps the rings whose every hop is still an ICN link; returns rank-space rings."""
    topology = _load_ppu810e_topology()
    neighbors = topology["icn_neighbors"]
    where = {d: i for i, d in enumerate(phys_ids)}
    rings, fallback = [], []
    for full in topology["rings"]:
        r = [d for d in full if d in where]
        ok = all(r[(i + 1) % len(r)] in neighbors[r[i]] for i in range(len(r)))
        (rings if ok else fallback).append([where[d] for d in r])
    return rings or fallback


def ppu810e_8gpu_rings(phys_ids: Sequence[int]) -> List[List[int]]:
    """Interleaved 6-ring schedule for the front 8 PPUs (0..7), mapped to rank space."""
    topology = _load_ppu810e_topology()
    phys = list(phys_ids)
    if set(phys) != set(range(8)):
        raise ValueError(f"ppu810e_8gpu_rings expects physical PPUs 0..7, got {phys}")
    where = {d: i for i, d in enumerate(phys)}
    return [[where[d] for d in r] for r in topology["rings_8gpu"]]


def phys_ids(world: int) -> List[int]:
    """Physical device IDs of the first `world` ranks, from CUDA_VISIBLE_DEVICES."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    return [int(d) for d in vis.split(",")][:world] if vis else list(range(world))


# The PPU Triton pipeline hands its module to ppu-llc as typed-pointer text. A warp bulk
# intrinsic takes a <4 x i32> pointer; after that conversion its `ptr addrspace(1)` operand
# reads `i8 addrspace(1)*` and ppu-llc stops with "Intrinsic has incorrect argument type".
# This script restores the element type on the lines that name a bulk intrinsic.
_PPU_BULK_IR_FIX = textwrap.dedent(r'''
    import re, sys
    p = sys.argv[1]
    s = open(p).read()
    NAME = re.compile(r"@llvm\.ppu\.[\w.]*bulk[\w.]*?(b32x4|v4i32|b32x2|v2i32)[\w.]*\(")
    P8 = "i8 addrspace(1)*"
    out, n = [], 0
    for line in s.split("\n"):
        m = NAME.search(line)
        if P8 in line and m:
            P = "<%s x i32> addrspace(1)*" % ("4" if m.group(1) in ("b32x4", "v4i32") else "2")
            if line.lstrip().startswith("declare"):
                line = line.replace(P8, P)
            else:
                ind = line[: len(line) - len(line.lstrip())]
                for v in re.findall(re.escape(P8) + r" (%[\w.]+)", line):
                    c = "%%bulkc%d" % n
                    n += 1
                    out.append("%s%s = bitcast %s %s to %s" % (ind, c, P8, v, P))
                    line = line.replace("%s %s" % (P8, v), "%s %s" % (P, c), 1)
        out.append(line)
    open(p, "w").write("\n".join(out))
    ''')


def _install_ppu_bulk_ir_fix() -> None:
    """Wrap the PPU backend's irformatter so its output gets the bulk pointer types back.
    Only lines calling or declaring bulk intrinsics change. Stays for the life of the
    process, like the tutorial's own workaround."""
    import triton.backends.ppu.compiler as ppu_compiler

    if getattr(ppu_compiler.get_irformatter, "_flagcx_bulk_fix", False):
        return

    real = shlex.quote(str(ppu_compiler.get_irformatter()))
    d = os.path.abspath(os.path.expanduser(
        os.environ.get("FLAGCX_PPU_BULK_FIX_DIR") or "~/.cache/flagcx/ppu_bulk_ir_fix"))
    os.makedirs(d, exist_ok=True)
    fix = os.path.join(d, "bulk_ir_fix.py")
    wrap = os.path.join(d, f"irformatter_bulk_{os.getpid()}.sh")
    with open(fix + f".{os.getpid()}", "w") as f:
        f.write(_PPU_BULK_IR_FIX)
    os.replace(fix + f".{os.getpid()}", fix)
    with open(wrap, "w") as f:
        f.write(
            "#!/usr/bin/env bash\n"
            f'{real} "$@" || exit $?\n'
            'out=""; prev=""\n'
            'for a in "$@"; do [ "$prev" = "-o" ] && out="$a"; prev="$a"; done\n'
            f'exec {shlex.quote(sys.executable)} {shlex.quote(fix)} "$out"\n'
        )
    os.chmod(wrap, 0o755)

    def get_irformatter():
        return shlex.quote(wrap)

    get_irformatter._flagcx_bulk_fix = True
    ppu_compiler.get_irformatter = get_irformatter


class _EnvScopedKernel:
    """kernel[grid](...) with one env var set while it launches (and compiles), restored after.
    The env var, unlike triton.knobs, enters the disk cache key, so a binary built without
    the setting is never reused."""

    def __init__(self, fn, key, value):
        self.fn, self.key, self.value = fn, key, value

    def __getitem__(self, grid):
        return self._scoped(self.fn[grid])

    def warmup(self, *args, **kwargs):
        return self._scoped(self.fn.warmup)(*args, **kwargs)

    def _scoped(self, launch):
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
    default_mode = "ring"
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
            path = ppu_bulk_bitcode_path()
        except FileNotFoundError:
            if mode == "1":
                raise
            return None
        _install_ppu_bulk_ir_fix()
        return path


class HcuPlatform(Platform):
    # torch.cuda is the device API of the DTK build too: there is no torch.hip
    name = "hcu"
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
