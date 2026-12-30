# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-operator slots and launch state. The application owns the TLE world."""

import os

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from .platform import Platform, detect_platform


@triton.jit
def _check_mappings(ctx: tl.constexpr, failed, last_byte, WORLD: tl.constexpr, ALIGN: tl.constexpr):
    for peer in range(WORLD):
        start = tle.remote(ctx, shard_id=peer, space="device", dtype=tl.int8, offset=0).to(tl.int64)
        end = tle.remote(ctx, shard_id=peer, space="device", dtype=tl.int8, offset=last_byte).to(tl.int64)
        if (start == 0) | (start % ALIGN != 0) | (end != start + last_byte):
            tl.store(failed, 1)


class _RingWorkspace:
    def __init__(self, slot_bytes, *, platform, rings, nchannels, mode, max_spin, check_errors,
                 device=None, parities=2, alignment=16, cuda_graph=False):
        self.platform = platform if isinstance(platform, Platform) else detect_platform(platform)
        if not self.platform.ring_supported:
            raise NotImplementedError(f"{self.platform.name}: unvalidated ring synchronization")
        self.mode = mode or os.environ.get("RS_NORM_AG_MODE", self.platform.default_mode)
        if self.mode not in ("ring", "twoshot"):
            raise ValueError(f"invalid collective mode: {self.mode}")
        self.world_size, self.rank = dist.get_world_size(), dist.get_rank()
        world = self.world_size
        if world < 2 or world != int(os.environ.get("LOCAL_WORLD_SIZE", world)):
            raise ValueError("requires a single-node TLE world with at least two ranks")
        api = self.platform.api
        self.device = torch.device(self.platform.device_type, api.current_device())
        if device is not None and torch.device(device) != self.device:
            raise ValueError(f"expected the TLE rank's current device {self.device}, got {device}")
        self.max_programs = api.get_device_properties(self.device).multi_processor_count
        self.nchannels = max(1, min(nchannels, self.max_programs))
        if rings is None:
            rings, _ = self.platform.default_rings(world)
        self.rings = [list(r) for r in rings]
        if not self.rings or any(sorted(r) != list(range(world)) for r in self.rings):
            raise ValueError("each ring must be a permutation of all ranks")
        order = [self.rings[c % len(self.rings)] for c in range(self.nchannels)]
        self.order = torch.tensor(order, dtype=torch.int32, device=self.device)
        self.pos = torch.tensor([r.index(self.rank) for r in order], dtype=torch.int32, device=self.device)
        self.parities = parities
        self.parity_bytes = triton.cdiv((2 * world - 2) * slot_bytes, 512) * 512
        self.data_bytes = parities * self.parity_bytes
        self.flag_off = self.data_bytes // 4
        flags_per_pid = world - 1 if self.mode == "twoshot" else 1
        total = self.data_bytes + self.max_programs * flags_per_pid * 4
        desc = torch.tensor([self.max_programs, self.nchannels, slot_bytes, parities, flags_per_pid,
                             int(self.mode == "ring"), alignment], dtype=torch.int64, device=self.device)
        others = [torch.empty_like(desc) for _ in range(world)]
        dist.all_gather(others, desc)
        if any(not torch.equal(other, desc) for other in others):
            raise ValueError("ranks disagree on ring workspace layout")

        pool = tle.get_mem_pool()
        if pool is None:
            raise RuntimeError("FlagTree TLE could not create its FlagCX memory pool")
        with api.use_mem_pool(pool):
            self.buf = torch.zeros(total, dtype=torch.uint8, device=self.device)
        self.flags = self.buf[self.data_bytes:].view(torch.int32)
        api.synchronize(self.device)
        self.dist_ctx = tle.create_dist_tensor(self.buf)
        self.err = torch.zeros(1, dtype=torch.int32, device=self.device)
        _check_mappings[(1,)](self.dist_ctx, self.err, total - 1, WORLD=world, ALIGN=alignment)
        dist.all_reduce(self.err)
        if self.err.item():
            raise RuntimeError(f"unmapped or misaligned TLE ring workspace (alignment={alignment})")
        self.max_spin = max_spin
        self.cuda_graph = cuda_graph
        self.check_errors_on_call = check_errors
        self._warmed = set()
        self._seq = self._signals = 0
        self.call_state = torch.zeros(4, dtype=torch.int32, device=self.device)

    def call_args(self, signals, parity=True):
        if parity and self.parities < 2:
            raise ValueError("this workspace only has one slot set")
        if self.cuda_graph:
            return dict(call_state_ptr=self.call_state, host_parity=0, host_base=0, DEVICE_EPOCH=True)
        if self.platform.api.is_current_stream_capturing():
            raise RuntimeError("host ring epochs cannot be captured")
        base = (self._signals + 2**31) % 2**32 - 2**31
        index = self._seq & 1
        self._seq += 1
        self._signals += signals
        return dict(call_state_ptr=self.call_state, host_parity=index, host_base=base, DEVICE_EPOCH=False)

    def row_range(self, num_tokens):
        chunk = triton.cdiv(num_tokens, self.world_size)
        return min(num_tokens, self.rank * chunk), min(num_tokens, (self.rank + 1) * chunk)

    def launch_shape(self, num_tokens):
        chunk = triton.cdiv(num_tokens, self.world_size)
        nchan = max(1, min(self.nchannels, chunk))
        per_chan = max(1, min(self.max_programs // nchan, triton.cdiv(chunk, nchan)))
        return nchan, nchan * per_chan

    def errors(self):
        return int(self.err.item())

    def check_errors(self):
        n = self.errors()
        if n:
            raise TimeoutError(f"rank {self.rank}: {n} wait timeout(s) in fused op")

    def launch(self, key, kernel, grid, *args, check_errors=None, **kwargs):
        if key not in self._warmed:
            if self.platform.api.is_current_stream_capturing():
                raise RuntimeError("warm up the fused op eagerly before stream capture")
            compiled = kernel.warmup(*args, grid=grid, **kwargs)
            _ = compiled.run
            dist.barrier()
            self._warmed.add(key)
        result = kernel[grid](*args, **kwargs)
        if self.check_errors_on_call if check_errors is None else check_errors:
            self.check_errors()
        return result
