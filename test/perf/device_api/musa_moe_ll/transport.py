# Copyright (c) 2026 BAAI. All rights reserved.

import ctypes as ct
import os

import torch
import torch.distributed as dist
import torch_musa  # noqa: F401
import triton
import triton.language as tl

HIDDEN = int(os.environ.get("FLAGCX_MOE_LL_HIDDEN", 6144))
NUM_EXPERTS = int(os.environ.get("FLAGCX_MOE_LL_EXPERTS", 256))
SCALE_COUNT = HIDDEN // 128
RANKS = int(os.environ.get("WORLD_SIZE", 16))
TOP = 8
EXPERTS_PER_RANK = NUM_EXPERTS // RANKS
assert 0 < HIDDEN <= 8192 and HIDDEN % 512 == 0
assert RANKS == 16 and NUM_EXPERTS >= RANKS and NUM_EXPERTS % RANKS == 0
SCALE_OFF = 128
DATA_OFF = SCALE_OFF + ((SCALE_COUNT * 4 + 127) // 128) * 128
DISPATCH_BYTES = DATA_OFF + HIDDEN
RESPONSE_OFF = 128
RESPONSE_BYTES = RESPONSE_OFF + 2 * HIDDEN
TILE = 512


K_HIDDEN = tl.constexpr(HIDDEN)
K_SCALE_COUNT = tl.constexpr(SCALE_COUNT)
K_TOP = tl.constexpr(TOP)
K_EXPERTS_PER_RANK = tl.constexpr(EXPERTS_PER_RANK)
K_SCALE_OFF = tl.constexpr(SCALE_OFF)
K_DATA_OFF = tl.constexpr(DATA_OFF)
K_DISPATCH_BYTES = tl.constexpr(DISPATCH_BYTES)
K_RESPONSE_OFF = tl.constexpr(RESPONSE_OFF)
K_RESPONSE_BYTES = tl.constexpr(RESPONSE_BYTES)
K_TILE = tl.constexpr(TILE)
K_COUNT_OFFSET = tl.constexpr(112)
HEADER = 128
LOCAL_RANKS = 8
MAX_LOCAL_ROWS = 16


@triton.jit
def _packet_return_index(
    physical, peer, row_ids, Slots, Counts, Index, S: tl.constexpr, B: tl.constexpr
):
    owned = (physical >= 0) & (physical // K_EXPERTS_PER_RANK == peer)
    active = tl.sum(owned.to(tl.int32), axis=1) > 0
    packed = tl.cumsum(active.to(tl.int32), axis=0) - 1
    tl.store(Slots + peer * S + row_ids, tl.where(active, packed, -1), row_ids < S)
    tl.store(Counts + peer, tl.sum(active.to(tl.int32), axis=0))
    flat = tl.reshape(owned, (B * K_TOP,))
    ordinal = tl.cumsum(flat.to(tl.int32), axis=0) - 1
    i = tl.arange(0, B * K_TOP)
    invalid = tl.reshape(physical < 0, (B * K_TOP,))
    tl.store(
        Index + i,
        tl.where(flat, peer * S * K_TOP + ordinal, -1),
        (i < S * K_TOP) & (flat | ((peer == 0) & invalid)),
    )


@triton.jit
def _route_pack_node(
    X,
    Scale,
    Ids,
    Weight,
    Placement,
    Slots,
    Counts,
    Index,
    Tx,
    Wire,
    RemoteIndex,
    S: tl.constexpr,
    B: tl.constexpr,
    NODE: tl.constexpr,
    FIRST: tl.constexpr = 0,
):
    lane = tl.program_id(0) + FIRST
    token = tl.program_id(1)
    tile = tl.program_id(2)
    rows = tl.arange(0, B)
    slots = tl.arange(0, K_TOP)
    logical = tl.load(
        Ids + rows[:, None] * K_TOP + slots[None, :], rows[:, None] < S, -1
    )
    physical = tl.load(Placement + logical, logical >= 0, -1)
    peer = NODE * 8 + lane
    owner = physical // K_EXPERTS_PER_RANK
    keep = (physical >= 0) & tl.where(lane < 8, owner == peer, owner // 8 != NODE)
    masks = tl.sum(tl.where(keep, 1 << slots[None, :], 0), axis=1)
    used = masks != 0
    count = tl.sum(used.to(tl.int32), axis=0)
    pos = tl.sum((used & (rows < token)).to(tl.int32), axis=0)
    bits = tl.sum(tl.where(rows == token, masks, 0), axis=0)
    if (tile == 0) & (token == 0):
        if lane < 8:
            _packet_return_index(
                logical, physical, peer, rows, Slots, Counts, Index, S, B
            )
            other = (1 - NODE) * 8 + lane
            _packet_return_index(
                logical, physical, other, rows, Slots, Counts, Index, S, B
            )
            count_ptr = (Tx + peer * S * K_DISPATCH_BYTES + K_COUNT_OFFSET).to(
                tl.pointer_type(tl.int32)
            )
            tl.store(count_ptr, count)
        else:
            h = tl.arange(0, 32)
            tl.store(Wire.to(tl.pointer_type(tl.int32)) + h, tl.where(h == 0, count, 0))
            flat = tl.reshape(keep, (B * K_TOP,))
            order = tl.cumsum(flat.to(tl.int32), axis=0) - 1
            i = tl.arange(0, B * K_TOP)
            tl.store(RemoteIndex + i, tl.where(flat, order, -1), i < S * K_TOP)
    if bits != 0:
        record = tl.where(
            lane < 8,
            Tx + (peer * S + pos) * K_DISPATCH_BYTES,
            Wire + 128 + pos * K_DISPATCH_BYTES,
        )
        if tile == 0:
            meta = record.to(tl.pointer_type(tl.int32))
            tl.store(meta, token)
            tl.store(meta + 1, bits)
            ids = tl.load(Ids + token * K_TOP + slots)
            eid = tl.load(Placement + ids, ids >= 0, -1)
            tl.store(meta + 2 + slots, eid)
            tl.store(meta + 10 + slots, ids)
            tl.store(
                (record + 72).to(tl.pointer_type(tl.float32)) + slots,
                tl.load(Weight + token * K_TOP + slots),
            )
            group = tl.arange(0, 64)
            v = tl.load(Scale + token * K_SCALE_COUNT + group, group < K_SCALE_COUNT, 0)
            tl.store(
                (record + K_SCALE_OFF).to(tl.pointer_type(tl.float32)) + group,
                v,
                group < K_SCALE_COUNT,
            )
        col = tile * K_TILE + tl.arange(0, K_TILE)
        tl.store(record + K_DATA_OFF + col, tl.load(X + token * K_HIDDEN + col))


@triton.jit
def _example_expert(Rx, Slots, Tx, S: tl.constexpr, RANK: tl.constexpr):
    source = tl.program_id(0)
    i = tl.program_id(1)
    block = tl.program_id(2) * K_TILE
    loc = tl.load(Slots + source * S * K_TOP + i)
    if loc >= 0:
        record = Rx + (source * S + i // K_TOP) * K_DISPATCH_BYTES
        meta = record.to(tl.pointer_type(tl.int32))
        physical = tl.load(meta + 2 + i % K_TOP)
        logical = tl.load(meta + 10 + i % K_TOP)
        row = tl.load(meta)
        reply = Tx + (source * S * K_TOP + loc) * K_RESPONSE_BYTES
        reply_meta = reply.to(tl.pointer_type(tl.int32))
        if block == 0:
            tl.store(reply_meta, row)
            tl.store(reply_meta + 1, i % K_TOP + 1)
        col = block + tl.arange(0, K_TILE)
        code = tl.load(record + K_DATA_OFF + col)
        x = code.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale = tl.load(
            (record + K_SCALE_OFF).to(tl.pointer_type(tl.float32)) + col // 128
        )
        # Exercise FP8, per-group scales, and correct physical ownership independently
        # of checkpoint GEMM. A misrouted packet produces an unmistakable sentinel.
        value = tl.where(
            physical // K_EXPERTS_PER_RANK == RANK,
            x * scale + (logical % 17) - 8,
            -1024.0,
        )
        out = (reply + K_RESPONSE_OFF).to(tl.pointer_type(tl.bfloat16))
        tl.store(out + col, value.to(tl.bfloat16))


@triton.jit
def _combine(
    Index,
    Probability,
    Out,
    PeerBases,
    RemotePayload,
    RemoteIndex,
    CAPACITY: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * K_TILE + tl.arange(0, K_TILE)
    acc = tl.full((K_TILE,), 0, tl.float32)
    for slot in tl.static_range(K_TOP):
        route = row * K_TOP + slot
        index = tl.load(Index + route)
        remote = tl.load(RemoteIndex + route)
        peer = index // CAPACITY
        local_base = tl.load(PeerBases + peer, (index >= 0) & (remote < 0), 0)
        local_payload = (
            local_base + (index % CAPACITY) * K_RESPONSE_BYTES + K_RESPONSE_OFF
        ).to(tl.pointer_type(tl.bfloat16))
        remote_payload = (
            RemotePayload.to(tl.pointer_type(tl.bfloat16)) + remote * K_HIDDEN
        )
        payload = tl.where(remote >= 0, remote_payload, local_payload)
        value = tl.load(payload + col, index >= 0, 0).to(tl.float32)
        acc = acc + value * tl.load(Probability + route)
    tl.store(Out + row * K_HIDDEN + col, acc.to(tl.bfloat16))


def _bind(lib, name, result, *args):
    func = getattr(lib, name)
    func.restype = result
    func.argtypes = args


class FlagCX:
    def __init__(self, so, rank, local_rank, stream):
        self.lib = ct.CDLL(str(so))
        ptr, integer = ct.c_void_p, ct.c_int
        _bind(self.lib, "ep_prepare", integer, integer, ct.POINTER(ptr))
        _bind(self.lib, "ep_id", integer, ptr, ct.c_size_t)
        _bind(self.lib, "ep_connect", integer, ptr, integer, integer, ptr, ct.c_size_t)
        _bind(self.lib, "ep_error", ct.c_char_p, integer)
        _bind(self.lib, "ep_close", None, ptr)
        _bind(self.lib, "ep_comm", ptr, ptr)
        self.rank = rank
        self.stream = stream
        self.ep = ptr()
        self.call("ep_prepare", local_rank, ct.byref(self.ep))
        try:
            uid = ct.create_string_buffer(256)
            if rank == 0:
                self.call("ep_id", uid, len(uid))
            dist.broadcast(torch.frombuffer(uid, dtype=torch.uint8), 0)
            self.call("ep_connect", self.ep, RANKS, rank, uid, len(uid))
        except BaseException:
            self.lib.ep_close(self.ep)
            raise

    def call(self, method, *args):
        status = getattr(self.lib, method)(*args)
        if status:
            raise RuntimeError(f"{method}: {self.lib.ep_error(status).decode()}")

    def close(self):
        self.stream.synchronize()
        self.lib.ep_close(self.ep)


class Workspace:
    # Each rank's device views and arena remain valid until its captured graphs
    # and communication on the owning stream have finished.
    def __init__(self, comm, rows, device, device_lib):
        if not 1 <= rows <= MAX_LOCAL_ROWS:
            raise ValueError("expected 1 to 16 physical rows per rank")
        self.comm = comm
        self.rows = rows
        self.reply_capacity = rows * TOP
        dispatch_region = RANKS * rows * DISPATCH_BYTES
        reply_region = RANKS * self.reply_capacity * RESPONSE_BYTES
        self.forward_receive_offset = dispatch_region
        self.reply_offset = 2 * dispatch_region
        self.reply_wire = self.reply_offset + reply_region
        reply_packet = HEADER + LOCAL_RANKS * self.reply_capacity * RESPONSE_BYTES
        self.dispatch_wire = self.reply_wire + 2 * reply_packet
        dispatch_packet = HEADER + LOCAL_RANKS * rows * DISPATCH_BYTES
        self.arena = torch.empty(
            self.dispatch_wire + 2 * dispatch_packet, dtype=torch.uint8, device=device
        )
        self.forward = self.arena[:dispatch_region]
        self.received = self.arena[dispatch_region : self.reply_offset]
        self.replies = self.arena[self.reply_offset : self.reply_wire]
        self.wire_tx = self.arena[self.dispatch_wire :]
        self.wire_reply = self.arena[self.reply_wire + reply_packet + HEADER :]
        self.dispatch_slots = torch.empty(
            (RANKS, rows), dtype=torch.int32, device=device
        )
        self.index = torch.empty((rows, TOP), dtype=torch.int32, device=device)
        self.remote_index = torch.empty_like(self.index)
        self.dispatch_counts = torch.empty(RANKS, dtype=torch.int32, device=device)
        self.dispatch_limits = torch.empty_like(self.dispatch_counts)
        self.reply_counts = torch.empty_like(self.dispatch_counts)
        self.reply_slots = torch.empty(
            (RANKS, self.reply_capacity), dtype=torch.int32, device=device
        )
        self.reply_offsets = torch.empty_like(self.reply_slots)
        self.peer_bases = torch.empty(RANKS, dtype=torch.int64, device=device)
        self.output = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
        self.lib = ct.CDLL(str(device_lib))
        ptr, size, integer = ct.c_void_p, ct.c_size_t, ct.c_int
        for name, args in {
            "ep_ll_open": (ptr, ptr, size, ct.POINTER(ptr)),
            "ep_ll_close": (ptr,),
            "ep_reply_bases": (ptr, size, size, integer, integer, ptr, ptr),
            "ep_submit_unique": (ptr, size, size, integer, ptr),
            "ep_dispatch_producer_plan": (
                ptr,
                ptr,
                size,
                size,
                size,
                size,
                integer,
                ptr,
                ptr,
                size,
                size,
                size,
                ptr,
                integer,
                ptr,
            ),
            "ep_send_owner_returns": (ptr, ptr, ptr, size, size, size, integer, ptr),
        }.items():
            _bind(self.lib, name, integer, *args)
        _bind(self.lib, "ep_ll_error", ct.c_char_p)
        self.handle = ptr()
        self.stream_ptr = ptr(comm.stream.musa_stream)
        status = self.lib.ep_ll_open(
            comm.lib.ep_comm(comm.ep),
            self.arena.data_ptr(),
            self.arena.numel(),
            ct.byref(self.handle),
        )
        self._check("ep_ll_open", status)
        try:
            self._call(
                "ep_reply_bases",
                self.reply_offset,
                RESPONSE_BYTES,
                self.reply_capacity,
                comm.rank,
                self.peer_bases.data_ptr(),
                self.stream_ptr,
            )
            owners = [bool(address) for address in self.peer_bases.cpu().tolist()]
            assert owners == [
                rank // LOCAL_RANKS == comm.rank // LOCAL_RANKS for rank in range(RANKS)
            ]
        except BaseException:
            self.close()
            raise

    def _check(self, name, status):
        if status:
            raise RuntimeError(f"{name}: {self.lib.ep_ll_error().decode()}")

    def _call(self, name, *args):
        self._check(name, getattr(self.lib, name)(self.handle, *args))

    def dispatch(self, encoded, scales, ids, weights, placement):
        rows = self.rows
        args = (
            encoded,
            scales,
            ids,
            weights,
            placement,
            self.dispatch_slots,
            self.dispatch_counts,
            self.index,
            self.forward,
            self.wire_tx,
            self.remote_index,
            rows,
            triton.next_power_of_2(rows),
            self.comm.rank // LOCAL_RANKS,
        )
        _route_pack_node[(1, rows, HIDDEN // TILE)](*args, LOCAL_RANKS, num_warps=4)
        self._call(
            "ep_submit_unique",
            self.dispatch_wire,
            DISPATCH_BYTES,
            rows,
            self.stream_ptr,
        )
        _route_pack_node[(LOCAL_RANKS, rows, HIDDEN // TILE)](*args, num_warps=4)
        self._call(
            "ep_dispatch_producer_plan",
            self.dispatch_limits.data_ptr(),
            0,
            self.forward_receive_offset,
            self.dispatch_wire,
            DISPATCH_BYTES,
            rows,
            self.reply_slots.data_ptr(),
            self.reply_counts.data_ptr(),
            self.reply_offset,
            self.reply_wire,
            RESPONSE_BYTES,
            self.reply_offsets.data_ptr(),
            EXPERTS_PER_RANK,
            self.stream_ptr,
        )
        return self.received, self.reply_slots

    def combine(self, weights):
        self._call(
            "ep_send_owner_returns",
            self.reply_counts.data_ptr(),
            self.reply_offsets.data_ptr(),
            self.reply_offset,
            self.reply_wire,
            RESPONSE_BYTES,
            self.reply_capacity,
            self.stream_ptr,
        )
        _combine[(self.rows, HIDDEN // TILE)](
            self.index,
            weights,
            self.output,
            self.peer_bases,
            self.wire_reply,
            self.remote_index,
            self.reply_capacity,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return self.output

    def example_expert(self):
        _example_expert[(RANKS, self.rows * TOP, HIDDEN // TILE)](
            self.received,
            self.reply_slots,
            self.replies,
            self.rows,
            self.comm.rank,
            num_warps=4,
            enable_fp_fusion=False,
        )

    def close(self):
        self.comm.stream.synchronize()
        dist.barrier()
        self._call("ep_ll_close")
        dist.barrier()
