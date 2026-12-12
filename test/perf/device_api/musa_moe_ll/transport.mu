/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#include "device_api/flagcx_device.h"
#include "flagcx_device_api.h"
#include "flagcx_kernel.h"
#include "global_comm.h"
#include "musa_adaptor.h"

#include <musa_runtime.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr int kLocal = 8;
constexpr int kRanks = 2 * kLocal;
constexpr int kTop = 8;
constexpr int kMaxRows = 16;
constexpr int kThreads = 128;
constexpr int kCountOffset = 112;
constexpr int kHeaderBytes = 128;
constexpr unsigned kReturnSignal = 4 * kRanks + 2;
constexpr unsigned kDispatchSignal = 4 * kRanks + 3;
thread_local std::string error;

void check(flagcxResult_t result, const char *op) {
  if (result != flagcxSuccess) {
    throw std::runtime_error(std::string(op) + ": " +
                             flagcxGetErrorString(result));
  }
}

void check_musa(musaError_t result, const char *op) {
  if (result != musaSuccess) {
    throw std::runtime_error(std::string(op) + ": " +
                             musaGetErrorString(result));
  }
}

template <typename Work>
int protect(Work &&work) {
  try {
    work();
    return 0;
  } catch (const std::exception &e) {
    error = e.what();
    return 1;
  }
}

struct Window {
  flagcxComm_t comm = nullptr;
  flagcxDevComm_t dev = nullptr;
  flagcxWindow_t window{};
  flagcxDevMem_t mem = nullptr;
  uint8_t *arena = nullptr;
  size_t bytes = 0;
};

size_t checked_stride(const Window *obj, size_t send, size_t receive,
                      size_t width, int capacity) {
  if (!obj || capacity < 1 || width < kHeaderBytes || width % kHeaderBytes ||
      send % kHeaderBytes || receive % kHeaderBytes || send > obj->bytes ||
      receive > obj->bytes || width > (obj->bytes - send) / kRanks / capacity ||
      width > (obj->bytes - receive) / kRanks / capacity)
    throw std::runtime_error("Invalid registered packet extent");
  return width * static_cast<size_t>(capacity);
}

__device__ void wait_intra(flagcxDevComm comm, unsigned slot) {
  flagcxIntraBarrierSession<flagcxCoopBlock> barrier(
      flagcxCoopBlock{}, comm, flagcxTeamIntra(comm), slot);
  barrier.sync(flagcxDeviceMemoryOrderAcqRel);
}

__device__ const uint8_t *intra_pointer(flagcxDevComm comm, flagcxDevMem mem,
                                        const uint8_t *arena, size_t offset,
                                        int lane) {
  return lane == comm.getRank() % kLocal
             ? arena + offset
             : static_cast<const uint8_t *>(flagcxGetPeerPointer(
                   mem, offset, flagcxTeamIntra(comm), lane));
}

__global__ void reply_peer_bases(flagcxDevComm comm, flagcxDevMem mem,
                                 const uint8_t *arena, size_t offset,
                                 uint64_t *bases) {
  const int peer = threadIdx.x;
  if (peer >= kRanks)
    return;
  const bool local = peer / kLocal == comm.getRank() / kLocal;
  const uint8_t *ptr =
      local ? intra_pointer(comm, mem, arena, offset, peer % kLocal) : nullptr;
  bases[peer] = reinterpret_cast<uintptr_t>(ptr);
}

__device__ unsigned selected_slots(const uint8_t *record, int rank,
                                   int experts_per_rank) {
  const auto *physical = reinterpret_cast<const int *>(record) + 2;
  unsigned bits = 0;
  for (int j = 0; j < 8; ++j)
    if (physical[j] >= rank * experts_per_rank &&
        physical[j] < (rank + 1) * experts_per_rank)
      bits |= 1u << j;
  return bits;
}

__global__ void restore_unique_plan(flagcxDevComm comm, flagcxDevMem mem,
                                    uint8_t *arena, size_t tx, size_t rx,
                                    size_t wire, int *limits, size_t bytes,
                                    int cap, int *slots, int *counts,
                                    uint8_t *reply_tx, uint8_t *reply_wire,
                                    size_t reply_bytes, int *owner_offsets,
                                    int experts_per_rank) {
  const int rank = comm.getRank(), lane = blockIdx.y % kLocal;
  const bool remote = blockIdx.y >= kLocal;
  const int source = (rank / kLocal ^ static_cast<int>(remote)) * kLocal + lane;
  const int row = blockIdx.x;
  const size_t stride = bytes * cap;
  __shared__ const uint8_t *records;
  __shared__ int n, source_row, before, matches;
  __shared__ unsigned bits_by_row[kMaxRows], bits, node_bits;
  __shared__ int node_before;
  if (threadIdx.x == 0) {
    const uint8_t *packet = intra_pointer(
        comm, mem, arena, remote ? wire : tx + stride * rank, lane);
    int count =
        *reinterpret_cast<const int *>(packet + (remote ? 0 : kCountOffset));
    n = count >= 0 && count <= cap ? count : 0;
    records = packet + (remote ? kHeaderBytes : 0);
  }
  __syncthreads();
  const int i = threadIdx.x;
  if (i < cap) {
    const uint8_t *rec = records + i * bytes;
    bits_by_row[i] =
        i < n ? (remote ? selected_slots(rec, rank, experts_per_rank)
                        : reinterpret_cast<const unsigned *>(rec)[1] & 255u)
              : 0;
  }
  __syncthreads();
  if (i == 0) {
    int used = 0, total = 0, node_total = 0;
    node_before = 0;
    node_bits = 0;
    source_row = -1;
    before = 0;
    bits = 0;
    for (int j = 0; j < n; ++j) {
      unsigned mask = bits_by_row[j];
      unsigned group_mask =
          remote ? (reinterpret_cast<const unsigned *>(records + j * bytes)[1] &
                    255u)
                 : 0;
      if (mask && used == row) {
        node_before = node_total;
        node_bits = group_mask;
      }
      node_total += __popc(group_mask);
      if (mask) {
        if (used == row) {
          source_row = j;
          before = total;
          bits = mask;
        }
        ++used;
        total += __popc(mask);
      }
    }
    matches = used;
    if (!row) {
      limits[source] = used;
      counts[source] = total;
      *reinterpret_cast<int *>(reply_tx + source * cap * kTop * reply_bytes +
                               kCountOffset) = total;
      if (remote && lane == rank % kLocal) {
        int *header = reinterpret_cast<int *>(reply_wire);
        // This rail serves its paired token owner; all expert writers use its
        // packet.
        header[0] = node_total;
        for (int j = 1; j < kLocal; ++j)
          header[j] = 0;
      }
    }
  }
  __syncthreads();
  if (i < kTop)
    slots[(source * cap + row) * kTop + i] =
        bits & (1u << i) ? before + __popc(bits & ((1u << i) - 1)) : -1;
  if (remote && i < kTop && (bits & (1u << i))) {
    int compact = before + __popc(bits & ((1u << i) - 1));
    owner_offsets[source * cap * kTop + compact] =
        node_before + __popc(node_bits & ((1u << i) - 1));
  }
  if (source_row < 0)
    return;
  const uint4 *input =
      reinterpret_cast<const uint4 *>(records + source_row * bytes);
  uint4 *out =
      reinterpret_cast<uint4 *>(arena + rx + stride * source + row * bytes);
  for (size_t col = i; col < bytes / sizeof(uint4); col += blockDim.x) {
    uint4 v = input[col];
    if (col == 0)
      v.y = bits;
    if (!row && col == kCountOffset / sizeof(uint4))
      v.x = matches;
    out[col] = v;
  }
}

__global__ void submit_unique_packet(flagcxDevComm comm, flagcxDevMem mem,
                                     uint8_t *arena, size_t tx, size_t rx,
                                     size_t bytes, int capacity) {
  if (threadIdx.x == 0) {
    flagcxDevNet net(comm, 0);
    net.increaseSignalShadow(kDispatchSignal, 1);
    const int count = *reinterpret_cast<const int *>(arena + tx);
    const int rows = count >= 0 && count <= capacity ? count : 0;
    __threadfence_system();
    net.put(flagcxTeamWorld(comm), comm.getRank() ^ kLocal, mem, rx, mem, tx,
            kHeaderBytes + static_cast<size_t>(rows) * bytes,
            flagcxDevNet_SignalInc{kDispatchSignal}, flagcxDevNet_None{},
            flagcxCoopThread{});
  }
}

__global__ void finish_unique_packet(flagcxDevComm comm) {
  flagcxDevNet net(comm, 0);
  net.waitSignalMeetShadow(flagcxCoopBlock{}, kDispatchSignal);
  net.flush(flagcxCoopBlock{});
  wait_intra(comm, 0);
}

__global__ void scatter_replies_to_owners(flagcxDevComm comm, flagcxDevMem mem,
                                          uint8_t *arena, const int *counts,
                                          const int *offsets, size_t tx,
                                          size_t wire, size_t bytes, int cap) {
  const int lane = blockIdx.y, row = blockIdx.x;
  const int source = ((comm.getRank() / kLocal) ^ 1) * kLocal + lane;
  const int count = counts[source];
  if (count < 0 || count > cap || row >= count)
    return;
  const int dst = offsets[source * cap + row];
  if (dst < 0 || dst >= cap)
    return;
  const size_t width = bytes - kHeaderBytes;
  auto *peer =
      const_cast<uint8_t *>(intra_pointer(comm, mem, arena, wire, lane));
  auto *out = reinterpret_cast<uint4 *>(peer + kHeaderBytes + dst * width);
  auto *in = reinterpret_cast<const uint4 *>(
      arena + tx + (source * cap + row) * bytes + kHeaderBytes);
  for (size_t i = threadIdx.x; i < width / sizeof(uint4); i += blockDim.x)
    out[i] = in[i];
}

__global__ void send_owner_packet(flagcxDevComm comm, flagcxDevMem mem,
                                  uint8_t *arena, size_t send, size_t receive,
                                  size_t width, int capacity) {
  wait_intra(comm, 0);
  flagcxDevNet net(comm, 0);
  if (threadIdx.x == 0) {
    net.increaseSignalShadow(kReturnSignal, 1);
    const int count = *reinterpret_cast<const int *>(arena + send);
    const int rows = count >= 0 && count <= capacity ? count : 0;
    net.put(flagcxTeamWorld(comm), comm.getRank() ^ kLocal, mem, receive, mem,
            send, kHeaderBytes + static_cast<size_t>(rows) * width,
            flagcxDevNet_SignalInc{kReturnSignal}, flagcxDevNet_None{},
            flagcxCoopThread{});
  }
  net.waitSignalMeetShadow(flagcxCoopBlock{}, kReturnSignal);
  net.flush(flagcxCoopBlock{});
}

void release(Window &obj) {
  if (obj.mem) {
    check(flagcxDevMemDestroy(obj.comm, obj.mem), "destroy window view");
    obj.mem = nullptr;
  }
  if (obj.window) {
    check(flagcxCommWindowDeregister(obj.comm, obj.window, flagcxMemCCL),
          "deregister window");
    obj.window = {};
  }
  if (obj.dev) {
    check(flagcxDevCommDestroy(obj.comm, obj.dev),
          "destroy device communicator");
    obj.dev = nullptr;
  }
}

} // namespace

extern "C" const char *ep_ll_error() { return error.c_str(); }

extern "C" int ep_ll_open(flagcxComm_t comm, void *data, size_t bytes,
                          Window **result) {
  return protect([&] {
    int ranks = 0;
    check(flagcxCommCount(comm, &ranks), "query expert communicator");
    if (ranks != kRanks)
      throw std::runtime_error("Expected sixteen expert ranks");
    if (!data || !result || reinterpret_cast<uintptr_t>(data) % 128 || !bytes ||
        bytes % 128) {
      throw std::runtime_error("unaligned EP arena");
    }
    auto obj = std::make_unique<Window>();
    obj->comm = comm;
    obj->arena = static_cast<uint8_t *>(data);
    obj->bytes = bytes;
    try {
      flagcxDevCommRequirements req = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
      req.barrierCount = 2;
      req.intraBarrierCount = kLocal;
      req.interContextCount = kLocal;
      req.interSignalCount = kDispatchSignal + 1;
      check(flagcxDevCommCreate(comm, &req, &obj->dev),
            "create device communicator");
      check(flagcxCommWindowRegister(comm, obj->arena, bytes, &obj->window,
                                     FLAGCX_WIN_ASYMMETRIC, flagcxMemCCL),
            "register EP arena");
      check(flagcxDevMemCreate(comm, obj->arena, bytes, obj->window, &obj->mem),
            "create EP arena view");
    } catch (...) {
      release(*obj);
      throw;
    }
    *result = obj.release();
  });
}

extern "C" int ep_ll_close(Window *obj) {
  return protect([&] {
    release(*obj);
    delete obj;
  });
}

extern "C" int ep_submit_unique(Window *obj, size_t wire, size_t bytes,
                                int capacity, void *sp) {
  return protect([&] {
    if (!obj || capacity <= 0 || capacity > kMaxRows || bytes < kHeaderBytes ||
        bytes % kHeaderBytes || wire % kHeaderBytes || wire > obj->bytes ||
        bytes > (obj->bytes - wire) / (2 * kLocal * capacity))
      throw std::runtime_error("invalid compact dispatch arena");
    const size_t packet = kHeaderBytes + kLocal * capacity * bytes;
    if (packet > (obj->bytes - wire) / 2)
      throw std::runtime_error(
          "compact source and receive packets exceed registered arena");
    submit_unique_packet<<<1, 32, 0, static_cast<musaStream_t>(sp)>>>(
        flagcxDevComm(*obj->dev), flagcxDevMem(*obj->mem), obj->arena, wire,
        wire + packet, bytes, capacity);
    check_musa(musaPeekAtLastError(), "submit compact remote packet");
  });
}

extern "C" int ep_send_owner_returns(Window *obj, const int *counts,
                                     const int *offsets, size_t tx, size_t wire,
                                     size_t bytes, int cap, void *sp) {
  return protect([&] {
    if (!obj || !counts || !offsets || cap <= 0 || cap > kMaxRows * kTop ||
        bytes <= kHeaderBytes || bytes % kHeaderBytes || tx % kHeaderBytes ||
        wire % kHeaderBytes || wire > obj->bytes || tx > obj->bytes ||
        bytes > (obj->bytes - tx) / (kRanks * cap) ||
        bytes > (obj->bytes - wire) / (2 * kLocal * cap))
      throw std::runtime_error("invalid owner reply packet");
    const size_t packet = kHeaderBytes + kLocal * cap * bytes;
    if (packet > (obj->bytes - wire) / 2)
      throw std::runtime_error("owner reply exceeds arena");
    auto stream = static_cast<musaStream_t>(sp);
    auto comm = flagcxDevComm(*obj->dev);
    auto mem = flagcxDevMem(*obj->mem);
    scatter_replies_to_owners<<<dim3(cap, kLocal), kThreads, 0, stream>>>(
        comm, mem, obj->arena, counts, offsets, tx, wire, bytes, cap);
    send_owner_packet<<<1, kThreads, 0, stream>>>(
        comm, mem, obj->arena, wire, wire + packet, bytes - kHeaderBytes, cap);
    check_musa(musaPeekAtLastError(),
               "assemble and send compact owner responses");
  });
}

extern "C" int ep_dispatch_producer_plan(
    Window *obj, int *limits, size_t tx_offset, size_t rx_offset,
    size_t wire_offset, size_t record_bytes, int capacity, int *slots,
    int *replies, size_t reply_offset, size_t reply_wire, size_t reply_bytes,
    int *owner_offsets, int experts_per_rank, void *stream_ptr) {
  return protect([&] {
    if (!obj || experts_per_rank <= 0 || !slots || !replies || !limits ||
        !owner_offsets || reply_bytes <= kHeaderBytes ||
        reply_bytes % kHeaderBytes || capacity <= 0 || capacity > kMaxRows)
      throw std::runtime_error("invalid source rail reply plan");
    const size_t stride =
        checked_stride(obj, tx_offset, rx_offset, record_bytes, capacity);
    const size_t packet = kHeaderBytes + kLocal * stride;
    if (wire_offset > obj->bytes || packet > (obj->bytes - wire_offset) / 2 ||
        reply_offset > obj->bytes ||
        reply_bytes > (obj->bytes - reply_offset) / kRanks / capacity / kTop ||
        reply_wire > obj->bytes || obj->bytes - reply_wire < kHeaderBytes)
      throw std::runtime_error("reply plan outside registered arena");
    auto comm = flagcxDevComm(*obj->dev);
    auto mem = flagcxDevMem(*obj->mem);
    auto stream = static_cast<musaStream_t>(stream_ptr);
    finish_unique_packet<<<1, kThreads, 0, stream>>>(comm);
    restore_unique_plan<<<dim3(capacity, kRanks), kThreads, 0, stream>>>(
        comm, mem, obj->arena, tx_offset, rx_offset, wire_offset + packet,
        limits, record_bytes, capacity, slots, replies,
        obj->arena + reply_offset, obj->arena + reply_wire, reply_bytes,
        owner_offsets, experts_per_rank);
    check_musa(musaPeekAtLastError(),
               "restore source rail dispatch and prepare ordered reply");
  });
}

extern "C" int ep_reply_bases(Window *obj, size_t tx_offset,
                              size_t record_bytes, int capacity, int rank,
                              uint64_t *bases, void *stream_ptr) {
  return protect([&] {
    if (!obj || !bases || rank < 0 || rank >= kRanks)
      throw std::runtime_error("invalid EP reply rank");
    const size_t stride =
        checked_stride(obj, tx_offset, tx_offset, record_bytes, capacity);
    auto stream = static_cast<musaStream_t>(stream_ptr);
    reply_peer_bases<<<1, 32, 0, stream>>>(flagcxDevComm(*obj->dev),
                                           flagcxDevMem(*obj->mem), obj->arena,
                                           tx_offset + stride * rank, bases);
    check_musa(musaPeekAtLastError(), "resolve EP peer reply windows");
  });
}
