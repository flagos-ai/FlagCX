/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 * Independent NVIDIA GDA GPU tests: synthetic SQ/CQ, wait/abort primitives,
 * and real MPI/NIC Device API integration. No generic test object is linked.
 ************************************************************************/
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "device_api/platform_traits.h"
#define XPU_NETIO_DEVICE_PLATFORM_HEADER "device_api/devnet/nvidia_xpu_netio_platform.cuh"
#include <xpu_netio/device_provider.cuh>
#undef XPU_NETIO_DEVICE_PLATFORM_HEADER

// Instrument this test translation unit at the SDK CQ polling boundary.
#define xpu_netio_mlx5_doca_gpu_dev_verbs_poll_one_cq_at testPollOneCqAt
#include <xpu_netio/providers/mlx5/doca_gpunetio/device/doca_gpunetio_dev_verbs_cq.cuh>
#undef xpu_netio_mlx5_doca_gpu_dev_verbs_poll_one_cq_at

namespace {
__device__ uint32_t *pendingCqNotification;
}

template <xpu_netio_mlx5_doca_gpu_dev_verbs_resource_sharing_mode SharingMode,
          xpu_netio_mlx5_doca_gpu_dev_verbs_qp_type QpType =
              XPU_NETIO_MLX5_DOCA_GPUNETIO_VERBS_QP_SQ>
XPU_NETIO_DEVICE_INLINE int xpu_netio_mlx5_doca_gpu_dev_verbs_poll_one_cq_at(
    xpu_netio_mlx5_doca_gpu_dev_verbs_cq *cq, uint64_t ticket) {
  const int status = testPollOneCqAt<SharingMode, QpType>(cq, ticket);
  if (status == EBUSY && pendingCqNotification) {
    xpu_netio_device_platform::storeSystem(pendingCqNotification, uint32_t{1});
    pendingCqNotification = nullptr;
  }
  return status;
}

#include "device_api/devnet/xpu_netio_gda_host.h"
#include "device_api/flagcx_device.h"
#include "flagcx_device_wrapper_impl.h"
#include "flagcx_kernel.h"
#include "global_comm.h"
#include "net_gda_test.h"
#include "nvidia_adaptor.h"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <initializer_list>
#include <thread>
#include <type_traits>

static __device__ void
initSyntheticGdaComm(DeviceAPI::Comm &comm,
                     flagcxXpuNetioDeviceContext *state) {
  comm.rank = state->rank;
  comm.nRanks = state->nranks;
  comm.intraRank = 0;
  comm.intraSize = 1;
  comm.contextCount = 1;
  comm.netOneSidedReady = 1;
  comm.netUseGda = true;
  comm.gdaDeviceContext = state;
  comm.signalCount = state->signalCount;
  comm.barrierSignalBase = state->userSignalCount;
  comm.signalBuffer = state->signalBuffer;
}

namespace GdaSyntheticPutSignal {
using Platform = xpu_netio_device_platform;
using NativeQp = xpu_netio_mlx5_doca_gpu_dev_verbs_qp;
using NativeWqe = xpu_netio_mlx5_doca_gpu_dev_verbs_wqe;
using NativeCqe = xpu_netio_mlx5_doca_gpunetio_ib_mlx5_cqe64;
constexpr int capacity = 1024;
constexpr unsigned warpSize = DeviceAPI::Intrin::simtWidth;

// Both backend branches must instantiate when compiling the public Proxy API.
__global__ void compileProxyTilePut(flagcxDevComm comm, flagcxDevMem window) {
  flagcxDevNet net(comm, 0);
  net.put(flagcxTeamWorld(comm), 1, window, 0, window, 0, 16,
          flagcxDevNet_None{}, flagcxDevNet_None{}, flagcxCoopTile<8>{});
}

__global__ void exerciseGroup(flagcxXpuNetioDeviceContext *state,
                              flagcxXpuNetioDeviceWindow *window, int phase,
                              uint64_t *probe) {
  auto *native = static_cast<NativeQp *>(
      state->contexts->queue_pairs[1].native_queue_pair);
  const bool useWarp = phase == 7;
  const unsigned firstProducer = useWarp ? warpSize : 0;
  const unsigned producers = blockDim.x * blockDim.y - firstProducer;
  const unsigned tid = threadIdx.x + blockDim.x * threadIdx.y;
  const bool notify = phase == 1 || phase == 6 || useWarp;
  const unsigned count = producers * (notify ? 2 : 1);
  const uint64_t first = phase == 4 || phase == 5 ? capacity - 16 : 0;
  if (blockIdx.x == 1) {
    if (tid == 0) {
      const uint64_t start = Platform::clockNs();
      while (Platform::loadDevice(&native->sq_wqe_pi) <
             first + count) {
        if (Platform::clockNs() - start > 10000000000ULL) {
          *probe = 1;
          return;
        }
      }
      // Inspect SQ concurrently at publication, before the producer CTA ends.
      Platform::acquireSystem();
      for (unsigned i = 0; i < count; ++i) {
        auto *wqe = xpu_netio_mlx5_doca_gpu_dev_verbs_get_wqe_ptr(native, first+i);
        if (!Platform::loadDma32(
                &wqe->rw_cseg.opmod_idx_opcode) ||
            !Platform::loadDma64(
                reinterpret_cast<const uint64_t *>(&wqe->rw_rseg.raddr)))
          *probe = 1;
      }
    }
    return;
  }
  if (tid < firstProducer)
    return;
  DeviceAPI::Comm comm{};
  initSyntheticGdaComm(comm, state);
  DeviceAPI::Net net(comm, 0);
  DeviceAPI::Window win{};
  win.netDeviceHandle = window;
  win.viewSize = window->bytes;
  DeviceAPI::Team team{2, 0, 1};
  const size_t offset = size_t(tid - firstProducer) * 16;
  // One lane exceeds the SDK's transfer limit while staying inside its MR.
  const size_t bytes =
      phase == 8 && tid + 1 == producers ? state->contexts->max_transfer_bytes + 1
                                         : 16;
  const DeviceAPI::CoopBlock block{};
  const flagcxDevNet_None none{};
  if (useWarp)
    net.put(team, 1, win, offset, win, offset, 16,
            flagcxDevNet_SignalInc{0}, none, DeviceAPI::CoopWarp{}, none,
            flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
  else if (notify)
    net.put(team, 1, win, offset, win, offset, 16,
            flagcxDevNet_SignalInc{0}, none, block, none,
            flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
  else
    net.put(team, 1, win, offset, win, offset, bytes, none, none, block, none,
            flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
}

// Exercise the public IR and its context lookup with a non-local peer.
// Each phase starts with an empty synthetic queue and a fresh error word.
__global__ void exerciseIrPut(flagcxXpuNetioDeviceContext *state,
                              flagcxXpuNetioDeviceWindow *window,
                              flagcxDevCoopKind_t kind, int action,
                              bool scalar) {
  flagcxDevComm comm{};
  initSyntheticGdaComm(comm._commBase, state);
  comm._contextCount = comm._commBase.contextCount;
  comm._signalCount = state->userSignalCount;
  // GDA has no local counter actions. Cases 3-5 test that rejection.
  comm._counterCount = 0;
  flagcxDevNet net(comm, 0);
  comm._netContexts = &net;
  flagcxDevMem mem{};
  mem._winBase.netDeviceHandle = window;
  mem._winBase.viewSize = window->bytes;
  // Also exercise one invalid lane through each public IR entry family.
  const bool last = threadIdx.x + 1 == blockDim.x;
  const int peer = action == 6 && last ? 2 : 1;
  const flagcxDevMem *src = action == 7 && last ? nullptr : &mem;
  // Use identical windows and offsets for the two public entry families.
#define SCALAR_PUT_ARGS                                                        \
  &net, &comm, FLAGCX_TEAM_WORLD, peer, &mem, 16, src, 32, 16, kind
#define UNIFIED_PUT_ARGS                                                       \
  &comm, &mem, 16, src, 32, 16, FLAGCX_TEAM_WORLD, peer, 0, kind,              \
      flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease
  switch (action) {
    case 6:
    case 7:
    case 0:
      if (scalar)
        flagcxDevNetPutS(SCALAR_PUT_ARGS);
      else
        flagcxDevPut(UNIFIED_PUT_ARGS);
      break;
    case 1:
      if (scalar)
        flagcxDevNetPutS_RSigInc(SCALAR_PUT_ARGS, 0);
      else
        flagcxDevPut_RSigInc(UNIFIED_PUT_ARGS, 0);
      break;
    case 2:
      if (scalar)
        flagcxDevNetPutS_RSigAdd(SCALAR_PUT_ARGS, 0, 3);
      else
        flagcxDevPut_RSigAdd(UNIFIED_PUT_ARGS, 0, 3);
      break;
    case 3:
      if (scalar)
        flagcxDevNetPutS_LCtrInc(SCALAR_PUT_ARGS, 0);
      else
        flagcxDevPut_LCtrInc(UNIFIED_PUT_ARGS, 0);
      break;
    case 4:
      if (scalar)
        flagcxDevNetPutS_RSigInc_LCtrInc(SCALAR_PUT_ARGS, 0, 0);
      else
        flagcxDevPut_RSigInc_LCtrInc(UNIFIED_PUT_ARGS, 0, 0);
      break;
    case 5:
      if (scalar)
        flagcxDevNetPutS_RSigAdd_LCtrInc(SCALAR_PUT_ARGS, 0, 3, 0);
      else
        flagcxDevPut_RSigAdd_LCtrInc(UNIFIED_PUT_ARGS, 0, 3, 0);
      break;
  }
#undef UNIFIED_PUT_ARGS
#undef SCALAR_PUT_ARGS
}

// Unified PutValue represents one inline operation per group. A bad offset
// in a non-leader lane must prevent even the leader's valid submission.
__global__ void exerciseIrValue(flagcxXpuNetioDeviceContext *state,
                                flagcxXpuNetioDeviceWindow *window,
                                flagcxDevCoopKind_t kind, int action,
                                int invalidLane) {
  flagcxDevComm comm{};
  initSyntheticGdaComm(comm._commBase, state);
  comm._commBase.intraSize = 2;
  comm._contextCount = 1;
  comm._signalCount = state->userSignalCount;
  flagcxDevNet net(comm, 0);
  comm._netContexts = &net;
  flagcxDevMem mem{};
  mem._winBase.netDeviceHandle = window;
  mem._winBase.intraSize = 2;
  mem._winBase.viewSize = window->bytes;
  const size_t offset = int(threadIdx.x) == invalidLane ? 121 : 120;
#define VALUE_ARGS                                                             \
  &comm, &mem, offset, 42, FLAGCX_TEAM_WORLD, 1, 0, kind,                      \
      flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease
  if (action == 0)
    flagcxDevPutValue(VALUE_ARGS);
  else if (action == 1)
    flagcxDevPutValue_RSigInc(VALUE_ARGS, 0);
  else
    flagcxDevPutValue_RSigAdd(VALUE_ARGS, 0, 3);
#undef VALUE_ARGS
}

// Same-node forced NET has a valid intra peer but no direct mapping.
enum class WriteApi { Cpp, Scalar, Unified };

__global__ void exerciseSameNodeWrite(flagcxXpuNetioDeviceContext *state,
                                      flagcxXpuNetioDeviceWindow *window,
                                      WriteApi api, int phase) {
  flagcxDevComm comm{};
  initSyntheticGdaComm(comm._commBase, state);
  comm._commBase.intraSize = 2;
  comm._contextCount = 1;
  comm._signalCount = state->userSignalCount;
  flagcxDevNet net(comm, 0);
  comm._netContexts = &net;
  flagcxDevMem mem{};
  mem._winBase.netDeviceHandle = window;
  mem._winBase.intraSize = 2;
  mem._winBase.viewSize = window->bytes;
  const bool value = phase == 9 || phase == 10;
  const size_t dst = phase == 8 ? 24 : phase == 10 ? 28 : 64;
  const size_t src = phase == 11 ? 24 : 0;
  if (api == WriteApi::Cpp) {
    const auto team = flagcxTeamWorld(comm);
    if (value)
      net.putValue(team, 1, mem, dst, uint64_t{42}, flagcxDevNet_SignalInc{0},
                   flagcxCoopThread{});
    else
      net.put(team, 1, mem, dst, mem, src, 16, flagcxDevNet_SignalInc{0},
              flagcxDevNet_None{}, flagcxCoopThread{});
  } else if (api == WriteApi::Scalar) {
    if (value)
      flagcxDevNetPutValueS_RSigInc(&net, &comm, FLAGCX_TEAM_WORLD, 1, &mem,
                                    dst, 42, FLAGCX_COOP_THREAD, 0);
    else
      flagcxDevNetPutS_RSigInc(&net, &comm, FLAGCX_TEAM_WORLD, 1, &mem, dst,
                               &mem, src, 16, FLAGCX_COOP_THREAD, 0);
  } else if (value) {
    flagcxDevPutValue_RSigInc(&comm, &mem, dst, 42, FLAGCX_TEAM_WORLD, 1, 0,
                              FLAGCX_COOP_THREAD, flagcxDeviceScopeSystem,
                              flagcxDeviceMemoryOrderRelease, 0);
  } else {
    flagcxDevPut_RSigInc(&comm, &mem, dst, &mem, src, 16, FLAGCX_TEAM_WORLD, 1,
                         0, FLAGCX_COOP_THREAD, flagcxDeviceScopeSystem,
                         flagcxDeviceMemoryOrderRelease, 0);
  }
}

__global__ void exercise(flagcxXpuNetioDeviceContext *state,
                         flagcxXpuNetioDeviceWindow *window, int phase,
                         uint64_t *observed, uint32_t *cqPending = nullptr) {
  DeviceAPI::Comm comm{};
  initSyntheticGdaComm(comm, state);
  DeviceAPI::Net net(comm, 0);
  DeviceAPI::Window win{};
  win.netDeviceHandle = window;
  win.viewSize = window->bytes;
  DeviceAPI::Team team{2, 0, 1};
  if (phase < 2) {
    // A valid data chunk emits Write followed by FAA; a failed submission
    // must not enqueue a data-completion signal.
    net.put(team, 1, win, 0, win, 0, 16, flagcxDevNet_SignalInc{0},
            flagcxDevNet_None{}, DeviceAPI::CoopThread{}, flagcxDevNet_None{},
            flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
    if (phase == 0)
      net.put(team, 1, win, 16, win, 16, 16, flagcxDevNet_SignalInc{0},
              flagcxDevNet_None{}, DeviceAPI::CoopThread{}, flagcxDevNet_None{},
              flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
  } else if (phase == 2 || phase == 3) {
    *observed = net.readSignal(0, 64, flagcxDeviceMemoryOrderAcquire);
    net.waitSignal(DeviceAPI::CoopThread{}, 0, phase == 2 ? 2 : 3, 64,
                   flagcxDeviceMemoryOrderAcquire);
  } else if (phase == 4) {
    net.signal(team, 1, flagcxDevNet_SignalAdd{0, 2}, DeviceAPI::CoopThread{},
               flagcxDevNet_None{}, flagcxDeviceScopeThread,
               flagcxDeviceScopeDevice);
  } else if (phase == 19) {
    if (threadIdx.x == 0)
      pendingCqNotification = cqPending;
    net.flush(DeviceAPI::CoopBlock{}, flagcxDeviceMemoryOrderAcqRel);
    if (threadIdx.x == 0)
      pendingCqNotification = nullptr;
  } else if (phase >= 16) {
    // The CQ has no completions. These calls must return after posting all
    // six WQEs, rather than waiting for the first Write/inline/atomic CQE.
    net.put(team, 1, win, 0, win, 0, 16, flagcxDevNet_SignalInc{0},
            flagcxDevNet_None{}, DeviceAPI::CoopThread{}, flagcxDevNet_None{},
            flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
    net.putValue(team, 1, win, 16, uint64_t{42}, flagcxDevNet_SignalInc{0},
                 DeviceAPI::CoopThread{}, flagcxDevNet_None{},
                 flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
    net.signal(team, 1, flagcxDevNet_SignalInc{0}, DeviceAPI::CoopThread{},
               flagcxDevNet_None{}, flagcxDeviceScopeThread,
               flagcxDeviceScopeDevice);
    net.put(team, 1, win, 32, win, 32, 16, flagcxDevNet_None{},
            flagcxDevNet_None{}, DeviceAPI::CoopThread{}, flagcxDevNet_None{},
            flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
  } else if (phase >= 7) {
    // Each peer has its own Window length. The destination is bounded by
    // peer 1's region, while the source is bounded by its registered region.
    if (phase == 9 || phase == 10 || phase == 14 || phase == 15) {
      const size_t dstOff = phase == 9   ? 64
                            : phase == 10 ? 28
                            : phase == 14 ? SIZE_MAX
                                          : 0;
      net.putValue(team, 1, win, dstOff, uint64_t{42},
                   flagcxDevNet_SignalInc{0}, DeviceAPI::CoopThread{},
                   flagcxDevNet_None{}, flagcxDeviceScopeThread,
                   flagcxDeviceScopeDevice);
    } else {
      const size_t dstOff = phase == 7    ? 64
                            : phase == 8  ? 24
                            : phase == 12 ? 120
                            : phase == 13 ? SIZE_MAX
                                          : 0;
      const size_t srcOff = phase == 11 ? 24 : 0;
      net.put(team, 1, win, dstOff, win, srcOff, 16, flagcxDevNet_SignalInc{0},
              flagcxDevNet_None{}, DeviceAPI::CoopThread{}, flagcxDevNet_None{},
              flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
    }
  } else {
    net.putValue(team, 1, win, 0, uint64_t{42}, flagcxDevNet_SignalInc{0},
                 DeviceAPI::CoopThread{}, flagcxDevNet_None{},
                 flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
  }
}

__global__ void exerciseAdapter(flagcxXpuNetioDeviceContext *state,
                                flagcxXpuNetioDeviceWindow *window, int phase) {
  DeviceAPI::Comm comm{};
  initSyntheticGdaComm(comm, state);
  DeviceAPI::Net net(comm, 0);
  DeviceAPI::Team team{static_cast<int>(state->nranks), 0, 1};
  DeviceAPI::Window src{}, dst{};
  src.netDeviceHandle = dst.netDeviceHandle = window;
  src.viewSize = dst.viewSize = window->bytes;
  DeviceAPI::CoopBlock block;
  const flagcxDevNet_None none{};
  const auto ar = flagcxDeviceScopeThread;
  const auto es = flagcxDeviceScopeDevice;
  if (phase == 13) {
    net.flush(block, flagcxDeviceMemoryOrderAcqRel);
    return;
  }
  if (phase == 12) {
    if (threadIdx.x == 0)
      net.put(team, 0, dst, 0, src, 0, 16, flagcxDevNet_SignalInc{0}, none,
              DeviceAPI::CoopThread{}, none, ar, es);
    net.putValue(team, 0, dst, 16, uint64_t{42}, flagcxDevNet_SignalInc{0},
                 block, none, ar, es);
    net.signal(team, 0, flagcxDevNet_SignalInc{0}, block, none, ar, es);
    return;
  }
  int peer = phase == 5 ? -1 : phase == 6 ? 2 : 1;
  const flagcxDevNet_SignalInc signal{phase == 7 ? 1u : 0u};
  if (phase == 2)
    src.netDeviceHandle = nullptr;
  if (phase == 3)
    dst.netDeviceHandle = nullptr;
  if (phase >= 8) {
    auto badWindow = *window;
    badWindow.remote = nullptr;
    size_t offset = 0;
    if (threadIdx.x == blockDim.x - 1) {
      if (phase == 8)
        src.netDeviceHandle = nullptr;
      if (phase == 9)
        dst.netDeviceHandle = &badWindow;
      if (phase == 10)
        peer = 2;
      if (phase == 11)
        offset = SIZE_MAX;
      if (phase == 14)
        src.viewSize = 15; // The MR is large enough, the local view is not.
    }
    if (phase == 10) {
      // Cover the public C++ check as well as the raw backend dispatch.
      flagcxDevComm wrapper{};
      wrapper._commBase = comm;
      wrapper._contextCount = comm.contextCount;
      wrapper._signalCount = state->userSignalCount;
      flagcxDevMem mem{};
      mem._winBase = src;
      flagcxDevNet(wrapper, 0)
          .put(flagcxTeamWorld(wrapper), peer, mem, offset, mem, offset, 16,
               signal, none, flagcxCoopBlock{});
    } else if (phase == 11)
      net.put(team, peer, dst, offset, src, offset, 16, signal, none,
              DeviceAPI::CoopWarp{}, none, ar, es);
    else
      net.put(team, peer, dst, offset, src, offset, 16, signal, none, block,
              none, ar, es);
  } else if (phase == 1) {
    const size_t offset = threadIdx.x * 16;
    net.put(team, peer, dst, offset, src, offset, 16, signal, none,
            DeviceAPI::CoopWarp{}, none, ar, es);
  } else {
    const size_t offset = threadIdx.x * 16;
    net.put(team, peer, dst, offset, src, offset, 16, signal, none, block, none,
            ar, es);
  }
}

void run() {
  xpu_netio_device_context_t *ctx;
  xpu_netio_device_qp_t *qps;
  NativeQp *qp;
  NativeWqe *sq;
  NativeCqe *cq;
  uint32_t *fatal, *error, *dbr;
  uint64_t *db, *signals, *observed, *probe;
  flagcxXpuNetioDeviceContext *state;
  flagcxXpuNetioDeviceWindow *window;
  xpu_netio_remote_region_t *remote;
  auto alloc = [](void **p, size_t bytes) {
    assert(cudaMallocManaged(p, bytes) == cudaSuccess);
    std::memset(*p, 0, bytes);
  };
#define ALLOC(p, bytes) alloc(reinterpret_cast<void **>(&p), bytes)
  ALLOC(ctx, sizeof(*ctx));
  ALLOC(qps, 2 * sizeof(*qps));
  ALLOC(qp, sizeof(*qp));
  ALLOC(sq, capacity * sizeof(*sq));
  ALLOC(cq, capacity * sizeof(*cq));
  ALLOC(fatal, 4);
  ALLOC(error, 4);
  ALLOC(dbr, 4);
  ALLOC(db, 8);
  ALLOC(signals, 3 * sizeof(*signals));
  ALLOC(observed, sizeof(*observed));
  ALLOC(probe, 8);
  ALLOC(state, sizeof(*state));
  ALLOC(window, sizeof(*window));
  ALLOC(remote, 2 * sizeof(*remote));
#undef ALLOC
  xpu_netio_device_struct_header_init(&ctx->hdr, sizeof(*ctx));
  ctx->provider_id = XPU_NETIO_PROVIDER_MLX5;
  ctx->queue_pairs = qps;
  ctx->queue_pair_count = 2;
  ctx->operation_bits = XPU_NETIO_OP_WRITE | XPU_NETIO_OP_WRITE_ASYNC |
                        XPU_NETIO_OP_INLINE | XPU_NETIO_OP_ATOMIC |
                        XPU_NETIO_OP_FLUSH | XPU_NETIO_OP_FLUSH_ASYNC;
  ctx->atomic_bits = XPU_NETIO_ATOMIC_FETCH_ADD_64;
  ctx->memory_bits =
      XPU_NETIO_MEMORY_REMOTE_WRITE | XPU_NETIO_MEMORY_REMOTE_ATOMIC;
  ctx->ordering_bits =
      XPU_NETIO_ORDERED_TRANSPORT | XPU_NETIO_ORDER_SYSTEM_FENCE;
  ctx->sharing_bits = XPU_NETIO_SHARING_GPU;
  ctx->posting_bits = XPU_NETIO_POST_WAIT_CONTROL;
  ctx->completion_bits = XPU_NETIO_COMPLETION_ASYNC_REQUEST |
                         XPU_NETIO_COMPLETION_ATOMIC_FETCH_RESULT |
                         XPU_NETIO_COMPLETION_TIMEOUT_WAIT;
  ctx->routing_bits = XPU_NETIO_ROUTING_LOGICAL_PEER;
  ctx->required_alignment = 1;
  ctx->max_transfer_bytes = 128;
  ctx->max_inline_bytes = 16;
  for (int i = 0; i < 2; ++i) {
    xpu_netio_device_struct_header_init(&qps[i].hdr, sizeof(qps[i]));
    qps[i].native_queue_pair = qp;
    qps[i].fatal_error = fatal;
    qps[i].send_queue_depth = qps[i].send_queue_capacity =
        qps[i].completion_queue_depth = capacity;
    remote[i].address = 0x200000000ULL;
    remote[i].length = 128;
    remote[i].provider_key[0] = __builtin_bswap32(0x55667788);
  }
  window->local.address = 0x100000000ULL;
  window->local.length = 128;
  window->local.provider_key[0] = __builtin_bswap32(0x11223344);
  window->remote = remote;
  window->bytes = 128;
  state->contexts = ctx;
  state->signalRemote = remote;
  state->signalBuffer = signals;
  state->atomicResults = window->local;
  state->errorFlag = error;
  state->timeoutNs = 5000000;
  state->nranks = 2;
  state->signalCount = 3;
  state->userSignalCount = 1;
  // Repeat the unequal-length cases (7-11) through each public API.
  constexpr int phases = 19, firstWrite = 7, writeCases = 5;
  const WriteApi apis[] = {WriteApi::Cpp, WriteApi::Scalar, WriteApi::Unified};
  for (int test = 0; test < phases + 3 * writeCases; ++test) {
    const bool sameNode = test >= phases;
    const int phase =
        sameNode ? firstWrite + (test - phases) % writeCases : test;
    *fatal = *error = 0;
    *observed = 0;
    signals[0] = 2;
    window->bytes = window->local.length =
        (phase == 7 || phase == 9 || phase == 11) ? 32 : 128;
    remote[1].length = (phase == 8 || phase == 10) ? 32 : 128;
    window->remote = phase == 15 ? nullptr : remote;
    std::memset(qp, 0, sizeof(*qp));
    std::memset(sq, 0, capacity * sizeof(*sq));
    std::memset(cq, 0, capacity * sizeof(*cq));
    qp->sq_num_shift8_be_3ds = __builtin_bswap32((0x12345 << 8) | 3);
    qp->sq_num_shift8_be_4ds = __builtin_bswap32((0x12345 << 8) | 4);
    qp->sq_wqe_num = capacity;
    qp->sq_wqe_mask = capacity - 1;
    qp->sq_wqe_daddr = reinterpret_cast<uint8_t *>(sq);
    qp->sq_dbrec = dbr;
    qp->sq_db = db;
    qp->nic_handler =
        XPU_NETIO_MLX5_DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_NO_DBR;
    qp->cq_sq.cqe_daddr = reinterpret_cast<uint8_t *>(cq);
    qp->cq_sq.cqe_num = capacity;
    qp->cq_sq.cqe_mask = capacity - 1;
    qp->cq_sq.cqe_size = 64;
    for (int i = 0; i < capacity; ++i)
      cq[i].op_own = (XPU_NETIO_MLX5_DOCA_GPUNETIO_IB_MLX5_CQE_REQ << 4) |
                    (phase >= 16 ? 1 : 0);
    if (phase == 1 || phase == 6)
      *fatal = 1; // Immediate post failure; no payload or signal is enqueued.
    if (sameNode)
      exerciseSameNodeWrite<<<1, 1>>>(
          state, window, apis[(test - phases) / writeCases], phase);
    else
      exercise<<<1, 1>>>(state, window, phase, observed);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    if (phase >= 16) {
      assert(*error == 0 && qp->sq_rsvd_index == 6 && qp->sq_wqe_pi == 6);
      assert(qp->cq_sq.cqe_ci == 0);
      const int opcodes[] = {0x08, 0x12, 0x08, 0x12, 0x12, 0x08};
      for (int i = 0; i < 6; ++i)
        assert((__builtin_bswap32(sq[i].rw_cseg.opmod_idx_opcode) & 0xff) ==
               opcodes[i]);
      if (phase >= 17) {
        for (int i = 0; i < 6; ++i)
          cq[i].op_own = XPU_NETIO_MLX5_DOCA_GPUNETIO_IB_MLX5_CQE_REQ << 4;
        if (phase == 18)
          cq[5].op_own =
              XPU_NETIO_MLX5_DOCA_GPUNETIO_IB_MLX5_CQE_REQ_ERR << 4;
      }
      exercise<<<1, 32>>>(state, window, 19, observed);
      assert(cudaDeviceSynchronize() == cudaSuccess);
      if (phase == 16) {
        assert(*error == XPU_NETIO_TIMEOUT && qp->cq_sq.cqe_ci == 0);
        uint32_t *hostControl, *gpuControl;
        assert(cudaHostAlloc(&hostControl, 2 * sizeof(uint32_t),
                             cudaHostAllocMapped) == cudaSuccess);
        assert(cudaHostGetDevicePointer(&gpuControl, hostControl, 0) ==
               cudaSuccess);
        hostControl[0] = hostControl[1] = *error = 0;
        state->abortFlag = gpuControl;
        state->timeoutNs = 5000000000ULL;
        exercise<<<1, 32>>>(state, window, 19, observed, gpuControl + 1);
        assert(cudaGetLastError() == cudaSuccess);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (__atomic_load_n(hostControl + 1, __ATOMIC_ACQUIRE) == 0) {
          assert(std::chrono::steady_clock::now() < deadline);
          std::this_thread::yield();
        }
        __atomic_store_n(hostControl, 1u, __ATOMIC_RELEASE);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(*error == XPU_NETIO_ABORTED && qp->cq_sq.cqe_ci == 0);
        state->abortFlag = nullptr;
        state->timeoutNs = 5000000;
        assert(cudaFreeHost(hostControl) == cudaSuccess);
      } else if (phase == 17) {
        assert(*error == 0 && qp->cq_sq.cqe_ci == 6);
      } else {
        assert(*error == XPU_NETIO_PROVIDER_ERROR && *fatal != 0);
      }
    } else if (phase == 0) {
      assert(*error == 0 && qp->sq_rsvd_index == 4);
      for (int i = 0; i < 4; ++i)
        assert((__builtin_bswap32(sq[i].rw_cseg.opmod_idx_opcode) & 0xff) ==
               (i % 2 ? 0x12 : 0x08));
      assert(__builtin_bswap64(sq[1].at_seg.swap_add) == 1);
      assert(__builtin_bswap64(sq[3].at_seg.swap_add) == 1);
      assert(__builtin_bswap64(sq[1].at_dseg.addr) ==
             window->local.address + 8);
    } else if (phase == 1) {
      assert(*error == XPU_NETIO_PROVIDER_ERROR && qp->sq_rsvd_index == 0);
    } else if (phase == 2) {
      assert(*observed == 2 && *error == 0);
    } else if (phase == 3) {
      assert(*observed == 2 && *error == XPU_NETIO_TIMEOUT);
    } else if (phase == 5) {
      assert(*error == 0 && qp->sq_rsvd_index == 2);
      assert((__builtin_bswap32(sq[1].rw_cseg.opmod_idx_opcode) & 0xff) ==
             0x12);
      assert(__builtin_bswap64(sq[1].at_seg.swap_add) == 1);
    } else if (phase == 6) {
      assert(*error == XPU_NETIO_PROVIDER_ERROR && qp->sq_rsvd_index == 0);
    } else if (phase == 7 || phase == 9) {
      assert(*error == 0 && qp->sq_rsvd_index == 2);
      assert(__builtin_bswap64(sq[0].rw_rseg.raddr) == remote[1].address + 64);
      assert((__builtin_bswap32(sq[1].rw_cseg.opmod_idx_opcode) & 0xff) ==
             0x12);
    } else if (phase >= 8) {
      assert(*error == XPU_NETIO_INVALID_ARGUMENT && qp->sq_rsvd_index == 0);
    } else {
      assert(*error == 0 && qp->sq_rsvd_index == 1);
      assert(__builtin_bswap64(sq[0].at_seg.swap_add) == 2);
    }
  }
  window->remote = remote;
  window->bytes = window->local.length = 32;
  remote[1].length = 128;
  for (auto kind : {FLAGCX_COOP_WARP, FLAGCX_COOP_BLOCK}) {
    const int callers = kind == FLAGCX_COOP_WARP ? 32 : 64;
    for (int invalidLane : {-1, 0, callers - 1}) {
      for (int action = 0; action < 3; ++action) {
        *fatal = *error = 0;
        std::memset(sq, 0, capacity * sizeof(*sq));
        qp->sq_rsvd_index = qp->sq_ready_index = qp->sq_wqe_pi = 0;
        qp->cq_sq.cqe_ci = 0;
        exerciseIrValue<<<1, callers>>>(state, window, kind, action,
                                        invalidLane);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        if (invalidLane >= 0) {
          assert(*error == XPU_NETIO_INVALID_ARGUMENT);
          assert(qp->sq_rsvd_index == 0 && qp->sq_wqe_pi == 0);
        } else {
          const unsigned posted = action == 0 ? 1 : 2;
          assert(!*error && qp->sq_rsvd_index == posted &&
                 qp->sq_wqe_pi == posted);
          assert(__builtin_bswap64(sq[0].rw_rseg.raddr) ==
                 remote[1].address + 120);
          if (action)
            assert(__builtin_bswap64(sq[1].at_seg.swap_add) ==
                   (action == 1 ? 1u : 3u));
        }
      }
    }
  }
  window->bytes = window->local.length = remote[1].length = 16384;
  for (auto kind : {FLAGCX_COOP_THREAD, FLAGCX_COOP_WARP, FLAGCX_COOP_BLOCK}) {
    const int callers = kind == FLAGCX_COOP_THREAD ? 1
                        : kind == FLAGCX_COOP_WARP ? 32
                                                   : 64;
    for (bool scalar : {false, true})
      for (int action = 0; action < 8; ++action) {
        *fatal = *error = 0;
        std::memset(sq, 0, capacity * sizeof(*sq));
        qp->sq_rsvd_index = qp->sq_ready_index = qp->sq_wqe_pi = 0;
        qp->cq_sq.cqe_ci = 0;
        exerciseIrPut<<<1, callers>>>(state, window, kind, action, scalar);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        if (kind != FLAGCX_COOP_THREAD || action >= 3) {
          assert(*error == (kind == FLAGCX_COOP_THREAD
                                ? XPU_NETIO_INVALID_ARGUMENT
                                : XPU_NETIO_UNSUPPORTED));
          assert(qp->sq_rsvd_index == 0 && qp->sq_wqe_pi == 0);
        } else {
          const unsigned posted = action == 0 ? 1 : 2;
          assert(*error == 0 && qp->sq_rsvd_index == posted &&
                 qp->sq_wqe_pi == posted);
          assert(__builtin_bswap64(sq[0].rw_rseg.raddr) ==
                 remote[1].address + 16);
          assert(__builtin_bswap64(sq[0].rw_dseg0.addr) ==
                 window->local.address + 32);
          if (action != 0)
            assert(__builtin_bswap64(sq[1].at_seg.swap_add) ==
                   (action == 1 ? 1u : 3u));
        }
      }
  }

  constexpr int groupPhases = 9;
  for (int phase = 0; phase < groupPhases; ++phase) {
    // Keep the deliberately missing-credit case bounded at 5 ms.
    state->timeoutNs = phase == 5 ? 5000000 : 1000000000;
    *fatal = *error = *probe = 0;
    state->abortFlag = nullptr;
    std::memset(sq, 0, capacity * sizeof(*sq));
    std::memset(cq, 0, capacity * sizeof(*cq));
    qp->sq_rsvd_index = qp->sq_ready_index = qp->sq_wqe_pi =
        phase == 4 || phase == 5 ? capacity - 16 : 0;
    qp->sq_lock = qp->cq_sq.cqe_ci = 0;
    qp->sq_wqe_num = capacity;
    qp->sq_wqe_mask = qp->sq_wqe_num - 1;
    for (int i = 0; i < capacity; ++i)
      cq[i].op_own = (XPU_NETIO_MLX5_DOCA_GPUNETIO_IB_MLX5_CQE_REQ << 4) |
                    (phase == 4 ? 0 : 1);
    if (phase == 2) {
      *probe = 1;
      state->abortFlag = reinterpret_cast<uint32_t *>(probe);
    }
    const bool useWarp = phase == 7;
    const bool valid = phase != 2 && phase != 5 && phase != 8;
    // One warp skips Put, one full warp and a partial warp submit to the SQ.
    const dim3 block = useWarp      ? dim3(16, 5)
                       : phase == 3 ? dim3(17)
                       : phase == 6 ? dim3(8, 4)
                                    : dim3(512);
    exerciseGroup<<<valid ? 2 : 1, block>>>(state, window, phase, probe);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    if (valid) {
      const unsigned producers = block.x * block.y - (useWarp ? warpSize : 0);
      const unsigned perThread = phase == 1 || phase >= 6 ? 2 : 1;
      const uint64_t first = phase == 4 ? capacity - 16 : 0;
      const uint64_t end = first + producers * perThread;
      // Only the wrap case polls prior CQEs to reclaim SQ credits.
      const uint64_t credits = phase == 4 ? end - capacity : 0;
      if (*error || *probe || qp->sq_wqe_pi != end || qp->cq_sq.cqe_ci != credits)
        std::fprintf(stderr,
                     "group phase=%d error=%u probe=%llu pi=%llu ci=%llu\n",
                     phase, *error, (unsigned long long)*probe,
                     (unsigned long long)qp->sq_wqe_pi,
                     (unsigned long long)qp->cq_sq.cqe_ci);
      assert(*error == 0 && *probe == 0 && qp->sq_rsvd_index == end &&
             qp->sq_ready_index == end && qp->sq_wqe_pi == end &&
             qp->cq_sq.cqe_ci == credits);
      bool seen[capacity]{};
      unsigned writes = 0, signalsPosted = 0;
      for (uint64_t ticket = first; ticket < end; ++ticket) {
        const auto &wqe = sq[ticket & (capacity - 1)];
        const auto opcode = __builtin_bswap32(wqe.rw_cseg.opmod_idx_opcode) & 0xff;
        if (opcode == 0x12) {
          assert(__builtin_bswap64(wqe.at_seg.swap_add) == 1);
          ++signalsPosted;
          continue;
        }
        assert(opcode == 0x08);
        const uint64_t dst = __builtin_bswap64(wqe.rw_rseg.raddr);
        const uint64_t lane = (dst - remote[1].address) / 16;
        assert(lane < producers && !seen[lane]);
        seen[lane] = true;
        assert(dst == remote[1].address + lane * 16);
        assert(__builtin_bswap64(wqe.rw_dseg0.addr) ==
               window->local.address + lane * 16);
        ++writes;
      }
      assert(writes == producers && signalsPosted == producers * (perThread - 1));
    } else if (phase == 2 || phase == 8) {
      const auto expected = phase == 2 ? XPU_NETIO_ABORTED
                                       : XPU_NETIO_INVALID_ARGUMENT;
      assert(*error == expected && qp->sq_rsvd_index == 0 &&
             qp->sq_ready_index == 0 && qp->sq_wqe_pi == 0);
    } else {
      assert(*error == XPU_NETIO_TIMEOUT && *fatal != 0 &&
             qp->sq_wqe_pi >= capacity - 16 && qp->sq_wqe_pi <= capacity &&
             qp->cq_sq.cqe_ci == 0);
    }
  }
  state->abortFlag = nullptr;
  // Every public put caller issues one write/signal, while an invalid lane
  // must reject the whole group without dereferencing an invalid descriptor.
  for (int phase = 0; phase <= 14; ++phase) {
    if (phase == 13)
      continue; // Flush is exercised as the second part of phase 12.
    *fatal = *error = 0;
    window->remote = phase == 4 ? nullptr : remote;
    state->nranks = phase == 12 ? 1 : 2;
    qp->sq_rsvd_index = qp->sq_ready_index = qp->sq_wqe_pi = 0;
    qp->sq_lock = qp->cq_sq.cqe_ci = 0;
    std::memset(sq, 0, capacity * sizeof(*sq));
    for (int i = 0; i < capacity; ++i)
      cq[i].op_own = (XPU_NETIO_MLX5_DOCA_GPUNETIO_IB_MLX5_CQE_REQ << 4) | 1;
    exerciseAdapter<<<1, phase == 11 ? 17 : 32>>>(state, window, phase);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    if (phase < 2) {
      assert(*error == 0 && qp->sq_rsvd_index == 64 &&
             qp->sq_ready_index == 64 && qp->sq_wqe_pi == 64 &&
             qp->cq_sq.cqe_ci == 0);
      assert((__builtin_bswap32(sq[0].rw_cseg.opmod_idx_opcode) & 0xff) == 0x08);
      assert((__builtin_bswap32(sq[1].rw_cseg.opmod_idx_opcode) & 0xff) == 0x12);
      assert(__builtin_bswap64(sq[1].at_seg.swap_add) == 1);
    } else if (phase == 12) {
      assert(*error == 0 && qp->sq_wqe_pi == 5 && qp->cq_sq.cqe_ci == 0);
      for (int i = 0; i < 5; ++i)
        cq[i].op_own = XPU_NETIO_MLX5_DOCA_GPUNETIO_IB_MLX5_CQE_REQ << 4;
      exerciseAdapter<<<1, 32>>>(state, window, 13);
      assert(cudaDeviceSynchronize() == cudaSuccess);
      assert(*error == 0 && qp->cq_sq.cqe_ci == 5);
    } else {
      assert(*error == XPU_NETIO_INVALID_ARGUMENT && qp->sq_rsvd_index == 0 &&
             qp->sq_ready_index == 0 && qp->sq_wqe_pi == 0);
    }
  }
  for (void *p : std::initializer_list<void *>{ctx, qps, qp, sq, cq, fatal,
                                               error, dbr, db, signals,
                                               observed, probe, state, window, remote})
    assert(cudaFree(p) == cudaSuccess);
  std::puts("MOCK PASS: GDA Put(SignalInc), same-QP Write/FAA, post failure "
            "without signal, Read/WaitSignal, timeout, "
            "SignalAdd, PutValue(SignalInc), unequal Window lengths and "
            "source/peer bounds, Put/PutValue/Signal without CQEs, flush "
            "drain/timeout/completion error; no NIC DMA");
  std::puts("MOCK PASS: 512 per-thread SDK writes with and without signals, "
            "17-thread and 2D blocks, independent full and partial warps, "
            "abort, transfer limit, SQ wrap credit success/timeout; no NIC DMA");
  std::puts("MOCK PASS: thread/warp/block put posts once per caller, invalid handles "
            "and peers, invalid batch lane, self put/inline/signal flush; "
            "no NIC DMA");
}

} // namespace GdaSyntheticPutSignal

void runGdaPutSignalTests() { GdaSyntheticPutSignal::run(); }

namespace GdaSyntheticWaitControl {
using PT = PlatformTraits<NvidiaPlatform>;
using Bridge = flagcxXpuNetioNvidiaPlatform;
static_assert(std::is_same<xpu_netio_device_platform, Bridge>::value,
              "SDK must use the FlagCX primitive bridge");

__global__ void waitKernel(flagcxXpuNetioDeviceContext *state, uint64_t **peers,
                           uint64_t *epoch, uint32_t *control, int phase) {
  DeviceAPI::Comm comm{};
  initSyntheticGdaComm(comm, state);
  comm.intraSize = 2;
  comm.barrierPeers = peers;
  comm.epochBuffer = epoch;
  comm.nBarriers = 1;
  PT::CoopBlock block;
  if (block.threadRank() == 0)
    PT::Atomic::store(control + 2, 1u, flagcxDeviceMemoryOrderRelease);
  if (phase == 0) {
    DeviceAPI::Net net(comm, 0);
    net.waitSignal(block, 0, 1, 64, flagcxDeviceMemoryOrderAcquire);
  } else {
    Barrier<DefaultBackend<NvidiaPlatform>, flagcxTeamTagIntra, PT::CoopBlock>
        barrier(block, comm, DeviceAPI::Team{2, 0, 1}, 0);
    barrier.wait(); // Peer 1 never arrives; all 32 threads must still exit.
  }
  if (block.threadRank() == 0)
    PT::Atomic::store(control + 3, 1u, flagcxDeviceMemoryOrderRelease);
}

__global__ void primitiveKernel(uint32_t *a, uint64_t *queue, uint8_t *copy,
                                uint32_t *results) {
  __shared__ __align__(16) uint8_t source[64];
  const unsigned lane = threadIdx.x;
  source[lane] = lane;
  source[lane + 32] = lane + 32;
#if __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
  __syncthreads();
  constexpr uint32_t mask = 0x15; // Physical lanes 0, 2, 4.
  if (mask & (uint32_t{1} << lane)) {
    const auto broadcast = Bridge::warpBroadcast(lane, 4, mask);
    const auto maximum = Bridge::warpMax(lane, mask);
    results[lane] = broadcast == 4 && maximum == 4;
  }
  if (lane == 0) {
    *a = 1;
    assert(Bridge::casScoped<1>(a, 1u, 9u) == 1);
    assert(Bridge::casScoped<1>(a, 1u, 2u) == 9);
    assert(Bridge::maxScoped<1>(a, 12u) == 9);
    assert(Bridge::addScoped<1>(a, 2u) == 12);
    const uint64_t values[2] = {0x123456789abcdef0ULL, 0x9876543210abcdefULL};
    Bridge::storeQueue128(queue, values);
    Bridge::releaseSystem();
    assert(Bridge::loadDma64(queue) == values[0]);
    assert(Bridge::loadDma32(a) == 14);
    assert(Bridge::loadDma8(reinterpret_cast<uint8_t *>(a)) == 14);
    // Generic SDK pointers must preserve Shared and Local source semantics.
    Bridge::copyBytes(copy, source, 64);
    for (int i = 0; i < 64; ++i)
      assert(copy[i] == uint8_t(i));
    for (int i = 0; i < 64; ++i)
      source[i] = 0xa5;
    Bridge::copyBytesAsync<xpu_netio_memory_space::Global,
                           xpu_netio_memory_space::Scratchpad>(source, copy,
                                                               64);
    Bridge::commitAsync<xpu_netio_memory_space::Global,
                        xpu_netio_memory_space::Scratchpad>();
    Bridge::waitAsync<xpu_netio_memory_space::Global,
                      xpu_netio_memory_space::Scratchpad>();
    for (int i = 0; i < 64; ++i)
      assert(source[i] == uint8_t(i));
    alignas(16) uint8_t local[64];
    for (int i = 0; i < 64; ++i)
      local[i] = uint8_t(63 - i);
    Bridge::copyBytes(copy, local, 64);
    for (int i = 0; i < 64; ++i)
      assert(copy[i] == local[i]);
    Bridge::copyBytesAsync<xpu_netio_memory_space::Scratchpad,
                           xpu_netio_memory_space::Global>(copy + 64, source,
                                                          64);
    Bridge::commitAsync<xpu_netio_memory_space::Scratchpad,
                        xpu_netio_memory_space::Global>();
    Bridge::waitAsync<xpu_netio_memory_space::Scratchpad,
                      xpu_netio_memory_space::Global>();
    results[32] = Bridge::clockNs() != 0;
  }
}

void run() {
  uint32_t *host, *control;
  assert(cudaHostAlloc(&host, 4 * sizeof(uint32_t), cudaHostAllocMapped) ==
         cudaSuccess);
  assert(cudaHostGetDevicePointer(&control, host, 0) == cudaSuccess);
  flagcxXpuNetioDeviceContext *state;
  uint64_t **peers, *inboxes, *epoch, *signal;
#define ALLOC(p, n) assert(cudaMallocManaged(&(p), (n)) == cudaSuccess)
  ALLOC(state, sizeof(*state));
  ALLOC(peers, 2 * sizeof(*peers));
  ALLOC(inboxes, 4 * sizeof(*inboxes));
  ALLOC(epoch, sizeof(*epoch));
  ALLOC(signal, sizeof(*signal));
  std::memset(state, 0, sizeof(*state));
  state->contexts = reinterpret_cast<const xpu_netio_device_context_t *>(1);
  state->signalRemote = reinterpret_cast<const xpu_netio_remote_region_t *>(1);
  state->atomicResults.address = 1;
  state->errorFlag = control;
  state->abortFlag = control + 1;
  state->nranks = 2;
  state->signalCount = state->userSignalCount = 1;
  state->signalBuffer = signal;
  peers[0] = inboxes;
  peers[1] = inboxes + 2;
  cudaStream_t stream;
  cudaEvent_t done;
  assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
         cudaSuccess);
  assert(cudaEventCreateWithFlags(&done, cudaEventDisableTiming) ==
         cudaSuccess);
  for (int phase = 0; phase < 3; ++phase) {
    std::memset(host, 0, 4 * sizeof(*host));
    std::memset(inboxes, 0, 4 * sizeof(*inboxes));
    *epoch = *signal = 0;
    state->timeoutNs = phase == 2 ? 5000000000ULL : 2000000ULL;
    waitKernel<<<1, 32, 0, stream>>>(state, peers, epoch, control, phase);
    assert(cudaGetLastError() == cudaSuccess);
    assert(cudaEventRecord(done, stream) == cudaSuccess);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (__atomic_load_n(host + 2, __ATOMIC_ACQUIRE) == 0) {
      assert(std::chrono::steady_clock::now() < deadline);
      std::this_thread::yield();
    }
    if (phase == 2)
      __atomic_store_n(host + 1, 1u, __ATOMIC_RELEASE);
    cudaError_t status;
    while ((status = cudaEventQuery(done)) == cudaErrorNotReady) {
      assert(std::chrono::steady_clock::now() < deadline);
      std::this_thread::yield();
    }
    assert(status == cudaSuccess && host[3] == 1);
    assert(host[0] == (phase == 2 ? XPU_NETIO_ABORTED : XPU_NETIO_TIMEOUT));
    assert(*epoch == 0); // A failed IPC barrier must not commit its epoch.
  }
  uint32_t *atomic, *results;
  uint64_t *queue;
  uint8_t *copy;
  ALLOC(atomic, 4);
  ALLOC(results, 33 * sizeof(*results));
  ALLOC(queue, 16);
  ALLOC(copy, 128);
#undef ALLOC
  std::memset(copy + 64, 0xa5, 64);
  std::memset(results, 0, 33 * sizeof(*results));
  primitiveKernel<<<1, 32>>>(atomic, queue, copy, results);
  assert(cudaDeviceSynchronize() == cudaSuccess);
  assert(results[0] && results[2] && results[4] && results[32]);
  for (unsigned i = 0; i < 64; ++i) {
    assert(copy[i] == 63 - i);
    assert(copy[64 + i] == i);
  }
  for (void *p : {static_cast<void *>(state), static_cast<void *>(peers),
                  static_cast<void *>(inboxes), static_cast<void *>(epoch),
                  static_cast<void *>(signal), static_cast<void *>(atomic),
                  static_cast<void *>(results), static_cast<void *>(queue),
                  static_cast<void *>(copy)})
    assert(cudaFree(p) == cudaSuccess);
  assert(cudaFreeHost(host) == cudaSuccess);
  assert(cudaEventDestroy(done) == cudaSuccess);
  assert(cudaStreamDestroy(stream) == cudaSuccess);
  std::puts(
      "PASS: GDA/IPC timeout, live Host abort, 32-thread exit, CAS old-value, "
      "masked warp, DMA loads, queue store, bulk copy; no NIC DMA");
}

} // namespace GdaSyntheticWaitControl

void runGdaWaitControlTests() { GdaSyntheticWaitControl::run(); }

namespace {

FLAGCX_DEVICE_FUNC size_t
getFlagcxDataTypeSizeDevice(flagcxDataType_t dtype) {
  switch (dtype) {
    case flagcxChar:
      return sizeof(char);
    case flagcxUint8:
      return sizeof(unsigned char);
    case flagcxInt:
      return sizeof(int);
    case flagcxUint32:
      return sizeof(unsigned int);
    case flagcxInt64:
      return sizeof(long long);
    case flagcxUint64:
      return sizeof(unsigned long long);
    case flagcxHalf:
      return 2;
    case flagcxFloat:
      return sizeof(float);
    case flagcxDouble:
      return sizeof(double);
    case flagcxBfloat16:
      return 2;
    default:
      return 0;
  }
}

FLAGCX_DEVICE_INLINE_FUNC void ipcAlltoAll(const flagcxDevMem &sendMem,
                                                const flagcxDevMem &recvMem,
                                                flagcxTeam intra, int intraSize,
                                                int intraBase, int myWorldRank,
                                                size_t chunkSize) {
  size_t nWords = chunkSize / sizeof(uint32_t);
  size_t wordsPerCta =
      (nWords + (size_t)FLAGCX_GRID_DIM_X - 1) / (size_t)FLAGCX_GRID_DIM_X;
  size_t wStart = (size_t)FLAGCX_BLOCK_IDX_X * wordsPerCta;
  size_t wEnd = wStart + wordsPerCta;
  if (wEnd > nWords)
    wEnd = nWords;
  int ctaTid = FLAGCX_THREAD_IDX_X;
  int ctaThreads = FLAGCX_BLOCK_DIM_X;
  for (int lr = 0; lr < intraSize; lr++) {
    int worldPeer = intraBase + lr;
    uint32_t *src = (uint32_t *)flagcxGetLocalPointer(
        sendMem, (size_t)worldPeer * chunkSize);
    uint32_t *dst = (uint32_t *)flagcxGetPeerPointer(
        recvMem, (size_t)myWorldRank * chunkSize, intra, lr);
    for (size_t w = wStart + (size_t)ctaTid; w < wEnd; w += (size_t)ctaThreads)
      dst[w] = src[w];
  }
}

FLAGCX_GLOBAL_FUNC void __launch_bounds__(FLAGCX_DEVICE_THREADS_PER_CTA)
    flagcxGdaTestPutSignalIncKernel(flagcxDevMem sendMem, flagcxDevMem recvMem,
                                    size_t count, flagcxDataType_t datatype,
                                    flagcxDevComm devComm, const void *irComm,
                                    uint64_t *verdict) {
  int nRanks = devComm.getSize();
  int myRank = devComm.getRank();
  int intraSize = devComm.getIntraSize();
  int intraBase = myRank - devComm.getIntraRank();
  flagcxTeam intra = flagcxTeamIntra(devComm);
  int nInterRanks = nRanks - intraSize;
  size_t size = count * getFlagcxDataTypeSizeDevice(datatype);

  if (devComm._nInterPeers > 0) {
    // Hybrid: DevNet for inter + IPC for intra
    flagcxDevNet net(devComm, 0);
    if (irComm && !flagcxDevCommHasNetContexts(*(const flagcxDevComm *)irComm))
      FLAGCX_DEVICE_TRAP();

    flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> bar(
        flagcxCoopBlock(), flagcxTeamTagWorld{}, net, FLAGCX_BLOCK_IDX_X);
    uint64_t s0 = net.readSignal(0);

    bar.sync(flagcxDeviceMemoryOrderRelaxed);

    ipcAlltoAll(sendMem, recvMem, intra, intraSize, intraBase, myRank, size);
    int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
    int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;

    for (int peer = tid; peer < nRanks; peer += nthreads) {
      if (peer >= intraBase && peer < intraBase + intraSize)
        continue;
      if (!irComm) {
        net.put(flagcxTeamWorld(devComm), peer, recvMem, (size_t)myRank * size,
                sendMem, (size_t)peer * size, size, flagcxDevNet_SignalInc{0},
                flagcxDevNet_None{}, flagcxCoopThread{});
        continue;
      }
      flagcxDevPut_RSigInc(irComm, &recvMem, (size_t)myRank * size, &sendMem,
                           (size_t)peer * size, size, FLAGCX_TEAM_WORLD, peer,
                           0, FLAGCX_COOP_THREAD, flagcxDeviceScopeSystem,
                           flagcxDeviceMemoryOrderRelease, 0);
    }

    net.waitSignal(flagcxCoopBlock{}, 0, s0 + (uint64_t)nInterRanks);
    net.flush(flagcxCoopBlock{});

    bar.sync(flagcxDeviceMemoryOrderRelaxed);
    if (verdict && tid == 0)
      *verdict = net.readSignal(0) - s0 == (uint64_t)nInterRanks;
  } else {
    // Single-node: IPC only, no DevNet
    flagcxDevNet net(devComm, FLAGCX_BLOCK_IDX_X);
    flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> bar(
        flagcxCoopBlock(), flagcxTeamTagIntra{}, net, FLAGCX_BLOCK_IDX_X);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
    ipcAlltoAll(sendMem, recvMem, intra, intraSize, intraBase, myRank, size);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
    if (verdict && FLAGCX_THREAD_IDX_X == 0)
      *verdict = 1;
  }
}

FLAGCX_GLOBAL_FUNC void __launch_bounds__(FLAGCX_DEVICE_THREADS_PER_CTA)
    flagcxGdaTestPutSignalAddDecoupledKernel(flagcxDevMem sendMem,
                                             flagcxDevMem recvMem, size_t count,
                                             flagcxDataType_t datatype,
                                             flagcxDevComm devComm) {
  int nRanks = devComm.getSize();
  int myRank = devComm.getRank();
  int intraSize = devComm.getIntraSize();
  int intraBase = myRank - devComm.getIntraRank();
  flagcxTeam intra = flagcxTeamIntra(devComm);
  int nInterRanks = nRanks - intraSize;
  size_t size = count * getFlagcxDataTypeSizeDevice(datatype);

  if (devComm._nInterPeers > 0) {
    flagcxDevNet net(devComm, 0);
    flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> bar(
        flagcxCoopBlock(), flagcxTeamTagWorld{}, net, FLAGCX_BLOCK_IDX_X);
    uint64_t s0 = net.readSignal(0);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
    ipcAlltoAll(sendMem, recvMem, intra, intraSize, intraBase, myRank, size);
    int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
    int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;
    for (int peer = tid; peer < nRanks; peer += nthreads) {
      if (peer >= intraBase && peer < intraBase + intraSize)
        continue;
      net.put(flagcxTeamWorld(devComm), peer, recvMem, (size_t)myRank * size,
              sendMem, (size_t)peer * size, size, flagcxDevNet_None{},
              flagcxDevNet_None{}, flagcxCoopThread{});
      net.signal(flagcxTeamWorld(devComm), peer, flagcxDevNet_SignalAdd{0, 2},
                 flagcxCoopThread{});
    }
    net.waitSignal(flagcxCoopBlock{}, 0, s0 + (uint64_t)nInterRanks * 2);
    net.flush(flagcxCoopBlock{});
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
  } else {
    flagcxDevNet net(devComm, FLAGCX_BLOCK_IDX_X);
    flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> bar(
        flagcxCoopBlock(), flagcxTeamTagIntra{}, net, FLAGCX_BLOCK_IDX_X);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
    ipcAlltoAll(sendMem, recvMem, intra, intraSize, intraBase, myRank, size);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
  }
}

FLAGCX_GLOBAL_FUNC void __launch_bounds__(FLAGCX_DEVICE_THREADS_PER_CTA)
    flagcxGdaTestFlushDecoupleKernel(flagcxDevMem sendMem, flagcxDevMem recvMem,
                                     size_t count, flagcxDataType_t datatype,
                                     flagcxDevComm devComm) {
  int nRanks = devComm.getSize();
  int myRank = devComm.getRank();
  int intraSize = devComm.getIntraSize();
  int intraBase = myRank - devComm.getIntraRank();
  flagcxTeam intra = flagcxTeamIntra(devComm);
  int nInterRanks = nRanks - intraSize;
  size_t size = count * getFlagcxDataTypeSizeDevice(datatype);

  if (devComm._nInterPeers > 0) {
    flagcxDevNet net(devComm, 0);
    flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> bar(
        flagcxCoopBlock(), flagcxTeamTagWorld{}, net, FLAGCX_BLOCK_IDX_X);
    uint64_t s0 = net.readSignal(0);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);

    // IPC for intra peers
    ipcAlltoAll(sendMem, recvMem, intra, intraSize, intraBase, myRank, size);

    // DevNet puts (None,None) for inter peers only
    int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
    int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;
    for (int peer = tid; peer < nRanks; peer += nthreads) {
      if (peer >= intraBase && peer < intraBase + intraSize)
        continue;
      net.put(flagcxTeamWorld(devComm), peer, recvMem, (size_t)myRank * size,
              sendMem, (size_t)peer * size, size, flagcxDevNet_None{},
              flagcxDevNet_None{}, flagcxCoopThread{});
    }
    net.flush(flagcxCoopBlock{});

    // Signal inter peers only
    for (int peer = tid; peer < nRanks; peer += nthreads) {
      if (peer >= intraBase && peer < intraBase + intraSize)
        continue;
      net.signal(flagcxTeamWorld(devComm), peer, flagcxDevNet_SignalInc{0},
                 flagcxCoopThread{});
    }
    net.waitSignal(flagcxCoopBlock{}, 0, s0 + (uint64_t)nInterRanks);
    net.flush(flagcxCoopBlock{});
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
  } else {
    flagcxDevNet net(devComm, FLAGCX_BLOCK_IDX_X);
    flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> bar(
        flagcxCoopBlock(), flagcxTeamTagIntra{}, net, FLAGCX_BLOCK_IDX_X);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
    ipcAlltoAll(sendMem, recvMem, intra, intraSize, intraBase, myRank, size);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
  }
}

FLAGCX_GLOBAL_FUNC void __launch_bounds__(FLAGCX_DEVICE_THREADS_PER_CTA)
    flagcxGdaTestPutValueKernel(flagcxDevMem recvMem, flagcxDevComm devComm,
                                size_t putValBase) {
  int nRanks = devComm.getSize();
  int myRank = devComm.getRank();
  int intraSize = devComm.getIntraSize();
  int intraBase = myRank - devComm.getIntraRank();
  flagcxTeam intra = flagcxTeamIntra(devComm);
  int nInterRanks = nRanks - intraSize;
  int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
  int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;

  if (devComm._nInterPeers > 0) {
    flagcxDevNet net(devComm, 0);
    flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> bar(
        flagcxCoopBlock(), flagcxTeamTagWorld{}, net, FLAGCX_BLOCK_IDX_X);
    uint64_t s1 = net.readSignal(1);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
    for (int peer = tid; peer < nRanks; peer += nthreads) {
      uint64_t val = (uint64_t)myRank * 1000u + (uint64_t)peer;
      if (peer >= intraBase && peer < intraBase + intraSize) {
        // IPC: direct write to peer's recvBuff
        int lr = peer - intraBase;
        uint64_t *dst = (uint64_t *)flagcxGetPeerPointer(
            recvMem, putValBase + (size_t)myRank * sizeof(uint64_t), intra, lr);
        *dst = val;
      } else {
        net.putValue(flagcxTeamWorld(devComm), peer, recvMem,
                     putValBase + (size_t)myRank * sizeof(uint64_t), val,
                     flagcxDevNet_SignalInc{1}, flagcxCoopThread{});
      }
    }
    if (nInterRanks > 0)
      net.waitSignal(flagcxCoopBlock{}, 1, s1 + (uint64_t)nInterRanks);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
  } else {
    flagcxDevNet net(devComm, FLAGCX_BLOCK_IDX_X);
    flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> bar(
        flagcxCoopBlock(), flagcxTeamTagIntra{}, net, FLAGCX_BLOCK_IDX_X);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
    for (int peer = tid; peer < nRanks; peer += nthreads) {
      uint64_t val = (uint64_t)myRank * 1000u + (uint64_t)peer;
      int lr = peer - intraBase;
      uint64_t *dst = (uint64_t *)flagcxGetPeerPointer(
          recvMem, putValBase + (size_t)myRank * sizeof(uint64_t), intra, lr);
      *dst = val;
    }
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
  }
}

FLAGCX_GLOBAL_FUNC void __launch_bounds__(FLAGCX_DEVICE_THREADS_PER_CTA)
    flagcxGdaTestSignalKernel(flagcxDevComm devComm) {
  int nRanks = devComm.getSize();
  int myRank = devComm.getRank();
  int intraSize = devComm.getIntraSize();
  int intraBase = myRank - devComm.getIntraRank();
  int nInterRanks = nRanks - intraSize;

  if (devComm._nInterPeers > 0) {
    flagcxDevNet net(devComm, 0);
    flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> bar(
        flagcxCoopBlock(), flagcxTeamTagWorld{}, net, FLAGCX_BLOCK_IDX_X);
    uint64_t s1 = net.readSignal(1);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
    int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
    int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;
    for (int peer = tid; peer < nRanks; peer += nthreads)
      if (peer != myRank &&
          (peer < intraBase || peer >= intraBase + intraSize)) {
        net.signal(flagcxTeamWorld(devComm), peer, flagcxDevNet_SignalInc{1},
                   flagcxCoopThread{});
        net.signal(flagcxTeamWorld(devComm), peer, flagcxDevNet_SignalAdd{1, 2},
                   flagcxCoopThread{});
      }
    if (nInterRanks > 0)
      net.waitSignal(flagcxCoopBlock{}, 1, s1 + 3 * (uint64_t)nInterRanks);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
  } else {
    flagcxDevNet net(devComm, FLAGCX_BLOCK_IDX_X);
    flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> bar(
        flagcxCoopBlock(), flagcxTeamTagIntra{}, net, FLAGCX_BLOCK_IDX_X);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
  }
}

FLAGCX_GLOBAL_FUNC void __launch_bounds__(FLAGCX_DEVICE_THREADS_PER_CTA)
    flagcxGdaTestWaitSignalFlushKernel(flagcxDevComm devComm) {
  int nRanks = devComm.getSize();
  int myRank = devComm.getRank();
  int intraSize = devComm.getIntraSize();
  int intraBase = myRank - devComm.getIntraRank();
  int nInterRanks = nRanks - intraSize;

  if (devComm._nInterPeers > 0) {
    flagcxDevNet net(devComm, 0);
    flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> bar(
        flagcxCoopBlock(), flagcxTeamTagWorld{}, net, FLAGCX_BLOCK_IDX_X);

    // Signals accumulate across launches; reset is unsupported by GDA.
    uint64_t s0 = net.readSignal(0);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);

    // Signal all inter peers
    int tid = FLAGCX_THREAD_IDX_X + FLAGCX_BLOCK_IDX_X * FLAGCX_BLOCK_DIM_X;
    int nthreads = FLAGCX_BLOCK_DIM_X * FLAGCX_GRID_DIM_X;
    for (int peer = tid; peer < nRanks; peer += nthreads)
      if (peer < intraBase || peer >= intraBase + intraSize)
        net.signal(flagcxTeamWorld(devComm), peer, flagcxDevNet_SignalInc{0},
                   flagcxCoopThread{});

    // Wait for signals from all inter peers
    if (nInterRanks > 0)
      net.waitSignal(flagcxCoopBlock{}, 0, s0 + (uint64_t)nInterRanks);

    // Flush
    net.flush(flagcxCoopBlock{});

    bar.sync(flagcxDeviceMemoryOrderRelaxed);
  } else {
    flagcxDevNet net(devComm, FLAGCX_BLOCK_IDX_X);
    flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> bar(
        flagcxCoopBlock(), flagcxTeamTagIntra{}, net, FLAGCX_BLOCK_IDX_X);
    bar.sync(flagcxDeviceMemoryOrderRelaxed);
  }
}

FLAGCX_GLOBAL_FUNC void __launch_bounds__(FLAGCX_DEVICE_THREADS_PER_CTA)
    flagcxGdaTestInterBarrierKernel(flagcxDevComm devComm, int *results,
                                    int nIters) {
  if (devComm._nInterPeers > 0) {
    flagcxDevNet net(devComm, 0);
    flagcxTeam team = flagcxTeamInter(devComm);
    flagcxDevBarrier<flagcxTeamTagInter, flagcxCoopBlock> bar(
        flagcxCoopBlock(), net, team, FLAGCX_BLOCK_IDX_X);

    for (int i = 0; i < nIters; i++) {
      bar.sync(flagcxDeviceMemoryOrderAcqRel);
    }

    if (FLAGCX_THREAD_IDX_X == 0 && FLAGCX_BLOCK_IDX_X == 0)
      results[0] = 1; // success
  } else {
    if (FLAGCX_THREAD_IDX_X == 0 && FLAGCX_BLOCK_IDX_X == 0)
      results[0] = -1; // no inter peers, skip
  }
}

FLAGCX_GLOBAL_FUNC void __launch_bounds__(FLAGCX_DEVICE_THREADS_PER_CTA)
    flagcxGdaTestWorldBarrierKernel(flagcxDevComm devComm, int *results) {
  if (devComm._nInterPeers > 0) {
    flagcxDevNet net(devComm, 0);
    flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> bar(
        flagcxCoopBlock(), flagcxTeamTagWorld{}, net, FLAGCX_BLOCK_IDX_X);

    // Test sync
    bar.sync(flagcxDeviceMemoryOrderAcqRel);

    if (FLAGCX_THREAD_IDX_X == 0 && FLAGCX_BLOCK_IDX_X == 0)
      results[0] = 1; // success
  } else {
    // Single-node: use intra barrier as world barrier
    flagcxDevNet net(devComm, FLAGCX_BLOCK_IDX_X);
    flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> bar(
        flagcxCoopBlock(), flagcxTeamTagIntra{}, net, FLAGCX_BLOCK_IDX_X);

    bar.sync(flagcxDeviceMemoryOrderAcqRel);

    if (FLAGCX_THREAD_IDX_X == 0 && FLAGCX_BLOCK_IDX_X == 0)
      results[0] = 1;
  }
}

FLAGCX_GLOBAL_FUNC void __launch_bounds__(1)
    flagcxGdaGetFromCommKernel(flagcxDevComm devComm, int *results) {
  flagcxDevNet net(devComm, 0);
  results[0] = (devComm.getContextCount() > 0 && net.isValid()) ? 1 : 0;
  results[1] = devComm.getIntraSize();
}

FLAGCX_GLOBAL_FUNC void
flagcxInterGdaAlltoAllKernel(flagcxDevMem send, flagcxDevMem recv,
                             size_t bytesPerPeer, size_t chunkBytes,
                             flagcxDevComm comm, uint32_t *errorFlag,
                             flagcxNetGdaVisibilityResult *validation) {
  // One CTA owns context 0 and Barrier channel 0.
  const int rank = comm.getRank();
  const int nranks = comm.getSize();
  if (nranks <= 0 || rank < 0 || rank >= nranks ||
      comm.getContextCount() <= 0 || comm._commBase.interBarrierCount <= 0 ||
      comm._commBase.barrierSignalBase <= 0 ||
      bytesPerPeer > SIZE_MAX / static_cast<size_t>(nranks) ||
      errorFlag == nullptr || chunkBytes == 0) {
    FLAGCX_DEVICE_TRAP();
    return;
  }

  flagcxCoopBlock block;
  flagcxDevNet net(comm, 0);
  if (!net.isValid() || !net.context().useGda) {
    FLAGCX_DEVICE_TRAP();
    return;
  }

  const flagcxTeam team = flagcxTeamWorld(comm);
  const size_t rankOffset = static_cast<size_t>(rank) * bytesPerPeer;
  const uint64_t before = net.readSignal(0);
  const uint64_t chunks =
      bytesPerPeer == 0 ? 0 : (bytesPerPeer - 1) / chunkBytes + 1;
  if (chunks &&
      static_cast<uint64_t>(nranks - 1) > (UINT64_MAX - before) / chunks) {
    FLAGCX_DEVICE_TRAP();
    return;
  }
  const uint64_t expected = before + chunks * static_cast<uint64_t>(nranks - 1);
  const size_t totalBytes = bytesPerPeer * static_cast<size_t>(nranks);
  if (validation != nullptr) {
    uint64_t sum = 0;
    const uint8_t *recvBytes = static_cast<const uint8_t *>(recv.getRawPtr());
    for (size_t i = block.threadRank(); i < totalBytes; i += block.size())
      sum += DeviceAPI::CoopOps::load<uint8_t, Scalar, flagcxDeviceMemoryGlobal,
                                      flagcxDeviceMemoryOrderWeak>(
          DeviceAPI::CoopThread{}, recvBytes + i);
    DeviceAPI::Atomic::fetchAdd(&validation->preReadChecksum, sum,
                                flagcxDeviceMemoryOrderRelaxed);
    block.sync();
  }

  if (bytesPerPeer != 0) {
    uint8_t *dst = static_cast<uint8_t *>(recv.getRawPtr());
    const uint8_t *src = static_cast<const uint8_t *>(send.getRawPtr());
    if (dst == nullptr || src == nullptr) {
      FLAGCX_DEVICE_TRAP();
      return;
    }
    DeviceAPI::CoopOps::copy(block._base, dst + rankOffset, src + rankOffset,
                             bytesPerPeer);
  }
  block.sync();

  flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> barrier(
      block, flagcxTeamTagWorld{}, net, 0);
  // All ranks must finish stream-ordered buffer initialization before a peer
  // can post a write. Reuse this channel for the completion rendezvous below.
  barrier.sync(flagcxDeviceMemoryOrderAcqRel, flagcxDevNetFenceLevel::Relaxed);

  if (DeviceAPI::Atomic::load(errorFlag, flagcxDeviceMemoryOrderAcquire) != 0)
    return;

  // The first thread submits each peer's chunks in order. The GDA adapter
  // maps each Net::put to the peer's QP and reports posting failures.
  if (block.threadRank() == 0 && bytesPerPeer != 0) {
    for (int peer = 0; peer < nranks; ++peer) {
      if (peer == rank)
        continue;
      const size_t peerOffset = static_cast<size_t>(peer) * bytesPerPeer;
      for (size_t done = 0; done < bytesPerPeer;) {
        const size_t remaining = bytesPerPeer - done;
        const size_t bytes = remaining < chunkBytes ? remaining : chunkBytes;
        net.put(team, peer, recv, rankOffset + done, send, peerOffset + done,
                bytes, flagcxDevNet_SignalInc{0}, flagcxDevNet_None{},
                flagcxCoopThread{});
        if (DeviceAPI::Atomic::load(errorFlag,
                                    flagcxDeviceMemoryOrderAcquire) != 0)
          break;
        done += bytes;
      }
      if (DeviceAPI::Atomic::load(errorFlag, flagcxDeviceMemoryOrderAcquire) !=
          0)
        break;
    }
  }
  block.sync();
  if (DeviceAPI::Atomic::load(errorFlag, flagcxDeviceMemoryOrderAcquire) != 0)
    return;

  net.waitSignal(block, 0, expected);
  if (DeviceAPI::Atomic::load(errorFlag, flagcxDeviceMemoryOrderAcquire) != 0)
    return;
  // Ordinary cached loads immediately after the data notification, before
  // flush or the final Barrier, detect stale data and stale cache lines.
  if (validation != nullptr) {
    uint64_t checked = 0, mismatches = 0;
    const uint8_t *recvBytes = static_cast<const uint8_t *>(recv.getRawPtr());
    for (size_t i = block.threadRank(); i < totalBytes; i += block.size()) {
      const int source = static_cast<int>(i / bytesPerPeer);
      const size_t element = (i % bytesPerPeer) / sizeof(float);
      const float wanted = static_cast<float>(source * 1000 + rank * 100 +
                                              static_cast<int>(element));
      const uint8_t byte =
          reinterpret_cast<const uint8_t *>(&wanted)[i % sizeof(float)];
      const uint8_t actual =
          DeviceAPI::CoopOps::load<uint8_t, Scalar, flagcxDeviceMemoryGlobal,
                                   flagcxDeviceMemoryOrderWeak>(
              DeviceAPI::CoopThread{}, recvBytes + i);
      ++checked;
      if (actual != byte) {
        ++mismatches;
        uint64_t empty = UINT64_MAX;
        DeviceAPI::Atomic::compareExchange(&validation->firstMismatchOffset,
                                           empty, static_cast<uint64_t>(i),
                                           flagcxDeviceMemoryOrderRelaxed);
      }
    }
    DeviceAPI::Atomic::fetchAdd(&validation->checkedBytes, checked,
                                flagcxDeviceMemoryOrderRelaxed);
    DeviceAPI::Atomic::fetchAdd(&validation->mismatchCount, mismatches,
                                flagcxDeviceMemoryOrderRelaxed);
    block.sync();
  }
  net.flush(block);
  barrier.sync(flagcxDeviceMemoryOrderAcqRel, flagcxDevNetFenceLevel::Relaxed);
}

} // namespace

flagcxResult_t
launchKernelGdaPutSignalInc(flagcxDevMem_t sendMem, flagcxDevMem_t recvMem,
                            size_t count, flagcxDataType_t datatype,
                            flagcxDevComm_t devComm, flagcxStream_t stream,
                            const void *irComm, uint64_t *verdict) {
  if (!devComm || !stream || !devComm->netUseGda ||
      devComm->contextCount != 1 || !devComm->gdaDeviceContext)
    return flagcxInvalidArgument;
  if (!sendMem || !recvMem)
    return flagcxInvalidArgument;
  flagcxDevComm dc(*devComm);
  flagcxDevMem sm(*sendMem), rm(*recvMem);

  flagcxGdaTestPutSignalIncKernel<<<1, FLAGCX_DEVICE_THREADS_PER_CTA, 0,
                                    *(cudaStream_t *)stream>>>(
      sm, rm, count, datatype, dc, irComm, verdict);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return flagcxUnhandledDeviceError;
  }
  return flagcxSuccess;
}

flagcxResult_t launchKernelGdaPutSignalAdd(flagcxDevMem_t sendMem,
                                           flagcxDevMem_t recvMem, size_t count,
                                           flagcxDataType_t datatype,
                                           flagcxDevComm_t devComm,
                                           flagcxStream_t stream) {
  if (!devComm || !stream || !devComm->netUseGda ||
      devComm->contextCount != 1 || !devComm->gdaDeviceContext)
    return flagcxInvalidArgument;
  if (!sendMem || !recvMem)
    return flagcxInvalidArgument;
  flagcxDevComm dc(*devComm);
  flagcxDevMem sm(*sendMem), rm(*recvMem);
  flagcxGdaTestPutSignalAddDecoupledKernel<<<1, FLAGCX_DEVICE_THREADS_PER_CTA,
                                             0, *(cudaStream_t *)stream>>>(
      sm, rm, count, datatype, dc);
  cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? flagcxSuccess : flagcxUnhandledDeviceError;
}

flagcxResult_t
launchKernelGdaFlushDecouple(flagcxDevMem_t sendMem, flagcxDevMem_t recvMem,
                             size_t count, flagcxDataType_t datatype,
                             flagcxDevComm_t devComm, flagcxStream_t stream) {
  if (!devComm || !stream || !devComm->netUseGda ||
      devComm->contextCount != 1 || !devComm->gdaDeviceContext)
    return flagcxInvalidArgument;
  if (!sendMem || !recvMem)
    return flagcxInvalidArgument;
  flagcxDevComm dc(*devComm);
  flagcxDevMem sm(*sendMem), rm(*recvMem);
  flagcxGdaTestFlushDecoupleKernel<<<1, FLAGCX_DEVICE_THREADS_PER_CTA, 0,
                                     *(cudaStream_t *)stream>>>(sm, rm, count,
                                                                datatype, dc);
  cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? flagcxSuccess : flagcxUnhandledDeviceError;
}

flagcxResult_t launchKernelGdaPutValue(flagcxDevMem_t recvMem,
                                       flagcxDevComm_t devComm,
                                       flagcxStream_t stream,
                                       size_t putValBase) {
  if (!devComm || !stream || !devComm->netUseGda ||
      devComm->contextCount != 1 || !devComm->gdaDeviceContext)
    return flagcxInvalidArgument;
  if (!recvMem)
    return flagcxInvalidArgument;
  flagcxDevComm dc(*devComm);
  flagcxDevMem rm(*recvMem);
  flagcxGdaTestPutValueKernel<<<1, FLAGCX_DEVICE_THREADS_PER_CTA, 0,
                                *(cudaStream_t *)stream>>>(rm, dc, putValBase);
  cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? flagcxSuccess : flagcxUnhandledDeviceError;
}

flagcxResult_t launchKernelGdaSignal(flagcxDevComm_t devComm,
                                     flagcxStream_t stream) {
  if (!devComm || !stream || !devComm->netUseGda ||
      devComm->contextCount != 1 || !devComm->gdaDeviceContext)
    return flagcxInvalidArgument;
  flagcxDevComm dc(*devComm);
  flagcxGdaTestSignalKernel<<<1, FLAGCX_DEVICE_THREADS_PER_CTA, 0,
                              *(cudaStream_t *)stream>>>(dc);
  cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? flagcxSuccess : flagcxUnhandledDeviceError;
}

flagcxResult_t launchKernelGdaWaitSignalFlush(flagcxDevComm_t devComm,
                                              flagcxStream_t stream) {
  if (!devComm || !stream || !devComm->netUseGda ||
      devComm->contextCount != 1 || !devComm->gdaDeviceContext)
    return flagcxInvalidArgument;
  flagcxDevComm dc(*devComm);
  flagcxGdaTestWaitSignalFlushKernel<<<1, FLAGCX_DEVICE_THREADS_PER_CTA, 0,
                                       *(cudaStream_t *)stream>>>(dc);
  cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? flagcxSuccess : flagcxUnhandledDeviceError;
}

flagcxResult_t launchKernelGdaInterBarrier(flagcxDevComm_t devComm,
                                           int *results, int nIters,
                                           flagcxStream_t stream) {
  if (!devComm || !stream || !devComm->netUseGda ||
      devComm->contextCount != 1 || !devComm->gdaDeviceContext)
    return flagcxInvalidArgument;
  if (!results)
    return flagcxInvalidArgument;
  flagcxDevComm dc(*devComm);
  flagcxGdaTestInterBarrierKernel<<<1, FLAGCX_DEVICE_THREADS_PER_CTA, 0,
                                    *(cudaStream_t *)stream>>>(dc, results,
                                                               nIters);
  cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? flagcxSuccess : flagcxUnhandledDeviceError;
}

flagcxResult_t launchKernelGdaWorldBarrier(flagcxDevComm_t devComm,
                                           int *results,
                                           flagcxStream_t stream) {
  if (!devComm || !stream || !devComm->netUseGda ||
      devComm->contextCount != 1 || !devComm->gdaDeviceContext)
    return flagcxInvalidArgument;
  if (!results)
    return flagcxInvalidArgument;
  flagcxDevComm dc(*devComm);
  flagcxGdaTestWorldBarrierKernel<<<1, FLAGCX_DEVICE_THREADS_PER_CTA, 0,
                                    *(cudaStream_t *)stream>>>(dc, results);
  cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? flagcxSuccess : flagcxUnhandledDeviceError;
}

flagcxResult_t launchKernelGdaGetFromComm(flagcxDevComm_t devComm, int *results,
                                          flagcxStream_t stream) {
  if (!devComm || !stream || !devComm->netUseGda ||
      devComm->contextCount != 1 || !devComm->gdaDeviceContext)
    return flagcxInvalidArgument;
  if (!results)
    return flagcxInvalidArgument;
  flagcxDevComm dc(*devComm);
  flagcxGdaGetFromCommKernel<<<1, 1, 0, *(cudaStream_t *)stream>>>(dc, results);
  cudaError_t err = cudaGetLastError();
  return err == cudaSuccess ? flagcxSuccess : flagcxUnhandledDeviceError;
}

flagcxResult_t launchKernelGdaAlltoAll(
    flagcxDevMem_t sendMem, flagcxDevMem_t recvMem, size_t count,
    flagcxDataType_t datatype, flagcxDevComm_t devComm, flagcxStream_t stream,
    size_t requestedChunk, flagcxNetGdaVisibilityResult *validation) {
  if (!sendMem || !recvMem || !devComm || !stream || !devComm->netUseGda ||
      devComm->contextCount != 1 || devComm->gdaDeviceContext == nullptr ||
      (validation && datatype != flagcxFloat))
    return flagcxInvalidArgument;
  flagcxDevComm dc(*devComm);
  flagcxDevMem sm(*sendMem), rm(*recvMem);
  const size_t elementSize = getFlagcxDataTypeSize(datatype);
  if (elementSize == 0 || count > SIZE_MAX / elementSize ||
      devComm->interBarrierCount <= 0 || devComm->barrierSignalBase <= 0)
    return flagcxInvalidArgument;
  const size_t bytes = count * elementSize;
  unsigned capabilities = 0, alignment = 0;
  uint64_t maxChunkBytes = 0;
  uint32_t *errorFlag = nullptr;
  FLAGCXCHECK(XpuNetioGda::queryComm(devComm, &capabilities, &errorFlag,
                                     &maxChunkBytes, &alignment));
  const unsigned required = DefaultNetGdaPut | DefaultNetGdaSignal |
                            DefaultNetGdaSignalCompletion | DefaultNetGdaFlush |
                            DefaultNetGdaBarrier;
  if ((capabilities & required) != required)
    return flagcxNotSupported;
  if (alignment == 0 || maxChunkBytes < alignment || bytes % alignment != 0 ||
      errorFlag == nullptr)
    return flagcxNotSupported;
  const size_t maxChunk = static_cast<size_t>(
      (std::min<uint64_t>(maxChunkBytes, bytes) / alignment) * alignment);
  const size_t chunkBytes = requestedChunk == 0 ? maxChunk : requestedChunk;
  if (chunkBytes == 0 || chunkBytes > maxChunk || chunkBytes % alignment != 0)
    return flagcxInvalidArgument;
  flagcxInterGdaAlltoAllKernel<<<1, FLAGCX_DEVICE_THREADS_PER_CTA, 0,
                                 *(cudaStream_t *)stream>>>(
      sm, rm, bytes, chunkBytes, dc, errorFlag, validation);
  return cudaGetLastError() == cudaSuccess ? flagcxSuccess
                                           : flagcxUnhandledDeviceError;
}
