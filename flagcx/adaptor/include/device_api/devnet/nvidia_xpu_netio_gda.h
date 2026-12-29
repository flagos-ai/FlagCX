/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * NVIDIA default GDA dispatch through the installed XPU NetIO device SDK.
 ************************************************************************/

#ifndef FLAGCX_NVIDIA_XPU_NETIO_GDA_H_
#define FLAGCX_NVIDIA_XPU_NETIO_GDA_H_

#include "xpu_netio_gda_view.h"

#if defined(__CUDACC__)
#define XPU_NETIO_DEVICE_PLATFORM_HEADER                                       \
  "device_api/devnet/nvidia_xpu_netio_platform.cuh"
#include <xpu_netio/device_api.cuh>
#undef XPU_NETIO_DEVICE_PLATFORM_HEADER
#endif

#include <type_traits>

template <>
struct DefaultNetProvider<NvidiaPlatform> {
  using Api = CommTraits<DefaultBackend<NvidiaPlatform>>;
  using Net = typename Api::Net;
  using Team = typename Api::Team;
  using Window = typename Api::Window;
  using Atomic = typename PlatformTraits<NvidiaPlatform>::Atomic;
  using Clock = typename PlatformTraits<NvidiaPlatform>::Clock;

  static constexpr bool isGda = true;

  // The r4 MLX5 profile has no target-visibility or strong-signal guarantee.
  // Only arrival synchronization may be selected by this adapter.
  FLAGCX_DEVICE_INLINE_FUNC static bool
  supportsBarrierFence(DefaultNetContext, flagcxDevNetFenceLevel fence) {
    return fence == flagcxDevNetFenceLevel::Relaxed;
  }

  FLAGCX_DEVICE_INLINE_FUNC static uint64_t
  beginBarrierWait(DefaultNetContext ctx) {
    return ctx.handle != nullptr ? Clock::now() : 0;
  }

  FLAGCX_DEVICE_INLINE_FUNC static bool
  continueBarrierWait(DefaultNetContext ctx, uint64_t start) {
#if defined(__CUDACC__)
    if (ctx.handle == nullptr)
      return true;
    const auto &state = view(ctx);
    if (!ready(state))
      return false;
    if (Clock::elapsedNs(start, Clock::now()) >= state.timeoutNs) {
      fail(state, XPU_NETIO_TIMEOUT);
      return false;
    }
#endif
    return true;
  }

  template <typename NetT>
  FLAGCX_DEVICE_INLINE_FUNC static bool isValid(DefaultNetContext ctx,
                                                const NetT &, bool = false) {
#if defined(__CUDA_ARCH__)
    const auto *view =
        static_cast<const flagcxXpuNetioDeviceContext *>(ctx.handle);
    return flagcxDevNetResourceSharingModeValid(ctx.resourceSharingMode) &&
           ctx.contextId == 0 && view != nullptr && view->contexts != nullptr &&
           view->signalRemote != nullptr && view->signalBuffer != nullptr &&
           view->errorFlag != nullptr && view->atomicResults.address != 0 &&
           view->rank < view->nranks &&
           view->userSignalCount <= view->signalCount;
#else
    return flagcxDevNetResourceSharingModeValid(ctx.resourceSharingMode) &&
           ctx.handle != nullptr;
#endif
  }

  template <typename Operation, typename... Args>
  FLAGCX_DEVICE_INLINE_FUNC static auto call(DefaultNetContext ctx,
                                             Args &&...args)
      -> decltype(DefaultNetProxyApi<Operation>::call(
          ctx, static_cast<Args &&>(args)...)) {
#if defined(__CUDACC__)
    return dispatch(static_cast<Operation *>(nullptr), ctx,
                    static_cast<Args &&>(args)...);
#else
    typedef decltype(DefaultNetProxyApi<Operation>::call(
        ctx, static_cast<Args &&>(args)...)) Result;
    return Unsupported<Result>::run();
#endif
  }

  // bindDevMem accepts only full registrations. Each rank publishes its
  // own length, independent of the source rank's allocation or locality.
  FLAGCX_DEVICE_INLINE_FUNC static bool
  validDestination(const void *handle, int worldPeer, uint32_t nranks,
                   size_t offset, size_t bytes) {
    const auto *target =
        static_cast<const flagcxXpuNetioDeviceWindow *>(handle);
    return worldPeer >= 0 && static_cast<uint32_t>(worldPeer) < nranks &&
           target && target->remote &&
           flagcxValidRange(offset, bytes, target->remote[worldPeer].length);
  }

#if defined(__CUDACC__)
  FLAGCX_DEVICE_INLINE_FUNC static bool
  validIrValueDestination(DefaultNetContext ctx, const Window &dst,
                          int worldPeer, size_t offset) {
    return validDestination(dst.netDeviceHandle, worldPeer, view(ctx).nranks,
                            offset, sizeof(uint64_t));
  }

  // IR describes a single operation per group. A Net write batch, in
  // contrast, consumes one request per lane. Reject unsupported group puts
  // before any direct stores, including when some lanes failed preflight.
  FLAGCX_DEVICE_INLINE_FUNC static bool validateIrWrite(DefaultNetContext ctx,
                                                        bool valid, bool direct,
                                                        bool value, bool warp,
                                                        bool block) {
    const auto &state = view(ctx);
    bool allDirect = direct, allNet = !direct, allValid = valid;
    if (warp) {
      const uint32_t mask = __ballot_sync(0xffffffffu, true);
      allDirect = xpu_netio_device_platform::warpAll(direct, mask);
      if (value && !allDirect)
        allNet = xpu_netio_device_platform::warpAll(!direct, mask);
      allValid = xpu_netio_device_platform::warpAll(valid, mask);
    } else if (block) {
      allDirect = xpu_netio_device_platform::blockAll(direct);
      if (value && !allDirect)
        allNet = xpu_netio_device_platform::blockAll(!direct);
      allValid = xpu_netio_device_platform::blockAll(valid);
    }
    if (!value && (warp || block) && !allDirect) {
      fail(state, XPU_NETIO_UNSUPPORTED);
      return false;
    }
    if (!allValid || (!allDirect && !allNet)) {
      fail(state, XPU_NETIO_INVALID_ARGUMENT);
      return false;
    }
    return true;
  }
#endif

private:
  template <typename Result>
  struct Unsupported {
    FLAGCX_DEVICE_INLINE_FUNC static Result run() {
      FLAGCX_DEVICE_TRAP();
      return Result{};
    }
  };

#if defined(__CUDACC__)
  template <typename Operation, typename... Args>
  FLAGCX_DEVICE_INLINE_FUNC static auto
  dispatch(Operation *, DefaultNetContext ctx, Args &&...args)
      -> decltype(DefaultNetProxyApi<Operation>::call(
          ctx, static_cast<Args &&>(args)...)) {
    using Result = decltype(DefaultNetProxyApi<Operation>::call(
        ctx, static_cast<Args &&>(args)...));
    return Unsupported<Result>::run();
  }

  template <typename... Args>
  FLAGCX_DEVICE_INLINE_FUNC static void
  dispatch(Net::PutOp *, DefaultNetContext ctx, Args &&...args) {
    return put(ctx, static_cast<Args &&>(args)...);
  }

  template <typename... Args>
  FLAGCX_DEVICE_INLINE_FUNC static void
  dispatch(Net::PutValueOp *, DefaultNetContext ctx, Args &&...args) {
    return putValue(ctx, static_cast<Args &&>(args)...);
  }

  template <typename... Args>
  FLAGCX_DEVICE_INLINE_FUNC static void
  dispatch(Net::FlushOp *, DefaultNetContext ctx, Args &&...args) {
    return flush(ctx, static_cast<Args &&>(args)...);
  }

  template <typename... Args>
  FLAGCX_DEVICE_INLINE_FUNC static void
  dispatch(Net::SignalOp *, DefaultNetContext ctx, Args &&...args) {
    return signal(ctx, static_cast<Args &&>(args)...);
  }

  template <typename... Args>
  FLAGCX_DEVICE_INLINE_FUNC static void
  dispatch(Net::WaitSignalOp *, DefaultNetContext ctx, Args &&...args) {
    return waitSignal(ctx, static_cast<Args &&>(args)...);
  }

  template <typename... Args>
  FLAGCX_DEVICE_INLINE_FUNC static uint64_t
  dispatch(Net::ReadSignalOp *, DefaultNetContext ctx, Args &&...args) {
    return readSignal(ctx, static_cast<Args &&>(args)...);
  }

  // Sharing describes all callers of this QP, independently of the Coop
  // executing one operation. Unsupported narrow modes keep GPU protection.
  FLAGCX_DEVICE_INLINE_FUNC static uint32_t
  sharingFlags(DefaultNetContext ctx,
               const flagcxXpuNetioDeviceContext &state) {
    const uint64_t supported = state.contexts[0].sharing_bits;
    switch (ctx.resourceSharingMode) {
      case flagcxDevNetResourceSharingThread:
        if (supported & XPU_NETIO_SHARING_THREAD)
          return XPU_NETIO_OP_FLAG_SHARING_THREAD;
        return XPU_NETIO_OP_FLAG_SHARING_GPU;
      case flagcxDevNetResourceSharingBlock:
        if (supported & XPU_NETIO_SHARING_CTA)
          return XPU_NETIO_OP_FLAG_SHARING_CTA;
        return XPU_NETIO_OP_FLAG_SHARING_GPU;
      case flagcxDevNetResourceSharingDevice:
        return XPU_NETIO_OP_FLAG_SHARING_GPU;
      default:
        FLAGCX_DEVICE_TRAP();
        return 0;
    }
  }

  struct ThreadCoop {
    __device__ uint32_t thread_rank() const { return 0; }
    __device__ uint32_t size() const { return 1; }
    __device__ uint32_t broadcast(uint32_t value, int) const { return value; }
    __device__ void sync() const {}
  };

  FLAGCX_DEVICE_INLINE_FUNC static const flagcxXpuNetioDeviceContext &
  view(DefaultNetContext ctx) {
    return *static_cast<const flagcxXpuNetioDeviceContext *>(ctx.handle);
  }

  FLAGCX_DEVICE_INLINE_FUNC static void
  fail(const flagcxXpuNetioDeviceContext &state, xpu_netio_status_t status) {
    if (state.errorFlag != nullptr) {
      uint32_t expected = 0;
      Atomic::compareExchange(state.errorFlag, expected,
                              static_cast<uint32_t>(status),
                              flagcxDeviceMemoryOrderAcqRel);
    }
  }

  FLAGCX_DEVICE_INLINE_FUNC static bool
  ready(const flagcxXpuNetioDeviceContext &state) {
    if (state.abortFlag != nullptr &&
        Atomic::load(const_cast<uint32_t *>(state.abortFlag),
                     flagcxDeviceMemoryOrderAcquire) != 0) {
      fail(state, XPU_NETIO_ABORTED);
      return false;
    }
    return state.contexts != nullptr && state.errorFlag != nullptr &&
           Atomic::load(state.errorFlag, flagcxDeviceMemoryOrderAcquire) == 0;
  }

  FLAGCX_DEVICE_INLINE_FUNC static bool
  checkPost(const flagcxXpuNetioDeviceContext &state,
            xpu_netio_status_t status) {
    if (status != XPU_NETIO_SUCCESS)
      fail(state, status);
    return status == XPU_NETIO_SUCCESS;
  }

  FLAGCX_DEVICE_INLINE_FUNC static xpu_netio_wait_control_t
  waitControl(const flagcxXpuNetioDeviceContext &state) {
    return {state.timeoutNs,
            state.abortFlag ? state.abortFlag : state.errorFlag};
  }

  FLAGCX_DEVICE_INLINE_FUNC static bool
  wait(const flagcxXpuNetioDeviceContext &state, xpu_netio_status_t status,
       xpu_netio_request_t &request) {
    if (status == XPU_NETIO_SUCCESS) {
      const auto control = waitControl(state);
      xpu_netio_request_wait_op_t operation{};
      operation.timeout_ns = control.timeout_ns;
      operation.abort_flag = control.abort_flag;
      status = xpu_netio_request_wait(state.contexts, &request, &operation);
    }
    return checkPost(state, status);
  }

  // Check adapter-owned handles before constructing SDK descriptors.
  template <typename RA, typename LA>
  FLAGCX_DEVICE_INLINE_FUNC static bool
  prepareWrite(DefaultNetContext ctx, const Net &net, Team team, int peer,
               Window dst, size_t dstOff, Window src, size_t srcOff,
               size_t bytes, RA remoteAction, LA, xpu_netio_write_op_t &write) {
    const auto &state = view(ctx);
    if (peer < 0 || peer >= team.nRanks)
      return false;
    const int worldPeer = net.teamRankToWorld(team, peer);
    const auto *source =
        static_cast<const flagcxXpuNetioDeviceWindow *>(src.netDeviceHandle);
    const auto *target =
        static_cast<const flagcxXpuNetioDeviceWindow *>(dst.netDeviceHandle);
    const bool signalAction = net.isSignal(remoteAction);
    const int signalIdx = net.getSignalIdx(remoteAction);
    if ((!std::is_same<RA, flagcxDevNet_None>::value && !signalAction) ||
        !std::is_same<LA, flagcxDevNet_None>::value ||
        (signalAction && (signalIdx < 0 || static_cast<uint32_t>(signalIdx) >=
                                               state.userSignalCount)) ||
        !validDestination(target, worldPeer, state.nranks, dstOff, bytes) ||
        source == nullptr ||
        !src.validRange(srcOff, bytes, net._dc.intraRank) ||
        !flagcxValidRange(srcOff, bytes, source->bytes) ||
        !flagcxValidRange(srcOff, bytes, source->local.length))
      return false;
    write.peer = worldPeer;
    write.flags = sharingFlags(ctx, state) | XPU_NETIO_OP_FLAG_RELEASE_SYSTEM;
    write.local = source->local;
    write.remote = target->remote[worldPeer];
    write.local_offset = srcOff;
    write.remote_offset = dstOff;
    write.bytes = bytes;
    write.wait = waitControl(state);
    return true;
  }

  template <typename RA, typename LA, typename Coop, typename Desc>
  FLAGCX_DEVICE_INLINE_FUNC static void
  put(DefaultNetContext ctx, const Net &net, Team team, int peer, Window dst,
      size_t dstOff, Window src, size_t srcOff, size_t bytes, RA remoteAction,
      LA localAction, Coop, Desc, flagcxDeviceScope_t, flagcxDeviceScope_t) {
    constexpr bool isThread =
        std::is_same<Coop, typename Api::CoopThread>::value;
    constexpr bool isWarp = std::is_same<Coop, typename Api::CoopWarp>::value;
    constexpr bool isBlock = std::is_same<Coop, typename Api::CoopBlock>::value;
    const auto &state = view(ctx);
    if (!(isThread || isWarp || isBlock)) {
      fail(state, XPU_NETIO_UNSUPPORTED);
    } else {
      // Establish physical warp membership before descriptor validation
      // diverges.
      uint32_t warpMask = 0;
      if (isWarp)
        warpMask = __ballot_sync(0xffffffffu, true);
      xpu_netio_write_op_t write{};
      // The group shares a context. Fold the leader's readiness into the
      // existing vote while each thread still validates its own descriptor.
      const unsigned linearThread =
          threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
      const bool leader =
          isThread ||
          (isWarp ? (linearThread & 31u) == unsigned(__ffs(warpMask) - 1)
                  : linearThread == 0);
      const bool valid =
          (!leader || ready(state)) &&
          prepareWrite(ctx, net, team, peer, dst, dstOff, src, srcOff, bytes,
                       remoteAction, localAction, write);
      bool allValid = valid;
      if (isWarp)
        allValid = xpu_netio_device_platform::warpAll(valid, warpMask);
      else if (!isThread)
        allValid = xpu_netio_device_platform::blockAll(valid);
      if (!allValid) {
        fail(state, XPU_NETIO_INVALID_ARGUMENT);
        return;
      }
      xpu_netio_atomic_op_t signal{};
      const bool notify = net.isSignal(remoteAction);
      if (notify)
        signal =
            makeSignal(ctx, state, write.peer, net.getSignalIdx(remoteAction),
                       net.getSignalValue(remoteAction));
      constexpr auto scope = isThread ? xpu_netio_write_scope::thread
                             : isWarp ? xpu_netio_write_scope::warp
                                      : xpu_netio_write_scope::block;
      checkPost(state,
                xpu_netio_post_write<scope>(state.contexts, &write, nullptr,
                                            notify ? &signal : nullptr));
    }
  }

  template <typename T, typename RA, typename Coop, typename Desc>
  FLAGCX_DEVICE_INLINE_FUNC static void
  putValue(DefaultNetContext ctx, const Net &net, Team team, int peer,
           Window dst, size_t dstOff, T value, RA remoteAction, Coop coop, Desc,
           flagcxDeviceScope_t, flagcxDeviceScope_t) {
    const auto &state = view(ctx);
    coop.sync();
    if (coop.threadRank() == 0 && ready(state)) {
      const int worldPeer = net.teamRankToWorld(team, peer);
      const auto *target =
          static_cast<const flagcxXpuNetioDeviceWindow *>(dst.netDeviceHandle);
      const bool signalAction = net.isSignal(remoteAction);
      const int signalIdx = net.getSignalIdx(remoteAction);
      if ((!std::is_same<RA, flagcxDevNet_None>::value && !signalAction) ||
          (signalAction && (signalIdx < 0 || static_cast<uint32_t>(signalIdx) >=
                                                 state.userSignalCount)) ||
          sizeof(T) > XPU_NETIO_INLINE_VALUE_CAPACITY ||
          !validDestination(target, worldPeer, state.nranks, dstOff,
                            sizeof(T))) {
        fail(state, XPU_NETIO_INVALID_ARGUMENT);
      } else {
        xpu_netio_inline_op_t operation{};
        operation.peer = worldPeer;
        operation.flags =
            sharingFlags(ctx, state) | XPU_NETIO_OP_FLAG_RELEASE_SYSTEM;
        operation.remote = target->remote[worldPeer];
        operation.remote_offset = dstOff;
        operation.value_size = sizeof(T);
        const uint8_t *source = reinterpret_cast<const uint8_t *>(&value);
        for (unsigned i = 0; i < sizeof(T); ++i)
          operation.value[i] = source[i];
        operation.wait = waitControl(state);
        xpu_netio_request_t request{};
        const bool posted = checkPost(
            state, xpu_netio_post_inline_cooperative(state.contexts, &operation,
                                                     &request, ThreadCoop{}));
        if (posted && signalAction)
          postSignal(ctx, state, worldPeer, signalIdx,
                     net.getSignalValue(remoteAction));
      }
    }
    coop.sync();
  }

  template <typename NetT, typename Coop>
  FLAGCX_DEVICE_INLINE_FUNC static void flush(DefaultNetContext ctx,
                                              const NetT &, Coop coop,
                                              flagcxDeviceMemoryOrder_t) {
    const auto &state = view(ctx);
    coop.sync();
    if (coop.threadRank() == 0 && ready(state)) {
      // Snapshot and drain all earlier posts, including inline and atomic
      // signal WQEs. Callers must synchronize their producers before flush.
      for (uint32_t peer = 0; peer < state.nranks; ++peer) {
        xpu_netio_flush_async_op_t operation{};
        operation.peer = peer;
        operation.flags = sharingFlags(ctx, state);
        operation.wait = waitControl(state);
        xpu_netio_request_t request{};
        if (!wait(state,
                  xpu_netio_flush_async(state.contexts, &operation, &request),
                  request))
          break;
      }
    }
    coop.sync();
  }

  FLAGCX_DEVICE_INLINE_FUNC static void
  postSignal(DefaultNetContext ctx, const flagcxXpuNetioDeviceContext &state,
             int targetRank, int signalIdx, uint64_t increment) {
    if (!ready(state))
      return;
    if (targetRank < 0 || static_cast<uint32_t>(targetRank) >= state.nranks ||
        signalIdx < 0 ||
        static_cast<uint32_t>(signalIdx) >= state.signalCount) {
      fail(state, XPU_NETIO_INVALID_ARGUMENT);
      return;
    }
    const auto operation =
        makeSignal(ctx, state, targetRank, signalIdx, increment);
    xpu_netio_request_t request{};
    checkPost(state, xpu_netio_post_atomic_cooperative(
                         state.contexts, &operation, &request, ThreadCoop{}));
  }

  FLAGCX_DEVICE_INLINE_FUNC static xpu_netio_atomic_op_t
  makeSignal(DefaultNetContext ctx, const flagcxXpuNetioDeviceContext &state,
             int targetRank, int signalIdx, uint64_t increment) {
    // Each arrival increments this source's slot on the destination. Fetch
    // result is discarded, but RC atomic requires a registered return buffer.
    // Separate slots prevent concurrent peers/Barrier channels aliasing it.
    xpu_netio_atomic_op_t operation{};
    operation.peer = targetRank;
    operation.flags =
        sharingFlags(ctx, state) | XPU_NETIO_OP_FLAG_RELEASE_SYSTEM;
    operation.remote = state.signalRemote[targetRank];
    operation.remote_offset =
        static_cast<uint64_t>(signalIdx) * sizeof(uint64_t);
    operation.opcode = XPU_NETIO_ATOMIC_OPCODE_ADD;
    operation.operand_size = sizeof(uint64_t);
    operation.fetch = 1;
    operation.operand = increment;
    operation.result = state.atomicResults;
    operation.result_offset =
        (static_cast<uint64_t>(signalIdx) * state.nranks + targetRank) *
        sizeof(uint64_t);
    operation.wait = waitControl(state);
    return operation;
  }

  template <typename Coop, typename Desc>
  FLAGCX_DEVICE_INLINE_FUNC static void
  signal(DefaultNetContext ctx,
         const Barrier<DefaultBackend<NvidiaPlatform>, flagcxTeamTagInter, Coop>
             &barrier,
         Team, int peer, flagcxDevNet_SignalInc action,
         typename PlatformTraits<NvidiaPlatform>::CoopThread, Desc,
         flagcxDeviceScope_t, flagcxDeviceScope_t) {
    const int targetRank = peer * barrier._stride + barrier._localRank;
    postSignal(ctx, view(ctx), targetRank, static_cast<int>(action.signal), 1);
  }

  template <typename RA, typename Coop, typename Desc>
  FLAGCX_DEVICE_INLINE_FUNC static void
  signal(DefaultNetContext ctx, const Net &net, Team team, int peer, RA action,
         Coop coop, Desc, flagcxDeviceScope_t, flagcxDeviceScope_t) {
    const auto &state = view(ctx);
    coop.sync();
    // postSignal checks readiness before posting.
    if (coop.threadRank() == 0) {
      const int idx = net.getSignalIdx(action);
      if (!net.isSignal(action) || idx < 0 ||
          static_cast<uint32_t>(idx) >= state.userSignalCount) {
        if (ready(state))
          fail(state, XPU_NETIO_INVALID_ARGUMENT);
      } else {
        postSignal(ctx, state, net.teamRankToWorld(team, peer), idx,
                   net.getSignalValue(action));
      }
    }
    coop.sync();
  }

  template <typename Coop>
  FLAGCX_DEVICE_INLINE_FUNC static void
  waitSignal(DefaultNetContext ctx,
             const Barrier<DefaultBackend<NvidiaPlatform>, flagcxTeamTagInter,
                           Coop> &barrier,
             typename PlatformTraits<NvidiaPlatform>::CoopThread,
             flagcxDevSignal_t signalId, uint64_t expected, int bits,
             flagcxDeviceMemoryOrder_t) {
    const auto &state = view(ctx);
    if (bits != 64 || static_cast<uint32_t>(signalId) >= state.signalCount) {
      fail(state, XPU_NETIO_INVALID_ARGUMENT);
      return;
    }
    pollSignal(state, &barrier._signalBuffer[signalId], expected);
  }

  template <typename Coop>
  FLAGCX_DEVICE_INLINE_FUNC static void
  waitSignal(DefaultNetContext ctx, const Net &, Coop coop,
             flagcxDevSignal_t signalId, uint64_t expected, int bits,
             flagcxDeviceMemoryOrder_t) {
    const auto &state = view(ctx);
    coop.sync();
    if (coop.threadRank() == 0) {
      if (bits != 64 ||
          static_cast<uint32_t>(signalId) >= state.userSignalCount)
        fail(state, XPU_NETIO_INVALID_ARGUMENT);
      else
        pollSignal(state, &state.signalBuffer[signalId], expected,
                   /*userWait=*/true);
    }
    coop.sync();
  }

  FLAGCX_DEVICE_INLINE_FUNC static void
  pollSignal(const flagcxXpuNetioDeviceContext &state, uint64_t *slot,
             uint64_t expected, bool userWait = false) {
    const uint64_t start = Clock::now();
    unsigned polls = 0;
    while (Atomic::load(slot, flagcxDeviceMemoryOrderAcquire) < expected) {
      // Check the mapped host flags on the first miss and every 32 misses
      // thereafter. The deadline still applies to every unsuccessful poll.
      if ((polls++ & 31u) == 0 && !ready(state))
        return;
      if (Clock::elapsedNs(start, Clock::now()) >= state.timeoutNs) {
        if (ready(state))
          fail(state, XPU_NETIO_TIMEOUT);
        return;
      }
      PlatformTraits<NvidiaPlatform>::Intrin::spinBackoff(0);
    }
    // User waits report abort even when the signal was already satisfied.
    if (userWait)
      ready(state);
  }

  FLAGCX_DEVICE_INLINE_FUNC static uint64_t
  readSignal(DefaultNetContext ctx, const Net &, flagcxDevSignal_t signalId,
             int bits, flagcxDeviceMemoryOrder_t) {
    const auto &state = view(ctx);
    if (bits != 64 ||
        static_cast<uint32_t>(signalId) >= state.userSignalCount) {
      fail(state, XPU_NETIO_INVALID_ARGUMENT);
      return 0;
    }
    return Atomic::load(&state.signalBuffer[signalId],
                        flagcxDeviceMemoryOrderAcquire);
  }
#endif // __CUDACC__
};

template <>
struct DefaultNetProvider<NvidiaPlatform>::Unsupported<void> {
  FLAGCX_DEVICE_INLINE_FUNC static void run() { FLAGCX_DEVICE_TRAP(); }
};

#endif // FLAGCX_NVIDIA_XPU_NETIO_GDA_H_
