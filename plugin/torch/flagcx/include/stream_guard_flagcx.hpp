/*************************************************************************
 * Copyright (c) 2025 by MetaX Integrated Circuits (Shanghai) Co., Ltd.
   All Rights Reserved.
 * Copyright (c) 2025 by DU. All Rights Reserved.
 ************************************************************************/
#pragma once

#include "event_flagcx.hpp"
#include "flagcx.h"

#include <c10/core/StreamGuard.h>
#include <optional>

#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
#if !defined(USE_ASCEND_ADAPTOR) && !defined(USE_ENFLAME_ADAPTOR) &&           \
    !defined(USE_TSM_ADAPTOR)
#error "The FlagOS torch backend supports only Ascend, Enflame and TsingMicro"
#endif
#include <flagos.h>
#elif USE_NVIDIA_ADAPTOR
#include <c10/core/impl/InlineStreamGuard.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/impl/CUDAGuardImpl.h>
#include <cuda_runtime.h>
#elif USE_PPU_ADAPTOR
#include "ppu_stream_compat.hpp"
#include <c10/core/impl/InlineStreamGuard.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/impl/CUDAGuardImpl.h>
#elif USE_ASCEND_ADAPTOR
#include "torch_npu/csrc/core/npu/NPUStream.h"
#elif USE_ILUVATAR_ADAPTOR
#include <c10/core/impl/InlineStreamGuard.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/impl/CUDAGuardImpl.h>
#include <cuda_runtime.h>
#elif USE_CAMBRICON_ADAPTOR
#include "framework/core/MLUEvent.h"
#include "framework/core/MLUStream.h"
#include "framework/core/stream_guard.h"
#elif USE_METAX_ADAPTOR
#include <c10/core/Stream.h>
#include <c10/core/StreamGuard.h>
#include <cstdint>
#include <cstring>
#elif USE_MUSA_ADAPTOR
#include <c10/core/impl/InlineStreamGuard.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/GuardImpl.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include <torch_musa/csrc/core/MUSAStream.h>
#elif USE_DU_ADAPTOR
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#include <c10/core/impl/InlineStreamGuard.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/impl/HIPGuardImpl.h>
#include <hip/hip_runtime.h>
#elif USE_KUNLUNXIN_ADAPTOR
#include <c10/core/impl/InlineStreamGuard.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/impl/CUDAGuardImpl.h>
#include <cuda_runtime.h>
#elif USE_AMD_ADAPTOR
#include <c10/core/impl/InlineStreamGuard.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/impl/HIPGuardImpl.h>
#include <hip/hip_runtime.h>
#elif USE_TSM_ADAPTOR
#include <c10/core/impl/InlineStreamGuard.h>
#include <tx_runtime.h>
#elif USE_ENFLAME_ADAPTOR
#include <c10/core/impl/InlineStreamGuard.h>
#include <gcu/gcu_guard.h>
#include <gcu/gcu_stream.h>
#include <tops/tops_runtime_api.h>
#elif USE_SUNRISE_ADAPTOR
#include <torch_ptpu/core/Stream.h>
#endif

namespace c10d {

#ifdef USE_METAX_ADAPTOR
#ifndef FLAGCX_TORCH_METAX_STREAM_HELPERS
#define FLAGCX_TORCH_METAX_STREAM_HELPERS
inline c10::StreamId flagcxStreamIdFromFlagcxStream(flagcxStream_t stream) {
  static_assert(sizeof(c10::StreamId) >= sizeof(uintptr_t),
                "stream handle does not fit in c10::StreamId");
  uintptr_t stream_handle = 0;
  std::memcpy(&stream_handle, stream, sizeof(stream_handle));
  c10::StreamId stream_id = 0;
  std::memcpy(&stream_id, &stream_handle, sizeof(stream_handle));
  return stream_id;
}

inline c10::Stream flagcxToC10Stream(flagcxStream_t stream, int device_id) {
  return c10::Stream(c10::Stream::UNSAFE,
                     c10::Device(c10::DeviceType::CUDA, device_id),
                     flagcxStreamIdFromFlagcxStream(stream));
}
#endif
#endif

class flagcxStreamGuard {
public:
  // No default constructor
  explicit flagcxStreamGuard() = delete;
  explicit flagcxStreamGuard(flagcxStream_t stream, const int deviceId)
      : originalStream_(stream), currentStream_(nullptr), deviceId_(deviceId),
#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
        guard_(*reinterpret_cast<Stream_t *>(stream)),
        previous_(GetCurrentStreamForDevice(deviceId)), previousDevice_(0)
#elif USE_NVIDIA_ADAPTOR
        guard_(
            at::cuda::getStreamFromExternal(*(cudaStream_t *)stream, deviceId))
#elif USE_PPU_ADAPTOR
        guard_(at::cuda::getStreamFromExternal(
            flagcxPpuTorch::toTorchStream(stream), deviceId))
#elif USE_ILUVATAR_ADAPTOR
        guard_(
            at::cuda::getStreamFromExternal(*(cudaStream_t *)stream, deviceId))
#elif USE_CAMBRICON_ADAPTOR
        guard_(
            torch_mlu::getStreamFromExternal(*(cnrtQueue_t *)stream, deviceId))
#elif USE_METAX_ADAPTOR
        guard_(flagcxToC10Stream(stream, deviceId))
#elif USE_MUSA_ADAPTOR
        guard_(
            at::musa::getStreamFromExternal(*(musaStream_t *)stream, deviceId))
#elif USE_DU_ADAPTOR
  // torch 2.13 (DTK 26.10) hipifies the DU guard to c10::cuda and drops
  // CUDAStream::hip_stream(); torch 2.9 (DTK 26.04) has neither.
#if defined(PYTORCH_DTK_VERSION) && PYTORCH_DTK_VERSION >= 261000
        guard_(at::hip::getStreamFromExternal(*(hipStream_t *)stream, deviceId))
#else
        guard_(at::hip::getStreamFromExternalMasqueradingAsCUDA(
                   *(hipStream_t *)stream, deviceId)
                   .hip_stream())
#endif
#elif USE_KUNLUNXIN_ADAPTOR
        guard_(
            at::cuda::getStreamFromExternal(*(cudaStream_t *)stream, deviceId))
#elif USE_ASCEND_ADAPTOR
        guard_(c10_npu::getNPUStreamFromPool(deviceId))
#elif USE_AMD_ADAPTOR
        guard_(at::hip::getStreamFromExternal(*(hipStream_t *)stream, deviceId))
#elif USE_TSM_ADAPTOR
        guard_(
            torch_txda::getStreamFromExternal(*(txStream_t *)stream, deviceId))
#elif USE_ENFLAME_ADAPTOR
        guard_(
            torch_gcu::getStreamFromExternal(*(topsStream_t *)stream, deviceId))
// torch_ptpu intentionally does not expose a getStreamFromExternal-style API.
// Instead we pick a stream from the pool, run torch ops on it, and rely on
// flagcxBackend::syncStream() / flagcxPtpuEvent for cross-stream
// happens-before with the FlagCX collective stream.
#elif USE_SUNRISE_ADAPTOR
        sunrisePrevStream_(torchpt::get_current_stream(deviceId)),
        guard_(torchpt::get_stream_from_pool(deviceId, /*prio=*/0))
#endif
  {
#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
    GetDevice(&previousDevice_);
    SetDevice(deviceId_);
    SetCurrentStreamForDevice(deviceId_, guard_);
#endif
#ifdef USE_SUNRISE_ADAPTOR
    torchpt::set_current_stream(guard_.unwrap());
#endif
  }
#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
  ~flagcxStreamGuard() {
    SetCurrentStreamForDevice(deviceId_, previous_);
    SetDevice(previousDevice_);
  }
#elif USE_SUNRISE_ADAPTOR
  // torchpt::PTPUStream is a value type, not an RAII guard, so we have
  // to restore the previous current stream by hand on destruction.
  ~flagcxStreamGuard() {
    torchpt::set_current_stream(sunrisePrevStream_.unwrap());
  }
#else
  ~flagcxStreamGuard() = default;
#endif

  // No copy
  flagcxStreamGuard(const flagcxStreamGuard &) = delete;
  flagcxStreamGuard &operator=(const flagcxStreamGuard &) = delete;

  // No move
  flagcxStreamGuard(flagcxStreamGuard &&) = delete;
  flagcxStreamGuard &operator=(flagcxStreamGuard &&) = delete;

  void reset_stream(flagcxStream_t stream) {
#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
    guard_ = *reinterpret_cast<Stream_t *>(stream);
    SetCurrentStreamForDevice(deviceId_, guard_);
#elif USE_NVIDIA_ADAPTOR
    guard_.reset_stream(
        at::cuda::getStreamFromExternal(*(cudaStream_t *)stream, deviceId_));
#elif USE_PPU_ADAPTOR
    guard_.reset_stream(at::cuda::getStreamFromExternal(
        flagcxPpuTorch::toTorchStream(stream), deviceId_));
#elif USE_ILUVATAR_ADAPTOR
    guard_.reset_stream(
        at::cuda::getStreamFromExternal(*(cudaStream_t *)stream, deviceId_));
#elif USE_CAMBRICON_ADAPTOR
    guard_.reset_stream(
        torch_mlu::getStreamFromExternal(*(cnrtQueue_t *)stream, deviceId_));
#elif USE_METAX_ADAPTOR
    guard_.reset_stream(flagcxToC10Stream(stream, deviceId_));
#elif USE_MUSA_ADAPTOR
    guard_.reset_stream(
        at::musa::getStreamFromExternal(*(musaStream_t *)stream, deviceId_));
#elif USE_DU_ADAPTOR
#if defined(PYTORCH_DTK_VERSION) && PYTORCH_DTK_VERSION >= 261000
    guard_.reset_stream(
        at::hip::getStreamFromExternal(*(hipStream_t *)stream, deviceId_));
#else
    guard_.reset_stream(at::hip::getStreamFromExternalMasqueradingAsCUDA(
                            *(hipStream_t *)stream, deviceId_)
                            .hip_stream());
#endif
#elif USE_KUNLUNXIN_ADAPTOR
    guard_.reset_stream(
        at::cuda::getStreamFromExternal(*(cudaStream_t *)stream, deviceId_));
#elif USE_ASCEND_ADAPTOR
    guard_ = c10_npu::getNPUStreamFromPool(deviceId_);
#elif USE_AMD_ADAPTOR
    guard_.reset_stream(
        at::hip::getStreamFromExternal(*(hipStream_t *)stream, deviceId_));
#elif USE_TSM_ADAPTOR
    guard_.reset_stream(
        torch_txda::getStreamFromExternal(*(txStream_t *)stream, deviceId_));
#elif USE_ENFLAME_ADAPTOR
    guard_.reset_stream(
        torch_gcu::getStreamFromExternal(*(topsStream_t *)stream, deviceId_));
#elif USE_SUNRISE_ADAPTOR
    guard_ = torchpt::get_stream_from_pool(deviceId_, /*prio=*/0);
    torchpt::set_current_stream(guard_.unwrap());
#endif
    currentStream_ = stream;
  }

  flagcxStream_t original_stream() const { return originalStream_; }

  flagcxStream_t current_stream() const { return currentStream_; }

private:
  flagcxStream_t originalStream_;
  flagcxStream_t currentStream_;
  int deviceId_;
#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
  Stream_t guard_;
  Stream_t previous_;
  int previousDevice_;
#elif USE_NVIDIA_ADAPTOR
  c10::cuda::CUDAStreamGuard guard_;
#elif USE_PPU_ADAPTOR
  c10::cuda::CUDAStreamGuard guard_;
#elif USE_ILUVATAR_ADAPTOR
  c10::cuda::CUDAStreamGuard guard_;
#elif USE_CAMBRICON_ADAPTOR
  torch_mlu::mlu::MLUStreamGuard guard_;
#elif USE_METAX_ADAPTOR
  c10::StreamGuard guard_;
#elif USE_MUSA_ADAPTOR
  c10::musa::MUSAStreamGuard guard_;
#elif USE_DU_ADAPTOR
#if defined(PYTORCH_DTK_VERSION) && PYTORCH_DTK_VERSION >= 261000
  c10::cuda::CUDAStreamGuard guard_;
#else
  c10::hip::HIPStreamGuard guard_;
#endif
#elif USE_KUNLUNXIN_ADAPTOR
  c10::cuda::CUDAStreamGuard guard_;
#elif USE_ASCEND_ADAPTOR
  c10_npu::NPUStream guard_;
#elif USE_AMD_ADAPTOR
  c10::cuda::CUDAStreamGuard guard_;
#elif USE_TSM_ADAPTOR
  torch_txda::TXDAStreamGuard guard_;
#elif USE_ENFLAME_ADAPTOR
  torch_gcu::GCUStreamGuard guard_;
#elif USE_SUNRISE_ADAPTOR
  torchpt::PTPUStream sunrisePrevStream_;
  torchpt::PTPUStream guard_;
#endif
};

// Publish on the communication stream, or on a Torch stream ordered after
// its completion event when the backend cannot wrap the native stream.
template <typename Fn>
void onFlagcxCompletionStream(flagcxStream_t stream, int deviceId,
                              [[maybe_unused]] const std::optional<c10::Stream>
                                  &pinnedStream,
                              [[maybe_unused]] flagcxEvent &event, Fn publish) {
#if defined(USE_ASCEND_ADAPTOR) && !defined(FLAGCX_TORCH_BACKEND_FLAGOS)
  // An external ACL wrapper does not have the original Torch stream's task
  // queue. Use the managed stream that supplied this native handle.
  auto current = c10_npu::getCurrentNPUStream(deviceId);
  auto submission = pinnedStream ? c10_npu::NPUStream(*pinnedStream) : current;
  if (submission.device_index() == deviceId &&
      submission.stream(false) == *reinterpret_cast<aclrtStream *>(stream)) {
    c10::StreamGuard guard(submission.unwrap());
    publish();
    return;
  }
  auto bridge = c10_npu::getNPUStreamFromPool(deviceId);
  if (bridge == current) {
    bridge = c10_npu::getNPUStreamFromPool(deviceId);
  }
  c10::StreamGuard guard(bridge.unwrap());
  event.block(deviceId);
#else
  flagcxStreamGuard guard(stream, deviceId);
#if defined(USE_SUNRISE_ADAPTOR)
  // torch_ptpu's guard uses a pool stream instead of wrapping native streams.
  event.block(deviceId);
#endif
#endif
  publish();
}

} // namespace c10d
