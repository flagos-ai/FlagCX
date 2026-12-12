#include "runtime_flagcx.hpp"

#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
#include <flagos.h>
#elif defined(USE_ASCEND_ADAPTOR)
#include <torch_npu/csrc/core/npu/NPUStream.h>
#elif defined(USE_NVIDIA_ADAPTOR) || defined(USE_ILUVATAR_ADAPTOR) ||          \
    defined(USE_KUNLUNXIN_ADAPTOR) || defined(USE_PPU_ADAPTOR)
#include <c10/cuda/CUDAStream.h>
#elif defined(USE_CAMBRICON_ADAPTOR)
#include <framework/core/MLUStream.h>
#elif defined(USE_MUSA_ADAPTOR)
#include <torch_musa/csrc/core/MUSAStream.h>
#elif defined(USE_TSM_ADAPTOR)
#include <torch_txda/csrc/core/TXDAStream.h>
#elif defined(USE_ENFLAME_ADAPTOR)
#include <gcu/gcu_stream.h>
#elif defined(USE_DU_ADAPTOR) || defined(USE_AMD_ADAPTOR)
#include <ATen/hip/impl/HIPStreamMasqueradingAsCUDA.h>
#endif

namespace c10d {
namespace {
void *legacyNativeHandle(c10::Stream stream) {
  c10::StreamGuard guard(stream);
#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
  return reinterpret_cast<void *>(
      GetCurrentStreamForDevice(stream.device_index()));
#elif defined(USE_ASCEND_ADAPTOR)
  return reinterpret_cast<void *>(
      c10_npu::getCurrentNPUStream(stream.device_index()).stream(true));
#elif defined(USE_NVIDIA_ADAPTOR) || defined(USE_ILUVATAR_ADAPTOR) ||          \
    defined(USE_KUNLUNXIN_ADAPTOR) || defined(USE_PPU_ADAPTOR)
  return reinterpret_cast<void *>(
      c10::cuda::getCurrentCUDAStream(stream.device_index()).stream());
#elif defined(USE_CAMBRICON_ADAPTOR)
  return reinterpret_cast<void *>(
      torch_mlu::getCurrentMLUStream(stream.device_index()).stream());
#elif defined(USE_MUSA_ADAPTOR)
  return reinterpret_cast<void *>(
      c10::musa::getCurrentMUSAStream(stream.device_index()).stream());
#elif defined(USE_TSM_ADAPTOR)
  return reinterpret_cast<void *>(
      torch_txda::getCurrentTXDAStream(stream.device_index()).stream());
#elif defined(USE_ENFLAME_ADAPTOR)
  return reinterpret_cast<void *>(
      torch_gcu::getCurrentGCUStream(stream.device_index()).stream());
#elif defined(USE_DU_ADAPTOR) || defined(USE_AMD_ADAPTOR)
#if defined(PYTORCH_DTK_VERSION) && PYTORCH_DTK_VERSION >= 261000
  return reinterpret_cast<void *>(
      at::hip::getCurrentHIPStream(stream.device_index()).stream());
#else
  return reinterpret_cast<void *>(static_cast<hipStream_t>(
      at::hip::getCurrentHIPStreamMasqueradingAsCUDA(stream.device_index())));
#endif
#else
  TORCH_CHECK(false,
              "This Torch runtime must implement getStreamNativeHandle; "
              "FlagCX will not reinterpret a pool StreamId or create a stream");
#endif
}
// Older vendor Torch distributions predate the virtual native-export method.
// Keep their supported public API bridge here, outside lifecycle management.
template <typename Impl>
auto exportNative(const Impl *impl, c10::Stream stream, int)
    -> decltype(impl->getStreamNativeHandle(stream)) {
  try {
    return impl->getStreamNativeHandle(stream);
  } catch (const c10::Error &error) {
    const std::string message = error.what_without_backtrace();
    if (message.find("doesn't support") == std::string::npos ||
        message.find("native handle") == std::string::npos)
      throw;
    return legacyNativeHandle(stream);
  }
}
template <typename Impl>
void *exportNative(const Impl *, c10::Stream stream, long) {
  return legacyNativeHandle(stream);
}
} // namespace

void *flagcxTorchRuntime::nativeHandle(c10::Stream stream) {
  return exportNative(c10::impl::getDeviceGuardImpl(stream.device_type()),
                      stream, 0);
}
void flagcxTorchRuntime::flush(c10::Device device) {
#if defined(USE_ASCEND_ADAPTOR) && !defined(FLAGCX_TORCH_BACKEND_FLAGOS)
  // Drain the software queue before a native communication/event boundary.
  (void)c10_npu::getCurrentNPUStream(device.index()).stream(true);
#else
  (void)device;
#endif
}
} // namespace c10d
