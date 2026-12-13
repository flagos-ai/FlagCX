#include "runtime_flagcx.hpp"
#include <torch/version.h>
#include <type_traits>

#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
#include <flagos.h>
#elif defined(USE_METAX_ADAPTOR) &&                                            \
    __has_include(<cuda_runtime_api.h>) && __has_include(<c10/cuda/CUDAStream.h>)
#define FLAGCX_METAX_CUDA_EXPORT
#include <c10/cuda/CUDAStream.h>
#elif defined(USE_SUNRISE_ADAPTOR) && __has_include(<torch_ptpu/core/Stream.h>)
#define FLAGCX_PTPU_STREAM_EXPORT
#include <torch_ptpu/core/Stream.h>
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
#ifdef FLAGCX_PTPU_STREAM_EXPORT
// Accept only a typed TANG handle exported by the installed stream wrapper.
template <typename Stream>
auto tangHandle(Stream &s, int)
    -> decltype(static_cast<tangStream_t>(s.raw())) {
  return static_cast<tangStream_t>(s.raw());
}
template <typename Stream>
auto tangHandle(Stream &s, long)
    -> decltype(static_cast<tangStream_t>(s.stream())) {
  return static_cast<tangStream_t>(s.stream());
}
template <typename Stream>
std::nullptr_t tangHandle(Stream &, ...) {
  return nullptr;
}
#endif

template <bool hasGuardExport>
void *legacyNativeHandle(c10::Stream stream) {
  c10::StreamGuard guard(stream);
#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
  return reinterpret_cast<void *>(
      GetCurrentStreamForDevice(stream.device_index()));
#elif defined(USE_ASCEND_ADAPTOR)
  return reinterpret_cast<void *>(
      c10_npu::getCurrentNPUStream(stream.device_index()).stream(true));
#elif defined(USE_NVIDIA_ADAPTOR) || defined(USE_ILUVATAR_ADAPTOR) ||          \
    defined(USE_KUNLUNXIN_ADAPTOR) || defined(USE_PPU_ADAPTOR) ||              \
    defined(FLAGCX_METAX_CUDA_EXPORT)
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
#elif defined(FLAGCX_PTPU_STREAM_EXPORT)
  torchpt::PTPUStream selected(
      torchpt::get_current_stream(stream.device_index()));
  using Handle = decltype(tangHandle(selected, 0));
  static_assert(
      hasGuardExport || std::is_same_v<Handle, tangStream_t>,
      "Sunrise vendor Torch " TORCH_VERSION
      " requires DeviceGuard native export or a typed PTPU stream handle");
  if constexpr (std::is_same_v<Handle, tangStream_t>)
    return tangHandle(selected, 0);
  TORCH_CHECK(
      false, "Sunrise vendor Torch ", TORCH_VERSION,
      " lacks DeviceGuard native export and a typed PTPU stream handle");
#elif defined(USE_SUNRISE_ADAPTOR) || defined(USE_METAX_ADAPTOR)
#ifdef USE_SUNRISE_ADAPTOR
#define FLAGCX_EXPORT_REQUIREMENT                                              \
  "Sunrise vendor Torch " TORCH_VERSION                                        \
  " requires DeviceGuard native export or torch_ptpu/core/Stream.h with a "    \
  "native stream accessor"
#else
#define FLAGCX_EXPORT_REQUIREMENT                                              \
  "MetaX vendor Torch " TORCH_VERSION                                          \
  " requires DeviceGuard native export or the MACA cu-bridge CUDAStream "      \
  "headers"
#endif
  static_assert(hasGuardExport, FLAGCX_EXPORT_REQUIREMENT);
  TORCH_CHECK(false, FLAGCX_EXPORT_REQUIREMENT);
#undef FLAGCX_EXPORT_REQUIREMENT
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
    return legacyNativeHandle<true>(stream);
  }
}
template <typename Impl>
void *exportNative(const Impl *, c10::Stream stream, long) {
  return legacyNativeHandle<false>(stream);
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
