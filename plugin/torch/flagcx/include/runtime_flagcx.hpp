#pragma once
#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/util/Exception.h>

namespace c10d {
struct flagcxTorchRuntime {
  static c10::DeviceType deviceType() {
#if defined(FLAGCX_TORCH_BACKEND_FLAGOS) || defined(USE_ASCEND_ADAPTOR) ||     \
    defined(USE_CAMBRICON_ADAPTOR) || defined(USE_MUSA_ADAPTOR) ||             \
    defined(USE_TSM_ADAPTOR) || defined(USE_ENFLAME_ADAPTOR) ||                \
    defined(USE_SUNRISE_ADAPTOR)
    return c10::DeviceType::PrivateUse1;
#else
    return c10::DeviceType::CUDA;
#endif
  }
  static c10::Device currentDevice() {
    return c10::impl::getDeviceGuardImpl(deviceType())->getDevice();
  }
  static c10::Stream current(c10::Device device) {
    return c10::impl::getDeviceGuardImpl(device.type())->getStream(device);
  }
  static c10::Stream pool(c10::Device device) {
    c10::OptionalDeviceGuard guard(device);
    auto stream = c10::impl::getDeviceGuardImpl(device.type())
                      ->getStreamFromGlobalPool(device, false);
    TORCH_CHECK(stream.device() == device,
                "Torch pool returned the wrong device");
    TORCH_CHECK(stream.id() != 0,
                "Torch pool returned a default-stream placeholder; a real "
                "reusable pool stream is required");
    return stream;
  }
  static bool nullDefaultHandle(c10::Stream stream) {
#if !defined(FLAGCX_TORCH_BACKEND_FLAGOS) &&                                   \
    (defined(USE_NVIDIA_ADAPTOR) || defined(USE_ILUVATAR_ADAPTOR) ||           \
     defined(USE_AMD_ADAPTOR) || defined(USE_DU_ADAPTOR))
    return stream == c10::Stream(c10::Stream::DEFAULT, stream.device());
#else
    return false;
#endif
  }
  static void *nativeHandle(c10::Stream stream);
  static void flush(c10::Device device);
  static void record(const c10::DataPtr &ptr, c10::Stream stream) {
    c10::impl::getDeviceGuardImpl(stream.device_type())
        ->recordDataPtrOnStream(ptr, stream);
  }
};
} // namespace c10d
