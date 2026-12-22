#pragma once
#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/util/Exception.h>

namespace c10d {
// Contract violations are detected before enqueue. Keep exceptions raised by
// the device runtime distinct, even when they also derive from c10::Error.
struct flagcxStreamValidationError final : c10::Error {
  using c10::Error::Error;
};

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
    if (stream.device() != device)
      throw flagcxStreamValidationError("Torch pool returned the wrong device");
    if (stream.id() == 0 || isDefaultStream(stream))
      throw flagcxStreamValidationError(
          "Torch pool returned a default-stream placeholder; a real "
          "reusable pool stream is required");
    return stream;
  }
  static bool isDefaultStream(c10::Stream stream) {
    // Some runtimes encode the default stream with its native handle.
    const auto device = stream.device();
    try {
      const auto fallback = c10::impl::getDeviceGuardImpl(device.type())
                                ->getDefaultStream(device);
      TORCH_CHECK(fallback.device() == device,
                  "Torch default stream belongs to a different device");
      return stream == fallback;
    } catch (const c10::Error &error) {
      // DeviceGuard has no capability flag. Only the base implementation's
      // unsupported operation permits the legacy zero-ID convention.
      if (error.msg() != "Backend doesn't support acquiring a default stream.")
        throw;
      return stream == c10::Stream(c10::Stream::DEFAULT, device);
    }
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
  static bool needsPoolForSync(c10::Stream stream, void *native) {
    return !native && !nullDefaultHandle(stream) && isDefaultStream(stream);
  }
  static void *nativeHandle(c10::Stream stream);
  static void flush(c10::Device device);
  static void record(const c10::DataPtr &ptr, c10::Stream stream) {
    c10::impl::getDeviceGuardImpl(stream.device_type())
        ->recordDataPtrOnStream(ptr, stream);
  }
};
} // namespace c10d
