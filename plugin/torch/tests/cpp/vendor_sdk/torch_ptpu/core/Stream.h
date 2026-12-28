#pragma once
#include <current_handle.hpp>

using tangStream_t = struct TestTangStream *;
namespace torchpt {
struct PTPUStream {
  tangStream_t handle;
  tangStream_t raw() const { return handle; }
};
inline PTPUStream get_current_stream(c10::DeviceIndex index) {
  auto handle =
      testCurrentHandle(c10::Device(c10::DeviceType::PrivateUse1, index));
  return {static_cast<tangStream_t>(handle)};
}
} // namespace torchpt
