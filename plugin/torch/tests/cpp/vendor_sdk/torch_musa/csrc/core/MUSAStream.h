#pragma once
#include <current_handle.hpp>

namespace c10::musa {
struct MUSAStream {
  void *handle;
  void *stream() const { return handle; }
};
inline MUSAStream getCurrentMUSAStream(c10::DeviceIndex index) {
  return {testCurrentHandle(c10::Device(c10::DeviceType::PrivateUse1, index))};
}
} // namespace c10::musa
