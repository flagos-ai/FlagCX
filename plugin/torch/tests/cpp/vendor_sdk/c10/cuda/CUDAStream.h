#pragma once
#include <current_handle.hpp>

namespace c10::cuda {
struct CUDAStream {
  void *handle;
  void *stream() const { return handle; }
};
inline CUDAStream getCurrentCUDAStream(c10::DeviceIndex index) {
  return {testCurrentHandle(c10::Device(c10::DeviceType::CUDA, index))};
}
} // namespace c10::cuda
