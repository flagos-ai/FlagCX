#pragma once
#include <c10/core/impl/DeviceGuardImplInterface.h>

inline void *testCurrentHandle(c10::Device device) {
  auto stream = c10::impl::getDeviceGuardImpl(device.type())->getStream(device);
  return reinterpret_cast<void *>(static_cast<uintptr_t>(4096 + stream.id()));
}
