#pragma once
#include <c10/core/impl/DeviceGuardImplInterface.h>

inline thread_local bool exportNullHandle = false;
inline thread_local bool exportNullDefault = false;

inline void *testNativeHandle(c10::Stream stream) {
  if (exportNullHandle || (exportNullDefault && stream.id() == 0))
    return nullptr;
  return reinterpret_cast<void *>(static_cast<uintptr_t>(4096 + stream.id()));
}

inline void *testCurrentHandle(c10::Device device) {
  return testNativeHandle(
      c10::impl::getDeviceGuardImpl(device.type())->getStream(device));
}
