// Test-only public FlagOS export. The production runtime adapter is compiled
// against this controlled implementation without importing any vendor Torch.
#pragma once
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <cstdint>
inline void *GetCurrentStreamForDevice(int device) {
  auto stream =
      c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1)
          ->getStream(c10::Device(c10::DeviceType::PrivateUse1, device));
  return reinterpret_cast<void *>(static_cast<uintptr_t>(4096 + stream.id()));
}
