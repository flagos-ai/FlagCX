// Test-only public FlagOS export. The production runtime adapter is compiled
// against this controlled implementation without importing any vendor Torch.
#pragma once
#include "vendor_sdk/current_handle.hpp"
inline void *GetCurrentStreamForDevice(int device) {
  return testCurrentHandle(c10::Device(c10::DeviceType::PrivateUse1, device));
}
