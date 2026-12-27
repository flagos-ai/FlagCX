#pragma once
#include "stream_flagcx.hpp"
#include <atomic>
#include <c10/core/Event.h>

namespace c10d {
class flagcxEvent {
public:
  explicit flagcxEvent(c10::DeviceType type = flagcxTorchRuntime::deviceType())
      : event_(type) {}
  void record(int deviceId) {
    c10::Device device(event_.device_type(), deviceId);
    flagcxTorchRuntime::flush(device);
    event_.record(flagcxTorchRuntime::current(device));
    flagcxTorchRuntime::flush(device);
    recorded_ = true;
  }
  void record(const std::shared_ptr<flagcxStreamSlot> &slot) {
    c10::StreamGuard guard(slot->torchStream());
    flagcxTorchRuntime::flush(slot->device());
    event_.record(slot->torchStream());
    flagcxTorchRuntime::flush(slot->device());
    recorded_ = true;
  }
  void block(int deviceId) {
    TORCH_CHECK(recorded_, "Cannot wait on an unsubmitted FlagCX operation");
    const c10::Device device(event_.device_type(), deviceId);
    event_.block(flagcxTorchRuntime::current(device));
    // Native consumers can bypass the Torch software queue after wait().
    flagcxTorchRuntime::flush(device);
  }
  void block(const std::shared_ptr<flagcxStreamSlot> &slot) {
    c10::StreamGuard guard(slot->torchStream());
    event_.block(slot->torchStream());
    flagcxTorchRuntime::flush(slot->device());
  }
  bool query() { return recorded_ && event_.query(); }
  void synchronize() { event_.synchronize(); }

private:
  c10::Event event_;
  std::atomic<bool> recorded_{false};
};
} // namespace c10d
