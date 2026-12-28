#pragma once
#include "cleanup_flagcx.hpp"
#include "runtime_flagcx.hpp"
#include <memory>

namespace c10d {
struct flagcxDeviceContext final : flagcxPendingBackendCleanup::Local {
  static std::shared_ptr<flagcxDeviceContext> create() {
    return std::shared_ptr<flagcxDeviceContext>(new flagcxDeviceContext,
                                                dispose);
  }
  flagcxDeviceHandle_t handle = nullptr;

private:
  flagcxDeviceContext() = default;
  flagcxResult_t release() override {
    if (!handle)
      return flagcxSuccess;
    return flagcxTorchCoreCall([&] { return flagcxDeviceHandleFree(handle); });
  }
};

class flagcxStreamSlot final : public flagcxPendingBackendCleanup::Local {
public:
  static void checkHandle(c10::Stream stream, void *native, bool current) {
    if (!native && !(current && flagcxTorchRuntime::nullDefaultHandle(stream)))
      throw flagcxStreamValidationError(
          c10::str("Torch stream has no usable native handle on ",
                   stream.device(), " (stream id ", stream.id(), ", requested ",
                   current ? "current" : "pool", ")"));
  }
  static std::shared_ptr<flagcxStreamSlot>
  create(c10::Stream stream, void *native,
         std::shared_ptr<flagcxDeviceContext> context, bool current = false) {
    checkHandle(stream, native, current);
    auto slot = std::shared_ptr<flagcxStreamSlot>(
        new flagcxStreamSlot(stream, std::move(context)), dispose);
    auto result = slot->context_->handle->streamCopy(&slot->wrapped_, native);
    TORCH_CHECK(result == flagcxSuccess && slot->wrapped_,
                "FlagCX streamCopy failed: ", result);
    return slot;
  }
  flagcxStream_t wrapped() const { return wrapped_; }
  c10::Stream torchStream() const { return stream_; }
  c10::Device device() const { return stream_.device(); }

private:
  flagcxResult_t release() override {
    return wrapped_ ? context_->handle->streamFree(wrapped_) : flagcxSuccess;
  }
  flagcxStreamSlot(c10::Stream stream,
                   std::shared_ptr<flagcxDeviceContext> context)
      : stream_(stream), context_(std::move(context)) {}
  c10::Stream stream_;
  std::shared_ptr<flagcxDeviceContext> context_;
  flagcxStream_t wrapped_ = nullptr;
};
} // namespace c10d
