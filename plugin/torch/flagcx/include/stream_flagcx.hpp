#pragma once
#include "cleanup_flagcx.hpp"
#include "runtime_flagcx.hpp"
#include <memory>

namespace c10d {
struct flagcxDeviceContext {
  explicit flagcxDeviceContext(flagcxDeviceHandle_t handle) : handle(handle) {}
  ~flagcxDeviceContext() noexcept {
    if (!handle)
      return;
    auto h = handle;
    if (flagcxTorchCoreCall([&] { return flagcxDeviceHandleFree(h); }) !=
        flagcxSuccess)
      flagcxPendingBackendCleanup::instance().retain([h] {
        return flagcxTorchCoreCall([&] { return flagcxDeviceHandleFree(h); });
      });
  }
  flagcxDeviceHandle_t handle;
};

class flagcxStreamSlot {
public:
  static std::shared_ptr<flagcxStreamSlot>
  create(c10::Stream stream, void *native,
         std::shared_ptr<flagcxDeviceContext> context, bool current = false) {
    TORCH_CHECK(native ||
                    (current && flagcxTorchRuntime::nullDefaultHandle(stream)),
                "Torch stream has no usable native handle on ", stream.device(),
                " (stream id ", stream.id(), ", requested ",
                current ? "current" : "pool", ")");
    auto slot = std::shared_ptr<flagcxStreamSlot>(
        new flagcxStreamSlot(stream, std::move(context)));
    auto result = slot->context_->handle->streamCopy(&slot->wrapped_, native);
    TORCH_CHECK(result == flagcxSuccess && slot->wrapped_,
                "FlagCX streamCopy failed: ", result);
    return slot;
  }
  ~flagcxStreamSlot() noexcept {
    if (!wrapped_)
      return;
    auto context = context_;
    auto wrapped = wrapped_;
    if (context->handle->streamFree(wrapped) != flagcxSuccess)
      flagcxPendingBackendCleanup::instance().retain(
          [context, wrapped] { return context->handle->streamFree(wrapped); });
  }
  flagcxStream_t wrapped() const { return wrapped_; }
  c10::Stream torchStream() const { return stream_; }
  c10::Device device() const { return stream_.device(); }

private:
  flagcxStreamSlot(c10::Stream stream,
                   std::shared_ptr<flagcxDeviceContext> context)
      : stream_(stream), context_(std::move(context)) {}
  c10::Stream stream_;
  std::shared_ptr<flagcxDeviceContext> context_;
  flagcxStream_t wrapped_ = nullptr;
};
} // namespace c10d
