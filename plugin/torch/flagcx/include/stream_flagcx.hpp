#pragma once
#include "cleanup_flagcx.hpp"
#include "runtime_flagcx.hpp"
#include <memory>
#include <mutex>
#include <unordered_map>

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
    std::lock_guard<std::mutex> lock(registryMutex());
    registry()[slot->wrapped_] = slot;
    return slot;
  }
  static std::shared_ptr<flagcxStreamSlot> lookup(flagcxStream_t stream) {
    std::lock_guard<std::mutex> lock(registryMutex());
    auto it = registry().find(stream);
    auto slot = it == registry().end() ? nullptr : it->second.lock();
    TORCH_CHECK(slot, "FlagCX stream is not a live Torch pool stream wrapper");
    return slot;
  }
  ~flagcxStreamSlot() noexcept {
    if (!wrapped_)
      return;
    {
      std::lock_guard<std::mutex> lock(registryMutex());
      registry().erase(wrapped_);
    }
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
  static std::mutex &registryMutex() {
    static auto *mutex = new std::mutex;
    return *mutex;
  }
  static std::unordered_map<flagcxStream_t, std::weak_ptr<flagcxStreamSlot>> &
  registry() {
    static auto *slots =
        new std::unordered_map<flagcxStream_t, std::weak_ptr<flagcxStreamSlot>>;
    return *slots;
  }
  c10::Stream stream_;
  std::shared_ptr<flagcxDeviceContext> context_;
  flagcxStream_t wrapped_ = nullptr;
};
} // namespace c10d
