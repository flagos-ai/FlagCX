#pragma once
#include "stream_flagcx.hpp"
namespace c10d {
class flagcxStreamGuard {
public:
  explicit flagcxStreamGuard(flagcxStream_t stream, int)
      : slot_(flagcxStreamSlot::lookup(stream)), guard_(slot_->torchStream()) {}
  flagcxStreamGuard(const flagcxStreamGuard &) = delete;
  flagcxStreamGuard &operator=(const flagcxStreamGuard &) = delete;

private:
  std::shared_ptr<flagcxStreamSlot> slot_;
  c10::StreamGuard guard_;
};
} // namespace c10d
