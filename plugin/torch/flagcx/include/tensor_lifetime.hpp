#pragma once

#include "flagcx.h"
#include <c10/core/Storage.h>
#include <vector>

namespace c10d {
enum class TensorLifetimePolicy {
  StreamOrdered,
  AllocatorTracked,
  RetainUntilStreamJoin,
  RetainUntilCompletion
};

// Return the protection actually established for every allocation. For
// RetainUntilStreamJoin, all pertinent user streams must already wait on the
// submission; merely returning a Work is not a stream join. If any proof is
// missing, return RetainUntilCompletion. The backend always retains the event.
TensorLifetimePolicy
protectTensorStorages(int device, flagcxStream_t stream,
                      const std::vector<c10::Storage> &storages);
} // namespace c10d
