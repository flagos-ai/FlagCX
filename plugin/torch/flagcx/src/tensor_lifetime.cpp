#include "tensor_lifetime.hpp"

namespace c10d {
TensorLifetimePolicy protectTensorStorages(int, flagcxStream_t,
                                           const std::vector<c10::Storage> &) {
  return TensorLifetimePolicy::RetainUntilCompletion;
}
} // namespace c10d
