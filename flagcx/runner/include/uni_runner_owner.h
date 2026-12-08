#ifndef FLAGCX_UNI_RUNNER_OWNER_H_
#define FLAGCX_UNI_RUNNER_OWNER_H_

#include <cstdint>

// The word belongs to the communicator, not to a replaceable prepared plan.
// An unsuccessful contender never releases the current host invocation.
class uniRunnerHostGuard {
public:
  explicit uniRunnerHostGuard(uint32_t &word, bool acquire = true)
      : word_(&word), acquired_(false) {
    if (!acquire)
      return;
    uint32_t expected = 0;
    acquired_ = __atomic_compare_exchange_n(word_, &expected, 1, false,
                                            __ATOMIC_ACQUIRE, __ATOMIC_RELAXED);
  }
  ~uniRunnerHostGuard() {
    if (acquired_)
      __atomic_store_n(word_, 0, __ATOMIC_RELEASE);
  }
  uniRunnerHostGuard(const uniRunnerHostGuard &) = delete;
  uniRunnerHostGuard &operator=(const uniRunnerHostGuard &) = delete;

  explicit operator bool() const { return acquired_; }
  bool owns(const uint32_t &word) const { return acquired_ && word_ == &word; }

private:
  uint32_t *word_;
  bool acquired_;
};

#endif
