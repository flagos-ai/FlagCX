#pragma once
#include "flagcx.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <new>
#include <utility>

// Core supports one rank per process, not concurrent host API mutation.
// Keep background error queries serialized with submit/lifecycle calls.
using flagcxCoreMutex = std::recursive_timed_mutex;
inline flagcxCoreMutex &flagcxTorchCoreMutex() {
  static auto *mutex = new flagcxCoreMutex;
  return *mutex;
}
template <typename Fn>
auto flagcxTorchCoreCall(Fn &&fn) -> decltype(fn()) {
  std::lock_guard<flagcxCoreMutex> lock(flagcxTorchCoreMutex());
  return fn();
}

using flagcxPairComms = std::map<std::pair<int, int>, flagcxComm_t>;

// A pending group close can outlive its PG. Only the submitting
// thread may close the group, even if its thread ID is later reused.
inline thread_local const void *flagcxPendingGroupOwner = nullptr;

// Retained callbacks own their remaining handles and dependencies. Retrying is
// explicit and runs on the caller's thread, with the original participants.
class flagcxPendingBackendCleanup {
public:
  static flagcxPendingBackendCleanup &instance() {
    // Pending tensor dependencies must not be destroyed by static teardown.
    // The registry has process lifetime; successful retries consume all owners.
    static auto *registry = new flagcxPendingBackendCleanup;
    return *registry;
  }
  // A wrapper/handle is its own retry node. Initialize the registry before
  // acquiring the native resource. The last shared_ptr's deleter may run
  // under memory pressure and must neither allocate nor drop dependencies.
  class Local {
    friend class flagcxPendingBackendCleanup;
    Local *next_ = nullptr;
    flagcxPendingBackendCleanup &registry_;
    virtual flagcxResult_t release() = 0;

  protected:
    explicit Local(flagcxPendingBackendCleanup &registry = instance())
        : registry_(registry) {}
    virtual ~Local() = default;
    Local(const Local &) = delete;
    Local &operator=(const Local &) = delete;

    static flagcxResult_t dispose(Local *owner) noexcept {
      flagcxResult_t result;
      try {
        result = owner->release();
      } catch (...) {
        result = flagcxInternalError;
      }
      if (result == flagcxSuccess) {
        delete owner;
      } else {
        auto &head = owner->registry_.local_;
        owner->next_ = head.load();
        while (!head.compare_exchange_weak(owner->next_, owner)) {
        }
      }
      return result;
    }
  };
#ifdef FLAGCX_TEST_LIFECYCLE
  inline static std::atomic<bool> failNextBackendRetention{false};
#endif
  using Clock = std::chrono::steady_clock;
  struct flagcxBackendCleanupEntry {
    const void *owner;
    std::function<flagcxResult_t(Clock::time_point)> drainGroup;
    std::function<flagcxResult_t(Clock::time_point)> release;
    // Owned by the state captured by both callbacks. Set only after join.
    const std::atomic<bool> *quarantined = nullptr;
    bool isolated() const { return quarantined && quarantined->load(); }
  };
  void retainBackend(flagcxBackendCleanupEntry cleanup) {
#ifdef FLAGCX_TEST_LIFECYCLE
    if (failNextBackendRetention.exchange(false))
      throw std::bad_alloc();
#endif
    std::lock_guard<std::mutex> lock(mutex_);
    auto &queue = cleanup.isolated() ? isolated_ : pending_;
    queue.push_back(std::move(cleanup));
  }
  flagcxResult_t retry() {
    decltype(pending_) work;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (retrying_)
        return flagcxInProgress;
      retrying_ = true;
      work.splice(work.end(), pending_);
    }
    flagcxResult_t first = flagcxSuccess;
    std::exception_ptr error;
    // Snapshot both queues before any callback can retire another owner.
    // Cross-rank communicators must be destroyed in order. Local resources
    // can be retried independently even if a communicator is still pending.
    auto *local = local_.exchange(nullptr);
    try {
      // An open group blocks finalize for every communicator on this thread.
      // Close just that boundary before ordered destruction. A live owner
      // outside this snapshot must finish its own shutdown first.
      // Pre-draining the submitting thread's group and retiring that same
      // backend later in this pass share one budget.
      const auto *groupOwner = flagcxPendingGroupOwner;
      const auto started = Clock::now();
      if (groupOwner) {
        auto owner =
            std::find_if(work.begin(), work.end(), [](const auto &entry) {
              return entry.owner == flagcxPendingGroupOwner;
            });
        first =
            owner == work.end() ? flagcxInProgress : owner->drainGroup(started);
      }
      while (first == flagcxSuccess && !work.empty()) {
        if (flagcxPendingGroupOwner) {
          first = flagcxInProgress;
          break;
        }
        auto &entry = work.front();
        first =
            entry.release(entry.owner == groupOwner ? started : Clock::now());
        if (first == flagcxSuccess)
          work.pop_front();
      }
    } catch (...) {
      error = std::current_exception();
      first = flagcxInternalError;
    }
    while (local) {
      auto *node = local;
      local = node->next_;
      auto result = Local::dispose(node);
      if (first == flagcxSuccess)
        first = result;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      // A retry can itself encounter a terminal transport failure. Stop this
      // round on its error. Never replay its close or destroy it on later
      // coordinated retries. Preserve the order of all other communicators.
      for (auto it = work.begin(); it != work.end();) {
        auto entry = it++;
        if (entry->isolated())
          isolated_.splice(isolated_.end(), work, entry);
      }
      pending_.splice(pending_.begin(), work);
      // Destroying a completed callback may have queued a dependent cleanup.
      if (first == flagcxSuccess && (!pending_.empty() || local_.load()))
        first = flagcxInProgress;
      retrying_ = false;
    }
    if (error)
      std::rethrow_exception(error);
    return first;
  }

private:
  std::atomic<Local *> local_{nullptr};
  bool retrying_ = false;
  std::mutex mutex_;
  std::list<flagcxBackendCleanupEntry> pending_;
  // Process lifetime. The transport may still access these allocations.
  std::list<flagcxBackendCleanupEntry> isolated_;
};
