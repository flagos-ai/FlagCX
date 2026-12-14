#pragma once
#include "flagcx.h"
#include <exception>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <utility>

// Core supports one rank per process, not concurrent host API mutation.
// Keep background error queries serialized with submit/lifecycle calls.
inline std::recursive_mutex &flagcxTorchCoreMutex() {
  static auto *mutex = new std::recursive_mutex;
  return *mutex;
}
template <typename Fn>
auto flagcxTorchCoreCall(Fn &&fn) -> decltype(fn()) {
  std::lock_guard<std::recursive_mutex> lock(flagcxTorchCoreMutex());
  return fn();
}

using flagcxPairComms = std::map<std::pair<int, int>, flagcxComm_t>;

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
  void retain(std::function<flagcxResult_t()> cleanup) {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.push_back({std::move(cleanup), false});
  }
  void retainBackend(std::function<flagcxResult_t()> cleanup) {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.push_back({std::move(cleanup), true});
  }
  flagcxResult_t retry() {
    std::list<Entry> work;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (retrying_)
        return flagcxInProgress;
      retrying_ = true;
      work.splice(work.end(), pending_);
    }
    flagcxResult_t first = flagcxSuccess;
    std::exception_ptr error;
    bool backendBlocked = false;
    for (auto it = work.begin(); it != work.end();) {
      auto entry = it++;
      // Keep cross-rank communicator destruction ordered. Independent local
      // stream wrappers and device handles can still be released on this pass.
      if (entry->backend && backendBlocked)
        continue;
      flagcxResult_t result;
      try {
        result = entry->cleanup();
      } catch (...) {
        if (first == flagcxSuccess)
          error = std::current_exception();
        result = flagcxInternalError;
      }
      if (result == flagcxSuccess) {
        work.erase(entry);
      } else {
        backendBlocked |= entry->backend;
        if (first == flagcxSuccess)
          first = result;
      }
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      pending_.splice(pending_.begin(), work);
      // Destroying a completed callback may have queued a dependent cleanup.
      if (first == flagcxSuccess && !pending_.empty())
        first = flagcxInProgress;
      retrying_ = false;
    }
    if (error)
      std::rethrow_exception(error);
    return first;
  }

private:
  struct Entry {
    std::function<flagcxResult_t()> cleanup;
    bool backend;
  };
  bool retrying_ = false;
  std::mutex mutex_;
  std::list<Entry> pending_;
};
