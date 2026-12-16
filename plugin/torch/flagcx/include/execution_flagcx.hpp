#pragma once
#include "event_fence_flagcx.hpp"
#include <ATen/core/Tensor.h>
#include <ATen/core/ivalue.h>
#include <ATen/core/ivalue_inl.h>
#include <atomic>
#include <chrono>
#include <exception>
#include <vector>

namespace c10d {
class flagcxTensorShelf {
public:
  const uint64_t sequence;
  explicit flagcxTensorShelf(uint64_t sequence) : sequence(sequence) {}
  struct Entry {
    at::Tensor tensor;
    c10::Storage storage;
  };
  void stash(const at::Tensor &tensor) {
    stash(Entry{tensor, tensor.storage()});
  }
  void stash(Entry entry) {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.push_back(std::move(entry));
  }
  std::vector<c10::ivalue::Future::WeakStorage> weakStorages() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<c10::ivalue::Future::WeakStorage> result;
    result.reserve(entries_.size());
    for (const auto &entry : entries_)
      result.push_back(entry.storage.getWeakStorageImpl());
    return result;
  }
  // Caller-thread operation. Never clear Tensor handles in the tracker.
  void unstash() {
    std::vector<Entry> release;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      release.swap(entries_);
    }
  }

private:
  mutable std::mutex mutex_;
  std::vector<Entry> entries_;
};

enum class flagcxExecutionResult : int64_t {
  Pending = -1,
  Success = 0,
  Timeout = 1,
  Error = 2
};
struct flagcxExecutionState {
  struct Snapshot {
    flagcxExecutionResult result;
    std::exception_ptr exception;
    bool deviceComplete;
    bool completionUncertain;
    bool fenceReady;
    bool canVerifyDrain;
  };
  explicit flagcxExecutionState(std::shared_ptr<flagcxStreamSlot> slot,
                                uint64_t sequence = 0)
      : slot(std::move(slot)),
        event(std::make_shared<flagcxEvent>(this->slot->device().type())),
        shelf(std::make_shared<flagcxTensorShelf>(sequence)),
        resultFuture(
            c10::make_intrusive<c10::ivalue::Future>(c10::IntType::get())) {}

  c10::intrusive_ptr<c10::ivalue::Future> getResultFuture() const {
    return resultFuture;
  }

  enum class Fence {
    Unspecified,
    RequirePending,
    RecordedOnRollback,
    FailedPredecessor
  };
  bool finish(flagcxExecutionResult next, std::exception_ptr error = nullptr,
              bool uncertain = false, Fence fence = Fence::Unspecified) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (next == flagcxExecutionResult::Error && uncertain)
        canVerifyDrain = false;
      if (result != flagcxExecutionResult::Pending ||
          (fence == Fence::RequirePending && fenceReady))
        return false;
      // Shutdown may already have proved the stream drained, while deferring
      // result publication until it releases its native lifetime gate.
      if (deviceComplete && next != flagcxExecutionResult::Success &&
          fence != Fence::FailedPredecessor)
        return false;
      if (uncertain && submissionGate)
        submissionGate->store(true);
      // Publish the rollback fence together with the failure. Pollers must
      // never see a pending Work with an already-queryable rollback fence.
      if (fence == Fence::RecordedOnRollback)
        submitted = true;
      canVerifyDrain =
          fence == Fence::RecordedOnRollback ||
          (next == flagcxExecutionResult::Timeout && uncertain && submitted);
      result = next;
      exception = std::move(error);
      deviceComplete |= next == flagcxExecutionResult::Success;
      completionUncertain = uncertain && !deviceComplete;
    }
    resultFuture->markCompleted(c10::IValue(static_cast<int64_t>(next)));
    return true;
  }
  Snapshot snapshot() const {
    std::lock_guard<std::mutex> lock(mutex);
    return {result,     exception,     deviceComplete, completionUncertain,
            fenceReady, canVerifyDrain};
  }
  // Only after an actual stream/event synchronization. Do not notify a Future
  // while shutdown holds the native lifetime gate. Accepted errors stay sticky.
  void disallowLateDrain() {
    std::lock_guard<std::mutex> lock(mutex);
    canVerifyDrain = false;
  }
  bool recordDrained(bool verifiedFence = false) {
    std::lock_guard<std::mutex> lock(mutex);
    if (completionUncertain && !(verifiedFence && canVerifyDrain))
      return false;
    canVerifyDrain = false;
    completionUncertain = false;
    deviceComplete = true;
    return true;
  }
  flagcxExecutionResult status() const { return snapshot().result; }
  void rethrow() const {
    auto saved = savedException();
    if (saved)
      std::rethrow_exception(saved);
  }
  std::exception_ptr savedException() const { return snapshot().exception; }
  bool timedOut(std::chrono::milliseconds overrideTimeout =
                    std::chrono::milliseconds(0)) const {
    auto limit = overrideTimeout.count() > 0 ? overrideTimeout : timeout;
    return limit.count() > 0 &&
           std::chrono::steady_clock::now() - started >= limit;
  }
  std::shared_ptr<std::atomic<bool>> submissionGate;
  std::shared_ptr<flagcxStreamSlot> slot;
  std::shared_ptr<flagcxEvent> event;
  std::shared_ptr<flagcxTensorShelf> shelf;
  // After submission only pollers holding the core mutex may access this list.
  std::vector<flagcxComm_t> healthComms;
  std::chrono::steady_clock::time_point started =
      std::chrono::steady_clock::now();
  std::chrono::milliseconds timeout{std::chrono::minutes(30)};
  std::shared_ptr<flagcxExecutionState> predecessor;
  void noteReadyFence() {
    std::lock_guard<std::mutex> lock(mutex);
    fenceReady = true;
  }
  bool isBarrier = false;
  std::atomic<bool> submissionStarted{false};
  std::atomic<bool> submitted{false};
  std::atomic<bool> healthQueriesExhausted{false};

private:
  const c10::intrusive_ptr<c10::ivalue::Future> resultFuture;

  mutable std::mutex mutex;
  flagcxExecutionResult result = flagcxExecutionResult::Pending;
  std::exception_ptr exception;
  bool fenceReady = false;
  bool deviceComplete = false;
  bool completionUncertain = false;
  bool canVerifyDrain = false;
};
} // namespace c10d
