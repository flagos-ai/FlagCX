#pragma once
#include "event_flagcx.hpp"
#include <ATen/core/Tensor.h>
#include <ATen/core/ivalue.h>
#include <ATen/core/ivalue_inl.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <vector>

namespace c10d {
using FlagcxDeadline = std::chrono::steady_clock::time_point;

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
  c10::Storage pinFirstStorage() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.empty() ? c10::Storage{} : entries_.front().storage;
  }
  std::vector<c10::ivalue::Future::WeakStorage> weakStorages(
      std::vector<c10::ivalue::Future::WeakStorage> result = {}) const {
    std::lock_guard<std::mutex> lock(mutex_);
    // Reserve once. Later prefixes use the vector's geometric growth.
    if (result.empty())
      result.reserve(entries_.size());
    for (const auto &entry : entries_)
      result.push_back(entry.storage.getWeakStorageImpl());
    return result;
  }
  // A direct Work.wait and wait_tensor both call the same backend method.
  // Defer whole-Work cleanup until all result storages are safe to consume.
  bool deferUnregister(const c10::intrusive_ptr<Work> &work) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (entries_.empty())
      return false; // A concurrent caller already drained this shelf.
    c10::weak_intrusive_ptr<Work> weak(work);
    if (std::find(waited_.begin(), waited_.end(), weak) == waited_.end())
      waited_.push_back(std::move(weak));
    return true;
  }
  // Caller-thread operation. Never clear Tensor handles in the tracker.
  void unstash() {
    std::vector<Entry> release;
    std::vector<c10::weak_intrusive_ptr<Work>> waited;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      release.swap(entries_);
      waited.swap(waited_);
    }
    for (const auto &weak : waited) {
      if (auto work = weak.lock())
        c10d::unregister_work(work);
    }
  }

private:
  mutable std::mutex mutex_;
  std::vector<Entry> entries_;
  std::vector<c10::weak_intrusive_ptr<Work>> waited_;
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
      : slot(std::move(slot)), event(this->slot->device().type()),
        shelf(std::make_shared<flagcxTensorShelf>(sequence)),
        resultFuture(
            c10::make_intrusive<c10::ivalue::Future>(c10::IntType::get())) {}

  c10::intrusive_ptr<c10::ivalue::Future> getResultFuture() const {
    return resultFuture;
  }

  // Only getFuture() subscribes. The payload must survive dropped Work
  // handles without keeping the PG or this execution state alive.
  struct P2POutput {
    c10::intrusive_ptr<c10::ivalue::Future> future;
    c10::IValue value;
    std::vector<c10::ivalue::Future::WeakStorage> storages;

    void publish(c10::Stream submission, flagcxExecutionResult result,
                 std::exception_ptr error) noexcept;
    void dispatch(c10::Stream submission, flagcxExecutionResult result,
                  std::exception_ptr error) noexcept;
  };

  void subscribe(P2POutput &output) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (result == flagcxExecutionResult::Pending) {
        pendingOutputs.push_back(std::move(output));
        return;
      }
    }
    // First getFuture() after completion. No callback can be registered
    // yet, so a caller on the inter-op pool can safely publish inline.
    output.publish(slot->torchStream(), result, exception);
  }

  enum class Fence {
    Unspecified,
    RequirePending,
    RecordedOnRollback,
    FailedPredecessor,
    VerifiablePredecessorFailure
  };
  bool finish(flagcxExecutionResult next, std::exception_ptr error = nullptr,
              bool uncertain = false, Fence fence = Fence::Unspecified) {
    std::vector<P2POutput> outputs;
    {
      std::lock_guard<std::mutex> lock(mutex);
      const bool inherited = fence == Fence::FailedPredecessor ||
                             fence == Fence::VerifiablePredecessorFailure;
      // A late native error revokes a timeout's drain proof. A competing
      // poller propagating a logical prefix failure has no such evidence.
      if (next == flagcxExecutionResult::Error && uncertain && !inherited)
        canVerifyDrain = false;
      if (result != flagcxExecutionResult::Pending ||
          (fence == Fence::RequirePending && fenceReady))
        return false;
      // Shutdown may already have proved the stream drained, while deferring
      // result publication until it releases its native lifetime gate.
      if (deviceComplete && next != flagcxExecutionResult::Success &&
          !inherited)
        return false;
      if (uncertain && submissionGate)
        submissionGate->store(true);
      // Publish the rollback fence together with the failure. Pollers must
      // never see a pending Work with an already-queryable rollback fence.
      if (fence == Fence::RecordedOnRollback)
        submitted = true;
      canVerifyDrain = !deviceComplete && submitted && uncertain &&
                       (fence == Fence::RecordedOnRollback ||
                        fence == Fence::VerifiablePredecessorFailure ||
                        next == flagcxExecutionResult::Timeout);
      result = next;
      exception = std::move(error);
      deviceComplete |= next == flagcxExecutionResult::Success;
      completionUncertain = uncertain && !deviceComplete;
      outputs.swap(pendingOutputs);
    }
    // Dispatch before public status callbacks, which may consume the outputs.
    for (auto &output : outputs)
      output.dispatch(slot->torchStream(), next, exception);
    publishResultNoThrow(next);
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
  // Shutdown owns this failed, unsubmitted batch. Only a successful
  // group close followed by a new fence authorizes late verification.
  void recordGroupRecoveryFence() {
    std::lock_guard<std::mutex> lock(mutex);
    TORCH_CHECK(!submitted && completionUncertain &&
                    result != flagcxExecutionResult::Pending,
                "Invalid group recovery fence");
    submitted = true;
    canVerifyDrain = true;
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
  // A child Work can be observed while the owner adds more operations.
  // Later children may shorten the shared deadline, never extend it.
  void tightenDeadline(FlagcxDeadline candidate) {
    std::lock_guard<std::mutex> lock(mutex);
    if (candidate < deadline_)
      deadline_ = candidate;
  }
  FlagcxDeadline deadline() const {
    std::lock_guard<std::mutex> lock(mutex);
    return deadline_;
  }
  bool timedOut() const {
    return std::chrono::steady_clock::now() >= deadline();
  }
  std::shared_ptr<std::atomic<bool>> submissionGate;
  std::shared_ptr<flagcxStreamSlot> slot;
  flagcxEvent event;
  std::shared_ptr<flagcxTensorShelf> shelf;
  // After submission only pollers holding the core mutex may access this list.
  std::vector<flagcxComm_t> healthComms;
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
  // markCompleted runs callbacks inline after committing the value. Their
  // exceptions must not reach the native error path or revoke a drain fence.
  void publishResultNoThrow(flagcxExecutionResult next) noexcept {
    try {
      resultFuture->markCompleted(c10::IValue(static_cast<int64_t>(next)));
    } catch (const std::exception &e) {
      handlePublicationFailure(std::current_exception(), e.what());
    } catch (...) {
      handlePublicationFailure(std::current_exception(), "unknown exception");
    }
  }
  void handlePublicationFailure(std::exception_ptr error,
                                const char *detail) noexcept {
    const bool published = resultFuture->completed();
    if (!published) {
      // A failure before publication must also wake status waiters.
      try {
        resultFuture->setErrorIfNeeded(std::move(error));
      } catch (...) {
        // Error notification can itself run a throwing callback.
      }
    }
    try {
      TORCH_WARN("FlagCX Work status ", published ? "callback" : "publication",
                 " failed: ", detail);
    } catch (...) {
      // Warning handlers can throw too.
    }
  }
  const c10::intrusive_ptr<c10::ivalue::Future> resultFuture;
  std::vector<P2POutput> pendingOutputs;

  mutable std::mutex mutex;
  FlagcxDeadline deadline_ = FlagcxDeadline::max();
  flagcxExecutionResult result = flagcxExecutionResult::Pending;
  std::exception_ptr exception;
  bool fenceReady = false;
  bool deviceComplete = false;
  bool completionUncertain = false;
  bool canVerifyDrain = false;
};
} // namespace c10d
