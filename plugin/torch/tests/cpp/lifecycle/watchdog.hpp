#pragma once

#include "fixture.hpp"

void testIdleWatchdog(const std::shared_ptr<c10d::flagcxStreamSlot> &slot) {
  using namespace c10d;
  struct Access : flagcxBackend {
    using flagcxBackend::WatchdogState;
  };
  Access::WatchdogState watchdog;
  auto gate = std::make_shared<flagcxWorkCompletion>();
  auto uncertain = std::make_shared<flagcxExecutionState>(slot);
  uncertain->finish(flagcxExecutionResult::Error, nullptr, true);
  watchdog.batches.push_back({uncertain});
  std::thread worker([&] { watchdog.run(gate, slot->device()); });
  const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!gate->unsafe && std::chrono::steady_clock::now() < limit)
    std::this_thread::yield();
  assert(gate->unsafe);
  {
    // The first scan has quarantined this batch. Detect any extra scans of
    // the same queue by observing the private test gate.
    std::lock_guard<std::mutex> lock(watchdog.mutex);
    gate->unsafe = false;
  }
  watchdog.cv.notify_one();
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  auto next = std::make_shared<flagcxExecutionState>(slot);
  next->recordDrained();
  {
    std::lock_guard<std::mutex> lock(watchdog.mutex);
    assert(!gate->unsafe);
    watchdog.batches.push_back({next});
  }
  watchdog.cv.notify_one();
  next->getResultFuture()->waitAndThrow();
  {
    std::lock_guard<std::mutex> lock(watchdog.mutex);
    assert(gate->unsafe);
    watchdog.stop = true;
  }
  watchdog.cv.notify_all();
  worker.join();
  assert(watchdog.exited && watchdog.batches.size() == 1);
}

// Direct Future callbacks execute inline on the notifying thread. Exercise
// the noexcept watchdog in a separate process, including native query errors.
void testStatusCallbackFailures() {
  using namespace c10d;
  using Result = flagcxExecutionResult;
  struct Access : flagcxBackend {
    using flagcxBackend::WatchdogState;
  };
  auto context = flagcxDeviceContext::create();
  assert(flagcxDeviceHandleInit(&context->handle) == flagcxSuccess);
  auto stream = flagcxTorchRuntime::pool(
      c10::Device(flagcxTorchRuntime::deviceType(), 1));
  auto slot = flagcxStreamSlot::create(
      stream, flagcxTorchRuntime::nativeHandle(stream), context);
  enum class Mode { EventError, CommError, Timeout, Success };
  for (auto mode :
       {Mode::EventError, Mode::CommError, Mode::Timeout, Mode::Success}) {
    Access::WatchdogState watchdog;
    auto lifetime = std::make_shared<flagcxWorkCompletion>();
    auto first = std::make_shared<flagcxExecutionState>(slot);
    auto second = std::make_shared<flagcxExecutionState>(slot);
    for (auto &state : {first, second}) {
      state->event->record(slot);
      state->submitted = true;
      watchdog.batches.push_back({state});
    }
    flagcxComm comm{0, 1};
    if (mode == Mode::CommError) {
      first->healthComms.push_back(&comm);
      nativeError = flagcxRemoteError;
    }
    ready = mode != Mode::Timeout;
    first->tightenDeadline(std::chrono::steady_clock::now());
    const auto expected = mode == Mode::Success   ? Result::Success
                          : mode == Mode::Timeout ? Result::Timeout
                                                  : Result::Error;
    int calls = 0;
    std::exception_ptr original;
    auto status = first->getResultFuture();
    status->addCallback([&](c10::ivalue::Future &future) {
      ++calls;
      assert(future.value().toInt() == static_cast<int64_t>(expected));
      original = first->savedException();
      ready = true;
      if (mode == Mode::CommError)
        throw 17;
      throw std::runtime_error("status callback failure");
    });
    watchdog.stop = true;
    std::thread worker([&] {
      failNextQuery = mode == Mode::EventError;
      watchdog.run(lifetime, slot->device());
    });
    worker.join();
    nativeError = flagcxSuccess;
    assert(watchdog.exited && calls == 1 && !status->hasError());
    assert(first->status() == expected && first->savedException() == original);
    assert(bool(original) == (expected != Result::Success));
    assert(first->snapshot().canVerifyDrain == (mode == Mode::Timeout));
    assert(second->status() == Result::Success);
    assert(second->getResultFuture()->completed());
  }
}

void testWatchdogDevice(const std::shared_ptr<c10d::flagcxStreamSlot> &slot) {
  using namespace c10d;
  struct Access : flagcxBackend {
    using flagcxBackend::WatchdogState;
  };
  ready = true;
  for (bool fail : {false, true}) {
    Access::WatchdogState watchdog;
    auto lifetime = std::make_shared<flagcxWorkCompletion>();
    flagcxComm comm{0, 1};
    std::vector<std::shared_ptr<flagcxExecutionState>> states;
    for (int i = 0; i < 2; ++i) {
      auto state = std::make_shared<flagcxExecutionState>(slot);
      state->event->record(slot);
      state->submitted = true;
      state->healthComms.push_back(&comm);
      states.push_back(state);
      watchdog.batches.push_back({state});
    }
    watchdog.stop = true;
    std::thread worker([&] {
      assert(currentDevice == 0 && slot->device().index() == 1);
      expectedPollDevice = 1;
      deviceUnavailable = fail;
      watchdog.run(lifetime, slot->device());
      assert(currentDevice == 0 && deviceBindings == 1);
    });
    worker.join();
    assert(watchdog.exited && lifetime->unsafe == fail);
    assert(comm.healthQueries == (fail ? 0 : 2));
    assert(watchdog.batches.size() == (fail ? 2 : 0));
    for (const auto &state : states) {
      assert(state->getResultFuture()->completed());
      assert(state->status() == (fail ? flagcxExecutionResult::Error
                                      : flagcxExecutionResult::Success));
      assert(state->snapshot().canVerifyDrain == fail);
    }
  }
}

void testHealthQuerySupport(
    const std::shared_ptr<c10d::flagcxStreamSlot> &slot) {
  using namespace c10d;
  flagcxComm unsupported{0, 1}, supported{0, 1};
  unsupported.supportsHealthQuery = false;
  auto makePending = [&](std::vector<flagcxComm_t> comms) {
    auto state = std::make_shared<flagcxExecutionState>(slot);
    state->healthComms = std::move(comms);
    state->event->record(slot);
    state->submitted = true;
    return c10::make_intrusive<flagcxWork>(
        OpType::ALLREDUCE, state, std::make_shared<flagcxWorkCompletion>());
  };
  ready = false;
  // No watchdog runs on these Works. Each entry must observe an existing
  // native failure before installing an irreversible stream dependency.
  for (auto operation : {0, 1, 2}) {
    for (bool failed : {false, true}) {
      flagcxComm comm{0, 1};
      auto work = makePending({&comm});
      nativeError = failed ? flagcxRemoteError : flagcxSuccess;
      std::vector<EventUse> trace;
      eventTrace = &trace;
      bool threw = false;
      try {
        if (operation == 0)
          work->wait();
        else if (operation == 1)
          work->synchronize();
        else
          work->blockCurrentStream();
      } catch (const std::exception &) {
        threw = true;
      }
      eventTrace = nullptr;
      assert(threw == failed && comm.healthQueries == 1);
      if (failed) {
        assert(trace.empty() && work->exception());
      } else {
        assert(trace.size() == 1 && !trace.front().record &&
               trace.front().stream == currentStream);
      }
    }
  }
  nativeError = flagcxSuccess;
  auto completed = makePending({&supported});
  ready = true;
  std::vector<EventUse> trace;
  eventTrace = &trace;
  assert(completed->wait() && trace.empty());
  eventTrace = nullptr;
  ready = false;
  supported.healthQueries = 0;
  auto single = makePending({&unsupported});
  std::thread caller([&] {
    expectedPollDevice = slot->device().index();
    assert(!single->isCompleted() && unsupported.healthQueries == 1);
    assert(currentDevice == 0);
  });
  caller.join();
  {
    std::lock_guard<flagcxCoreMutex> lock(flagcxTorchCoreMutex());
    ready = true;
    auto result =
        std::async(std::launch::async, [&] { return single->isSuccess(); });
    assert(result.wait_for(std::chrono::seconds(2)) ==
           std::future_status::ready);
    assert(result.get() && unsupported.healthQueries == 1);
  }

  ready = false;
  // One communicator has an unsupported vendor and a working proxy.
  flagcxComm hybrid{0, 1};
  hybrid.supportsHealthQuery = false;
  hybrid.hasProxy = true;
  auto hybridWork = makePending({&hybrid});
  auto status = hybridWork->getFutureResult();
  assert(!hybridWork->isCompleted() && hybrid.healthQueries == 1);
  nativeError = flagcxRemoteError;
  ready = true;
  assert(hybridWork->isCompleted() && hybridWork->exception());
  assert(hybrid.healthQueries == 2 && status->value().toInt() == 2);
  nativeError = flagcxSuccess;
  ready = false;
  auto mixed = makePending({&unsupported, &supported});
  assert(!mixed->isCompleted());
  assert(unsupported.healthQueries == 2 && supported.healthQueries == 1);
  nativeError = flagcxRemoteError;
  ready = true;
  assert(mixed->isCompleted() && mixed->exception());
  assert(unsupported.healthQueries == 2 && supported.healthQueries == 2);
  nativeError = flagcxSuccess;
  ready = false;
}

void testPrefixOutcome(const std::shared_ptr<c10d::flagcxStreamSlot> &slot) {
  using namespace c10d;
  using Result = flagcxExecutionResult;
  ready = true;
  for (bool drained : {false, true}) {
    for (auto outcome : {Result::Success, Result::Timeout, Result::Error}) {
      auto first = std::make_shared<flagcxExecutionState>(slot);
      auto next = std::make_shared<flagcxExecutionState>(slot);
      first->event->record(slot);
      first->submitted = true;
      next->predecessor = first;
      next->event->record(slot);
      next->submitted = true;
      if (drained)
        assert(next->recordDrained()); // shutdown verified its own fence
      auto work = c10::make_intrusive<flagcxWork>(
          OpType::COALESCED, next, std::make_shared<flagcxWorkCompletion>());
      auto status = work->getFutureResult();
      auto error = outcome == Result::Success
                       ? nullptr
                       : std::make_exception_ptr(
                             std::runtime_error("earlier prefix failed"));
      std::promise<void> polled;
      auto producer = std::async(std::launch::async, [&] {
        polled.get_future().wait();
        first->finish(outcome, error, outcome != Result::Success);
      });
      assert(!work->isCompleted() && !status->completed());
      polled.set_value();
      producer.get();
      assert(work->isCompleted() &&
             work->isSuccess() == (outcome == Result::Success));
      assert(work->exception() == error);
      assert(status->value().toInt() ==
             static_cast<int64_t>(outcome == Result::Success ? Result::Success
                                                             : Result::Error));
      assert(!drained || next->snapshot().deviceComplete);
      assert(next->snapshot().canVerifyDrain ==
             (!drained && outcome == Result::Timeout));
      if (!drained && outcome == Result::Timeout) {
        // Another poller observing the same failure cannot invalidate the
        // recorded event. A real error on this segment must still do so.
        assert(!next->finish(
            Result::Error, error, true,
            flagcxExecutionState::Fence::VerifiablePredecessorFailure));
        assert(next->snapshot().canVerifyDrain);
        assert(!next->finish(Result::Error, error, true));
        assert(!next->snapshot().canVerifyDrain && !next->recordDrained(true));
      }
      try {
        work->wait();
        assert(!error);
      } catch (...) {
        assert(error && std::current_exception() == error);
      }
    }
  }
  // Shutdown merges untracked batches before the watchdog list. A successor
  // may therefore drain before its predecessor's result has been published.
  struct Backend : flagcxBackend {
    using flagcxBackend::flagcxBackend;
    using flagcxBackend::inflightTensorBatches_;
    using flagcxBackend::watchdog_;
  };
  for (auto outcome : {Result::Success, Result::Timeout, Result::Error}) {
    auto pg =
        c10::make_intrusive<Backend>(c10::make_intrusive<HashStore>(), 0, 1);
    auto first = std::make_shared<flagcxExecutionState>(slot, 1);
    auto next = std::make_shared<flagcxExecutionState>(slot, 2);
    next->predecessor = first;
    for (auto state : {first, next}) {
      state->event->record(slot);
      state->submitted = true;
    }
    auto error = std::make_exception_ptr(std::runtime_error("failed prefix"));
    if (outcome != Result::Success)
      first->finish(outcome, error, outcome == Result::Timeout);
    pg->watchdog_->batches.push_back({first});
    pg->inflightTensorBatches_.push_back({next});
    pg->shutdown();
    assert(first->status() == outcome && next->snapshot().deviceComplete);
    assert(next->status() ==
           (outcome == Result::Success ? Result::Success : Result::Error));
    assert(next->getResultFuture()->completed());
    assert(outcome == Result::Success || next->savedException() == error);
  }
}

void testExecutionTransitions() {
  using namespace c10d;
  using Result = flagcxExecutionResult;
  auto context = flagcxDeviceContext::create();
  assert(flagcxDeviceHandleInit(&context->handle) == flagcxSuccess);
  auto stream = flagcxTorchRuntime::pool(
      c10::Device(flagcxTorchRuntime::deviceType(), 1));
  auto slot = flagcxStreamSlot::create(
      stream, flagcxTorchRuntime::nativeHandle(stream), context);
  for (const auto outcomes : {std::make_pair(Result::Success, Result::Timeout),
                              std::make_pair(Result::Timeout, Result::Success),
                              std::make_pair(Result::Error, Result::Success),
                              std::make_pair(Result::Success, Result::Error),
                              std::make_pair(Result::Timeout, Result::Error)}) {
    auto state = std::make_shared<flagcxExecutionState>(slot);
    std::atomic<int> notifications{0};
    auto notification = state->getResultFuture()->then(
        [&](c10::ivalue::Future &future) {
          assert(state->snapshot().result ==
                 outcomes.first); // no state lock held
          ++notifications;
          return future.value();
        },
        c10::IntType::get());
    std::mutex mutex;
    std::condition_variable cv;
    bool winnerFinished = false, won = false, lost = false;
    auto error = std::make_exception_ptr(std::runtime_error("winning error"));
    std::thread winner([&] {
      won = state->finish(outcomes.first,
                          outcomes.first == Result::Success ? nullptr : error,
                          outcomes.first != Result::Success);
      {
        std::lock_guard<std::mutex> lock(mutex);
        winnerFinished = true;
      }
      cv.notify_all();
    });
    std::thread loser([&] {
      {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return winnerFinished; });
      }
      lost = state->finish(outcomes.second, error,
                           outcomes.second != Result::Success);
    });
    winner.join();
    loser.join();
    const auto observed = state->snapshot();
    notification->wait();
    assert(won && !lost && notifications == 1);
    assert(observed.result == outcomes.first);
    assert(observed.deviceComplete == (outcomes.first == Result::Success));
    assert(observed.completionUncertain == (outcomes.first != Result::Success));
    assert(observed.exception ==
           (outcomes.first == Result::Success ? nullptr : error));
    assert(notification->value().toInt() ==
           static_cast<int64_t>(outcomes.first));
    if (observed.completionUncertain)
      assert(
          !state->recordDrained()); // keep the existing uncertain-error policy
  }
  auto drained = std::make_shared<flagcxExecutionState>(slot);
  assert(drained->recordDrained());
  assert(!drained->finish(Result::Timeout, nullptr, true));
  assert(drained->status() == Result::Pending &&
         !drained->getResultFuture()->completed());
  assert(drained->finish(Result::Success));
  auto drainableError = std::make_shared<flagcxExecutionState>(slot);
  auto savedError =
      std::make_exception_ptr(std::runtime_error("drainable error"));
  assert(drainableError->finish(Result::Error, savedError, false));
  assert(drainableError->recordDrained());
  assert(!drainableError->finish(Result::Success));
  assert(drainableError->snapshot().deviceComplete &&
         drainableError->status() == Result::Error);
  assert(drainableError->savedException() == savedError);
  testPrefixOutcome(slot);
  testIdleWatchdog(slot);
  testWatchdogDevice(slot);
  testHealthQuerySupport(slot);
}

void testLateTimeout(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  ready = false;
  CompletionRace race;
  race.waiter = std::this_thread::get_id();
  completionRace = &race;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  std::vector<at::Tensor> xs{tensor()};
  auto work = pg->allreduce(xs);
  {
    std::unique_lock<std::mutex> lock(race.mutex);
    assert(race.cv.wait_for(lock, std::chrono::seconds(2),
                            [&] { return race.trackerBlocked; }));
  }
  std::atomic<int> notifications{0};
  auto notification =
      static_cast<flagcxWork *>(work.get())
          ->getFutureResult()
          ->then(
              [&](c10::ivalue::Future &future) {
                assert(work->isSuccess()); // callback can reenter polling
                                           // without a lock
                ++notifications;
                return future.value();
              },
              c10::IntType::get());
  std::thread competitor([&] {
    {
      std::unique_lock<std::mutex> lock(race.mutex);
      race.competitor = std::this_thread::get_id();
      assert(race.cv.wait_for(lock, std::chrono::seconds(2),
                              [&] { return race.waiterBlocked; }));
    }
    ready = true;
    assert(work->isCompleted() && work->isSuccess());
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    {
      std::lock_guard<std::mutex> lock(race.mutex);
      race.releaseWaiter = true;
    }
    race.cv.notify_all();
  });
  assert(work->wait(std::chrono::milliseconds(1)));
  competitor.join();
  {
    std::lock_guard<std::mutex> lock(race.mutex);
    race.releaseTracker = true;
  }
  completionRace = nullptr;
  race.cv.notify_all();
  notification->wait();
  assert(notifications == 1 && notification->value().toInt() == 0);
  auto next = pg->allreduce(xs);
  assert(next->wait()); // the late timeout must not poison new submissions
  pg->shutdown();
  assert(work->wait() && work->isSuccess());
}
