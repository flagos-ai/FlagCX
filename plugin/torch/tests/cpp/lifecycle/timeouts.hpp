#pragma once

#include "fixture.hpp"

void testUnlimitedPgTimeout(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  // Inspect the submitted deadline without shortening the PG shutdown budget.
  struct Access : flagcxBackend {
    using flagcxBackend::flagcxBackend;
    auto pendingState() {
      std::lock_guard<std::mutex> lock(watchdog_->mutex);
      assert(watchdog_->batches.size() == 1);
      return watchdog_->batches.front().state;
    }
  };
  for (int order : {0, 1, 2}) {
    auto pg = c10::make_intrusive<Access>(store, 0, 1);
    std::vector<at::Tensor> values{tensor()};
    ready = false;
    if (order)
      pg->startCoalescing();
    if (order == 1)
      pg->allreduce(values);
    BarrierOptions opts;
    opts.timeout = order ? std::chrono::seconds(30) : std::chrono::hours(1);
    const auto before = std::chrono::steady_clock::now();
    auto work = pg->barrier(opts);
    const auto after = std::chrono::steady_clock::now();
    if (order) {
      pg->allreduce(values);
      work = pg->endCoalescing();
    }
    auto state = pg->pendingState();
    const auto deadline = state->deadline();
    assert(deadline >= before + opts.timeout &&
           deadline <= after + opts.timeout);
    assert(!work->isCompleted());
    if (order) {
      state->tightenDeadline(std::chrono::steady_clock::now());
      assert(work->isCompleted() && work->exception());
    }
    ready = true;
    if (!order)
      assert(work->wait());
    pg->shutdown();
    assert(bool(work->exception()) == bool(order));
  }
  for (int pgMs : {0, -1}) {
    auto backend = backendWithTimeout(store, pgMs);
    auto pg = static_cast<flagcxBackend *>(backend.get());
    std::vector<at::Tensor> values{tensor()};
    ready = true;
    assert(pg->allreduce_coalesced(values)->wait());
    // The mock requires two pending polls before accepting the group.
    nextGroupInProgress = true;
    ready = false;
    auto work = pg->allreduce_coalesced(values);
    assert(work && !work->isCompleted());
    auto status = static_cast<flagcxWork *>(work.get())->getFutureResult();
    auto complete = std::async(std::launch::async, [] {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      ready = true;
    });
    pg->shutdown();
    complete.get();
    assert(work->isSuccess() && status->completed());

    auto limited = backendWithTimeout(store, pgMs);
    ready = false;
    auto pending = limited->allreduce(values);
    try {
      pending->wait(std::chrono::milliseconds(20));
      assert(false);
    } catch (const std::exception &) {
      assert(pending->exception());
    }
    ready = true;
    limited->shutdown();
    assert(pending->exception());
  }
}

void testReadyWithBusyCore(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  for (bool injectError : {false, true}) {
    auto backend = backendWithTimeout(store, 100);
    auto pg = static_cast<flagcxBackend *>(backend.get());
    std::vector<at::Tensor> values{tensor()};
    ready = false;
    setenv("FLAGCX_BLOCKING_WAIT", "1", 1);
    auto work = pg->allreduce(values);
    unsetenv("FLAGCX_BLOCKING_WAIT");
    auto barrier = pg->barrier();
    auto status = static_cast<flagcxWork *>(work.get())->getFutureResult();
    {
      std::lock_guard<flagcxCoreMutex> core(flagcxTorchCoreMutex());
      ready = true;
      auto waiter = std::async(std::launch::async, [&] {
        try {
          work->wait(std::chrono::milliseconds(10));
        } catch (const c10::Error &) {
          return true;
        }
        return false;
      });
      assert(waiter.wait_for(std::chrono::seconds(1)) ==
                 std::future_status::ready &&
             waiter.get());
      for (auto blocked : {work, barrier}) {
        auto defaultWait = std::async(std::launch::async, [&] {
          try {
            blocked->wait();
          } catch (const c10::Error &) {
            return true;
          }
          return false;
        });
        assert(defaultWait.wait_for(std::chrono::seconds(1)) ==
                   std::future_status::ready &&
               defaultWait.get());
      }
      assert(!status->completed());
      if (injectError)
        nativeError = flagcxRemoteError;
    }
    status->waitAndThrow();
    assert(status->value().toInt() == (injectError ? 2 : 0));
    nativeError = flagcxSuccess;
    if (!injectError) {
      assert(pg->allreduce(values)->wait());
      pg->shutdown();
    }
  }
  auto backend = backendWithTimeout(store, 100);
  auto *pg = static_cast<flagcxBackend *>(backend.get());
  std::vector<at::Tensor> inputs{tensor()};
  ready = false;
  auto work = pg->allreduce(inputs);
  auto status = static_cast<flagcxWork *>(work.get())->getFutureResult();
  {
    std::lock_guard<flagcxCoreMutex> core(flagcxTorchCoreMutex());
    ready = true;
    auto close = std::async(std::launch::async, [&] {
      try {
        pg->shutdown();
      } catch (const c10::Error &) {
        return true;
      }
      return false;
    });
    assert(close.wait_for(std::chrono::seconds(2)) ==
               std::future_status::ready &&
           close.get());
    assert(!status->completed());
  }
  status->waitAndThrow();
  assert(status->value().toInt() == 0);
  pg->shutdown();
}

void testDeviceDiscoveryFailure() {
  using namespace c10d;
  deviceUnavailable = true;
  for (bool retryFree : {false, true}) {
    const auto before = handleFrees.load();
    failHandleFreeOnce = retryFree;
    try {
      c10::make_intrusive<flagcxBackend>(c10::make_intrusive<HashStore>(), 0,
                                         1);
      assert(false);
    } catch (const c10::Error &error) {
      assert(std::string(error.what()).find("flagcxUnhandledDeviceError") !=
             std::string::npos);
    }
    assert(unavailableSelections == 0);
    assert(handleFrees == before + (retryFree ? 0 : 1));
    auto &registry = flagcxPendingBackendCleanup::instance();
    assert(registry.retry() == flagcxSuccess && handleFrees == before + 1);
    assert(registry.retry() == flagcxSuccess && handleFrees == before + 1);
    assert(unavailableSelections == 0);
  }
  deviceUnavailable = false;
}

void testCleanupRetryOrder() {
  flagcxPendingBackendCleanup registry;
  std::vector<int> calls;
  bool pending = true;
  registry.retainBackend({nullptr, {}, [&](auto) {
                            calls.push_back(1);
                            return pending ? flagcxInProgress : flagcxSuccess;
                          }});
  registry.retainBackend({nullptr, {}, [&](auto) {
                            calls.push_back(2);
                            return flagcxSuccess;
                          }});
  struct LocalProbe final : flagcxPendingBackendCleanup::Local {
    std::vector<int> &calls;
    bool first = true;
    LocalProbe(flagcxPendingBackendCleanup &registry, std::vector<int> &calls)
        : Local(registry), calls(calls) {}
    flagcxResult_t release() override {
      if (std::exchange(first, false))
        throw std::bad_alloc();
      calls.push_back(3);
      return flagcxSuccess;
    }
    static void enqueue(flagcxPendingBackendCleanup &registry,
                        std::vector<int> &calls) {
      assert(dispose(new LocalProbe(registry, calls)) == flagcxInternalError);
    }
  };
  LocalProbe::enqueue(registry, calls);
  assert(registry.retry() == flagcxInProgress);
  assert((calls == std::vector<int>{1, 3}));
  pending = false;
  assert(registry.retry() == flagcxSuccess);
  assert((calls == std::vector<int>{1, 3, 1, 2}));
}

void testLateTimeoutDrain(const c10::intrusive_ptr<c10d::HashStore> &store,
                          bool healthError, bool throwCallback = false) {
  using namespace c10d;
  ready = false;
  auto backend = backendWithTimeout(store, 250);
  auto pg = static_cast<flagcxBackend *>(backend.get());
  auto input = tensor(), output = tensor();
  auto weak = input.storage().getWeakStorageImpl();
  auto work = pg->_allgather_base(output, input);
  auto status = static_cast<flagcxWork *>(work.get())->getFutureResult();
  std::atomic<int> callbacks{0};
  status->addCallback([&](c10::ivalue::Future &) {
    ++callbacks;
    if (throwCallback)
      throw std::runtime_error("timeout callback failure");
  });
  input = at::Tensor();
  {
    const c10::Stream consumer(c10::Stream::UNSAFE, output.device(), 41);
    c10::StreamGuard guard(consumer);
    std::vector<EventUse> trace;
    eventTrace = &trace;
    try {
      work->wait(std::chrono::milliseconds(5));
      assert(false);
    } catch (const std::exception &) {
      status->waitAndThrow();
      assert(status->value().toInt() == 1);
    }
    eventTrace = nullptr;
    // A host timeout cannot retract a wait already enqueued on this stream.
    assert(trace.empty() && currentStream == consumer.id());
  }
  try {
    pg->shutdown();
    assert(false);
  } catch (const std::exception &) {
    assert(!weak.expired());
  }
  ready = true;
  if (healthError) {
    // An observed native error disqualifies this timeout from late recovery,
    // including future retries that might no longer see the native error.
    for (auto error : {flagcxRemoteError, flagcxSuccess}) {
      nativeError = error;
      try {
        pg->shutdown();
        assert(false);
      } catch (const std::exception &) {
        assert(!weak.expired() && status->value().toInt() == 1);
      }
    }
    return;
  }
  pg->shutdown();
  assert(weak.expired() && work->exception() && !work->isSuccess());
  assert(callbacks == 1 && status->value().toInt() == 1);
}

void testBufferedRollbackReentry(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  struct Access : flagcxBackend {
    using flagcxBackend::flagcxBackend;
    auto pendingStatus() { return (*p2pBatch_)->state->getResultFuture(); }
    bool unlinked() const {
      return !p2pBatch_ && inflightTensorBatches_.empty();
    }
  };
  const int before = initCalls;
  const int handles = handleFrees;
  const int outstanding = copies - frees;
  {
    auto pg = c10::make_intrusive<Access>(store, 0, 2);
    int releases = 0;
    float data[4]{};
    auto deleter = [&] {
      ++releases;
      assert(pg->unlinked());
      pg->shutdown();
    };
    std::vector<at::Tensor> values{tensor()};
    values[0].storage().set_data_ptr(c10::DataPtr(
        data, &deleter,
        [](void *p) { (*static_cast<decltype(deleter) *>(p))(); },
        values[0].device()));
    auto storage = values[0].storage().getWeakStorageImpl();
    pg->startCoalescing();
    assert(pg->send(values, 1, 0));
    values.clear();
    assert(!storage.expired() && releases == 0);
    pg->abortCoalescing();
    pg->shutdown();
    assert(storage.expired() && releases == 1);
  }
  {
    GraphInputScope registration;
    auto pg = c10::make_intrusive<Access>(store, 0, 2);
    std::vector<at::Tensor> values{tensor()};
    pg->startCoalescing();
    auto child = pg->recv(values, 1, 0);
    assert(child);
    int callbacks = 0;
    pg->pendingStatus()->addCallback([&](c10::ivalue::Future &status) {
      ++callbacks;
      assert(status.value().toInt() ==
             static_cast<int64_t>(flagcxExecutionResult::Error));
      assert(pg->unlinked());
      pg->shutdown();
    });
    pg->abortCoalescing();
    pg->shutdown();
    assert(callbacks == 1 && child->isCompleted() && child->exception());
  }
  assert(initCalls == before && groupDepth == 0);
  assert(handleFrees == handles + 2 && copies - frees == outstanding);
}

void testP2PGraphChildren(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  GraphInputScope scope;
  ready = true;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 3);
  std::vector<at::Tensor> input{tensor()}, output{tensor()};
  auto before = initCalls.load();
  pg->startCoalescing();
  auto child = pg->recv(output, 2, 0);
  assert(child && !child->isCompleted());
  try {
    child->wait();
    assert(false);
  } catch (const c10::Error &) {
  }
  assert(initCalls == before && groupDepth == 0);
  pg->abortCoalescing();
  assert(child->isCompleted() && child->exception());
  pg->startCoalescing();
  child = pg->recv(output, 2, 0);
  auto original = output[0].storage();
  auto replacement = tensor();
  output[0].unsafeGetTensorImpl()->set_storage_keep_dtype(
      replacement.storage());
  auto sender = pg->send(input, 1, 0);
  assert(sender && initCalls == before);
  auto batch = pg->endCoalescing();
  assert(batch->getFutureResult() == child->getFutureResult());
  assert(sender->getFutureResult() == child->getFutureResult());
  assert(child->wait() && sender->wait());
  assert(
      child->getFuture()->value().toTensorVector().at(0).storage().is_alias_of(
          original));
  assert(sender->result().at(0).is_same(input[0]));
  pg->shutdown();
}

void testPendingSuccessorTimeout(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  using Result = flagcxExecutionResult;
  struct Access : flagcxBackend {
    using flagcxBackend::flagcxBackend;
    auto currentState() { return (*collectiveBatch_)->state; }
  };
  ready = false;
  auto pg = c10::make_intrusive<Access>(store, 0, 1);
  pg->startCoalescing();
  AllgatherOptions opts;
  opts.asyncOp = true;
  opts.timeout = std::chrono::seconds(30);
  auto input = tensor(), output = tensor();
  auto first = pg->_allgather_base(output, input, opts);
  first->getFuture(); // Close the first prefix without waiting for completion.
  opts.timeout = std::chrono::seconds(5);
  auto nextInput = tensor(), nextOutput = tensor();
  auto storage = nextInput.storage().getWeakStorageImpl();
  auto second = pg->_allgather_base(nextOutput, nextInput, opts);
  auto state = pg->currentState();
  assert(state->predecessor &&
         state->deadline() < state->predecessor->deadline());
  auto batch = pg->endCoalescing();
  nextInput = at::Tensor();
  auto status = second->getFutureResult();
  assert(batch->getFutureResult() == status);
  std::atomic<int> callbacks{0};
  status->addCallback([&](c10::ivalue::Future &) { ++callbacks; });
  {
    // Only this thread can query the communicator while the lock is held.
    std::lock_guard<flagcxCoreMutex> core(flagcxTorchCoreMutex());
    nativeError = flagcxInProgress;
    ready = true;
    assert(!first->isCompleted() && !second->isCompleted());
    assert(state->snapshot().fenceReady &&
           state->predecessor->snapshot().fenceReady);
    state->tightenDeadline(std::chrono::steady_clock::now());
    // A deferred query alone cannot time out a ready event.
    auto deferred =
        std::async(std::launch::async, [&] { return second->isCompleted(); });
    assert(!deferred.get() && !status->completed());
    assert(second->isCompleted() && second->exception());
    assert(!first->isCompleted() && batch->exception() == second->exception());
    assert(status->value().toInt() == static_cast<int64_t>(Result::Timeout));
    assert(callbacks == 1 && !storage.expired());
    nativeError = flagcxSuccess;
    assert(first->isSuccess());
  }
  pg->shutdown();
  assert(storage.expired() && callbacks == 1);
  assert(second->exception() && !batch->isSuccess());
  assert(status->value().toInt() == static_cast<int64_t>(Result::Timeout));
}

void testLatePrefixDrain(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  using Result = flagcxExecutionResult;
  testPendingSuccessorTimeout(store);
  ready = false;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  std::vector<c10::intrusive_ptr<Work>> children;
  std::vector<c10::ivalue::Future::WeakStorage> inputs;
  pg->startCoalescing();
  // Pool -> current -> pool forces three separately submitted segments.
  for (bool async : {true, false, true}) {
    auto input = tensor(), output = tensor();
    inputs.push_back(input.storage().getWeakStorageImpl());
    AllgatherOptions options;
    options.asyncOp = async;
    GraphInputScope registration;
    children.push_back(pg->_allgather_base(output, input, options));
    assert(children.back());
  }
  auto batch = pg->endCoalescing();
  std::atomic<int> callbacks{0};
  for (auto &child : children) {
    auto status = static_cast<flagcxWork *>(child.get())->getFutureResult();
    status->addCallback([&](c10::ivalue::Future &) { ++callbacks; });
  }
  try {
    children.front()->wait(std::chrono::milliseconds(5));
    assert(false);
  } catch (const std::exception &) {
    assert(children.front()->exception());
  }
  for (auto &child : children) {
    assert(child->isCompleted() && !child->isSuccess());
    assert(child->exception() == children.front()->exception());
  }
  assert(batch->isCompleted() && !batch->isSuccess());
  const int destroyed = commDestroys;
  try {
    pg->shutdown();
    assert(false);
  } catch (const c10::Error &) {
    assert(commDestroys == destroyed);
    for (const auto &input : inputs)
      assert(!input.expired());
  }
  ready = true;
  pg->shutdown();
  pg->shutdown();
  assert(commDestroys == destroyed + 1 && callbacks == 3);
  for (size_t i = 0; i < children.size(); ++i) {
    auto status =
        static_cast<flagcxWork *>(children[i].get())->getFutureResult();
    assert(status->value().toInt() ==
           static_cast<int64_t>(i == 0 ? Result::Timeout : Result::Error));
    assert(inputs[i].expired() && children[i]->exception());
  }
}

void testDeadlineAndQuarantine(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  ready = false;
  std::vector<at::Tensor> inputs{tensor()};
  auto backend = backendWithTimeout(store, 100);
  auto pg = static_cast<flagcxBackend *>(backend.get());
  auto pending = pg->allreduce(inputs);
  auto status = static_cast<flagcxWork *>(pending.get())->getFutureResult();
  std::promise<bool> rejected;
  status->addCallback([&](c10::ivalue::Future &result) {
    assert(result.value().toInt() == 1);
    try {
      pg->allreduce(inputs);
      rejected.set_value(false);
    } catch (const c10::Error &) {
      rejected.set_value(true);
    }
  });
  // Simulate another PG inside a host-blocking core call. Neither deadline
  // progress nor reentrant rejection may depend on releasing this mutex.
  {
    std::lock_guard<flagcxCoreMutex> core(flagcxTorchCoreMutex());
    auto done = rejected.get_future();
    assert(done.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
    assert(done.get());
  }

  auto closing = backendWithTimeout(store, 200);
  auto closer = static_cast<flagcxBackend *>(closing.get());
  auto work = closer->allreduce(inputs);
  auto second = closer->allreduce(inputs);
  auto saved = static_cast<flagcxWork *>(second.get())->getFutureResult();
  auto before = std::chrono::steady_clock::now();
  auto drain = std::async(std::launch::async, [&] {
    try {
      closer->shutdown();
    } catch (const c10::Error &) {
      return true;
    }
    return false;
  });
  try {
    work->wait(std::chrono::milliseconds(20));
    assert(false);
  } catch (const std::exception &) {
  }
  assert(drain.wait_for(std::chrono::seconds(2)) == std::future_status::ready &&
         drain.get());
  saved->waitAndThrow();
  assert(saved->value().toInt() == 1 && work->exception());
  assert(std::chrono::steady_clock::now() - before < std::chrono::seconds(2));
  ready = true;
}

void testPendingSubmissionRetry(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  auto &registry = flagcxPendingBackendCleanup::instance();
  const auto before = logEntries.size();
  const int destroyed = commDestroys;
  ready = false;
  holdGroupSubmission = true;
  std::vector<c10::ivalue::Future::WeakStorage> storages;
  for (bool pair : {false, true}) {
    auto backend = backendWithTimeout(store, 20);
    auto *pg = static_cast<flagcxBackend *>(backend.get());
    std::vector<at::Tensor> values{tensor()};
    storages.push_back(values[0].storage().getWeakStorageImpl());
    nextGroupInProgress = true;
    try {
      if (pair) {
        pg->startCoalescing();
        pg->send(values, 0, 0);
        pg->recv(values, 0, 0);
        pg->endCoalescing();
      } else {
        pg->allreduce_coalesced(values);
      }
      assert(false);
    } catch (const c10::Error &e) {
      assert(std::string(e.what()).find("group submission timed out") !=
             std::string::npos);
    }
    // Drop the backend while its native submission is still pending.
  }
  assert(registry.retry() == flagcxInProgress);
  holdGroupSubmission = false;
  for (int i = 0; i < 3; ++i)
    assert(registry.retry() == flagcxInProgress);
  assert(!storages[0].expired() && !storages[1].expired());
  assert(commDestroys == destroyed);
  ready = true;
  assert(registry.retry() == flagcxInProgress);
  assert(storages[0].expired() && !storages[1].expired());
  assert(registry.retry() == flagcxInProgress);
  assert(registry.retry() == flagcxSuccess);
  assert(storages[1].expired() && commDestroys == destroyed + 2);
  assert(std::count(logEntries.begin() + before, logEntries.end(),
                    "groupEnd") == 2);
}

void testPeerInitRecovery() {
  using namespace c10d;
  struct FailingStore : HashStore {
    void set(const std::string &key,
             const std::vector<uint8_t> &value) override {
      if (key.find("flagcx/p2p/0:3/") == 0)
        throw std::runtime_error("injected pair store failure");
      HashStore::set(key, value);
    }
  };
  auto pg = c10::make_intrusive<flagcxBackend>(
      c10::make_intrusive<FailingStore>(), 0, 4);
  const int destroyed = commDestroys;
  const auto before = logEntries.size();
  ready = false;
  std::vector<at::Tensor> input{tensor()};
  auto storage = input.front().storage().getWeakStorageImpl();
  pg->startCoalescing();
  for (int peer = 1; peer <= 3; ++peer)
    pg->send(input, peer, 0);
  input.clear();
  try {
    pg->endCoalescing();
    assert(false);
  } catch (const std::runtime_error &e) {
    assert(std::string(e.what()) == "injected pair store failure");
  }
  assert(!storage.expired() && commDestroys == destroyed);
  ready = true;
  pg->shutdown();
  pg->shutdown();
  assert(storage.expired() && commDestroys == destroyed + 2);
  assert(std::count(logEntries.begin() + before, logEntries.end(),
                    "groupEnd") == 2);
}

void testPendingPeerRecovery(const c10::intrusive_ptr<c10d::HashStore> &store,
                             int peers, int pendingPeer, bool alias = false,
                             bool nativeFailure = false) {
  using namespace c10d;
  auto backend = backendWithTimeout(store, 30, peers + 1);
  auto pg = static_cast<flagcxBackend *>(backend.get());
  const int destroyed = commDestroys;
  const auto before = logEntries.size();
  ready = false;
  std::vector<at::Tensor> input{tensor()};
  auto storage = input[0].storage().getWeakStorageImpl();
  std::vector<EventUse> trace;
  std::vector<c10::StreamId> streams;
  eventTrace = &trace;
  c10::intrusive_ptr<Work> child;
  pg->startCoalescing();
  for (int peer = 1; peer <= peers; ++peer) {
    GraphInputScope registration;
    if (alias && peer > 1)
      poolIndex += 3;
    child = pg->send(input, peer, 0);
    streams.push_back(trace.back().stream);
  }
  input.clear();
  pendingPeerCountdown = pendingPeer;
  holdGroupSubmission = true;
  try {
    pg->endCoalescing();
    assert(false);
  } catch (const c10::Error &error) {
    assert(std::string(error.what()).find("group submission timed out") !=
           std::string::npos);
  }
  assert(pendingPeerCountdown == 0 && groupDepth == 0);
  auto status = static_cast<flagcxWork *>(child.get())->getFutureResult();
  assert(status->completed() && status->value().toInt() == 1);
  child.reset();
  auto retry = [&] {
    try {
      pg->shutdown();
      assert(false);
    } catch (const c10::Error &) {
      assert(!storage.expired() && commDestroys == destroyed);
    }
  };
  trace.clear();
  retry(); // Still pending, no fence is safe.
  holdGroupSubmission = false;
  retry();
  retry();
  assert(trace.empty());
  if (nativeFailure) {
    nativeError = flagcxRemoteError;
    retry();
    nativeError = flagcxSuccess;
    ready = true;
    retry();
    assert(trace.empty());
  } else {
    failEventRecord = true;
    retry(); // The SDK accepted submission, but recording the fence failed.
    assert(!failEventRecord && trace.empty());
    retry(); // Recovery fence recorded, device still pending.
    const int joins = alias ? 0 : pendingPeer - 1;
    assert(trace.size() == 2 * joins + 1);
    for (int i = 0; i < joins; ++i) {
      const auto &record = trace[2 * i], &wait = trace[2 * i + 1];
      assert(record.record && record.stream == streams[i + 1]);
      assert(!wait.record && wait.stream == streams[0] &&
             wait.event == record.event);
    }
    assert(trace.back().record && trace.back().stream == streams[0]);
    ready = true;
    pg->shutdown();
    assert(storage.expired() && commDestroys == destroyed + pendingPeer);
  }
  eventTrace = nullptr;
  assert(status->value().toInt() == 1);
  assert(std::count(logEntries.begin() + before, logEntries.end(),
                    "groupEnd") == pendingPeer);
}
