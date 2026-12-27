#pragma once

#include "fixture.hpp"

void testGroupedWaitDeadline(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  ready = true;
  for (const auto [pgMs, waitMs] :
       {std::pair<int, int>{10000, 20}, {20, 10000}, {10000, 10000}}) {
    const bool expectTimeout = pgMs == 20 || waitMs == 20;
    auto backend = backendWithTimeout(store, pgMs);
    auto *pg = static_cast<flagcxBackend *>(backend.get());
    std::vector<at::Tensor> inputs{tensor()};
    std::vector<std::vector<at::Tensor>> outputs{{tensor()}};
    auto storage = inputs.front().storage().getWeakStorageImpl();
    const auto before = logEntries.size();
    c10::intrusive_ptr<Work> child;
    std::atomic<int> callbacks{0};
    holdGroupSubmission = expectTimeout;
    std::promise<void> waiting;
    auto owner = std::async(std::launch::async, [&, waitMs = waitMs] {
      applicationThread = true;
      pg->startCoalescing();
      child = pg->allgather(outputs, inputs);
      inputs.clear();
      nextGroupInProgress = true;
      waiting.set_value();
      try {
        assert(child->wait(std::chrono::milliseconds(waitMs)));
        assert(!expectTimeout);
        pg->endCoalescing();
      } catch (const c10::Error &e) {
        assert(expectTimeout && std::string(e.what_without_backtrace())
                                        .find("group submission timed out") !=
                                    std::string::npos);
      }
      auto status = static_cast<flagcxWork *>(child.get())->getFutureResult();
      // Work's terminal state is committed before its Future is notified.
      // The owner wait below also bounds this notification.
      status->addCallback([&](auto &) { ++callbacks; });
      status->waitAndThrow();
      assert(status->value().toInt() == (expectTimeout ? 1 : 0));
    });
    waiting.get_future().wait();
    // The owner must return before the test permits a pending GroupEnd to
    // succeed.
    assert(owner.wait_for(std::chrono::seconds(2)) ==
           std::future_status::ready);
    owner.get();
    assert(groupDepth == 0);
    auto error = child->exception();
    auto expectRetained = [&] {
      try {
        pg->shutdown();
        assert(false);
      } catch (const c10::Error &) {
        assert(!storage.expired());
      }
    };
    if (expectTimeout) {
      assert(error && !storage.expired());
      expectRetained(); // the SDK still reports InProgress
      holdGroupSubmission = false;
      ready = false;
      // The mock needs two progress queries before it confirms submission.
      expectRetained();
      expectRetained();
      expectRetained(); // submission confirmed, recovery event still pending
      ready = true;
    }
    pg->shutdown();
    assert(storage.expired() && child->exception() == error);
    assert(callbacks == 1);
    assert(static_cast<flagcxWork *>(child.get())
               ->getFutureResult()
               ->value()
               .toInt() == (expectTimeout ? 1 : 0));
    assert(std::count(logEntries.begin() + before, logEntries.end(),
                      "groupEnd") == 1);
  }
}

void testChildWaitBeforeGroupEnd(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  ready = true;
  auto backend = backendWithTimeout(store, 5000);
  auto *pg = static_cast<flagcxBackend *>(backend.get());
  std::vector<at::Tensor> inputs{tensor()};
  std::vector<std::vector<at::Tensor>> outputs{{tensor()}};
  auto storage = inputs.front().storage().getWeakStorageImpl();
  pg->startCoalescing();
  auto child = pg->allgather(outputs, inputs);
  inputs.clear();
  const auto beforeClose = logEntries.size();
  std::promise<void> locked, returned;
  auto holder = std::async(std::launch::async, [&] {
    std::lock_guard<flagcxCoreMutex> core(flagcxTorchCoreMutex());
    locked.set_value();
    assert(returned.get_future().wait_for(std::chrono::seconds(2)) ==
           std::future_status::ready);
  });
  locked.get_future().wait();
  try {
    child->wait(std::chrono::milliseconds(20));
    assert(false);
  } catch (const c10::Error &error) {
    assert(std::string(error.what_without_backtrace())
               .find("core lock for GroupEnd") != std::string::npos);
  }
  assert(groupDepth == 1 && !storage.expired() && !child->isCompleted());
  returned.set_value();
  holder.get();
  auto batch = pg->endCoalescing();
  assert(groupDepth == 0 && batch->wait() && child->wait());
  assert(child->getFuture()->value().toTensorVector().at(0).is_same(
      outputs[0][0]));
  assert(std::count(logEntries.begin() + beforeClose, logEntries.end(),
                    "groupEnd") == 1);
  assert(pg->allreduce(outputs[0])->wait());
  pg->shutdown();
  assert(storage.expired());
}

void testChildWaitDuringGroupEnd(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  auto backend = backendWithTimeout(store, 5000);
  auto pg = static_cast<flagcxBackend *>(backend.get());
  ready = true;
  std::vector<at::Tensor> inputs{tensor()};
  std::vector<std::vector<at::Tensor>> outputs{{tensor()}};
  pg->startCoalescing();
  auto child = pg->allgather(outputs, inputs);
  const auto beforeClose = logEntries.size();
  std::promise<void> closing;
  pendingGroupEnd = &closing;
  nextGroupInProgress = true;
  holdGroupSubmission = true;
  auto waiter = std::async(std::launch::async, [&] {
    applicationThread = true;
    assert(closing.get_future().wait_for(std::chrono::seconds(2)) ==
           std::future_status::ready);
    const auto start = std::chrono::steady_clock::now();
    try {
      child->wait(std::chrono::milliseconds(10));
      assert(false);
    } catch (const c10::Error &error) {
      assert(std::string(error.what_without_backtrace())
                 .find("waiting for grouped submission") != std::string::npos);
    }
    assert(std::chrono::steady_clock::now() - start < std::chrono::seconds(2));
    // Only the waiter can release the native group, after its own timeout.
    holdGroupSubmission = false;
  });
  pg->endCoalescing();
  waiter.get();
  assert(child->wait());
  auto status = static_cast<flagcxWork *>(child.get())->getFutureResult();
  status->waitAndThrow();
  assert(status->value().toInt() == 0 && child->isSuccess());
  pg->shutdown();
  assert(std::count(logEntries.begin() + beforeClose, logEntries.end(),
                    "groupEnd") == 1);
}

void testSubmittedChildWait(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  struct BackendWithLock : flagcxBackend {
    using flagcxBackend::flagcxBackend;
    using flagcxBackend::submissionMutex_;
  };
  auto pg = c10::make_intrusive<BackendWithLock>(store, 0, 1);
  std::vector<at::Tensor> inputs{tensor()};
  std::vector<std::vector<at::Tensor>> outputs{{tensor()}};
  pg->startCoalescing();
  auto child = pg->allgather(outputs, inputs);
  pg->endCoalescing();
  ready = true;
  // Model a later submitter holding the PG lock while the child is waited.
  {
    std::lock_guard lock(pg->submissionMutex_);
    auto waiter = std::async(std::launch::async, [&] {
      applicationThread = true;
      return child->wait(std::chrono::milliseconds(100));
    });
    assert(waiter.wait_for(std::chrono::seconds(2)) ==
           std::future_status::ready);
    assert(waiter.get());
  }
  {
    std::lock_guard lock(pg->submissionMutex_);
    auto reader = std::async(std::launch::async, [&] {
      auto future = child->getFuture();
      assert(future == child->getFuture());
      assert(future->value().toTensorVector().at(0).is_same(outputs[0][0]));
      assert(child->result().at(0).is_same(outputs[0][0]));
    });
    assert(reader.wait_for(std::chrono::seconds(2)) ==
           std::future_status::ready);
    reader.get();
  }

  pg->startCoalescing();
  auto published = pg->allgather(outputs, inputs);
  auto failed = pg->allgather(outputs, inputs);
  auto skipped = pg->allgather(outputs, inputs);
  // One Work fence, the aggregate Future, then the first and second child
  // Futures.
  recordsUntilFailure = 4;
  auto expectRecordError = [](auto read) {
    try {
      read();
      assert(false);
    } catch (const std::exception &error) {
      assert(std::string(error.what()).find("injected event record failure") !=
             std::string::npos);
    }
  };
  expectRecordError([&] { pg->endCoalescing(); });
  assert(published->getFuture()->completed());
  for (auto child : {failed, skipped}) {
    expectRecordError([&] { child->getFuture(); });
    expectRecordError([&] { child->result(); });
  }
  pg->shutdown();
}

void testShutdownOpenCollective(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  ready = true;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  std::vector<at::Tensor> values{tensor()};
  pg->startCoalescing();
  auto reduced = pg->allreduce(values);
  std::vector<std::vector<at::Tensor>> outputs{{tensor()}};
  auto gathered = pg->allgather(outputs, values);
  const auto before = logEntries.size();
  const int destroyed = commDestroys;
  pg->shutdown();
  assert(groupDepth == 0 && commDestroys == destroyed + 1);
  auto begin = logEntries.begin() + before;
  auto end = logEntries.end();
  assert(std::count(begin, end, "groupEnd") == 1);
  auto close = std::find(begin, end, "groupEnd");
  auto copy = std::find(close, end, "copy");
  assert(copy != end && std::any_of(copy + 1, end, [](const std::string &s) {
           return s.rfind("record:", 0) == 0;
         }));
  for (auto child : {reduced, gathered}) {
    assert(child->wait() && child->isSuccess());
    assert(child->getFuture()->value().toTensorVector().size() == 1);
  }
  pg->shutdown();

  auto pair = c10::make_intrusive<flagcxBackend>(store, 0, 2);
  auto beforeInit = initCalls.load();
  pair->startCoalescing();
  pair->send(values, 1, 0);
  pair->shutdown();
  assert(initCalls == beforeInit);
}

enum class GroupExit {
  Shutdown,
  ExplicitAbort,
  ThreadExit,
  InvalidChild,
  InvalidDevice,
  InvalidPool,
  InvalidSideHandle,
  InvalidReduceScatter,
  InvalidListReduceScatter
};

template <class Submit>
void submitTestRegion(c10d::flagcxBackend &pg, GroupExit exit, Submit submit) {
  auto run = [&] {
    applicationThread = true;
    pg.startCoalescing();
    submit();
    if (exit == GroupExit::ExplicitAbort)
      pg.abortCoalescing();
    if (exit == GroupExit::InvalidDevice || exit == GroupExit::InvalidPool ||
        exit == GroupExit::InvalidSideHandle) {
      std::vector<at::Tensor> values{tensor()};
      c10d::AllreduceOptions opts;
      opts.asyncOp = exit == GroupExit::InvalidPool;
      defaultPool = opts.asyncOp;
      exportNullHandle = exit == GroupExit::InvalidSideHandle;
      if (exit == GroupExit::InvalidDevice)
        values[0] = fakeTensor({4}, at::kFloat,
                               c10::Device(values[0].device().type(), 0));
      try {
        pg.allreduce(values, opts);
        assert(false);
      } catch (const c10::Error &error) {
        const char *expected = defaultPool        ? "default-stream placeholder"
                               : exportNullHandle ? "no usable native handle"
                                                  : "supports one device";
        assert(std::string(error.what()).find(expected) != std::string::npos);
      }
      defaultPool = exportNullHandle = false;
      assert(groupDepth == 0);
    }
    if (exit == GroupExit::InvalidReduceScatter) {
      auto input = tensor();
      auto output = fakeTensor({3}, input.scalar_type(), input.device());
      const int calls = reduceScatterCalls;
      try {
        pg._reduce_scatter_base(output, input);
        assert(false);
      } catch (const std::exception &error) {
        assert(std::string(error.what()).find("world size") !=
               std::string::npos);
      }
      assert(reduceScatterCalls == calls && groupDepth == 0);
    }
    if (exit == GroupExit::InvalidListReduceScatter) {
      auto first = tensor();
      std::vector<std::vector<at::Tensor>> inputs{
          {first, fakeTensor({2}, first.scalar_type(), first.device())}};
      std::vector<at::Tensor> outputs{tensor()};
      const int calls = reduceScatterCalls;
      try {
        pg.reduce_scatter(outputs, inputs);
        assert(false);
      } catch (const std::exception &error) {
        assert(std::string(error.what()).find("same size") !=
               std::string::npos);
      }
      assert(reduceScatterCalls == calls && groupDepth == 0);
    }
    if (exit == GroupExit::InvalidChild) {
      c10d::BarrierOptions invalid;
      invalid.device_ids = {0, 1};
      try {
        pg.barrier(invalid);
        assert(false);
      } catch (const c10::Error &error) {
        assert(std::string(error.what()).find("barrier supports one device") !=
               std::string::npos);
      }
      assert(groupDepth == 0);
    }
  };
  if (exit == GroupExit::ThreadExit)
    std::thread(run).join();
  else
    run();
}

void testUnavailableRollback(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  for (bool drop : {false, true}) {
    currentDevice = 0;
    ready = false;
    auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
    auto input = tensor(), output = tensor();
    auto storage = input.storage().getWeakStorageImpl();
    pg->startCoalescing();
    GraphInputScope registration;
    auto child = pg->_allgather_base(output, input);
    input = at::Tensor();
    assert(child && groupDepth == 1 && currentDevice == 0);
    // The second child's validation error must survive a failing rollback
    // guard, without attempting GroupEnd on device 0.
    deviceUnavailable = true;
    BarrierOptions invalid;
    invalid.device_ids = {0, 1};
    try {
      pg->barrier(invalid);
      assert(false);
    } catch (const c10::Error &e) {
      assert(std::string(e.what()).find("barrier supports one device") !=
             std::string::npos);
    }
    assert(groupDepth == 1 && currentDevice == 0 && !storage.expired());
    auto error = child->exception();
    assert(error && child->isCompleted());
    if (drop)
      pg.reset();
    deviceUnavailable = false;
    auto &registry = flagcxPendingBackendCleanup::instance();
    auto retry = [&] {
      if (drop)
        return registry.retry() == flagcxSuccess;
      try {
        pg->shutdown();
        return true;
      } catch (const c10::Error &) {
        return false;
      }
    };
    std::thread other([&] { assert(!retry()); });
    other.join();
    assert(groupDepth == 1 && !storage.expired());
    nextGroupInProgress = drop;
    assert(!retry());
    assert(groupDepth == 0 && currentDevice == 0 && !storage.expired());
    if (drop) {
      assert(!retry()); // second pending query
      assert(!retry()); // confirmed, but the recovery event is still pending
      assert(!storage.expired());
    }
    ready = true;
    assert(retry() && storage.expired() && child->exception() == error);
    assert(currentDevice == 0);
  }
  currentDevice = 1;
}

void testAbortedCollective(const c10::intrusive_ptr<c10d::HashStore> &store,
                           GroupExit exit) {
  using namespace c10d;
  for (bool nativeGroup : {true, false}) {
    homogeneous = nativeGroup;
    ready = false;
    auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 2);
    std::vector<at::Tensor> inputs{tensor()};
    std::vector<std::vector<at::Tensor>> outputs{{tensor(), tensor()}};
    auto weak = inputs[0].storage().getWeakStorageImpl();
    c10::intrusive_ptr<Work> child;
    submitTestRegion(*pg, exit, [&] {
      // Keep the first operation on the caller stream. The second operation
      // can then fail on its first pool lookup or a repeated side-stream
      // export.
      AllgatherOptions opts;
      opts.asyncOp = exit != GroupExit::InvalidPool &&
                     exit != GroupExit::InvalidSideHandle;
      GraphInputScope registration;
      child = pg->allgather(outputs, inputs, opts);
      assert(child);
      nextGroupInProgress = nativeGroup;
    });
    inputs.clear();
    auto status = static_cast<flagcxWork *>(child.get())->getFutureResult();
    assert(status->completed() && status->value().toInt() == 2);
    assert(child->exception() && !child->isSuccess());
    if (exit == GroupExit::ThreadExit && nativeGroup)
      child.reset();
    const auto destroyed = commDestroys.load();
    try {
      pg->shutdown();
      assert(false);
    } catch (const std::exception &) {
      assert(!weak.expired() && commDestroys == destroyed);
    }
    ready = true;
    pg->shutdown();
    assert(weak.expired() && commDestroys == destroyed + 1);
    assert(status->value().toInt() == 2);
    if (child)
      assert(child->exception() && !child->isSuccess());
  }
  homogeneous = true;
}

void testFailedShutdownFence(const c10::intrusive_ptr<c10d::HashStore> &store,
                             GroupExit exit) {
  using namespace c10d;
  for (bool failClose : {true, false}) {
    auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
    auto input = tensor(), output = tensor();
    auto weak = input.storage().getWeakStorageImpl();
    c10::intrusive_ptr<Work> child;
    submitTestRegion(*pg, exit, [&] {
      AllgatherOptions opts;
      opts.asyncOp = exit != GroupExit::InvalidPool;
      GraphInputScope registration;
      child = pg->_allgather_base(output, input, opts);
      assert(child);
      failGroupEnd = failClose;
      failEventRecord = !failClose;
    });
    input = at::Tensor();
    for (int i = 0; i < 2; ++i) {
      bool rejected = false;
      try {
        pg->shutdown();
      } catch (const std::exception &) {
        rejected = true;
      }
      assert(rejected && groupDepth == 0 && !weak.expired());
    }
    assert(!failGroupEnd && !failEventRecord);
    if (child)
      assert(child->exception());
    pg.reset();
    assert(!weak.expired());
  }
}

void testFailedNativeChild(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  std::vector<at::Tensor> first{tensor()}, second{tensor()};
  std::vector<std::vector<at::Tensor>> outputs{{tensor()}};
  auto firstStorage = first[0].storage().getWeakStorageImpl();
  auto secondStorage = second[0].storage().getWeakStorageImpl();
  pg->startCoalescing();
  auto child = pg->allgather(outputs, first);
  failAllReduce = true;
  try {
    pg->allreduce(second);
    assert(false);
  } catch (const c10::Error &error) {
    assert(std::string(error.what()).find("flagcxRemoteError") !=
           std::string::npos);
  }
  failAllReduce = false;
  assert(groupDepth == 0 && child->exception());
  first.clear();
  second.clear();
  ready = true;
  const int destroyed = commDestroys;
  try {
    pg->shutdown();
    assert(false);
  } catch (const c10::Error &) {
    assert(!firstStorage.expired() && !secondStorage.expired());
    assert(commDestroys == destroyed);
  }
}

void testFailedGroupedBarrier(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  ready = false;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  BarrierProbe probe;
  barrierProbe = &probe;
  pg->startCoalescing();
  BarrierOptions options;
  options.device_ids = {1};
  assert(pg->barrier(options));
  failGroupEnd = true;
  auto beforeEnd = logEntries.size();
  bool rejected = false;
  try {
    pg->endCoalescing();
  } catch (const std::exception &) {
    rejected = true;
  }
  assert(rejected && groupDepth == 0 && probe.allreduces == 1);
  assert(!probe.markers[0].storage.expired());
  assert(std::none_of(
      logEntries.begin() + beforeEnd, logEntries.end(),
      [](const std::string &entry) { return entry.rfind("record:", 0) == 0; }));
  rejected = false;
  try {
    pg->barrier(options);
  } catch (const std::exception &) {
    rejected = true;
  }
  assert(rejected);
  rejected = false;
  try {
    pg->shutdown();
  } catch (const std::exception &) {
    rejected = true;
  }
  assert(rejected && !probe.markers[0].storage.expired());
  barrierProbe = nullptr;
  pg.reset();
  assert(!probe.markers[0].storage.expired());
}
