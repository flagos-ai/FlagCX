#pragma once

#include "fixture.hpp"

int hostThreadCount() {
#if defined(__APPLE__)
  struct proc_taskinfo info {};
  assert(proc_pidinfo(getpid(), PROC_PIDTASKINFO, 0, &info, sizeof(info)) ==
         sizeof(info));
  return info.pti_threadnum;
#else
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line))
    if (line.find("Threads:") == 0)
      return std::stoi(line.substr(8));
  throw std::runtime_error("Cannot read process thread count");
#endif
}

void testSharedWatchdog(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  ready = false;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  std::vector<at::Tensor> inputs{tensor()};
  std::vector<c10::intrusive_ptr<Work>> works{pg->allreduce(inputs)};
  // The first submit has started this PG's watchdog. Other PGs can finish
  // retiring threads while this test runs. Further submits and subscriptions
  // must stay within the already observed thread count.
  const int threads = hostThreadCount();
  for (int i = 1; i < 1000; ++i)
    works.push_back(pg->allreduce(inputs));
  assert(hostThreadCount() <= threads);
  std::vector<c10::intrusive_ptr<c10::ivalue::Future>> callbacks;
  std::thread::id publisher;
  std::mutex mutex;
  for (auto &work : works) {
    auto *w = static_cast<flagcxWork *>(work.get());
    auto status = w->getFutureResult();
    assert(!status->completed() && status == w->getFutureResult());
    callbacks.push_back(status->then(
        [&](c10::ivalue::Future &future) {
          std::lock_guard<std::mutex> guard(mutex);
          if (publisher == std::thread::id{})
            publisher = std::this_thread::get_id();
          assert(publisher != callerThread &&
                 publisher == std::this_thread::get_id());
          return future.value();
        },
        c10::IntType::get()));
  }
  assert(hostThreadCount() <= threads);
  works.clear(); // Only the PG now tracks these pending operations.
  ready = true;
  for (auto &cb : callbacks) {
    cb->waitAndThrow();
    assert(cb->value().toInt() == 0);
  }
  pg->shutdown();
}

void testBackendReleaseWithLiveChild(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  enum class Close { Implicit, Explicit, Retry };
  for (auto mode : {Close::Implicit, Close::Explicit, Close::Retry}) {
    ready = true;
    auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
    auto input = tensor(), output = tensor();
    auto storage = input.storage().getWeakStorageImpl();
    pg->startCoalescing();
    auto child = pg->_allgather_base(output, input);
    auto whole = pg->endCoalescing();
    auto status = static_cast<flagcxWork *>(child.get())->getFutureResult();
    status->waitAndThrow();
    assert(status->value().toInt() == 0);
    whole.reset();
    input = at::Tensor();
    assert(!storage.expired());
    const int destroyed = commDestroys;
    if (mode == Close::Explicit)
      pg->shutdown();
    failDestroy = mode == Close::Retry;
    pg.reset();
    if (mode == Close::Retry) {
      assert(commDestroys == destroyed);
      failDestroy = false;
      assert(flagcxPendingBackendCleanup::instance().retry() == flagcxSuccess);
    }
    assert(commDestroys == destroyed + 1 && storage.expired());
    assert(child->wait() && child->isSuccess());
    assert(child->result().at(0).is_same(output));
    assert(child->getFuture()->value().toTensorVector().at(0).is_same(output));
    child.reset();
    assert(commDestroys == destroyed + 1);
  }
}

void testHostRetryOrder(const c10::intrusive_ptr<c10d::HashStore> &store,
                        bool failRecord) {
  using namespace c10d;
  auto &registry = flagcxPendingBackendCleanup::instance();
  assert(registry.retry() == flagcxSuccess);
  const int first = initCalls + 1;
  std::vector<int> destroyed;
  destroyTrace = &destroyed;

  // A times out with its original completion event still pending.
  ready = false;
  auto a = backendWithTimeout(store, 5000);
  auto input = tensor(), output = tensor();
  auto storageA = input.storage().getWeakStorageImpl();
  auto work = a->_allgather_base(output, input);
  input = at::Tensor();
  try {
    work->wait(std::chrono::milliseconds(5));
    assert(false);
  } catch (const std::exception &) {
    assert(work->exception());
  }
  a.reset();

  // B fails to close its group through destruction. Its thread-local group
  // now prevents even A's otherwise unrelated communicator from finalizing.
  auto b = backendWithTimeout(store, 5000);
  auto pg = static_cast<flagcxBackend *>(b.get());
  std::vector<at::Tensor> xs{tensor()};
  auto storageB = xs[0].storage().getWeakStorageImpl();
  closeFailures = 10;
  pg->startCoalescing();
  GraphInputScope registration;
  auto child = pg->recv(xs, 0, 0);
  try {
    pg->endCoalescing();
    assert(false);
  } catch (const c10::Error &) {
    assert(child && child->exception());
  }
  auto error = child->exception();
  xs.clear();
  assert(groupDepth == 1);
  // B still belongs to the caller, not the retry queue.
  ready = true;
  assert(registry.retry() == flagcxInProgress);
  b.reset();
  assert(groupDepth == 1 && destroyed.empty());
  closeFailures = 0;
  closePending = 1;
  assert(registry.retry() == flagcxInProgress);
  assert(groupDepth == 1 && destroyed.empty());
  assert(!storageA.expired() && !storageB.expired());

  if (failRecord) {
    failEventRecord = true;
    try {
      registry.retry();
      assert(false);
    } catch (const c10::Error &) {
      assert(!failEventRecord);
    }
  } else {
    // A closed host boundary alone must not release pending device storage.
    ready = false;
    assert(registry.retry() == flagcxInProgress);
    ready = true;
  }
  assert(groupDepth == 0 && !storageB.expired() && destroyed.empty());
  const int closed = closeAttempts;
  assert(registry.retry() == flagcxSuccess);
  assert(registry.retry() == flagcxSuccess);
  assert(closeAttempts == closed && groupDepth == 0);
  assert((destroyed == std::vector<int>{first, first + 1}));
  destroyTrace = nullptr;
  assert(work->exception() && child->exception() == error);
  child.reset();
  assert(storageA.expired() && storageB.expired());

  auto c = backendWithTimeout(store, 5000);
  xs.push_back(tensor());
  assert(c->recv(xs, 0, 0)->wait());
  c->shutdown();
}

void testShelfShutdown(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  struct Backend : flagcxBackend {
    using flagcxBackend::flagcxBackend;
    using flagcxBackend::watchdog_;
  };
  for (bool startGroup : {false, true}) {
    ready = false;
    auto pg = c10::make_intrusive<Backend>(store, 0, 1);
    auto input = tensor(), output = tensor();
    float data[4]{};
    int releases = 0;
    input.storage().set_data_ptr(
        c10::InefficientStdFunctionContext::makeDataPtr(
            data,
            [&](void *) {
              assert(applicationThread);
              ++releases;
              pg->shutdown();
            },
            input.device()));
    auto storage = input.storage().getWeakStorageImpl();
    auto work = pg->_allgather_base(output, input);
    input = at::Tensor();
    work.reset();
    ready = true;
    // Wait for the actual handoff without consuming the completed shelf.
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (;;) {
      {
        std::lock_guard lock(pg->watchdog_->mutex);
        if (!pg->watchdog_->shelves.empty())
          break;
      }
      assert(std::chrono::steady_clock::now() < deadline);
      std::this_thread::yield();
    }
    assert(releases == 0 && !storage.expired());
    const int destroyed = commDestroys;
    lastSendBuffer = nullptr;
    std::vector<at::Tensor> xs{tensor()};
    try {
      if (startGroup)
        pg->startCoalescing();
      else
        pg->send(xs, 0, 0);
      assert(false);
    } catch (const c10::Error &error) {
      assert(std::string(error.what()).find("has been shut down") !=
             std::string::npos);
    }
    assert(releases == 1 && storage.expired() && commDestroys == destroyed + 1);
    assert(!lastSendBuffer && groupDepth == 0);
  }
}

void testHeteroP2PRollback(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  homogeneous = false;
  setenv("FLAGCX_CLUSTER_SPLIT_LIST", "2", 1);
  enum class Mode {
    InvalidPeer,
    RecvThenAllReduce,
    SendThenBarrier,
    Abort,
    Unavailable,
    Shutdown,
    Submitted
  };
  for (auto mode :
       {Mode::InvalidPeer, Mode::RecvThenAllReduce, Mode::SendThenBarrier,
        Mode::Abort, Mode::Unavailable, Mode::Shutdown, Mode::Submitted}) {
    currentDevice = 1;
    ready = false;
    const int destroyed = commDestroys;
    auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
    currentDevice = 0;
    std::vector<at::Tensor> xs{tensor()};
    auto storage = xs.front().storage().getWeakStorageImpl();
    const auto start = logEntries.size();
    pg->startCoalescing();
    GraphInputScope registration;
    auto child =
        mode == Mode::SendThenBarrier ? pg->send(xs, 0, 0) : pg->recv(xs, 0, 0);
    assert(child && groupDepth == 0);
    const auto before = logEntries.size();
    assert(std::none_of(logEntries.begin() + start, logEntries.end(),
                        [](const std::string &item) {
                          return item == "groupStart" || item == "submit";
                        }));
    if (mode == Mode::RecvThenAllReduce || mode == Mode::SendThenBarrier) {
      try {
        if (mode == Mode::RecvThenAllReduce)
          pg->allreduce(xs);
        else
          pg->barrier({});
        assert(false);
      } catch (const c10::Error &e) {
        assert(std::string(e.what()).find("Cannot mix collective and P2P") !=
               std::string::npos);
      }
    } else if (mode == Mode::InvalidPeer) {
      try {
        pg->recv(xs, 1, 0);
        assert(false);
      } catch (const c10::Error &e) {
        assert(std::string(e.what()).find("Invalid FlagCX P2P peer") !=
               std::string::npos);
      }
    } else if (mode == Mode::Submitted) {
      nextGroupInProgress = true;
      auto batch = pg->endCoalescing();
      auto output = batch->getFuture();
      assert(!output->completed());
      try {
        batch->wait(std::chrono::milliseconds(5));
        assert(false);
      } catch (const std::exception &) {
        assert(batch->exception());
      }
      output->wait();
      assert(output->hasError() &&
             output->exception_ptr() == batch->exception());
      auto late = child->getFuture();
      late->wait();
      assert(late->hasError() && late->exception_ptr() == batch->exception());
    } else if (mode != Mode::Shutdown) {
      deviceUnavailable = mode == Mode::Unavailable;
      pg->abortCoalescing();
      assert(groupDepth == 0);
      deviceUnavailable = false;
    }
    if (mode == Mode::Submitted) {
      try {
        pg->shutdown();
        assert(false);
      } catch (const c10::Error &) {
      }
    } else {
      pg->shutdown();
      assert(std::none_of(logEntries.begin() + before, logEntries.end(),
                          [](const std::string &item) {
                            return item == "submit" || item == "groupStart" ||
                                   item == "groupEnd" ||
                                   item.rfind("record:", 0) == 0;
                          }));
    }
    assert(groupDepth == 0 && currentDevice == 0 && child->exception());
    auto status = static_cast<flagcxWork *>(child.get())->getFutureResult();
    child.reset();
    xs.clear();
    if (mode == Mode::Submitted) {
      assert(!storage.expired() && commDestroys == destroyed);
      // A later owner must be able to drain behind the timed-out batch.
      const int first = initCalls;
      pg.reset();
      currentDevice = 1;
      auto next = c10::make_intrusive<flagcxBackend>(store, 0, 1);
      failDestroy = true;
      next.reset();
      failDestroy = false;
      auto &registry = flagcxPendingBackendCleanup::instance();
      assert(registry.retry() == flagcxInProgress);
      assert(!storage.expired() && commDestroys == destroyed);
      std::vector<int> order;
      destroyTrace = &order;
      ready = true;
      assert(registry.retry() == flagcxSuccess);
      destroyTrace = nullptr;
      assert((order == std::vector<int>{first, first + 1}));
    } else {
      assert(storage.expired());
      ready = true;
      assert(commDestroys == destroyed + 1);
    }
    assert(storage.expired());
    assert(status->value().toInt() == (mode == Mode::Submitted ? 1 : 2));
  }
  currentDevice = 1;
  unsetenv("FLAGCX_CLUSTER_SPLIT_LIST");
  homogeneous = true;
}

void testUnconfirmedHeteroRollback(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  setenv("FLAGCX_CLUSTER_SPLIT_LIST", "2", 1);
  homogeneous = false;
  ready = true;
  for (bool nested : {true, false}) {
    currentDevice = 1;
    auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
    std::vector<at::Tensor> xs{tensor()};
    auto storage = xs.front().storage().getWeakStorageImpl();
    if (nested) {
      assert(flagcxGroupStart(nullptr) == flagcxSuccess);
      auto before = logEntries.size();
      try {
        pg->recv(xs, 0, 0);
        assert(false);
      } catch (const c10::Error &) {
      }
      assert(groupDepth == 1);
      assert(std::count(logEntries.begin() + before, logEntries.end(),
                        "submit") == 0);
      assert(flagcxGroupEnd(nullptr) == flagcxSuccess);
    }
    pg->startCoalescing();
    pg->recv(xs, 0, 0);
    xs.clear();
    // An external group may also open between queueing and GroupEnd.
    if (nested)
      assert(flagcxGroupStart(nullptr) == flagcxSuccess);
    failGroupEnd = !nested;
    auto before = logEntries.size();
    try {
      pg->endCoalescing();
      assert(false);
    } catch (const c10::Error &) {
    }
    assert(groupDepth == (nested ? 1 : 0));
    assert(std::none_of(logEntries.begin() + before, logEntries.end(),
                        [](const std::string &entry) {
                          return entry.rfind("record:", 0) == 0;
                        }));
    if (nested) {
      assert(std::count(logEntries.begin() + before, logEntries.end(),
                        "submit") == 0);
      assert(flagcxGroupEnd(nullptr) == flagcxSuccess);
      assert(storage.expired());
      std::vector<at::Tensor> next{tensor()};
      assert(pg->recv(next, 0, 0)->wait());
      pg->shutdown();
      continue;
    }
    try {
      pg->shutdown();
      assert(false);
    } catch (const c10::Error &) {
      assert(!storage.expired());
    }
  }
  homogeneous = true;
  unsetenv("FLAGCX_CLUSTER_SPLIT_LIST");
}

void testHostCloseDeadline(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  using namespace std::chrono;
  for (bool lockTimeout : {false, true}) {
    auto backend = backendWithTimeout(store, 100);
    auto *pg = static_cast<flagcxBackend *>(backend.get());
    std::vector<at::Tensor> xs{tensor()};
    auto storage = xs.front().storage().getWeakStorageImpl();
    pg->startCoalescing();
    GraphInputScope registration;
    auto child = pg->recv(xs, 0, 0);
    hostDeadlines.clear();
    transportTimeout = !lockTimeout;
    std::promise<void> locked, release;
    std::future<void> holder;
    if (lockTimeout) {
      holder = std::async(std::launch::async, [&] {
        std::lock_guard<flagcxCoreMutex> lock(flagcxTorchCoreMutex());
        locked.set_value();
        assert(release.get_future().wait_for(seconds(2)) ==
               std::future_status::ready);
      });
      locked.get_future().wait();
    }
    try {
      pg->endCoalescing();
      assert(false);
    } catch (const c10::Error &e) {
      assert(std::string(e.what()).find("timed out") != std::string::npos);
    }
    if (lockTimeout) {
      release.set_value();
      holder.get();
    }
    assert(!flagcxGroupWaitGet() && groupDepth == (lockTimeout ? 0 : 1));
    assert(hostDeadlines.size() == (lockTimeout ? 0 : 1));
    auto status = static_cast<flagcxWork *>(child.get())->getFutureResult();
    assert(child->exception() && status->value().toInt() == 1);
    xs.clear();
    child.reset();
    assert(storage.expired() == lockTimeout);
    // A different submission thread can acquire the core mutex after timeout.
    assert(std::async(std::launch::async, [] {
             std::unique_lock<flagcxCoreMutex> lock(flagcxTorchCoreMutex(),
                                                    std::try_to_lock);
             return lock.owns_lock();
           }).get());
    // The mock can confirm a late close. Its budget must be bounded and the
    // original timeout remains terminal.
    pg->shutdown();
    assert(groupDepth == 0 && storage.expired() && !flagcxGroupWaitGet());
    if (lockTimeout)
      assert(hostDeadlines.empty());
    else
      assert(hostDeadlines.back() <= mockClockNs() + 1000000000ULL);
    assert(status->value().toInt() == 1);
  }
}

void testTerminalWorkCleanup(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  auto &registry = flagcxPendingBackendCleanup::instance();
  assert(registry.retry() == flagcxSuccess);
  const int destroyed = commDestroys;
  ready = false;
  auto failed = backendWithTimeout(store, 5000);
  std::vector<at::Tensor> xs{tensor()};
  auto storage = xs.front().storage().getWeakStorageImpl();
  auto work = failed->allreduce(xs);
  auto status = static_cast<flagcxWork *>(work.get())->getFutureResult();
  nativeError = flagcxRemoteError;
  status->waitAndThrow();
  nativeError = flagcxSuccess;
  ready = true;
  int notifications = 0;
  status->addCallback([&](c10::ivalue::Future &) { ++notifications; });
  assert(work->exception() && !work->isSuccess());
  xs.clear();
  work.reset();
  try {
    static_cast<flagcxBackend *>(failed.get())->shutdown();
    assert(false);
  } catch (const c10::Error &error) {
    assert(std::string(error.what()).find("device completion") !=
           std::string::npos);
  }
  failed.reset();

  // A failed native close leaves a partially submitted batch without
  // a recovery fence. It must not head the retry queue either.
  auto partial = c10::make_intrusive<flagcxBackend>(store, 0, 2);
  std::vector<at::Tensor> send{tensor()};
  auto partialStorage = send.front().storage().getWeakStorageImpl();
  partial->startCoalescing();
  partial->send(send, 1, 0);
  failGroupEnd = true;
  try {
    partial->endCoalescing();
    assert(false);
  } catch (const c10::Error &) {
    assert(!failGroupEnd && groupDepth == 0);
  }
  send.clear();
  partial.reset();

  // The terminal owner must not block ordered retries for later PGs.
  std::vector<int> expected, trace;
  destroyTrace = &trace;
  failDestroy = true;
  for (int i = 0; i < 2; ++i) {
    auto next = backendWithTimeout(store, 5000);
    std::vector<at::Tensor> values{tensor()};
    assert(next->allreduce(values)->wait());
    expected.push_back(initCalls.load());
    next.reset();
  }
  assert(trace.empty() && commDestroys == destroyed);
  failDestroy = false;
  assert(registry.retry() == flagcxSuccess);
  assert(registry.retry() == flagcxSuccess);
  destroyTrace = nullptr;
  assert(trace == expected && commDestroys == destroyed + 2);
  assert(!partialStorage.expired());
  assert(!storage.expired() && notifications == 1 &&
         status->value().toInt() == 2);
}

void testDetachedHostGroup(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  auto &registry = flagcxPendingBackendCleanup::instance();
  assert(registry.retry() == flagcxSuccess);
  const int savedDevice = currentDevice;
  homogeneous = false;
  hostClose = true;
  setenv("FLAGCX_USE_HOST_COMM", "1", 1);
  setenv("FLAGCX_CLUSTER_SPLIT_LIST", "2", 1);
  enum class Failure { Timeout, Error, Shutdown, Retry };
  for (auto mode :
       {Failure::Timeout, Failure::Error, Failure::Shutdown, Failure::Retry}) {
    currentDevice = 1;
    ready = true;
    auto a = backendWithTimeout(store, 5000);
    auto *pg = static_cast<flagcxBackend *>(a.get());
    std::vector<at::Tensor> xs{tensor()};
    auto weak = xs[0].storage().getWeakStorageImpl();
    pg->startCoalescing();
    GraphInputScope registration;
    auto child = pg->recv(xs, 0, 0);
    const bool late = mode == Failure::Shutdown || mode == Failure::Retry;
    detachTransport = !late;
    transportTimeout = mode != Failure::Error;
    try {
      pg->endCoalescing();
      assert(false);
    } catch (const c10::Error &) {
      assert(child->exception());
    }
    const auto error = child->exception();
    auto status = static_cast<flagcxWork *>(child.get())->getFutureResult();
    int notifications = 0;
    status->addCallback([&](c10::ivalue::Future &) { ++notifications; });
    const auto expected = mode == Failure::Error ? 2 : 1;
    assert(notifications == 1 && status->value().toInt() == expected);
    assert(groupDepth == int(late));
    try {
      pg->recv(xs, 0, 0);
      assert(false);
    } catch (const c10::Error &) {
    }
    xs.clear();
    if (mode == Failure::Retry) {
      // Defer the failed close until the explicit cleanup pass.
      transportTimeout = true;
      a.reset();
      assert(groupDepth == 1 && flagcxPendingGroupOwner);
      detachTransport = true;
      assert(registry.retry() == flagcxRemoteError);
    } else {
      detachTransport = late;
      for (int i = 0; i < 2; ++i) {
        try {
          pg->shutdown();
          assert(false);
        } catch (const c10::Error &e) {
          assert(std::string(e.what()).find("isolated") != std::string::npos);
        }
      }
      a.reset();
    }
    assert(!flagcxPendingGroupOwner && groupDepth == 0 &&
           !flagcxGroupWaitGet());
    const int attempts = closeAttempts;
    assert(child->exception() == error);
    child.reset();
    assert(registry.retry() == flagcxSuccess);
    assert(registry.retry() == flagcxSuccess);
    assert(closeAttempts == attempts && !weak.expired());
    assert(notifications == 1 && status->value().toInt() == expected);

    const int retained = copies - frees;
    const int destroyed = commDestroys;
    auto b = backendWithTimeout(store, 5000);
    auto *other = static_cast<flagcxBackend *>(b.get());
    std::vector<at::Tensor> ys{tensor()};
    other->startCoalescing();
    auto next = other->recv(ys, 0, 0);
    assert(other->endCoalescing()->wait());
    assert(next->wait() && other->allreduce(ys)->wait());
    other->shutdown();
    next.reset();
    b.reset();
    assert(commDestroys == destroyed + 1 && copies - frees == retained);
    assert(!weak.expired() && groupDepth == 0);
  }
  // A failed first post unwinds the native group during endCoalescing().
  // Only B should enter the ordered retry queue when its destroy fails.
  {
    auto a = backendWithTimeout(store, 5000);
    std::vector<at::Tensor> xs{tensor()};
    auto weak = xs.front().storage().getWeakStorageImpl();
    const int attempts = closeAttempts;
    a->startCoalescing();
    failHostRecv = true;
    a->recv(xs, 0, 0);
    assert(failHostRecv && groupDepth == 0);
    try {
      a->endCoalescing();
      assert(false);
    } catch (const c10::Error &) {
    }
    xs.clear();
    a.reset();
    assert(!failHostRecv && !detachTransport && !flagcxPendingGroupOwner);
    assert(groupDepth == 0 && closeAttempts == attempts + 1 && !weak.expired());

    auto b = backendWithTimeout(store, 5000);
    std::vector<at::Tensor> ys{tensor()};
    assert(b->allreduce(ys)->wait());
    const int order = initCalls;
    std::vector<int> trace;
    destroyTrace = &trace;
    failDestroy = true;
    b.reset();
    assert(trace.empty() && registry.retry() == flagcxRemoteError);
    failDestroy = false;
    assert(registry.retry() == flagcxSuccess);
    assert(registry.retry() == flagcxSuccess);
    destroyTrace = nullptr;
    assert(trace == std::vector<int>{order});
    assert(!weak.expired() && closeAttempts == attempts + 1);
  }
  unsetenv("FLAGCX_USE_HOST_COMM");
  unsetenv("FLAGCX_CLUSTER_SPLIT_LIST");
  hostClose = false;
  homogeneous = true;
  currentDevice = savedDevice;
}

void testHostClose(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  homogeneous = false;
  hostClose = true;
  ready = true;
  setenv("FLAGCX_USE_HOST_COMM", "1", 1);
  setenv("FLAGCX_CLUSTER_SPLIT_LIST", "2", 1);
  enum class Mode { Pending, Error, Retry, Timeout, Abort, Standalone };
  for (auto mode : {Mode::Pending, Mode::Error, Mode::Retry, Mode::Timeout,
                    Mode::Abort, Mode::Standalone}) {
    currentDevice = 1;
    auto backend = backendWithTimeout(store, mode == Mode::Timeout ? 30 : 5000);
    auto pg = static_cast<flagcxBackend *>(backend.get());
    currentDevice = 0; // The heterogeneous communicator is bound to device 1.
    std::vector<at::Tensor> xs{tensor()};
    auto weak = xs[0].storage().getWeakStorageImpl();
    closeAttempts = 0;
    hostDeadlines.clear();
    closeFailures = mode == Mode::Error ? 1 : mode == Mode::Retry ? 2 : 0;
    closePending = mode == Mode::Timeout ? 10000 : mode == Mode::Abort ? 0 : 1;
    c10::intrusive_ptr<Work> child;
    bool failed = false;
    try {
      if (mode == Mode::Standalone) {
        assert(pg->recv(xs, 0, 0)->wait());
      } else {
        pg->startCoalescing();
        GraphInputScope registration;
        child = pg->recv(xs, 0, 0);
        assert(child);
        if (mode == Mode::Abort)
          pg->abortCoalescing();
        else
          assert(pg->endCoalescing()->wait());
      }
    } catch (const c10::Error &) {
      failed = true;
    }
    assert((mode == Mode::Abort || groupDevice == 1) && currentDevice == 0);
    if (failed || mode == Mode::Abort)
      assert(child && child->isCompleted() && child->exception());
    child.reset();
    xs.clear();
    assert(failed == (mode == Mode::Error || mode == Mode::Retry ||
                      mode == Mode::Timeout));
    if (mode == Mode::Abort) {
      assert(groupDepth == 0 && closeAttempts == 0 && weak.expired());
    } else if (mode == Mode::Retry || mode == Mode::Timeout) {
      assert(groupDepth == 1 && !weak.expired());
      closePending = 0;
      std::thread other([&] {
        try {
          pg->shutdown();
          assert(false);
        } catch (const c10::Error &) {
        }
      });
      other.join();
      assert(groupDepth == 1 && !weak.expired());
    } else {
      assert(groupDepth == 0 && closeAttempts == (mode == Mode::Error ? 3 : 2));
    }
    if (mode == Mode::Pending) {
      // A transient group close must leave the same PG usable.
      assert(hostDeadlines.size() == 2 && hostDeadlines[0] == hostDeadlines[1]);
      assert(hostDeadlines[0] <= mockClockNs() + 5000000000ULL);
      std::vector<at::Tensor> next{tensor()};
      assert(pg->recv(next, 0, 0)->wait());
      assert(groupDepth == 0 && closeAttempts == 3);
    }
    pg->shutdown();
    assert(groupDepth == 0 && weak.expired());
  }
  currentDevice = 1;
  testHostCloseDeadline(store);
  testHostRetryOrder(store, false);
  testHostRetryOrder(store, true);
  unsetenv("FLAGCX_USE_HOST_COMM");
  unsetenv("FLAGCX_CLUSTER_SPLIT_LIST");
  hostClose = false;
  homogeneous = true;
}

void testCallbackShutdown(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  enum class Close {
    Destructor,
    LiveChild,
    Concurrent,
    Callback,
    Retry,
    Emergency
  };
  for (auto mode : {Close::Destructor, Close::LiveChild, Close::Concurrent,
                    Close::Callback, Close::Retry, Close::Emergency}) {
    const bool concurrent = mode == Close::Concurrent;
    const bool implicit = mode == Close::Destructor || mode == Close::LiveChild;
    ready = false;
    auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
    std::vector<at::Tensor> inputs{tensor()};
    if (mode == Close::LiveChild)
      pg->startCoalescing();
    auto work = pg->allreduce(inputs);
    if (mode == Close::LiveChild)
      pg->endCoalescing();
    auto status = static_cast<flagcxWork *>(work.get())->getFutureResult();
    const int destroys = commDestroys;
    std::promise<void> entered, proceed;
    auto gate = proceed.get_future();
    auto done = status->then(
        [&,
         owner = std::make_shared<decltype(pg)>(pg)](c10::ivalue::Future &f) {
          entered.set_value();
          gate.wait();
          if (!implicit) {
            (*owner)->shutdown();
            assert(commDestroys ==
                   destroys); // Our callback still owns the watchdog stack.
          }
          owner->reset(); // Last owner in the destructor-only case.
          return f.value();
        },
        c10::IntType::get());
    if (mode == Close::Emergency)
      flagcxPendingBackendCleanup::failNextBackendRetention = true;
    if (mode == Close::Retry || mode == Close::Emergency)
      failDestroy = true;
    if (implicit || mode == Close::Retry)
      pg.reset();
    if (mode != Close::LiveChild)
      work.reset();
    ready = true;
    entered.get_future().wait();
    proceed.set_value();
    if (concurrent)
      pg->shutdown();
    done->waitAndThrow();
    if (mode == Close::Emergency) {
      // The joiner must survive a failed registry allocation. Keep one PG
      // reference to verify explicit shutdown can still drain the same owner.
      const auto limit =
          std::chrono::steady_clock::now() + std::chrono::seconds(3);
      while (flagcxPendingBackendCleanup::failNextBackendRetention) {
        assert(std::chrono::steady_clock::now() < limit);
        std::this_thread::yield();
      }
      assert(commDestroys == destroys);
      failDestroy = false;
    }
    if (mode == Close::Retry) {
      auto &registry = flagcxPendingBackendCleanup::instance();
      auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(3);
      while (registry.retry() != flagcxRemoteError) {
        assert(std::chrono::steady_clock::now() < deadline);
        std::this_thread::yield();
      }
      assert(commDestroys == destroys);
      failDestroy = false;
      assert(registry.retry() == flagcxSuccess);
    }
    if (pg)
      pg->shutdown(); // External shutdown must await physical cleanup.
    pg.reset();
    const auto limit =
        std::chrono::steady_clock::now() + std::chrono::seconds(3);
    if (mode == Close::LiveChild) {
      while (commDestroys == destroys &&
             std::chrono::steady_clock::now() < limit)
        std::this_thread::yield();
      assert(commDestroys == destroys + 1 && work->wait());
      work.reset();
    }
    while ((commDestroys != destroys + 1 || copies != frees) &&
           std::chrono::steady_clock::now() < limit)
      std::this_thread::yield();
    assert(done->value().toInt() == 0 && commDestroys == destroys + 1);
    assert(copies == frees);
  }
}
