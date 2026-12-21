#pragma once

#include "fixture.hpp"

void checkGroupedChild(const c10::intrusive_ptr<c10d::Work> &child) {
  assert(child);
}
void testGroupedBarriers(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  c10::OptionalDeviceGuard device(
      c10::Device(flagcxTorchRuntime::deviceType(), 1));
  for (bool native : {true, false}) {
    homogeneous = native;
    if (!native)
      setenv("FLAGCX_USE_HETERO_COMM", "1", 1);
    for (int order = 0; order < 3; ++order) {
      ready = false;
      auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
      std::vector<at::Tensor> inputs{tensor()};
      BarrierProbe probe;
      barrierProbe = &probe;
      const int previousBarriers = coreBarrierCalls;
      const auto beforeBatch = logEntries.size();
      pg->startCoalescing();
      if (order == 1)
        checkGroupedChild(pg->allreduce(inputs));
      BarrierOptions options;
      options.device_ids = {1};
      assert(pg->barrier(options));
      if (order == 2)
        checkGroupedChild(pg->allreduce(inputs));
      assert(groupDepth == (native ? 1 : 0));
      assert(probe.markers.size() == 1 && probe.allreduces == 1);
      assert(coreBarrierCalls == previousBarriers);
      assert(!probe.markers[0].storage.expired());
      auto beforeEnd = logEntries.size();
      const auto fence = "record:" + std::to_string(probe.markers[0].stream);
      assert(std::find(logEntries.begin() + beforeBatch, logEntries.end(),
                       fence) == logEntries.end());
      auto work = pg->endCoalescing();
      assert(groupDepth == 0 && work);
      assert(work->getFuture()->value().toTensorVector().empty());
      auto firstFence =
          std::find(logEntries.begin() + beforeEnd, logEntries.end(), fence);
      assert(firstFence != logEntries.end());
      if (native)
        assert(std::find(logEntries.begin() + beforeEnd, firstFence,
                         "groupEnd") != firstFence);
      assert(!probe.markers[0].storage.expired() && !ready);
      // The aggregate inherits barrier's host-wait semantics. An ordinary
      // asynchronous wait would return after the first pending query.
      assert(work->wait() && ready && probe.callerQueries >= 2);
      assert(work->isSuccess() && probe.markers[0].storage.expired());
      auto next = pg->allreduce(inputs);
      assert(next->wait());
      pg->shutdown();
      assert(probe.markers[0].storage.expired());
      barrierProbe = nullptr;
    }
    unsetenv("FLAGCX_USE_HETERO_COMM");
  }
  homogeneous = true;

  // Validation before any submission must leave the PG usable.
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  pg->startCoalescing();
  BarrierOptions invalid;
  invalid.device_ids = {0, 1};
  bool rejected = false;
  try {
    pg->barrier(invalid);
  } catch (const std::exception &) {
    rejected = true;
  }
  assert(rejected);
  auto standalone = pg->barrier();
  assert(standalone->wait());
  pg->shutdown();
}

void testUnevenAllGather(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  at::AutoGradMode enableGrad(true);
  ready = true;
  auto device = tensor().device();
  for (int rank : {0, 1}) {
    auto pg = c10::make_intrusive<flagcxBackend>(store, rank, 2);
    const int rows = rank + 3;
    auto src = fakeTensor({2, rows}, at::kFloat, device)
                   .as_strided({rows, 2}, {1, rows});
    std::vector<at::Tensor> inputs{src};
    for (bool requireGrad : {false, true}) {
      // The grouped alias case writes through a differently strided view.
      for (int i = 0; i < rows * 2; ++i)
        src.data_ptr<float>()[i / 2 + (i % 2) * rows] = 10 * rank + i;
      src.set_requires_grad(requireGrad);
      for (bool grouped : {false, true}) {
        std::vector<std::vector<at::Tensor>> outputs{
            {fakeTensor({3, 2}, at::kFloat, device),
             fakeTensor({2, 4}, at::kFloat, device)
                 .as_strided({4, 2}, {1, 4})}};
        // Overlapping root input and output views need a separate staging
        // buffer.
        if (!requireGrad && grouped && rank == 0)
          outputs[0][0] = src.as_strided({3, 2}, {2, 1});
        if (requireGrad)
          outputs[0][rank].set_requires_grad(true);
        unevenSource = src.data_ptr();
        unevenCopyStream = nullptr;
        if (grouped)
          pg->startCoalescing();
        auto child = pg->allgather(outputs, inputs);
        if (grouped) {
          assert(outputs[0][1].data_ptr<float>()[0] == 0);
          pg->endCoalescing()->wait();
        }
        assert(at::GradMode::is_enabled());
        auto values = child->getFuture()->value().toTensorVector();
        assert(child->wait() && values.size() == 2);
        for (int peer : {0, 1}) {
          const auto &out = values[peer];
          assert(out.is_same(outputs[0][peer]));
          assert(out.requires_grad() == (requireGrad && peer == rank));
          assert(!out.grad_fn());
          for (int i = 0; i < out.numel(); ++i)
            assert(out.data_ptr<float>()[i / 2 * out.stride(0) +
                                         i % 2 * out.stride(1)] ==
                   10 * peer + i);
        }
        unevenSource = nullptr;
      }
    }
    std::vector<std::vector<at::Tensor>> invalid{
        {fakeTensor({5, 2}, at::kFloat, device),
         fakeTensor({6, 2}, at::kFloat, device)}};
    const auto before = logEntries.size();
    try {
      pg->allgather(invalid, inputs);
      assert(false);
    } catch (const c10::Error &error) {
      assert(std::string(error.what()).find("Uneven AllGather") !=
             std::string::npos);
      assert(std::find(logEntries.begin() + before, logEntries.end(),
                       "submit") == logEntries.end());
    }
    pg->shutdown();
  }
}

void testTransposedCollectives(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  ready = true;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  auto transposed = [] {
    return fakeTensor({6}, at::kFloat, tensor().device())
        .as_strided({3, 2}, {1, 3});
  };
  std::vector<at::Tensor> input{transposed()}, output{transposed()};
  std::vector<std::vector<at::Tensor>> inputs{input}, outputs{output};
  auto *src = input[0].data_ptr<float>(), *dst = output[0].data_ptr<float>();
  for (int i = 0; i < 6; ++i)
    src[i] = i + 1;
  layoutOutput = dst;
  for (bool grouped : {false, true}) {
    auto check = [&](auto submit) {
      std::fill_n(dst, 6, -1.f);
      if (grouped)
        pg->startCoalescing();
      auto child = submit();
      if (grouped) {
        assert(dst[0] == -1.f);
        pg->endCoalescing()->wait();
      }
      child->wait();
      assert(std::equal(src, src + 6, dst));
      assert(child->result().at(0).is_same(output[0]));
    };
    check([&] { return pg->allgather(outputs, input); });
    GatherOptions gather;
    gather.asyncOp = true;
    check([&] { return pg->gather(outputs, input, gather); });
    check([&] { return pg->reduce_scatter(output, inputs); });
    ScatterOptions scatter;
    scatter.asyncOp = true;
    check([&] { return pg->scatter(output, inputs, scatter); });
  }
  layoutOutput = nullptr;
  pg->shutdown();
}

void testAllGatherStagingFailure(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 2);
  std::vector<at::Tensor> inputs{tensor().as_strided({2}, {2})};
  auto storage = inputs.front().storage().getWeakStorageImpl();
  auto output = [&] { return fakeTensor({2}, at::kFloat, inputs[0].device()); };
  std::vector<std::vector<at::Tensor>> outputs{{output(), output()}};
  auto outputStorage = outputs[0][0].storage().getWeakStorageImpl();
  gatherProbe probe{inputs[0], flagcxFloat};
  probe.failStaging = true;
  activeGather = &probe;
  const auto before = logEntries.size();
  const int calls = allGatherCalls;
  try {
    pg->allgather(outputs, inputs);
    assert(false);
  } catch (const c10::Error &error) {
    assert(std::string(error.what()).find("injected AllGather staging OOM") !=
           std::string::npos);
  }
  activeGather = nullptr;
  assert(allGatherCalls == calls);
  assert(std::find(logEntries.begin() + before, logEntries.end(), "copy") ==
         logEntries.end());
  inputs.clear();
  outputs.clear();
  assert(storage.expired() && outputStorage.expired());
  std::vector<at::Tensor> values{tensor()};
  assert(pg->allreduce(values)->wait());
  pg->shutdown();
}

void testStridedAllGather(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 2);
  std::vector<at::Tensor> inputs{tensor().fill_(11)};
  gatherProbe probe{inputs[0], flagcxFloat};
  activeGather = &probe;
  for (bool grouped : {false, true}) {
    std::vector<at::Tensor> original, replacements;
    std::vector<std::vector<at::Tensor>> outputs(1);
    for (int peer : {0, 1}) {
      original.push_back(
          fakeTensor({9}, at::kFloat, inputs[0].device()).fill_(-1));
      replacements.push_back(
          fakeTensor({9}, at::kFloat, inputs[0].device()).fill_(-2));
      outputs[0].push_back(original[peer].as_strided({4}, {2}, 1));
    }
    if (grouped)
      pg->startCoalescing();
    auto child = pg->allgather(outputs, inputs);
    assert(child);
    if (grouped) {
      for (int peer : {0, 1}) {
        assert(original[peer].data_ptr<float>()[1] == -1);
        outputs[0][peer].unsafeGetTensorImpl()->set_storage_keep_dtype(
            replacements[peer].storage());
      }
      pg->endCoalescing()->wait();
    }
    child->wait();
    auto checkViews = [&](const std::vector<at::Tensor> &values) {
      assert(values.size() == 2);
      for (int peer : {0, 1}) {
        auto &v = values[peer];
        assert(v.storage().is_alias_of(original[peer].storage()));
        assert(v.stride(0) == 2 && v.storage_offset() == 1);
        for (int i = 0; i < 9; ++i) {
          assert(original[peer].data_ptr<float>()[i] ==
                 (i % 2 ? (peer ? 23 : 11) : -1));
          assert(replacements[peer].data_ptr<float>()[i] == -2);
        }
      }
    };
    checkViews(child->result());
    auto f = child->getFuture();
    checkViews(f->value().toTensorVector());
    f->then(
         [&](c10::ivalue::Future &done) {
           checkViews(done.value().toTensorVector());
           return done.value();
         },
         c10::ListType::create(c10::TensorType::get()))
        ->waitAndThrow();
  }
  activeGather = nullptr;
}

void testNonRootGather(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 2);
  std::vector<at::Tensor> inputs{tensor()};
  std::vector<std::vector<at::Tensor>> outputs;
  GatherOptions opts;
  opts.rootRank = 1;
  for (bool grouped : {false, true}) {
    for (bool async : {false, true}) {
      opts.asyncOp = async;
      if (grouped)
        pg->startCoalescing();
      const auto caller = currentStream;
      const auto before = logEntries.size();
      gatherProbe probe{inputs[0], flagcxFloat};
      activeGather = &probe;
      auto child = pg->gather(outputs, inputs, opts);
      activeGather = nullptr;
      auto work = grouped ? pg->endCoalescing() : child;
      assert(currentStream == caller);
      auto first = logEntries.begin() + before;
      auto submit = std::find(first, logEntries.end(), "submit");
      assert(submit != logEntries.end());
      assert(std::find(first, submit, "gather-fill") != submit);
      if (async)
        assert(probe.fillStream != caller);
      // Both the Work fence and any Future event must follow the fill.
      auto fence = "record:" + std::to_string(probe.fillStream);
      assert(std::count(submit, logEntries.end(), fence) >= (async ? 2 : 1));
      if (async) {
        auto values = child->getFuture()->value().toTensorVector();
        assert(values.size() == 1 && values[0].numel() == 1 &&
               values[0].data_ptr<float>()[0] == 1);
      }
      if (work)
        assert(work->wait());
    }
  }
  pg->shutdown();
}

#if defined(FLAGCX_TORCH_BACKEND_FLAGOS) && defined(USE_ENFLAME_ADAPTOR)
void testEnflameGather(const c10::intrusive_ptr<c10d::HashStore> &store,
                       int rank, int root, at::ScalarType dtype,
                       flagcxDataType_t datatype, bool grouped,
                       bool fail = false) {
  using namespace c10d;
  auto pg = c10::make_intrusive<flagcxBackend>(store, rank, 2);
  auto makeTensor = [&] {
    return fakeTensor({4, 8}, dtype,
                      c10::Device(flagcxTorchRuntime::deviceType(), 1));
  };
  std::vector<at::Tensor> inputs{makeTensor()};
  std::vector<std::vector<at::Tensor>> outputs;
  if (rank == root)
    outputs.push_back({makeTensor(), makeTensor()});
  GatherOptions opts;
  opts.rootRank = root;
  opts.asyncOp = true;
  if (grouped)
    pg->startCoalescing();
  auto before = logEntries.size();
  const int calls = allGatherCalls;
  gatherProbe probe{inputs[0], datatype};
  activeGather = &probe;
  auto child = pg->gather(outputs, inputs, opts);
  activeGather = nullptr;
  assert(child && allGatherCalls == calls + 1);
  if (grouped) {
    assert(std::find(logEntries.begin() + before, logEntries.end(), "copy") ==
           logEntries.end());
    before = logEntries.size();
  }
  if (fail) {
    assert(grouped && rank == root);
    failGroupEnd = true;
    bool threw = false;
    try {
      pg->endCoalescing();
    } catch (const std::exception &) {
      threw = true;
    }
    assert(threw && groupDepth == 0 && groupedTransfers.empty());
    assert(std::none_of(logEntries.begin() + before, logEntries.end(),
                        [](const std::string &s) {
                          return s == "copy" || s.rfind("record:", 0) == 0;
                        }));
    return;
  }
  auto work = grouped ? pg->endCoalescing() : child;
  assert(work && work->wait());
  auto first = logEntries.begin() + before;
  assert(std::count(first, logEntries.end(), "copy") == (rank == root ? 2 : 0));
  if (rank == root) {
    auto lastCopy = std::find(logEntries.rbegin(), logEntries.rend(), "copy");
    // Work and Future events both follow the final copy to the user's list.
    assert(std::count_if(lastCopy.base(), logEntries.end(),
                         [](const std::string &s) {
                           return s.rfind("record:", 0) == 0;
                         }) >= 2);
    auto values = child->getFuture()->value().toTensorVector();
    assert(values.size() == 2);
    for (int peer : {0, 1}) {
      assert(values[peer].data_ptr() == outputs[0][peer].data_ptr());
      auto cpu = at::from_blob(values[peer].data_ptr(), {4, 8}, dtype);
      assert(cpu.eq(peer ? 23 : 11).all().item<bool>());
    }
  }
  pg->shutdown();
}
#endif

void testChildWaitBeforeAggregatePublication(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  struct Backend : flagcxBackend {
    using flagcxBackend::collectiveBatch_;
    using flagcxBackend::flagcxBackend;
  };
  ready = true;
  for (bool barrier : {false, true}) {
    auto pg = c10::make_intrusive<Backend>(store, 0, 1);
    std::vector<at::Tensor> inputs{tensor()};
    pg->startCoalescing();
    BarrierOptions opts;
    opts.device_ids = {1};
    opts.asyncOp = true;
    auto child = barrier ? pg->barrier(opts) : pg->allreduce(inputs);
    auto state = (*pg->collectiveBatch_)->state;
    assert(!state->shelf->weakStorages().empty());
    bool waited = false;
    // Stop in the aggregate Future's stream guard, after the Work fence
    // is usable. A blocking child wait may now release the entire shelf.
    onStreamExchange = [&] {
      if (!state->submitted || waited)
        return;
      waited = true;
      auto waiter = std::async(std::launch::async, [&] {
        applicationThread = true;
        return child->wait(std::chrono::milliseconds(500));
      });
      assert(waiter.get());
      assert(state->shelf->weakStorages().empty());
    };
    auto aggregate = pg->endCoalescing()->getFuture();
    onStreamExchange = {};
    assert(waited);
    std::set<const void *> uses;
    observedUses = &uses;
    std::vector<EventUse> events;
    eventTrace = &events;
    aggregate->waitAndThrow();
    eventTrace = nullptr;
    // Even if only a temporary barrier marker was stashed, a device
    // event must still order the consumer.
    assert(!events.empty() && !events.front().record);
    if (!barrier) {
      const auto *original = inputs.front().data_ptr();
      assert(uses.count(original));
      uses.clear();
      auto callback = aggregate->then(
          [&](c10::ivalue::Future &f) {
            assert(uses.count(original));
            return f.value();
          },
          c10::ListType::create(c10::TensorType::get()));
      callback->waitAndThrow();
    }
    observedUses = nullptr;
    pg->shutdown();
  }
}

void testAggregatePrefixStorages(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  ready = true;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  std::vector<at::Tensor> first{tensor()}, second{tensor()}, last{tensor()};
  auto original = first.front().storage();
  auto replacement = tensor();
  pg->startCoalescing();
  auto a = pg->allreduce(first);
  assert(a->wait());
  first.front().unsafeGetTensorImpl()->set_storage_keep_dtype(
      replacement.storage());
  a.reset();
  auto b = pg->allreduce(second);
  assert(b->wait());
  auto c = pg->allreduce(last);
  auto aggregate = pg->endCoalescing()->getFuture();
  assert(aggregate->value().toTensorVector().empty());
  assert(c->getFuture()->storages().size() == 1);
  assert(b->getFuture()->storages().size() == 1);
  const std::set<const void *> expected = {original.data_ptr().get(),
                                           second[0].storage().data_ptr().get(),
                                           last[0].storage().data_ptr().get()};
  std::set<const void *> uses;
  auto saved = currentStream;
  currentStream = 31;
  observedUses = &uses;
  aggregate->waitAndThrow();
  assert(uses == expected);
  uses.clear();
  auto callback = aggregate->then(
      [&](c10::ivalue::Future &f) {
        assert(uses == expected);
        return f.value();
      },
      c10::ListType::create(c10::TensorType::get()));
  observedUses = nullptr;
  callback->waitAndThrow();
  currentStream = saved;
  pg->shutdown();
}

void testPrefixRegistrationCost(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  ready = true;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  auto measure = [&](size_t count) {
    std::vector<at::Tensor> inputs;
    std::vector<EventUse> trace;
    size_t registrations = 0;
    pg->startCoalescing();
    for (size_t i = 0; i < count; ++i) {
      std::vector<at::Tensor> values{tensor()};
      inputs.push_back(values[0]);
      auto child = pg->allreduce(values);
      trace.clear();
      eventTrace = &trace;
      assert(child->wait());
      eventTrace = nullptr;
      // A Work fence and one child Future. No aggregate Future per prefix.
      assert(std::count_if(trace.begin(), trace.end(),
                           [](auto &event) { return event.record; }) == 2);
      const auto &storages = child->getFuture()->storages();
      assert(storages.size() == 1);
      registrations += storages.size();
    }
    // No operations remain after the last child wait.
    auto aggregate = pg->endCoalescing()->getFuture();
    assert(aggregate->storages().size() == count);
    std::set<const void *> uses;
    observedUses = &uses;
    aggregate->waitAndThrow();
    observedUses = nullptr;
    assert(uses.size() == count);
    for (const auto &input : inputs)
      assert(uses.count(input.data_ptr()));
    return registrations + aggregate->storages().size();
  };
  auto cost = measure(8);
  assert(cost == 16 && measure(16) == 2 * cost);

  // Neither abort nor a rejected next child may leak an earlier registration
  // into a new region on this PG.
  for (bool reject : {false, true}) {
    std::vector<at::Tensor> previous{tensor()};
    pg->startCoalescing();
    assert(pg->allreduce(previous)->wait());
    if (reject) {
      std::vector<std::vector<at::Tensor>> empty;
      try {
        pg->allgather(empty, previous);
        assert(false);
      } catch (const c10::Error &) {
      }
    } else {
      pg->abortCoalescing();
    }
    assert(measure(1) == 2);
  }
  pg->shutdown();
}

void testCoalescingOwnerAndPrefix(
    const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  ready = true;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  std::vector<at::Tensor> inputs{tensor()};
  std::vector<std::vector<at::Tensor>> outputs{{tensor()}};
  pg->startCoalescing();
  auto gathered = pg->allgather(outputs, inputs);
  assert(groupDepth == 1);
  std::thread other([&] {
    auto rejected = [](auto fn) {
      try {
        fn();
      } catch (const c10::Error &) {
        return true;
      }
      return false;
    };
    assert(rejected([&] { pg->allreduce(inputs); }));
    assert(rejected([&] { pg->endCoalescing(); }));
    assert(rejected([&] { gathered->wait(); }));
    assert(rejected([&] { gathered->getFuture(); }));
    assert(rejected([&] { gathered->result(); }));
    assert(rejected(
        [&] { static_cast<flagcxWork *>(gathered.get())->getFutureResult(); }));
    assert(rejected([&] { pg->shutdown(); }));
  });
  other.join();
  assert(groupDepth == 1 && gathered->wait() && groupDepth == 0);
  assert(gathered->getFuture()->value().toTensorVector().at(0).is_same(
      outputs[0][0]));
  assert(pg->barrier()->wait());
  assert(pg->endCoalescing()->wait());
  pg->startCoalescing();
  bool rejected = false;
  try {
    pg->send(inputs, 1, 0);
  } catch (const c10::Error &) {
    rejected = true;
  }
  assert(rejected && groupDepth == 0 && pg->allreduce(inputs)->wait());
#ifndef FLAGCX_TEST_PRODUCTION_RUNTIME
  ready = false;
  modelSoftwareQueue = true;
  auto ordered = pg->allreduce(inputs);
  assert(queuedEvents.count(currentStream) == 0);
  // Future publication may have queued a separate event on the pool stream.
  // Observe only commands issued by the subsequent Work.wait().
  queuedEvents.clear();
  {
    const c10::Stream consumer(c10::Stream::UNSAFE, inputs[0].device(), 41);
    c10::StreamGuard guard(consumer);
    assert(flagcxTorchRuntime::nativeHandle(consumer) != lastAllreduceStream);
    std::vector<EventUse> trace;
    eventTrace = &trace;
    assert(ordered->wait());
    eventTrace = nullptr;
    assert(trace.size() == 1 && !trace[0].record &&
           trace[0].stream == consumer.id());
    assert(queuedEvents.empty() && currentStream == consumer.id() && !ready);
  }
  modelSoftwareQueue = false;
  ready = true;
#endif
  // Abandoning an empty region on thread exit also releases the owner lease.
  std::thread owner([&] {
    applicationThread = true;
    pg->startCoalescing();
  });
  owner.join();
  assert(pg->allreduce(inputs)->wait());
  pg->shutdown();
}
