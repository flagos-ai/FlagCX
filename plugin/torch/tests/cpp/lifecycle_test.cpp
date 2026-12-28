// Compile the actual backend against real libtorch and a deterministic device
// runtime. No vendor SDK, device allocation or network connection is used.
// The suites share one fixture and are compiled into a single translation unit.
#include "lifecycle/coalescing.hpp"
#include "lifecycle/collectives.hpp"
#include "lifecycle/python.hpp"
#include "lifecycle/shutdown.hpp"
#include "lifecycle/streams.hpp"
#include "lifecycle/timeouts.hpp"
#include "lifecycle/watchdog.hpp"

int main(int argc, char **argv) {
  using namespace c10d;
  applicationThread = true;
  callerThread = std::this_thread::get_id();
  if (argc > 1 && std::string(argv[1]) == "--status-callbacks") {
    currentDevice = 1;
    testStatusCallbackFailures();
    testBufferedRollbackReentry(c10::make_intrusive<HashStore>());
    testLateTimeoutDrain(c10::make_intrusive<HashStore>(), false, true);
    // Verify terminal status after isolation in this separate process. The
    // retained failed groups must not affect normal pool lifetime assertions.
    testTerminalWorkCleanup(c10::make_intrusive<HashStore>());
    testLateTimeoutDrain(c10::make_intrusive<HashStore>(), true);
    testDetachedHostGroup(c10::make_intrusive<HashStore>());
    // A terminal transport failure must wake a Future-only consumer.
    setenv("FLAGCX_CLUSTER_SPLIT_LIST", "2", 1);
    ready = false;
    auto pg = c10::make_intrusive<flagcxBackend>(
        c10::make_intrusive<HashStore>(), 0, 1);
    std::vector<at::Tensor> buffers{tensor()};
    pg->startCoalescing();
    pg->recv(buffers, 0, 0);
    auto batch = pg->endCoalescing();
    nativeError = flagcxRemoteError;
    try {
      batch->getFuture();
      assert(false);
    } catch (...) {
      assert(std::current_exception() == batch->exception());
    }
    batch->getFutureResult()->waitAndThrow();
    assert(batch->getFutureResult()->value().toInt() == 2);
    nativeError = flagcxSuccess;
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--python-shutdown") {
    if (argc > 2 && std::string(argv[2]) == "--null-default") {
      currentStream = 0;
      exportNullDefault = true;
    }
    testPythonShutdown();
    testPythonSynchronousGroup();
    testPythonGroupedRegistrations();
    testFailedGraphWait();
    return 0;
  }
  testDeviceDiscoveryFailure();
  defaultPool = true;
  bool rejectedPool = false;
  try {
    flagcxTorchRuntime::pool(c10::Device(flagcxTorchRuntime::deviceType(), 1));
  } catch (const std::exception &) {
    rejectedPool = true;
  }
  assert(rejectedPool && copies == 0 && currentDevice == 0);
  defaultPool = false;
  {
    ready = true;
    auto pg = c10::make_intrusive<flagcxBackend>(
        c10::make_intrusive<HashStore>(), 0, 1);
    std::vector<at::Tensor> values{tensor()};
    AllreduceOptions sync;
    sync.asyncOp = false;
    for (int caller : {0, 17, 31}) {
      currentStream = caller;
      assert(!pg->allreduce(values, sync));
      auto current = flagcxTorchRuntime::current(values[0].device());
      assert(lastAllreduceStream == flagcxTorchRuntime::nativeHandle(current));
    }
#if !defined(FLAGCX_TORCH_BACKEND_FLAGOS) &&                                   \
    (defined(USE_ILUVATAR_ADAPTOR) || defined(USE_NVIDIA_ADAPTOR) ||           \
     defined(USE_AMD_ADAPTOR) || defined(USE_DU_ADAPTOR))
    // Inject the vendor encoding independently of the plugin's allowlist.
    exportNullHandle = true;
    currentStream = 0;
    assert(!pg->allreduce(values, sync));
    assert(lastAllreduceStream == nullptr);
    currentStream = 31;
    const auto beforeRejected = copies.load();
    for (bool async : {false, true}) {
      AllreduceOptions options;
      options.asyncOp = async;
      bool rejected = false;
      try {
        pg->allreduce(values, options);
      } catch (const c10::Error &error) {
        rejected = std::string(error.what_without_backtrace())
                       .find("Torch stream has no usable native handle") !=
                   std::string::npos;
      }
      assert(rejected && copies == beforeRejected);
    }
    exportNullHandle = false;
#else
    testDefaultStreamFallback();
    // The fallback selects a different stream. Direct wrapping stays strict.
    auto context = flagcxDeviceContext::create();
    assert(flagcxDeviceHandleInit(&context->handle) == flagcxSuccess);
    for (auto caller : {0, 31}) {
      auto stream =
          c10::Stream(c10::Stream::UNSAFE, values[0].device(), caller);
      bool rejected = false;
      try {
        flagcxStreamSlot::create(stream, nullptr, context, true);
      } catch (const c10::Error &error) {
        rejected = std::string(error.what_without_backtrace())
                       .find("Torch stream has no usable native handle") !=
                   std::string::npos;
      }
      assert(rejected);
    }
#endif
    BarrierProbe syncBarrier;
    barrierProbe = &syncBarrier;
    ready = false;
    BarrierOptions syncOptions;
    syncOptions.asyncOp = false;
    assert(!pg->barrier(syncOptions));
    assert(ready && syncBarrier.callerQueries >= 2);
    barrierProbe = nullptr;
    pg->startCoalescing();
    auto child = pg->allreduce(values);
    auto native = reinterpret_cast<uintptr_t>(lastAllreduceStream);
    assert(native != 4096 + currentStream);
    auto other = c10::make_intrusive<flagcxBackend>(
        c10::make_intrusive<HashStore>(), 0, 1);
    bool rejected = false;
    try {
      other->allreduce(values);
    } catch (const c10::Error &) {
      rejected = true;
    }
    assert(rejected);
    auto syncChild = pg->allreduce(values, sync);
    assert(lastAllreduceStream ==
           reinterpret_cast<void *>(4096 + currentStream));
    auto batch = pg->endCoalescing();
    assert(child->getFuture() && !syncChild && batch->getFuture() &&
           batch->wait(std::chrono::seconds(2)));
    currentStream = native - 4096;
    auto same = pg->allreduce(values);
    assert(same && reinterpret_cast<uintptr_t>(lastAllreduceStream) == native);
    pg->shutdown();
    currentStream = 17;
    ready = false;
  }
  testExecutionTransitions();
  poolIndex = 0;
  auto store = c10::make_intrusive<HashStore>();
  const int firstPoolWrapperCount = copies + 1;
  auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  auto x = tensor(), y = tensor();
  std::vector<at::Tensor> xs{x};
  // Byte transport is valid for FP8, but reductions must reject it before
  // initializing a communicator or borrowing a stream.
  for (auto dtype : {at::kFloat8_e4m3fn, at::kFloat8_e5m2}) {
    std::vector<at::Tensor> fp8{fakeTensor({4}, dtype, x.device())};
    std::vector<std::vector<at::Tensor>> inputs{fp8};
    auto reject = [](auto fn) {
      try {
        fn();
        assert(false);
      } catch (const c10::Error &error) {
        assert(std::string(error.what()).find("Float8") != std::string::npos);
      }
    };
    reject([&] { pg->allreduce(fp8); });
    reject([&] { pg->allreduce_coalesced(fp8); });
    reject([&] { pg->reduce(fp8); });
    reject([&] { pg->reduce_scatter(fp8, inputs); });
    reject([&] { pg->_reduce_scatter_base(fp8[0], fp8[0]); });
    reject([&] { pg->reduce_scatter_tensor_coalesced(fp8, fp8); });
    assert(copies + 1 == firstPoolWrapperCount);
  }
  const auto bindings = nativeDeviceBindings;
  auto work = pg->allreduce(xs);
  assert(nativeDeviceBindings == bindings + 1);
  assert(copies == firstPoolWrapperCount);
  assert(currentDevice == 0);
  assert(work->getFuture()->completed());
  assert(!work->isCompleted());
  assert(currentStream == 17);
  assert(work->result().size() == 1);
  currentStream = 31;
  work->blockCurrentStream();
  assert(currentStream == 31 && !work->isCompleted());
  {
    std::lock_guard<std::mutex> lock(logMutex);
    assert(logEntries.back() == "block:31");
  }
  currentStream = 17;
  work->synchronize();
  assert(!work->isCompleted());
  auto chained =
      work->getFuture()->then([](c10::ivalue::Future &f) { return f.value(); },
                              c10::ListType::create(c10::TensorType::get()));
  assert(chained->completed());
  assert(currentStream == 17);
  // Consumer ordering need not wait for the device on the host.
  assert(work->wait());
  assert(!work->isCompleted());
  pg->allreduce(xs);
  assert(copies == firstPoolWrapperCount); // same cached slot

  // Input is not a result; only the shared collective shelf retains it.
  auto input = tensor();
  auto weak = input.storage().getWeakStorageImpl();
  auto base = pg->_allgather_base(y, input);
  base->wait();
  input.unsafeGetTensorImpl()->set_storage_keep_dtype(tensor().storage());
  input = at::Tensor();
  assert(!weak.expired());
  assert(!weak.expired()); // an external allocation can ignore allocator
                           // registration

  std::vector<at::Tensor> inputs{x, y}, outputs{tensor(), tensor()};
  {
    const auto beforeInPlace = allocatorRegistrations;
    auto inPlace = pg->allreduce_coalesced(inputs);
    assert(allocatorRegistrations - beforeInPlace == inputs.size());
    auto inPlaceResults = inPlace->getFuture()->value().toTensorVector();
    assert(inPlaceResults.size() == inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i)
      assert(inPlaceResults[i].is_same(inputs[i]));
  }
  auto coalesced = pg->allgather_into_tensor_coalesced(outputs, inputs);
  assert(coalesced->getFuture()->value().toTensorVector().size() == 2);
  pg->startCoalescing();
  auto before = logEntries.size();
  checkGroupedChild(pg->_allgather_base(y, x));
  checkGroupedChild(pg->_reduce_scatter_base(y, x));
  auto batch = pg->endCoalescing();
  assert(batch && batch->getFuture()->value().toTensorVector().empty());
  {
    std::lock_guard<std::mutex> lock(logMutex);
    auto close =
        std::find(logEntries.begin() + before, logEntries.end(), "groupEnd");
    assert(close != logEntries.end());
    assert(std::find(logEntries.begin() + before, close, "record:101") ==
           close);
    assert(std::find_if(close + 1, logEntries.end(), [](const std::string &s) {
             return s.rfind("record:", 0) == 0;
           }) != logEntries.end());
  }
  pg->startCoalescing();
  auto original = fakeTensor({6}, at::kFloat, y.device()).fill_(3);
  auto replacement = tensor().fill_(7);
  auto dstView = original.as_strided({4}, {1}, 1);
  std::vector<std::vector<at::Tensor>> nestedOutputs{{dstView}};
  auto gatherChild = pg->allgather(nestedOutputs, xs);
  assert(gatherChild);
  dstView.unsafeGetTensorImpl()->set_storage_offset(0);
  dstView.unsafeGetTensorImpl()->set_storage_keep_dtype(replacement.storage());
  auto withPostCopy = pg->endCoalescing();
  assert(withPostCopy);
  assert(static_cast<flagcxWork *>(gatherChild.get())->getFutureResult() ==
         static_cast<flagcxWork *>(withPostCopy.get())->getFutureResult());
  assert(gatherChild->getFuture() != withPostCopy->getFuture());
  {
    auto output = gatherChild->result().at(0);
    assert(output.storage().is_alias_of(original.storage()));
    assert(output.storage_offset() == 1 && output.stride(0) == 1);
    auto previous = currentStream;
    currentStream = 31;
    auto childValue = gatherChild->getFuture()->then(
        [&](c10::ivalue::Future &f) {
          auto value = f.value().toTensorVector().at(0);
          assert(lastRegisteredAllocation ==
                 original.storage().data_ptr().get());
          assert(value.data_ptr() == output.data_ptr());
          assert(value.data_ptr<float>()[0] == 0);
          return f.value();
        },
        c10::ListType::create(c10::TensorType::get()));
    childValue->waitAndThrow();
    currentStream = previous;
  }
  for (int i = 0; i < 4; ++i) {
    assert(original.data_ptr<float>()[i + 1] == 0);
    assert(replacement.data_ptr<float>()[i] == 7);
  }
  assert(original.data_ptr<float>()[0] == 3 &&
         original.data_ptr<float>()[5] == 3);
  auto emptyBarrier = pg->barrier();
  assert(emptyBarrier->getFuture()->value().toTensorVector().empty());
  ready = true;
  std::atomic<int> notifications{0};
  auto resultFuture = static_cast<flagcxWork *>(work.get())->getFutureResult();
  auto notification = resultFuture->then(
      [&](c10::ivalue::Future &f) {
        ++notifications;
        return f.value();
      },
      c10::IntType::get());
  assert(work->wait(std::chrono::seconds(2)));
  assert(work->isCompleted() && work->isSuccess());
  assert(work->getFuture()->value().toTensorVector().size() == 1);
  std::thread observer([&] {
    for (int i = 0; i != 100; ++i)
      assert(work->isCompleted());
  });
  pg->shutdown();
  observer.join();
  assert(weak.expired());
  notification->wait();
  assert(notifications == 1 && notification->value().toInt() == 0);
  assert(work->wait() && work->isSuccess());
  // A live Work still leases its wrapper; backend cleanup cannot destroy it.
  assert(frees == firstPoolWrapperCount - 1);
  work.reset();
  base.reset();
  batch.reset();
  chained.reset();
  coalesced.reset();
  gatherChild.reset();
  withPostCopy.reset();
  emptyBarrier.reset();
  pg.reset();
  assert(frees == copies);

#if defined(FLAGCX_TORCH_BACKEND_FLAGOS) && defined(USE_ENFLAME_ADAPTOR)
  for (int root : {0, 1}) {
    for (int rank : {0, 1}) {
      for (bool grouped : {false, true}) {
        testEnflameGather(store, rank, root, at::kFloat, flagcxFloat, grouped);
        testEnflameGather(store, rank, root, at::kHalf, flagcxHalf, grouped);
        testEnflameGather(store, rank, root, at::kLong, flagcxInt64, grouped);
      }
    }
  }
  // Model broadcasts writing the temporary only when GroupEnd submits them.
  // More than one element catches the non-root dummy-template shape as well.
  for (int rank : {0, 1}) {
    for (bool grouped : {false, true}) {
      auto scatterPg = c10::make_intrusive<flagcxBackend>(store, rank, 2);
      std::vector<at::Tensor> dst{tensor()};
      std::vector<std::vector<at::Tensor>> src;
      if (rank == 0) {
        src = {{tensor(), tensor()}};
        fakeFill(src[0][0], at::Scalar(7));
        fakeFill(src[0][1], at::Scalar(11));
      }
      scatterOutput = dst[0].data_ptr();
      scatterOutputCopies = scatterBroadcastIndex = 0;
      modelScatter = true;
      if (grouped)
        scatterPg->startCoalescing();
      auto result = scatterPg->scatter(dst, src);
      if (grouped) {
        checkGroupedChild(result);
        assert(scatterOutputCopies == 0);
        result = scatterPg->endCoalescing();
      }
      assert(result && scatterOutputCopies == 1);
      {
        std::lock_guard<std::mutex> lock(logMutex);
        auto postCopy =
            std::find(logEntries.rbegin(), logEntries.rend(), "copy");
        assert(postCopy != logEntries.rend());
        // Both the Work fence and the result Future event cover the copy.
        assert(std::count_if(postCopy.base(), logEntries.end(),
                             [](const std::string &entry) {
                               return entry.rfind("record:", 0) == 0;
                             }) >= 2);
      }
      for (int i = 0; i < 4; ++i)
        assert(dst[0].data_ptr<float>()[i] == 7 + 4 * rank);
      scatterPg->shutdown();
      modelScatter = false;
      scatterOutput = nullptr;
    }
  }
#endif

  // Pair-only initialization remains lazy and local to the participants.
  int initializations = initCalls;
  auto pair = c10::make_intrusive<flagcxBackend>(store, 0, 2);
  pair->startCoalescing();
  auto view = tensor().as_strided({2}, {1}, 1);
  auto oldStorage = view.storage().getWeakStorageImpl();
  auto ptr = view.data_ptr();
  std::vector<at::Tensor> views{view};
  pair->send(views, 1, 0);
  pair->recv(views, 1, 0);
  auto impl = view.unsafeGetTensorImpl();
  impl->set_storage_keep_dtype(tensor().storage());
  impl->set_storage_offset(0);
  impl->set_sizes_contiguous({4});
  assert(!oldStorage.expired());
  assert(initCalls == initializations);
  auto p2p = pair->endCoalescing();
  assert(initCalls == initializations + 1);
  assert(lastSendBuffer == ptr && lastRecvBuffer == ptr);
  assert(lastSendCount == 2 && lastRecvCount == 2);
  assert(p2p->getFuture()->value().toTensorVector().empty());
  pair->shutdown();
  assert(p2p->wait());
  p2p.reset();
  pair.reset();
  testCommunicationKeys(false);
  testCommunicationKeys(true);
  testP2PGraphChildren(store);

  // Destroy failure retains the native owner and permits a caller-thread retry.
  auto retry = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  auto live = retry->allreduce(xs);
  failDestroy = true;
  bool threw = false;
  try {
    retry->shutdown();
  } catch (const c10::Error &) {
    threw = true;
  }
  assert(threw);
  failDestroy = false;
  retry->shutdown();
  assert(live->wait() && live->isCompleted());
  live.reset();
  retry.reset();
  assert(frees == copies);

  // When the PG owner disappears after a failed destroy, registry retry must
  // still publish completion to an independently retained Work.
  auto orphanPg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  auto orphan = orphanPg->allreduce(xs);
  auto orphanStatus =
      static_cast<flagcxWork *>(orphan.get())->getFutureResult();
  failDestroy = true;
  orphanPg.reset();
  failDestroy = false;
  assert(flagcxPendingBackendCleanup::instance().retry() == flagcxSuccess);
  orphanStatus->wait();
  assert(orphanStatus->completed() && orphanStatus->value().toInt() == 0);
  assert(orphan->wait());
  orphan.reset();
  assert(frees == copies);

  // A single P2P submission also closes its actual native group, and a
  // nonblocking GroupEnd must become ready before recording completion.
  auto single = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  nextGroupInProgress = true;
  auto sent = single->send(xs, 0, 0);
  assert(sent && groupDepth == 0);
  single->shutdown();
  sent.reset();
  single.reset();

  // A failed wrapper free retains both the wrapper and SDK context for retry.
  auto freePg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  auto freeWork = freePg->allreduce(xs);
  freePg->shutdown();
  failFree = true;
  freeWork.reset();
  freePg.reset();
  auto &registry = flagcxPendingBackendCleanup::instance();
  assert(registry.retry() == flagcxRemoteError);
  failFree = false;
  const int freedHandles = handleFrees;
  // Freeing the wrapper drops the last context. Its failed handle free
  // enqueues a second cleanup while the wrapper retry is being erased.
  failHandleFreeOnce = true;
  assert(registry.retry() == flagcxInProgress);
  assert(frees == copies && handleFrees == freedHandles);
  assert(registry.retry() == flagcxSuccess && handleFrees == freedHandles + 1);
  assert(registry.retry() == flagcxSuccess && handleFrees == freedHandles + 1);

  // Neither wrapper nor context retirement may allocate a retry callback.
  // A throwing native cleanup has the same ownership rules as a failed one.
  {
    auto context = flagcxDeviceContext::create();
    assert(flagcxDeviceHandleInit(&context->handle) == flagcxSuccess);
    auto stream = flagcxTorchRuntime::pool(xs.front().device());
    auto slot = flagcxStreamSlot::create(
        stream, flagcxTorchRuntime::nativeHandle(stream), context);
    const int beforeHandles = handleFrees, beforeStreams = frees;
    context.reset();
    throwStreamFree = throwHandleFree = true;
    slot.reset();
    assert(!throwStreamFree && throwHandleFree);
    assert(frees == beforeStreams && handleFrees == beforeHandles);
    assert(registry.retry() == flagcxInProgress);
    assert(!throwHandleFree && frees == beforeStreams + 1);
    assert(handleFrees == beforeHandles);
    assert(registry.retry() == flagcxSuccess);
    assert(registry.retry() == flagcxSuccess);
    assert(frees == beforeStreams + 1 && handleFrees == beforeHandles + 1);
  }

  // Heterogeneous collective runners use a logical batch, not an unsupported
  // native collective group. P2P still uses its actual native group.
  for (bool physicalHomo : {false, true}) {
    homogeneous = physicalHomo;
    setenv("FLAGCX_USE_HETERO_COMM", "1", 1);
    currentDevice = 1;
    auto hetero = c10::make_intrusive<flagcxBackend>(store, 0, 1);
    hetero->startCoalescing();
    checkGroupedChild(hetero->_allgather_base(y, x));
    checkGroupedChild(hetero->_reduce_scatter_base(y, x));
    auto heteroWork = hetero->endCoalescing();
    assert(groupDepth == 0 && heteroWork);
    heteroWork->wait();
    hetero->allreduce(xs);
    auto worldStream = lastAllreduceStream;
    const auto before = logEntries.size();
    ready = false;
    hetero->startCoalescing();
    std::vector<at::Tensor> buffers{tensor().as_strided({2}, {1}, 1)};
    auto original = buffers.front().data_ptr();
    auto allocation = buffers.front().storage().data_ptr().get();
    auto sender = hetero->send(buffers, 0, 0);
    checkGroupedChild(sender);
    auto receiver = hetero->recv(buffers, 0, 0);
    checkGroupedChild(receiver);
    auto count = [&](const char *entry) {
      return std::count(logEntries.begin() + before, logEntries.end(), entry);
    };
    assert(groupDepth == 0 && count("groupStart") == 0 && count("submit") == 0);
    auto impl = buffers.front().unsafeGetTensorImpl();
    impl->set_storage_keep_dtype(tensor().storage());
    impl->set_storage_offset(0);
    impl->set_sizes_contiguous({4});
    std::vector<EventUse> submitted;
    eventTrace = &submitted;
    auto heteroP2P = hetero->endCoalescing();
    eventTrace = nullptr;
    assert(!ready && !heteroP2P->isCompleted());
    assert(count("groupStart") == 1 && count("groupEnd") == 1 &&
           count("submit") == 2);
    assert(lastSendBuffer == original && lastRecvBuffer == original);
    assert(lastSendCount == 2 && lastRecvCount == 2);
    assert(lastSendStream == worldStream && lastRecvStream == worldStream);
    assert(groupDepth == 0 && heteroP2P);
    BarrierProbe probe;
    barrierProbe = &probe;
    auto output = heteroP2P->getFuture();
    barrierProbe = nullptr;
    assert(ready && probe.callerQueries >= 2);
    auto childOutput = receiver->getFuture();
    assert(output->completed() && childOutput->completed());
    assert(heteroP2P->getFuture() == output &&
           receiver->getFuture() == childOutput);
    auto status = heteroP2P->getFutureResult();
    auto consumer = output->then(
        [&](c10::ivalue::Future &f) {
          assert(ready && currentDevice == 1 &&
                 f.value().toTensorVector().empty());
          assert(lastRegisteredAllocation == allocation);
          status->waitAndThrow();
          return status->value();
        },
        c10::IntType::get());
    receiver.reset();
    heteroP2P.reset();
    consumer->waitAndThrow();
    assert(consumer->value().toInt() == 0);
    childOutput->waitAndThrow();
    auto received = childOutput->value().toTensorVector().at(0);
    assert(received.data_ptr() == original && received.numel() == 2 &&
           lastRegisteredAllocation == allocation);

    // Standalone P2P after the batch must also poll on consumption. The
    // fixture completes the fence on the caller's second query.
    for (bool send : {false, true}) {
      ready = false;
      auto work = send ? hetero->send(xs, 0, 0) : hetero->recv(xs, 0, 0);
      assert(!work->isCompleted());
      BarrierProbe standalone;
      barrierProbe = &standalone;
      if (send)
        assert(work->wait());
      else
        assert(work->getFuture()->completed());
      barrierProbe = nullptr;
      assert(ready && standalone.callerQueries >= 2);
    }
    hetero->shutdown();
    // A late consumer must wait on the original submission, even when
    // the next available pool stream carries another PG's pending receive.
    ready = false;
    auto other = c10::make_intrusive<flagcxBackend>(store, 0, 1);
    std::vector<at::Tensor> pendingBuffers{tensor()};
    auto pending = other->recv(pendingBuffers, 0, 0);
    const auto submission = reinterpret_cast<uintptr_t>(worldStream) - 4096;
    poolIndex = reinterpret_cast<uintptr_t>(lastRecvStream) - 4096 - 101;
    const int draws = poolIndex;
    std::vector<EventUse> trace;
    eventTrace = &trace;
    auto late = sender->getFuture();
    late->waitAndThrow();
    eventTrace = nullptr;
    assert(late->value().toTensorVector()[0].data_ptr() == original);
    assert(poolIndex == draws && !pending->isCompleted());
    assert(trace.size() == 1 && !trace[0].record);
    assert(
        std::any_of(submitted.begin(), submitted.end(), [&](const auto &use) {
          return use.record && use.event == trace[0].event &&
                 use.stream == submission;
        }));
    ready = true;
    other->shutdown();
    heteroWork.reset();
    sender.reset();
    hetero.reset();
    unsetenv("FLAGCX_USE_HETERO_COMM");
    homogeneous = true;
  }

  testHeteroP2PRollback(store);
  testShelfShutdown(store);
  testHostClose(store);

  // Dropped Work remains protected by the backend shelf. Completion only
  // transfers the shelf; the next caller-thread entry destroys the Tensor.
  ready = false;
  auto dropped = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  auto forgottenInput = tensor();
  auto forgotten = forgottenInput.storage().getWeakStorageImpl();
  auto forgottenWork = dropped->_allgather_base(y, forgottenInput);
  forgottenInput = at::Tensor();
  forgottenWork.reset();
  assert(!forgotten.expired());
  ready = true;
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  assert(!forgotten.expired()); // tracker cannot destroy Tensor handles
  auto trigger = dropped->allreduce(xs);
  assert(forgotten.expired());
  dropped->shutdown();
  trigger.reset();
  dropped.reset();
  assert(frees == copies);

  // Optional blocking wait still uses the same state/event path.
  ready = false;
  setenv("FLAGCX_BLOCKING_WAIT", "1", 1);
  auto blocking = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  auto blockingInput = tensor();
  auto blockingStorage = blockingInput.storage().getWeakStorageImpl();
  auto blockingWork = blocking->_allgather_base(y, blockingInput);
  blockingInput = at::Tensor();
  assert(!blockingStorage.expired());
  unsetenv("FLAGCX_BLOCKING_WAIT");
  std::thread complete([] {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    ready = true;
  });
  auto blockingOutput = blockingWork->getFuture();
  assert(ready && blockingOutput->completed() && !blockingStorage.expired());
  std::thread secondWaiter([&] {
    applicationThread = true;
    assert(blockingWork->wait());
  });
  assert(blockingWork->wait());
  secondWaiter.join();
  complete.join();
  assert(blockingStorage.expired() && blockingWork->wait());
  assert(blockingWork->isCompleted() && blockingWork->isSuccess());
  blocking->shutdown();
  blockingWork.reset();
  blocking.reset();

  testBlockingSyncCollective();
  testSubmittedChildWait(store);
  testChildWaitBeforeGroupEnd(store);
  testChildWaitDuringGroupEnd(store);
  testUnavailableRollback(store);
  testPendingSubmissionRetry(store);
  testPeerInitRecovery();
  testPendingPeerRecovery(store, 2, 1);
  testPendingPeerRecovery(store, 2, 2);
  testPendingPeerRecovery(store, 3, 2);
  testPendingPeerRecovery(store, 3, 3);
  testPendingPeerRecovery(store, 3, 3, true);
  testAbortedCollective(store, GroupExit::ExplicitAbort);
  testAbortedCollective(store, GroupExit::ThreadExit);
  testAbortedCollective(store, GroupExit::InvalidChild);
  testAbortedCollective(store, GroupExit::InvalidDevice);
  testAbortedCollective(store, GroupExit::InvalidPool);
  testAbortedCollective(store, GroupExit::InvalidSideHandle);
  testAbortedCollective(store, GroupExit::InvalidReduceScatter);
  testAbortedCollective(store, GroupExit::InvalidListReduceScatter);
  testShutdownOpenCollective(store);
  testLateTimeout(store);
  testSharedWatchdog(store);
  testBackendReleaseWithLiveChild(store);
  testCallbackShutdown(store);
  testGroupedBarriers(store);

  // Timeout is per Work and must not turn a device-pending result into success.
  ready = false;
  auto timed = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  auto pending = timed->allreduce(xs);
  threw = false;
  try {
    pending->wait(std::chrono::milliseconds(5));
  } catch (const std::exception &) {
    threw = true;
  }
  assert(threw && pending->isCompleted() && !pending->isSuccess());
  auto status = static_cast<flagcxWork *>(pending.get())->getFutureResult();
  assert(status->value().toInt() == 1);
  // An asynchronous communicator error is distinct from an already published
  // result Future, and completion later must not overwrite the saved error.
  auto errored = c10::make_intrusive<flagcxBackend>(store, 0, 1);
  auto failed = errored->allreduce(xs);
  nativeError = flagcxRemoteError;
  static_cast<flagcxWork *>(failed.get())->getFutureResult()->wait();
  assert(failed->isCompleted() && !failed->isSuccess());
  assert(failed->exception());
  // A partial group failure cannot publish a completion fence or release its
  // tensors, even if the group has been balanced on the host.
  auto partial = c10::make_intrusive<flagcxBackend>(store, 0, 2);
  auto partialInput = tensor();
  auto partialStorage = partialInput.storage().getWeakStorageImpl();
  std::vector<at::Tensor> partialTensors{partialInput};
  partial->startCoalescing();
  partial->send(partialTensors, 1, 0);
  partialTensors.clear();
  partialInput = at::Tensor();
  failGroupEnd = true;
  threw = false;
  try {
    partial->endCoalescing();
  } catch (const std::exception &) {
    threw = true;
  }
  assert(threw && groupDepth == 0 && !partialStorage.expired());
  threw = false;
  try {
    partial->allreduce(xs);
  } catch (const std::exception &) {
    threw = true;
  }
  assert(threw); // no new submission on an uncertain communicator
  assert(failed->getFuture()->completed());
  assert(static_cast<flagcxWork *>(failed.get())
             ->getFutureResult()
             ->value()
             .toInt() == 2);
  threw = false;
  try {
    failed->wait();
  } catch (const std::exception &) {
    threw = true;
  }
  assert(threw);
  nativeError = 0;
  ready = true;
  assert(failed->isCompleted() && !failed->isSuccess());
#if defined(FLAGCX_TORCH_BACKEND_FLAGOS) && defined(USE_ENFLAME_ADAPTOR)
  testEnflameGather(store, 1, 1, at::kFloat, flagcxFloat, true, true);
  {
    auto scatterPg = c10::make_intrusive<flagcxBackend>(store, 1, 2);
    std::vector<at::Tensor> dst{tensor()};
    std::vector<std::vector<at::Tensor>> src;
    scatterOutput = dst[0].data_ptr();
    scatterOutputCopies = scatterBroadcastIndex = 0;
    modelScatter = true;
    scatterPg->startCoalescing();
    scatterPg->scatter(dst, src);
    failGroupEnd = true;
    auto beforeFailedEnd = logEntries.size();
    bool failed = false;
    try {
      scatterPg->endCoalescing();
    } catch (const std::exception &) {
      failed = true;
    }
    assert(failed && scatterOutputCopies == 0 && groupDepth == 0);
    assert(std::none_of(logEntries.begin() + beforeFailedEnd, logEntries.end(),
                        [](const std::string &entry) {
                          return entry.rfind("record:", 0) == 0;
                        }));
    modelScatter = false;
    scatterOutput = nullptr;
    // The uncertain PG is retained by the existing failed-cleanup registry.
  }
#endif
  testUnconfirmedHeteroRollback(store);
  testNonRootGather(store);
  testUnevenAllGather(store);
  testTransposedCollectives(store);
  testAllGatherStagingFailure(store);
  testStridedAllGather(store);
  testCoalescingOwnerAndPrefix(store);
  testAggregatePrefixStorages(store);
  testPrefixRegistrationCost(store);
  testChildWaitBeforeAggregatePublication(store);
  for (bool timeout : {false, true}) {
    ready = false;
    auto backend = backendWithTimeout(store, timeout ? 50 : 5000);
    auto pg = static_cast<flagcxBackend *>(backend.get());
    pg->startCoalescing();
    std::vector<std::vector<at::Tensor>> outputs{{tensor()}};
    auto child = pg->allgather(outputs, xs);
    auto w = static_cast<flagcxWork *>(child.get());
    auto status = w->getFutureResult(); // owner commits pending prefix
    pg->endCoalescing();
    if (!timeout)
      nativeError = flagcxRemoteError;
    status->waitAndThrow();
    assert(status->value().toInt() == (timeout ? 1 : 2));
    assert(w->getFutureResult() == status);
    bool threw = false;
    try {
      w->wait();
    } catch (const std::exception &) {
      threw = true;
    }
    assert(threw);
    nativeError = flagcxSuccess;
    ready = true;
  }
  // The watchdog cannot observe completion while the caller consumes barrier.
  for (bool completed : {false, true}) {
    auto barrierPg = c10::make_intrusive<flagcxBackend>(store, 0, 2);
    callerOnlyFenceQueries = true;
    sendFenceReady = false;
    std::vector<at::Tensor> send{tensor()};
    auto storage = send.front().storage().getWeakStorageImpl();
    recordingSend = true;
    barrierPg->send(send, 1, 0);
    recordingSend = false;
    send.clear();
    auto fence = barrierPg->barrier();
    if (completed) {
      // Finish the barrier first, then make only the send query contend.
      {
        std::lock_guard<flagcxCoreMutex> core(flagcxTorchCoreMutex());
        assert(fence->isSuccess());
      }
      std::promise<void> locked, release;
      auto unlock = release.get_future();
      std::thread busy([&] {
        std::lock_guard<flagcxCoreMutex> core(flagcxTorchCoreMutex());
        locked.set_value();
        unlock.wait();
      });
      locked.get_future().wait();
      sendFenceReady = true;
      assert(fence->wait() && !storage.expired());
      release.set_value();
      busy.join();
    }
    {
      // Reserve the recursive lock so this caller can verify the send.
      std::lock_guard<flagcxCoreMutex> core(flagcxTorchCoreMutex());
      assert(fence->wait() && storage.expired() == completed);
    }
    callerOnlyFenceQueries = false;
    ready = true;
    barrierPg->shutdown();
    assert(storage.expired());
  }
  testUnlimitedPgTimeout(store);
  testReadyWithBusyCore(store);
  testCleanupRetryOrder();
  testLatePrefixDrain(store);
  testLateTimeoutDrain(store, false);
  testLateTimeoutDrain(store, true);
  testDeadlineAndQuarantine(store);
  testFailedGroupedBarrier(store);
  testFailedNativeChild(store);
  testFailedShutdownFence(store, GroupExit::Shutdown);
  testFailedShutdownFence(store, GroupExit::ExplicitAbort);
  testFailedShutdownFence(store, GroupExit::ThreadExit);
  testFailedShutdownFence(store, GroupExit::InvalidChild);
  testFailedShutdownFence(store, GroupExit::InvalidPool);
  testGroupedWaitDeadline(store);
  testPendingPeerRecovery(store, 2, 2, false, true);
  // Uncertain execution is intentionally retained rather than freed by
  // teardown.
  std::cout << "lifecycle: pool reuse, Future, consumer wait, shelf, group, "
               "pair-only init, late Work, retry and timeout passed\n";
}

extern "C" flagcxResult_t flagcxBarrier(flagcxComm_t comm,
                                        flagcxStream_t stream) {
  ++coreBarrierCalls;
  // Match the real core's prohibition instead of silently accepting a group.
  if (groupDepth)
    return flagcxInvalidUsage;
  log("submit");
  return flagcxSuccess;
}
extern "C" flagcxResult_t flagcxReduce(const void *sendbuff, void *recvbuff,
                                       size_t count, flagcxDataType_t datatype,
                                       flagcxRedOp_t op, int root,
                                       flagcxComm_t comm,
                                       flagcxStream_t stream) {
  log("submit");
  return flagcxSuccess;
}
extern "C" flagcxResult_t flagcxGather(const void *sendbuff, void *recvbuff,
                                       size_t count, flagcxDataType_t datatype,
                                       int root, flagcxComm_t comm,
                                       flagcxStream_t stream) {
  transferLayout(sendbuff, recvbuff, count);
  log("submit");
  return flagcxSuccess;
}
extern "C" flagcxResult_t flagcxScatter(const void *sendbuff, void *recvbuff,
                                        size_t count, flagcxDataType_t datatype,
                                        int root, flagcxComm_t comm,
                                        flagcxStream_t stream) {
  transferLayout(sendbuff, recvbuff, count);
  log("submit");
  return flagcxSuccess;
}
extern "C" flagcxResult_t flagcxBroadcast(const void *sendbuff, void *recvbuff,
                                          size_t count,
                                          flagcxDataType_t datatype, int root,
                                          flagcxComm_t comm,
                                          flagcxStream_t stream) {
  log("submit");
  if (unevenSource) {
    assert(sendbuff == recvbuff && datatype == flagcxFloat);
    assert(count == static_cast<size_t>(2 * (root + 3)));
    const bool local = comm->rank == root;
    if (local)
      assert(unevenCopyStream && unevenCopyStream == stream->native);
    auto transfer = [=] {
      auto *data = static_cast<float *>(recvbuff);
      for (size_t i = 0; i < count; ++i) {
        if (local)
          assert(data[i] == 10 * root + i);
        else
          data[i] = 10 * root + i;
      }
    };
    if (groupDepth)
      groupedTransfers.push_back(transfer);
    else
      transfer();
  }
  if (modelScatter) {
    assert(datatype == flagcxFloat);
    float value = 7 + 4 * scatterBroadcastIndex++;
    auto transfer = [recvbuff, count, value] {
      std::fill_n(static_cast<float *>(recvbuff), count, value);
    };
    if (groupDepth)
      groupedTransfers.push_back(transfer);
    else
      transfer();
  }
  return flagcxSuccess;
}
extern "C" flagcxResult_t flagcxAllReduce(const void *sendbuff, void *recvbuff,
                                          size_t count,
                                          flagcxDataType_t datatype,
                                          flagcxRedOp_t op, flagcxComm_t comm,
                                          flagcxStream_t stream) {
  lastAllreduceStream = stream->native;
  if (failAllReduce)
    return flagcxRemoteError;
  if (modelSoftwareQueue)
    assert(queuedEvents.empty());
  if (auto *probe = barrierProbe.load()) {
    for (const auto &marker : probe->markers) {
      if (marker.data == sendbuff) {
        assert(sendbuff == recvbuff && count == 1 && datatype == flagcxFloat &&
               op == flagcxSum && marker.registered);
        assert(currentStream == marker.stream);
        assert(stream->native ==
               testCurrentHandle(c10::Device(
                   c10d::flagcxTorchRuntime::deviceType(), currentDevice)));
        assert(*static_cast<const float *>(sendbuff) == 0);
        ++probe->allreduces;
      }
    }
  }
  log("submit");
  return flagcxSuccess;
}
extern "C" flagcxResult_t
flagcxReduceScatter(const void *sendbuff, void *recvbuff, size_t recvcount,
                    flagcxDataType_t datatype, flagcxRedOp_t op,
                    flagcxComm_t comm, flagcxStream_t stream) {
  ++reduceScatterCalls;
  transferLayout(sendbuff, recvbuff, recvcount);
  log("submit");
  return flagcxSuccess;
}
extern "C" flagcxResult_t flagcxAllGather(const void *sendbuff, void *recvbuff,
                                          size_t sendcount,
                                          flagcxDataType_t datatype,
                                          flagcxComm_t comm,
                                          flagcxStream_t stream) {
  ++allGatherCalls;
  transferLayout(sendbuff, recvbuff, sendcount);
  log("submit");
  if (activeGather) {
    const auto &probe = *activeGather;
    assert(datatype == probe.datatype && comm->size == 2);
    assert(sendcount == static_cast<size_t>(probe.input.numel()));
    // Check the actual allocation before simulating any native writes.
    assert(recvbuff == probe.staging);
    assert(probe.bytes >= comm->size * probe.input.nbytes());
    assert(probe.layoutMatches);
    auto transfer = [recvbuff, sendcount, dtype = probe.input.scalar_type()] {
      auto out =
          at::from_blob(recvbuff, {2, static_cast<int64_t>(sendcount)}, dtype);
      out[0].fill_(11);
      out[1].fill_(23);
    };
    if (groupDepth)
      groupedTransfers.push_back(transfer);
    else
      transfer();
  }
  return flagcxSuccess;
}
extern "C" flagcxResult_t flagcxAlltoAll(const void *sendbuff, void *recvbuff,
                                         size_t count,
                                         flagcxDataType_t datatype,
                                         flagcxComm_t comm,
                                         flagcxStream_t stream) {
  log("submit");
  return flagcxSuccess;
}
extern "C" flagcxResult_t
flagcxAlltoAllv(const void *sendbuff, size_t *sendcounts, size_t *sdispls,
                void *recvbuff, size_t *recvcounts, size_t *rdispls,
                flagcxDataType_t datatype, flagcxComm_t comm,
                flagcxStream_t stream) {
  log("submit");
  return flagcxSuccess;
}
extern "C" flagcxResult_t flagcxSend(const void *sendbuff, size_t count,
                                     flagcxDataType_t datatype, int peer,
                                     flagcxComm_t comm, flagcxStream_t stream) {
  lastSendStream = stream->native;
  lastSendBuffer = sendbuff;
  lastSendCount = count;
  log("submit");
  return flagcxSuccess;
}
extern "C" flagcxResult_t flagcxRecv(void *recvbuff, size_t count,
                                     flagcxDataType_t datatype, int peer,
                                     flagcxComm_t comm, flagcxStream_t stream) {
  lastRecvStream = stream->native;
  lastRecvBuffer = recvbuff;
  lastRecvCount = count;
  log("submit");
  if (std::exchange(failHostRecv, false)) {
    assert(hostClose && groupDepth == 1);
    detachTransport = true;
    return flagcxRemoteError;
  }
  return flagcxSuccess;
}
