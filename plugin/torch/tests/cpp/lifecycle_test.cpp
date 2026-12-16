// Compile the actual backend against real libtorch and a deterministic device
// runtime. No vendor SDK, device allocation or network connection is used.
#include "backend_flagcx.hpp"
#include <ATen/ATen.h>
#include <ATen/ops/as_strided_native.h>
#include <cassert>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <pybind11/eval.h>
#include <set>
#if defined(__APPLE__)
#include <libproc.h>
#endif
#include <thread>
#include <torch/csrc/distributed/c10d/HashStore.hpp>
#include <torch/csrc/jit/python/pybind_utils.h>
#include <torch/library.h>

struct flagcxStream {
  void *native;
};
struct flagcxComm {
  int rank;
  int size;
  int progress = 0;
  bool supportsHealthQuery = true;
  int healthQueries = 0;
};
namespace {
std::atomic<bool> ready{false};
std::atomic<int> copies{0}, frees{0}, handleFrees{0}, initCalls{0};
std::atomic<int> nativeError{0}, commDestroys{0};
std::atomic<bool> expectReleasedGil{false};
std::atomic<bool> failDestroy{false}, failFree{false};
std::atomic<bool> homogeneous{true}, nextGroupInProgress{false};
std::atomic<bool> holdGroupSubmission{false};
thread_local std::promise<void> *pendingGroupEnd = nullptr;
std::atomic<bool> failGroupEnd{false}, failEventRecord{false};
bool failAllReduce = false;
std::atomic<bool> defaultPool{false};
std::atomic<bool> callerOnlyFenceQueries{false}, sendFenceReady{false};
thread_local bool recordingSend = false;
thread_local const void *lastRegisteredAllocation = nullptr;
std::thread::id callerThread;
thread_local bool applicationThread = false;
struct CompletionRace {
  std::mutex mutex;
  std::condition_variable cv;
  std::thread::id waiter, competitor;
  bool trackerBlocked = false, waiterBlocked = false;
  bool releaseTracker = false, releaseWaiter = false;
  int waiterQueries = 0;
};
std::atomic<CompletionRace *> completionRace{nullptr};
struct BarrierProbe {
  struct Marker {
    void *data;
    c10::weak_intrusive_ptr<c10::StorageImpl> storage;
    c10::StreamId stream;
    bool registered = false;
  };
  std::vector<Marker> markers;
  int allreduces = 0;
  std::atomic<int> callerQueries{0};
};
std::atomic<BarrierProbe *> barrierProbe{nullptr};
void *lastAllreduceStream = nullptr;
thread_local void *lastSendStream = nullptr, *lastRecvStream = nullptr;
struct EventUse {
  void *event;
  c10::StreamId stream;
  bool record;
};
thread_local std::vector<EventUse> *eventTrace = nullptr;
thread_local const void *lastSendBuffer = nullptr;
thread_local void *lastRecvBuffer = nullptr;
thread_local size_t lastSendCount = 0, lastRecvCount = 0;
int allGatherCalls = 0, reduceScatterCalls = 0;
int coreBarrierCalls = 0;
int groupDepth = 0;
bool modelScatter = false;
void *scatterOutput = nullptr;
int scatterOutputCopies = 0, scatterBroadcastIndex = 0;
std::vector<std::function<void()>> groupedTransfers;
std::mutex logMutex;
std::vector<std::string> logEntries;
thread_local int currentDevice = 0;
thread_local bool deviceUnavailable = false, failHandleFreeOnce = false;
thread_local int unavailableSelections = 0;
thread_local c10::StreamId currentStream = 17;
#ifndef FLAGCX_TEST_PRODUCTION_RUNTIME
thread_local bool exportNullHandle = false;
#endif
thread_local int recordsUntilFailure = 0;
thread_local size_t allocatorRegistrations = 0;
thread_local bool modelSoftwareQueue = false;
thread_local std::set<c10::StreamId> queuedEvents;
std::atomic<int> poolIndex{0};
void log(const std::string &item) {
  std::lock_guard<std::mutex> lock(logMutex);
  logEntries.push_back(item);
}
struct FakeGuard final : c10::impl::DeviceGuardImplInterface {
  c10::DeviceType type() const override {
    return c10d::flagcxTorchRuntime::deviceType();
  }
  c10::Device getDevice() const override {
    return c10::Device(type(), static_cast<c10::DeviceIndex>(currentDevice));
  }
  c10::Device exchangeDevice(c10::Device d) const override {
    auto old = getDevice();
    setDevice(d);
    return old;
  }
  void setDevice(c10::Device d) const override {
    if (deviceUnavailable) {
      ++unavailableSelections;
      TORCH_CHECK(false, "no selectable device");
    }
    currentDevice = d.index();
  }
  void uncheckedSetDevice(c10::Device d) const noexcept override {
    currentDevice = d.index();
  }
  c10::Stream getStream(c10::Device d) const noexcept override {
    return c10::Stream(c10::Stream::UNSAFE, d, currentStream);
  }
  c10::Stream exchangeStream(c10::Stream s) const noexcept override {
    auto old = getStream(s.device());
    currentStream = s.id();
    return old;
  }
  c10::Stream getStreamFromGlobalPool(c10::Device d, bool) const override {
    return c10::Stream(c10::Stream::UNSAFE, d,
                       defaultPool ? 0 : 101 + poolIndex++ % 4);
  }
  c10::DeviceIndex deviceCount() const noexcept override { return 2; }
  void record(void **e, const c10::Stream &s, c10::DeviceIndex,
              c10::EventFlag) const override {
    TORCH_CHECK(!failEventRecord.exchange(false) &&
                    !(recordsUntilFailure && --recordsUntilFailure == 0),
                "injected event record failure");
    if (!*e)
      *e = new int(recordingSend);
    if (eventTrace)
      eventTrace->push_back({*e, s.id(), true});
    if (modelSoftwareQueue)
      queuedEvents.insert(s.id());
    log("record:" + std::to_string(s.id()));
  }
  void block(void *event, const c10::Stream &s) const override {
    if (eventTrace)
      eventTrace->push_back({event, s.id(), false});
    if (modelSoftwareQueue) {
      assert(queuedEvents.empty()); // producer record reached its native stream
      queuedEvents.insert(s.id());
    }
    log("block:" + std::to_string(s.id()));
  }
  bool queryEvent(void *event) const override {
    if (callerOnlyFenceQueries)
      return std::this_thread::get_id() == callerThread &&
             (!*static_cast<int *>(event) || sendFenceReady);
    auto *race = completionRace.load();
    if (!race) {
      auto *probe = barrierProbe.load();
      if (probe && std::this_thread::get_id() == callerThread &&
          ++probe->callerQueries == 2)
        ready = true;
      return ready;
    }
    std::unique_lock<std::mutex> lock(race->mutex);
    const auto id = std::this_thread::get_id();
    if (id == race->waiter) {
      if (++race->waiterQueries == 2) {
        race->waiterBlocked = true;
        race->cv.notify_all();
        assert(race->cv.wait_for(lock, std::chrono::seconds(2),
                                 [&] { return race->releaseWaiter; }));
      }
      return false; // pending snapshot from before the other poller's success
    }
    if (id == race->competitor)
      return true;
    race->trackerBlocked = true;
    race->cv.notify_all();
    assert(race->cv.wait_for(lock, std::chrono::seconds(2),
                             [&] { return race->releaseTracker; }));
    return false;
  }
  void synchronizeEvent(void *) const override {
    TORCH_CHECK(ready, "test event still pending");
  }
  void destroyEvent(void *e, c10::DeviceIndex) const noexcept override {
    delete static_cast<int *>(e);
  }
  void recordDataPtrOnStream(const c10::DataPtr &data,
                             const c10::Stream &s) const override {
    if (auto *probe = barrierProbe.load()) {
      for (auto &marker : probe->markers) {
        if (marker.data == data.get()) {
          assert(marker.stream == s.id());
          marker.registered = true;
        }
      }
    }
    ++allocatorRegistrations;
    lastRegisteredAllocation = data.get();
    log("use:" + std::to_string(s.id()));
  }
};
#if defined(FLAGCX_TORCH_BACKEND_FLAGOS) || defined(USE_SUNRISE_ADAPTOR)
C10_REGISTER_GUARD_IMPL(PrivateUse1, FakeGuard);
#else
C10_REGISTER_GUARD_IMPL(CUDA, FakeGuard);
#endif
at::Tensor fakeTensor(at::IntArrayRef sizes, at::ScalarType dtype,
                      c10::Device device) {
  size_t bytes = c10::elementSize(dtype);
  for (auto size : sizes)
    bytes *= size;
  auto *data = new uint8_t[std::max<size_t>(1, bytes)]{};
  c10::Storage storage(c10::Storage::use_byte_size_t{}, bytes,
                       c10::DataPtr(
                           data, data,
                           [](void *p) {
                             assert(applicationThread);
                             delete[] static_cast<uint8_t *>(p);
                           },
                           device),
                       nullptr, false);
  auto t = at::detail::make_tensor<c10::TensorImpl>(
      std::move(storage),
      c10::DispatchKeySet(c10d::flagcxTorchRuntime::deviceType() ==
                                  c10::DeviceType::CUDA
                              ? c10::DispatchKey::CUDA
                              : c10::DispatchKey::PrivateUse1),
      c10::scalarTypeToTypeMeta(dtype));
  t.unsafeGetTensorImpl()->set_sizes_contiguous(sizes);
  return t;
}
at::Tensor tensor() {
  return fakeTensor({4}, at::kFloat,
                    c10::Device(c10d::flagcxTorchRuntime::deviceType(), 1));
}
at::Tensor fakeEmpty(at::IntArrayRef sizes, std::optional<at::ScalarType> dtype,
                     std::optional<at::Layout>,
                     std::optional<at::Device> device, std::optional<bool>,
                     std::optional<at::MemoryFormat>) {
  auto result = fakeTensor(sizes, dtype.value_or(at::kFloat), device.value());
  if (auto *probe = barrierProbe.load()) {
    if (result.numel() == 1 && result.scalar_type() == at::kFloat)
      probe->markers.push_back({result.data_ptr(),
                                result.storage().getWeakStorageImpl(),
                                currentStream});
  }
  return result;
}
at::Tensor &fakeCopy(at::Tensor &dst, const at::Tensor &src, bool) {
  // Root's input packing is allowed inside an open group. Output unpacking
  // must wait for the actual native submission.
  assert(groupDepth == 0 ||
         (scatterOutput != nullptr && dst.data_ptr() != scatterOutput));
  if (dst.data_ptr() == scatterOutput)
    ++scatterOutputCopies;
  log("copy");
  std::memcpy(dst.data_ptr(), src.data_ptr(), dst.nbytes());
  return dst;
}
at::Tensor &fakeFill(at::Tensor &value, const at::Scalar &scalar) {
  assert(value.scalar_type() == at::kFloat);
  if (modelSoftwareQueue)
    assert(queuedEvents.empty());
  if (auto *probe = barrierProbe.load()) {
    for (const auto &marker : probe->markers) {
      if (marker.data == value.data_ptr())
        assert(marker.registered && marker.stream == currentStream &&
               scalar.toFloat() == 0);
    }
  }
  std::fill_n(value.data_ptr<float>(), value.numel(), scalar.toFloat());
  return value;
}
#if defined(FLAGCX_TORCH_BACKEND_FLAGOS) || defined(USE_SUNRISE_ADAPTOR)
// The CPU wheel has no vendor package. Model the provider's autograd
// fallthrough on releases that leave PrivateUse1 registration to the provider.
TORCH_LIBRARY_IMPL(_, AutogradPrivateUse1, m) {
  if (!c10::Dispatcher::singleton().hasBackendFallbackForDispatchKey(
          c10::DispatchKey::AutogradPrivateUse1))
    m.fallback(torch::CppFunction::makeFallthrough());
}
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
#else
TORCH_LIBRARY_IMPL(aten, CUDA, m) {
#endif
  m.impl("empty.memory_format", fakeEmpty);
  m.impl("copy_", fakeCopy);
  m.impl("as_strided", at::native::as_strided_tensorimpl);
  m.impl("fill_.Scalar", fakeFill);
}
} // namespace

namespace c10d {
#ifndef FLAGCX_TEST_PRODUCTION_RUNTIME
void *flagcxTorchRuntime::nativeHandle(c10::Stream s) {
  if (exportNullHandle)
    return nullptr;
  return reinterpret_cast<void *>(static_cast<uintptr_t>(4096 + s.id()));
}
void flagcxTorchRuntime::flush(c10::Device) {
  if (modelSoftwareQueue)
    queuedEvents.erase(currentStream);
}
#endif
} // namespace c10d

extern "C" {
flagcxResult_t flagcxDeviceHandleInit(flagcxDeviceHandle_t *out) {
  *out = new std::remove_pointer_t<flagcxDeviceHandle_t>{};
  (*out)->getDevice = [](int *d) {
    *d = currentDevice;
    return flagcxSuccess;
  };
  (*out)->setDevice = [](int d) {
    currentDevice = d;
    return flagcxSuccess;
  };
  (*out)->getDeviceCount = [](int *n) {
    if (deviceUnavailable)
      return flagcxUnhandledDeviceError;
    *n = 2;
    return flagcxSuccess;
  };
  (*out)->streamCopy = [](flagcxStream_t *s, void *h) {
    ++copies;
    *s = new flagcxStream{h};
    return flagcxSuccess;
  };
  (*out)->streamFree = [](flagcxStream_t s) {
    if (failFree)
      return flagcxRemoteError;
    ++frees;
    delete s;
    return flagcxSuccess;
  };
  // Any accidental stream creation/destruction is an immediate test failure.
  (*out)->streamCreate = [](flagcxStream_t *) -> flagcxResult_t {
    std::abort();
  };
  (*out)->streamDestroy = [](flagcxStream_t) -> flagcxResult_t {
    std::abort();
  };
  (*out)->streamSynchronize = [](flagcxStream_t) {
    if (expectReleasedGil)
      assert(!PyGILState_Check());
    return ready ? flagcxSuccess : flagcxInProgress;
  };
  return flagcxSuccess;
}
flagcxResult_t flagcxDeviceHandleFree(flagcxDeviceHandle_t h) {
  if (std::exchange(failHandleFreeOnce, false))
    return flagcxRemoteError;
  ++handleFrees;
  delete h;
  return flagcxSuccess;
}
flagcxResult_t flagcxGetUniqueId(flagcxUniqueId_t id) {
  std::memset(id, 0, sizeof(*id));
  return flagcxSuccess;
}
flagcxResult_t flagcxCommInitRank(flagcxComm_t *c, int size, flagcxUniqueId_t,
                                  int rank) {
  assert(groupDepth == 0);
  ++initCalls;
  *c = new flagcxComm{rank, size};
  return flagcxSuccess;
}
flagcxResult_t flagcxCommDestroy(flagcxComm_t c) {
  if (expectReleasedGil)
    assert(!PyGILState_Check());
  if (failDestroy)
    return flagcxRemoteError;
  ++commDestroys;
  delete c;
  return flagcxSuccess;
}
flagcxResult_t flagcxCommGetAsyncError(flagcxComm_t comm, flagcxResult_t *e) {
  ++comm->healthQueries;
  if (!comm->supportsHealthQuery)
    return flagcxNotSupported;
  if (comm->progress > 0) {
    if (!holdGroupSubmission)
      --comm->progress;
    *e = flagcxInProgress;
    return flagcxSuccess;
  }
  *e = static_cast<flagcxResult_t>(nativeError.load());
  return flagcxSuccess;
}
flagcxResult_t flagcxIsHomoComm(flagcxComm_t, int *homo) {
  *homo = homogeneous ? 1 : 0;
  return flagcxSuccess;
}
flagcxResult_t flagcxGroupStart(flagcxComm_t) {
  ++groupDepth;
  log("groupStart");
  return flagcxSuccess;
}
flagcxResult_t flagcxGroupEnd(flagcxComm_t comm) {
  --groupDepth;
  assert(groupDepth >= 0);
  log("groupEnd");
  if (failGroupEnd.exchange(false)) {
    groupedTransfers.clear();
    return flagcxRemoteError;
  }
  if (groupDepth == 0) {
    for (auto &transfer : groupedTransfers)
      transfer();
    groupedTransfers.clear();
  }
  if (nextGroupInProgress.exchange(false)) {
    comm->progress = 2;
    if (pendingGroupEnd)
      std::exchange(pendingGroupEnd, nullptr)->set_value();
    return flagcxInProgress;
  }
  return flagcxSuccess;
}
size_t getFlagcxDataTypeSize(flagcxDataType_t dtype) {
  assert(dtype == flagcxFloat);
  return sizeof(float);
}
flagcxResult_t flagcxGetVersion(int *v) {
  *v = 1400;
  return flagcxSuccess;
}
const char *flagcxGetErrorString(flagcxResult_t) { return "mock error"; }
const char *flagcxGetLastError(flagcxComm_t) { return "mock detail"; }
}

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
  std::thread worker([&] { watchdog.run(gate); });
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
  auto single = makePending({&unsupported});
  assert(!single->isCompleted() && unsupported.healthQueries == 1);
  {
    std::lock_guard<std::recursive_mutex> lock(flagcxTorchCoreMutex());
    ready = true;
    auto result =
        std::async(std::launch::async, [&] { return single->isSuccess(); });
    assert(result.wait_for(std::chrono::seconds(2)) ==
           std::future_status::ready);
    assert(result.get() && unsupported.healthQueries == 1);
  }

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
  auto context = std::make_shared<flagcxDeviceContext>(nullptr);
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
  modelSoftwareQueue = true;
  auto ordered = pg->allreduce(inputs);
  assert(queuedEvents.count(currentStream) == 0);
  modelSoftwareQueue = false;
  queuedEvents.clear();
  assert(ordered->wait());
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

c10::intrusive_ptr<c10d::Backend>
backendWithTimeout(const c10::intrusive_ptr<c10d::HashStore> &store,
                   int milliseconds) {
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
  c10d::DistributedBackendOptions opts{};
  opts.store = store;
  opts.group_rank = 0;
  opts.group_size = 1;
  opts.timeout = std::chrono::milliseconds(milliseconds);
  return c10d::flagcxBackend::createFlagcxBackend(opts, nullptr);
#else
  return c10d::flagcxBackend::createFlagcxBackend(
      store, 0, 1, std::chrono::milliseconds(milliseconds));
#endif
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
      std::lock_guard<std::recursive_mutex> core(flagcxTorchCoreMutex());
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
    std::lock_guard<std::recursive_mutex> core(flagcxTorchCoreMutex());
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
  registry.retainBackend([&] {
    calls.push_back(1);
    return pending ? flagcxInProgress : flagcxSuccess;
  });
  registry.retainBackend([&] {
    calls.push_back(2);
    return flagcxSuccess;
  });
  registry.retain([&] {
    calls.push_back(3);
    return flagcxSuccess;
  });
  assert(registry.retry() == flagcxInProgress);
  assert((calls == std::vector<int>{1, 3}));
  pending = false;
  assert(registry.retry() == flagcxSuccess);
  assert((calls == std::vector<int>{1, 3, 1, 2}));
}

void testLateTimeoutDrain(const c10::intrusive_ptr<c10d::HashStore> &store,
                          bool healthError) {
  using namespace c10d;
  ready = false;
  auto backend = backendWithTimeout(store, 250);
  auto pg = static_cast<flagcxBackend *>(backend.get());
  auto input = tensor(), output = tensor();
  auto weak = input.storage().getWeakStorageImpl();
  auto work = pg->_allgather_base(output, input);
  auto status = static_cast<flagcxWork *>(work.get())->getFutureResult();
  std::atomic<int> callbacks{0};
  status->addCallback([&](c10::ivalue::Future &) { ++callbacks; });
  input = at::Tensor();
  try {
    work->wait(std::chrono::milliseconds(5));
    assert(false);
  } catch (const std::exception &) {
    status->waitAndThrow();
    assert(status->value().toInt() == 1);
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
    std::lock_guard<std::recursive_mutex> core(flagcxTorchCoreMutex());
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
    holdGroupSubmission = expectTimeout;
    std::promise<void> waiting;
    auto owner = std::async(std::launch::async, [&] {
      applicationThread = true;
      pg->startCoalescing();
      auto child = pg->allgather(outputs, inputs);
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
      status->waitAndThrow();
      assert(status->value().toInt() == (expectTimeout ? 1 : 0));
    });
    waiting.get_future().wait();
    // The owner must return before the test permits a pending GroupEnd to
    // succeed.
    assert(owner.wait_for(std::chrono::seconds(2)) ==
           std::future_status::ready);
    owner.get();
    holdGroupSubmission = false;
    assert(groupDepth == 0);
    if (expectTimeout) {
      assert(!storage.expired());
      try {
        pg->shutdown();
        assert(false);
      } catch (const std::exception &) {
        assert(!storage.expired());
      }
    } else {
      pg->shutdown();
      assert(storage.expired());
    }
  }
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
      child = pg->allgather(outputs, inputs);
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
      child = pg->_allgather_base(output, input);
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

// A fresh process runs the actual extension binding against the mock SDK.
extern "C" PyObject *PyInit__C();
void testPythonShutdown() {
  using namespace c10d;
  assert(PyImport_AppendInittab("_C", &PyInit__C) == 0);
  Py_Initialize();
  py::module_::import("torch");
  auto ext = py::module_::import("_C");
  auto pg = c10::make_intrusive<flagcxBackend>(c10::make_intrusive<HashStore>(),
                                               0, 1);
  std::vector<at::Tensor> inputs{tensor()};
  auto work = pg->allreduce(inputs);
  auto status = static_cast<flagcxWork *>(work.get())->getFutureResult();
  std::promise<void> entering;
  status->addCallback([&](c10::ivalue::Future &) { entering.set_value(); });
  auto wrappedWork = py::cast(work);
  auto pythonStatus = wrappedWork.attr("get_future_result")();
  auto callback =
      py::module_::import("builtins")
          .attr("eval")("lambda completed: completed.value()", py::dict());
  auto done = pythonStatus.attr("then")(callback);
  c10::intrusive_ptr<Backend> backend = pg;
  auto wrapped = py::cast(backend);
  // Exercise the installed Python entry and real native rollback even when
  // the error is raised on the Python side before the next c10d submit.
  py::dict scope;
  scope["extension"] = ext;
  scope["backend"] = wrapped;
  scope["abandoned_backend"] =
      py::cast(c10::intrusive_ptr<Backend>(c10::make_intrusive<flagcxBackend>(
          c10::make_intrusive<HashStore>(), 0, 1)));
  scope["source"] = py::cast(inputs[0]);
  scope["dest"] = py::cast(tensor());
  auto abandonedInput = tensor();
  auto abandonedStorage = abandonedInput.storage().getWeakStorageImpl();
  scope["abandoned_input"] = py::cast(abandonedInput);
  abandonedInput = at::Tensor();
  py::exec(R"PY(
import sys
from unittest.mock import Mock
import torch.distributed as dist
import os
import types
assert extension._torch_backend == os.environ["FLAGCX_TORCH_BACKEND"]
if extension._torch_backend == "flagos":
    # DeviceGuard and native export are supplied by the linked C++ fixture.
    sys.modules["torch_fl"] = types.ModuleType("torch_fl")
sys.modules["flagcx._C"] = extension
import flagcx
stream_info = extension._current_stream_info(source.device.index)
assert stream_info["device"] == str(source.device)
assert stream_info["is_default"] == (stream_info["stream_id"] == 0)
assert os.path.samefile(flagcx.__file__, os.environ["FLAGCX_TEST_PACKAGE"])
import torch
pg = dist.ProcessGroup(0, 1)
pg._register_backend(source.device, dist.ProcessGroup.BackendType.CUSTOM, backend)
from torch.distributed import _functional_collectives as funcol
if hasattr(funcol, "allow_inflight_collective_as_graph_input_ctx"):
    with funcol.allow_inflight_collective_as_graph_input_ctx():
        size = torch._C._distributed_c10d._get_work_registry_size
        before = size()
        explicit = dist.all_reduce(source, group=pg, async_op=True)
        assert size() == before + 1
        explicit.block_current_stream()
        assert size() == before + 1
        explicit.wait()
        assert size() == before
        dist.all_reduce(source, group=pg, async_op=False)
        waited = torch.ops._c10d_functional.wait_tensor(source)
        assert waited.data_ptr() == source.data_ptr() and size() == before
for operation in (dist.all_gather_into_tensor, dist.reduce_scatter_tensor):
    with dist._coalescing_manager(group=pg, device=source.device, async_ops=True) as manager:
        operation(dest, source, group=pg, async_op=True)
    assert len(manager.works) == 1
    assert manager.works[0].get_future().wait() == []
    manager.wait()
    with dist._coalescing_manager(group=pg, device=source.device):
        operation(dest, source, group=pg)
class BodyError(Exception):
    pass
abandoned = dist.ProcessGroup(0, 1)
abandoned._register_backend(source.device, dist.ProcessGroup.BackendType.CUSTOM, abandoned_backend)
try:
    with dist.distributed_c10d._coalescing_manager(group=abandoned, device=source.device):
        dist.all_gather([dest], abandoned_input, group=abandoned, async_op=True)
        raise BodyError("after native submission")
except BodyError as error:
    assert str(error) == "after native submission"
else:
    raise AssertionError("coalescing manager swallowed the user's exception")
assert abandoned not in dist.distributed_c10d._world.pg_coalesce_state
del abandoned_input, abandoned, abandoned_backend
with dist._coalescing_manager(group=pg, device=source.device, async_ops=True) as manager:
    try:
        with dist.distributed_c10d._coalescing_manager(group=pg, device=source.device):
            raise AssertionError("nested region should fail at entry")
    except RuntimeError:
        pass
    assert pg in dist.distributed_c10d._world.pg_coalesce_state
    dist.all_gather_into_tensor(dest, source, group=pg, async_op=True)
manager.wait()
del pg, manager
group = Mock()
group._get_backend.return_value = backend
group._start_coalescing.side_effect = lambda device: backend._start_coalescing()
operation = Mock(spec=dist.P2POp)
operation.group = group
operation.tensor = Mock()
operation.peer = operation.tag = 0
operation.op = Mock(side_effect=ValueError("bad peer"))
try:
    dist.batch_isend_irecv([operation])
except ValueError as exc:
    assert str(exc) == "bad peer"
else:
    raise AssertionError("batched P2P swallowed the exception")
group._start_coalescing.assert_called_once()
group._end_coalescing.assert_not_called()
if "group_peer" in __import__("inspect").signature(dist.P2POp).parameters:
    from unittest.mock import patch
    ranks = dist.distributed_c10d._world.pg_group_ranks
    with patch.dict(ranks, {group: {1: 0, 3: 1}}):
        send = dist.P2POp(dist.isend, source, group=group, group_peer=1, tag=7)
        recv = dist.P2POp(dist.irecv, dest, peer=3, group=group, tag=9)
    assert send.peer == recv.peer == 3 and send.group_peer == recv.group_peer == 1
    # Keep the actual P2POp canonicalization and observe its dispatch kwargs.
    with patch.object(dist, "isend") as isend, patch.object(dist, "irecv") as irecv:
        send.op, recv.op = isend, irecv
        group._end_coalescing.side_effect = lambda device: backend._end_coalescing()
        dist.batch_isend_irecv([send, recv])
        isend.assert_called_once_with(source, group=group, tag=7, group_dst=1)
        irecv.assert_called_once_with(dest, group=group, tag=9, group_src=1)

assert group not in dist.distributed_c10d._world.pg_coalesce_state
)PY",
           scope);
  assert(allGatherCalls == 4 && reduceScatterCalls == 2);
  pg->startCoalescing(); // the failed Python batch released the native region
  pg->abortCoalescing();
  assert(!abandonedStorage.expired() && commDestroys == 0);
  ready = true;
  assert(ext.attr("retry_pending_cleanup")().cast<int>() == flagcxSuccess);
  assert(abandonedStorage.expired() && commDestroys == 1);
  entering.get_future().wait(); // callback is waiting for the caller's GIL
  expectReleasedGil = true;
  scope.clear();
  backend.reset();
  pg.reset();
  wrapped = py::none(); // release the final Python holder while the callback
                        // needs the GIL
  py::module_::import("gc").attr("collect")();
  expectReleasedGil = false;
  assert(done.attr("wait")().cast<int>() == 0 && commDestroys == 2);
}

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

void testCallbackShutdown(const c10::intrusive_ptr<c10d::HashStore> &store) {
  using namespace c10d;
  enum class Close { Destructor, Concurrent, Callback, Retry };
  for (auto mode :
       {Close::Destructor, Close::Concurrent, Close::Callback, Close::Retry}) {
    const bool concurrent = mode == Close::Concurrent;
    ready = false;
    auto pg = c10::make_intrusive<flagcxBackend>(store, 0, 1);
    std::vector<at::Tensor> inputs{tensor()};
    auto work = pg->allreduce(inputs);
    auto status = static_cast<flagcxWork *>(work.get())->getFutureResult();
    const int destroys = commDestroys;
    std::promise<void> entered, proceed;
    auto gate = proceed.get_future();
    auto done = status->then(
        [&,
         owner = std::make_shared<decltype(pg)>(pg)](c10::ivalue::Future &f) {
          entered.set_value();
          gate.wait();
          if (mode != Close::Destructor) {
            (*owner)->shutdown();
            assert(commDestroys ==
                   destroys); // Our callback still owns the watchdog stack.
          }
          owner->reset(); // Last owner in the destructor-only case.
          return f.value();
        },
        c10::IntType::get());
    if (mode == Close::Retry)
      failDestroy = true;
    if (mode == Close::Destructor || mode == Close::Retry)
      pg.reset();
    work.reset();
    ready = true;
    entered.get_future().wait();
    proceed.set_value();
    if (concurrent)
      pg->shutdown();
    done->waitAndThrow();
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
    while ((commDestroys != destroys + 1 || copies != frees) &&
           std::chrono::steady_clock::now() < limit)
      std::this_thread::yield();
    assert(done->value().toInt() == 0 && commDestroys == destroys + 1);
    assert(copies == frees);
  }
}

// Exercise normal P2P first, then the same keys inside a multi-peer batch.
void testCommunicationKeys(bool aliasStreams) {
  using namespace c10d;
  ready = false;
  auto pg = c10::make_intrusive<flagcxBackend>(c10::make_intrusive<HashStore>(),
                                               0, 3);
  std::vector<at::Tensor> values{tensor()};
  std::vector<EventUse> trace;
  eventTrace = &trace;
  pg->send(values, 1, 0);
  auto peer1Native = lastSendStream;
  auto input1 = trace.at(0);
  auto peer1 = trace.at(1);
  assert(input1.record && input1.stream == currentStream);
  assert(!peer1.record && peer1.event == input1.event);
  trace.clear();
  pg->recv(values, 1, 0);
  assert(lastRecvStream == peer1Native && trace.at(0).event == input1.event);

  // The mock pool cycles through four streams. Exercise pool wraparound
  // while both communicator entries are live.
  if (aliasStreams)
    poolIndex += 3;
  trace.clear();
  pg->recv(values, 2, 0);
  auto peer2Native = lastRecvStream;
  auto peer2 = trace.at(1);
  assert(!peer2.record && peer2.event != input1.event);
  assert((peer2.stream == peer1.stream) == aliasStreams);
  assert((peer2Native == peer1Native) == aliasStreams);

  auto before = initCalls.load();
  pg->startCoalescing();
  pg->recv(values, 2, 0);
  pg->send(values, 1, 0);
  trace.clear();
  auto batch = pg->endCoalescing();
  assert(initCalls == before && lastSendStream == peer1Native &&
         lastRecvStream == peer2Native);
  if (!aliasStreams) {
    assert(trace.at(0).record && trace[0].stream == peer2.stream);
    assert(!trace.at(1).record && trace[1].event == trace[0].event &&
           trace[1].stream == peer1.stream);
  }
  for (size_t i = aliasStreams ? 0 : 2; i < trace.size(); ++i)
    assert(trace[i].record && trace[i].stream == peer1.stream);
  assert(trace.size() >= (aliasStreams ? 2 : 4)); // Work and Future fences
  auto workEvent = trace[trace.size() - 2].event;
  auto futureEvent = trace.back().event;
  trace.clear();
  batch->wait();
  assert(!trace.at(0).record && trace[0].event == workEvent &&
         trace[0].stream == currentStream);
  trace.clear();
  batch->getFuture()->wait();
  assert(!trace.at(0).record && trace[0].event == futureEvent &&
         trace[0].stream == currentStream);
  ready = true;
  eventTrace = nullptr;

  pg->allreduce(values);
  assert(lastAllreduceStream != peer1Native &&
         lastAllreduceStream != peer2Native);
  pg->shutdown();
}

int main(int argc, char **argv) {
  using namespace c10d;
  applicationThread = true;
  callerThread = std::this_thread::get_id();
  if (argc > 1 && std::string(argv[1]) == "--python-shutdown") {
    testPythonShutdown();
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
    // Unsupported vendor and FlagOS builds must reject a null handle before
    // touching the SDK, including when the current stream is the default.
    flagcxDeviceHandle_t handle{};
    assert(flagcxDeviceHandleInit(&handle) == flagcxSuccess);
    auto context = std::make_shared<flagcxDeviceContext>(handle);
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
    assert(child->getFuture() && syncChild->getFuture() &&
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
  auto work = pg->allreduce(xs);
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
    hetero->startCoalescing();
    hetero->send(xs, 0, 0);
    hetero->recv(xs, 0, 0);
    auto heteroP2P = hetero->endCoalescing();
    assert(lastSendStream == worldStream && lastRecvStream == worldStream);
    assert(groupDepth == 0 && heteroP2P);
    hetero->shutdown();
    heteroWork.reset();
    heteroP2P.reset();
    hetero.reset();
    unsetenv("FLAGCX_USE_HETERO_COMM");
    homogeneous = true;
  }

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

  testSubmittedChildWait(store);
  testChildWaitDuringGroupEnd(store);
  testAbortedCollective(store, GroupExit::ExplicitAbort);
  testAbortedCollective(store, GroupExit::ThreadExit);
  testAbortedCollective(store, GroupExit::InvalidChild);
  testAbortedCollective(store, GroupExit::InvalidReduceScatter);
  testAbortedCollective(store, GroupExit::InvalidListReduceScatter);
  testShutdownOpenCollective(store);
  testLateTimeout(store);
  testSharedWatchdog(store);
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
  testCoalescingOwnerAndPrefix(store);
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
    sendFenceReady = completed;
    assert(fence->wait() && storage.expired() == completed);
    callerOnlyFenceQueries = false;
    ready = true;
    barrierPg->shutdown();
    assert(storage.expired());
  }
  testReadyWithBusyCore(store);
  testCleanupRetryOrder();
  testLateTimeoutDrain(store, false);
  testLateTimeoutDrain(store, true);
  testDeadlineAndQuarantine(store);
  testFailedGroupedBarrier(store);
  testFailedNativeChild(store);
  testFailedShutdownFence(store, GroupExit::Shutdown);
  testFailedShutdownFence(store, GroupExit::ExplicitAbort);
  testFailedShutdownFence(store, GroupExit::ThreadExit);
  testFailedShutdownFence(store, GroupExit::InvalidChild);
  testGroupedWaitDeadline(store);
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
  log("submit");
  return flagcxSuccess;
}
extern "C" flagcxResult_t flagcxScatter(const void *sendbuff, void *recvbuff,
                                        size_t count, flagcxDataType_t datatype,
                                        int root, flagcxComm_t comm,
                                        flagcxStream_t stream) {
  log("submit");
  return flagcxSuccess;
}
extern "C" flagcxResult_t flagcxBroadcast(const void *sendbuff, void *recvbuff,
                                          size_t count,
                                          flagcxDataType_t datatype, int root,
                                          flagcxComm_t comm,
                                          flagcxStream_t stream) {
  log("submit");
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
               reinterpret_cast<void *>(
                   static_cast<uintptr_t>(4096 + marker.stream)));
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
  log("submit");
  return flagcxSuccess;
}
extern "C" flagcxResult_t flagcxAllGather(const void *sendbuff, void *recvbuff,
                                          size_t sendcount,
                                          flagcxDataType_t datatype,
                                          flagcxComm_t comm,
                                          flagcxStream_t stream) {
  ++allGatherCalls;
  log("submit");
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
  return flagcxSuccess;
}
