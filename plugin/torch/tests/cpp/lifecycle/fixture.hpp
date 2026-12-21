#pragma once

#include "../vendor_sdk/current_handle.hpp"
#include "backend_flagcx.hpp"
#include "group_runner.h"
#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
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
  int creationOrder = 0;
  bool hasProxy = false;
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
thread_local int pendingPeerCountdown = 0;
std::atomic<bool> failGroupEnd{false}, failEventRecord{false};
bool failAllReduce = false;
std::atomic<bool> defaultPool{false};
std::atomic<bool> callerOnlyFenceQueries{false}, sendFenceReady{false};
thread_local bool recordingSend = false;
thread_local const void *lastRegisteredAllocation = nullptr;
thread_local std::set<const void *> *observedUses = nullptr;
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
thread_local int groupDepth = 0, groupDevice = -1;
thread_local std::vector<int> *destroyTrace = nullptr;
thread_local bool hostClose = false;
thread_local bool transportTimeout = false;
thread_local bool detachTransport = false;
thread_local bool failHostRecv = false;
thread_local std::vector<uint64_t> hostDeadlines;
thread_local bool failNextQuery = false;
thread_local int closeAttempts = 0, closePending = 0, closeFailures = 0;
bool modelScatter = false;
const void *unevenSource = nullptr;
void *unevenCopyStream = nullptr;
struct gatherProbe {
  const at::Tensor &input;
  flagcxDataType_t datatype;
  void *staging = nullptr;
  size_t bytes = 0;
  bool layoutMatches = false;
  c10::StreamId fillStream = -1;
  bool failStaging = false;
};
thread_local gatherProbe *activeGather = nullptr;
void *scatterOutput = nullptr;
int scatterOutputCopies = 0, scatterBroadcastIndex = 0;
std::vector<std::function<void()>> groupedTransfers;
// Model a one-rank CCL that only sees raw, consecutive elements.
void *layoutOutput = nullptr;
void transferLayout(const void *send, void *recv, size_t count) {
  if (!layoutOutput)
    return;
  assert(count == 6);
  auto transfer = [=] { std::memcpy(recv, send, count * sizeof(float)); };
  if (groupDepth)
    groupedTransfers.push_back(transfer);
  else
    transfer();
}
std::mutex logMutex;
std::vector<std::string> logEntries;
thread_local int currentDevice = 0;
thread_local int nativeDeviceBindings = 0;
thread_local int expectedPollDevice = -1, deviceBindings = 0;
thread_local bool deviceUnavailable = false, failHandleFreeOnce = false;
thread_local bool throwStreamFree = false, throwHandleFree = false;
thread_local int unavailableSelections = 0;
thread_local c10::StreamId currentStream = 17;
thread_local int recordsUntilFailure = 0;
thread_local std::function<void()> onStreamExchange;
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
    ++deviceBindings;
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
    if (onStreamExchange)
      onStreamExchange();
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
    TORCH_CHECK(!std::exchange(failNextQuery, false), "event query failed");
    assert(expectedPollDevice < 0 || currentDevice == expectedPollDevice);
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
    if (observedUses)
      observedUses->insert(data.get());
    log("use:" + std::to_string(s.id()));
  }
};
#if defined(FLAGCX_TORCH_BACKEND_FLAGOS) || defined(USE_SUNRISE_ADAPTOR) ||    \
    defined(USE_MUSA_ADAPTOR)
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
  if (activeGather && activeGather->failStaging && sizes.size() > 1)
    TORCH_CHECK(false, "injected AllGather staging OOM");
  auto result = fakeTensor(sizes, dtype.value_or(at::kFloat), device.value());
  if (activeGather && sizes.size() > 1) {
    auto &probe = *activeGather;
    probe.staging = result.data_ptr();
    probe.bytes = result.storage().nbytes();
    probe.layoutMatches = result.is_contiguous() && sizes[0] == 2 &&
                          sizes.slice(1).equals(probe.input.sizes()) &&
                          result.scalar_type() == probe.input.scalar_type();
  }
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
  if (unevenSource)
    assert(!at::GradMode::is_enabled());
  if (unevenSource && src.data_ptr() == unevenSource)
    unevenCopyStream = testCurrentHandle(src.device());
  assert(groupDepth == 0 || (unevenSource && src.data_ptr() == unevenSource) ||
         (layoutOutput && dst.data_ptr() != layoutOutput) ||
         (scatterOutput != nullptr && dst.data_ptr() != scatterOutput));
  if (dst.data_ptr() == scatterOutput)
    ++scatterOutputCopies;
  log("copy");
  if (!dst.is_contiguous() || !src.is_contiguous()) {
    auto cpuView = [](const at::Tensor &t) {
      return at::from_blob(t.data_ptr(), t.sizes(), t.strides(),
                           t.scalar_type());
    };
    cpuView(dst).copy_(cpuView(src));
  } else {
    std::memcpy(dst.data_ptr(), src.data_ptr(), dst.nbytes());
  }
  return dst;
}
at::Tensor &fakeFill(at::Tensor &value, const at::Scalar &scalar) {
  assert(value.scalar_type() == at::kFloat);
  if (activeGather && value.numel() == 1 && scalar.toFloat() == 1) {
    activeGather->fillStream = currentStream;
    log("gather-fill");
  }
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
#if defined(FLAGCX_TORCH_BACKEND_FLAGOS) || defined(USE_SUNRISE_ADAPTOR) ||    \
    defined(USE_MUSA_ADAPTOR)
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
  return testNativeHandle(s);
}
void flagcxTorchRuntime::flush(c10::Device) {
  if (modelSoftwareQueue)
    queuedEvents.erase(currentStream);
}
#endif
} // namespace c10d

static thread_local flagcxGroupWait *groupWait = nullptr;
static uint64_t mockClockNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
flagcxGroupWait *flagcxGroupWaitGet() { return groupWait; }
flagcxGroupWait *flagcxGroupWaitBegin(flagcxGroupWait *wait,
                                      uint64_t budgetNs) {
  *wait = {};
  const auto now = mockClockNs();
  wait->deadlineNs = budgetNs > UINT64_MAX - now ? UINT64_MAX : now + budgetNs;
  return std::exchange(groupWait, wait);
}
void flagcxGroupWaitEnd(flagcxGroupWait *previous) { groupWait = previous; }
bool flagcxGroupIsOpen() { return groupDepth != 0; }
bool useHomoComm(flagcxComm_t comm) { return homogeneous && !comm->hasProxy; }
bool useHostComm() { return hostClose; }
bool useHeteroComm() { return false; }

extern "C" {
flagcxResult_t flagcxDeviceHandleInit(flagcxDeviceHandle_t *out) {
  *out = new std::remove_pointer_t<flagcxDeviceHandle_t>{};
  (*out)->getDevice = [](int *d) {
    *d = currentDevice;
    return flagcxSuccess;
  };
  (*out)->setDevice = [](int d) {
    ++nativeDeviceBindings;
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
    if (std::exchange(throwStreamFree, false))
      throw std::bad_alloc();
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
  if (std::exchange(throwHandleFree, false))
    throw std::bad_alloc();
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
  *c = new flagcxComm{rank, size};
  (*c)->creationOrder = ++initCalls;
  return flagcxSuccess;
}
flagcxResult_t flagcxCommDestroy(flagcxComm_t c) {
  if (expectReleasedGil)
    assert(!PyGILState_Check());
  if (groupDepth)
    return flagcxInvalidUsage;
  if (failDestroy)
    return flagcxRemoteError;
  if (destroyTrace)
    destroyTrace->push_back(c->creationOrder);
  ++commDestroys;
  delete c;
  return flagcxSuccess;
}
flagcxResult_t flagcxCommDestroyStep(flagcxComm_t c,
                                     flagcxCloseStepInfo *step) {
  *step = {};
  return flagcxCommDestroy(c);
}
flagcxResult_t flagcxCommGetAsyncError(flagcxComm_t comm, flagcxResult_t *e) {
  assert(expectedPollDevice < 0 || currentDevice == expectedPollDevice);
  ++comm->healthQueries;
  if (!comm->supportsHealthQuery &&
      (!comm->hasProxy || nativeError.load() == flagcxSuccess))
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
  if (!groupDepth)
    groupDevice = currentDevice;
  ++groupDepth;
  log("groupStart");
  return flagcxSuccess;
}
flagcxResult_t flagcxGroupEnd(flagcxComm_t comm) {
  assert(currentDevice == groupDevice);
  if (hostClose) {
    ++closeAttempts;
    assert(groupDepth == 1);
    auto *scope = flagcxGroupWaitGet();
    assert(scope);
    hostDeadlines.push_back(scope->deadlineNs);
    if (std::exchange(detachTransport, false)) {
      scope->timedOut = std::exchange(transportTimeout, false);
      scope->groupDetached = true;
      groupedTransfers.clear();
      --groupDepth;
      return flagcxRemoteError;
    }
    if (std::exchange(transportTimeout, false)) {
      scope->timedOut = true;
      return flagcxRemoteError;
    }
    if (closePending > 0) {
      --closePending;
      return flagcxInProgress;
    }
    if (closeFailures > 0) {
      --closeFailures;
      return flagcxRemoteError;
    }
  }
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
  if (nextGroupInProgress.exchange(false) ||
      (pendingPeerCountdown > 0 && --pendingPeerCountdown == 0)) {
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

c10::intrusive_ptr<c10d::Backend>
backendWithTimeout(const c10::intrusive_ptr<c10d::HashStore> &store,
                   int milliseconds, int size = 1) {
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
  c10d::DistributedBackendOptions opts{};
  opts.store = store;
  opts.group_rank = 0;
  opts.group_size = size;
  opts.timeout = std::chrono::milliseconds(milliseconds);
  return c10d::flagcxBackend::createFlagcxBackend(opts, nullptr);
#else
  return c10d::flagcxBackend::createFlagcxBackend(
      store, 0, size, std::chrono::milliseconds(milliseconds));
#endif
}

// Direct backend tests that inspect a synchronous child's status need the
// same Work contract as c10d's graph-input registry.
struct GraphInputScope {
  const bool previous = c10d::allow_inflight_collective_as_graph_input();
  GraphInputScope() {
    c10d::set_allow_inflight_collective_as_graph_input(true);
  }
  ~GraphInputScope() {
    c10d::set_allow_inflight_collective_as_graph_input(previous);
  }
};
