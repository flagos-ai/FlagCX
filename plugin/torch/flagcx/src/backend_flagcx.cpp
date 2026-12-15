/*************************************************************************
 * Copyright (c) 2025 by MetaX Integrated Circuits (Shanghai) Co., Ltd.
   All Rights Reserved.
 * Copyright (c) 2025 by DU. All Rights Reserved.
 ************************************************************************/
#include "backend_flagcx.hpp"
#include "utils_flagcx.hpp"
#include <algorithm>
#include <c10/util/ScopeExit.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <mutex>
#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
#include <nlohmann/json.hpp>
#endif
#include <optional>
#include <sstream>
#include <stdexcept>

namespace c10d {
namespace {
thread_local const void *currentWatchdog = nullptr;

// A final Python or C++ owner may be dropped inside a status callback. Its
// join helper can retire native resources, but Tensor deleters belong on an
// application thread. The next caller entry (or explicit retry) drains them.
struct CallerShelves {
  using List = std::list<std::shared_ptr<flagcxTensorShelf>>;
  static CallerShelves &instance() {
    static auto *queue = new CallerShelves;
    return *queue;
  }
  void release(List &ready, bool background) {
    if (ready.empty() && (background || !hasPending.load()))
      return;
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (background) {
        pending.splice(pending.end(), ready);
        hasPending = true;
        return;
      }
      ready.splice(ready.end(), pending);
      hasPending = false;
    }
    for (auto &shelf : ready)
      shelf->unstash();
  }
  void drain() {
    List ready;
    release(ready, currentWatchdog != nullptr);
  }
  std::mutex mutex;
  List pending;
  std::atomic<bool> hasPending{false};
};

bool heteroP2pRequested() {
  const char *useHeteroComm = std::getenv("FLAGCX_USE_HETERO_COMM");
  if (useHeteroComm != nullptr && std::stoi(useHeteroComm) == 1) {
    return true;
  }

  const char *clusterSplitInfo = std::getenv("FLAGCX_CLUSTER_SPLIT_LIST");
  if (clusterSplitInfo == nullptr) {
    return false;
  }

  std::stringstream ss(clusterSplitInfo);
  std::string token;
  int totalClusters = 0;
  try {
    while (std::getline(ss, token, ',')) {
      totalClusters += std::stoi(token);
    }
  } catch (const std::exception &) {
    // Let FlagCX core report the malformed split configuration. Avoid
    // constructing a pair communicator from a configuration intended for the
    // process-group communicator.
    return true;
  }
  return totalClusters > 1;
}

// FlagCX op mapping
const std::map<ReduceOp::RedOpType, flagcxRedOp_t> flagcxOp = {
    {ReduceOp::MIN, flagcxMin}, {ReduceOp::MAX, flagcxMax},
    {ReduceOp::SUM, flagcxSum}, {ReduceOp::PRODUCT, flagcxProd},
    {ReduceOp::AVG, flagcxAvg},
};

// Helper function that gets the FlagCX reduction operation
flagcxRedOp_t getFlagcxReduceOp(const ReduceOp &reduceOp, at::Tensor &input,
                                const flagcxDataType_t &dataType) {
  try {
    if (input.scalar_type() == at::kBool) {
      if (reduceOp == ReduceOp::SUM) {
        // For bool tensors, map sum to max, which both represent a bitwise or.
        // This is to prevent overflow issues with sum, since we use uint8 to
        // represent a bool (see ncclDataType mapping).
        return flagcxMax;
      }
      if (reduceOp == ReduceOp::AVG) {
        C10_THROW_ERROR(TypeError,
                        "Cannot use ReduceOp.AVG with boolean inputs");
      }
    }
    return flagcxOp.at(reduceOp);
  } catch (const std::out_of_range &) {
    switch (reduceOp) {
      case ReduceOp::AVG:
        C10_THROW_ERROR(ValueError, "Cannot use ReduceOp.AVG with FlagCX");
        break;
      case ReduceOp::BAND:
        C10_THROW_ERROR(ValueError, "Cannot use ReduceOp.BAND with FlagCX");
        break;
      case ReduceOp::BOR:
        C10_THROW_ERROR(ValueError, "Cannot use ReduceOp.BOR with FlagCX");
        break;
      case ReduceOp::BXOR:
        C10_THROW_ERROR(ValueError, "Cannot use ReduceOp.BXOR with FlagCX");
        break;
      default:
        C10_THROW_ERROR(ValueError, "Unhandled ReduceOp");
        break;
    }
  }
}

// FlagCX type typing
std::map<at::ScalarType, flagcxDataType_t> flagcxDataType = {
    {at::kChar, flagcxInt8},
    {at::kByte, flagcxUint8},
    {at::kFloat, flagcxFloat},
    {at::kDouble, flagcxDouble},
    {at::kInt, flagcxInt32},
    {at::kLong, flagcxInt64},
    {at::kHalf, flagcxHalf},
    {at::kBool, flagcxUint8},
    {at::kFloat8_e5m2, flagcxUint8},
    {at::kFloat8_e4m3fn, flagcxUint8},
    /*
    {at::kFloat8_e4m3fnuz, flagcxUint8},
    {at::kFloat8_e5m2fnuz, flagcxUint8},
    */
    {at::kBFloat16, flagcxBfloat16},
};

// Helper function that gets the data type and issues error if not supported
flagcxDataType_t getFlagcxDataType(at::ScalarType type) {
  auto it = flagcxDataType.find(type);
  TORCH_CHECK_WITH(
      TypeError, it != flagcxDataType.end(),
      "Input tensor data type is not supported for FlagCX process group: ",
      type);
  return it->second;
}

bool check_same_size(const std::vector<at::Tensor> &inputTensors) {
  for (const auto &inputTensor : inputTensors) {
    if (!inputTensors[0].is_same_size(inputTensor)) {
      return false;
    }
  }
  return true;
}

at::Tensor newLikeFlatOnStream(std::vector<at::Tensor> &tensors,
                               flagcxStream_t stream, int deviceId) {
  flagcxStreamGuard guard(stream, deviceId);
  return newLikeFlat(tensors);
}
void copyTensorOnStream(at::Tensor dst, const at::Tensor &src,
                        flagcxStream_t stream, flagcxDeviceHandle_t,
                        int deviceId) {
  TORCH_CHECK(dst.numel() == src.numel() &&
                  dst.scalar_type() == src.scalar_type(),
              "FlagCX tensor copy shape/type mismatch");
  flagcxStreamGuard guard(stream, deviceId);
  auto torchStream = flagcxStreamSlot::lookup(stream)->torchStream();
  flagcxTorchRuntime::record(src.storage().data_ptr(), torchStream);
  flagcxTorchRuntime::record(dst.storage().data_ptr(), torchStream);
  dst.copy_(src, true);
  flagcxTorchRuntime::flush(torchStream.device());
}

void check_device(at::Device first, at::Device second) {
  TORCH_CHECK(
      first.type() == flagcxTorchRuntime::deviceType() && first == second,
      "FlagCX tensors must use the same device of the selected Torch backend");
}

int64_t check_gpu_tensors_same_device(const std::vector<at::Tensor> &tensors) {
  if (tensors.empty()) {
    C10_THROW_ERROR(ValueError, "Tensor list must be nonempty");
  }

  const auto &first = tensors.front();
  check_device(first.device(), first.device());

  int64_t totalNumel = 0;
  for (const auto &t : tensors) {
    if (t.is_sparse()) {
      C10_THROW_ERROR(ValueError, "Tensors must be dense");
    }
    if (t.scalar_type() != first.scalar_type()) {
      C10_THROW_ERROR(TypeError, "Tensors must have identical type");
    }
    if (!t.is_non_overlapping_and_dense()) {
      C10_THROW_ERROR(ValueError, "Tensors must be non-overlapping and dense");
    }
    // If we're in this function, the user called a _coalesced collective
    // on a set of tensors with potentially different sizes and strides.
    // Therefore, we don't check for matching sizes and strides,
    // but we do double-check tensors are on the same device.
    TORCH_CHECK_WITH(ValueError, t.device() == first.device(),
                     "Expected list of tensors on the same device");
    totalNumel += t.numel();
  }
  return totalNumel;
}
#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
std::string commOpToString(flagcxCommOp_t commOp) {
  switch (commOp) {
    case flagcxCommOpSend:
      return "send";
    case flagcxCommOpRecv:
      return "recv";
    case flagcxCommOpBroadcast:
      return "broadcast";
    case flagcxCommOpGather:
      return "gather";
    case flagcxCommOpScatter:
      return "scatter";
    case flagcxCommOpReduce:
      return "reduce";
    case flagcxCommOpAllReduce:
      return "allreduce";
    case flagcxCommOpAllGather:
      return "allgather";
    case flagcxCommOpReduceScatter:
      return "reducescatter";
    case flagcxCommOpAlltoAll:
      return "alltoall";
    case flagcxCommOpAlltoAllv:
      return "alltoallv";
    default:
      return "noop";
  }
}

size_t getDataSize(flagcxDataType_t dtype, size_t count) {
  return getFlagcxDataTypeSize(dtype) * count;
}

void recordFlagcxTuneObject(const flagcxBackend::TuneObjectKey &key,
                            int tuneGroupIdx) {
  using nlohmann::json;

  // Read env var ONCE — throw if missing or empty.
  static const std::string tuneFilePath = []() -> std::string {
    const char *base = std::getenv("FLAGCX_TUNE_FILE");
    if (!base || !*base) {
      throw std::runtime_error(
          "Environment variable FLAGCX_TUNE_FILE is not set or empty. "
          "TuneObject recording requires this file path.");
    }
    std::string path(base);
    // create a file for each process
    path += ".pid" + std::to_string(::getpid());
    return std::string(path);
  }();

  static std::mutex mtx;
  std::lock_guard<std::mutex> lock(mtx);

  json root;

  // Load existing JSON file if present.
  std::ifstream in(tuneFilePath);
  if (in.good()) {
    try {
      in >> root;
    } catch (...) {
      // If the file exists but is corrupted, reset to empty object.
      root = json::object();
    }
  }

  const std::string groupKey = std::to_string(tuneGroupIdx);
  // Ensure group object exists.
  if (!root.contains(groupKey) || !root[groupKey].is_object()) {
    root[groupKey] = json::object();
  }

  // Ensure "tune_objects" is an array.
  if (!root[groupKey].contains("tune_objects") ||
      !root[groupKey]["tune_objects"].is_array()) {
    root[groupKey]["tune_objects"] = json::array();
  }

  // add new record
  root[groupKey]["tune_objects"].push_back({
      {"commOp", key.commOp},
      {"nBytes", key.nBytes},
  });

  // Write back to file.
  std::ofstream out(tuneFilePath, std::ios::trunc);
  if (!out.good()) {
    throw std::runtime_error("Failed to write tune object JSON file at: " +
                             tuneFilePath);
  }
  out << root.dump(2) << '\n';
}
#endif

} // namespace

namespace {
thread_local flagcxBackend *nativeGroupOwner = nullptr;

template <class Options>
bool asyncCollective(const Options &opts) {
#ifdef FLAGCX_TORCH_MODERN_WORK_API
  return opts.asyncOp;
#else
  // These older Python wrappers require a Work even on synchronous calls.
  return true;
#endif
}

class FlagcxSubmissionTimeout : public c10::Error {
  using c10::Error::Error;
};

flagcxResult_t
awaitFlagcxSubmission(flagcxResult_t result, flagcxComm_t comm,
                      std::chrono::steady_clock::time_point deadline) {
  while (result == flagcxInProgress) {
    if (std::chrono::steady_clock::now() >= deadline)
      throw FlagcxSubmissionTimeout({__func__, __FILE__, __LINE__},
                                    "FlagCX group submission timed out");
    flagcxResult_t status = flagcxInProgress;
    {
      std::unique_lock<std::recursive_mutex> core(flagcxTorchCoreMutex(),
                                                  std::try_to_lock);
      if (core)
        result = flagcxCommGetAsyncError(comm, &status);
    }
    if (result == flagcxSuccess)
      result = status;
    if (result == flagcxInProgress)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return result;
}
enum class CommHealth { Ready, Pending, Deferred };
CommHealth
queryFlagcxHealth(const std::shared_ptr<flagcxExecutionState> &state,
                  const std::shared_ptr<flagcxWorkCompletion> &lifetime) {
  if (state->healthQueriesExhausted)
    return CommHealth::Ready;
  std::unique_lock<std::recursive_mutex> core(flagcxTorchCoreMutex(),
                                              std::try_to_lock);
  if (!core || lifetime->retired)
    return CommHealth::Deferred;
  auto health = CommHealth::Ready;
  for (auto it = state->healthComms.begin(); it != state->healthComms.end();) {
    flagcxResult_t asyncError = flagcxSuccess;
    auto result = flagcxCommGetAsyncError(*it, &asyncError);
    if (result == flagcxNotSupported) {
      it = state->healthComms.erase(it);
      TORCH_WARN_ONCE(
          "This native CCL does not support asynchronous error "
          "queries; FlagCX can check completion events and deadlines only");
      continue;
    }
    ++it;
    if (result == flagcxInProgress ||
        (result == flagcxSuccess && asyncError == flagcxInProgress)) {
      health = CommHealth::Pending;
      continue;
    }
    C10D_FLAGCX_CHECK(result, std::nullopt);
    C10D_FLAGCX_CHECK(asyncError, std::nullopt);
  }
  if (state->healthComms.empty())
    state->healthQueriesExhausted = true;
  return health;
}
void pollFlagcxState(const std::shared_ptr<flagcxExecutionState> &state,
                     const std::shared_ptr<flagcxWorkCompletion> &lifetime,
                     std::chrono::steady_clock::time_point callerDeadline =
                         std::chrono::steady_clock::time_point::max()) {
  const auto observed = state->snapshot();
  if (observed.result != flagcxExecutionResult::Pending ||
      (!observed.deviceComplete && !state->submitted))
    return;
  try {
    bool predecessorPending = false;
    if (state->predecessor) {
      const auto prefix = state->predecessor->snapshot();
      predecessorPending = prefix.result == flagcxExecutionResult::Pending;
      if (!predecessorPending &&
          prefix.result != flagcxExecutionResult::Success) {
        state->finish(flagcxExecutionResult::Error, prefix.exception, true,
                      flagcxExecutionState::Fence::FailedPredecessor);
        return;
      }
    }
    if (observed.deviceComplete) {
      if (!predecessorPending)
        state->finish(flagcxExecutionResult::Success);
      return;
    }
    const bool fenceReady = observed.fenceReady || state->event->query();
    if (fenceReady && !observed.fenceReady)
      state->noteReadyFence();
    auto health = queryFlagcxHealth(state, lifetime);
    const bool canComplete = health == CommHealth::Ready && !predecessorPending;
    const bool healthDeferred =
        health == CommHealth::Deferred || predecessorPending;
    if (fenceReady && canComplete) {
      state->finish(flagcxExecutionResult::Success);
    } else if (!(healthDeferred && fenceReady) &&
               (state->timedOut() ||
                std::chrono::steady_clock::now() >= callerDeadline)) {
      state->finish(
          flagcxExecutionResult::Timeout,
          std::make_exception_ptr(std::runtime_error("FlagCX work timed out")),
          true,
          healthDeferred || canComplete
              ? flagcxExecutionState::Fence::RequirePending
              : flagcxExecutionState::Fence::Unspecified);
    }
  } catch (...) {
    state->finish(flagcxExecutionResult::Error, std::current_exception(), true);
  }
}
} // namespace

bool flagcxWork::isCompleted() {
  pollFlagcxState(state_, completion_);
  return state_->status() != flagcxExecutionResult::Pending;
}
bool flagcxWork::isSuccess() const {
  pollFlagcxState(state_, completion_);
  return state_->status() == flagcxExecutionResult::Success;
}
std::exception_ptr flagcxWork::exception() const {
  pollFlagcxState(state_, completion_);
  return state_->savedException();
}
void flagcxWork::ensureGroupedResultPublished() {
  if (!publicationFinished_.load(std::memory_order_acquire)) {
    submitPrefix_(FlagcxDeadline::max());
    TORCH_CHECK(publicationFinished_.load(std::memory_order_acquire),
                "FlagCX grouped result was never published");
  }
  if (publicationError_)
    std::rethrow_exception(publicationError_);
}
std::vector<at::Tensor> flagcxWork::result() {
  if (submitPrefix_)
    ensureGroupedResultPublished();
  state_->rethrow();
  return outputs_;
}
void flagcxWork::waitOnCurrentStream(FlagcxDeadline deadline) {
  // The fence is usable as soon as submission is published. A later PG
  // submission may hold its mutex for longer than this Work's wait budget.
  if (!state_->submitted && submitPrefix_)
    submitPrefix_(deadline);
  state_->rethrow();
  TORCH_CHECK(state_->submitted, "Cannot wait before endCoalescing");
  if (!state_->snapshot().deviceComplete)
    state_->event->block(state_->slot->device().index());
}
#ifdef FLAGCX_TORCH_MODERN_WORK_API
void flagcxWork::blockCurrentStream() { waitOnCurrentStream(); }
#endif
void flagcxWork::synchronize() { synchronizeUntil(FlagcxDeadline::max()); }
void flagcxWork::synchronizeUntil(FlagcxDeadline deadline) {
  waitOnCurrentStream(deadline);
  Work::synchronize(); // unregister this Work in the c10d graph-input context
}
bool flagcxWork::wait(std::chrono::milliseconds timeout) {
  const auto waitStarted = std::chrono::steady_clock::now();
  auto deadline = FlagcxDeadline::max();
  if (state_->timeout.count() > 0)
    deadline = state_->started + state_->timeout;
  if (timeout.count() > 0)
    deadline = std::min(deadline, waitStarted + timeout);
  synchronizeUntil(deadline);
  if (timeout.count() > 0 || isBarrierOp_ || blockingWait_) {
    while (!isCompleted()) {
      pollFlagcxState(state_, completion_, deadline);
      state_->rethrow();
      TORCH_CHECK(
          !(std::chrono::steady_clock::now() >= deadline &&
            state_->status() == flagcxExecutionResult::Pending),
          "FlagCX wait budget expired while checking communicator health");
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto outcome = state_->snapshot();
    if (!currentWatchdog && outcome.result == flagcxExecutionResult::Success &&
        outcome.deviceComplete && !outcome.completionUncertain) {
      state_->shelf->unstash();
      if (releaseBeforeBarrier_)
        releaseBeforeBarrier_();
    }
  } else {
    pollFlagcxState(state_, completion_);
  }
  state_->rethrow();
  return true;
}
c10::intrusive_ptr<c10::ivalue::Future> flagcxWork::getFuture() {
  if (submitPrefix_) {
    ensureGroupedResultPublished();
    state_->rethrow();
  }
  TORCH_CHECK(future_, "Future is available only after the batch is submitted");
  return future_;
}

// If necessary, pass store/rank/size to the ctor and exchange connection
// information here
#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
flagcxBackend::flagcxBackend(const c10::intrusive_ptr<::c10d::Store> &store,
                             int rank, int size,
                             c10::intrusive_ptr<Options> options)
    : Backend(rank, size), store_(store),
      options_(options == nullptr ? Options::create() : std::move(options)) {
  deviceId_ = 0;
  status_ = 0;
  activeGroupCounter_ = 0;
  try {
    deviceContext_ = std::make_shared<flagcxDeviceContext>(nullptr);
    auto initResult = flagcxTorchCoreCall(
        [&] { return flagcxDeviceHandleInit(&deviceContext_->handle); });
    devHandle_ = deviceContext_->handle;
    C10D_FLAGCX_CHECK(initResult, std::nullopt);
    C10D_FLAGCX_CHECK(devHandle_->getDeviceCount(&nDevs_), std::nullopt);
    usePairComm_ = !heteroP2pRequested();
    if (!usePairComm_) {
      // A heterogeneous communicator is initialized collectively. Do it while
      // every process-group rank is constructing the backend instead of lazily
      // from send/recv, where only the two P2P peers may participate.
      initComm();
    }
  } catch (...) {
    try {
      shutdown();
    } catch (...) {
      retainFailedShutdown();
    }
    throw;
  }
}
#else
flagcxBackend::flagcxBackend(const c10::intrusive_ptr<::c10d::Store> &store,
                             int rank, int size)
    : Backend(rank, size), store_(store) {
  deviceId_ = 0;
  status_ = 0;
  activeGroupCounter_ = 0;
  try {
    deviceContext_ = std::make_shared<flagcxDeviceContext>(nullptr);
    auto initResult = flagcxTorchCoreCall(
        [&] { return flagcxDeviceHandleInit(&deviceContext_->handle); });
    devHandle_ = deviceContext_->handle;
    C10D_FLAGCX_CHECK(initResult, std::nullopt);
    C10D_FLAGCX_CHECK(devHandle_->getDeviceCount(&nDevs_), std::nullopt);
    usePairComm_ = !heteroP2pRequested();
    if (!usePairComm_) {
      // See the extended-API constructor above. The caller must bind its local
      // accelerator before creating the process group.
      initComm();
    }
  } catch (...) {
    try {
      shutdown();
    } catch (...) {
      retainFailedShutdown();
    }
    throw;
  }
}
#endif

struct flagcxBackend::ShutdownState {
  std::shared_ptr<flagcxWorkCompletion> completion;
  std::shared_ptr<flagcxDeviceContext> context;
  int deviceId = 0;
  flagcxDeviceHandle_t handle = nullptr;
  flagcxComm_t comm = nullptr;
  flagcxPairComms pairs;
  std::unordered_map<uint64_t, std::shared_ptr<flagcxStreamSlot>> streams;
  std::unordered_map<int, std::unique_ptr<flagcxEvent>> events;
  std::list<inflightTensorBatch> batches;
  std::mutex drainMutex;
  std::chrono::milliseconds timeout{};
  std::shared_ptr<WatchdogState> watchdog;
  std::thread thread;

  flagcxResult_t releaseAndNotify(bool background = false) {
    if (currentWatchdog == watchdog.get())
      return flagcxInProgress; // A cleanup retry may itself run in a callback.
    std::vector<std::shared_ptr<flagcxExecutionState>> completed;
    CallerShelves::List ready;
    auto releaseShelves = c10::make_scope_exit([&] {
      CallerShelves::instance().release(ready, background || currentWatchdog);
    });
    flagcxResult_t result;
    {
      std::lock_guard<std::mutex> drain(drainMutex);
      if (thread.joinable()) {
        std::unique_lock<std::mutex> lock(watchdog->mutex);
        if (!watchdog->cv.wait_for(lock, timeout,
                                   [&] { return watchdog->exited; }))
          return flagcxInProgress;
        lock.unlock();
        thread.join();
      }
      // Only the watchdog erases these entries; transfer them after join.
      batches.splice(batches.end(), watchdog->batches);
      ready.splice(ready.end(), watchdog->shelves);
      result = release(ready);
      for (auto &batch : batches)
        if (batch.state->snapshot().deviceComplete)
          completed.push_back(batch.state);
      if (result == flagcxSuccess)
        batches.clear();
    }
    // In-flight and watchdog batches can arrive in different lists. Publish
    // drained prefixes in submission order, after releasing the lifetime gate.
    std::sort(completed.begin(), completed.end(),
              [](const auto &a, const auto &b) {
                return a->shelf->sequence < b->shelf->sequence;
              });
    for (auto &state : completed)
      pollFlagcxState(state, completion);
    return result;
  }
  flagcxResult_t release(CallerShelves::List &ready) {
    // No background thread is running now. Work's native communicator queries
    // share this lifetime gate; waiting on Torch events never takes it.
    if (!handle)
      return flagcxSuccess;
    // Device discovery can fail after handle init, before any device is usable.
    c10::OptionalDeviceGuard operationDeviceGuard;
    if (comm || !pairs.empty() || !streams.empty() || !events.empty() ||
        !batches.empty())
      operationDeviceGuard.reset_device(
          c10::Device(flagcxTorchRuntime::deviceType(), deviceId));
    for (auto &batch : batches) {
      auto state = batch.state;
      auto observed = state->snapshot();
      if (!state->submitted)
        return flagcxInvalidUsage;
      if (observed.completionUncertain) {
        if (!observed.canVerifyDrain)
          return flagcxInvalidUsage;
        try {
          if (!state->event->query() ||
              queryFlagcxHealth(state, completion) != CommHealth::Ready)
            return flagcxInProgress;
        } catch (...) {
          state->disallowLateDrain();
          throw;
        }
        if (!state->recordDrained(/*verifiedFence=*/true))
          return flagcxInvalidUsage;
      }
      // Entries outside the watchdog can have a recorded fence when launching
      // the thread failed. Their original deadline still bounds cleanup.
      while (!state->snapshot().deviceComplete) {
        if (state->event->query()) {
          if (!state->recordDrained())
            return flagcxInvalidUsage;
          break;
        }
        if (state->timedOut())
          return flagcxInProgress;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      ready.push_back(state->shelf);
    }
    // Every submitted plugin access has a fence. Other users may keep
    // submitting to the Torch pool stream after our final fence.
    auto deadline = std::chrono::steady_clock::now() + timeout;
    std::unique_lock<std::recursive_mutex> core(flagcxTorchCoreMutex(),
                                                std::defer_lock);
    while (!core.try_lock()) {
      if (std::chrono::steady_clock::now() >= deadline)
        return flagcxInProgress;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    completion->retired = true;
    while (!pairs.empty()) {
      auto result = flagcxTorchCoreCall(
          [&] { return flagcxCommDestroy(pairs.begin()->second); });
      if (result != flagcxSuccess)
        return result;
      pairs.erase(pairs.begin());
    }
    if (comm) {
      auto result =
          flagcxTorchCoreCall([&] { return flagcxCommDestroy(comm); });
      if (result != flagcxSuccess)
        return result;
      comm = nullptr;
    }
    events.clear();
    // Works/events may still hold slots; their context leases keep SDK code
    // alive until the last wrapper has been streamFree'd.
    streams.clear();
    handle = nullptr;
    context.reset();
    return flagcxSuccess;
  }
};

std::shared_ptr<flagcxBackend::ShutdownState>
flagcxBackend::makeShutdownState() {
  return std::make_shared<ShutdownState>();
}

void flagcxBackend::shutdown() {
  const bool onWatchdog = currentWatchdog == watchdog_.get();
  auto state = shutdownState_;
  std::exception_ptr groupError;
  {
    // Protect the handoff from submissions and other closers. Never join or
    // run exposed status callbacks under this mutex.
    std::lock_guard closing(submissionMutex_);
    if (shutdownStarted_) {
      if (onWatchdog)
        return;
    } else {
      checkCoalescingOwner();
      shutdownStarted_ = true;
      state->watchdog = watchdog_;
      state->completion = workCompletion_;
      state->timeout = timeout_;
      if (coalescingActive_) {
        if (batchKind_ == BatchKind::Collective && !workCompletion_->unsafe) {
          // Finish accepted operations and post-copies on the owner thread.
          // endCoalescing also publishes the outstanding children's Futures.
          try {
            endCoalescing();
          } catch (...) {
            groupError = std::current_exception();
          }
        } else {
          resetCoalescing();
        }
      }
      workCompletion_->unsafe = true;
      {
        std::lock_guard<std::mutex> lock(watchdog_->mutex);
        watchdog_->stop = true;
      }
      watchdog_->cv.notify_all();
      state->thread = std::move(watchdogThread_);
      state->batches.splice(state->batches.end(), inflightTensorBatches_);
      state->deviceId = deviceId_;
      state->handle = devHandle_;
      state->context = std::move(deviceContext_);
      state->comm = comm_;
      state->pairs.swap(pairComms_);
      state->streams.swap(flagcxStreams_);
      state->events.swap(flagcxEvents_);

      devHandle_ = nullptr;
      comm_ = nullptr;
      status_ = 0;
    }
  }
  if (onWatchdog) {
    // Only a callback initiating shutdown needs a separate joiner. The thread
    // and every resource it touches have already moved out of the backend.
    auto cleanup = [state] { return state->releaseAndNotify(); };
    try {
      std::thread([state, cleanup] {
        try {
          if (state->releaseAndNotify(true) == flagcxSuccess)
            return;
        } catch (...) {
        }
        flagcxPendingBackendCleanup::instance().retainBackend(cleanup);
      }).detach();
    } catch (...) {
      flagcxPendingBackendCleanup::instance().retainBackend(cleanup);
    }
    if (groupError)
      std::rethrow_exception(groupError);
    return;
  }
  auto result = state->releaseAndNotify();
  if (groupError)
    std::rethrow_exception(groupError);
  TORCH_CHECK(result == flagcxSuccess,
              "FlagCX shutdown could not drain resources (",
              static_cast<int>(result), ")");
}

void flagcxBackend::retainFailedShutdown() {
  auto state = shutdownState_;
  if (state != nullptr)
    flagcxPendingBackendCleanup::instance().retainBackend(
        [state] { return state->releaseAndNotify(); });
}

flagcxBackend::~flagcxBackend() {
  // Both the extended pybind type and the base Backend holder can own the
  // last reference. Python completion callbacks may run while shutdown joins.
  std::optional<py::gil_scoped_release> release;
  if (Py_IsInitialized() && PyGILState_Check())
    release.emplace();
  try {
    shutdown();
  } catch (...) {
    // Preserve every remaining handle and dependency when the framework drops
    // its backend. Retrying stays on the caller's thread.
    retainFailedShutdown();
    try {
      TORCH_WARN("FlagCX shutdown incomplete; retry via retry_pending_cleanup "
                 "with the same ranks");
    } catch (...) {
    }
  }
}

flagcxStream_t flagcxBackend::getStreamByIndex(int streamId) {
  checkSubmissionHealthy();
  auto device = c10::Device(flagcxTorchRuntime::deviceType(), deviceId_);
  uint64_t key = (static_cast<uint64_t>(deviceId_) << 32) |
                 static_cast<uint32_t>(streamId);
  auto it = flagcxStreams_.find(key);
  if (it == flagcxStreams_.end()) {
    auto stream = flagcxTorchRuntime::pool(device);
    auto native = flagcxTorchRuntime::nativeHandle(stream);
    it = flagcxStreams_
             .emplace(key,
                      flagcxStreamSlot::create(stream, native, deviceContext_))
             .first;
  }
  return it->second->wrapped();
}
void flagcxBackend::closePrefix(FlagcxDeadline deadline) {
  auto prefix = endCoalescingUntil(deadline);
  startCoalescing();
  lastPrefix_ = std::move(prefix);
}

std::shared_ptr<flagcxStreamSlot>
flagcxBackend::selectCollectiveStream(at::Device device, bool async) {
  auto caller = flagcxTorchRuntime::current(device);
  TORCH_CHECK(caller.device() == device,
              "Torch current stream belongs to a different device");
  auto slot = async ? flagcxStreamSlot::lookup(getStreamByIndex(0)) : nullptr;
  auto selected = slot ? slot->torchStream() : caller;
  if (collectiveBatch_) {
    auto previous = (*collectiveBatch_)->state->slot;
    if (previous->torchStream() == selected)
      return previous;
    closePrefix();
    initComm(device);
  }
  if (!slot)
    slot = flagcxStreamSlot::create(
        caller, flagcxTorchRuntime::nativeHandle(caller), deviceContext_, true);
  if (lastPrefix_) {
    auto previous = static_cast<flagcxWork *>(lastPrefix_.get())->state_;
    previous->rethrow();
    if (previous->slot->torchStream() != selected)
      previous->event->block(slot->wrapped(), device.index());
  }
  return slot;
}

c10::intrusive_ptr<Work>
flagcxBackend::collectiveResult(const c10::intrusive_ptr<flagcxWork> &work,
                                const std::vector<at::Tensor> &outputs,
                                bool async) {
  bool returnWork = async;
#ifdef FLAGCX_TORCH_MODERN_WORK_API
  returnWork |= c10d::allow_inflight_collective_as_graph_input();
#endif
  if (returnWork || coalescingActive_)
    publishWorkFuture(work, outputs);
  if (coalescingActive_) {
#ifdef FLAGCX_TORCH_MODERN_WORK_API
    return work;
#else
    return work->submitPrefix_ ? work : nullptr;
#endif
  }
  if (!async && work->isBarrierOp_)
    work->wait();
  return returnWork ? work : nullptr;
}
std::unique_ptr<flagcxEvent> &flagcxBackend::getEventByIndex(int index) {
  auto &event = flagcxEvents_[index];
  if (!event)
    event = std::make_unique<flagcxEvent>();
  return event;
}

void flagcxBackend::bindDevice(at::Device dev) {
  TORCH_CHECK(dev.type() == flagcxTorchRuntime::deviceType() &&
                  dev.index() >= 0,
              "FlagCX requires a tensor on the selected Torch device backend");
  TORCH_CHECK(!boundDevice_ || *boundDevice_ == dev,
              "A FlagCX process group supports one device");
  if (!boundDevice_)
    boundDevice_ = dev;
  deviceId_ = dev.index();
  C10D_FLAGCX_CHECK(devHandle_->setDevice(deviceId_), std::nullopt);
}

void flagcxBackend::initComm(at::Device dev) {
  checkCoalescingOwner();
  checkSubmissionHealthy();
  bindDevice(dev);
  TORCH_CHECK(batchKind_ != BatchKind::PairP2P &&
                  batchKind_ != BatchKind::HeteroP2P,
              "Cannot mix collective and P2P in one FlagCX coalescing region");
  if (status_ == 0) {
    deviceId_ = dev.index();
    C10D_FLAGCX_CHECK(devHandle_->setDevice(deviceId_), std::nullopt);
    // Get the unique id
    flagcxUniqueId uniqueId;
    if (rank_ == 0) {
      C10D_FLAGCX_CHECK(flagcxGetUniqueId(&uniqueId), std::nullopt);
      auto vec = std::vector<uint8_t>(reinterpret_cast<uint8_t *>(&uniqueId),
                                      reinterpret_cast<uint8_t *>(&uniqueId) +
                                          sizeof(flagcxUniqueId));
      store_->set("flagcx/unique_id", std::string(vec.begin(), vec.end()));
    } else {
      try {
        auto vec = store_->get("flagcx/unique_id");
        TORCH_CHECK_WITH(DistBackendError, vec.size() == sizeof(flagcxUniqueId),
                         "Invalide size for flagcxUniqueId");
        std::memcpy((uint8_t *)&uniqueId, vec.data(), sizeof(flagcxUniqueId));
      } catch (const std::exception &e) {
        throw std::runtime_error(
            "Failed to retrieve the unique id from the store: " +
            std::string(e.what()));
      } catch (...) {
        throw std::runtime_error("Unknown exception during the retrieving of "
                                 "unique id from the store");
      }
    }
    // Initialize the communicator
    C10D_FLAGCX_CHECK(flagcxCommInitRank(&comm_, size_, &uniqueId, rank_),
                      std::nullopt);
    status_ = 1;
  } else {
    if (dev.is_cuda() || dev.is_privateuseone()) {
      if (deviceId_ != dev.index()) {
        throw std::runtime_error(
            "flagcx communicator was initialized with different device");
      }
    }
  }
  if (coalescingActive_ && batchKind_ == BatchKind::None) {
    batchKind_ = BatchKind::Collective;
    int isHomo = 0;
    C10D_FLAGCX_CHECK(flagcxIsHomoComm(comm_, &isHomo), std::nullopt);
    // Heterogeneous DAG/C2C runners reject collectives inside native groups.
    // They still share the same logical batch/fence, with individual submits.
    if (isHomo && usePairComm_) {
      C10D_FLAGCX_CHECK(flagcxGroupStart(comm_), std::nullopt);
      nativeGroupOwner = this;
      collectiveGroupOpen_ = true;
      ++activeGroupCounter_;
    }
  }
}

void flagcxBackend::initComm() {
  initComm(boundDevice_.value_or(flagcxTorchRuntime::currentDevice()));
}

flagcxComm_t flagcxBackend::getOrCreatePairComm(int peer) {
  checkSubmissionHealthy();
  std::string key;
  int numRanks;
  int p2pRank;

  if (peer == rank_) {
    // Self-send/recv: dedicated 1-rank comm
    key = "self:" + std::to_string(rank_);
    numRanks = 1;
    p2pRank = 0;
  } else {
    const int low = std::min(rank_, peer);
    const int high = std::max(rank_, peer);
    key = std::to_string(low) + ":" + std::to_string(high);
    numRanks = 2;
    p2pRank = (rank_ < peer) ? 0 : 1;
  }

  const auto pairKey =
      std::make_pair(std::min(rank_, peer), std::max(rank_, peer));
  if (auto it = pairComms_.find(pairKey); it != pairComms_.end()) {
    return it->second;
  }

  flagcxUniqueId uniqueId{};
  C10D_FLAGCX_CHECK(flagcxGetUniqueId(&uniqueId), std::nullopt);

  if (numRanks == 2) {
    // Exchange uniqueId via store_: lower rank (p2pRank 0) generates and
    // publishes; higher rank (p2pRank 1) reads.
    const std::string storeKey = "flagcx/p2p/" + key + "/uniqueId";
    if (p2pRank == 0) {
      auto vec = std::vector<uint8_t>(reinterpret_cast<uint8_t *>(&uniqueId),
                                      reinterpret_cast<uint8_t *>(&uniqueId) +
                                          sizeof(flagcxUniqueId));
      store_->set(storeKey, std::string(vec.begin(), vec.end()));
    } else {
      auto vec = store_->get(storeKey);
      TORCH_CHECK_WITH(DistBackendError, vec.size() == sizeof(flagcxUniqueId),
                       "Invalid size for flagcxUniqueId on p2p key '", key,
                       "'");
      std::memcpy(reinterpret_cast<uint8_t *>(&uniqueId), vec.data(),
                  sizeof(flagcxUniqueId));
    }
  }
  // numRanks == 1 (self-comm): no store exchange needed, single participant.

  // Reserve the owner slot before InitRank can return a partial cleanup owner.
  auto slot = pairComms_.emplace(pairKey, nullptr).first;
  auto result = flagcxTorchCoreCall([&] {
    return flagcxCommInitRank(&slot->second, numRanks, &uniqueId, p2pRank);
  });
  flagcxComm_t pairComm = slot->second;
  if (pairComm == nullptr) {
    pairComms_.erase(slot);
    if (result == flagcxSuccess)
      result = flagcxInternalError;
  }
  if (result != flagcxSuccess)
    workCompletion_->unsafe = true;
  C10D_FLAGCX_CHECK(result, std::nullopt);
  return pairComm;
}

void flagcxBackend::syncStream(at::Device device, flagcxStream_t stream) {
  if (flagcxTorchRuntime::current(device) ==
      flagcxStreamSlot::lookup(stream)->torchStream()) {
    flagcxTorchRuntime::flush(device);
    return;
  }
  auto &event = getEventByIndex(0);
  event->record(device.index());
  event->block(stream, device.index());
}

void flagcxBackend::groupEnd(bool waitForSubmission,
                             FlagcxDeadline callerDeadline) {
  TORCH_CHECK(activeGroupCounter_ > 0, "FlagCX groupEnd without groupStart");
  auto clearGroup =
      c10::make_scope_exit([&]() noexcept { --activeGroupCounter_; });
  flagcxResult_t result;
  try {
    result = flagcxTorchCoreCall([&] { return flagcxGroupEnd(comm_); });
  } catch (...) {
    workCompletion_->unsafe = true;
    throw;
  }
  auto deadline = std::chrono::steady_clock::now() + timeout_;
  if (collectiveBatch_)
    deadline = (*collectiveBatch_)->state->started + timeout_;
  else if (heteroCoalesce_.batch)
    deadline = (*heteroCoalesce_.batch)->state->started + timeout_;
  if (waitForSubmission) {
    try {
      result = awaitFlagcxSubmission(result, comm_,
                                     std::min(deadline, callerDeadline));
    } catch (const FlagcxSubmissionTimeout &) {
      workCompletion_->unsafe = true;
      if (collectiveBatch_)
        (*collectiveBatch_)
            ->state->finish(flagcxExecutionResult::Timeout,
                            std::current_exception(), true);
      throw;
    }
  }
  if (result != flagcxSuccess)
    workCompletion_->unsafe = true;
  C10D_FLAGCX_CHECK(result, std::nullopt);
}

void flagcxBackend::abortPairCoalescing() noexcept {
  if (!pairCoalesce_.active) {
    return;
  }
  // Pair operations are deferred until endCoalescing(), so a send/recv failure
  // before that point has not submitted any of these callbacks.
  pairCoalesce_.pendingOps.clear();
  pairCoalesce_.deviceId = -1;
  pairCoalesce_.active = false;
  if (batchKind_ == BatchKind::PairP2P)
    batchKind_ = BatchKind::None;
}

void flagcxBackend::abortHeteroCoalescing() noexcept {
  if (!heteroCoalesce_.active) {
    return;
  }
  if (heteroCoalesce_.groupOpen) {
    // Even a send/recv validation failure must close the FlagCX group. Earlier
    // operations may already have been queued inside it.
    auto result = flagcxInternalError;
    try {
      result = flagcxTorchCoreCall([&] { return flagcxGroupEnd(comm_); });
    } catch (...) {
      // Preserve the exception that triggered this cleanup.
    }
    --activeGroupCounter_;
    heteroCoalesce_.groupOpen = false;
    if (result != flagcxSuccess) {
      workCompletion_->unsafe = true;
    }
  }
  if (heteroCoalesce_.batch) {
    finishTensorBatchOnError(*heteroCoalesce_.batch,
                             heteroCoalesce_.mayHaveSubmitted);
    heteroCoalesce_.batch.reset();
  }
  heteroCoalesce_.active = false;
  heteroCoalesce_.mayHaveSubmitted = false;
  heteroCoalesce_.deviceId = -1;
  if (batchKind_ == BatchKind::HeteroP2P)
    batchKind_ = BatchKind::None;
}

void flagcxBackend::checkSubmissionHealthy() {
  TORCH_CHECK(
      !nativeGroupOwner || nativeGroupOwner == this,
      "Another FlagCX backend owns an open native group on this thread");

  TORCH_CHECK(
      !shutdownStarted_ && devHandle_ != nullptr,
      "This FlagCX backend has been shut down; it cannot submit more work");
  TORCH_CHECK(!workCompletion_->unsafe,
              "A previous FlagCX batch failed after submission; this "
              "backend cannot safely submit more work");
  releaseCompletedShelves();
}

void flagcxBackend::releaseCompletedShelves() {
  if (currentWatchdog)
    return;
  CallerShelves::List ready;
  {
    std::lock_guard<std::mutex> lock(watchdog_->mutex);
    ready.splice(ready.end(), watchdog_->shelves);
  }
  CallerShelves::instance().release(ready, false);
}
void flagcxBackend::WatchdogState::releaseBeforeBarrier(
    uint64_t sequence, const std::shared_ptr<flagcxWorkCompletion> &lifetime) {
  CallerShelves::List ready;
  std::vector<std::shared_ptr<flagcxExecutionState>> earlier;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (stop)
      return; // Shutdown owns the remaining queues.
    for (auto it = shelves.begin(); it != shelves.end();) {
      auto entry = it++;
      if ((*entry)->sequence < sequence)
        ready.splice(ready.end(), shelves, entry);
    }
    for (const auto &batch : batches)
      if (batch.state->shelf->sequence < sequence)
        earlier.push_back(batch.state);
  }
  for (const auto &shelf : ready)
    shelf->unstash();
  for (const auto &state : earlier) {
    // P2P may run on another stream. Check its own fence and health once.
    pollFlagcxState(state, lifetime);
    if (state->snapshot().result == flagcxExecutionResult::Success)
      state->shelf->unstash();
  }
}

void flagcxBackend::WatchdogState::run(
    std::shared_ptr<flagcxWorkCompletion> lifetime) noexcept {
  currentWatchdog = this;
  std::unique_lock<std::mutex> lock(mutex);
  for (;;) {
    bool pending = false;
    for (auto it = batches.begin(); it != batches.end();) {
      auto state = it->state;
      lock.unlock();
      pollFlagcxState(state, lifetime);
      lock.lock();
      const auto observed = state->snapshot();
      if (observed.completionUncertain) {
        lifetime->unsafe = true;
        ++it;
      } else if (observed.deviceComplete) {
        // Keep the shelf alive until the caller thread drains this queue.
        try {
          shelves.push_back(state->shelf);
        } catch (...) {
          // Retain the entry if queue allocation fails. Shutdown can still
          // drain this known-complete state on the caller thread.
          lifetime->unsafe = true;
          ++it;
          continue;
        }
        it = batches.erase(it);
      } else {
        pending = true;
        ++it;
      }
    }
    if (stop && !pending)
      break;
    if (pending) {
      cv.wait_for(lock, std::chrono::milliseconds(10));
    } else {
      // We alone remove batches until shutdown joins us. Any entries left
      // here are retained for cleanup; only a new submission needs polling.
      const auto retained = batches.size();
      cv.wait(lock, [&] { return stop || batches.size() != retained; });
    }
  }
  exited = true;
  cv.notify_all();
}
flagcxBackend::inflightTensorIter
flagcxBackend::prepareTensorBatch(int deviceId, flagcxStream_t stream) {
  checkSubmissionHealthy();
  if (batchKind_ == BatchKind::Collective && collectiveBatch_)
    return *collectiveBatch_;
  auto state = std::make_shared<flagcxExecutionState>(
      flagcxStreamSlot::lookup(stream), nextBatchSequence_++);
  state->submissionGate = std::shared_ptr<std::atomic<bool>>(
      workCompletion_, &workCompletion_->unsafe);
  state->timeout = timeout_;
  if (lastPrefix_) {
    state->predecessor = static_cast<flagcxWork *>(lastPrefix_.get())->state_;
    state->isBarrier = state->predecessor->isBarrier;
  }
  if (comm_)
    state->healthComms.push_back(comm_);
  std::lock_guard<std::mutex> lock(watchdog_->mutex);
  auto batch =
      inflightTensorBatches_.insert(inflightTensorBatches_.end(), {state});
  if (batchKind_ == BatchKind::Collective)
    collectiveBatch_ = batch;
  return batch;
}
c10::intrusive_ptr<flagcxWork>
flagcxBackend::makeWork(OpType type, inflightTensorIter batch) {
  auto state = batch->state;
  auto work = c10::make_intrusive<flagcxWork>(type, state, workCompletion_);
  state->isBarrier |= type == OpType::BARRIER;
  work->isBarrierOp_ = state->isBarrier;
  if (work->isBarrierOp_) {
    work->releaseBeforeBarrier_ =
        [watchdog = std::weak_ptr<WatchdogState>(watchdog_),
         sequence = state->shelf->sequence, lifetime = workCompletion_] {
          if (auto owner = watchdog.lock())
            owner->releaseBeforeBarrier(sequence, lifetime);
        };
  }
  return work;
}
void flagcxBackend::discardTensorBatch(inflightTensorIter batch) noexcept {
  if (collectiveBatch_ && *collectiveBatch_ == batch)
    collectiveBatch_.reset();
  if (heteroCoalesce_.batch && *heteroCoalesce_.batch == batch)
    heteroCoalesce_.batch.reset();
  batch->state->shelf->unstash();
  std::lock_guard<std::mutex> lock(watchdog_->mutex);
  inflightTensorBatches_.erase(batch);
}
void flagcxBackend::finishTensorBatch(inflightTensorIter batch, bool force) {
  if (batch->state->snapshot().completionUncertain) {
    batch->state->rethrow();
    TORCH_CHECK(false, "Cannot complete an uncertain FlagCX batch");
  }
  if (batchKind_ == BatchKind::Collective && !force)
    return;
  auto state = batch->state;
  try {
    state->event->record(state->slot->wrapped(), state->slot->device().index());
    state->submitted = true;
    std::lock_guard<std::mutex> lock(watchdog_->mutex);
    if (!watchdogThread_.joinable())
      watchdogThread_ =
          std::thread(&WatchdogState::run, watchdog_, workCompletion_);
    watchdog_->batches.splice(watchdog_->batches.end(), inflightTensorBatches_,
                              batch);
  } catch (...) {
    // A thread-launch failure after a successful event record still has a
    // usable drain proof. A failed record does not.
    workCompletion_->unsafe = true;
    state->finish(flagcxExecutionResult::Error, std::current_exception(),
                  !state->submitted.load());
    throw;
  }
  watchdog_->cv.notify_one();
}
void flagcxBackend::finishTensorBatchOnError(inflightTensorIter batch,
                                             bool mayHaveSubmitted) noexcept {
  if (!mayHaveSubmitted && !batch->state->submissionStarted) {
    discardTensorBatch(batch);
    return;
  }
  auto error = std::current_exception();
  try {
    if (!error)
      error = std::make_exception_ptr(
          std::runtime_error("FlagCX submission completion is uncertain"));
  } catch (...) {
    error = std::current_exception();
  }
  try {
    batch->state->finish(flagcxExecutionResult::Error, error, true);
  } catch (...) {
    // A cleanup path must retain owners even if allocating an exception fails.
  }
  workCompletion_->unsafe = true;
}
flagcxBackend::retainedTensorBatch::retainedTensorBatch(flagcxBackend &backend,
                                                        int deviceId,
                                                        flagcxStream_t stream)
    : backend_(backend), batch_(backend.prepareTensorBatch(deviceId, stream)) {}
flagcxBackend::retainedTensorBatch::~retainedTensorBatch() noexcept {
  if (!finished_)
    backend_.finishTensorBatchOnError(batch_, mayHaveSubmitted_);
}
void flagcxBackend::retainedTensorBatch::add(const at::Tensor &tensor) {
  batch_->state->shelf->stash(tensor);
  flagcxTorchRuntime::record(tensor.storage().data_ptr(),
                             batch_->state->slot->torchStream());
}
void flagcxBackend::retainedTensorBatch::add(
    const std::vector<at::Tensor> &tensors) {
  for (const auto &tensor : tensors)
    add(tensor);
}
void flagcxBackend::retainedTensorBatch::finish() {
  finished_ = true;
  backend_.finishTensorBatch(batch_);
}
void flagcxBackend::publishWorkFuture(
    const c10::intrusive_ptr<flagcxWork> &work,
    const std::vector<at::Tensor> &outputs) {
  if (coalescingActive_ && batchKind_ == BatchKind::Collective) {
#ifndef FLAGCX_TORCH_MODERN_WORK_API
    if (work->opType_ != OpType::ALLGATHER && work->opType_ != OpType::BARRIER)
      return;
#endif
    // Child results are published only after GroupEnd. Preserve the submitted
    // views just as the deferred post-copies do, even across a caller set_().
    work->outputs_ = outputs;
    GroupedChild child{work, {}};
    child.submittedViews.reserve(outputs.size());
    for (const auto &output : outputs)
      child.submittedViews.push_back(output.detach());
    auto weak = c10::weak_intrusive_ptr<flagcxBackend>(
        c10::intrusive_ptr<flagcxBackend>::unsafe_reclaim_from_nonowning(this));
    work->submitPrefix_ = [weak,
                           state = work->state_](FlagcxDeadline deadline) {
      auto pg = weak.lock();
      if (pg) {
        std::unique_lock lock(pg->submissionMutex_, std::defer_lock);
        if (deadline == FlagcxDeadline::max()) {
          lock.lock();
        } else if (!lock.try_lock_until(deadline)) {
          // The owner can still finish the group after this wait expires.
          state->rethrow();
          TORCH_CHECK(false,
                      "FlagCX wait timed out waiting for grouped submission");
        }
        if (!state->submitted) {
          state->rethrow();
          pg->checkCoalescingOwner();
          TORCH_CHECK(pg->collectiveBatch_ &&
                          (*pg->collectiveBatch_)->state == state,
                      "FlagCX coalescing region has closed");
          pg->closePrefix(deadline);
        }
      }
      state->rethrow();
      TORCH_CHECK(state->submitted, "FlagCX grouped Work was never submitted");
    };
    groupedChildren_.push_back(std::move(child));
    return;
  }
  auto state = work->state_;
  work->outputs_ = outputs;
  c10::StreamGuard guard(state->slot->torchStream());
  TORCH_CHECK(state->submitted,
              "Cannot publish a Future before final submission");
  std::vector<c10::ivalue::Future::WeakStorage> storages;
  if (outputs.empty() && !work->submitPrefix_)
    storages = state->shelf->weakStorages();
  for (const auto &tensor : outputs)
    storages.push_back(tensor.storage().getWeakStorageImpl());
  at::Tensor carrier;
  if (storages.empty()) {
    // Give an empty result a device event on the submission stream.
    carrier = at::empty(
        {1},
        at::TensorOptions().device(state->slot->device()).dtype(at::kByte));
    flagcxTorchRuntime::record(carrier.storage().data_ptr(),
                               state->slot->torchStream());
    storages.push_back(carrier.storage().getWeakStorageImpl());
  }
  work->future_ = c10::make_intrusive<c10::ivalue::Future>(
      c10::ListType::create(c10::TensorType::get()),
      std::vector<c10::Device>{state->slot->device()});
  flagcxTorchRuntime::flush(state->slot->device());
  work->future_->markCompleted(c10::IValue(outputs), std::move(storages));
  if (work->future_->hasError())
    work->future_->value();
}

// Keep an open native group on its owning thread through rollback, including
// when the caller drops the PG or exits the thread without ending the region.
struct FlagcxThreadRegions {
  std::unordered_map<flagcxBackend *, std::function<void()>> regions;
  ~FlagcxThreadRegions() {
    while (!regions.empty()) {
      auto entry = regions.extract(regions.begin());
      entry.mapped()();
    }
  }
};
static thread_local FlagcxThreadRegions threadRegions;

void flagcxBackend::checkCoalescingOwner() const {
  TORCH_CHECK(!coalescingActive_ ||
                  coalescingOwner_ == std::this_thread::get_id(),
              "FlagCX coalescing region belongs to another thread");
}
void flagcxBackend::resetCoalescing(bool fenceAcceptedPrefix) noexcept {
  abortPairCoalescing();
  abortHeteroCoalescing();
  abortCollectiveCoalescing(fenceAcceptedPrefix);
  if (nativeGroupOwner == this)
    nativeGroupOwner = nullptr;
  groupedChildren_.clear();
  lastPrefix_.reset();
  batchKind_ = BatchKind::None;
  coalescingActive_ = false;
  coalescingOwner_ = {};
  threadRegions.regions.erase(this);
}
void flagcxBackend::abortCoalescing() {
  std::lock_guard lock(submissionMutex_);
  checkCoalescingOwner();
  if (coalescingActive_)
    resetCoalescing(/*fenceAcceptedPrefix=*/true);
}
flagcxBackend::ChildGuard::ChildGuard(flagcxBackend &backend)
    : backend_(backend) {
  backend_.checkCoalescingOwner();
  try {
    backend_.checkSubmissionHealthy();
  } catch (...) {
    if (backend_.coalescingActive_)
      backend_.resetCoalescing();
    throw;
  }
}
flagcxBackend::ChildGuard::~ChildGuard() noexcept {
  if (backend_.coalescingActive_ && std::uncaught_exceptions() > exceptions_)
    backend_.resetCoalescing(/*fenceAcceptedPrefix=*/validating_);
}

void flagcxBackend::startCoalescing() {
  std::lock_guard submission(submissionMutex_);
  checkCoalescingOwner();
  checkSubmissionHealthy();
  TORCH_CHECK(!coalescingActive_, "Nested FlagCX coalescing is not supported");
  auto owner =
      c10::intrusive_ptr<flagcxBackend>::unsafe_reclaim_from_nonowning(this);
  threadRegions.regions.emplace(this, [owner] { owner->abortCoalescing(); });
  coalescingOwner_ = std::this_thread::get_id();
  coalescingActive_ = true;
  batchKind_ = BatchKind::None;
}
void flagcxBackend::beginP2PBatch(ChildGuard &child) {
  TORCH_CHECK(batchKind_ != BatchKind::Collective && !lastPrefix_,
              "Cannot mix collective and P2P in one FlagCX coalescing region");
  child.beginSubmission();
  if (!coalescingActive_ || batchKind_ != BatchKind::None)
    return;
  if (usePairComm_) {
    batchKind_ = BatchKind::PairP2P;
    pairCoalesce_.active = true;
    pairCoalesce_.deviceId = -1;
    pairCoalesce_.pendingOps.clear();
  } else {
    TORCH_CHECK(status_ == 1, "Heterogeneous communicator must be initialized");
    batchKind_ = BatchKind::HeteroP2P;
    C10D_FLAGCX_CHECK(flagcxGroupStart(comm_), std::nullopt);
    ++activeGroupCounter_;
    heteroCoalesce_.active = true;
    nativeGroupOwner = this;
    heteroCoalesce_.groupOpen = true;
    heteroCoalesce_.mayHaveSubmitted = false;
    heteroCoalesce_.deviceId = -1;
    heteroCoalesce_.batch.reset();
  }
}
void flagcxBackend::abortCollectiveCoalescing(
    bool fenceAcceptedPrefix) noexcept {
  if (collectiveGroupOpen_) {
    collectiveGroupOpen_ = false;
    try {
      // Verify a pending close only when every native submit returned.
      groupEnd(fenceAcceptedPrefix && !workCompletion_->unsafe);
    } catch (...) {
      workCompletion_->unsafe = true;
    }
  }
  if (collectiveBatch_) {
    auto batch = *collectiveBatch_;
    collectiveBatch_.reset();
    auto state = batch->state;
    if (fenceAcceptedPrefix && state->submissionStarted &&
        !workCompletion_->unsafe) {
      try {
        // All accepted submissions are now ordered on this stream.
        // Deferred result copies are abandoned. Fence only the accepted work.
        auto error = std::make_exception_ptr(
            std::runtime_error("FlagCX collective group was aborted"));
        state->event->record(state->slot->wrapped(),
                             state->slot->device().index());
        state->finish(flagcxExecutionResult::Error, error, true,
                      flagcxExecutionState::Fence::RecordedOnRollback);
      } catch (...) {
        finishTensorBatchOnError(batch, true);
      }
    } else {
      finishTensorBatchOnError(batch, false);
    }
  }
  collectivePostCopies_.clear();
}
void flagcxBackend::copyAfterCollective(at::Tensor dst, at::Tensor src,
                                        flagcxStream_t stream, int deviceId) {
  if (collectiveGroupOpen_) {
    // Preserve the submitted views even if the caller rebinds a TensorImpl.
    collectivePostCopies_.emplace_back(
        [this, dst = dst.detach(), src = src.detach(), stream, deviceId] {
          copyTensorOnStream(dst, src, stream, devHandle_, deviceId);
        });
  } else {
    copyTensorOnStream(dst, src, stream, devHandle_, deviceId);
  }
}
c10::intrusive_ptr<Work> flagcxBackend::endCoalescing() {
  return endCoalescingUntil(FlagcxDeadline::max());
}
c10::intrusive_ptr<Work>
flagcxBackend::endCoalescingUntil(FlagcxDeadline deadline) {
  std::lock_guard submission(submissionMutex_);
  checkCoalescingOwner();
  TORCH_CHECK(coalescingActive_, "endCoalescing without startCoalescing");
  auto cleanup = c10::make_scope_exit([&]() noexcept { resetCoalescing(); });
  if (batchKind_ == BatchKind::None)
    return lastPrefix_;
  if (batchKind_ == BatchKind::PairP2P && pairCoalesce_.pendingOps.empty())
    return nullptr;
  c10::OptionalDeviceGuard operationDeviceGuard(boundDevice_);
  auto stream = collectiveBatch_ ? (*collectiveBatch_)->state->slot->wrapped()
                                 : getStreamByIndex(0);
  c10::intrusive_ptr<flagcxWork> work;
  if (batchKind_ == BatchKind::Collective) {
    if (collectiveGroupOpen_) {
      collectiveGroupOpen_ = false;
      groupEnd(/*waitForSubmission=*/true, deadline);
    }
    for (auto &copy : collectivePostCopies_)
      copy();
    collectivePostCopies_.clear();
    if (!collectiveBatch_)
      return nullptr;
    auto batch = *collectiveBatch_;
    work = makeWork(OpType::COALESCED, batch);
    collectiveBatch_.reset();
    finishTensorBatch(batch, true);
  } else if (batchKind_ == BatchKind::PairP2P) {
    std::stable_sort(
        pairCoalesce_.pendingOps.begin(), pairCoalesce_.pendingOps.end(),
        [](const auto &a, const auto &b) { return a.peer < b.peer; });
    auto batch = prepareTensorBatch(deviceId_, stream);
    batch->state->healthComms.clear();
    bool submitted = false, finished = false;
    auto onError = c10::make_scope_exit([&]() noexcept {
      if (!finished)
        finishTensorBatchOnError(batch, submitted);
    });
    work = makeWork(OpType::COALESCED, batch);
    for (const auto &op : pairCoalesce_.pendingOps)
      batch->state->shelf->stash(op.buffer);
    for (size_t i = 0; i < pairCoalesce_.pendingOps.size();) {
      int peer = pairCoalesce_.pendingOps[i].peer;
      auto comm = getOrCreatePairComm(peer);
      batch->state->healthComms.push_back(comm);
      flagcxGroupGuard group(comm);
      submitted = true;
      do {
        pairCoalesce_.pendingOps[i++].submit();
      } while (i < pairCoalesce_.pendingOps.size() &&
               pairCoalesce_.pendingOps[i].peer == peer);
      auto submission = awaitFlagcxSubmission(group.close(), comm,
                                              batch->state->started + timeout_);
      C10D_FLAGCX_CHECK(submission, std::nullopt);
    }
    finished = true;
    finishTensorBatch(batch, true);
  } else {
    heteroCoalesce_.groupOpen = false;
    groupEnd();
    if (!heteroCoalesce_.batch)
      return nullptr;
    auto batch = *heteroCoalesce_.batch;
    work = makeWork(OpType::COALESCED, batch);
    heteroCoalesce_.batch.reset();
    finishTensorBatch(batch, true);
  }
  // All groups are closed before publication. Turn off deferred publication
  // while retaining the scope cleanup for exception paths.
  coalescingActive_ = false;
  try {
    publishWorkFuture(work, {});
    for (auto &[child, views] : groupedChildren_) {
      // Preserve Tensor identity (including autograd metadata) for ordinary
      // results. Use the saved view only if the caller changed the destination.
      for (const auto i : c10::irange(views.size())) {
        auto &output = child->outputs_[i];
        const auto &view = views[i];
        if (output.storage().unsafeGetStorageImpl() !=
                view.storage().unsafeGetStorageImpl() ||
            output.scalar_type() != view.scalar_type() ||
            output.storage_offset() != view.storage_offset() ||
            !output.sizes().equals(view.sizes()) ||
            !output.strides().equals(view.strides()) ||
            output.is_conj() != view.is_conj() ||
            output.is_neg() != view.is_neg())
          output = view;
      }
      publishWorkFuture(child, child->outputs_);
      child->publicationFinished_.store(true, std::memory_order_release);
    }
  } catch (...) {
    // Publication can fail after the device work was successfully submitted.
    // Preserve previously published children and the cause for every remaining
    // reader.
    const auto error = std::current_exception();
    for (auto &entry : groupedChildren_) {
      auto &child = entry.work;
      if (!child->publicationFinished_.load(std::memory_order_relaxed)) {
        child->publicationError_ = error;
        child->publicationFinished_.store(true, std::memory_order_release);
      }
    }
    throw;
  }
  return work;
}

template <typename Fn>
c10::intrusive_ptr<Work>
flagcxBackend::collectiveCoalesced(std::vector<at::Tensor> &inputs,
                                   std::vector<at::Tensor> &outputs, Fn fn,
                                   OpType opType, bool async) {
  // Currently, the API permits one scenario where inputs.size() and
  // outputs.size() are > 0.
  // 1. If the call was a _coalesced call, all inputs must be on the same
  // device.
  //    The group of flagcx calls applies the collective separately to each
  //    input, but the group as a whole should be efficient.
  auto device = inputs[0].device();
  c10::OptionalDeviceGuard operationDeviceGuard(device);
  initComm(device);

  auto slot = selectCollectiveStream(device, async);
  auto collectiveStream = slot->wrapped();
  syncStream(device, collectiveStream);
  retainedTensorBatch retained(*this, device.index(), collectiveStream);
  auto work = retained.makeWork(opType);
  retained.add(inputs);
  retained.add(outputs);

  {
    int isHomo = 0;
    C10D_FLAGCX_CHECK(flagcxIsHomoComm(comm_, &isHomo), std::nullopt);
    std::optional<flagcxGroupGuard> guard;
    if (isHomo && usePairComm_ && !coalescingActive_)
      guard.emplace(comm_);
    retained.markSubmitted();
    for (const auto i : c10::irange(inputs.size())) {
      C10D_FLAGCX_CHECK(fn(inputs[i], outputs[i], comm_, collectiveStream),
                        std::nullopt);
    }
    // Nested coalesced operations share the outer submission boundary.
    if (guard) {
      auto submission = awaitFlagcxSubmission(guard->close(), comm_,
                                              work->state_->started + timeout_);
      C10D_FLAGCX_CHECK(submission, std::nullopt);
    }
  }

  retained.finish();
  return collectiveResult(work, outputs, async);
}

c10::intrusive_ptr<Work>
flagcxBackend::allgather(std::vector<std::vector<at::Tensor>> &outputTensors,
                         std::vector<at::Tensor> &inputTensors,
                         const AllgatherOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto inputTensor = inputTensors.back();
  auto outputTensorsTmp = outputTensors.back();
  auto device = inputTensor.device();
  auto flagcxDataType = getFlagcxDataType(inputTensor.scalar_type());
  check_device(inputTensor.device(), outputTensorsTmp[0].device());
  region.beginSubmission();
  c10::OptionalDeviceGuard operationDeviceGuard(device);
  initComm(device);
  const bool async = asyncCollective(opts);
  auto slot = selectCollectiveStream(device, async);
  auto stream = slot->wrapped();
  syncStream(device, stream);
  retainedTensorBatch retained(*this, device.index(), stream);
  auto work = retained.makeWork(OpType::ALLGATHER);
  retained.add(inputTensor);
  retained.add(outputTensorsTmp);

  if (!check_same_size(outputTensorsTmp)) {
    // Implement allgather with different sizes using broadcast
    retained.markSubmitted();
    const auto num_reduces = outputTensorsTmp.size();
    for (const int64_t i : c10::irange(static_cast<int64_t>(num_reduces))) {
      auto &output = outputTensorsTmp[i];
      auto &input = (i == rank_) ? inputTensor : output;
      // Perform out-of-place broadcast from rank i
      C10D_FLAGCX_CHECK(flagcxBroadcast(input.data_ptr(), output.data_ptr(),
                                        input.numel(), flagcxDataType, i, comm_,
                                        stream),
                        std::nullopt);
    }
  } else {
    // Flatten a vector of tensors into a single, stacked tensor.
    at::Tensor outputFlattened =
        newLikeFlatOnStream(outputTensorsTmp, stream, device.index());
    retained.add(outputFlattened);
    retained.markSubmitted();

#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
    if (needRecording()) {
      recordTuneObject(flagcxCommOpAllGather, flagcxDataType,
                       inputTensor.numel());
    }

#endif
    // Perform the allgather operation
    C10D_FLAGCX_CHECK(
        flagcxAllGather(inputTensor.data_ptr(), outputFlattened.data_ptr(),
                        inputTensor.numel(), flagcxDataType, comm_, stream),
        std::nullopt);

    // Copy the flattened tensor back into a vector of tensors.
    {
      flagcxStreamGuard guard(stream, device.index());
      for (const auto j : c10::irange(outputTensorsTmp.size())) {
        copyAfterCollective(outputTensorsTmp[j], outputFlattened[j], stream,
                            device.index());
      }
    }
  }

  retained.finish();
  return collectiveResult(work, outputTensorsTmp, async);
}

c10::intrusive_ptr<Work>
flagcxBackend::_allgather_base(at::Tensor &outputTensor,
                               at::Tensor &inputTensor,
                               const AllgatherOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto flagcxDataType = getFlagcxDataType(inputTensor.scalar_type());
  check_device(inputTensor.device(), outputTensor.device());
  region.beginSubmission();
  c10::OptionalDeviceGuard operationDeviceGuard(inputTensor.device());
  initComm(inputTensor.device());
  const bool async = asyncCollective(opts);
  auto slot = selectCollectiveStream(inputTensor.device(), async);
  auto stream = slot->wrapped();
  syncStream(inputTensor.device(), stream);
  retainedTensorBatch retained(*this, inputTensor.device().index(), stream);
  auto work = retained.makeWork(OpType::_ALLGATHER_BASE);
  retained.add(inputTensor);
  retained.add(outputTensor);

#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpAllGather, flagcxDataType,
                     inputTensor.numel());
  }

#endif

  // Perform the allgather operation
  retained.markSubmitted();
  C10D_FLAGCX_CHECK(
      flagcxAllGather(inputTensor.data_ptr(), outputTensor.data_ptr(),
                      inputTensor.numel(), flagcxDataType, comm_, stream),
      std::nullopt);

  retained.finish();
  return collectiveResult(work, {outputTensor}, async);
}

c10::intrusive_ptr<Work>
flagcxBackend::allgather_into_tensor_coalesced(std::vector<at::Tensor> &outputs,
                                               std::vector<at::Tensor> &inputs,
                                               const AllgatherOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  // parameter validation
  check_gpu_tensors_same_device(inputs);

  auto flagcxDataType = getFlagcxDataType(inputs[0].scalar_type());
  region.beginSubmission();
  return collectiveCoalesced(
      inputs, outputs,
      [&](at::Tensor &input, at::Tensor &output, flagcxComm_t comm,
          flagcxStream_t stream) {
#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
        if (options_->enableTuner && !recordingEnded) {
          recordTuneObject(flagcxCommOpAllGather, flagcxDataType,
                           input.numel());
        }

#endif
        return flagcxAllGather(input.data_ptr(), output.data_ptr(),
                               input.numel(), flagcxDataType, comm, stream);
      },
      OpType::COALESCED, asyncCollective(opts));
}

c10::intrusive_ptr<Work>
flagcxBackend::allreduce(std::vector<at::Tensor> &tensors,
                         const AllreduceOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto &tensor = tensors.back();
  auto flagcxDataType = getFlagcxDataType(tensor.scalar_type());
  auto flagcxReduceOp =
      getFlagcxReduceOp(opts.reduceOp, tensor, flagcxDataType);
  region.beginSubmission();
  c10::OptionalDeviceGuard operationDeviceGuard(tensor.device());
  initComm(tensor.device());
  const bool async = asyncCollective(opts);
  auto slot = selectCollectiveStream(tensor.device(), async);
  auto stream = slot->wrapped();
  syncStream(tensor.device(), stream);
  retainedTensorBatch retained(*this, tensor.device().index(), stream);
  auto work = retained.makeWork(OpType::ALLREDUCE);
  retained.add(tensor);

#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpAllReduce, flagcxDataType, tensor.numel());
  }

#endif

  // Perform the allreduce operation
  retained.markSubmitted();
  C10D_FLAGCX_CHECK(flagcxAllReduce(tensor.data_ptr(), tensor.data_ptr(),
                                    tensor.numel(), flagcxDataType,
                                    flagcxReduceOp, comm_, stream),
                    std::nullopt);

  retained.finish();
  return collectiveResult(work, tensors, async);
}

c10::intrusive_ptr<Work>
flagcxBackend::allreduce_coalesced(std::vector<at::Tensor> &tensors,
                                   const AllreduceCoalescedOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  // parameter validation
  check_gpu_tensors_same_device(tensors);
  TORCH_CHECK(
      !isFloat8Type(tensors.back().scalar_type()),
      "Float8 dtypes are not currenlty supported for FlagCX reductions");

  auto flagcxDataType = getFlagcxDataType(tensors[0].scalar_type());
  auto flagcxReduceOp =
      getFlagcxReduceOp(opts.reduceOp, tensors[0], flagcxDataType);
  region.beginSubmission();
  return collectiveCoalesced(
      tensors, tensors,
      [&](at::Tensor &input, at::Tensor &output, flagcxComm_t comm,
          flagcxStream_t stream) {
#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
        if (needRecording()) {
          recordTuneObject(flagcxCommOpAllReduce, flagcxDataType,
                           input.numel());
        }

#endif
        return flagcxAllReduce(input.data_ptr(), output.data_ptr(),
                               input.numel(), flagcxDataType, flagcxReduceOp,
                               comm, stream);
      },
      OpType::COALESCED, asyncCollective(opts));
}

c10::intrusive_ptr<Work>
flagcxBackend::alltoall(std::vector<at::Tensor> &outputTensors,
                        std::vector<at::Tensor> &inputTensors,
                        const AllToAllOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  TORCH_CHECK(inputTensors.size() == outputTensors.size(),
              "Number of input and output tensors must be equal");
  TORCH_CHECK(check_same_size(inputTensors) && check_same_size(outputTensors),
              "All input and output tensors must be the same size");

  auto count = outputTensors[0].numel();
  auto device = outputTensors[0].device();
  auto flagcxDataType = getFlagcxDataType(outputTensors[0].scalar_type());
  for (const auto i : c10::irange(outputTensors.size())) {
    TORCH_CHECK(inputTensors[i].numel() == outputTensors[i].numel(),
                "Tensors must have the same number of elements");
    TORCH_CHECK(device == outputTensors[i].device() &&
                    device == inputTensors[i].device(),
                "Tensors must be on the same device");
    TORCH_CHECK(
        flagcxDataType == getFlagcxDataType(outputTensors[0].scalar_type()) &&
            flagcxDataType == getFlagcxDataType(inputTensors[0].scalar_type()),
        "Tensors must have the same data type");
  }
  region.beginSubmission();
  c10::OptionalDeviceGuard operationDeviceGuard(device);
  initComm(device);
  const bool async = asyncCollective(opts);
  auto slot = selectCollectiveStream(device, async);
  auto stream = slot->wrapped();

  syncStream(device, stream);
  retainedTensorBatch retained(*this, device.index(), stream);
  auto work = retained.makeWork(OpType::ALLTOALL);
  retained.add(inputTensors);
  retained.add(outputTensors);

  // Flatten a vector of tensors into a single, stacked tensor.
  at::Tensor inputFlattened =
      newLikeFlatOnStream(inputTensors, stream, device.index());
  at::Tensor outputFlattened =
      newLikeFlatOnStream(outputTensors, stream, device.index());
  retained.add(inputFlattened);
  retained.add(outputFlattened);
  retained.markSubmitted();

  // Copy the input tensors to the flattened tensor.
  {
    flagcxStreamGuard guard(stream, device.index());
    for (const auto j : c10::irange(inputTensors.size())) {
      copyTensorOnStream(inputFlattened[j], inputTensors[j], stream, devHandle_,
                         device.index());
    }
  }

#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpAlltoAll, flagcxDataType, count);
  }

#endif

  // Perform the alltoall operation
  C10D_FLAGCX_CHECK(flagcxAlltoAll(inputFlattened.data_ptr(),
                                   outputFlattened.data_ptr(), count,
                                   flagcxDataType, comm_, stream),
                    std::nullopt);

  // Copy the flattened tensor back into a vector of tensors.
  {
    flagcxStreamGuard guard(stream, device.index());
    for (const auto j : c10::irange(outputTensors.size())) {
      copyAfterCollective(outputTensors[j], outputFlattened[j], stream,
                          device.index());
    }
  }

  retained.finish();
  return collectiveResult(work, outputTensors, async);
}

c10::intrusive_ptr<Work>
flagcxBackend::alltoall_base(at::Tensor &outputTensor, at::Tensor &inputTensor,
                             std::vector<int64_t> &outputSplitSizes,
                             std::vector<int64_t> &inputSplitSizes,
                             const AllToAllOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto count = outputTensor.numel() / size_;
  auto device = outputTensor.device();
  auto flagcxDataType = getFlagcxDataType(outputTensor.scalar_type());
  TORCH_CHECK(device == outputTensor.device() && device == inputTensor.device(),
              "Tensor must be on the same device");
  TORCH_CHECK(flagcxDataType == getFlagcxDataType(outputTensor.scalar_type()) &&
                  flagcxDataType ==
                      getFlagcxDataType(inputTensor.scalar_type()),
              "Tensor must have the same data type");

  bool isEqualSize = (outputSplitSizes.empty() && inputSplitSizes.empty());

  std::vector<size_t> inLengths(size_);
  std::vector<size_t> outLengths(size_);
  std::vector<size_t> inOffsets(size_);
  std::vector<size_t> outOffsets(size_);

  if (!isEqualSize) {
    c10d::computeLengthsAndOffsets(inputSplitSizes, inputTensor, &inLengths,
                                   &inOffsets);
    c10d::computeLengthsAndOffsets(outputSplitSizes, outputTensor, &outLengths,
                                   &outOffsets);
  }
  region.beginSubmission();
  c10::OptionalDeviceGuard operationDeviceGuard(device);
  initComm(device);
  const bool async = asyncCollective(opts);
  auto slot = selectCollectiveStream(device, async);
  auto stream = slot->wrapped();

  syncStream(device, stream);
  retainedTensorBatch retained(*this, device.index(), stream);
  auto work = retained.makeWork(OpType::ALLTOALL_BASE);
  retained.add(inputTensor);
  retained.add(outputTensor);

  if (isEqualSize) {
#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
    if (needRecording()) {
      recordTuneObject(flagcxCommOpAlltoAll, flagcxDataType, count);
    }

#endif
    // Perform the alltoall operation
    retained.markSubmitted();
    C10D_FLAGCX_CHECK(flagcxAlltoAll(inputTensor.data_ptr(),
                                     outputTensor.data_ptr(), count,
                                     flagcxDataType, comm_, stream),
                      std::nullopt);
  } else {
    // currently, we do not support recording alltoallv operations for
    // flagcxTuner Perform the alltoallv operation
    retained.markSubmitted();
    C10D_FLAGCX_CHECK(flagcxAlltoAllv(inputTensor.data_ptr(), inLengths.data(),
                                      inOffsets.data(), outputTensor.data_ptr(),
                                      outLengths.data(), outOffsets.data(),
                                      flagcxDataType, comm_, stream),
                      std::nullopt);
  }

  retained.finish();
  return collectiveResult(work, {outputTensor}, async);
}

c10::intrusive_ptr<Work> flagcxBackend::barrier(const BarrierOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  TORCH_CHECK(opts.device_ids.size() <= 1,
              "FlagCX barrier supports one device");
  region.beginSubmission();
  auto device = opts.device_ids.empty()
                    ? boundDevice_.value_or(flagcxTorchRuntime::currentDevice())
                    : c10::Device(flagcxTorchRuntime::deviceType(),
                                  opts.device_ids.front());
  c10::OptionalDeviceGuard operationDeviceGuard(device);
  initComm(device);
  const bool async = asyncCollective(opts);
  auto slot = selectCollectiveStream(device, async);
  auto stream = slot->wrapped();
  retainedTensorBatch retained(*this, deviceId_, stream);
  auto work = retained.makeWork(OpType::BARRIER);
  syncStream(device, stream);
  if (coalescingActive_) {
    // Core barriers cannot run in an open native group. A zero-valued
    // all-reduce provides the rendezvous and shares the batch's final fence.
    flagcxStreamGuard guard(stream, deviceId_);
    auto marker =
        at::empty({1}, at::TensorOptions().device(device).dtype(at::kFloat));
    retained.add(marker);
    retained.markSubmitted();
    marker.fill_(0);
    flagcxTorchRuntime::flush(device);
    C10D_FLAGCX_CHECK(flagcxAllReduce(marker.data_ptr(), marker.data_ptr(), 1,
                                      flagcxFloat, flagcxSum, comm_, stream),
                      std::nullopt);
  } else {
    retained.markSubmitted();
    C10D_FLAGCX_CHECK(flagcxBarrier(comm_, stream), std::nullopt);
  }

  retained.finish();
  return collectiveResult(work, {}, async);
}

c10::intrusive_ptr<Work>
flagcxBackend::broadcast(std::vector<at::Tensor> &tensors,
                         const BroadcastOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto &tensor = tensors.back();
  auto flagcxDataType = getFlagcxDataType(tensor.scalar_type());
  region.beginSubmission();
  c10::OptionalDeviceGuard operationDeviceGuard(tensor.device());
  initComm(tensor.device());
  const bool async = asyncCollective(opts);
  auto slot = selectCollectiveStream(tensor.device(), async);
  auto stream = slot->wrapped();
  syncStream(tensor.device(), stream);
  retainedTensorBatch retained(*this, tensor.device().index(), stream);
  auto work = retained.makeWork(OpType::BROADCAST);
  retained.add(tensor);

  const auto root = opts.rootRank + opts.rootTensor;
#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpBroadcast, flagcxDataType, tensor.numel());
  }

#endif
  retained.markSubmitted();
  C10D_FLAGCX_CHECK(flagcxBroadcast(tensor.data_ptr(), tensor.data_ptr(),
                                    tensor.numel(), flagcxDataType, root, comm_,
                                    stream),
                    std::nullopt);

  retained.finish();
  return collectiveResult(work, tensors, async);
}

c10::intrusive_ptr<Work>
flagcxBackend::gather(std::vector<std::vector<at::Tensor>> &outputTensors,
                      std::vector<at::Tensor> &inputTensors,
                      const GatherOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto &inputTensor = inputTensors.back();
  auto device = inputTensor.device();
  auto flagcxDataType = getFlagcxDataType(inputTensor.scalar_type());
  region.beginSubmission();
  c10::OptionalDeviceGuard operationDeviceGuard(device);
  initComm(device);
  const bool async = asyncCollective(opts);
  auto slot = selectCollectiveStream(device, async);
  auto stream = slot->wrapped();
  syncStream(device, stream);
  retainedTensorBatch retained(*this, device.index(), stream);
  auto work = retained.makeWork(OpType::GATHER);
  retained.add(inputTensor);

  auto root = opts.rootRank;
  std::vector<at::Tensor> outputTensorsTmp;
  if (rank_ == root) {
    outputTensorsTmp = outputTensors.back();
  } else {
    outputTensorsTmp = {};
    outputTensorsTmp.emplace_back(
        at::ones({1}, at::TensorOptions().device(inputTensor.device())));
  }
  retained.add(outputTensorsTmp);

  // Flatten a vector of tensors into a single, stacked tensor.
#if defined(FLAGCX_TORCH_BACKEND_FLAGOS) && defined(USE_ENFLAME_ADAPTOR)
  auto outputTemplates = outputTensorsTmp;
  if (rank_ != root) {
    outputTemplates.resize(size_, inputTensor);
  }
  at::Tensor outputFlattened =
      newLikeFlatOnStream(outputTemplates, stream, device.index());
#else
  at::Tensor outputFlattened =
      newLikeFlatOnStream(outputTensorsTmp, stream, device.index());
#endif
  retained.add(outputFlattened);

#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpGather, flagcxDataType, inputTensor.numel());
  }

#endif
  // Perform the gather operation. The tested ECCL runtime does not populate
  // the root receive buffer for gather, so use its working all-gather primitive
  // and expose the result only on the root, preserving PyTorch semantics.
#if defined(FLAGCX_TORCH_BACKEND_FLAGOS) && defined(USE_ENFLAME_ADAPTOR)
  retained.markSubmitted();
  C10D_FLAGCX_CHECK(
      flagcxAllGather(inputTensor.data_ptr(), outputFlattened.data_ptr(),
                      inputTensor.numel(), flagcxDataType, comm_, stream),
      std::nullopt);
#else
  retained.markSubmitted();
  C10D_FLAGCX_CHECK(
      flagcxGather(inputTensor.data_ptr(), outputFlattened.data_ptr(),
                   inputTensor.numel(), flagcxDataType, root, comm_, stream),
      std::nullopt);
#endif

  // Unflatten the flattened tensor back into a vector of tensors.
  if (rank_ == root) {
    flagcxStreamGuard guard(stream, device.index());
    for (const auto j : c10::irange(outputTensorsTmp.size())) {
      copyAfterCollective(outputTensorsTmp[j], outputFlattened[j], stream,
                          device.index());
    }
  }

  retained.finish();
  return collectiveResult(work, outputTensorsTmp, async);
}

c10::intrusive_ptr<Work> flagcxBackend::reduce(std::vector<at::Tensor> &tensors,
                                               const ReduceOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto &tensor = tensors.back();
  auto flagcxDataType = getFlagcxDataType(tensor.scalar_type());
  auto flagcxReduceOp =
      getFlagcxReduceOp(opts.reduceOp, tensor, flagcxDataType);
  region.beginSubmission();
  c10::OptionalDeviceGuard operationDeviceGuard(tensor.device());
  initComm(tensor.device());
  const bool async = asyncCollective(opts);
  auto slot = selectCollectiveStream(tensor.device(), async);
  auto stream = slot->wrapped();
  syncStream(tensor.device(), stream);
  retainedTensorBatch retained(*this, tensor.device().index(), stream);
  auto work = retained.makeWork(OpType::REDUCE);
  retained.add(tensor);

  const auto root = opts.rootRank + opts.rootTensor;

#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpReduce, flagcxDataType, tensor.numel());
  }

#endif

  retained.markSubmitted();
  C10D_FLAGCX_CHECK(flagcxReduce(tensor.data_ptr(), tensor.data_ptr(),
                                 tensor.numel(), flagcxDataType, flagcxReduceOp,
                                 root, comm_, stream),
                    std::nullopt);

  retained.finish();
  return collectiveResult(work, tensors, async);
}

c10::intrusive_ptr<Work> flagcxBackend::reduce_scatter(
    std::vector<at::Tensor> &outputTensors,
    std::vector<std::vector<at::Tensor>> &inputTensors,
    const ReduceScatterOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto outputTensor = outputTensors.back();
  auto inputTensorsTmp = inputTensors.back();
  auto device = outputTensor.device();
  auto flagcxDataType = getFlagcxDataType(outputTensor.scalar_type());
  auto flagcxReduceOp =
      getFlagcxReduceOp(opts.reduceOp, outputTensor, flagcxDataType);
  check_device(outputTensor.device(), inputTensorsTmp[0].device());
  if (!check_same_size(inputTensorsTmp)) {
    throw std::runtime_error(
        "flagcx only support same size reducescatter operation");
  }
  region.beginSubmission();
  c10::OptionalDeviceGuard operationDeviceGuard(device);
  initComm(device);
  const bool async = asyncCollective(opts);
  auto slot = selectCollectiveStream(device, async);
  auto stream = slot->wrapped();
  syncStream(device, stream);
  retainedTensorBatch retained(*this, device.index(), stream);
  auto work = retained.makeWork(OpType::REDUCE_SCATTER);
  retained.add(outputTensor);
  retained.add(inputTensorsTmp);

  // Flatten a vector of tensors into a single, stacked tensor.
  at::Tensor inputFlattened =
      newLikeFlatOnStream(inputTensorsTmp, stream, device.index());
  retained.add(inputFlattened);
  retained.markSubmitted();

  // Copy the input tensors to the flattened tensor.
  {
    flagcxStreamGuard guard(stream, device.index());
    for (const auto j : c10::irange(inputTensorsTmp.size())) {
      copyTensorOnStream(inputFlattened[j], inputTensorsTmp[j], stream,
                         devHandle_, device.index());
    }
  }

#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpReduceScatter, flagcxDataType,
                     outputTensor.numel());
  }

#endif

  // Perform the reducescatter operation
  C10D_FLAGCX_CHECK(flagcxReduceScatter(inputFlattened.data_ptr(),
                                        outputTensor.data_ptr(),
                                        outputTensor.numel(), flagcxDataType,
                                        flagcxReduceOp, comm_, stream),
                    std::nullopt);

  retained.finish();
  return collectiveResult(work, {outputTensor}, async);
}

c10::intrusive_ptr<Work>
flagcxBackend::_reduce_scatter_base(at::Tensor &outputTensor,
                                    at::Tensor &inputTensor,
                                    const ReduceScatterOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto flagcxDataType = getFlagcxDataType(outputTensor.scalar_type());
  auto flagcxReduceOp =
      getFlagcxReduceOp(opts.reduceOp, outputTensor, flagcxDataType);
  check_device(outputTensor.device(), inputTensor.device());
  if (inputTensor.numel() != outputTensor.numel() * size_)
    throw std::runtime_error(
        "Input size must equal output size times world size");
  region.beginSubmission();
  c10::OptionalDeviceGuard operationDeviceGuard(outputTensor.device());
  initComm(outputTensor.device());
  const bool async = asyncCollective(opts);
  auto slot = selectCollectiveStream(outputTensor.device(), async);
  auto stream = slot->wrapped();
  syncStream(outputTensor.device(), stream);
  retainedTensorBatch retained(*this, outputTensor.device().index(), stream);
  auto work = retained.makeWork(OpType::_REDUCE_SCATTER_BASE);
  retained.add(inputTensor);
  retained.add(outputTensor);

#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpReduceScatter, flagcxDataType,
                     outputTensor.numel());
  }

#endif
  // Perform the reducescatter operation
  retained.markSubmitted();
  C10D_FLAGCX_CHECK(flagcxReduceScatter(inputTensor.data_ptr(),
                                        outputTensor.data_ptr(),
                                        outputTensor.numel(), flagcxDataType,
                                        flagcxReduceOp, comm_, stream),
                    std::nullopt);

  retained.finish();
  return collectiveResult(work, {outputTensor}, async);
}

c10::intrusive_ptr<Work> flagcxBackend::reduce_scatter_tensor_coalesced(
    std::vector<at::Tensor> &outputs, std::vector<at::Tensor> &inputs,
    const ReduceScatterOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  // parameter validation
  check_gpu_tensors_same_device(inputs);
  TORCH_CHECK(
      !isFloat8Type(inputs.back().scalar_type()),
      "Float8 dtypes are not currenlty supported for FlagCX reductions");

  auto flagcxDataType = getFlagcxDataType(inputs[0].scalar_type());
  auto flagcxReduceOp =
      getFlagcxReduceOp(opts.reduceOp, inputs[0], flagcxDataType);
  region.beginSubmission();
  return collectiveCoalesced(
      inputs, outputs,
      [&](at::Tensor &input, at::Tensor &output, flagcxComm_t comm,
          flagcxStream_t stream) {
#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
        if (needRecording()) {
          recordTuneObject(flagcxCommOpReduceScatter, flagcxDataType,
                           output.numel());
        }

#endif
        return flagcxReduceScatter(input.data_ptr(), output.data_ptr(),
                                   output.numel(), flagcxDataType,
                                   flagcxReduceOp, comm, stream);
      },
      OpType::COALESCED, asyncCollective(opts));
}

c10::intrusive_ptr<Work>
flagcxBackend::scatter(std::vector<at::Tensor> &outputTensors,
                       std::vector<std::vector<at::Tensor>> &inputTensors,
                       const ScatterOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto &outputTensor = outputTensors.back();
  auto device = outputTensor.device();
  auto flagcxDataType = getFlagcxDataType(outputTensor.scalar_type());
  region.beginSubmission();
  c10::OptionalDeviceGuard operationDeviceGuard(device);
  initComm(device);
  const bool async = asyncCollective(opts);
  auto slot = selectCollectiveStream(device, async);
  auto stream = slot->wrapped();
  syncStream(device, stream);
  retainedTensorBatch retained(*this, device.index(), stream);
  auto work = retained.makeWork(OpType::SCATTER);
  retained.add(outputTensor);

  auto root = opts.rootRank;
  std::vector<at::Tensor> inputTensorsTmp;
  if (rank_ == root) {
    inputTensorsTmp = inputTensors.back();
  } else {
    inputTensorsTmp = {};
    inputTensorsTmp.emplace_back(
        at::ones({1}, at::TensorOptions().device(outputTensor.device())));
  }
  retained.add(inputTensorsTmp);

  // Flatten a vector of tensors into a single, stacked tensor.
#if defined(FLAGCX_TORCH_BACKEND_FLAGOS) && defined(USE_ENFLAME_ADAPTOR)
  auto inputTemplates = inputTensorsTmp;
  if (rank_ != root) {
    inputTemplates.assign(size_, outputTensor);
  }
  at::Tensor inputFlattened =
      newLikeFlatOnStream(inputTemplates, stream, device.index());
#else
  at::Tensor inputFlattened =
      newLikeFlatOnStream(inputTensorsTmp, stream, device.index());
#endif
  retained.add(inputFlattened);

  // Copy the input tensors to the flattened tensor.
  if (rank_ == root) {
    retained.markSubmitted();
    flagcxStreamGuard guard(stream, device.index());
    for (const auto j : c10::irange(inputTensorsTmp.size())) {
      copyTensorOnStream(inputFlattened[j], inputTensorsTmp[j], stream,
                         devHandle_, device.index());
    }
  }

#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpScatter, flagcxDataType, outputTensor.numel());
  }

#endif

  // Perform the scatter operation. The tested ECCL runtime does not populate
  // scatter outputs, so broadcast each root input and retain this rank's slot.
#if defined(FLAGCX_TORCH_BACKEND_FLAGOS) && defined(USE_ENFLAME_ADAPTOR)
  retained.markSubmitted();
  for (const auto peer : c10::irange(size_)) {
    C10D_FLAGCX_CHECK(flagcxBroadcast(inputFlattened[peer].data_ptr(),
                                      inputFlattened[peer].data_ptr(),
                                      outputTensor.numel(), flagcxDataType,
                                      root, comm_, stream),
                      std::nullopt);
  }
  copyAfterCollective(outputTensor, inputFlattened[rank_], stream,
                      device.index());
#else
  retained.markSubmitted();
  C10D_FLAGCX_CHECK(flagcxScatter(inputFlattened.data_ptr(),
                                  outputTensor.data_ptr(), outputTensor.numel(),
                                  flagcxDataType, root, comm_, stream),
                    std::nullopt);
#endif

  retained.finish();
  return collectiveResult(work, {outputTensor}, async);
}

c10::intrusive_ptr<Work> flagcxBackend::send(std::vector<at::Tensor> &tensors,
                                             int dstRank, int tag) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  TORCH_CHECK(tensors.size() == 1, "FlagCX send expects a single tensor");
  TORCH_CHECK(dstRank >= 0 && dstRank < size_, "Invalid FlagCX send peer ",
              dstRank, " for group size ", size_);
  auto &tensor = tensors.back();
  check_device(tensor.device(), tensor.device());
  beginP2PBatch(region);
  const bool inPairBatch = usePairComm_ && pairCoalesce_.active;
  const bool inHeteroBatch = !usePairComm_ && heteroCoalesce_.active;
  c10::OptionalDeviceGuard operationDeviceGuard(tensor.device());
  if (inPairBatch && pairCoalesce_.deviceId != -1) {
    TORCH_CHECK(tensor.device().index() == pairCoalesce_.deviceId,
                "A coalesced FlagCX P2P batch must use one device");
  }
  if (inHeteroBatch && heteroCoalesce_.deviceId != -1) {
    TORCH_CHECK(tensor.device().index() == heteroCoalesce_.deviceId,
                "A coalesced FlagCX P2P batch must use one device");
  }
  auto flagcxDataType = getFlagcxDataType(tensor.scalar_type());
  if (usePairComm_) {
    // Only the sender and receiver participate in pair-comm initialization.
    bindDevice(tensor.device());
  } else {
    // Eager initialization is already complete, so this call is non-
    // collective and only validates that the tensor uses the same device.
    TORCH_CHECK(status_ == 1 && deviceId_ == tensor.device().index(),
                "P2P tensor device differs from the initialized communicator");
  }
  auto stream = getStreamByIndex(0);
  c10::intrusive_ptr<flagcxWork> work;
  syncStream(tensor.device(), stream);
  flagcxTorchRuntime::record(tensor.storage().data_ptr(),
                             flagcxStreamSlot::lookup(stream)->torchStream());

#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpSend, flagcxDataType, tensor.numel());
  }

#endif

  if (usePairComm_) {
    auto doSend = [this, ptr = tensor.data_ptr(), count = tensor.numel(),
                   flagcxDataType, stream, dstRank]() {
      flagcxComm_t p2pComm = getOrCreatePairComm(dstRank);
      int peerRank = (rank_ < dstRank) ? 1 : 0;
      C10D_FLAGCX_CHECK(
          flagcxSend(ptr, count, flagcxDataType, peerRank, p2pComm, stream),
          std::nullopt);
    };
    if (pairCoalesce_.active) {
      pairCoalesce_.pendingOps.push_back(
          {dstRank, {tensor, tensor.storage()}, std::move(doSend)});
      pairCoalesce_.deviceId = deviceId_;
      return nullptr;
    }
    auto pairComm = getOrCreatePairComm(dstRank);
    auto batch = prepareTensorBatch(deviceId_, stream);
    batch->state->healthComms = {pairComm};
    bool mayHaveSubmitted = false;
    bool finalized = false;
    auto finishOnError = c10::make_scope_exit([&]() noexcept {
      if (!finalized) {
        finishTensorBatchOnError(batch, mayHaveSubmitted);
      }
    });
    work = makeWork(OpType::SEND, batch);
    batch->state->shelf->stash(tensor);
    const int peerRank = (rank_ < dstRank) ? 1 : 0;
    flagcxGroupGuard group(pairComm);
    mayHaveSubmitted = true;
    C10D_FLAGCX_CHECK(flagcxSend(tensor.data_ptr(), tensor.numel(),
                                 flagcxDataType, peerRank, pairComm, stream),
                      std::nullopt);
    auto submission = awaitFlagcxSubmission(group.close(), pairComm,
                                            batch->state->started + timeout_);
    C10D_FLAGCX_CHECK(submission, std::nullopt);
    finalized = true;
    finishTensorBatch(batch);
  } else {
    if (inHeteroBatch) {
      if (!heteroCoalesce_.batch) {
        heteroCoalesce_.batch = prepareTensorBatch(deviceId_, stream);
        heteroCoalesce_.deviceId = deviceId_;
      }
      (*heteroCoalesce_.batch)->state->shelf->stash(tensor);
      heteroCoalesce_.mayHaveSubmitted = true;
      C10D_FLAGCX_CHECK(flagcxSend(tensor.data_ptr(), tensor.numel(),
                                   flagcxDataType, dstRank, comm_, stream),
                        std::nullopt);
      return nullptr;
    }
    auto batch = prepareTensorBatch(deviceId_, stream);
    bool mayHaveSubmitted = false;
    bool finalized = false;
    auto finishOnError = c10::make_scope_exit([&]() noexcept {
      if (!finalized) {
        finishTensorBatchOnError(batch, mayHaveSubmitted);
      }
    });
    work = makeWork(OpType::SEND, batch);
    batch->state->shelf->stash(tensor);
    flagcxGroupGuard group(comm_);
    mayHaveSubmitted = true;
    C10D_FLAGCX_CHECK(flagcxSend(tensor.data_ptr(), tensor.numel(),
                                 flagcxDataType, dstRank, comm_, stream),
                      std::nullopt);
    auto submission = awaitFlagcxSubmission(group.close(), comm_,
                                            batch->state->started + timeout_);
    C10D_FLAGCX_CHECK(submission, std::nullopt);
    finalized = true;
    finishTensorBatch(batch);
  }

  publishWorkFuture(work, tensors);
  return coalescingActive_ ? nullptr : work;
}

c10::intrusive_ptr<Work> flagcxBackend::recv(std::vector<at::Tensor> &tensors,
                                             int srcRank, int tag) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  TORCH_CHECK(tensors.size() == 1, "FlagCX recv expects a single tensor");
  TORCH_CHECK(srcRank >= 0 && srcRank < size_, "Invalid FlagCX recv peer ",
              srcRank, " for group size ", size_);
  auto &tensor = tensors.back();
  check_device(tensor.device(), tensor.device());
  beginP2PBatch(region);
  const bool inPairBatch = usePairComm_ && pairCoalesce_.active;
  const bool inHeteroBatch = !usePairComm_ && heteroCoalesce_.active;
  c10::OptionalDeviceGuard operationDeviceGuard(tensor.device());
  if (inPairBatch && pairCoalesce_.deviceId != -1) {
    TORCH_CHECK(tensor.device().index() == pairCoalesce_.deviceId,
                "A coalesced FlagCX P2P batch must use one device");
  }
  if (inHeteroBatch && heteroCoalesce_.deviceId != -1) {
    TORCH_CHECK(tensor.device().index() == heteroCoalesce_.deviceId,
                "A coalesced FlagCX P2P batch must use one device");
  }
  auto flagcxDataType = getFlagcxDataType(tensor.scalar_type());
  if (usePairComm_) {
    bindDevice(tensor.device());
  } else {
    TORCH_CHECK(status_ == 1 && deviceId_ == tensor.device().index(),
                "P2P tensor device differs from the initialized communicator");
  }
  auto stream = getStreamByIndex(0);
  c10::intrusive_ptr<flagcxWork> work;
  syncStream(tensor.device(), stream);
  flagcxTorchRuntime::record(tensor.storage().data_ptr(),
                             flagcxStreamSlot::lookup(stream)->torchStream());

#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpRecv, flagcxDataType, tensor.numel());
  }

#endif

  if (usePairComm_) {
    auto doRecv = [this, ptr = tensor.data_ptr(), count = tensor.numel(),
                   flagcxDataType, stream, srcRank]() {
      flagcxComm_t p2pComm = getOrCreatePairComm(srcRank);
      int peerRank = (rank_ < srcRank) ? 1 : 0;
      C10D_FLAGCX_CHECK(
          flagcxRecv(ptr, count, flagcxDataType, peerRank, p2pComm, stream),
          std::nullopt);
    };
    if (pairCoalesce_.active) {
      pairCoalesce_.pendingOps.push_back(
          {srcRank, {tensor, tensor.storage()}, std::move(doRecv)});
      pairCoalesce_.deviceId = deviceId_;
      return nullptr;
    }
    auto pairComm = getOrCreatePairComm(srcRank);
    auto batch = prepareTensorBatch(deviceId_, stream);
    batch->state->healthComms = {pairComm};
    bool mayHaveSubmitted = false;
    bool finalized = false;
    auto finishOnError = c10::make_scope_exit([&]() noexcept {
      if (!finalized) {
        finishTensorBatchOnError(batch, mayHaveSubmitted);
      }
    });
    work = makeWork(OpType::RECV, batch);
    batch->state->shelf->stash(tensor);
    const int peerRank = (rank_ < srcRank) ? 1 : 0;
    flagcxGroupGuard group(pairComm);
    mayHaveSubmitted = true;
    C10D_FLAGCX_CHECK(flagcxRecv(tensor.data_ptr(), tensor.numel(),
                                 flagcxDataType, peerRank, pairComm, stream),
                      std::nullopt);
    auto submission = awaitFlagcxSubmission(group.close(), pairComm,
                                            batch->state->started + timeout_);
    C10D_FLAGCX_CHECK(submission, std::nullopt);
    finalized = true;
    finishTensorBatch(batch);
  } else {
    if (inHeteroBatch) {
      if (!heteroCoalesce_.batch) {
        heteroCoalesce_.batch = prepareTensorBatch(deviceId_, stream);
        heteroCoalesce_.deviceId = deviceId_;
      }
      (*heteroCoalesce_.batch)->state->shelf->stash(tensor);
      heteroCoalesce_.mayHaveSubmitted = true;
      C10D_FLAGCX_CHECK(flagcxRecv(tensor.data_ptr(), tensor.numel(),
                                   flagcxDataType, srcRank, comm_, stream),
                        std::nullopt);
      return nullptr;
    }
    auto batch = prepareTensorBatch(deviceId_, stream);
    bool mayHaveSubmitted = false;
    bool finalized = false;
    auto finishOnError = c10::make_scope_exit([&]() noexcept {
      if (!finalized) {
        finishTensorBatchOnError(batch, mayHaveSubmitted);
      }
    });
    work = makeWork(OpType::RECV, batch);
    batch->state->shelf->stash(tensor);
    flagcxGroupGuard group(comm_);
    mayHaveSubmitted = true;
    C10D_FLAGCX_CHECK(flagcxRecv(tensor.data_ptr(), tensor.numel(),
                                 flagcxDataType, srcRank, comm_, stream),
                      std::nullopt);
    auto submission = awaitFlagcxSubmission(group.close(), comm_,
                                            batch->state->started + timeout_);
    C10D_FLAGCX_CHECK(submission, std::nullopt);
    finalized = true;
    finishTensorBatch(batch);
  }

  publishWorkFuture(work, tensors);
  return coalescingActive_ ? nullptr : work;
}

c10::intrusive_ptr<Work>
flagcxBackend::recvAnysource(std::vector<at::Tensor> &tensors, int tag) {
  throw std::runtime_error("flagcxBackend does not support recvAnysource");
}

#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
void flagcxBackend::checkRecordingEnded() {
  const char *configIdEnv = std::getenv("FLAGCX_TUNER_CONFIG_ID");
  const int configId = (configIdEnv != NULL) ? std::atoi(configIdEnv) : -1;
  // if configId >= 0, we have finished the recording phase, and started tuning
  // phase
  if (configId >= 0)
    recordingEnded = true;
}

void flagcxBackend::recordTuneObject(flagcxCommOp_t commOp,
                                     flagcxDataType_t dataType, size_t count) {
  checkRecordingEnded();
  struct TuneObjectKey tuneObjectKey = {commOpToString(commOp),
                                        getDataSize(dataType, count)};
  if (tuneObjectSet_.find(tuneObjectKey) == tuneObjectSet_.end()) {
    // write this to file
    recordFlagcxTuneObject(tuneObjectKey, options_->tuneGroupIdx);
    tuneObjectSet_.insert(tuneObjectKey);
  }
}

bool flagcxBackend::needRecording() {
  if (recordingEnded || !options_->enableTuner) {
    return false;
  }
  const char *curTuneGroupIdxEnv = std::getenv("FLAGCX_TUNE_GROUP_IDX");
  const int curTuneGroupIdx =
      (curTuneGroupIdxEnv != NULL) ? std::atoi(curTuneGroupIdxEnv) : -1;
  return curTuneGroupIdx == options_->tuneGroupIdx;
}

c10::intrusive_ptr<Backend> flagcxBackend::createFlagcxBackend(
    c10d::DistributedBackendOptions backendOptions,
    c10::intrusive_ptr<Options> extraOptions) {
  const c10::intrusive_ptr<::c10d::Store> &store = backendOptions.store;
  int rank = backendOptions.group_rank;
  int size = backendOptions.group_size;
  auto backend =
      c10::make_intrusive<flagcxBackend>(store, rank, size, extraOptions);
  backend->timeout_ = std::chrono::duration_cast<std::chrono::milliseconds>(
      backendOptions.timeout);
  return backend;
}

flagcxBackend::Options::Options(bool enableTuner, int tuneGroupIdx)
    : Backend::Options(FLAGCX_BACKEND_NAME), enableTuner(enableTuner),
      tuneGroupIdx(tuneGroupIdx) {}

template <typename T>
using intrusive_ptr_class_ = py::class_<T, c10::intrusive_ptr<T>>;
#else
c10::intrusive_ptr<Backend> flagcxBackend::createFlagcxBackend(
    const c10::intrusive_ptr<::c10d::Store> &store, int rank, int size,
    const std::chrono::duration<float> &timeout) {
  auto backend = c10::make_intrusive<flagcxBackend>(store, rank, size);
  backend->timeout_ =
      std::chrono::duration_cast<std::chrono::milliseconds>(timeout);
  return backend;
}
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
  m.attr("_torch_backend") = "flagos";
#else
  m.attr("_torch_backend") = "vendor";
#endif
  flagcxBackend::flagcxBackendConstructor();
  m.def(
      "_pool_stream_info",
      [](int index) {
        auto device = c10::Device(flagcxTorchRuntime::deviceType(), index);
        auto caller = flagcxTorchRuntime::current(device);
        auto stream = flagcxTorchRuntime::pool(device);
        auto native = flagcxTorchRuntime::nativeHandle(stream);
        py::dict info;
        info["device"] = stream.device().str();
        info["pool_stream_id"] = stream.id();
        info["current_stream_id"] = caller.id();
        info["native_handle"] = reinterpret_cast<uintptr_t>(native);
        info["caller_restored"] = flagcxTorchRuntime::current(device) == caller;
        return info;
      },
      py::arg("device") = 0);
  m.def(
      "_current_stream_info",
      [](int index) {
        auto device = c10::Device(flagcxTorchRuntime::deviceType(), index);
        const auto stream = flagcxTorchRuntime::current(device);
        const auto native = flagcxTorchRuntime::nativeHandle(stream);
        py::dict info;
        info["device"] = stream.device().str();
        info["stream_id"] = stream.id();
        info["native_handle"] = reinterpret_cast<uintptr_t>(native);
        info["is_default"] =
            stream == c10::Stream(c10::Stream::DEFAULT, device);
        info["allows_null_default"] =
            flagcxTorchRuntime::nullDefaultHandle(stream);
        return info;
      },
      py::arg("device") = 0);
  m.def("createFlagcxBackend", &flagcxBackend::createFlagcxBackend);
  m.def("_abort_coalescing", [](c10::intrusive_ptr<Backend> backend) {
    auto *pg = dynamic_cast<flagcxBackend *>(backend.get());
    TORCH_CHECK(pg, "Expected a FlagCX backend");
    py::gil_scoped_release release;
    pg->abortCoalescing();
  });
  m.def("shutdown_backend", [](c10::intrusive_ptr<Backend> backend) {
    auto *flagcx = dynamic_cast<flagcxBackend *>(backend.get());
    TORCH_CHECK(flagcx != nullptr, "Expected a FlagCX backend");
    py::gil_scoped_release release;
    flagcx->shutdown();
  });
  m.def("retry_pending_cleanup", [] {
    py::gil_scoped_release release;
    CallerShelves::instance().drain();
    return (int)flagcxPendingBackendCleanup::instance().retry();
  });

#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
  py::object dist = py::module::import("torch._C._distributed_c10d");
  auto pg_flagcx = intrusive_ptr_class_<flagcxBackend>(
      m, "ProcessGroupFlagCX",
      dist.attr("Backend") // base Python class
  );
  intrusive_ptr_class_<flagcxBackend::Options>(
      pg_flagcx, "Options",
      dist.attr("Backend").attr("Options")) // base Python class
      .def(py::init<bool, int>(), py::arg("enable_tuner") = false,
           py::arg("tune_group_idx") = 0)
      .def_readwrite("enable_tuner", &flagcxBackend::Options::enableTuner)
      .def_readwrite("tune_group_idx", &flagcxBackend::Options::tuneGroupIdx);
#endif
}

} // namespace c10d
