/*************************************************************************
 * Copyright (c) 2025 by MetaX Integrated Circuits (Shanghai) Co., Ltd.
   All Rights Reserved.
 * Copyright (c) 2025 by DU. All Rights Reserved.
 ************************************************************************/
#include "backend_flagcx.hpp"
#include "group_runner.h"
#include "p2p_trace.h"
#include "utils_flagcx.hpp"
#include <ATen/core/grad_mode.h>
#include <algorithm>
#include <c10/util/ScopeExit.h>
#include <c10/util/SmallVector.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
#include <nlohmann/json.hpp>
#endif
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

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
flagcxRedOp_t getFlagcxReduceOp(const ReduceOp &reduceOp,
                                const at::Tensor &input) {
  // The uint8 transport mapping preserves FP8 bits only for data movement.
  TORCH_CHECK(
      !isFloat8Type(input.scalar_type()),
      "Float8 dtypes are not currently supported for FlagCX reductions");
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

at::Tensor newLikeFlatOnStream(const std::vector<at::Tensor> &tensors,
                               const std::shared_ptr<flagcxStreamSlot> &slot) {
  TORCH_CHECK(!tensors.empty(), "Received an empty tensor list");
  c10::StreamGuard guard(slot->torchStream());
  // CCL packs ranks consecutively. Some versions of c10d::newLikeFlat
  // preserve the destination view's strides, which can overlap rank slices.
  const auto &first = tensors.front();
  std::vector<int64_t> sizes{static_cast<int64_t>(tensors.size())};
  sizes.insert(sizes.end(), first.sizes().begin(), first.sizes().end());
  return at::empty(sizes, first.options(), at::MemoryFormat::Contiguous);
}
// retainedTensorBatch::add already registered both storages on this slot,
// including the backing storage of any flat buffer slices.
void copyRetainedTensor(at::Tensor dst, const at::Tensor &src,
                        const std::shared_ptr<flagcxStreamSlot> &slot) {
  TORCH_CHECK(dst.numel() == src.numel() &&
                  dst.scalar_type() == src.scalar_type(),
              "FlagCX tensor copy shape/type mismatch");
  const auto torchStream = slot->torchStream();
  c10::StreamGuard guard(torchStream);
  {
    // Packing and unpacking are backend transfers, including writes to leaves.
    at::NoGradGuard noGrad;
    dst.copy_(src, true);
  }
  flagcxTorchRuntime::flush(torchStream.device());
}

void check_device(at::Device first, at::Device second) {
  TORCH_CHECK(
      first.type() == flagcxTorchRuntime::deviceType() && first == second,
      "FlagCX tensors must use the same device of the selected Torch backend");
}

bool requiresStaging(const at::Tensor &tensor) {
  return !tensor.is_contiguous() || tensor.is_conj() || tensor.is_neg();
}

// All lengths are in elements. Each contiguous run starts at a multiple
// of step relative to the view's origin. A dense view has only one run.
struct OutputLayout {
  int64_t span;
  int64_t run;
  int64_t step;
};

OutputLayout checkTensor(const at::Tensor &tensor, bool output) {
  TORCH_CHECK(tensor.defined() && tensor.layout() == at::kStrided,
              "FlagCX requires a strided tensor");
  if (!output || !tensor.numel() || tensor.is_non_overlapping_and_dense())
    return {tensor.numel(), tensor.numel(), 0};
  c10::SmallVector<std::pair<int64_t, int64_t>, 6> dims;
  for (const auto i : c10::irange(tensor.dim()))
    if (tensor.size(i) > 1)
      dims.emplace_back(tensor.stride(i), tensor.size(i) - 1);
  std::sort(dims.begin(), dims.end());
  // Prove that slices cannot intersect, including holes in lower dimensions.
  int64_t span = 1, run = 1, step = 0;
  for (auto [stride, steps] : dims) {
    TORCH_CHECK(stride >= span,
                "FlagCX requires a non-overlapping output view");
    TORCH_CHECK(stride <= (std::numeric_limits<int64_t>::max() - span) / steps,
                "FlagCX output span overflow");
    span += stride * steps;
    // Fold every adjacent inner dimension, including transposed layouts.
    if (stride == run)
      run = span;
    else
      step = std::gcd(step, stride);
  }
  return {span, run, step};
}

// Lists may contain disjoint views of one allocation. Compare byte ranges,
// using the stride lattice to recognize interleaved slices such as x[::2]
// and x[1::2] when their bounding ranges overlap.
struct OutputRanges {
  struct Range {
    uintptr_t begin, end, run, step;
  };
  c10::SmallVector<Range, 4> ranges;

  void add(const at::Tensor &t, OutputLayout layout) {
    if (!layout.span)
      return;
    auto begin = reinterpret_cast<uintptr_t>(t.data_ptr());
    auto width = static_cast<uintptr_t>(t.element_size());
    TORCH_CHECK(static_cast<uint64_t>(layout.span) <=
                    (std::numeric_limits<uintptr_t>::max() - begin) / width,
                "FlagCX output address overflow");
    // run and step are bounded by the checked span. Compare in bytes.
    ranges.push_back({begin, begin + layout.span * width, layout.run * width,
                      layout.step * width});
  }

  void check() {
    std::sort(ranges.begin(), ranges.end(),
              [](auto a, auto b) { return a.begin < b.begin; });
    for (auto a = ranges.begin(); a != ranges.end(); ++a) {
      for (auto b = a + 1; b != ranges.end() && b->begin < a->end; ++b) {
        const auto step = std::gcd(a->step, b->step);
        const auto offset = step ? (b->begin - a->begin) % step : 0;
        TORCH_CHECK(offset >= a->run && step - offset >= b->run,
                    "FlagCX requires disjoint output tensors");
      }
    }
  }
};

at::Tensor &singleTensor(std::vector<at::Tensor> &tensors, bool output) {
  TORCH_CHECK(tensors.size() == 1, "FlagCX expects one tensor per device");
  checkTensor(tensors.front(), output);
  return tensors.front();
}

void checkCompatible(const at::Tensor &ref, const at::Tensor &tensor) {
  check_device(ref.device(), tensor.device());
  TORCH_CHECK(ref.scalar_type() == tensor.scalar_type(),
              "FlagCX tensors must have identical types");
}

void checkRoot(int64_t root, int size, int64_t rootTensor = 0) {
  TORCH_CHECK(root >= 0 && root < size && rootTensor == 0,
              "Invalid FlagCX root rank or root tensor");
}

void checkRankList(const std::vector<at::Tensor> &list, const at::Tensor &ref,
                   int size, bool output, bool uniform = true) {
  TORCH_CHECK(list.size() == static_cast<size_t>(size),
              "FlagCX requires one tensor per rank");
  OutputRanges ranges;
  for (const auto &t : list) {
    auto layout = checkTensor(t, output);
    if (output && list.size() > 1)
      ranges.add(t, layout);
    checkCompatible(ref, t);
    TORCH_CHECK(!uniform || t.is_same_size(ref),
                "FlagCX rank tensors must have the same size");
  }
  ranges.check();
}

OutputLayout checkCollectivePair(const at::Tensor &input,
                                 const at::Tensor &output, int size,
                                 bool gather) {
  checkTensor(input, false);
  auto layout = checkTensor(output, true);
  checkCompatible(input, output);
  const auto total = gather ? output.numel() : input.numel();
  const auto part = gather ? input.numel() : output.numel();
  TORCH_CHECK(total % size == 0 && total / size == part, "FlagCX ",
              gather ? "AllGather" : "ReduceScatter",
              " requires total elements equal to local count times world size");
  return layout;
}

void checkCoalesced(const std::vector<at::Tensor> &inputs,
                    const std::vector<at::Tensor> &outputs, int size,
                    OpType type) {
  TORCH_CHECK(
      !inputs.empty() && inputs.size() == outputs.size(),
      "FlagCX coalesced inputs and outputs must be nonempty and paired");
  OutputRanges ranges;
  for (const auto i : c10::irange(inputs.size())) {
    auto layout = type == OpType::ALLREDUCE
                      ? checkTensor(inputs[i], true)
                      : checkCollectivePair(inputs[i], outputs[i], size,
                                            type == OpType::ALLGATHER);
    checkCompatible(inputs.front(), inputs[i]);
    if (outputs.size() > 1)
      ranges.add(outputs[i], layout);
  }
  ranges.check();
}

void checkSplits(const at::Tensor &tensor, const std::vector<int64_t> &splits,
                 int size) {
  TORCH_CHECK(tensor.dim() > 0, "AllToAll requires a split dimension");
  auto remaining = tensor.size(0);
  if (splits.empty()) {
    TORCH_CHECK(remaining % size == 0, "AllToAll requires equal splits");
    return;
  }
  TORCH_CHECK(splits.size() == static_cast<size_t>(size),
              "AllToAll requires one split per rank");
  // Validate before converting to unsigned lengths, also on older c10d.
  for (auto split : splits) {
    TORCH_CHECK(split >= 0 && split <= remaining, "Invalid AllToAll split");
    remaining -= split;
  }
  TORCH_CHECK(remaining == 0, "AllToAll splits must cover dimension zero");
}
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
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

class FlagcxSubmissionTimeout : public c10::Error {
  using c10::Error::Error;
};

// One scope per outer close. Submission and cleanup use different budgets,
// but must agree on whether the native boundary can be retried.
struct flagcxGroupClose {
  flagcxGroupClose(flagcxComm_t comm, FlagcxDeadline deadline)
      : host(flagcxGroupRunnerIndex(comm) == flagcxHostRunner), comm_(comm) {
    if (!host)
      return;
    // Pass only a duration across clock domains.
    uint64_t budget = UINT64_MAX;
    if (deadline != FlagcxDeadline::max()) {
      const auto now = std::chrono::steady_clock::now();
      budget = deadline <= now
                   ? 0
                   : std::chrono::duration_cast<std::chrono::nanoseconds>(
                         deadline - now)
                         .count();
    }
    previous_ = flagcxGroupWaitBegin(&wait_, budget);
  }
  ~flagcxGroupClose() {
    if (host)
      flagcxGroupWaitEnd(previous_);
  }
  flagcxGroupClose(const flagcxGroupClose &) = delete;
  flagcxGroupClose &operator=(const flagcxGroupClose &) = delete;

  // Capture thread-local state under the same Core lock as GroupEnd.
  flagcxResult_t attempt() {
    const auto result = flagcxGroupEnd(comm_);
    open = flagcxGroupIsOpen();
    return result;
  }
  bool detached() const { return wait_.groupDetached; }
  bool timedOut() const { return wait_.timedOut; }
  bool retryable(flagcxResult_t result) const {
    return host && open && !detached() && result != flagcxSuccess;
  }

  const bool host;
  bool open = false;

private:
  flagcxComm_t comm_;
  flagcxGroupWait wait_{};
  flagcxGroupWait *previous_ = nullptr;
};

// A nonpositive PG timeout leaves only the caller's explicit deadline.
FlagcxDeadline flagcxDeadline(FlagcxDeadline start,
                              std::chrono::milliseconds timeout) {
  if (timeout.count() <= 0 ||
      timeout > std::chrono::duration_cast<std::chrono::milliseconds>(
                    FlagcxDeadline::max() - start))
    return FlagcxDeadline::max();
  return start + timeout;
}

flagcxResult_t queryFlagcxSubmission(flagcxComm_t comm) {
  std::unique_lock<flagcxCoreMutex> core(flagcxTorchCoreMutex(),
                                         std::try_to_lock);
  if (!core)
    return flagcxInProgress;
  flagcxResult_t status = flagcxInProgress;
  auto result = flagcxCommGetAsyncError(comm, &status);
  return result == flagcxSuccess ? status : result;
}
flagcxResult_t awaitFlagcxSubmission(flagcxComm_t comm,
                                     FlagcxDeadline deadline) {
  while (std::chrono::steady_clock::now() < deadline) {
    auto result = queryFlagcxSubmission(comm);
    if (result != flagcxInProgress)
      return result;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return flagcxInProgress;
}
enum class CommHealth { Ready, Pending, Deferred };
CommHealth
queryFlagcxHealth(const std::shared_ptr<flagcxExecutionState> &state,
                  const std::shared_ptr<flagcxWorkCompletion> &lifetime) {
  if (state->healthQueriesExhausted)
    return CommHealth::Ready;
  std::unique_lock<flagcxCoreMutex> core(flagcxTorchCoreMutex(),
                                         std::try_to_lock);
  if (!core || lifetime->retired)
    return CommHealth::Deferred;
  auto health = CommHealth::Ready;
  for (auto it = state->healthComms.begin(); it != state->healthComms.end();) {
    flagcxResult_t asyncError = flagcxSuccess;
    auto result = flagcxCommGetAsyncError(*it, &asyncError);
    if (result == flagcxNotSupported) {
      // A hybrid communicator can still report proxy errors on later polls.
      if (useHomoComm(*it) && !useHeteroComm())
        it = state->healthComms.erase(it);
      else
        ++it;
      TORCH_WARN_ONCE(
          "Native async error queries are unavailable for at least one "
          "transport; FlagCX still checks completion events and deadlines");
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
                         std::chrono::steady_clock::time_point::max(),
                     const char **traceHealth = nullptr) {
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
        // Propagate failure, but let shutdown verify each submitted successor
        // against its own event and communicator after a recoverable timeout.
        using Fence = flagcxExecutionState::Fence;
        const auto failure = prefix.canVerifyDrain || prefix.deviceComplete
                                 ? Fence::VerifiablePredecessorFailure
                                 : Fence::FailedPredecessor;
        state->finish(flagcxExecutionResult::Error, prefix.exception, true,
                      failure);
        return;
      }
    }
    if (observed.deviceComplete) {
      if (!predecessorPending)
        state->finish(flagcxExecutionResult::Success);
      return;
    }
    // The watchdog owns a thread-wide guard. Work queries can also come
    // from arbitrary caller threads, including another PG's callbacks.
    std::optional<c10::DeviceGuard> queryDevice;
    if (!currentWatchdog ||
        flagcxTorchRuntime::currentDevice() != state->slot->device())
      queryDevice.emplace(state->slot->device());
    const bool fenceReady = observed.fenceReady || state->event.query();
    if (fenceReady && !observed.fenceReady)
      state->noteReadyFence();
    auto health = queryFlagcxHealth(state, lifetime);
    queryDevice.reset();
    if (traceHealth) {
      // Ready can include transports without native async error queries.
      *traceHealth = health == CommHealth::Pending    ? "pending"
                     : health == CommHealth::Deferred ? "deferred"
                                                      : "no-error-reported";
    }
    const bool canComplete = health == CommHealth::Ready && !predecessorPending;
    // A predecessor gates success. An explicit InProgress still subjects
    // this prefix to its own deadline, even after its device fence is ready.
    const bool nativePending = health == CommHealth::Pending;
    if (fenceReady && canComplete) {
      state->finish(flagcxExecutionResult::Success);
    } else if ((!fenceReady || nativePending) &&
               (state->timedOut() ||
                std::chrono::steady_clock::now() >= callerDeadline)) {
      state->finish(
          flagcxExecutionResult::Timeout,
          std::make_exception_ptr(std::runtime_error("FlagCX work timed out")),
          true,
          nativePending ? flagcxExecutionState::Fence::Unspecified
                        : flagcxExecutionState::Fence::RequirePending);
    }
  } catch (...) {
    state->finish(flagcxExecutionResult::Error, std::current_exception(), true);
  }
}

// A submitted prefix chain is immutable. Collect it once per wait,
// without adding a recursive walk to the watchdog's ordered scan.
auto pendingPredecessors(const std::shared_ptr<flagcxExecutionState> &state,
                         FlagcxDeadline deadline) {
  c10::SmallVector<std::shared_ptr<flagcxExecutionState>, 4> pending;
  for (auto prev = state->predecessor; prev; prev = prev->predecessor) {
    if (prev->status() != flagcxExecutionResult::Pending ||
        std::chrono::steady_clock::now() >= deadline)
      break;
    pending.push_back(prev);
  }
  return pending;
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
void flagcxWork::ensureSubmitted(FlagcxDeadline deadline) {
  // The fence is usable as soon as submission is published. A later PG
  // submission may hold its mutex for longer than this Work's wait budget.
  if (!state_->submitted && submitPrefix_)
    submitPrefix_(deadline);
  state_->rethrow();
  TORCH_CHECK(state_->submitted, "Cannot wait before endCoalescing");
}
void flagcxWork::waitOnCurrentStream(FlagcxDeadline deadline) {
  ensureSubmitted(deadline);
  // A stream wait cannot be retracted. Propagate known failures in submission
  // order even if the watchdog hasn't reached the intermediate prefixes yet.
  if (state_->predecessor) {
    auto pending = pendingPredecessors(state_, FlagcxDeadline::max());
    for (auto it = pending.rbegin(); it != pending.rend(); ++it)
      pollFlagcxState(*it, completion_);
  }
  pollFlagcxState(state_, completion_, deadline);
  const auto observed = state_->snapshot();
  if (observed.exception)
    std::rethrow_exception(observed.exception);
  if (!observed.deviceComplete)
    state_->event.block(state_->slot->device().index());
}
void flagcxWork::blockCurrentStream() {
  waitOnCurrentStream(FlagcxDeadline::max());
}
void flagcxWork::synchronize() {
  synchronizeUntil(FlagcxDeadline::max(), /*hostWait=*/false);
}
void flagcxWork::synchronizeUntil(FlagcxDeadline deadline, bool hostWait) {
  try {
    if (hostWait) {
      // A timed-out host wait cannot retract a consumer stream dependency.
      // Poll after submitting the prefix. Success already proves completion.
      ensureSubmitted(deadline);
      auto pending = pendingPredecessors(state_, deadline);
      while (state_->status() == flagcxExecutionResult::Pending) {
        // The caller's budget limits this walk, not the lifetime of a prefix.
        for (auto it = pending.rbegin(); it != pending.rend(); ++it) {
          if (std::chrono::steady_clock::now() >= deadline)
            break;
          pollFlagcxState(*it, completion_);
        }
        pollFlagcxState(state_, completion_, deadline);
        const bool expired = std::chrono::steady_clock::now() >= deadline;
        if (state_->status() != flagcxExecutionResult::Pending)
          break;
        TORCH_CHECK(!expired, "FlagCX wait budget expired while checking "
                              "communicator health");
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      state_->rethrow();
    } else {
      waitOnCurrentStream(deadline);
    }
  } catch (...) {
    // Early child waits and submission-lock timeouts can be retried.
    const auto result = state_->status();
    if (result == flagcxExecutionResult::Timeout ||
        result == flagcxExecutionResult::Error) {
      try {
        unregisterGraphWorks();
      } catch (...) {
        // Preserve the original execution error even if registry cleanup fails.
      }
    }
    throw;
  }
  unregisterGraphWorks();
}
void flagcxWork::unregisterGraphWorks() {
  // wait_tensor pops one storage. Other outputs still need the original
  // error, or their own stream dependency if the device is still busy.
  const auto status = state_->status();
  if (registration_ == Registration::MultiOutput &&
      (status == flagcxExecutionResult::Timeout ||
       status == flagcxExecutionResult::Error))
    return;
  const bool pending = registration_ != Registration::Single &&
                       status == flagcxExecutionResult::Pending;
  if (needsRegistryCleanupOnWait() ||
      c10d::allow_inflight_collective_as_graph_input()) {
    auto self = c10::intrusive_ptr<Work>::unsafe_reclaim_from_nonowning(this);
    if (!pending || !state_->shelf->deferUnregister(self))
      c10d::unregister_work(self);
  }
  // Never pop unrelated Works registered on the same storage.
  for (const auto &weak : registeredChildren_) {
    if (auto child = weak.lock()) {
      // Explicit batch_isend_irecv consumes the entire batch. A functional
      // wait on one result must leave the other storages independently usable.
      if (registration_ == Registration::ExplicitP2P)
        c10d::unregister_work(child);
      else
        child->unregisterGraphWorks();
    }
  }
}
bool flagcxWork::wait(std::chrono::milliseconds timeout) {
  const auto waitStarted = std::chrono::steady_clock::now();
  const auto deadline =
      std::min(state_->deadline(), flagcxDeadline(waitStarted, timeout));
  const bool hostWait = timeout.count() > 0 || isBarrierOp_ || blockingWait_;
  synchronizeUntil(deadline, hostWait);
  if (hostWait) {
    const auto outcome = state_->snapshot();
    if (!currentWatchdog && outcome.result == flagcxExecutionResult::Success &&
        outcome.deviceComplete && !outcome.completionUncertain) {
      state_->shelf->unstash();
      if (releaseBeforeBarrier_)
        releaseBeforeBarrier_();
    }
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
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
flagcxBackend::flagcxBackend(const c10::intrusive_ptr<::c10d::Store> &store,
                             int rank, int size,
                             c10::intrusive_ptr<Options> options,
                             std::chrono::milliseconds timeout)
    : Backend(rank, size), store_(store),
      options_(options == nullptr ? Options::create() : std::move(options)),
      timeout_(timeout) {
  initializeBackend();
}
#else
flagcxBackend::flagcxBackend(const c10::intrusive_ptr<::c10d::Store> &store,
                             int rank, int size,
                             std::chrono::milliseconds timeout)
    : Backend(rank, size), store_(store), timeout_(timeout) {
  initializeBackend();
}
#endif

void flagcxBackend::initializeBackend() {
  try {
    deviceContext_ = flagcxDeviceContext::create();
    C10D_FLAGCX_CHECK(flagcxDeviceHandleInit(&deviceContext_->handle),
                      std::nullopt);
    C10D_FLAGCX_CHECK(deviceContext_->handle->getDeviceCount(&deviceCount_),
                      std::nullopt);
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

// Keep an open native group on its owning thread through rollback, including
// when the caller drops the PG or exits the thread without ending the region.
struct FlagcxThreadRegions {
  std::unordered_map<flagcxBackend *, std::function<void()>> regions;
  // This sole strong reference survives rollback in the destructor, including
  // a close that becomes pending during thread exit.
  struct Lifetime {};
  std::shared_ptr<Lifetime> lifetime;
  void startGroup(flagcxComm_t comm) {
    // Allocate before opening the group. Error paths only take weak refs.
    if (!lifetime)
      lifetime = std::make_shared<Lifetime>();
    C10D_FLAGCX_CHECK(flagcxGroupStart(comm), std::nullopt);
  }
  ~FlagcxThreadRegions() {
    while (!regions.empty()) {
      auto entry = regions.extract(regions.begin());
      entry.mapped()();
    }
  }
};
static thread_local FlagcxThreadRegions threadRegions;

struct flagcxBackend::ShutdownState {
  // Last resort if registering a failed cleanup itself runs out of memory.
  std::shared_ptr<ShutdownState> emergencyOwner;
  std::atomic<bool> retained{false};
  std::atomic<bool> drained{false};

  // Called after the drain lock has been released, including on a detached
  // joiner. No exception (even from constructing the callback) may escape.
  static void
  retainNoThrow(const std::shared_ptr<ShutdownState> &state) noexcept {
    if (!state || state->retained.exchange(true))
      return;
    try {
      flagcxPendingBackendCleanup::instance().retainBackend(
          {state.get(),
           [state](auto start) {
             return state->retryGroupClose(
                 flagcxDeadline(start, state->timeout));
           },
           [state](auto start) {
             return state->releaseAndNotify(
                 flagcxDeadline(start, state->timeout));
           },
           &state->quarantined});
    } catch (...) {
      // A concurrent explicit shutdown may still finish successfully.
      std::atomic_store(&state->emergencyOwner, state);
      if (state->drained.load())
        std::atomic_store(&state->emergencyOwner,
                          std::shared_ptr<ShutdownState>{});
      try {
        TORCH_WARN("FlagCX could not register cleanup. Resources retained "
                   "until explicit shutdown succeeds or the process exits.");
      } catch (...) {
      }
      return;
    }
    try {
      if (state->quarantined) {
        TORCH_WARN(state->isolationMessage());
      } else {
        TORCH_WARN(
            "FlagCX shutdown incomplete; retry via retry_pending_cleanup "
            "with the same ranks");
      }
    } catch (...) {
    }
  }

  flagcxComm_t pendingGroupClose = nullptr;
  std::weak_ptr<FlagcxThreadRegions::Lifetime> groupOwnerLifetime;
  flagcxComm_t pendingSubmission = nullptr;
  bool acceptedGroup = false;
  std::shared_ptr<flagcxExecutionState> failedGroupBatch;

  // A detached group has no active native boundary. Its requests may still
  // own storage, so it must never receive a recovery fence or be replayed.
  bool groupDetached = false;
  std::atomic<bool> quarantined{false};
  flagcxCloseStepInfo closeFailure{};
  flagcxCloseStepInfo closeStep{};
  c10::intrusive_ptr<::c10d::Store> closeStore;
  std::map<CommKey, std::string> closeKeys;
  std::string isolationMessage() const {
    if (closeFailure.error != flagcxSuccess)
      return c10::str("FlagCX isolated a failed close agreement on rank ",
                      closeFailure.rank, ", phase ", closeFailure.phase,
                      closeFailure.afterLocal ? " after" : " before",
                      " local cleanup, round ", closeFailure.round, ", error ",
                      static_cast<int>(closeFailure.error),
                      ". Resources retained until process exit.");
    if (pendingGroupClose && groupOwnerLifetime.expired())
      return "FlagCX cannot close a native group after its submitting thread "
             "exited. Resources retained until process exit.";
    return groupDetached
               ? "FlagCX isolated a failed host transport. Its resources "
                 "will be retained until process exit."
               : "FlagCX isolated a batch whose device completion cannot be "
                 "verified. Its process group resources will be retained "
                 "until process exit.";
  }
  void retainGroup(flagcxComm_t comm) noexcept {
    flagcxPendingGroupOwner = this;
    pendingGroupClose = comm;
    groupOwnerLifetime = threadRegions.lifetime;
  }
  flagcxComm_t clearPendingGroup() noexcept {
    if (flagcxPendingGroupOwner == this)
      flagcxPendingGroupOwner = nullptr;
    groupOwnerLifetime.reset();
    return std::exchange(pendingGroupClose, nullptr);
  }
  void detachGroup() noexcept {
    clearPendingGroup();
    groupDetached = true;
  }

  // Both callers have joined the watchdog before any owner can leave retry.
  flagcxResult_t drainGroup(FlagcxDeadline deadline) {
    if (groupDetached) {
      quarantined = true;
      return flagcxRemoteError;
    }
    if (pendingGroupClose) {
      if (flagcxPendingGroupOwner != this || currentWatchdog)
        return flagcxInProgress;
      std::unique_lock<flagcxCoreMutex> lock(flagcxTorchCoreMutex(),
                                             std::try_to_lock);
      if (!lock)
        return flagcxInProgress;
      // Do not extend the existing per-call Core lock cap to the full PG
      // timeout. A transport timeout can permanently invalidate a Gloo buffer.
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline)
        return flagcxInProgress;
      flagcxGroupClose close(pendingGroupClose,
                             std::min(deadline, now + std::chrono::seconds(1)));
      const auto result = close.attempt();
      if (close.detached()) {
        detachGroup();
        quarantined = true;
        return flagcxRemoteError;
      }
      if (close.retryable(result))
        return result;
      auto closed = clearPendingGroup();
      if (close.open) {
        failedGroupBatch.reset();
        return flagcxInvalidUsage;
      }
      if (!close.host && result == flagcxInProgress) {
        // The SDK consumed the boundary. Never issue a second GroupEnd.
        pendingSubmission = closed;
      } else if (result != flagcxSuccess || (!close.host && !acceptedGroup)) {
        failedGroupBatch.reset();
        return flagcxInvalidUsage;
      }
    }
    if (pendingSubmission) {
      if (std::chrono::steady_clock::now() >= deadline)
        return flagcxInProgress;
      // A retry must not restart the full PG deadline or replay GroupEnd.
      auto result = queryFlagcxSubmission(pendingSubmission);
      if (result == flagcxInProgress)
        return result;
      pendingSubmission = nullptr;
      if (result != flagcxSuccess || !acceptedGroup) {
        failedGroupBatch.reset();
        return result != flagcxSuccess ? result : flagcxInvalidUsage;
      }
    }
    if (failedGroupBatch) {
      // Only a confirmed close can supply a missing cleanup fence.
      // The original failed Work and its status Future stay terminal.
      const auto &slot = failedGroupBatch->slot;
      const auto &submitted = failedGroupBatch->healthComms;
      if (submitted.size() > 1) {
        // Only pair batches span communicators. Rebuild the missed stream
        // joins for the submitted peers, excluding any unopened groups.
        std::unordered_set<flagcxComm_t> remaining(submitted.begin(),
                                                   submitted.end());
        std::unordered_set<c10::StreamId> joined{slot->torchStream().id()};
        for (const auto &[key, peer] : pairs) {
          if (!remaining.erase(peer))
            continue;
          auto &channel = communicationStreams.at(key);
          if (joined.insert(channel.slot->torchStream().id()).second) {
            channel.peerGroupEnd.record(channel.slot);
            channel.peerGroupEnd.block(slot);
          }
        }
        if (!remaining.empty())
          return flagcxInvalidUsage;
      }
      failedGroupBatch->event.record(slot);
      failedGroupBatch->recordGroupRecoveryFence();
      failedGroupBatch.reset();
    }
    return flagcxSuccess;
  }
  std::shared_ptr<flagcxWorkCompletion> completion;
  std::shared_ptr<flagcxDeviceContext> context;
  int deviceId = 0;
  flagcxComm_t comm = nullptr;
  flagcxPairComms pairs;
  std::map<CommKey, CommunicationStream> communicationStreams;
  std::list<inflightTensorBatch> batches;
  std::timed_mutex drainMutex;
  std::chrono::milliseconds timeout{};
  std::shared_ptr<WatchdogState> watchdog;
  std::thread thread;

  // Called under drainMutex, never on this PG's watchdog.
  bool joinWatchdog(FlagcxDeadline deadline) {
    if (!thread.joinable())
      return true;
    std::unique_lock<std::mutex> lock(watchdog->mutex);
    const auto exited = [&] { return watchdog->exited; };
    if (!watchdog->cv.wait_until(lock, deadline, exited))
      return false;
    lock.unlock();
    thread.join();
    return true;
  }

  flagcxResult_t retryGroupClose(FlagcxDeadline deadline) {
    if (currentWatchdog || flagcxPendingGroupOwner != this)
      return flagcxInProgress;
    std::unique_lock<std::timed_mutex> drain(drainMutex, std::defer_lock);
    if (!drain.try_lock_until(deadline) || !joinWatchdog(deadline))
      return flagcxInProgress;
    c10::DeviceGuard guard(
        c10::Device(flagcxTorchRuntime::deviceType(), deviceId));
    return drainGroup(deadline);
  }

  flagcxResult_t releaseAndNotify(FlagcxDeadline deadline,
                                  bool background = false) {
    if (currentWatchdog == watchdog.get())
      return flagcxInProgress; // A cleanup retry may itself run in a callback.
    std::vector<std::shared_ptr<flagcxExecutionState>> completed;
    CallerShelves::List ready;
    auto releaseShelves = c10::make_scope_exit([&] {
      CallerShelves::instance().release(ready, background || currentWatchdog);
    });
    flagcxResult_t result;
    {
      std::unique_lock<std::timed_mutex> drain(drainMutex, std::defer_lock);
      if (!drain.try_lock_until(deadline) || !joinWatchdog(deadline))
        return flagcxInProgress;
      // Only the watchdog erases these entries; transfer them after join.
      batches.splice(batches.end(), watchdog->batches);
      ready.splice(ready.end(), watchdog->shelves);
      result = release(ready, deadline);
      for (auto &batch : batches)
        if (batch.state->snapshot().deviceComplete)
          completed.push_back(batch.state);
      if (result == flagcxSuccess) {
        batches.clear();
        drained.store(true);
        std::atomic_store(&emergencyOwner, std::shared_ptr<ShutdownState>{});
      }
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

  // Called under drainMutex after joining the watchdog.
  flagcxResult_t release(CallerShelves::List &ready, FlagcxDeadline deadline) {
    if (!context || !context->handle)
      return flagcxSuccess;
    // No other thread may replay GroupEnd. Isolate before device selection
    // so even an unavailable device cannot strand later cleanup entries.
    if (pendingGroupClose && groupOwnerLifetime.expired())
      quarantined = true;
    if (quarantined) {
      if (closeFailure.error != flagcxSuccess)
        return closeFailure.error;
      return groupDetached ? flagcxRemoteError : flagcxInvalidUsage;
    }
    // Device discovery can fail after handle init, before any device is usable.
    c10::OptionalDeviceGuard operationDeviceGuard;
    if (comm || !pairs.empty() || !communicationStreams.empty() ||
        !batches.empty())
      operationDeviceGuard.reset_device(
          c10::Device(flagcxTorchRuntime::deviceType(), deviceId));

    auto result = prepareLocalShutdown(ready, deadline);
    if (result != flagcxSuccess)
      return result;

    return destroyCommunicators(deadline);
  }

private:
  flagcxResult_t prepareLocalShutdown(CallerShelves::List &ready,
                                      FlagcxDeadline deadline) {
    auto groupStatus = drainGroup(deadline);
    if (groupStatus != flagcxSuccess)
      return groupStatus;
    // Only after join and group recovery can a missing fence be final.
    // Check every batch before an earlier recoverable timeout can defer us.
    for (const auto &batch : batches) {
      const auto observed = batch.state->snapshot();
      if (observed.completionUncertain && !observed.canVerifyDrain) {
        quarantined = true;
        return flagcxInvalidUsage;
      }
    }
    for (auto &batch : batches) {
      auto state = batch.state;
      auto observed = state->snapshot();
      if (!state->submitted)
        return flagcxInvalidUsage;
      if (observed.completionUncertain) {
        if (!observed.canVerifyDrain) {
          // A concurrent Work query can revoke a late drain proof.
          quarantined = true;
          return flagcxInvalidUsage;
        }
        try {
          if (!state->event.query() ||
              queryFlagcxHealth(state, completion) != CommHealth::Ready)
            return flagcxInProgress;
        } catch (...) {
          state->disallowLateDrain();
          quarantined = true;
          throw;
        }
        if (!state->recordDrained(/*verifiedFence=*/true)) {
          quarantined = true;
          return flagcxInvalidUsage;
        }
      }
      // Bound any remaining event wait by both shutdown and Work deadlines.
      while (!state->snapshot().deviceComplete) {
        if (state->event.query()) {
          if (!state->recordDrained())
            return flagcxInvalidUsage;
          break;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline || state->timedOut())
          return flagcxInProgress;
        std::this_thread::sleep_until(
            std::min(deadline, now + std::chrono::milliseconds(1)));
      }
      ready.push_back(state->shelf);
    }
    // Our fences cover the submitted work. Other users of the Torch pool
    // stream can keep submitting after the last fence.
    return flagcxSuccess;
  }

  // The ring establishes readiness. CAS resolves the race between a peer
  // completing that ring and another peer suspending a partial exchange.
  flagcxCloseGate_t decideClose(bool cancel) {
    const auto &prefix = closeKeys.at(
        pairs.empty() ? CommKey(deviceId) : CommKey(pairs.begin()->first));
    const auto key = prefix + std::to_string(closeStep.phase) + "/" +
                     std::to_string(closeStep.round);
    // Empty means undecided. A lost reply can hide an accepted commit.
    // Resolve it once immediately. Cancel only if the key is still empty.
    // A second failure leaves this step intact for an explicit retry.
    std::string value;
    try {
      value = closeStore->compareSet(key, "", cancel ? "cancel" : "commit");
    } catch (const std::exception &) {
      value = closeStore->compareSet(key, "", "cancel");
    }
    TORCH_CHECK(value == "commit" || value == "cancel",
                "Invalid FlagCX shutdown decision for ", key);
    return value == "commit" ? flagcxCloseCommit : flagcxCloseCancel;
  }

  flagcxResult_t destroyCommunicators(FlagcxDeadline deadline) {
    using namespace std::chrono;
    auto &step = closeStep;
    for (;;) {
      const bool expired = steady_clock::now() >= deadline;
      // Store calls must not block other PGs behind the Core mutex. Even a
      // partial vote needs cancellation: its outgoing frame may have arrived.
      if (step.gate == flagcxCloseReady ||
          (expired && step.gate == flagcxCloseVoting))
        step.gate = decideClose(expired);
      const bool committed =
          step.gate == flagcxCloseCommit || step.gate == flagcxCloseFinishing;
      if (expired && !committed)
        return flagcxInProgress;

      bool pending = true;
      {
        std::unique_lock<flagcxCoreMutex> core(flagcxTorchCoreMutex(),
                                               std::try_to_lock);
        if (core) {
          // Fence outstanding health queries before retiring the first handle.
          completion->retired = true;
          const bool pair = !pairs.empty();
          if (pair || comm) {
            auto status = flagcxCommDestroyStep(
                pair ? pairs.begin()->second : comm, &step);
            if (step.error != flagcxSuccess) {
              closeFailure = step;
              quarantined = true;
              return step.error;
            }
            if (status == flagcxSuccess) {
              step = {};
              if (pair)
                pairs.erase(pairs.begin());
              else
                comm = nullptr;
              pending = false;
            } else if (status != flagcxInProgress) {
              return status;
            } else {
              // A timeout can lose the CAS while our incoming vote is still
              // partial. Finish that same ring without consulting Store again.
              if (committed && (step.gate == flagcxCloseVoting ||
                                step.gate == flagcxCloseReady))
                step.gate = flagcxCloseCommit;
              pending = !step.advanced;
            }
          }
          if (pairs.empty() && !comm) {
            releaseLocalResources();
            return flagcxSuccess;
          }
        }
      }
      if (pending) {
        auto next = steady_clock::now() + milliseconds(1);
        std::this_thread::sleep_until(committed ? next
                                                : std::min(deadline, next));
      }
    }
  }

  void releaseLocalResources() {
    // Live Works and events keep their slots and device context alive.
    communicationStreams.clear();
    context.reset();
  }
};

std::shared_ptr<flagcxBackend::ShutdownState>
flagcxBackend::makeShutdownState() {
  return std::make_shared<ShutdownState>();
}

void flagcxBackend::shutdown() {
  // Nonpositive timeouts leave ordinary Work waits unlimited. Cleanup still
  // needs a finite budget even when the process group has no Work deadline.
  const auto budget = timeout_.count() > 0 ? timeout_ : kDefaultTimeout;
  const auto deadline =
      flagcxDeadline(std::chrono::steady_clock::now(), budget);
  const bool onWatchdog = currentWatchdog == watchdog_.get();
  auto state = shutdownState_;
  std::exception_ptr groupError;
  {
    // Protect the handoff from submissions and other closers. Never join or
    // run exposed status callbacks under this mutex.
    std::unique_lock<std::recursive_timed_mutex> closing(submissionMutex_,
                                                         std::defer_lock);
    TORCH_CHECK(closing.try_lock_until(deadline),
                "FlagCX shutdown timed out waiting for submissions");
    if (shutdownStarted_) {
      // A callback or deleter in group rollback can reenter on this thread.
      // Only the outer caller may drain until it has handed off all owners.
      if (!state->watchdog || onWatchdog)
        return;
    } else {
      checkCoalescingOwner();
      shutdownStarted_ = true;
      state->closeStore = store_;
      state->completion = workCompletion_;
      state->timeout = budget;
      if (coalescingActive_) {
        if (batchKind_ == BatchKind::Collective && !workCompletion_->unsafe) {
          // Finish accepted operations and post-copies on the owner thread.
          // endCoalescing also publishes the outstanding children's Futures.
          try {
            endCoalescingUntil(deadline);
          } catch (...) {
            groupError = std::current_exception();
          }
        } else {
          resetCoalescing(false, deadline);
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
      state->context = std::move(deviceContext_);
      state->comm = comm_;
      state->pairs.swap(pairComms_);
      state->communicationStreams.swap(communicationStreams_);

      comm_ = nullptr;
      status_ = 0;
      state->watchdog = watchdog_; // Publish the completed handoff.
    }
  }
  // The list is immutable once submissions stop. Every caller can retire
  // its own rank-local registrations, including on a later shutdown retry.
  // Unregister outside locks because tensor deleters can reenter shutdown.
  auto retireRegistrations = c10::make_scope_exit([&]() noexcept {
    if (currentWatchdog)
      return;
    for (const auto &weak : registrationCandidates_) {
      if (auto work = weak.lock()) {
        try {
          if (work->state_->status() != flagcxExecutionResult::Pending)
            c10d::unregister_work(work);
        } catch (...) {
          // Do not replace a native shutdown error.
        }
      }
    }
  });
  if (onWatchdog) {
    // Only a callback initiating shutdown needs a separate joiner. The thread
    // and every resource it touches have already moved out of the backend.
    try {
      std::thread([state, deadline] {
        try {
          if (state->releaseAndNotify(deadline, true) == flagcxSuccess)
            return;
        } catch (...) {
        }
        ShutdownState::retainNoThrow(state);
      }).detach();
    } catch (...) {
      ShutdownState::retainNoThrow(state);
    }
    if (groupError)
      std::rethrow_exception(groupError);
    return;
  }
  auto result = state->releaseAndNotify(deadline);
  if (groupError)
    std::rethrow_exception(groupError);
  TORCH_CHECK(!state->quarantined, state->isolationMessage());
  TORCH_CHECK(result == flagcxSuccess,
              "FlagCX shutdown could not drain resources (",
              static_cast<int>(result), ")");
}

void flagcxBackend::retainFailedShutdown() noexcept {
  ShutdownState::retainNoThrow(shutdownState_);
}

flagcxBackend::~flagcxBackend() { release_resources(); }

void flagcxBackend::release_resources() noexcept {
  // With live grouped children, intrusive_ptr calls this hook on the last
  // strong release. Without weak owners it goes straight to the destructor.
  // The two calls are ordered. Explicit shutdown keeps its retry state.
  if (!shutdownState_)
    return;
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
  }
  shutdownState_.reset();
  release.reset();
  store_.reset();
}

flagcxBackend::CommunicationStream &
flagcxBackend::communicationStream(const CommKey &key) {
  checkSubmissionHealthy();
  auto found = communicationStreams_.find(key);
  if (found != communicationStreams_.end())
    return found->second;
  auto stream = flagcxTorchRuntime::pool(
      c10::Device(flagcxTorchRuntime::deviceType(), deviceId_));
  auto slot = flagcxStreamSlot::create(
      stream, flagcxTorchRuntime::nativeHandle(stream), deviceContext_);
  return communicationStreams_.try_emplace(key, std::move(slot)).first->second;
}
void flagcxBackend::closePrefix(FlagcxDeadline deadline) {
  // Keep only the fence and registrations across the internal region reset.
  // Children get their own Futures now. Only endCoalescing exposes an
  // aggregate.
  FutureStorages deferred;
  lastPrefix_ = endCoalescingUntil(deadline, &deferred);
  coalescedStorages_ = std::move(deferred);
  try {
    startCoalescing();
  } catch (...) {
    resetCoalescing();
    throw;
  }
}

std::shared_ptr<flagcxStreamSlot>
flagcxBackend::prepareCollectiveStream(at::Device device, bool async) {
  initComm(device);
  const auto caller = flagcxTorchRuntime::current(device);
  if (caller.device() != device)
    throw flagcxStreamValidationError(
        "Torch current stream belongs to a different device");
  auto *native = async ? nullptr : flagcxTorchRuntime::nativeHandle(caller);
  // A null default handle can still participate in Torch event ordering.
  const bool usePool =
      async || flagcxTorchRuntime::needsPoolForSync(caller, native);
  auto *channel = usePool ? &communicationStream(deviceId_) : nullptr;
  auto slot =
      selectCollectiveStream(caller, native, channel ? channel->slot : nullptr);
  if (channel)
    channel->waitForInput();
  else
    flagcxTorchRuntime::flush(device);
  // DETAIL compares ranks. Count a logical collective group once, even
  // when a stream change or child wait splits it into local prefixes.
  if (!collectiveBatch_ && !lastPrefix_)
    collectiveSequence_.fetch_add(1, std::memory_order_relaxed);
  return slot;
}
std::shared_ptr<flagcxStreamSlot>
flagcxBackend::selectCollectiveStream(c10::Stream caller, void *native,
                                      std::shared_ptr<flagcxStreamSlot> slot) {
  // Reject invalid side streams before closing or reusing an accepted prefix.
  if (!slot)
    flagcxStreamSlot::checkHandle(caller, native, true);
  auto selected = slot ? slot->torchStream() : caller;
  if (collectiveBatch_) {
    auto previous = (*collectiveBatch_)->state->slot;
    if (previous->torchStream() == selected)
      return previous;
    closePrefix();
    initComm(caller.device());
  }
  if (!slot)
    slot = flagcxStreamSlot::create(caller, native, deviceContext_, true);
  if (lastPrefix_) {
    auto previous = lastPrefix_->state_;
    previous->rethrow();
    if (previous->slot->torchStream() != selected)
      previous->event.block(slot);
  }
  return slot;
}

void flagcxBackend::trackRegistration(
    const c10::intrusive_ptr<flagcxWork> &work) {
  if (registrationCandidates_.size() == registrationCandidates_.capacity()) {
    registrationCandidates_.erase(
        std::remove_if(registrationCandidates_.begin(),
                       registrationCandidates_.end(),
                       [](const auto &weak) { return weak.expired(); }),
        registrationCandidates_.end());
  }
  registrationCandidates_.emplace_back(work);
}

c10::intrusive_ptr<Work>
flagcxBackend::collectiveResult(const c10::intrusive_ptr<flagcxWork> &work,
                                const std::vector<at::Tensor> &outputs,
                                bool async) {
  const bool returnWork = async || work->graphInput_;
  if (returnWork && outputs.size() > 1) {
    auto *first = outputs.front().storage().unsafeGetStorageImpl();
    if (std::any_of(outputs.begin() + 1, outputs.end(),
                    [first](const at::Tensor &t) {
                      return t.storage().unsafeGetStorageImpl() != first;
                    })) {
      work->registration_ = flagcxWork::Registration::MultiOutput;
    }
  }
  // c10d registers graph-input barriers against a temporary dispatch tensor
  // even with no outputs. Functional ops may register outside that mode.
  if (returnWork && (work->graphInput_ || !outputs.empty()))
    trackRegistration(work);
  if (returnWork || coalescingActive_)
    publishWorkFuture(work, outputs);
  // Python waits immediately on non-null synchronous results. Leave that
  // wait to the aggregate unless c10d needs the child for graph registration.
  if (!coalescingActive_ && !async) {
    const auto &slot = work->state_->slot;
    if (work->isBarrierOp_)
      work->wait();
    else if (slot->torchStream() != flagcxTorchRuntime::current(slot->device()))
      work->blockCurrentStream();
  }
  return returnWork ? work : nullptr;
}

void flagcxBackend::validateDevice(at::Device dev) const {
  TORCH_CHECK(dev.type() == flagcxTorchRuntime::deviceType() &&
                  dev.index() >= 0 && dev.index() < deviceCount_,
              "Invalid FlagCX device ", dev, ", visible device count ",
              deviceCount_);
  if (const auto bound = getBoundDeviceId())
    TORCH_CHECK(*bound == dev, "FlagCX device ", dev,
                " conflicts with the process group binding to ", *bound);
  TORCH_CHECK(!boundDevice_ || *boundDevice_ == dev,
              "A FlagCX process group supports one device");
}

void flagcxBackend::bindDevice(at::Device dev) {
  validateDevice(dev);
  if (!boundDevice_)
    boundDevice_ = dev;
  deviceId_ = dev.index();
  C10D_FLAGCX_CHECK(deviceContext_->handle->setDevice(deviceId_), std::nullopt);
}

// Each member advances its own ordinal exactly once per rendezvous. A reader
// arriving before root must wait for this generation's ID, even if a previous
// communicator used the same FLAGCX_COMM_ID. Pair ordinals are peer-local.
static std::string exchangeCommId(::c10d::Store &store, const std::string &key,
                                  int rank, flagcxUniqueId &id) {
  const auto generation = store.add(key + "/rank/" + std::to_string(rank), 1);
  const auto round = key + "/" + std::to_string(generation);
  if (rank == 0) {
    store.set(round,
              std::string(reinterpret_cast<const char *>(&id), sizeof(id)));
  } else {
    const auto payload = store.get(round);
    TORCH_CHECK_WITH(DistBackendError, payload.size() == sizeof(id),
                     "Invalid FlagCX communicator ID for ", round);
    std::memcpy(&id, payload.data(), sizeof(id));
  }
  return "flagcx/close/" + round + "/";
}

void flagcxBackend::initComm(at::Device dev) {
  checkCoalescingOwner();
  checkSubmissionHealthy();
  bindDevice(dev);
  if (status_ == 0) {
    // A failed InitRank may still return an owner that only shutdown may
    // release. Never re-enter InitRank with that handle as the output slot.
    try {
      flagcxUniqueId uniqueId{};
      if (rank_ == 0)
        C10D_FLAGCX_CHECK(flagcxGetUniqueId(&uniqueId), std::nullopt);
      if (size_ > 1)
        shutdownState_->closeKeys[deviceId_] =
            exchangeCommId(*store_, "flagcx/unique_id/" + std::to_string(size_),
                           rank_, uniqueId);
      C10D_FLAGCX_CHECK(flagcxCommInitRank(&comm_, size_, &uniqueId, rank_),
                        std::nullopt);
      TORCH_CHECK(comm_, "FlagCX InitRank returned no communicator");
    } catch (...) {
      workCompletion_->unsafe = true;
      throw;
    }
    status_ = 1;
  }
  if (coalescingActive_ && batchKind_ == BatchKind::None) {
    batchKind_ = BatchKind::Collective;
    int isHomo = 0;
    C10D_FLAGCX_CHECK(flagcxIsHomoComm(comm_, &isHomo), std::nullopt);
    // Heterogeneous DAG/C2C runners reject collectives inside native groups.
    // They still share the same logical batch/fence, with individual submits.
    if (isHomo && usePairComm_) {
      threadRegions.startGroup(comm_);
      nativeGroupOwner = this;
      collectiveGroupOpen_ = true;
    }
  }
}

void flagcxBackend::initComm() {
  initComm(boundDevice_.value_or(flagcxTorchRuntime::currentDevice()));
}

flagcxComm_t flagcxBackend::getOrCreatePairComm(int peer) {
  checkSubmissionHealthy();
  const auto ranks = pairKey(peer);
  if (auto it = pairComms_.find(ranks); it != pairComms_.end())
    return it->second;

  const int numRanks = (rank_ == peer) ? 1 : 2;
  const int p2pRank = (rank_ == ranks.first) ? 0 : 1;
  // Reserve the owner slot before InitRank can return a partial handle.
  auto slot = pairComms_.emplace(ranks, nullptr).first;
  try {
    flagcxUniqueId uniqueId{};
    // Generating a default ID starts a bootstrap listener. Only root uses it.
    if (p2pRank == 0)
      C10D_FLAGCX_CHECK(flagcxGetUniqueId(&uniqueId), std::nullopt);
    if (numRanks == 2) {
      const auto key = "flagcx/p2p/" + std::to_string(ranks.first) + ":" +
                       std::to_string(ranks.second) + "/uniqueId";
      shutdownState_->closeKeys[ranks] =
          exchangeCommId(*store_, key, p2pRank, uniqueId);
    }
    C10D_FLAGCX_CHECK(
        flagcxCommInitRank(&slot->second, numRanks, &uniqueId, p2pRank),
        std::nullopt);
    TORCH_CHECK(slot->second, "FlagCX InitRank returned no pair communicator");
    return slot->second;
  } catch (...) {
    if (!slot->second)
      pairComms_.erase(slot);
    workCompletion_->unsafe = true;
    throw;
  }
}

void flagcxBackend::CommunicationStream::waitForInput() {
  auto device = slot->device();
  if (flagcxTorchRuntime::current(device) == slot->torchStream()) {
    flagcxTorchRuntime::flush(device);
    return;
  }
  inputReady.record(device.index());
  inputReady.block(slot);
}

void flagcxBackend::groupEnd(bool waitForSubmission,
                             FlagcxDeadline callerDeadline,
                             std::unique_lock<flagcxCoreMutex> core) {
  auto batch = collectiveBatch_;
  closeNativeGroup(comm_, batch ? (*batch)->state : nullptr, waitForSubmission,
                   callerDeadline, std::move(core));
}

void flagcxBackend::closeNativeGroup(
    flagcxComm_t comm, const std::shared_ptr<flagcxExecutionState> &state,
    bool waitForSubmission, FlagcxDeadline callerDeadline,
    std::unique_lock<flagcxCoreMutex> core) {
  using Clock = std::chrono::steady_clock;
  const auto deadline =
      std::min(callerDeadline, state ? state->deadline()
                                     : flagcxDeadline(Clock::now(), timeout_));
  flagcxResult_t failure = flagcxSuccess;
  auto retainOpenGroup = [&] {
    shutdownState_->retainGroup(comm);
    shutdownState_->failedGroupBatch = state;
    shutdownState_->acceptedGroup = waitForSubmission;
  };
  try {
    if (!core.owns_lock()) {
      core = std::unique_lock<flagcxCoreMutex>(flagcxTorchCoreMutex(),
                                               std::defer_lock);
      if (deadline == FlagcxDeadline::max()) {
        core.lock();
      } else if (!core.try_lock_until(deadline)) {
        // GroupStart succeeded but the owner thread has not called GroupEnd.
        retainOpenGroup();
        throw FlagcxSubmissionTimeout(
            {__func__, __FILE__, __LINE__},
            "FlagCX timed out acquiring the core lock for GroupEnd");
      }
    }
    flagcxGroupClose close(comm, deadline);
    for (;;) {
      flagcxP2PTrace("flagcxGroupEnd begin");
      auto result = close.attempt();
      core.unlock();
      flagcxP2PTrace("flagcxGroupEnd end", -1, result);
      if (close.detached()) {
        shutdownState_->detachGroup();
        if (close.timedOut() && failure == flagcxSuccess)
          throw FlagcxSubmissionTimeout(
              {__func__, __FILE__, __LINE__},
              "FlagCX HostRunner transport timed out");
        if (failure == flagcxSuccess)
          failure = result;
        break;
      }
      if (!close.retryable(result)) {
        TORCH_CHECK(!close.open,
                    "An outer native group still owns FlagCX submissions");
        if (close.host && result == flagcxSuccess) {
          shutdownState_->clearPendingGroup();
          shutdownState_->failedGroupBatch =
              (failure != flagcxSuccess || !waitForSubmission) ? state
                                                               : nullptr;
        }
        if (!close.host && result == flagcxInProgress && waitForSubmission) {
          result = awaitFlagcxSubmission(comm, deadline);
          if (result == flagcxInProgress) {
            // GroupEnd consumed this boundary. Shutdown can poll it without
            // replaying the group or starting any remaining peers.
            if (state && failure == flagcxSuccess) {
              shutdownState_->pendingSubmission = comm;
              shutdownState_->acceptedGroup = true;
              shutdownState_->failedGroupBatch = state;
            }
            throw FlagcxSubmissionTimeout({__func__, __FILE__, __LINE__},
                                          "FlagCX group submission timed out");
          }
        }
        if (failure == flagcxSuccess)
          failure = result;
        break;
      }
      // The transport or a deferred copy still owns buffers on this thread.
      // Keep the boundary even when the caller unwinds or drops its Work.
      retainOpenGroup();
      if (failure != flagcxSuccess)
        break; // One cleanup attempt after a hard error. Preserve that error.
      if (close.timedOut())
        throw FlagcxSubmissionTimeout({__func__, __FILE__, __LINE__},
                                      "FlagCX HostRunner transport timed out");
      if (result != flagcxInProgress)
        failure = result;
      else
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      if (deadline == FlagcxDeadline::max()) {
        core.lock();
      } else if (Clock::now() >= deadline || !core.try_lock_until(deadline)) {
        if (failure != flagcxSuccess)
          break;
        throw FlagcxSubmissionTimeout(
            {__func__, __FILE__, __LINE__},
            "FlagCX HostRunner group close timed out");
      }
    }
    TORCH_CHECK_WITH(DistBackendError, failure == flagcxSuccess,
                     "FlagCX group submission failed: ",
                     getFlagcxErrorDetailStr(failure, std::nullopt));
  } catch (const FlagcxSubmissionTimeout &) {
    workCompletion_->unsafe = true;
    if (state)
      state->finish(flagcxExecutionResult::Timeout, std::current_exception(),
                    true);
    throw;
  } catch (...) {
    workCompletion_->unsafe = true;
    throw;
  }
}

// Single-call groups and multi-call coalescing use the same close protocol.
// Once close starts, any unconsumed boundary is owned by ShutdownState.
struct flagcxBackend::flagcxNativeGroup {
  flagcxNativeGroup(flagcxBackend &pg, flagcxComm_t comm,
                    std::shared_ptr<flagcxExecutionState> state,
                    FlagcxDeadline deadline = FlagcxDeadline::max())
      : pg_(pg), comm_(comm), state_(std::move(state)), deadline_(deadline) {
    threadRegions.startGroup(comm_);
  }
  flagcxNativeGroup(const flagcxNativeGroup &) = delete;
  flagcxNativeGroup &operator=(const flagcxNativeGroup &) = delete;
  ~flagcxNativeGroup() noexcept {
    if (open_) {
      try {
        close(false);
      } catch (...) {
        // Preserve the original submission exception.
      }
    }
  }
  void close(bool wait = true) {
    open_ = false;
    pg_.closeNativeGroup(comm_, state_, wait, deadline_);
  }

private:
  flagcxBackend &pg_;
  flagcxComm_t comm_;
  std::shared_ptr<flagcxExecutionState> state_;
  const FlagcxDeadline deadline_;
  bool open_ = true;
};

void flagcxBackend::checkSubmissionHealthy() {
  TORCH_CHECK(!flagcxPendingGroupOwner,
              "A FlagCX group still requires owner-thread cleanup");
  TORCH_CHECK(
      !nativeGroupOwner || nativeGroupOwner == this,
      "Another FlagCX backend owns an open native group on this thread");

  TORCH_CHECK(
      !shutdownStarted_ && deviceContext_ && deviceContext_->handle,
      "This FlagCX backend has been shut down; it cannot submit more work");
  TORCH_CHECK(!workCompletion_->unsafe,
              "A previous FlagCX batch failed after submission; this "
              "backend cannot safely submit more work");
}

void flagcxBackend::prepareSubmission() {
  checkSubmissionHealthy();
  if (currentWatchdog)
    return;
  CallerShelves::List ready;
  {
    std::lock_guard<std::mutex> lock(watchdog_->mutex);
    ready.splice(ready.end(), watchdog_->shelves);
  }
  CallerShelves::instance().release(ready, false);
  // A last Storage reference can run a deleter that reenters shutdown().
  // Revalidate before taking any stream, communicator or batch references.
  checkCoalescingOwner();
  checkSubmissionHealthy();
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

// Only the watchdog writes the trace counters, outside the queue and Core
// locks. Reuse its poll, including when Python has already entered y.cpu().
void flagcxBackend::inflightTensorBatch::tracePoll(
    const char *health) noexcept {
  const auto observed = state->snapshot();
  const auto now = std::chrono::steady_clock::now();
  if (observed.result == flagcxExecutionResult::Pending && now < nextTrace &&
      observed.fenceReady == tracedReady && lastHealth &&
      std::strcmp(lastHealth, health) == 0)
    return;
  const char *status = "pending";
  switch (observed.result) {
    case flagcxExecutionResult::Success:
      status = "success";
      break;
    case flagcxExecutionResult::Timeout:
      status = "timeout";
      break;
    case flagcxExecutionResult::Error:
      status = "error";
      break;
    case flagcxExecutionResult::Pending:
      break;
  }
  std::fprintf(stderr,
               "[P2P rank=%d mode=%c] watchdog event=%s health=%s Work=%s\n",
               traceRank, traceMode, observed.fenceReady ? "ready" : "pending",
               health, status);
  std::fflush(stderr);
  lastHealth = health;
  tracedReady = observed.fenceReady;
  nextTrace = now + std::chrono::seconds(30);
  if (observed.result != flagcxExecutionResult::Pending)
    traceMode = 0;
}

void flagcxBackend::WatchdogState::run(
    std::shared_ptr<flagcxWorkCompletion> lifetime,
    c10::Device device) noexcept {
  currentWatchdog = this;
  // New threads do not inherit the submitting thread's current device.
  c10::OptionalDeviceGuard guard;
  try {
    guard.reset_device(device);
  } catch (...) {
    std::unique_lock<std::mutex> lock(mutex);
    startupError = std::current_exception();
    lifetime->unsafe = true;
    // No further enqueues are allowed. Shutdown takes the list after join.
    // Invoke status callbacks outside the watchdog mutex.
    lock.unlock();
    for (const auto &batch : batches) {
      try {
        batch.state->finish(flagcxExecutionResult::Error, startupError, true,
                            flagcxExecutionState::Fence::RecordedOnRollback);
      } catch (...) {
        // Continue failing the other Works if a state transition fails.
      }
    }
    lock.lock();
    exited = true;
    cv.notify_all();
    return;
  }
  std::unique_lock<std::mutex> lock(mutex);
  for (;;) {
    bool pending = false;
    // Only this worker removes entries. Appends during polling must not
    // postpone the next deadline check for earlier batches indefinitely.
    auto it = batches.begin();
    for (auto remaining = batches.size(); remaining > 0; --remaining) {
      auto state = it->state;
      lock.unlock();
      const char *health = "not-observed";
      pollFlagcxState(state, lifetime, FlagcxDeadline::max(),
                      it->traceMode ? &health : nullptr);
      if (it->traceMode)
        it->tracePoll(health);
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
    // A notification for newly appended work may have arrived while unlocked.
    if (it != batches.end())
      continue;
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
flagcxBackend::prepareTensorBatch(const std::shared_ptr<flagcxStreamSlot> &slot,
                                  std::chrono::milliseconds opTimeout) {
  checkSubmissionHealthy();
  const auto deadline =
      flagcxDeadline(std::chrono::steady_clock::now(),
                     opTimeout == kUnsetTimeout ? timeout_ : opTimeout);
  if (batchKind_ == BatchKind::Collective && collectiveBatch_) {
    (*collectiveBatch_)->state->tightenDeadline(deadline);
    return *collectiveBatch_;
  }
  auto state =
      std::make_shared<flagcxExecutionState>(slot, nextBatchSequence_++);
  state->submissionGate = std::shared_ptr<std::atomic<bool>>(
      workCompletion_, &workCompletion_->unsafe);
  state->tightenDeadline(deadline);
  if (lastPrefix_) {
    state->predecessor = lastPrefix_->state_;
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
void flagcxBackend::finishTensorBatch(inflightTensorIter batch, bool force) {
  if (batch->state->snapshot().completionUncertain) {
    batch->state->rethrow();
    TORCH_CHECK(false, "Cannot complete an uncertain FlagCX batch");
  }
  if (batchKind_ == BatchKind::Collective && !force)
    return;
  auto state = batch->state;
  try {
    if (batchKind_ == BatchKind::P2P) {
      batch->traceMode = flagcxP2PTraceMode();
      batch->traceRank = rank_;
      flagcxP2PTrace("completion event record begin");
    }
    state->event.record(state->slot);
    if (batchKind_ == BatchKind::P2P)
      flagcxP2PTrace("completion event recorded");
    state->submitted = true;
    std::lock_guard<std::mutex> lock(watchdog_->mutex);
    if (watchdog_->startupError)
      std::rethrow_exception(watchdog_->startupError);
    if (!watchdogThread_.joinable())
      watchdogThread_ = std::thread(&WatchdogState::run, watchdog_,
                                    workCompletion_, state->slot->device());
    watchdog_->batches.splice(watchdog_->batches.end(), inflightTensorBatches_,
                              batch);
  } catch (...) {
    // A watchdog startup failure leaves a fence that shutdown can verify
    // together with communicator health. A failed event record does not.
    workCompletion_->unsafe = true;
    const auto fence = state->submitted.load()
                           ? flagcxExecutionState::Fence::RecordedOnRollback
                           : flagcxExecutionState::Fence::Unspecified;
    state->finish(flagcxExecutionResult::Error, std::current_exception(), true,
                  fence);
    throw;
  }
  watchdog_->cv.notify_one();
}
void flagcxBackend::finishTensorBatchOnError(
    inflightTensorIter batch, bool mayHaveSubmitted,
    flagcxExecutionResult result) noexcept {
  auto state = batch->state;
  const bool uncertain = mayHaveSubmitted || state->submissionStarted;
  const bool isP2P = p2pBatch_ && *p2pBatch_ == batch;
  const bool notifyChildren = isP2P && !groupedChildren_.empty();
  if (isP2P)
    p2pBatch_.reset();
  if (uncertain) {
    workCompletion_->unsafe = true;
  } else {
    // Both status callbacks and storage deleters can reenter shutdown().
    // Unlink first and keep the state alive until after the lock is released.
    if (collectiveBatch_ && *collectiveBatch_ == batch)
      collectiveBatch_.reset();
    std::lock_guard<std::mutex> lock(watchdog_->mutex);
    inflightTensorBatches_.erase(batch);
  }
  if (uncertain || notifyChildren) {
    auto error = std::current_exception();
    try {
      if (!error)
        error = std::make_exception_ptr(std::runtime_error(
            uncertain ? "FlagCX submission completion is uncertain"
                      : "FlagCX P2P group aborted before submission"));
    } catch (...) {
      error = std::current_exception();
    }
    try {
      state->finish(result, error, uncertain);
    } catch (...) {
      // A cleanup path must retain owners even if allocating an exception
      // fails.
    }
  }
  if (!uncertain)
    state->shelf->unstash();
}
flagcxBackend::retainedTensorBatch::retainedTensorBatch(
    flagcxBackend &backend, const std::shared_ptr<flagcxStreamSlot> &slot,
    std::chrono::milliseconds opTimeout)
    : backend_(backend), batch_(backend.prepareTensorBatch(slot, opTimeout)) {}
flagcxBackend::retainedTensorBatch::~retainedTensorBatch() noexcept {
  if (finished_)
    return;
  if (stage_ != Native && batch_->state->submissionStarted) {
    // A previous child owns the native prefix. ChildGuard closes it before
    // recording one rollback fence that also covers any new local copies.
    return;
  }
  if (stage_ == Staging) {
    // Only local Torch copies were attempted. No CCL boundary owns these
    // buffers. Track their stream fence even if the copy itself threw.
    if (backend_.collectiveBatch_ && *backend_.collectiveBatch_ == batch_)
      backend_.collectiveBatch_.reset();
    batch_->state->healthComms.clear();
    try {
      backend_.finishTensorBatch(batch_, true);
    } catch (...) {
      // finishTensorBatch preserves the owner if recording the fence fails.
    }
    return;
  }
  backend_.finishTensorBatchOnError(batch_, false);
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
// The CCL sees only a pointer and a count. Match the logical element order
// of the contiguous rank slices used on the other side of the collective.
at::Tensor
flagcxBackend::retainedTensorBatch::contiguousBuffer(const at::Tensor &tensor,
                                                     bool forceStaging) {
  if (!forceStaging && !requiresStaging(tensor))
    return tensor;
  c10::StreamGuard guard(batch_->state->slot->torchStream());
  auto buffer =
      at::empty(tensor.sizes(), tensor.options(), at::MemoryFormat::Contiguous);
  add(buffer);
  return buffer;
}
at::Tensor
flagcxBackend::retainedTensorBatch::packInput(const at::Tensor &tensor) {
  auto buffer = contiguousBuffer(tensor);
  if (!buffer.is_same(tensor)) {
    markStaging();
    copyRetainedTensor(buffer, tensor, batch_->state->slot);
  }
  return buffer;
}
c10::intrusive_ptr<Work> flagcxBackend::retainedTensorBatch::finish(
    const c10::intrusive_ptr<flagcxWork> &work,
    const std::vector<at::Tensor> &outputs, bool async) {
  finished_ = true;
  backend_.finishTensorBatch(batch_);
  return backend_.collectiveResult(work, outputs, async);
}
void flagcxBackend::publishWorkFuture(
    const c10::intrusive_ptr<flagcxWork> &work,
    const std::vector<at::Tensor> &outputs, FutureStorages storages) {
  if (coalescingActive_) {
    // Child results are published only after GroupEnd. Preserve the submitted
    // views just as the deferred post-copies do, even across a caller set_().
    work->outputs_ = outputs;
    GroupedChild child{c10::weak_intrusive_ptr<flagcxWork>(work), {}};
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
          // A P2P prefix may omit a matching peer. Only endCoalescing
          // may submit this group and join all participating streams.
          TORCH_CHECK(!pg->p2pBatch_ || (*pg->p2pBatch_)->state != state,
                      "Cannot wait on grouped P2P before endCoalescing");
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
  for (const auto &tensor : outputs)
    storages.push_back(tensor.storage().getWeakStorageImpl());
  // Future derives the event device from live storages. A child wait can
  // release even the last temporary (e.g. a grouped barrier marker). Pin one
  // live storage through markCompleted or supply a carrier for an empty result.
  c10::Storage eventStorage;
  if (outputs.empty()) {
    for (const auto &storage : storages) {
      eventStorage = c10::Storage(storage.lock());
      if (eventStorage)
        break;
    }
    if (!eventStorage) {
      // A standalone barrier already owns a marker on this device.
      eventStorage = state->shelf->pinFirstStorage();
      if (!eventStorage) {
        auto carrier = at::empty(
            {1},
            at::TensorOptions().device(state->slot->device()).dtype(at::kByte));
        eventStorage = carrier.storage();
        flagcxTorchRuntime::record(eventStorage.data_ptr(),
                                   state->slot->torchStream());
      }
      storages.push_back(eventStorage.getWeakStorageImpl());
    }
  }
  work->future_ = c10::make_intrusive<c10::ivalue::Future>(
      c10::ListType::create(c10::TensorType::get()),
      std::vector<c10::Device>{state->slot->device()});
  flagcxTorchRuntime::flush(state->slot->device());
  work->future_->markCompleted(c10::IValue(outputs), std::move(storages));
  if (work->future_->hasError())
    work->future_->value();
}

void flagcxBackend::checkCoalescingOwner() const {
  TORCH_CHECK(!coalescingActive_ ||
                  coalescingOwner_ == std::this_thread::get_id(),
              "FlagCX coalescing region belongs to another thread");
}
void flagcxBackend::resetCoalescing(bool fenceAcceptedPrefix,
                                    FlagcxDeadline deadline) noexcept {
  // Mode D can fail between native GroupStart and the Python end call.
  // Hand the open world group and its shelf to the existing rollback path.
  if (batchKind_ == BatchKind::P2P && nativeGroupOwner == this) {
    collectiveGroupOpen_ = true;
    collectiveBatch_ = std::exchange(p2pBatch_, std::nullopt);
  }
  c10::OptionalDeviceGuard rollbackDevice;
  if (collectiveGroupOpen_) {
    try {
      rollbackDevice.reset_device(boundDevice_.value());
    } catch (...) {
      // No native close was attempted. Transfer the boundary to shutdown
      // before failing the children, so callbacks cannot reuse this thread.
      shutdownState_->retainGroup(comm_);
      shutdownState_->acceptedGroup =
          fenceAcceptedPrefix && !workCompletion_->unsafe;
      auto batch = collectiveBatch_;
      if (batch && (*batch)->state->submissionStarted)
        shutdownState_->failedGroupBatch = (*batch)->state;
      workCompletion_->unsafe = true;
      collectiveGroupOpen_ = false;
    }
  }
  pendingP2POps_.clear();
  if (p2pBatch_)
    finishTensorBatchOnError(*p2pBatch_, false);
  abortCollectiveGroup(fenceAcceptedPrefix, deadline);
  collectivePostCopies_.clear();
  if (nativeGroupOwner == this)
    nativeGroupOwner = nullptr;
  // Successful publication transfers these registrations to the aggregate.
  // Any children still here have no aggregate wait to retire them. This is
  // independent of retaining device resources after a partial submission.
  auto abandon = [](const c10::intrusive_ptr<flagcxWork> &child) noexcept {
    try {
      if (!child->publicationFinished_.load(std::memory_order_acquire) ||
          child->publicationError_) {
        c10d::unregister_work(child);
        return;
      }
      // get_future() can publish a prefix without ordering the consumer
      // stream. Even a single output still needs its wait_tensor dependency.
      const auto &state = child->state_;
      if (state->status() == flagcxExecutionResult::Pending)
        state->shelf->deferUnregister(child);
      // Completion may have raced with attaching to the shelf. Keep errors
      // observable until wait or shutdown, as for multi-output children.
      if (state->status() == flagcxExecutionResult::Success)
        c10d::unregister_work(child);
    } catch (...) {
      // Registry cleanup must not replace the original submission error.
    }
  };
  // A child's last Tensor can run a deleter that reenters shutdown. Detach
  // the children and finish resetting the region before releasing them.
  auto abandoned = std::move(groupedChildren_);
  for (const auto &entry : abandoned) {
    if (auto child = entry.work.lock()) {
      if (child->graphInput_ || batchKind_ == BatchKind::P2P)
        abandon(child);
    }
  }
  if (lastPrefix_) {
    for (const auto &weak : lastPrefix_->registeredChildren_) {
      if (auto child = weak.lock())
        abandon(child);
    }
  }
  lastPrefix_.reset();
  coalescedStorages_.clear();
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
    backend_.prepareSubmission();
  } catch (...) {
    if (backend_.coalescingActive_)
      backend_.resetCoalescing();
    throw;
  }
}
std::shared_ptr<flagcxStreamSlot>
flagcxBackend::ChildGuard::prepareCollective(at::Device device, bool async) {
  backend_.validateDevice(device);
  TORCH_CHECK(backend_.batchKind_ != BatchKind::P2P,
              "Cannot mix collective and P2P in one FlagCX coalescing region");
  // Only a group we own defers copy-back and completion until GroupEnd.
  const bool ownsNativeGroup =
      nativeGroupOwner == &backend_ && backend_.collectiveGroupOpen_;
  TORCH_CHECK(
      ownsNativeGroup || !flagcxGroupIsOpen(),
      "Cannot submit a FlagCX collective inside an external native group");
  beginSubmission();
  operationDeviceGuard_.reset_device(device);
  try {
    auto slot = backend_.prepareCollectiveStream(device, async);
    // Until this child calls the CCL, earlier accepted operations can still
    // be closed and fenced. A failed native attempt sets the unsafe flag.
    canFencePrefix_ = true;
    return slot;
  } catch (const flagcxStreamValidationError &) {
    // Only our pre-enqueue checks prove that this child touched no buffers.
    // SDK, GroupEnd and event errors must keep the conservative rollback.
    canFencePrefix_ = true;
    throw;
  }
}
flagcxBackend::ChildGuard::~ChildGuard() noexcept {
  if (backend_.coalescingActive_ && std::uncaught_exceptions() > exceptions_)
    backend_.resetCoalescing(/*fenceAcceptedPrefix=*/canFencePrefix_);
}

void flagcxBackend::startCoalescing() {
  std::lock_guard submission(submissionMutex_);
  checkCoalescingOwner();
  prepareSubmission();
  TORCH_CHECK(!coalescingActive_, "Nested FlagCX coalescing is not supported");
  auto owner =
      c10::intrusive_ptr<flagcxBackend>::unsafe_reclaim_from_nonowning(this);
  threadRegions.regions.emplace(this, [owner] { owner->abortCoalescing(); });
  coalescingOwner_ = std::this_thread::get_id();
  coalescingActive_ = true;
  batchKind_ = BatchKind::None;
  // Diagnostic D reproduces main's heterogeneous submission timing only.
  // Keep the current streams, shelf, completion event and aggregate Future.
  if (flagcxP2PTraceMode() == 'D') {
    try {
      TORCH_CHECK(!usePairComm_ && comm_ && !flagcxGroupIsOpen(),
                  "P2P diagnostic D requires an ungrouped hetero communicator");
      c10::OptionalDeviceGuard device(boundDevice_);
      flagcxP2PTrace("GroupStart begin");
      threadRegions.startGroup(comm_);
      nativeGroupOwner = this;
      batchKind_ = BatchKind::P2P;
      flagcxP2PTrace("GroupStart end");
    } catch (...) {
      resetCoalescing();
      throw;
    }
  }
}
static void checkP2PGroup() {
  TORCH_CHECK(!flagcxGroupIsOpen(),
              "Cannot submit FlagCX P2P inside an external native group");
}

void flagcxBackend::beginP2PBatch(ChildGuard &child) {
  TORCH_CHECK(batchKind_ != BatchKind::Collective && !lastPrefix_,
              "Cannot mix collective and P2P in one FlagCX coalescing region");
  child.beginSubmission();
  if (coalescingActive_)
    batchKind_ = BatchKind::P2P;
}
void flagcxBackend::abortCollectiveGroup(bool fenceAcceptedPrefix,
                                         FlagcxDeadline deadline) noexcept {
  if (std::exchange(collectiveGroupOpen_, false)) {
    try {
      // Verify a pending close only when every native submit returned.
      groupEnd(fenceAcceptedPrefix && !workCompletion_->unsafe, deadline);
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
            std::runtime_error("FlagCX group was aborted"));
        state->event.record(state->slot);
        state->finish(flagcxExecutionResult::Error, error, true,
                      flagcxExecutionState::Fence::RecordedOnRollback);
      } catch (...) {
        finishTensorBatchOnError(batch, true);
      }
    } else {
      finishTensorBatchOnError(batch, false);
    }
  }
}
void flagcxBackend::copyAfterCollective(
    at::Tensor dst, at::Tensor src,
    const std::shared_ptr<flagcxStreamSlot> &slot) {
  if (collectiveGroupOpen_) {
    // Preserve the submitted views even if the caller rebinds a TensorImpl.
    collectivePostCopies_.emplace_back(
        [dst = dst.detach(), src = src.detach(), slot] {
          copyRetainedTensor(dst, src, slot);
        });
  } else {
    copyRetainedTensor(dst, src, slot);
  }
}
// Normally only the owner closing the logical batch submits its saved views.
void flagcxBackend::submitP2PBatch(inflightTensorIter batch,
                                   FlagcxDeadline deadline) {
  checkSubmissionHealthy();
  if (nativeGroupOwner == this) {
    // D submitted each child inline. The close protocol owns any retry.
    nativeGroupOwner = nullptr;
    flagcxP2PTrace("GroupEnd begin");
    closeNativeGroup(comm_, batch->state, true, deadline);
    flagcxP2PTrace("GroupEnd end");
    return;
  }
  // The caller may have opened an external group after queuing the last peer.
  checkP2PGroup();
  auto ops = std::move(pendingP2POps_);
  auto state = batch->state;
  deadline = std::min(deadline, state->deadline());
  auto submit = [&](flagcxComm_t comm, size_t begin, size_t end) {
    std::unique_lock<flagcxCoreMutex> core(flagcxTorchCoreMutex(),
                                           std::defer_lock);
    if (deadline == FlagcxDeadline::max()) {
      core.lock();
    } else if (!core.try_lock_until(deadline)) {
      // Earlier peer groups closed successfully. Shutdown can join their
      // streams and record a recovery fence without replaying GroupEnd.
      if (begin != 0)
        shutdownState_->failedGroupBatch = state;
      throw FlagcxSubmissionTimeout(
          {__func__, __FILE__, __LINE__},
          "FlagCX timed out acquiring the core lock for GroupStart");
    }
    if (usePairComm_)
      state->healthComms.push_back(comm);
    flagcxP2PTrace("GroupStart begin");
    flagcxNativeGroup group(*this, comm, state, deadline);
    core.unlock();
    flagcxP2PTrace("GroupStart end");
    state->submissionStarted = true;
    for (size_t i = begin; i < end; ++i)
      ops[i].submit(comm);
    flagcxP2PTrace("GroupEnd begin");
    group.close();
    flagcxP2PTrace("GroupEnd end");
  };
  if (!usePairComm_) {
    // The world communicator must see sends and receives in caller order.
    submit(comm_, 0, ops.size());
    return;
  }
  std::stable_sort(ops.begin(), ops.end(), [](const auto &a, const auto &b) {
    return a.peer < b.peer;
  });
  // Join on the first participating stream without initializing a world comm.
  auto slot = communicationStreams_.at(pairKey(ops.front().peer)).slot;
  state->slot = slot;
  state->healthComms.clear();
  std::vector<flagcxEvent *> peerEnds;
  for (size_t i = 0; i < ops.size();) {
    const int peer = ops[i].peer;
    auto comm = getOrCreatePairComm(peer);
    const auto begin = i;
    while (i < ops.size() && ops[i].peer == peer)
      ++i;
    submit(comm, begin, i);
    auto &channel = communicationStreams_.at(pairKey(peer));
    if (channel.slot->torchStream() != slot->torchStream()) {
      channel.peerGroupEnd.record(channel.slot);
      peerEnds.push_back(&channel.peerGroupEnd);
    }
  }
  // Different keys can borrow the same underlying Torch pool stream.
  for (auto end : peerEnds)
    end->block(slot);
}
c10::intrusive_ptr<Work> flagcxBackend::endCoalescing() {
  return endCoalescingUntil(FlagcxDeadline::max());
}
c10::intrusive_ptr<flagcxWork>
flagcxBackend::endCoalescingUntil(FlagcxDeadline deadline,
                                  FutureStorages *deferred) {
  std::lock_guard submission(submissionMutex_);
  checkCoalescingOwner();
  TORCH_CHECK(coalescingActive_, "endCoalescing without startCoalescing");
  // A child wait can time out before admission. Leave the region intact so
  // its owner can still close it, including all deferred copies and Futures.
  std::unique_lock<flagcxCoreMutex> core(flagcxTorchCoreMutex(),
                                         std::defer_lock);
  // Shutdown must transfer a timed-out boundary to pendingGroupClose. Let
  // closeNativeGroup do the timed acquisition in that case.
  if (!shutdownStarted_ && collectiveGroupOpen_ &&
      deadline != FlagcxDeadline::max()) {
    TORCH_CHECK(core.try_lock_until(deadline),
                "FlagCX wait timed out acquiring the core lock for GroupEnd");
  }
  auto cleanup = c10::make_scope_exit(
      [&]() noexcept { resetCoalescing(false, deadline); });
  if (batchKind_ == BatchKind::None) {
    // The last child wait may already have closed the final native group.
    if (lastPrefix_) {
      coalescingActive_ = false;
      publishWorkFuture(lastPrefix_, {}, std::move(coalescedStorages_));
    }
    return std::move(lastPrefix_);
  }
  if (batchKind_ == BatchKind::P2P && !p2pBatch_)
    return nullptr;
  c10::OptionalDeviceGuard operationDeviceGuard(boundDevice_);
  c10::intrusive_ptr<flagcxWork> work;
  FutureStorages storages;
  auto finishGroup = [&](std::optional<inflightTensorIter> &pending) {
    auto batch = *pending;
    // Once submitted is visible, a blocking child wait can clear the shelf
    // before the aggregate Future is published.
    storages = batch->state->shelf->weakStorages(std::move(coalescedStorages_));
    pending.reset();
    finishTensorBatch(batch, true);
  };
  if (batchKind_ == BatchKind::Collective) {
    if (collectiveGroupOpen_) {
      collectiveGroupOpen_ = false;
      groupEnd(/*waitForSubmission=*/true, deadline, std::move(core));
    }
    for (auto &copy : collectivePostCopies_)
      copy();
    collectivePostCopies_.clear();
    if (!collectiveBatch_)
      return nullptr;
    auto batch = *collectiveBatch_;
    work = makeWork(OpType::COALESCED, batch);
    finishGroup(collectiveBatch_);
  } else {
    auto batch = *p2pBatch_;
    work = makeWork(OpType::COALESCED, batch);
    try {
      flagcxP2PTrace("submitP2PBatch begin");
      submitP2PBatch(batch, deadline);
      flagcxP2PTrace("submitP2PBatch end");
    } catch (const FlagcxSubmissionTimeout &) {
      // Before the first native submit no storage is in flight. After that
      // point the close protocol owns any retry and the shelf must survive.
      finishTensorBatchOnError(batch, false, flagcxExecutionResult::Timeout);
      throw;
    }
    finishGroup(p2pBatch_);
    work->registration_ = flagcxWork::Registration::MultiOutput;
    trackRegistration(work);
  }
  // All groups are closed before publication. Turn off deferred publication
  // while retaining the scope cleanup for exception paths.
  coalescingActive_ = false;
  try {
    if (deferred)
      *deferred = std::move(storages);
    else
      publishWorkFuture(work, {}, std::move(storages));
    for (auto &entry : groupedChildren_) {
      auto child = entry.work.lock();
      if (!child)
        continue;
      auto &views = entry.submittedViews;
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
    // The manager only waits on the final aggregate. Carry registrations
    // from earlier prefixes even when the child Future was already read.
    auto &registrations = lastPrefix_ ? lastPrefix_->registeredChildren_
                                      : work->registeredChildren_;
    for (const auto &entry : groupedChildren_) {
      if (auto child = entry.work.lock(); child && child->graphInput_)
        registrations.emplace_back(entry.work);
    }
    if (lastPrefix_)
      work->registeredChildren_.swap(registrations);
    groupedChildren_.clear();
  } catch (...) {
    // Publication can fail after the device work was successfully submitted.
    // Preserve previously published children and the cause for every remaining
    // reader.
    const auto error = std::current_exception();
    for (auto &entry : groupedChildren_) {
      auto child = entry.work.lock();
      if (child &&
          !child->publicationFinished_.load(std::memory_order_relaxed)) {
        child->publicationError_ = error;
        child->publicationFinished_.store(true, std::memory_order_release);
      }
    }
    throw;
  }
  return work;
}

template <typename OpOptions, typename Fn>
c10::intrusive_ptr<Work> flagcxBackend::collectiveCoalesced(
    ChildGuard &region, std::vector<at::Tensor> &inputs,
    std::vector<at::Tensor> &outputs, const OpOptions &opts, Fn fn) {
  auto slot = region.prepareCollective(inputs.front().device(), opts.asyncOp);
  auto collectiveStream = slot->wrapped();
  retainedTensorBatch retained(*this, slot, opts.timeout);
  auto work = retained.makeWork(OpType::COALESCED);
  const bool inPlace = &inputs == &outputs;
  retained.add(inputs);
  if (!inPlace)
    retained.add(outputs);

  // Pack before opening the native group. Keep the contiguous path free of
  // extra lists and use the same buffer for both sides of an in-place op.
  std::vector<at::Tensor> packed, received;
  if (std::any_of(inputs.begin(), inputs.end(), requiresStaging)) {
    packed.reserve(inputs.size());
    for (const auto &input : inputs)
      packed.push_back(retained.contiguousBuffer(input));
  }
  if (!inPlace &&
      std::any_of(outputs.begin(), outputs.end(), requiresStaging)) {
    received.reserve(outputs.size());
    for (const auto &output : outputs)
      received.push_back(retained.contiguousBuffer(output));
  }
  for (const auto i : c10::irange(packed.size())) {
    if (!packed[i].is_same(inputs[i])) {
      retained.markStaging();
      copyRetainedTensor(packed[i], inputs[i], slot);
    }
  }
  auto &send = packed.empty() ? inputs : packed;
  auto &receive = inPlace ? send : (received.empty() ? outputs : received);
  {
    int isHomo = 0;
    C10D_FLAGCX_CHECK(flagcxIsHomoComm(comm_, &isHomo), std::nullopt);
    std::optional<flagcxNativeGroup> guard;
    if (isHomo && usePairComm_ && !coalescingActive_)
      guard.emplace(*this, comm_, work->state_);
    retained.markSubmitted();
    for (const auto i : c10::irange(inputs.size())) {
      C10D_FLAGCX_CHECK(fn(send[i], receive[i], comm_, collectiveStream),
                        std::nullopt);
    }
    // Nested coalesced operations share the outer submission boundary.
    if (guard) {
      guard->close();
    }
  }

  if (&receive != &outputs) {
    for (const auto i : c10::irange(outputs.size())) {
      if (!receive[i].is_same(outputs[i]))
        copyAfterCollective(outputs[i], receive[i], slot);
    }
  }
  return retained.finish(work, outputs, opts.asyncOp);
}

c10::intrusive_ptr<Work>
flagcxBackend::allgather(std::vector<std::vector<at::Tensor>> &outputTensors,
                         std::vector<at::Tensor> &inputTensors,
                         const AllgatherOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto &inputTensor = singleTensor(inputTensors, false);
  TORCH_CHECK(outputTensors.size() == 1 && !outputTensors.front().empty(),
              "AllGather requires one output list");
  auto &outputTensorsTmp = outputTensors.front();
  auto device = inputTensor.device();
  auto flagcxDataType = getFlagcxDataType(inputTensor.scalar_type());
  checkRankList(outputTensorsTmp, inputTensor, size_, true, false);
  const bool uneven = !check_same_size(outputTensorsTmp);
  TORCH_CHECK(inputTensor.is_same_size(outputTensorsTmp[rank_]),
              uneven ? "Uneven AllGather" : "AllGather",
              " local output must match the input");
  const bool async = opts.asyncOp;
  auto slot = region.prepareCollective(device, async);
  auto stream = slot->wrapped();
  retainedTensorBatch retained(*this, slot, opts.timeout);
  auto work = retained.makeWork(OpType::ALLGATHER);
  retained.add(inputTensor);
  retained.add(outputTensorsTmp);

  if (uneven) {
    // Prepare the root before any broadcast can overwrite aliased input.
    // An in-place broadcast avoids an adaptor copy outside the Torch stream.
    const auto &local = outputTensorsTmp[rank_];
    const bool alias = !local.is_same(inputTensor) &&
                       local.storage().is_alias_of(inputTensor.storage());
    std::vector<at::Tensor> buffers;
    buffers.reserve(size_);
    for (int i = 0; i < size_; ++i)
      buffers.push_back(
          retained.contiguousBuffer(outputTensorsTmp[i], i == rank_ && alias));
    if (!buffers[rank_].is_same(inputTensor)) {
      retained.markStaging();
      copyRetainedTensor(buffers[rank_], inputTensor, slot);
    }
    retained.markSubmitted();
    for (int i = 0; i < size_; ++i) {
      auto &output = outputTensorsTmp[i];
      auto &receive = buffers[i];
      C10D_FLAGCX_CHECK(flagcxBroadcast(receive.data_ptr(), receive.data_ptr(),
                                        receive.numel(), flagcxDataType, i,
                                        comm_, stream),
                        std::nullopt);
      if (!receive.is_same(output))
        copyAfterCollective(output, receive, slot);
    }
  } else {
    // Allocate staging before packInput can enqueue a device copy.
    at::Tensor outputFlattened = newLikeFlatOnStream(outputTensorsTmp, slot);
    retained.add(outputFlattened);
    auto packed = retained.packInput(inputTensor);

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
    if (needRecording()) {
      recordTuneObject(flagcxCommOpAllGather, flagcxDataType,
                       inputTensor.numel());
    }

#endif
    // Perform the allgather operation
    retained.markSubmitted();
    C10D_FLAGCX_CHECK(
        flagcxAllGather(packed.data_ptr(), outputFlattened.data_ptr(),
                        inputTensor.numel(), flagcxDataType, comm_, stream),
        std::nullopt);

    // Copy the flattened tensor back into a vector of tensors.
    {
      c10::StreamGuard guard(slot->torchStream());
      for (const auto j : c10::irange(outputTensorsTmp.size())) {
        copyAfterCollective(outputTensorsTmp[j], outputFlattened[j], slot);
      }
    }
  }

  return retained.finish(work, outputTensorsTmp, async);
}

c10::intrusive_ptr<Work>
flagcxBackend::_allgather_base(at::Tensor &outputTensor,
                               at::Tensor &inputTensor,
                               const AllgatherOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto flagcxDataType = getFlagcxDataType(inputTensor.scalar_type());
  checkCollectivePair(inputTensor, outputTensor, size_, true);
  const bool async = opts.asyncOp;
  auto slot = region.prepareCollective(inputTensor.device(), async);
  auto stream = slot->wrapped();
  retainedTensorBatch retained(*this, slot, opts.timeout);
  auto work = retained.makeWork(OpType::_ALLGATHER_BASE);
  retained.add(inputTensor);
  retained.add(outputTensor);
  auto receive = retained.contiguousBuffer(outputTensor);
  auto packed = retained.packInput(inputTensor);

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpAllGather, flagcxDataType,
                     inputTensor.numel());
  }

#endif

  // Perform the allgather operation
  retained.markSubmitted();
  C10D_FLAGCX_CHECK(flagcxAllGather(packed.data_ptr(), receive.data_ptr(),
                                    inputTensor.numel(), flagcxDataType, comm_,
                                    stream),
                    std::nullopt);

  if (!receive.is_same(outputTensor))
    copyAfterCollective(outputTensor, receive, slot);
  return retained.finish(work, {outputTensor}, async);
}

c10::intrusive_ptr<Work>
flagcxBackend::allgather_into_tensor_coalesced(std::vector<at::Tensor> &outputs,
                                               std::vector<at::Tensor> &inputs,
                                               const AllgatherOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  checkCoalesced(inputs, outputs, size_, OpType::ALLGATHER);

  auto flagcxDataType = getFlagcxDataType(inputs[0].scalar_type());
  return collectiveCoalesced(
      region, inputs, outputs, opts,
      [&](at::Tensor &input, at::Tensor &output, flagcxComm_t comm,
          flagcxStream_t stream) {
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
        if (options_->enableTuner && !recordingEnded) {
          recordTuneObject(flagcxCommOpAllGather, flagcxDataType,
                           input.numel());
        }

#endif
        return flagcxAllGather(input.data_ptr(), output.data_ptr(),
                               input.numel(), flagcxDataType, comm, stream);
      });
}

template <typename OpOptions, typename Fn>
c10::intrusive_ptr<Work> flagcxBackend::collectiveInPlace(
    ChildGuard &region, std::vector<at::Tensor> &tensors, const OpOptions &opts,
    OpType type, flagcxCommOp_t commOp, flagcxDataType_t dataType, bool isRoot,
    Fn submit) {
  auto &tensor = tensors.front();
  auto slot = region.prepareCollective(tensor.device(), opts.asyncOp);
  retainedTensorBatch retained(*this, slot, opts.timeout);
  auto work = retained.makeWork(type);
  retained.add(tensor);
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
  if (needRecording())
    recordTuneObject(commOp, dataType, tensor.numel());
#endif
  auto buffer = type == OpType::BROADCAST && !isRoot
                    ? retained.contiguousBuffer(tensor)
                    : retained.packInput(tensor);
  retained.markSubmitted();
  C10D_FLAGCX_CHECK(submit(buffer.data_ptr(), tensor.numel(), slot->wrapped()),
                    std::nullopt);
  if (!buffer.is_same(tensor) && (type != OpType::REDUCE || isRoot))
    copyAfterCollective(tensor, buffer, slot);
  return retained.finish(work, tensors, opts.asyncOp);
}

c10::intrusive_ptr<Work>
flagcxBackend::allreduce(std::vector<at::Tensor> &tensors,
                         const AllreduceOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto &tensor = singleTensor(tensors, true);
  auto flagcxDataType = getFlagcxDataType(tensor.scalar_type());
  auto flagcxReduceOp = getFlagcxReduceOp(opts.reduceOp, tensor);
  return collectiveInPlace(
      region, tensors, opts, OpType::ALLREDUCE, flagcxCommOpAllReduce,
      flagcxDataType, true,
      [&](void *data, size_t count, flagcxStream_t stream) {
        return flagcxAllReduce(data, data, count, flagcxDataType,
                               flagcxReduceOp, comm_, stream);
      });
}

c10::intrusive_ptr<Work>
flagcxBackend::allreduce_coalesced(std::vector<at::Tensor> &tensors,
                                   const AllreduceCoalescedOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  checkCoalesced(tensors, tensors, size_, OpType::ALLREDUCE);

  auto flagcxDataType = getFlagcxDataType(tensors[0].scalar_type());
  auto flagcxReduceOp = getFlagcxReduceOp(opts.reduceOp, tensors[0]);
  return collectiveCoalesced(
      region, tensors, tensors, opts,
      [&](at::Tensor &input, at::Tensor &output, flagcxComm_t comm,
          flagcxStream_t stream) {
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
        if (needRecording()) {
          recordTuneObject(flagcxCommOpAllReduce, flagcxDataType,
                           input.numel());
        }

#endif
        return flagcxAllReduce(input.data_ptr(), output.data_ptr(),
                               input.numel(), flagcxDataType, flagcxReduceOp,
                               comm, stream);
      });
}

c10::intrusive_ptr<Work>
flagcxBackend::alltoall(std::vector<at::Tensor> &outputTensors,
                        std::vector<at::Tensor> &inputTensors,
                        const AllToAllOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  TORCH_CHECK(!inputTensors.empty(), "AllToAll requires input tensors");
  checkRankList(inputTensors, inputTensors.front(), size_, false);
  checkRankList(outputTensors, inputTensors.front(), size_, true, false);
  TORCH_CHECK(check_same_size(outputTensors) &&
                  inputTensors.front().numel() == outputTensors.front().numel(),
              "AllToAll requires equal per-rank element counts");
  auto count = outputTensors.front().numel();
  auto device = outputTensors.front().device();
  auto flagcxDataType = getFlagcxDataType(outputTensors.front().scalar_type());
  const bool async = opts.asyncOp;
  auto slot = region.prepareCollective(device, async);
  auto stream = slot->wrapped();

  retainedTensorBatch retained(*this, slot, opts.timeout);
  auto work = retained.makeWork(OpType::ALLTOALL);
  retained.add(inputTensors);
  retained.add(outputTensors);

  // Flatten a vector of tensors into a single, stacked tensor.
  at::Tensor inputFlattened = newLikeFlatOnStream(inputTensors, slot);
  at::Tensor outputFlattened = newLikeFlatOnStream(outputTensors, slot);
  retained.add(inputFlattened);
  retained.add(outputFlattened);
  retained.markStaging();

  // Copy the input tensors to the flattened tensor.
  {
    c10::StreamGuard guard(slot->torchStream());
    for (const auto j : c10::irange(inputTensors.size())) {
      copyRetainedTensor(inputFlattened[j], inputTensors[j], slot);
    }
  }

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpAlltoAll, flagcxDataType, count);
  }

#endif

  // Perform the alltoall operation
  retained.markSubmitted();
  C10D_FLAGCX_CHECK(flagcxAlltoAll(inputFlattened.data_ptr(),
                                   outputFlattened.data_ptr(), count,
                                   flagcxDataType, comm_, stream),
                    std::nullopt);

  // Copy the flattened tensor back into a vector of tensors.
  {
    c10::StreamGuard guard(slot->torchStream());
    for (const auto j : c10::irange(outputTensors.size())) {
      copyAfterCollective(outputTensors[j], outputFlattened[j], slot);
    }
  }

  return retained.finish(work, outputTensors, async);
}

c10::intrusive_ptr<Work>
flagcxBackend::alltoall_base(at::Tensor &outputTensor, at::Tensor &inputTensor,
                             std::vector<int64_t> &outputSplitSizes,
                             std::vector<int64_t> &inputSplitSizes,
                             const AllToAllOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  checkTensor(inputTensor, false);
  checkTensor(outputTensor, true);
  checkCompatible(inputTensor, outputTensor);
  checkSplits(inputTensor, inputSplitSizes, size_);
  checkSplits(outputTensor, outputSplitSizes, size_);
  const bool isEqualSize = outputSplitSizes.empty() && inputSplitSizes.empty();
  TORCH_CHECK(!isEqualSize || inputTensor.numel() == outputTensor.numel(),
              "AllToAll equal splits require equal input and output counts");
  auto count = outputTensor.numel() / size_;
  auto device = outputTensor.device();
  auto flagcxDataType = getFlagcxDataType(outputTensor.scalar_type());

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
  const bool async = opts.asyncOp;
  auto slot = region.prepareCollective(device, async);
  auto stream = slot->wrapped();

  retainedTensorBatch retained(*this, slot, opts.timeout);
  auto work = retained.makeWork(OpType::ALLTOALL_BASE);
  retained.add(inputTensor);
  retained.add(outputTensor);
  auto receive = retained.contiguousBuffer(outputTensor);
  auto packed = retained.packInput(inputTensor);

  if (isEqualSize) {
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
    if (needRecording()) {
      recordTuneObject(flagcxCommOpAlltoAll, flagcxDataType, count);
    }

#endif
    // Perform the alltoall operation
    retained.markSubmitted();
    C10D_FLAGCX_CHECK(flagcxAlltoAll(packed.data_ptr(), receive.data_ptr(),
                                     count, flagcxDataType, comm_, stream),
                      std::nullopt);
  } else {
    // currently, we do not support recording alltoallv operations for
    // flagcxTuner Perform the alltoallv operation
    retained.markSubmitted();
    C10D_FLAGCX_CHECK(flagcxAlltoAllv(packed.data_ptr(), inLengths.data(),
                                      inOffsets.data(), receive.data_ptr(),
                                      outLengths.data(), outOffsets.data(),
                                      flagcxDataType, comm_, stream),
                      std::nullopt);
  }

  if (!receive.is_same(outputTensor))
    copyAfterCollective(outputTensor, receive, slot);
  return retained.finish(work, {outputTensor}, async);
}

c10::intrusive_ptr<Work> flagcxBackend::barrier(const BarrierOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  TORCH_CHECK(opts.device_ids.size() <= 1,
              "FlagCX barrier supports one device");
  const auto device = [&] {
    if (!opts.device_ids.empty()) {
      const auto index = opts.device_ids.front();
      TORCH_CHECK(index >= 0 && index < deviceCount_ &&
                      index <= std::numeric_limits<c10::DeviceIndex>::max(),
                  "Invalid FlagCX barrier device index ", index,
                  ", visible device count ", deviceCount_);
      return c10::Device(flagcxTorchRuntime::deviceType(),
                         static_cast<c10::DeviceIndex>(index));
    }
    // c10d dispatches on the bound device but forwards only explicit IDs.
    if (const auto bound = getBoundDeviceId())
      return *bound;
    return boundDevice_ ? *boundDevice_ : flagcxTorchRuntime::currentDevice();
  }();
  const bool async = opts.asyncOp;
  auto slot = region.prepareCollective(device, async);
  auto stream = slot->wrapped();
  retainedTensorBatch retained(*this, slot, opts.timeout);
  auto work = retained.makeWork(OpType::BARRIER);
  {
    // Keep the marker alive through the Work fence. The native barrier
    // synchronizes its stream to free its own buffer under the Core lock.
    c10::StreamGuard guard(slot->torchStream());
    auto marker =
        at::empty({1}, at::TensorOptions().device(device).dtype(at::kFloat));
    retained.add(marker);
    retained.markStaging();
    marker.fill_(0);
    flagcxTorchRuntime::flush(device);
    retained.markSubmitted();
    C10D_FLAGCX_CHECK(flagcxAllReduce(marker.data_ptr(), marker.data_ptr(), 1,
                                      flagcxFloat, flagcxSum, comm_, stream),
                      std::nullopt);
  }

  return retained.finish(work, {}, async);
}

c10::intrusive_ptr<Work>
flagcxBackend::broadcast(std::vector<at::Tensor> &tensors,
                         const BroadcastOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  checkRoot(opts.rootRank, size_, opts.rootTensor);
  auto &tensor = singleTensor(tensors, true);
  auto flagcxDataType = getFlagcxDataType(tensor.scalar_type());
  return collectiveInPlace(
      region, tensors, opts, OpType::BROADCAST, flagcxCommOpBroadcast,
      flagcxDataType, rank_ == opts.rootRank,
      [&](void *data, size_t count, flagcxStream_t stream) {
        return flagcxBroadcast(data, data, count, flagcxDataType, opts.rootRank,
                               comm_, stream);
      });
}

c10::intrusive_ptr<Work>
flagcxBackend::gather(std::vector<std::vector<at::Tensor>> &outputTensors,
                      std::vector<at::Tensor> &inputTensors,
                      const GatherOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  checkRoot(opts.rootRank, size_);
  auto &inputTensor = singleTensor(inputTensors, false);
  if (rank_ == opts.rootRank) {
    TORCH_CHECK(outputTensors.size() == 1, "Root requires one tensor list");
    checkRankList(outputTensors.front(), inputTensor, size_, true);
  } else {
    TORCH_CHECK(outputTensors.empty() || (outputTensors.size() == 1 &&
                                          outputTensors.front().empty()),
                "Only root accepts a tensor list");
  }
  auto device = inputTensor.device();
  auto flagcxDataType = getFlagcxDataType(inputTensor.scalar_type());
  const bool async = opts.asyncOp;
  auto slot = region.prepareCollective(device, async);
  auto stream = slot->wrapped();
  retainedTensorBatch retained(*this, slot, opts.timeout);
  auto work = retained.makeWork(OpType::GATHER);
  retained.add(inputTensor);

  auto root = opts.rootRank;
  std::vector<at::Tensor> outputTensorsTmp;
  if (rank_ == root) {
    outputTensorsTmp = outputTensors.back();
  } else {
    // The input-ready event predates this fill. Order it with the Future
    // event on the submission stream, even though only root receives data.
    c10::StreamGuard guard(slot->torchStream());
    outputTensorsTmp.emplace_back(
        at::ones({1}, at::TensorOptions().device(inputTensor.device())));
  }
  retained.add(outputTensorsTmp);

  // Flatten a vector of tensors into a single, stacked tensor.
#if defined(FLAGCX_TORCH_BACKEND_FLAGOS) && defined(USE_ENFLAME_ADAPTOR)
  auto outputTemplates = outputTensorsTmp;
  if (rank_ != root) {
    // AllGather writes the full result on every rank. Replace the non-root
    // placeholder so staging inherits the input shape and dtype.
    outputTemplates.assign(size_, inputTensor);
  }
  at::Tensor outputFlattened = newLikeFlatOnStream(outputTemplates, slot);
#else
  at::Tensor outputFlattened = newLikeFlatOnStream(outputTensorsTmp, slot);
#endif
  retained.add(outputFlattened);
  auto packed = retained.packInput(inputTensor);

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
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
      flagcxAllGather(packed.data_ptr(), outputFlattened.data_ptr(),
                      inputTensor.numel(), flagcxDataType, comm_, stream),
      std::nullopt);
#else
  retained.markSubmitted();
  C10D_FLAGCX_CHECK(flagcxGather(packed.data_ptr(), outputFlattened.data_ptr(),
                                 inputTensor.numel(), flagcxDataType, root,
                                 comm_, stream),
                    std::nullopt);
#endif

  // Unflatten the flattened tensor back into a vector of tensors.
  if (rank_ == root) {
    c10::StreamGuard guard(slot->torchStream());
    for (const auto j : c10::irange(outputTensorsTmp.size())) {
      copyAfterCollective(outputTensorsTmp[j], outputFlattened[j], slot);
    }
  }

  return retained.finish(work, outputTensorsTmp, async);
}

c10::intrusive_ptr<Work> flagcxBackend::reduce(std::vector<at::Tensor> &tensors,
                                               const ReduceOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  checkRoot(opts.rootRank, size_, opts.rootTensor);
  auto &tensor = singleTensor(tensors, true);
  auto flagcxDataType = getFlagcxDataType(tensor.scalar_type());
  auto flagcxReduceOp = getFlagcxReduceOp(opts.reduceOp, tensor);
  return collectiveInPlace(
      region, tensors, opts, OpType::REDUCE, flagcxCommOpReduce, flagcxDataType,
      rank_ == opts.rootRank,
      [&](void *data, size_t count, flagcxStream_t stream) {
        return flagcxReduce(data, data, count, flagcxDataType, flagcxReduceOp,
                            opts.rootRank, comm_, stream);
      });
}

c10::intrusive_ptr<Work> flagcxBackend::reduce_scatter(
    std::vector<at::Tensor> &outputTensors,
    std::vector<std::vector<at::Tensor>> &inputTensors,
    const ReduceScatterOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto &outputTensor = singleTensor(outputTensors, true);
  TORCH_CHECK(inputTensors.size() == 1 && check_same_size(inputTensors.front()),
              "ReduceScatter requires inputs of the same size");
  auto &inputTensorsTmp = inputTensors.front();
  checkRankList(inputTensorsTmp, outputTensor, size_, false);
  auto device = outputTensor.device();
  auto flagcxDataType = getFlagcxDataType(outputTensor.scalar_type());
  auto flagcxReduceOp = getFlagcxReduceOp(opts.reduceOp, outputTensor);
  const bool async = opts.asyncOp;
  auto slot = region.prepareCollective(device, async);
  auto stream = slot->wrapped();
  retainedTensorBatch retained(*this, slot, opts.timeout);
  auto work = retained.makeWork(OpType::REDUCE_SCATTER);
  retained.add(outputTensor);
  retained.add(inputTensorsTmp);

  // Flatten a vector of tensors into a single, stacked tensor.
  at::Tensor inputFlattened = newLikeFlatOnStream(inputTensorsTmp, slot);
  retained.add(inputFlattened);
  auto receive = retained.contiguousBuffer(outputTensor);
  retained.markStaging();

  // Copy the input tensors to the flattened tensor.
  {
    c10::StreamGuard guard(slot->torchStream());
    for (const auto j : c10::irange(inputTensorsTmp.size())) {
      copyRetainedTensor(inputFlattened[j], inputTensorsTmp[j], slot);
    }
  }

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpReduceScatter, flagcxDataType,
                     outputTensor.numel());
  }

#endif

  // Perform the reducescatter operation
  retained.markSubmitted();
  C10D_FLAGCX_CHECK(flagcxReduceScatter(inputFlattened.data_ptr(),
                                        receive.data_ptr(),
                                        outputTensor.numel(), flagcxDataType,
                                        flagcxReduceOp, comm_, stream),
                    std::nullopt);
  if (!receive.is_same(outputTensor))
    copyAfterCollective(outputTensor, receive, slot);

  return retained.finish(work, {outputTensor}, async);
}

c10::intrusive_ptr<Work>
flagcxBackend::_reduce_scatter_base(at::Tensor &outputTensor,
                                    at::Tensor &inputTensor,
                                    const ReduceScatterOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  auto flagcxDataType = getFlagcxDataType(outputTensor.scalar_type());
  auto flagcxReduceOp = getFlagcxReduceOp(opts.reduceOp, outputTensor);
  checkCollectivePair(inputTensor, outputTensor, size_, false);
  const bool async = opts.asyncOp;
  auto slot = region.prepareCollective(outputTensor.device(), async);
  auto stream = slot->wrapped();
  retainedTensorBatch retained(*this, slot, opts.timeout);
  auto work = retained.makeWork(OpType::_REDUCE_SCATTER_BASE);
  retained.add(inputTensor);
  retained.add(outputTensor);
  auto receive = retained.contiguousBuffer(outputTensor);
  auto packed = retained.packInput(inputTensor);

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
  if (needRecording()) {
    recordTuneObject(flagcxCommOpReduceScatter, flagcxDataType,
                     outputTensor.numel());
  }

#endif
  // Perform the reducescatter operation
  retained.markSubmitted();
  C10D_FLAGCX_CHECK(flagcxReduceScatter(packed.data_ptr(), receive.data_ptr(),
                                        outputTensor.numel(), flagcxDataType,
                                        flagcxReduceOp, comm_, stream),
                    std::nullopt);

  if (!receive.is_same(outputTensor))
    copyAfterCollective(outputTensor, receive, slot);
  return retained.finish(work, {outputTensor}, async);
}

c10::intrusive_ptr<Work> flagcxBackend::reduce_scatter_tensor_coalesced(
    std::vector<at::Tensor> &outputs, std::vector<at::Tensor> &inputs,
    const ReduceScatterOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  checkCoalesced(inputs, outputs, size_, OpType::REDUCE_SCATTER);

  auto flagcxDataType = getFlagcxDataType(inputs[0].scalar_type());
  auto flagcxReduceOp = getFlagcxReduceOp(opts.reduceOp, inputs[0]);
  return collectiveCoalesced(
      region, inputs, outputs, opts,
      [&](at::Tensor &input, at::Tensor &output, flagcxComm_t comm,
          flagcxStream_t stream) {
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
        if (needRecording()) {
          recordTuneObject(flagcxCommOpReduceScatter, flagcxDataType,
                           output.numel());
        }

#endif
        return flagcxReduceScatter(input.data_ptr(), output.data_ptr(),
                                   output.numel(), flagcxDataType,
                                   flagcxReduceOp, comm, stream);
      });
}

c10::intrusive_ptr<Work>
flagcxBackend::scatter(std::vector<at::Tensor> &outputTensors,
                       std::vector<std::vector<at::Tensor>> &inputTensors,
                       const ScatterOptions &opts) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  checkRoot(opts.rootRank, size_);
  auto &outputTensor = singleTensor(outputTensors, true);
  if (rank_ == opts.rootRank) {
    TORCH_CHECK(inputTensors.size() == 1, "Root requires one tensor list");
    checkRankList(inputTensors.front(), outputTensor, size_, false);
  } else {
    TORCH_CHECK(inputTensors.empty() ||
                    (inputTensors.size() == 1 && inputTensors.front().empty()),
                "Only root accepts a tensor list");
  }
  auto device = outputTensor.device();
  auto flagcxDataType = getFlagcxDataType(outputTensor.scalar_type());
  const bool async = opts.asyncOp;
  auto slot = region.prepareCollective(device, async);
  auto stream = slot->wrapped();
  retainedTensorBatch retained(*this, slot, opts.timeout);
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
  at::Tensor inputFlattened = newLikeFlatOnStream(inputTemplates, slot);
#else
  at::Tensor inputFlattened = newLikeFlatOnStream(inputTensorsTmp, slot);
#endif
  retained.add(inputFlattened);
#if !defined(FLAGCX_TORCH_BACKEND_FLAGOS) || !defined(USE_ENFLAME_ADAPTOR)
  auto receive = retained.contiguousBuffer(outputTensor);
#endif

  // Copy the input tensors to the flattened tensor.
  if (rank_ == root) {
    retained.markStaging();
    c10::StreamGuard guard(slot->torchStream());
    for (const auto j : c10::irange(inputTensorsTmp.size())) {
      copyRetainedTensor(inputFlattened[j], inputTensorsTmp[j], slot);
    }
  }

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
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
  copyAfterCollective(outputTensor, inputFlattened[rank_], slot);
#else
  retained.markSubmitted();
  C10D_FLAGCX_CHECK(flagcxScatter(inputFlattened.data_ptr(), receive.data_ptr(),
                                  outputTensor.numel(), flagcxDataType, root,
                                  comm_, stream),
                    std::nullopt);
  if (!receive.is_same(outputTensor))
    copyAfterCollective(outputTensor, receive, slot);
#endif

  return retained.finish(work, {outputTensor}, async);
}

c10::intrusive_ptr<Work> flagcxBackend::send(std::vector<at::Tensor> &tensors,
                                             int dstRank, int tag) {
  return submitP2P(tensors, dstRank, OpType::SEND);
}
c10::intrusive_ptr<Work> flagcxBackend::recv(std::vector<at::Tensor> &tensors,
                                             int srcRank, int tag) {
  return submitP2P(tensors, srcRank, OpType::RECV);
}
c10::intrusive_ptr<Work>
flagcxBackend::submitP2P(std::vector<at::Tensor> &tensors, int peer,
                         OpType type) {
  std::lock_guard submission(submissionMutex_);
  ChildGuard region(*this);
  TORCH_CHECK(tensors.size() == 1, "FlagCX P2P expects a single tensor");
  TORCH_CHECK(peer >= 0 && peer < size_, "Invalid FlagCX P2P peer ", peer,
              " for group size ", size_);
  auto &tensor = tensors.front();
  checkTensor(tensor, type == OpType::RECV);
  TORCH_CHECK(!requiresStaging(tensor),
              "FlagCX P2P requires contiguous tensors without lazy view bits");
  validateDevice(tensor.device());
  const bool inlineP2P =
      batchKind_ == BatchKind::P2P && nativeGroupOwner == this;
  if (!inlineP2P)
    checkP2PGroup();
  c10::OptionalDeviceGuard operationDeviceGuard(tensor.device());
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
  beginP2PBatch(region);
  const bool grouped = coalescingActive_;
  auto &channel = communicationStream(usePairComm_ ? CommKey(pairKey(peer))
                                                   : CommKey(deviceId_));
  auto slot = channel.slot;
  channel.waitForInput();
  flagcxTorchRuntime::record(tensor.storage().data_ptr(), slot->torchStream());

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
  if (needRecording()) {
    recordTuneObject(type == OpType::SEND ? flagcxCommOpSend : flagcxCommOpRecv,
                     flagcxDataType, tensor.numel());
  }

#endif

  auto submit = [ptr = tensor.data_ptr(), count = tensor.numel(),
                 flagcxDataType, slot, type,
                 peer](flagcxComm_t comm, int rank) {
    flagcxP2PTrace(type == OpType::SEND ? "Send begin" : "Recv begin", peer);
    C10D_FLAGCX_CHECK(type == OpType::SEND
                          ? flagcxSend(ptr, count, flagcxDataType, rank, comm,
                                       slot->wrapped())
                          : flagcxRecv(ptr, count, flagcxDataType, rank, comm,
                                       slot->wrapped()),
                      std::nullopt);
    flagcxP2PTrace(type == OpType::SEND ? "Send end" : "Recv end", peer);
  };
  const int commPeer = usePairComm_ ? static_cast<int>(rank_ < peer) : peer;
  auto makeP2PWork = [&](inflightTensorIter batch) {
    auto work = makeWork(type, batch);
    // Functional isend registers both the source and a placeholder. A wait
    // on either storage orders only the current consumer stream.
    if (type == OpType::SEND)
      work->registration_ = flagcxWork::Registration::MultiOutput;
    trackRegistration(work);
    return work;
  };
  if (grouped) {
    if (!p2pBatch_)
      p2pBatch_ = prepareTensorBatch(slot);
    auto batch = *p2pBatch_;
    // Functional isend/irecv unconditionally register the returned Work.
    // All children share the batch fence and stay unpublished until GroupEnd.
    auto child = makeP2PWork(batch);
    batch->state->shelf->stash(tensor);
    if (inlineP2P) {
      batch->state->submissionStarted = true;
      submit(comm_, commPeer);
    } else {
      pendingP2POps_.push_back({peer, [commPeer, submit](flagcxComm_t comm) {
                                  submit(comm, commPeer);
                                }});
    }
    publishWorkFuture(child, tensors);
    return child;
  }
  auto comm = usePairComm_ ? getOrCreatePairComm(peer) : comm_;
  auto batch = prepareTensorBatch(slot);
  bool mayHaveSubmitted = false;
  bool finalized = false;
  auto finishOnError = c10::make_scope_exit([&]() noexcept {
    if (!finalized)
      finishTensorBatchOnError(batch, mayHaveSubmitted);
  });
  if (usePairComm_)
    batch->state->healthComms = {comm};
  auto work = makeP2PWork(batch);
  batch->state->shelf->stash(tensor);
  flagcxNativeGroup group(*this, comm, batch->state);
  mayHaveSubmitted = true;
  submit(comm, commPeer);
  group.close();
  finalized = true;
  finishTensorBatch(batch);
  publishWorkFuture(work, tensors);
  return work;
}

c10::intrusive_ptr<Work>
flagcxBackend::recvAnysource(std::vector<at::Tensor> &tensors, int tag) {
  throw std::runtime_error("flagcxBackend does not support recvAnysource");
}

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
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
  return c10::make_intrusive<flagcxBackend>(
      store, rank, size, extraOptions,
      std::chrono::duration_cast<std::chrono::milliseconds>(
          backendOptions.timeout));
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
  return c10::make_intrusive<flagcxBackend>(
      store, rank, size,
      std::chrono::duration_cast<std::chrono::milliseconds>(timeout));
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
        info["is_default"] = flagcxTorchRuntime::isDefaultStream(stream);
        info["allows_null_default"] =
            flagcxTorchRuntime::nullDefaultHandle(stream);
        info["sync_uses_pool"] =
            flagcxTorchRuntime::needsPoolForSync(stream, native);
        return info;
      },
      py::arg("device") = 0);
  m.def("createFlagcxBackend", &flagcxBackend::createFlagcxBackend);
  m.def("_mark_explicit_batch", [](const c10::intrusive_ptr<Work> &work) {
    if (auto *batch = dynamic_cast<flagcxWork *>(work.get()))
      batch->markExplicitBatch();
  });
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

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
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
