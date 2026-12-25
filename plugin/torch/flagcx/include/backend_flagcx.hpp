/*************************************************************************
 * Copyright (c) 2025 by MetaX Integrated Circuits (Shanghai) Co., Ltd.
   All Rights Reserved.
 * Copyright (c) 2025 by DU. All Rights Reserved.
 ************************************************************************/
#pragma once

#include <c10/core/DeviceGuard.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <torch/csrc/distributed/c10d/Utils.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>
#include <torch/python.h>
#include <torch/version.h>
#if TORCH_VERSION_MAJOR < 2 ||                                                 \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR < 9)
#error "The FlagCX Torch backend requires PyTorch 2.9 or later"
#endif

#include <c10/core/Storage.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <pybind11/chrono.h>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "cleanup_flagcx.hpp"
#include "execution_flagcx.hpp"
#include "utils_flagcx.hpp"

namespace c10d {

constexpr const char *FLAGCX_BACKEND_NAME = "flagcx";

// Work and shutdown share submission admission and native-handle lifetime.
struct flagcxWorkCompletion {
  std::atomic<bool> unsafe{false};
  bool retired = false; // Protected by flagcxTorchCoreMutex().
};

class flagcxWork : public Work {
  friend class flagcxBackend;

public:
  flagcxWork(OpType type, std::shared_ptr<flagcxExecutionState> state,
             std::shared_ptr<flagcxWorkCompletion> completion)
      : Work(-1, type), state_(std::move(state)),
        completion_(std::move(completion)) {
    const char *value = std::getenv("FLAGCX_BLOCKING_WAIT");
    blockingWait_ = value && std::strcmp(value, "1") == 0;
  }
  bool isCompleted() override;
  bool isSuccess() const override;
  std::exception_ptr exception() const override;
  std::vector<at::Tensor> result() override;
  void synchronize() override;
  void blockCurrentStream() override;
  // The Python batch API exposes one aggregate, while functional P2P
  // registers that same aggregate against each result tensor.
  void markExplicitBatch() { registration_ = Registration::ExplicitP2P; }
  bool wait(std::chrono::milliseconds timeout =
                std::chrono::milliseconds(0)) override;
  c10::intrusive_ptr<c10::ivalue::Future> getFuture() override;
  c10::intrusive_ptr<c10::ivalue::Future> getFutureResult() override {
    if (submitPrefix_ && !state_->submitted &&
        state_->status() == flagcxExecutionResult::Pending) {
      try {
        submitPrefix_(FlagcxDeadline::max());
      } catch (...) {
        // A raced or failed submission can already have published its status.
        // Keep owner/usage errors visible while the operation is still pending.
        if (state_->status() == flagcxExecutionResult::Pending)
          throw;
      }
    }
    return state_->getResultFuture();
  }

private:
  void ensureGroupedResultPublished();
  void ensureSubmitted(FlagcxDeadline deadline);
  void waitOnCurrentStream(FlagcxDeadline deadline);
  void synchronizeUntil(FlagcxDeadline deadline, bool hostWait);
  void unregisterGraphWorks();
  std::shared_ptr<flagcxExecutionState> state_;
  std::shared_ptr<flagcxWorkCompletion> completion_;
  c10::intrusive_ptr<c10::ivalue::Future> future_;
  struct DeferredOutput {
    std::once_flag subscribed;
    flagcxExecutionState::P2POutput output;
  };
  std::unique_ptr<DeferredOutput> deferredOutput_;
  std::vector<at::Tensor> outputs_;
  // Capture this before c10d registers the returned Work. A wait can run
  // outside the graph-input context, including after a watchdog failure.
  const bool graphInput_ = c10d::allow_inflight_collective_as_graph_input();
  std::vector<c10::weak_intrusive_ptr<flagcxWork>> registeredChildren_;
  template <class T, class NullType>
  friend class c10::intrusive_ptr;
  // Weak registry tracking must not keep tensors or execution resources
  // alive after the last strong Work reference. The PG owns in-flight state.
  void release_resources() noexcept override {
    future_.reset();
    deferredOutput_.reset();
    outputs_.clear();
    submitPrefix_ = nullptr;
    state_.reset();
  }
  enum class Registration { Single, MultiOutput, ExplicitP2P };
  Registration registration_ = Registration::Single;
  bool needsRegistryCleanupOnWait() const {
    // Functional isend registers the source and the placeholder even when
    // c10d graph-input registration is disabled.
    return graphInput_ || (opType_ == OpType::SEND &&
                           registration_ == Registration::MultiOutput);
  }
  bool isBarrierOp_ = false;
  bool blockingWait_ = false;
  std::function<void(FlagcxDeadline)> submitPrefix_;
  std::atomic<bool> publicationFinished_{false};
  std::exception_ptr publicationError_;
  std::function<void()> releaseBeforeBarrier_;
};

class flagcxBackend : public Backend {
  static constexpr std::chrono::milliseconds kDefaultTimeout{
      std::chrono::minutes(30)};

public:
// TODO: check with all vendors to make sure their torch implementation support
// backend options
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
  struct TuneObjectKey {
    std::string commOp;
    size_t nBytes;

    bool operator<(const TuneObjectKey &other) const noexcept {
      if (other.commOp == commOp) {
        return nBytes < other.nBytes;
      }
      return commOp < other.commOp;
    }
  };

  struct Options : Backend::Options {
    explicit Options(bool enableTuner = false, int tuneGroupIdx = 0);

    static c10::intrusive_ptr<Options> create(bool enableTuner = false,
                                              int tuneGroupIdx = 0) {
      return c10::make_intrusive<Options>(enableTuner, tuneGroupIdx);
    }

    bool enableTuner{false};
    int tuneGroupIdx{0};
  };

  explicit flagcxBackend(
      const c10::intrusive_ptr<::c10d::Store> &store, int rank = -1,
      int size = -1, c10::intrusive_ptr<Options> options = Options::create(),
      std::chrono::milliseconds timeout = kDefaultTimeout);
#else
  explicit flagcxBackend(const c10::intrusive_ptr<::c10d::Store> &store,
                         int rank = -1, int size = -1,
                         std::chrono::milliseconds timeout = kDefaultTimeout);
#endif

  ~flagcxBackend() override;
  bool supportsCoalescing() const override { return true; }
  // Older DETAIL wrappers call the setter on construction. All ranks start
  // at zero, and wrapping an existing backend must not reset its sequence.
  void setSequenceNumberForGroup() override {}
  uint64_t getSequenceNumberForGroup() override {
    return collectiveSequence_.load(std::memory_order_relaxed);
  }
  void shutdown() override;

  void startCoalescing() override;
  void abortCoalescing();

  c10::intrusive_ptr<Work> endCoalescing() override;

  const std::string getBackendName() const override {
    static const std::string name{FLAGCX_BACKEND_NAME};
    return name;
  }

  // For specifying a composite optype, such as ALLGATHER and REDUCE_SCATTER
  c10::intrusive_ptr<Work> endCoalescing(OpType optype);

  c10::intrusive_ptr<Work>
  broadcast(std::vector<at::Tensor> &data,
            const BroadcastOptions &opts = BroadcastOptions()) override;

  c10::intrusive_ptr<Work>
  allreduce(std::vector<at::Tensor> &tensors,
            const AllreduceOptions &opts = AllreduceOptions()) override;

  c10::intrusive_ptr<Work>
  allreduce_coalesced(std::vector<at::Tensor> &tensors,
                      const AllreduceCoalescedOptions &opts =
                          AllreduceCoalescedOptions()) override;

  c10::intrusive_ptr<Work>
  reduce(std::vector<at::Tensor> &tensors,
         const ReduceOptions &opts = ReduceOptions()) override;

  c10::intrusive_ptr<Work>
  allgather(std::vector<std::vector<at::Tensor>> &outputTensors,
            std::vector<at::Tensor> &inputTensors,
            const AllgatherOptions &opts = AllgatherOptions()) override;

  c10::intrusive_ptr<Work>
  _allgather_base(at::Tensor &outputBuffer, at::Tensor &inputBuffer,
                  const AllgatherOptions &opts = AllgatherOptions()) override;

  c10::intrusive_ptr<Work> allgather_into_tensor_coalesced(
      std::vector<at::Tensor> &outputs, std::vector<at::Tensor> &inputs,
      const AllgatherOptions &opts = AllgatherOptions()) override;

  c10::intrusive_ptr<Work>
  barrier(const BarrierOptions &opts = BarrierOptions()) override;

  c10::intrusive_ptr<Work>
  gather(std::vector<std::vector<at::Tensor>> &outputTensors,
         std::vector<at::Tensor> &inputTensors,
         const GatherOptions &opts = GatherOptions()) override;

  c10::intrusive_ptr<Work>
  scatter(std::vector<at::Tensor> &outputTensors,
          std::vector<std::vector<at::Tensor>> &inputTensors,
          const ScatterOptions &opts = ScatterOptions()) override;

  c10::intrusive_ptr<Work> reduce_scatter(
      std::vector<at::Tensor> &outputTensors,
      std::vector<std::vector<at::Tensor>> &inputTensors,
      const ReduceScatterOptions &opts = ReduceScatterOptions()) override;

  c10::intrusive_ptr<Work> _reduce_scatter_base(
      at::Tensor &outputTensor, at::Tensor &inputTensor,
      const ReduceScatterOptions &opts = ReduceScatterOptions()) override;

  c10::intrusive_ptr<Work> reduce_scatter_tensor_coalesced(
      std::vector<at::Tensor> &outputs, std::vector<at::Tensor> &inputs,
      const ReduceScatterOptions &opts = ReduceScatterOptions()) override;

  c10::intrusive_ptr<Work>
  alltoall_base(at::Tensor &outputTensor, at::Tensor &inputTensor,
                std::vector<int64_t> &outputSplitSizes,
                std::vector<int64_t> &inputSplitSizes,
                const AllToAllOptions &opts = AllToAllOptions()) override;

  c10::intrusive_ptr<Work>
  alltoall(std::vector<at::Tensor> &outputTensors,
           std::vector<at::Tensor> &inputTensors,
           const AllToAllOptions &opts = AllToAllOptions()) override;

  c10::intrusive_ptr<Work> send(std::vector<at::Tensor> &tensors, int dstRank,
                                int tag) override;

  c10::intrusive_ptr<Work> recv(std::vector<at::Tensor> &tensors, int srcRank,
                                int tag) override;

  c10::intrusive_ptr<Work> recvAnysource(std::vector<at::Tensor> &tensors,
                                         int tag) override;

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
  void checkRecordingEnded();
  void recordTuneObject(flagcxCommOp_t commOp, flagcxDataType_t dataType,
                        size_t count);
  bool needRecording();
  static c10::intrusive_ptr<Backend> createFlagcxBackend(
      c10d::DistributedBackendOptions backendOptions,
      c10::intrusive_ptr<Options> extraOptions = Options::create());
#else
  static c10::intrusive_ptr<Backend>
  createFlagcxBackend(const c10::intrusive_ptr<::c10d::Store> &store, int rank,
                      int size, const std::chrono::duration<float> &timeout);
#endif

  static void flagcxBackendConstructor() {
    std::string devName = "cuda";
#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
    devName = "flagos";
#elif USE_NVIDIA_ADAPTOR
    devName = "cuda";
#elif USE_ASCEND_ADAPTOR
    devName = "npu";
#elif USE_ILUVATAR_ADAPTOR
    devName = "cuda";
#elif USE_CAMBRICON_ADAPTOR
    devName = "mlu";
#elif USE_METAX_ADAPTOR
    devName = "cuda";
#elif USE_PPU_ADAPTOR
    devName = "cuda";
#elif USE_MUSA_ADAPTOR
    devName = "musa";
#elif USE_DU_ADAPTOR
    devName = "cuda";
#elif USE_KUNLUNXIN_ADAPTOR
    devName = "cuda";
#elif USE_TSM_ADAPTOR
    devName = "txda";
#elif USE_ENFLAME_ADAPTOR
    devName = "gcu";
#elif USE_SUNRISE_ADAPTOR
    devName = "ptpu";
#endif
    py::object module = py::module::import("torch.distributed");
    py::object registerBackend =
        module.attr("Backend").attr("register_backend");
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
    registerBackend("flagcx", py::cpp_function(createFlagcxBackend),
                    py::arg("extended_api") = true,
                    py::arg("devices") = py::make_tuple(devName));
#else
    registerBackend("flagcx", py::cpp_function(createFlagcxBackend),
                    py::arg("devices") = py::make_tuple(devName));
#endif
  }

protected:
  using RankPair = flagcxPairComms::key_type;
  using CommKey = std::variant<int, RankPair>; // Device index or PG rank pair.
  struct CommunicationStream {
    explicit CommunicationStream(std::shared_ptr<flagcxStreamSlot> slot)
        : slot(std::move(slot)) {}
    std::shared_ptr<flagcxStreamSlot> slot;
    flagcxEvent inputReady;
    flagcxEvent peerGroupEnd;
    void waitForInput();
  };
  RankPair pairKey(int peer) const { return std::minmax(rank_, peer); }
  CommunicationStream &communicationStream(const CommKey &key);
  void initComm(at::Device dev);
  void validateDevice(at::Device dev) const;
  void bindDevice(at::Device dev);
  void initComm();
  std::shared_ptr<flagcxStreamSlot> prepareCollectiveStream(at::Device device,
                                                            bool async);
  std::shared_ptr<flagcxStreamSlot>
  selectCollectiveStream(c10::Stream caller, void *native,
                         std::shared_ptr<flagcxStreamSlot> slot);
  c10::intrusive_ptr<Work>
  collectiveResult(const c10::intrusive_ptr<flagcxWork> &,
                   const std::vector<at::Tensor> &outputs, bool async);
  void closePrefix(FlagcxDeadline deadline = FlagcxDeadline::max());
  using FutureStorages = std::vector<c10::ivalue::Future::WeakStorage>;
  c10::intrusive_ptr<flagcxWork>
  endCoalescingUntil(FlagcxDeadline deadline,
                     FutureStorages *deferred = nullptr);
  struct flagcxNativeGroup;
  void closeNativeGroup(flagcxComm_t comm,
                        const std::shared_ptr<flagcxExecutionState> &state,
                        bool waitForSubmission, FlagcxDeadline deadline,
                        std::unique_lock<flagcxCoreMutex> core = {});
  void groupEnd(bool waitForSubmission = true,
                FlagcxDeadline deadline = FlagcxDeadline::max(),
                std::unique_lock<flagcxCoreMutex> core = {});

  c10::intrusive_ptr<::c10d::Store> store_;
  int deviceId_ = 0;
  int deviceCount_ = 0;
  std::optional<c10::Device> boundDevice_;
  int status_ = 0; // 0: allocated, 1: initialized
  std::map<CommKey, CommunicationStream> communicationStreams_;
  std::shared_ptr<flagcxDeviceContext> deviceContext_;
  flagcxComm_t comm_ = nullptr;
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)
  const c10::intrusive_ptr<Options> options_;
  std::set<TuneObjectKey> tuneObjectSet_;
  // whether we finished recording tuning objects
  // a tuning object is a (commOp, nBytes) pair
  // we record the tuning objects that will occur in this communicator so that
  // flagcxTuner knows which communicator it is tuning
  bool recordingEnded = false;
#endif

  // Heterogeneous P2P uses the process-group communicator. Homogeneous P2P
  // uses dedicated pair communicators so that only the two peers need to
  // participate in communicator initialization.
  bool usePairComm_ = true;
  flagcxPairComms pairComms_;
  void retainFailedShutdown() noexcept;
  std::recursive_timed_mutex submissionMutex_;
  bool shutdownStarted_ = false;
  void trackRegistration(const c10::intrusive_ptr<flagcxWork> &work);
  // Functional calls may register results after the backend returns.
  // Never keep the Work alive solely to clean up those entries at PG exit.
  std::vector<c10::weak_intrusive_ptr<flagcxWork>> registrationCandidates_;
  struct ShutdownState;
  static std::shared_ptr<ShutdownState> makeShutdownState();
  std::shared_ptr<ShutdownState> shutdownState_ = makeShutdownState();
  std::shared_ptr<flagcxWorkCompletion> workCompletion_ =
      std::make_shared<flagcxWorkCompletion>();
  struct inflightTensorBatch {
    std::shared_ptr<flagcxExecutionState> state;
  };
  std::list<inflightTensorBatch> inflightTensorBatches_;
  std::atomic<uint64_t> collectiveSequence_{0};
  uint64_t nextBatchSequence_ = 1; // Protected by submissionMutex_.
  struct WatchdogState {
    std::list<inflightTensorBatch> batches;
    std::list<std::shared_ptr<flagcxTensorShelf>> shelves;
    std::mutex mutex;
    std::condition_variable cv;
    bool stop = false;
    bool exited = false;
    void
    releaseBeforeBarrier(uint64_t sequence,
                         const std::shared_ptr<flagcxWorkCompletion> &lifetime);
    std::exception_ptr startupError;
    void run(std::shared_ptr<flagcxWorkCompletion> lifetime,
             c10::Device device) noexcept;
  };
  const std::shared_ptr<WatchdogState> watchdog_ =
      std::make_shared<WatchdogState>();
  std::thread watchdogThread_;
  void prepareSubmission();
  void publishWorkFuture(const c10::intrusive_ptr<flagcxWork> &,
                         const std::vector<at::Tensor> &, FutureStorages = {});

  using inflightTensorIter = std::list<inflightTensorBatch>::iterator;
  c10::intrusive_ptr<flagcxWork> makeWork(OpType type,
                                          inflightTensorIter batch);
  enum class BatchKind { None, Collective, P2P };
  bool coalescingActive_ = false;
  std::thread::id coalescingOwner_;
  c10::intrusive_ptr<flagcxWork> lastPrefix_;
  FutureStorages coalescedStorages_;
  struct GroupedChild {
    // The batch owns execution. Only a caller or the c10d registry needs
    // the child result and its Future event.
    c10::weak_intrusive_ptr<flagcxWork> work;
    std::vector<at::Tensor> submittedViews;
  };
  std::vector<GroupedChild> groupedChildren_;
  void
  resetCoalescing(bool fenceAcceptedPrefix = false,
                  FlagcxDeadline deadline = FlagcxDeadline::max()) noexcept;
  void checkCoalescingOwner() const;
  class ChildGuard {
  public:
    explicit ChildGuard(flagcxBackend &backend);
    ~ChildGuard() noexcept;
    ChildGuard(const ChildGuard &) = delete;
    ChildGuard &operator=(const ChildGuard &) = delete;
    std::shared_ptr<flagcxStreamSlot> prepareCollective(at::Device device,
                                                        bool async);
    void beginSubmission() noexcept { canFencePrefix_ = false; }

  private:
    flagcxBackend &backend_;
    const int exceptions_ = std::uncaught_exceptions();
    bool canFencePrefix_ = true;
    c10::OptionalDeviceGuard operationDeviceGuard_;
  };

  BatchKind batchKind_ = BatchKind::None;
  bool isHeterogeneousP2PBatch() const {
    return batchKind_ == BatchKind::P2P && !usePairComm_;
  }
  bool collectiveGroupOpen_ = false;
  std::vector<std::function<void()>> collectivePostCopies_;
  void copyAfterCollective(at::Tensor dst, at::Tensor src,
                           const std::shared_ptr<flagcxStreamSlot> &slot);
  std::optional<inflightTensorIter> collectiveBatch_;
  c10::intrusive_ptr<Work> submitP2P(std::vector<at::Tensor> &tensors, int peer,
                                     OpType type);
  void beginP2PBatch(ChildGuard &child);
  void submitP2PBatch(inflightTensorIter batch, FlagcxDeadline deadline);
  void abortCollectiveGroup(bool fenceAcceptedPrefix,
                            FlagcxDeadline deadline) noexcept;
  const std::chrono::milliseconds timeout_;

  struct pendingP2POp {
    int peer;
    std::function<void(flagcxComm_t)> submit;
  };
  std::vector<pendingP2POp> pendingP2POps_;
  std::optional<inflightTensorIter> p2pBatch_;
  inflightTensorIter
  prepareTensorBatch(const std::shared_ptr<flagcxStreamSlot> &slot,
                     std::chrono::milliseconds opTimeout = kUnsetTimeout);
  void checkSubmissionHealthy();
  void finishTensorBatch(inflightTensorIter batch, bool force = false);
  void finishTensorBatchOnError(
      inflightTensorIter batch, bool mayHaveSubmitted,
      flagcxExecutionResult result = flagcxExecutionResult::Error) noexcept;
  class retainedTensorBatch {
  public:
    retainedTensorBatch(flagcxBackend &backend,
                        const std::shared_ptr<flagcxStreamSlot> &slot,
                        std::chrono::milliseconds opTimeout);
    ~retainedTensorBatch() noexcept;
    retainedTensorBatch(const retainedTensorBatch &) = delete;
    retainedTensorBatch &operator=(const retainedTensorBatch &) = delete;
    void add(const at::Tensor &tensor);
    void add(const std::vector<at::Tensor> &tensors);
    at::Tensor contiguousBuffer(const at::Tensor &tensor,
                                bool forceStaging = false);
    at::Tensor packInput(const at::Tensor &tensor);
    void markStaging() noexcept { stage_ = Staging; }
    void markSubmitted() noexcept {
      stage_ = Native;
      batch_->state->submissionStarted = true;
    }
    c10::intrusive_ptr<flagcxWork> makeWork(OpType type) {
      return backend_.makeWork(type, batch_);
    }
    c10::intrusive_ptr<Work> finish(const c10::intrusive_ptr<flagcxWork> &work,
                                    const std::vector<at::Tensor> &outputs,
                                    bool async);

  private:
    flagcxBackend &backend_;
    inflightTensorIter batch_;
    // The batch flag includes earlier children. This stage is per child.
    enum Stage { Preparing, Staging, Native } stage_ = Preparing;
    bool finished_ = false;
  };
  flagcxComm_t getOrCreatePairComm(int peer);

private:
  template <class T, class NullType>
  friend class c10::intrusive_ptr;
  void release_resources() noexcept override;
  void initializeBackend();
  template <typename OpOptions, typename Fn>
  c10::intrusive_ptr<Work>
  collectiveInPlace(ChildGuard &region, std::vector<at::Tensor> &tensors,
                    const OpOptions &opts, OpType type, flagcxCommOp_t commOp,
                    flagcxDataType_t dataType, bool isRoot, Fn submit);

  template <typename OpOptions, typename Fn>
  c10::intrusive_ptr<Work> collectiveCoalesced(ChildGuard &region,
                                               std::vector<at::Tensor> &input,
                                               std::vector<at::Tensor> &output,
                                               const OpOptions &opts, Fn fn);
};

} // namespace c10d
