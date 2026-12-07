/*************************************************************************
 * Copyright (c) 2025 by MetaX Integrated Circuits (Shanghai) Co., Ltd.
   All Rights Reserved.
 * Copyright (c) 2025 by DU. All Rights Reserved.
 ************************************************************************/
#pragma once

#include <c10/core/DeviceGuard.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/Types.hpp>
#include <torch/csrc/distributed/c10d/Utils.hpp>
#include <torch/csrc/distributed/c10d/Work.hpp>
#include <torch/python.h>

#include <c10/core/Storage.h>

#include <atomic>
#include <condition_variable>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <pybind11/chrono.h>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cleanup_flagcx.hpp"
#include "event_flagcx.hpp"
#include "stream_guard_flagcx.hpp"
#include "utils_flagcx.hpp"

namespace c10d {

constexpr const char *FLAGCX_BACKEND_NAME = "flagcx";

// Work methods and shutdown share this lock until SDK resources are drained.
struct flagcxWorkCompletion {
  std::mutex mutex;
  bool completed = false;
};

class flagcxWork : public Work {
  friend class flagcxBackend;

public:
  flagcxWork(OpType opType, flagcxStream_t stream,
             flagcxDeviceHandle_t devHandle,
             std::shared_ptr<flagcxWorkCompletion> completion,
             c10::intrusive_ptr<c10::ivalue::Future> future =
                 nullptr, // future of the output
             int deviceId = 0)
      : Work(-1, // rank, only used by recvAnySource, irrelevant in this
                 // implementation
             opType),
        stream_(stream), devHandle_(devHandle),
        completion_(std::move(completion)), future_(std::move(future)),
        deviceId_(deviceId), isBarrierOp_(false) {
#if USE_NVIDIA_ADAPTOR
    event_ = std::make_unique<flagcxCudaEvent>();
#elif USE_PPU_ADAPTOR
    event_ = std::make_unique<flagcxPpuEvent>();
#elif USE_ASCEND_ADAPTOR
    event_ = std::make_unique<flagcxCannEvent>();
#elif USE_ILUVATAR_ADAPTOR
    event_ = std::make_unique<flagcxIxcudaEvent>();
#elif USE_CAMBRICON_ADAPTOR
    event_ = std::make_unique<flagcxMluEvent>();
#elif USE_METAX_ADAPTOR
    event_ = std::make_unique<flagcxMacaEvent>();
#elif USE_MUSA_ADAPTOR
    event_ = std::make_unique<flagcxMusaEvent>();
#elif USE_DU_ADAPTOR
    event_ = std::make_unique<flagcxDuEvent>();
#elif USE_KUNLUNXIN_ADAPTOR
    event_ = std::make_unique<flagcxXpuEvent>();
#elif USE_AMD_ADAPTOR
    event_ = std::make_unique<flagcxHipEvent>();
#elif USE_TSM_ADAPTOR
    event_ = std::make_unique<flagcxTxdaEvent>();
#elif USE_ENFLAME_ADAPTOR
    event_ = std::make_unique<flagcxTopsEvent>();
#elif USE_SUNRISE_ADAPTOR
    event_ = std::make_unique<flagcxPtpuEvent>();
#endif
#if defined(USE_ASCEND_ADAPTOR) && !defined(FLAGCX_TORCH_BACKEND_FLAGOS)
    // Keep a private copy of the stream handle.
    //
    // On this path flagcxStream_t points into the backend's aclStreams_ slot,
    // which the next getStreamByIndex() call overwrites. A Work outlives the
    // call that created it, so without this copy an asynchronous Work
    // submitted on one stream could observe another one by the time wait()
    // runs, and streamSynchronize() would then synchronize the wrong stream
    // for isBarrierOp_ Works.
    if (stream != nullptr) {
      ownedStream_ = *reinterpret_cast<aclrtStream *>(stream);
      stream_ = reinterpret_cast<flagcxStream_t>(&ownedStream_);
    }
#endif
  }
  bool isCompleted() override;
  bool isSuccess() const override;
  bool wait(std::chrono::milliseconds timeout = kUnsetTimeout) override;
  c10::intrusive_ptr<c10::ivalue::Future> getFuture() override;

private:
#if defined(USE_ASCEND_ADAPTOR) && !defined(FLAGCX_TORCH_BACKEND_FLAGOS)
  // Storage behind stream_; never rewritten for the lifetime of this Work.
  aclrtStream ownedStream_ = nullptr;
#endif
  flagcxStream_t stream_;
  flagcxDeviceHandle_t devHandle_;
  std::shared_ptr<flagcxWorkCompletion> completion_;
  c10::intrusive_ptr<c10::ivalue::Future> future_;
  std::vector<at::Tensor> stashedTensors_;
  int deviceId_;
  bool isBarrierOp_;
  std::unique_ptr<flagcxEvent> event_;
};

class flagcxBackend : public Backend {
public:
// TODO: check with all vendors to make sure their torch implementation support
// backend options
#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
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
      int size = -1, c10::intrusive_ptr<Options> options = Options::create());
#else
  explicit flagcxBackend(const c10::intrusive_ptr<::c10d::Store> &store,
                         int rank = -1, int size = -1);
#endif

  ~flagcxBackend() override;
  void shutdown();

  void startCoalescing() override;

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

#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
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

  static void flagcxBackendConstructor() __attribute__((constructor)) {
    std::string devName = "cuda";
#ifdef USE_NVIDIA_ADAPTOR
    devName = "cuda";
#elif USE_ASCEND_ADAPTOR
#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
    devName = "flagos";
#else
    devName = "npu";
#endif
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
#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
    devName = "flagos";
#else
    devName = "txda";
#endif
#elif USE_ENFLAME_ADAPTOR
#ifdef FLAGCX_TORCH_BACKEND_FLAGOS
    devName = "flagos";
#else
    devName = "gcu";
#endif
#elif USE_SUNRISE_ADAPTOR
    devName = "ptpu";
#endif
    py::object module = py::module::import("torch.distributed");
    py::object registerBackend =
        module.attr("Backend").attr("register_backend");
#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
    registerBackend("flagcx", py::cpp_function(createFlagcxBackend),
                    py::arg("extended_api") = true,
                    py::arg("devices") = py::make_tuple(devName));
#else
    registerBackend("flagcx", py::cpp_function(createFlagcxBackend),
                    py::arg("devices") = py::make_tuple(devName));
#endif
  }

protected:
  flagcxStream_t getStreamByIndex(int streamId);
  std::unique_ptr<flagcxEvent> &getEventByIndex(int eventId);
  void initComm(at::Device dev, bool groupedP2p = false);
  void initComm();
  void syncStream(at::Device device, int index = 0);
  void groupStart();
  void groupEnd();

  c10::intrusive_ptr<::c10d::Store> store_;
  int nDevs_;
  int deviceId_;
  int status_; // 0: allocated, 1: initialized
  std::unordered_map<int, flagcxStream_t> flagcxStreams_;
  std::unordered_map<int, std::unique_ptr<flagcxEvent>> flagcxEvents_;
  flagcxDeviceHandle_t devHandle_ = nullptr;
  flagcxComm_t comm_ = nullptr;
#if (defined(USE_NVIDIA_ADAPTOR) || defined(USE_METAX_ADAPTOR)) &&             \
    defined(TORCH_VER_GE_250)
  const c10::intrusive_ptr<Options> options_;
  std::set<TuneObjectKey> tuneObjectSet_;
  // whether we finished recording tuning objects
  // a tuning object is a (commOp, nBytes) pair
  // we record the tuning objects that will occur in this communicator so that
  // flagcxTuner knows which communicator it is tuning
  bool recordingEnded = false;
#endif
#if defined(USE_ASCEND_ADAPTOR) && !defined(FLAGCX_TORCH_BACKEND_FLAGOS)
  // One slot per stream id. This used to be a single aclrtStream member while
  // flagcxStreams_ stored a pointer to it, so different stream ids aliased the
  // same storage.
  std::unordered_map<int, aclrtStream> aclStreams_;
#endif
  // Keep the Torch identity of the submission stream while a group is open.
  std::optional<c10::Stream> coalescedStream_;

  // Heterogeneous P2P uses the process-group communicator. Homogeneous P2P
  // uses dedicated pair communicators so that only the two peers need to
  // participate in communicator initialization.
  bool usePairComm_ = true;
  flagcxPairComms pairComms_;
  void stopTensorReaper() noexcept;
  void retainFailedShutdown();
  struct ShutdownState;
  std::shared_ptr<ShutdownState> shutdownState_;
  std::shared_ptr<flagcxWorkCompletion> workCompletion_ =
      std::make_shared<flagcxWorkCompletion>();
  struct pairCoalesceCtx {
    bool active = false;
    int deviceId = -1;
    struct PendingOp {
      int peer;
      at::Tensor tensor;
      std::function<void()> submit;
    };
    std::vector<PendingOp> pendingOps;
  };
  pairCoalesceCtx pairCoalesce_;
  struct inflightTensorBatch {
    flagcxEvent_t event = nullptr;
    flagcxStream_t stream = nullptr;
    int deviceId = -1;
    bool recorded = false;
    bool completed = false;
    bool completionUncertain = false;
    bool ownsStreamWrapper = false;
    // Storage keeps queued buffers alive without retaining Python Tensor
    // wrappers that would need the GIL when released by the reaper.
    std::vector<c10::Storage> storages;
  };
  std::list<inflightTensorBatch> inflightTensorBatches_;
  std::list<inflightTensorBatch> reapingTensorBatches_;
  std::mutex tensorReaperMutex_;
  std::condition_variable tensorReaperCv_;
  std::thread tensorReaperThread_;
  bool stopTensorReaper_ = false;
  std::atomic<bool> submissionUnsafe_{false};
  using inflightTensorIter = std::list<inflightTensorBatch>::iterator;
  struct heteroCoalesceCtx {
    bool active = false;
    bool groupOpen = false;
    bool mayHaveSubmitted = false;
    int deviceId = -1;
    std::optional<at::Device> device;
    std::optional<inflightTensorIter> batch;
  };
  heteroCoalesceCtx heteroCoalesce_;
  struct collectiveCoalesceCtx {
    bool active = false;
    bool groupOpen = false;
    bool mayHaveSubmitted = false;
    int deviceId = -1;
    std::optional<at::Device> device;
    std::optional<inflightTensorIter> batch;
  };
  collectiveCoalesceCtx collectiveCoalesce_;
  // Ordinary collectives submit immediately inside a device-bound Torch group.
  std::vector<c10::Storage> immediateStorages_;
  c10::intrusive_ptr<Work> immediateBarrier_;
  bool isCoalescing() const noexcept {
    return pairCoalesce_.active || heteroCoalesce_.active;
  }
  inflightTensorIter prepareTensorBatch(int deviceId, flagcxStream_t stream);
  void checkSubmissionHealthy();
  void runTensorReaper() noexcept;
  void discardTensorBatch(inflightTensorIter batch) noexcept;
  void finishTensorBatch(inflightTensorIter batch);
  void finishTensorBatchOnError(inflightTensorIter batch,
                                bool mayHaveSubmitted) noexcept;
  void publishWorkFuture(const c10::intrusive_ptr<flagcxWork> &work,
                         flagcxStream_t stream, at::Device device,
                         c10::IValue value,
                         const std::vector<c10::Storage> &storages);
  class retainedTensorBatch {
  public:
    retainedTensorBatch(flagcxBackend &backend, int deviceId,
                        flagcxStream_t stream);
    ~retainedTensorBatch() noexcept;
    retainedTensorBatch(const retainedTensorBatch &) = delete;
    retainedTensorBatch &operator=(const retainedTensorBatch &) = delete;
    void add(const at::Tensor &tensor);
    void add(const std::vector<at::Tensor> &tensors);
    const std::vector<c10::Storage> &storages() const noexcept {
      return batch_->storages;
    }
    void markSubmitted() noexcept { mayHaveSubmitted_ = true; }
    void finish();

  private:
    flagcxBackend &backend_;
    inflightTensorIter batch_;
    bool mayHaveSubmitted_ = false;
    bool finished_ = false;
  };
  flagcxStream_t ensureCollectiveCoalesce(at::Device device);
  void abortPairCoalescing() noexcept;
  void abortHeteroCoalescing() noexcept;
  void abortCollectiveCoalescing() noexcept;
  flagcxComm_t getOrCreatePairComm(int peer);

private:
  // Helper that encapsulates work shared across all collective communication
  // primitives.  The callbacks have the following signatures:
  //
  //    flagcxResult_t fn(at::Tensor& input, at::Tensor& output,
  //                    flagcxComm_t, flagcxStream_t&);
  template <typename Fn>
  c10::intrusive_ptr<Work> collectiveCoalesced(std::vector<at::Tensor> &input,
                                               std::vector<at::Tensor> &output,
                                               Fn fn, OpType opType);
};

} // namespace c10d
