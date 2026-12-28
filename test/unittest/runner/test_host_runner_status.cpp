#include "adaptor.h"
#include "global_comm.h"
#include "runner.h"
#include <cstring>
#include <functional>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

class HostRunnerStatus : public ::testing::Test {
public:
  inline static HostRunnerStatus *active;
  flagcxDeviceAdaptor device = {}, *savedDevice;
  flagcxCCLAdaptor host = {}, *savedHost;
  flagcxComm comm = {};
  flagcxResult_t status = flagcxSuccess;
  int copies = 0;
  int waits = 0, closes = 0;
  std::vector<std::function<void()>> queued;
  std::vector<flagcxStream_t> streams;
  void deferCopies() {
    device.deviceMemcpy = [](void *dst, void *src, size_t bytes,
                             flagcxMemcpyType_t, flagcxStream_t stream,
                             void *) {
      ++active->copies;
      EXPECT_NE(stream, nullptr);
      active->streams.push_back(stream);
      active->queued.emplace_back([=] { memcpy(dst, src, bytes); });
      return flagcxSuccess;
    };
    device.streamSynchronize = [](flagcxStream_t stream) {
      EXPECT_EQ(stream, active->streams.back());
      ++active->waits;
      if (active->status != flagcxSuccess)
        return active->status;
      for (auto &copy : active->queued)
        copy();
      active->queued.clear();
      return flagcxSuccess;
    };
  }
  int staged = 42, output = 0;
  std::vector<unsigned char> scatterIn, scatterOut;
  int scatterRoot = 0;
  int scatterSendRequests = 0, scatterOutputRequests = 0;
  void SetUp() override {
    active = this;
    savedDevice = deviceAdaptor;
    savedHost = cclAdaptors[flagcxCCLAdaptorHost];
    deviceAdaptor = &device;
    cclAdaptors[flagcxCCLAdaptorHost] = &host;
    host.groupStart = host.groupEnd = [] { return active->status; };
    host.getStagedBuffer = [](flagcxInnerComm_t, void **out, size_t, int) {
      *out = &active->staged;
      return flagcxSuccess;
    };
    host.recv = [](void *, size_t, flagcxDataType_t, int, flagcxInnerComm_t,
                   flagcxStream_t) { return flagcxSuccess; };
    device.deviceMemcpy = [](void *dst, void *src, size_t bytes,
                             flagcxMemcpyType_t, flagcxStream_t, void *) {
      ++active->copies;
      memcpy(dst, src, bytes);
      return flagcxSuccess;
    };
  }
  void TearDown() override {
    deviceAdaptor = savedDevice;
    cclAdaptors[flagcxCCLAdaptorHost] = savedHost;
  }
  void receive() {
    EXPECT_EQ(hostRunner.recv(&output, 1, flagcxInt, 0, &comm, nullptr),
              flagcxSuccess);
  }
};

TEST_F(HostRunnerStatus, GatherReservesFullOutputOnlyOnRoot) {
  host.getStagedBuffer = [](flagcxInnerComm_t, void **out, size_t bytes,
                            int id) {
    auto &buffer = id ? active->scatterOut : active->scatterIn;
    buffer.assign(bytes, 0);
    *out = buffer.data();
    return flagcxSuccess;
  };
  host.gather = [](const void *, void *out, size_t count, flagcxDataType_t,
                   int root, flagcxInnerComm_t, flagcxStream_t) {
    if (root == active->comm.rank) {
      if (active->scatterOut.size() != count * active->comm.nranks)
        return flagcxInvalidUsage;
      memset(out, 9, active->scatterOut.size());
    }
    return flagcxSuccess;
  };
  comm.nranks = 2;
  const size_t bytes = 5 * 1024 * 1024;
  std::vector<unsigned char> input(bytes, 1), result(bytes * comm.nranks);
  for (int root : {0, 1}) {
    for (int rank : {0, 1}) {
      copies = 0;
      comm.rank = rank;
      ASSERT_EQ(hostRunner.gather(input.data(),
                                  rank == root ? result.data() : nullptr, bytes,
                                  flagcxUint8, root, &comm, nullptr),
                flagcxSuccess);
      EXPECT_EQ(copies, rank == root ? 2 : 1);
      if (rank == root) {
        EXPECT_EQ(result.back(), 9);
      }
    }
  }
}

TEST_F(HostRunnerStatus, BroadcastReadsOnlyRootAndSupportsInPlaceHostCcl) {
  int in = 0, out = 0;
  host.getStagedBuffer = [](flagcxInnerComm_t, void **ptr, size_t, int id) {
    *ptr = id ? &active->output : &active->staged;
    return flagcxSuccess;
  };
  host.broadcast = [](const void *src, void *dst, size_t, flagcxDataType_t,
                      int root, flagcxInnerComm_t, flagcxStream_t) {
    if (active->comm.rank == root)
      EXPECT_EQ(*static_cast<const int *>(src), 7);
    else
      *static_cast<int *>(dst) = 7;
    return flagcxSuccess;
  };
  comm.nranks = 2;
  for (int rank : {1, 0}) {
    comm.rank = rank;
    in = 7;
    out = -1;
    ASSERT_EQ(hostRunner.broadcast(rank == 1 ? &in : nullptr, &out, 1,
                                   flagcxInt, 1, &comm, nullptr),
              flagcxSuccess);
    EXPECT_EQ(out, 7);
    ASSERT_EQ(hostRunner.broadcast(&in, &in, 1, flagcxInt, 1, &comm, nullptr),
              flagcxSuccess);
    EXPECT_EQ(in, 7);
  }
}

TEST_F(HostRunnerStatus, OnlyScatterRootReadsDeviceInput) {
  host.getStagedBuffer = [](flagcxInnerComm_t, void **out, size_t bytes,
                            int kind) {
    if (kind == flagcxHostStageSend) {
      EXPECT_EQ(active->comm.rank, active->scatterRoot);
      ++active->scatterSendRequests;
    } else {
      EXPECT_EQ(kind, flagcxHostStageCollectiveOutput);
      ++active->scatterOutputRequests;
    }
    auto &buffer =
        kind == flagcxHostStageSend ? active->scatterIn : active->scatterOut;
    buffer.assign(bytes, 0);
    *out = buffer.data();
    return flagcxSuccess;
  };
  device.deviceMemcpy = [](void *dst, void *src, size_t bytes,
                           flagcxMemcpyType_t kind, flagcxStream_t, void *) {
    if (kind == flagcxMemcpyDeviceToHost) {
      EXPECT_EQ(active->comm.rank, active->scatterRoot);
      EXPECT_EQ(dst, active->scatterIn.data());
      EXPECT_EQ(bytes, active->scatterIn.size());
      if (active->comm.rank != active->scatterRoot)
        return flagcxInvalidUsage; // Never read beyond the placeholder.
    } else {
      EXPECT_EQ(kind, flagcxMemcpyHostToDevice);
      EXPECT_EQ(src, active->scatterOut.data());
      EXPECT_EQ(bytes, active->scatterOut.size());
    }
    ++active->copies;
    memcpy(dst, src, bytes);
    return flagcxSuccess;
  };
  host.scatter = [](const void *in, void *out, size_t count,
                    flagcxDataType_t type, int root, flagcxInnerComm_t,
                    flagcxStream_t) {
    const auto bytes = count * getFlagcxDataTypeSize(type);
    if (active->comm.rank == root) {
      EXPECT_EQ(active->scatterIn.size(), active->comm.nranks * bytes);
      EXPECT_EQ(in, active->scatterIn.data());
    } else {
      EXPECT_EQ(in, nullptr);
    }
    EXPECT_EQ(active->scatterOut.size(), bytes);
    EXPECT_EQ(active->copies, active->comm.rank == root ? 1 : 0);
    if (active->comm.rank == root)
      memcpy(out, static_cast<const unsigned char *>(in) + root * bytes, bytes);
    else
      memset(out, active->comm.rank + 1, bytes);
    return flagcxSuccess;
  };
  for (int ranks : {2, 3}) {
    comm.nranks = ranks;
    const auto type = ranks == 2 ? flagcxFloat : flagcxUint8;
    const size_t count = ranks == 2 ? 32 : 7;
    const auto bytes = count * getFlagcxDataTypeSize(type);
    std::vector<unsigned char> inputs(ranks * bytes);
    for (int i = 0; i < ranks; ++i)
      memset(inputs.data() + i * bytes, i + 1, bytes);
    for (int root : {ranks - 1, 0, ranks - 1}) {
      scatterRoot = root;
      for (int rank = 0; rank < ranks; ++rank) {
        comm.rank = rank;
        copies = 0;
        scatterSendRequests = scatterOutputRequests = 0;
        unsigned char placeholder = 0;
        std::vector<unsigned char> result(bytes);
        ASSERT_EQ(hostRunner.scatter(
                      rank == root ? inputs.data() : &placeholder,
                      result.data(), count, type, root, &comm, nullptr),
                  flagcxSuccess);
        EXPECT_EQ(scatterSendRequests, rank == root ? 1 : 0);
        EXPECT_EQ(scatterOutputRequests, 1);
        EXPECT_EQ(copies, rank == root ? 2 : 1);
        EXPECT_EQ(result, std::vector<unsigned char>(bytes, rank + 1));
      }
    }
  }
}

TEST_F(HostRunnerStatus, RejectedReceiveNeverQueuesACopy) {
  host.recv = [](void *, size_t, flagcxDataType_t, int, flagcxInnerComm_t,
                 flagcxStream_t) {
    if (active->status == flagcxRemoteError)
      throw std::runtime_error("injected receive submission failure");
    return active->status;
  };
  for (auto failure : {flagcxRemoteError, flagcxInvalidArgument}) {
    for (bool prior : {false, true}) {
      copies = output = 0;
      int rejected = -1;
      ASSERT_EQ(hostRunner.groupStart(), flagcxSuccess);
      if (prior)
        receive();
      status = failure;
      EXPECT_EQ(hostRunner.recv(&rejected, 1, flagcxInt, 0, &comm, nullptr),
                failure);
      EXPECT_EQ(comm.hostPendingCopies, prior ? 1u : 0u);
      status = flagcxSuccess;
      ASSERT_EQ(hostRunner.groupEnd(), flagcxSuccess);
      EXPECT_EQ(output, prior ? staged : 0);
      EXPECT_EQ(rejected, -1);
      EXPECT_EQ(copies, prior ? 1 : 0);
      EXPECT_EQ(comm.hostPendingCopies, 0u);
    }
  }
  ASSERT_EQ(hostRunner.groupStart(), flagcxSuccess);
  receive();
  EXPECT_EQ(hostRunner.groupEnd(), flagcxSuccess);
  EXPECT_EQ(comm.hostPendingCopies, 0u);
}

TEST_F(HostRunnerStatus, PendingAndFailedGroupEndKeepReceivesUntilSuccess) {
  ASSERT_EQ(hostRunner.groupStart(), flagcxSuccess);
  receive();
  for (auto result : {flagcxInProgress, flagcxRemoteError}) {
    status = result;
    EXPECT_EQ(hostRunner.groupEnd(), result);
    EXPECT_EQ(copies, 0);
    EXPECT_EQ(output, 0);
  }
  status = flagcxSuccess;
  EXPECT_EQ(hostRunner.groupEnd(), flagcxSuccess);
  EXPECT_EQ(copies, 1);
  EXPECT_EQ(output, staged);
  EXPECT_EQ(hostRunner.groupStart(), flagcxSuccess);
  EXPECT_EQ(hostRunner.groupEnd(), flagcxSuccess);
  EXPECT_EQ(copies, 1);
}

class HostGroupStatus : public HostRunnerStatus {
  const bool hadHost = getenv("FLAGCX_USE_HOST_COMM") != nullptr;
  const bool hadHetero = getenv("FLAGCX_USE_HETERO_COMM") != nullptr;
  const std::string oldHost = hadHost ? getenv("FLAGCX_USE_HOST_COMM") : "";
  const std::string oldHetero =
      hadHetero ? getenv("FLAGCX_USE_HETERO_COMM") : "";

protected:
  void SetUp() override {
    HostRunnerStatus::SetUp();
    setenv("FLAGCX_USE_HOST_COMM", "1", 1);
    setenv("FLAGCX_USE_HETERO_COMM", "0", 1);
    comm.commType = flagcxCommunicatorHybrid;
  }
  void TearDown() override {
    if (hadHost)
      setenv("FLAGCX_USE_HOST_COMM", oldHost.c_str(), 1);
    else
      unsetenv("FLAGCX_USE_HOST_COMM");
    if (hadHetero)
      setenv("FLAGCX_USE_HETERO_COMM", oldHetero.c_str(), 1);
    else
      unsetenv("FLAGCX_USE_HETERO_COMM");
    HostRunnerStatus::TearDown();
  }
};

TEST_F(HostGroupStatus, DetachedGroupDoesNotCopyIntoTheNextGroup) {
  comm.hostComm = reinterpret_cast<flagcxInnerComm_t>(&comm);
  host.groupEnd = [] {
    auto *wait = flagcxGroupWaitGet();
    EXPECT_NE(wait, nullptr);
    if (!wait)
      return flagcxInternalError;
    if (wait->detachOwner != active->comm.hostComm) {
      EXPECT_TRUE(wait->isolationOnly);
      EXPECT_NE(wait->detachOwner, nullptr);
      return flagcxSuccess;
    }
    EXPECT_FALSE(wait->isolationOnly);
    wait->groupDetached = true;
    return flagcxRemoteError;
  };
  ASSERT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
  receive();
  receive();
  EXPECT_EQ(comm.hostPendingCopies, 2u);
  flagcxGroupWait wait{};
  auto *previous = flagcxGroupWaitBegin(&wait, UINT64_MAX);
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxRemoteError);
  EXPECT_EQ(flagcxGroupWaitGet(), &wait);
  flagcxGroupWaitEnd(previous);
  EXPECT_FALSE(flagcxGroupIsOpen());
  EXPECT_EQ(comm.hostPendingCopies, 0u);
  EXPECT_EQ(copies, 0);

  flagcxComm other{};
  other.commType = flagcxCommunicatorHybrid;
  other.hostComm = reinterpret_cast<flagcxInnerComm_t>(&other);
  int value = 0;
  ASSERT_EQ(flagcxGroupStart(&other), flagcxSuccess);
  ASSERT_EQ(hostRunner.recv(&value, 1, flagcxInt, 0, &other, nullptr),
            flagcxSuccess);
  ASSERT_EQ(flagcxGroupEnd(&other), flagcxSuccess);
  EXPECT_EQ(flagcxGroupWaitGet(), nullptr);
  EXPECT_EQ(value, staged);
  EXPECT_EQ(output, 0);
  EXPECT_EQ(copies, 1);
  EXPECT_FALSE(flagcxGroupIsOpen());
  value = 0;
  ASSERT_EQ(hostRunner.recv(&value, 1, flagcxInt, 0, &other, nullptr),
            flagcxSuccess);
  EXPECT_EQ(value, staged);
}

TEST_F(HostGroupStatus, OnlyOuterCloseCanRequestDetachment) {
  comm.hostComm = reinterpret_cast<flagcxInnerComm_t>(&comm);
  flagcxComm other{};
  other.commType = flagcxCommunicatorHybrid;
  other.hostComm = reinterpret_cast<flagcxInnerComm_t>(&other);
  host.groupEnd = [] { return flagcxSuccess; };
  ASSERT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
  ASSERT_EQ(flagcxGroupStart(&other), flagcxSuccess);
  int value = 0;
  ASSERT_EQ(hostRunner.recv(&value, 1, flagcxInt, 0, &other, nullptr),
            flagcxSuccess);
  flagcxGroupWait wait{};
  auto *previous = flagcxGroupWaitBegin(&wait, UINT64_MAX);
  EXPECT_EQ(flagcxGroupEnd(&other), flagcxSuccess);
  EXPECT_EQ(wait.detachOwner, nullptr);
  EXPECT_TRUE(flagcxGroupIsOpen());
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxSuccess);
  EXPECT_EQ(wait.detachOwner, comm.hostComm);
  flagcxGroupWaitEnd(previous);
  EXPECT_FALSE(flagcxGroupIsOpen());
  EXPECT_EQ(value, staged);
}

TEST_F(HostGroupStatus, CoreReportsOpenBoundaryUntilHostCopyCompletes) {
  deferCopies();
  host.groupEnd = [] {
    // First delay the transport, then fail the deferred device copy drain.
    if (active->status == flagcxInProgress)
      return flagcxInProgress;
    ++active->closes;
    return flagcxSuccess;
  };
  EXPECT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
  EXPECT_EQ(hostRunner.recv(&output, 1, flagcxInt, 0, &comm,
                            reinterpret_cast<flagcxStream_t>(&output)),
            flagcxSuccess);
  for (auto error : {flagcxInProgress, flagcxUnhandledDeviceError}) {
    status = error;
    EXPECT_EQ(flagcxGroupEnd(&comm), error);
    EXPECT_TRUE(flagcxGroupIsOpen());
    EXPECT_EQ(output, 0);
  }
  status = flagcxSuccess;
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxSuccess);
  EXPECT_FALSE(flagcxGroupIsOpen());
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxInvalidUsage);
  EXPECT_EQ(output, staged);
  EXPECT_EQ(closes, 1);
  EXPECT_EQ(copies, 1);
}

TEST_F(HostGroupStatus, PendingReceiveDrainDoesNotReplayCopyOrTransport) {
  deferCopies();
  host.groupEnd = [] {
    ++active->closes;
    return flagcxSuccess;
  };
  auto stream = reinterpret_cast<flagcxStream_t>(&output);
  ASSERT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
  ASSERT_EQ(hostRunner.recv(&output, 1, flagcxInt, 0, &comm, stream),
            flagcxSuccess);
  status = flagcxInProgress;
  for (int i = 0; i < 2; ++i) {
    EXPECT_EQ(flagcxGroupEnd(&comm), flagcxInProgress);
    EXPECT_TRUE(flagcxGroupIsOpen());
    EXPECT_EQ(comm.hostCopyStream, stream);
    EXPECT_EQ(comm.hostPendingCopies, 1u);
    EXPECT_EQ(output, 0);
  }
  status = flagcxSuccess;
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxSuccess);
  EXPECT_FALSE(flagcxGroupIsOpen());
  EXPECT_EQ(comm.hostPendingCopies, 0u);
  EXPECT_EQ(comm.hostCopyStream, nullptr);
  EXPECT_EQ(output, staged);
  EXPECT_EQ(closes, 1);
  EXPECT_EQ(copies, 1);
  EXPECT_EQ(waits, 3);
}

TEST_F(HostGroupStatus, DrainBeforeReceiveRetryPreservesPendingStatus) {
  deferCopies();
  auto stream = reinterpret_cast<flagcxStream_t>(&output);
  ASSERT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
  ASSERT_EQ(hostRunner.recv(&output, 1, flagcxInt, 0, &comm, stream),
            flagcxSuccess);
  // An enqueue error takes precedence over the best-effort drain.
  device.deviceMemcpy = [](void *, void *, size_t, flagcxMemcpyType_t,
                           flagcxStream_t s, void *) {
    active->streams.push_back(s);
    return flagcxUnhandledDeviceError;
  };
  host.groupEnd = [] { return flagcxSuccess; };
  status = flagcxInProgress;
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxUnhandledDeviceError);
  EXPECT_TRUE(flagcxGroupIsOpen());
  deferCopies();
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxInProgress);
  EXPECT_TRUE(flagcxGroupIsOpen());
  EXPECT_EQ(comm.hostCopyStream, stream);
  EXPECT_EQ(comm.hostPendingCopies, 1u);
  EXPECT_EQ(copies, 0);
  status = flagcxSuccess;
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxSuccess);
  EXPECT_FALSE(flagcxGroupIsOpen());
  EXPECT_EQ(copies, 1);
  EXPECT_EQ(output, staged);
}

TEST_F(HostGroupStatus, NestedPendingEndDoesNotConsumeOuterGroup) {
  ASSERT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
  ASSERT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
  receive();
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxSuccess);
  EXPECT_TRUE(flagcxGroupIsOpen());
  EXPECT_EQ(copies, 0);
  status = flagcxInProgress;
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxInProgress);
  EXPECT_TRUE(flagcxGroupIsOpen());
  EXPECT_EQ(copies, 0);
  status = flagcxSuccess;
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxSuccess);
  EXPECT_FALSE(flagcxGroupIsOpen());
  EXPECT_EQ(copies, 1);
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxInvalidUsage);
}

TEST_F(HostRunnerStatus, PendingOrFailedStartDoesNotOpenGroup) {
  for (auto result : {flagcxInProgress, flagcxRemoteError}) {
    status = result;
    EXPECT_EQ(hostRunner.groupStart(), result);
    receive();
  }
  EXPECT_EQ(copies, 2);
}

TEST_F(HostRunnerStatus, CopiesObservePriorWritesAndFinishBeforeReuse) {
  deferCopies();
  void *base = nullptr;
  auto stream = reinterpret_cast<flagcxStream_t>(&base);
  host.allReduce = [](const void *src, void *dst, size_t, flagcxDataType_t,
                      flagcxRedOp_t, flagcxInnerComm_t, flagcxStream_t) {
    EXPECT_EQ(*static_cast<const int *>(src), 7);
    *static_cast<int *>(dst) = 14;
    return flagcxSuccess;
  };
  for (int i = 0; i < 2; ++i) {
    output = -1;
    queued.emplace_back([this] { output = 7; });
    ASSERT_EQ(hostRunner.allReduce(&output, &output, 1, flagcxInt, flagcxSum,
                                   &comm, stream),
              flagcxSuccess);
    EXPECT_EQ(output, 14);
    EXPECT_TRUE(queued.empty());
    EXPECT_FALSE(comm.hostCopyStream);
  }
  EXPECT_EQ(streams, std::vector<flagcxStream_t>(4, stream));
  EXPECT_EQ(waits, 4);
}

TEST_F(HostRunnerStatus, FailedDrainQuarantinesStaging) {
  deferCopies();
  status = flagcxUnhandledDeviceError;
  auto stream = reinterpret_cast<flagcxStream_t>(&comm);
  EXPECT_EQ(hostRunner.recv(&output, 1, flagcxInt, 0, &comm, stream), status);
  EXPECT_EQ(comm.hostCopyStream, nullptr);
  EXPECT_EQ(comm.hostCopyEvent, nullptr);
  EXPECT_TRUE(comm.hostCopyUncertain);
  EXPECT_EQ(hostRunner.recv(&output, 1, flagcxInt, 0, &comm, stream),
            flagcxInvalidUsage);
  EXPECT_EQ(copies, 1);
  EXPECT_EQ(output, 0);

  // Failure to record must never turn an unrecorded event into proof of
  // completion, even when the event object itself was created successfully.
  flagcxComm other{};
  device.eventCreate = [](flagcxEvent_t *event, flagcxEventType_t) {
    *event = reinterpret_cast<flagcxEvent_t>(&active->output);
    return flagcxSuccess;
  };
  device.eventRecord = [](flagcxEvent_t, flagcxStream_t) {
    return flagcxSystemError;
  };
  device.eventQuery = device.eventDestroy = [](flagcxEvent_t) {
    ADD_FAILURE() << "Only Finalize may retire an unrecorded event";
    return flagcxSuccess;
  };
  EXPECT_EQ(hostRunner.recv(&output, 1, flagcxInt, 0, &other, stream), status);
  EXPECT_EQ(other.hostCopyStream, nullptr);
  EXPECT_NE(other.hostCopyEvent, nullptr);
  EXPECT_TRUE(other.hostCopyUncertain);
  EXPECT_EQ(hostRunner.recv(&output, 1, flagcxInt, 0, &other, stream),
            flagcxInvalidUsage);
}

TEST_F(HostRunnerStatus, MissingHostResultNeverTriggersCopyBack) {
  comm.nranks = 1;
  host.reduceScatter = [](const void *, void *, size_t, flagcxDataType_t,
                          flagcxRedOp_t, flagcxInnerComm_t,
                          flagcxStream_t) { return active->status; };
  for (auto rc : {flagcxNotSupported, flagcxInProgress}) {
    status = rc;
    copies = 0;
    EXPECT_EQ(hostRunner.reduceScatter(&output, &output, 1, flagcxInt,
                                       flagcxSum, &comm, nullptr),
              rc == flagcxInProgress ? flagcxInvalidUsage : rc);
    EXPECT_EQ(copies, 1);
  }
  EXPECT_EQ(hostRunner.reduceScatter(nullptr, nullptr, SIZE_MAX, flagcxInt,
                                     flagcxSum, &comm, nullptr),
            flagcxInvalidArgument);
  status = flagcxSuccess;
  EXPECT_EQ(hostRunner.recv(nullptr, 0, flagcxInt, 0, &comm, nullptr),
            flagcxSuccess);
  EXPECT_EQ(copies, 1);
}

TEST_F(HostRunnerStatus, FailedSecondDrainResumesOnItsOriginalStream) {
  deferCopies();
  int first = 0, second = 0;
  auto s1 = reinterpret_cast<flagcxStream_t>(&first);
  auto s2 = reinterpret_cast<flagcxStream_t>(&second);
  host.groupEnd = [] {
    ++active->closes;
    return flagcxSuccess;
  };
  ASSERT_EQ(hostRunner.groupStart(), flagcxSuccess);
  ASSERT_EQ(hostRunner.recv(&first, 1, flagcxInt, 0, &comm, s1), flagcxSuccess);
  ASSERT_EQ(hostRunner.recv(&second, 1, flagcxInt, 0, &comm, s2),
            flagcxSuccess);
  queued.emplace_back([this] { status = flagcxUnhandledDeviceError; });
  EXPECT_EQ(hostRunner.groupEnd(), flagcxUnhandledDeviceError);
  EXPECT_EQ(first, staged);
  EXPECT_EQ(second, 0);
  EXPECT_EQ(comm.hostPendingCopies, 1u);
  EXPECT_EQ(hostRunner.groupStart(), flagcxInvalidUsage);
  EXPECT_EQ(hostRunner.recv(&output, 1, flagcxInt, 0, &comm, s1),
            flagcxInvalidUsage);
  status = flagcxSuccess;
  EXPECT_EQ(hostRunner.groupEnd(), flagcxSuccess);
  EXPECT_EQ(second, staged);
  EXPECT_EQ(closes, 1);
  EXPECT_EQ(waits, 3);
  EXPECT_EQ(streams, (std::vector<flagcxStream_t>{s1, s2}));
  EXPECT_EQ(comm.hostPendingCopies, 0u);
  EXPECT_EQ(hostRunner.groupEnd(), flagcxInvalidUsage);
}

TEST_F(HostRunnerStatus, AlltoAllvPacksOnlyActiveSpansAndPreservesHoles) {
  deferCopies();
  comm.nranks = 3;
  auto stream = reinterpret_cast<flagcxStream_t>(&comm);
  host.getStagedBuffer = [](flagcxInnerComm_t, void **out, size_t bytes,
                            int id) {
    EXPECT_EQ(bytes, 3 * sizeof(int));
    auto &buffer = id ? active->scatterOut : active->scatterIn;
    buffer.resize(bytes);
    *out = buffer.data();
    return flagcxSuccess;
  };
  host.alltoAllv = [](const void *in, size_t *, size_t *s, void *out, size_t *,
                      size_t *r, flagcxDataType_t, flagcxInnerComm_t,
                      flagcxStream_t) {
    EXPECT_EQ(s[0], 0u);
    EXPECT_EQ(r[0], 0u);
    EXPECT_EQ(s[2], 1u);
    EXPECT_EQ(r[2], 1u);
    int packed[] = {7, 8, 9};
    EXPECT_EQ(memcmp(in, packed, sizeof(packed)), 0);
    memcpy(out, in, sizeof(packed));
    return flagcxSuccess;
  };
  int data[] = {-1, 8, 9, -2, 7, -3};
  size_t counts[] = {1, 0, 2}, send[] = {4, SIZE_MAX, 1},
         recv[] = {1, SIZE_MAX, 3};
  ASSERT_EQ(hostRunner.alltoAllv(data, counts, send, data, counts, recv,
                                 flagcxInt, &comm, stream),
            flagcxSuccess);
  EXPECT_EQ(std::vector<int>(data, data + 6),
            (std::vector<int>{-1, 7, 9, 8, 9, -3}));
  EXPECT_EQ(copies, 4);
  EXPECT_EQ(waits, 2);
  int flat[] = {7, 8, 9};
  size_t linear[] = {0, SIZE_MAX, 1};
  ASSERT_EQ(hostRunner.alltoAllv(flat, counts, linear, flat, counts, linear,
                                 flagcxInt, &comm, stream),
            flagcxSuccess);
  EXPECT_EQ(copies, 6);
  EXPECT_EQ(waits, 4);
}

TEST_F(HostRunnerStatus, AlltoAllvValidatesBeforeTouchingStaging) {
  comm.nranks = 1;
  size_t count = 2, offset = SIZE_MAX, zero = 0;
  EXPECT_EQ(hostRunner.alltoAllv(&output, &count, &offset, &output, &count,
                                 &zero, flagcxInt, &comm, nullptr),
            flagcxInvalidArgument);
  EXPECT_EQ(hostRunner.alltoAllv(&output, &count, &zero, &output, &zero, &zero,
                                 flagcxInt, &comm, nullptr),
            flagcxInvalidArgument);
  count = SIZE_MAX;
  EXPECT_EQ(hostRunner.alltoAllv(&output, &count, &zero, &output, &count, &zero,
                                 flagcxInt, &comm, nullptr),
            flagcxInvalidArgument);
  EXPECT_EQ(copies, 0);
}

TEST_F(HostRunnerStatus, UnalignedCannViewWaitsBeforeSynchronousTransfer) {
  strcpy(device.name, "CANN");
  alignas(64) char bytes[8] = {};
  device.streamSynchronize = [](flagcxStream_t s) {
    EXPECT_EQ(s, reinterpret_cast<flagcxStream_t>(&active->comm));
    ++active->waits;
    return flagcxSuccess;
  };
  device.deviceMemcpy = [](void *dst, void *src, size_t size,
                           flagcxMemcpyType_t, flagcxStream_t s, void *) {
    EXPECT_EQ(s, nullptr);
    EXPECT_EQ(active->waits, 1);
    memcpy(dst, src, size);
    return flagcxSuccess;
  };
  ASSERT_EQ(hostRunner.recv(bytes + 1, 1, flagcxInt, 0, &comm,
                            reinterpret_cast<flagcxStream_t>(&comm)),
            flagcxSuccess);
  EXPECT_EQ(memcmp(bytes + 1, &staged, sizeof(staged)), 0);
  EXPECT_EQ(waits, 1);
}

TEST_F(HostRunnerStatus, FailedSendDrainsBeforeEarlierReceiveOnAnotherStream) {
  deferCopies();
  int source = 7;
  auto sendStream = reinterpret_cast<flagcxStream_t>(&source);
  auto recvStream = reinterpret_cast<flagcxStream_t>(&output);
  host.groupEnd = [] {
    ++active->closes;
    return flagcxSuccess;
  };
  host.getStagedBuffer = [](flagcxInnerComm_t, void **ptr, size_t size,
                            int recv) {
    active->scatterIn.resize(size);
    *ptr =
        recv ? static_cast<void *>(&active->staged) : active->scatterIn.data();
    return flagcxSuccess;
  };
  host.send = [](const void *, size_t, flagcxDataType_t, int, flagcxInnerComm_t,
                 flagcxStream_t) {
    ADD_FAILURE() << "Failed send should not be submitted or replayed";
    return flagcxInternalError;
  };
  ASSERT_EQ(hostRunner.groupStart(), flagcxSuccess);
  ASSERT_EQ(hostRunner.recv(&output, 1, flagcxInt, 0, &comm, recvStream),
            flagcxSuccess);
  status = flagcxUnhandledDeviceError;
  EXPECT_EQ(hostRunner.send(&source, 1, flagcxInt, 0, &comm, sendStream),
            status);
  EXPECT_EQ(hostRunner.groupEnd(), status);
  EXPECT_EQ(comm.hostCopyStream, sendStream);
  EXPECT_EQ(comm.hostPendingCopies, 2u);
  EXPECT_EQ(output, 0);
  status = flagcxSuccess;
  EXPECT_EQ(hostRunner.groupEnd(), flagcxSuccess);
  EXPECT_EQ(output, staged);
  EXPECT_EQ(comm.hostCopyStream, nullptr);
  EXPECT_EQ(comm.hostPendingCopies, 0u);
  EXPECT_EQ(closes, 1);
  EXPECT_EQ(waits, 4);
  EXPECT_EQ(streams, (std::vector<flagcxStream_t>{sendStream, recvStream}));
}

TEST_F(HostGroupStatus, SendOnlyGroupRetriesDrainWithoutResending) {
  deferCopies();
  int source = 7;
  auto stream = reinterpret_cast<flagcxStream_t>(&source);
  host.groupEnd = [] {
    ++active->closes;
    return flagcxSuccess;
  };
  host.send = [](const void *, size_t, flagcxDataType_t, int, flagcxInnerComm_t,
                 flagcxStream_t) {
    ADD_FAILURE() << "A failed D2H copy cannot authorize a send";
    return flagcxInternalError;
  };
  ASSERT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
  status = flagcxUnhandledDeviceError;
  ASSERT_EQ(hostRunner.send(&source, 1, flagcxInt, 0, &comm, stream), status);
  for (int i = 0; i < 2; ++i) {
    EXPECT_EQ(flagcxGroupEnd(&comm), status);
    EXPECT_TRUE(flagcxGroupIsOpen());
    EXPECT_EQ(comm.hostCopyStream, stream);
    EXPECT_EQ(comm.hostPendingCopies, 1u);
    EXPECT_EQ(closes, 1);
    EXPECT_EQ(copies, 1);
    EXPECT_EQ(staged, 42);
    EXPECT_EQ(flagcxGroupStart(&comm), flagcxInvalidUsage);
  }
  status = flagcxSuccess;
  ASSERT_EQ(flagcxGroupEnd(&comm), flagcxSuccess);
  EXPECT_FALSE(flagcxGroupIsOpen());
  EXPECT_EQ(comm.hostCopyStream, nullptr);
  EXPECT_EQ(comm.hostPendingCopies, 0u);
  EXPECT_EQ(closes, 1);
  EXPECT_EQ(copies, 1);
  EXPECT_EQ(waits, 4);
  EXPECT_EQ(staged, source);
  ASSERT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
  ASSERT_EQ(hostRunner.recv(&output, 1, flagcxInt, 0, &comm, stream),
            flagcxSuccess);
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxSuccess);
  EXPECT_FALSE(flagcxGroupIsOpen());
  EXPECT_EQ(output, source);
}

TEST_F(HostGroupStatus, OnlyOuterCloseRetryDrainsBeforeTransport) {
  deferCopies();
  int input = 7;
  auto stream = reinterpret_cast<flagcxStream_t>(&input);
  host.groupEnd = [] {
    // Each boundary needs one retry. Only the last call may see a drained copy.
    const int attempt = ++active->closes;
    EXPECT_EQ(active->comm.hostPendingCopies, attempt == 4 ? 0u : 1u);
    return attempt % 2 ? flagcxInProgress : flagcxSuccess;
  };
  host.send = [](const void *, size_t, flagcxDataType_t, int, flagcxInnerComm_t,
                 flagcxStream_t) {
    ADD_FAILURE() << "A failed copy must not be replayed as a send";
    return flagcxInternalError;
  };
  ASSERT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
  ASSERT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
  status = flagcxUnhandledDeviceError;
  ASSERT_EQ(hostRunner.send(&input, 1, flagcxInt, 0, &comm, stream), status);
  status = flagcxSuccess;
  for (int i = 0; i < 2; ++i) {
    EXPECT_EQ(flagcxGroupEnd(&comm), flagcxInProgress);
    EXPECT_EQ(waits, 1);
    EXPECT_EQ(flagcxGroupEnd(&comm), flagcxSuccess);
  }
  EXPECT_EQ(waits, 2);
  EXPECT_EQ(copies, 1);
  EXPECT_EQ(staged, input);
  EXPECT_EQ(comm.hostPendingCopies, 0u);
  EXPECT_FALSE(flagcxGroupIsOpen());
}

TEST_F(HostGroupStatus, SendDrainsAreIndependentAcrossCommunicators) {
  flagcxComm other = {};
  other.commType = flagcxCommunicatorHybrid;
  int first = 1, second = 2;
  auto a = reinterpret_cast<flagcxStream_t>(&first);
  auto b = reinterpret_cast<flagcxStream_t>(&second);
  host.groupEnd = [] {
    ++active->closes;
    return flagcxSuccess;
  };
  host.send = [](const void *, size_t, flagcxDataType_t, int, flagcxInnerComm_t,
                 flagcxStream_t) {
    ADD_FAILURE() << "Failed copies must not be submitted";
    return flagcxInternalError;
  };
  device.streamSynchronize = [](flagcxStream_t stream) {
    active->streams.push_back(stream);
    if (active->waits++ < 2)
      return flagcxUnhandledDeviceError;
    if (stream == active->streams.front())
      return active->status;
    return flagcxSuccess;
  };
  ASSERT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
  status = flagcxUnhandledDeviceError;
  ASSERT_EQ(hostRunner.send(&first, 1, flagcxInt, 0, &comm, a), status);
  ASSERT_EQ(hostRunner.send(&second, 1, flagcxInt, 0, &other, b), status);
  EXPECT_EQ(flagcxGroupEnd(&comm), status);
  EXPECT_TRUE(flagcxGroupIsOpen());
  EXPECT_EQ(comm.hostPendingCopies, 1u);
  EXPECT_EQ(other.hostPendingCopies, 0u);
  EXPECT_EQ(other.hostCopyStream, nullptr);
  status = flagcxInProgress;
  EXPECT_EQ(flagcxGroupEnd(&comm), status);
  EXPECT_TRUE(flagcxGroupIsOpen());
  EXPECT_EQ(comm.hostPendingCopies, 1u);
  EXPECT_EQ(comm.hostCopyStream, a);
  EXPECT_EQ(other.hostPendingCopies, 0u);
  status = flagcxSuccess;
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxSuccess);
  EXPECT_FALSE(flagcxGroupIsOpen());
  EXPECT_EQ(comm.hostPendingCopies, 0u);
  EXPECT_EQ(comm.hostCopyStream, nullptr);
  EXPECT_EQ(closes, 1);
  EXPECT_EQ(streams, (std::vector<flagcxStream_t>{a, b, b, a, a, a}));
}

TEST_F(HostGroupStatus, CollectiveDrainBeforeReportingHostClosed) {
  deferCopies();
  host.getStagedBuffer = [](flagcxInnerComm_t, void **out, size_t, int kind) {
    EXPECT_TRUE(kind == flagcxHostStageSend ||
                kind == flagcxHostStageCollectiveOutput);
    *out = &active->staged;
    return flagcxSuccess;
  };
  host.groupEnd = [] {
    ++active->closes;
    return flagcxSuccess;
  };
  host.allReduce = [](const void *, void *dst, size_t, flagcxDataType_t,
                      flagcxRedOp_t, flagcxInnerComm_t, flagcxStream_t) {
    *static_cast<int *>(dst) = 14;
    active->status = flagcxUnhandledDeviceError;
    return flagcxSuccess;
  };
  auto stream = reinterpret_cast<flagcxStream_t>(&output);
  for (bool failInput : {true, false}) {
    output = 7;
    closes = copies = 0;
    ASSERT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
    ASSERT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
    if (failInput)
      status = flagcxUnhandledDeviceError;
    EXPECT_EQ(hostRunner.allReduce(&output, &output, 1, flagcxInt, flagcxSum,
                                   &comm, stream),
              flagcxUnhandledDeviceError);
    EXPECT_EQ(flagcxGroupEnd(&comm), flagcxSuccess);
    EXPECT_TRUE(flagcxGroupIsOpen());
    for (int i = 0; i < 2; ++i) {
      EXPECT_EQ(flagcxGroupEnd(&comm), flagcxUnhandledDeviceError);
      EXPECT_TRUE(flagcxGroupIsOpen());
      EXPECT_EQ(comm.hostPendingCopies, 1u);
      EXPECT_EQ(comm.hostCopyStream, stream);
      EXPECT_EQ(queued.size(), 1u);
      EXPECT_EQ(output, 7);
    }
    status = flagcxSuccess;
    EXPECT_EQ(flagcxGroupEnd(&comm), flagcxSuccess);
    EXPECT_FALSE(flagcxGroupIsOpen());
    EXPECT_EQ(comm.hostPendingCopies, 0u);
    EXPECT_EQ(comm.hostCopyStream, nullptr);
    EXPECT_TRUE(queued.empty());
    EXPECT_EQ(output, failInput ? 7 : 14);
    EXPECT_EQ(copies, failInput ? 1 : 2);
    EXPECT_EQ(closes, 2);
  }
}

TEST_F(HostGroupStatus, PackedTransferRetainsOneDrainForAllSpans) {
  deferCopies();
  comm.nranks = 2;
  host.groupEnd = [] { return flagcxSuccess; };
  host.getStagedBuffer = [](flagcxInnerComm_t, void **ptr, size_t bytes,
                            int id) {
    auto &buffer = id ? active->scatterOut : active->scatterIn;
    buffer.resize(bytes);
    *ptr = buffer.data();
    return flagcxSuccess;
  };
  int data[] = {7, -1, 9};
  size_t counts[] = {1, 1}, offsets[] = {0, 2};
  auto stream = reinterpret_cast<flagcxStream_t>(data);
  ASSERT_EQ(flagcxGroupStart(&comm), flagcxSuccess);
  status = flagcxUnhandledDeviceError;
  EXPECT_EQ(hostRunner.alltoAllv(data, counts, offsets, data, counts, offsets,
                                 flagcxInt, &comm, stream),
            flagcxUnhandledDeviceError);
  EXPECT_EQ(queued.size(), 2u);
  EXPECT_EQ(flagcxGroupEnd(&comm), status);
  EXPECT_TRUE(flagcxGroupIsOpen());
  EXPECT_EQ(comm.hostPendingCopies, 1u);
  status = flagcxSuccess;
  EXPECT_EQ(flagcxGroupEnd(&comm), flagcxSuccess);
  EXPECT_FALSE(flagcxGroupIsOpen());
  EXPECT_TRUE(queued.empty());
  EXPECT_EQ(comm.hostPendingCopies, 0u);
  EXPECT_EQ(copies, 2);
  EXPECT_EQ(waits, 3);
}
