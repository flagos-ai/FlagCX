/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <memory>
#include <mutex>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "adaptor.h"
#include "flagcx.h"
#include "flagcx_net.h"
#include "flagcx_net_adaptor.h"
#include "ib_common.h"
#include "ib_gid.h"
#include "ib_retrans.h"
#include "ibvsymbols.h"
#include "net.h"
#include "net_test_utils.h"
#include "onesided.h"

extern int64_t flagcxParamIbGidIndex(void);
extern int64_t flagcxParamIbSplitDataOnQps(void);

namespace {

constexpr size_t kBufferSize = 4096;
constexpr int kLocalRank = 0;
constexpr int kRemoteRank = 1;
constexpr int kRequestPoolSize = 256;
constexpr auto kTimeout = std::chrono::seconds(30);

#define SKIP_IF_CALLBACK_NULL(net, callback)                                   \
  do {                                                                         \
    if ((net)->callback == nullptr)                                            \
      GTEST_SKIP() << "Selected net adaptor does not implement " #callback;    \
  } while (0)

flagcxResult_t waitRequest(struct flagcxNetAdaptor *net, void *request,
                           int *size = nullptr) {
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  int done = 0;
  while (!done && std::chrono::steady_clock::now() < deadline) {
    flagcxResult_t result = net->test(request, &done, size);
    if (result != flagcxSuccess)
      return result;
    if (!done)
      std::this_thread::yield();
  }
  return done ? flagcxSuccess : flagcxSystemError;
}

flagcxResult_t waitRequests(struct flagcxNetAdaptor *net, int count,
                            void **requests, int **sizes = nullptr) {
  std::vector<int> done(count, 0);
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (std::chrono::steady_clock::now() < deadline) {
    bool allDone = true;
    for (int i = 0; i < count; i++) {
      if (done[i])
        continue;
      flagcxResult_t result = net->test(requests[i], &done[i],
                                        sizes == nullptr ? nullptr : sizes[i]);
      if (result != flagcxSuccess)
        return result;
      allDone &= done[i] != 0;
    }
    if (allDone)
      return flagcxSuccess;
    std::this_thread::yield();
  }
  return flagcxSystemError;
}

struct ConnectionResult {
  flagcxResult_t connectResult = flagcxSystemError;
  flagcxResult_t acceptResult = flagcxSystemError;
  void *sendComm = nullptr;
  void *recvComm = nullptr;
};

ConnectionResult connectLoopback(struct flagcxNetAdaptor *net, int dev,
                                 const char *listenHandle, void *listenComm) {
  ConnectionResult result;
  char connectHandle[FLAGCX_NET_HANDLE_MAXSIZE] = {};
  memcpy(connectHandle, listenHandle, sizeof(connectHandle));

  std::atomic<bool> cancelled(false);
  std::mutex mutex;
  std::condition_variable completion;
  int completed = 0;
  auto markComplete = [&]() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      ++completed;
    }
    completion.notify_one();
  };

  std::thread connector([&]() {
    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    result.connectResult = flagcxSuccess;
    while (result.sendComm == nullptr && !cancelled.load() &&
           std::chrono::steady_clock::now() < deadline) {
      result.connectResult = net->connect(dev, connectHandle, &result.sendComm);
      if (result.connectResult != flagcxSuccess) {
        cancelled.store(true);
        break;
      }
      if (result.sendComm == nullptr)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (result.sendComm == nullptr && result.connectResult == flagcxSuccess) {
      result.connectResult = flagcxSystemError;
      cancelled.store(true);
    }
    markComplete();
  });

  std::thread accepter([&]() {
    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    result.acceptResult = flagcxSuccess;
    while (result.recvComm == nullptr && !cancelled.load() &&
           std::chrono::steady_clock::now() < deadline) {
      result.acceptResult = net->accept(listenComm, &result.recvComm);
      if (result.acceptResult != flagcxSuccess) {
        cancelled.store(true);
        break;
      }
      if (result.recvComm == nullptr)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (result.recvComm == nullptr && result.acceptResult == flagcxSuccess) {
      result.acceptResult = flagcxSystemError;
      cancelled.store(true);
    }
    markComplete();
  });

  {
    std::unique_lock<std::mutex> lock(mutex);
    if (!completion.wait_for(lock, kTimeout + std::chrono::seconds(1),
                             [&]() { return completed == 2; })) {
      fprintf(stderr, "net adaptor loopback handshake timed out\n");
      std::abort();
    }
  }
  connector.join();
  accepter.join();
  return result;
}

struct TestWindow {
  struct flagcxOneSideHandleInfo info = {};
  uintptr_t baseVas[2] = {};
  size_t regionSizes[2] = {};
  struct flagcxNetMrInfo mrInfos[2] = {};

  flagcxResult_t init(struct flagcxNetAdaptor *net, void *buffer, size_t size,
                      int rank, void *mrHandle) {
    if (net == nullptr || net->getMrInfo == nullptr || buffer == nullptr ||
        rank < 0 || rank >= 2 || mrHandle == nullptr)
      return flagcxInvalidArgument;
    FLAGCXCHECK(net->getMrInfo(mrHandle, &mrInfos[rank]));
    baseVas[rank] = reinterpret_cast<uintptr_t>(buffer);
    regionSizes[rank] = size;
    info.baseVas = baseVas;
    info.regionSizes = regionSizes;
    info.mrInfos = mrInfos;
    info.localMrHandle = mrHandle;
    info.nRanks = 2;
    return flagcxSuccess;
  }

  void **opaque() { return reinterpret_cast<void **>(&info); }
};

// Keep the registration alive until after every request has completed. The
// buffer is released after the MR, including when an ASSERT aborts a test.
enum class GpuAllocation { Device, Gdr };

struct GpuTestWindow {
  GpuTestWindow(struct flagcxNetAdaptor *net, void *comm,
                GpuAllocation allocation = GpuAllocation::Device)
      : net(net), comm(comm), allocation(allocation) {}
  GpuTestWindow(const GpuTestWindow &) = delete;
  GpuTestWindow &operator=(const GpuTestWindow &) = delete;

  ~GpuTestWindow() {
    if (mr != nullptr) {
      EXPECT_EQ(net->deregMr(comm, mr), flagcxSuccess);
    }
    if (buffer != nullptr) {
      EXPECT_EQ(
          allocation == GpuAllocation::Gdr
              ? deviceAdaptor->gdrMemFree(buffer, nullptr)
              : deviceAdaptor->deviceFree(buffer, flagcxMemDevice, nullptr),
          flagcxSuccess);
    }
  }

  flagcxResult_t init(size_t bytes, int rank) {
    size = bytes;
    if (allocation == GpuAllocation::Gdr) {
      FLAGCXCHECK(deviceAdaptor->gdrMemAlloc(&buffer, size, nullptr));
    } else {
      FLAGCXCHECK(
          deviceAdaptor->deviceMalloc(&buffer, size, flagcxMemDevice, nullptr));
    }
    if (buffer == nullptr)
      return flagcxSystemError;
    FLAGCXCHECK(net->regMr(comm, buffer, size, FLAGCX_PTR_CUDA,
                           FLAGCX_NET_MR_FLAG_NONE, &mr));
    if (mr == nullptr)
      return flagcxSystemError;
    return window.init(net, buffer, size, rank, mr);
  }

  flagcxResult_t copyFromHost(std::vector<uint8_t> &host) {
    if (host.size() != size)
      return flagcxInvalidArgument;
    return deviceAdaptor->deviceMemcpy(
        buffer, host.data(), size, flagcxMemcpyHostToDevice, nullptr, nullptr);
  }

  flagcxResult_t copyToHost(std::vector<uint8_t> &host) {
    if (host.size() != size)
      return flagcxInvalidArgument;
    return deviceAdaptor->deviceMemcpy(
        host.data(), buffer, size, flagcxMemcpyDeviceToHost, nullptr, nullptr);
  }

  void **opaque() { return window.opaque(); }

  struct flagcxNetAdaptor *net;
  void *comm;
  void *buffer = nullptr;
  void *mr = nullptr;
  size_t size = 0;
  GpuAllocation allocation = GpuAllocation::Device;
  TestWindow window;
};

void expectGpuBytesEqual(const std::vector<uint8_t> &actual,
                         const std::vector<uint8_t> &expected) {
  ASSERT_EQ(actual.size(), expected.size());
  auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
  if (mismatch.first != actual.end()) {
    const size_t offset = mismatch.first - actual.begin();
    ADD_FAILURE() << "first GPU data mismatch at byte " << offset
                  << ": actual=" << static_cast<int>(*mismatch.first)
                  << " expected=" << static_cast<int>(*mismatch.second);
  }
}

std::vector<ibv_mr *> deregisterCalls;
ibv_mr *deregisterFailure = nullptr;
int deregisterFailuresRemaining = 0;
int batchPostResult = IBV_SUCCESS;
int batchRejectedIndex = -1;
int batchPostCalls = 0;

struct LazyInitTestContext {
  std::atomic<int> calls{0};
  std::atomic<int> rollbackCalls{0};
  std::atomic<bool> release{false};
  std::atomic<bool> resourceLive{false};
  flagcxResult_t result = flagcxSuccess;
};

flagcxResult_t runLazyInitTestCallback(void *opaque) {
  auto *context = static_cast<LazyInitTestContext *>(opaque);
  context->calls.fetch_add(1);
  context->resourceLive.store(true);
  while (!context->release.load())
    std::this_thread::yield();
  return context->result;
}

flagcxResult_t runLazyInitTestRollback(void *opaque) {
  auto *context = static_cast<LazyInitTestContext *>(opaque);
  context->rollbackCalls.fetch_add(1);
  context->resourceLive.store(false);
  return flagcxSuccess;
}

#ifdef USE_IBUC
int ibucCreateCqCalls = 0;
int ibucDeregisterCalls = 0;
int ibucDestroySrqCalls = 0;
int ibucDestroyCqCalls = 0;
int ibucDeregisterFailuresRemaining = 0;
int ibucDestroySrqFailuresRemaining = 0;
ibv_mr *ibucDeregisterFailure = nullptr;
std::vector<ibv_mr *> ibucDeregisteredMrs;

ibv_cq *fakeIbucCreateCq(ibv_context *, int, void *, ibv_comp_channel *, int) {
  ++ibucCreateCqCalls;
  errno = EIO;
  return nullptr;
}

int fakeIbucDeregisterMr(ibv_mr *mr) {
  ++ibucDeregisterCalls;
  ibucDeregisteredMrs.push_back(mr);
  if (mr == ibucDeregisterFailure && ibucDeregisterFailuresRemaining > 0) {
    --ibucDeregisterFailuresRemaining;
    return EIO;
  }
  return 0;
}

int fakeIbucDestroySrq(ibv_srq *) {
  ++ibucDestroySrqCalls;
  if (ibucDestroySrqFailuresRemaining > 0) {
    --ibucDestroySrqFailuresRemaining;
    return EIO;
  }
  return 0;
}

int fakeIbucDestroyCq(ibv_cq *) {
  ++ibucDestroyCqCalls;
  return 0;
}

class ScopedIbucVerbsSymbols {
public:
  ScopedIbucVerbsSymbols()
      : createCq_(ibvSymbols.ibv_internal_create_cq),
        deregMr_(ibvSymbols.ibv_internal_dereg_mr),
        destroySrq_(ibvSymbols.ibv_internal_destroy_srq),
        destroyCq_(ibvSymbols.ibv_internal_destroy_cq) {}

  ~ScopedIbucVerbsSymbols() {
    ibvSymbols.ibv_internal_create_cq = createCq_;
    ibvSymbols.ibv_internal_dereg_mr = deregMr_;
    ibvSymbols.ibv_internal_destroy_srq = destroySrq_;
    ibvSymbols.ibv_internal_destroy_cq = destroyCq_;
  }

private:
  decltype(ibvSymbols.ibv_internal_create_cq) createCq_;
  decltype(ibvSymbols.ibv_internal_dereg_mr) deregMr_;
  decltype(ibvSymbols.ibv_internal_destroy_srq) destroySrq_;
  decltype(ibvSymbols.ibv_internal_destroy_cq) destroyCq_;
};
#endif

flagcxResult_t fakeDeregisterMr(flagcxIbNetCommDevBase *, ibv_mr *mr) {
  deregisterCalls.push_back(mr);
  if (mr == deregisterFailure && deregisterFailuresRemaining > 0) {
    --deregisterFailuresRemaining;
    return flagcxSystemError;
  }
  return flagcxSuccess;
}

int fakeBatchPostSend(ibv_qp *, ibv_send_wr *wr, ibv_send_wr **badWr) {
  ++batchPostCalls;
  ibv_send_wr *rejected = wr;
  for (int i = 0; i < batchRejectedIndex && rejected != nullptr; ++i)
    rejected = rejected->next;
  if (badWr != nullptr)
    *badWr = rejected;
  return batchPostResult;
}

class IbMrCleanupTest : public ::testing::Test {
protected:
  void SetUp() override {
    deregisterCalls.clear();
    deregisterFailure = nullptr;
    deregisterFailuresRemaining = 0;
    comm_ = static_cast<flagcxIbSendComm *>(
        calloc(1, sizeof(struct flagcxIbSendComm)));
    ASSERT_NE(comm_, nullptr);
    comm_->base.isSend = true;
    comm_->base.ndevs = 2;
  }

  void TearDown() override { free(comm_); }

  flagcxIbSendComm *comm_ = nullptr;
};

class NetAdaptorLoopback : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    ASSERT_NE(deviceAdaptor, nullptr);
    ASSERT_NE(deviceAdaptor->setDevice, nullptr);
    ASSERT_EQ(deviceAdaptor->setDevice(0), flagcxSuccess);
  }

  void SetUp() override {
    net_ = getNetAdaptor(RDMA);
    ASSERT_NE(net_, nullptr);
    const char *expected = getenv("FLAGCX_CI_EXPECT_NET_ADAPTOR");
    if (expected != nullptr && expected[0] != '\0') {
      ASSERT_NE(net_->name, nullptr);
      ASSERT_STREQ(net_->name, expected);
    }
    SKIP_IF_CALLBACK_NULL(net_, init);
    SKIP_IF_CALLBACK_NULL(net_, devices);
    SKIP_IF_CALLBACK_NULL(net_, listen);
    SKIP_IF_CALLBACK_NULL(net_, connect);
    SKIP_IF_CALLBACK_NULL(net_, accept);
    SKIP_IF_CALLBACK_NULL(net_, closeSend);
    SKIP_IF_CALLBACK_NULL(net_, closeRecv);
    SKIP_IF_CALLBACK_NULL(net_, closeListen);
    ASSERT_EQ(net_->init(), flagcxSuccess);
    ASSERT_EQ(net_->devices(&nDevs_), flagcxSuccess);
    ASSERT_GT(nDevs_, 0)
        << "The net adaptor integration suite requires at least one usable "
           "network device";
    ASSERT_EQ(flagcx_test::getLocalNetDevice(net_, nDevs_, &netDev_, &gpuDev_),
              flagcxSuccess);
    ASSERT_EQ(net_->listen(netDev_, handle_, &listenComm_), flagcxSuccess);
    ASSERT_NE(listenComm_, nullptr);

    ConnectionResult connection =
        connectLoopback(net_, netDev_, handle_, listenComm_);
    sendComm_ = connection.sendComm;
    recvComm_ = connection.recvComm;
    ASSERT_EQ(connection.connectResult, flagcxSuccess);
    ASSERT_EQ(connection.acceptResult, flagcxSuccess);
    ASSERT_NE(sendComm_, nullptr);
    ASSERT_NE(recvComm_, nullptr);
  }

  void TearDown() override {
    if (deviceAdaptor != nullptr && deviceAdaptor->deviceFree != nullptr) {
      if (deviceBuffer_ != nullptr) {
        EXPECT_EQ(
            deviceAdaptor->deviceFree(deviceBuffer_, flagcxMemDevice, nullptr),
            flagcxSuccess);
        deviceBuffer_ = nullptr;
      }
      if (secondDeviceBuffer_ != nullptr) {
        EXPECT_EQ(deviceAdaptor->deviceFree(secondDeviceBuffer_,
                                            flagcxMemDevice, nullptr),
                  flagcxSuccess);
        secondDeviceBuffer_ = nullptr;
      }
    }
    if (net_ == nullptr)
      return;
    if (sendComm_ != nullptr) {
      EXPECT_EQ(net_->closeSend(sendComm_), flagcxSuccess);
    }
    if (recvComm_ != nullptr) {
      EXPECT_EQ(net_->closeRecv(recvComm_), flagcxSuccess);
    }
    if (listenComm_ != nullptr) {
      EXPECT_EQ(net_->closeListen(listenComm_), flagcxSuccess);
    }
  }

  flagcxResult_t registerMr(void *comm, void *buffer, size_t size, int type,
                            void **mrHandle,
                            int flags = FLAGCX_NET_MR_FLAG_NONE) {
    *mrHandle = nullptr;
    return net_->regMr(comm, buffer, size, type, flags, mrHandle);
  }

  struct flagcxNetAdaptor *net_ = nullptr;
  int nDevs_ = 0;
  int netDev_ = -1;
  int gpuDev_ = -1;
  char handle_[FLAGCX_NET_HANDLE_MAXSIZE] = {};
  void *listenComm_ = nullptr;
  void *sendComm_ = nullptr;
  void *recvComm_ = nullptr;
  void *deviceBuffer_ = nullptr;
  void *secondDeviceBuffer_ = nullptr;
};

#define ASSERT_REGISTER_MR(comm, buffer, size, type, handle)                   \
  do {                                                                         \
    ASSERT_EQ(registerMr((comm), (buffer), (size), (type), &(handle)),         \
              flagcxSuccess);                                                  \
    ASSERT_NE((handle), nullptr);                                              \
  } while (0)

#define EXPECT_DEREGISTER_MR(comm, handle)                                     \
  do {                                                                         \
    EXPECT_EQ(net_->deregMr((comm), (handle)), flagcxSuccess);                 \
    (handle) = nullptr;                                                        \
  } while (0)

#define REQUIRE_GPU_ONE_SIDED()                                                \
  do {                                                                         \
    SKIP_IF_CALLBACK_NULL(net_, getProperties);                                \
    SKIP_IF_CALLBACK_NULL(net_, regMr);                                        \
    SKIP_IF_CALLBACK_NULL(net_, deregMr);                                      \
    SKIP_IF_CALLBACK_NULL(net_, getMrInfo);                                    \
    SKIP_IF_CALLBACK_NULL(net_, test);                                         \
    flagcxNetProperties_t gpuProperties = {};                                  \
    ASSERT_EQ(net_->getProperties(netDev_, &gpuProperties), flagcxSuccess);    \
    if ((gpuProperties.ptrSupport & FLAGCX_PTR_CUDA) == 0)                     \
      GTEST_SKIP() << "Selected net adaptor does not advertise GPU MR";        \
    if (deviceAdaptor == nullptr || deviceAdaptor->setDevice == nullptr ||     \
        deviceAdaptor->deviceMalloc == nullptr ||                              \
        deviceAdaptor->deviceFree == nullptr ||                                \
        deviceAdaptor->deviceMemcpy == nullptr)                                \
      GTEST_SKIP() << "Selected device adaptor lacks GPU allocation/copy";     \
    ASSERT_EQ(deviceAdaptor->setDevice(gpuDev_), flagcxSuccess);               \
  } while (0)

flagcxResult_t legacyFlush(void *, int, void **, int *, void **, void **) {
  return flagcxSuccess;
}

TEST(NetAdaptorInterface, UpgradeV1PreservesCollectiveWriteFlush) {
  struct flagcxNetAdaptor_v1 legacy = {};
  legacy.name = "legacy";
  legacy.iflush = legacyFlush;
  struct flagcxNetAdaptor_latest upgraded;
  memset(&upgraded, 0xff, sizeof(upgraded));
  flagcxNetAdaptorUpgrade(&legacy, &upgraded);
  EXPECT_STREQ(upgraded.name, "legacy");
  EXPECT_EQ(upgraded.iputBatch, nullptr);
  EXPECT_EQ(upgraded.testBatch, nullptr);
  EXPECT_EQ(upgraded.igetBatch, nullptr);
  EXPECT_EQ(upgraded.getMrInfo, nullptr);
  EXPECT_EQ(upgraded.vmmMrCaps, FLAGCX_VMM_MR_CAP_NONE);
  EXPECT_EQ(upgraded.internalFlags, FLAGCX_NET_ADAPTOR_INTERNAL_LEGACY_V1);
  EXPECT_EQ(upgraded.gdrFlushCaps,
            static_cast<uint32_t>(FLAGCX_NET_GDR_FLUSH_WRITE));

  legacy.iflush = nullptr;
  flagcxNetAdaptorUpgrade(&legacy, &upgraded);
  EXPECT_EQ(upgraded.gdrFlushCaps,
            static_cast<uint32_t>(FLAGCX_NET_GDR_FLUSH_NONE));

  legacy.name = "BAREX";
  legacy.iflush = legacyFlush;
  flagcxNetAdaptorUpgrade(&legacy, &upgraded);
  EXPECT_EQ(upgraded.gdrFlushCaps,
            static_cast<uint32_t>(FLAGCX_NET_GDR_FLUSH_NONE));
}

TEST(IbLazyInitTest, ConcurrentCallersRunInitializerOnce) {
  flagcxIbLazyInit control = {};
  LazyInitTestContext context;
  constexpr int kThreads = 16;
  std::vector<flagcxResult_t> results(kThreads, flagcxSystemError);
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int i = 0; i < kThreads; i++) {
    threads.emplace_back([&, i]() {
      results[i] = flagcxIbRunLazyInit(&control, runLazyInitTestCallback,
                                       runLazyInitTestRollback, &context);
    });
  }

  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (context.calls.load() == 0 &&
         std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  context.release.store(true);
  for (std::thread &thread : threads)
    thread.join();

  EXPECT_EQ(context.calls.load(), 1);
  EXPECT_EQ(context.rollbackCalls.load(), 0);
  EXPECT_TRUE(context.resourceLive.load());
  EXPECT_EQ(control.state, FLAGCX_IB_LAZY_INIT_READY);
  for (flagcxResult_t result : results)
    EXPECT_EQ(result, flagcxSuccess);
}

TEST(IbLazyInitTest, FailureIsPublishedWithoutDuplicateInitialization) {
  flagcxIbLazyInit control = {};
  LazyInitTestContext context;
  context.result = flagcxSystemError;
  context.release.store(true);

  EXPECT_EQ(flagcxIbRunLazyInit(&control, runLazyInitTestCallback,
                                runLazyInitTestRollback, &context),
            flagcxSystemError);
  EXPECT_EQ(flagcxIbRunLazyInit(&control, runLazyInitTestCallback,
                                runLazyInitTestRollback, &context),
            flagcxSystemError);
  EXPECT_EQ(context.calls.load(), 1);
  EXPECT_EQ(context.rollbackCalls.load(), 1);
  EXPECT_FALSE(context.resourceLive.load());
  EXPECT_EQ(control.state, FLAGCX_IB_LAZY_INIT_FAILED);
}

TEST(NetAdaptorInterface, DisabledIbFlushDoesNotInitializeResources) {
  struct flagcxNetAdaptor *net = getNetAdaptor(RDMA);
  ASSERT_NE(net, nullptr);
  if (net->name == nullptr ||
      (strcmp(net->name, "IB") != 0 && strcmp(net->name, "IBUC") != 0))
    GTEST_SKIP() << "Runs only for IBRC and IBUC";

  flagcxIbRecvComm recv = {};
  recv.base.ready = 1;
  recv.flushEnabled = 0;
  uint8_t byte = 0;
  void *data[1] = {&byte};
  int sizes[1] = {sizeof(byte)};
  void *mhandles[1] = {reinterpret_cast<void *>(1)};
  void *request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net->iflush(&recv, 1, data, sizes, mhandles, &request),
            flagcxNotSupported);
  EXPECT_EQ(request, nullptr);
  EXPECT_EQ(recv.flushInit.state, FLAGCX_IB_LAZY_INIT_UNINITIALIZED);
  EXPECT_EQ(recv.devs[0].gpuFlush.qp.qp, nullptr);
  EXPECT_EQ(recv.devs[0].gpuFlush.hostMr, nullptr);
}

TEST(NetAdaptorInterface, RdmaAdaptorAdvertisesOneSidedContract) {
  struct flagcxNetAdaptor *net = getNetAdaptor(RDMA);
  ASSERT_NE(net, nullptr);
  EXPECT_NE(net->name, nullptr);
  EXPECT_NE(net->regMr, nullptr);
  EXPECT_NE(net->deregMr, nullptr);
  const char *expected = getenv("FLAGCX_CI_EXPECT_NET_ADAPTOR");
  if (expected != nullptr && expected[0] != '\0') {
    ASSERT_STREQ(net->name, expected);
  }
  if (net->name == nullptr ||
      (strcmp(net->name, "IB") != 0 && strcmp(net->name, "BAREX") != 0))
    GTEST_SKIP() << "The build-selected adaptor has no one-sided contract";
  EXPECT_NE(net->getMrInfo, nullptr);
  EXPECT_NE(net->iput, nullptr);
  EXPECT_NE(net->iget, nullptr);
  EXPECT_NE(net->iputBatch, nullptr);
  EXPECT_NE(net->testBatch, nullptr);
  EXPECT_NE(net->igetBatch, nullptr);
  if (strcmp(net->name, "IB") == 0) {
    EXPECT_NE(net->iputSignal, nullptr);
#ifdef USE_SHCA
    // SHCA's VMM VA registration accepts the address but has not produced
    // correct RDMA data. Only DMA-BUF remains eligible for runtime probing.
    EXPECT_EQ(net->vmmMrCaps, FLAGCX_VMM_MR_CAP_DMABUF);
#else
    EXPECT_EQ(net->vmmMrCaps, FLAGCX_VMM_MR_CAP_DMABUF | FLAGCX_VMM_MR_CAP_VA);
#endif
    EXPECT_EQ(net->gdrFlushCaps,
              static_cast<uint32_t>(FLAGCX_NET_GDR_FLUSH_READ |
                                    FLAGCX_NET_GDR_FLUSH_WRITE));
  } else {
    EXPECT_EQ(net->iputSignal, nullptr);
    EXPECT_EQ(net->regMrDmaBuf, nullptr);
    EXPECT_EQ(net->vmmMrCaps, FLAGCX_VMM_MR_CAP_NONE);
    // BAREX keeps a compatibility no-op iflush for current PPU CI, but that
    // callback must never be advertised as a device-visibility capability.
    EXPECT_EQ(net->gdrFlushCaps,
              static_cast<uint32_t>(FLAGCX_NET_GDR_FLUSH_NONE));
    void *flushRequest = nullptr;
    ASSERT_EQ(net->iflush(nullptr, 0, nullptr, nullptr, nullptr, &flushRequest),
              flagcxSuccess);
    EXPECT_EQ(flushRequest, reinterpret_cast<void *>(0x1));
  }
  EXPECT_EQ(net->internalFlags, FLAGCX_NET_ADAPTOR_INTERNAL_NONE);
}

TEST(NetAdaptorInterface, IbucAdvertisesTwoSidedContract) {
  struct flagcxNetAdaptor *net = getNetAdaptor(RDMA);
  ASSERT_NE(net, nullptr);
  const char *expected = getenv("FLAGCX_CI_EXPECT_NET_ADAPTOR");
  if (net->name == nullptr || strcmp(net->name, "IBUC") != 0) {
    if (expected != nullptr && strcmp(expected, "IBUC") == 0)
      FAIL() << "IBUC CI selected "
             << (net->name != nullptr ? net->name : "<unnamed>");
    GTEST_SKIP() << "Runs only in the build-selected IBUC suite";
  }

  EXPECT_NE(net->init, nullptr);
  EXPECT_NE(net->devices, nullptr);
  EXPECT_NE(net->getProperties, nullptr);
  EXPECT_NE(net->listen, nullptr);
  EXPECT_NE(net->connect, nullptr);
  EXPECT_NE(net->accept, nullptr);
  EXPECT_NE(net->regMr, nullptr);
  EXPECT_NE(net->deregMr, nullptr);
  EXPECT_NE(net->isend, nullptr);
  EXPECT_NE(net->irecv, nullptr);
  EXPECT_NE(net->iflush, nullptr);
  EXPECT_NE(net->test, nullptr);
  EXPECT_NE(net->closeSend, nullptr);
  EXPECT_NE(net->closeRecv, nullptr);
  EXPECT_NE(net->closeListen, nullptr);

  EXPECT_EQ(net->getMrInfo, nullptr);
  EXPECT_EQ(net->iput, nullptr);
  EXPECT_EQ(net->iget, nullptr);
  EXPECT_EQ(net->iputSignal, nullptr);
  EXPECT_EQ(net->iputBatch, nullptr);
  EXPECT_EQ(net->testBatch, nullptr);
  EXPECT_EQ(net->igetBatch, nullptr);
  EXPECT_EQ(net->vmmMrCaps, FLAGCX_VMM_MR_CAP_NONE);
  EXPECT_EQ(net->internalFlags, FLAGCX_NET_ADAPTOR_INTERNAL_NONE);
  EXPECT_EQ(net->gdrFlushCaps,
            static_cast<uint32_t>(FLAGCX_NET_GDR_FLUSH_READ |
                                  FLAGCX_NET_GDR_FLUSH_WRITE));
}

TEST(IbDefensiveContractTest, RejectsNullAndUnreadyCommunicators) {
  struct flagcxNetAdaptor *net = &flagcxNetIb;
  ASSERT_NE(net, nullptr);
  ASSERT_NE(net->isend, nullptr);
  ASSERT_NE(net->irecv, nullptr);
  ASSERT_NE(net->iflush, nullptr);
  ASSERT_NE(net->test, nullptr);

  char byte = 0;
  size_t recvSize = sizeof(byte);
  int recvSizeInt = sizeof(byte);
  int tag = 0;
  void *data = &byte;
  void *mhandle = nullptr;
  void *request = reinterpret_cast<void *>(1);

  EXPECT_EQ(
      net->isend(nullptr, &byte, sizeof(byte), tag, nullptr, nullptr, &request),
      flagcxInvalidArgument);
  EXPECT_EQ(request, nullptr);

  request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net->irecv(nullptr, 1, &data, &recvSize, &tag, &mhandle, nullptr,
                       &request),
            flagcxInvalidArgument);
  EXPECT_EQ(request, nullptr);

  request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net->iflush(nullptr, 1, &data, &recvSizeInt, &mhandle, &request),
            flagcxInvalidArgument);
  EXPECT_EQ(request, nullptr);

  int done = 0;
  EXPECT_EQ(net->test(nullptr, &done, nullptr), flagcxInvalidArgument);

  struct flagcxIbSendComm sendComm = {};
  request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net->isend(&sendComm, &byte, sizeof(byte), tag, nullptr, nullptr,
                       &request),
            flagcxInternalError);
  EXPECT_EQ(request, nullptr);

  struct flagcxIbRecvComm recvComm = {};
  request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net->irecv(&recvComm, 1, &data, &recvSize, &tag, &mhandle, nullptr,
                       &request),
            flagcxInternalError);
  EXPECT_EQ(request, nullptr);
}

TEST(IbDefensiveContractTest, FullReceivePoolKeepsTwoSidedErrorContract) {
  auto comm = std::make_unique<flagcxIbRecvComm>();
  comm->base.ready = 1;
  for (auto &slot : comm->base.reqs)
    slot.type = FLAGCX_NET_IB_REQ_RECV;
  char byte = 0;
  void *data = &byte, *handle = nullptr, *request = &byte;
  size_t bytes = sizeof(byte);
  int tag = 0;
  EXPECT_EQ(flagcxNetIb.irecv(comm.get(), 1, &data, &bytes, &tag, &handle,
                              nullptr, &request),
            flagcxInternalError);
  EXPECT_EQ(request, nullptr);
}

TEST_F(IbMrCleanupTest, FailedDeregisterRetainsOnlyUnconsumedNicHandles) {
  auto *wrapper = static_cast<flagcxIbMrHandle *>(
      calloc(1, sizeof(struct flagcxIbMrHandle)));
  ASSERT_NE(wrapper, nullptr);
  auto *first = reinterpret_cast<ibv_mr *>(0x1000);
  auto *second = reinterpret_cast<ibv_mr *>(0x2000);
  wrapper->mrs[0] = first;
  wrapper->mrs[1] = second;
  deregisterFailure = second;
  deregisterFailuresRemaining = 1;

  EXPECT_EQ(
      flagcxIbDeregMrWithCallback(&comm_->base, wrapper, fakeDeregisterMr),
      flagcxSystemError);
  ASSERT_EQ(deregisterCalls.size(), 2u);
  EXPECT_EQ(deregisterCalls[0], first);
  EXPECT_EQ(deregisterCalls[1], second);
  EXPECT_EQ(wrapper->mrs[0], nullptr);
  EXPECT_EQ(wrapper->mrs[1], second);

  deregisterCalls.clear();
  EXPECT_EQ(
      flagcxIbDeregMrWithCallback(&comm_->base, wrapper, fakeDeregisterMr),
      flagcxSuccess);
  ASSERT_EQ(deregisterCalls.size(), 1u);
  EXPECT_EQ(deregisterCalls[0], second);
}

TEST_F(IbMrCleanupTest, DeferredRollbackRemainsQueuedUntilRetrySucceeds) {
  auto *wrapper = static_cast<flagcxIbMrHandle *>(
      calloc(1, sizeof(struct flagcxIbMrHandle)));
  ASSERT_NE(wrapper, nullptr);
  auto *mr = reinterpret_cast<ibv_mr *>(0x3000);
  wrapper->mrs[0] = mr;
  comm_->base.deferredMrHandles = wrapper;
  deregisterFailure = mr;
  deregisterFailuresRemaining = 1;

  EXPECT_EQ(
      flagcxIbDrainDeferredMrsWithCallback(&comm_->base, fakeDeregisterMr),
      flagcxSystemError);
  EXPECT_EQ(comm_->base.deferredMrHandles, wrapper);
  EXPECT_EQ(wrapper->mrs[0], mr);

  EXPECT_EQ(
      flagcxIbDrainDeferredMrsWithCallback(&comm_->base, fakeDeregisterMr),
      flagcxSuccess);
  EXPECT_EQ(comm_->base.deferredMrHandles, nullptr);
}

TEST_F(IbMrCleanupTest, FailedPublicCleanupIsDeferredAndRemainsRetryable) {
  auto *wrapper = static_cast<flagcxIbMrHandle *>(
      calloc(1, sizeof(struct flagcxIbMrHandle)));
  ASSERT_NE(wrapper, nullptr);
  auto *mr = reinterpret_cast<ibv_mr *>(0x4000);
  wrapper->mrs[0] = mr;
  deregisterFailure = mr;
  deregisterFailuresRemaining = 1;

  EXPECT_EQ(flagcxIbDeregMrOrDeferWithCallback(&comm_->base, wrapper,
                                               fakeDeregisterMr),
            flagcxSystemError);
  EXPECT_EQ(comm_->base.deferredMrHandles, wrapper);
  EXPECT_EQ(wrapper->mrs[0], mr);

  deregisterCalls.clear();
  EXPECT_EQ(flagcxIbDeregMrOrDeferWithCallback(&comm_->base, wrapper,
                                               fakeDeregisterMr),
            flagcxSuccess);
  EXPECT_EQ(comm_->base.deferredMrHandles, nullptr);
  ASSERT_EQ(deregisterCalls.size(), 1u);
  EXPECT_EQ(deregisterCalls[0], mr);
}

#ifdef USE_IBUC
TEST(IbucOwnershipTest, CqFailureDropsOnlyTheAttemptedSharedPdReference) {
  ScopedIbucVerbsSymbols symbols;
  ibvSymbols.ibv_internal_create_cq = fakeIbucCreateCq;
  ibucCreateCqCalls = 0;

  const int savedDeviceCount = flagcxNIbDevs;
  const int testDevice = savedDeviceCount < 0 ? 0 : savedDeviceCount;
  if (testDevice >= MAX_IB_DEVS)
    GTEST_SKIP() << "No unused IB device slot is available";

  flagcxIbDev *device = &flagcxIbDevs[testDevice];
  memset(device, 0, sizeof(*device));
  ASSERT_EQ(pthread_mutex_init(&device->lock, nullptr), 0);
  ibv_pd sharedPd = {};
  device->pd = &sharedPd;
  device->pdRefs = 1;
  flagcxNIbDevs = testDevice + 1;

  flagcxIbNetCommDevBase base = {};
  EXPECT_EQ(flagcxIbucInitCommDevBase(testDevice, &base), flagcxSystemError);
  EXPECT_EQ(ibucCreateCqCalls, 2);
  EXPECT_EQ(device->pdRefs, 1);
  EXPECT_EQ(device->pd, &sharedPd);
  EXPECT_EQ(base.pd, nullptr);
  EXPECT_EQ(base.cq, nullptr);

  EXPECT_EQ(pthread_mutex_destroy(&device->lock), 0);
  memset(device, 0, sizeof(*device));
  flagcxNIbDevs = savedDeviceCount;
}

TEST(IbucOwnershipTest, SrqCleanupPreservesPostedBuffersUntilDestroySucceeds) {
  ScopedIbucVerbsSymbols symbols;
  ibvSymbols.ibv_internal_destroy_srq = fakeIbucDestroySrq;
  ibvSymbols.ibv_internal_dereg_mr = fakeIbucDeregisterMr;
  ibvSymbols.ibv_internal_destroy_cq = fakeIbucDestroyCq;
  ibucDestroySrqCalls = 0;
  ibucDestroyCqCalls = 0;
  ibucDeregisterCalls = 0;
  ibucDestroySrqFailuresRemaining = 1;
  ibucDeregisterFailuresRemaining = 0;
  ibucDeregisterFailure = nullptr;
  ibucDeregisteredMrs.clear();

  flagcxIbSrqMgr manager = {};
  manager.srq = reinterpret_cast<void *>(0x1000);
  manager.cq = reinterpret_cast<ibv_cq *>(0x2000);
  manager.bufCount = 1;
  manager.bufs[0].buffer = malloc(64);
  ASSERT_NE(manager.bufs[0].buffer, nullptr);
  manager.bufs[0].mr = reinterpret_cast<ibv_mr *>(0x3000);

  EXPECT_EQ(flagcxIbDestroySrq(&manager), flagcxSystemError);
  EXPECT_EQ(manager.srq, reinterpret_cast<void *>(0x1000));
  EXPECT_EQ(manager.bufs[0].mr, reinterpret_cast<ibv_mr *>(0x3000));
  EXPECT_NE(manager.bufs[0].buffer, nullptr);
  EXPECT_EQ(ibucDeregisterCalls, 0);
  EXPECT_EQ(ibucDestroyCqCalls, 0);

  EXPECT_EQ(flagcxIbDestroySrq(&manager), flagcxSuccess);
  EXPECT_EQ(manager.srq, nullptr);
  EXPECT_EQ(manager.cq, nullptr);
  EXPECT_EQ(manager.bufs[0].mr, nullptr);
  EXPECT_EQ(manager.bufs[0].buffer, nullptr);
  EXPECT_EQ(manager.bufCount, 0);
  EXPECT_EQ(ibucDestroySrqCalls, 2);
  EXPECT_EQ(ibucDeregisterCalls, 1);
  EXPECT_EQ(ibucDestroyCqCalls, 1);
}

TEST(IbucOwnershipTest, SendCloseRetainsOwnerUntilRetrySucceeds) {
  ScopedIbucVerbsSymbols symbols;
  ibvSymbols.ibv_internal_dereg_mr = fakeIbucDeregisterMr;
  ibucDeregisterCalls = 0;
  ibucDeregisteredMrs.clear();
  ibucDeregisterFailuresRemaining = 1;

  auto *comm =
      static_cast<flagcxIbSendComm *>(calloc(1, sizeof(flagcxIbSendComm)));
  ASSERT_NE(comm, nullptr);
  comm->base.isSend = true;
  comm->base.ndevs = 1;
  comm->base.sock.fd = -1;
  ibv_mr *fifoMr = reinterpret_cast<ibv_mr *>(0x4000);
  ibv_mr *retransMr = reinterpret_cast<ibv_mr *>(0x5000);
  comm->devs[0].fifoMr = fifoMr;
  comm->retransHdrMr = retransMr;
  ibucDeregisterFailure = retransMr;

  EXPECT_EQ(flagcxIbucCloseSend(comm), flagcxSystemError);
  ASSERT_EQ(ibucDeregisteredMrs.size(), 2u);
  EXPECT_EQ(ibucDeregisteredMrs[0], fifoMr);
  EXPECT_EQ(ibucDeregisteredMrs[1], retransMr);
  EXPECT_EQ(comm->devs[0].fifoMr, nullptr);
  EXPECT_EQ(comm->retransHdrMr, retransMr);
  EXPECT_EQ(flagcxIbucCloseSend(comm), flagcxSuccess);
  ASSERT_EQ(ibucDeregisteredMrs.size(), 3u);
  EXPECT_EQ(ibucDeregisteredMrs[2], retransMr);
}

TEST(IbucRetransmissionTest, BatchAckReleasesEverySourceRequest) {
  struct flagcxIbRetransState state = {};
  state.enabled = 1;
  struct flagcxIbRequest requests[2] = {};
  struct flagcxIbRequest *requestPtrs[2] = {&requests[0], &requests[1]};
  uint8_t source0[8] = {};
  uint8_t source1[16] = {};
  for (int i = 0; i < 2; i++) {
    requests[i].type = FLAGCX_NET_IB_REQ_SEND;
    requests[i].send.data =
        i == 0 ? static_cast<void *>(source0) : static_cast<void *>(source1);
    requests[i].send.size = i == 0 ? sizeof(source0) : sizeof(source1);
  }

  ASSERT_EQ(flagcxIbRetransAddBatch(&state, 0, 7, 0x345, 0, 2, requestPtrs),
            flagcxSuccess);
  EXPECT_EQ(requests[0].events[0], 1);
  EXPECT_EQ(requests[1].events[0], 1);
  ASSERT_EQ(state.bufferCount, 1);
  EXPECT_EQ(state.buffer[0].nreqs, 2);
  EXPECT_EQ(state.buffer[0].remoteRequestSlot, 7);
  EXPECT_EQ(state.buffer[0].remoteGeneration, 0x345);

  struct flagcxIbAckMsg ack = {};
  ack.ackSeq = 0;
  ASSERT_EQ(flagcxIbRetransProcessAck(&state, &ack), flagcxSuccess);
  EXPECT_EQ(requests[0].events[0], 0);
  EXPECT_EQ(requests[1].events[0], 0);
  EXPECT_EQ(state.bufferCount, 0);
}

TEST(IbucRetransmissionTest, SackKeepsEntriesUntilCumulativeAck) {
  struct flagcxIbRetransState state = {};
  state.enabled = 1;
  struct flagcxIbRequest requests[2] = {};
  struct flagcxIbRequest *request0 = &requests[0];
  struct flagcxIbRequest *request1 = &requests[1];
  for (auto &request : requests)
    request.type = FLAGCX_NET_IB_REQ_SEND;

  ASSERT_EQ(flagcxIbRetransAddBatch(&state, 0, 3, 1, 0, 1, &request0),
            flagcxSuccess);
  ASSERT_EQ(flagcxIbRetransAddBatch(&state, 1, 4, 1, 0, 1, &request1),
            flagcxSuccess);
  ASSERT_EQ(requests[0].events[0], 1);
  ASSERT_EQ(requests[1].events[0], 1);

  // recvSeq is still 0, but sequence 1 arrived out of order. The receiver
  // reports ackSeq=mask and bit 0 for sequence 1; sequence 0 must remain live.
  struct flagcxIbAckMsg ack = {};
  ack.ackSeq = FLAGCX_IB_RETRANS_SEQ_MASK;
  ack.sackBitmap = 1;
  ack.sackBitmapCount = 1;
  ASSERT_EQ(flagcxIbRetransProcessAck(&state, &ack), flagcxSuccess);

  EXPECT_EQ(requests[0].events[0], 1);
  EXPECT_EQ(requests[1].events[0], 1);
  EXPECT_TRUE(state.buffer[0].valid);
  EXPECT_TRUE(state.buffer[1].valid);

  // Once the receiver has filled the gap and cumulatively acknowledged both
  // sequences, their source buffers can be released together.
  ack = {};
  ack.ackSeq = 1;
  ASSERT_EQ(flagcxIbRetransProcessAck(&state, &ack), flagcxSuccess);
  EXPECT_EQ(requests[0].events[0], 0);
  EXPECT_EQ(requests[1].events[0], 0);
  EXPECT_EQ(state.bufferCount, 0);
}

TEST(IbucRetransmissionTest, ImmediateDataCarriesSequenceAndRequestSlot) {
  constexpr uint32_t seq = 0xabcd;
  constexpr uint8_t requestSlot = 0xef;
  constexpr uint16_t generation = 0x789;
  uint32_t decodedSeq = 0;
  uint8_t decodedSlot = 0;
  uint16_t decodedGeneration = 0;
  flagcxIbucDecodeImmData(flagcxIbucEncodeImmData(seq, requestSlot, generation),
                          &decodedSeq, &decodedSlot, &decodedGeneration);
  EXPECT_EQ(decodedSeq, seq & FLAGCX_IB_RETRANS_SEQ_MASK);
  EXPECT_EQ(decodedSlot, requestSlot);
  EXPECT_EQ(decodedGeneration, generation);
}

TEST(IbucRetransmissionTest, ReusedRequestSlotRejectsStaleGeneration) {
  struct flagcxIbRequest request = {};
  request.type = FLAGCX_NET_IB_REQ_RECV;
  request.retransGeneration = 0x124;

  EXPECT_TRUE(flagcxIbucRequestMatchesGeneration(&request, 0x124));
  EXPECT_FALSE(flagcxIbucRequestMatchesGeneration(&request, 0x123));
  request.type = FLAGCX_NET_IB_REQ_UNUSED;
  EXPECT_FALSE(flagcxIbucRequestMatchesGeneration(&request, 0x124));
}

TEST(IbucRetransmissionTest, LargePayloadUsesBoundedReceiveChunks) {
  EXPECT_EQ(flagcxIbucRetransChunkCount(0), 1u);
  EXPECT_EQ(flagcxIbucRetransChunkCount(FLAGCX_IB_RETRANS_MAX_CHUNK_SIZE), 1u);
  EXPECT_EQ(flagcxIbucRetransChunkCount(FLAGCX_IB_RETRANS_MAX_CHUNK_SIZE + 1U),
            2u);
  EXPECT_EQ(flagcxIbucRetransChunkCount(64U * 1024 * 1024), 8u);
}

TEST(IbucRetransmissionTest, OutstandingRcWindowPreservesChunkCursor) {
  struct flagcxIbRetransState state = {};
  state.enabled = 1;
  state.rtoUs = 1;
  state.maxRetry = 3;
  state.bufferCount = 1;
  state.buffer[0].valid = 1;
  state.buffer[0].seq = 5;
  state.buffer[0].sendTimeUs = 0;
  state.buffer[0].nreqs = 2;
  state.buffer[0].retransSegment = 1;
  state.buffer[0].retransOffset = 4096;
  state.buffer[0].retransAllPosted = true;

  struct flagcxIbSendComm comm = {};
  comm.retransUsesRc = true;
  comm.outstandingRetrans = 1;

  ASSERT_EQ(flagcxIbRetransCheckTimeout(&state, &comm), flagcxSuccess);
  EXPECT_EQ(state.buffer[0].retransSegment, 1);
  EXPECT_EQ(state.buffer[0].retransOffset, 4096u);
  EXPECT_TRUE(state.buffer[0].retransAllPosted);
  EXPECT_EQ(state.buffer[0].retryCount, 0);
}
#endif

TEST(IbRequestCompletionTest, SharedCqUpdatesTheWrIdRequestAndDrainsBatch) {
  auto base = std::make_unique<flagcxIbNetCommBase>();
  auto *polled = &base->reqs[0];
  auto *completed = &base->reqs[1];
  polled->type = FLAGCX_NET_IB_REQ_IPUT;
  polled->result = flagcxSuccess;
  polled->events[0] = 1;
  completed->type = FLAGCX_NET_IB_REQ_IGET;
  completed->result = flagcxSuccess;
  completed->events[0] = 2;

  EXPECT_EQ(
      flagcxIbCommonRecordDataCompletion(base.get(), 1, 0, flagcxRemoteError),
      flagcxSuccess);
  EXPECT_EQ(polled->events[0], 1);
  EXPECT_EQ(polled->result, flagcxSuccess);
  EXPECT_EQ(completed->events[0], 1);
  EXPECT_EQ(completed->result, flagcxRemoteError);
  EXPECT_EQ(flagcxIbCommonGetCommError(base.get()), flagcxSuccess);

  EXPECT_EQ(flagcxIbCommonRecordDataCompletion(base.get(), 1, 0, flagcxSuccess),
            flagcxSuccess);
  EXPECT_EQ(completed->events[0], 0);
  EXPECT_EQ(completed->result, flagcxRemoteError);
}

TEST(IbRequestCompletionTest, CommunicatorErrorPreservesFirstFailure) {
  auto base = std::make_unique<flagcxIbNetCommBase>();

  EXPECT_EQ(flagcxIbCommonRecordCommError(base.get(), flagcxInProgress),
            flagcxInProgress);
  EXPECT_EQ(flagcxIbCommonGetCommError(base.get()), flagcxSuccess);

  EXPECT_EQ(flagcxIbCommonRecordCommError(base.get(), flagcxRemoteError),
            flagcxRemoteError);
  EXPECT_EQ(flagcxIbCommonGetCommError(base.get()), flagcxRemoteError);

  EXPECT_EQ(flagcxIbCommonRecordCommError(base.get(), flagcxSystemError),
            flagcxSystemError);
  EXPECT_EQ(flagcxIbCommonGetCommError(base.get()), flagcxRemoteError);
}

TEST(IbRequestCompletionTest,
     UnsignaledErrorIsRecordedWithoutConsumingTailEvent) {
  auto base = std::make_unique<flagcxIbNetCommBase>();
  auto *request = &base->reqs[7];
  request->type = FLAGCX_NET_IB_REQ_IPUT;
  request->result = flagcxSuccess;
  request->events[0] = 1;

  uint64_t wrId = flagcxIbUnsignaledWrId(7);
  ASSERT_TRUE(flagcxIbIsUnsignaledWrId(wrId));
  EXPECT_EQ(flagcxIbCommonRecordUnsignaledCompletion(base.get(), wrId,
                                                     flagcxRemoteError),
            flagcxSuccess);
  EXPECT_EQ(request->events[0], 1);
  EXPECT_EQ(request->result, flagcxRemoteError);
  EXPECT_EQ(flagcxIbCommonGetCommError(base.get()), flagcxRemoteError);

  EXPECT_EQ(flagcxIbCommonRecordDataCompletion(base.get(), 7, 0, flagcxSuccess),
            flagcxSuccess);
  EXPECT_EQ(request->events[0], 0);
  EXPECT_EQ(request->result, flagcxRemoteError);
}

// Drive the actual IBRC entry points without an HCA. Only the final verbs
// post is mocked, so the request pool and communicator error are real.
TEST(IbOneSidedBatchContractTest, RequestPoolPressureAndPermanentErrors) {
  auto comm = std::make_unique<flagcxIbSendComm>();
  ibv_context context = {};
  ibv_qp qp = {};
  context.ops.post_send = fakeBatchPostSend;
  qp.context = &context;
  comm->base.isSend = true;
  comm->base.ready = comm->base.ndevs = comm->base.nqps = 1;
  comm->base.qps[0].qp = &qp;
  batchPostCalls = 0;
  batchPostResult = 0;
  batchRejectedIndex = 1;

  uint64_t data = 0;
  TestWindow window;
  window.baseVas[0] = reinterpret_cast<uintptr_t>(&data);
  window.regionSizes[0] = sizeof(data);
  window.mrInfos[0].nKeys = 1;
  window.info.baseVas = window.baseVas;
  window.info.regionSizes = window.regionSizes;
  window.info.mrInfos = window.mrInfos;
  window.info.nRanks = 1;
  auto **handle = window.opaque();
  auto &net = flagcxNetIb;
  const uint64_t offsets[] = {0, 1};
  const size_t sizes[] = {1, 1};
  auto checkBatch = [&](flagcxResult_t expected) {
    int posted = -1;
    void *requests[] = {&data, &data};
    EXPECT_EQ(net.iputBatch(comm.get(), 2, offsets, offsets, sizes, 0, 0,
                            handle, handle, requests, &posted),
              expected);
    EXPECT_EQ(posted, 0);
    EXPECT_EQ(requests[0], nullptr);
    EXPECT_EQ(requests[1], nullptr);
  };
  auto checkRejected = [&](flagcxResult_t expected) {
    void *request = &data;
    EXPECT_EQ(net.iput(comm.get(), 0, 0, 1, 0, 0, handle, handle, &request),
              expected);
    EXPECT_EQ(request, nullptr);
    request = &data;
    EXPECT_EQ(net.iget(comm.get(), 0, 0, 1, 0, 0, handle, handle, &request),
              expected);
    EXPECT_EQ(request, nullptr);
    request = &data;
    EXPECT_EQ(net.igetBatch(comm.get(), 2, offsets, offsets, sizes, 0, 0,
                            handle, handle, &request),
              expected);
    EXPECT_EQ(request, nullptr);
    request = &data;
    EXPECT_EQ(net.iputSignal(comm.get(), 0, 0, 1, 0, 0, handle, handle, 0,
                             handle, 1, &request),
              expected);
    EXPECT_EQ(request, nullptr);
    checkBatch(expected);
  };

  for (auto &slot : comm->base.reqs)
    slot.type = FLAGCX_NET_IB_REQ_IPUT;
  checkRejected(flagcxInProgress);
  EXPECT_EQ(batchPostCalls, 0);

  // A two-entry batch with only one free slot must roll back its reservation.
  auto *slot = &comm->base.reqs[0];
  ASSERT_EQ(flagcxIbFreeRequest(slot), flagcxSuccess);
  checkBatch(flagcxInProgress);
  EXPECT_EQ(slot->type, FLAGCX_NET_IB_REQ_UNUSED);
  EXPECT_EQ(batchPostCalls, 0);
  void *request = nullptr;
  ASSERT_EQ(net.iget(comm.get(), 0, 0, 1, 0, 0, handle, handle, &request),
            flagcxSuccess);
  ASSERT_EQ(request, slot);
  ASSERT_EQ(batchPostCalls, 1);
  ASSERT_EQ(
      flagcxIbCommonRecordDataCompletion(&comm->base, 0, 0, flagcxSuccess),
      flagcxSuccess);
  int done = 0;
  ASSERT_EQ(net.test(request, &done, nullptr), flagcxSuccess);
  ASSERT_EQ(done, 1);
  ASSERT_EQ(slot->type, FLAGCX_NET_IB_REQ_UNUSED);

  // A latched failure takes precedence even with capacity available.
  for (auto error : {flagcxInternalError, flagcxRemoteError}) {
    comm->base.asyncResult = flagcxSuccess;
    flagcxIbCommonRecordCommError(&comm->base, error);
    checkRejected(error);
    EXPECT_EQ(slot->type, FLAGCX_NET_IB_REQ_UNUSED);
    EXPECT_EQ(batchPostCalls, 1);
  }
}

TEST(IbOneSidedBatchContractTest,
     PermanentPartialPostRetainsOnlyAcceptedPrefix) {
  struct flagcxNetAdaptor *net = getNetAdaptor(RDMA);
  ASSERT_NE(net, nullptr);
  if (net->name == nullptr || strcmp(net->name, "IB") != 0)
    GTEST_SKIP() << "Partial-post injection is specific to IBRC";
  ASSERT_NE(net->iputBatch, nullptr);

  auto comm = std::make_unique<flagcxIbSendComm>();
  ibv_context context = {};
  ibv_qp qp = {};
  context.ops.post_send = fakeBatchPostSend;
  qp.context = &context;
  comm->base.isSend = true;
  comm->base.ready = 1;
  comm->base.ndevs = 1;
  comm->base.nqps = 1;
  comm->base.qps[0].qp = &qp;
  comm->base.qps[0].devIndex = 0;
  comm->base.qps[0].remDevIdx = 0;

  uint8_t source[3] = {1, 2, 3};
  uint8_t destination[3] = {};
  TestWindow sourceWindow, destinationWindow;
  sourceWindow.baseVas[kLocalRank] = reinterpret_cast<uintptr_t>(source);
  sourceWindow.regionSizes[kLocalRank] = sizeof(source);
  sourceWindow.mrInfos[kLocalRank].nKeys = 1;
  sourceWindow.mrInfos[kLocalRank].lkeys[0] = 11;
  sourceWindow.info.baseVas = sourceWindow.baseVas;
  sourceWindow.info.regionSizes = sourceWindow.regionSizes;
  sourceWindow.info.mrInfos = sourceWindow.mrInfos;
  sourceWindow.info.nRanks = 2;
  destinationWindow.baseVas[kRemoteRank] =
      reinterpret_cast<uintptr_t>(destination);
  destinationWindow.regionSizes[kRemoteRank] = sizeof(destination);
  destinationWindow.mrInfos[kRemoteRank].nKeys = 1;
  destinationWindow.mrInfos[kRemoteRank].rkeys[0] = 22;
  destinationWindow.info.baseVas = destinationWindow.baseVas;
  destinationWindow.info.regionSizes = destinationWindow.regionSizes;
  destinationWindow.info.mrInfos = destinationWindow.mrInfos;
  destinationWindow.info.nRanks = 2;

  const uint64_t offsets[3] = {0, 1, 2};
  const size_t sizes[3] = {1, 1, 1};
  void *requests[3] = {};
  int posted = -1;
  batchPostResult = EINVAL;
  batchRejectedIndex = 1;
  batchPostCalls = 0;

  EXPECT_EQ(net->iputBatch(&comm->base, 3, offsets, offsets, sizes, kLocalRank,
                           kRemoteRank, sourceWindow.opaque(),
                           destinationWindow.opaque(), requests, &posted),
            flagcxSystemError);
  EXPECT_EQ(batchPostCalls, 1);
  EXPECT_EQ(posted, 1);
  ASSERT_NE(requests[0], nullptr);
  EXPECT_EQ(requests[1], nullptr);
  EXPECT_EQ(requests[2], nullptr);
  auto *accepted = static_cast<flagcxIbRequest *>(requests[0]);
  EXPECT_EQ(accepted->events[0], 1);
  EXPECT_EQ(comm->base.reqs[1].type, FLAGCX_NET_IB_REQ_UNUSED);
  EXPECT_EQ(comm->base.reqs[2].type, FLAGCX_NET_IB_REQ_UNUSED);
  EXPECT_EQ(flagcxIbFreeRequest(accepted), flagcxSuccess);
}

#if defined(USE_PPU_ADAPTOR) && defined(USE_ACCL_BAREX)
TEST(PpuPcclLoading, NativeCommBeforeBarexHostMrRegistration) {
  ASSERT_EQ(deviceAdaptor->setDevice(0), flagcxSuccess);
  auto *ccl = cclAdaptors[flagcxCCLAdaptorDevice];
  ASSERT_NE(ccl, nullptr);
  flagcxInnerUniqueId_t id = nullptr;
  ASSERT_EQ(ccl->getUniqueId(&id), flagcxSuccess);
  flagcxInnerComm_t nativeComm = nullptr;
  flagcxResult_t initialized =
      ccl->commInitRank(&nativeComm, 1, id, 0, nullptr);
  free(id);
  ASSERT_EQ(initialized, flagcxSuccess);
  struct NativeCommGuard {
    flagcxCCLAdaptor *adaptor;
    flagcxInnerComm_t comm;
    ~NativeCommGuard() { EXPECT_EQ(adaptor->commDestroy(comm), flagcxSuccess); }
  } native{ccl, nativeComm};

  // The PPU CI preflight runs this case alone, so PCCL is opened before BAREX
  // registers its first host MR in this process.
  auto *net = getNetAdaptor(RDMA);
  ASSERT_NE(net, nullptr);
  ASSERT_STREQ(net->name, "BAREX");
  ASSERT_EQ(net->init(), flagcxSuccess);
  std::vector<uint8_t> buffer(kBufferSize);
  void *mr = nullptr;
  ASSERT_EQ(net->regMr(nullptr, buffer.data(), buffer.size(), FLAGCX_PTR_HOST,
                       0, &mr),
            flagcxSuccess);
  ASSERT_NE(mr, nullptr);
  flagcxNetMrInfo info = {};
  EXPECT_EQ(net->getMrInfo(mr, &info), flagcxSuccess);
  EXPECT_GT(info.nKeys, 0u);
  EXPECT_EQ(net->deregMr(nullptr, mr), flagcxSuccess);
}
#endif

TEST_F(NetAdaptorLoopback, RegisterHostMrAndExportMetadata) {
  SKIP_IF_CALLBACK_NULL(net_, regMr);
  SKIP_IF_CALLBACK_NULL(net_, deregMr);
  SKIP_IF_CALLBACK_NULL(net_, getMrInfo);
  std::vector<uint8_t> buffer(kBufferSize);
  void *mr = nullptr;
  ASSERT_REGISTER_MR(sendComm_, buffer.data(), buffer.size(), FLAGCX_PTR_HOST,
                     mr);
  struct flagcxNetMrInfo info = {};
  ASSERT_EQ(net_->getMrInfo(mr, &info), flagcxSuccess);
  EXPECT_GT(info.nKeys, 0u);
  EXPECT_LE(info.nKeys, static_cast<uint32_t>(FLAGCX_NET_MAX_MR_KEYS));
  if (net_->name != nullptr && strcmp(net_->name, "IB") == 0) {
    auto *comm = static_cast<flagcxIbSendComm *>(sendComm_);
    auto *wrapper = static_cast<flagcxIbMrHandle *>(mr);
    ASSERT_EQ(info.nKeys, static_cast<uint32_t>(comm->base.ndevs));
    for (uint32_t i = 0; i < info.nKeys; ++i) {
      ASSERT_NE(wrapper->mrs[i], nullptr);
      EXPECT_EQ(info.lkeys[i], wrapper->mrs[i]->lkey);
      EXPECT_EQ(info.rkeys[i], wrapper->mrs[i]->rkey);
    }
  }
  EXPECT_DEREGISTER_MR(sendComm_, mr);
  EXPECT_EQ(net_->deregMr(sendComm_, nullptr), flagcxSuccess);
}

TEST_F(NetAdaptorLoopback, InteriorHostMrReusesRegistration) {
  SKIP_IF_CALLBACK_NULL(net_, regMr);
  SKIP_IF_CALLBACK_NULL(net_, deregMr);
  SKIP_IF_CALLBACK_NULL(net_, getMrInfo);
  if (net_->name == nullptr || strcmp(net_->name, "BAREX") != 0)
    GTEST_SKIP() << "Interior MR reuse is a BAREX registry contract";
  std::vector<uint8_t> buffer(kBufferSize);
  const size_t registeredSize = buffer.size() - 512;
  void *wholeMr = nullptr;
  void *interiorMr = nullptr;
  ASSERT_REGISTER_MR(sendComm_, buffer.data(), registeredSize, FLAGCX_PTR_HOST,
                     wholeMr);
  ASSERT_EQ(registerMr(sendComm_, buffer.data() + 128, registeredSize - 256,
                       FLAGCX_PTR_HOST, &interiorMr),
            flagcxSuccess);
  ASSERT_EQ(interiorMr, wholeMr);

  void *overlappingMr = reinterpret_cast<void *>(1);
  EXPECT_EQ(registerMr(sendComm_, buffer.data() + registeredSize - 128, 256,
                       FLAGCX_PTR_HOST, &overlappingMr),
            flagcxInvalidArgument);
  EXPECT_EQ(overlappingMr, nullptr);

  ASSERT_EQ(net_->deregMr(sendComm_, interiorMr), flagcxSuccess);
  struct flagcxNetMrInfo info = {};
  EXPECT_EQ(net_->getMrInfo(wholeMr, &info), flagcxSuccess);
  EXPECT_GT(info.nKeys, 0u);
  EXPECT_DEREGISTER_MR(sendComm_, wholeMr);
}

TEST_F(NetAdaptorLoopback, ListenerAcceptsSequentialConnections) {
  if (net_->name == nullptr || strcmp(net_->name, "BAREX") != 0)
    GTEST_SKIP() << "Reusable listener coverage is specific to BAREX";
  ConnectionResult second =
      connectLoopback(net_, netDev_, handle_, listenComm_);
  ASSERT_EQ(second.connectResult, flagcxSuccess);
  ASSERT_EQ(second.acceptResult, flagcxSuccess);
  ASSERT_NE(second.sendComm, nullptr);
  ASSERT_NE(second.recvComm, nullptr);
  EXPECT_EQ(net_->closeSend(second.sendComm), flagcxSuccess);
  EXPECT_EQ(net_->closeRecv(second.recvComm), flagcxSuccess);
}

TEST_F(NetAdaptorLoopback, RegisterGpuMr) {
  SKIP_IF_CALLBACK_NULL(net_, getProperties);
  SKIP_IF_CALLBACK_NULL(net_, regMr);
  SKIP_IF_CALLBACK_NULL(net_, deregMr);
  flagcxNetProperties_t properties = {};
  ASSERT_EQ(net_->getProperties(netDev_, &properties), flagcxSuccess);
  if ((properties.ptrSupport & FLAGCX_PTR_CUDA) == 0)
    GTEST_SKIP() << "Selected RDMA adaptor does not advertise GPU MR support";
  ASSERT_NE(deviceAdaptor, nullptr);
  ASSERT_NE(deviceAdaptor->setDevice, nullptr);
  ASSERT_NE(deviceAdaptor->deviceMalloc, nullptr);
  ASSERT_NE(deviceAdaptor->deviceFree, nullptr);
  ASSERT_EQ(deviceAdaptor->setDevice(gpuDev_), flagcxSuccess);
  ASSERT_EQ(deviceAdaptor->deviceMalloc(&deviceBuffer_, kBufferSize,
                                        flagcxMemDevice, nullptr),
            flagcxSuccess);
  ASSERT_NE(deviceBuffer_, nullptr);
  void *mr = nullptr;
  ASSERT_REGISTER_MR(sendComm_, deviceBuffer_, kBufferSize, FLAGCX_PTR_CUDA,
                     mr);
  EXPECT_DEREGISTER_MR(sendComm_, mr);
}

TEST_F(NetAdaptorLoopback, RegisterDmaBufMr) {
  SKIP_IF_CALLBACK_NULL(net_, getProperties);
  SKIP_IF_CALLBACK_NULL(net_, regMrDmaBuf);
  SKIP_IF_CALLBACK_NULL(net_, deregMr);
  flagcxNetProperties_t properties = {};
  ASSERT_EQ(net_->getProperties(netDev_, &properties), flagcxSuccess);
  if ((properties.ptrSupport & FLAGCX_PTR_DMABUF) == 0)
    GTEST_SKIP() << "Selected RDMA adaptor does not advertise DMA-BUF support";
  ASSERT_NE(deviceAdaptor, nullptr);
  if (deviceAdaptor->setDevice == nullptr ||
      deviceAdaptor->dmaSupport == nullptr ||
      deviceAdaptor->gdrMemAlloc == nullptr ||
      deviceAdaptor->gdrMemFree == nullptr ||
      deviceAdaptor->getHandleForAddressRange == nullptr)
    GTEST_SKIP() << "Selected device adaptor cannot export DMA-BUF memory";
  const bool isIxcuda = strcmp(deviceAdaptor->name, "IXCUDA") == 0;
  ASSERT_EQ(deviceAdaptor->setDevice(gpuDev_), flagcxSuccess);
  if (isIxcuda) {
    EXPECT_EQ(deviceAdaptor->dmaSupport(nullptr), flagcxInvalidArgument);
  }
  bool supported = false;
  ASSERT_EQ(deviceAdaptor->dmaSupport(&supported), flagcxSuccess);
  if (!supported)
    GTEST_SKIP() << "Selected device does not support DMA-BUF export";

  const long pageSize = sysconf(_SC_PAGESIZE);
  ASSERT_GT(pageSize, 0);
  const size_t exportSize = std::max(kBufferSize, (size_t)pageSize);
  std::vector<uint8_t> expected(exportSize);
  std::vector<uint8_t> actual(exportSize, 0);
  for (size_t i = 0; i < expected.size(); ++i)
    expected[i] = static_cast<uint8_t>((i * 17 + 3) & 0xff);
  struct Resources {
    flagcxNetAdaptor *net;
    void *sendComm;
    void *recvComm;
    void *buffer = nullptr;
    void *dmaMr = nullptr;
    void *recvMr = nullptr;
    int fd = -1;
    ~Resources() {
      if (dmaMr != nullptr) {
        EXPECT_EQ(net->deregMr(sendComm, dmaMr), flagcxSuccess);
      }
      if (recvMr != nullptr) {
        EXPECT_EQ(net->deregMr(recvComm, recvMr), flagcxSuccess);
      }
      if (fd >= 0) {
        EXPECT_EQ(close(fd), 0);
      }
      if (buffer != nullptr) {
        EXPECT_EQ(deviceAdaptor->gdrMemFree(buffer, nullptr), flagcxSuccess);
      }
    }
  } resources{net_, sendComm_, recvComm_};

  ASSERT_EQ(deviceAdaptor->gdrMemAlloc(&resources.buffer, exportSize, nullptr),
            flagcxSuccess);
  ASSERT_NE(resources.buffer, nullptr);
  if (isIxcuda) {
    EXPECT_EQ(deviceAdaptor->getHandleForAddressRange(nullptr, resources.buffer,
                                                      exportSize, 0),
              flagcxInvalidArgument);
    EXPECT_EQ(deviceAdaptor->getHandleForAddressRange(
                  &resources.fd, static_cast<char *>(resources.buffer) + 1,
                  exportSize, 0),
              flagcxInvalidArgument);
    EXPECT_EQ(deviceAdaptor->getHandleForAddressRange(&resources.fd,
                                                      resources.buffer, 0, 0),
              flagcxInvalidArgument);
    EXPECT_EQ(deviceAdaptor->getHandleForAddressRange(
                  &resources.fd, resources.buffer, exportSize, 1),
              flagcxInvalidArgument);
  }
  ASSERT_EQ(deviceAdaptor->getHandleForAddressRange(
                &resources.fd, resources.buffer, exportSize, 0),
            flagcxSuccess);
  ASSERT_GE(resources.fd, 0);
  ASSERT_EQ(net_->regMrDmaBuf(sendComm_, resources.buffer, exportSize,
                              FLAGCX_PTR_CUDA, 0, resources.fd,
                              FLAGCX_NET_MR_FLAG_NONE, &resources.dmaMr),
            flagcxSuccess);
  ASSERT_NE(resources.dmaMr, nullptr);
  if (!isIxcuda)
    return;

  ASSERT_NE(net_->regMr, nullptr);
  ASSERT_NE(net_->isend, nullptr);
  ASSERT_NE(net_->irecv, nullptr);
  ASSERT_NE(net_->test, nullptr);

  ASSERT_EQ(deviceAdaptor->deviceMemcpy(resources.buffer, expected.data(),
                                        exportSize, flagcxMemcpyHostToDevice,
                                        nullptr, nullptr),
            flagcxSuccess);
  ASSERT_EQ(deviceAdaptor->deviceSynchronize(), flagcxSuccess);
  ASSERT_EQ(net_->regMr(recvComm_, actual.data(), actual.size(),
                        FLAGCX_PTR_HOST, FLAGCX_NET_MR_FLAG_NONE,
                        &resources.recvMr),
            flagcxSuccess);
  ASSERT_NE(resources.recvMr, nullptr);

  void *recvData[1] = {actual.data()};
  size_t recvSizes[1] = {actual.size()};
  int tags[1] = {37};
  void *recvMrs[1] = {resources.recvMr};
  void *recvRequest = nullptr;
  ASSERT_EQ(net_->irecv(recvComm_, 1, recvData, recvSizes, tags, recvMrs,
                        nullptr, &recvRequest),
            flagcxSuccess);
  ASSERT_NE(recvRequest, nullptr);
  void *sendRequest = nullptr;
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (sendRequest == nullptr &&
         std::chrono::steady_clock::now() < deadline) {
    ASSERT_EQ(net_->isend(sendComm_, resources.buffer, exportSize, tags[0],
                          resources.dmaMr, nullptr, &sendRequest),
              flagcxSuccess);
    if (sendRequest == nullptr)
      std::this_thread::yield();
  }
  ASSERT_NE(sendRequest, nullptr);
  void *requests[2] = {sendRequest, recvRequest};
  ASSERT_EQ(waitRequests(net_, 2, requests), flagcxSuccess);
  EXPECT_EQ(actual, expected);
}

TEST_F(NetAdaptorLoopback, SendRecv) {
  SKIP_IF_CALLBACK_NULL(net_, isend);
  SKIP_IF_CALLBACK_NULL(net_, irecv);
  SKIP_IF_CALLBACK_NULL(net_, test);
  std::vector<uint8_t> source(kBufferSize, 0x5a);
  std::vector<uint8_t> destination(kBufferSize, 0);
  void *sourceMr = nullptr;
  void *destinationMr = nullptr;
  ASSERT_REGISTER_MR(sendComm_, source.data(), source.size(), FLAGCX_PTR_HOST,
                     sourceMr);
  ASSERT_REGISTER_MR(recvComm_, destination.data(), destination.size(),
                     FLAGCX_PTR_HOST, destinationMr);

  void *recvData[1] = {destination.data()};
  size_t recvSizes[1] = {destination.size()};
  int tags[1] = {7};
  void *recvMrs[1] = {destinationMr};
  void *recvRequest = nullptr;
  ASSERT_EQ(net_->irecv(recvComm_, 1, recvData, recvSizes, tags, recvMrs,
                        nullptr, &recvRequest),
            flagcxSuccess);
  ASSERT_NE(recvRequest, nullptr);

  void *sendRequest = nullptr;
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (sendRequest == nullptr &&
         std::chrono::steady_clock::now() < deadline) {
    ASSERT_EQ(net_->isend(sendComm_, source.data(), source.size(), tags[0],
                          sourceMr, nullptr, &sendRequest),
              flagcxSuccess);
    if (sendRequest == nullptr)
      std::this_thread::yield();
  }
  ASSERT_NE(sendRequest, nullptr);
  void *requests[2] = {sendRequest, recvRequest};
  ASSERT_EQ(waitRequests(net_, 2, requests), flagcxSuccess);
  EXPECT_EQ(source, destination);
  EXPECT_DEREGISTER_MR(sendComm_, sourceMr);
  EXPECT_DEREGISTER_MR(recvComm_, destinationMr);
}

TEST_F(NetAdaptorLoopback, IbucMultiReceivePreservesSizesAndRequests) {
  if (net_->name == nullptr || strcmp(net_->name, "IBUC") != 0)
    GTEST_SKIP() << "Runs only in the build-selected IBUC suite";

  std::vector<uint8_t> source0(96 * 1024, 0x31);
  std::vector<uint8_t> source1(130 * 1024, 0x7c);
  std::vector<uint8_t> destination0(source0.size(), 0);
  std::vector<uint8_t> destination1(source1.size(), 0);
  void *sourceMrs[2] = {};
  void *destinationMrs[2] = {};
  ASSERT_REGISTER_MR(sendComm_, source0.data(), source0.size(), FLAGCX_PTR_HOST,
                     sourceMrs[0]);
  ASSERT_REGISTER_MR(sendComm_, source1.data(), source1.size(), FLAGCX_PTR_HOST,
                     sourceMrs[1]);
  ASSERT_REGISTER_MR(recvComm_, destination0.data(), destination0.size(),
                     FLAGCX_PTR_HOST, destinationMrs[0]);
  ASSERT_REGISTER_MR(recvComm_, destination1.data(), destination1.size(),
                     FLAGCX_PTR_HOST, destinationMrs[1]);

  void *recvData[2] = {destination0.data(), destination1.data()};
  size_t recvSizes[2] = {destination0.size(), destination1.size()};
  int tags[2] = {41, 42};
  void *recvRequest = nullptr;
  ASSERT_EQ(net_->irecv(recvComm_, 2, recvData, recvSizes, tags, destinationMrs,
                        nullptr, &recvRequest),
            flagcxSuccess);
  ASSERT_NE(recvRequest, nullptr);

  void *sendRequests[2] = {};
  void *sources[2] = {source0.data(), source1.data()};
  size_t sourceSizes[2] = {source0.size(), source1.size()};
  for (int i = 0; i < 2; i++) {
    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    while (sendRequests[i] == nullptr &&
           std::chrono::steady_clock::now() < deadline) {
      ASSERT_EQ(net_->isend(sendComm_, sources[i], sourceSizes[i], tags[i],
                            sourceMrs[i], nullptr, &sendRequests[i]),
                flagcxSuccess);
      if (sendRequests[i] == nullptr)
        std::this_thread::yield();
    }
    ASSERT_NE(sendRequests[i], nullptr);
  }

  int completedSizes[2] = {};
  void *requests[3] = {sendRequests[0], sendRequests[1], recvRequest};
  int *requestSizes[3] = {nullptr, nullptr, completedSizes};
  ASSERT_EQ(waitRequests(net_, 3, requests, requestSizes), flagcxSuccess);
  EXPECT_EQ(completedSizes[0], static_cast<int>(source0.size()));
  EXPECT_EQ(completedSizes[1], static_cast<int>(source1.size()));
  EXPECT_EQ(source0, destination0);
  EXPECT_EQ(source1, destination1);

  EXPECT_DEREGISTER_MR(sendComm_, sourceMrs[0]);
  EXPECT_DEREGISTER_MR(sendComm_, sourceMrs[1]);
  EXPECT_DEREGISTER_MR(recvComm_, destinationMrs[0]);
  EXPECT_DEREGISTER_MR(recvComm_, destinationMrs[1]);
}

TEST_F(NetAdaptorLoopback, IbucRetransmissionResourcesAreReady) {
  if (net_->name == nullptr || strcmp(net_->name, "IBUC") != 0)
    GTEST_SKIP() << "Runs only in the build-selected IBUC suite";

  auto *send = static_cast<flagcxIbSendComm *>(sendComm_);
  auto *recv = static_cast<flagcxIbRecvComm *>(recvComm_);
  ASSERT_TRUE(send->retrans.enabled);
  ASSERT_TRUE(recv->retrans.enabled);
  EXPECT_TRUE(send->retransUsesRc);
  EXPECT_EQ(send->retransHdrMr, nullptr);
  EXPECT_EQ(recv->srqMgr.srq, nullptr);
  ASSERT_GT(send->base.ndevs, 0);
  ASSERT_EQ(send->base.ndevs, recv->base.ndevs);
  for (int i = 0; i < send->base.ndevs; ++i) {
    EXPECT_NE(send->devs[i].ctrlQp.qp, nullptr);
    EXPECT_NE(send->devs[i].ctrlQp.cq, nullptr);
    EXPECT_NE(send->devs[i].ctrlQp.ah, nullptr);
    EXPECT_NE(send->devs[i].retransQp.qp, nullptr);
    EXPECT_NE(send->devs[i].retransCq, nullptr);
    EXPECT_NE(send->devs[i].retransHdrMr, nullptr);
    EXPECT_NE(recv->devs[i].ctrlQp.qp, nullptr);
    EXPECT_NE(recv->devs[i].ctrlQp.cq, nullptr);
    EXPECT_NE(recv->devs[i].ctrlQp.ah, nullptr);
    EXPECT_NE(recv->devs[i].retransQp.qp, nullptr);
    EXPECT_NE(recv->devs[i].retransRecvMr, nullptr);
    EXPECT_EQ(recv->devs[i].retransRecvBufCount,
              FLAGCX_IBUC_RETRANS_RECV_DEPTH);
  }
}

TEST_F(NetAdaptorLoopback, IbFlushResourcesAreCreatedOnFirstUseAndDestroyed) {
  if (net_->name == nullptr ||
      (strcmp(net_->name, "IB") != 0 && strcmp(net_->name, "IBUC") != 0))
    GTEST_SKIP() << "Runs only for IBRC and IBUC";
  SKIP_IF_CALLBACK_NULL(net_, iflush);

  auto *recv = static_cast<flagcxIbRecvComm *>(recvComm_);
  ASSERT_EQ(recv->flushInit.state, FLAGCX_IB_LAZY_INIT_UNINITIALIZED);
  ASSERT_NE(recv->flushEnabled, 0);
  for (int i = 0; i < recv->base.ndevs; i++) {
    EXPECT_EQ(recv->devs[i].gpuFlush.qp.qp, nullptr);
    EXPECT_EQ(recv->devs[i].gpuFlush.hostMr, nullptr);
  }

  uint8_t target = 0x5a;
  void *targetMr = nullptr;
  ASSERT_REGISTER_MR(recvComm_, &target, sizeof(target), FLAGCX_PTR_HOST,
                     targetMr);
  void *data[1] = {&target};
  int sizes[1] = {sizeof(target)};
  void *mhandles[1] = {targetMr};
  void *request = nullptr;
  ASSERT_EQ(net_->iflush(recvComm_, 1, data, sizes, mhandles, &request),
            flagcxSuccess);
  ASSERT_NE(request, nullptr);
  ASSERT_EQ(waitRequest(net_, request), flagcxSuccess);

  EXPECT_EQ(recv->flushInit.state, FLAGCX_IB_LAZY_INIT_READY);
  for (int i = 0; i < recv->base.ndevs; i++) {
    EXPECT_NE(recv->devs[i].gpuFlush.qp.qp, nullptr);
    EXPECT_NE(recv->devs[i].gpuFlush.hostMr, nullptr);
  }
  EXPECT_DEREGISTER_MR(recvComm_, targetMr);

  // Close explicitly so the test covers destruction of resources that were
  // absent at connection establishment and materialized by the first flush.
  ASSERT_EQ(net_->closeRecv(recvComm_), flagcxSuccess);
  recvComm_ = nullptr;
}

ibv_qp *failedFlushQp = nullptr;
int flushDestroyFailuresRemaining = 0;
int flushDestroyCalls = 0;

int fakeDestroyFlushQp(ibv_qp *qp) {
  ++flushDestroyCalls;
  if (qp == failedFlushQp && flushDestroyFailuresRemaining > 0) {
    --flushDestroyFailuresRemaining;
    return EIO;
  }
  return 0;
}

class ScopedFlushDestroySymbol {
public:
  ScopedFlushDestroySymbol() : original_(ibvSymbols.ibv_internal_destroy_qp) {
    ibvSymbols.ibv_internal_destroy_qp = fakeDestroyFlushQp;
  }
  ~ScopedFlushDestroySymbol() {
    ibvSymbols.ibv_internal_destroy_qp = original_;
    failedFlushQp = nullptr;
  }

private:
  decltype(ibvSymbols.ibv_internal_destroy_qp) original_;
};
TEST(IbEngineFlushQuiesceTest, RetainsFailedQpForRetry) {
  ScopedFlushDestroySymbol symbols;
  auto comm = std::make_unique<flagcxIbRecvComm>();
  ibv_qp firstQp = {};
  ibv_qp secondQp = {};
  comm->base.ready = 1;
  comm->base.ndevs = 2;
  comm->devs[0].gpuFlush.qp.qp = &firstQp;
  comm->devs[1].gpuFlush.qp.qp = &secondQp;
  failedFlushQp = &secondQp;
  flushDestroyFailuresRemaining = 1;
  flushDestroyCalls = 0;

  EXPECT_EQ(flagcxIbEngineQuiesceRecvFlush(comm.get()), flagcxSystemError);
  EXPECT_EQ(comm->base.ready, 0);
  EXPECT_EQ(flagcxIbCommonGetCommError(&comm->base), flagcxRemoteError);
  EXPECT_EQ(comm->devs[0].gpuFlush.qp.qp, nullptr);
  EXPECT_EQ(comm->devs[1].gpuFlush.qp.qp, &secondQp);

  EXPECT_EQ(flagcxIbEngineQuiesceRecvFlush(comm.get()), flagcxSuccess);
  EXPECT_EQ(comm->devs[1].gpuFlush.qp.qp, nullptr);
  EXPECT_EQ(flushDestroyCalls, 3);
}

struct FakeIbrcHarness {
  decltype(ibvSymbols.ibv_internal_get_device_name) savedGetDevName;
  decltype(ibvSymbols.ibv_internal_alloc_pd) savedAllocPd;
  decltype(ibvSymbols.ibv_internal_dealloc_pd) savedDeallocPd;
  decltype(ibvSymbols.ibv_internal_create_cq) savedCreateCq;
  decltype(ibvSymbols.ibv_internal_destroy_cq) savedDestroyCq;
  decltype(ibvSymbols.ibv_internal_create_qp) savedCreateQp;
  decltype(ibvSymbols.ibv_internal_destroy_qp) savedDestroyQp;
  decltype(ibvSymbols.ibv_internal_modify_qp) savedModifyQp;
  decltype(ibvSymbols.ibv_internal_reg_mr) savedRegMr;
  decltype(ibvSymbols.ibv_internal_dereg_mr) savedDeregMr;
  decltype(ibvSymbols.ibv_internal_query_gid) savedQueryGid;
  decltype(ibvSymbols.ibv_internal_query_gid_ex) savedQueryGidEx;
  int savedNIbDevs;
  int savedNMergedIbDevs;
  int devBase = 0;
  int mergedDevIdx = 0;
  int numDevs = 0;
  bool ready = false;
  ibv_pd fakePd = {};
  ibv_cq fakeCq = {};
  ibv_context fakeCtx = {};
  std::vector<std::unique_ptr<ibv_qp>> qps;
  std::vector<std::unique_ptr<ibv_mr>> mrs;
  std::vector<enum ibv_mtu> recordedRtrMtus;
  uint32_t nextQpn = 100;
  uint32_t nextKey = 0x5000;

  static FakeIbrcHarness *&active() {
    static FakeIbrcHarness *instance = nullptr;
    return instance;
  }

  static const char *fakeGetDeviceName(struct ibv_device *) { return "mlx5_0"; }
  static struct ibv_pd *fakeAllocPd(struct ibv_context *) {
    return &active()->fakePd;
  }
  static int fakeDeallocPd(struct ibv_pd *) { return 0; }
  static struct ibv_cq *fakeCreateCq(struct ibv_context *, int, void *,
                                     struct ibv_comp_channel *, int) {
    return &active()->fakeCq;
  }
  static int fakeDestroyCq(struct ibv_cq *) { return 0; }
  static struct ibv_qp *fakeCreateQp(struct ibv_pd *,
                                     struct ibv_qp_init_attr *) {
    auto qp = std::make_unique<ibv_qp>();
    memset(qp.get(), 0, sizeof(*qp));
    qp->qp_num = active()->nextQpn++;
    ibv_qp *raw = qp.get();
    active()->qps.push_back(std::move(qp));
    return raw;
  }
  static int fakeDestroyQp(struct ibv_qp *) { return 0; }
  static int fakeModifyQp(struct ibv_qp *, struct ibv_qp_attr *attr,
                          int attrMask) {
    if (attrMask & IBV_QP_PATH_MTU)
      active()->recordedRtrMtus.push_back(attr->path_mtu);
    return 0;
  }
  static struct ibv_mr *fakeRegMr(struct ibv_pd *, void *, size_t, int) {
    auto mr = std::make_unique<ibv_mr>();
    memset(mr.get(), 0, sizeof(*mr));
    mr->lkey = active()->nextKey++;
    mr->rkey = active()->nextKey++;
    ibv_mr *raw = mr.get();
    active()->mrs.push_back(std::move(mr));
    return raw;
  }
  static int fakeDeregMr(struct ibv_mr *) { return 0; }
  static int fakeQueryGid(struct ibv_context *, uint8_t, int,
                          union ibv_gid *gid) {
    memset(gid, 0, sizeof(*gid));
    gid->raw[10] = 0xff;
    gid->raw[11] = 0xff;
    gid->raw[12] = 10;
    gid->raw[15] = 1;
    return 0;
  }
  static int fakeQueryGidEx(struct ibv_context *, uint32_t portNum,
                            uint32_t gidIndex, struct flagcxIbGidEntry *entry,
                            uint32_t, size_t) {
    memset(entry, 0, sizeof(*entry));
    entry->gid.raw[10] = 0xff;
    entry->gid.raw[11] = 0xff;
    entry->gid.raw[12] = 10;
    entry->gid.raw[15] = 1;
    entry->gidIndex = gidIndex;
    entry->portNum = portNum;
    entry->gidType = FLAGCX_IB_GID_TYPE_ROCE_V2;
    entry->ndevIfindex = 1;
    return 0;
  }

  FakeIbrcHarness(int localDevs, enum ibv_mtu mtu0, enum ibv_mtu mtu1)
      : savedGetDevName(ibvSymbols.ibv_internal_get_device_name),
        savedAllocPd(ibvSymbols.ibv_internal_alloc_pd),
        savedDeallocPd(ibvSymbols.ibv_internal_dealloc_pd),
        savedCreateCq(ibvSymbols.ibv_internal_create_cq),
        savedDestroyCq(ibvSymbols.ibv_internal_destroy_cq),
        savedCreateQp(ibvSymbols.ibv_internal_create_qp),
        savedDestroyQp(ibvSymbols.ibv_internal_destroy_qp),
        savedModifyQp(ibvSymbols.ibv_internal_modify_qp),
        savedRegMr(ibvSymbols.ibv_internal_reg_mr),
        savedDeregMr(ibvSymbols.ibv_internal_dereg_mr),
        savedQueryGid(ibvSymbols.ibv_internal_query_gid),
        savedQueryGidEx(ibvSymbols.ibv_internal_query_gid_ex),
        savedNIbDevs(flagcxNIbDevs), savedNMergedIbDevs(flagcxNMergedIbDevs),
        devBase(std::max(flagcxNIbDevs, 0)),
        mergedDevIdx(std::max(flagcxNMergedIbDevs, 0)), numDevs(localDevs) {
    if (devBase + localDevs > MAX_IB_DEVS || mergedDevIdx >= MAX_IB_VDEVS)
      return;
    ready = true;
    active() = this;
    // Patch only handshake verbs; leave async-event verbs untouched for any
    // background flagcxIbAsyncThreadMain threads spawned by earlier tests.
    ibvSymbols.ibv_internal_get_device_name = fakeGetDeviceName;
    ibvSymbols.ibv_internal_alloc_pd = fakeAllocPd;
    ibvSymbols.ibv_internal_dealloc_pd = fakeDeallocPd;
    ibvSymbols.ibv_internal_create_cq = fakeCreateCq;
    ibvSymbols.ibv_internal_destroy_cq = fakeDestroyCq;
    ibvSymbols.ibv_internal_create_qp = fakeCreateQp;
    ibvSymbols.ibv_internal_destroy_qp = fakeDestroyQp;
    ibvSymbols.ibv_internal_modify_qp = fakeModifyQp;
    ibvSymbols.ibv_internal_reg_mr = fakeRegMr;
    ibvSymbols.ibv_internal_dereg_mr = fakeDeregMr;
    ibvSymbols.ibv_internal_query_gid = fakeQueryGid;
    ibvSymbols.ibv_internal_query_gid_ex = fakeQueryGidEx;

    const int64_t envGid = flagcxParamIbGidIndex();
    const int gidTblLen =
        (envGid >= 0 && envGid < INT_MAX) ? static_cast<int>(envGid) + 1 : 1;
    flagcxNIbDevs = devBase + localDevs;
    flagcxNMergedIbDevs = mergedDevIdx + 1;
    for (int i = 0; i < localDevs; i++) {
      flagcxIbDev &dev = flagcxIbDevs[devBase + i];
      memset(&dev, 0, sizeof(dev));
      pthread_mutex_init(&dev.lock, nullptr);
      snprintf(dev.devName, sizeof(dev.devName), "mlx5_mock_%d", i);
      dev.context = &fakeCtx;
      dev.pd = &fakePd;
      dev.portNum = 1;
      dev.lid = static_cast<uint16_t>(10 + i);
      dev.portAttr.active_mtu = (i == 0 ? mtu0 : mtu1);
      dev.portAttr.link_layer = IBV_LINK_LAYER_INFINIBAND;
      dev.portAttr.gid_tbl_len = gidTblLen;
      dev.maxQpRdAtomic = 16;
    }
    flagcxIbMergedDev &merged = flagcxIbMergedDevs[mergedDevIdx];
    memset(&merged, 0, sizeof(merged));
    merged.ndevs = localDevs;
    for (int i = 0; i < localDevs; i++)
      merged.devs[i] = devBase + i;
    snprintf(merged.devName, sizeof(merged.devName), "mlx5_mock_merged");
  }

  ~FakeIbrcHarness() {
    flagcxIbEngineClearConnectionConfig();
    if (!ready)
      return;
    ibvSymbols.ibv_internal_get_device_name = savedGetDevName;
    ibvSymbols.ibv_internal_alloc_pd = savedAllocPd;
    ibvSymbols.ibv_internal_dealloc_pd = savedDeallocPd;
    ibvSymbols.ibv_internal_create_cq = savedCreateCq;
    ibvSymbols.ibv_internal_destroy_cq = savedDestroyCq;
    ibvSymbols.ibv_internal_create_qp = savedCreateQp;
    ibvSymbols.ibv_internal_destroy_qp = savedDestroyQp;
    ibvSymbols.ibv_internal_modify_qp = savedModifyQp;
    ibvSymbols.ibv_internal_reg_mr = savedRegMr;
    ibvSymbols.ibv_internal_dereg_mr = savedDeregMr;
    ibvSymbols.ibv_internal_query_gid = savedQueryGid;
    ibvSymbols.ibv_internal_query_gid_ex = savedQueryGidEx;
    for (int i = 0; i < numDevs; i++) {
      pthread_mutex_destroy(&flagcxIbDevs[devBase + i].lock);
      memset(&flagcxIbDevs[devBase + i], 0, sizeof(flagcxIbDevs[devBase + i]));
    }
    memset(&flagcxIbMergedDevs[mergedDevIdx], 0,
           sizeof(flagcxIbMergedDevs[mergedDevIdx]));
    flagcxNIbDevs = savedNIbDevs;
    flagcxNMergedIbDevs = savedNMergedIbDevs;
    active() = nullptr;
  }

  void runAcceptHandshake(const flagcxIbConnectionMetadata &peerMeta,
                          flagcxIbConnectionMetadata *replyMeta,
                          flagcxIbRecvComm *rComm) {
    struct ScopedFd {
      int fd = -1;
      ~ScopedFd() {
        if (fd >= 0)
          close(fd);
      }
    };
    int sv[2] = {-1, -1};
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);
    ScopedFd localSock{sv[0]};
    ScopedFd peerSock{sv[1]};
    ASSERT_EQ(fcntl(localSock.fd, F_SETFL, O_NONBLOCK), 0);

    struct ScopedStageBuf {
      void *&ptr;
      ~ScopedStageBuf() { free(ptr); }
    };
    flagcxIbListenComm lComm = {};
    lComm.dev = mergedDevIdx;
    memset(rComm, 0, sizeof(*rComm));
    rComm->base.sock.fd = localSock.fd;
    rComm->base.sock.state = flagcxSocketStateReady;
    lComm.stage.comm = rComm;
    lComm.stage.state = flagcxIbCommStateRecv;
    lComm.stage.buffer = calloc(1, sizeof(flagcxIbConnectionMetadata));
    ScopedStageBuf stageBufGuard{lComm.stage.buffer};
    ASSERT_NE(lComm.stage.buffer, nullptr);

    bool peerOk = false;
    std::thread peer([&]() {
      if (write(peerSock.fd, &peerMeta, sizeof(peerMeta)) !=
          static_cast<ssize_t>(sizeof(peerMeta)))
        return;
      size_t got = 0;
      while (got < sizeof(*replyMeta)) {
        ssize_t n = read(peerSock.fd, reinterpret_cast<char *>(replyMeta) + got,
                         sizeof(*replyMeta) - got);
        if (n <= 0)
          return;
        got += static_cast<size_t>(n);
      }
      int readyVal = 1;
      peerOk = write(peerSock.fd, &readyVal, sizeof(readyVal)) ==
               static_cast<ssize_t>(sizeof(readyVal));
    });

    void *recvComm = nullptr;
    flagcxResult_t acceptRes = flagcxSuccess;
    for (int iter = 0; iter < 2000 && recvComm == nullptr; ++iter) {
      acceptRes = flagcxNetIb.accept(&lComm, &recvComm);
      if (acceptRes != flagcxSuccess)
        break;
      if (recvComm == nullptr)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (acceptRes != flagcxSuccess || recvComm == nullptr)
      shutdown(localSock.fd, SHUT_RDWR);
    peer.join();
    ASSERT_EQ(acceptRes, flagcxSuccess);
    ASSERT_TRUE(peerOk);
    ASSERT_EQ(recvComm, rComm);
  }
};

TEST(IbrcConnectionMetadataTest, RtrQpHonorsEngineMtuCapAndRejectsInvalidMtu) {
  FakeIbrcHarness harness(1, IBV_MTU_4096, IBV_MTU_4096);
  if (!harness.ready)
    GTEST_SKIP() << "No spare IB device slot available for mock harness";
  const struct flagcxIbEngineConnectionConfig cfg = {
      FLAGCX_IB_ENGINE_CONFIG_INHERIT, FLAGCX_IB_ENGINE_CONFIG_INHERIT, 1024,
      FLAGCX_IB_ENGINE_CONFIG_INHERIT, FLAGCX_IB_ENGINE_CONFIG_INHERIT};
  ASSERT_EQ(flagcxIbEngineSetConnectionConfig(&cfg), flagcxSuccess);

  flagcxIbDev &localDev = flagcxIbDevs[harness.devBase];
  flagcxIbGidInfo gidInfo = {};
  flagcxIbDevInfo remoteInfo = {};
  remoteInfo.mtu = IBV_MTU_4096;
  remoteInfo.linkLayer = IBV_LINK_LAYER_INFINIBAND;
  remoteInfo.lid = 1;
  ibv_qp dummyQp = {};

  ASSERT_EQ(flagcxIbRtrQp(&dummyQp, &localDev, &gidInfo, 42, &remoteInfo),
            flagcxSuccess);
  ASSERT_EQ(harness.recordedRtrMtus.size(), 1u);
  EXPECT_EQ(harness.recordedRtrMtus[0], IBV_MTU_1024);

  int rawMtu = 0;
  memcpy(&remoteInfo.mtu, &rawMtu, sizeof(rawMtu));
  EXPECT_EQ(flagcxIbRtrQp(&dummyQp, &localDev, &gidInfo, 42, &remoteInfo),
            flagcxInvalidArgument);
  rawMtu = 99;
  memcpy(&remoteInfo.mtu, &rawMtu, sizeof(rawMtu));
  EXPECT_EQ(flagcxIbRtrQp(&dummyQp, &localDev, &gidInfo, 42, &remoteInfo),
            flagcxInvalidArgument);
  remoteInfo.mtu = IBV_MTU_4096;
  rawMtu = 0;
  memcpy(&localDev.portAttr.active_mtu, &rawMtu, sizeof(rawMtu));
  EXPECT_EQ(flagcxIbRtrQp(&dummyQp, &localDev, &gidInfo, 42, &remoteInfo),
            flagcxInvalidArgument);
  EXPECT_EQ(harness.recordedRtrMtus.size(), 1u);
}

TEST(IbrcConnectionMetadataTest,
     AcceptClampsBothLocalRtrQpAndReplyMetaUnderMtuCap) {
  FakeIbrcHarness harness(1, IBV_MTU_4096, IBV_MTU_4096);
  if (!harness.ready)
    GTEST_SKIP() << "No spare IB device slot available for mock harness";
  const struct flagcxIbEngineConnectionConfig cfg = {
      1, 0, 1024, FLAGCX_IB_ENGINE_CONFIG_INHERIT,
      FLAGCX_IB_ENGINE_CONFIG_INHERIT};
  ASSERT_EQ(flagcxIbEngineSetConnectionConfig(&cfg), flagcxSuccess);

  flagcxIbConnectionMetadata peerMeta = {};
  peerMeta.ndevs = 1;
  peerMeta.nqps = 1;
  peerMeta.splitDataOnQps = flagcxParamIbSplitDataOnQps() ? 1 : 0;
  peerMeta.devs[0].mtu = IBV_MTU_4096;
  peerMeta.devs[0].linkLayer = IBV_LINK_LAYER_INFINIBAND;
  peerMeta.devs[0].lid = 1;
  peerMeta.devs[0].fifoRkey = 0x11223344;
  peerMeta.qpInfo[0].qpn = 200;
  peerMeta.qpInfo[0].devIndex = 0;

  flagcxIbConnectionMetadata replyMeta = {};
  auto rComm = std::make_unique<flagcxIbRecvComm>();
  harness.runAcceptHandshake(peerMeta, &replyMeta, rComm.get());
  ASSERT_EQ(harness.recordedRtrMtus.size(), 1u);
  EXPECT_EQ(harness.recordedRtrMtus[0], IBV_MTU_1024);
  EXPECT_EQ(replyMeta.devs[0].mtu, IBV_MTU_1024);
}

TEST(IbrcConnectionMetadataTest,
     AcceptAsymmetricDeviceCountsPreservesValidPerPortMtuAndFifoRkey) {
  const int64_t qpsPerConn = flagcxParamIbQpsPerConn();
  if (qpsPerConn <= 0 || qpsPerConn > FLAGCX_IB_MAX_QPS / 2)
    GTEST_SKIP() << "Unsupported FLAGCX_IB_QPS_PER_CONNECTION for 2-dev test";
  FakeIbrcHarness harness(2, IBV_MTU_4096, IBV_MTU_2048);
  if (!harness.ready)
    GTEST_SKIP() << "No spare IB device slots available for mock harness";

  flagcxIbConnectionMetadata peerMeta = {};
  peerMeta.ndevs = 1;
  peerMeta.nqps = static_cast<int>(2 * qpsPerConn);
  peerMeta.splitDataOnQps = flagcxParamIbSplitDataOnQps() ? 1 : 0;
  peerMeta.devs[0].mtu = IBV_MTU_4096;
  peerMeta.devs[0].linkLayer = IBV_LINK_LAYER_INFINIBAND;
  peerMeta.devs[0].lid = 1;
  peerMeta.devs[0].fifoRkey = 0x12345678;
  for (int q = 0; q < peerMeta.nqps; q++) {
    peerMeta.qpInfo[q].qpn = static_cast<uint32_t>(300 + q);
    peerMeta.qpInfo[q].devIndex = 0;
  }

  flagcxIbConnectionMetadata replyMeta = {};
  auto rComm = std::make_unique<flagcxIbRecvComm>();
  harness.runAcceptHandshake(peerMeta, &replyMeta, rComm.get());
  EXPECT_EQ(replyMeta.devs[0].mtu, IBV_MTU_4096);
  EXPECT_EQ(replyMeta.devs[1].mtu, IBV_MTU_2048);
  EXPECT_EQ(rComm->devs[0].fifoRkey, 0x12345678u);
  EXPECT_EQ(rComm->devs[1].fifoRkey, 0x12345678u);
}

TEST(IbrcConnectionMetadataTest,
     AcceptAndConnectRejectOutOfBoundsRemoteMetadata) {
  FakeIbrcHarness harness(1, IBV_MTU_4096, IBV_MTU_4096);
  if (!harness.ready)
    GTEST_SKIP() << "No spare IB device slot available for mock harness";
  const struct flagcxIbEngineConnectionConfig cfg = {
      1, 0, FLAGCX_IB_ENGINE_CONFIG_INHERIT, FLAGCX_IB_ENGINE_CONFIG_INHERIT,
      FLAGCX_IB_ENGINE_CONFIG_INHERIT};
  ASSERT_EQ(flagcxIbEngineSetConnectionConfig(&cfg), flagcxSuccess);

  struct BadCase {
    int ndevs;
    int qpDevIndex;
    int rawMtu0;
    int rawMtu1;
  };
  const int kMtu4096 = static_cast<int>(IBV_MTU_4096);
  const BadCase cases[] = {
      {0, 0, kMtu4096, kMtu4096},
      {FLAGCX_IB_MAX_DEVS_PER_NIC + 1, 0, kMtu4096, kMtu4096},
      {1, -1, kMtu4096, kMtu4096},
      {1, 1, kMtu4096, kMtu4096},
      {1, 0, 0, kMtu4096},
      {1, 0, 99, kMtu4096},
      {2, 0, kMtu4096, 0},
  };

  for (const auto &bad : cases) {
    flagcxIbConnectionMetadata peerMeta = {};
    peerMeta.ndevs = bad.ndevs;
    peerMeta.nqps = 1;
    peerMeta.splitDataOnQps = flagcxParamIbSplitDataOnQps() ? 1 : 0;
    memcpy(&peerMeta.devs[0].mtu, &bad.rawMtu0, sizeof(bad.rawMtu0));
    memcpy(&peerMeta.devs[1].mtu, &bad.rawMtu1, sizeof(bad.rawMtu1));
    peerMeta.devs[0].linkLayer = IBV_LINK_LAYER_INFINIBAND;
    peerMeta.devs[1].linkLayer = IBV_LINK_LAYER_INFINIBAND;
    peerMeta.qpInfo[0].qpn = 400;
    peerMeta.qpInfo[0].devIndex = bad.qpDevIndex;

    auto sendBadMeta = [&](int *sv) -> bool {
      if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0)
        return false;
      if (fcntl(sv[0], F_SETFL, O_NONBLOCK) != 0)
        return false;
      return write(sv[1], &peerMeta, sizeof(peerMeta)) ==
             static_cast<ssize_t>(sizeof(peerMeta));
    };

    int sv[2] = {-1, -1};
    ASSERT_TRUE(sendBadMeta(sv));
    flagcxIbListenComm lComm = {};
    lComm.dev = harness.mergedDevIdx;
    auto rComm = std::make_unique<flagcxIbRecvComm>();
    memset(rComm.get(), 0, sizeof(*rComm));
    rComm->base.sock.fd = sv[0];
    rComm->base.sock.state = flagcxSocketStateReady;
    lComm.stage.comm = rComm.get();
    lComm.stage.state = flagcxIbCommStateRecv;
    lComm.stage.buffer = calloc(1, sizeof(flagcxIbConnectionMetadata));
    void *outComm = nullptr;
    EXPECT_EQ(flagcxNetIb.accept(&lComm, &outComm), flagcxInvalidUsage);
    EXPECT_EQ(outComm, nullptr);
    free(lComm.stage.buffer);
    close(sv[0]);
    close(sv[1]);

    ASSERT_TRUE(sendBadMeta(sv));
    flagcxIbHandle handle = {};
    auto sComm = std::make_unique<flagcxIbSendComm>();
    memset(sComm.get(), 0, sizeof(*sComm));
    sComm->base.ndevs = 1;
    sComm->base.nqps = 1;
    sComm->base.sock.fd = sv[0];
    sComm->base.sock.state = flagcxSocketStateReady;
    handle.stage.comm = sComm.get();
    handle.stage.state = flagcxIbCommStateConnecting;
    handle.stage.buffer = calloc(1, sizeof(flagcxIbConnectionMetadata));
    EXPECT_EQ(flagcxNetIb.connect(harness.mergedDevIdx, &handle, &outComm),
              flagcxInvalidUsage);
    EXPECT_EQ(outComm, nullptr);
    free(handle.stage.buffer);
    close(sv[0]);
    close(sv[1]);
  }
}

TEST_F(NetAdaptorLoopback, IbucGpuSendRecvAndFlush) {
  if (net_->name == nullptr || strcmp(net_->name, "IBUC") != 0)
    GTEST_SKIP() << "Runs only in the build-selected IBUC suite";

  ASSERT_NE(deviceAdaptor, nullptr);
  ASSERT_NE(deviceAdaptor->setDevice, nullptr);
  ASSERT_NE(deviceAdaptor->deviceMalloc, nullptr);
  ASSERT_NE(deviceAdaptor->deviceFree, nullptr);
  ASSERT_NE(deviceAdaptor->deviceMemcpy, nullptr);
  ASSERT_NE(net_->getProperties, nullptr);
  flagcxNetProperties_t properties = {};
  ASSERT_EQ(net_->getProperties(netDev_, &properties), flagcxSuccess);
  ASSERT_NE(properties.ptrSupport & FLAGCX_PTR_CUDA, 0)
      << "IBUC collective data path requires GPU MR support";

  ASSERT_EQ(deviceAdaptor->setDevice(gpuDev_), flagcxSuccess);
  ASSERT_EQ(deviceAdaptor->deviceMalloc(&deviceBuffer_, kBufferSize,
                                        flagcxMemDevice, nullptr),
            flagcxSuccess);
  ASSERT_EQ(deviceAdaptor->deviceMalloc(&secondDeviceBuffer_, kBufferSize,
                                        flagcxMemDevice, nullptr),
            flagcxSuccess);

  std::vector<uint8_t> expected(kBufferSize);
  std::vector<uint8_t> actual(kBufferSize, 0);
  for (size_t i = 0; i < expected.size(); ++i)
    expected[i] = static_cast<uint8_t>((i * 17 + 3) & 0xff);
  ASSERT_EQ(deviceAdaptor->deviceMemcpy(
                deviceBuffer_, expected.data(), expected.size(),
                flagcxMemcpyHostToDevice, nullptr, nullptr),
            flagcxSuccess);

  void *sourceMr = nullptr;
  void *destinationMr = nullptr;
  ASSERT_REGISTER_MR(sendComm_, deviceBuffer_, kBufferSize, FLAGCX_PTR_CUDA,
                     sourceMr);
  ASSERT_REGISTER_MR(recvComm_, secondDeviceBuffer_, kBufferSize,
                     FLAGCX_PTR_CUDA, destinationMr);

  constexpr size_t kOffset = 128;
  constexpr size_t kTransferSize = kBufferSize - 2 * kOffset;
  void *recvData[1] = {static_cast<char *>(secondDeviceBuffer_) + kOffset};
  size_t recvSizes[1] = {kTransferSize};
  int flushSizes[1] = {static_cast<int>(kTransferSize)};
  int tags[1] = {17};
  void *recvMrs[1] = {destinationMr};
  void *recvRequest = nullptr;
  ASSERT_EQ(net_->irecv(recvComm_, 1, recvData, recvSizes, tags, recvMrs,
                        nullptr, &recvRequest),
            flagcxSuccess);
  ASSERT_NE(recvRequest, nullptr);

  void *sendRequest = nullptr;
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (sendRequest == nullptr &&
         std::chrono::steady_clock::now() < deadline) {
    ASSERT_EQ(
        net_->isend(sendComm_, static_cast<char *>(deviceBuffer_) + kOffset,
                    kTransferSize, tags[0], sourceMr, nullptr, &sendRequest),
        flagcxSuccess);
    if (sendRequest == nullptr)
      std::this_thread::yield();
  }
  ASSERT_NE(sendRequest, nullptr);
  void *requests[2] = {sendRequest, recvRequest};
  ASSERT_EQ(waitRequests(net_, 2, requests), flagcxSuccess);

  void *flushRequest = nullptr;
  ASSERT_EQ(
      net_->iflush(recvComm_, 1, recvData, flushSizes, recvMrs, &flushRequest),
      flagcxSuccess);
  if (flushRequest != nullptr) {
    ASSERT_EQ(waitRequest(net_, flushRequest), flagcxSuccess);
  }

  ASSERT_EQ(deviceAdaptor->deviceMemcpy(actual.data(), secondDeviceBuffer_,
                                        actual.size(), flagcxMemcpyDeviceToHost,
                                        nullptr, nullptr),
            flagcxSuccess);
  EXPECT_TRUE(std::equal(expected.begin() + kOffset,
                         expected.begin() + kOffset + kTransferSize,
                         actual.begin() + kOffset));

  EXPECT_DEREGISTER_MR(sendComm_, sourceMr);
  EXPECT_DEREGISTER_MR(recvComm_, destinationMr);
}

TEST_F(NetAdaptorLoopback, GpuIput) {
  REQUIRE_GPU_ONE_SIDED();
  SKIP_IF_CALLBACK_NULL(net_, iput);

  std::vector<uint8_t> source(kBufferSize);
  std::vector<uint8_t> expected(kBufferSize, 0x2a);
  std::vector<uint8_t> actual(kBufferSize);
  for (size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<uint8_t>((i * 17 + 3) & 0xff);

  GpuTestWindow sourceGpu(net_, sendComm_);
  GpuTestWindow remoteGpu(net_, recvComm_);
  ASSERT_EQ(sourceGpu.init(kBufferSize, kLocalRank), flagcxSuccess);
  ASSERT_EQ(remoteGpu.init(kBufferSize, kRemoteRank), flagcxSuccess);
  ASSERT_EQ(sourceGpu.copyFromHost(source), flagcxSuccess);
  ASSERT_EQ(remoteGpu.copyFromHost(expected), flagcxSuccess);

  constexpr uint64_t sourceOffset = 256;
  constexpr uint64_t remoteOffset = 1536;
  constexpr size_t bytes = 768;
  void *request = nullptr;
  ASSERT_EQ(net_->iput(sendComm_, sourceOffset, remoteOffset, bytes, kLocalRank,
                       kRemoteRank, sourceGpu.opaque(), remoteGpu.opaque(),
                       &request),
            flagcxSuccess);
  ASSERT_NE(request, nullptr);
  ASSERT_EQ(waitRequest(net_, request), flagcxSuccess);
  ASSERT_EQ(remoteGpu.copyToHost(actual), flagcxSuccess);
  std::copy_n(source.begin() + sourceOffset, bytes,
              expected.begin() + remoteOffset);
  expectGpuBytesEqual(actual, expected);
}

TEST_F(NetAdaptorLoopback, GpuIget) {
  REQUIRE_GPU_ONE_SIDED();
  SKIP_IF_CALLBACK_NULL(net_, iget);

  std::vector<uint8_t> remote(kBufferSize);
  std::vector<uint8_t> expected(kBufferSize, 0x54);
  std::vector<uint8_t> actual(kBufferSize);
  for (size_t i = 0; i < remote.size(); ++i)
    remote[i] = static_cast<uint8_t>((i * 29 + 7) & 0xff);

  GpuTestWindow remoteGpu(net_, recvComm_);
  GpuTestWindow destinationGpu(net_, sendComm_);
  ASSERT_EQ(remoteGpu.init(kBufferSize, kRemoteRank), flagcxSuccess);
  ASSERT_EQ(destinationGpu.init(kBufferSize, kLocalRank), flagcxSuccess);
  ASSERT_EQ(remoteGpu.copyFromHost(remote), flagcxSuccess);
  ASSERT_EQ(destinationGpu.copyFromHost(expected), flagcxSuccess);

  constexpr uint64_t remoteOffset = 640;
  constexpr uint64_t destinationOffset = 2048;
  constexpr size_t bytes = 896;
  void *request = nullptr;
  ASSERT_EQ(net_->iget(sendComm_, remoteOffset, destinationOffset, bytes,
                       kRemoteRank, kLocalRank, remoteGpu.opaque(),
                       destinationGpu.opaque(), &request),
            flagcxSuccess);
  ASSERT_NE(request, nullptr);
  ASSERT_EQ(waitRequest(net_, request), flagcxSuccess);
  ASSERT_EQ(destinationGpu.copyToHost(actual), flagcxSuccess);
  std::copy_n(remote.begin() + remoteOffset, bytes,
              expected.begin() + destinationOffset);
  expectGpuBytesEqual(actual, expected);
}

TEST_F(NetAdaptorLoopback, GdrGpuIputAndIget) {
  REQUIRE_GPU_ONE_SIDED();
  SKIP_IF_CALLBACK_NULL(net_, iput);
  SKIP_IF_CALLBACK_NULL(net_, iget);
  if (deviceAdaptor->gdrMemAlloc == nullptr ||
      deviceAdaptor->gdrMemFree == nullptr)
    GTEST_SKIP() << "Selected device adaptor lacks GDR allocation";

  std::vector<uint8_t> source(kBufferSize);
  std::vector<uint8_t> expectedRemote(kBufferSize, 0x2a);
  std::vector<uint8_t> expectedDestination(kBufferSize, 0x54);
  std::vector<uint8_t> actual(kBufferSize);
  for (size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<uint8_t>((i * 17 + 3) & 0xff);

  GpuTestWindow sourceGpu(net_, sendComm_, GpuAllocation::Gdr);
  GpuTestWindow remoteGpu(net_, recvComm_, GpuAllocation::Gdr);
  GpuTestWindow destinationGpu(net_, sendComm_, GpuAllocation::Gdr);
  ASSERT_EQ(sourceGpu.init(kBufferSize, kLocalRank), flagcxSuccess);
  ASSERT_EQ(remoteGpu.init(kBufferSize, kRemoteRank), flagcxSuccess);
  ASSERT_EQ(destinationGpu.init(kBufferSize, kLocalRank), flagcxSuccess);
  ASSERT_EQ(sourceGpu.copyFromHost(source), flagcxSuccess);
  ASSERT_EQ(remoteGpu.copyFromHost(expectedRemote), flagcxSuccess);
  ASSERT_EQ(destinationGpu.copyFromHost(expectedDestination), flagcxSuccess);

  constexpr uint64_t sourceOffset = 256;
  constexpr uint64_t remoteOffset = 1536;
  constexpr uint64_t destinationOffset = 2048;
  constexpr size_t bytes = 768;
  void *request = nullptr;
  ASSERT_EQ(net_->iput(sendComm_, sourceOffset, remoteOffset, bytes, kLocalRank,
                       kRemoteRank, sourceGpu.opaque(), remoteGpu.opaque(),
                       &request),
            flagcxSuccess);
  ASSERT_NE(request, nullptr);
  ASSERT_EQ(waitRequest(net_, request), flagcxSuccess);
  ASSERT_EQ(remoteGpu.copyToHost(actual), flagcxSuccess);
  std::copy_n(source.begin() + sourceOffset, bytes,
              expectedRemote.begin() + remoteOffset);
  expectGpuBytesEqual(actual, expectedRemote);

  request = nullptr;
  ASSERT_EQ(net_->iget(sendComm_, remoteOffset, destinationOffset, bytes,
                       kRemoteRank, kLocalRank, remoteGpu.opaque(),
                       destinationGpu.opaque(), &request),
            flagcxSuccess);
  ASSERT_NE(request, nullptr);
  ASSERT_EQ(waitRequest(net_, request), flagcxSuccess);
  ASSERT_EQ(destinationGpu.copyToHost(actual), flagcxSuccess);
  std::copy_n(expectedRemote.begin() + remoteOffset, bytes,
              expectedDestination.begin() + destinationOffset);
  expectGpuBytesEqual(actual, expectedDestination);
}

TEST_F(NetAdaptorLoopback, GpuBatchPutAndGet) {
  REQUIRE_GPU_ONE_SIDED();
  SKIP_IF_CALLBACK_NULL(net_, iputBatch);
  SKIP_IF_CALLBACK_NULL(net_, testBatch);
  SKIP_IF_CALLBACK_NULL(net_, igetBatch);

  std::vector<uint8_t> source(kBufferSize);
  std::vector<uint8_t> expectedRemote(kBufferSize, 0x31);
  std::vector<uint8_t> expectedDestination(kBufferSize, 0x72);
  std::vector<uint8_t> actual(kBufferSize);
  for (size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<uint8_t>((i * 13 + (i / 1024) * 53 + 11) & 0xff);

  GpuTestWindow sourceGpu(net_, sendComm_);
  GpuTestWindow remoteGpu(net_, recvComm_);
  GpuTestWindow destinationGpu(net_, sendComm_);
  ASSERT_EQ(sourceGpu.init(kBufferSize, kLocalRank), flagcxSuccess);
  ASSERT_EQ(remoteGpu.init(kBufferSize, kRemoteRank), flagcxSuccess);
  ASSERT_EQ(destinationGpu.init(kBufferSize, kLocalRank), flagcxSuccess);
  ASSERT_EQ(sourceGpu.copyFromHost(source), flagcxSuccess);
  ASSERT_EQ(remoteGpu.copyFromHost(expectedRemote), flagcxSuccess);
  ASSERT_EQ(destinationGpu.copyFromHost(expectedDestination), flagcxSuccess);

  constexpr int count = 3;
  const uint64_t sourceOffsets[count] = {128, 1152, 2176};
  const uint64_t remoteOffsets[count] = {256, 1280, 2304};
  const uint64_t destinationOffsets[count] = {384, 1408, 2432};
  const size_t sizes[count] = {512, 512, 512};
  void *requests[count] = {};
  int posted = -1;
  const flagcxResult_t postResult = net_->iputBatch(
      sendComm_, count, sourceOffsets, remoteOffsets, sizes, kLocalRank,
      kRemoteRank, sourceGpu.opaque(), remoteGpu.opaque(), requests, &posted);
  if (postResult != flagcxSuccess || posted != count) {
    // A batch may accept a prefix even when the final return is an error.
    // Keep every GPU MR alive until those accepted requests finish.
    for (int i = 0; i < std::min(posted, count); ++i) {
      if (requests[i] != nullptr) {
        EXPECT_EQ(waitRequest(net_, requests[i]), flagcxSuccess);
      }
    }
  }
  ASSERT_EQ(postResult, flagcxSuccess);
  ASSERT_EQ(posted, count);
  for (void *request : requests)
    ASSERT_NE(request, nullptr);

  int doneFlags[count] = {};
  int doneCount = 0;
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (doneCount != count && std::chrono::steady_clock::now() < deadline) {
    ASSERT_EQ(net_->testBatch(requests, count, doneFlags, &doneCount),
              flagcxSuccess);
    if (doneCount != count)
      std::this_thread::yield();
  }
  ASSERT_EQ(doneCount, count);
  for (int i = 0; i < count; ++i) {
    EXPECT_NE(doneFlags[i], 0);
    std::copy_n(source.begin() + sourceOffsets[i], sizes[i],
                expectedRemote.begin() + remoteOffsets[i]);
  }
  ASSERT_EQ(remoteGpu.copyToHost(actual), flagcxSuccess);
  expectGpuBytesEqual(actual, expectedRemote);

  void *readRequest = nullptr;
  ASSERT_EQ(net_->igetBatch(sendComm_, count, remoteOffsets, destinationOffsets,
                            sizes, kRemoteRank, kLocalRank, remoteGpu.opaque(),
                            destinationGpu.opaque(), &readRequest),
            flagcxSuccess);
  ASSERT_NE(readRequest, nullptr);
  ASSERT_EQ(waitRequest(net_, readRequest), flagcxSuccess);
  for (int i = 0; i < count; ++i)
    std::copy_n(expectedRemote.begin() + remoteOffsets[i], sizes[i],
                expectedDestination.begin() + destinationOffsets[i]);
  ASSERT_EQ(destinationGpu.copyToHost(actual), flagcxSuccess);
  expectGpuBytesEqual(actual, expectedDestination);
}

TEST_F(NetAdaptorLoopback, GpuBounds) {
  REQUIRE_GPU_ONE_SIDED();
  SKIP_IF_CALLBACK_NULL(net_, iput);
  SKIP_IF_CALLBACK_NULL(net_, iget);

  GpuTestWindow sourceGpu(net_, sendComm_);
  GpuTestWindow remoteGpu(net_, recvComm_);
  GpuTestWindow destinationGpu(net_, sendComm_);
  ASSERT_EQ(sourceGpu.init(kBufferSize, kLocalRank), flagcxSuccess);
  ASSERT_EQ(remoteGpu.init(kBufferSize, kRemoteRank), flagcxSuccess);
  ASSERT_EQ(destinationGpu.init(kBufferSize, kLocalRank), flagcxSuccess);

  constexpr uint64_t beyondEnd = kBufferSize - 256;
  constexpr size_t bytes = 512;
  void *request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net_->iput(sendComm_, beyondEnd, 128, bytes, kLocalRank,
                       kRemoteRank, sourceGpu.opaque(), remoteGpu.opaque(),
                       &request),
            flagcxInvalidArgument);
  EXPECT_EQ(request, nullptr);

  request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net_->iput(sendComm_, 128, beyondEnd, bytes, kLocalRank,
                       kRemoteRank, sourceGpu.opaque(), remoteGpu.opaque(),
                       &request),
            flagcxInvalidArgument);
  EXPECT_EQ(request, nullptr);

  request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net_->iget(sendComm_, beyondEnd, 128, bytes, kRemoteRank,
                       kLocalRank, remoteGpu.opaque(), destinationGpu.opaque(),
                       &request),
            flagcxInvalidArgument);
  EXPECT_EQ(request, nullptr);

  request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net_->iget(sendComm_, 128, beyondEnd, bytes, kRemoteRank,
                       kLocalRank, remoteGpu.opaque(), destinationGpu.opaque(),
                       &request),
            flagcxInvalidArgument);
  EXPECT_EQ(request, nullptr);
}

TEST_F(NetAdaptorLoopback, IputIgetAndPerRankBounds) {
  SKIP_IF_CALLBACK_NULL(net_, getMrInfo);
  SKIP_IF_CALLBACK_NULL(net_, iput);
  SKIP_IF_CALLBACK_NULL(net_, iget);
  SKIP_IF_CALLBACK_NULL(net_, test);
  std::vector<uint8_t> source(1024);
  std::vector<uint8_t> remote(4096, 0);
  std::vector<uint8_t> destination(2048, 0);
  for (size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<uint8_t>(i);

  void *sourceMr = nullptr;
  void *remoteMr = nullptr;
  void *destinationMr = nullptr;
  ASSERT_REGISTER_MR(sendComm_, source.data(), source.size(), FLAGCX_PTR_HOST,
                     sourceMr);
  ASSERT_REGISTER_MR(recvComm_, remote.data(), remote.size(), FLAGCX_PTR_HOST,
                     remoteMr);
  ASSERT_REGISTER_MR(sendComm_, destination.data(), destination.size(),
                     FLAGCX_PTR_HOST, destinationMr);
  TestWindow sourceWindow, remoteWindow, destinationWindow;
  ASSERT_EQ(sourceWindow.init(net_, source.data(), source.size(), kLocalRank,
                              sourceMr),
            flagcxSuccess);
  ASSERT_EQ(remoteWindow.init(net_, remote.data(), remote.size(), kRemoteRank,
                              remoteMr),
            flagcxSuccess);
  ASSERT_EQ(destinationWindow.init(net_, destination.data(), destination.size(),
                                   kLocalRank, destinationMr),
            flagcxSuccess);

  void *request = nullptr;
  ASSERT_EQ(net_->iput(sendComm_, 512, 3500, 512, kLocalRank, kRemoteRank,
                       sourceWindow.opaque(), remoteWindow.opaque(), &request),
            flagcxSuccess);
  ASSERT_EQ(waitRequest(net_, request), flagcxSuccess);
  EXPECT_EQ(memcmp(source.data() + 512, remote.data() + 3500, 512), 0);

  request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net_->iput(sendComm_, 800, 0, 512, kLocalRank, kRemoteRank,
                       sourceWindow.opaque(), remoteWindow.opaque(), &request),
            flagcxInvalidArgument);
  EXPECT_EQ(request, nullptr);
  request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net_->iput(sendComm_, 0, 3800, 512, kLocalRank, kRemoteRank,
                       sourceWindow.opaque(), remoteWindow.opaque(), &request),
            flagcxInvalidArgument);
  EXPECT_EQ(request, nullptr);
  request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net_->iput(sendComm_, 0, 0, 1, 2, kRemoteRank,
                       sourceWindow.opaque(), remoteWindow.opaque(), &request),
            flagcxInvalidArgument);
  EXPECT_EQ(request, nullptr);

  request = nullptr;
  ASSERT_EQ(net_->iput(sendComm_, source.size(), remote.size(), 0, kLocalRank,
                       kRemoteRank, sourceWindow.opaque(),
                       remoteWindow.opaque(), &request),
            flagcxSuccess);
  ASSERT_NE(request, nullptr);
  ASSERT_EQ(waitRequest(net_, request), flagcxSuccess);

  request = nullptr;
  ASSERT_EQ(net_->iget(sendComm_, 3500, 1000, 512, kRemoteRank, kLocalRank,
                       remoteWindow.opaque(), destinationWindow.opaque(),
                       &request),
            flagcxSuccess);
  ASSERT_EQ(waitRequest(net_, request), flagcxSuccess);
  EXPECT_EQ(memcmp(remote.data() + 3500, destination.data() + 1000, 512), 0);
  request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net_->iget(sendComm_, 3800, 0, 512, kRemoteRank, kLocalRank,
                       remoteWindow.opaque(), destinationWindow.opaque(),
                       &request),
            flagcxInvalidArgument);
  EXPECT_EQ(request, nullptr);
  request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net_->iget(sendComm_, 0, 1800, 512, kRemoteRank, kLocalRank,
                       remoteWindow.opaque(), destinationWindow.opaque(),
                       &request),
            flagcxInvalidArgument);
  EXPECT_EQ(request, nullptr);

  EXPECT_DEREGISTER_MR(sendComm_, sourceMr);
  EXPECT_DEREGISTER_MR(recvComm_, remoteMr);
  EXPECT_DEREGISTER_MR(sendComm_, destinationMr);
}

TEST_F(NetAdaptorLoopback, RequestPoolBackpressureAndRecovery) {
  SKIP_IF_CALLBACK_NULL(net_, getMrInfo);
  SKIP_IF_CALLBACK_NULL(net_, iput);
  SKIP_IF_CALLBACK_NULL(net_, iputBatch);
  SKIP_IF_CALLBACK_NULL(net_, test);
  std::vector<uint8_t> source(1, 0x6d);
  std::vector<uint8_t> remote(1, 0);
  void *sourceMr = nullptr;
  void *remoteMr = nullptr;
  ASSERT_REGISTER_MR(sendComm_, source.data(), source.size(), FLAGCX_PTR_HOST,
                     sourceMr);
  ASSERT_REGISTER_MR(recvComm_, remote.data(), remote.size(), FLAGCX_PTR_HOST,
                     remoteMr);
  TestWindow sourceWindow, remoteWindow;
  ASSERT_EQ(sourceWindow.init(net_, source.data(), source.size(), kLocalRank,
                              sourceMr),
            flagcxSuccess);
  ASSERT_EQ(remoteWindow.init(net_, remote.data(), remote.size(), kRemoteRank,
                              remoteMr),
            flagcxSuccess);

  std::vector<void *> pending(kRequestPoolSize, nullptr);
  for (void *&request : pending) {
    ASSERT_EQ(net_->iput(sendComm_, 0, 0, 1, kLocalRank, kRemoteRank,
                         sourceWindow.opaque(), remoteWindow.opaque(),
                         &request),
              flagcxSuccess);
    ASSERT_NE(request, nullptr);
  }
  const bool isIbrc = net_->name && strcmp(net_->name, "IB") == 0;
  if (isIbrc) {
    ASSERT_NE(net_->iget, nullptr);
    void *blocked = source.data();
    EXPECT_EQ(net_->iput(sendComm_, 0, 0, 1, kLocalRank, kRemoteRank,
                         sourceWindow.opaque(), remoteWindow.opaque(),
                         &blocked),
              flagcxInProgress);
    EXPECT_EQ(blocked, nullptr);
    blocked = source.data();
    EXPECT_EQ(net_->iget(sendComm_, 0, 0, 1, kRemoteRank, kLocalRank,
                         remoteWindow.opaque(), sourceWindow.opaque(),
                         &blocked),
              flagcxInProgress);
    EXPECT_EQ(blocked, nullptr);
  }
  const uint64_t offsets[1] = {0};
  const size_t sizes[1] = {1};
  void *batchRequests[1] = {reinterpret_cast<void *>(1)};
  int posted = -1;
  EXPECT_EQ(net_->iputBatch(sendComm_, 1, offsets, offsets, sizes, kLocalRank,
                            kRemoteRank, sourceWindow.opaque(),
                            remoteWindow.opaque(), batchRequests, &posted),
            flagcxInProgress);
  EXPECT_EQ(posted, 0);
  EXPECT_EQ(batchRequests[0], nullptr);
  ASSERT_EQ(waitRequest(net_, pending[0]), flagcxSuccess);
  pending[0] = nullptr;

  if (net_->name != nullptr && strcmp(net_->name, "BAREX") == 0) {
    const uint64_t partialOffsets[2] = {0, 0};
    const size_t partialSizes[2] = {1, 1};
    void *partialRequests[2] = {};
    posted = -1;
    EXPECT_EQ(net_->iputBatch(sendComm_, 2, partialOffsets, partialOffsets,
                              partialSizes, kLocalRank, kRemoteRank,
                              sourceWindow.opaque(), remoteWindow.opaque(),
                              partialRequests, &posted),
              flagcxInProgress);
    EXPECT_EQ(posted, 1);
    ASSERT_NE(partialRequests[0], nullptr);
    EXPECT_EQ(partialRequests[1], nullptr);
    ASSERT_EQ(waitRequest(net_, partialRequests[0]), flagcxSuccess);
  }
  for (void *request : pending) {
    if (request != nullptr) {
      ASSERT_EQ(waitRequest(net_, request), flagcxSuccess);
    }
  }

  void *request = nullptr;
  ASSERT_EQ(net_->iput(sendComm_, 0, 0, 1, kLocalRank, kRemoteRank,
                       sourceWindow.opaque(), remoteWindow.opaque(), &request),
            flagcxSuccess);
  ASSERT_EQ(waitRequest(net_, request), flagcxSuccess);
  EXPECT_EQ(remote[0], source[0]);
  if (isIbrc) {
    source[0] = 0;
    request = nullptr;
    ASSERT_EQ(net_->iget(sendComm_, 0, 0, 1, kRemoteRank, kLocalRank,
                         remoteWindow.opaque(), sourceWindow.opaque(),
                         &request),
              flagcxSuccess);
    ASSERT_NE(request, nullptr);
    ASSERT_EQ(waitRequest(net_, request), flagcxSuccess);
    EXPECT_EQ(source[0], 0x6d);
  }
  EXPECT_DEREGISTER_MR(sendComm_, sourceMr);
  EXPECT_DEREGISTER_MR(recvComm_, remoteMr);
}

TEST_F(NetAdaptorLoopback, OneSidedRequestsStayOnOrderedQp) {
  SKIP_IF_CALLBACK_NULL(net_, getMrInfo);
  SKIP_IF_CALLBACK_NULL(net_, iput);
  SKIP_IF_CALLBACK_NULL(net_, test);
  if (net_->name == nullptr || strcmp(net_->name, "IB") != 0)
    GTEST_SKIP() << "QP selection introspection is specific to IBRC";
  auto *sendComm = static_cast<flagcxIbSendComm *>(sendComm_);
  if (sendComm->base.nqps < 2)
    GTEST_SKIP()
        << "Set FLAGCX_IB_QPS_PER_CONNECTION=2 to verify stable QP use";

  std::vector<uint8_t> source(2, 0);
  std::vector<uint8_t> remote(2, 0);
  source[0] = 0x35;
  source[1] = 0x7a;
  void *sourceMr = nullptr;
  void *remoteMr = nullptr;
  ASSERT_REGISTER_MR(sendComm_, source.data(), source.size(), FLAGCX_PTR_HOST,
                     sourceMr);
  ASSERT_REGISTER_MR(recvComm_, remote.data(), remote.size(), FLAGCX_PTR_HOST,
                     remoteMr);
  TestWindow sourceWindow, remoteWindow;
  ASSERT_EQ(sourceWindow.init(net_, source.data(), source.size(), kLocalRank,
                              sourceMr),
            flagcxSuccess);
  ASSERT_EQ(remoteWindow.init(net_, remote.data(), remote.size(), kRemoteRank,
                              remoteMr),
            flagcxSuccess);

  int firstQp = sendComm->base.qpIndex;
  for (uint64_t offset = 0; offset < source.size(); ++offset) {
    void *request = nullptr;
    ASSERT_EQ(net_->iput(sendComm_, offset, offset, 1, kLocalRank, kRemoteRank,
                         sourceWindow.opaque(), remoteWindow.opaque(),
                         &request),
              flagcxSuccess);
    ASSERT_EQ(waitRequest(net_, request), flagcxSuccess);
    EXPECT_EQ(sendComm->base.qpIndex, firstQp);
  }
  EXPECT_EQ(remote, source);

  EXPECT_DEREGISTER_MR(sendComm_, sourceMr);
  EXPECT_DEREGISTER_MR(recvComm_, remoteMr);
}

TEST_F(NetAdaptorLoopback, IputSignal) {
  SKIP_IF_CALLBACK_NULL(net_, getMrInfo);
  SKIP_IF_CALLBACK_NULL(net_, iputSignal);
  SKIP_IF_CALLBACK_NULL(net_, test);
  std::vector<uint8_t> source(kBufferSize, 0x3c);
  std::vector<uint8_t> remote(kBufferSize, 0);
  alignas(uint64_t) uint64_t signal = 0;
  void *sourceMr = nullptr;
  void *remoteMr = nullptr;
  void *signalMr = nullptr;
  ASSERT_REGISTER_MR(sendComm_, source.data(), source.size(), FLAGCX_PTR_HOST,
                     sourceMr);
  ASSERT_REGISTER_MR(recvComm_, remote.data(), remote.size(), FLAGCX_PTR_HOST,
                     remoteMr);
  ASSERT_EQ(registerMr(recvComm_, &signal, sizeof(signal), FLAGCX_PTR_HOST,
                       &signalMr, FLAGCX_NET_MR_FLAG_FORCE_SO),
            flagcxSuccess);
  ASSERT_NE(signalMr, nullptr);
  TestWindow sourceWindow, remoteWindow, signalWindow;
  ASSERT_EQ(sourceWindow.init(net_, source.data(), source.size(), kLocalRank,
                              sourceMr),
            flagcxSuccess);
  ASSERT_EQ(remoteWindow.init(net_, remote.data(), remote.size(), kRemoteRank,
                              remoteMr),
            flagcxSuccess);
  ASSERT_EQ(
      signalWindow.init(net_, &signal, sizeof(signal), kRemoteRank, signalMr),
      flagcxSuccess);

  void *request = nullptr;
  ASSERT_EQ(net_->iputSignal(sendComm_, 0, 0, source.size(), kLocalRank,
                             kRemoteRank, sourceWindow.opaque(),
                             remoteWindow.opaque(), 0, signalWindow.opaque(), 7,
                             &request),
            flagcxSuccess);
  ASSERT_EQ(waitRequest(net_, request), flagcxSuccess);
  EXPECT_EQ(source, remote);
  EXPECT_EQ(signal, 7u);

  request = reinterpret_cast<void *>(1);
  EXPECT_EQ(net_->iputSignal(sendComm_, 0, 0, 0, kLocalRank, kRemoteRank,
                             nullptr, nullptr, 1, signalWindow.opaque(), 1,
                             &request),
            flagcxInvalidArgument);
  EXPECT_EQ(request, nullptr);
  EXPECT_DEREGISTER_MR(sendComm_, sourceMr);
  EXPECT_DEREGISTER_MR(recvComm_, remoteMr);
  EXPECT_DEREGISTER_MR(recvComm_, signalMr);
}

TEST_F(NetAdaptorLoopback, BatchWriteTestAndRead) {
  SKIP_IF_CALLBACK_NULL(net_, getMrInfo);
  SKIP_IF_CALLBACK_NULL(net_, iputBatch);
  SKIP_IF_CALLBACK_NULL(net_, testBatch);
  SKIP_IF_CALLBACK_NULL(net_, igetBatch);
  std::vector<uint8_t> source(kBufferSize);
  std::vector<uint8_t> remote(kBufferSize, 0);
  std::vector<uint8_t> destination(kBufferSize, 0);
  for (size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<uint8_t>(i);
  void *sourceMr = nullptr;
  void *remoteMr = nullptr;
  void *destinationMr = nullptr;
  ASSERT_REGISTER_MR(sendComm_, source.data(), source.size(), FLAGCX_PTR_HOST,
                     sourceMr);
  ASSERT_REGISTER_MR(recvComm_, remote.data(), remote.size(), FLAGCX_PTR_HOST,
                     remoteMr);
  ASSERT_REGISTER_MR(sendComm_, destination.data(), destination.size(),
                     FLAGCX_PTR_HOST, destinationMr);
  TestWindow sourceWindow, remoteWindow, destinationWindow;
  ASSERT_EQ(sourceWindow.init(net_, source.data(), source.size(), kLocalRank,
                              sourceMr),
            flagcxSuccess);
  ASSERT_EQ(remoteWindow.init(net_, remote.data(), remote.size(), kRemoteRank,
                              remoteMr),
            flagcxSuccess);
  ASSERT_EQ(destinationWindow.init(net_, destination.data(), destination.size(),
                                   kLocalRank, destinationMr),
            flagcxSuccess);

  constexpr int count = 3;
  const uint64_t sourceOffsets[count] = {0, 1024, 2048};
  const uint64_t remoteOffsets[count] = {128, 1152, 2176};
  const uint64_t destinationOffsets[count] = {64, 1088, 2112};
  const size_t sizes[count] = {512, 512, 512};
  void *requests[count] = {};
  int posted = 0;
  ASSERT_EQ(net_->iputBatch(sendComm_, count, sourceOffsets, remoteOffsets,
                            sizes, kLocalRank, kRemoteRank,
                            sourceWindow.opaque(), remoteWindow.opaque(),
                            requests, &posted),
            flagcxSuccess);
  ASSERT_EQ(posted, count);
  int doneFlags[count] = {};
  int doneCount = 0;
  const auto deadline = std::chrono::steady_clock::now() + kTimeout;
  while (doneCount != count && std::chrono::steady_clock::now() < deadline) {
    ASSERT_EQ(net_->testBatch(requests, count, doneFlags, &doneCount),
              flagcxSuccess);
    if (doneCount != count)
      std::this_thread::yield();
  }
  ASSERT_EQ(doneCount, count);
  for (int i = 0; i < count; ++i)
    EXPECT_EQ(memcmp(source.data() + sourceOffsets[i],
                     remote.data() + remoteOffsets[i], sizes[i]),
              0);

  void *readRequest = nullptr;
  ASSERT_EQ(net_->igetBatch(sendComm_, count, remoteOffsets, destinationOffsets,
                            sizes, kRemoteRank, kLocalRank,
                            remoteWindow.opaque(), destinationWindow.opaque(),
                            &readRequest),
            flagcxSuccess);
  ASSERT_NE(readRequest, nullptr);
  ASSERT_EQ(waitRequest(net_, readRequest), flagcxSuccess);
  for (int i = 0; i < count; ++i)
    EXPECT_EQ(memcmp(remote.data() + remoteOffsets[i],
                     destination.data() + destinationOffsets[i], sizes[i]),
              0);

  int zeroDone = -1;
  EXPECT_EQ(net_->testBatch(nullptr, 0, nullptr, &zeroDone), flagcxSuccess);
  EXPECT_EQ(zeroDone, 0);
  int zeroPosted = -1;
  EXPECT_EQ(net_->iputBatch(sendComm_, 0, nullptr, nullptr, nullptr, kLocalRank,
                            kRemoteRank, nullptr, nullptr, nullptr,
                            &zeroPosted),
            flagcxSuccess);
  EXPECT_EQ(zeroPosted, 0);
  EXPECT_DEREGISTER_MR(sendComm_, sourceMr);
  EXPECT_DEREGISTER_MR(recvComm_, remoteMr);
  EXPECT_DEREGISTER_MR(sendComm_, destinationMr);
}

#undef SKIP_IF_CALLBACK_NULL
#undef ASSERT_REGISTER_MR
#undef EXPECT_DEREGISTER_MR

} // namespace
