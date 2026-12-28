#include "adaptor.h"
#include "alloc.h"
#include "flagcx.h"
#include "flagcx_ccl_adaptor.h"
#include "global_comm.h"
#include "group_runner.h"
#include "host_staging_buffer.h"
#include "utils.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>
#include <map>
#include <memory>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace MpiStagingContract {
struct hostStagingPool;
}

namespace HostCleanupProbe {
struct TransportError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
static std::set<void *> backing, wrappers;
static int contextsFreed, wrappersFreed, nativeFreed;
static void *allocateBacking(size_t size) {
  void *p = std::malloc(size);
  if (p)
    backing.insert(p);
  return p;
}
static void release(void *p) {
  backing.erase(p);
  if (wrappers.erase(p))
    wrappersFreed++;
  std::free(p);
}
template <typename T>
struct StagingList : std::vector<T> {
  bool failGrowth = false;
  void reserve(size_t n) {
    if (failGrowth && n > this->capacity())
      throw std::bad_alloc();
    std::vector<T>::reserve(n);
  }
  void push_back(T value) {
    if (failGrowth && this->size() == this->capacity())
      throw std::bad_alloc();
    std::vector<T>::push_back(std::move(value));
  }
};
struct Device {
  int allocations = 0;
  bool failAfterAlloc = false;
  bool failAlloc = false;
  flagcxResult_t freeResult = flagcxSuccess;
  flagcxResult_t deviceMalloc(void **ptr, size_t size, flagcxMemType_t type,
                              flagcxStream_t stream) {
    EXPECT_EQ(type, flagcxMemHost);
    EXPECT_EQ(stream, nullptr);
    ++allocations;
    *ptr = failAlloc ? nullptr : allocateBacking(size);
    return *ptr && !failAfterAlloc ? flagcxSuccess : flagcxSystemError;
  }
  flagcxResult_t deviceFree(void *ptr, flagcxMemType_t type,
                            flagcxStream_t stream) {
    EXPECT_EQ(type, flagcxMemHost);
    EXPECT_EQ(stream, nullptr);
    EXPECT_EQ(backing.count(ptr), 1u);
    if (freeResult != flagcxSuccess)
      return freeResult;
    release(ptr);
    return flagcxSuccess;
  }
};
static Device device;
static flagcxDeviceAdaptor stagingDevice = [] {
  flagcxDeviceAdaptor mock{};
  mock.deviceMalloc = [](void **p, size_t size, flagcxMemType_t type,
                         flagcxStream_t stream) {
    return device.deviceMalloc(p, size, type, stream);
  };
  mock.deviceFree = [](void *p, flagcxMemType_t type, flagcxStream_t stream) {
    return device.deviceFree(p, type, stream);
  };
  return mock;
}();
struct NativeBuffer {
  void *allocation;
  int sends = 0, receives = 0;
  bool failSend = false, failRecv = false;
  uint32_t tag = 0;
  explicit NativeBuffer(void *p) : allocation(p) {}
  ~NativeBuffer() {
    EXPECT_EQ(backing.count(allocation), 1u)
        << "backing freed before native registration";
    nativeFreed++;
  }
  void send(int, uint32_t value, size_t, size_t) {
    if (failSend)
      throw std::runtime_error("injected Gloo send failure");
    sends++;
    tag = value;
  }
  void recv(int, uint32_t value, size_t, size_t) {
    if (failRecv)
      throw std::runtime_error("injected Gloo receive failure");
    receives++;
    tag = value;
  }
  int waits = 0, throwAt = 0;
  bool interrupted = false, disconnected = false;
  std::chrono::milliseconds lastTimeout{0}, delay{0};
  bool wait(std::chrono::milliseconds timeout) {
    lastTimeout = timeout;
    if (delay.count())
      std::this_thread::sleep_for(delay);
    ++waits;
    if (disconnected)
      throw TransportError("peer disconnected");
    if (waits == throwAt)
      throw std::runtime_error("injected Gloo wait failure");
    return !interrupted;
  }
  bool waitSend(std::chrono::milliseconds timeout) { return wait(timeout); }
  bool waitRecv(std::chrono::milliseconds timeout) { return wait(timeout); }
};
struct glooStagedBuffer {
  hostStagedBuffer staging{};
  int cnt = 0;
  std::unique_ptr<NativeBuffer> unboundBuffer;
};
using glooBufferList = StagingList<std::unique_ptr<glooStagedBuffer>>;
struct Context {
  MpiStagingContract::hostStagingPool *staging = nullptr;
  glooBufferList sendBuffers, recvBuffers;
  hostStagingCursor sendCursor, recvCursor;
  std::map<int, uint32_t> sendTags, recvTags;
  bool failAfterRegistration = false;
  bool failRegistration = false;
  ~Context() { contextsFreed++; }
  std::unique_ptr<NativeBuffer> createUnboundBuffer(void *p, size_t) {
    if (failRegistration)
      throw std::runtime_error("injected Gloo registration failure");
    auto buffer = std::make_unique<NativeBuffer>(p);
    if (failAfterRegistration)
      throw std::bad_alloc();
    return buffer;
  }
};
struct Owner {
  std::shared_ptr<Context> base;
  bool sendUncertain = false, recvUncertain = false, detached = false;
};
static Owner *makeOwner() {
  void *memory = std::calloc(1, sizeof(Owner));
  if (!memory)
    return nullptr;
  wrappers.insert(memory);
  auto *owner = new (memory) Owner;
  owner->base = std::make_shared<Context>();
  return owner;
}
} // namespace HostCleanupProbe

namespace MpiStagingContract {
using flagcxInnerComm = HostCleanupProbe::Owner;
using flagcxInnerComm_t = HostCleanupProbe::Owner *;
static auto *deviceAdaptor = &HostCleanupProbe::stagingDevice;
using hostStagingList = HostCleanupProbe::StagingList<hostStagedBuffer *>;
static void free(void *p) { HostCleanupProbe::release(p); }
#include "adaptor-contracts/mpi_staging.h"
} // namespace MpiStagingContract

namespace GlooStagingContract {
namespace gloo {
using IoException = HostCleanupProbe::TransportError;
} // namespace gloo
using flagcxInnerComm = HostCleanupProbe::Owner;
using flagcxInnerComm_t = HostCleanupProbe::Owner *;
static HostCleanupProbe::StagingList<flagcxInnerComm_t> groupParticipants;
static auto *deviceAdaptor = &HostCleanupProbe::stagingDevice;
using glooStagedBuffer = HostCleanupProbe::glooStagedBuffer;
using stagedBuffer_t = glooStagedBuffer *;
using glooBufferList = HostCleanupProbe::glooBufferList;
static int groupDepth;
static constexpr std::chrono::milliseconds flagcxGlooDefaultTimeout(10);
static void free(void *p) { HostCleanupProbe::release(p); }
#include "adaptor-contracts/gloo_staging.h"
} // namespace GlooStagingContract

namespace {
class HostStagingCleanup : public ::testing::Test {
protected:
  using Owner = HostCleanupProbe::Owner;
  using Operation = flagcxResult_t (*)(Owner *);
  using Stage = flagcxResult_t (*)(Owner *, void **, size_t, int);
  void SetUp() override {
    ASSERT_TRUE(HostCleanupProbe::backing.empty());
    ASSERT_TRUE(HostCleanupProbe::wrappers.empty());
    HostCleanupProbe::contextsFreed = HostCleanupProbe::wrappersFreed =
        HostCleanupProbe::nativeFreed = 0;
  }
  void TearDown() override {
    EXPECT_TRUE(HostCleanupProbe::backing.empty());
    EXPECT_TRUE(HostCleanupProbe::wrappers.empty());
  }
  void emptyOwner(Operation finalize, Operation destroy) {
    auto *owner = HostCleanupProbe::makeOwner();
    ASSERT_NE(owner, nullptr);
    EXPECT_EQ(finalize(owner), flagcxSuccess);
    EXPECT_EQ(finalize(owner), flagcxSuccess);
    EXPECT_EQ(HostCleanupProbe::contextsFreed, 1);
    EXPECT_EQ(HostCleanupProbe::wrappersFreed, 0);
    EXPECT_EQ(destroy(owner), flagcxSuccess);
    EXPECT_EQ(HostCleanupProbe::contextsFreed, 1);
    EXPECT_EQ(HostCleanupProbe::wrappersFreed, 1);
  }
  void independentOwners(Stage stage, Operation finalize, Operation destroy) {
    auto *a = HostCleanupProbe::makeOwner(), *b = HostCleanupProbe::makeOwner();
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    void *aSend, *aRecv, *bSend, *bRecv, *again;
    ASSERT_EQ(stage(a, &aSend, 64, 0), flagcxSuccess);
    ASSERT_EQ(stage(b, &bSend, 64, 0), flagcxSuccess);
    ASSERT_EQ(stage(a, &aRecv, 64, 1), flagcxSuccess);
    ASSERT_EQ(stage(b, &bRecv, 64, 1), flagcxSuccess);
    EXPECT_NE(aSend, bSend);
    EXPECT_NE(aRecv, bRecv);
    ASSERT_EQ(stage(a, &again, 64, 0), flagcxSuccess);
    EXPECT_EQ(again, aSend);
    HostCleanupProbe::device.freeResult = flagcxInProgress;
    EXPECT_EQ(finalize(a), flagcxInProgress);
    HostCleanupProbe::device.freeResult = flagcxSuccess;
    EXPECT_EQ(HostCleanupProbe::backing.size(), 4u);
    EXPECT_EQ(HostCleanupProbe::contextsFreed, 0);
    EXPECT_EQ(finalize(a), flagcxSuccess);
    EXPECT_EQ(HostCleanupProbe::backing.size(), 2u);
    EXPECT_EQ(HostCleanupProbe::backing.count(bSend), 1u);
    EXPECT_EQ(HostCleanupProbe::backing.count(bRecv), 1u);
    EXPECT_EQ(destroy(a), flagcxSuccess);
    EXPECT_EQ(stage(b, &again, 64, 0), flagcxSuccess);
    EXPECT_EQ(again, bSend);

    // Increasing an ungrouped payload slightly should reuse the large block.
    void *large = nullptr;
    for (size_t i = 0; i < 32; ++i) {
      ASSERT_EQ(
          stage(b, &again, 9 * 1024 * 1024 + i * 4096, flagcxHostStageSend),
          flagcxSuccess);
      if (i == 0)
        large = again;
      EXPECT_EQ(again, large);
    }
    EXPECT_EQ(HostCleanupProbe::backing.size(), 3u);
    EXPECT_EQ(destroy(b), flagcxSuccess);
    EXPECT_EQ(HostCleanupProbe::contextsFreed, 2);
    EXPECT_EQ(HostCleanupProbe::wrappersFreed, 2);
  }
};
} // namespace
TEST_F(HostStagingCleanup, MpiEmptyFinalizeThenDestroyReleasesExactlyOnce) {
  emptyOwner(MpiStagingContract::mpiAdaptorCommFinalize,
             MpiStagingContract::mpiAdaptorCommDestroy);
}
TEST_F(HostStagingCleanup, GlooEmptyFinalizeThenDestroyReleasesExactlyOnce) {
  emptyOwner(GlooStagingContract::glooAdaptorCommFinalize,
             GlooStagingContract::glooAdaptorCommDestroy);
}
TEST_F(HostStagingCleanup, MpiStagingSurvivesAnotherCommunicatorsDestroy) {
  independentOwners(MpiStagingContract::mpiAdaptorGetStagedBuffer,
                    MpiStagingContract::mpiAdaptorCommFinalize,
                    MpiStagingContract::mpiAdaptorCommDestroy);
}
TEST_F(HostStagingCleanup, GlooStagingAndRegistrationsFollowTheirOwner) {
  independentOwners(GlooStagingContract::glooAdaptorGetStagedBuffer,
                    GlooStagingContract::glooAdaptorCommFinalize,
                    GlooStagingContract::glooAdaptorCommDestroy);
  // Two send/recv pairs and one shared registration for the 32 large requests.
  EXPECT_EQ(HostCleanupProbe::nativeFreed, 5);
}
// Exercise the public group boundary and HostRunner with the extracted Gloo
// implementation. Only the device copies and native transport are simulated.
class NativeGlooGroup : public HostStagingCleanup {
protected:
  flagcxCCLAdaptor host{}, *savedHost = cclAdaptors[flagcxCCLAdaptorHost];
  flagcxDeviceAdaptor device{}, *savedDevice = deviceAdaptor;
  const bool hadHost = getenv("FLAGCX_USE_HOST_COMM") != nullptr;
  const bool hadHetero = getenv("FLAGCX_USE_HETERO_COMM") != nullptr;
  const std::string oldHost = hadHost ? getenv("FLAGCX_USE_HOST_COMM") : "";
  const std::string oldHetero =
      hadHetero ? getenv("FLAGCX_USE_HETERO_COMM") : "";
  flagcxComm a{}, b{};
  Owner *first = nullptr, *second = nullptr;

  void SetUp() override {
    HostStagingCleanup::SetUp();
    first = HostCleanupProbe::makeOwner();
    second = HostCleanupProbe::makeOwner();
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    setenv("FLAGCX_USE_HOST_COMM", "1", 1);
    setenv("FLAGCX_USE_HETERO_COMM", "0", 1);
    a.commType = b.commType = flagcxCommunicatorHybrid;
    a.nranks = b.nranks = 2;
    a.hostComm = reinterpret_cast<flagcxInnerComm_t>(first);
    b.hostComm = reinterpret_cast<flagcxInnerComm_t>(second);
    ASSERT_EQ(flagcxGroupRunnerIndex(&a), flagcxHostRunner);
    device.deviceMemcpy = [](void *dst, void *src, size_t bytes,
                             flagcxMemcpyType_t, flagcxStream_t, void *) {
      memcpy(dst, src, bytes);
      return flagcxSuccess;
    };
    host.groupStart = GlooStagingContract::glooAdaptorGroupStart;
    host.groupEnd = GlooStagingContract::glooAdaptorGroupEnd;
    host.getStagedBuffer = [](flagcxInnerComm_t comm, void **ptr, size_t size,
                              int kind) {
      return GlooStagingContract::glooAdaptorGetStagedBuffer(
          reinterpret_cast<Owner *>(comm), ptr, size, kind);
    };
    host.send = [](const void *p, size_t n, flagcxDataType_t type, int peer,
                   flagcxInnerComm_t comm, flagcxStream_t stream) {
      return GlooStagingContract::glooAdaptorSend(
          p, n, type, peer, reinterpret_cast<Owner *>(comm), stream);
    };
    host.recv = [](void *p, size_t n, flagcxDataType_t type, int peer,
                   flagcxInnerComm_t comm, flagcxStream_t stream) {
      *static_cast<int *>(p) = 42;
      return GlooStagingContract::glooAdaptorRecv(
          p, n, type, peer, reinterpret_cast<Owner *>(comm), stream);
    };
    cclAdaptors[flagcxCCLAdaptorHost] = &host;
    deviceAdaptor = &device;
  }

  void TearDown() override {
    deviceAdaptor = savedDevice;
    cclAdaptors[flagcxCCLAdaptorHost] = savedHost;
    if (hadHost)
      setenv("FLAGCX_USE_HOST_COMM", oldHost.c_str(), 1);
    else
      unsetenv("FLAGCX_USE_HOST_COMM");
    if (hadHetero)
      setenv("FLAGCX_USE_HETERO_COMM", oldHetero.c_str(), 1);
    else
      unsetenv("FLAGCX_USE_HETERO_COMM");
    // Only after all assertions, retire requests owned by the fake transport.
    for (auto *owner : {first, second}) {
      if (!owner)
        continue;
      owner->sendUncertain = owner->recvUncertain = false;
      for (auto *pool : {&owner->base->sendBuffers, &owner->base->recvBuffers})
        for (auto &buffer : *pool)
          buffer->cnt = 0;
      EXPECT_EQ(GlooStagingContract::glooAdaptorCommDestroy(owner),
                flagcxSuccess);
    }
    HostStagingCleanup::TearDown();
  }
};

TEST_F(NativeGlooGroup, NativeWaitExceptionCanRetryWithoutDetaching) {
  int value = -1;
  ASSERT_EQ(flagcxGroupStart(&a), flagcxSuccess);
  ASSERT_EQ(flagcxRecv(&value, 1, flagcxInt, 1, &a, nullptr), flagcxSuccess);
  auto &native = *first->base->recvBuffers.front()->unboundBuffer;
  native.interrupted = true;
  EXPECT_EQ(flagcxGroupEnd(&a), flagcxUnhandledCCLError);
  EXPECT_TRUE(flagcxGroupIsOpen());
  EXPECT_FALSE(first->detached);
  EXPECT_EQ(value, -1);
  native.interrupted = false;
  native.throwAt = 2;
  EXPECT_EQ(flagcxGroupEnd(&a), flagcxUnhandledCCLError);
  EXPECT_EQ(flagcxGroupWaitGet(), nullptr);
  EXPECT_TRUE(flagcxGroupIsOpen());
  EXPECT_FALSE(first->detached);
  EXPECT_EQ(value, -1);
  EXPECT_EQ(native.lastTimeout, GlooStagingContract::flagcxGlooDefaultTimeout);
  ASSERT_EQ(flagcxGroupEnd(&a), flagcxSuccess);
  EXPECT_EQ(native.receives, 1);
  EXPECT_EQ(native.waits, 3);
  EXPECT_EQ(value, 42);
  EXPECT_FALSE(flagcxGroupIsOpen());
  EXPECT_EQ(flagcxGroupWaitGet(), nullptr);

  // A owns the outer boundary, but only B has posted. Even B cannot detach
  // the group in A's place. The matched retry must not wait on B again.
  ASSERT_EQ(flagcxGroupStart(&a), flagcxSuccess);
  ASSERT_EQ(flagcxGroupStart(&b), flagcxSuccess);
  value = -1;
  ASSERT_EQ(flagcxRecv(&value, 1, flagcxInt, 1, &b, nullptr), flagcxSuccess);
  auto &broken = *second->base->recvBuffers.front()->unboundBuffer;
  broken.disconnected = true;
  ASSERT_EQ(flagcxGroupEnd(&b), flagcxSuccess);
  EXPECT_EQ(flagcxGroupEnd(&b), flagcxUnhandledCCLError);
  EXPECT_TRUE(flagcxGroupIsOpen());
  EXPECT_FALSE(second->detached);
  EXPECT_EQ(flagcxGroupEnd(&a), flagcxRemoteError);
  EXPECT_FALSE(flagcxGroupIsOpen());
  EXPECT_TRUE(second->detached);
  EXPECT_EQ(broken.waits, 1);
  EXPECT_EQ(b.hostPendingCopies, 0u);
  EXPECT_EQ(value, -1);
  ASSERT_EQ(flagcxGroupStart(&a), flagcxSuccess);
  ASSERT_EQ(flagcxRecv(&value, 1, flagcxInt, 1, &a, nullptr), flagcxSuccess);
  EXPECT_EQ(flagcxGroupEnd(&a), flagcxSuccess);
  EXPECT_EQ(value, 42);
}

TEST_F(NativeGlooGroup, FailedReceiveCanDetachAfterSendCopyDrains) {
  struct Copy {
    flagcxResult_t status = flagcxUnhandledDeviceError;
    int waits = 0;
  } copy;
  auto stream = reinterpret_cast<flagcxStream_t>(&copy);
  device.streamSynchronize = [](flagcxStream_t stream) {
    auto *copy = reinterpret_cast<Copy *>(stream);
    ++copy->waits;
    return copy->status;
  };
  int input = 7, output = -1;
  ASSERT_EQ(flagcxGroupStart(&a), flagcxSuccess);
  ASSERT_EQ(flagcxRecv(&output, 1, flagcxInt, 1, &a, nullptr), flagcxSuccess);
  ASSERT_EQ(flagcxSend(&input, 1, flagcxInt, 1, &a, stream),
            flagcxUnhandledDeviceError);
  auto &receiver = *first->base->recvBuffers.front()->unboundBuffer;
  receiver.throwAt = 1;

  // Torch-managed waits treat a native exception as terminal. The D2H
  // reservation must still prevent detachment until its stream drains.
  auto close = [&] {
    flagcxGroupWait scope{};
    auto *previous = flagcxGroupWaitBegin(&scope, UINT64_MAX);
    auto status = flagcxGroupEnd(&a);
    flagcxGroupWaitEnd(previous);
    return status;
  };
  EXPECT_EQ(close(), flagcxRemoteError);
  EXPECT_TRUE(first->recvUncertain);
  EXPECT_EQ(receiver.waits, 1);
  EXPECT_EQ(copy.waits, 1);
  for (auto status : {flagcxUnhandledDeviceError, flagcxInProgress}) {
    copy.status = status;
    EXPECT_EQ(close(), status);
    EXPECT_TRUE(flagcxGroupIsOpen());
    EXPECT_FALSE(first->detached);
    EXPECT_EQ(a.hostCopyStream, stream);
    EXPECT_EQ(a.hostPendingCopies, 2u);
    EXPECT_EQ(output, -1);
  }

  copy.status = flagcxSuccess;
  EXPECT_EQ(close(), flagcxRemoteError);
  EXPECT_EQ(copy.waits, 4);
  EXPECT_EQ(a.hostCopyStream, nullptr);
  EXPECT_EQ(a.hostPendingCopies, 0u);
  EXPECT_TRUE(first->detached);
  ASSERT_FALSE(flagcxGroupIsOpen());
  EXPECT_EQ(GlooStagingContract::glooAdaptorCommFinalize(first),
            flagcxRemoteError);
  for (bool grouped : {true, false}) {
    int value = -1;
    if (grouped) {
      ASSERT_EQ(flagcxGroupStart(&b), flagcxSuccess);
    }
    ASSERT_EQ(flagcxRecv(&value, 1, flagcxInt, 1, &b, nullptr), flagcxSuccess);
    if (grouped) {
      ASSERT_EQ(flagcxGroupEnd(&b), flagcxSuccess);
    }
    EXPECT_EQ(value, 42);
  }
  EXPECT_EQ(output, -1);
  EXPECT_EQ(receiver.waits, 1);
  EXPECT_EQ(first->base->sendBuffers.front()->unboundBuffer->sends, 0);
}

TEST_F(NativeGlooGroup, AllParticipantsSendBeforeReceiveWaits) {
  int input = 9, output = -1;
  ASSERT_EQ(flagcxGroupStart(&a), flagcxSuccess);
  ASSERT_EQ(flagcxRecv(&output, 1, flagcxInt, 1, &a, nullptr), flagcxSuccess);
  ASSERT_EQ(flagcxSend(&input, 1, flagcxInt, 1, &b, nullptr), flagcxSuccess);
  auto &receiver = *first->base->recvBuffers.front()->unboundBuffer;
  auto &sender = *second->base->sendBuffers.front()->unboundBuffer;
  sender.throwAt = 1;
  EXPECT_EQ(flagcxGroupEnd(&a), flagcxUnhandledCCLError);
  EXPECT_EQ(receiver.waits, 0);
  EXPECT_EQ(output, -1);
  ASSERT_EQ(flagcxGroupEnd(&a), flagcxSuccess);
  EXPECT_EQ(sender.waits, 2);
  EXPECT_EQ(receiver.waits, 1);
  EXPECT_EQ(output, 42);
}

class NativeGlooPost
    : public NativeGlooGroup,
      public testing::WithParamInterface<std::pair<bool, bool>> {};

TEST_P(NativeGlooPost, FailedPostLeavesNextCommunicatorUsable) {
  const bool recv = GetParam().first, prior = GetParam().second;
  int value = -1;
  auto post = [&] {
    return recv ? flagcxRecv(&value, 1, flagcxInt, 1, &a, nullptr)
                : flagcxSend(&value, 1, flagcxInt, 1, &a, nullptr);
  };
  ASSERT_EQ(flagcxGroupStart(&a), flagcxSuccess);
  void *ptr;
  ASSERT_EQ(
      host.getStagedBuffer(a.hostComm, &ptr, sizeof(int),
                           recv ? flagcxHostStageRecv : flagcxHostStageSend),
      flagcxSuccess);
  if (prior) {
    ASSERT_EQ(post(), flagcxSuccess);
  }
  auto &buffer =
      *(recv ? first->base->recvBuffers : first->base->sendBuffers).front();
  buffer.unboundBuffer->failRecv = buffer.unboundBuffer->failSend = true;
  EXPECT_EQ(post(), flagcxRemoteError);
  EXPECT_EQ(a.hostPendingCopies, recv && prior ? 1u : 0u);
  EXPECT_EQ(flagcxGroupEnd(&a), flagcxRemoteError);
  EXPECT_TRUE(first->detached);
  EXPECT_FALSE(flagcxGroupIsOpen());
  EXPECT_EQ(flagcxGroupWaitGet(), nullptr);
  EXPECT_EQ(a.hostPendingCopies, 0u);
  EXPECT_EQ(value, -1);
  EXPECT_EQ(post(), flagcxRemoteError);
  EXPECT_EQ(GlooStagingContract::glooAdaptorCommFinalize(first),
            flagcxRemoteError);

  for (bool grouped : {true, false}) {
    int out = -1;
    if (grouped) {
      ASSERT_EQ(flagcxGroupStart(&b), flagcxSuccess);
    }
    ASSERT_EQ(flagcxRecv(&out, 1, flagcxInt, 1, &b, nullptr), flagcxSuccess);
    if (grouped) {
      ASSERT_EQ(flagcxGroupEnd(&b), flagcxSuccess);
    }
    EXPECT_EQ(out, 42);
    EXPECT_EQ(value, -1);
    EXPECT_EQ(buffer.cnt, prior ? 1 : 0);
    EXPECT_EQ(buffer.unboundBuffer->waits, 0);
    EXPECT_EQ(flagcxGroupWaitGet(), nullptr);
  }
}
INSTANTIATE_TEST_SUITE_P(SendRecv, NativeGlooPost,
                         testing::Values(std::make_pair(false, false),
                                         std::make_pair(false, true),
                                         std::make_pair(true, false),
                                         std::make_pair(true, true)));

TEST_F(HostStagingCleanup, GlooOnlyDrainsParticipatingContexts) {
  using namespace GlooStagingContract;
  auto *a = HostCleanupProbe::makeOwner(), *b = HostCleanupProbe::makeOwner();
  void *send, *recv;
  ASSERT_EQ(glooAdaptorGetStagedBuffer(a, &send, 4, 0), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGetStagedBuffer(b, &recv, 4, 1), flagcxSuccess);
  // A sentinel in an idle context exposes both stray waits and offset resets.
  auto &idle = *b->base->recvBuffers.front();
  idle.cnt = 1;
  idle.staging.offset = 4;
  ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  ASSERT_EQ(glooAdaptorSend(send, 1, flagcxInt, 1, a, nullptr), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
  EXPECT_EQ(idle.unboundBuffer->waits, 0);
  EXPECT_EQ(idle.staging.offset, 4u);
  EXPECT_EQ(glooAdaptorCommDestroy(b), flagcxInProgress);
  idle.cnt = 0;
  // A typed collective may reuse the tail of the first receive block.
  ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  for (size_t bytes : {1, 4103}) {
    ASSERT_EQ(glooAdaptorGetStagedBuffer(a, &recv, bytes, flagcxHostStageRecv),
              flagcxSuccess);
    ASSERT_EQ(glooAdaptorRecv(recv, bytes, flagcxUint8, 1, a, nullptr),
              flagcxSuccess);
  }
  ASSERT_EQ(glooAdaptorGetStagedBuffer(a, &recv, sizeof(double),
                                       flagcxHostStageCollectiveOutput),
            flagcxSuccess);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(recv) % alignof(double), 0u);
  EXPECT_EQ(a->base->recvBuffers.front()->staging.offset, 1u);
  EXPECT_EQ(glooAdaptorGetStagedBuffer(a, &recv, SIZE_MAX, flagcxHostStageRecv),
            flagcxInvalidArgument);
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
  constexpr size_t padding = hostStagingAlignment - 1;
  constexpr size_t limit = hostStagingGrowthLimit;
  size_t capacity = 0;
  const hostStagingCursor cursor{};
  ASSERT_EQ(hostStagingCapacity(cursor, limit, &capacity), flagcxSuccess);
  EXPECT_EQ(capacity, limit + padding);
  ASSERT_EQ(hostStagingCapacity(cursor, limit + 1, &capacity), flagcxSuccess);
  EXPECT_EQ(capacity, 2 * limit + padding);
  ASSERT_EQ(hostStagingCapacity(cursor, 2 * limit, &capacity), flagcxSuccess);
  EXPECT_EQ(capacity, 2 * limit + padding);
  ASSERT_EQ(hostStagingCapacity(cursor, SIZE_MAX - padding, &capacity),
            flagcxSuccess);
  EXPECT_EQ(capacity, SIZE_MAX);
  EXPECT_EQ(hostStagingCapacity(cursor, SIZE_MAX, &capacity),
            flagcxInvalidArgument);

  // Repeated groups reuse the same registered slabs.
  size_t blocks = 0;
  for (int pass = 0; pass < 2; ++pass) {
    ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
    for (int i = 0; i < 1024; ++i) {
      ASSERT_EQ(glooAdaptorGetStagedBuffer(a, &send, 4096, flagcxHostStageSend),
                flagcxSuccess);
      ASSERT_EQ(glooAdaptorSend(send, 4096, flagcxUint8, 1, a, nullptr),
                flagcxSuccess);
    }
    ASSERT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
    if (pass == 0)
      blocks = a->base->sendBuffers.size();
    EXPECT_LE(blocks, 11u);
    EXPECT_EQ(a->base->sendBuffers.size(), blocks);
    EXPECT_EQ(a->base->sendCursor.index, 0u);
  }
  EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxSuccess);
  EXPECT_EQ(glooAdaptorCommDestroy(b), flagcxSuccess);
}
TEST_F(HostStagingCleanup, GlooPendingOperationRetainsContextAndBuffers) {
  using namespace GlooStagingContract;
  auto *a = HostCleanupProbe::makeOwner(), *b = HostCleanupProbe::makeOwner();
  void *aSend, *bSend;
  ASSERT_EQ(glooAdaptorGetStagedBuffer(a, &aSend, 64, 0), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGetStagedBuffer(b, &bSend, 64, 0), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  ASSERT_EQ(glooAdaptorSend(aSend, 1, flagcxInt, 1, a, nullptr), flagcxSuccess);
  EXPECT_EQ(a->base->sendBuffers.at(0)->unboundBuffer->sends, 1);
  EXPECT_EQ(b->base->sendBuffers.at(0)->unboundBuffer->sends, 0);
  EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxInProgress);
  EXPECT_EQ(a->base != nullptr, true);
  EXPECT_EQ(HostCleanupProbe::nativeFreed, 0);
  ASSERT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
  EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxSuccess);
  EXPECT_EQ(HostCleanupProbe::backing.count(bSend), 1u);
  EXPECT_EQ(glooAdaptorCommDestroy(b), flagcxSuccess);
}
TEST_F(HostStagingCleanup, GlooGroupTracksOnlyPostingOwnersUntilClose) {
  using namespace GlooStagingContract;
  auto *a = HostCleanupProbe::makeOwner(), *b = HostCleanupProbe::makeOwner();
  ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  void *ptr = nullptr;
  ASSERT_EQ(glooAdaptorGetStagedBuffer(a, &ptr, 4, 0), flagcxSuccess);
  ASSERT_TRUE(groupParticipants.empty());
  groupParticipants.shrink_to_fit();
  groupParticipants.failGrowth = true;
  EXPECT_EQ(glooAdaptorSend(ptr, 1, flagcxInt, 1, a, nullptr),
            flagcxSystemError);
  groupParticipants.failGrowth = false;
  EXPECT_TRUE(groupParticipants.empty());
  EXPECT_FALSE(a->sendUncertain);
  EXPECT_EQ(a->base->sendBuffers.at(0)->unboundBuffer->sends, 0);
  ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  for (auto *owner : {a, b, a}) {
    ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, 4, 0), flagcxSuccess);
    ASSERT_EQ(glooAdaptorSend(ptr, 1, flagcxInt, 1, owner, nullptr),
              flagcxSuccess);
  }
  ASSERT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
  ASSERT_EQ(groupParticipants.size(), 2u);
  EXPECT_EQ(groupParticipants[0], a);
  EXPECT_EQ(groupParticipants[1], b);
  b->base->sendBuffers.at(0)->unboundBuffer->throwAt = 1;
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxRemoteError);
  EXPECT_EQ(a->base->sendBuffers.at(0)->cnt, 0);
  EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxInProgress);
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
  EXPECT_TRUE(groupParticipants.empty());
  EXPECT_EQ(a->base->sendBuffers.at(0)->unboundBuffer->waits, 2);
  EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxSuccess);
  EXPECT_EQ(glooAdaptorCommDestroy(b), flagcxSuccess);
}
TEST_F(HostStagingCleanup, GlooGroupRetriesOnlyUnconfirmedWaits) {
  using namespace GlooStagingContract;
  auto *owner = HostCleanupProbe::makeOwner();
  ASSERT_EQ(glooAdaptorGroupEnd(), flagcxInvalidUsage);
  ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  for (int i = 0; i < 2; ++i) {
    void *send, *recv;
    ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &send, sizeof(int), 0),
              flagcxSuccess);
    ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &recv, sizeof(int), 1),
              flagcxSuccess);
    ASSERT_EQ(glooAdaptorSend(send, 1, flagcxInt, 1, owner, nullptr),
              flagcxSuccess);
    ASSERT_EQ(glooAdaptorRecv(recv, 1, flagcxInt, 1, owner, nullptr),
              flagcxSuccess);
  }
  auto *out = owner->base->sendBuffers.at(0).get();
  auto *in = owner->base->recvBuffers.at(0).get();
  auto *sender = out->unboundBuffer.get();
  auto *receiver = in->unboundBuffer.get();
  ASSERT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
  ASSERT_EQ(groupDepth, 1);
  EXPECT_EQ(sender->waits + receiver->waits, 0);
  sender->throwAt = 1;
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxRemoteError);
  EXPECT_EQ(groupDepth, 1);
  EXPECT_EQ(out->cnt, 2);
  EXPECT_EQ(receiver->waits, 0);
  receiver->throwAt = 2;
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxRemoteError);
  EXPECT_EQ(groupDepth, 1);
  EXPECT_EQ(out->cnt, 0);
  EXPECT_EQ(in->cnt, 1);
  EXPECT_EQ(sender->waits, 3);
  EXPECT_EQ(out->staging.offset, hostStagingAlignment + sizeof(int));
  EXPECT_EQ(in->staging.offset, hostStagingAlignment + sizeof(int));
  EXPECT_EQ(owner->base->sendTags.at(1), 2u);
  receiver->interrupted = true;
  for (int i = 0; i < 2; ++i) {
    EXPECT_EQ(glooAdaptorGroupEnd(), flagcxRemoteError);
    EXPECT_EQ(in->cnt, 1);
    EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxInProgress);
  }
  receiver->interrupted = false;
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
  EXPECT_EQ(sender->waits, 3);
  EXPECT_EQ(receiver->waits, 5);
  EXPECT_EQ(groupDepth, 0);
  EXPECT_EQ(in->staging.offset + out->staging.offset, 0u);
  EXPECT_EQ(owner->base->sendTags.at(1), 2u);
  EXPECT_EQ(owner->base->recvTags.at(1), 2u);
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxInvalidUsage);
  EXPECT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
  EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxSuccess);
}

TEST_F(HostStagingCleanup, GlooSharesOneDeadlineAcrossSendAndReceive) {
  using namespace GlooStagingContract;
  using namespace std::chrono;
  auto *owner = HostCleanupProbe::makeOwner();
  void *send, *recv;
  ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &send, 4, 0), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &recv, 4, 1), flagcxSuccess);
  auto *sender = owner->base->sendBuffers.at(0)->unboundBuffer.get();
  auto *receiver = owner->base->recvBuffers.at(0)->unboundBuffer.get();
  ASSERT_EQ(glooAdaptorSend(send, 1, flagcxInt, 1, owner, nullptr),
            flagcxSuccess);
  EXPECT_EQ(sender->lastTimeout, flagcxGlooDefaultTimeout);
  ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  ASSERT_EQ(glooAdaptorSend(send, 1, flagcxInt, 1, owner, nullptr),
            flagcxSuccess);
  ASSERT_EQ(glooAdaptorRecv(recv, 1, flagcxInt, 1, owner, nullptr),
            flagcxSuccess);
  {
    flagcxGroupWait outer{};
    auto *outerPrev = flagcxGroupWaitBegin(&outer, 500ULL * 1000000);
    {
      flagcxGroupWait expired{};
      auto *expiredPrev = flagcxGroupWaitBegin(&expired, 0);
      EXPECT_EQ(glooAdaptorGroupEnd(), flagcxInProgress);
      EXPECT_TRUE(expired.timedOut);
      EXPECT_EQ(sender->waits, 1);
      EXPECT_EQ(receiver->waits, 0);
      EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxInProgress);
      flagcxGroupWaitEnd(expiredPrev);
    }
    EXPECT_EQ(flagcxGroupWaitGet(), &outer);
    sender->delay = milliseconds(5);
    EXPECT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
    EXPECT_FALSE(outer.timedOut);
    EXPECT_LE(sender->lastTimeout, milliseconds(500));
    EXPECT_GT(receiver->lastTimeout, milliseconds(0));
    EXPECT_LT(receiver->lastTimeout, sender->lastTimeout);
    EXPECT_EQ(sender->sends, 2);
    EXPECT_EQ(receiver->receives, 1);
    flagcxGroupWaitEnd(outerPrev);
  }
  EXPECT_EQ(flagcxGroupWaitGet(), nullptr);
  EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxSuccess);
}

TEST_F(HostStagingCleanup, GlooDoesNotReenterFailedTransportOnRetry) {
  using namespace GlooStagingContract;
  using namespace std::chrono;
  auto *owner = HostCleanupProbe::makeOwner();
  void *send, *recv;
  ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &send, 4, 0), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &recv, 4, 1), flagcxSuccess);
  auto *sender = owner->base->sendBuffers.at(0)->unboundBuffer.get();
  auto *receiver = owner->base->recvBuffers.at(0)->unboundBuffer.get();
  ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  ASSERT_EQ(glooAdaptorSend(send, 1, flagcxInt, 1, owner, nullptr),
            flagcxSuccess);
  ASSERT_EQ(glooAdaptorRecv(recv, 1, flagcxInt, 1, owner, nullptr),
            flagcxSuccess);
  receiver->delay = milliseconds(30);
  receiver->throwAt = 1;
  {
    flagcxGroupWait scope{};
    auto *scopePrev = flagcxGroupWaitBegin(&scope, 20ULL * 1000000);
    EXPECT_EQ(glooAdaptorGroupEnd(), flagcxRemoteError);
    EXPECT_TRUE(scope.timedOut);
    flagcxGroupWaitEnd(scopePrev);
  }
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxRemoteError);
  EXPECT_EQ(sender->waits, 1);
  EXPECT_EQ(receiver->waits, 1);
  EXPECT_EQ(owner->base->sendBuffers.at(0)->cnt, 0);
  EXPECT_EQ(owner->base->recvBuffers.at(0)->cnt, 1);
  EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxRemoteError);
  // Only the fake transport can certify that the posted receive is safe.
  owner->sendUncertain = owner->recvUncertain = false;
  receiver->delay = milliseconds(0);
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
  EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxSuccess);
}

TEST_F(HostStagingCleanup, GlooFailedWaitDoesNotReenterAnotherGroup) {
  using namespace GlooStagingContract;
  for (int recv : {0, 1}) {
    auto *a = HostCleanupProbe::makeOwner();
    auto *b = HostCleanupProbe::makeOwner();
    auto buffers = [recv](HostCleanupProbe::Owner * owner) -> auto & {
      return recv ? owner->base->recvBuffers : owner->base->sendBuffers;
    };
    auto submit = [&](HostCleanupProbe::Owner *owner) {
      void *ptr = nullptr;
      ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, sizeof(int), recv),
                flagcxSuccess);
      ASSERT_EQ(recv ? glooAdaptorRecv(ptr, 1, flagcxInt, 1, owner, nullptr)
                     : glooAdaptorSend(ptr, 1, flagcxInt, 1, owner, nullptr),
                flagcxSuccess);
    };
    ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
    submit(a);
    auto *failed = buffers(a).at(0).get();
    failed->unboundBuffer->throwAt = 1;
    flagcxGroupWait scope{};
    auto *previous = flagcxGroupWaitBegin(&scope, UINT64_MAX);
    scope.detachOwner = a;
    EXPECT_EQ(glooAdaptorGroupEnd(), flagcxRemoteError);
    flagcxGroupWaitEnd(previous);
    ASSERT_TRUE(scope.groupDetached);
    EXPECT_FALSE(scope.timedOut);
    EXPECT_EQ(groupDepth, 0);
    EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxRemoteError);
    void *unused = nullptr;
    EXPECT_EQ(glooAdaptorGetStagedBuffer(a, &unused, sizeof(int), recv),
              flagcxRemoteError);

    ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
    submit(b);
    ASSERT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
    EXPECT_EQ(buffers(b).at(0)->unboundBuffer->waits, 1);
    EXPECT_EQ(glooAdaptorCommDestroy(b), flagcxSuccess);
    EXPECT_EQ(failed->unboundBuffer->waits, 1);
    EXPECT_EQ(failed->cnt, 1);
    EXPECT_EQ(failed->staging.offset, sizeof(int));
    EXPECT_EQ(HostCleanupProbe::backing.count(failed->staging.buffer), 1u);
    // Only the fake transport can certify completion for fixture teardown.
    failed->cnt = 0;
    a->sendUncertain = a->recvUncertain = a->detached = false;
    EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxSuccess);
  }
}

TEST_F(HostStagingCleanup, GlooIsolatesOnlyScopedFirstPostFailures) {
  using namespace GlooStagingContract;
  for (int recv : {0, 1}) {
    for (bool scoped : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "recv=" << recv << " scoped=" << scoped);
      auto *a = HostCleanupProbe::makeOwner();
      auto *b = HostCleanupProbe::makeOwner();
      auto buffers = [recv](HostCleanupProbe::Owner * owner) -> auto & {
        return recv ? owner->base->recvBuffers : owner->base->sendBuffers;
      };
      auto post = [&](HostCleanupProbe::Owner *owner, bool fail) {
        void *ptr = nullptr;
        EXPECT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, sizeof(int), recv),
                  flagcxSuccess);
        auto *native = buffers(owner).back()->unboundBuffer.get();
        if (recv) {
          native->failRecv = fail;
          return glooAdaptorRecv(ptr, 1, flagcxInt, 1, owner, nullptr);
        }
        native->failSend = fail;
        return glooAdaptorSend(ptr, 1, flagcxInt, 1, owner, nullptr);
      };
      ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
      ASSERT_EQ(post(a, true), flagcxRemoteError);
      auto *failed = buffers(a).at(0).get();
      flagcxGroupWait scope{};
      if (scoped) {
        auto *previous = flagcxGroupWaitBegin(&scope, UINT64_MAX);
        scope.detachOwner = a;
        EXPECT_EQ(glooAdaptorGroupEnd(), flagcxRemoteError);
        flagcxGroupWaitEnd(previous);
        EXPECT_TRUE(scope.groupDetached);
        EXPECT_FALSE(scope.timedOut);
      } else {
        EXPECT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
      }
      EXPECT_EQ(a->detached, scoped);
      EXPECT_EQ(groupDepth, 0);
      EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxRemoteError);

      // A zero-count failure left by a different owner must not poison B.
      ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
      ASSERT_EQ(post(b, false), flagcxSuccess);
      auto *previous = flagcxGroupWaitBegin(&scope, UINT64_MAX);
      scope.detachOwner = b;
      EXPECT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
      flagcxGroupWaitEnd(previous);
      EXPECT_FALSE(scope.groupDetached);
      EXPECT_EQ(buffers(b).at(0)->unboundBuffer->waits, 1);
      EXPECT_EQ(glooAdaptorCommDestroy(b), flagcxSuccess);
      EXPECT_EQ(failed->cnt, 0);
      EXPECT_EQ(failed->unboundBuffer->waits, 0);
      EXPECT_EQ(HostCleanupProbe::backing.count(failed->staging.buffer), 1u);
      // Only the fake transport can prove that no request is outstanding.
      a->sendUncertain = a->recvUncertain = a->detached = false;
      EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxSuccess);
    }
  }
}

TEST_F(HostStagingCleanup, GlooIsolatesAmbiguousPostsBeforeEitherWait) {
  using namespace GlooStagingContract;
  for (int recv : {0, 1}) {
    auto *a = HostCleanupProbe::makeOwner();
    auto *b = HostCleanupProbe::makeOwner();
    auto submit = [](HostCleanupProbe::Owner *owner, int direction) {
      void *ptr = nullptr;
      EXPECT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, sizeof(int), direction),
                flagcxSuccess);
      return direction ? glooAdaptorRecv(ptr, 1, flagcxInt, 1, owner, nullptr)
                       : glooAdaptorSend(ptr, 1, flagcxInt, 1, owner, nullptr);
    };
    ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
    ASSERT_EQ(submit(a, 0), flagcxSuccess);
    ASSERT_EQ(submit(a, 1), flagcxSuccess);
    auto *sender = a->base->sendBuffers.at(0).get();
    auto *receiver = a->base->recvBuffers.at(0).get();
    if (recv)
      receiver->unboundBuffer->failRecv = true;
    else
      sender->unboundBuffer->failSend = true;
    ASSERT_EQ(submit(a, recv), flagcxRemoteError);

    flagcxGroupWait scope{};
    auto *previous = flagcxGroupWaitBegin(&scope, UINT64_MAX);
    scope.detachOwner = a;
    EXPECT_EQ(glooAdaptorGroupEnd(), flagcxRemoteError);
    flagcxGroupWaitEnd(previous);
    ASSERT_TRUE(scope.groupDetached);
    EXPECT_FALSE(scope.timedOut);
    EXPECT_EQ(groupDepth, 0);
    EXPECT_TRUE(a->sendUncertain && a->recvUncertain);
    EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxRemoteError);

    ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
    ASSERT_EQ(submit(b, 0), flagcxSuccess);
    ASSERT_EQ(submit(b, 1), flagcxSuccess);
    ASSERT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
    EXPECT_EQ(b->base->sendBuffers.at(0)->unboundBuffer->waits, 1);
    EXPECT_EQ(b->base->recvBuffers.at(0)->unboundBuffer->waits, 1);
    EXPECT_EQ(glooAdaptorCommDestroy(b), flagcxSuccess);
    for (auto *buff : {sender, receiver}) {
      EXPECT_EQ(buff->unboundBuffer->waits, 0);
      EXPECT_EQ(buff->cnt, 1);
      EXPECT_EQ(buff->staging.offset, sizeof(int));
      EXPECT_EQ(HostCleanupProbe::backing.count(buff->staging.buffer), 1u);
    }
    // Only the fake transport can certify completion for fixture teardown.
    sender->cnt = receiver->cnt = 0;
    a->sendUncertain = a->recvUncertain = a->detached = false;
    EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxSuccess);
  }
}

TEST_F(HostStagingCleanup, GlooIsolatesOnlyUnconfirmedParticipants) {
  using namespace GlooStagingContract;
  auto *a = HostCleanupProbe::makeOwner();
  auto *b = HostCleanupProbe::makeOwner();
  ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  for (auto *owner : {a, b}) {
    void *ptr = nullptr;
    ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, sizeof(int), 0),
              flagcxSuccess);
    ASSERT_EQ(glooAdaptorSend(ptr, 1, flagcxInt, 1, owner, nullptr),
              flagcxSuccess);
  }
  b->base->sendBuffers.at(0)->unboundBuffer->throwAt = 1;
  flagcxGroupWait scope{};
  auto *previous = flagcxGroupWaitBegin(&scope, UINT64_MAX);
  scope.detachOwner = a;
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxRemoteError);
  flagcxGroupWaitEnd(previous);
  EXPECT_TRUE(scope.groupDetached);
  EXPECT_EQ(groupDepth, 0);
  EXPECT_TRUE(groupParticipants.empty());
  EXPECT_FALSE(a->detached);
  EXPECT_TRUE(b->detached);
  EXPECT_EQ(a->base->sendBuffers.front()->staging.offset, 0u);
  EXPECT_EQ(glooAdaptorCommDestroy(b), flagcxRemoteError);
  ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  void *ptr = nullptr;
  ASSERT_EQ(glooAdaptorGetStagedBuffer(a, &ptr, sizeof(int), 0), flagcxSuccess);
  ASSERT_EQ(glooAdaptorSend(ptr, 1, flagcxInt, 1, a, nullptr), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
  // A post failure can also leave another participant's sends pending.
  auto *c = HostCleanupProbe::makeOwner(), *d = HostCleanupProbe::makeOwner();
  ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGetStagedBuffer(a, &ptr, sizeof(int), 0), flagcxSuccess);
  ASSERT_EQ(glooAdaptorSend(ptr, 1, flagcxInt, 1, a, nullptr), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGetStagedBuffer(c, &ptr, sizeof(int), 0), flagcxSuccess);
  c->base->sendBuffers.front()->unboundBuffer->failSend = true;
  EXPECT_EQ(glooAdaptorSend(ptr, 1, flagcxInt, 1, c, nullptr),
            flagcxRemoteError);
  previous = flagcxGroupWaitBegin(&scope, UINT64_MAX);
  scope.isolationOnly = true;
  scope.detachOwner = d;
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxRemoteError);
  EXPECT_FALSE(scope.groupDetached);
  scope.detachOwner = a;
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxRemoteError);
  flagcxGroupWaitEnd(previous);
  EXPECT_TRUE(scope.groupDetached);
  EXPECT_TRUE(a->detached && c->detached);
  EXPECT_EQ(a->base->sendBuffers.front()->cnt, 1);
  EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxRemoteError);
  ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGetStagedBuffer(d, &ptr, sizeof(int), 0), flagcxSuccess);
  ASSERT_EQ(glooAdaptorSend(ptr, 1, flagcxInt, 1, d, nullptr), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
  EXPECT_EQ(glooAdaptorCommDestroy(d), flagcxSuccess);

  // Only the fake transport can retire the quarantined requests.
  a->base->sendBuffers.front()->cnt = 0;
  a->sendUncertain = a->recvUncertain = false;
  c->sendUncertain = c->recvUncertain = false;
  EXPECT_EQ(glooAdaptorCommDestroy(c), flagcxSuccess);
  EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxSuccess);
  b->base->sendBuffers.front()->cnt = 0;
  b->sendUncertain = b->recvUncertain = false;
  EXPECT_EQ(glooAdaptorCommDestroy(b), flagcxSuccess);
}

TEST_F(HostStagingCleanup, GlooQuarantinesOnlyTheFailedSender) {
  using namespace GlooStagingContract;
  for (int failure = 0; failure < 3; ++failure) {
    auto *owner = HostCleanupProbe::makeOwner();
    void *ptr;
    ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, sizeof(int), 0),
              flagcxSuccess);
    auto *sender = owner->base->sendBuffers.at(0)->unboundBuffer.get();
    sender->interrupted = failure == 0;
    sender->throwAt = failure == 1 ? 1 : 0;
    sender->failSend = failure == 2;
    EXPECT_EQ(glooAdaptorSend(ptr, 1, flagcxInt, 1, owner, nullptr),
              flagcxRemoteError);
    EXPECT_TRUE(owner->sendUncertain);
    EXPECT_EQ(owner->base->sendTags.at(1), sender->failSend ? 0u : 1u);
    EXPECT_EQ(glooAdaptorSend(ptr, 1, flagcxInt, 1, owner, nullptr),
              flagcxRemoteError);
    EXPECT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, sizeof(int), 0),
              flagcxRemoteError);
    ASSERT_EQ(glooAdaptorCommDestroy(owner), flagcxRemoteError);
    EXPECT_EQ(HostCleanupProbe::backing.count(ptr), 1u);

    auto *other = HostCleanupProbe::makeOwner();
    void *first, *next;
    ASSERT_EQ(glooAdaptorGetStagedBuffer(other, &first, sizeof(int), 0),
              flagcxSuccess);
    ASSERT_EQ(glooAdaptorSend(first, 1, flagcxInt, 1, other, nullptr),
              flagcxSuccess);
    ASSERT_EQ(glooAdaptorGetStagedBuffer(other, &next, sizeof(int), 0),
              flagcxSuccess);
    EXPECT_EQ(first, next);
    EXPECT_EQ(glooAdaptorCommDestroy(other), flagcxSuccess);

    // No real outstanding transport request in this fixture.
    owner->sendUncertain = false;
    EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxSuccess);
  }
}

TEST_F(HostStagingCleanup, GlooAmbiguousSendCannotCompletePriorRequest) {
  using namespace GlooStagingContract;
  auto *owner = HostCleanupProbe::makeOwner();
  ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
  void *ptr;
  ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, sizeof(int), 0),
            flagcxSuccess);
  ASSERT_EQ(glooAdaptorSend(ptr, 1, flagcxInt, 1, owner, nullptr),
            flagcxSuccess);
  ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, sizeof(int), 0),
            flagcxSuccess);
  auto *buffer = owner->base->sendBuffers.at(0).get();
  buffer->unboundBuffer->failSend = true;
  EXPECT_EQ(glooAdaptorSend(ptr, 1, flagcxInt, 1, owner, nullptr),
            flagcxRemoteError);
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxRemoteError);
  EXPECT_EQ(buffer->cnt, 1);
  EXPECT_EQ(buffer->unboundBuffer->waits, 0);
  EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxRemoteError);
  // The fake send threw before posting the second request.
  owner->sendUncertain = false;
  EXPECT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
  EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxSuccess);
}

TEST_F(HostStagingCleanup, GlooQuarantinesAnUnconfirmedReceive) {
  using namespace GlooStagingContract;
  for (bool prior : {false, true}) {
    auto *owner = HostCleanupProbe::makeOwner();
    ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
    void *ptr;
    ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, sizeof(int), 1),
              flagcxSuccess);
    if (prior) {
      ASSERT_EQ(glooAdaptorRecv(ptr, 1, flagcxInt, 1, owner, nullptr),
                flagcxSuccess);
      ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, sizeof(int), 1),
                flagcxSuccess);
    }
    auto *buffer = owner->base->recvBuffers.at(0).get();
    buffer->unboundBuffer->failRecv = true;
    EXPECT_EQ(glooAdaptorRecv(ptr, 1, flagcxInt, 1, owner, nullptr),
              flagcxRemoteError);
    EXPECT_EQ(buffer->cnt, prior ? 1 : 0);
    EXPECT_EQ(owner->base->recvTags.at(1), prior ? 1u : 0u);
    EXPECT_EQ(glooAdaptorGroupEnd(), prior ? flagcxRemoteError : flagcxSuccess);
    EXPECT_EQ(buffer->unboundBuffer->waits, 0);
    EXPECT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, sizeof(int), 1),
              flagcxRemoteError);
    EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxRemoteError);
    // Only the fake transport can prove the failing call posted nothing.
    owner->recvUncertain = false;
    if (prior) {
      EXPECT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
    }
    EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxSuccess);
  }
}

TEST_F(HostStagingCleanup, GlooPeerTagsSurviveAsymmetricGroups) {
  using namespace GlooStagingContract;
  auto *owner = HostCleanupProbe::makeOwner();
  auto submit = [&](bool recv, bool grouped, uint32_t first) {
    if (grouped) {
      ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
    }
    for (uint32_t i = 0; i < 2; ++i) {
      if (!grouped) {
        ASSERT_EQ(glooAdaptorGroupStart(), flagcxSuccess);
      }
      void *ptr;
      ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, sizeof(int), recv),
                flagcxSuccess);
      auto status = recv
                        ? glooAdaptorRecv(ptr, 1, flagcxInt, 1, owner, nullptr)
                        : glooAdaptorSend(ptr, 1, flagcxInt, 1, owner, nullptr);
      ASSERT_EQ(status, flagcxSuccess);
      auto &buffers =
          recv ? owner->base->recvBuffers : owner->base->sendBuffers;
      EXPECT_EQ(buffers.at(0)->unboundBuffer->tag, first + i);
      if (!grouped) {
        ASSERT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
      }
    }
    if (grouped) {
      ASSERT_EQ(glooAdaptorGroupEnd(), flagcxSuccess);
    }
  };
  submit(false, false, 0);
  submit(true, true, 0);
  submit(false, true, 2);
  submit(true, false, 2);
  std::weak_ptr<HostCleanupProbe::Context> context = owner->base;
  EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxSuccess);
  EXPECT_TRUE(context.expired());
}

TEST_F(HostStagingCleanup, GlooPeerTagsAndSendRecvSelectionArePerOwner) {
  using namespace GlooStagingContract;
  auto *a = HostCleanupProbe::makeOwner(), *b = HostCleanupProbe::makeOwner();
  void *aSend, *aRecv, *bSend, *bRecv;
  ASSERT_EQ(glooAdaptorGetStagedBuffer(a, &aSend, 64, 0), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGetStagedBuffer(b, &bSend, 64, 0), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGetStagedBuffer(a, &aRecv, 64, 1), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGetStagedBuffer(b, &bRecv, 64, 1), flagcxSuccess);
  EXPECT_EQ(glooAdaptorSend(aSend, 1, flagcxInt, 1, a, nullptr), flagcxSuccess);
  EXPECT_EQ(glooAdaptorSend(bSend, 1, flagcxInt, 1, b, nullptr), flagcxSuccess);
  EXPECT_EQ(a->base->sendBuffers.at(0)->unboundBuffer->tag, 0u);
  EXPECT_EQ(b->base->sendBuffers.at(0)->unboundBuffer->tag, 0u);
  EXPECT_EQ(glooAdaptorRecv(aRecv, 1, flagcxInt, 1, a, nullptr), flagcxSuccess);
  EXPECT_EQ(glooAdaptorRecv(bRecv, 1, flagcxInt, 1, b, nullptr), flagcxSuccess);
  EXPECT_EQ(a->base->recvBuffers.at(0)->unboundBuffer->receives, 1);
  EXPECT_EQ(b->base->recvBuffers.at(0)->unboundBuffer->receives, 1);
  EXPECT_EQ(glooAdaptorSend(bSend, 1, flagcxInt, 1, a, nullptr),
            flagcxInvalidArgument);
  EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxSuccess);
  EXPECT_EQ(b->base->sendTags.count(1), 1u);
  EXPECT_EQ(b->base->recvTags.count(1), 1u);
  EXPECT_EQ(glooAdaptorCommDestroy(b), flagcxSuccess);
}

namespace BootstrapStagingContract {
struct flagcxInnerComm {
  void *base;
  struct hostStagingPool *staging;
};
using flagcxInnerComm_t = flagcxInnerComm *;
static auto *deviceAdaptor = &HostCleanupProbe::stagingDevice;
using hostStagingList = HostCleanupProbe::StagingList<hostStagedBuffer *>;
struct bootstrapCollState {
  int rank, nranks;
};
struct bootstrapState {
  bootstrapCollState coll;
  int received[3];
};
static bootstrapCollState *unwrapCollState(bootstrapState *s) {
  return &s->coll;
}
static constexpr int BOOTSTRAP_TAG_BROADCAST = 7;
static flagcxResult_t bootstrapSend(bootstrapState *s, int peer, int,
                                    void *data, size_t bytes) {
  if (bytes != sizeof(int))
    return flagcxInvalidArgument;
  memcpy(&s->received[peer], data, bytes);
  return flagcxSuccess;
}
static flagcxResult_t bootstrapRecv(bootstrapState *, int, int, void *,
                                    size_t) {
  return flagcxInvalidUsage;
}
#include "adaptor-contracts/bootstrap_staging.h"
} // namespace BootstrapStagingContract

TEST(BootstrapHostStaging, BroadcastUsesOneRootInputForEveryPeer) {
  for (int root : {0, 2}) {
    BootstrapStagingContract::bootstrapState state{{root, 3}, {}};
    int input[] = {7, 98, 99};
    ASSERT_EQ(BootstrapStagingContract::BroadcastBootstrap(
                  &state, input, &state.received[root], 1, flagcxInt, root),
              flagcxSuccess);
    for (int value : state.received)
      EXPECT_EQ(value, 7);
  }
}

TEST(BootstrapHostStaging, OwnerIsolationKeepsBorrowedBootstrapAlive) {
  using namespace BootstrapStagingContract;
  auto *a = (BootstrapStagingContract::flagcxInnerComm_t)calloc(
      1, sizeof(BootstrapStagingContract::flagcxInnerComm));
  auto *b = (BootstrapStagingContract::flagcxInnerComm_t)calloc(
      1, sizeof(BootstrapStagingContract::flagcxInnerComm));
  int bootstrap = 42;
  a->base = b->base = &bootstrap;
  void *pa, *pb, *again;
  ASSERT_EQ(bootstrapAdaptorGetStagedBuffer(a, &pa, 64, 0), flagcxSuccess);
  ASSERT_EQ(bootstrapAdaptorGetStagedBuffer(b, &pb, 64, 0), flagcxSuccess);
  EXPECT_NE(pa, pb);
  HostCleanupProbe::device.freeResult = flagcxInProgress;
  EXPECT_EQ(bootstrapAdaptorCommFinalize(a), flagcxInProgress);
  HostCleanupProbe::device.freeResult = flagcxSuccess;
  EXPECT_EQ(HostCleanupProbe::backing.count(pa), 1u);
  EXPECT_EQ(bootstrapAdaptorCommFinalize(a), flagcxSuccess);
  EXPECT_EQ(HostCleanupProbe::backing.count(pa), 0u);
  EXPECT_EQ(a->base, &bootstrap);
  EXPECT_EQ(bootstrapAdaptorCommDestroy(a), flagcxSuccess);
  ASSERT_EQ(b->staging->sendBuffers.size(), 1u);
  EXPECT_EQ(bootstrapAdaptorGetStagedBuffer(b, &again, 64, 0), flagcxSuccess);
  EXPECT_EQ(again, pb);
  EXPECT_EQ(bootstrapAdaptorCommDestroy(b), flagcxSuccess);
  EXPECT_TRUE(HostCleanupProbe::backing.empty());
  EXPECT_EQ(bootstrap, 42);
}

template <class Owner, class Stage>
static void checkGroupedSlots(Owner owner, Owner other, Stage stage,
                              flagcxResult_t (*finalize)(Owner),
                              flagcxResult_t (*start)(),
                              flagcxResult_t (*end)()) {
  void *first, *second, *reused;
  ASSERT_EQ(start(), flagcxSuccess);
  ASSERT_EQ(stage(owner, &first, 4, flagcxHostStageRecv), flagcxSuccess);
  memset(first, 1, 4);
  ASSERT_EQ(start(), flagcxSuccess);
  void *otherFirst = nullptr;
  ASSERT_EQ(stage(other, &otherFirst, 4, flagcxHostStageRecv), flagcxSuccess);
  ASSERT_NE(first, otherFirst);
  memset(otherFirst, 5, 4);
  void *scratch = nullptr;
  for (int i = 0; i < 32; ++i) {
    void *output;
    ASSERT_EQ(stage(owner, &output, 4, flagcxHostStageCollectiveOutput),
              flagcxSuccess);
    if (i == 0)
      scratch = output;
    EXPECT_EQ(output, scratch);
    memset(output, 3, 4);
  }
  ASSERT_EQ(end(), flagcxSuccess);
  EXPECT_EQ(finalize(owner), flagcxInProgress);
  EXPECT_EQ(finalize(other), flagcxInProgress);
  ASSERT_EQ(stage(owner, &second, 4, flagcxHostStageRecv), flagcxSuccess);
  EXPECT_EQ(second, scratch);
  memset(second, 2, 4);
  ASSERT_EQ(stage(owner, &scratch, 4, flagcxHostStageCollectiveOutput),
            flagcxSuccess);
  memset(scratch, 4, 4);
  EXPECT_EQ(*static_cast<char *>(first), 1);
  EXPECT_EQ(*static_cast<char *>(second), 2);
  ASSERT_EQ(end(), flagcxSuccess);
  ASSERT_EQ(stage(owner, &reused, 4, 1), flagcxSuccess);
  EXPECT_EQ(first, reused);
  EXPECT_EQ(*static_cast<char *>(otherFirst), 5);
  ASSERT_EQ(stage(other, &reused, 4, flagcxHostStageRecv), flagcxSuccess);
  EXPECT_EQ(otherFirst, reused);
  EXPECT_EQ(end(), flagcxInvalidUsage);
}

TEST_F(HostStagingCleanup, MpiReservesDistinctGroupedReceives) {
  using namespace MpiStagingContract;
  auto *owner = HostCleanupProbe::makeOwner();
  auto *other = HostCleanupProbe::makeOwner();
  checkGroupedSlots(owner, other, mpiAdaptorGetStagedBuffer,
                    mpiAdaptorCommFinalize, mpiAdaptorGroupStart,
                    mpiAdaptorGroupEnd);
  EXPECT_EQ(mpiAdaptorCommDestroy(other), flagcxSuccess);
  EXPECT_EQ(mpiAdaptorCommDestroy(owner), flagcxSuccess);
}

TEST(BootstrapHostStaging, ReservesDistinctGroupedReceives) {
  using namespace BootstrapStagingContract;
  auto *owner = (BootstrapStagingContract::flagcxInnerComm_t)calloc(
      1, sizeof(BootstrapStagingContract::flagcxInnerComm));
  int state;
  owner->base = &state;
  auto *other =
      (BootstrapStagingContract::flagcxInnerComm_t)calloc(1, sizeof(*owner));
  other->base = &state;
  checkGroupedSlots(owner, other, bootstrapAdaptorGetStagedBuffer,
                    bootstrapAdaptorCommFinalize, bootstrapAdaptorGroupStart,
                    bootstrapAdaptorGroupEnd);
  EXPECT_EQ(bootstrapAdaptorCommDestroy(other), flagcxSuccess);
  EXPECT_EQ(bootstrapAdaptorCommDestroy(owner), flagcxSuccess);
}

template <typename Owner, typename List, typename Stage>
static void checkHostAllocationFailure(Owner *owner, List &buffers, Stage stage,
                                       int kind) {
  auto &device = HostCleanupProbe::device;
  const int before = device.allocations;
  ASSERT_TRUE(buffers.empty());
  List().swap(buffers);
  void *ptr = nullptr;
  buffers.failGrowth = true;
  EXPECT_EQ(stage(owner, &ptr, 64, kind), flagcxSystemError);
  buffers.failGrowth = false;
  EXPECT_EQ(device.allocations, before);
  EXPECT_TRUE(buffers.empty());
  EXPECT_EQ(ptr, nullptr);

  device.failAlloc = true;
  EXPECT_EQ(stage(owner, &ptr, 64, kind), flagcxSystemError);
  device.failAlloc = false;
  EXPECT_TRUE(buffers.empty());

  device.failAfterAlloc = true;
  EXPECT_EQ(stage(owner, &ptr, 64, kind), flagcxSystemError);
  EXPECT_TRUE(HostCleanupProbe::backing.empty());
  EXPECT_TRUE(buffers.empty());
  // Failed rollback must retain the allocation for cleanup only.
  device.freeResult = flagcxInProgress;
  EXPECT_EQ(stage(owner, &ptr, 64, kind), flagcxSystemError);
  device.freeResult = flagcxSuccess;
  device.failAfterAlloc = false;
  EXPECT_EQ(ptr, nullptr);
  ASSERT_EQ(buffers.size(), 1u);
  auto *retained = buffers.front()->buffer;
  EXPECT_EQ(HostCleanupProbe::backing.count(retained), 1u);

  ASSERT_EQ(stage(owner, &ptr, 64, kind), flagcxSuccess);
  EXPECT_NE(ptr, retained);
  const int acquired = device.allocations;
  void *again = nullptr;
  EXPECT_EQ(stage(owner, &again, 64, kind), flagcxSuccess);
  EXPECT_EQ(again, ptr);
  EXPECT_EQ(device.allocations, acquired);
}

TEST_F(HostStagingCleanup, MpiStagingAllocationFailure) {
  using namespace MpiStagingContract;
  for (int kind : {flagcxHostStageSend, flagcxHostStageRecv}) {
    auto *owner = HostCleanupProbe::makeOwner();
    auto *pool = new MpiStagingContract::hostStagingPool;
    owner->base->staging = pool;
    auto &buffers =
        kind == flagcxHostStageSend ? pool->sendBuffers : pool->recvBuffers;
    checkHostAllocationFailure(owner, buffers, mpiAdaptorGetStagedBuffer, kind);
    EXPECT_EQ(mpiAdaptorCommFinalize(owner), flagcxSuccess);
    EXPECT_EQ(owner->base, nullptr);
    EXPECT_EQ(mpiAdaptorCommDestroy(owner), flagcxSuccess);
    EXPECT_TRUE(HostCleanupProbe::backing.empty());
  }
}

TEST_F(HostStagingCleanup, BootstrapStagingAllocationFailure) {
  using namespace BootstrapStagingContract;
  for (int kind : {flagcxHostStageSend, flagcxHostStageRecv}) {
    int state;
    auto *owner = (BootstrapStagingContract::flagcxInnerComm_t)calloc(
        1, sizeof(BootstrapStagingContract::flagcxInnerComm));
    owner->base = &state;
    auto *pool = new BootstrapStagingContract::hostStagingPool;
    owner->staging = pool;
    auto &buffers =
        kind == flagcxHostStageSend ? pool->sendBuffers : pool->recvBuffers;
    checkHostAllocationFailure(owner, buffers, bootstrapAdaptorGetStagedBuffer,
                               kind);
    EXPECT_EQ(bootstrapAdaptorCommFinalize(owner), flagcxSuccess);
    EXPECT_EQ(owner->staging, nullptr);
    EXPECT_EQ(bootstrapAdaptorCommDestroy(owner), flagcxSuccess);
    EXPECT_TRUE(HostCleanupProbe::backing.empty());
  }
}

TEST_F(HostStagingCleanup, GlooReduceScatterReportsUnsupported) {
  EXPECT_EQ(GlooStagingContract::glooAdaptorReduceScatter(
                nullptr, nullptr, 0, flagcxFloat, flagcxSum, nullptr, nullptr),
            flagcxNotSupported);
}

TEST_F(HostStagingCleanup, GlooRollsBackFailedStagingAcquisition) {
  using namespace GlooStagingContract;
  auto *owner = HostCleanupProbe::makeOwner();
  void *ptr = nullptr;
  ASSERT_TRUE(owner->base->sendBuffers.empty());
  owner->base->sendBuffers.failGrowth = true;
  EXPECT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, 1, 0), flagcxSystemError);
  owner->base->sendBuffers.failGrowth = false;
  HostCleanupProbe::device.failAlloc = true;
  EXPECT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, 1, 0), flagcxSystemError);
  HostCleanupProbe::device.failAlloc = false;
  HostCleanupProbe::device.failAfterAlloc = true;
  EXPECT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, 1, 0), flagcxSystemError);
  HostCleanupProbe::device.failAfterAlloc = false;
  owner->base->failAfterRegistration = true;
  EXPECT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, 1, 0), flagcxSystemError);
  owner->base->failAfterRegistration = false;
  EXPECT_EQ(HostCleanupProbe::nativeFreed, 1);
  EXPECT_TRUE(HostCleanupProbe::backing.empty());
  EXPECT_TRUE(owner->base->sendBuffers.empty());
  EXPECT_EQ(ptr, nullptr);
  EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxSuccess);
}

TEST_F(HostStagingCleanup, GlooQuarantinesFailedRegistrationUntilFreeSucceeds) {
  using namespace GlooStagingContract;
  for (int recv : {0, 1}) {
    auto *owner = HostCleanupProbe::makeOwner();
    void *ptr = nullptr;
    owner->base->failRegistration = true;
    EXPECT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, 1, recv),
              flagcxInternalError);
    EXPECT_TRUE(HostCleanupProbe::backing.empty());
    HostCleanupProbe::device.freeResult = flagcxInProgress;
    EXPECT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, 1, recv),
              flagcxInternalError);
    HostCleanupProbe::device.freeResult = flagcxSuccess;
    ASSERT_EQ(HostCleanupProbe::backing.size(), 1u);
    auto *pending = *HostCleanupProbe::backing.begin();
    EXPECT_EQ(glooFindStagedBuffer(owner, pending, 1, recv), nullptr);
    owner->base->failRegistration = false;
    ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, 1, recv), flagcxSuccess);
    EXPECT_NE(ptr, pending);
    EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxSuccess);
    EXPECT_TRUE(HostCleanupProbe::backing.empty());
    EXPECT_EQ(HostCleanupProbe::nativeFreed, recv + 1);
  }
}

TEST_F(HostStagingCleanup,
       GlooRetriesFailedFreeWithoutReleasingTheRegistrationTwice) {
  using namespace GlooStagingContract;
  auto *owner = HostCleanupProbe::makeOwner();
  void *ptr;
  ASSERT_EQ(glooAdaptorGetStagedBuffer(owner, &ptr, 1, 1), flagcxSuccess);
  HostCleanupProbe::device.freeResult = flagcxUnhandledDeviceError;
  EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxUnhandledDeviceError);
  HostCleanupProbe::device.freeResult = flagcxSuccess;
  EXPECT_EQ(HostCleanupProbe::nativeFreed, 1);
  EXPECT_EQ(HostCleanupProbe::backing.count(ptr), 1u);
  EXPECT_EQ(glooAdaptorCommDestroy(owner), flagcxSuccess);
  EXPECT_EQ(HostCleanupProbe::nativeFreed, 1);
}
