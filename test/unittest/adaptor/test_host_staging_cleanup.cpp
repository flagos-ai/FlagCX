#include "adaptor.h"
#include "alloc.h"
#include "flagcx.h"
#include "flagcx_ccl_adaptor.h"
#include "global_comm.h"
#include "utils.h"
#include <algorithm>
#include <chrono>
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

namespace HostCleanupProbe {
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
struct NativeBuffer {
  void *allocation;
  int sends = 0, receives = 0;
  uint32_t tag = 0;
  explicit NativeBuffer(void *p) : allocation(p) {}
  ~NativeBuffer() {
    EXPECT_EQ(backing.count(allocation), 1u)
        << "backing freed before native registration";
    nativeFreed++;
  }
  void send(int, uint32_t value, size_t, size_t) {
    sends++;
    tag = value;
  }
  void recv(int, uint32_t value, size_t, size_t) {
    receives++;
    tag = value;
  }
  void waitSend(std::chrono::milliseconds) {}
  void waitRecv(std::chrono::milliseconds) {}
};
struct Context {
  ~Context() { contextsFreed++; }
  std::unique_ptr<NativeBuffer> createUnboundBuffer(void *p, size_t) {
    return std::unique_ptr<NativeBuffer>(new NativeBuffer(p));
  }
};
struct Owner {
  std::shared_ptr<Context> base;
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
static int groupDepth;
using flagcxInnerComm_t = HostCleanupProbe::Owner *;
static auto *deviceAdaptor = &HostCleanupProbe::device;
struct stagedBuffer {
  flagcxInnerComm_t owner;
  size_t offset, size;
  void *buffer;
};
using stagedBuffer_t = stagedBuffer *;
using hostStagingList = HostCleanupProbe::StagingList<stagedBuffer_t>;
static hostStagingList sendStagedBufferList, recvStagedBufferList;
static void free(void *p) { HostCleanupProbe::release(p); }
#include "adaptor-contracts/mpi_staging.h"
} // namespace MpiStagingContract

namespace GlooStagingContract {
using flagcxInnerComm_t = HostCleanupProbe::Owner *;
struct stagedBuffer {
  flagcxInnerComm_t owner;
  int offset, size, cnt;
  void *buffer;
  HostCleanupProbe::NativeBuffer *unboundBuffer;
};
using stagedBuffer_t = stagedBuffer *;
using bufferPtr = std::unique_ptr<HostCleanupProbe::NativeBuffer>;
static std::vector<stagedBuffer_t> sendStagedBufferList, recvStagedBufferList;
static std::vector<bufferPtr> unboundBufferStorage;
static std::map<std::pair<flagcxInnerComm_t, int>, uint32_t> sendPeerTags,
    recvPeerTags;
static int groupDepth;
static constexpr std::chrono::milliseconds flagcxGlooDefaultTimeout(10);
static void *malloc(size_t size) {
  return HostCleanupProbe::allocateBacking(size);
}
static void free(void *p) { HostCleanupProbe::release(p); }
#define GLOO_ADAPTOR_MAX_STAGED_BUFFER_SIZE (8 * 1024 * 1024)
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
    EXPECT_EQ(finalize(a), flagcxSuccess);
    EXPECT_EQ(HostCleanupProbe::backing.size(), 2u);
    EXPECT_EQ(HostCleanupProbe::backing.count(bSend), 1u);
    EXPECT_EQ(HostCleanupProbe::backing.count(bRecv), 1u);
    EXPECT_EQ(destroy(a), flagcxSuccess);
    EXPECT_EQ(stage(b, &again, 64, 0), flagcxSuccess);
    EXPECT_EQ(again, bSend);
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
  EXPECT_EQ(HostCleanupProbe::nativeFreed, 4);
}
TEST_F(HostStagingCleanup, GlooPendingOperationRetainsContextAndBuffers) {
  using namespace GlooStagingContract;
  auto *a = HostCleanupProbe::makeOwner(), *b = HostCleanupProbe::makeOwner();
  void *aSend, *bSend;
  ASSERT_EQ(glooAdaptorGetStagedBuffer(a, &aSend, 64, 0), flagcxSuccess);
  ASSERT_EQ(glooAdaptorGetStagedBuffer(b, &bSend, 64, 0), flagcxSuccess);
  groupDepth = 1;
  ASSERT_EQ(glooAdaptorSend(aSend, 1, flagcxInt, 1, a, nullptr), flagcxSuccess);
  EXPECT_EQ(sendStagedBufferList[0]->unboundBuffer->sends, 1);
  EXPECT_EQ(sendStagedBufferList[1]->unboundBuffer->sends, 0);
  EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxInProgress);
  EXPECT_EQ(a->base != nullptr, true);
  EXPECT_EQ(HostCleanupProbe::nativeFreed, 0);
  sendStagedBufferList[0]->cnt = 0; // Simulate retired fake SDK requests.
  groupDepth = 0;
  EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxSuccess);
  EXPECT_EQ(HostCleanupProbe::backing.count(bSend), 1u);
  EXPECT_EQ(glooAdaptorCommDestroy(b), flagcxSuccess);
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
  EXPECT_EQ(sendStagedBufferList[0]->unboundBuffer->tag, 0u);
  EXPECT_EQ(sendStagedBufferList[1]->unboundBuffer->tag, 0u);
  EXPECT_EQ(glooAdaptorRecv(aRecv, 1, flagcxInt, 1, a, nullptr), flagcxSuccess);
  EXPECT_EQ(glooAdaptorRecv(bRecv, 1, flagcxInt, 1, b, nullptr), flagcxSuccess);
  EXPECT_EQ(recvStagedBufferList[0]->unboundBuffer->receives, 1);
  EXPECT_EQ(recvStagedBufferList[1]->unboundBuffer->receives, 1);
  EXPECT_EQ(glooAdaptorSend(bSend, 1, flagcxInt, 1, a, nullptr),
            flagcxInvalidArgument);
  EXPECT_EQ(glooAdaptorCommDestroy(a), flagcxSuccess);
  EXPECT_EQ(sendPeerTags.count({b, 1}), 1u);
  EXPECT_EQ(recvPeerTags.count({b, 1}), 1u);
  EXPECT_EQ(glooAdaptorCommDestroy(b), flagcxSuccess);
}

namespace BootstrapStagingContract {
static int groupDepth;
struct flagcxInnerComm {
  void *base;
};
using flagcxInnerComm_t = flagcxInnerComm *;
static auto *deviceAdaptor = &HostCleanupProbe::device;
struct stagedBuffer {
  flagcxInnerComm_t owner;
  size_t offset, size;
  void *buffer;
};
using stagedBuffer_t = stagedBuffer *;
using hostStagingList = HostCleanupProbe::StagingList<stagedBuffer_t>;
static hostStagingList sendStagedBufferList, recvStagedBufferList;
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
  ASSERT_EQ(sendStagedBufferList.size(), 1u);
  EXPECT_EQ(bootstrapAdaptorGetStagedBuffer(b, &again, 64, 0), flagcxSuccess);
  EXPECT_EQ(again, pb);
  EXPECT_EQ(bootstrapAdaptorCommDestroy(b), flagcxSuccess);
  EXPECT_TRUE(sendStagedBufferList.empty());
  EXPECT_EQ(bootstrap, 42);
}

template <class Owner, class Stage>
static void checkGroupedSlots(Owner owner, Stage stage,
                              flagcxResult_t (*start)(),
                              flagcxResult_t (*end)()) {
  void *first, *second, *reused;
  ASSERT_EQ(start(), flagcxSuccess);
  ASSERT_EQ(stage(owner, &first, 4, flagcxHostStageRecv), flagcxSuccess);
  memset(first, 1, 4);
  ASSERT_EQ(start(), flagcxSuccess);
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
}

TEST_F(HostStagingCleanup, MpiReservesDistinctGroupedReceives) {
  using namespace MpiStagingContract;
  auto *owner = HostCleanupProbe::makeOwner();
  checkGroupedSlots(owner, mpiAdaptorGetStagedBuffer, mpiAdaptorGroupStart,
                    mpiAdaptorGroupEnd);
  EXPECT_EQ(mpiAdaptorCommDestroy(owner), flagcxSuccess);
}

TEST(BootstrapHostStaging, ReservesDistinctGroupedReceives) {
  using namespace BootstrapStagingContract;
  auto *owner = (BootstrapStagingContract::flagcxInnerComm_t)calloc(
      1, sizeof(BootstrapStagingContract::flagcxInnerComm));
  int state;
  owner->base = &state;
  checkGroupedSlots(owner, bootstrapAdaptorGetStagedBuffer,
                    bootstrapAdaptorGroupStart, bootstrapAdaptorGroupEnd);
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
    auto &buffers = kind == flagcxHostStageSend ? sendStagedBufferList
                                                : recvStagedBufferList;
    checkHostAllocationFailure(owner, buffers, mpiAdaptorGetStagedBuffer, kind);
    EXPECT_EQ(mpiAdaptorCommDestroy(owner), flagcxSuccess);
    EXPECT_TRUE(buffers.empty());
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
    auto &buffers = kind == flagcxHostStageSend ? sendStagedBufferList
                                                : recvStagedBufferList;
    checkHostAllocationFailure(owner, buffers, bootstrapAdaptorGetStagedBuffer,
                               kind);
    EXPECT_EQ(bootstrapAdaptorCommDestroy(owner), flagcxSuccess);
    EXPECT_TRUE(buffers.empty());
    EXPECT_TRUE(HostCleanupProbe::backing.empty());
  }
}
