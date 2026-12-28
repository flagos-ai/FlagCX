/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Host-only tests for Device API communicator cleanup ownership.
 ************************************************************************/

#include "adaptor.h"
#include "alloc.h"
#include "bootstrap.h"
#include "dev_api_backend.h"
#include "device_api/completion_word.h"
#include "device_api/flagcx_device.h"

// The host test instantiates the default trait on every vendor build.
#include "device_api/default_platform_traits.h"
#include "flagcx_hetero.h"
#include "flagcx_kernel_internal.h"
#include "flagcx_net_adaptor.h"
#include "global_comm.h"
#include "group_runner.h"
#include "mem_alloc_registry.h"
#include "onesided.h"
#include "proxy.h"
#include "sym_heap.h"

#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

static constexpr size_t kLegacyRequirementsSize =
    offsetof(flagcxDevCommRequirements, intraScratchBytes);
static_assert(kLegacyRequirementsSize == 40,
              "flagcxDevCommRequirements legacy ABI size changed");
static_assert(offsetof(flagcxDevCommRequirements, intraMulticast) == 0,
              "flagcxDevCommRequirements legacy ABI offset changed");
static_assert(offsetof(flagcxDevCommRequirements, barrierCount) == 4,
              "flagcxDevCommRequirements legacy ABI offset changed");
static_assert(offsetof(flagcxDevCommRequirements, interForceEnable) == 24,
              "flagcxDevCommRequirements legacy ABI offset changed");
static_assert(offsetof(flagcxDevCommRequirements, interCounterCount) == 36,
              "flagcxDevCommRequirements legacy ABI offset changed");
static_assert(offsetof(flagcxDevCommRequirements, intraScratchBytes) == 40,
              "new requirements fields must follow the frozen ABI prefix");

TEST(DeviceApiLsaHostTest, WindowUsesCommunicatorStrideAndPeerUserOffset) {
  typedef CommTraits<DefaultBackend<DefaultPlatform>> Traits;
  flagcxSymRankLayout layouts[2] = {{8192, 0, 1024, 0, 1},
                                    {8192, 4096, 1024, 1, 1}};
  flagcxSymWindow state = {};
  state.hasFlatMapping = true;
  state.flatBase = reinterpret_cast<void *>(static_cast<uintptr_t>(0x100000));
  state.slotStride = 65536;
  state.rankLayouts = layouts;
  flagcxWindow hostWindow = {};
  hostWindow.isSymmetricDefault = 1;
  hostWindow.defaultBase = &state;

  Traits::Window deviceWindow = {};
  deviceWindow.populateFromHost(&hostWindow, nullptr, 1024, 0, 2, 7, 0x200000,
                                nullptr, nullptr);
  Traits::SymPeerLayout peerLayouts[2] = {{0, 1024}, {4096, 1024}};
  deviceWindow.symPeerLayouts = peerLayouts;
  Traits::Team team = {2, 0, 1};
  EXPECT_EQ(deviceWindow.getPeerPointer(128, team, 1),
            reinterpret_cast<void *>(
                static_cast<uintptr_t>(0x100000 + 65536 + 4096 + 128)));
  EXPECT_EQ(deviceWindow.getPeerPointer(1024, team, 1), nullptr);
  EXPECT_EQ(deviceWindow.getMrIndex(), 7);
}

TEST(DeviceApiLsaHostTest, IpcSubviewAddsDisplacementForEveryPointerAccessor) {
  using Traits = CommTraits<DefaultBackend<DefaultPlatform>>;
  char local[128] = {}, peer[128] = {};
  void *peers[] = {local, peer};
  flagcxSymWindow sym = {};
  sym.localBase = local;
  flagcxWindow hostWindow = {};
  hostWindow.isSymmetricDefault = true;
  hostWindow.defaultBase = &sym;
  Traits::Window view = {};
  Traits::SymPeerLayout limits[] = {{0, sizeof(local)}, {0, 40}};
  view.populateFromHost(&hostWindow, local + 32, 8, 0, 2, -1, 0, peers, limits);
  Traits::Team team = {2, 0, 1};
  EXPECT_EQ(view.getLocalPointer(7), local + 39);
  EXPECT_EQ(view.getIntraPointer(7, 1), peer + 39);
  EXPECT_EQ(view.getPeerPointer(7, team, 1), peer + 39);
  EXPECT_EQ(view.getLocalPointer(8), nullptr);
  EXPECT_EQ(view.getIntraPointer(8, 1), nullptr);
  EXPECT_TRUE(view.validRange(8, 0, 1));
  EXPECT_FALSE(view.validRange(8, 1, -1));
  limits[1].userSize = 36;
  EXPECT_TRUE(view.validRange(0, 4, 1));
  EXPECT_FALSE(view.validRange(0, 5, 1));
  EXPECT_EQ(view.getIntraPointer(4, 1), nullptr);
  view.populateFromHost(nullptr, local, sizeof(local), 0, 2, -1, 0, peers,
                        limits);
  EXPECT_EQ(view.viewOffset, 0u);
  EXPECT_EQ(view.getIntraPointer(7, 1), peer + 7);
}

namespace {

struct CompletionDefaultsOnly {};
struct Completion32Defaults {
  static constexpr int completionBits = 32;
  static constexpr int defaultCounterBits = 32;
};

struct CompletionTestAtomic {
  template <typename T>
  static T load(T *ptr, flagcxDeviceMemoryOrder_t) {
    return *ptr;
  }
};

static_assert(flagcxBackendCompletionBits<CompletionDefaultsOnly>::value == 64,
              "vendor signal default changed");
static_assert(flagcxBackendDefaultCounterBits<CompletionDefaultsOnly>::value ==
                  56,
              "vendor counter default changed");
static_assert(flagcxBackendCompletionBits<Completion32Defaults>::value == 32,
              "32-bit completion default not selected");
static_assert(flagcxBackendDefaultCounterBits<Completion32Defaults>::value ==
                  32,
              "32-bit counter default not selected");

TEST(CompletionDomainTest, ThirtyTwoBitArithmeticWrapsExplicitly) {
  using Storage = DefaultCompletionStorage<uint32_t>;

  Storage::validateBits(32);
  EXPECT_EQ(Storage::completionValue(UINT32_MAX), UINT32_MAX);
  EXPECT_EQ(Storage::advance(UINT32_MAX, 1), 0u);
  EXPECT_EQ(Storage::advance(UINT32_MAX - 1, 1), UINT32_MAX);
}

TEST(CompletionDomainTest, ThirtyTwoBitDomainRejectsSixtyFourBitRequests) {
  using Storage = DefaultCompletionStorage<uint32_t>;

  EXPECT_DEATH_IF_SUPPORTED(Storage::validateBits(64), "");
  EXPECT_DEATH_IF_SUPPORTED(Storage::waitBefore(0, UINT32_C(0x80000000)), "");
  EXPECT_DEATH_IF_SUPPORTED(Storage::advance(1, UINT32_C(0x80000000)), "");
}

TEST(CompletionDomainTest, ThirtyTwoBitDirectAndProxySumInDomain) {
  using Storage = DefaultCompletionStorage<uint32_t>;
  uint32_t direct[] = {UINT32_C(0x80000000)};
  uint64_t proxy[] = {UINT64_C(0x80000000)};

  EXPECT_EQ(Storage::loadCompletion<CompletionTestAtomic>(
                direct, proxy, 0, flagcxDeviceMemoryOrderAcquire),
            0u);
}

TEST(CompletionDomainTest, ThirtyTwoBitWaitComparisonHandlesWrap) {
  using Storage = DefaultCompletionStorage<uint32_t>;

  EXPECT_TRUE(Storage::waitBefore(UINT32_MAX, 0u));
  EXPECT_FALSE(Storage::waitBefore(0u, UINT32_MAX));
  EXPECT_FALSE(Storage::waitBefore(7u, 7u));
}

TEST(CompletionDomainTest, SixtyFourBitComparisonKeepsNumericOrdering) {
  using Storage = DefaultCompletionStorage<uint64_t>;

  EXPECT_TRUE(Storage::waitBefore(7u, 8u));
  EXPECT_FALSE(Storage::waitBefore(8u, 7u));
  EXPECT_EQ(Storage::advance(UINT32_MAX, 1), UINT64_C(0x100000000));
}

TEST(PutValueStagingLayoutTest, SeparatesHostAndKernelSlots) {
  size_t kernelBase = 0;
  size_t totalSlots = 0;
  size_t totalBytes = 0;
  ASSERT_TRUE(
      flagcxPutValueStagingLayout(128, 4, FLAGCX_KERNEL_PROXY_PUT_VALUE_SLOTS,
                                  &kernelBase, &totalSlots, &totalBytes));
  EXPECT_EQ(kernelBase, 128u);
  EXPECT_EQ(totalSlots,
            128u + 4u * (size_t)FLAGCX_KERNEL_PROXY_PUT_VALUE_SLOTS);
  EXPECT_EQ(totalBytes, totalSlots * sizeof(uint64_t));

  flagcxDevCommInternal devComm = {};
  devComm.putValueStagingSlotCount = FLAGCX_KERNEL_PROXY_PUT_VALUE_SLOTS;
  devComm.putValueStagingContextCount = 4;
  devComm.putValueStagingKernelBaseSlot = kernelBase;
  devComm.putValueStagingTotalSlotCount = totalSlots;

  uint64_t firstKernelOffset = 0;
  uint64_t lastKernelOffset = 0;
  ASSERT_TRUE(
      flagcxKernelPutValueStagingOffset(&devComm, 0, 0, &firstKernelOffset));
  ASSERT_TRUE(flagcxKernelPutValueStagingOffset(
      &devComm, 3, FLAGCX_KERNEL_PROXY_PUT_VALUE_SLOTS - 1, &lastKernelOffset));
  EXPECT_EQ(firstKernelOffset, 128u * sizeof(uint64_t));
  EXPECT_EQ(lastKernelOffset + sizeof(uint64_t), totalBytes);
}

TEST(PutValueStagingLayoutTest, RejectsOutOfRangeKernelSlots) {
  size_t kernelBase = 0;
  size_t totalSlots = 0;
  size_t totalBytes = 0;
  EXPECT_FALSE(flagcxPutValueStagingLayout(
      INT_MAX, INT_MAX, INT_MAX, &kernelBase, &totalSlots, &totalBytes));

  flagcxDevCommInternal devComm = {};
  devComm.putValueStagingSlotCount = FLAGCX_KERNEL_PROXY_PUT_VALUE_SLOTS;
  devComm.putValueStagingContextCount = 2;
  devComm.putValueStagingKernelBaseSlot = 8;
  devComm.putValueStagingTotalSlotCount =
      8 + 2 * FLAGCX_KERNEL_PROXY_PUT_VALUE_SLOTS;

  uint64_t offset = 0;
  EXPECT_FALSE(flagcxKernelPutValueStagingOffset(&devComm, -1, 0, &offset));
  EXPECT_FALSE(flagcxKernelPutValueStagingOffset(&devComm, 2, 0, &offset));
  EXPECT_FALSE(flagcxKernelPutValueStagingOffset(
      &devComm, 0, FLAGCX_KERNEL_PROXY_PUT_VALUE_SLOTS, &offset));

  devComm.putValueStagingTotalSlotCount--;
  EXPECT_FALSE(flagcxKernelPutValueStagingOffset(
      &devComm, 1, FLAGCX_KERNEL_PROXY_PUT_VALUE_SLOTS - 1, &offset));
}

TEST(WindowAccessTest, WorldAndIntraAddressTheSameLocalSlot) {
  using Traits = CommTraits<DefaultBackend<DefaultPlatform>>;
  char storage[4 * 128] = {};
  Traits::SymPeerLayout layouts[4] = {{0, 64}, {4, 64}, {8, 64}, {12, 64}};
  Traits::Window window{};
  window.mode = Traits::SYMMETRIC;
  window.flatBasePtr = storage;
  window.allocSize = 128;
  window.symPeerLayouts = layouts;
  window.intraRank = 1;
  window.intraSize = 4;
  window.viewOffset = 16;
  window.viewSize = 48;
  Traits::Team world{8, 5, 1}, intra{4, 1, 1};
  for (auto intent : {flagcxDeviceMemoryAccessIntentReadOnly,
                      flagcxDeviceMemoryAccessIntentWriteOnly,
                      flagcxDeviceMemoryAccessIntentReadWrite}) {
    auto expected = storage + 2 * 128 + 8 + 16 + 47;
    EXPECT_EQ(window.getPeerPointer(47, world, 6, intent), expected);
    EXPECT_EQ(window.getPeerPointer(47, intra, 2, intent), expected);
    EXPECT_EQ(window.getIntraPointer(47, 2, intent), expected);
  }
  EXPECT_EQ(window.getPeerPointer(0, world, 2), nullptr);
  EXPECT_EQ(window.getPeerPointer(0, world, 8), nullptr);
  EXPECT_EQ(window.getPeerPointer(0, world, -1), nullptr);
  EXPECT_EQ(window.getIntraPointer(0, 4), nullptr);
  EXPECT_EQ(window.getIntraPointer(
                0, 2, static_cast<flagcxDeviceMemoryAccessIntent_t>(3)),
            nullptr);
  EXPECT_FALSE(window.validRange(47, 2, 2));
  EXPECT_TRUE(window.validRange(48, 0, 2));
  EXPECT_EQ(window.getIntraPointer(48, 2), nullptr);
  EXPECT_EQ(window.getIntraPointer(SIZE_MAX, 2), nullptr);
  window.allocSize = SIZE_MAX;
  EXPECT_EQ(window.getIntraPointer(0, 2), nullptr);
}

TEST(WindowAccessTest, IpcChecksDisplacementAndNullMappings) {
  using Traits = CommTraits<DefaultBackend<DefaultPlatform>>;
  Traits::Window window{};
  char data[64] = {};
  void *bases[] = {data, nullptr};
  window.ipcBasePtrs = bases;
  Traits::SymPeerLayout limits[] = {{0, sizeof(data)}, {0, 0}};
  window.symPeerLayouts = limits;
  window.intraSize = 2;
  window.viewOffset = 8;
  window.viewSize = sizeof(data) - 8;
  EXPECT_EQ(window.getIntraPointer(1, 0), data + 9);
  EXPECT_EQ(window.getIntraPointer(1, 1), nullptr);
  EXPECT_EQ(window.getIntraPointer(SIZE_MAX, 0), nullptr);
  EXPECT_TRUE(flagcxValidRange(1023, 1, 1024));
  EXPECT_TRUE(flagcxValidRange(1024, 0, 1024));
  EXPECT_FALSE(flagcxValidRange(1024, 1, 1024));
  EXPECT_FALSE(flagcxValidRange(1000, 64, 1024));
  EXPECT_FALSE(flagcxValidRange(SIZE_MAX, 1, SIZE_MAX));
}

std::vector<void *> unregisteredPtrs;
std::vector<void *> deviceFreedPtrs;
std::vector<void *> allocatedPtrs;
int deviceMallocCallCount = 0;
int deviceMemsetCallCount = 0;
int failDeviceMallocCall = -1;
int failDeviceMemsetCall = -1;
int gdrFreeCallCount = 0;
int deviceFreeCallCount = 0;
int failDeviceFreeCall = -1;

enum class CleanupEventKind { Deregister, BufferFree };

struct CleanupEvent {
  CleanupEventKind kind;
  void *ptr;
};

std::vector<CleanupEvent> cleanupEvents;

flagcxResult_t recordHostUnregister(void *ptr) {
  unregisteredPtrs.push_back(ptr);
  return flagcxSuccess;
}

flagcxResult_t recordDeviceFree(void *ptr, flagcxMemType_t, flagcxStream_t) {
  deviceFreedPtrs.push_back(ptr);
  cleanupEvents.push_back({CleanupEventKind::BufferFree, ptr});
  return flagcxSuccess;
}

flagcxResult_t failDeviceFreeAtCall(void *ptr, flagcxMemType_t type,
                                    flagcxStream_t stream) {
  deviceFreeCallCount++;
  if (deviceFreeCallCount == failDeviceFreeCall)
    return flagcxRemoteError;
  return recordDeviceFree(ptr, type, stream);
}

flagcxResult_t recordGdrFree(void *ptr, void *) {
  deviceFreedPtrs.push_back(ptr);
  cleanupEvents.push_back({CleanupEventKind::BufferFree, ptr});
  return flagcxSuccess;
}

flagcxResult_t failGdrFreeOnce(void *ptr, void *memHandle) {
  gdrFreeCallCount++;
  if (gdrFreeCallCount == 1)
    return flagcxRemoteError;
  return recordGdrFree(ptr, memHandle);
}

flagcxResult_t recordMrDeregister(void *, void *mrHandle) {
  cleanupEvents.push_back({CleanupEventKind::Deregister, mrHandle});
  return flagcxSuccess;
}

flagcxResult_t allocateTestBuffer(void **ptr, size_t size) {
  *ptr = malloc(size);
  if (!*ptr)
    return flagcxSystemError;
  allocatedPtrs.push_back(*ptr);
  return flagcxSuccess;
}

flagcxResult_t recordDeviceMalloc(void **ptr, size_t size, flagcxMemType_t,
                                  flagcxStream_t) {
  return allocateTestBuffer(ptr, size);
}

flagcxResult_t injectDeviceMallocFailure(void **ptr, size_t size,
                                         flagcxMemType_t type,
                                         flagcxStream_t stream) {
  deviceMallocCallCount++;
  if (deviceMallocCallCount == failDeviceMallocCall) {
    *ptr = nullptr;
    return flagcxSystemError;
  }
  return recordDeviceMalloc(ptr, size, type, stream);
}

flagcxResult_t recordGdrMalloc(void **ptr, size_t size, void *) {
  return allocateTestBuffer(ptr, size);
}

flagcxResult_t recordDeviceMemset(void *ptr, int value, size_t size,
                                  flagcxMemType_t, flagcxStream_t) {
  memset(ptr, value, size);
  return flagcxSuccess;
}

flagcxResult_t injectDeviceMemsetFailure(void *ptr, int value, size_t size,
                                         flagcxMemType_t type,
                                         flagcxStream_t stream) {
  deviceMemsetCallCount++;
  if (deviceMemsetCallCount == failDeviceMemsetCall)
    return flagcxSystemError;
  return recordDeviceMemset(ptr, value, size, type, stream);
}

flagcxResult_t failIpcMemHandleCreate(flagcxIpcMemHandle_t *, size_t *) {
  return flagcxNotSupported;
}

flagcxOneSideHandleInfo *makeRegistration(void *buffer, void *mrHandle,
                                          int ranks = 1) {
  flagcxOneSideHandleInfo *registration =
      static_cast<flagcxOneSideHandleInfo *>(
          calloc(1, sizeof(flagcxOneSideHandleInfo)));
  if (!registration)
    return nullptr;
  registration->baseVas =
      static_cast<uintptr_t *>(calloc(ranks, sizeof(uintptr_t)));
  registration->regionSizes =
      static_cast<size_t *>(calloc(ranks, sizeof(size_t)));
  registration->mrInfos =
      static_cast<flagcxNetMrInfo *>(calloc(ranks, sizeof(flagcxNetMrInfo)));
  if (!registration->baseVas || !registration->regionSizes ||
      !registration->mrInfos) {
    free(registration->mrInfos);
    free(registration->regionSizes);
    free(registration->baseVas);
    free(registration);
    return nullptr;
  }
  registration->baseVas[0] = reinterpret_cast<uintptr_t>(buffer);
  registration->regionSizes[0] = 1;
  registration->nRanks = ranks;
  registration->localMrHandle = mrHandle;
  registration->localRecvComm = reinterpret_cast<void *>(0x9000);
  return registration;
}

void freeRegistration(flagcxOneSideHandleInfo *registration) {
  if (!registration)
    return;
  free(registration->mrInfos);
  free(registration->regionSizes);
  free(registration->baseVas);
  free(registration);
}

flagcxResult_t hostDeviceSynchronize() { return flagcxSuccess; }

class DevApiBackendGuard {
public:
  explicit DevApiBackendGuard(flagcxDevApiBackend *replacement)
      : saved_(devApiBackend), savedDevice_(deviceAdaptor) {
    devApiBackend = replacement;
    if (savedDevice_ != nullptr) {
      device_ = *savedDevice_;
      device_.deviceSynchronize = hostDeviceSynchronize;
      deviceAdaptor = &device_;
    }
  }
  ~DevApiBackendGuard() {
    devApiBackend = saved_;
    deviceAdaptor = savedDevice_;
  }

private:
  flagcxDevApiBackend *saved_;
  flagcxDeviceAdaptor *savedDevice_;
  flagcxDeviceAdaptor device_ = {};
};

flagcxResult_t (*savedDefaultDevCommDestroy)(flagcxComm_t,
                                             flagcxDevComm_t) = nullptr;
int observedDestroyCalls = 0;
bool handleClearedBeforeDestroy = false;

flagcxResult_t observeDefaultDevCommDestroy(flagcxComm_t comm,
                                            flagcxDevComm_t devComm) {
  observedDestroyCalls++;
  handleClearedBeforeDestroy = comm != nullptr && comm->heteroComm != nullptr &&
                               comm->heteroComm->devCommHandle == nullptr;
  return savedDefaultDevCommDestroy != nullptr
             ? savedDefaultDevCommDestroy(comm, devComm)
             : flagcxInternalError;
}

flagcxResult_t retainTestBuffer(flagcxComm_t comm, void *pointer,
                                flagcxInternalBufferKind kind) {
  auto *record = static_cast<flagcxInternalBuffer *>(
      calloc(1, sizeof(flagcxInternalBuffer)));
  if (record == nullptr)
    return flagcxSystemError;
  record->pointer = pointer;
  record->kind = kind;
  record->next = comm->internalBuffers;
  comm->internalBuffers = record;
  return flagcxSuccess;
}

class DefaultDevCommCleanupTest : public ::testing::Test {
protected:
  void SetUp() override {
    if (strcmp(devApiBackend->name, "default") != 0) {
      GTEST_SKIP() << "requires the default Device API backend";
    }
    savedDeviceAdaptor = deviceAdaptor;
    testDeviceAdaptor = *deviceAdaptor;
    testDeviceAdaptor.deviceSynchronize = hostDeviceSynchronize;
    testDeviceAdaptor.hostUnregister = recordHostUnregister;
    testDeviceAdaptor.deviceFree = recordDeviceFree;
    testDeviceAdaptor.gdrMemFree = recordGdrFree;
    deviceAdaptor = &testDeviceAdaptor;
    unregisteredPtrs.clear();
    deviceFreedPtrs.clear();
    allocatedPtrs.clear();
    cleanupEvents.clear();
    deviceMallocCallCount = 0;
    deviceMemsetCallCount = 0;
    failDeviceMallocCall = -1;
    failDeviceMemsetCall = -1;
    gdrFreeCallCount = 0;
    deviceFreeCallCount = 0;
    failDeviceFreeCall = -1;
    savedDefaultDevCommDestroy = nullptr;
    observedDestroyCalls = 0;
    handleClearedBeforeDestroy = false;
  }

  void TearDown() override {
    if (savedDeviceAdaptor)
      deviceAdaptor = savedDeviceAdaptor;
    for (void *ptr : allocatedPtrs)
      free(ptr);
    allocatedPtrs.clear();
  }

  struct flagcxDeviceAdaptor *savedDeviceAdaptor = nullptr;
  struct flagcxDeviceAdaptor testDeviceAdaptor = {};
};

TEST(DevMemApiHostTest, CreateClearsOutputOnInvalidArguments) {
  flagcxComm comm = {};
  char buffer = 0;
  auto sentinel = reinterpret_cast<flagcxDevMem_t>(0x1);

  flagcxDevMem_t devMem = sentinel;
  EXPECT_EQ(
      flagcxDevMemCreate(nullptr, &buffer, sizeof(buffer), nullptr, &devMem),
      flagcxInvalidArgument);
  EXPECT_EQ(devMem, nullptr);

  devMem = sentinel;
  EXPECT_EQ(
      flagcxDevMemCreate(&comm, nullptr, sizeof(buffer), nullptr, &devMem),
      flagcxInvalidArgument);
  EXPECT_EQ(devMem, nullptr);

  devMem = sentinel;
  EXPECT_EQ(flagcxDevMemCreate(&comm, &buffer, 0, nullptr, &devMem),
            flagcxInvalidArgument);
  EXPECT_EQ(devMem, nullptr);

  EXPECT_EQ(
      flagcxDevMemCreate(&comm, &buffer, sizeof(buffer), nullptr, nullptr),
      flagcxInvalidArgument);
}

TEST(DevMemApiHostTest, DestroyNullIsSafe) {
  flagcxComm comm = {};
  EXPECT_EQ(flagcxDevMemDestroy(&comm, nullptr), flagcxSuccess);
}

TEST_F(DefaultDevCommCleanupTest, UnsupportedLayoutPublishesNothing) {
  flagcxComm comm = {};
  comm.nranks = comm.localRanks = 1;
  comm.hasNonContiguousRanks = true;
  bootstrapCollState coll = {};
  coll.nranks = 1;
  bootstrapState bootstrap = {};
  bootstrap.mode = FLAGCX_BOOTSTRAP_COLL;
  bootstrap.coll = &coll;
  comm.bootstrap = &bootstrap;
  char buffer[64] = {};
  flagcxSymWindow sym = {};
  flagcxWindow window = {};
  window.userBase = buffer;
  window.userSize = sizeof(buffer);
  window.defaultBase = &sym;
  window.isSymmetricDefault = true;
  window.devMemRefs = 1;
  auto mem = reinterpret_cast<flagcxDevMem_t>(0x1);
  EXPECT_EQ(flagcxDevMemCreate(&comm, buffer, sizeof(buffer), &window, &mem),
            flagcxNotSupported);
  EXPECT_EQ(mem, nullptr);
  EXPECT_EQ(window.devMemRefs, 1u);
  EXPECT_EQ(window.devMemViews, nullptr);
  mem = reinterpret_cast<flagcxDevMem_t>(0x1);
  EXPECT_EQ(flagcxIpcWindowRegisterAndDevMemCreate(&comm, buffer,
                                                   sizeof(buffer), &mem),
            flagcxNotSupported);
  EXPECT_EQ(mem, nullptr);
  EXPECT_EQ(comm.activeDevMems, nullptr);
  EXPECT_FALSE(comm.ipcTable[0].inUse);
  EXPECT_EQ(comm.ipcTable[0].refCount, 0u);

  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  auto dc = reinterpret_cast<flagcxDevComm_t>(0x1);
  EXPECT_EQ((flagcxDevCommCreate)(&comm, &reqs, &dc), flagcxNotSupported);
  EXPECT_EQ(dc, nullptr);
  dc = reinterpret_cast<flagcxDevComm_t>(0x1);
  EXPECT_EQ(flagcxDevCommCreateSized(&comm, &reqs, sizeof(reqs), &dc),
            flagcxNotSupported);
  EXPECT_EQ(dc, nullptr);
  comm.hasNonContiguousRanks = false;
  comm.hasUnequalNodeSizes = true;
  reqs.interBarrierCount = 1;
  EXPECT_EQ(flagcxDevCommCreate(&comm, &reqs, &dc), flagcxNotSupported);
  EXPECT_EQ(dc, nullptr);
  EXPECT_EQ(comm.activeDevComms, nullptr);
  EXPECT_EQ(comm.devCommCount, 0);
  EXPECT_EQ(deviceMallocCallCount, 0);
}

TEST_F(DefaultDevCommCleanupTest, EarlyCreateFailureDoesNotPublishHandle) {
  testDeviceAdaptor.deviceMalloc = injectDeviceMallocFailure;
  failDeviceMallocCall = 1;

  flagcxHeteroComm heteroComm = {};
  heteroComm.nRanks = 1;
  heteroComm.nNodes = 1;

  flagcxComm comm = {};
  comm.nranks = 1;
  comm.localRanks = 1;
  comm.heteroComm = &heteroComm;

  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  flagcxDevComm_t devComm = reinterpret_cast<flagcxDevComm_t>(0x1);
  EXPECT_EQ(flagcxDevCommCreate(&comm, &reqs, &devComm), flagcxSystemError);

  EXPECT_EQ(deviceMallocCallCount, 1);
  EXPECT_EQ(devComm, nullptr);
  EXPECT_EQ(heteroComm.devCommHandle, nullptr);
  EXPECT_TRUE(allocatedPtrs.empty());
  EXPECT_TRUE(deviceFreedPtrs.empty());
}

TEST_F(DefaultDevCommCleanupTest, PartialCreateFailureReleasesOwnedBuffers) {
  testDeviceAdaptor.deviceMalloc = injectDeviceMallocFailure;
  testDeviceAdaptor.deviceMemset = injectDeviceMemsetFailure;
  failDeviceMemsetCall = 1;

  flagcxHeteroComm heteroComm = {};
  heteroComm.nRanks = 1;
  heteroComm.nNodes = 1;

  flagcxComm comm = {};
  comm.nranks = 1;
  comm.localRanks = 1;
  comm.heteroComm = &heteroComm;

  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  flagcxDevComm_t devComm = reinterpret_cast<flagcxDevComm_t>(0x1);
  EXPECT_EQ(flagcxDevCommCreate(&comm, &reqs, &devComm), flagcxSystemError);

  EXPECT_EQ(deviceMemsetCallCount, 1);
  ASSERT_EQ(allocatedPtrs.size(), 1u);
  ASSERT_EQ(deviceFreedPtrs.size(), 1u);
  EXPECT_EQ(deviceFreedPtrs[0], allocatedPtrs[0]);
  EXPECT_EQ(devComm, nullptr);
  EXPECT_EQ(heteroComm.devCommHandle, nullptr);
}

#ifndef FLAGCX_TEST_DEFAULT_NO_NET
TEST_F(DefaultDevCommCleanupTest, CounterFailureRollsBackAndAllowsRetry) {
  testDeviceAdaptor.deviceMalloc = injectDeviceMallocFailure;
  testDeviceAdaptor.deviceMemset = injectDeviceMemsetFailure;
  testDeviceAdaptor.hostGetDevicePointer = [](void **device, void *host) {
    *device = host;
    return flagcxSuccess;
  };
  flagcxComm comm = {};
  comm.nranks = comm.localRanks = 1; // No bootstrap or proxy.
  comm.commType = flagcxCommunicatorHybrid;
  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.interCounterCount = 2;
  // Allocation order: epoch, proxy counter, device counter. Only the
  // epoch and device counter are cleared through deviceMemset.
  for (int fault = 0; fault < 3; ++fault) {
    SCOPED_TRACE(fault);
    deviceMallocCallCount = deviceMemsetCallCount = 0;
    failDeviceMallocCall = fault < 2 ? 2 + fault : -1;
    failDeviceMemsetCall = fault == 2 ? 2 : -1;
    auto dc = reinterpret_cast<flagcxDevComm_t>(0x1);
    ASSERT_EQ(flagcxDevCommCreate(&comm, &reqs, &dc), flagcxSystemError);
    EXPECT_EQ(deviceMallocCallCount, fault == 0 ? 2 : 3);
    EXPECT_EQ(deviceMemsetCallCount, fault == 2 ? 2 : 1);
    EXPECT_EQ(dc, nullptr);
    EXPECT_EQ(comm.devCommCount, 0);
    EXPECT_EQ(comm.activeDevComms, nullptr);
    EXPECT_EQ(comm.pendingDevCommCleanup, nullptr);
    EXPECT_EQ(deviceFreedPtrs, allocatedPtrs);
  }
  failDeviceMallocCall = failDeviceMemsetCall = -1;
  flagcxDevComm_t dc = nullptr;
  ASSERT_EQ(flagcxDevCommCreate(&comm, &reqs, &dc), flagcxSuccess);
  ASSERT_NE(dc, nullptr);
  EXPECT_NE(dc->completionCounterBuffer, nullptr);
  EXPECT_NE(dc->completionCounterBuffer, dc->counterBuffer);
  EXPECT_EQ(flagcxDevCommDestroy(&comm, dc), flagcxSuccess);
  EXPECT_EQ(deviceFreedPtrs, allocatedPtrs);
}
#endif

TEST_F(DefaultDevCommCleanupTest, UnpublishesHandleBeforeBackendDestroy) {
  auto *devComm = static_cast<flagcxDevComm_t>(
      calloc(1, sizeof(struct flagcxDevCommInternal)));
  ASSERT_NE(devComm, nullptr);
  ASSERT_EQ(pthread_mutex_init(&devComm->cachedPtrMutex, nullptr), 0);
  devComm->barrierIpcIndex = -1;
  devComm->signalIpcSlot = -1;

  flagcxHeteroComm heteroComm = {};
  heteroComm.devCommHandle = devComm;
  flagcxComm comm = {};
  comm.heteroComm = &heteroComm;

  flagcxDevApiBackend observedDefaultBackend = *devApiBackend;
  savedDefaultDevCommDestroy = observedDefaultBackend.devCommDestroy;
  observedDefaultBackend.devCommDestroy = observeDefaultDevCommDestroy;
  DevApiBackendGuard backendGuard(&observedDefaultBackend);

  EXPECT_EQ(flagcxDevCommDestroy(&comm, devComm), flagcxSuccess);
  EXPECT_EQ(observedDestroyCalls, 1);
  EXPECT_TRUE(handleClearedBeforeDestroy);
  EXPECT_EQ(heteroComm.devCommHandle, nullptr);
}

TEST_F(DefaultDevCommCleanupTest, QuiesceWaitsForNativeFifoCompletion) {
  uint64_t fifoBuffer[flagcxFifoIdxData] = {};
  fifoBuffer[flagcxFifoIdxConsumed] = 1;
  fifoBuffer[flagcxFifoIdxProduced] = 1;
  fifoBuffer[flagcxFifoIdxCompleted] = 0;
  flagcxFifo fifo;
  fifo.buffer = fifoBuffer;

  flagcxProxyState proxyState = {};
  proxyState.asyncResult = flagcxSuccess;
  proxyState.kernelState.contextCount = 1;
  proxyState.kernelState.fifos[0] = &fifo;
  flagcxRmaProxyState rmaProxy = {};
  flagcxHeteroComm heteroComm = {};
  heteroComm.proxyState = &proxyState;
  heteroComm.rmaProxy = &rmaProxy;
  flagcxComm comm = {};
  comm.heteroComm = &heteroComm;

  std::atomic<bool> started{false};
  std::atomic<int> result{flagcxInProgress};
  std::thread quiescer([&] {
    started.store(true, std::memory_order_release);
    result.store(devApiBackend->commQuiesce(&comm), std::memory_order_release);
  });
  while (!started.load(std::memory_order_acquire))
    std::this_thread::yield();
  for (int i = 0; i < 1000; i++)
    std::this_thread::yield();
  EXPECT_EQ(result.load(std::memory_order_acquire), flagcxInProgress);

  __atomic_store_n(flagcxFifoControlPtr(fifoBuffer, flagcxFifoIdxCompleted),
                   flagcxCompletionWord_t{1}, __ATOMIC_RELEASE);
  quiescer.join();
  EXPECT_EQ(result.load(std::memory_order_acquire), flagcxSuccess);
}

TEST_F(DefaultDevCommCleanupTest, QuiesceReturnsKernelProxyTerminalStatus) {
  uint64_t fifoBuffer[flagcxFifoIdxData] = {};
  fifoBuffer[flagcxFifoIdxProduced] = 1;
  fifoBuffer[flagcxFifoIdxCompleted] = 0;
  fifoBuffer[flagcxFifoIdxTerminalStatus] = flagcxRemoteError;
  flagcxFifo fifo;
  fifo.buffer = fifoBuffer;

  flagcxProxyState proxyState = {};
  proxyState.asyncResult = flagcxSuccess;
  proxyState.kernelState.contextCount = 1;
  proxyState.kernelState.fifos[0] = &fifo;
  proxyState.kernelState.terminalResult = flagcxRemoteError;
  flagcxHeteroComm heteroComm = {};
  heteroComm.proxyState = &proxyState;
  flagcxComm comm = {};
  comm.heteroComm = &heteroComm;

  EXPECT_EQ(devApiBackend->commQuiesce(&comm), flagcxRemoteError);
}

TEST_F(DefaultDevCommCleanupTest, QuiesceCanRetryAfterTerminalDrain) {
  uint64_t fifoBuffer[flagcxFifoIdxData] = {};
  fifoBuffer[flagcxFifoIdxProduced] = 1;
  fifoBuffer[flagcxFifoIdxConsumed] = 1;
  fifoBuffer[flagcxFifoIdxCompleted] = 1;
  fifoBuffer[flagcxFifoIdxTerminalStatus] = flagcxRemoteError;
  flagcxFifo fifo;
  fifo.buffer = fifoBuffer;

  flagcxProxyState proxyState = {};
  proxyState.asyncResult = flagcxSuccess;
  proxyState.kernelState.contextCount = 1;
  proxyState.kernelState.fifos[0] = &fifo;
  proxyState.kernelState.terminalResult = flagcxRemoteError;
  flagcxHeteroComm heteroComm = {};
  heteroComm.proxyState = &proxyState;
  flagcxComm comm = {};
  comm.heteroComm = &heteroComm;

  EXPECT_EQ(devApiBackend->commQuiesce(&comm), flagcxSuccess);
}

TEST_F(DefaultDevCommCleanupTest, ShmBarrierAliasesAreNotFreedTwice) {
  flagcxDevCommInternal devComm = {};
  devComm.nLocalRanks = 3;
  devComm.registeredBarrierShmCount = 2;
  devComm.peerBarrierShmPtrs =
      static_cast<void **>(calloc(devComm.nLocalRanks, sizeof(void *)));
  ASSERT_NE(devComm.peerBarrierShmPtrs, nullptr);
  devComm.peerBarrierShmPtrs[0] = reinterpret_cast<void *>(0x1000);
  devComm.peerBarrierShmPtrs[1] = reinterpret_cast<void *>(0x2000);
  devComm.peerBarrierShmPtrs[2] = reinterpret_cast<void *>(0x3000);
  devComm.localBarrierShmPtr = devComm.peerBarrierShmPtrs[0];
  devComm.localBarrierFlags =
      reinterpret_cast<uint64_t *>(devComm.localBarrierShmPtr);
  devComm.localBarrierFlagsDeviceAllocated = false;
  devComm.barrierDevPeerPtrsRaw = reinterpret_cast<uint64_t **>(0x4000);
  devComm.barrierPeers = devComm.barrierDevPeerPtrsRaw;

  ASSERT_EQ(devApiBackend->devCommDestroy(nullptr, &devComm), flagcxSuccess);

  ASSERT_EQ(unregisteredPtrs.size(), 2u);
  EXPECT_EQ(unregisteredPtrs[0], reinterpret_cast<void *>(0x2000));
  EXPECT_EQ(unregisteredPtrs[1], reinterpret_cast<void *>(0x1000));
  ASSERT_EQ(deviceFreedPtrs.size(), 1u);
  EXPECT_EQ(deviceFreedPtrs[0], reinterpret_cast<void *>(0x4000));
  EXPECT_EQ(devComm.localBarrierFlags, nullptr);
  EXPECT_EQ(devComm.localBarrierShmPtr, nullptr);
  EXPECT_EQ(devComm.registeredBarrierShmCount, 0);

  ASSERT_EQ(devApiBackend->devCommDestroy(nullptr, &devComm), flagcxSuccess);
  EXPECT_EQ(unregisteredPtrs.size(), 2u);
  EXPECT_EQ(deviceFreedPtrs.size(), 1u);
}

TEST_F(DefaultDevCommCleanupTest, IpcBarrierAllocationIsFreedOnce) {
  flagcxComm comm = {};
  flagcxDevCommInternal devComm = {};
  devComm.barrierIpcIndex = -1;
  devComm.signalIpcSlot = -1;
  devComm.localBarrierFlags = reinterpret_cast<uint64_t *>(0x5000);
  devComm.localBarrierFlagsDeviceAllocated = true;
  ASSERT_EQ(retainTestBuffer(&comm, devComm.localBarrierFlags,
                             flagcxInternalBufferDevice),
            flagcxSuccess);

  ASSERT_EQ(devApiBackend->devCommDestroy(&comm, &devComm), flagcxSuccess);
  EXPECT_TRUE(unregisteredPtrs.empty());
  EXPECT_TRUE(deviceFreedPtrs.empty());
  EXPECT_EQ(devComm.localBarrierFlags, nullptr);
  EXPECT_FALSE(devComm.localBarrierFlagsDeviceAllocated);
  EXPECT_EQ(flagcxCommFreeInternalBuffers(&comm), flagcxInvalidUsage);
  comm.internalImportsConfirmed = true; // Peer-import closure was acknowledged.
  ASSERT_EQ(flagcxCommFreeInternalBuffers(&comm), flagcxSuccess);
  ASSERT_EQ(deviceFreedPtrs.size(), 1u);
  EXPECT_EQ(deviceFreedPtrs[0], reinterpret_cast<void *>(0x5000));
  ASSERT_EQ(flagcxCommFreeInternalBuffers(&comm), flagcxSuccess);
  EXPECT_EQ(deviceFreedPtrs.size(), 1u);
}

TEST_F(DefaultDevCommCleanupTest, SignalBufferOwnershipSurvivesGdrFreeFailure) {
  testDeviceAdaptor.gdrMemFree = failGdrFreeOnce;
  flagcxComm comm = {};
  flagcxDevCommInternal devComm = {};
  devComm.barrierIpcIndex = -1;
  devComm.signalIpcSlot = -1;
  devComm.signalBuffer = reinterpret_cast<uint64_t *>(0x5800);
  devComm.signalBufferIsVmm = true;
  devComm.completionSignalBuffer = devComm.signalBuffer;
  ASSERT_EQ(
      retainTestBuffer(&comm, devComm.signalBuffer, flagcxInternalBufferGdr),
      flagcxSuccess);

  ASSERT_EQ(devApiBackend->devCommDestroy(&comm, &devComm), flagcxSuccess);
  EXPECT_EQ(gdrFreeCallCount, 0);
  EXPECT_EQ(devComm.signalBuffer, nullptr);
  EXPECT_EQ(devComm.completionSignalBuffer, nullptr);
  EXPECT_FALSE(devComm.signalBufferIsVmm);
  comm.internalImportsConfirmed = true;
  EXPECT_EQ(flagcxCommFreeInternalBuffers(&comm), flagcxRemoteError);
  ASSERT_NE(comm.internalBuffers, nullptr);
  EXPECT_EQ(comm.internalBuffers->pointer, reinterpret_cast<void *>(0x5800));
  EXPECT_TRUE(deviceFreedPtrs.empty());
  ASSERT_EQ(flagcxCommFreeInternalBuffers(&comm), flagcxSuccess);
  EXPECT_EQ(gdrFreeCallCount, 2);
  ASSERT_EQ(deviceFreedPtrs.size(), 1u);
  EXPECT_EQ(deviceFreedPtrs[0], reinterpret_cast<void *>(0x5800));
}

TEST_F(DefaultDevCommCleanupTest,
       OwnedRegistrationsAreRemovedBeforeBackingBuffers) {
  flagcxNetAdaptor netAdaptor = {};
  netAdaptor.name = "test";
  netAdaptor.deregMr = recordMrDeregister;

  flagcxHeteroComm heteroComm = {};
  heteroComm.rank = 0;
  heteroComm.nRanks = 1;
  heteroComm.netAdaptor = &netAdaptor;

  flagcxComm comm = {};
  comm.rank = 0;
  comm.nranks = 1;
  comm.heteroComm = &heteroComm;

  void *signalBuffer = reinterpret_cast<void *>(0x6000);
  void *stagingBuffer = reinterpret_cast<void *>(0x7000);
  void *signalMr = reinterpret_cast<void *>(0x6100);
  void *stagingMr = reinterpret_cast<void *>(0x7100);
  heteroComm.signalHandle = makeRegistration(signalBuffer, signalMr);
  heteroComm.stagingHandle = makeRegistration(stagingBuffer, stagingMr);
  ASSERT_NE(heteroComm.signalHandle, nullptr);
  ASSERT_NE(heteroComm.stagingHandle, nullptr);
  heteroComm.rmaSignalBase = signalBuffer;
  heteroComm.rmaSignalSize = 1;
  heteroComm.rmaSignalIpcSlot = -1;

  flagcxDevCommInternal devComm = {};
  devComm.barrierIpcIndex = -1;
  devComm.signalIpcSlot = -1;
  devComm.signalBuffer = static_cast<uint64_t *>(signalBuffer);
  devComm.putValueStagingBuffer = stagingBuffer;
  devComm.ownedSignalBuffer = signalBuffer;
  devComm.ownedSignalRegistration = heteroComm.signalHandle;
  devComm.ownedStagingRegistration = heteroComm.stagingHandle;

  ASSERT_EQ(retainTestBuffer(&comm, stagingBuffer, flagcxInternalBufferHost),
            flagcxSuccess);
  ASSERT_EQ(retainTestBuffer(&comm, signalBuffer, flagcxInternalBufferGdr),
            flagcxSuccess);
  ASSERT_EQ(devApiBackend->devCommDestroy(&comm, &devComm), flagcxSuccess);
  ASSERT_EQ(cleanupEvents.size(), 2u);
  EXPECT_TRUE(deviceFreedPtrs.empty());
  comm.internalImportsConfirmed = true;
  ASSERT_EQ(flagcxCommFreeInternalBuffers(&comm), flagcxSuccess);

  EXPECT_EQ(heteroComm.signalHandle, nullptr);
  EXPECT_EQ(heteroComm.rmaSignalBase, nullptr);
  EXPECT_EQ(heteroComm.stagingHandle, nullptr);
  EXPECT_EQ(devComm.ownedSignalBuffer, nullptr);
  EXPECT_EQ(devComm.ownedSignalRegistration, nullptr);
  EXPECT_EQ(devComm.ownedStagingRegistration, nullptr);
  ASSERT_EQ(cleanupEvents.size(), 4u);
  EXPECT_EQ(cleanupEvents[0].kind, CleanupEventKind::Deregister);
  EXPECT_EQ(cleanupEvents[0].ptr, stagingMr);
  EXPECT_EQ(cleanupEvents[1].kind, CleanupEventKind::Deregister);
  EXPECT_EQ(cleanupEvents[1].ptr, signalMr);
  EXPECT_EQ(cleanupEvents[2].kind, CleanupEventKind::BufferFree);
  EXPECT_EQ(cleanupEvents[2].ptr, signalBuffer);
  EXPECT_EQ(cleanupEvents[3].kind, CleanupEventKind::BufferFree);
  EXPECT_EQ(cleanupEvents[3].ptr, stagingBuffer);

  ASSERT_EQ(devApiBackend->devCommDestroy(&comm, &devComm), flagcxSuccess);
  EXPECT_EQ(cleanupEvents.size(), 4u);
}

TEST_F(DefaultDevCommCleanupTest,
       PreexistingRegistrationsAreNotRemovedByDestroy) {
  flagcxNetAdaptor netAdaptor = {};
  netAdaptor.name = "test";
  netAdaptor.deregMr = recordMrDeregister;

  flagcxHeteroComm heteroComm = {};
  heteroComm.rank = 0;
  heteroComm.nRanks = 1;
  heteroComm.netAdaptor = &netAdaptor;

  flagcxComm comm = {};
  comm.rank = 0;
  comm.nranks = 1;
  comm.heteroComm = &heteroComm;

  flagcxOneSideHandleInfo *existingSignal = makeRegistration(
      reinterpret_cast<void *>(0x8000), reinterpret_cast<void *>(0x8100));
  flagcxOneSideHandleInfo *existingStaging = makeRegistration(
      reinterpret_cast<void *>(0x8200), reinterpret_cast<void *>(0x8300));
  ASSERT_NE(existingSignal, nullptr);
  ASSERT_NE(existingStaging, nullptr);
  heteroComm.signalHandle = existingSignal;
  heteroComm.stagingHandle = existingStaging;

  flagcxDevCommInternal devComm = {};
  devComm.barrierIpcIndex = -1;
  devComm.signalIpcSlot = -1;
  devComm.signalBuffer = reinterpret_cast<uint64_t *>(0x8400);
  devComm.putValueStagingBuffer = reinterpret_cast<void *>(0x8500);

  ASSERT_EQ(retainTestBuffer(&comm, devComm.putValueStagingBuffer,
                             flagcxInternalBufferHost),
            flagcxSuccess);
  ASSERT_EQ(
      retainTestBuffer(&comm, devComm.signalBuffer, flagcxInternalBufferGdr),
      flagcxSuccess);
  ASSERT_EQ(devApiBackend->devCommDestroy(&comm, &devComm), flagcxSuccess);
  EXPECT_TRUE(cleanupEvents.empty());
  comm.internalImportsConfirmed = true;
  ASSERT_EQ(flagcxCommFreeInternalBuffers(&comm), flagcxSuccess);

  EXPECT_EQ(heteroComm.signalHandle, existingSignal);
  EXPECT_EQ(heteroComm.stagingHandle, existingStaging);
  ASSERT_EQ(cleanupEvents.size(), 2u);
  EXPECT_EQ(cleanupEvents[0].kind, CleanupEventKind::BufferFree);
  EXPECT_EQ(cleanupEvents[0].ptr, reinterpret_cast<void *>(0x8400));
  EXPECT_EQ(cleanupEvents[1].kind, CleanupEventKind::BufferFree);
  EXPECT_EQ(cleanupEvents[1].ptr, reinterpret_cast<void *>(0x8500));

  heteroComm.signalHandle = nullptr;
  heteroComm.stagingHandle = nullptr;
  freeRegistration(existingSignal);
  freeRegistration(existingStaging);
}

TEST_F(DefaultDevCommCleanupTest,
       MismatchedPreexistingRegistrationsAreNotReusedOnCreate) {
  testDeviceAdaptor.deviceMalloc = recordDeviceMalloc;
  testDeviceAdaptor.gdrMemAlloc = recordGdrMalloc;
  testDeviceAdaptor.deviceMemset = recordDeviceMemset;
  testDeviceAdaptor.ipcMemHandleCreate = failIpcMemHandleCreate;

  flagcxNetAdaptor netAdaptor = {};
  netAdaptor.name = "test";
  netAdaptor.deregMr = recordMrDeregister;

  flagcxHeteroComm heteroComm = {};
  heteroComm.rank = 0;
  heteroComm.nRanks = 1;
  heteroComm.nNodes = 1;
  heteroComm.netAdaptor = &netAdaptor;

  flagcxComm comm = {};
  comm.rank = 0;
  comm.nranks = 1;
  comm.localRank = 0;
  comm.localRanks = 1;
  comm.heteroComm = &heteroComm;

  // IPC preparation is collective even when it is unavailable. Supply a
  // valid single-rank bootstrap so this tests mismatched registrations,
  // rather than an invalid communicator's inability to agree on cleanup.
  bootstrapCollState coll = {};
  coll.nranks = 1;
  bootstrapState bootstrap = {};
  bootstrap.mode = FLAGCX_BOOTSTRAP_COLL;
  bootstrap.coll = &coll;
  comm.bootstrap = &bootstrap;

  flagcxOneSideHandleInfo *existingSignal = makeRegistration(
      reinterpret_cast<void *>(0xa000), reinterpret_cast<void *>(0xa100));
  flagcxOneSideHandleInfo *existingStaging = makeRegistration(
      reinterpret_cast<void *>(0xa200), reinterpret_cast<void *>(0xa300));
  ASSERT_NE(existingSignal, nullptr);
  ASSERT_NE(existingStaging, nullptr);
  heteroComm.signalHandle = existingSignal;
  heteroComm.stagingHandle = existingStaging;

  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.interSignalCount = 1;
  flagcxDevComm_t devComm = reinterpret_cast<flagcxDevComm_t>(0x1);
  EXPECT_EQ(flagcxDevCommCreate(&comm, &reqs, &devComm), flagcxNotSupported);

  EXPECT_EQ(devComm, nullptr);
  EXPECT_EQ(heteroComm.devCommHandle, nullptr);
  EXPECT_EQ(heteroComm.signalHandle, existingSignal);
  EXPECT_EQ(heteroComm.stagingHandle, existingStaging);
  comm.internalImportsConfirmed = true;
  ASSERT_EQ(flagcxCommFreeInternalBuffers(&comm), flagcxSuccess);
  EXPECT_EQ(cleanupEvents.size(), allocatedPtrs.size());
  for (const CleanupEvent &event : cleanupEvents)
    EXPECT_EQ(event.kind, CleanupEventKind::BufferFree);

  heteroComm.signalHandle = nullptr;
  heteroComm.stagingHandle = nullptr;
  freeRegistration(existingSignal);
  freeRegistration(existingStaging);
}

int rollbackCallCount = 0;
flagcxResult_t rollbackResult = flagcxSuccess;

flagcxResult_t failDevCommCreate(flagcxComm_t,
                                 const flagcxDevCommRequirements *, size_t,
                                 flagcxDevComm_t) {
  return flagcxSystemError;
}

int capturedContexts = 0;
size_t capturedRequirementsSize = 0;
size_t capturedScratchBytes = 0;

flagcxResult_t captureDevCommCreate(flagcxComm_t,
                                    const flagcxDevCommRequirements *reqs,
                                    size_t reqsSize, flagcxDevComm_t) {
  capturedContexts = reqs->interContextCount;
  capturedRequirementsSize = reqsSize;
  capturedScratchBytes = 0;
  if (reqsSize >= offsetof(flagcxDevCommRequirements, intraScratchBytes) +
                      sizeof(reqs->intraScratchBytes)) {
    capturedScratchBytes = reqs->intraScratchBytes;
  }
  return flagcxSuccess;
}

flagcxResult_t captureDevCommDestroy(flagcxComm_t, flagcxDevComm_t) {
  return flagcxSuccess;
}

TEST(DevCommRequirementsTest, RankLayoutRestrictionOnlyAppliesToDefault) {
  flagcxDevApiBackend backend = {};
  backend.name = "capture-layout";
  backend.devCommCreate = captureDevCommCreate;
  backend.devCommDestroy = captureDevCommDestroy;
  DevApiBackendGuard guard(&backend);
  flagcxComm comm = {};
  comm.nranks = comm.localRanks = 1;
  comm.hasUnequalNodeSizes = true;
  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  flagcxDevComm_t dc = nullptr;
  // WORLD and INTRA remain available even with unequal node sizes.
  ASSERT_EQ(flagcxDevCommCreate(&comm, &reqs, &dc), flagcxSuccess);
  ASSERT_EQ(flagcxDevCommDestroy(&comm, dc), flagcxSuccess);
  comm.hasNonContiguousRanks = true;
  reqs.interBarrierCount = 1;
  for (auto kind : {flagcxDevApiVendor, flagcxDevApiShmem}) {
    backend.kind = kind;
    ASSERT_EQ(flagcxDevCommCreate(&comm, &reqs, &dc), flagcxSuccess);
    ASSERT_EQ(flagcxDevCommDestroy(&comm, dc), flagcxSuccess);
  }
}

TEST(DevCommRequirementsTest, PublicCallPassesCurrentStructureSize) {
  flagcxDevApiBackend captureBackend = {};
  captureBackend.name = "capture-config";
  captureBackend.devCommCreate = captureDevCommCreate;
  captureBackend.devCommDestroy = captureDevCommDestroy;
  DevApiBackendGuard guard(&captureBackend);

  flagcxComm comm = {};
  comm.rank = 0;
  comm.nranks = 1;
  comm.localRank = 0;
  comm.localRanks = 1;

  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.intraScratchBytes = 4096;

  flagcxDevComm_t devComm = nullptr;
  ASSERT_EQ(flagcxDevCommCreate(&comm, &reqs, &devComm), flagcxSuccess);
  ASSERT_NE(devComm, nullptr);
  EXPECT_EQ(capturedRequirementsSize, sizeof(reqs));
  EXPECT_EQ(capturedScratchBytes, 4096u);
  EXPECT_EQ(flagcxDevCommDestroy(&comm, devComm), flagcxSuccess);
}

TEST(DevCommRequirementsTest, IdTracksActiveStack) {
  flagcxDevApiBackend captureBackend = {};
  captureBackend.name = "capture-id";
  captureBackend.devCommCreate = captureDevCommCreate;
  captureBackend.devCommDestroy = captureDevCommDestroy;
  DevApiBackendGuard guard(&captureBackend);

  flagcxComm comm = {};
  comm.nranks = 1;
  comm.localRanks = 1;
  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  flagcxDevComm_t first = nullptr;
  flagcxDevComm_t second = nullptr;
  ASSERT_EQ(flagcxDevCommCreate(&comm, &reqs, &first), flagcxSuccess);
  ASSERT_EQ(flagcxDevCommCreate(&comm, &reqs, &second), flagcxSuccess);
  EXPECT_EQ(first->devCommId, 1);
  EXPECT_EQ(second->devCommId, 2);
  EXPECT_EQ(comm.devCommCount, 2);
  EXPECT_EQ(flagcxDevCommDestroy(&comm, first), flagcxInvalidUsage);
  ASSERT_EQ(flagcxDevCommDestroy(&comm, second), flagcxSuccess);
  EXPECT_EQ(comm.devCommCount, 1);
  ASSERT_EQ(flagcxDevCommDestroy(&comm, first), flagcxSuccess);
  EXPECT_EQ(comm.devCommCount, 0);
}

std::vector<int> customOpDestroyIds;
bool failNewerDevCommOnce = false;
flagcxResult_t recordCustomOpStackDestroy(flagcxComm_t,
                                          flagcxDevComm_t devComm) {
  customOpDestroyIds.push_back(devComm->devCommId);
  if (devComm->devCommId == 2 && failNewerDevCommOnce) {
    failNewerDevCommOnce = false;
    return flagcxRemoteError;
  }
  return flagcxSuccess;
}

TEST_F(DefaultDevCommCleanupTest, CommDestroyUnwindsNewerCustomOpDevComms) {
  flagcxDevApiBackend captureBackend = {};
  captureBackend.name = "custom-op-stack";
  captureBackend.kind = flagcxDevApiVendor;
  captureBackend.devCommCreate = captureDevCommCreate;
  captureBackend.devCommDestroy = recordCustomOpStackDestroy;
  DevApiBackendGuard guard(&captureBackend);
  customOpDestroyIds.clear();
  failNewerDevCommOnce = true;
  flagcxComm_t comm = nullptr;
  ASSERT_EQ(flagcxCalloc(&comm, 1), flagcxSuccess);
  comm->commType = flagcxCommunicatorHomo;
  comm->nranks = comm->localRanks = 1;
  comm->ipcTable = comm->ipcTableInline;
  comm->ipcTableCapacity = FLAGCX_MAX_IPC_ENTRIES;
  ASSERT_EQ(flagcxCalloc(&comm->devCommState, 1), flagcxSuccess);
  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  ASSERT_EQ(flagcxDevCommCreate(comm, &reqs, &comm->devCommState->devComm),
            flagcxSuccess);
  flagcxDevComm_t newer = nullptr;
  ASSERT_EQ(flagcxDevCommCreate(comm, &reqs, &newer), flagcxSuccess);
  EXPECT_EQ(flagcxCommDestroy(comm), flagcxRemoteError);
  EXPECT_EQ(comm->activeDevComms, newer);
  ASSERT_NE(comm->devCommState, nullptr);
  EXPECT_EQ(comm->devCommState->devComm->devCommId, 1);
  ASSERT_EQ(flagcxCommDestroy(comm), flagcxSuccess);
  EXPECT_EQ(customOpDestroyIds, (std::vector<int>{2, 2, 1}));
}

TEST(DevCommRequirementsTest, LegacySymbolReadsOnlyFrozenPrefix) {
  flagcxDevApiBackend captureBackend = {};
  captureBackend.name = "capture-config";
  captureBackend.devCommCreate = captureDevCommCreate;
  captureBackend.devCommDestroy = captureDevCommDestroy;
  DevApiBackendGuard guard(&captureBackend);

  flagcxComm comm = {};
  comm.rank = 0;
  comm.nranks = 1;
  comm.localRank = 0;
  comm.localRanks = 1;

  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.intraScratchBytes = 4096;

  auto legacyCreate = &flagcxDevCommCreate;
  flagcxDevComm_t devComm = nullptr;
  ASSERT_EQ(legacyCreate(&comm, &reqs, &devComm), flagcxSuccess);
  ASSERT_NE(devComm, nullptr);
  EXPECT_EQ(capturedRequirementsSize, kLegacyRequirementsSize);
  EXPECT_EQ(capturedScratchBytes, 0u);
  EXPECT_EQ(flagcxDevCommDestroy(&comm, devComm), flagcxSuccess);
}

TEST(DevCommRequirementsTest, RejectsAnIncompleteLegacyPrefix) {
  flagcxComm comm = {};
  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  flagcxDevComm_t devComm = reinterpret_cast<flagcxDevComm_t>(0x1);

  EXPECT_EQ(flagcxDevCommCreateSized(&comm, &reqs, kLegacyRequirementsSize - 1,
                                     &devComm),
            flagcxInvalidArgument);
  EXPECT_EQ(devComm, nullptr);
}

TEST(DevCommRequirementsTest, ShmemUsesGrantedCapacityAndRejectsOverflow) {
  flagcxDevApiBackend backend = {};
  backend.name = "dushmem";
  backend.kind = flagcxDevApiShmem;
  backend.devCommCreate = captureDevCommCreate;
  backend.devCommDestroy = captureDevCommDestroy;
  DevApiBackendGuard guard(&backend);
  flagcxComm comm = {};
  comm.nranks = comm.localRanks = 1;
  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.interContextCount = FLAGCX_DEVICE_CTA_COUNT + 1;
  reqs.intraBarrierCount = FLAGCX_DEVICE_CTA_COUNT;
  flagcxDevComm_t owner = nullptr;
  ASSERT_EQ(flagcxDevCommCreateSized(&comm, &reqs, sizeof(reqs), &owner),
            flagcxSuccess);
  ASSERT_NE(owner, nullptr);
  EXPECT_EQ(owner->contextCount, FLAGCX_DEVICE_CTA_COUNT);
  EXPECT_EQ(capturedContexts, owner->contextCount);
  EXPECT_EQ(comm.closeProgress.shmem, flagcxShmemClose::Inactive);
  EXPECT_EQ(reqs.interContextCount, FLAGCX_DEVICE_CTA_COUNT + 1);
  ASSERT_EQ(flagcxDevCommDestroy(&comm, owner), flagcxSuccess);
  capturedContexts = -1;
  ++reqs.intraBarrierCount;
  EXPECT_EQ(flagcxDevCommCreateSized(&comm, &reqs, sizeof(reqs), &owner),
            flagcxInvalidArgument);
  EXPECT_EQ(owner, nullptr);
  reqs.intraBarrierCount = 0;
  reqs.interSignalCount = INT32_MAX;
  EXPECT_EQ(flagcxDevCommCreateSized(&comm, &reqs, sizeof(reqs), &owner),
            flagcxInvalidArgument);
  EXPECT_EQ(owner, nullptr);
  EXPECT_EQ(capturedContexts, -1);
}

TEST(DevCommRequirementsTest, SizedEntryAcceptsFutureTail) {
  flagcxDevApiBackend captureBackend = {};
  captureBackend.name = "capture-config";
  captureBackend.devCommCreate = captureDevCommCreate;
  captureBackend.devCommDestroy = captureDevCommDestroy;
  DevApiBackendGuard guard(&captureBackend);

  flagcxComm comm = {};
  comm.rank = 0;
  comm.nranks = 1;
  comm.localRank = 0;
  comm.localRanks = 1;

  struct FutureRequirements {
    flagcxDevCommRequirements current;
    uint64_t futureField;
  } reqs = {FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER, 17};
  reqs.current.intraScratchBytes = 8192;

  flagcxDevComm_t devComm = nullptr;
  ASSERT_EQ(
      flagcxDevCommCreateSized(&comm, &reqs.current, sizeof(reqs), &devComm),
      flagcxSuccess);
  ASSERT_NE(devComm, nullptr);
  EXPECT_EQ(capturedRequirementsSize, sizeof(reqs));
  EXPECT_EQ(capturedScratchBytes, 8192u);
  EXPECT_EQ(flagcxDevCommDestroy(&comm, devComm), flagcxSuccess);
}

flagcxResult_t recordDevCommRollback(flagcxComm_t, flagcxDevComm_t) {
  rollbackCallCount++;
  return rollbackResult;
}

TEST(DevCommCreateTest, PreservesCreateErrorWhenRollbackFails) {
  struct flagcxDevApiBackend failingBackend = {};
  failingBackend.name = "failing-test-backend";
  failingBackend.devCommCreate = failDevCommCreate;
  failingBackend.devCommDestroy = recordDevCommRollback;

  DevApiBackendGuard backendGuard(&failingBackend);
  rollbackCallCount = 0;
  rollbackResult = flagcxInternalError;

  flagcxComm comm = {};
  comm.rank = 0;
  comm.nranks = 1;
  comm.localRank = 0;
  comm.localRanks = 1;
  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  flagcxDevComm_t devComm = nullptr;
  flagcxResult_t result = flagcxDevCommCreate(&comm, &reqs, &devComm);

  EXPECT_EQ(result, flagcxSystemError);
  EXPECT_EQ(rollbackCallCount, 1);
  EXPECT_EQ(devComm, nullptr);
  EXPECT_NE(comm.pendingDevCommCleanup, nullptr);

  rollbackResult = flagcxSuccess;
  EXPECT_EQ(flagcxDevCommRetryPendingCleanup(&comm), flagcxSuccess);
  EXPECT_EQ(rollbackCallCount, 2);
  EXPECT_EQ(comm.pendingDevCommCleanup, nullptr);
}

TEST(DevCommCleanupTest, ManagedShmemDrainRequiresDecisionPerOwner) {
  flagcxDevApiBackend backend = {};
  backend.name = "dushmem";
  backend.kind = flagcxDevApiShmem;
  backend.devCommDestroy = recordDevCommRollback;
  DevApiBackendGuard guard(&backend);
  flagcxComm comm[2] = {};
  bootstrapCollState coll[2] = {};
  bootstrapState bootstrap[2] = {};
  flagcxCloseStepInfo step[2] = {};
  struct Pair {
    int fd[2] = {-1, -1};
    ~Pair() {
      for (int socket : fd)
        if (socket >= 0)
          close(socket);
    }
  } pair;
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, pair.fd), 0);

  for (int rank = 0; rank < 2; ++rank) {
    auto &c = comm[rank];
    // Build a live owner and a pending rollback locally, then attach the
    // two endpoints for the real nonblocking close protocol.
    c.commType = flagcxCommunicatorHomo;
    c.nranks = c.localRanks = 1;
    flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
    flagcxDevComm_t owner = nullptr;
    backend.devCommCreate = captureDevCommCreate;
    ASSERT_EQ(flagcxDevCommCreate(&c, &reqs, &owner), flagcxSuccess);
    backend.devCommCreate = failDevCommCreate;
    rollbackResult = flagcxInternalError;
    ASSERT_EQ(flagcxDevCommCreate(&c, &reqs, &owner), flagcxSystemError);
    ASSERT_NE(c.pendingDevCommCleanup, nullptr);
    c.rank = rank;
    c.nranks = c.localRanks = 2;
    coll[rank].ringSendSocket.fd = coll[rank].ringRecvSocket.fd = pair.fd[rank];
    bootstrap[rank].mode = FLAGCX_BOOTSTRAP_COLL;
    bootstrap[rank].coll = &coll[rank];
    c.bootstrap = &bootstrap[rank];
    c.finalizePhase = 2;
    c.closeProgress.shmem = flagcxShmemClose::Drain;
  }
  rollbackResult = flagcxSuccess;
  rollbackCallCount = 0;
  auto poll = [&](int rank, flagcxCloseGate_t gate) {
    ASSERT_EQ(flagcxCommDestroyStep(&comm[rank], &step[rank]),
              flagcxInProgress);
    ASSERT_EQ(step[rank].gate, gate);
  };

  // Rank 0 sent its frame but reached its deadline before receiving rank 1's.
  poll(0, flagcxCloseVoting);
  poll(1, flagcxCloseReady);
  ASSERT_EQ(step[0].phase, 2);
  ASSERT_EQ(step[1].phase, 2);
  ASSERT_EQ(step[0].round, step[1].round);
  const auto cancelled = step[0].round;
  ASSERT_EQ(rollbackCallCount, 0);
  // Cancellation wins. Rank 1 starts a new vote before rank 0 resumes.
  step[1].gate = flagcxCloseCancel;
  poll(1, flagcxCloseVoting);
  poll(0, flagcxCloseReady);
  ASSERT_EQ(step[0].round, cancelled);
  step[0].gate = flagcxCloseCancel;
  poll(0, flagcxCloseReady);
  poll(1, flagcxCloseReady);
  ASSERT_EQ(step[0].round, step[1].round);
  ASSERT_GT(step[0].round, cancelled);
  const auto retry = step[0].round;
  // A stale commit must not authorize the retry.
  step[0].round = cancelled;
  step[0].gate = flagcxCloseCommit;
  poll(0, flagcxCloseReady);
  ASSERT_EQ(step[0].round, retry);
  ASSERT_EQ(rollbackCallCount, 0);
  step[0].gate = step[1].gate = flagcxCloseCommit;
  poll(0, flagcxCloseIdle);
  poll(1, flagcxCloseIdle);
  poll(0, flagcxCloseIdle);
  ASSERT_EQ(rollbackCallCount, 2);
  for (auto &c : comm) {
    ASSERT_EQ(c.pendingDevCommCleanup, nullptr);
    ASSERT_NE(c.activeDevComms, nullptr);
  }

  // Commit wins the next race. The late rank must finish the partial vote
  // and consume that same decision, even after its deadline.
  poll(0, flagcxCloseVoting);
  poll(1, flagcxCloseReady);
  ASSERT_EQ(step[0].round, step[1].round);
  ASSERT_GT(step[1].round, retry);
  step[1].gate = flagcxCloseCommit;
  poll(1, flagcxCloseIdle);
  ASSERT_EQ(rollbackCallCount, 3);
  step[0].gate = flagcxCloseCommit;
  poll(0, flagcxCloseReady);
  step[0].gate = flagcxCloseCommit;
  poll(0, flagcxCloseIdle);
  poll(1, flagcxCloseIdle);
  ASSERT_EQ(rollbackCallCount, 4);
  for (auto &c : comm) {
    EXPECT_EQ(c.activeDevComms, nullptr);
    EXPECT_EQ(c.closeProgress.shmem, flagcxShmemClose::Finish);
  }
}

int devMemCreateCalls = 0;
flagcxMemAllocationInfo capturedAllocation = {};
bool capturedTracked = false;

flagcxResult_t captureDevMemCreate(flagcxComm_t, void *, size_t, flagcxWindow_t,
                                   flagcxDevMem_t devMem) {
  devMemCreateCalls++;
  capturedTracked = devMem->allocationTracked;
  if (capturedTracked) {
    capturedAllocation = {devMem->allocationBase, devMem->allocationSize,
                          devMem->allocator, devMem->allocBackend, false};
  }
  return flagcxSuccess;
}

flagcxResult_t captureDevMemDestroy(flagcxComm_t, flagcxDevMem_t) {
  return flagcxSuccess;
}

struct DevMemLifecycleCalls {
  flagcxComm_t createComm;
  void *buffer;
  size_t size;
  flagcxWindow_t window;
  flagcxDevMem_t handle;
  void *initialRawPtr;
  int initialIpcIndex;
  flagcxComm_t destroyComm;
  flagcxDevMem_t destroyedHandle;
  int createCount;
  int destroyCount;
};

DevMemLifecycleCalls devMemLifecycleCalls = {};

flagcxResult_t captureDevMemLifecycleCreate(flagcxComm_t comm, void *buffer,
                                            size_t size, flagcxWindow_t window,
                                            flagcxDevMem_t handle) {
  devMemLifecycleCalls.createComm = comm;
  devMemLifecycleCalls.buffer = buffer;
  devMemLifecycleCalls.size = size;
  devMemLifecycleCalls.window = window;
  devMemLifecycleCalls.handle = handle;
  devMemLifecycleCalls.initialRawPtr = handle->rawPtr;
  devMemLifecycleCalls.initialIpcIndex = handle->ipcIndex;
  devMemLifecycleCalls.createCount++;
  return flagcxSuccess;
}

flagcxResult_t captureDevMemLifecycleDestroy(flagcxComm_t comm,
                                             flagcxDevMem_t handle) {
  devMemLifecycleCalls.destroyComm = comm;
  devMemLifecycleCalls.destroyedHandle = handle;
  devMemLifecycleCalls.destroyCount++;
  return flagcxSuccess;
}

void checkDevMemLifecycle(flagcxWindow_t window) {
  flagcxDevApiBackend captureBackend = {};
  captureBackend.name = "capture-dev-mem-lifecycle";
  captureBackend.devMemCreate = captureDevMemLifecycleCreate;
  captureBackend.devMemDestroy = captureDevMemLifecycleDestroy;
  DevApiBackendGuard backendGuard(&captureBackend);
  devMemLifecycleCalls = {};

  flagcxComm comm = {};
  char buffer[64] = {};
  flagcxDevMem_t devMem = nullptr;
  ASSERT_EQ(flagcxDevMemCreate(&comm, buffer, sizeof(buffer), window, &devMem),
            flagcxSuccess);
  ASSERT_NE(devMem, nullptr);
  EXPECT_EQ(comm.activeDevMems, devMem);
  if (window != nullptr) {
    EXPECT_EQ(window->devMemRefs, 1u);
  }
  EXPECT_EQ(devMemLifecycleCalls.createCount, 1);
  EXPECT_EQ(devMemLifecycleCalls.createComm, &comm);
  EXPECT_EQ(devMemLifecycleCalls.buffer, buffer);
  EXPECT_EQ(devMemLifecycleCalls.size, sizeof(buffer));
  EXPECT_EQ(devMemLifecycleCalls.window, window);
  EXPECT_EQ(devMemLifecycleCalls.handle, devMem);
  EXPECT_EQ(devMemLifecycleCalls.initialRawPtr, buffer);
  EXPECT_EQ(devMemLifecycleCalls.initialIpcIndex, -1);

  // Every view belongs to its Comm, even with no IPC/cache allocations.
  // Invalid destruction must not synchronize, tear down or unlink the view.
  auto savedSync = deviceAdaptor->deviceSynchronize;
  deviceAdaptor->deviceSynchronize = []() { return flagcxRemoteError; };
  EXPECT_EQ(flagcxDevMemDestroy(nullptr, devMem), flagcxInvalidArgument);
  deviceAdaptor->deviceSynchronize = savedSync;
  EXPECT_EQ(devMemLifecycleCalls.destroyCount, 0);
  EXPECT_EQ(comm.activeDevMems, devMem);
  EXPECT_FALSE(devMem->backendDestroyed);
  EXPECT_EQ(devMem->rawPtr, buffer);
  if (window != nullptr) {
    EXPECT_EQ(window->devMemRefs, 1u);
  }

  EXPECT_EQ(flagcxDevMemDestroy(&comm, devMem), flagcxSuccess);
  EXPECT_EQ(comm.activeDevMems, nullptr);
  if (window != nullptr) {
    EXPECT_EQ(window->devMemRefs, 0u);
  }
  EXPECT_EQ(devMemLifecycleCalls.destroyCount, 1);
  EXPECT_EQ(devMemLifecycleCalls.destroyComm, &comm);
  EXPECT_EQ(devMemLifecycleCalls.destroyedHandle, devMem);
}

TEST(DevMemApiHostTest, CreateAndDestroyWithWindow) {
  flagcxWindow window = {};
  window.vendorBase = reinterpret_cast<flagcxInnerWindow_t>(&window);
  checkDevMemLifecycle(&window);
}

TEST(DevMemApiHostTest, CreateAndDestroyWithoutWindow) {
  checkDevMemLifecycle(nullptr);
}

TEST(DevMemApiHostTest, NullCommRejectionLeavesViewForCommDestroy) {
  flagcxDevApiBackend backend = {};
  backend.name = "capture-dev-mem-lifecycle";
  backend.devMemCreate = captureDevMemLifecycleCreate;
  backend.devMemDestroy = captureDevMemLifecycleDestroy;
  DevApiBackendGuard guard(&backend);
  devMemLifecycleCalls = {};
  flagcxComm_t comm = nullptr;
  ASSERT_EQ(flagcxCalloc(&comm, 1), flagcxSuccess);
  comm->commType = flagcxCommunicatorHomo;
  comm->nranks = comm->localRanks = 1;
  comm->ipcTable = comm->ipcTableInline;
  comm->ipcTableCapacity = FLAGCX_MAX_IPC_ENTRIES;
  char buffer[64] = {};
  flagcxDevMem_t view = nullptr;
  ASSERT_EQ(flagcxDevMemCreate(comm, buffer, sizeof(buffer), nullptr, &view),
            flagcxSuccess);
  EXPECT_EQ(flagcxDevMemDestroy(nullptr, view), flagcxInvalidArgument);
  EXPECT_EQ(comm->activeDevMems, view);
  ASSERT_EQ(flagcxCommDestroy(comm), flagcxSuccess);
  EXPECT_EQ(devMemLifecycleCalls.destroyCount, 1);
}

TEST_F(DefaultDevCommCleanupTest,
       RequiredProxyRejectsUnencodableMrWithoutLeakingView) {
  char data[8] = {};
  flagcxComm comm = {};
  flagcxHeteroComm hc = {};
  flagcxProxyState proxy = {};
  flagcxDevCommInternal dc = {};
  comm.localRanks = hc.nRanks = 1;
  comm.heteroComm = &hc;
  comm.devNetCommHandle = &dc;
  hc.proxyState = &proxy;
  proxy.kernelState.contextCount = dc.contextCount = 1;
  dc.fifoBuffers[0] = data;

  flagcxOneSideHandleInfo owner = {}, mr = {};
  flagcxOneSideHandleInfo *slots[129] = {&owner};
  slots[127] = slots[128] = &mr;
  hc.oneSideHandles = slots;
  hc.oneSideHandleCount = 129;
  void *peers[] = {data};
  void **contexts[] = {peers, peers};
  owner.contextSendComms = contexts;
  owner.nContexts = 2;
  owner.nRanks = mr.nRanks = 1;
  uintptr_t base = reinterpret_cast<uintptr_t>(data);
  size_t size = sizeof(data);
  flagcxNetMrInfo info = {};
  mr.baseVas = &base;
  mr.regionSizes = &size;
  mr.localMrHandle = data;
  mr.mrInfos = &info;

  flagcxSymWindow sym = {};
  sym.localBase = data;
  sym.mrBase = base;
  sym.ipcSlot = -1;
  flagcxWindow window = {};
  window.isSymmetricDefault = true;
  window.defaultBase = &sym;
  window.userBase = data;
  window.userSize = size;
  flagcxDevMem_t view = nullptr;
  sym.mrIndex = 128;
  EXPECT_EQ(flagcxDevMemCreate(&comm, data, size, &window, &view),
            flagcxInvalidUsage);
  EXPECT_EQ(view, nullptr);
  EXPECT_EQ(window.devMemRefs, 0u);
  EXPECT_EQ(comm.activeDevMems, nullptr);
  sym.mrIndex = 127;
  ASSERT_EQ(flagcxDevMemCreate(&comm, data, size, &window, &view),
            flagcxSuccess);
  EXPECT_EQ(view->mrIndex, 127);
  EXPECT_EQ(flagcxDevMemDestroy(&comm, view), flagcxSuccess);
  EXPECT_EQ(window.devMemRefs, 0u);

  // With no explicit index the same window can use the address match.
  sym.mrIndex = -1;
  ASSERT_EQ(flagcxDevMemCreate(&comm, data, size, &window, &view),
            flagcxSuccess);
  EXPECT_EQ(view->mrIndex, 127);
  EXPECT_EQ(flagcxDevMemDestroy(&comm, view), flagcxSuccess);
}

TEST_F(DefaultDevCommCleanupTest, RegistrationRollbackOnlyRetainsFailedMr) {
  bootstrapCollState coll = {};
  coll.nranks = 1;
  bootstrapState bootstrap = {};
  bootstrap.mode = FLAGCX_BOOTSTRAP_COLL;
  bootstrap.coll = &coll;
  flagcxHeteroComm hc = {};
  hc.bootstrap = &bootstrap;
  hc.nRanks = 1;
  // Reuse an existing connection so registration needs no device or network.
  char data[8] = {};
  void *recv[] = {data};
  flagcxOneSideHandleInfo owner = {};
  owner.fullRecvComms = recv;
  flagcxOneSideHandleInfo *slots[] = {&owner, nullptr};
  hc.oneSideHandles = slots;
  hc.oneSideHandleCount = 1;
  hc.oneSideHandleCapacity = 2;

  testDeviceAdaptor.symPhysSegmentCount = nullptr;
  flagcxNetAdaptor net = {};
  hc.netAdaptor = &net;
  net.iput = [](void *, uint64_t, uint64_t, size_t, int, int, void **, void **,
                void **) { return flagcxNotSupported; };
  net.getMrInfo = [](void *, flagcxNetMrInfo *) { return flagcxNotSupported; };
  net.regMr = [](void *, void *ptr, size_t, int, int, void **handle) {
    *handle = ptr;
    return flagcxSystemError;
  };
  net.deregMr = recordMrDeregister;
  bool pending = true;
  int slot = 0;
  auto registerMr = [&]() {
    return flagcxOneSideRegisterInternal(&hc, data, sizeof(data), false, true,
                                         &slot, &pending);
  };
  EXPECT_EQ(registerMr(), flagcxSystemError);
  EXPECT_FALSE(pending);
  EXPECT_EQ(slot, -1);
  EXPECT_EQ(hc.pendingOneSideCleanup, nullptr);
  ASSERT_EQ(cleanupEvents.size(), 1u);
  EXPECT_EQ(cleanupEvents[0].ptr, data);

  net.deregMr = [](void *, void *) { return flagcxRemoteError; };
  EXPECT_EQ(registerMr(), flagcxRemoteError);
  EXPECT_TRUE(pending);
  EXPECT_EQ(slot, -1);
  EXPECT_EQ(hc.oneSideHandleCount, 1);
  EXPECT_EQ(slots[1], nullptr);
  auto *retained = hc.pendingOneSideCleanup;
  ASSERT_NE(retained, nullptr);
  EXPECT_EQ(retained->localMrHandle, data);
  EXPECT_EQ(retained->cleanupNext, nullptr);
  EXPECT_EQ(flagcxOneSideRetryPendingCleanup(&hc), flagcxRemoteError);
  EXPECT_EQ(hc.pendingOneSideCleanup, retained);
  net.deregMr = recordMrDeregister;
  EXPECT_EQ(flagcxOneSideRetryPendingCleanup(&hc), flagcxSuccess);
  EXPECT_EQ(hc.pendingOneSideCleanup, nullptr);
  ASSERT_EQ(cleanupEvents.size(), 2u);
  EXPECT_EQ(cleanupEvents[1].ptr, data);
}

TEST_F(DefaultDevCommCleanupTest, ProxyLimitsSkipUniformAndRollbackFailedCopy) {
  flagcxNetAdaptor net = {};
  net.deregMr = recordMrDeregister;
  flagcxHeteroComm hc = {};
  hc.netAdaptor = &net;
  hc.nRanks = 2;
  char data[64] = {};
  auto *mr = makeRegistration(data, data, 2);
  ASSERT_NE(mr, nullptr);
  mr->regionSizes[0] = mr->regionSizes[1] = sizeof(data);
  mr->baseVas[1] = 1024;
  testDeviceAdaptor.deviceMalloc = injectDeviceMallocFailure;
  testDeviceAdaptor.deviceMemcpy = [](void *, void *, size_t,
                                      flagcxMemcpyType_t, flagcxStream_t,
                                      void *) { return flagcxRemoteError; };
  EXPECT_EQ(flagcxOneSidePrepareProxyLimits(mr), flagcxSuccess);
  EXPECT_EQ(deviceMallocCallCount, 0);
  EXPECT_EQ(mr->devRegionLimits, nullptr);
  // The peer VA can constrain the limit even for identical lengths.
  mr->baseVas[1] = UINTPTR_MAX - 7;
  failDeviceMallocCall = 1;
  EXPECT_EQ(flagcxOneSidePrepareProxyLimits(mr), flagcxSystemError);
  EXPECT_EQ(mr->devRegionLimits, nullptr);
  EXPECT_EQ(flagcxOneSidePrepareProxyLimits(mr), flagcxRemoteError);
  auto *pending = mr->devRegionLimits;
  ASSERT_NE(pending, nullptr);
  // A failed copy never publishes the MR. Teardown retries its rollback.
  hc.pendingOneSideCleanup = mr;
  testDeviceAdaptor.deviceFree = failDeviceFreeAtCall;
  failDeviceFreeCall = 1;
  EXPECT_EQ(flagcxOneSideDeregister(&hc), flagcxRemoteError);
  ASSERT_EQ(hc.pendingOneSideCleanup, mr);
  EXPECT_EQ(mr->devRegionLimits, pending);
  EXPECT_EQ(mr->localMrHandle, nullptr);
  EXPECT_EQ(flagcxOneSideDeregister(&hc), flagcxSuccess);
  EXPECT_EQ(hc.pendingOneSideCleanup, nullptr);
  ASSERT_EQ(deviceFreedPtrs.size(), 1u);
  EXPECT_EQ(deviceFreedPtrs[0], pending);
}

TEST_F(DefaultDevCommCleanupTest, RawViewRetainsUniformProxyMrSlot) {
  char data[64] = {};
  flagcxNetAdaptor net = {};
  net.deregMr = recordMrDeregister;
  flagcxComm comm = {};
  flagcxHeteroComm hc = {};
  flagcxProxyState proxy = {};
  flagcxDevCommInternal dc = {};
  comm.localRanks = 1;
  comm.nranks = hc.nRanks = 2;
  comm.heteroComm = &hc;
  comm.devNetCommHandle = &dc;
  hc.ownerComm = &comm;
  hc.proxyState = &proxy;
  hc.netAdaptor = &net;
  proxy.kernelState.contextCount = dc.contextCount = 1;
  dc.fifoBuffers[0] = data;

  // Slot zero owns the connections. Slot one can be reused on deregistration.
  flagcxOneSideHandleInfo owner = {};
  void *peers[] = {data, data};
  void **contexts[] = {peers, peers};
  owner.contextSendComms = contexts;
  owner.nContexts = 2;
  owner.nRanks = hc.nRanks;
  auto *mr = makeRegistration(data, data, hc.nRanks);
  ASSERT_NE(mr, nullptr);
  mr->windowRefs = 1;
  mr->baseVas[1] = 1024;
  mr->regionSizes[0] = mr->regionSizes[1] = sizeof(data);
  ASSERT_EQ(flagcxOneSidePrepareProxyLimits(mr), flagcxSuccess);
  ASSERT_EQ(mr->devRegionLimits, nullptr);
  flagcxOneSideHandleInfo *slots[] = {&owner, mr};
  hc.oneSideHandles = slots;
  hc.oneSideHandleCount = 2;

  flagcxDevMem_t raw = nullptr;
  ASSERT_EQ(flagcxDevMemCreate(&comm, data, sizeof(data), nullptr, &raw),
            flagcxSuccess);
  ASSERT_EQ(raw->mrIndex, 1);
  ASSERT_EQ(raw->boundWindow, nullptr);
  ASSERT_EQ(flagcxOneSideDeregisterInternal(&hc, 1), flagcxInvalidUsage);
  ASSERT_EQ(slots[1], mr);
  EXPECT_EQ(mr->windowRefs, 1u);
  EXPECT_TRUE(cleanupEvents.empty());
  ASSERT_EQ(flagcxDevMemDestroy(&comm, raw), flagcxSuccess);
  ASSERT_EQ(flagcxOneSideDeregisterInternal(&hc, 1), flagcxSuccess);
  EXPECT_EQ(slots[1], nullptr);
  ASSERT_EQ(cleanupEvents.size(), 1u);
  EXPECT_EQ(cleanupEvents[0].kind, CleanupEventKind::Deregister);
}

TEST_F(DefaultDevCommCleanupTest, ViewsBorrowWorldLimitsUntilLastMrRelease) {
  char data[64] = {};
  flagcxNetAdaptor net = {};
  net.deregMr = recordMrDeregister;
  flagcxHeteroComm hc = {};
  flagcxProxyState proxy = {};
  flagcxDevCommInternal dc = {};
  flagcxComm comm = {};
  comm.localRanks = 1;
  comm.nranks = hc.nRanks = 3;
  comm.heteroComm = &hc;
  comm.devNetCommHandle = &dc;
  hc.proxyState = &proxy;
  hc.netAdaptor = &net;
  proxy.kernelState.contextCount = dc.contextCount = 1;
  dc.fifoBuffers[0] = data;

  auto *mr = makeRegistration(data, data, 3);
  ASSERT_NE(mr, nullptr);
  mr->regionSizes[0] = mr->regionSizes[2] = sizeof(data);
  mr->regionSizes[1] = 8;
  mr->baseVas[1] = 1024;
  mr->baseVas[2] = UINTPTR_MAX - 48;
  testDeviceAdaptor.deviceMalloc = recordDeviceMalloc;
  testDeviceAdaptor.deviceMemcpy = [](void *dst, void *src, size_t bytes,
                                      flagcxMemcpyType_t type, flagcxStream_t,
                                      void *) {
    EXPECT_EQ(type, flagcxMemcpyHostToDevice);
    memcpy(dst, src, bytes);
    return flagcxSuccess;
  };
  ASSERT_EQ(flagcxOneSidePrepareProxyLimits(mr), flagcxSuccess);
  auto *limits = mr->devRegionLimits;
  ASSERT_NE(limits, nullptr);
  EXPECT_EQ(limits[0], 64u);
  EXPECT_EQ(limits[1], 8u);
  EXPECT_EQ(limits[2], 48u);
  mr->windowRefs = 2;
  mr->ownsConnections = 1;
  void *peers[] = {data, data, data};
  void **contexts[] = {peers, peers};
  mr->contextSendComms = contexts;
  mr->nContexts = 2;
  hc.oneSideHandles = &mr;
  hc.oneSideHandleCount = 1;
  flagcxSymWindow sym = {};
  sym.localBase = data;
  sym.mrBase = uintptr_t(data);
  sym.mrIndex = 0;
  sym.ipcSlot = -1;
  flagcxWindow window = {};
  window.isSymmetricDefault = true;
  window.defaultBase = &sym;
  window.userBase = data;
  window.userSize = sizeof(data);

  flagcxDevMem_t views[2] = {};
  for (int i = 0; i < 2; ++i) {
    ASSERT_EQ(flagcxDevMemCreate(&comm, data + i, 8, &window, &views[i]),
              flagcxSuccess);
    using Traits = CommTraits<DefaultBackend<DefaultPlatform>>;
    auto *w = static_cast<Traits::Window *>(views[i]->window);
    ASSERT_NE(w, nullptr);
    EXPECT_EQ(w->mrPeerLimits, limits);
    EXPECT_EQ(w->mrPeerCount, 3);
  }
  for (auto view : views)
    EXPECT_EQ(flagcxDevMemDestroy(&comm, view), flagcxSuccess);
  hc.ownerComm = &comm;
  flagcxDevMem_t raw = nullptr;
  ASSERT_EQ(flagcxDevMemCreate(&comm, data, 8, nullptr, &raw), flagcxSuccess);
  ASSERT_EQ(raw->mrIndex, 0);
  EXPECT_EQ(flagcxOneSideDeregisterInternal(&hc, 0), flagcxSuccess);
  EXPECT_EQ(flagcxOneSideDeregisterInternal(&hc, 0), flagcxInvalidUsage);
  EXPECT_EQ(mr->devRegionLimits, limits);
  ASSERT_EQ(flagcxDevMemDestroy(&comm, raw), flagcxSuccess);
  EXPECT_EQ(mr->windowRefs, 1u);
  EXPECT_TRUE(cleanupEvents.empty());

  testDeviceAdaptor.deviceFree = failDeviceFreeAtCall;
  failDeviceFreeCall = 1;
  EXPECT_EQ(flagcxOneSideDeregisterInternal(&hc, 0), flagcxRemoteError);
  EXPECT_EQ(mr->localMrHandle, nullptr);
  EXPECT_EQ(mr->devRegionLimits, limits);
  EXPECT_EQ(mr->windowRefs, 1u);
  EXPECT_EQ(flagcxOneSideDeregisterInternal(&hc, 0), flagcxSuccess);
  ASSERT_NE(mr, nullptr);
  EXPECT_EQ(mr->devRegionLimits, nullptr);
  EXPECT_EQ(mr->windowRefs, 0u);
  EXPECT_EQ(mr->contextSendComms, contexts);
  ASSERT_EQ(cleanupEvents.size(), 2u);
  EXPECT_EQ(cleanupEvents[0].kind, CleanupEventKind::Deregister);
  EXPECT_EQ(cleanupEvents[1].kind, CleanupEventKind::BufferFree);
  ASSERT_EQ(deviceFreedPtrs.size(), 1u);
  EXPECT_EQ(deviceFreedPtrs[0], limits);
  freeRegistration(mr);
}

TEST_F(DefaultDevCommCleanupTest,
       IpcWindowSubviewBorrowsSlotAndRejectsOutOfBounds) {
  char local[128] = {}, peer[128] = {};
  void *peers[] = {local, peer};
  flagcxComm comm = {};
  comm.localRanks = 2;
  auto &entry = comm.ipcTable[0];
  entry.inUse = entry.ownerHeld = true;
  entry.basePtr = local;
  entry.size = sizeof(local);
  entry.nPeers = 2;
  entry.hostPeerPtrs = entry.devPeerPtrs = peers;
  flagcxPeerLayout limits[] = {{0, sizeof(local)}, {0, 40}};
  entry.devPeerLayouts = limits;
  flagcxSymWindow sym = {};
  sym.localBase = local;
  sym.heapSize = sizeof(local);
  sym.mrIndex = -1;
  sym.ipcSlot = 0;
  flagcxWindow window = {};
  window.isSymmetricDefault = true;
  window.defaultBase = &sym;
  flagcxDevMem_t view = nullptr;
  window.userBase = local;
  window.userSize = 80;
  EXPECT_EQ(flagcxDevMemCreate(&comm, local + 32, 49, &window, &view),
            flagcxInvalidUsage);
  EXPECT_EQ(view, nullptr);
  EXPECT_EQ(window.devMemRefs, 0u);
  EXPECT_EQ(entry.refCount, 0u);
  ASSERT_EQ(flagcxDevMemCreate(&comm, local + 32, 48, &window, &view),
            flagcxSuccess);
  ASSERT_NE(view->window, nullptr);
  EXPECT_EQ(view->segmentedPeerLayouts, nullptr);
  flagcxDevMem_t second = nullptr;
  ASSERT_EQ(flagcxDevMemCreate(&comm, local, 64, &window, &second),
            flagcxSuccess);
  EXPECT_EQ(entry.refCount, 2u);
  EXPECT_EQ(releaseIpcTableSlot(&comm, 0), flagcxInvalidUsage);
  EXPECT_TRUE(entry.inUse); // Rejected teardown has not changed readiness.
  ASSERT_EQ(flagcxDevMemDestroy(&comm, view), flagcxSuccess);
  EXPECT_EQ(entry.refCount, 1u);
  EXPECT_EQ(entry.devPeerLayouts, limits);
  EXPECT_EQ(second->ipcIndex, 0);
  EXPECT_EQ(second->segmentedPeerLayouts, nullptr);
  ASSERT_EQ(flagcxDevMemDestroy(&comm, second), flagcxSuccess);
  EXPECT_EQ(entry.refCount, 0u);
  EXPECT_TRUE(entry.inUse);
  EXPECT_EQ(entry.devPeerLayouts, limits);
  view = nullptr;
  EXPECT_EQ(flagcxDevMemCreate(&comm, local + 120, 16, &window, &view),
            flagcxInvalidUsage);
  EXPECT_EQ(view, nullptr);
  EXPECT_EQ(entry.refCount, 0u);
  entry.nPeers = 1;
  EXPECT_EQ(flagcxDevMemCreate(&comm, local, 8, &window, &view),
            flagcxInvalidUsage);
  EXPECT_EQ(entry.refCount, 0u);
  entry.nPeers = 2;
  entry.devPeerPtrs = nullptr;
  EXPECT_EQ(flagcxDevMemCreate(&comm, local, 8, &window, &view),
            flagcxInvalidUsage);
  EXPECT_EQ(entry.refCount, 0u);
  EXPECT_EQ(window.devMemRefs, 0u);
  entry.devPeerPtrs = peers;
  entry.devPeerLayouts = nullptr;
  EXPECT_EQ(flagcxDevMemCreate(&comm, local, 8, &window, &view),
            flagcxInvalidUsage);
  EXPECT_EQ(entry.refCount, 0u);
  EXPECT_EQ(window.devMemRefs, 0u);
  entry.hostPeerPtrs = entry.devPeerPtrs = nullptr; // stack-owned test arrays
}

TEST_F(DefaultDevCommCleanupTest, DevicePointersFreeOnDestroy) {
  flagcxComm comm = {};
  for (int i = 0; i < 40; i++) {
    flagcxDevMem_t devMem =
        static_cast<flagcxDevMem_t>(calloc(1, sizeof(*devMem)));
    ASSERT_NE(devMem, nullptr);
    pthread_mutex_init(&devMem->cachedPtrMutex, nullptr);
    devMem->ipcIndex = -1;
    ASSERT_EQ(allocateTestBuffer(&devMem->cachedDevicePtr, 8), flagcxSuccess);
    ASSERT_EQ(allocateTestBuffer(&devMem->segmentedPeerLayouts, 8),
              flagcxSuccess);
    ASSERT_EQ(flagcxDevMemDestroy(&comm, devMem), flagcxSuccess);
  }
  for (int i = 0; i < 20; i++) {
    flagcxDevComm_t devComm =
        static_cast<flagcxDevComm_t>(calloc(1, sizeof(*devComm)));
    ASSERT_NE(devComm, nullptr);
    pthread_mutex_init(&devComm->cachedPtrMutex, nullptr);
    devComm->barrierIpcIndex = -1;
    devComm->signalIpcSlot = -1;
    ASSERT_EQ(allocateTestBuffer(&devComm->cachedDevicePtr, 8), flagcxSuccess);
    ASSERT_EQ(allocateTestBuffer(&devComm->cachedNetContextsPtr, 8),
              flagcxSuccess);
    ASSERT_EQ(allocateTestBuffer(&devComm->cachedGridBarrierPtr, 8),
              flagcxSuccess);
    ASSERT_EQ(flagcxDevCommDestroy(&comm, devComm), flagcxSuccess);
  }

  // Each destroy releases its cached device pointers immediately.
  ASSERT_EQ(deviceFreedPtrs.size(), allocatedPtrs.size());
  std::unordered_set<void *> freed(deviceFreedPtrs.begin(),
                                   deviceFreedPtrs.end());
  EXPECT_EQ(freed.size(), allocatedPtrs.size());
}

TEST_F(DefaultDevCommCleanupTest, CachedDevicePointerFreeRetriesLocally) {
  flagcxComm comm = {};
  flagcxDevMem_t devMem =
      static_cast<flagcxDevMem_t>(calloc(1, sizeof(*devMem)));
  ASSERT_NE(devMem, nullptr);
  pthread_mutex_init(&devMem->cachedPtrMutex, nullptr);
  devMem->ipcIndex = -1;
  ASSERT_EQ(allocateTestBuffer(&devMem->cachedDevicePtr, 8), flagcxSuccess);
  void *cached = devMem->cachedDevicePtr;
  testDeviceAdaptor.deviceFree = failDeviceFreeAtCall;
  failDeviceFreeCall = 1;
  EXPECT_EQ(flagcxDevMemDestroy(&comm, devMem), flagcxRemoteError);
  EXPECT_EQ(devMem->cachedDevicePtr, cached);
  EXPECT_EQ(flagcxDevMemDestroy(&comm, devMem), flagcxSuccess);
  EXPECT_EQ(deviceFreedPtrs.size(), 1u);
  EXPECT_EQ(deviceFreedPtrs[0], cached);
}

TEST_F(DefaultDevCommCleanupTest, DevMemDoesNotReleaseOwnerIpcSlot) {
  flagcxComm comm = {};
  flagcxDevMem_t devMem =
      static_cast<flagcxDevMem_t>(calloc(1, sizeof(*devMem)));
  ASSERT_NE(devMem, nullptr);
  pthread_mutex_init(&devMem->cachedPtrMutex, nullptr);
  devMem->ipcIndex = 2;
  comm.ipcTable[2].inUse = true;
  comm.ipcTable[2].ownerHeld = true;
  comm.ipcTable[2].refCount = 1;
  ASSERT_EQ(flagcxDevMemDestroy(&comm, devMem), flagcxSuccess);
  EXPECT_TRUE(comm.ipcTable[2].inUse);
  EXPECT_EQ(comm.ipcTable[2].refCount, 0u);
  ASSERT_EQ(releaseIpcTableSlot(&comm, 2), flagcxSuccess);
  EXPECT_FALSE(comm.ipcTable[2].inUse);
}

int failBackendMemDestroyCalls = 0;

flagcxResult_t failBackendMemDestroyOnce(flagcxComm_t, flagcxDevMem_t) {
  failBackendMemDestroyCalls++;
  return failBackendMemDestroyCalls == 1 ? flagcxRemoteError : flagcxSuccess;
}

TEST(DevMemApiHostTest, BackendDestroyFailureKeepsWindowOwnedForRetry) {
  flagcxDevApiBackend captureBackend = {};
  captureBackend.name = "retry-window-destroy";
  captureBackend.devMemCreate = captureDevMemLifecycleCreate;
  captureBackend.devMemDestroy = failBackendMemDestroyOnce;
  DevApiBackendGuard backendGuard(&captureBackend);

  flagcxComm comm = {};
  char buffer[8] = {};
  flagcxDevMem_t devMem = nullptr;
  failBackendMemDestroyCalls = 0;
  ASSERT_EQ(flagcxDevMemCreate(&comm, buffer, sizeof(buffer), nullptr, &devMem),
            flagcxSuccess);
  devMem->ipcIndex = 3;
  comm.ipcTable[3].inUse = true;
  comm.ipcTable[3].refCount = 1;
  EXPECT_EQ(flagcxDevMemDestroy(&comm, devMem), flagcxRemoteError);
  EXPECT_EQ(devMem->rawPtr, buffer);
  EXPECT_EQ(devMem->ipcIndex, 3);
  EXPECT_TRUE(comm.ipcTable[3].inUse);
  EXPECT_EQ(flagcxDevMemDestroy(&comm, devMem), flagcxSuccess);
  EXPECT_EQ(failBackendMemDestroyCalls, 2);
  EXPECT_FALSE(comm.ipcTable[3].inUse);
}

class TrackedAllocationGuard {
public:
  explicit TrackedAllocationGuard(const flagcxMemAllocationInfo &info)
      : base_(info.base) {
    EXPECT_EQ(globalMemAllocRegistry.insert(info), flagcxSuccess);
  }
  ~TrackedAllocationGuard() { globalMemAllocRegistry.erase(base_); }

private:
  void *base_;
};

TEST(DevMemProvenanceTest, PropagatesNativeAllocationProvenance) {
  void *allocation = malloc(256);
  ASSERT_NE(allocation, nullptr);
  const flagcxMemAllocator_t allocator = flagcxMemCCL;
  const flagcxMemAllocBackend_t backend = flagcxMemAllocBackendNative;
  TrackedAllocationGuard allocationGuard(
      {allocation, 256, allocator, backend, false});

  flagcxDevApiBackend captureBackend = {};
  captureBackend.name = "capture-provenance";
  captureBackend.devMemCreate = captureDevMemCreate;
  captureBackend.devMemDestroy = captureDevMemDestroy;
  DevApiBackendGuard backendGuard(&captureBackend);
  devMemCreateCalls = 0;
  capturedTracked = false;

  flagcxComm comm = {};
  flagcxDevMem_t devMem = nullptr;
  EXPECT_EQ(flagcxDevMemCreate(&comm, static_cast<char *>(allocation) + 32, 64,
                               nullptr, &devMem),
            flagcxSuccess);
  ASSERT_NE(devMem, nullptr);
  EXPECT_EQ(devMemCreateCalls, 1);
  EXPECT_TRUE(capturedTracked);
  EXPECT_EQ(capturedAllocation.base, allocation);
  EXPECT_EQ(capturedAllocation.size, 256u);
  EXPECT_EQ(capturedAllocation.allocator, allocator);
  EXPECT_EQ(capturedAllocation.backend, backend);
  EXPECT_EQ(flagcxDevMemDestroy(&comm, devMem), flagcxSuccess);
  free(allocation);
}

TEST(DevMemProvenanceTest, RejectsRangeBeyondTrackedAllocation) {
  void *allocation = malloc(256);
  ASSERT_NE(allocation, nullptr);
  const flagcxMemAllocationInfo info = {allocation, 256, flagcxMemCCL,
                                        flagcxMemAllocBackendNative, false};
  TrackedAllocationGuard allocationGuard(info);

  flagcxDevApiBackend captureBackend = {};
  captureBackend.name = "capture-provenance";
  captureBackend.devMemCreate = captureDevMemCreate;
  captureBackend.devMemDestroy = captureDevMemDestroy;
  DevApiBackendGuard backendGuard(&captureBackend);
  devMemCreateCalls = 0;

  flagcxComm comm = {};
  flagcxDevMem_t devMem = nullptr;
  EXPECT_EQ(flagcxDevMemCreate(&comm, static_cast<char *>(allocation) + 192, 65,
                               nullptr, &devMem),
            flagcxInvalidUsage);
  EXPECT_EQ(devMem, nullptr);
  EXPECT_EQ(devMemCreateCalls, 0);
  free(allocation);
}

#ifndef FLAGCX_TEST_ALLOCATOR_SHMEM
TEST(DevMemProvenanceTest, DefaultBackendAllowsExternalCclUserBuffer) {
  void *allocation = malloc(64);
  ASSERT_NE(allocation, nullptr);

  flagcxDevApiBackend captureBackend = {};
  captureBackend.name = "capture-provenance";
  captureBackend.devMemCreate = captureDevMemCreate;
  captureBackend.devMemDestroy = captureDevMemDestroy;
  DevApiBackendGuard backendGuard(&captureBackend);
  devMemCreateCalls = 0;
  capturedTracked = true;

  flagcxComm comm = {};
  flagcxDevMem_t devMem = nullptr;
  EXPECT_EQ(flagcxDevMemCreate(&comm, allocation, 64, nullptr, &devMem),
            flagcxSuccess);
  ASSERT_NE(devMem, nullptr);
  EXPECT_EQ(devMemCreateCalls, 1);
  EXPECT_FALSE(capturedTracked);
  EXPECT_EQ(flagcxDevMemDestroy(&comm, devMem), flagcxSuccess);
  free(allocation);
}
#endif

} // namespace

namespace {
int hostSyncCalls = 0;
flagcxResult_t failHostSynchronizeOnce() {
  return ++hostSyncCalls == 1 ? flagcxRemoteError : flagcxSuccess;
}
int synchronizedBackendDestroys = 0;
flagcxResult_t countSynchronizedDevCommDestroy(flagcxComm_t, flagcxDevComm_t) {
  ++synchronizedBackendDestroys;
  return flagcxSuccess;
}
flagcxResult_t countSynchronizedDevMemDestroy(flagcxComm_t, flagcxDevMem_t) {
  ++synchronizedBackendDestroys;
  return flagcxSuccess;
}
} // namespace

TEST(DevCommRequirementsTest, DestroyDoesNotSynchronizeUnrelatedDeviceWork) {
  flagcxDevApiBackend backend = {};
  backend.name = "sync-retry";
  backend.devCommCreate = captureDevCommCreate;
  backend.devCommDestroy = countSynchronizedDevCommDestroy;
  DevApiBackendGuard guard(&backend);
  flagcxComm comm = {};
  comm.nranks = comm.localRanks = 1;
  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  flagcxDevComm_t handle = nullptr;
  ASSERT_EQ(flagcxDevCommCreate(&comm, &reqs, &handle), flagcxSuccess);
  deviceAdaptor->deviceSynchronize = failHostSynchronizeOnce;
  hostSyncCalls = synchronizedBackendDestroys = 0;
  ASSERT_EQ(flagcxDevCommDestroy(&comm, handle), flagcxSuccess);
  EXPECT_EQ(hostSyncCalls, 0);
  EXPECT_EQ(synchronizedBackendDestroys, 1);
  EXPECT_EQ(comm.activeDevComms, nullptr);
  EXPECT_EQ(comm.devCommCount, 0);
}

TEST(DevMemApiHostTest, DestroyViewDoesNotSynchronizeUnrelatedDeviceWork) {
  flagcxDevApiBackend backend = {};
  backend.name = "sync-retry";
  backend.devMemCreate = captureDevMemCreate;
  backend.devMemDestroy = countSynchronizedDevMemDestroy;
  DevApiBackendGuard guard(&backend);
  flagcxComm comm = {};
  char buffer[16] = {};
  flagcxDevMem_t handle = nullptr;
  ASSERT_EQ(flagcxDevMemCreate(&comm, buffer, sizeof(buffer), nullptr, &handle),
            flagcxSuccess);
  deviceAdaptor->deviceSynchronize = failHostSynchronizeOnce;
  hostSyncCalls = synchronizedBackendDestroys = 0;
  ASSERT_EQ(flagcxDevMemDestroy(&comm, handle), flagcxSuccess);
  EXPECT_EQ(hostSyncCalls, 0);
  EXPECT_EQ(synchronizedBackendDestroys, 1);
  EXPECT_EQ(comm.activeDevMems, nullptr);
}
