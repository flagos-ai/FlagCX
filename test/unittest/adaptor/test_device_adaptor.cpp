/*************************************************************************
 * Copyright (c) 2025. All Rights Reserved.
 * Single device adaptor test - no multi-GPU or MPI required
 ************************************************************************/

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include <unistd.h>

#include "adaptor.h"
#include "flagcx.h"
#include "flagcx_tuner.h"
#include "global_comm.h"
#include "topo.h"

TEST(DeviceAdaptorCompatibilityTest, V1UpgradePreservesSignalAcquire) {
  // The v1 plugin prefix is frozen: 32 bytes of name plus 48 function
  // pointers on every supported 64-bit platform. New fields belong only to
  // the latest in-process representation.
  static_assert(sizeof(void *) == 8, "FlagCX plugins require a 64-bit ABI");
  static_assert(sizeof(flagcxDeviceAdaptor_v1) == 416,
                "flagcxDeviceAdaptor_v1 ABI changed");
  static_assert(offsetof(flagcxDeviceAdaptor_latest, hostRegister) ==
                    sizeof(flagcxDeviceAdaptor_v1),
                "latest adaptor no longer preserves the v1 prefix");

  flagcxDeviceAdaptor_v1 v1 = {};
  flagcxDeviceAdaptor_latest latest = {};

  flagcxDeviceAdaptorUpgradeV1(&v1, &latest);

  EXPECT_EQ(latest.deviceMallocWithFlags, nullptr);
  EXPECT_EQ(latest.getPointerType, nullptr);
  EXPECT_EQ(latest.getAddressRange, nullptr);
  EXPECT_EQ(latest.symMulticastImport, nullptr);
  EXPECT_EQ(latest.symFlatMappingUnmap, nullptr);
  EXPECT_EQ(latest.symFlatVaFree, nullptr);
  EXPECT_EQ(latest.symMulticastMappingUnmap, nullptr);
  EXPECT_EQ(latest.symMulticastVaFree, nullptr);
  EXPECT_EQ(latest.gdrFlushRequirements,
            static_cast<uint32_t>(FLAGCX_GDR_WRITE_REQUIRES_FLUSH));
  EXPECT_EQ(latest.gdrDeviceFamily, FLAGCX_GDR_DEVICE_UNKNOWN);
  EXPECT_EQ(latest.getDeviceArchitecture, nullptr);
  EXPECT_EQ(latest.vmmMrCaps, static_cast<uint32_t>(FLAGCX_VMM_MR_CAP_NONE));
  EXPECT_NE(latest.internalFlags & FLAGCX_DEVICE_ADAPTOR_INTERNAL_LEGACY_V1,
            0u);
  EXPECT_TRUE(flagcxDeviceAdaptorNativeAllocIsVmm(&latest, true));
  EXPECT_FALSE(flagcxDeviceAdaptorNativeAllocIsVmm(&latest, false));
}

TEST(GdrFlushPolicyTest, AppliesIndependentTriStateOverrides) {
  const uint32_t both =
      FLAGCX_GDR_READ_REQUIRES_FLUSH | FLAGCX_GDR_WRITE_REQUIRES_FLUSH;

  EXPECT_EQ(flagcxApplyGdrFlushRequirementOverrides(both, -1, -1), both);
  EXPECT_EQ(flagcxApplyGdrFlushRequirementOverrides(both, 0, -1),
            static_cast<uint32_t>(FLAGCX_GDR_WRITE_REQUIRES_FLUSH));
  EXPECT_EQ(flagcxApplyGdrFlushRequirementOverrides(both, -1, 0),
            static_cast<uint32_t>(FLAGCX_GDR_READ_REQUIRES_FLUSH));
  EXPECT_EQ(flagcxApplyGdrFlushRequirementOverrides(both, 0, 0),
            static_cast<uint32_t>(FLAGCX_GDR_FLUSH_NONE));
  EXPECT_EQ(
      flagcxApplyGdrFlushRequirementOverrides(FLAGCX_GDR_FLUSH_NONE, 1, 0),
      static_cast<uint32_t>(FLAGCX_GDR_READ_REQUIRES_FLUSH));
  EXPECT_EQ(
      flagcxApplyGdrFlushRequirementOverrides(FLAGCX_GDR_FLUSH_NONE, 0, 1),
      static_cast<uint32_t>(FLAGCX_GDR_WRITE_REQUIRES_FLUSH));
  EXPECT_EQ(
      flagcxApplyGdrFlushRequirementOverrides(FLAGCX_GDR_FLUSH_NONE, 1, 1),
      both);
  // Values outside {-1, 0, 1} preserve the automatic platform default.
  EXPECT_EQ(flagcxApplyGdrFlushRequirementOverrides(both, 2, -2), both);
}

TEST(GdrFlushPolicyTest, RequirementDoesNotImplyProviderCapability) {
  const uint32_t both =
      FLAGCX_GDR_READ_REQUIRES_FLUSH | FLAGCX_GDR_WRITE_REQUIRES_FLUSH;

  EXPECT_EQ(flagcxValidateGdrFlushCapability(both, FLAGCX_NET_GDR_FLUSH_READ,
                                             FLAGCX_GDR_READ_REQUIRES_FLUSH),
            flagcxSuccess);
  EXPECT_EQ(flagcxValidateGdrFlushCapability(both, FLAGCX_NET_GDR_FLUSH_READ,
                                             FLAGCX_GDR_WRITE_REQUIRES_FLUSH),
            flagcxNotSupported);
  EXPECT_EQ(flagcxValidateGdrFlushCapability(FLAGCX_GDR_FLUSH_NONE,
                                             FLAGCX_NET_GDR_FLUSH_NONE,
                                             FLAGCX_GDR_WRITE_REQUIRES_FLUSH),
            flagcxSuccess);
  EXPECT_EQ(flagcxValidateGdrFlushCapability(FLAGCX_GDR_READ_REQUIRES_FLUSH,
                                             FLAGCX_NET_GDR_FLUSH_NONE,
                                             FLAGCX_GDR_READ_REQUIRES_FLUSH),
            flagcxNotSupported);
  EXPECT_EQ(
      flagcxValidateGdrFlushCapability(both, FLAGCX_NET_GDR_FLUSH_READ, 0),
      flagcxInvalidArgument);
}

TEST(GdrFlushPolicyTest, ActivePlatformUsesDocumentedDefault) {
  ASSERT_NE(deviceAdaptor, nullptr);
  const uint32_t conservative =
      FLAGCX_GDR_READ_REQUIRES_FLUSH | FLAGCX_GDR_WRITE_REQUIRES_FLUSH;
  if (strcmp(deviceAdaptor->name, "CUDA") == 0 ||
      strcmp(deviceAdaptor->name, "MACA") == 0 ||
      strcmp(deviceAdaptor->name, "DUCUDA") == 0) {
    EXPECT_EQ(deviceAdaptor->gdrFlushRequirements, conservative);
    return;
  }
  if (strcmp(deviceAdaptor->name, "PPU_CUDA") == 0) {
    // Temporary BAREX compatibility exception; not a coherence guarantee.
    EXPECT_EQ(deviceAdaptor->gdrFlushRequirements,
              static_cast<uint32_t>(FLAGCX_GDR_FLUSH_NONE));
    return;
  }
  if (strcmp(deviceAdaptor->name, "MUSA") == 0) {
    EXPECT_EQ(deviceAdaptor->gdrFlushRequirements, conservative);
    return;
  }
  GTEST_SKIP() << "No GDR visibility baseline for " << deviceAdaptor->name;
}

TEST(DeviceAdaptorCompatibilityTest, LatestUsesExplicitVmmCapabilities) {
  flagcxDeviceAdaptor_latest latest = {};

  EXPECT_FALSE(flagcxDeviceAdaptorNativeAllocIsVmm(&latest, true));
  latest.vmmMrCaps = FLAGCX_VMM_MR_CAP_VA;
  EXPECT_TRUE(flagcxDeviceAdaptorNativeAllocIsVmm(&latest, true));
  EXPECT_FALSE(flagcxDeviceAdaptorNativeAllocIsVmm(&latest, false));
}

class DeviceAdaptorTest : public ::testing::Test {
protected:
  void SetUp() override {
    // Initialize flagcx handle
    flagcxDeviceHandleInit(&devHandle);

    // Get device count and set device 0
    int numDevices = 0;
    devHandle->getDeviceCount(&numDevices);
    ASSERT_GT(numDevices, 0) << "No devices found!";

    std::cout << "Found " << numDevices << " device(s)" << std::endl;

    devHandle->setDevice(0);

    // Create stream
    devHandle->streamCreate(&stream);
  }

  void TearDown() override {
    if (stream) {
      devHandle->streamDestroy(stream);
    }
    flagcxDeviceHandleFree(devHandle);
  }

  flagcxDeviceHandle_t devHandle = nullptr;
  flagcxComm_t comm = nullptr;
  flagcxStream_t stream = nullptr;

  static constexpr size_t TEST_SIZE = 1024 * sizeof(float); // 1K floats
  static constexpr size_t TEST_COUNT = 1024;
};

// Test: Get device count and properties
TEST_F(DeviceAdaptorTest, GetDeviceInfo) {
  int numDevices = 0;
  auto result = devHandle->getDeviceCount(&numDevices);
  EXPECT_EQ(result, flagcxSuccess);
  EXPECT_GT(numDevices, 0);
  std::cout << "Device count: " << numDevices << std::endl;

  int currentDevice = -1;
  result = devHandle->getDevice(&currentDevice);
  EXPECT_EQ(result, flagcxSuccess);
  EXPECT_EQ(currentDevice, 0);
  std::cout << "Current device: " << currentDevice << std::endl;

  // Get vendor name
  char vendor[128] = {0};
  result = devHandle->getVendor(vendor);
  EXPECT_EQ(result, flagcxSuccess);
  std::cout << "Vendor: " << vendor << std::endl;
}

// Test: Device memory allocation and free
TEST_F(DeviceAdaptorTest, DeviceMemoryAlloc) {
  void *devPtr = nullptr;

  // Allocate device memory
  auto result =
      devHandle->deviceMalloc(&devPtr, TEST_SIZE, flagcxMemDevice, stream);
  EXPECT_EQ(result, flagcxSuccess);
  EXPECT_NE(devPtr, nullptr);

  // Free device memory
  result = devHandle->deviceFree(devPtr, flagcxMemDevice, stream);
  EXPECT_EQ(result, flagcxSuccess);
}

// Test: Host memory allocation and free
TEST_F(DeviceAdaptorTest, HostMemoryAlloc) {
  void *hostPtr = nullptr;

  // Allocate host memory
  auto result =
      devHandle->deviceMalloc(&hostPtr, TEST_SIZE, flagcxMemHost, stream);
  EXPECT_EQ(result, flagcxSuccess);
  EXPECT_NE(hostPtr, nullptr);

  // Free host memory
  result = devHandle->deviceFree(hostPtr, flagcxMemHost, stream);
  EXPECT_EQ(result, flagcxSuccess);
}

TEST_F(DeviceAdaptorTest, GetPointerType) {
  ASSERT_NE(deviceAdaptor->getPointerType, nullptr);

  int ptrType = 0;
  flagcxResult_t result = deviceAdaptor->getPointerType(nullptr, &ptrType);
  if (result == flagcxNotSupported) {
    // DU relies on this query to distinguish mapped host memory from device
    // memory. Its IPC exporter accepts both and therefore cannot be used as a
    // pointer-type probe by the P2P registration path.
    EXPECT_STRNE(deviceAdaptor->name, "DUCUDA");
    EXPECT_EQ(deviceAdaptor->getPointerType(this, nullptr), flagcxNotSupported);
    return;
  }

  EXPECT_EQ(result, flagcxInvalidArgument);
  EXPECT_EQ(deviceAdaptor->getPointerType(this, nullptr),
            flagcxInvalidArgument);

  void *ordinaryHostPtr = malloc(TEST_SIZE);
  ASSERT_NE(ordinaryHostPtr, nullptr);
  EXPECT_EQ(deviceAdaptor->getPointerType(ordinaryHostPtr, &ptrType),
            flagcxSuccess);
  EXPECT_EQ(ptrType, FLAGCX_PTR_HOST);
  free(ordinaryHostPtr);

  void *hostPtr = nullptr;
  ASSERT_EQ(
      devHandle->deviceMalloc(&hostPtr, TEST_SIZE, flagcxMemHost, nullptr),
      flagcxSuccess);
  ASSERT_NE(hostPtr, nullptr);
  EXPECT_EQ(deviceAdaptor->getPointerType(hostPtr, &ptrType), flagcxSuccess);
  EXPECT_EQ(ptrType, FLAGCX_PTR_HOST);
  EXPECT_EQ(deviceAdaptor->getPointerType(static_cast<char *>(hostPtr) + 64,
                                          &ptrType),
            flagcxSuccess);
  EXPECT_EQ(ptrType, FLAGCX_PTR_HOST);
  EXPECT_EQ(devHandle->deviceFree(hostPtr, flagcxMemHost, nullptr),
            flagcxSuccess);

  void *devicePtr = nullptr;
  ASSERT_EQ(
      devHandle->deviceMalloc(&devicePtr, TEST_SIZE, flagcxMemDevice, nullptr),
      flagcxSuccess);
  ASSERT_NE(devicePtr, nullptr);
  EXPECT_EQ(deviceAdaptor->getPointerType(devicePtr, &ptrType), flagcxSuccess);
  EXPECT_EQ(ptrType, FLAGCX_PTR_CUDA);
  EXPECT_EQ(deviceAdaptor->getPointerType(static_cast<char *>(devicePtr) + 64,
                                          &ptrType),
            flagcxSuccess);
  EXPECT_EQ(ptrType, FLAGCX_PTR_CUDA);
  EXPECT_EQ(devHandle->deviceFree(devicePtr, flagcxMemDevice, nullptr),
            flagcxSuccess);
}

TEST_F(DeviceAdaptorTest, GetManagedPointerType) {
  ASSERT_NE(deviceAdaptor->getPointerType, nullptr);
  const char *supported = std::getenv("FLAGCX_CI_MANAGED_MEMORY_SUPPORTED");
  if (supported != nullptr && std::strcmp(supported, "0") == 0)
    GTEST_SKIP() << "Managed allocations are unavailable in this platform SDK";

  // Keep ordinary host/device pointer checks independent of managed memory.
  int ptrType = 0;
  if (deviceAdaptor->getPointerType(nullptr, &ptrType) == flagcxNotSupported)
    GTEST_SKIP() << "Pointer type queries are unavailable on this adaptor";
  void *managedPtr = nullptr;
  flagcxResult_t managedResult = devHandle->deviceMalloc(
      &managedPtr, TEST_SIZE, flagcxMemManaged, nullptr);
  char vendor[128] = {};
  if (managedResult != flagcxSuccess &&
      devHandle->getVendor(vendor) == flagcxSuccess &&
      strcmp(vendor, "ILUVATAR_COREX") == 0) {
    GTEST_SKIP() << "Managed allocations are not supported on CoreX";
  }
  ASSERT_EQ(managedResult, flagcxSuccess);
  ASSERT_NE(managedPtr, nullptr);
  EXPECT_EQ(deviceAdaptor->getPointerType(managedPtr, &ptrType), flagcxSuccess);
  EXPECT_EQ(ptrType, FLAGCX_PTR_CUDA);
  EXPECT_EQ(deviceAdaptor->getPointerType(static_cast<char *>(managedPtr) + 64,
                                          &ptrType),
            flagcxSuccess);
  EXPECT_EQ(ptrType, FLAGCX_PTR_CUDA);
  EXPECT_EQ(devHandle->deviceFree(managedPtr, flagcxMemManaged, nullptr),
            flagcxSuccess);
}

TEST_F(DeviceAdaptorTest, GetAddressRangeForInteriorGdrPointer) {
  if (deviceAdaptor->getAddressRange == nullptr ||
      deviceAdaptor->gdrMemAlloc == nullptr ||
      deviceAdaptor->gdrMemFree == nullptr) {
    GTEST_SKIP() << "Allocation range queries are not available";
  }

  constexpr size_t allocationSize = 1 << 20;
  constexpr size_t interiorOffset = 0x400;
  void *invalidBase = nullptr;
  size_t invalidSize = 0;
  flagcxResult_t result =
      deviceAdaptor->getAddressRange(nullptr, &invalidBase, &invalidSize);
  if (result == flagcxNotSupported) {
    GTEST_SKIP() << "Allocation range queries are not supported";
  }
  EXPECT_EQ(result, flagcxInvalidArgument);

  void *allocation = nullptr;
  ASSERT_EQ(deviceAdaptor->gdrMemAlloc(&allocation, allocationSize, nullptr),
            flagcxSuccess);
  ASSERT_NE(allocation, nullptr);

  int ptrType = -1;
  ASSERT_EQ(deviceAdaptor->getPointerType(allocation, &ptrType), flagcxSuccess);
  EXPECT_EQ(ptrType, FLAGCX_PTR_CUDA);

  void *allocationBase = nullptr;
  size_t queriedAllocationSize = 0;
  ASSERT_EQ(deviceAdaptor->getAddressRange(allocation, &allocationBase,
                                           &queriedAllocationSize),
            flagcxSuccess);
  ASSERT_NE(allocationBase, nullptr);

  uintptr_t allocationAddress = reinterpret_cast<uintptr_t>(allocation);
  uintptr_t baseAddress = reinterpret_cast<uintptr_t>(allocationBase);
  ASSERT_LE(baseAddress, allocationAddress);
  size_t allocationOffset = allocationAddress - baseAddress;
  ASSERT_LE(allocationOffset, queriedAllocationSize);
  EXPECT_GE(queriedAllocationSize - allocationOffset, allocationSize);

  const size_t offsets[] = {interiorOffset, allocationSize - 64};
  for (size_t offset : offsets) {
    void *interior = reinterpret_cast<void *>(allocationAddress + offset);
    ASSERT_EQ(deviceAdaptor->getPointerType(interior, &ptrType), flagcxSuccess);
    EXPECT_EQ(ptrType, FLAGCX_PTR_CUDA);
    void *interiorBase = nullptr;
    size_t interiorRangeSize = 0;
    ASSERT_EQ(deviceAdaptor->getAddressRange(interior, &interiorBase,
                                             &interiorRangeSize),
              flagcxSuccess);
    EXPECT_EQ(interiorBase, allocationBase);
    EXPECT_EQ(interiorRangeSize, queriedAllocationSize);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(interior) -
                  reinterpret_cast<uintptr_t>(interiorBase),
              allocationOffset + offset);
  }

  EXPECT_EQ(deviceAdaptor->gdrMemFree(allocation, nullptr), flagcxSuccess);
}

// Test: Memory copy Host -> Device -> Host
TEST_F(DeviceAdaptorTest, MemoryCopy) {
  void *hostSrc = nullptr;
  void *hostDst = nullptr;
  void *devPtr = nullptr;

  // Allocate memory
  ASSERT_EQ(devHandle->deviceMalloc(&hostSrc, TEST_SIZE, flagcxMemHost, stream),
            flagcxSuccess);
  ASSERT_EQ(devHandle->deviceMalloc(&hostDst, TEST_SIZE, flagcxMemHost, stream),
            flagcxSuccess);
  ASSERT_EQ(
      devHandle->deviceMalloc(&devPtr, TEST_SIZE, flagcxMemDevice, stream),
      flagcxSuccess);

  // Initialize source data
  float *srcData = static_cast<float *>(hostSrc);
  for (size_t i = 0; i < TEST_COUNT; i++) {
    srcData[i] = static_cast<float>(i);
  }

  // Clear destination
  memset(hostDst, 0, TEST_SIZE);

  // Copy: Host -> Device
  auto result = devHandle->deviceMemcpy(devPtr, hostSrc, TEST_SIZE,
                                        flagcxMemcpyHostToDevice, stream);
  EXPECT_EQ(result, flagcxSuccess);

  // Copy: Device -> Host
  result = devHandle->deviceMemcpy(hostDst, devPtr, TEST_SIZE,
                                   flagcxMemcpyDeviceToHost, stream);
  EXPECT_EQ(result, flagcxSuccess);

  // Synchronize
  result = devHandle->streamSynchronize(stream);
  EXPECT_EQ(result, flagcxSuccess);

  // Verify data
  float *dstData = static_cast<float *>(hostDst);
  for (size_t i = 0; i < TEST_COUNT; i++) {
    EXPECT_FLOAT_EQ(dstData[i], static_cast<float>(i))
        << "Mismatch at index " << i;
  }

  // Cleanup
  devHandle->deviceFree(hostSrc, flagcxMemHost, stream);
  devHandle->deviceFree(hostDst, flagcxMemHost, stream);
  devHandle->deviceFree(devPtr, flagcxMemDevice, stream);
}

// Test: Memory set
TEST_F(DeviceAdaptorTest, MemorySet) {
  void *hostPtr = nullptr;
  void *devPtr = nullptr;

  // Allocate memory
  ASSERT_EQ(devHandle->deviceMalloc(&hostPtr, TEST_SIZE, flagcxMemHost, stream),
            flagcxSuccess);
  ASSERT_EQ(
      devHandle->deviceMalloc(&devPtr, TEST_SIZE, flagcxMemDevice, stream),
      flagcxSuccess);

  // Set device memory to 0
  auto result =
      devHandle->deviceMemset(devPtr, 0, TEST_SIZE, flagcxMemDevice, stream);
  EXPECT_EQ(result, flagcxSuccess);

  // Copy back and verify
  result = devHandle->deviceMemcpy(hostPtr, devPtr, TEST_SIZE,
                                   flagcxMemcpyDeviceToHost, stream);
  EXPECT_EQ(result, flagcxSuccess);

  result = devHandle->streamSynchronize(stream);
  EXPECT_EQ(result, flagcxSuccess);

  // Verify all zeros
  unsigned char *data = static_cast<unsigned char *>(hostPtr);
  for (size_t i = 0; i < TEST_SIZE; i++) {
    EXPECT_EQ(data[i], 0) << "Non-zero at index " << i;
  }

  // Cleanup
  devHandle->deviceFree(hostPtr, flagcxMemHost, stream);
  devHandle->deviceFree(devPtr, flagcxMemDevice, stream);
}

// Test: Stream operations
TEST_F(DeviceAdaptorTest, StreamOperations) {
  flagcxStream_t newStream = nullptr;

  // Create stream
  auto result = devHandle->streamCreate(&newStream);
  EXPECT_EQ(result, flagcxSuccess);
  EXPECT_NE(newStream, nullptr);

  // Query stream - result depends on implementation
  // Some backends may return flagcxSuccess, flagcxInProgress, or other values
  result = devHandle->streamQuery(newStream);
  std::cout << "streamQuery result: " << result << std::endl;

  // Synchronize stream (this should always work)
  result = devHandle->streamSynchronize(newStream);
  EXPECT_EQ(result, flagcxSuccess);

  // Destroy stream
  result = devHandle->streamDestroy(newStream);
  EXPECT_EQ(result, flagcxSuccess);
}

// Test: Event operations
TEST_F(DeviceAdaptorTest, EventOperations) {
  flagcxEvent_t event = nullptr;

  // Create event
  auto result = devHandle->eventCreate(&event, flagcxEventDefault);
  EXPECT_EQ(result, flagcxSuccess);
  EXPECT_NE(event, nullptr);

  // Record event
  result = devHandle->eventRecord(event, stream);
  EXPECT_EQ(result, flagcxSuccess);

  // Synchronize event
  result = devHandle->eventSynchronize(event);
  EXPECT_EQ(result, flagcxSuccess);

  // Query event (should be completed after sync)
  result = devHandle->eventQuery(event);
  EXPECT_EQ(result, flagcxSuccess);

  // Destroy event
  result = devHandle->eventDestroy(event);
  EXPECT_EQ(result, flagcxSuccess);
}

// Test: Stream wait event
TEST_F(DeviceAdaptorTest, StreamWaitEvent) {
  flagcxStream_t stream2 = nullptr;
  flagcxEvent_t event = nullptr;

  // Create second stream and event
  ASSERT_EQ(devHandle->streamCreate(&stream2), flagcxSuccess);
  ASSERT_EQ(devHandle->eventCreate(&event, flagcxEventDisableTiming),
            flagcxSuccess);

  // Record event on first stream
  auto result = devHandle->eventRecord(event, stream);
  EXPECT_EQ(result, flagcxSuccess);

  // Make second stream wait for event
  result = devHandle->streamWaitEvent(stream2, event);
  EXPECT_EQ(result, flagcxSuccess);

  // Synchronize both streams
  result = devHandle->streamSynchronize(stream);
  EXPECT_EQ(result, flagcxSuccess);
  result = devHandle->streamSynchronize(stream2);
  EXPECT_EQ(result, flagcxSuccess);

  // Cleanup
  devHandle->eventDestroy(event);
  devHandle->streamDestroy(stream2);
}

// Test the baseline stream-ordered 64-bit signal operations. A local stream
// write does not require the remote-write visibility guarantee.
TEST_F(DeviceAdaptorTest, StreamWaitWriteValue64) {
  ASSERT_NE(deviceAdaptor->streamWriteValue64, nullptr);
  ASSERT_NE(deviceAdaptor->streamWaitValue64, nullptr);

  void *deviceValue = nullptr;
  ASSERT_EQ(devHandle->deviceMalloc(&deviceValue, sizeof(uint64_t),
                                    flagcxMemDevice, nullptr),
            flagcxSuccess);
  ASSERT_NE(deviceValue, nullptr);
  ASSERT_EQ(devHandle->deviceMemset(deviceValue, 0, sizeof(uint64_t),
                                    flagcxMemDevice, nullptr),
            flagcxSuccess);
  // The default-stream memset may still be running when the nonblocking
  // stream starts its write.
  ASSERT_EQ(devHandle->deviceSynchronize(), flagcxSuccess);

  constexpr uint64_t expected = 0x123456789abcdef0ULL;
  flagcxResult_t result =
      deviceAdaptor->streamWriteValue64(stream, deviceValue, expected, 0);
  if (result == flagcxNotSupported) {
    EXPECT_EQ(devHandle->deviceFree(deviceValue, flagcxMemDevice, nullptr),
              flagcxSuccess);
    GTEST_SKIP() << "64-bit stream memory operations are not supported";
  }
  ASSERT_EQ(result, flagcxSuccess);
  result = deviceAdaptor->streamWaitValue64(stream, deviceValue, expected,
                                            FLAGCX_STREAM_WAIT_VALUE_DEFAULT);
  if (result == flagcxNotSupported) {
    EXPECT_EQ(devHandle->streamSynchronize(stream), flagcxSuccess);
    EXPECT_EQ(devHandle->deviceFree(deviceValue, flagcxMemDevice, nullptr),
              flagcxSuccess);
    GTEST_SKIP() << "64-bit stream memory waits are not supported";
  }
  ASSERT_EQ(result, flagcxSuccess);
  ASSERT_EQ(devHandle->streamSynchronize(stream), flagcxSuccess);
  EXPECT_EQ(
      deviceAdaptor->streamWaitValue64(stream, deviceValue, expected, 1 << 30),
      flagcxInvalidArgument);
  if (strcmp(deviceAdaptor->name, "CUDA") == 0) {
    // CUDA requires an eight-byte-aligned wait address. A bad address is an
    // operation error, not a missing stream-wait capability.
    EXPECT_EQ(deviceAdaptor->streamWaitValue64(
                  stream, static_cast<char *>(deviceValue) + 1, expected,
                  FLAGCX_STREAM_WAIT_VALUE_DEFAULT),
              flagcxUnhandledDeviceError);
  } else if (strcmp(deviceAdaptor->name, "IXCUDA") == 0) {
    EXPECT_EQ(
        deviceAdaptor->streamWaitValue64(nullptr, deviceValue, expected,
                                         FLAGCX_STREAM_WAIT_VALUE_DEFAULT),
        flagcxInvalidArgument);
    EXPECT_EQ(deviceAdaptor->streamWaitValue64(
                  stream, static_cast<char *>(deviceValue) + 1, expected,
                  FLAGCX_STREAM_WAIT_VALUE_DEFAULT),
              flagcxInvalidArgument);
    EXPECT_EQ(deviceAdaptor->streamWriteValue64(stream, nullptr, expected, 0),
              flagcxInvalidArgument);
    EXPECT_EQ(
        deviceAdaptor->streamWriteValue64(stream, deviceValue, expected, 1),
        flagcxInvalidArgument);
  }

  uint64_t actual = 0;
  EXPECT_EQ(devHandle->deviceMemcpy(&actual, deviceValue, sizeof(actual),
                                    flagcxMemcpyDeviceToHost, nullptr),
            flagcxSuccess);
  EXPECT_EQ(actual, expected);
  EXPECT_EQ(devHandle->deviceFree(deviceValue, flagcxMemDevice, nullptr),
            flagcxSuccess);
}

// Test whether the adaptor can turn a stream wait into an acquire operation
// for payload writes published by a remote GPU, NIC, or host proxy. Platforms
// that cannot provide this guarantee must report flagcxNotSupported instead
// of silently performing a weaker wait.
TEST_F(DeviceAdaptorTest, StreamWaitValue64RemoteFlushCapability) {
  ASSERT_NE(deviceAdaptor->streamWriteValue64, nullptr);
  ASSERT_NE(deviceAdaptor->streamWaitValue64, nullptr);

  void *deviceValue = nullptr;
  ASSERT_EQ(devHandle->deviceMalloc(&deviceValue, sizeof(uint64_t),
                                    flagcxMemDevice, nullptr),
            flagcxSuccess);
  ASSERT_NE(deviceValue, nullptr);
  ASSERT_EQ(devHandle->deviceMemset(deviceValue, 0, sizeof(uint64_t),
                                    flagcxMemDevice, nullptr),
            flagcxSuccess);
  ASSERT_EQ(devHandle->deviceSynchronize(), flagcxSuccess);

  constexpr uint64_t expected = 0x1020304050607080ULL;
  flagcxResult_t result = deviceAdaptor->streamWriteValue64(
      stream, deviceValue, expected, FLAGCX_STREAM_WAIT_VALUE_DEFAULT);
  if (result == flagcxNotSupported) {
    EXPECT_EQ(devHandle->deviceFree(deviceValue, flagcxMemDevice, nullptr),
              flagcxSuccess);
    GTEST_SKIP() << "64-bit stream memory operations are not supported";
  }
  ASSERT_EQ(result, flagcxSuccess);

  result = deviceAdaptor->streamWaitValue64(
      stream, deviceValue, expected,
      FLAGCX_STREAM_WAIT_VALUE_FLUSH_REMOTE_WRITES);
  if (result == flagcxNotSupported) {
    EXPECT_EQ(devHandle->streamSynchronize(stream), flagcxSuccess);
    EXPECT_EQ(devHandle->deviceFree(deviceValue, flagcxMemDevice, nullptr),
              flagcxSuccess);
    GTEST_SKIP() << "remote-write visibility flush is not supported";
  }
  ASSERT_EQ(result, flagcxSuccess);
  ASSERT_EQ(devHandle->streamSynchronize(stream), flagcxSuccess);

  uint64_t actual = 0;
  EXPECT_EQ(devHandle->deviceMemcpy(&actual, deviceValue, sizeof(actual),
                                    flagcxMemcpyDeviceToHost, nullptr),
            flagcxSuccess);
  EXPECT_EQ(actual, expected);
  EXPECT_EQ(devHandle->deviceFree(deviceValue, flagcxMemDevice, nullptr),
            flagcxSuccess);
}

// Test: Device synchronize
TEST_F(DeviceAdaptorTest, DeviceSynchronize) {
  auto result = devHandle->deviceSynchronize();
  EXPECT_EQ(result, flagcxSuccess);
}

// Test: Set device
TEST_F(DeviceAdaptorTest, SetDevice) {
  int numDevices = 0;
  devHandle->getDeviceCount(&numDevices);

  // Set to device 0 (always exists)
  auto result = devHandle->setDevice(0);
  EXPECT_EQ(result, flagcxSuccess);

  int currentDevice = -1;
  devHandle->getDevice(&currentDevice);
  EXPECT_EQ(currentDevice, 0);

  // If multiple devices, test switching
  if (numDevices > 1) {
    result = devHandle->setDevice(1);
    EXPECT_EQ(result, flagcxSuccess);

    devHandle->getDevice(&currentDevice);
    EXPECT_EQ(currentDevice, 1);

    // Switch back to device 0
    devHandle->setDevice(0);
  }
}

// Test: Large memory allocation
TEST_F(DeviceAdaptorTest, LargeMemoryAlloc) {
  void *devPtr = nullptr;
  const size_t largeSize = 100 * 1024 * 1024; // 100 MB

  // Allocate large device memory
  auto result =
      devHandle->deviceMalloc(&devPtr, largeSize, flagcxMemDevice, stream);
  EXPECT_EQ(result, flagcxSuccess);
  EXPECT_NE(devPtr, nullptr);

  if (devPtr) {
    // Set memory to verify it's accessible
    result =
        devHandle->deviceMemset(devPtr, 0, largeSize, flagcxMemDevice, stream);
    EXPECT_EQ(result, flagcxSuccess);

    result = devHandle->streamSynchronize(stream);
    EXPECT_EQ(result, flagcxSuccess);

    // Free memory
    devHandle->deviceFree(devPtr, flagcxMemDevice, stream);
  }
}

// Test: Event timing (record and synchronize)
TEST_F(DeviceAdaptorTest, EventTiming) {
  flagcxEvent_t startEvent = nullptr;
  flagcxEvent_t endEvent = nullptr;

  ASSERT_EQ(devHandle->eventCreate(&startEvent, flagcxEventDefault),
            flagcxSuccess);
  ASSERT_EQ(devHandle->eventCreate(&endEvent, flagcxEventDefault),
            flagcxSuccess);

  // Record start event
  auto result = devHandle->eventRecord(startEvent, stream);
  EXPECT_EQ(result, flagcxSuccess);

  // Do some work (memory allocation and set)
  void *devPtr = nullptr;
  devHandle->deviceMalloc(&devPtr, TEST_SIZE, flagcxMemDevice, stream);
  devHandle->deviceMemset(devPtr, 0, TEST_SIZE, flagcxMemDevice, stream);

  // Record end event
  result = devHandle->eventRecord(endEvent, stream);
  EXPECT_EQ(result, flagcxSuccess);

  // Synchronize both events
  result = devHandle->eventSynchronize(startEvent);
  EXPECT_EQ(result, flagcxSuccess);
  result = devHandle->eventSynchronize(endEvent);
  EXPECT_EQ(result, flagcxSuccess);

  // Query events (should be completed)
  result = devHandle->eventQuery(startEvent);
  EXPECT_EQ(result, flagcxSuccess);
  result = devHandle->eventQuery(endEvent);
  EXPECT_EQ(result, flagcxSuccess);

  // Cleanup
  devHandle->deviceFree(devPtr, flagcxMemDevice, stream);
  devHandle->eventDestroy(startEvent);
  devHandle->eventDestroy(endEvent);
}

// Test: Device-to-Device memory copy
TEST_F(DeviceAdaptorTest, DeviceToDeviceMemcpy) {
  void *hostSrc = nullptr;
  void *hostDst = nullptr;
  void *devSrc = nullptr;
  void *devDst = nullptr;

  ASSERT_EQ(devHandle->deviceMalloc(&hostSrc, TEST_SIZE, flagcxMemHost, stream),
            flagcxSuccess);
  ASSERT_EQ(devHandle->deviceMalloc(&hostDst, TEST_SIZE, flagcxMemHost, stream),
            flagcxSuccess);
  ASSERT_EQ(
      devHandle->deviceMalloc(&devSrc, TEST_SIZE, flagcxMemDevice, stream),
      flagcxSuccess);
  ASSERT_EQ(
      devHandle->deviceMalloc(&devDst, TEST_SIZE, flagcxMemDevice, stream),
      flagcxSuccess);

  // Fill source with known data
  float *srcData = static_cast<float *>(hostSrc);
  for (size_t i = 0; i < TEST_COUNT; i++) {
    srcData[i] = static_cast<float>(i * 2 + 1);
  }
  memset(hostDst, 0, TEST_SIZE);

  // H2D: host -> devSrc
  ASSERT_EQ(devHandle->deviceMemcpy(devSrc, hostSrc, TEST_SIZE,
                                    flagcxMemcpyHostToDevice, stream),
            flagcxSuccess);

  // D2D: devSrc -> devDst
  auto result = devHandle->deviceMemcpy(devDst, devSrc, TEST_SIZE,
                                        flagcxMemcpyDeviceToDevice, stream);
  EXPECT_EQ(result, flagcxSuccess);

  // D2H: devDst -> hostDst
  ASSERT_EQ(devHandle->deviceMemcpy(hostDst, devDst, TEST_SIZE,
                                    flagcxMemcpyDeviceToHost, stream),
            flagcxSuccess);
  devHandle->streamSynchronize(stream);

  // Verify data
  float *dstData = static_cast<float *>(hostDst);
  for (size_t i = 0; i < TEST_COUNT; i++) {
    EXPECT_FLOAT_EQ(dstData[i], static_cast<float>(i * 2 + 1))
        << "Mismatch at index " << i;
  }

  devHandle->deviceFree(hostSrc, flagcxMemHost, stream);
  devHandle->deviceFree(hostDst, flagcxMemHost, stream);
  devHandle->deviceFree(devSrc, flagcxMemDevice, stream);
  devHandle->deviceFree(devDst, flagcxMemDevice, stream);
}

// Test: Stream copy and free lifecycle
TEST_F(DeviceAdaptorTest, StreamCopyAndFree) {
  if (!devHandle->streamCopy || !devHandle->streamFree) {
    GTEST_SKIP() << "streamCopy/streamFree not implemented for this backend";
  }

  // Get the raw stream pointer from our existing stream
  // streamCopy wraps a raw vendor stream into a flagcxStream_t
  // We create a new vendor stream, copy it, then free the copy
  flagcxStream_t newStream = nullptr;

  // Create a fresh stream to get a raw pointer
  flagcxStream_t tempStream = nullptr;
  ASSERT_EQ(devHandle->streamCreate(&tempStream), flagcxSuccess);

  // Copy the stream
  auto result = devHandle->streamCopy(&newStream, tempStream);
  EXPECT_EQ(result, flagcxSuccess);
  EXPECT_NE(newStream, nullptr);

  // Free the copy (this should free the wrapper, not the underlying stream)
  if (newStream) {
    result = devHandle->streamFree(newStream);
    EXPECT_EQ(result, flagcxSuccess);
  }

  // Clean up the original
  devHandle->streamDestroy(tempStream);
}

// Test: obtain the device-visible alias of mapped host memory.
TEST_F(DeviceAdaptorTest, HostGetDevicePointer) {
  if (devHandle->hostGetDevicePointer == nullptr) {
    GTEST_SKIP() << "hostGetDevicePointer not implemented for this backend";
  }
  void *hostPtr = nullptr;
  ASSERT_EQ(
      devHandle->deviceMalloc(&hostPtr, TEST_SIZE, flagcxMemHost, nullptr),
      flagcxSuccess);
  ASSERT_NE(hostPtr, nullptr);
  void *devicePtr = nullptr;
  EXPECT_EQ(devHandle->hostGetDevicePointer(&devicePtr, hostPtr),
            flagcxSuccess);
  EXPECT_NE(devicePtr, nullptr);
  EXPECT_EQ(devHandle->hostGetDevicePointer(nullptr, hostPtr),
            flagcxInvalidArgument);
  EXPECT_EQ(devHandle->hostGetDevicePointer(&devicePtr, nullptr),
            flagcxInvalidArgument);
  EXPECT_EQ(devHandle->deviceFree(hostPtr, flagcxMemHost, nullptr),
            flagcxSuccess);
}

// Test: Host memory register / get device pointer / unregister
// flagcxDeviceHandle does not expose hostRegister/hostUnregister, so we
// access them through the internal deviceAdaptor pointer (from adaptor.h).
// Portable across all backends: skips if not implemented (NULL or
// NotSupported).
TEST_F(DeviceAdaptorTest, HostRegisterUnregister) {
  if (!deviceAdaptor->hostRegister || !deviceAdaptor->hostUnregister) {
    GTEST_SKIP() << "hostRegister/hostUnregister not implemented";
  }

  const long pageSize = sysconf(_SC_PAGESIZE);
  ASSERT_GT(pageSize, 0);
  const size_t sz = static_cast<size_t>(pageSize);
  void *allocation = nullptr;
  ASSERT_EQ(posix_memalign(&allocation, sz, sz), 0);
  std::unique_ptr<void, decltype(&free)> hostPtr(allocation, &free);
  ASSERT_NE(hostPtr.get(), nullptr);
  constexpr uint64_t expected = 0x123456789abcdef0ULL;
  memcpy(hostPtr.get(), &expected, sizeof(expected));

  // Check bad arguments while hostPtr still names a live allocation.
  auto nullResult = deviceAdaptor->hostRegister(NULL, sz);
  if (nullResult != flagcxNotSupported) {
    EXPECT_EQ(nullResult, flagcxInvalidArgument);
  }
  auto zeroResult = deviceAdaptor->hostRegister(hostPtr.get(), 0);
  if (zeroResult != flagcxNotSupported) {
    EXPECT_EQ(zeroResult, flagcxInvalidArgument);
  }
  auto unregNullResult = deviceAdaptor->hostUnregister(NULL);
  if (unregNullResult != flagcxNotSupported) {
    EXPECT_EQ(unregNullResult, flagcxInvalidArgument);
  }

  // Register host memory as pinned (page-locked) memory.
  auto result = deviceAdaptor->hostRegister(hostPtr.get(), sz);
  if (result == flagcxNotSupported) {
    GTEST_SKIP() << "hostRegister not supported on this backend";
  }
  EXPECT_EQ(result, flagcxSuccess);

  if (result == flagcxSuccess) {
    // IXCUDA registers mapped host memory. Other backends may only pin it.
    if (strcmp(deviceAdaptor->name, "IXCUDA") == 0) {
      void *devicePtr = nullptr;
      EXPECT_EQ(devHandle->hostGetDevicePointer(&devicePtr, hostPtr.get()),
                flagcxSuccess);
      EXPECT_NE(devicePtr, nullptr);
      if (devicePtr != nullptr) {
        uint64_t actual = 0;
        EXPECT_EQ(devHandle->deviceMemcpy(&actual, devicePtr, sizeof(actual),
                                          flagcxMemcpyDeviceToHost, nullptr),
                  flagcxSuccess);
        EXPECT_EQ(actual, expected);
      }
    }
    // Unregister
    auto r2 = deviceAdaptor->hostUnregister(hostPtr.get());
    EXPECT_EQ(r2, flagcxSuccess);
    if (r2 != flagcxSuccess &&
        deviceAdaptor->hostUnregister(hostPtr.get()) != flagcxSuccess)
      hostPtr.release(); // Never free a buffer that the driver still pins.
  }
}

// Test: getDevicePciBusId — string format and invalid-arg guards
TEST_F(DeviceAdaptorTest, GetDevicePciBusId) {
  if (deviceAdaptor->getDevicePciBusId == nullptr) {
    GTEST_SKIP() << "getDevicePciBusId not implemented for this backend";
  }
  int numDevices = 0;
  ASSERT_EQ(devHandle->getDeviceCount(&numDevices), flagcxSuccess);
  ASSERT_GT(numDevices, 0);
  for (int dev = 0; dev < numDevices; dev++) {
    char pciBusId[FLAGCX_DEVICE_PCI_BUSID_BUFFER_SIZE] = {};
    ASSERT_EQ(deviceAdaptor->getDevicePciBusId(pciBusId, sizeof(pciBusId), dev),
              flagcxSuccess)
        << "getDevicePciBusId failed for device " << dev;
    EXPECT_NE(pciBusId[0], '\0') << "empty PCI bus ID for device " << dev;

    // Verify format: domain:bus:device.function (4 hex fields)
    unsigned int domain = 0, bus = 0, pciDevice = 0, function = 0;
    EXPECT_EQ(
        sscanf(pciBusId, "%x:%x:%x.%x", &domain, &bus, &pciDevice, &function),
        4)
        << "unexpected PCI bus ID format: " << pciBusId;

    std::cout << "Device " << dev << ": pci=" << pciBusId << std::endl;
  }

  // Invalid-argument guards
  char buf[FLAGCX_DEVICE_PCI_BUSID_BUFFER_SIZE] = {};
  EXPECT_EQ(deviceAdaptor->getDevicePciBusId(nullptr, sizeof(buf), 0),
            flagcxInvalidArgument);

  // Out-of-range device index
  EXPECT_NE(deviceAdaptor->getDevicePciBusId(buf, sizeof(buf), -1),
            flagcxSuccess);
  EXPECT_NE(deviceAdaptor->getDevicePciBusId(buf, sizeof(buf), numDevices),
            flagcxSuccess);
}

// Test: getDeviceProperties — name and PCI fields, invalid-arg guards
TEST_F(DeviceAdaptorTest, GetDeviceProperties) {
  if (deviceAdaptor->getDeviceProperties == nullptr) {
    GTEST_SKIP() << "getDeviceProperties not implemented for this backend";
  }
  int numDevices = 0;
  ASSERT_EQ(devHandle->getDeviceCount(&numDevices), flagcxSuccess);
  ASSERT_GT(numDevices, 0);
  for (int dev = 0; dev < numDevices; dev++) {
    flagcxDevProps props = {};
    ASSERT_EQ(deviceAdaptor->getDeviceProperties(&props, dev), flagcxSuccess)
        << "getDeviceProperties failed for device " << dev;
    EXPECT_NE(props.name[0], '\0') << "empty device name for device " << dev;

    // PCI fields are parsed from cudaDeviceGetPCIBusId string
    EXPECT_GE(props.pciBusId, 0) << "pciBusId out of range for device " << dev;
    EXPECT_LE(props.pciBusId, 255)
        << "pciBusId out of range for device " << dev;
    EXPECT_GE(props.pciDeviceId, 0)
        << "pciDeviceId out of range for device " << dev;
    EXPECT_LE(props.pciDeviceId, 31)
        << "pciDeviceId out of range for device " << dev;
    EXPECT_GE(props.pciDomainId, 0)
        << "pciDomainId out of range for device " << dev;
    EXPECT_LE(props.pciDomainId, 65535)
        << "pciDomainId out of range for device " << dev;

    std::cout << "Device " << dev << ": name=" << props.name
              << ", pciBusId=" << props.pciBusId
              << ", pciDeviceId=" << props.pciDeviceId
              << ", pciDomainId=" << props.pciDomainId << std::endl;
  }

  // Invalid-argument guards
  EXPECT_EQ(deviceAdaptor->getDeviceProperties(nullptr, 0),
            flagcxInvalidArgument);

  // Out-of-range device index
  flagcxDevProps props = {};
  EXPECT_NE(deviceAdaptor->getDeviceProperties(&props, -1), flagcxSuccess);
  EXPECT_NE(deviceAdaptor->getDeviceProperties(&props, numDevices),
            flagcxSuccess);
}

// Test: getDeviceByPciBusId — reverse lookup and invalid-arg guards
TEST_F(DeviceAdaptorTest, GetDeviceByPciBusId) {
  if (deviceAdaptor->getDevicePciBusId == nullptr ||
      deviceAdaptor->getDeviceByPciBusId == nullptr) {
    GTEST_SKIP() << "PCI bus ID lookup not implemented for this backend";
  }
  int numDevices = 0;
  ASSERT_EQ(devHandle->getDeviceCount(&numDevices), flagcxSuccess);
  ASSERT_GT(numDevices, 0);
  for (int dev = 0; dev < numDevices; dev++) {
    // Get PCI bus ID string directly from runtime (independent of
    // getDevicePciBusId)
    char pciBusId[FLAGCX_DEVICE_PCI_BUSID_BUFFER_SIZE] = {};
    ASSERT_EQ(deviceAdaptor->getDevicePciBusId(pciBusId, sizeof(pciBusId), dev),
              flagcxSuccess)
        << "getDevicePciBusId failed for dev=" << dev;

    // Reverse lookup: string -> device index
    int result = -1;
    ASSERT_EQ(deviceAdaptor->getDeviceByPciBusId(&result, pciBusId),
              flagcxSuccess)
        << "getDeviceByPciBusId failed for pci=" << pciBusId;
    EXPECT_EQ(result, dev) << "round-trip mismatch: pci=" << pciBusId
                           << " returned dev=" << result << " expected=" << dev;

    std::cout << "Device " << dev << ": pci=" << pciBusId
              << " -> dev=" << result << std::endl;
  }

  // Invalid-argument guards
  int dev = -1;
  char pciBusId[FLAGCX_DEVICE_PCI_BUSID_BUFFER_SIZE] = {};
  EXPECT_EQ(deviceAdaptor->getDeviceByPciBusId(nullptr, pciBusId),
            flagcxInvalidArgument);
  EXPECT_EQ(deviceAdaptor->getDeviceByPciBusId(&dev, nullptr),
            flagcxInvalidArgument);

  // Invalid PCI string
  EXPECT_NE(deviceAdaptor->getDeviceByPciBusId(&dev, "invalid"), flagcxSuccess);
}

// Test: eventElapsedTime reports the duration between two timing events.
TEST_F(DeviceAdaptorTest, EventElapsedTime) {
  ASSERT_NE(devHandle->eventElapsedTime, nullptr);
  flagcxEvent_t startEvent = nullptr;
  flagcxEvent_t endEvent = nullptr;
  ASSERT_EQ(devHandle->eventCreate(&startEvent, flagcxEventDefault),
            flagcxSuccess);
  ASSERT_EQ(devHandle->eventCreate(&endEvent, flagcxEventDefault),
            flagcxSuccess);
  ASSERT_EQ(devHandle->eventRecord(startEvent, stream), flagcxSuccess);
  ASSERT_EQ(devHandle->eventRecord(endEvent, stream), flagcxSuccess);
  ASSERT_EQ(devHandle->eventSynchronize(endEvent), flagcxSuccess);
  float elapsedMs = -1.0f;
  auto result = devHandle->eventElapsedTime(&elapsedMs, startEvent, endEvent);
  if (result == flagcxNotSupported) {
    EXPECT_EQ(devHandle->eventDestroy(startEvent), flagcxSuccess);
    EXPECT_EQ(devHandle->eventDestroy(endEvent), flagcxSuccess);
    GTEST_SKIP() << "eventElapsedTime not implemented for this backend";
  }
  EXPECT_EQ(result, flagcxSuccess);
  EXPECT_GE(elapsedMs, 0.0f);
  EXPECT_EQ(devHandle->eventElapsedTime(nullptr, startEvent, endEvent),
            flagcxInvalidArgument);
  EXPECT_EQ(devHandle->eventElapsedTime(&elapsedMs, nullptr, endEvent),
            flagcxInvalidArgument);
  EXPECT_EQ(devHandle->eventElapsedTime(&elapsedMs, startEvent, nullptr),
            flagcxInvalidArgument);
  EXPECT_EQ(devHandle->eventDestroy(startEvent), flagcxSuccess);
  EXPECT_EQ(devHandle->eventDestroy(endEvent), flagcxSuccess);
}

// Test ipcMemHandleCreate through the public opaque-handle contract.
// ipcMemHandleFree is used only to release resources created by this test.
TEST_F(DeviceAdaptorTest, IpcMemHandleCreate) {
  if (devHandle->ipcMemHandleCreate == nullptr ||
      devHandle->ipcMemHandleFree == nullptr) {
    GTEST_SKIP() << "IPC memory handle APIs are not available";
  }

  flagcxIpcMemHandle_t handle = nullptr;
  size_t handleSize = 0;
  flagcxResult_t result = devHandle->ipcMemHandleCreate(&handle, &handleSize);
  if (result == flagcxNotSupported) {
    GTEST_SKIP() << "IPC memory handles are not supported";
  }
  ASSERT_EQ(result, flagcxSuccess);
  ASSERT_NE(handle, nullptr);
  EXPECT_GT(handleSize, static_cast<size_t>(0));
  EXPECT_EQ(devHandle->ipcMemHandleFree(handle), flagcxSuccess);

  flagcxIpcMemHandle_t handleWithoutSize = nullptr;
  ASSERT_EQ(devHandle->ipcMemHandleCreate(&handleWithoutSize, nullptr),
            flagcxSuccess);
  ASSERT_NE(handleWithoutSize, nullptr);
  EXPECT_EQ(devHandle->ipcMemHandleFree(handleWithoutSize), flagcxSuccess);
}

// Test ipcMemHandleGet with a handle created through the public API.
// Create/Free are fixture operations; Get remains the assertion target.
TEST_F(DeviceAdaptorTest, IpcMemHandleGet) {
  if (devHandle->ipcMemHandleCreate == nullptr ||
      devHandle->ipcMemHandleGet == nullptr ||
      devHandle->ipcMemHandleFree == nullptr) {
    GTEST_SKIP() << "IPC memory handle APIs are not available";
  }

  constexpr size_t bufferSize = 4096;
  void *devPtr = nullptr;
  ASSERT_EQ(
      devHandle->deviceMalloc(&devPtr, bufferSize, flagcxMemDevice, nullptr),
      flagcxSuccess);
  ASSERT_NE(devPtr, nullptr);

  flagcxIpcMemHandle_t handle = nullptr;
  flagcxResult_t result = devHandle->ipcMemHandleCreate(&handle, nullptr);
  if (result == flagcxNotSupported) {
    EXPECT_EQ(devHandle->deviceFree(devPtr, flagcxMemDevice, nullptr),
              flagcxSuccess);
    GTEST_SKIP() << "IPC memory handles are not supported";
  }
  if (result != flagcxSuccess || handle == nullptr) {
    EXPECT_EQ(devHandle->deviceFree(devPtr, flagcxMemDevice, nullptr),
              flagcxSuccess);
    FAIL() << "ipcMemHandleCreate returned " << static_cast<int>(result);
  }

  EXPECT_EQ(devHandle->ipcMemHandleGet(handle, devPtr), flagcxSuccess);
  EXPECT_EQ(devHandle->ipcMemHandleGet(nullptr, devPtr), flagcxInvalidArgument);
  EXPECT_EQ(devHandle->ipcMemHandleGet(handle, nullptr), flagcxInvalidArgument);

  EXPECT_EQ(devHandle->ipcMemHandleFree(handle), flagcxSuccess);
  EXPECT_EQ(devHandle->deviceFree(devPtr, flagcxMemDevice, nullptr),
            flagcxSuccess);
}

// Test: ipcMemHandleClose rejects a null mapped pointer.
// Successful Close is covered by the MPI lifecycle test.
TEST_F(DeviceAdaptorTest, IpcMemHandleClose) {
  if (devHandle->ipcMemHandleClose == nullptr) {
    GTEST_SKIP() << "ipcMemHandleClose is not available";
  }

  flagcxResult_t result = devHandle->ipcMemHandleClose(nullptr);
  if (result == flagcxNotSupported) {
    GTEST_SKIP() << "IPC memory handles are not supported";
  }
  EXPECT_EQ(result, flagcxInvalidArgument);
}

TEST(CCLAdaptorCompatibilityTest, V1UpgradeDisablesNameQuery) {
  static_assert(sizeof(flagcxCCLAdaptor_v1) == 35 * sizeof(void *),
                "flagcxCCLAdaptor_v1 ABI changed");
  static_assert(offsetof(flagcxCCLAdaptor_latest, devCommReqsInit) ==
                    sizeof(flagcxCCLAdaptor_v1),
                "latest adaptor no longer preserves the v1 prefix");
  static_assert(offsetof(flagcxCCLAdaptor_latest, commGetName) ==
                    offsetof(flagcxCCLAdaptor_latest, devCommDestroy) +
                        sizeof(void *),
                "commGetName must follow devCommDestroy in latest");
  flagcxCCLAdaptor_v1 v1{};
  v1.name = "legacy";
  flagcxCCLAdaptor latest{};
  latest.commGetName = [](flagcxInnerComm_t, char *, size_t) {
    return flagcxSuccess;
  };
  flagcxCCLAdaptorUpgradeV1(&v1, &latest);
  EXPECT_EQ(std::memcmp(&v1, &latest, sizeof(v1)), 0);
  EXPECT_EQ(latest.devCommReqsInit, nullptr);
  EXPECT_EQ(latest.devCommCreate, nullptr);
  EXPECT_EQ(latest.devCommDestroy, nullptr);
  EXPECT_EQ(latest.commGetName, nullptr);
}

TEST(CommNameTest, BuiltInAdaptorsWireExplicitCallback) {
  ASSERT_NE(cclAdaptors[flagcxCCLAdaptorDevice], nullptr);
  ASSERT_NE(cclAdaptors[flagcxCCLAdaptorHost], nullptr);
  EXPECT_NE(cclAdaptors[flagcxCCLAdaptorDevice]->commGetName, nullptr);
  EXPECT_NE(cclAdaptors[flagcxCCLAdaptorHost]->commGetName, nullptr);
  char name[32] = "unchanged";
  EXPECT_EQ(cclAdaptors[flagcxCCLAdaptorHost]->commGetName(nullptr, name,
                                                           sizeof(name)),
            flagcxNotSupported);
  EXPECT_EQ(flagcxCCLAdaptorUnsupportedCommGetName(nullptr, name, sizeof(name)),
            flagcxNotSupported);
}

TEST(CommNameTest, RejectsInvalidArguments) {
  flagcxComm comm{};
  char name[128];
  EXPECT_EQ(flagcxCommGetName(nullptr, name, sizeof(name)),
            flagcxInvalidArgument);
  EXPECT_EQ(flagcxCommGetName(&comm, nullptr, sizeof(name)),
            flagcxInvalidArgument);
  EXPECT_EQ(flagcxCommGetName(&comm, name, 0), flagcxInvalidArgument);
}

TEST(CommNameTest, RejectsHybridCommunicator) {
  flagcxComm comm{};
  comm.commType = flagcxCommunicatorHybrid;
  char name[128] = "stale";
  EXPECT_EQ(flagcxCommGetName(&comm, name, sizeof(name)), flagcxNotSupported);
  EXPECT_EQ(name[0], '\0');
}

TEST(CommNameTest, RejectsTunedCommunicator) {
  flagcxComm comm{};
  flagcxTuner_t tuner{};
  comm.commType = flagcxCommunicatorHomo;
  comm.tuner = &tuner;
  char name[128] = "stale";
  EXPECT_EQ(flagcxCommGetName(&comm, name, sizeof(name)), flagcxNotSupported);
  EXPECT_EQ(name[0], '\0');
}

TEST(CommNameTest, RejectsClosingCommunicator) {
  flagcxComm comm{};
  comm.commType = flagcxCommunicatorHomo;
  comm.closing = true;
  char name[128] = "stale";
  EXPECT_EQ(flagcxCommGetName(&comm, name, sizeof(name)), flagcxInvalidUsage);
  EXPECT_EQ(name[0], '\0');
}

TEST(CommNameTest, ValidatesRankSizeBufferAndV1NullFallback) {
  auto *adaptor = cclAdaptors[flagcxCCLAdaptorDevice];
  struct Restore {
    flagcxCCLAdaptor *target;
    flagcxCCLAdaptor saved;
    ~Restore() { *target = saved; }
  } restore{adaptor, *adaptor};

  static int mockRank, mockSize;
  static const char *mockName;
  static bool omitNul;
  mockRank = 1;
  mockSize = 4;
  mockName = "comm_1234";
  omitNul = false;

  adaptor->commUserRank = [](const flagcxInnerComm_t, int *rank) {
    *rank = mockRank;
    return flagcxSuccess;
  };
  adaptor->commCount = [](const flagcxInnerComm_t, int *count) {
    *count = mockSize;
    return flagcxSuccess;
  };
  adaptor->commGetName = [](flagcxInnerComm_t, char *buf, size_t cap) {
    if (omitNul) {
      std::memset(buf, 'A', cap);
      return flagcxSuccess;
    }
    const size_t needed = std::strlen(mockName) + 1;
    if (cap < needed)
      return flagcxInvalidArgument;
    std::memcpy(buf, mockName, needed);
    return flagcxSuccess;
  };

  flagcxComm comm{};
  comm.commType = flagcxCommunicatorHomo;
  comm.homoComm = reinterpret_cast<flagcxInnerComm_t>(&comm);
  comm.rank = 1;
  comm.nranks = 4;

  // Success with exact fit
  char exact[10] = {};
  EXPECT_EQ(flagcxCommGetName(&comm, exact, sizeof(exact)), flagcxSuccess);
  EXPECT_STREQ(exact, "comm_1234");

  // Buffer 1 byte too short
  char tight[9] = "stale";
  EXPECT_EQ(flagcxCommGetName(&comm, tight, sizeof(tight)),
            flagcxInvalidArgument);
  EXPECT_EQ(tight[0], '\0');

  // Empty name rejected
  mockName = "";
  char buf[32] = "stale";
  EXPECT_EQ(flagcxCommGetName(&comm, buf, sizeof(buf)), flagcxInternalError);
  EXPECT_EQ(buf[0], '\0');

  // Missing NUL rejected
  mockName = "comm_1234";
  omitNul = true;
  EXPECT_EQ(flagcxCommGetName(&comm, buf, sizeof(buf)), flagcxInternalError);
  EXPECT_EQ(buf[0], '\0');
  omitNul = false;

  // Rank mismatch rejected
  mockRank = 2;
  std::strcpy(buf, "stale");
  EXPECT_EQ(flagcxCommGetName(&comm, buf, sizeof(buf)), flagcxNotSupported);
  EXPECT_EQ(buf[0], '\0');
  mockRank = 1;

  // Size mismatch rejected
  mockSize = 2;
  std::strcpy(buf, "stale");
  EXPECT_EQ(flagcxCommGetName(&comm, buf, sizeof(buf)), flagcxNotSupported);
  EXPECT_EQ(buf[0], '\0');
  mockSize = 4;

  // Explicit unsupported callback
  adaptor->commGetName = flagcxCCLAdaptorUnsupportedCommGetName;
  std::strcpy(buf, "stale");
  EXPECT_EQ(flagcxCommGetName(&comm, buf, sizeof(buf)), flagcxNotSupported);
  EXPECT_EQ(buf[0], '\0');

  // Upgraded V1 plugin (NULL callback) safely returns NotSupported
  adaptor->commGetName = nullptr;
  std::strcpy(buf, "stale");
  EXPECT_EQ(flagcxCommGetName(&comm, buf, sizeof(buf)), flagcxNotSupported);
  EXPECT_EQ(buf[0], '\0');
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
