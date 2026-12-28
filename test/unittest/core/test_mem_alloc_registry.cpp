/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#include "mem_alloc_registry.h"

#include <gtest/gtest.h>
#include <thread>
#include <vector>

namespace {

static_assert(flagcxMemAllocBackendNative == 0,
              "native must remain the first allocation backend");

void *addr(uintptr_t value) { return reinterpret_cast<void *>(value); }

flagcxMemAllocationInfo allocation(uintptr_t base, size_t size,
                                   flagcxMemAllocator_t allocator,
                                   flagcxMemAllocBackend_t backend,
                                   bool isVmm = false) {
  return {addr(base), size, allocator, backend, isVmm};
}

TEST(MemAllocRegistry, PreservesNativeAllocationProvenance) {
  flagcxMemAllocRegistry registry;
  const flagcxMemAllocationInfo entry =
      allocation(0x10000, 0x1000, flagcxMemCCL, flagcxMemAllocBackendNative);
  flagcxMemAllocationInfo found;
  ASSERT_EQ(registry.insert(entry), flagcxSuccess);

  ASSERT_EQ(registry.findExact(entry.base, &found), flagcxSuccess);
  EXPECT_EQ(found.base, entry.base);
  EXPECT_EQ(found.size, entry.size);
  EXPECT_EQ(found.allocator, entry.allocator);
  EXPECT_EQ(found.backend, entry.backend);
  EXPECT_FALSE(found.isVmm);
}

TEST(MemAllocRegistry, ReuseAndRestoreAllocationIdentity) {
  flagcxMemAllocRegistry registry;
  auto entry =
      allocation(0x10000, 4096, flagcxMemCCL, flagcxMemAllocBackendNative);
  entry.devicePlusOne = 2;
  flagcxMemAllocationInfo found{};
  ASSERT_EQ(registry.insert(entry), flagcxSuccess);
  ASSERT_EQ(registry.findRange(addr(0x10020), 1, &found), flagcxSuccess);
  const auto first = found.allocationId;
  EXPECT_NE(first, 0u);
  EXPECT_EQ(found.devicePlusOne, 2);
  ASSERT_EQ(registry.erase(entry.base), flagcxSuccess);
  ASSERT_EQ(registry.insert(found), flagcxSuccess);
  ASSERT_EQ(registry.findExact(entry.base, &found), flagcxSuccess);
  EXPECT_EQ(found.allocationId, first);
  ASSERT_EQ(registry.erase(entry.base), flagcxSuccess);
  ASSERT_EQ(registry.insert(entry), flagcxSuccess);
  ASSERT_EQ(registry.findExact(entry.base, &found), flagcxSuccess);
  EXPECT_NE(found.allocationId, first);
}

TEST(MemAllocRegistry, PreservesVmmAllocationProvenance) {
  flagcxMemAllocRegistry registry;
  const flagcxMemAllocationInfo entry = allocation(
      0x10000, 0x1000, flagcxMemCCL, flagcxMemAllocBackendNative, true);
  flagcxMemAllocationInfo found = {};
  ASSERT_EQ(registry.insert(entry), flagcxSuccess);
  ASSERT_EQ(registry.findRange(addr(0x10100), 0x200, &found), flagcxSuccess);
  EXPECT_TRUE(found.isVmm);
}

TEST(MemAllocRegistry, AcceptsContainedSubrange) {
  flagcxMemAllocRegistry registry;
  ASSERT_EQ(registry.insert(allocation(0x10000, 0x1000, flagcxMemCCL,
                                       flagcxMemAllocBackendNative)),
            flagcxSuccess);
  flagcxMemAllocationInfo found;
  EXPECT_EQ(registry.findRange(addr(0x10100), 0x200, &found), flagcxSuccess);
  EXPECT_EQ(found.base, addr(0x10000));
}

TEST(MemAllocRegistry, RejectsRangeOutsideAllocation) {
  flagcxMemAllocRegistry registry;
  ASSERT_EQ(registry.insert(allocation(0x10000, 0x1000, flagcxMemCCL,
                                       flagcxMemAllocBackendNative)),
            flagcxSuccess);
  flagcxMemAllocationInfo found;
  EXPECT_EQ(registry.findRange(addr(0x10f00), 0x200, &found),
            flagcxInvalidUsage);
  EXPECT_EQ(registry.findRange(addr(0x11000), 1, &found), flagcxInvalidUsage);
}

TEST(MemAllocRegistry, RejectsInvalidAndOverlappingAllocations) {
  flagcxMemAllocRegistry registry;
  EXPECT_EQ(registry.insert(allocation(0, 0x1000, flagcxMemCCL,
                                       flagcxMemAllocBackendNative)),
            flagcxInvalidArgument);
  EXPECT_EQ(registry.insert(allocation(0x10000, 0, flagcxMemCCL,
                                       flagcxMemAllocBackendNative)),
            flagcxInvalidArgument);
  ASSERT_EQ(registry.insert(allocation(0x10000, 0x1000, flagcxMemCCL,
                                       flagcxMemAllocBackendNative)),
            flagcxSuccess);
  EXPECT_EQ(registry.insert(allocation(0x10000, 0x1000, flagcxMemCCL,
                                       flagcxMemAllocBackendNative)),
            flagcxInvalidUsage);
  EXPECT_EQ(registry.insert(allocation(0x10800, 0x1000, flagcxMemCCL,
                                       flagcxMemAllocBackendNative)),
            flagcxInvalidUsage);
}

TEST(MemAllocRegistry, KeepsSamePageAllocationsIndependent) {
  flagcxMemAllocRegistry registry;
  ASSERT_EQ(registry.insert(allocation(0x10100, 0x100, flagcxMemCCL,
                                       flagcxMemAllocBackendNative)),
            flagcxSuccess);
  ASSERT_EQ(registry.insert(allocation(0x10300, 0x100, flagcxMemCCL,
                                       flagcxMemAllocBackendNative)),
            flagcxSuccess);
  flagcxMemAllocationInfo first, second;
  ASSERT_EQ(registry.findExact(addr(0x10100), &first), flagcxSuccess);
  ASSERT_EQ(registry.findExact(addr(0x10300), &second), flagcxSuccess);
  EXPECT_EQ(first.base, addr(0x10100));
  EXPECT_EQ(second.base, addr(0x10300));
  EXPECT_EQ(first.size, 0x100u);
  EXPECT_EQ(second.size, 0x100u);
  EXPECT_EQ(first.backend, flagcxMemAllocBackendNative);
  EXPECT_EQ(second.backend, flagcxMemAllocBackendNative);
}

TEST(MemAllocRegistry, EraseRequiresExactBase) {
  flagcxMemAllocRegistry registry;
  ASSERT_EQ(registry.insert(allocation(0x10000, 0x1000, flagcxMemCCL,
                                       flagcxMemAllocBackendNative)),
            flagcxSuccess);
  EXPECT_EQ(registry.erase(addr(0x10100)), flagcxInvalidUsage);
  EXPECT_EQ(registry.erase(addr(0x10000)), flagcxSuccess);
  flagcxMemAllocationInfo found;
  EXPECT_EQ(registry.findExact(addr(0x10000), &found), flagcxInvalidUsage);
  EXPECT_EQ(registry.erase(addr(0x10000)), flagcxInvalidUsage);
}

TEST(MemAllocRegistry, WindowLeaseBlocksFreeUntilReleased) {
  flagcxMemAllocRegistry registry;
  const flagcxMemAllocationInfo entry = allocation(
      0x10000, 0x1000, flagcxMemCCL, flagcxMemAllocBackendNative, true);
  ASSERT_EQ(registry.insert(entry), flagcxSuccess);

  void *allocationBase = nullptr;
  ASSERT_EQ(registry.retainWindowRange(addr(0x10100), 0x200, &allocationBase),
            flagcxSuccess);
  EXPECT_EQ(allocationBase, entry.base);
  EXPECT_EQ(registry.erase(entry.base), flagcxInvalidUsage);
  ASSERT_EQ(registry.releaseWindow(allocationBase), flagcxSuccess);
  EXPECT_EQ(registry.releaseWindow(allocationBase), flagcxInvalidUsage);
  EXPECT_EQ(registry.erase(entry.base), flagcxSuccess);
}

TEST(MemAllocRegistry, SupportsConcurrentIndependentAllocations) {
  flagcxMemAllocRegistry registry;
  constexpr int kThreads = 8;
  constexpr int kEntries = 128;
  std::vector<std::thread> threads;
  for (int thread = 0; thread < kThreads; ++thread) {
    threads.emplace_back([&, thread] {
      uintptr_t threadBase = 0x100000 + (uintptr_t)thread * 0x100000;
      for (int i = 0; i < kEntries; ++i) {
        void *base = addr(threadBase + (uintptr_t)i * 0x1000);
        EXPECT_EQ(registry.insert(
                      {base, 0x100, flagcxMemCCL, flagcxMemAllocBackendNative}),
                  flagcxSuccess);
        flagcxMemAllocationInfo found;
        EXPECT_EQ(registry.findRange((char *)base + 8, 16, &found),
                  flagcxSuccess);
      }
    });
  }
  for (auto &thread : threads)
    thread.join();

  for (int thread = 0; thread < kThreads; ++thread) {
    uintptr_t threadBase = 0x100000 + (uintptr_t)thread * 0x100000;
    for (int i = 0; i < kEntries; ++i)
      EXPECT_EQ(registry.erase(addr(threadBase + (uintptr_t)i * 0x1000)),
                flagcxSuccess);
  }
}

} // namespace
