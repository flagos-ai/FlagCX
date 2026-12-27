/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

// Exercise the linked Default backend without instantiating device traits.
#include "adaptor.h"
#include "flagcx_device_api.h"
#include <gtest/gtest.h>

namespace {
int allocations;

TEST(DefaultNetRequirements, RejectsForcedNetBeforeAllocatingBuffers) {
  allocations = 0;
  auto *saved = deviceAdaptor;
  auto adaptor = *saved;
  adaptor.deviceMalloc = [](void **ptr, size_t, flagcxMemType_t,
                            flagcxStream_t) {
    ++allocations;
    *ptr = nullptr;
    return flagcxSystemError;
  };
  deviceAdaptor = &adaptor;
  flagcxComm comm = {};
  comm.nranks = comm.localRanks = 1;
  comm.commType = flagcxCommunicatorHybrid;
  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs.interForceEnable = true;
  auto dc = reinterpret_cast<flagcxDevComm_t>(0x1);
  EXPECT_EQ(flagcxDevCommCreate(&comm, &reqs, &dc), flagcxNotSupported);
  EXPECT_EQ(dc, nullptr);
  EXPECT_EQ(comm.activeDevComms, nullptr);
  EXPECT_EQ(comm.devCommCount, 0);
  EXPECT_EQ(allocations, 0);
  // With no Net requirement, creation must reach the injected allocator.
  reqs.interForceEnable = false;
  EXPECT_EQ(flagcxDevCommCreate(&comm, &reqs, &dc), flagcxSystemError);
  EXPECT_EQ(allocations, 1);
  deviceAdaptor = saved;
}
} // namespace
