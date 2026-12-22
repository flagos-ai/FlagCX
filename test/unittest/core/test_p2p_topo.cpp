/*************************************************************************
 * Copyright (c) 2025 BAAI. All rights reserved.
 *
 * P2P topology manager unit test — no MPI or communicator required.
 * Initializes device and net adaptors directly, builds a standalone
 * topology graph, and verifies NIC selection for each visible GPU.
 ************************************************************************/

#include <cstdlib>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>

#include "adaptor.h"
#include "flagcx.h"
#include "p2p_topo.h"
#include "xml.h"

extern struct flagcxNetAdaptor flagcxNetIb;

TEST(P2pTopoXml, CollectiveLookupReusesNameAndAppendPreservesIt) {
  flagcxXml *raw = nullptr;
  ASSERT_EQ(xmlAlloc(&raw, 5), flagcxSuccess);
  std::unique_ptr<flagcxXml, decltype(&std::free)> xml(raw, &std::free);
  flagcxXmlNode *system = nullptr, *cpu = nullptr;
  ASSERT_EQ(xmlAddNode(raw, nullptr, "system", &system), flagcxSuccess);
  ASSERT_EQ(xmlAddNode(raw, system, "cpu", &cpu), flagcxSuccess);

  flagcxXmlNode *first = nullptr, *again = nullptr, *second = nullptr;
  ASSERT_EQ(flagcxTopoFillNet(raw, nullptr, "mlx5_0", &first), flagcxSuccess);
  ASSERT_EQ(flagcxTopoFillNet(raw, nullptr, "mlx5_0", &again), flagcxSuccess);
  ASSERT_EQ(first, again);
  ASSERT_EQ(flagcxTopoAppendNet(raw, nullptr, "mlx5_0", &second),
            flagcxSuccess);
  ASSERT_NE(first, second);
  EXPECT_EQ(first->parent, second->parent);
  EXPECT_EQ(first->parent->nSubs, 2);
  for (auto *node : {first, second}) {
    const char *name = nullptr;
    ASSERT_EQ(xmlGetAttrStr(node, "name", &name), flagcxSuccess);
    EXPECT_STREQ(name, "mlx5_0");
  }
}

class P2pTopoTest : public ::testing::Test {
protected:
  void SetUp() override {
    // Initialize device adaptor (sets global deviceAdaptor)
    flagcxDeviceHandleInit(&devHandle);

    if (deviceAdaptor == nullptr ||
        deviceAdaptor->getDevicePciBusId == nullptr ||
        deviceAdaptor->getDeviceByPciBusId == nullptr) {
      GTEST_SKIP() << "P2P topology tests require PCI bus-ID callbacks";
    }

    netAdaptor = &flagcxNetIb;
    ASSERT_EQ(netAdaptor->init(), flagcxSuccess)
        << "IB P2P net adaptor init failed";

    int ndev = 0;
    ASSERT_EQ(netAdaptor->devices(&ndev), flagcxSuccess);
    if (ndev <= 0) {
      GTEST_SKIP() << "No IB P2P devices found";
    }
    std::cout << "Net adaptor: " << netAdaptor->name << " (" << ndev
              << " devices)" << std::endl;
  }

  void TearDown() override { flagcxDeviceHandleFree(devHandle); }

  flagcxDeviceHandle_t devHandle = nullptr;
  flagcxComm_t comm = nullptr;
  struct flagcxNetAdaptor *netAdaptor = nullptr;
};

TEST_F(P2pTopoTest, InitAndDestroy) {
  struct flagcxP2pTopoManager *mgr = nullptr;
  ASSERT_EQ(flagcxP2pTopoInit(netAdaptor, &mgr), flagcxSuccess);
  ASSERT_NE(mgr, nullptr);
  EXPECT_GT(mgr->nGpus, 0);
  std::cout << "P2P topo manager: " << mgr->nGpus << " GPUs" << std::endl;
  EXPECT_EQ(flagcxP2pTopoDestroy(mgr), flagcxSuccess);
}

TEST_F(P2pTopoTest, GetNetDevForEachGpu) {
  struct flagcxP2pTopoManager *mgr = nullptr;
  ASSERT_EQ(flagcxP2pTopoInit(netAdaptor, &mgr), flagcxSuccess);

  for (int gpu = 0; gpu < mgr->nGpus; gpu++) {
    int netDev = -1;
    EXPECT_EQ(flagcxP2pTopoGetNetDev(mgr, gpu, &netDev), flagcxSuccess);
    EXPECT_GE(netDev, 0);
    std::cout << "  GPU " << gpu << " -> NIC " << netDev << std::endl;
  }

  EXPECT_EQ(flagcxP2pTopoDestroy(mgr), flagcxSuccess);
}

TEST_F(P2pTopoTest, OutOfRangeGpuDev) {
  struct flagcxP2pTopoManager *mgr = nullptr;
  ASSERT_EQ(flagcxP2pTopoInit(netAdaptor, &mgr), flagcxSuccess);

  int netDev = -1;
  EXPECT_NE(flagcxP2pTopoGetNetDev(mgr, -1, &netDev), flagcxSuccess);
  EXPECT_NE(flagcxP2pTopoGetNetDev(mgr, mgr->nGpus, &netDev), flagcxSuccess);

  EXPECT_EQ(flagcxP2pTopoDestroy(mgr), flagcxSuccess);
}

TEST_F(P2pTopoTest, NullArgs) {
  EXPECT_NE(flagcxP2pTopoGetNetDev(nullptr, 0, nullptr), flagcxSuccess);
  EXPECT_EQ(flagcxP2pTopoDestroy(nullptr), flagcxSuccess);
}

TEST_F(P2pTopoTest, FailedPciLookupLeavesManagerNull) {
  flagcxDeviceAdaptor failingAdaptor = *deviceAdaptor;
  failingAdaptor.getDevicePciBusId = [](char *, int, int) {
    return flagcxNotSupported;
  };
  flagcxDeviceAdaptor *savedAdaptor = deviceAdaptor;
  deviceAdaptor = &failingAdaptor;

  for (int attempt = 0; attempt < 8; ++attempt) {
    struct flagcxP2pTopoManager *mgr = nullptr;
    EXPECT_EQ(flagcxP2pTopoInit(netAdaptor, &mgr), flagcxNotSupported);
    EXPECT_EQ(mgr, nullptr);
    flagcxP2pTopoDestroy(mgr);
  }

  deviceAdaptor = savedAdaptor;
}
