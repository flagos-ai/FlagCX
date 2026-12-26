// Common hardware checks and lifetime management for P2P engine pairs.
#ifndef FLAGCX_TEST_P2P_ENGINE_FIXTURE_H_
#define FLAGCX_TEST_P2P_ENGINE_FIXTURE_H_

#include <cstdlib>
#include <strings.h>

#include <gtest/gtest.h>

#include "adaptor.h"
#include "flagcx.h"
#include "flagcx_net_adaptor.h"
#include "flagcx_p2p.h"

extern struct flagcxNetAdaptor flagcxNetIb;

inline bool p2pTestUsesBarex() {
#ifdef USE_ACCL_BAREX
  const char *transport = std::getenv("FLAGCX_P2P_TRANSPORT");
  return transport && (strcasecmp(transport, "accl") == 0 ||
                       strcasecmp(transport, "barex") == 0);
#else
  return false;
#endif
}

class P2pEngineFixture : public ::testing::Test {
protected:
  void SetUp() final {
    if (flagcxParamIbDisable())
      GTEST_SKIP() << "RDMA disabled by FLAGCX_IB_DISABLE";

    auto *adaptor = &flagcxNetIb;
#ifdef USE_ACCL_BAREX
    if (p2pTestUsesBarex())
      adaptor = getNetAdaptor(RDMA);
#endif
    ASSERT_NE(adaptor, nullptr);
    ASSERT_NE(adaptor->init, nullptr);
    ASSERT_NE(adaptor->devices, nullptr);
    const auto initResult = adaptor->init();
    if (initResult == flagcxNotSupported)
      GTEST_SKIP() << "Selected P2P transport is unsupported";
    ASSERT_EQ(initResult, flagcxSuccess)
        << "P2P transport initialization failed";

    int nDevs = -1;
    const auto result = adaptor->devices(&nDevs);
    if (result == flagcxNotSupported)
      GTEST_SKIP() << "P2P transport device enumeration is unsupported";
    ASSERT_EQ(result, flagcxSuccess)
        << "P2P transport device enumeration failed";
    ASSERT_GE(nDevs, 0);
    if (nDevs == 0)
      GTEST_SKIP() << "No selected transport devices available";

    ASSERT_EQ(flagcxDeviceHandleInit(&devHandle), flagcxSuccess);
    ASSERT_NE(devHandle, nullptr);
    int count = -1;
    ASSERT_EQ(devHandle->getDeviceCount(&count), flagcxSuccess);
    ASSERT_GE(count, 0);
    setUpEngines(count);
  }

  // GoogleTest also calls TearDown after a skip or fatal setup assertion.
  void TearDown() final {
    if (serverConn)
      flagcxP2pEngineConnDestroy(serverConn);
    if (clientConn)
      flagcxP2pEngineConnDestroy(clientConn);
    if (serverEngine)
      flagcxP2pEngineDestroy(serverEngine);
    if (clientEngine)
      flagcxP2pEngineDestroy(clientEngine);
    if (devHandle) {
      destroyStreams();
      EXPECT_EQ(flagcxDeviceHandleFree(devHandle), flagcxSuccess);
    }
  }

  virtual void setUpEngines(int deviceCount) = 0;
  virtual void destroyStreams() {}

  flagcxDeviceHandle_t devHandle = nullptr;
  FlagcxP2pEngine *serverEngine = nullptr;
  FlagcxP2pEngine *clientEngine = nullptr;
  FlagcxP2pConn *serverConn = nullptr;
  FlagcxP2pConn *clientConn = nullptr;
};

#endif
