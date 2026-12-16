#include "socket.h"
#include <chrono>
#include <future>
#include <gtest/gtest.h>
#include <utility>

namespace {

using namespace std::chrono_literals;

class SocketBootstrap : public ::testing::Test {
protected:
  // Start with invalid descriptors even when setup exits early.
  flagcxSocket listener{}, peer{}, accepted{};
  flagcxSocketAddress address{};
  volatile uint32_t abortFlag = 0;

  void SetUp() override {
    listener.fd = peer.fd = accepted.fd = -1;
    accepted.acceptFd = -1;
  }

  void TearDown() override {
    // Before the first successful accept the state may still refer to the
    // listener; only its owner closes it.
    if (accepted.fd >= 0 && accepted.fd != listener.fd)
      EXPECT_EQ(flagcxSocketClose(&accepted), flagcxSuccess);
    if (peer.fd >= 0)
      EXPECT_EQ(flagcxSocketClose(&peer), flagcxSuccess);
    if (listener.fd >= 0)
      EXPECT_EQ(flagcxSocketClose(&listener), flagcxSuccess);
  }

  void listen(int async = 0) {
    address.sin.sin_family = AF_INET;
    address.sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ASSERT_EQ(flagcxSocketInit(&listener, &address, FLAGCX_SOCKET_MAGIC,
                               flagcxSocketTypeBootstrap, &abortFlag, async),
              flagcxSuccess);
    ASSERT_EQ(flagcxSocketListen(&listener), flagcxSuccess);
    ASSERT_EQ(flagcxSocketGetAddr(&listener, &address), flagcxSuccess);
  }

  flagcxResult_t connectPeer() {
    auto result = flagcxSocketInit(&peer, &address, FLAGCX_SOCKET_MAGIC,
                                   flagcxSocketTypeBootstrap, &abortFlag);
    return result == flagcxSuccess ? flagcxSocketConnect(&peer) : result;
  }

  std::future<flagcxResult_t> startAccept() {
    std::promise<void> started;
    auto ready = started.get_future();
    auto result = std::async(std::launch::async,
                             [this, started = std::move(started)]() mutable {
                               started.set_value();
                               return flagcxSocketAccept(&accepted, &listener);
                             });
    ready.wait();
    return result;
  }

  void abortAccept() { __atomic_store_n(&abortFlag, 1, __ATOMIC_RELAXED); }

  flagcxResult_t finish(std::future<flagcxResult_t> &result) {
    const auto status = result.wait_for(2s);
    EXPECT_EQ(status, std::future_status::ready);
    if (status != std::future_status::ready)
      abortAccept();
    return result.get();
  }
};

TEST_F(SocketBootstrap, IdleAcceptObservesCancellationWithoutClose) {
  ASSERT_NO_FATAL_FAILURE(listen());
  auto result = startAccept();
  EXPECT_EQ(result.wait_for(30ms), std::future_status::timeout);
  abortAccept();
  EXPECT_EQ(finish(result), flagcxInternalError);
  EXPECT_EQ(listener.state, flagcxSocketStateReady);
}

TEST_F(SocketBootstrap, ConnectionWakesWaitingAccept) {
  ASSERT_NO_FATAL_FAILURE(listen());
  auto result = startAccept();
  EXPECT_EQ(result.wait_for(30ms), std::future_status::timeout);
  const auto connected = connectPeer();
  if (connected != flagcxSuccess)
    abortAccept();
  EXPECT_EQ(connected, flagcxSuccess);
  EXPECT_EQ(finish(result), flagcxSuccess);
  EXPECT_EQ(accepted.state, flagcxSocketStateReady);
}

TEST_F(SocketBootstrap, AcceptsAlreadyQueuedConnection) {
  ASSERT_NO_FATAL_FAILURE(listen());
  ASSERT_EQ(connectPeer(), flagcxSuccess);
  auto result = startAccept();
  EXPECT_EQ(finish(result), flagcxSuccess);
  EXPECT_EQ(accepted.state, flagcxSocketStateReady);
}

TEST_F(SocketBootstrap, AsyncAcceptReturnsWithoutAPeer) {
  ASSERT_NO_FATAL_FAILURE(listen(1));
  auto result = startAccept();
  EXPECT_EQ(finish(result), flagcxSuccess);
  EXPECT_EQ(accepted.state, flagcxSocketStateAccepting);
}

} // namespace
