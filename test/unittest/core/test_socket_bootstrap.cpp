#include "socket.h"
#include <chrono>
#include <fcntl.h>
#include <future>
#include <gtest/gtest.h>
#include <unistd.h>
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
    if (accepted.fd >= 0) {
      EXPECT_EQ(flagcxSocketClose(&accepted), flagcxSuccess);
    }
    if (peer.fd >= 0) {
      EXPECT_EQ(flagcxSocketClose(&peer), flagcxSuccess);
    }
    if (listener.fd >= 0) {
      EXPECT_EQ(flagcxSocketClose(&listener), flagcxSuccess);
    }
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

TEST_F(SocketBootstrap, NotificationConnectRetriesUntilReadyOrCancelled) {
  // Reserve the port without listening, so connect gets ECONNREFUSED.
  address.sin.sin_family = AF_INET;
  address.sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(flagcxSocketInit(&listener, &address, FLAGCX_SOCKET_MAGIC,
                             flagcxSocketTypeProxy, &abortFlag),
            flagcxSuccess);
  ASSERT_EQ(bind(listener.fd, &address.sa, sizeof(address.sin)), 0);
  socklen_t len = sizeof(address.sin);
  ASSERT_EQ(getsockname(listener.fd, &address.sa, &len), 0);
  auto dial = [this] {
    return std::async(std::launch::async,
                      [this] { return flagcxSocketConnect(&peer); });
  };
  ASSERT_EQ(flagcxSocketInit(&peer, &address, FLAGCX_SOCKET_MAGIC,
                             flagcxSocketTypeProxy, &abortFlag),
            flagcxSuccess);
  auto cancelled = dial();
  EXPECT_EQ(cancelled.wait_for(30ms), std::future_status::timeout);
  abortAccept();
  EXPECT_NE(finish(cancelled), flagcxSuccess);
  ASSERT_EQ(flagcxSocketClose(&peer), flagcxSuccess);

  __atomic_store_n(&abortFlag, 0, __ATOMIC_RELAXED);
  ASSERT_EQ(flagcxSocketInit(&peer, &address, FLAGCX_SOCKET_MAGIC,
                             flagcxSocketTypeProxy, &abortFlag),
            flagcxSuccess);
  auto connected = dial();
  EXPECT_EQ(connected.wait_for(30ms), std::future_status::timeout);
  EXPECT_EQ(::listen(listener.fd, 1), 0);
  EXPECT_EQ(finish(connected), flagcxSuccess);
}

TEST_F(SocketBootstrap, IdleAcceptObservesCancellationWithoutClose) {
  ASSERT_NO_FATAL_FAILURE(listen());
  auto result = startAccept();
  EXPECT_EQ(result.wait_for(30ms), std::future_status::timeout);
  abortAccept();
  EXPECT_EQ(finish(result), flagcxInternalError);
  EXPECT_EQ(listener.state, flagcxSocketStateReady);
  EXPECT_EQ(accepted.fd, -1);
  ASSERT_EQ(flagcxSocketClose(&accepted), flagcxSuccess);
  EXPECT_NE(fcntl(listener.fd, F_GETFD), -1);
}

TEST_F(SocketBootstrap, CancelBeforeAcceptDoesNotCloseReusedDescriptor) {
  ASSERT_NO_FATAL_FAILURE(listen());
  abortAccept();
  ASSERT_NE(flagcxSocketAccept(&accepted, &listener), flagcxSuccess);
  ASSERT_EQ(accepted.fd, -1);
  // Replace the owned listener atomically, so no other test thread can
  // allocate this fd between closing it and installing the sentinel.
  int oldFd = listener.fd;
  int sentinel = open("/dev/null", O_RDONLY);
  ASSERT_GE(sentinel, 0);
  ASSERT_EQ(dup2(sentinel, oldFd), oldFd);
  listener.fd = -1;
  close(sentinel);
  EXPECT_EQ(flagcxSocketClose(&accepted), flagcxSuccess);
  EXPECT_NE(fcntl(oldFd, F_GETFD), -1);
  close(oldFd);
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

TEST_F(SocketBootstrap, PartialPrefaceCancellationClosesOnlyAcceptedFd) {
  ASSERT_NO_FATAL_FAILURE(listen(1));
  ASSERT_EQ(flagcxSocketInit(&peer, &address, FLAGCX_SOCKET_MAGIC,
                             flagcxSocketTypeBootstrap, nullptr),
            flagcxSuccess);
  ASSERT_EQ(connect(peer.fd, &address.sa, sizeof(address.sin)), 0);
  uint64_t magic = FLAGCX_SOCKET_MAGIC;
  ASSERT_EQ(send(peer.fd, &magic, 1, 0), 1);
  auto deadline = std::chrono::steady_clock::now() + 2s;
  while (!accepted.acceptPrefaceBytes &&
         std::chrono::steady_clock::now() < deadline)
    ASSERT_EQ(flagcxSocketAccept(&accepted, &listener), flagcxSuccess);
  ASSERT_EQ(accepted.acceptPrefaceBytes, 1);
  ASSERT_NE(accepted.fd, listener.fd);
  abortAccept();
  ASSERT_NE(flagcxSocketAccept(&accepted, &listener), flagcxSuccess);
  ASSERT_EQ(flagcxSocketClose(&accepted), flagcxSuccess);
  EXPECT_NE(fcntl(listener.fd, F_GETFD), -1);
}

TEST_F(SocketBootstrap, AsyncAcceptReturnsWithoutAPeer) {
  ASSERT_NO_FATAL_FAILURE(listen(1));
  auto result = startAccept();
  EXPECT_EQ(finish(result), flagcxSuccess);
  EXPECT_EQ(accepted.state, flagcxSocketStateAccepting);
}

} // namespace
