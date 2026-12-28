#include "bootstrap.h"
#include <chrono>
#include <fcntl.h>
#include <future>
#include <gtest/gtest.h>
#include <unistd.h>

TEST(BootstrapP2p, RejectedRequestsClearOutputs) {
  bootstrapState wrong{};
  bootstrapState *out = &wrong;
  EXPECT_EQ(bootstrapP2pAccept(&wrong, &out), flagcxInvalidArgument);
  EXPECT_EQ(out, nullptr);
  out = &wrong;
  EXPECT_EQ(bootstrapP2pListen(0, nullptr, nullptr, &out),
            flagcxInvalidArgument);
  EXPECT_EQ(out, nullptr);
  out = &wrong;
  EXPECT_EQ(bootstrapP2pConnect(nullptr, 0, nullptr, &out),
            flagcxInvalidArgument);
  EXPECT_EQ(out, nullptr);
  EXPECT_EQ(bootstrapP2pAccept(nullptr, nullptr), flagcxInvalidArgument);
}

TEST(BootstrapP2p, CancelledAcceptPreservesListenerAndCanReconnect) {
  volatile uint32_t stop = 0;
  bootstrapState *listener = nullptr;
  flagcxBootstrapHandle handle{};
  ASSERT_EQ(bootstrapP2pListen(FLAGCX_SOCKET_MAGIC, &stop, &handle, &listener),
            flagcxSuccess);
  int fd = listener->p2p->sock.fd;
  __atomic_store_n(&stop, 1, __ATOMIC_RELEASE);
  bootstrapState *accepted = nullptr;
  for (int i = 0; i < 100; ++i) {
    accepted = listener;
    ASSERT_NE(bootstrapP2pAccept(listener, &accepted), flagcxSuccess);
    ASSERT_EQ(accepted, nullptr);
    ASSERT_NE(fcntl(fd, F_GETFD), -1);
  }
  __atomic_store_n(&stop, 0, __ATOMIC_RELEASE);
  bootstrapState *client = nullptr;
  ASSERT_EQ(bootstrapP2pConnect(&handle, handle.magic, &stop, &client),
            flagcxSuccess);
  ASSERT_EQ(bootstrapP2pAccept(listener, &accepted), flagcxSuccess);
  EXPECT_NE(accepted->p2p->sock.fd, fd);
  EXPECT_EQ(bootstrapClose(accepted), flagcxSuccess);
  EXPECT_EQ(bootstrapClose(client), flagcxSuccess);
  EXPECT_EQ(bootstrapClose(listener), flagcxSuccess);
}

TEST(BootstrapP2p, ExactReceiveRejectsWrongLengthsAndPreservesVariableFrames) {
  bootstrapState *listener = nullptr;
  flagcxBootstrapHandle handle{};
  ASSERT_EQ(
      bootstrapP2pListen(FLAGCX_SOCKET_MAGIC, nullptr, &handle, &listener),
      flagcxSuccess);
  constexpr int size = FLAGCX_NET_HANDLE_MAXSIZE;
  char sent[size + 1] = {42};
  for (int length : {0, size - 16, size - 1, size + 1, size}) {
    SCOPED_TRACE(length);
    bootstrapState *client = nullptr, *peer = nullptr;
    ASSERT_EQ(bootstrapP2pConnect(&handle, handle.magic, nullptr, &client),
              flagcxSuccess);
    ASSERT_EQ(bootstrapP2pAccept(listener, &peer), flagcxSuccess);
    char received[size]{};
    ASSERT_EQ(bootstrapSend(client, 0, 4, sent, length), flagcxSuccess);
    EXPECT_EQ(bootstrapP2pRecvExact(peer, 4, received, size),
              length == size ? flagcxSuccess : flagcxInternalError);
    EXPECT_EQ(received[0], length == size ? 42 : 0);
    if (length == size) {
      ASSERT_EQ(bootstrapSend(peer, 0, 5, sent, 1), flagcxSuccess);
      received[0] = 0;
      EXPECT_EQ(bootstrapRecv(client, 0, 5, received, size), flagcxSuccess);
      EXPECT_EQ(received[0], 42);
    }
    EXPECT_EQ(bootstrapClose(peer), flagcxSuccess);
    EXPECT_EQ(bootstrapClose(client), flagcxSuccess);
  }
  EXPECT_EQ(bootstrapClose(listener), flagcxSuccess);
}

TEST(BootstrapP2p, TimedAcceptBoundsPartialPrefaceAndFramesButNotIdleWait) {
  using namespace std::chrono_literals;
  volatile uint32_t stop = 0;
  bootstrapState *listener = nullptr;
  flagcxBootstrapHandle handle{};
  ASSERT_EQ(bootstrapP2pListen(FLAGCX_SOCKET_MAGIC, &stop, &handle, &listener),
            flagcxSuccess);
  bootstrapState *accepted = nullptr;
  auto acceptPeer = [&] {
    return bootstrapP2pAcceptTimed(listener, &accepted, 150);
  };
  auto result = std::async(std::launch::async, acceptPeer);
  EXPECT_EQ(result.wait_for(250ms), std::future_status::timeout);
  // An accepted TCP socket with only one byte of magic must time out.
  int raw = socket(handle.addr.sa.sa_family, SOCK_STREAM, 0);
  ASSERT_GE(raw, 0);
  const auto len = handle.addr.sa.sa_family == AF_INET ? sizeof(sockaddr_in)
                                                       : sizeof(sockaddr_in6);
  ASSERT_EQ(connect(raw, &handle.addr.sa, len), 0);
  ASSERT_EQ(send(raw, &handle.magic, 1, 0), 1);
  EXPECT_EQ(result.wait_for(2s), std::future_status::ready);
  close(raw);
  EXPECT_NE(result.get(), flagcxSuccess);
  EXPECT_EQ(accepted, nullptr);

  // The same listener accepts a new peer. A partial frame cannot extend
  // the original deadline, even after a successful exchange.
  bootstrapState *client = nullptr;
  ASSERT_EQ(
      bootstrapP2pConnectTimed(&handle, handle.magic, nullptr, &client, 2000),
      flagcxSuccess);
  ASSERT_EQ(acceptPeer(), flagcxSuccess);
  int value = 7, got = 0;
  ASSERT_EQ(bootstrapSend(client, 0, 9, &value, sizeof(value)), flagcxSuccess);
  ASSERT_EQ(bootstrapRecv(accepted, 0, 9, &got, sizeof(got)), flagcxSuccess);
  EXPECT_EQ(value, got);
  int header[] = {10, sizeof(value)};
  ASSERT_EQ(flagcxSocketSend(&client->p2p->sock, header, sizeof(header)),
            flagcxSuccess);
  ASSERT_EQ(flagcxSocketSend(&client->p2p->sock, &value, 1), flagcxSuccess);
  EXPECT_NE(bootstrapRecv(accepted, 0, 10, &got, sizeof(got)), flagcxSuccess);
  EXPECT_EQ(bootstrapP2pRemainingMs(accepted), 0);
  EXPECT_NE(bootstrapSend(accepted, 0, 11, &value, sizeof(value)),
            flagcxSuccess);
  EXPECT_EQ(bootstrapClose(client), flagcxSuccess);
  EXPECT_EQ(bootstrapClose(accepted), flagcxSuccess);
  EXPECT_EQ(bootstrapClose(listener), flagcxSuccess);
}

TEST(BootstrapP2p, TimedConnectRetriesARefusedPortUntilReadyOrExpired) {
  using namespace std::chrono_literals;
  flagcxBootstrapHandle handle{};
  handle.magic = FLAGCX_SOCKET_MAGIC;
  handle.addr.sin.sin_family = AF_INET;
  handle.addr.sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  socklen_t len = sizeof(handle.addr.sin);
  ASSERT_EQ(bind(fd, &handle.addr.sa, len), 0);
  ASSERT_EQ(getsockname(fd, &handle.addr.sa, &len), 0);
  bootstrapState *client = nullptr;
  auto dial = [&](int timeoutMs) {
    return bootstrapP2pConnectTimed(&handle, handle.magic, nullptr, &client,
                                    timeoutMs);
  };
  EXPECT_NE(dial(50), flagcxSuccess);
  EXPECT_EQ(client, nullptr);
  auto pending = std::async(std::launch::async, dial, 2000);
  EXPECT_EQ(pending.wait_for(50ms), std::future_status::timeout);
  EXPECT_EQ(listen(fd, 1), 0);
  EXPECT_EQ(pending.get(), flagcxSuccess);
  EXPECT_EQ(bootstrapClose(client), flagcxSuccess);
  close(fd);
}
