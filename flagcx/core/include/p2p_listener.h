/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#ifndef FLAGCX_P2P_LISTENER_H_
#define FLAGCX_P2P_LISTENER_H_

#include <atomic>
#include <cerrno>
#include <chrono>
#include <sys/socket.h>
#include <thread>

// A successfully accepted control request may return no data connection.
// Only failures before accepting a peer warrant RPC backoff.
enum class flagcxP2pAcceptStatus { invalid, retry, accepted };

inline bool flagcxP2pListening(int fd) {
  int listening = 0;
  socklen_t len = sizeof(listening);
  int rc;
  do {
    rc = getsockopt(fd, SOL_SOCKET, SO_ACCEPTCONN, &listening, &len);
  } while (rc != 0 && errno == EINTR);
  return rc == 0 && listening != 0;
}

inline void flagcxP2pRpcBackoff(flagcxP2pAcceptStatus status, int &delay,
                                std::atomic<bool> &stop) {
  if (status == flagcxP2pAcceptStatus::invalid) {
    stop.store(true, std::memory_order_release);
  } else if (status == flagcxP2pAcceptStatus::retry) {
    for (int i = 0; i < delay && !stop.load(std::memory_order_acquire); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (delay < 32)
      delay *= 2;
  } else {
    delay = 1;
  }
}

#endif
