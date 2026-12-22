/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#ifndef FLAGCX_P2P_ACTIVITY_H_
#define FLAGCX_P2P_ACTIVITY_H_

#include <condition_variable>
#include <mutex>

// Close admission before draining the transfer maps. A submission that has
// already acquired a slot must publish its ID (or finish rollback) first.
class flagcxP2pActivity {
public:
  flagcxP2pActivity() = default;
  flagcxP2pActivity(const flagcxP2pActivity &) = delete;
  flagcxP2pActivity &operator=(const flagcxP2pActivity &) = delete;
  bool enter() {
    std::lock_guard<std::mutex> lock(mutex);
    if (closing)
      return false;
    ++users;
    return true;
  }
  // Synchronous calls retain both handles while waiting for a published ID.
  // Drain may inspect that ID now, but Destroy must wait for the call to exit.
  void beginWait() {
    std::lock_guard<std::mutex> lock(mutex);
    ++waiters;
  }
  void leave(bool waiting = false) {
    std::lock_guard<std::mutex> lock(mutex);
    if (waiting)
      --waiters;
    if (--users == 0 && closing)
      idle.notify_all();
  }
  // Rollbacks have no published transfer ID. Count outstanding failures
  // independently so one recovered submitter cannot clear another's error.
  void beginFailedRollback() {
    std::lock_guard<std::mutex> lock(mutex);
    ++failedRollbacks;
  }
  void endFailedRollback() {
    std::lock_guard<std::mutex> lock(mutex);
    --failedRollbacks;
  }
  bool tryClose(bool *rollbackFailed = nullptr) {
    std::lock_guard<std::mutex> lock(mutex);
    closing = true;
    if (rollbackFailed)
      *rollbackFailed = failedRollbacks != 0;
    return users == waiters;
  }
  void close() {
    std::unique_lock<std::mutex> lock(mutex);
    closing = true;
    idle.wait(lock, [this] { return users == 0; });
  }

private:
  std::mutex mutex;
  std::condition_variable idle;
  size_t users = 0, waiters = 0, failedRollbacks = 0;
  bool closing = false;
};

class flagcxP2pTransferGuard {
public:
  template <typename Conn>
  explicit flagcxP2pTransferGuard(Conn *conn) {
    if (conn && conn->transfers.enter()) {
      if (conn->engine->transfers.enter()) {
        connection = &conn->transfers;
        engine = &conn->engine->transfers;
      } else {
        conn->transfers.leave();
      }
    }
  }
  flagcxP2pTransferGuard(const flagcxP2pTransferGuard &) = delete;
  flagcxP2pTransferGuard &operator=(const flagcxP2pTransferGuard &) = delete;
  ~flagcxP2pTransferGuard() {
    if (connection) {
      connection->leave(waiting);
      engine->leave(waiting);
    }
  }
  explicit operator bool() const { return connection != nullptr; }
  void beginWait() {
    connection->beginWait();
    engine->beginWait();
    waiting = true;
  }

private:
  flagcxP2pActivity *connection = nullptr;
  flagcxP2pActivity *engine = nullptr;
  bool waiting = false;
};

#endif // FLAGCX_P2P_ACTIVITY_H_
