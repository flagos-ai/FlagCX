#pragma once

#include "host_staging_buffer.h"
#include <climits>
#include <cstdlib>
#include <memory>
#include <new>
#include <vector>

typedef std::vector<hostStagedBuffer *> hostStagingList;

// The communicator owns the pool. A group borrows it only while grouped
// receives occupy slices. Linking cannot allocate after a slice is reserved.
struct hostStagingPool {
  hostStagingList sendBuffers;
  hostStagingList recvBuffers;
  hostStagingCursor sendCursor, recvCursor;
  hostStagingPool *next = nullptr;
  bool active = false;
};

struct hostStagingGroup {
  int depth = 0;
  hostStagingPool *head = nullptr;

  flagcxResult_t start() {
    if (depth == INT_MAX)
      return flagcxInvalidUsage;
    ++depth;
    return flagcxSuccess;
  }

  bool owns(const hostStagingPool *pool) const {
    for (auto *item = head; item; item = item->next)
      if (item == pool)
        return true;
    return false;
  }

  void track(hostStagingPool *pool) {
    if (!pool->active) {
      pool->next = head;
      head = pool;
      pool->active = true;
    }
  }

  flagcxResult_t end() {
    if (!depth)
      return flagcxInvalidUsage;
    if (--depth)
      return flagcxSuccess;
    while (head) {
      auto *pool = head;
      head = pool->next;
      for (auto *buffer : pool->recvBuffers)
        buffer->offset = 0;
      pool->sendCursor.index = pool->recvCursor.index = 0;
      pool->active = false;
      pool->next = nullptr;
    }
    return flagcxSuccess;
  }
};

static inline flagcxResult_t hostReleaseStaging(hostStagingPool *&pool) {
  if (!pool)
    return flagcxSuccess;
  if (pool->active)
    return flagcxInProgress;
  for (auto *buffers : {&pool->sendBuffers, &pool->recvBuffers}) {
    while (!buffers->empty()) {
      auto *entry = buffers->back();
      auto status = hostStagingFree(deviceAdaptor, *entry);
      if (status != flagcxSuccess)
        return status;
      buffers->pop_back();
      std::free(entry);
    }
  }
  delete pool;
  pool = nullptr;
  return flagcxSuccess;
}

static inline flagcxResult_t hostAcquireStaging(hostStagingPool *&pool,
                                                hostStagingGroup &group,
                                                size_t size, int stageKind,
                                                void **buff) {
  // An abandoned owner's list is no longer reachable from this thread,
  // but its receive slices are still reserved on the communicator.
  if (pool && pool->active && !group.owns(pool))
    return flagcxInvalidUsage;
  if (!pool) {
    pool = new (std::nothrow) hostStagingPool;
    if (!pool)
      return flagcxSystemError;
  }
  auto &buffers =
      stageKind == flagcxHostStageSend ? pool->sendBuffers : pool->recvBuffers;
  auto &cursor =
      stageKind == flagcxHostStageSend ? pool->sendCursor : pool->recvCursor;
  hostStagedBuffer *entry = nullptr;
  for (size_t i = 0; i < buffers.size(); ++i) {
    size_t index = (cursor.index + i) % buffers.size();
    auto *candidate = buffers[index];
    if (hostStagingFits(*candidate, size, buff)) {
      cursor.index = index;
      entry = candidate;
      break;
    }
  }
  if (!entry) {
    // Register the descriptor before acquiring DMA-capable host memory.
    // Neither committing the allocation nor rolling it back can grow the list.
    try {
      if (buffers.size() == buffers.capacity()) {
        if (buffers.size() == buffers.max_size())
          return flagcxSystemError;
        buffers.reserve(buffers.size() > buffers.max_size() / 2
                            ? buffers.max_size()
                            : buffers.size() * 2 + 1);
      }
      FLAGCXCHECK(flagcxCalloc(&entry, 1));
      buffers.push_back(entry);
    } catch (const std::bad_alloc &) {
      std::free(entry);
      return flagcxSystemError;
    } catch (...) {
      std::free(entry);
      return flagcxInternalError;
    }

    auto status = hostStagingAlloc(deviceAdaptor, *entry, cursor, size, buff);
    if (status != flagcxSuccess) {
      if (hostStagingFree(deviceAdaptor, *entry) == flagcxSuccess) {
        buffers.pop_back();
        std::free(entry);
      }
      return status;
    }
    hostStagingAllocated(cursor, buffers.size() - 1, size);
  }

  // HostRunner defers grouped receive copies until the outer group closes.
  if (stageKind == flagcxHostStageRecv && group.depth) {
    group.track(pool);
    hostStagingCommit(*entry, *buff, size);
  }
  return flagcxSuccess;
}
