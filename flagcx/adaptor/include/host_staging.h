#pragma once

#include <climits>
#include <new>
#include <vector>

struct stagedBuffer {
  size_t offset;
  size_t size;
  void *buffer;
};
typedef struct stagedBuffer *stagedBuffer_t;
typedef std::vector<stagedBuffer_t> hostStagingList;

// The communicator owns the pool. A group borrows it only while grouped
// receives occupy slices. Linking cannot allocate after a slice is reserved.
struct hostStagingPool {
  hostStagingList sendBuffers;
  hostStagingList recvBuffers;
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
      auto status =
          deviceAdaptor->deviceFree(entry->buffer, flagcxMemHost, nullptr);
      if (status != flagcxSuccess)
        return status;
      buffers->pop_back();
      free(entry);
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
  if (!pool) {
    pool = new (std::nothrow) hostStagingPool;
    if (!pool)
      return flagcxSystemError;
  }
  auto &buffers =
      stageKind == flagcxHostStageSend ? pool->sendBuffers : pool->recvBuffers;
  stagedBuffer_t entry = nullptr;
  for (auto *candidate : buffers) {
    // Zero capacity marks a failed allocation kept only for cleanup.
    if (candidate->size && candidate->size - candidate->offset >= size) {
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
      free(entry);
      return flagcxSystemError;
    } catch (...) {
      free(entry);
      return flagcxInternalError;
    }

    size_t capacity = 4096;
    while (capacity < size && capacity <= SIZE_MAX / 2)
      capacity *= 2;
    if (capacity < size)
      capacity = size;
    flagcxResult_t status;
    try {
      status = deviceAdaptor->deviceMalloc(&entry->buffer, capacity,
                                           flagcxMemHost, nullptr);
    } catch (const std::bad_alloc &) {
      status = flagcxSystemError;
    } catch (...) {
      status = flagcxInternalError;
    }
    if (status != flagcxSuccess || !entry->buffer) {
      if (status == flagcxSuccess)
        status = flagcxSystemError;
      if (entry->buffer) {
        try {
          if (deviceAdaptor->deviceFree(entry->buffer, flagcxMemHost,
                                        nullptr) != flagcxSuccess)
            return status;
        } catch (...) {
          return status;
        }
      }
      buffers.pop_back();
      free(entry);
      return status;
    }
    entry->size = capacity;
  }

  *buff = static_cast<char *>(entry->buffer) + entry->offset;
  // HostRunner defers grouped receive copies until the outer group closes.
  if (stageKind == flagcxHostStageRecv && group.depth) {
    group.track(pool);
    entry->offset += size;
  }
  return flagcxSuccess;
}
