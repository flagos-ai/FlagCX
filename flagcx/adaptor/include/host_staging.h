#pragma once

#include <climits>
#include <memory>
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
  // The staging API carries bytes, so the next operation may use any scalar.
  constexpr size_t alignment =
      alignof(double) > alignof(uint64_t) ? alignof(double) : alignof(uint64_t);
  // Some std::align implementations add the padding to size before checking.
  if (size > SIZE_MAX - (alignment - 1))
    return flagcxInvalidArgument;
  const size_t required = size + (alignment - 1);

  if (!pool) {
    pool = new (std::nothrow) hostStagingPool;
    if (!pool)
      return flagcxSystemError;
  }
  auto &buffers =
      stageKind == flagcxHostStageSend ? pool->sendBuffers : pool->recvBuffers;
  size_t offset = 0;
  auto fits = [&](stagedBuffer_t buffer, size_t capacity) {
    if (buffer->offset > capacity)
      return false;
    size_t space = capacity - buffer->offset;
    void *ptr = static_cast<char *>(buffer->buffer) + buffer->offset;
    if (size && !std::align(alignment, size, ptr, space))
      return false;
    offset = capacity - space;
    return true;
  };

  stagedBuffer_t entry = nullptr;
  for (auto *candidate : buffers) {
    // Zero capacity marks a failed allocation kept only for cleanup.
    if (candidate->size && fits(candidate, candidate->size)) {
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
    // Leave room for initial padding even on an unaligned host allocation.
    if (capacity < required)
      capacity = required;
    flagcxResult_t status;
    try {
      status = deviceAdaptor->deviceMalloc(&entry->buffer, capacity,
                                           flagcxMemHost, nullptr);
    } catch (const std::bad_alloc &) {
      status = flagcxSystemError;
    } catch (...) {
      status = flagcxInternalError;
    }
    if (status != flagcxSuccess || !entry->buffer || !fits(entry, capacity)) {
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

  *buff = static_cast<char *>(entry->buffer) + offset;
  // HostRunner defers grouped receive copies until the outer group closes.
  if (stageKind == flagcxHostStageRecv && group.depth) {
    group.track(pool);
    entry->offset = offset + size;
  }
  return flagcxSuccess;
}
