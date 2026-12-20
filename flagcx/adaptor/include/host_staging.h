#pragma once

#include <new>
#include <vector>

// MPI and bootstrap use the same owner-local, blocking host staging layout.
// Include after the selected adaptor has defined stagedBuffer_t.
typedef std::vector<stagedBuffer_t> hostStagingList;

static inline flagcxResult_t hostAcquireStaging(hostStagingList &buffers,
                                                flagcxInnerComm_t owner,
                                                size_t size, bool reserveRecv,
                                                void **buff) {
  stagedBuffer_t entry = nullptr;
  for (auto *candidate : buffers) {
    // Zero capacity marks a failed allocation kept only for cleanup.
    if (candidate->owner == owner && candidate->size &&
        candidate->size - candidate->offset >= size) {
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
      entry->owner = owner;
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
  if (reserveRecv)
    entry->offset += size;
  return flagcxSuccess;
}
