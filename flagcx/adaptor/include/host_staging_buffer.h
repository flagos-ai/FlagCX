#pragma once

#include "flagcx_device_adaptor.h"
#include <algorithm>
#include <memory>
#include <new>

// Shared by the blocking host adaptors and Gloo's registered buffers.
// size == 0 marks an allocation retained only to retry a failed free.
struct hostStagedBuffer {
  size_t offset;
  size_t size;
  void *buffer;
};

static constexpr size_t hostStagingAlignment =
    std::max(alignof(double), alignof(uint64_t));

static inline bool hostStagingFits(const hostStagedBuffer &block, size_t bytes,
                                   void **slice) {
  if (!block.size || block.offset > block.size ||
      bytes > SIZE_MAX - (hostStagingAlignment - 1))
    return false;
  size_t space = block.size - block.offset;
  void *p = static_cast<char *>(block.buffer) + block.offset;
  if (bytes && !std::align(hostStagingAlignment, bytes, p, space))
    return false;
  *slice = p;
  return true;
}

// Commit only when the transport has reserved this range. Padding belongs
// to the slice, even if the underlying allocation itself was unaligned.
static inline void hostStagingCommit(hostStagedBuffer &block, const void *slice,
                                     size_t bytes) {
  block.offset = (uintptr_t)slice - (uintptr_t)block.buffer + bytes;
}

static inline flagcxResult_t hostStagingFree(flagcxDeviceAdaptor *device,
                                             hostStagedBuffer &block) {
  block.size = 0;
  if (!block.buffer)
    return flagcxSuccess;
  try {
    auto status = device->deviceFree(block.buffer, flagcxMemHost, nullptr);
    if (status == flagcxSuccess)
      block.buffer = nullptr;
    return status;
  } catch (...) {
    return flagcxInternalError;
  }
}

// Per communicator and direction. Large one-off requests do not set the
// growth rate for subsequent small messages. Never resize a registered block.
static constexpr size_t hostStagingGrowthLimit = 8 * 1024 * 1024;
struct hostStagingCursor {
  size_t index = 0;
  size_t nextCapacity = 4096;
  // Gloo reserves both directions together, including partially drained
  // groups with no remaining requests on this communicator.
  bool grouped = false;
};

static inline void hostStagingAllocated(hostStagingCursor &cursor, size_t index,
                                        size_t bytes) {
  cursor.index = index;
  if (bytes <= hostStagingGrowthLimit)
    cursor.nextCapacity = std::min(hostStagingGrowthLimit,
                                   std::max(bytes, cursor.nextCapacity) * 2);
}

// Round large payloads before adding alignment slack so an exact power of
// two still fits in its own size class, even with an unaligned base address.
static inline flagcxResult_t
hostStagingCapacity(const hostStagingCursor &cursor, size_t bytes,
                    size_t *capacity) {
  constexpr size_t padding = hostStagingAlignment - 1;
  if (bytes > SIZE_MAX - padding)
    return flagcxInvalidArgument;
  if (bytes <= hostStagingGrowthLimit) {
    *capacity = std::max(cursor.nextCapacity, bytes + padding);
    return flagcxSuccess;
  }

  size_t rounded = hostStagingGrowthLimit;
  while (rounded < bytes) {
    if (rounded > (SIZE_MAX - padding) / 2) {
      rounded = bytes;
      break;
    }
    rounded *= 2;
  }
  *capacity = rounded + padding;
  return flagcxSuccess;
}

// Install the descriptor in its owner's list before calling this function.
// On failure the caller retains the descriptor until rollback succeeds.
static inline flagcxResult_t hostStagingAlloc(flagcxDeviceAdaptor *device,
                                              hostStagedBuffer &block,
                                              const hostStagingCursor &cursor,
                                              size_t bytes, void **slice) {
  size_t capacity;
  auto status = hostStagingCapacity(cursor, bytes, &capacity);
  if (status != flagcxSuccess)
    return status;
  try {
    status =
        device->deviceMalloc(&block.buffer, capacity, flagcxMemHost, nullptr);
    if (status != flagcxSuccess)
      return status;
  } catch (const std::bad_alloc &) {
    return flagcxSystemError;
  } catch (...) {
    return flagcxInternalError;
  }
  if (!block.buffer)
    return flagcxSystemError;
  block.size = capacity;
  return hostStagingFits(block, bytes, slice) ? flagcxSuccess
                                              : flagcxSystemError;
}
