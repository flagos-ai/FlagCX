/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#ifndef FLAGCX_GROUP_RESOURCE_H_
#define FLAGCX_GROUP_RESOURCE_H_
#include <atomic>
#include <cstdint>

// Process-local, including proxy retirement threads. Stable perf replay must
// not construct any of these FlagCX-controlled resources. Vendor internals
// and active asynchronous request handles are deliberately not counted.
enum flagcxGroupResource {
  flagcxResourceGroup,
  flagcxResourceTask,
  flagcxResourceProxy,
  flagcxResourceSemaphore,
  flagcxResourceReadyEvent,
  flagcxResourceCompletionEvent,
  flagcxResourceEventDestroy,
  flagcxResourceRelay,
  flagcxResourceConnection,
  flagcxResourceRegistration,
  flagcxResourcePoolGrowth,
  flagcxResourceQp,
  flagcxGroupResourceCount
};
inline std::atomic<uint64_t> flagcxRegistrationEpoch{0};
inline std::atomic<uint64_t>
    flagcxGroupResourceBuilds[flagcxGroupResourceCount]{};
inline void flagcxCountGroupResource(flagcxGroupResource kind) {
  flagcxGroupResourceBuilds[kind].fetch_add(1, std::memory_order_relaxed);
}
inline void flagcxReadGroupResources(uint64_t *counts) {
  for (int i = 0; i < flagcxGroupResourceCount; ++i)
    counts[i] = flagcxGroupResourceBuilds[i].load(std::memory_order_acquire);
}
#endif
