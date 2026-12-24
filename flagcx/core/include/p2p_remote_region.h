/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_P2P_REMOTE_REGION_H_
#define FLAGCX_P2P_REMOTE_REGION_H_

#include "p2p_engine_transport.h"
#include <algorithm>

struct flagcxP2pRemoteRegion {
  uint64_t baseAddr;
  uint64_t size;
  uint64_t mrId;
  flagcxNetMrInfo info;
  uint64_t prefixEnd;     // Furthest exclusive end through this sorted entry.
  uint64_t contiguousEnd; // Exclusive end reachable within this MR.
};

// The wire decoder has checked each non-empty segment for address overflow.
inline void
flagcxP2pIndexRemoteRegions(std::vector<flagcxP2pRemoteRegion> &regions) {
  // Compute each segment's reach once, before other MRs are interleaved
  // by address. Rebuild in place on both handshake and cache refresh.
  std::sort(regions.begin(), regions.end(), [](const auto &a, const auto &b) {
    if (a.mrId != b.mrId)
      return a.mrId < b.mrId;
    return a.baseAddr < b.baseAddr;
  });
  const flagcxP2pRemoteRegion *next = nullptr;
  for (auto it = regions.rbegin(); it != regions.rend(); ++it) {
    it->contiguousEnd = it->baseAddr + it->size;
    if (next && next->mrId == it->mrId && next->baseAddr == it->contiguousEnd)
      it->contiguousEnd = next->contiguousEnd;
    next = &*it;
  }

  std::sort(regions.begin(), regions.end(), [](const auto &a, const auto &b) {
    if (a.baseAddr != b.baseAddr)
      return a.baseAddr < b.baseAddr;
    return a.mrId < b.mrId;
  });
  uint64_t end = 0;
  for (auto &region : regions) {
    end = std::max(end, region.contiguousEnd);
    region.prefixEnd = end;
  }
}

// With no requested MR, prefer the closest covering base. A nested MR may
// end too early, so keep looking while an earlier MR can cover the request.
// Caller holds remoteMrMutex for lookup and consumption of the result.
inline const flagcxP2pRemoteRegion *
flagcxP2pFindRemoteRange(const std::vector<flagcxP2pRemoteRegion> &regions,
                         uint64_t address, uint64_t size, uint64_t mrId = 0,
                         flagcxP2pMrRecord *record = nullptr,
                         uint64_t recordSize = UINT64_MAX) {
  if (address > UINT64_MAX - size)
    return nullptr;
  const uint64_t end = address + size;
  auto it = std::upper_bound(
      regions.begin(), regions.end(), address,
      [](uint64_t addr, const auto &region) { return addr < region.baseAddr; });
  while (it != regions.begin()) {
    --it;
    if (it->prefixEnd < end)
      break;
    if (!it->mrId || (mrId && it->mrId != mrId) || it->contiguousEnd < end)
      continue;
    uint64_t cursor = it->baseAddr + it->size;
    if (cursor < address || (size && cursor == address))
      continue;

    // The full range is covered. Copy only the segments needed for the
    // transfer prefix, which can be shorter than the descriptor.
    if (record) {
      const uint64_t recordEnd = address + std::min(size, recordSize);
      record->id = it->mrId;
      record->base = it->baseAddr;
      record->segments.clear();
      cursor = it->baseAddr;
      for (auto seg = it; seg != regions.end(); ++seg) {
        if (seg->mrId != it->mrId)
          continue;
        if (seg->baseAddr != cursor)
          return nullptr;
        flagcxP2pMrSegment segment;
        segment.base = seg->baseAddr;
        segment.size = seg->size;
        segment.keys = seg->info;
        record->segments.push_back(segment);
        cursor += seg->size;
        if (cursor >= recordEnd)
          break;
      }
      if (cursor < recordEnd)
        return nullptr;
      record->size = cursor - it->baseAddr;
    }
    return &*it;
  }
  return nullptr;
}

inline bool flagcxP2pSameRemoteKeys(const flagcxNetMrInfo &keys,
                                    const flagcxNetMrInfo &registered) {
  return keys.nKeys == registered.nKeys &&
         std::equal(keys.rkeys, keys.rkeys + keys.nKeys, registered.rkeys);
}

// Earlier v5 embedded descriptors lack an MR ID. A matching key table must
// identify exactly one segment covering the entire descriptor, even when
// the closest covering MR is nested inside another registration.
inline bool flagcxP2pHasUniqueRemoteSegment(
    const std::vector<flagcxP2pRemoteRegion> &regions, uint64_t address,
    uint64_t size, const flagcxNetMrInfo &keys) {
  const auto *region = flagcxP2pFindRemoteRange(regions, address, size);
  if (!region)
    return false;
  const uint64_t end = address + size;
  bool matched = false;
  while (region->prefixEnd >= end) {
    if (region->baseAddr + region->size >= end &&
        flagcxP2pSameRemoteKeys(keys, region->info)) {
      if (matched)
        return false;
      matched = true;
    }
    if (region == regions.data())
      break;
    --region;
  }
  return matched;
}

#endif
