// Copyright (c) 2026 BAAI. All rights reserved.
#pragma once

#include "device_api/platform_traits.h"

// The elementwise ABI has a single scalar result. Both halves use the same
// warp base; this is bit packing, never a numerical conversion of the payload.
namespace flagcxPpuDetail {
using BulkOps = PlatformTraits<PpuPlatform>::Intrin;
using WarpOps = PlatformTraits<PpuPlatform>::CoopOps;
using WarpCoop = PlatformTraits<PpuPlatform>::CoopWarp;

template <bool Receive, int Word>
static FLAGCX_DEVICE_INLINE_FUNC int64_t loadPair(int64_t base) {
  Bulk16 v = BulkOps::bulkLoad<Receive>(reinterpret_cast<const void *>(base));
  return static_cast<int64_t>(uint64_t(v.words[Word]) |
                              (uint64_t(v.words[Word + 1]) << 32));
}

static FLAGCX_DEVICE_INLINE_FUNC Bulk16 packPair(uint64_t lo, uint64_t hi) {
  return Bulk16{
      {uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32)}};
}

struct alignas(BulkOps::bulkGranularity) WarpBulkBlock {
  uint32_t words[BulkOps::bulkGranularity / sizeof(uint32_t)];
};

template <bool Receive, bool Remote>
static FLAGCX_DEVICE_INLINE_FUNC int32_t warpCopy512(int64_t dst, int64_t src) {
  WarpOps::copy<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryGlobal, Receive,
                Remote>(WarpCoop{}, reinterpret_cast<WarpBulkBlock *>(dst),
                        reinterpret_cast<const WarpBulkBlock *>(src), 1);
  return 0;
}
} // namespace flagcxPpuDetail

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int64_t
flagcxPpuBulkLoadLo(int64_t base) {
  return flagcxPpuDetail::loadPair<false, 0>(base);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int64_t
flagcxPpuBulkLoadHi(int64_t base) {
  return flagcxPpuDetail::loadPair<false, 2>(base);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int64_t
flagcxPpuBulkLoadRecvLo(int64_t base) {
  return flagcxPpuDetail::loadPair<true, 0>(base);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int64_t
flagcxPpuBulkLoadRecvHi(int64_t base) {
  return flagcxPpuDetail::loadPair<true, 2>(base);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxPpuBulkStore(int64_t base, int64_t lo, int64_t hi) {
  flagcxPpuDetail::BulkOps::bulkStore(reinterpret_cast<void *>(base),
                                      flagcxPpuDetail::packPair(lo, hi));
  return 0;
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxPpuRemoteBulkStore(int64_t base, int64_t lo, int64_t hi) {
  flagcxPpuDetail::BulkOps::remoteBulkStore(reinterpret_cast<void *>(base),
                                            flagcxPpuDetail::packPair(lo, hi));
  return 0;
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxPpuWarpCopy(int64_t dst, int64_t src) {
  return flagcxPpuDetail::warpCopy512<false, false>(dst, src);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxPpuWarpCopyRecv(int64_t dst, int64_t src) {
  return flagcxPpuDetail::warpCopy512<true, false>(dst, src);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxPpuWarpCopyRemote(int64_t dst, int64_t src) {
  return flagcxPpuDetail::warpCopy512<false, true>(dst, src);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxPpuWarpCopyRecvRemote(int64_t dst, int64_t src) {
  return flagcxPpuDetail::warpCopy512<true, true>(dst, src);
}
