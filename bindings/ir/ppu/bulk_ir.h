// Copyright (c) 2026 BAAI. All rights reserved.
#pragma once

#include "device_api/comm_traits.h"

// Elementwise externs return one scalar. Each pair is a bitwise half of
// the lane's four striped words, not a numerical conversion.
namespace flagcxWarpDetail {
using Ops = DeviceAPI::CoopOps;
using Warp = DeviceAPI::CoopWarp;

using Aligned = Ops::AlignedWarp512;

template <bool Receive, int Word, class Layout = WarpStriped4x32>
static FLAGCX_DEVICE_INLINE_FUNC int64_t loadPair(int64_t base) {
  const auto v = Ops::load<Receive>(
      Warp{}, reinterpret_cast<const void *>(base), Layout{});
  return static_cast<int64_t>(uint64_t(v.words[Word]) |
                              (uint64_t(v.words[Word + 1]) << 32));
}

template <bool Remote, class Layout = WarpStriped4x32>
static FLAGCX_DEVICE_INLINE_FUNC int32_t store(int64_t base, uint64_t lo,
                                               uint64_t hi) {
  const Bulk16 value{
      {uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32)}};
  Ops::store<Remote>(Warp{}, reinterpret_cast<void *>(base), value, Layout{});
  return 0;
}

template <bool Receive, bool Remote>
static FLAGCX_DEVICE_INLINE_FUNC int32_t copy(int64_t dst, int64_t src) {
  Ops::copyBytes<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryGlobal, Receive,
                 Remote>(Warp{}, reinterpret_cast<void *>(dst),
                         reinterpret_cast<const void *>(src),
                         sizeof(Bulk16) * Warp{}.size());
  return 0;
}
} // namespace flagcxWarpDetail

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int64_t
flagcxCoopWarpAlignedLoadLo(int64_t base) {
  return flagcxWarpDetail::loadPair<false, 0, flagcxWarpDetail::Aligned>(base);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int64_t
flagcxCoopWarpAlignedLoadHi(int64_t base) {
  return flagcxWarpDetail::loadPair<false, 2, flagcxWarpDetail::Aligned>(base);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int64_t
flagcxCoopWarpAlignedLoadRecvLo(int64_t base) {
  return flagcxWarpDetail::loadPair<true, 0, flagcxWarpDetail::Aligned>(base);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int64_t
flagcxCoopWarpAlignedLoadRecvHi(int64_t base) {
  return flagcxWarpDetail::loadPair<true, 2, flagcxWarpDetail::Aligned>(base);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxCoopWarpAlignedStore(int64_t base, int64_t lo, int64_t hi) {
  return flagcxWarpDetail::store<false, flagcxWarpDetail::Aligned>(base, lo,
                                                                   hi);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxCoopWarpAlignedStoreRemote(int64_t base, int64_t lo, int64_t hi) {
  return flagcxWarpDetail::store<true, flagcxWarpDetail::Aligned>(base, lo, hi);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxCoopWarpAlignedCopyRecv(int64_t dst, int64_t src) {
  DeviceAPI::CoopOps::copy<true, false>(
      DeviceAPI::CoopWarp{}, reinterpret_cast<void *>(dst),
      reinterpret_cast<const void *>(src), flagcxWarpDetail::Aligned{});
  return 0;
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxCoopWarpAlignedCopyRemote(int64_t dst, int64_t src) {
  DeviceAPI::CoopOps::copy<false, true>(
      DeviceAPI::CoopWarp{}, reinterpret_cast<void *>(dst),
      reinterpret_cast<const void *>(src), flagcxWarpDetail::Aligned{});
  return 0;
}

FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int64_t
flagcxCoopWarpLoadLo(int64_t base) {
  return flagcxWarpDetail::loadPair<false, 0>(base);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int64_t
flagcxCoopWarpLoadHi(int64_t base) {
  return flagcxWarpDetail::loadPair<false, 2>(base);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int64_t
flagcxCoopWarpLoadRecvLo(int64_t base) {
  return flagcxWarpDetail::loadPair<true, 0>(base);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int64_t
flagcxCoopWarpLoadRecvHi(int64_t base) {
  return flagcxWarpDetail::loadPair<true, 2>(base);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxCoopWarpStore(int64_t base, int64_t lo, int64_t hi) {
  return flagcxWarpDetail::store<false>(base, lo, hi);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxCoopWarpStoreRemote(int64_t base, int64_t lo, int64_t hi) {
  return flagcxWarpDetail::store<true>(base, lo, hi);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxCoopWarpCopy(int64_t dst, int64_t src) {
  return flagcxWarpDetail::copy<false, false>(dst, src);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxCoopWarpCopyRecv(int64_t dst, int64_t src) {
  return flagcxWarpDetail::copy<true, false>(dst, src);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxCoopWarpCopyRemote(int64_t dst, int64_t src) {
  return flagcxWarpDetail::copy<false, true>(dst, src);
}
FLAGCX_IR_EXTERN_C FLAGCX_DEVICE_INLINE_FUNC int32_t
flagcxCoopWarpCopyRecvRemote(int64_t dst, int64_t src) {
  return flagcxWarpDetail::copy<true, true>(dst, src);
}
