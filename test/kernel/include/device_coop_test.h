/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 * CUDA and PPU K2: check every caller, including the erased and GIN paths.
 ************************************************************************/
#ifndef FLAGCX_TEST_DEVICE_COOP_H_
#define FLAGCX_TEST_DEVICE_COOP_H_

// Verify one synchronization at a time. Use the last physical member of
// the group as the producer, including lane 31 for the sparse masks below.
template <typename Group>
static FLAGCX_DEVICE_INLINE_DECORATOR bool
checkCoopSync(Group &group, volatile int *values, int peer, int phase) {
  const int tid = FLAGCX_THREAD_IDX_X;
  values[tid] = phase * 256 + tid;
  group.sync();
  const bool ok = values[peer] == phase * 256 + peer;
  group.sync();
  return ok;
}

#if defined(FLAGCX_COMM_TRAITS_CCL)
template <typename Group>
static FLAGCX_DEVICE_INLINE_DECORATOR bool
checkNativeCoop(Group &group, int rank, int size, volatile int *values,
                int peer, int phase) {
#if defined(USE_PPU_ADAPTOR)
  auto &&native = DeviceAPI::toPccl(group._base);
#else
  auto &&native = DeviceAPI::toNccl(group._base);
#endif
  bool ok = native.thread_rank() == rank && native.size() == size;
  ok &= checkCoopSync(native, values, peer, phase);
  return ok;
}
#endif

template <typename Group>
static FLAGCX_DEVICE_INLINE_DECORATOR bool
checkCoop(Group group, int rank, int size, volatile int *values, int peer) {
  flagcxCoopAny any(group);
  bool ok = group.threadRank() == rank && group.size() == size &&
            any.threadRank() == rank && any.size() == size;
  // Every participant must enter even after a lane-local failure.
  ok &= checkCoopSync(group, values, peer, 1);
  ok &= checkCoopSync(any, values, peer, 2);
#if defined(FLAGCX_COMM_TRAITS_CCL)
  ok &= checkNativeCoop(group, rank, size, values, peer, 3);
  ok &= checkNativeCoop(any, rank, size, values, peer, 4);
#endif
  return ok;
}

FLAGCX_GLOBAL_DECORATOR void __launch_bounds__(256)
    flagcxIntraTestCoopGroupsKernel(int *results) {
  FLAGCX_SHARED_DECORATOR int values[256];
  FLAGCX_SHARED_DECORATOR int passed[5];
  const int tid = FLAGCX_THREAD_IDX_X;
  const int lane = tid % 32;
  if (tid < 5)
    passed[tid] = 1;
  flagcxCoopBlock block;
  block.sync();
  if (!checkCoop(block, tid, 256, values, 255))
    atomicExch(&passed[0], 0);

  flagcxCoopWarp warp;
  const int last = tid - lane + 31;
  bool ok = checkCoop(warp, lane, 32, values, last);
  if (!ok)
    atomicExch(&passed[1], 0);
  if (!checkCoop(flagcxCoopThread{}, 0, 1, values, tid))
    atomicExch(&passed[2], 0);
  flagcxCoopTile<8> tile;
  ok = checkCoop(tile, lane % 8, 8, values, tid | 7);
  if (!ok || tile.laneMask() != (0xffu << (lane & ~7)))
    atomicExch(&passed[3], 0);

  // Distinct non-overlapping spans have distinct named barriers.
  const int span = tid / 64;
  ok = checkCoop(flagcxCoopTileSpan(2 * span, 2, span), tid % 64, 64, values,
                 tid | 63);
  ok &= checkCoop(flagcxCoopLanes{}, lane, 32, values, last);
  const unsigned mask = (span & 1) ? 0x80000029u : 0x80000015u;
  if (mask & (1u << lane)) {
    flagcxCoopLanes lanes(mask);
    ok &= checkCoop(lanes, DeviceAPI::Intrin::popc(mask & ((1u << lane) - 1)),
                    4, values, last);
    ok &= lanes.laneMask() == mask;
  }
  if (!ok)
    atomicExch(&passed[4], 0);
  block.sync();
  if (tid < 5)
    results[5 * FLAGCX_BLOCK_IDX_X + tid] = passed[tid];
}

#endif
