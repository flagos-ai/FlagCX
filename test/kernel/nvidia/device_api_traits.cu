/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Single-GPU PlatformTraits and unified IR copy test. Uses the default backend;
 * no communicator, network provider, or NIC mapping is used here.
 ************************************************************************/
#include "device_api/flagcx_device_internal.h"
#include "flagcx_device_wrapper_impl.h"

#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <string>
#include <type_traits>

using NvidiaTraits = PlatformTraits<NvidiaPlatform>;
using Ops = DeviceAPI::CoopOps;
static_assert(FLAGCX_DEVICE_IR_ABI_VERSION == 2, "Device IR ABI version");
static_assert(flagcxDeviceMemoryOrderWeak == 0 &&
                  flagcxDeviceMemoryOrderRelaxed == 1,
              "Device memory order values");
static_assert(flagcxDeviceMemoryLocal == 0, "Device Local space value");
static_assert(
    std::is_same<DeviceAPI, CommTraits<DefaultBackend<NvidiaPlatform>>>::value,
    "this test must use the NVIDIA default backend");
static_assert(std::is_same<Ops, NvidiaTraits::CoopOps>::value, "CoopOps alias");
static_assert(std::is_same<DeviceAPI::Clock, NvidiaTraits::Clock>::value,
              "Clock alias");

static_assert(FLAGCX_COOP_THREAD == 0 && FLAGCX_COOP_WARP == 1 &&
                  FLAGCX_COOP_BLOCK == 2 && FLAGCX_COOP_TILE_SPAN == 3 &&
                  FLAGCX_COOP_LANES == 4,
              "Coop kind ABI");
static_assert(std::is_same<flagcxLaneMask_t, uint64_t>::value &&
                  DeviceAPI::Intrin::simtWidth == 32,
              "Coop mask ABI");

template <class Public, class Platform>
constexpr bool coopLayout(size_t bytes, size_t alignment) {
  return std::is_same<decltype(Public::_base), Platform>::value &&
         sizeof(Platform) == bytes && alignof(Platform) == alignment &&
         sizeof(Public) == bytes && alignof(Public) == alignment;
}
static_assert(
    coopLayout<flagcxCoopThread, NvidiaTraits::CoopThread>(1, 1) &&
        coopLayout<flagcxCoopTile<8>, NvidiaTraits::CoopTile<8>>(1, 1) &&
        coopLayout<flagcxCoopTile<16>, NvidiaTraits::CoopTile<16>>(1, 1) &&
        coopLayout<flagcxCoopWarp, NvidiaTraits::CoopWarp>(1, 1) &&
        coopLayout<flagcxCoopBlock, NvidiaTraits::CoopBlock>(1, 1) &&
        coopLayout<flagcxCoopTileSpan, NvidiaTraits::CoopTileSpan>(4, 4) &&
        coopLayout<flagcxCoopLanes, NvidiaTraits::CoopLanes>(8, 8) &&
        coopLayout<flagcxCoopAny, NvidiaTraits::CoopAny>(24, 8),
    "Default Coop layout or alias changed");

// Compile every NVIDIA default Net dispatch entry and the Inter Barrier
// path without requiring an NIC in this single-GPU test executable.
FLAGCX_GLOBAL_DECORATOR void
compileDefaultNetProvider(DeviceAPI::Comm comm, DeviceAPI::Window window) {
  DeviceAPI::Net net(comm, 0);
  DeviceAPI::Net threadNet(comm, 0, flagcxDevNetResourceSharingThread);
  DeviceAPI::Net blockNet(comm, 0, flagcxDevNetResourceSharingBlock);
  (void)threadNet.getResourceSharingMode();
  (void)blockNet.getResourceSharingMode();
  (void)net.isValid();
  DeviceAPI::Team team{1, 0, 1};
  NvidiaTraits::CoopThread thread;
  DeviceAPI::DescriptorSmem descriptor;
  net.put(team, 0, window, 0, window, 0, 0, flagcxDevNet_None{},
          flagcxDevNet_None{}, thread, descriptor, flagcxDeviceScopeThread,
          flagcxDeviceScopeDevice);
  net.get(team, 0, window, 0, window, 0, 0, thread);
  net.putValue(team, 0, window, 0, uint64_t{1}, flagcxDevNet_None{}, thread,
               descriptor, flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
  net.signal(team, 0, flagcxDevNet_SignalInc{(flagcxDevSignal_t)0}, thread,
             descriptor, flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
  net.flush(thread, flagcxDeviceMemoryOrderAcquire);
  net.waitSignal(thread, (flagcxDevSignal_t)0, 1, DeviceAPI::completionBits,
                 flagcxDeviceMemoryOrderAcquire);
  net.readSignal((flagcxDevSignal_t)0, DeviceAPI::completionBits,
                 flagcxDeviceMemoryOrderAcquire);
  net.resetSignal((flagcxDevSignal_t)0);
  net.waitCounter(thread, (flagcxDevCounter_t)0, 1,
                  DeviceAPI::defaultCounterBits,
                  flagcxDeviceMemoryOrderAcquire);
  net.readCounter((flagcxDevCounter_t)0, DeviceAPI::defaultCounterBits,
                  flagcxDeviceMemoryOrderAcquire);
  net.resetCounter((flagcxDevCounter_t)0);
  DeviceAPI::Barrier<flagcxTeamTagInter, NvidiaTraits::CoopBlock> barrier(
      NvidiaTraits::CoopBlock{}, net, comm, team, 0, 1);
  barrier.sync();
}

struct Sum {
  FLAGCX_DEVICE_DECORATOR uint32_t operator()(uint32_t a, uint32_t b) const {
    return a + b;
  }
};

struct Maximum {
  FLAGCX_DEVICE_DECORATOR uint32_t operator()(uint32_t a, uint32_t b) const {
    return a > b ? a : b;
  }
};

// Order matters: a left fold of {1, 3, 6} yields 136.
struct OrderedReduce {
  FLAGCX_DEVICE_DECORATOR uint32_t operator()(uint32_t a, uint32_t b) const {
    return a * 10 + b;
  }
};

// External groups exercise mask selection without depending on internal traits.
struct NoMask {
  FLAGCX_DEVICE_INLINE_DECORATOR int size() const { return 3; }
};
struct CurrentMask : NoMask {
  FLAGCX_DEVICE_INLINE_DECORATOR flagcxLaneMask_t laneMask() const {
    return 0x25;
  }
};
#ifdef COMPILE_KERNEL
// Regression only: a base type cannot guarantee the layout of another group.
struct SparseWarp : flagcxCoopWarp {
  FLAGCX_DEVICE_INLINE_DECORATOR int size() const { return 3; }
  FLAGCX_DEVICE_INLINE_DECORATOR flagcxLaneMask_t laneMask() const {
    return 0x25;
  }
};
static_assert(PlatformTileWidth<flagcxCoopWarp>::value == 32 &&
                  PlatformTileWidth<SparseWarp>::value == 0,
              "Only an exact Warp may use the full-warp mask");
#endif
struct LegacyMask : NoMask {
  FLAGCX_DEVICE_INLINE_DECORATOR flagcxLaneMask_t getLmask() const {
    return 0x25;
  }
};
struct BothMasks : CurrentMask {
  bool *usedLegacy;
  int *reads;
  FLAGCX_DEVICE_INLINE_DECORATOR flagcxLaneMask_t laneMask() const {
    ++*reads;
    return CurrentMask::laneMask();
  }
  FLAGCX_DEVICE_INLINE_DECORATOR flagcxLaneMask_t getLmask() const {
    *usedLegacy = true;
    return 0x25;
  }
};

template <int N>
FLAGCX_DEVICE_INLINE_DECORATOR bool checkTileOps(uint32_t lane) {
  NvidiaTraits::CoopTile<N> tile;
  const uint32_t first = lane / N * N, last = first + N - 1;
  const int root = N <= 2 ? N - 1 : (N == 32 ? 3 : 2);
  const flagcxLaneMask_t mask = ((flagcxLaneMask_t{1} << N) - 1) << first;
  bool ok = tile.threadRank() == int(lane - first) && tile.size() == N &&
            tile.laneMask() == mask;
  // Keep collectives out of short-circuit expressions even on failure.
  ok &= Ops::broadcast(tile, lane, 0) == first;
  ok &= Ops::broadcast(tile, lane, N - 1) == last;
  ok &= Ops::broadcast<decltype(tile)>(tile, lane, root) == first + root;
#ifdef COMPILE_KERNEL
  ok &= Ops::broadcast(flagcxCoopTile<N>{}, lane, root) == first + root;
#endif
  ok &= Ops::reduce(tile, lane, Sum{}) == N * (first + last) / 2;
  ok &= Ops::reduce(tile, lane, Maximum{}) == last;
  return ok;
}

// The caller selects members independently of the group's reported rank.
FLAGCX_DEVICE_INLINE_DECORATOR bool
checkSparseOps(NvidiaTraits::CoopLanes lanes, uint32_t lane, int last) {
  const int count = last == 5 ? 3 : 2;
  const int rank = lane == 0 ? 0 : (lane == 2 ? 1 : count - 1);
  NvidiaTraits::CoopAny any(lanes);
  bool ok = lanes.threadRank() == rank && lanes.size() == count &&
            any.threadRank() == rank && any.size() == count;
#ifndef FLAGCX_DEVICE_API_DEPRECATION_WARNINGS
  ok &= lanes.getLmask() == lanes.laneMask();
#ifdef COMPILE_KERNEL
  ok &= flagcxCoopLanes(lanes.laneMask()).getLmask() == lanes.laneMask();
#endif
#endif
  ok &= Ops::broadcast(lanes, lane, 0) == 0;
  ok &= Ops::broadcast(lanes, lane, count - 1) == uint32_t(last);
  ok &= Ops::reduce(lanes, lane + 1u, Sum{}) == (last == 5 ? 10u : 33u);
  ok &= Ops::reduce(lanes, lane, Maximum{}) == uint32_t(last);
  const uint64_t wide = (uint64_t(threadIdx.x + 1) << 32) | lane;
  const uint64_t source = (threadIdx.x / 32) * 32 + last;
  ok &= Ops::broadcast(lanes, wide, count - 1) == (((source + 1) << 32) | last);
  if (last == 5) {
    ok &= Ops::broadcast(lanes, lane, 1) == 2;
    ok &=
        Ops::reduce<decltype(lanes)>(lanes, lane + 1u, OrderedReduce{}) == 136u;
#ifdef COMPILE_KERNEL
    ok &=
        Ops::reduce(flagcxCoopLanes(0x25), lane + 1u, OrderedReduce{}) == 136u;
    ok &= Ops::broadcast(SparseWarp{}, lane, 1) == 2;
    ok &= Ops::broadcast<SparseWarp>(SparseWarp{}, lane, 2) == 5;
    ok &= Ops::reduce(SparseWarp{}, lane + 1u, OrderedReduce{}) == 136u;
#endif
    bool usedLegacy = false;
    int reads = 0;
    BothMasks both;
    both.usedLegacy = &usedLegacy;
    both.reads = &reads;
    ok &= Ops::broadcast(CurrentMask{}, lane, 1) == 2;
    ok &= Ops::broadcast(LegacyMask{}, lane, 1) == 2;
    ok &= Ops::broadcast(both, lane, 1) == 2;
    ok &= reads == 1;
    reads = 0;
    ok &= Ops::reduce(CurrentMask{}, lane + 1u, Sum{}) == 10u;
    ok &= Ops::reduce(LegacyMask{}, lane + 1u, Sum{}) == 10u;
    ok &= Ops::reduce(both, lane + 1u, Sum{}) == 10u;
    ok &= !usedLegacy && reads == 1;
#ifdef FLAGCX_USE_XPU_NETIO
    ok &= flagcxXpuNetioNvidiaPlatform::warpBroadcast(lane, 5, 0x25) == 5;
    ok &= flagcxXpuNetioNvidiaPlatform::warpMax(lane, 0x25) == 5;
#endif
  }
  return ok;
}

// Test-side preflight. Only complete groups may enter a collective. The
// production width check alone accepts empty masks and missing members.
FLAGCX_DEVICE_INLINE_DECORATOR bool canParticipate(flagcxLaneMask_t declared,
                                                   flagcxLaneMask_t present,
                                                   int caller) {
  return declared == present && (declared & (flagcxLaneMask_t{1} << caller));
}

FLAGCX_DEVICE_INLINE_DECORATOR bool checkParticipation(int lane) {
  NvidiaTraits::CoopLanes empty(0), sparse(0x25);
  NvidiaTraits::CoopTile<8> tile;
  const uint32_t partialTile = 0x7fu << (lane / 8 * 8);
  const auto mask = sparse.laneMask();
  const int partialBlock = int(blockDim.x) - 1;
  return NvidiaTraits::CoopBlock{}.size() > partialBlock && empty.size() == 0 &&
         !canParticipate(empty.laneMask(), 0, lane) &&
         canParticipate(mask, 0x25, 2) && !canParticipate(mask, 0x25, 1) &&
         !canParticipate(mask, 0x05, 2) && !canParticipate(mask, 0x27, 0) &&
         !canParticipate(tile.laneMask(), partialTile, lane) &&
         !canParticipate(NvidiaTraits::CoopWarp{}.laneMask(), 0x7fffffffu,
                         lane);
}

enum class RejectGroup {
  Mask,
  RootLow,
  RootHigh,
  Block,
  Span,
  Any,
  External,
  GdaMissing,
  GdaLow,
  GdaHigh
};

template <class Group>
FLAGCX_DEVICE_INLINE_DECORATOR uint32_t unsupportedExchange(Group group,
                                                            bool reduce) {
  return reduce ? Ops::reduce(group, 1u, Sum{}) : Ops::broadcast(group, 1u, 0);
}

// All 32 lanes participate. The successful launch checks the same kernel
// before each isolated trap, so setup or launch errors cannot pass a case.
FLAGCX_GLOBAL_DECORATOR void rejectCoop(RejectGroup test, bool reduce,
                                        bool control, uint32_t *output) {
  const uint32_t lane = threadIdx.x;
  NvidiaTraits::CoopWarp warp;
  uint32_t value = 0;
  if (control) {
    value =
        reduce ? Ops::reduce(warp, lane, Sum{}) : Ops::broadcast(warp, lane, 5);
  } else {
    switch (test) {
      case RejectGroup::Mask:
        value = uint32_t(
            NvidiaTraits::CoopLanes((uint64_t{1} << 32) | 0x25).laneMask());
        break;
      case RejectGroup::RootLow:
      case RejectGroup::RootHigh:
        value = Ops::broadcast(warp, lane,
                               test == RejectGroup::RootLow ? -1 : warp.size());
        break;
      case RejectGroup::Block:
        value = unsupportedExchange(NvidiaTraits::CoopBlock{}, reduce);
        break;
      case RejectGroup::Span:
        value =
            unsupportedExchange(NvidiaTraits::CoopTileSpan{0, 1, 0}, reduce);
        break;
      case RejectGroup::Any:
        value = unsupportedExchange(NvidiaTraits::CoopAny{warp}, reduce);
        break;
      case RejectGroup::External:
        value = unsupportedExchange(NoMask{}, reduce);
        break;
      case RejectGroup::GdaMissing:
      case RejectGroup::GdaLow:
      case RejectGroup::GdaHigh:
#ifdef FLAGCX_USE_XPU_NETIO
        if (0x25u & (1u << lane)) {
          const int src = test == RejectGroup::GdaMissing
                              ? 1
                              : (test == RejectGroup::GdaLow ? -1 : 32);
          value = flagcxXpuNetioNvidiaPlatform::warpBroadcast(lane, src, 0x25);
        }
#endif
        break;
    }
  }
  output[lane] = value;
}

FLAGCX_GLOBAL_DECORATOR void checkSpan(uint32_t *results) {
  FLAGCX_SHARED_DECORATOR uint32_t values[128];
  const int tid = threadIdx.x;
  NvidiaTraits::CoopBlock block;
  NvidiaTraits::CoopAny all(block);
  values[tid] = tid;
  all.sync();
  bool ok = all.size() == 128 && all.threadRank() == tid &&
            values[tid ^ 64] == uint32_t(tid ^ 64);
  block.sync();
  if (tid >= 32 && tid < 96) {
    NvidiaTraits::CoopTileSpan span(1, 2, 3);
    NvidiaTraits::CoopAny any(span);
    ok &= any.threadRank() == tid - 32 && any.size() == 64;
    const int peer = tid < 64 ? tid + 32 : tid - 32;
    for (unsigned round = 1; round <= 2; ++round) {
      values[tid] = 128 * round + tid;
      any.sync();
      ok &= values[peer] == 128 * round + peer;
      span.sync();
    }
  }
  if (!ok)
    results[tid] |= 8192u;
}

FLAGCX_GLOBAL_DECORATOR void
testTraits(uint32_t *src, uint32_t *dst, uint32_t *dstWarp, uint32_t *dstThread,
           uint32_t *dstSingle, uint32_t *dstBytes, uint32_t *results,
           uint32_t *atomicWord, uint64_t *elapsed) {
  const int lane = NvidiaTraits::Intrin::lane();
  NvidiaTraits::CoopBlock block;
  NvidiaTraits::CoopWarp warp;
  NvidiaTraits::CoopThread thread;
  NvidiaTraits::CoopTile<8> tile;
  NvidiaTraits::CoopTileSpan span(0, 1, 0);

  if (block.threadRank() != lane || block.size() != 32 ||
      warp.threadRank() != lane || warp.size() != 32 ||
      tile.threadRank() != lane % 8 || tile.size() != 8 ||
      tile.laneMask() != (flagcxLaneMask_t{0xff} << (lane & ~7)) ||
      thread.size() != 1 || span.threadRank() != lane || span.size() != 32)
    results[lane] |= 1u;

  const flagcxLaneMask_t expectedLower = (flagcxLaneMask_t{1} << lane) - 1;
  if (NvidiaTraits::Intrin::lanemaskLt() != expectedLower ||
      NvidiaTraits::Intrin::activemask() != NvidiaTraits::Intrin::fullMask() ||
      NvidiaTraits::Intrin::popc(NvidiaTraits::Intrin::fullMask()) != 32)
    results[lane] |= 2u;
  NvidiaTraits::Intrin::validateMask(NvidiaTraits::Intrin::fullMask());
  NvidiaTraits::Intrin::syncwarp();
  NvidiaTraits::Intrin::namedBarrierSync(1, 32);
  NvidiaTraits::Intrin::spinBackoff(1);
  NvidiaTraits::Intrin::threadfenceDevice();
  NvidiaTraits::Intrin::threadfenceSystem();

  warp.sync();
  tile.sync();
  span.sync();
  block.sync();
  NvidiaTraits::CoopAny any(warp);
  NvidiaTraits::CoopAny defaultAny;
  if (any.threadRank() != lane || any.size() != 32)
    results[lane] |= 4u;
  any.sync();
  if (defaultAny.threadRank() != 0 || defaultAny.size() != 1)
    results[lane] |= 4u;
  defaultAny.sync();

  const uint32_t bcast = Ops::broadcast(warp, uint32_t(lane + 1), 3);
  const uint32_t sum = Ops::reduce(warp, uint32_t(lane + 1), Sum{});
  bool ok = bcast == 4 && sum == 528;
  ok &= checkParticipation(lane);
  ok &= checkTileOps<1>(lane);
  ok &= checkTileOps<2>(lane);
  ok &= checkTileOps<4>(lane);
  ok &= checkTileOps<8>(lane);
  ok &= checkTileOps<16>(lane);
  ok &= checkTileOps<32>(lane);
  if (!ok)
    results[lane] |= 8u;

  FLAGCX_SHARED_DECORATOR uint32_t values[32];
  const uint32_t masks[] = {0xffffu, 0x25u, 0x80000001u};
  for (unsigned i = 0; i < 3; ++i) {
    const uint32_t mask = masks[i];
    NvidiaTraits::CoopLanes lanes(mask);
    const auto declared = lanes.laneMask();
    if (declared != mask)
      results[lane] |= 16u;
    if (canParticipate(declared, mask, lane)) {
      NvidiaTraits::CoopAny erased(lanes);
      const int last = i == 0 ? 15 : (i == 1 ? 5 : 31);
      values[lane] = 32 * i + lane;
      erased.sync();
      bool valid = values[last] == 32 * i + last &&
                   flagcxCoopGetLaneMask(flagcxCoopLanes(mask)) == mask;
      lanes.sync();
      if (i == 0) {
        valid &= lanes.threadRank() == lane && lanes.size() == 16;
        valid &= Ops::broadcast(lanes, uint32_t(lane), 5) == 5u;
        valid &= Ops::reduce(lanes, uint32_t(lane + 1), Sum{}) == 136u;
      } else {
        valid &= checkSparseOps(lanes, lane, last);
      }
      if (!valid)
        results[lane] |= 16u;
    }
    warp.sync();
  }

  Ops::copy<uint32_t, Vector4, Vector4, flagcxDeviceMemoryGlobal,
            flagcxDeviceMemoryGlobal>(block, dst, src, 67u);
  Ops::copy(warp, dstWarp, src, 67u);
  Ops::copyBytes(warp, dstBytes, src, 67u * sizeof(uint32_t));
  if (lane == 0) {
    Ops::copy(thread, dstThread, src, 67u);
    NvidiaTraits::Intrin::copyBytes(dstSingle, src, 67u * sizeof(uint32_t));
  }
  block.sync();
  if (lane < 32 &&
      (dst[lane] != src[lane] || dstWarp[lane] != src[lane] ||
       dstThread[lane] != src[lane] || dstSingle[lane] != src[lane] ||
       dstBytes[lane] != src[lane]))
    results[lane] |= 32u;

  uint32_t localCopy = src[lane];
  Ops::copy<uint32_t, Scalar, Scalar, flagcxDeviceMemoryLocal,
            flagcxDeviceMemoryGlobal>(thread, &dstThread[lane], &localCopy, 1u);
  if (dstThread[lane] != src[lane])
    results[lane] |= 64u;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  FLAGCX_SHARED_DECORATOR uint32_t scratch[32];
  scratch[lane] = uint32_t(lane);
  block.sync();
  const uint32_t local =
      Ops::load<uint32_t, Scalar, flagcxDeviceMemoryScratchpad,
                flagcxDeviceMemoryOrderRelaxed, flagcxDeviceScopeBlock>(
          thread, &scratch[lane]);
  Ops::store<uint32_t, Scalar, flagcxDeviceMemoryScratchpad,
             flagcxDeviceMemoryOrderRelaxed, flagcxDeviceScopeBlock>(
      thread, &scratch[lane], local + 1);
  Ops::store<uint32_t, Scalar, flagcxDeviceMemoryScratchpad,
             flagcxDeviceMemoryOrderRelease, flagcxDeviceScopeBlock>(
      thread, &scratch[lane], local + 1);
  const uint32_t sharedAcquire =
      Ops::load<uint32_t, Scalar, flagcxDeviceMemoryScratchpad,
                flagcxDeviceMemoryOrderAcquire, flagcxDeviceScopeBlock>(
          thread, &scratch[lane]);
  if (scratch[lane] != uint32_t(lane + 1) ||
      sharedAcquire != uint32_t(lane + 1))
    results[lane] |= 64u;
#endif
  uint32_t privateValue = uint32_t(lane);
  Ops::store<uint32_t, Scalar, flagcxDeviceMemoryLocal,
             flagcxDeviceMemoryOrderWeak, flagcxDeviceScopeThread>(
      thread, &privateValue, uint32_t(lane + 2));
  const uint32_t privateRead =
      Ops::load<uint32_t, Scalar, flagcxDeviceMemoryLocal,
                flagcxDeviceMemoryOrderWeak, flagcxDeviceScopeThread>(
          thread, &privateValue);
  if (privateRead != uint32_t(lane + 2))
    results[lane] |= 64u;

  if (lane == 0) {
    const uint64_t start = DeviceAPI::Clock::now();
    NvidiaTraits::Intrin::spinBackoff(100);
    const uint64_t end = DeviceAPI::Clock::now();
    *elapsed = DeviceAPI::Clock::elapsedNs(start, end);

    if (NvidiaTraits::Intrin::byteSwap<uint32_t>(0x12345678u) != 0x78563412u ||
        NvidiaTraits::Intrin::byteSwap<uint64_t>(0x0102030405060708ull) !=
            0x0807060504030201ull ||
        NvidiaTraits::Intrin::funnelShiftRight<uint32_t>(
            0x12345678u, 0xabcdef01u, 4) != 0x11234567u ||
        NvidiaTraits::Intrin::funnelShiftRight<uint64_t,
                                               flagcxDeviceFunnelShiftClamp>(
            0x1122334455667788ull, 0x99aabbccddeeff00ull, 64) !=
            0x99aabbccddeeff00ull)
      results[0] |= 128u;

    const uint32_t immutable =
        Ops::load<uint32_t, Scalar, flagcxDeviceMemoryGlobal,
                  flagcxDeviceMemoryOrderWeak, flagcxDeviceScopeSystem,
                  flagcxDeviceMemoryAccessKindNormal,
                  flagcxDeviceLoadIntentImmutable>(thread, src);
    const uint32_t vectorBytes =
        Ops::load<uint32_t, Vector4, flagcxDeviceMemoryGlobal>(thread, src);
    if (immutable != src[0] || vectorBytes != src[0])
      results[0] |= 256u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && CUDART_VERSION >= 11040
    const uint32_t noAllocate =
        Ops::load<uint32_t, Scalar, flagcxDeviceMemoryGlobal,
                  flagcxDeviceMemoryOrderRelaxed, flagcxDeviceScopeSystem,
                  flagcxDeviceMemoryAccessKindNormal,
                  flagcxDeviceLoadIntentOrdinary,
                  flagcxDeviceCacheHintNoAllocate>(thread, src);
    if (noAllocate != src[0])
      results[0] |= 256u;
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    Ops::store<uint32_t, Scalar, flagcxDeviceMemoryGlobal,
               flagcxDeviceMemoryOrderRelaxed>(thread, atomicWord, uint32_t{1});
    if (Ops::load<uint32_t, Scalar, flagcxDeviceMemoryGlobal,
                  flagcxDeviceMemoryOrderAcquire>(thread, atomicWord) != 1u)
      results[0] |= 512u;
#else
    *atomicWord = 1u;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && CUDART_VERSION >= 11040
    Ops::store<uint32_t, Scalar, flagcxDeviceMemoryGlobal,
               flagcxDeviceMemoryOrderRelease, flagcxDeviceScopeSystem,
               flagcxDeviceMemoryAccessKindNormal,
               flagcxDeviceCacheHintNoAllocate>(thread, atomicWord,
                                                uint32_t{1});
    if (Ops::load<uint32_t, Scalar, flagcxDeviceMemoryGlobal,
                  flagcxDeviceMemoryOrderAcquire>(thread, atomicWord) != 1u)
      results[0] |= 512u;
#endif
    if (DeviceAPI::Atomic::fetchAdd(atomicWord, uint32_t{2},
                                    flagcxDeviceMemoryOrderAcqRel) != 1u ||
        DeviceAPI::Atomic::fetchSub(atomicWord, uint32_t{1},
                                    flagcxDeviceMemoryOrderAcqRel) != 3u ||
        DeviceAPI::Atomic::fetchOr(atomicWord, uint32_t{4},
                                   flagcxDeviceMemoryOrderAcqRel) != 2u ||
        DeviceAPI::Atomic::fetchAnd(atomicWord, uint32_t{3},
                                    flagcxDeviceMemoryOrderAcqRel) != 6u ||
        DeviceAPI::Atomic::exchange(atomicWord, uint32_t{5},
                                    flagcxDeviceMemoryOrderAcqRel) != 2u)
      results[0] |= 1024u;
    uint32_t expected = 5;
    if (!DeviceAPI::Atomic::compareExchange(atomicWord, expected, uint32_t{7},
                                            flagcxDeviceMemoryOrderAcqRel) ||
        DeviceAPI::Atomic::fetchMax(atomicWord, uint32_t{9},
                                    flagcxDeviceMemoryOrderAcqRel) != 7u ||
        DeviceAPI::Atomic::fetchMax(atomicWord, uint32_t{8},
                                    flagcxDeviceMemoryOrderAcquire) != 9u ||
        DeviceAPI::Atomic::load(atomicWord, flagcxDeviceMemoryOrderAcquire) !=
            9u)
      results[0] |= 2048u;
    Ops::store<uint32_t, Scalar, flagcxDeviceMemoryGlobal,
               flagcxDeviceMemoryOrderSeqCst>(thread, atomicWord, uint32_t{9});
    if (Ops::load<uint32_t, Scalar, flagcxDeviceMemoryGlobal,
                  flagcxDeviceMemoryOrderSeqCst>(thread, atomicWord) != 9u)
      results[0] |= 4096u;
    (void)DeviceAPI::Atomic::toNativeOrder(flagcxDeviceMemoryOrderAcquire);
    (void)DeviceAPI::Atomic::toNativeScope(flagcxDeviceScopeSystem);
    Ops::fence(thread, flagcxDeviceMemoryOrderRelease, flagcxDeviceScopeSystem);
  }
}

enum CopyTestStatus { CopyFailed = -1, CopySkipped = 0, CopyPassed = 1 };

FLAGCX_GLOBAL_DECORATOR void reportCompiledArch(int *arch) {
#ifdef __CUDA_ARCH__
  *arch = __CUDA_ARCH__;
#endif
}

static bool checkCopyStatus(const char *direction, int status, int arch,
                            int required, int minToolkit = 0) {
  if (CUDART_VERSION < minToolkit && status == CopySkipped) {
    std::printf("SKIP %s: CUDA %d requires %d\n", direction, CUDART_VERSION,
                minToolkit);
    return true;
  }
  if (status == CopySkipped && arch < required) {
    std::printf("SKIP %s: compiled arch %d requires %d\n", direction, arch,
                required);
    return true;
  }
  if (status != CopyPassed || arch < required || CUDART_VERSION < minToolkit) {
    std::fprintf(stderr, "FAIL %s: status %d compiled arch %d requires %d\n",
                 direction, status, arch, required);
    return false;
  }
  std::printf("PASS %s (compiled arch %d)\n", direction, arch);
  return true;
}

FLAGCX_GLOBAL_DECORATOR void testBulkCopy(uint32_t *dst, int *ran) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
  alignas(16) FLAGCX_SHARED_DECORATOR uint32_t scratch[64];
  const int lane = threadIdx.x;
  scratch[lane] = uint32_t(lane + 1001);
  scratch[lane + 32] = uint32_t(lane + 1033);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  NvidiaTraits::CoopBlock block;
  block.sync();
  if (lane == 0) {
    // Two requests share one committed group; a zero-byte request is a no-op.
    NvidiaTraits::Intrin::copyBytesAsync<flagcxDeviceMemoryScratchpad,
                                         flagcxDeviceMemoryGlobal>(
        static_cast<uint32_t *>(nullptr), static_cast<uint32_t *>(nullptr), 0);
    NvidiaTraits::Intrin::copyBytesAsync<flagcxDeviceMemoryScratchpad,
                                         flagcxDeviceMemoryGlobal>(dst, scratch,
                                                                   64);
    NvidiaTraits::Intrin::copyBytesAsync<flagcxDeviceMemoryScratchpad,
                                         flagcxDeviceMemoryGlobal>(
        dst + 16, scratch + 16, sizeof(scratch) - 64);
    NvidiaTraits::Intrin::commitAsync<flagcxDeviceMemoryScratchpad,
                                      flagcxDeviceMemoryGlobal>();
    NvidiaTraits::Intrin::waitAsync<flagcxDeviceMemoryScratchpad,
                                    flagcxDeviceMemoryGlobal>();
  }
  block.sync();
  const bool firstBatchOk = dst[lane] == uint32_t(lane + 1001) &&
                            dst[lane + 32] == uint32_t(lane + 1033);
  if (!__syncthreads_and(firstBatchOk)) {
    if (lane == 0)
      *ran = CopyFailed;
    return;
  }
  // Reload the completed output using ordinary async groups, then reuse it as
  // a bulk-copy source. Each engine has its own commit/wait sequence.
  scratch[lane] = scratch[lane + 32] = 0;
  block.sync();
  Ops::copyBytesAsync<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryScratchpad>(
      block, scratch, dst, sizeof(scratch));
  NvidiaTraits::Intrin::commitAsync<flagcxDeviceMemoryGlobal,
                                    flagcxDeviceMemoryScratchpad>();
  NvidiaTraits::Intrin::waitAsync<flagcxDeviceMemoryGlobal,
                                  flagcxDeviceMemoryScratchpad>();
  block.sync();
  const bool reloadOk = scratch[lane] == uint32_t(lane + 1001) &&
                        scratch[lane + 32] == uint32_t(lane + 1033);
  if (!__syncthreads_and(reloadOk)) {
    if (lane == 0)
      *ran = CopyFailed;
    return;
  }
  scratch[lane] -= 1000;
  scratch[lane + 32] -= 1000;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  block.sync();
  Ops::copyBytesAsync<flagcxDeviceMemoryScratchpad, flagcxDeviceMemoryGlobal>(
      block, dst, scratch, sizeof(scratch));
  if (lane == 0) {
    NvidiaTraits::Intrin::commitAsync<flagcxDeviceMemoryScratchpad,
                                      flagcxDeviceMemoryGlobal>();
    NvidiaTraits::Intrin::waitAsync<flagcxDeviceMemoryScratchpad,
                                    flagcxDeviceMemoryGlobal>();
  }
  block.sync();
  if (lane == 0)
    *ran = CopyPassed;
#else
  (void)dst;
  if (threadIdx.x == 0)
    *ran = CopySkipped;
#endif
}

constexpr size_t kAsyncLoadMaxBytes = 4112;
constexpr size_t kAsyncLoadStride = kAsyncLoadMaxBytes + 32;

FLAGCX_GLOBAL_DECORATOR void testAsyncGlobalToShared(const uint8_t *src,
                                                     int *status,
                                                     size_t bytes, int mode) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __align__(16) uint8_t scratch[kAsyncLoadStride];
  const unsigned rank = threadIdx.x;
  if (rank == 0)
    *status = CopyPassed;
  __syncthreads();
  for (int phase = 0; phase < 3; ++phase) {
    for (size_t i = rank; i < kAsyncLoadStride; i += blockDim.x)
      scratch[i] = 0xa5;
    __syncthreads();
    const auto *in =
        bytes ? src + size_t(phase) * kAsyncLoadStride + 16 : nullptr;
    auto *out = bytes ? scratch + 16 : nullptr;
    const bool active = mode < 2 ? rank == 0 : mode == 2 ? rank < 32 : true;
    if (active) {
      if (mode == 0) {
        // Multiple requests share one group; zero bytes permits null pointers.
        const size_t first = bytes < 16 ? bytes : 16;
        NvidiaTraits::Intrin::copyBytesAsync<flagcxDeviceMemoryGlobal,
                                             flagcxDeviceMemoryScratchpad>(
            out, in, first);
        if (bytes > first)
          NvidiaTraits::Intrin::copyBytesAsync<flagcxDeviceMemoryGlobal,
                                               flagcxDeviceMemoryScratchpad>(
              out + first, in + first, bytes - first);
      } else if (mode == 1) {
        Ops::copyBytesAsync<flagcxDeviceMemoryGlobal,
                            flagcxDeviceMemoryScratchpad>(
            NvidiaTraits::CoopThread{}, out, in, bytes);
      } else if (mode == 2) {
        Ops::copyBytesAsync<flagcxDeviceMemoryGlobal,
                            flagcxDeviceMemoryScratchpad>(
            NvidiaTraits::CoopWarp{}, out, in, bytes);
      } else {
        Ops::copyBytesAsync<flagcxDeviceMemoryGlobal,
                            flagcxDeviceMemoryScratchpad>(
            NvidiaTraits::CoopBlock{}, out, in, bytes);
      }
      // Includes empty groups on ranks with no assigned units.
      NvidiaTraits::Intrin::commitAsync<flagcxDeviceMemoryGlobal,
                                        flagcxDeviceMemoryScratchpad>();
      NvidiaTraits::Intrin::waitAsync<flagcxDeviceMemoryGlobal,
                                      flagcxDeviceMemoryScratchpad>();
    }
    __syncthreads();
    for (size_t i = rank; i < kAsyncLoadStride; i += blockDim.x) {
      const uint8_t expected = i >= 16 && i - 16 < bytes
                                   ? src[size_t(phase) * kAsyncLoadStride + i]
                                   : uint8_t{0xa5};
      if (scratch[i] != expected)
        atomicExch(status, int(CopyFailed));
    }
    // Readers finish before the next phase reuses the shared destination.
    __syncthreads();
  }
#else
  (void)src;
  (void)bytes;
  (void)mode;
  if (threadIdx.x == 0)
    *status = CopySkipped;
#endif
}

FLAGCX_GLOBAL_DECORATOR void testAsyncStore(uint32_t *dst, int *ran) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 &&                         \
    (__CUDACC_VER_MAJOR__ > 12 ||                                              \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
  if (threadIdx.x == 0)
    Ops::storeAsync(NvidiaTraits::CoopThread{}, dst, uint32_t{77},
                    flagcxDeviceMemoryOrderRelease);
  if (threadIdx.x == 0)
    *ran = 1;
#else
  (void)dst;
  if (threadIdx.x == 0)
    *ran = 0;
#endif
}

// Compile-only probe. A real NIC BAR mapping is required before either MMIO
// branch may be executed; this kernel is deliberately never launched.
FLAGCX_GLOBAL_DECORATOR void compileMmio(uint32_t *mappedBar, bool enabled) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 &&                          \
    (__CUDACC_VER_MAJOR__ > 12 ||                                              \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 2))
  if (enabled && threadIdx.x == 0) {
    Ops::store<uint32_t, Scalar, flagcxDeviceMemoryGlobal,
               flagcxDeviceMemoryOrderRelease, flagcxDeviceScopeSystem,
               flagcxDeviceMemoryAccessKindMmio>(NvidiaTraits::CoopThread{},
                                                 mappedBar, uint32_t{1});
    (void)Ops::load<uint32_t, Scalar, flagcxDeviceMemoryGlobal,
                    flagcxDeviceMemoryOrderRelaxed, flagcxDeviceScopeSystem,
                    flagcxDeviceMemoryAccessKindMmio>(
        NvidiaTraits::CoopThread{}, mappedBar);
#if __CUDA_ARCH__ >= 750 &&                                                    \
    (__CUDACC_VER_MAJOR__ > 13 ||                                              \
     (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 3))
    (void)Ops::load<uint32_t, Scalar, flagcxDeviceMemoryGlobal,
                    flagcxDeviceMemoryOrderAcquire, flagcxDeviceScopeSystem,
                    flagcxDeviceMemoryAccessKindMmio>(
        NvidiaTraits::CoopThread{}, mappedBar);
#endif
  }
#else
  (void)mappedBar;
  (void)enabled;
#endif
}

// Exercise each supported value format with real device memory. The 16/32-byte
// paths are guarded by the target and toolkit that can assemble their PTX.
FLAGCX_GLOBAL_DECORATOR void testPtxShapes(uint8_t *bytes, uint16_t *halves,
                                           uint64_t *wide, float *floats,
                                           Bulk16 *b16, Bulk32 *b32, int *ran) {
  if (threadIdx.x != 0)
    return;
  NvidiaTraits::CoopThread thread;
  uint8_t byte =
      NvidiaTraits::Intrin::load<uint8_t, Scalar, flagcxDeviceMemoryGlobal>(
          bytes);
  NvidiaTraits::Intrin::store<uint8_t, Scalar, flagcxDeviceMemoryGlobal>(
      bytes + 1, byte);
  Ops::store<uint8_t, Scalar, flagcxDeviceMemoryGlobal>(
      thread, bytes + 2,
      Ops::load<uint8_t, Scalar, flagcxDeviceMemoryGlobal>(thread, bytes));
  uint16_t half =
      NvidiaTraits::Intrin::load<uint16_t, Vector2, flagcxDeviceMemoryGlobal>(
          halves);
  NvidiaTraits::Intrin::store<uint16_t, Vector2, flagcxDeviceMemoryGlobal>(
      halves + 1, half);
  Ops::store<uint16_t, Vector2, flagcxDeviceMemoryGlobal>(
      thread, halves + 2,
      Ops::load<uint16_t, Vector2, flagcxDeviceMemoryGlobal>(thread, halves));
  uint64_t word =
      NvidiaTraits::Intrin::load<uint64_t, Scalar, flagcxDeviceMemoryGlobal>(
          wide);
  NvidiaTraits::Intrin::store<uint64_t, Scalar, flagcxDeviceMemoryGlobal>(
      wide + 1, word);
  NvidiaTraits::Intrin::copy<uint64_t, Scalar, Scalar, flagcxDeviceMemoryGlobal,
                             flagcxDeviceMemoryGlobal>(wide + 2, wide);
  float value =
      NvidiaTraits::Intrin::load<float, Vector4, flagcxDeviceMemoryGlobal>(
          floats);
  NvidiaTraits::Intrin::store<float, Vector4, flagcxDeviceMemoryGlobal>(
      floats + 1, value);
  Ops::store<float, Vector4, flagcxDeviceMemoryGlobal>(
      thread, floats + 2,
      Ops::load<float, Vector4, flagcxDeviceMemoryGlobal>(thread, floats));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 &&                          \
    (__CUDACC_VER_MAJOR__ > 12 ||                                              \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 3))
  Bulk16 block =
      NvidiaTraits::Intrin::load<Bulk16, Scalar, flagcxDeviceMemoryGlobal>(b16);
  NvidiaTraits::Intrin::store<Bulk16, Scalar, flagcxDeviceMemoryGlobal>(b16 + 1,
                                                                        block);
  NvidiaTraits::Intrin::copy<Bulk16, Scalar, Vector4, flagcxDeviceMemoryGlobal,
                             flagcxDeviceMemoryGlobal>(b16 + 2, b16);
  Ops::copy<Bulk16, Vector4, Scalar, flagcxDeviceMemoryGlobal,
            flagcxDeviceMemoryGlobal>(thread, b16 + 3, b16, 1u);
  Ops::store<Bulk16, Scalar, flagcxDeviceMemoryGlobal>(
      thread, b16 + 4,
      Ops::load<Bulk16, Scalar, flagcxDeviceMemoryGlobal>(thread, b16));
  FLAGCX_SHARED_DECORATOR Bulk16 sharedBlock;
  NvidiaTraits::Intrin::copy<Bulk16, Scalar, Scalar, flagcxDeviceMemoryGlobal,
                             flagcxDeviceMemoryScratchpad>(&sharedBlock, b16);
  NvidiaTraits::Intrin::copy<Bulk16, Scalar, Scalar,
                             flagcxDeviceMemoryScratchpad,
                             flagcxDeviceMemoryGlobal>(b16 + 5, &sharedBlock);
  Bulk16 localBlock = block;
  NvidiaTraits::Intrin::copy<Bulk16, Scalar, Scalar, flagcxDeviceMemoryGlobal,
                             flagcxDeviceMemoryLocal>(&localBlock, b16);
  NvidiaTraits::Intrin::copy<Bulk16, Scalar, Scalar, flagcxDeviceMemoryLocal,
                             flagcxDeviceMemoryGlobal>(b16 + 6, &localBlock);
  ran[0] = 1;
#else
  ran[0] = 0;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 &&                         \
    (__CUDACC_VER_MAJOR__ > 12 ||                                              \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
  Bulk32 wideBlock =
      NvidiaTraits::Intrin::load<Bulk32, Vector8, flagcxDeviceMemoryGlobal>(
          b32);
  NvidiaTraits::Intrin::store<Bulk32, Vector4, flagcxDeviceMemoryGlobal>(
      b32 + 1, wideBlock);
  Ops::copy<Bulk32, Vector8, Vector4, flagcxDeviceMemoryGlobal,
            flagcxDeviceMemoryGlobal>(thread, b32 + 2, b32, 1u);
  Ops::store<Bulk32, Vector4, flagcxDeviceMemoryGlobal>(
      thread, b32 + 3,
      Ops::load<Bulk32, Vector8, flagcxDeviceMemoryGlobal>(thread, b32));
  ran[1] = 1;
#else
  (void)b32;
  ran[1] = 0;
#endif
}

FLAGCX_GLOBAL_DECORATOR void testFetchMaxContention(uint32_t *word) {
  DeviceAPI::Atomic::fetchMax(word, uint32_t(threadIdx.x),
                              flagcxDeviceMemoryOrderAcqRel);
}

static bool cudaOk(cudaError_t result, const char *operation) {
  if (result == cudaSuccess)
    return true;
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
  return false;
}

// Exercise every pair of address residues, all width boundaries, and strided
// copies across several CTA iterations. Each case owns a guarded output slot.
constexpr int kByteCopyStride = 4160;
constexpr int kByteCopyLengthCount = 21;
enum ByteCopyMode {
  ByteCopySingle,
  ByteCopyThread,
  ByteCopyWarp,
  ByteCopyBlock,
  ByteCopyTile,
  ByteCopySpan,
  ByteCopyLanes,
  ByteCopyAny,
  ByteCopyElements,
  ByteCopyWords,
  ByteCopyExplicitWords,
  ByteCopyIrThread,
  ByteCopyIrWarp,
  ByteCopyIrBlock,
  ByteCopyModeCount
};
constexpr int kByteCopyCases = 16 * 16 * kByteCopyLengthCount;

FLAGCX_GLOBAL_DECORATOR void testByteCopyRanges(const uint8_t *src,
                                               uint8_t *dst,
                                               uint32_t *failures,
                                               ByteCopyMode mode) {
  const size_t lengths[kByteCopyLengthCount] = {
      0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 255, 256,
      257, 1023, 1024, 1031, 4097};
  int index = blockIdx.x;
  const int srcOffset = 16 + index % 16;
  index /= 16;
  const int dstOffset = 16 + index % 16;
  index /= 16;
  const size_t requestedBytes = lengths[index];
  const size_t bytes =
      (mode == ByteCopyWords || mode == ByteCopyExplicitWords)
          ? requestedBytes / sizeof(uint32_t) * sizeof(uint32_t)
          : requestedBytes;
  uint8_t *slot = dst + size_t(blockIdx.x) * kByteCopyStride;
  uint8_t *out = bytes ? slot + dstOffset : nullptr;
  const uint8_t *in = bytes ? src + srcOffset : nullptr;
  if (threadIdx.x == 0)
    failures[blockIdx.x] = 0;

  switch (mode) {
    case ByteCopySingle:
      if (threadIdx.x == 0)
        NvidiaTraits::Intrin::copyBytes(out, in, bytes);
      break;
    case ByteCopyThread:
      if (threadIdx.x == 0)
        Ops::copyBytes(NvidiaTraits::CoopThread{}, out, in, bytes);
      break;
    case ByteCopyWarp:
      if (threadIdx.x < 32)
        Ops::copyBytes(NvidiaTraits::CoopWarp{}, out, in, bytes);
      break;
    case ByteCopyBlock:
      Ops::copyBytes(NvidiaTraits::CoopBlock{}, out, in, bytes);
      break;
    case ByteCopyTile:
      if (threadIdx.x < 8)
        Ops::copyBytes(NvidiaTraits::CoopTile<8>{}, out, in, bytes);
      break;
    case ByteCopySpan:
      if (threadIdx.x < 64)
        Ops::copyBytes(NvidiaTraits::CoopTileSpan{0, 2, 0}, out, in, bytes);
      break;
    case ByteCopyLanes:
      if (threadIdx.x < 32 && (threadIdx.x & 1) == 0)
        Ops::copyBytes(NvidiaTraits::CoopLanes{0x55555555u}, out, in, bytes);
      break;
    case ByteCopyAny:
      Ops::copyBytes(NvidiaTraits::CoopAny{NvidiaTraits::CoopBlock{}}, out, in,
                     bytes);
      break;
    case ByteCopyElements:
      Ops::copy(NvidiaTraits::CoopBlock{}, out, in, bytes);
      break;
    case ByteCopyWords:
      Ops::copy(NvidiaTraits::CoopBlock{}, reinterpret_cast<uint32_t *>(out),
                reinterpret_cast<const uint32_t *>(in),
                bytes / sizeof(uint32_t));
      break;
    case ByteCopyExplicitWords:
      Ops::copy<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryGlobal>(
          NvidiaTraits::CoopBlock{}, reinterpret_cast<uint32_t *>(out),
          reinterpret_cast<const uint32_t *>(in), bytes / sizeof(uint32_t));
      break;
    case ByteCopyIrThread:
      if (threadIdx.x == 0)
        flagcxCoopMemcpy(FLAGCX_COOP_THREAD, out, in, bytes);
      break;
    case ByteCopyIrWarp:
      if (threadIdx.x < 32)
        flagcxCoopMemcpy(FLAGCX_COOP_WARP, out, in, bytes);
      break;
    case ByteCopyIrBlock:
      flagcxCoopMemcpy(FLAGCX_COOP_BLOCK, out, in, bytes);
      break;
    default:
      __trap();
  }
  __syncthreads();

  for (size_t i = threadIdx.x; i < kByteCopyStride; i += blockDim.x) {
    const uint8_t expected =
        i >= size_t(dstOffset) && i - dstOffset < bytes
            ? src[srcOffset + i - dstOffset]
            : uint8_t{0xa5};
    if (slot[i] != expected)
      atomicOr(failures + blockIdx.x, 1u);
  }
}

static bool checkByteCopyRanges() {
  uint8_t *src = nullptr, *dst = nullptr;
  uint32_t *failures = nullptr;
  if (!cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&src),
                                kByteCopyStride), "byte-copy source") ||
      !cudaOk(cudaMalloc(reinterpret_cast<void **>(&dst),
                         size_t(kByteCopyCases) * kByteCopyStride),
              "byte-copy destination") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&failures),
                                kByteCopyCases * sizeof(uint32_t)),
              "byte-copy results")) {
    cudaFree(src);
    cudaFree(dst);
    cudaFree(failures);
    return false;
  }
  for (int i = 0; i < kByteCopyStride; ++i)
    src[i] = uint8_t(i * 37 + 11);
  bool ok = true;
  // Reuse the output allocation across modes to keep peak device memory bounded.
  for (int mode = 0; mode < ByteCopyModeCount && ok; ++mode) {
    ok = cudaOk(cudaMemset(dst, 0xa5,
                           size_t(kByteCopyCases) * kByteCopyStride),
                "byte-copy sentinels");
    if (!ok)
      break;
    testByteCopyRanges<<<kByteCopyCases, 128>>>(
        src, dst, failures, static_cast<ByteCopyMode>(mode));
    ok = cudaOk(cudaDeviceSynchronize(), "testByteCopyRanges");
    if (!ok)
      break;
    for (int i = 0; i < kByteCopyCases; ++i) {
      if (failures[i]) {
        std::fprintf(stderr,
                     "byte copy failed: mode=%d srcOffset=%d dstOffset=%d "
                     "lengthIndex=%d\n",
                     mode, 16 + i % 16, 16 + i / 16 % 16, i / 256);
        ok = false;
        break;
      }
    }
  }
  cudaFree(src);
  cudaFree(dst);
  cudaFree(failures);
  return ok;
}

constexpr int kSpaceCopyStride = 320;
constexpr int kSpaceCopyLengthCount = 21;
constexpr int kSpaceCopyCases = 16 * 16 * kSpaceCopyLengthCount;

template <flagcxDeviceMemorySpace_t SrcSpace,
          flagcxDeviceMemorySpace_t DstSpace, bool Cooperative>
FLAGCX_GLOBAL_DECORATOR void testSpaceCopies(uint8_t *globalSrc,
                                             uint8_t *globalDst,
                                             uint32_t *failures, int mode) {
  const size_t lengths[kSpaceCopyLengthCount] = {
      0,  1,  2,  3,  7,  8,   9,   15,  16,  17, 31,
      32, 33, 63, 64, 65, 127, 128, 129, 255, 257};
  __shared__ __align__(16) uint8_t sharedSrc[kSpaceCopyStride];
  __shared__ __align__(16) uint8_t sharedDst[kSpaceCopyStride];
  alignas(16) uint8_t localSrc[kSpaceCopyStride];
  alignas(16) uint8_t localDst[kSpaceCopyStride];
  uint8_t *src = SrcSpace == flagcxDeviceMemoryGlobal
                     ? globalSrc + size_t(blockIdx.x) * kSpaceCopyStride
                 : SrcSpace == flagcxDeviceMemoryScratchpad ? sharedSrc
                                                            : localSrc;
  uint8_t *dst = DstSpace == flagcxDeviceMemoryGlobal
                     ? globalDst + size_t(blockIdx.x) * kSpaceCopyStride
                 : DstSpace == flagcxDeviceMemoryScratchpad ? sharedDst
                                                            : localDst;
  const size_t srcOffset = 16 + blockIdx.x % 16;
  const size_t dstOffset = 16 + blockIdx.x / 16 % 16;
  const size_t bytes = lengths[blockIdx.x / 256];
  for (size_t i = threadIdx.x; i < kSpaceCopyStride; i += blockDim.x) {
    src[i] = uint8_t(i * 37 + 11);
    dst[i] = 0xa5;
  }
  if (threadIdx.x == 0)
    failures[blockIdx.x] = 0;
  __syncthreads();
  auto out = bytes ? dst + dstOffset : nullptr;
  const auto in = bytes ? src + srcOffset : nullptr;
  using Group = typename std::conditional<Cooperative, NvidiaTraits::CoopBlock,
                                          NvidiaTraits::CoopThread>::type;
  if (Cooperative) {
    if (mode == 0)
      Ops::copyBytes<SrcSpace, DstSpace>(Group{}, out, in, bytes);
    else
      Ops::copyBytes(Group{}, out, in, bytes);
  } else {
    switch (mode) {
      case 0:
        NvidiaTraits::Intrin::copyBytes<SrcSpace, DstSpace>(out, in, bytes);
        break;
      case 1:
        NvidiaTraits::Intrin::copyBytes(out, in, bytes);
        break;
      case 2:
        Ops::copyBytes<SrcSpace, DstSpace>(NvidiaTraits::CoopThread{}, out, in,
                                           bytes);
        break;
      case 3:
        Ops::copyBytes(NvidiaTraits::CoopThread{}, out, in, bytes);
        break;
      case 4:
        Ops::copy<SrcSpace, DstSpace>(NvidiaTraits::CoopThread{}, out, in,
                                      bytes);
        break;
      case 5:
        Ops::copy(NvidiaTraits::CoopThread{}, out, in, bytes);
        break;
    }
  }
  __syncthreads();
  for (size_t i = threadIdx.x; i < kSpaceCopyStride; i += blockDim.x) {
    const uint8_t expected =
        i >= dstOffset && i - dstOffset < bytes
            ? uint8_t((srcOffset + i - dstOffset) * 37 + 11)
            : uint8_t{0xa5};
    if (dst[i] != expected || src[i] != uint8_t(i * 37 + 11))
      atomicOr(failures + blockIdx.x, 1u);
  }
}

template <flagcxDeviceMemorySpace_t SrcSpace,
          flagcxDeviceMemorySpace_t DstSpace>
static bool checkSpacePair(uint8_t *src, uint8_t *dst, uint32_t *failures) {
  constexpr bool blockCopy = SrcSpace != flagcxDeviceMemoryLocal &&
                             DstSpace != flagcxDeviceMemoryLocal;
  for (int mode = 0; mode < (blockCopy ? 8 : 6); ++mode) {
    if (mode < 6) {
      testSpaceCopies<SrcSpace, DstSpace, false>
          <<<kSpaceCopyCases, 1>>>(src, dst, failures, mode);
    } else {
      testSpaceCopies<SrcSpace, DstSpace, blockCopy>
          <<<kSpaceCopyCases, 128>>>(src, dst, failures, mode - 6);
    }
    if (!cudaOk(cudaDeviceSynchronize(), "testSpaceCopies"))
      return false;
    for (int i = 0; i < kSpaceCopyCases; ++i) {
      if (failures[i]) {
        std::fprintf(stderr,
                     "space copy failed: src=%d dst=%d mode=%d case=%d\n",
                     int(SrcSpace), int(DstSpace), mode, i);
        return false;
      }
    }
  }
  return true;
}

static bool checkMemorySpaceCopies() {
  uint8_t *src = nullptr, *dst = nullptr;
  uint32_t *failures = nullptr;
  const size_t bytes = size_t(kSpaceCopyCases) * kSpaceCopyStride;
  bool ok = cudaOk(cudaMalloc(reinterpret_cast<void **>(&src), bytes),
                   "space-copy source") &&
            cudaOk(cudaMalloc(reinterpret_cast<void **>(&dst), bytes),
                   "space-copy destination") &&
            cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&failures),
                                     kSpaceCopyCases * sizeof(uint32_t)),
                   "space-copy results");
  if (ok) {
    ok = ok && checkSpacePair<flagcxDeviceMemoryLocal, flagcxDeviceMemoryLocal>(
                   src, dst, failures);
    ok = ok &&
         checkSpacePair<flagcxDeviceMemoryLocal, flagcxDeviceMemoryScratchpad>(
             src, dst, failures);
    ok =
        ok && checkSpacePair<flagcxDeviceMemoryLocal, flagcxDeviceMemoryGlobal>(
                  src, dst, failures);
    ok = ok &&
         checkSpacePair<flagcxDeviceMemoryScratchpad, flagcxDeviceMemoryLocal>(
             src, dst, failures);
    ok = ok && checkSpacePair<flagcxDeviceMemoryScratchpad,
                              flagcxDeviceMemoryScratchpad>(src, dst, failures);
    ok = ok &&
         checkSpacePair<flagcxDeviceMemoryScratchpad, flagcxDeviceMemoryGlobal>(
             src, dst, failures);
    ok =
        ok && checkSpacePair<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryLocal>(
                  src, dst, failures);
    ok = ok &&
         checkSpacePair<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryScratchpad>(
             src, dst, failures);
    ok = ok &&
         checkSpacePair<flagcxDeviceMemoryGlobal, flagcxDeviceMemoryGlobal>(
             src, dst, failures);
  }
  cudaFree(src);
  cudaFree(dst);
  cudaFree(failures);
  return ok;
}

static bool checkAsyncGlobalToShared(int arch) {
  uint8_t *src = nullptr;
  int *status = nullptr;
  const size_t allocation = 3 * kAsyncLoadStride;
  bool ok =
      cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&src), allocation),
             "async-load source") &&
      cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&status),
                               sizeof(int)),
             "async-load results");
  if (ok) {
    for (size_t i = 0; i < allocation; ++i)
      src[i] = uint8_t(i * 37 + i / kAsyncLoadStride * 19 + 11);
    const size_t lengths[] = {0,   16,   32,   64,
                              256, 2048, 4096, kAsyncLoadMaxBytes};
    for (int mode = 0; mode < 4 && ok; ++mode) {
      for (const size_t bytes : lengths) {
        *status = CopyFailed;
        testAsyncGlobalToShared<<<1, 128>>>(src, status, bytes, mode);
        ok = cudaOk(cudaDeviceSynchronize(), "testAsyncGlobalToShared");
        if (ok && (*status != CopyPassed || arch < 800)) {
          if (*status == CopySkipped && arch < 800) {
            cudaFree(src);
            cudaFree(status);
            return checkCopyStatus("Global -> Scratchpad", CopySkipped, arch,
                                   800);
          }
          std::fprintf(stderr, "async load failed: mode=%d bytes=%zu\n", mode,
                       bytes);
          ok = false;
        }
        if (!ok)
          break;
      }
    }
    for (size_t i = 0; i < allocation && ok; ++i)
      ok = src[i] == uint8_t(i * 37 + i / kAsyncLoadStride * 19 + 11);
  }
  cudaFree(src);
  cudaFree(status);
  return ok && checkCopyStatus("Global -> Scratchpad", CopyPassed, arch, 800);
}

// Use the same group type with one or multiple participants. Each thread owns
// its local value and a distinct global slot, even in the rejection case.
__global__ void localBlockCopy(uint32_t *words, bool shaped) {
  const unsigned rank = threadIdx.x;
  constexpr auto local = flagcxDeviceMemoryLocal;
  constexpr auto global = flagcxDeviceMemoryGlobal;
  uint32_t value = 17;
  if (shaped) {
    Ops::copy<uint32_t, Scalar, Scalar, global, local>(
        NvidiaTraits::CoopBlock{}, &value, words + rank, 1);
    words[rank] = value + 1;
  } else {
    Ops::copyBytes<local, global>(NvidiaTraits::CoopBlock{}, words + rank,
                                  &value, sizeof(value));
  }
}

static bool expectDeviceTrap(const char *operation) {
  // CUDA_LAUNCH_BLOCKING can surface the trap at launch.
  cudaError_t err = cudaGetLastError();
  if (err == cudaSuccess)
    err = cudaDeviceSynchronize();
  if (err == cudaErrorIllegalInstruction || err == cudaErrorLaunchFailure)
    return true;
  std::fprintf(stderr, "Expected %s to trap, got %s\n", operation,
               cudaGetErrorString(err));
  return false;
}

static bool checkLocalBlockRejection(bool shaped) {
  uint32_t *words = nullptr;
  if (!cudaOk(cudaMallocManaged(&words, 32 * sizeof(*words)),
              "local copy buffer"))
    return false;
  for (int i = 0; i < 32; ++i)
    words[i] = 42;
  localBlockCopy<<<1, 1>>>(words, shaped);
  if (!cudaOk(cudaDeviceSynchronize(), "single-thread local copy") ||
      words[0] != (shaped ? 43u : 17u))
    return false;

  localBlockCopy<<<1, 32>>>(words, shaped);
  return expectDeviceTrap("local copy");
}

static int checkCoopRejection(const char *name, bool reduce) {
  const char *names[] = {"mask", "low",      "high",    "block",    "span",
                         "any",  "external", "missing", "negative", "past"};
  unsigned i = 0;
  while (i < sizeof(names) / sizeof(names[0]) &&
         std::strcmp(name, names[i]) != 0)
    ++i;
  if (i == sizeof(names) / sizeof(names[0]))
    return 1;
  const RejectGroup test = static_cast<RejectGroup>(i);
  uint32_t *output = nullptr;
  std::fprintf(stderr, "Coop rejection: %s %s\n", name,
               reduce ? "reduce" : "broadcast");

  if (!cudaOk(cudaMallocManaged(&output, 32 * sizeof(*output)), "Coop control"))
    return 1;
  std::memset(output, 0, 32 * sizeof(*output));
  rejectCoop<<<1, 32>>>(test, reduce, true, output);
  if (!cudaOk(cudaDeviceSynchronize(), "Coop control"))
    return 1;
  for (int lane = 0; lane < 32; ++lane)
    if (output[lane] != (reduce ? 496u : 5u))
      return 1;
  rejectCoop<<<1, 32>>>(test, reduce, false, output);
  return expectDeviceTrap("Coop") ? 0 : 1;
}

int main(int argc, char **argv) {
  if (argc == 3 && (std::strcmp(argv[1], "--reject-broadcast") == 0 ||
                    std::strcmp(argv[1], "--reject-reduce") == 0))
    return checkCoopRejection(argv[2],
                              std::strcmp(argv[1], "--reject-reduce") == 0);
  int count = 0;
  if (!cudaOk(cudaGetDeviceCount(&count), "cudaGetDeviceCount") || count == 0)
    return 77;
  cudaDeviceProp prop;
  if (!cudaOk(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties"))
    return 1;

  if (argc == 2 && std::strcmp(argv[1], "--device-cc") == 0) {
    std::printf("%d\n", prop.major * 10 + prop.minor);
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "--reject-local-bytes") == 0)
    return checkLocalBlockRejection(false) ? 0 : 1;
  if (argc == 2 && std::strcmp(argv[1], "--reject-local-shaped") == 0)
    return checkLocalBlockRejection(true) ? 0 : 1;
  int *arch = nullptr;
  if (!cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&arch), sizeof(int)),
              "compiled arch"))
    return 1;
  reportCompiledArch<<<1, 1>>>(arch);
  if (!cudaOk(cudaDeviceSynchronize(), "reportCompiledArch"))
    return 1;
  const int compiledArch = *arch;
  cudaFree(arch);
  std::printf("GPU %s sm_%d%d, kernel __CUDA_ARCH__=%d\n", prop.name,
              prop.major, prop.minor, compiledArch);
  if (argc == 2 && std::to_string(compiledArch) != argv[1])
    return 1;
  if (!checkAsyncGlobalToShared(compiledArch) || !checkByteCopyRanges() ||
      !checkMemorySpaceCopies())
    return 1;

  uint32_t *src = nullptr, *dst = nullptr, *dstWarp = nullptr;
  uint32_t *dstThread = nullptr, *dstSingle = nullptr;
  uint32_t *dstBytes = nullptr, *results = nullptr, *atomicWord = nullptr;
  uint64_t *elapsed = nullptr;
  int *bulkRan = nullptr;
  uint8_t *bytes8 = nullptr;
  uint16_t *halves16 = nullptr;
  uint64_t *wide64 = nullptr;
  float *floats32 = nullptr;
  Bulk16 *blocks16 = nullptr;
  Bulk32 *blocks32 = nullptr;
  int *formatRan = nullptr;
  const size_t bytes = 67 * sizeof(uint32_t);
  if (!cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&src), bytes),
              "src allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&dst), bytes),
              "dst allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&dstWarp), bytes),
              "warp allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&dstThread), bytes),
              "thread allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&dstSingle), bytes),
              "single allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&dstBytes), bytes),
              "legacy allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&results),
                                128 * sizeof(uint32_t)),
              "results allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&atomicWord),
                                sizeof(uint32_t)),
              "atomic allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&elapsed),
                                sizeof(uint64_t)),
              "clock allocation") ||
      !cudaOk(
          cudaMallocManaged(reinterpret_cast<void **>(&bulkRan), sizeof(int)),
          "bulk flag allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&bytes8),
                                3 * sizeof(uint8_t)),
              "byte format allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&halves16),
                                3 * sizeof(uint16_t)),
              "half format allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&wide64),
                                3 * sizeof(uint64_t)),
              "wide format allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&floats32),
                                3 * sizeof(float)),
              "float format allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&blocks16),
                                7 * sizeof(Bulk16)),
              "Bulk16 allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&blocks32),
                                4 * sizeof(Bulk32)),
              "Bulk32 allocation") ||
      !cudaOk(cudaMallocManaged(reinterpret_cast<void **>(&formatRan),
                                2 * sizeof(int)),
              "format capability allocation"))
    return 1;

  for (int i = 0; i < 67; ++i)
    src[i] = uint32_t(i * 17 + 3);
  std::memset(dst, 0, bytes);
  std::memset(dstWarp, 0, bytes);
  std::memset(dstThread, 0, bytes);
  std::memset(dstSingle, 0, bytes);
  std::memset(dstBytes, 0, bytes);
  std::memset(results, 0, 128 * sizeof(uint32_t));
  *atomicWord = 0;
  *elapsed = 0;
  *bulkRan = 0;
  bytes8[0] = 0xa5;
  halves16[0] = 0xb53d;
  wide64[0] = 0x0123456789abcdefull;
  floats32[0] = 3.25f;
  std::memset(bytes8 + 1, 0, 2 * sizeof(uint8_t));
  std::memset(halves16 + 1, 0, 2 * sizeof(uint16_t));
  std::memset(wide64 + 1, 0, 2 * sizeof(uint64_t));
  std::memset(floats32 + 1, 0, 2 * sizeof(float));
  std::memset(blocks16, 0, 7 * sizeof(Bulk16));
  std::memset(blocks32, 0, 4 * sizeof(Bulk32));
  for (int i = 0; i < 4; ++i)
    blocks16[0].words[i] = uint32_t(0x10203040u + i * 0x11111111u);
  for (int i = 0; i < 8; ++i)
    blocks32[0].words[i] = uint32_t(0x01020304u + i * 0x10101010u);
  formatRan[0] = formatRan[1] = 0;

  testTraits<<<1, 32>>>(src, dst, dstWarp, dstThread, dstSingle, dstBytes,
                        results, atomicWord, elapsed);
  if (!cudaOk(cudaDeviceSynchronize(), "testTraits"))
    return 1;
  checkSpan<<<1, 128>>>(results);
  if (!cudaOk(cudaDeviceSynchronize(), "checkSpan"))
    return 1;
  for (int i = 0; i < 128; ++i) {
    if (results[i] != 0) {
      std::fprintf(stderr, "thread %d failed: 0x%x\n", i, results[i]);
      return 1;
    }
  }
  for (int i = 0; i < 67; ++i) {
    if (dst[i] != src[i] || dstWarp[i] != src[i] || dstThread[i] != src[i] ||
        dstSingle[i] != src[i] || dstBytes[i] != src[i]) {
      std::fprintf(stderr, "copy failed at element %d\n", i);
      return 1;
    }
  }
  if (*atomicWord != 9u)
    return 1;
  *atomicWord = 0;
  testFetchMaxContention<<<1, 32>>>(atomicWord);
  if (!cudaOk(cudaDeviceSynchronize(), "testFetchMaxContention") ||
      *atomicWord != 31u)
    return 1;
  if (*elapsed == 0) {
    std::fputs("Clock did not advance during the test\n", stderr);
    return 1;
  }

  testPtxShapes<<<1, 1>>>(bytes8, halves16, wide64, floats32, blocks16,
                          blocks32, formatRan);
  if (!cudaOk(cudaDeviceSynchronize(), "testPtxShapes"))
    return 1;
  if (bytes8[1] != bytes8[0] || bytes8[2] != bytes8[0] ||
      halves16[1] != halves16[0] || halves16[2] != halves16[0] ||
      wide64[1] != wide64[0] || wide64[2] != wide64[0] ||
      floats32[1] != floats32[0] || floats32[2] != floats32[0]) {
    std::fputs("scalar/vector load-store or Intrin copy failed\n", stderr);
    return 1;
  }
#if __CUDACC_VER_MAJOR__ > 12 ||                                               \
    (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 3)
  if (compiledArch >= 700 && !formatRan[0]) {
    std::fputs("Bulk16 PTX path unexpectedly skipped\n", stderr);
    return 1;
  }
#endif
  if (formatRan[0]) {
    for (int slot = 1; slot < 7; ++slot)
      for (int word = 0; word < 4; ++word)
        if (blocks16[slot].words[word] != blocks16[0].words[word]) {
          std::fprintf(stderr, "Bulk16 copy failed at slot %d word %d\n", slot,
                       word);
          return 1;
        }
  } else {
    std::puts("Bulk16 PTX test skipped: target or toolkit lacks b128");
  }
#if __CUDACC_VER_MAJOR__ > 12 ||                                               \
    (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)
  if (compiledArch >= 1000 && !formatRan[1]) {
    std::fputs("Bulk32 PTX path unexpectedly skipped\n", stderr);
    return 1;
  }
#endif
  if (formatRan[1]) {
    for (int slot = 1; slot < 4; ++slot)
      for (int word = 0; word < 8; ++word)
        if (blocks32[slot].words[word] != blocks32[0].words[word]) {
          std::fprintf(stderr, "Bulk32 copy failed at slot %d word %d\n", slot,
                       word);
          return 1;
        }
  } else {
    std::puts("Bulk32 PTX test skipped: target or toolkit lacks 32B vectors");
  }

  *bulkRan = CopyFailed;
  testBulkCopy<<<1, 32>>>(dst, bulkRan);
  if (!cudaOk(cudaDeviceSynchronize(), "testBulkCopy"))
    return 1;
  if (*bulkRan == CopyPassed) {
    for (int i = 0; i < 64; ++i)
      if (dst[i] != uint32_t(i + 1))
        *bulkRan = CopyFailed;
  }
  if (!checkCopyStatus("Scratchpad -> Global", *bulkRan, compiledArch, 900,
                       12000))
    return 1;
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 12
  if (compiledArch >= 1000) {
    *bulkRan = 0;
    testAsyncStore<<<1, 32>>>(atomicWord, bulkRan);
    if (!cudaOk(cudaDeviceSynchronize(), "testAsyncStore"))
      return 1;
    if (*bulkRan && *atomicWord != 77u)
      return 1;
  }
#endif

  cudaFree(src);
  cudaFree(dst);
  cudaFree(dstWarp);
  cudaFree(dstThread);
  cudaFree(dstSingle);
  cudaFree(dstBytes);
  cudaFree(results);
  cudaFree(atomicWord);
  cudaFree(elapsed);
  cudaFree(bulkRan);
  cudaFree(bytes8);
  cudaFree(halves16);
  cudaFree(wide64);
  cudaFree(floats32);
  cudaFree(blocks16);
  cudaFree(blocks32);
  cudaFree(formatRan);
  std::puts("NVIDIA default PlatformTraits passed");
  return 0;
}
