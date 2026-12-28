/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * PPU SDK contract tests. No communicator or network provider is required.
 ************************************************************************/
// The SDK-independent host probe only supplies platform dependencies.
#ifdef COMPILE_KERNEL
#include "device_api/flagcx_device.h"
#else
#include "device_api/comm_traits.h"
#endif

#include <cstdio>
#include <cstring>
#include <hggc_runtime.h>
#include <type_traits>

using Traits = PlatformTraits<PpuPlatform>;
using Atomic = Traits::Atomic;
using Ops = Traits::CoopOps;
static_assert(!std::is_same<Traits::CoopAny, PlatformCoop>::value,
              "PPU CoopAny must use direct synchronization dispatch");
static_assert(
    std::is_same<DeviceAPI, CommTraits<DefaultBackend<PpuPlatform>>>::value,
    "PPU must select its own default backend");
static_assert(sizeof(Traits::CoopAny) == sizeof(PlatformCoop) &&
                  alignof(Traits::CoopAny) == alignof(PlatformCoop),
              "PPU CoopAny layout changed");
static_assert(std::is_standard_layout<Traits::CoopAny>::value &&
                  std::is_trivially_copyable<Traits::CoopAny>::value,
              "PPU CoopAny must retain value/opaque-copy semantics");
static_assert(sizeof(PlatformCompletionWord<PpuPlatform>::type) == 8,
              "PPU completion protocol must stay 64-bit");

static_assert(FLAGCX_DEVICE_IR_ABI_VERSION == 2, "Device IR ABI version");
static_assert(FLAGCX_COOP_THREAD == 0 && FLAGCX_COOP_WARP == 1 &&
                  FLAGCX_COOP_BLOCK == 2 && FLAGCX_COOP_TILE_SPAN == 3 &&
                  FLAGCX_COOP_LANES == 4,
              "Coop kind ABI");
static_assert(std::is_same<flagcxLaneMask_t, uint64_t>::value &&
                  DeviceAPI::Intrin::simtWidth == 32,
              "Coop mask ABI");

#ifdef COMPILE_KERNEL
template <class Public, class Platform>
constexpr bool coopLayout(size_t bytes, size_t alignment) {
  return std::is_same<decltype(Public::_base), Platform>::value &&
         sizeof(Platform) == bytes && alignof(Platform) == alignment &&
         sizeof(Public) == bytes && alignof(Public) == alignment;
}
static_assert(coopLayout<flagcxCoopThread, Traits::CoopThread>(1, 1) &&
                  coopLayout<flagcxCoopTile<8>, Traits::CoopTile<8>>(1, 1) &&
                  coopLayout<flagcxCoopTile<16>, Traits::CoopTile<16>>(1, 1) &&
                  coopLayout<flagcxCoopWarp, Traits::CoopWarp>(1, 1) &&
                  coopLayout<flagcxCoopBlock, Traits::CoopBlock>(1, 1) &&
                  coopLayout<flagcxCoopTileSpan, Traits::CoopTileSpan>(4, 4) &&
                  coopLayout<flagcxCoopLanes, Traits::CoopLanes>(8, 8) &&
                  coopLayout<flagcxCoopAny, Traits::CoopAny>(24, 8),
              "Default Coop layout or alias changed");
#endif

struct Sum {
  FLAGCX_DEVICE_FUNC uint32_t operator()(uint32_t a, uint32_t b) const {
    return a + b;
  }
};

struct Maximum {
  FLAGCX_DEVICE_FUNC uint32_t operator()(uint32_t a, uint32_t b) const {
    return a > b ? a : b;
  }
};

// Order matters: a left fold of {1, 3, 6} yields 136.
struct OrderedReduce {
  FLAGCX_DEVICE_FUNC uint32_t operator()(uint32_t a, uint32_t b) const {
    return a * 10 + b;
  }
};

// External groups exercise mask selection without depending on internal traits.
struct NoMask {
  FLAGCX_DEVICE_INLINE_FUNC int size() const { return 3; }
};
struct CurrentMask : NoMask {
  FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t laneMask() const {
    return 0x25;
  }
};
#ifdef COMPILE_KERNEL
// Regression only: a base type cannot guarantee the layout of another group.
struct SparseWarp : flagcxCoopWarp {
  FLAGCX_DEVICE_INLINE_FUNC int size() const { return 3; }
  FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t laneMask() const {
    return 0x25;
  }
};
static_assert(PlatformTileWidth<flagcxCoopWarp>::value == 32 &&
                  PlatformTileWidth<SparseWarp>::value == 0,
              "Only an exact Warp may use the full-warp mask");
#endif
struct LegacyMask : NoMask {
  FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t getLmask() const {
    return 0x25;
  }
};
struct BothMasks : CurrentMask {
  bool *usedLegacy;
  int *reads;
  FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t laneMask() const {
    ++*reads;
    return CurrentMask::laneMask();
  }
  FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t getLmask() const {
    *usedLegacy = true;
    return 0x25;
  }
};

template <int N>
FLAGCX_DEVICE_INLINE_FUNC bool checkTileOps(uint32_t lane) {
  Traits::CoopTile<N> tile;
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
FLAGCX_DEVICE_INLINE_FUNC bool checkSparseOps(Traits::CoopLanes lanes,
                                                   uint32_t lane, int last) {
  const int count = last == 5 ? 3 : 2;
  const int rank = lane == 0 ? 0 : (lane == 2 ? 1 : count - 1);
  Traits::CoopAny any(lanes);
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
  }
  return ok;
}

// Test-side preflight. Only complete groups may enter a collective. The
// production width check alone accepts empty masks and missing members.
FLAGCX_DEVICE_INLINE_FUNC bool canParticipate(flagcxLaneMask_t declared,
                                                   flagcxLaneMask_t present,
                                                   int caller) {
  return declared == present && (declared & (flagcxLaneMask_t{1} << caller));
}

FLAGCX_DEVICE_INLINE_FUNC bool checkParticipation(int lane) {
  Traits::CoopLanes empty(0), sparse(0x25);
  Traits::CoopTile<8> tile;
  const uint32_t partialTile = 0x7fu << (lane / 8 * 8);
  const auto mask = sparse.laneMask();
  const int partialBlock = int(blockDim.x) - 1;
  return Traits::CoopBlock{}.size() > partialBlock && empty.size() == 0 &&
         !canParticipate(empty.laneMask(), 0, lane) &&
         canParticipate(mask, 0x25, 2) && !canParticipate(mask, 0x25, 1) &&
         !canParticipate(mask, 0x05, 2) && !canParticipate(mask, 0x27, 0) &&
         !canParticipate(tile.laneMask(), partialTile, lane) &&
         !canParticipate(Traits::CoopWarp{}.laneMask(), 0x7fffffffu, lane);
}

enum class RejectGroup {
  Mask,
  RootLow,
  RootHigh,
  Block,
  Span,
  Any,
  External,
  Trap
};

template <class Group>
FLAGCX_DEVICE_INLINE_FUNC uint32_t unsupportedExchange(Group group,
                                                            bool reduce) {
  return reduce ? Ops::reduce(group, 1u, Sum{}) : Ops::broadcast(group, 1u, 0);
}

// All 32 lanes participate. The successful launch checks the same kernel
// before each isolated trap, so setup or launch errors cannot pass a case.
FLAGCX_GLOBAL_FUNC void rejectCoop(RejectGroup test, bool reduce,
                                        bool control, uint32_t *output) {
  const uint32_t lane = threadIdx.x;
  Traits::CoopWarp warp;
  uint32_t value = 0;
  if (control) {
    value =
        reduce ? Ops::reduce(warp, lane, Sum{}) : Ops::broadcast(warp, lane, 5);
  } else {
    switch (test) {
      case RejectGroup::Mask:
        value =
            uint32_t(Traits::CoopLanes((uint64_t{1} << 32) | 0x25).laneMask());
        break;
      case RejectGroup::RootLow:
      case RejectGroup::RootHigh:
        value = Ops::broadcast(warp, lane,
                               test == RejectGroup::RootLow ? -1 : warp.size());
        break;
      case RejectGroup::Block:
        value = unsupportedExchange(Traits::CoopBlock{}, reduce);
        break;
      case RejectGroup::Span:
        value = unsupportedExchange(Traits::CoopTileSpan{0, 1, 0}, reduce);
        break;
      case RejectGroup::Any:
        value = unsupportedExchange(Traits::CoopAny{warp}, reduce);
        break;
      case RejectGroup::External:
        value = unsupportedExchange(NoMask{}, reduce);
        break;
      case RejectGroup::Trap:
        FLAGCX_DEVICE_TRAP();
        break;
    }
  }
  output[lane] = value;
}

template <int N>
FLAGCX_DEVICE_INLINE_FUNC bool coopTileContract(uint32_t *scratch,
                                                     int tid) {
  Traits::CoopTile<N> group;
  Traits::CoopAny original(group), copied(original), assigned;
  assigned = copied;
  scratch[tid] = tid + 1;
  assigned.sync();
  bool ok = assigned.threadRank() == tid % N && assigned.size() == N &&
            scratch[(tid / N) * N + N - 1] == uint32_t((tid / N) * N + N);
  assigned.sync();
  return ok;
}

// Instantiate every native HGGC atomic operation for both protocol widths
// and all four scopes, including CAS success and failure semantics.
template <typename T, flagcxDeviceScope_t Scope>
FLAGCX_DEVICE_FUNC bool atomicContract(T *word) {
  Atomic::store<T, Scope>(word, T{4}, flagcxDeviceMemoryOrderRelease);
  bool ok =
      Atomic::load<T, Scope>(word, flagcxDeviceMemoryOrderAcquire) == T{4};
  ok &= Atomic::fetchAdd<T, Scope>(word, T{3}, flagcxDeviceMemoryOrderAcqRel) ==
        T{4};
  ok &= Atomic::fetchSub<T, Scope>(word, T{2},
                                   flagcxDeviceMemoryOrderRelaxed) == T{7};
  ok &= Atomic::fetchOr<T, Scope>(word, T{8}, flagcxDeviceMemoryOrderSeqCst) ==
        T{5};
  ok &= Atomic::fetchAnd<T, Scope>(word, T{7}, flagcxDeviceMemoryOrderSeqCst) ==
        T{13};
  ok &= Atomic::exchange<T, Scope>(word, T{9}, flagcxDeviceMemoryOrderAcqRel) ==
        T{5};
  T expected = 9;
  ok &= Atomic::compareExchange<T, Scope>(word, expected, T{11},
                                          flagcxDeviceMemoryOrderAcqRel);
  expected = 0;
  ok &= !Atomic::compareExchange<T, Scope>(word, expected, T{12},
                                           flagcxDeviceMemoryOrderAcqRel);
  ok &= expected == T{11};
  ok &= Atomic::fetchMax<T, Scope>(word, T{15},
                                   flagcxDeviceMemoryOrderAcqRel) == T{11};
  ok &= Atomic::fetchMax<T, Scope>(word, T{10},
                                   flagcxDeviceMemoryOrderRelaxed) == T{15};
  return ok &&
         Atomic::load<T, Scope>(word, flagcxDeviceMemoryOrderAcquire) == T{15};
}

FLAGCX_GLOBAL_FUNC void testPpuTraits(uint32_t *result, uint32_t *word32,
                                           uint64_t *word64) {
  const int tid = threadIdx.x;
  const int lane = Traits::Intrin::lane();
  Traits::CoopBlock block;
  Traits::CoopWarp warp;
  Traits::CoopTile<8> tile;
  Traits::CoopThread thread;
  FLAGCX_SCRATCHPAD_MEMORY uint32_t scratch[128];
  bool ok = lane == (tid % 32) && block.threadRank() == tid &&
            block.size() == 128 && warp.threadRank() == lane &&
            warp.size() == 32;
  ok &= Traits::Intrin::lanemaskLt() == ((uint64_t{1} << lane) - 1);
  ok &= Traits::Intrin::activemask() == Traits::Intrin::fullMask();
  ok &= Traits::Intrin::popc(Traits::Intrin::fullMask()) == 32;
  ok &= tile.threadRank() == lane % 8 && tile.size() == 8 &&
        tile.laneMask() == (uint64_t{0xff} << (lane & ~7));
  scratch[tid] = tid + 1;
  tile.sync();
  ok &= scratch[(tid & ~7) + 7] == uint32_t((tid & ~7) + 8);
  Traits::CoopAny anyBlock(block), anyWarp(warp), anyTile(tile),
      anyThread(thread);
  anyBlock.sync();
  anyWarp.sync();
  anyTile.sync();
  anyThread.sync();
  ok &= anyBlock.threadRank() == tid && anyBlock.size() == 128 &&
        anyWarp.threadRank() == lane && anyWarp.size() == 32 &&
        anyTile.threadRank() == lane % 8 && anyTile.size() == 8 &&
        anyThread.threadRank() == 0 && anyThread.size() == 1;
  Traits::CoopAny noop;
  noop.sync();
  ok &= noop.threadRank() == 0 && noop.size() == 1;
  ok &= checkParticipation(lane);
  ok &= checkTileOps<1>(lane);
  ok &= checkTileOps<2>(lane);
  ok &= checkTileOps<4>(lane);
  ok &= checkTileOps<8>(lane);
  ok &= checkTileOps<16>(lane);
  ok &= checkTileOps<32>(lane);
  ok &= coopTileContract<1>(scratch, tid);
  ok &= coopTileContract<2>(scratch, tid);
  ok &= coopTileContract<4>(scratch, tid);
  ok &= coopTileContract<8>(scratch, tid);
  ok &= coopTileContract<16>(scratch, tid);
  ok &= coopTileContract<32>(scratch, tid);
  block.sync();

  const flagcxLaneMask_t masks[] = {
      0xffffu, 0x55555555u, 0x25u, 0x80000001u, 1u, Traits::Intrin::fullMask()};
  for (unsigned i = 0; i < sizeof(masks) / sizeof(masks[0]); ++i) {
    const flagcxLaneMask_t mask = masks[i];
    Traits::CoopLanes lanes(mask);
    const auto declared = lanes.laneMask();
    ok &= declared == mask;
    if (canParticipate(declared, mask, lane)) {
      Traits::CoopAny original(lanes), copied(original);
      scratch[tid] = 128 * i + tid + 1;
      copied.sync();
      int last = 31;
      while ((mask & (flagcxLaneMask_t{1} << last)) == 0)
        --last;
      ok &= copied.threadRank() ==
                Traits::Intrin::popc(mask & Traits::Intrin::lanemaskLt()) &&
            copied.size() == Traits::Intrin::popc(mask) &&
            scratch[(tid / 32) * 32 + last] ==
                128 * i + (tid / 32) * 32 + last + 1;
      copied.sync();
#ifdef COMPILE_KERNEL
      ok &= flagcxCoopGetLaneMask(flagcxCoopLanes(mask)) == mask;
#endif
      if (mask == 0x25u || mask == 0x80000001u)
        ok &= checkSparseOps(lanes, lane, last);
    }
    warp.sync();
  }
  block.sync();
  if (tid < 32) {
    Traits::CoopTileSpan span(0, 1, 0);
    Traits::CoopAny anySpan(span);
    anySpan.sync();
    ok &= anySpan.threadRank() == tid && anySpan.size() == 32;
  }
  block.sync();
  for (int id = 0; id < 2; ++id) {
    if (tid >= 32 && tid < 96) {
      Traits::CoopTileSpan span(1, 2, id);
      Traits::CoopAny original(span), copied(original), assigned;
      assigned = copied;
      scratch[tid] = id * 128 + tid + 1;
      assigned.sync();
      ok &= assigned.threadRank() == tid - 32 && assigned.size() == 64 &&
            scratch[95] == uint32_t(id * 128 + 96);
      assigned.sync();
    }
    block.sync();
  }

  // IR objects can be copied through opaque storage. Queries must describe
  // the calling thread even when thread 0 constructed the stored group.
  FLAGCX_SCRATCHPAD_MEMORY uint64_t coopStorage[3];
  if (tid == 0) {
    Traits::CoopAny source(block);
    const unsigned char *srcBytes = (const unsigned char *)&source;
    unsigned char *dstBytes = (unsigned char *)coopStorage;
    for (unsigned i = 0; i < sizeof(source); ++i)
      dstBytes[i] = srcBytes[i];
  }
  block.sync();
  Traits::CoopAny fromStorage;
  const unsigned char *srcBytes = (const unsigned char *)coopStorage;
  unsigned char *dstBytes = (unsigned char *)&fromStorage;
  for (unsigned i = 0; i < sizeof(fromStorage); ++i)
    dstBytes[i] = srcBytes[i];
  ok &= fromStorage.threadRank() == tid && fromStorage.size() == 128;
  fromStorage.sync();
  ok &= Ops::broadcast(warp, uint32_t(lane), 3) == 3;
  ok &= Ops::reduce(warp, uint32_t(lane + 1), Sum{}) == 528;
  Traits::Intrin::threadfenceDevice();
  Traits::Intrin::threadfenceSystem();
  Traits::Intrin::spinBackoff(1);
  const uint64_t t0 = Traits::Clock::now();
  Traits::Intrin::spinBackoff(2);
  ok &= Traits::Clock::elapsedTicks(t0, Traits::Clock::now()) > 0;

  if (tid == 0) {
    ok &= atomicContract<uint32_t, flagcxDeviceScopeSystem>(word32);
    ok &= atomicContract<uint64_t, flagcxDeviceScopeSystem>(word64);
    ok &= atomicContract<uint32_t, flagcxDeviceScopeDevice>(word32);
    ok &= atomicContract<uint64_t, flagcxDeviceScopeDevice>(word64);
    ok &= atomicContract<uint32_t, flagcxDeviceScopeBlock>(word32);
    ok &= atomicContract<uint64_t, flagcxDeviceScopeBlock>(word64);
    ok &= atomicContract<uint32_t, flagcxDeviceScopeThread>(word32);
    ok &= atomicContract<uint64_t, flagcxDeviceScopeThread>(word64);
    Atomic::store(word32, uint32_t{0}, flagcxDeviceMemoryOrderRelease);
    Atomic::store(word64, uint64_t{0}, flagcxDeviceMemoryOrderRelease);
  }
  block.sync();
  Atomic::fetchAdd(word32, uint32_t{1}, flagcxDeviceMemoryOrderAcqRel);
  Atomic::fetchAdd(word64, uint64_t{1}, flagcxDeviceMemoryOrderAcqRel);
  block.sync();
  ok &= Atomic::load(word32, flagcxDeviceMemoryOrderAcquire) == 128;
  ok &= Atomic::load(word64, flagcxDeviceMemoryOrderAcquire) == 128;

  // Exercise aligned, unaligned and non-word-sized cooperative copies.
  FLAGCX_SCRATCHPAD_MEMORY unsigned char src[67], dst[67];
  for (int i = tid; i < 67; i += 128)
    src[i] = static_cast<unsigned char>(i + 1);
  block.sync();
  Ops::copy(block, dst, src, 67);
  block.sync();
  for (int i = tid; i < 67; i += 128)
    ok &= dst[i] == src[i];
  block.sync();
  for (int i = tid; i < 67; i += 128)
    dst[i] = 0;
  block.sync();
  Ops::copy(block, dst + 1, src + 1, 63);
  block.sync();
  for (int i = tid; i < 63; i += 128)
    ok &= dst[i + 1] == src[i + 1];
  if (tid == 0)
    ok &= dst[0] == 0 && dst[64] == 0;
  if (tid == 0) {
    scratch[0] = 1;
    uint32_t local = 0;
    Ops::copy<uint32_t, Scalar, Scalar, flagcxDeviceMemoryScratchpad,
              flagcxDeviceMemoryLocal>(thread, &local, scratch, 1);
    ok &= local == 1;
  }
  result[tid] = ok ? 0 : 1;
}

enum class PpuAtomicCase { Load, Store, Add, Sub, Cas, Exchange, Max, Or, And };

template <typename T>
FLAGCX_GLOBAL_FUNC void testPpuAtomicCase(T *word, uint32_t *result,
                                               PpuAtomicCase operation) {
  Atomic::store(word, T{5}, flagcxDeviceMemoryOrderRelease);
  bool ok = true;
  T finalValue = 5;
  switch (operation) {
    case PpuAtomicCase::Load:
      ok = Atomic::load(word, flagcxDeviceMemoryOrderAcquire) == T{5};
      break;
    case PpuAtomicCase::Store:
      Atomic::store(word, T{9}, flagcxDeviceMemoryOrderRelease);
      finalValue = 9;
      break;
    case PpuAtomicCase::Add:
      ok = Atomic::fetchAdd(word, T{3}, flagcxDeviceMemoryOrderAcqRel) == T{5};
      finalValue = 8;
      break;
    case PpuAtomicCase::Sub:
      ok = Atomic::fetchSub(word, T{2}, flagcxDeviceMemoryOrderRelaxed) == T{5};
      finalValue = 3;
      break;
    case PpuAtomicCase::Cas: {
      T expected = 5;
      ok = Atomic::compareExchange(word, expected, T{9},
                                   flagcxDeviceMemoryOrderAcqRel);
      expected = 0;
      ok &= !Atomic::compareExchange(word, expected, T{7},
                                     flagcxDeviceMemoryOrderAcqRel);
      ok &= expected == T{9};
      finalValue = 9;
      break;
    }
    case PpuAtomicCase::Exchange:
      ok = Atomic::exchange(word, T{9}, flagcxDeviceMemoryOrderAcqRel) == T{5};
      finalValue = 9;
      break;
    case PpuAtomicCase::Max:
      ok = Atomic::fetchMax(word, T{9}, flagcxDeviceMemoryOrderAcqRel) == T{5};
      ok &=
          Atomic::fetchMax(word, T{7}, flagcxDeviceMemoryOrderRelaxed) == T{9};
      finalValue = 9;
      break;
    case PpuAtomicCase::Or:
      ok = Atomic::fetchOr(word, T{8}, flagcxDeviceMemoryOrderSeqCst) == T{5};
      finalValue = 13;
      break;
    case PpuAtomicCase::And:
      ok = Atomic::fetchAnd(word, T{3}, flagcxDeviceMemoryOrderSeqCst) == T{5};
      finalValue = 1;
      break;
  }
  ok &= Atomic::load(word, flagcxDeviceMemoryOrderAcquire) == finalValue;
  result[0] = ok ? 0 : 1;
  result[1] = static_cast<uint32_t>(finalValue);
}

#define SDK_CHECK(call)                                                        \
  do {                                                                         \
    hggcError_t err = (call);                                                  \
    if (err != hggcSuccess) {                                                  \
      fprintf(stderr, "%s: %s\n", #call, hggcGetErrorString(err));             \
      return 1;                                                                \
    }                                                                          \
  } while (0)

template <typename T>
int runPpuAtomicCase(bool hostMapped, PpuAtomicCase operation) {
  T *word = nullptr, *deviceWord = nullptr;
  uint32_t *result = nullptr;
  SDK_CHECK(hggcSetDevice(0));
  if (hostMapped) {
    SDK_CHECK(hggcHostAlloc(reinterpret_cast<void **>(&word), sizeof(T),
                            hggcHostAllocMapped));
    SDK_CHECK(hggcHostGetDevicePointer(reinterpret_cast<void **>(&deviceWord),
                                       word, 0));
  } else {
    SDK_CHECK(hggcMalloc(reinterpret_cast<void **>(&word), sizeof(T)));
    deviceWord = word;
  }
  SDK_CHECK(
      hggcMalloc(reinterpret_cast<void **>(&result), 2 * sizeof(uint32_t)));
  SDK_CHECK(hggcMemset(result, 0xff, 2 * sizeof(uint32_t)));
  testPpuAtomicCase<T><<<1, 1>>>(deviceWord, result, operation);
  SDK_CHECK(hggcGetLastError());
  SDK_CHECK(hggcDeviceSynchronize());
  uint32_t outcome[2] = {};
  SDK_CHECK(
      hggcMemcpy(outcome, result, sizeof(outcome), hggcMemcpyDeviceToHost));
  const bool ok = outcome[0] == 0 &&
                  (!hostMapped || __atomic_load_n(word, __ATOMIC_ACQUIRE) ==
                                      static_cast<T>(outcome[1]));
  SDK_CHECK(hggcFree(result));
  if (hostMapped) {
    SDK_CHECK(hggcFreeHost(word));
  } else {
    SDK_CHECK(hggcFree(word));
  }
  printf("PPU atomic case: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

static int checkCoopRejection(const char *name, bool reduce) {
  const char *names[] = {"mask", "low", "high",     "block",
                         "span", "any", "external", "trap"};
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

  SDK_CHECK(hggcSetDevice(0));
  uint32_t values[32] = {};
  SDK_CHECK(hggcMalloc(reinterpret_cast<void **>(&output), sizeof(values)));
  rejectCoop<<<1, 32>>>(test, reduce, true, output);
  SDK_CHECK(hggcGetLastError());
  SDK_CHECK(hggcDeviceSynchronize());
  SDK_CHECK(hggcMemcpy(values, output, sizeof(values), hggcMemcpyDeviceToHost));
  for (uint32_t v : values)
    if (v != (reduce ? 496u : 5u))
      return 1;
  rejectCoop<<<1, 32>>>(test, reduce, false, output);
  SDK_CHECK(hggcGetLastError());
  const hggcError_t err = hggcDeviceSynchronize();
  if (err == hggcSuccess || err == hggcErrorNotReady)
    return 1;
  // Compare with an explicit trap in a separate process on the same SDK.
  std::fprintf(stderr, "HGGC sync: %s\n", hggcGetErrorString(err));
  std::printf("%d\n", int(err));
  return 0;
}

#include "device_atomic_probe.h"

int main(int argc, char **argv) {
  if (argc == 3 && (std::strcmp(argv[1], "--reject-broadcast") == 0 ||
                    std::strcmp(argv[1], "--reject-reduce") == 0))
    return checkCoopRejection(argv[2],
                              std::strcmp(argv[1], "--reject-reduce") == 0);
  if (argc != 1) {
    const char *operations[] = {"load",     "store", "add", "sub", "cas",
                                "exchange", "max",   "or",  "and"};
    if (argc == 5 && strcmp(argv[1], "--atomic") == 0 &&
        (strcmp(argv[2], "host") == 0 || strcmp(argv[2], "device") == 0) &&
        (strcmp(argv[3], "32") == 0 || strcmp(argv[3], "64") == 0)) {
      for (unsigned i = 0; i < sizeof(operations) / sizeof(operations[0]);
           ++i) {
        if (strcmp(argv[4], operations[i]) != 0)
          continue;
        printf("PPU atomic case: memory=%s bits=%s operation=%s\n", argv[2],
               argv[3], argv[4]);
        fflush(stdout);
        const bool hostMapped = strcmp(argv[2], "host") == 0;
        return strcmp(argv[3], "32") == 0
                   ? runPpuAtomicCase<uint32_t>(hostMapped,
                                                static_cast<PpuAtomicCase>(i))
                   : runPpuAtomicCase<uint64_t>(hostMapped,
                                                static_cast<PpuAtomicCase>(i));
      }
    }
    fprintf(stderr,
            "Usage: %s [--atomic host|device 32|64 "
            "load|store|add|sub|cas|exchange|max|or|and]\n",
            argv[0]);
    return 1;
  }
  uint32_t *results = nullptr, *word32 = nullptr;
  uint64_t *word64 = nullptr;
  SDK_CHECK(hggcSetDevice(0));
  if (!atomicProbe::check())
    return 1;
  // The three-argument API uses the device's current pool. The four-argument
  // overload forwards to hggcMallocFromPoolAsync and requires an explicit pool.
  hggcStream_t allocationStream = nullptr;
  void *asyncBuffer = nullptr;
  SDK_CHECK(
      hggcStreamCreateWithFlags(&allocationStream, hggcStreamNonBlocking));
  SDK_CHECK(hggcMallocAsync(&asyncBuffer, 64, allocationStream));
  SDK_CHECK(hggcMemsetAsync(asyncBuffer, 0, 64, allocationStream));
  SDK_CHECK(hggcFreeAsync(asyncBuffer, allocationStream));
  SDK_CHECK(hggcStreamSynchronize(allocationStream));
  SDK_CHECK(hggcStreamDestroy(allocationStream));
  SDK_CHECK(
      hggcMalloc(reinterpret_cast<void **>(&results), 128 * sizeof(uint32_t)));
  SDK_CHECK(hggcMalloc(reinterpret_cast<void **>(&word32), sizeof(uint32_t)));
  SDK_CHECK(hggcMalloc(reinterpret_cast<void **>(&word64), sizeof(uint64_t)));
  // An unwritten result must fail even when the allocator returns zeroes.
  SDK_CHECK(hggcMemset(results, 0xff, 128 * sizeof(uint32_t)));
  testPpuTraits<<<1, 128>>>(results, word32, word64);
  SDK_CHECK(hggcGetLastError());
  SDK_CHECK(hggcDeviceSynchronize());
  uint32_t host[128];
  SDK_CHECK(hggcMemcpy(host, results, sizeof(host), hggcMemcpyDeviceToHost));
  bool ok = true;
  for (int i = 0; i < 128; ++i) {
    if (host[i] != 0) {
      fprintf(stderr, "PPU traits contract failed at thread %d\n", i);
      ok = false;
    }
  }
  ok &= Traits::Clock::elapsedNs(100, 1600, 1500000) == 1000;
  SDK_CHECK(hggcFree(results));
  SDK_CHECK(hggcFree(word32));
  SDK_CHECK(hggcFree(word64));
  printf("PPU SDK platform traits (128 threads): %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
