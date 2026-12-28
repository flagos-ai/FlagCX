/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#include "device_api/atomic_ops.h"
#include "device_api/comm_traits.h"
#include <cassert>
#include <climits>
#include <cstdio>

using namespace flagcxAtomic;

template <class P>
void matrix(unsigned ops32, unsigned ops64, int minScope, unsigned ordered) {
  // Independent masks in AtomicOp declaration order. Load / Store / RMW.
  const unsigned orders[] = {0x26, 0x2a, 0x3e};
  for (int op = 0; op < 9; ++op) {
    const auto action = static_cast<AtomicOp>(op);
    for (int order = -1; order <= 6; ++order)
      assert(validOrder(action, order) ==
             (order >= 0 && (orders[op < 2 ? op : 2] & (1u << order)) != 0));
    for (int scope = -1; scope <= 4; ++scope)
      for (int bytes = 1; bytes <= 16; bytes *= 2) {
        unsigned mask = bytes == 4 ? ops32 : bytes == 8 ? ops64 : 0;
        assert(Capabilities<P>::supports(action, bytes, scope) ==
               (scope >= minScope && scope <= 3 && (mask & (1u << op)) != 0));
        assert(Capabilities<P>::ordered(bytes) == ((ordered & bytes) != 0));
      }
    for (int intent = -1; intent <= 3; ++intent)
      assert(permits(action, intent) ==
             (intent == 0 || (intent == 2 && op == 0) ||
              (intent == 1 && op == 1)));
  }
}

struct Both {
  mutable unsigned signal = 19, counter = 7;
  void publishSignal(int peer, flagcxDevNet_SignalInc ra) const {
    assert(peer == 3 && ra.signal == 5);
    ++signal;
  }
  void publishSignal(int peer, flagcxDevNet_SignalAdd ra) const {
    assert(peer == 3 && ra.signal == 5);
    signal += ra.value;
  }
  void completeCounter(unsigned id, uint64_t delta) const {
    assert(id == 9 && delta == 1 && signal == 24);
    ++counter;
  }
};
struct OnlyCounter {
  mutable unsigned n = 11;
  void completeCounter(unsigned, uint64_t delta) const { n += delta; }
};

#ifdef NEGATIVE_ATOMIC
void rejectUnsupported() {
  using Op = AtomicOp;
  constexpr auto global = flagcxDeviceMemoryGlobal;
  constexpr auto device = flagcxDeviceScopeDevice;
  constexpr auto relaxed = flagcxDeviceMemoryOrderRelaxed;
#if NEGATIVE_ATOMIC == 1
  Supported<IluvatarPlatform, Op::FetchAdd, uint64_t, global, device,
            relaxed>::require();
#elif NEGATIVE_ATOMIC == 2
  Supported<IluvatarPlatform, Op::Exchange, uint32_t, global,
            flagcxDeviceScopeSystem, relaxed>::require();
#elif NEGATIVE_ATOMIC == 3
  Supported<AscendPlatform, Op::CompareExchange, uint32_t, global, device,
            relaxed>::require();
#elif NEGATIVE_ATOMIC == 4
  Supported<KunlunxinPlatform, Op::FetchAdd, uint64_t, global, device,
            relaxed>::require();
#elif NEGATIVE_ATOMIC == 5
  Supported<EnflamePlatform, Op::Load, uint32_t, global, device,
            relaxed>::require();
#elif NEGATIVE_ATOMIC == 6
  Supported<PpuPlatform, Op::Load, uint32_t, global, device,
            flagcxDeviceMemoryOrderRelease>::require();
#elif NEGATIVE_ATOMIC == 7
  Supported<NvidiaPlatform, Op::Store, uint32_t, flagcxDeviceMemoryLocal,
            device, relaxed>::require();
#endif
}
#endif

int main() {
  uint64_t word = 0;
  auto rw = flagcxDeviceMemoryAccessIntentReadWrite;
  assert(validSlot(&word, 8, AtomicOp::FetchAdd, rw));
  assert(!validSlot(&word, 7, AtomicOp::FetchAdd, rw));
  assert(!validSlot(&word, 8, AtomicOp::Exchange,
                    flagcxDeviceMemoryAccessIntentWriteOnly));
  assert(!validSlot(
      reinterpret_cast<uint64_t *>(reinterpret_cast<char *>(&word) + 1), 8,
      AtomicOp::Load, rw));
  matrix<NvidiaPlatform>(511, 511, 0, 0);
  matrix<PpuPlatform>(511, 511, 0, 0);
  matrix<MusaPlatform>(511, 511, 0, 0);
  matrix<DuPlatform>(255, 255, 0, 0);
  matrix<MetaxPlatform>(255, 255, 1, 0);
  matrix<IluvatarPlatform>(252, 0, 1, 12);
  matrix<AscendPlatform>(0, 0, 0, 12);
  matrix<KunlunxinPlatform>(0, 0, 0, 8);
  matrix<EnflamePlatform>(0, 0, 0, 0);
  assert(additiveInverse(INT_MIN) == INT_MIN &&
         additiveInverse(INT64_MIN) == INT64_MIN);
  assert(additiveInverse(5u) == UINT_MAX - 4);
  static_assert(Supported<PpuPlatform, AtomicOp::FetchMax, uint64_t,
                          flagcxDeviceMemoryGlobal, flagcxDeviceScopeSystem,
                          flagcxDeviceMemoryOrderAcqRel>::value,
                "max");
  static_assert(!Supported<PpuPlatform, AtomicOp::Load, uint64_t,
                           flagcxDeviceMemoryGlobal, flagcxDeviceScopeDevice,
                           flagcxDeviceMemoryOrderRelease>::value,
                "load order");
  static_assert(!Supported<NvidiaPlatform, AtomicOp::Store, uint32_t,
                           flagcxDeviceMemoryLocal, flagcxDeviceScopeDevice,
                           flagcxDeviceMemoryOrderRelease>::value,
                "local");
  static_assert(!Supported<NvidiaPlatform, AtomicOp::Exchange, uint32_t,
                           flagcxDeviceMemoryScratchpad, flagcxDeviceScopeBlock,
                           flagcxDeviceMemoryOrderRelease>::value,
                "scratchpad");
  static_assert(!Supported<DuPlatform, AtomicOp::FetchAdd, float,
                           flagcxDeviceMemoryGlobal, flagcxDeviceScopeDevice,
                           flagcxDeviceMemoryOrderRelaxed>::value,
                "float");
  struct NoHooks {
  } none;
  flagcxDevNet_None no{};
  applyPutActions(none, 3, no, no);
  Both b;
  applyPutActions(b, 3, flagcxDevNet_SignalInc{5}, no);
  applyPutActions(b, 3, flagcxDevNet_SignalAdd{5, 4},
                  flagcxDevNet_CounterInc{9});
  assert(b.signal == 24 && b.counter == 8);
  OnlyCounter fused;
  for (int i = 0; i < 13; ++i)
    applyPutActions(fused, 3, no, flagcxDevNet_CounterInc{9});
  assert(fused.n == 24);
  std::puts("Atomic and explicit completion contracts passed");
}
