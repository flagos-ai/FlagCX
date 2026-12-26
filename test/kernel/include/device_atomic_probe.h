/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_TEST_DEVICE_ATOMIC_PROBE_H_
#define FLAGCX_TEST_DEVICE_ATOMIC_PROBE_H_

#include "device_api/platform_traits.h"
#include <cstdio>

namespace atomicProbe {
#if defined(USE_NVIDIA_ADAPTOR)
using Platform = NvidiaPlatform;
#define PROBE_RT(fn) cuda##fn
#elif defined(USE_PPU_ADAPTOR)
using Platform = PpuPlatform;
#define PROBE_RT(fn) hggc##fn
#elif defined(USE_MUSA_ADAPTOR)
using Platform = MusaPlatform;
#define PROBE_RT(fn) musa##fn
#elif defined(USE_METAX_ADAPTOR)
using Platform = MetaxPlatform;
#define PROBE_RT(fn) mc##fn
#elif defined(USE_DU_ADAPTOR)
using Platform = DuPlatform;
#define PROBE_RT(fn) hip##fn
#elif defined(USE_ILUVATAR_ADAPTOR)
using Platform = IluvatarPlatform;
#define PROBE_RT(fn) cuda##fn
#endif
using A = PlatformTraits<Platform>::Atomic;
constexpr int lanes = 128;

template <class T>
struct Results {
  T add, sub, winner, last, bits, flag;
  T oldAdd[lanes], oldSub[lanes], expected[lanes], previous[lanes];
  T payload[lanes], observed[lanes], won[lanes];
  int signedWord;
  unsigned passed;
};

template <class T>
__global__ void run(Results<T> *r) {
  const int i = FLAGCX_THREAD_IDX_X;
  const T id = T(i + 1);
  constexpr auto scope = flagcxDeviceScopeDevice;
  constexpr auto relaxed = flagcxDeviceMemoryOrderRelaxed;
  constexpr auto acquire = flagcxDeviceMemoryOrderAcquire;
  constexpr auto release = flagcxDeviceMemoryOrderRelease;
  constexpr auto both = flagcxDeviceMemoryOrderAcqRel;
  flagcxAtomic::Supported<Platform, AtomicOp::CompareExchange, T,
                          flagcxDeviceMemoryGlobal, scope, both>::require();
  if (i == 0) {
    A::store<T, scope>(&r->add, T(0xfffffffeu), relaxed);
    A::store<T, scope>(&r->sub, T(lanes), relaxed);
    A::store<T, scope>(&r->winner, T(0), relaxed);
    A::store<T, scope>(&r->last, T(0), relaxed);
    A::store<T, scope>(&r->bits, T(1), relaxed);
    A::store<T, scope>(&r->flag, T(23), release);
    A::store<int, scope>(&r->signedWord, -1, relaxed);
    const T high = T(1) << (sizeof(T) * 8 - 1);
    r->passed =
        A::fetchOr<T, scope>(&r->bits, high, both) == 1 &&
        A::fetchAnd<T, scope>(&r->bits, high, both) == T(high | 1) &&
        A::fetchSub<int, scope>(&r->signedWord, (-2147483647 - 1), both) == -1;
  }
  FLAGCX_DEVICE_SYNC_THREADS();
  r->oldAdd[i] = A::fetchAdd<T, scope>(&r->add, T(1), relaxed);
  r->oldSub[i] = A::fetchSub<T, scope>(&r->sub, T(1), relaxed);
  T expected = 0;
  r->won[i] = A::compareExchange<T, scope>(&r->winner, expected, id, both);
  r->expected[i] = expected;
  // The exchange chain publishes one unique payload per writer. The next
  // writer consumes it before any further barrier, without spinning.
  r->payload[i] = id + 1000;
  const T previous = A::exchange<T, scope>(&r->last, id, both);
  r->previous[i] = previous;
  r->observed[i] = previous && previous <= lanes
                       ? r->payload[previous - 1]
                       : A::load<T, scope>(&r->flag, acquire);
}

template <class T>
bool verify(const Results<T> &r) {
  const T base = T(0xfffffffeu);
  if (r.passed != 1 || r.signedWord != 2147483647 ||
      r.bits != T(T(1) << (sizeof(T) * 8 - 1)) || r.add != T(base + lanes) ||
      r.sub || !r.winner || r.winner > lanes || !r.last || r.last > lanes)
    return false;
  bool adds[lanes] = {}, subs[lanes] = {};
  // Follow the predecessor chain from the final writer. A permutation of
  // old values alone would also admit a disconnected cycle of exchanges.
  T writer = r.last;
  for (int step = 0; step < lanes; ++step) {
    if (!writer || writer > lanes)
      return false;
    writer = r.previous[writer - 1];
  }
  if (writer != 0)
    return false;
  for (int i = 0; i < lanes; ++i) {
    const T a = T(r.oldAdd[i] - base), s = T(r.oldSub[i] - 1),
            p = r.previous[i];
    const bool won = T(i + 1) == r.winner;
    if (a >= lanes || s >= lanes || p > lanes || adds[a] || subs[s] ||
        r.won[i] != T(won) || r.expected[i] != (won ? T(0) : r.winner) ||
        r.observed[i] != (p ? p + 1000 : 23))
      return false;
    adds[a] = subs[s] = true;
  }
  return true;
}

template <class T>
bool checkWidth() {
  Results<T> *device = nullptr, host = {};
  if (PROBE_RT(Malloc)(reinterpret_cast<void **>(&device), sizeof(host)) !=
      PROBE_RT(Success))
    return false;
  bool ok = PROBE_RT(Memset)(device, 0xff, sizeof(host)) == PROBE_RT(Success);
  if (ok) {
    run<T><<<1, lanes>>>(device);
    ok = PROBE_RT(DeviceSynchronize)() == PROBE_RT(Success) &&
         PROBE_RT(Memcpy)(&host, device, sizeof(host),
                          PROBE_RT(MemcpyDeviceToHost)) == PROBE_RT(Success) &&
         verify(host);
  }
  ok = PROBE_RT(Free)(device) == PROBE_RT(Success) && ok;
  std::printf("Atomic contention (%u-bit): %s\n", unsigned(sizeof(T) * 8),
              ok ? "PASS" : "FAIL");
  return ok;
}

inline bool check() {
#if defined(USE_ILUVATAR_ADAPTOR)
  static_assert(!flagcxAtomic::Capabilities<Platform>::supports(
                    AtomicOp::FetchAdd, 8, flagcxDeviceScopeDevice),
                "no i64 RMW");
  return checkWidth<uint32_t>();
#else
  return checkWidth<uint32_t>() && checkWidth<uint64_t>();
#endif
}
#undef PROBE_RT
} // namespace atomicProbe
#endif
