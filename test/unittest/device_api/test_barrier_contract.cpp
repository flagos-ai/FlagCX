/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#include "device_api/flagcx_device.h"
#include "device_barrier_probe.h"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <future>
#include <thread>
#include <type_traits>

template <class T>
auto hasArrive(int) -> decltype(&T::arrive, std::true_type{});
template <class T>
std::false_type hasArrive(...);
template <class T>
auto hasWait(int) -> decltype(&T::wait, std::true_type{});
template <class T>
std::false_type hasWait(...);

template <class T, bool split>
struct CheckBarrier {
  static_assert(decltype(hasArrive<T>(0))::value == split, "unexpected arrive");
  static_assert(decltype(hasWait<T>(0))::value == split, "unexpected wait");
  static_assert(std::is_member_function_pointer<decltype(&T::sync)>::value,
                "missing sync");
};
template <class Tag, bool split>
struct CheckTeam
    : CheckBarrier<flagcxDevBarrier<Tag, flagcxCoopBlock>, split>,
      CheckBarrier<DeviceAPI::Barrier<Tag, flagcxCoopBlock>, split> {};

struct CpuPlatform {};
template <>
struct PlatformTraits<CpuPlatform> : PlatformTraits<DefaultPlatform> {
  struct Intrin : PlatformTraits<DefaultPlatform>::Intrin {
    static void spinBackoff(int) { std::this_thread::yield(); }
  };
};
using Api = CommTraits<DefaultBackend<CpuPlatform>>;
using Coop = Api::CoopThread;
using Intra = Api::Barrier<flagcxTeamTagIntra, Coop>;

struct SyncOnly {
  void sync(flagcxDeviceMemoryOrder_t) {}
};

struct EmptyBarrier {
  void arrive(flagcxDeviceMemoryOrder_t) {}
  void wait(flagcxDeviceMemoryOrder_t) {}
  void sync(flagcxDeviceMemoryOrder_t) {}
};

template <int Ranks>
static void testIntraBarrier() {
  uint64_t inbox[Ranks][2 * Ranks] = {};
  uint64_t *peers[Ranks];
  for (int rank = 0; rank < Ranks; ++rank)
    peers[rank] = inbox[rank];
  uint64_t epochs[Ranks][2] = {};
  uint64_t words[Ranks][4] = {};
  EmptyBarrier empty;
  SyncOnly syncOnly;
  assert(!flagcxProbeIntraBarrier<Api>(Coop{}, syncOnly, 0, Ranks, words[0],
                                       words[1], std::false_type{}));
  assert(!flagcxProbeIntraBarrier<Api>(Coop{}, empty, 0, Ranks, words[0],
                                       words[1], std::true_type{}));
  auto run = [&](int rank) {
    Api::Comm dc{};
    dc.epochBuffer = epochs[rank];
    dc.barrierPeers = peers;
    dc.nBarriers = 2;
    Api::Team team{Ranks, rank, 1};
    Intra bar(Coop{}, dc, team, 1);
    assert(flagcxProbeIntraBarrier<Api>(Coop{}, bar, rank, Ranks, words[rank],
                                        words[(rank + 1) % Ranks],
                                        std::false_type{}));
    bar.sync();
    assert(flagcxProbeIntraBarrier<Api>(Coop{}, bar, rank, Ranks, words[rank],
                                        words[(rank + 1) % Ranks],
                                        std::true_type{}));
    flagcxProbeIntraArrival<Api>(Coop{}, bar, rank, words[rank],
                                 rank < 2 ? words[1 - rank] : nullptr);
  };
  std::future<void> workers[Ranks];
  for (int rank = 0; rank < Ranks; ++rank)
    workers[rank] = std::async(std::launch::async, run, rank);
  for (auto &worker : workers) {
    assert(worker.wait_for(std::chrono::seconds(5)) ==
           std::future_status::ready);
    worker.get();
  }
  for (auto &epoch : epochs)
    assert(epoch[0] == 0 && epoch[1] == 7);

  // Both directions can complete on a coherent CPU. Check the actual inboxes:
  // the initiator receives ACK and the responder receives READY.
  for (int a = 0; a < 2; ++a) {
    const int slot = 2 * a + 1;
    assert(words[a][slot] == 0xacce0000u + a);
    assert(words[1 - a][slot] == 0xf1a00000u + a);
    for (int rank = 2; rank < Ranks; ++rank)
      assert(words[rank][slot] == 0);
  }
}

int main() {
  CheckTeam<flagcxTeamTagIntra, true>{};
  CheckTeam<flagcxTeamTagInter, false>{};
  CheckTeam<flagcxTeamTagWorld, false>{};
  testIntraBarrier<2>();
  testIntraBarrier<4>();
  std::puts("Barrier API and INTRA peer notification PASS");
}
