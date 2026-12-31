/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#include "device_api/flagcx_device.h"
#include "device_barrier_probe.h"
#include <atomic>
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

// A cannot call wait until B completes sync. B cannot enter sync until
// A returns from arrive. This distinguishes deferred publication from an
// arrive that incorrectly blocks for peer participation.
static void testIndependentArrival() {
  uint64_t inbox[2][2] = {};
  uint64_t *peers[] = {inbox[0], inbox[1]};
  uint64_t epochs[2] = {};
  std::promise<void> arrived, completed;
  auto run = [&](int rank) {
    Api::Comm dc{};
    dc.epochBuffer = &epochs[rank];
    dc.barrierPeers = peers;
    dc.nBarriers = 1;
    Intra bar(Coop{}, dc, Api::Team{2, rank, 1}, 0);
    if (rank == 0) {
      bar.arrive(flagcxDeviceMemoryOrderRelease);
      arrived.set_value();
      completed.get_future().wait();
      bar.wait(flagcxDeviceMemoryOrderAcquire);
    } else {
      arrived.get_future().wait();
      bar.sync();
      completed.set_value();
    }
  };
  auto first = std::async(std::launch::async, run, 0);
  auto second = std::async(std::launch::async, run, 1);
  for (auto *worker : {&first, &second}) {
    assert(worker->wait_for(std::chrono::seconds(5)) ==
           std::future_status::ready);
    worker->get();
  }
  assert(epochs[0] == 1 && epochs[1] == 1);
}

// Two independent callers in one group must see the same observation even
// when the leader publishes before the other lane resumes.
static void testGroupFollow() {
  struct Pair {
    std::atomic<unsigned> *phase;
    int lane;
    int threadRank() const { return lane; }
    int size() const { return 2; }
    void sync() const {
      unsigned i = phase->fetch_add(1);
      while (phase->load() < (i | 1u) + 1)
        std::this_thread::yield();
    }
  };
  std::atomic<unsigned> phase{0};
  Api::Comm dc{};
  uint64_t signal = 10, shadow = 5;
  dc.signalCount = dc.contextCount = 1;
  dc.shadowBuffer = &shadow;
  dc.signalBuffer = &signal;
  Api::Net net(dc, 0);
  auto run = [&](int lane) {
    uint64_t before = 0, delta = 0;
    net.waitSignalFollowShadow(Pair{&phase, lane}, 0, uint64_t{2}, &before,
                               &delta, 64, flagcxDeviceMemoryOrderAcquire);
    assert(before == 5 && delta == 5);
  };
  auto a = std::async(std::launch::async, run, 0);
  auto b = std::async(std::launch::async, run, 1);
  for (auto *worker : {&a, &b}) {
    assert(worker->wait_for(std::chrono::seconds(5)) ==
           std::future_status::ready);
    worker->get();
  }
  assert(shadow == 10);
}

static void testFollowShadow() {
  Api::Comm dc{};
  uint64_t signal = 10, shadow = 5;
  dc.signalCount = dc.contextCount = 1;
  dc.shadowBuffer = &shadow;
  dc.signalBuffer = &signal;
  Api::Net net(dc, 0);
  uint64_t before = 0, delta = 0;
  auto follow = [&](uint64_t n) {
    net.waitSignalFollowShadow(Coop{}, 0, n, &before, &delta, 64,
                               flagcxDeviceMemoryOrderAcquire);
  };
  follow(2);
  assert(before == 5 && delta == 5 && shadow == 10);
  follow(0);
  assert(before == 10 && !delta && shadow == 10);
  signal = 13;
  net.waitSignalFollowShadow<Coop, uint64_t>(Coop{}, 0, 1, nullptr, nullptr, 64,
                                             flagcxDeviceMemoryOrderAcquire);
  assert(shadow == 13);
}

int main() {
  testIndependentArrival();
  testGroupFollow();
  testFollowShadow();
  using namespace flagcxCompletion;
  static_assert(before32(0, half32 - 1) && !before32(half32 - 1, 0), "window");
  static_assert(ambiguous32(0, half32) && ambiguous32(half32, 0), "half");
  static_assert(!before32(0, half32 + 1) && before32(half32 + 1, 0), "old");
  static_assert(before32(UINT32_MAX, 0) && !before32(0, UINT32_MAX), "wrap");
  static_assert(distance(uint32_t(2), UINT32_MAX) == 3, "wrapped delta");
  CheckTeam<flagcxTeamTagIntra, true>{};
  CheckTeam<flagcxTeamTagInter, false>{};
  CheckTeam<flagcxTeamTagWorld, false>{};
  Api::Comm dc{};
  Api::Team team{1, 0, 1};
  uint64_t epoch = 0;
  uint64_t *peers[] = {&epoch};
  dc.nBarriers = 1;
  dc.barrierPeers = peers;
  if (Intra(Coop{}, dc, team, 0).valid())
    return 1;
  dc.epochBuffer = &epoch;
  for (unsigned bad : {1u, UINT32_MAX}) {
    Intra invalid(Coop{}, dc, team, bad);
    invalid.sync();
    if (invalid.valid() || epoch != 0)
      return 1;
  }
  peers[0] = nullptr;
  if (Intra(Coop{}, dc, team, 0).valid())
    return 1;
  peers[0] = &epoch;
  Intra(Coop{}, dc, team, 0).sync();
  if (epoch != 1)
    return 1;
  testIntraBarrier<2>();
  testIntraBarrier<4>();
  std::puts("Barrier API and INTRA peer notification PASS");
}
