/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

// Host-only S16 protocol test. A separate MPI communicator stands in for a
// device team so its blocking barrier cannot match the host control traffic.
#include "device_api_barrier.h"
#include <cassert>
#include <cstring>
#include <functional>
#include <thread>

struct MockDevice {
  std::function<void()> pending;
  int reads = 0;
  flagcxResult_t copyStatus = flagcxSuccess, drainStatus = flagcxSuccess;

  flagcxResult_t deviceMemset(void *dst, int value, size_t bytes, int, void *) {
    std::memset(dst, value, bytes);
    return flagcxSuccess;
  }
  flagcxResult_t deviceMemcpy(void *dst, void *src, size_t bytes, int, void *) {
    assert(!pending);
    ++reads;
    if (copyStatus != flagcxSuccess)
      return copyStatus;
    assert(bytes == 4 * sizeof(int));
    for (int i = 0; i < 4; ++i)
      assert(static_cast<int *>(dst)[i] == -1);
    pending = [=] { std::memcpy(dst, src, bytes); };
    return flagcxSuccess;
  }
  flagcxResult_t streamSynchronize(void *) {
    if (pending) {
      pending();
      pending = nullptr;
      return drainStatus;
    }
    return flagcxSuccess;
  }
};

struct Resources {
  MockDevice *devHandle;
  int *devResults;
  void *stream = nullptr;
  MPI_Comm group = MPI_COMM_WORLD;
  int barrierResults[4] = {};
  struct Comm {
    int *localRankToRank;
    int localRank, localRanks;
  } *comm = nullptr;

  void check(flagcxResult_t result) {
    assert(result == flagcxSuccess);
    // Like the real session, check() must not run on just the early members.
    MPI_Barrier(group);
  }
};

// Keep the fault kind separate from the concurrent selector (index == -1).
struct BarrierFault {
  enum Kind { None, SingleIndex, ConcurrentOnly, MissingResult };
  Kind kind = None;
  int target = -1; // single index, or active rail (-1 for the regular probe)

  bool skipsAll(int index, int activeRail) const {
    if (kind == SingleIndex)
      return index >= 0 && index == target;
    return kind == ConcurrentOnly && index < 0 && activeRail == target;
  }

  int operator()(int index, int activeRail,
                 std::vector<MPI_Request> &done) const {
    if (!skipsAll(index, activeRail))
      return flagcxTestPollDone(index, activeRail, done);
    // Only a fully bypassed launch can send DONE without the late member.
    // The MPI subprocess watchdog bounds a missing notification.
    int early = MPI_UNDEFINED;
    MPI_Waitany(static_cast<int>(done.size()), done.data(), &early,
                MPI_STATUS_IGNORE);
    return early;
  }
};

// Exercise the real reporter twice. The first pass also probes each rail
// alone. No other rail may release that barrier or write to its own slots.
static void testInterIsolation(Resources &resources, int rank, int size,
                               BarrierFault fault,
                               const char *wrongTeam = nullptr) {
  const int rails = size / 2;
  const int rail = rank % rails, node = rank / rails;
  int color = rail;
  if (wrongTeam) {
    assert(size == 4);
    // WORLD or crossed node pairs {0,3} and {1,2}.
    color = std::strcmp(wrongTeam, "world") == 0 ? 0 : rail ^ node;
  }
  MPI_Comm hardware;
  MPI_Comm_split(resources.group, color, rank, &hardware);
  DeviceApiBarrierReporter reporter;
  for (int round = 0; round < 2; ++round) {
    int launches = 0;
    auto launch = [&](int index) {
      const bool isolated = launches == 5;
      assert(index == (isolated ? -1 : launches - 1));
      ++launches;
      if (wrongTeam && isolated) {
        // Bound an intentionally unmatched collective within this subprocess.
        MPI_Request pending;
        MPI_Ibarrier(hardware, &pending);
        int done = 0;
        const double until = MPI_Wtime() + 1.0;
        while (!done && MPI_Wtime() < until)
          MPI_Test(&pending, &done, MPI_STATUS_IGNORE);
        if (!done) {
          std::fprintf(stderr, "isolated INTER timeout team=%s rail=%d\n",
                       wrongTeam, rail);
          std::fflush(stderr);
          MPI_Abort(resources.group, 1);
        }
      } else if (!fault.skipsAll(index, isolated ? rail : -1)) {
        MPI_Barrier(hardware);
      }
      for (int i = 0; i < 4; ++i)
        if ((index < 0 || index == i) &&
            !(isolated && fault.kind == BarrierFault::MissingResult &&
              rank == 1 && i == 3))
          resources.devResults[i] = 1;
      return flagcxSuccess;
    };
    bool ok =
        flagcxTestBarrierCase(resources, reporter, "S16_INTER_SYNC", rank,
                              round, {rail, node, 2, rails}, launch, fault);
    assert(launches == (round == 0 && rails > 1 ? 6 : 5));
    assert(ok == (fault.kind == BarrierFault::None || round != 0));
  }
  assert(reporter.finish("test_device_ir_unified_inter", rank, 2) ==
         (fault.kind == BarrierFault::None));
  MPI_Comm_free(&hardware);
}

#ifdef USE_ASCEND_ADAPTOR
static void testAscendCompletion(Resources &resources, int rank, int size,
                                 const char *fault) {
  if (std::strcmp(fault, "rails") == 0) {
    assert(size == 4);
    testInterIsolation(resources, rank, size, {});
    // Five regular probes per round plus both rails in the first round.
    assert(resources.devHandle->reads == 12);
    return;
  }
  assert(size == 2);
  MPI_Comm hardware;
  MPI_Comm_dup(resources.group, &hardware);
  DeviceApiBarrierReporter reporter;
  auto launch = [&](int index) {
    // In round zero, member zero is late for both -1 and 2. Only the
    // rejected rank returns success without entering the device barrier.
    if ((rank == 0 && index == -1 && std::strcmp(fault, "late") == 0) ||
        (rank == 1 && index == 2 && std::strcmp(fault, "early") == 0))
      return flagcxSuccess;
    MPI_Barrier(hardware);
    for (int i = 0; i < 4; ++i)
      resources.devResults[i] = index < 0 || index == i;
    if (rank == 0 && index == -1) {
      if (std::strcmp(fault, "gather") == 0)
        resources.devResults[3] = 0;
      if (std::strcmp(fault, "copy") == 0)
        resources.devHandle->copyStatus = flagcxSystemError;
      if (std::strcmp(fault, "drain") == 0)
        resources.devHandle->drainStatus = flagcxSystemError;
    }
    if (rank == 0 && index == 1 && std::strcmp(fault, "extra") == 0)
      resources.devResults[3] = 1;
    return flagcxSuccess;
  };
  const bool ok = flagcxTestBarrierCase(resources, reporter, "S16_WORLD_SYNC",
                                        rank, 0, {0, rank, size}, launch);
  // A stray write is a normal grading error. All other faults must abort.
  assert(std::strcmp(fault, "extra") == 0 && !ok);
  assert(resources.devHandle->reads == 5);
  MPI_Comm_free(&hardware);
}
#endif

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  MockDevice device;
  int results[64] = {};
  Resources resources{&device, results};
#ifdef USE_ASCEND_ADAPTOR
  if (argc == 3 && std::strcmp(argv[1], "ascend") == 0) {
    testAscendCompletion(resources, rank, size, argv[2]);
    MPI_Finalize();
    return 0;
  }
#endif
  const bool mismatch =
      argc > 1 && std::strcmp(argv[1], "mismatched-skip") == 0;
  if (mismatch) {
    // A rank-local CI override must fail before any team starts a probe.
    setenv("FLAGCX_CI_UNIFIED_IR_SKIP_S16", rank == 0 ? "1" : "0", 1);
  }
  if (mismatch || (argc > 1 && std::strcmp(argv[1], "schedule") == 0)) {
    // Run the same size-independent schedule and reporters as the CI binaries.
    int first = 0, graded = 0, launches = 0;
    Resources::Comm comm{&first, rank, size};
    resources.comm = &comm;
    MPI_Comm hardware;
    MPI_Comm_dup(resources.group, &hardware);
    auto launch = [&](void *, int *out, int index, void *) {
      assert(index == launches % 5 - 1);
      ++launches;
      MPI_Barrier(hardware);
      for (int i = 0; i < 4; ++i)
        out[i] = index < 0 || index == i;
      return flagcxSuccess;
    };
    auto sync = [&](void *ptr, int *out, bool, int index, void *stream) {
      return launch(ptr, out, index, stream);
    };
    assert(flagcxTestIntraBarriers(resources, nullptr, rank, size, 2, graded,
                                   sync, launch));
    assert(graded == 1 && launches == 2 * size * 3 * 5);
    launches = 0;
    assert(flagcxTestInterBarriers(resources, nullptr, rank, size, 1,
                                   {0, rank, size, 1}, sync));
    assert(launches == size * 2 * 5);
    MPI_Comm_free(&hardware);
    MPI_Finalize();
    return 0;
  }
  if (argc > 1) {
    testInterIsolation(resources, rank, size, {}, argv[1]);
    MPI_Finalize();
    return 0;
  }
  testInterIsolation(resources, rank, size, {});
  if (size == 4) {
    testInterIsolation(resources, rank, size, {BarrierFault::MissingResult});
    testInterIsolation(resources, rank, size,
                       {BarrierFault::ConcurrentOnly, 1});
  }

  auto run = [&](FlagcxTestBarrierTeam t, BarrierFault fault, bool blocking) {
    DeviceApiBarrierReporter reporter;
    int launches = 0;
    MPI_Comm hardware;
    MPI_Comm_split(resources.group, t.color, t.member, &hardware);
    auto launch = [&](int index) {
      assert(index == launches - 1);
      ++launches;
      auto execute = [&, index] {
        // Simulate a rank losing its time slice after READY. A real 5 ms
        // observation window could expire before this broken launch returns.
        const bool bypass = fault.skipsAll(index, -1);
        if (bypass)
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
        // A single broken index leaves the concurrent launch waiting on
        // three correct indices. In an isolated launch it returns early.
        for (int i = 0; i < 4; ++i) {
          if (index >= 0 && i != index)
            continue;
          if (!bypass &&
              !(fault.kind == BarrierFault::SingleIndex && i == fault.target))
            MPI_Barrier(hardware);
          if (fault.kind != BarrierFault::MissingResult || i != 3)
            results[i] = 1;
        }
      };
      if (blocking)
        execute();
      else
        device.pending = execute;
      return flagcxSuccess;
    };
    const bool ok = flagcxTestBarrierCase(resources, reporter, "S16_TEST", rank,
                                          1, t, launch, fault);
    assert(!device.pending);
    assert(launches == (t.members < 2 ? 0 : 5));
    MPI_Comm_free(&hardware);
    return ok;
  };

  const FlagcxTestBarrierTeam world{0, rank, size};
  for (bool blocking : {true, false}) {
    assert(run(world, {}, blocking));
    assert(!run(world, {BarrierFault::ConcurrentOnly}, blocking));
  }
  assert(!run(world, {BarrierFault::MissingResult}, false));
  assert(!run({rank, 0, 1}, {}, true));
  for (int i = 0; i < 4; ++i)
    assert(!run(world, {BarrierFault::SingleIndex, i}, i % 2 == 0));
  if (size == 4) {
    assert(run({rank / 2, rank % 2, 2}, {}, true));
    // Only one rail fails. Every rank must return the same verdict.
    BarrierFault fault;
    if (rank % 2 == 0)
      fault = {BarrierFault::SingleIndex, 2};
    assert(!run({rank % 2, rank / 2, 2}, fault, false));
  }
  MPI_Finalize();
  return 0;
}
