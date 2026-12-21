/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#ifndef FLAGCX_TEST_DEVICE_API_BARRIER_H_
#define FLAGCX_TEST_DEVICE_API_BARRIER_H_

#include "device_api_report.h"
#include "flagcx.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mpi.h>
#include <vector>

// The host build strips the SHMEM selector. Ask the linked device translation
// unit whether its INTRA arrive can notify peers independently of wait.
#ifdef USE_NVIDIA_ADAPTOR
bool flagcxTestApiIntraSplit();
bool flagcxTestIrIntraSplit();
#else
inline bool flagcxTestApiIntraSplit() { return true; }
inline bool flagcxTestIrIntraSplit() { return true; }
#endif

inline bool flagcxTestAgree(bool local, MPI_Comm group) {
  int ranks, enabled;
  MPI_Comm_size(group, &ranks);
  const int value = local ? 1 : 0;
  MPI_Allreduce(&value, &enabled, 1, MPI_INT, MPI_SUM, group);
  if (enabled != 0 && enabled != ranks) {
    std::fprintf(stderr, "Inconsistent barrier capabilities across ranks\n");
    MPI_Abort(group, 1);
    // Some MPI runtimes return before teardown. Never report a local SKIP.
    std::_Exit(EXIT_FAILURE);
  }
  return local;
}

struct FlagcxTestBarrierTeam {
  int color; // node for INTRA, local rank for INTER, zero for WORLD
  int member;
  int members;
  int rails = 0; // INTER only: number of independent local ranks per node
};

// Session checks can throw after an agreed failure. Free the private
// communicator on those exits too, before the session finalizes MPI.
struct FlagcxBarrierControl {
  MPI_Comm team;
  FlagcxBarrierControl(MPI_Comm group, FlagcxTestBarrierTeam t) {
    MPI_Comm_split(group, t.color, t.member, &team);
  }
  ~FlagcxBarrierControl() { MPI_Comm_free(&team); }
  FlagcxBarrierControl(const FlagcxBarrierControl &) = delete;
  FlagcxBarrierControl &operator=(const FlagcxBarrierControl &) = delete;
};

// No collective error agreement inside this function: the other members may
// still be waiting for this rank in the device barrier or the READY protocol.
template <class Resources, class Launch>
void flagcxTestBarrierLaunchSync(Resources &resources, Launch launch,
                                 const char *name, int rank, int round,
                                 int index) {
  auto status = launch(index);
  const bool submitted = status == flagcxSuccess;
  if (submitted)
    status = resources.devHandle->streamSynchronize(resources.stream);
  if (status != flagcxSuccess) {
    std::fprintf(stderr, "[rank %d] %s index=%d round=%d %s failed status=%d\n",
                 rank, name, index, round, submitted ? "synchronize" : "launch",
                 int(status));
    // A peer can already be blocked in a synchronous launcher.
    MPI_Abort(MPI_COMM_WORLD, int(status));
    std::_Exit(EXIT_FAILURE);
  }
}

// No collective agreement here. A peer may still be in the device barrier.
// Keep the destination in the session through cleanup if the drain fails.
template <size_t Count, class Resources>
flagcxResult_t flagcxTestReadBarrierResultsLocal(Resources &resources,
                                                 const char *name, int rank) {
  auto &results = resources.barrierResults;
  static_assert(Count <= sizeof(results) / sizeof(results[0]),
                "Barrier result buffer too small");
  for (size_t i = 0; i < Count; ++i)
    results[i] = -1; // A missing write must fail even on an inactive rail.
  auto device = resources.devHandle;
  const auto copy =
      device->deviceMemcpy(results, resources.devResults, Count * sizeof(int),
                           flagcxMemcpyDeviceToHost, resources.stream);
  const auto sync = device->streamSynchronize(resources.stream);
  if (copy != flagcxSuccess || sync != flagcxSuccess)
    std::fprintf(stderr,
                 "[rank %d] %s readback failed copy_status=%d sync_status=%d "
                 "count=%zu\n",
                 rank, name, int(copy), int(sync), Count);
  // Preserve the first error, but never let InProgress mask a hard error.
  auto status = copy;
  if (copy == flagcxSuccess ||
      (copy == flagcxInProgress && sync != flagcxSuccess))
    status = sync;
  return status;
}

template <size_t Count, class Resources>
const int *flagcxTestReadBarrierResults(Resources &resources, const char *name,
                                        int rank) {
  resources.check(
      flagcxTestReadBarrierResultsLocal<Count>(resources, name, rank));
  return resources.barrierResults;
}

#ifdef USE_ASCEND_ADAPTOR
// Bisheng can reject a launch without reporting a stream error. Check the
// gathered slots before sending or waiting for DONE, while peers may block.
template <class Resources>
void flagcxTestAscendBarrierCompletion(Resources &resources, const char *name,
                                       int rank, int round, int index,
                                       int activeRail) {
  const auto status =
      flagcxTestReadBarrierResultsLocal<4>(resources, name, rank);
  if (status != flagcxSuccess) {
    std::fprintf(stderr,
                 "[rank %d] %s index=%d round=%d active_rail=%d "
                 "readback failed before DONE status=%d\n",
                 rank, name, index, round, activeRail, int(status));
  } else {
    const auto *slots = resources.barrierResults;
    int missing = index < 0 ? 0 : index;
    const int end = index < 0 ? 4 : index + 1;
    while (missing < end && slots[missing] == 1)
      ++missing;
    if (missing == end)
      return;
    std::fprintf(stderr,
                 "[rank %d] %s index=%d round=%d active_rail=%d "
                 "completion marker missing before DONE "
                 "slots=[%d,%d,%d,%d] slot=%d expected=1 actual=%d\n",
                 rank, name, index, round, activeRail, slots[0], slots[1],
                 slots[2], slots[3], missing, slots[missing]);
  }
  std::fflush(stderr);
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  std::_Exit(EXIT_FAILURE);
}
#endif

// Hardware probes must release the late member after a bounded observation
// window. A correctly blocked peer cannot send DONE until then.
inline int flagcxTestPollDone(int /*index*/, int /*activeRail*/,
                              std::vector<MPI_Request> &done) {
  const auto until =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
  int completed = 0, early = MPI_UNDEFINED;
  do {
    MPI_Testany(static_cast<int>(done.size()), done.data(), &early, &completed,
                MPI_STATUS_IGNORE);
  } while (!completed && std::chrono::steady_clock::now() < until);
  return completed ? early : MPI_UNDEFINED;
}

// The late member observes DONE while its own kernel is still withheld. READY
// means the host is about to launch, not that the device has been scheduled.
template <class Run, class Observe>
bool flagcxTestBarrierIndex(MPI_Comm team, FlagcxTestBarrierTeam t, int late,
                            Run run, const char *name, int rank, int round,
                            int index, int activeRail, Observe observe) {
  enum { readyTag = 1, doneTag = 2 };
  if (t.member != late) {
    MPI_Send(nullptr, 0, MPI_BYTE, late, readyTag, team);
    run();
    MPI_Send(nullptr, 0, MPI_BYTE, late, doneTag, team);
    return true;
  }

  std::vector<MPI_Request> done(t.members, MPI_REQUEST_NULL);
  for (int peer = 0; peer < t.members; ++peer)
    if (peer != late)
      MPI_Irecv(nullptr, 0, MPI_BYTE, peer, doneTag, team, &done[peer]);
  for (int peer = 0; peer < t.members; ++peer)
    if (peer != late)
      MPI_Recv(nullptr, 0, MPI_BYTE, peer, readyTag, team, MPI_STATUS_IGNORE);

  const int early = observe(index, activeRail, done);
  if (early != MPI_UNDEFINED)
    std::fprintf(stderr,
                 "[rank %d] %s premature completion index=%d round=%d "
                 "late_member=%d early_member=%d active_rail=%d\n",
                 rank, name, index, round, late, early, activeRail);

  // Let correctly blocked peers finish even after a premature completion.
  run();
  MPI_Waitall(t.members, done.data(), MPI_STATUSES_IGNORE);
  return early == MPI_UNDEFINED;
}

template <class Resources, class Launch,
          class Observe = decltype(&flagcxTestPollDone)>
bool flagcxTestBarrierCase(Resources &resources,
                           DeviceApiBarrierReporter &reporter, const char *name,
                           int rank, int round, FlagcxTestBarrierTeam t,
                           Launch launch,
                           Observe observe = flagcxTestPollDone) {
  auto devHandle = resources.devHandle;
  auto stream = resources.stream;
  auto devResults = resources.devResults;
  auto group = resources.group;
  // Keep control messages private to this case and to each individual rail.
  FlagcxBarrierControl control(group, t);
  const MPI_Comm team = control.team;
  int actualRank, actualSize;
  MPI_Comm_rank(team, &actualRank);
  MPI_Comm_size(team, &actualSize);
  int valid =
      t.members >= 2 && actualSize == t.members && actualRank == t.member;
  int pass = 0;
  MPI_Allreduce(&valid, &pass, 1, MPI_INT, MPI_MIN, group);
  if (!pass) {
    std::fprintf(stderr,
                 "[rank %d] %s invalid team member=%d size=%d expected=%d\n",
                 rank, name, t.member, actualSize, t.members);
    reporter.record(name, round, false);
    return false;
  }

  auto probe = [&](int selected, int activeRail) {
    int probePass = 1;
    const bool active = activeRail < 0 || t.color == activeRail;
    const int late =
        selected < 0 ? round % t.members : (round + selected) % t.members;
    std::printf("[rank %d] %s round=%d index=%d late_member=%d "
                "active_rail=%d\n",
                rank, name, round, selected, late, activeRail);
    std::fflush(stdout);
    // Ascend writes strided slots before gathering the four verdicts.
    resources.check(devHandle->deviceMemset(devResults, 0, 64 * sizeof(int),
                                            flagcxMemDevice, stream));
    resources.check(devHandle->streamSynchronize(stream));
    MPI_Barrier(activeRail < 0 ? team : group);
    // Only launch and synchronize on the active rail. Session checks below
    // are collective across all ranks, including those that did not launch.
    const int *hostResults = nullptr;
    if (active) {
      auto run = [&] {
        flagcxTestBarrierLaunchSync(resources, launch, name, rank, round,
                                    selected);
#ifdef USE_ASCEND_ADAPTOR
        flagcxTestAscendBarrierCompletion(resources, name, rank, round,
                                          selected, activeRail);
        hostResults = resources.barrierResults;
#endif
      };
      probePass = flagcxTestBarrierIndex(team, t, late, run, name, rank, round,
                                         selected, activeRail, observe);
    }
    // Reuse the early snapshot. All ranks still join exactly one status
    // agreement, including inactive rails that must read back four zeros.
    if (hostResults)
      resources.check(flagcxSuccess);
    else
      hostResults = flagcxTestReadBarrierResults<4>(resources, name, rank);
    for (int i = 0; i < 4; ++i) {
      const int expected = active && (selected < 0 || selected == i);
      if (hostResults[i] != expected) {
        std::fprintf(stderr,
                     "[rank %d] %s index=%d round=%d active_rail=%d slot=%d "
                     "expected=%d actual=%d\n",
                     rank, name, selected, round, activeRail, i, expected,
                     hostResults[i]);
        probePass = 0;
      }
    }
    MPI_Allreduce(MPI_IN_PLACE, &probePass, 1, MPI_INT, MPI_MIN, group);
    pass &= probePass;
    if (activeRail >= 0 && rank == 0) {
      std::printf("[rank 0] INTER rail isolation active_rail=%d %s\n",
                  activeRail, probePass ? "PASS" : "FAIL");
      std::fflush(stdout);
    }
  };

  // Hold back a peer for the concurrent launch and each individual index.
  // A healthy index can mask another index returning early in the same kernel.
  for (int selected = -1; selected < 4; ++selected)
    probe(selected, -1);

  // An INTER barrier must make progress without any other rail entering it.
  // Test once per run, independent of the message-size sweep. The reduction
  // at the end of each probe prevents the next rail from releasing this one.
  if (round == 0 && t.rails > 0) {
    if (t.rails == 1)
      std::printf("[rank %d] INTER rail isolation SKIP reason=single_rail\n",
                  rank);
    else
      for (int rail = 0; rail < t.rails; ++rail)
        probe(-1, rail);
  }
  std::printf("[rank %d] %s round=%d %s\n", rank, name, round,
              pass ? "PASS" : "FAIL");
  reporter.record(name, round, pass);
  return pass;
}

// All ranks run the same schedule, even when a team is smaller than WORLD.
// Each member is late at least once per index in every stress repetition.
template <class Run>
bool flagcxTestBarrierRounds(const char *binary, int rank, int ranks,
                             int repeats, Run run, const char *reason = "") {
  const int rounds = std::max(2, ranks) * repeats;
  DeviceApiBarrierReporter reporter;
  for (int round = 0; round < rounds; ++round)
    run(reporter, round);
  const bool pass = reporter.finish(binary, rank, rounds, reason);
  std::printf("[rank %d] S16 DevBarrier rounds=%d %s\n", rank, rounds,
              pass ? "PASS" : "FAIL");
  return pass;
}

template <class Resources, class Sync, class Split>
bool flagcxTestIntraBarriers(Resources &resources, void *devCommPtr, int rank,
                             int ranks, int repeats, int &gradedCases,
                             Sync sync, Split split) {
  const char *binary = "test_device_ir_unified_intra";
  const DeviceApiReporter summary(binary, rank);
  const char *skip = std::getenv("FLAGCX_CI_UNIFIED_IR_SKIP_S16");
  if (flagcxTestAgree(skip && skip[0] && skip[0] != '0', resources.group)) {
    const char *reason = std::getenv("FLAGCX_CI_UNIFIED_IR_SKIP_S16_REASON");
    std::printf("[rank %d] S16 SKIP reason=%s\n", rank,
                reason ? reason : "CI ignore_test");
    summary.report("S16", 0, "SKIP", 0, "ci_ignore");
    return true;
  }
  const bool canSplit =
      flagcxTestAgree(flagcxTestIrIntraSplit(), resources.group);
  if (!canSplit) {
    std::printf("[rank %d] S16_INTRA_SPLIT SKIP reason=NVSHMEM arrive only "
                "joins the local CTA\n",
                rank);
  }
  const auto comm = resources.comm;
  const FlagcxTestBarrierTeam intra = {
      comm->localRankToRank ? comm->localRankToRank[0] : rank, comm->localRank,
      comm->localRanks};
  ++gradedCases;
  return flagcxTestBarrierRounds(
      binary, rank, ranks, repeats,
      [&](DeviceApiBarrierReporter &reporter, int round) {
        flagcxTestBarrierCase(resources, reporter, "S16_INTRA_SYNC", rank,
                              round, intra, [&](int selected) {
                                return sync(devCommPtr, resources.devResults,
                                            false, selected, resources.stream);
                              });
        flagcxTestBarrierCase(resources, reporter, "S16_WORLD_SYNC", rank,
                              round, {0, rank, ranks}, [&](int selected) {
                                return sync(devCommPtr, resources.devResults,
                                            true, selected, resources.stream);
                              });
        if (canSplit)
          flagcxTestBarrierCase(resources, reporter, "S16_INTRA_SPLIT", rank,
                                round, intra, [&](int selected) {
                                  return split(devCommPtr, resources.devResults,
                                               selected, resources.stream);
                                });
      },
      canSplit ? "" : "nvshmem_local_arrival");
}

template <class Resources, class Sync>
bool flagcxTestInterBarriers(Resources &resources, void *devCommPtr, int rank,
                             int ranks, int repeats,
                             FlagcxTestBarrierTeam inter, Sync sync) {
  return flagcxTestBarrierRounds(
      "test_device_ir_unified_inter", rank, ranks, repeats,
      [&](DeviceApiBarrierReporter &reporter, int round) {
        flagcxTestBarrierCase(resources, reporter, "S16_INTER_SYNC", rank,
                              round, inter, [&](int selected) {
                                return sync(devCommPtr, resources.devResults,
                                            false, selected, resources.stream);
                              });
        flagcxTestBarrierCase(resources, reporter, "S16_WORLD_SYNC", rank,
                              round, {0, rank, ranks}, [&](int selected) {
                                return sync(devCommPtr, resources.devResults,
                                            true, selected, resources.stream);
                              });
      });
}

#endif
