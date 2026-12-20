/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#ifndef FLAGCX_TEST_DEVICE_BARRIER_PROBE_H_
#define FLAGCX_TEST_DEVICE_BARRIER_PROBE_H_

#include <type_traits>

// Dispatch at compile time so a sync-only barrier never needs split methods.
template <class Barrier>
FLAGCX_DEVICE_INLINE_DECORATOR void flagcxProbeStep(Barrier &bar,
                                                    std::false_type) {
  bar.sync(flagcxDeviceMemoryOrderAcqRel);
}
template <class Barrier>
FLAGCX_DEVICE_INLINE_DECORATOR void flagcxProbeStep(Barrier &bar,
                                                    std::true_type) {
  bar.arrive(flagcxDeviceMemoryOrderRelease);
  bar.wait(flagcxDeviceMemoryOrderAcquire);
}

// Called only by CTA 0 after the original peer read and its closing sync.
// CTA 0 owns the first eight floats. Use new words on the second round so
// a fast rank cannot overwrite a ticket before a late reader samples it.
template <class Api, class Coop, class Barrier, class Split>
FLAGCX_DEVICE_INLINE_DECORATOR bool
flagcxProbeIntraBarrier(Coop coop, Barrier &bar, int rank, int ranks,
                        uint64_t *local, uint64_t *peer, Split split) {
  using Atomic = typename Api::Atomic;
  bool ok = true;
  for (int round = 0; round < 2; ++round) {
    const uint64_t ticket = (uint64_t(round + 1) << 32) | uint32_t(rank + 1);
    const int slot = round * 2;
    if (coop.threadRank() == 0)
      Atomic::store(local + slot, ticket, flagcxDeviceMemoryOrderRelease);
    coop.sync();
    flagcxProbeStep(bar, split);
    if (coop.threadRank() == 0) {
      const uint64_t expected =
          (uint64_t(round + 1) << 32) | uint32_t((rank + 1) % ranks + 1);
      const uint64_t actual =
          Atomic::load(peer + slot, flagcxDeviceMemoryOrderAcquire);
      ok &= actual == expected;
    }
    coop.sync();
  }
  return ok;
}

// Match the Default INTRA barrier: write to the peer's inbox and poll locally.
// A must notify B before entering wait. B sends ACK only after its wait
// returns. A blocking arrive or a deferred notification trips the MPI runner's
// timeout.
template <class Api, class Coop, class Barrier>
FLAGCX_DEVICE_INLINE_DECORATOR void
flagcxProbeIntraArrival(Coop coop, Barrier &bar, int rank, uint64_t *localInbox,
                        uint64_t *peerInbox) {
  using Atomic = typename Api::Atomic;
  for (int a = 0; a < 2; ++a) {
    const int b = 1 - a;
    const int slot = a * 2 + 1;
    const uint64_t ready = 0xf1a00000u + a;
    const uint64_t ack = 0xacce0000u + a;
    if (rank == a)
      bar.arrive(flagcxDeviceMemoryOrderRelease);
    if (coop.threadRank() == 0 && rank < 2) {
      if (rank == a)
        Atomic::store(peerInbox + slot, ready, flagcxDeviceMemoryOrderRelease);
      const uint64_t expected = rank == a ? ack : ready;
      int iter = 0;
      while (Atomic::load(localInbox + slot, flagcxDeviceMemoryOrderAcquire) !=
             expected)
        Api::Intrin::spinBackoff(iter++);
    }
    coop.sync();
    if (rank != a)
      bar.arrive(flagcxDeviceMemoryOrderRelease);
    bar.wait(flagcxDeviceMemoryOrderAcquire);
    if (rank == b && coop.threadRank() == 0)
      Atomic::store(peerInbox + slot, ack, flagcxDeviceMemoryOrderRelease);
    coop.sync();
  }
}

template <class Barrier, class Split>
FLAGCX_DEVICE_INLINE_DECORATOR uint64_t *
flagcxTestIntraProbe(const flagcxDevMem &mem, Barrier &bar, int rank, int ranks,
                     float *output, size_t count, Split split) {
  if (FLAGCX_BLOCK_IDX_X != 0 || count < 8 || ranks < 2)
    return nullptr;
  auto *local = (uint64_t *)flagcxGetLocalPointer(mem, 0);
  auto *next = (uint64_t *)flagcxGetIntraPointer(mem, 0, (rank + 1) % ranks);
  if (!flagcxProbeIntraBarrier<DeviceAPI>(flagcxCoopBlock{}, bar, rank, ranks,
                                          local, next, split))
    output[0] = -1.0f;
  return local;
}

template <class Barrier>
FLAGCX_DEVICE_INLINE_DECORATOR void
flagcxTestIntraSyncProbe(const flagcxDevMem &mem, Barrier &bar, int rank,
                         int ranks, float *output, size_t count) {
  flagcxTestIntraProbe(mem, bar, rank, ranks, output, count, std::false_type{});
}

template <class Barrier>
FLAGCX_DEVICE_INLINE_DECORATOR void
flagcxTestIntraSplitProbe(const flagcxDevMem &mem, Barrier &bar, int rank,
                          int ranks, float *output, size_t count) {
  auto *local = flagcxTestIntraProbe(mem, bar, rank, ranks, output, count,
                                     std::true_type{});
  if (!local)
    return;
  auto *other =
      rank < 2 ? (uint64_t *)flagcxGetIntraPointer(mem, 0, 1 - rank) : nullptr;
  flagcxProbeIntraArrival<DeviceAPI>(flagcxCoopBlock{}, bar, rank, local,
                                     other);
}

#endif
