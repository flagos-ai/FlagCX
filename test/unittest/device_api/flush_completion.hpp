#pragma once
#include "flush_completion.h"
#if defined(FLAGCX_TEST_PROXY_FLUSH) || defined(FLAGCX_TEST_SHMEM_FLUSH)
#include <cstring>
#include <vector>

// Each attempt issues a new transfer. Never poll a failed observation until
// it turns into a success. Ranks retry together only for early completions.
template <class Launch>
static const char *
checkFlushCompletion(DeviceApiTestSession &s, int rank, int ranks, int local,
                     size_t bytes, unsigned epoch, int *slot, Launch launch,
                     bool intraDelivery = false) {
  if (local <= 0 || ranks < 2 || ranks % local || !bytes ||
      (intraDelivery ? ranks != local : ranks <= local))
    return "FAIL";
  const int step = intraDelivery ? 1 : local;
  const int peer = (rank + step) % ranks;
  const int source = (rank + ranks - step) % ranks;
  auto dev = s.devHandle;
  auto stream = s.stream;
  std::vector<unsigned char> payload(bytes), received(bytes);
  for (int trial = 0; trial < 2; ++trial) {
    const bool bypass = trial == 1;
    bool witnessed = false;
    for (unsigned attempt = 0; attempt < 4; ++attempt) {
      const auto marker = [&](int sender, size_t offset) {
        return static_cast<unsigned char>(
            1 +
            (sender * 37u + epoch * 7u + attempt + trial * 4u + offset * 13u) %
                255u);
      };
      for (size_t i = 0; i < bytes; ++i)
        payload[i] = marker(rank, i);
      s.check(dev->deviceMemcpy(s.sendBuff, payload.data(), bytes,
                                flagcxMemcpyHostToDevice, stream));
      s.check(dev->deviceMemset(s.recvBuff, 0, bytes, flagcxMemDevice, stream));
      s.check(dev->deviceMemset(slot, 0, sizeof(int), flagcxMemDevice, stream));
      s.check(dev->streamSynchronize(stream));
      MPI_Barrier(s.group);
      launch(peer, bypass);
      int result = FlushInvalid;
      s.check(dev->deviceMemcpy(&result, slot, sizeof(result),
                                flagcxMemcpyDeviceToHost, stream));
      s.check(dev->streamSynchronize(stream));
      // The device has already saved its verdict. Remote payload validation
      // can invalidate it, but can never promote a premature return to PASS.
      MPI_Barrier(s.group);
      s.check(dev->deviceMemcpy(received.data(), s.recvBuff, bytes,
                                flagcxMemcpyDeviceToHost, stream));
      s.check(dev->streamSynchronize(stream));
      bool valid = result == FlushCompleted || result == FlushTooEarly ||
                   (bypass && result == FlushStillPending);
#ifdef FLAGCX_TEST_SHMEM_FLUSH
      valid |= result == FlushUnobservable;
#endif
      if (intraDelivery)
        valid = result == FlushUnobservable;
      for (size_t i = 0; valid && i < bytes; ++i)
        valid = received[i] == marker(source, i);
      witnessed |= result == (bypass ? FlushStillPending : FlushCompleted);
      if (!valid) {
        std::fprintf(stderr,
                     "rank=%d flush ctx=0 bytes=%zu bypass=%d "
                     "observation=%d payload or completion check failed\n",
                     rank, bytes, int(bypass), result);
      }
      int state = !valid                        ? -1
                  : result == FlushUnobservable ? 0
                  : witnessed                   ? 2
                                                : 1;
      // Session checks agree across the MPI job, including split groups.
      int lowest = 0;
      if (MPI_Allreduce(&state, &lowest, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD) !=
          MPI_SUCCESS)
        return "FAIL";
      if (lowest < 0)
        return "FAIL";
      if (lowest == 0) {
        if (rank == 0)
          std::fprintf(stderr, "Flush delivery=PASS, independent=SKIP (%s)\n",
                       intraDelivery ? "IPC only" : "no readable peer mapping");
        return "SKIP";
      }
      if (lowest == 2)
        break;
      if (attempt == 3) {
        std::fprintf(stderr,
                     "rank=%d flush ctx=0 bytes=%zu bypass=%d "
                     "no observable outstanding transfer\n",
                     rank, bytes, int(bypass));
        return "SKIP";
      }
    }
  }
  return "PASS";
}
#endif

#ifdef FLAGCX_TEST_SHMEM_FLUSH
// DUSHMEM drains for both orders. On Ascend use AcqRel to exercise quiet
// and the preceding cache maintenance on the same AI core as the NBI put.
static inline const char *
checkShmemFlushCompletion(DeviceApiTestSession &s, int rank, int ranks,
                          int local, unsigned epoch, int *slot,
                          const void *comm, const void *dst, const void *src,
                          void (*launch)(ShmemFlushArgs, flagcxStream_t)) {
#ifdef USE_DU_ADAPTOR
  const int orders = 2;
#else
  const int orders = 1;
#endif
  const char *overall = "PASS";
  for (int acquire = 0; acquire < orders; ++acquire) {
    const char *status = checkFlushCompletion(
        s, rank, ranks, local, sizeof(uint32_t), epoch * 2 + acquire, slot,
        [&](int peer, bool bypass) {
          launch({comm, dst, src, slot, peer, bypass, acquire, 0}, s.stream);
        });
    if (rank == 0)
      std::fprintf(stderr, "SHMEM Flush order=%s independent=%s\n",
                   acquire ? "Acquire" : "AcqRel", status);
    if (std::strcmp(status, "FAIL") == 0)
      return "FAIL";
    if (std::strcmp(status, "SKIP") == 0)
      overall = "SKIP";
  }
  return overall;
}
#endif
