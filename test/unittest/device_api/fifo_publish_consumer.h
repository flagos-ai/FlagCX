/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#ifndef FLAGCX_TEST_FIFO_PUBLISH_CONSUMER_H_
#define FLAGCX_TEST_FIFO_PUBLISH_CONSUMER_H_

#include "device_api/completion_word.h"
#include "device_fifo_publish.h"
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>

namespace fifo_test {
using Clock = std::chrono::steady_clock;

inline bool check(flagcxResult_t status, const char *operation) {
  if (status == flagcxSuccess)
    return true;
  fprintf(stderr, "FIFO %s failed status=%d\n", operation, int(status));
  return false;
}

inline uint64_t control(uint64_t *fifo, flagcxFifoIndex index) {
  return __atomic_load_n(flagcxFifoControlPtr(fifo, index), __ATOMIC_ACQUIRE);
}

inline bool matches(uint32_t seq, const flagcxDeviceTrigger &actual) {
  const auto expected = fifoPublishPattern(seq);
  auto field = [seq](const char *name, uint64_t want, uint64_t got) {
    if (want == got)
      return true;
    fprintf(stderr,
            "DATA_MISMATCH seq=%u slot=0 field=%s expected=0x%016" PRIx64
            " actual=0x%016" PRIx64 "\n",
            seq, name, want, got);
    return false;
  };
  // Grade the first acquire snapshot. dequeue has already cleared slot.trd.
  bool ok = field("trd", expected.trd, actual.trd);
  ok &= field("fst", expected.fst, actual.fst);
  ok &= field("snd", expected.snd, actual.snd);
  return ok;
}

inline bool consume(uint64_t *fifo, const std::atomic<bool> &launchFailed,
                    flagcxResult_t (*pop)(void *, flagcxDeviceTrigger_t),
                    Clock::duration stall = std::chrono::seconds(10)) {
  const auto deadline = Clock::now() + std::chrono::seconds(60);
  auto last = Clock::now();
  uint32_t seq = 0;
  while (seq < kFifoPublishRounds) {
    if (launchFailed.load(std::memory_order_relaxed))
      return false;
    const auto now = Clock::now();
    if (now >= deadline || now - last >= stall) {
      fprintf(stderr,
              "WAIT_VALID_TIMEOUT seq=%u slot=0 produced=%" PRIu64
              " consumed=%" PRIu64 " terminal=%" PRIu64 "\n",
              seq, control(fifo, flagcxFifoIdxProduced),
              control(fifo, flagcxFifoIdxConsumed),
              __atomic_load_n(fifo + flagcxFifoIdxTerminalStatus,
                              __ATOMIC_ACQUIRE));
      return false;
    }
    flagcxDeviceTrigger entry{};
    const auto status = pop(fifo, &entry);
    if (status == flagcxInProgress)
      continue;
    if (!check(status, "dequeue") || !matches(seq, entry))
      return false;
    flagcxFifoReleaseConsumed(fifo);
    last = now;
    ++seq;
  }
  return true;
}

} // namespace fifo_test

#endif
