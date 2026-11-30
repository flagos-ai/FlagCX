// Test-only MUSA diagnostics. Host polling remains visible during a hung
// kernel.
#ifndef FLAGCX_MUSA_TEST_SIGNAL_DEBUG_H_
#define FLAGCX_MUSA_TEST_SIGNAL_DEBUG_H_
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <musa_runtime.h>
#include <thread>

enum FlagcxMusaSignalDebugField {
  DebugStage,
  DebugRank,
  DebugCta,
  DebugContext,
  DebugSlot,
  DebugTarget,
  DebugSignal,
  DebugShadow,
  DebugProduced,
  DebugConsumed,
  DebugCompleted,
  DebugTerminal,
  DebugBarrierSlot,
  DebugBarrierSignal,
  DebugBarrierShadow,
  DebugFieldCount
};
struct alignas(64) FlagcxMusaSignalDebugRecord {
  uint64_t sequence;
  uint64_t values[DebugFieldCount];
};

// Only thread 0 publishes, without adding any CTA or rank rendezvous.
FLAGCX_DEVICE_INLINE_DECORATOR void
flagcxMusaSignalDebugMark(FlagcxMusaSignalDebugRecord *records,
                          const flagcxDevComm &comm, int context, int slot,
                          uint64_t target, int stage) {
  if (records == nullptr || FLAGCX_THREAD_IDX_X != 0)
    return;
  using Atomic = PlatformTraits<MusaPlatform>::Atomic;
  auto &r = records[FLAGCX_BLOCK_IDX_X];
  uint64_t sequence = Atomic::load(&r.sequence, flagcxDeviceMemoryOrderRelaxed);
  Atomic::store(&r.sequence, sequence + 1, flagcxDeviceMemoryOrderRelease);
  PlatformTraits<MusaPlatform>::Intrin::threadfenceSystem();
  flagcxDevNet net(comm, context);
  r.values[DebugStage] = stage;
  r.values[DebugRank] = comm.getRank();
  r.values[DebugCta] = FLAGCX_BLOCK_IDX_X;
  r.values[DebugContext] = context;
  r.values[DebugSlot] = slot;
  r.values[DebugTarget] = target;
  r.values[DebugSignal] = net.readSignal(slot);
  r.values[DebugShadow] = *net.getSignalShadowPtr(slot);
  auto *fifo = (uint64_t *)comm.getFifoBuffer(context);
  r.values[DebugProduced] = fifo ? Atomic::load(&fifo[flagcxFifoIdxProduced],
                                                flagcxDeviceMemoryOrderAcquire)
                                 : 0;
  r.values[DebugConsumed] = fifo ? Atomic::load(&fifo[flagcxFifoIdxConsumed],
                                                flagcxDeviceMemoryOrderAcquire)
                                 : 0;
  r.values[DebugCompleted] = fifo ? Atomic::load(&fifo[flagcxFifoIdxCompleted],
                                                 flagcxDeviceMemoryOrderAcquire)
                                  : 0;
  r.values[DebugTerminal] =
      fifo ? Atomic::load(&fifo[flagcxFifoIdxTerminalStatus],
                          flagcxDeviceMemoryOrderAcquire)
           : 0;
  // The current CI topology has one remote peer in each INTER team.
  int peer = net.nTeamRanks > 1 ? (net.teamRank + 1) % net.nTeamRanks : 0;
  int barrier =
      net.barrierSignalBase + FLAGCX_BLOCK_IDX_X * net.nTeamRanks + peer;
  r.values[DebugBarrierSlot] = barrier;
  r.values[DebugBarrierSignal] = 0;
  r.values[DebugBarrierShadow] = 0;
  if (net.nTeamRanks > 1 && barrier < net.signalCount) {
    int index = context * net.signalCount + barrier;
    r.values[DebugBarrierSignal] =
        Atomic::load(&net.signalBuffer[index], flagcxDeviceMemoryOrderAcquire);
    r.values[DebugBarrierShadow] =
        Atomic::load(&net.shadowBuffer[index], flagcxDeviceMemoryOrderAcquire);
  }
  Atomic::store(&r.sequence, sequence + 2, flagcxDeviceMemoryOrderRelease);
}

class FlagcxMusaSignalDebugCapture {
  const char *caseName;
  int ctas;
  musaStream_t stream;
  FlagcxMusaSignalDebugRecord *host = nullptr, *device = nullptr;
  bool complete = false;
  unsigned launch;

  void snapshot() const {
    for (int cta = 0; cta < ctas; ++cta) {
      const auto &r = host[cta];
      uint64_t before = __atomic_load_n(&r.sequence, __ATOMIC_ACQUIRE);
      if (before & 1) {
        std::fprintf(stderr,
                     "[signal-debug] case=%s launch=%u cta=%d seq=%llu "
                     "snapshot=in-progress\n",
                     caseName, launch, cta, (unsigned long long)before);
        continue;
      }
      uint64_t v[DebugFieldCount];
      for (int i = 0; i < DebugFieldCount; ++i)
        v[i] = __atomic_load_n(&r.values[i], __ATOMIC_RELAXED);
      if (__atomic_load_n(&r.sequence, __ATOMIC_ACQUIRE) != before)
        continue;
      std::fprintf(
          stderr,
          "[signal-debug] case=%s launch=%u rank=%lld cta=%d seq=%llu "
          "phase=%llu "
          "ctx=%llu slot=%llu target=%llu signal=%llu shadow=%llu "
          "fifo={produced:%llu,consumed:%llu,completed:%llu,terminal:%llu} "
          "barrier={slot:%llu,signal:%llu,shadow:%llu}\n",
          caseName, launch, before ? (long long)v[DebugRank] : -1LL, cta,
          (unsigned long long)before, (unsigned long long)v[DebugStage],
          (unsigned long long)v[DebugContext], (unsigned long long)v[DebugSlot],
          (unsigned long long)v[DebugTarget],
          (unsigned long long)v[DebugSignal],
          (unsigned long long)v[DebugShadow],
          (unsigned long long)v[DebugProduced],
          (unsigned long long)v[DebugConsumed],
          (unsigned long long)v[DebugCompleted],
          (unsigned long long)v[DebugTerminal],
          (unsigned long long)v[DebugBarrierSlot],
          (unsigned long long)v[DebugBarrierSignal],
          (unsigned long long)v[DebugBarrierShadow]);
    }
    std::fflush(stderr);
  }

public:
  FlagcxMusaSignalDebugCapture(const FlagcxMusaSignalDebugCapture &) = delete;
  FlagcxMusaSignalDebugCapture &
  operator=(const FlagcxMusaSignalDebugCapture &) = delete;
  FlagcxMusaSignalDebugCapture(const char *name, int count, musaStream_t s)
      : caseName(name), ctas(count), stream(s) {
    static unsigned launches = 0;
    launch = ++launches;
    const char *enabled = std::getenv("FLAGCX_TEST_SIGNAL_DEBUG");
    if (enabled == nullptr || std::strcmp(enabled, "1") != 0)
      return;
    size_t bytes = sizeof(*host) * ctas;
    musaError_t error =
        musaHostAlloc((void **)&host, bytes, musaHostAllocMapped);
    if (error == musaSuccess) {
      std::memset(host, 0, bytes);
      error = musaHostGetDevicePointer((void **)&device, host, 0);
    }
    if (error != musaSuccess) {
      std::fprintf(stderr,
                   "[signal-debug] case=%s mapped allocation failed: %s\n",
                   caseName, musaGetErrorString(error));
      std::abort();
    }
    std::fprintf(stderr,
                 "[signal-debug] case=%s launch=%u ctas=%d begin; "
                 "values are snapshots at phase entry, not live counters\n",
                 caseName, launch, ctas);
    std::fprintf(stderr,
                 "[signal-debug] phases: 1=before-reset 2=before-barrier "
                 "3=after-barrier 4=before-signal-wait 5=after-signal-wait "
                 "K11-only: 6=after-flush 7=after-final-barrier\n");
    std::fflush(stderr);
  }
  FlagcxMusaSignalDebugRecord *records() const { return device; }
  musaError_t wait() {
    if (host == nullptr)
      return musaSuccess;
    auto last = std::chrono::steady_clock::now();
    bool logged = false;
    for (;;) {
      musaError_t error = musaStreamQuery(stream);
      auto now = std::chrono::steady_clock::now();
      if (now - last >= std::chrono::seconds(1) ||
          (error != musaSuccess && error != musaErrorNotReady)) {
        snapshot();
        last = now;
        logged = true;
      }
      if (error != musaErrorNotReady) {
        complete = error == musaSuccess;
        if (complete && logged)
          snapshot();
        std::fprintf(stderr, "[signal-debug] case=%s launch=%u stream=%s\n",
                     caseName, launch, musaGetErrorString(error));
        return error;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  ~FlagcxMusaSignalDebugCapture() {
    // Retain storage if a failed stream may still have a writer in flight.
    if (host != nullptr && complete)
      musaFreeHost(host);
    else if (host != nullptr)
      std::fprintf(stderr,
                   "[signal-debug] case=%s retaining mapped records after "
                   "stream/launch error\n",
                   caseName);
  }
};
#endif
