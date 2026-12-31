// Compare the expanded and looped S20 and S25 kernels at HIP wave width. The
// concurrent rank model exercises delivery, but only runs thread zero.
#include "device_api/flagcx_device_enums.h"
#include "device_signal_test_layout.h"
#include <cassert>
#include <cstdio>
#include <vector>

#define FLAGCX_IR_GLOBAL_PTR
#define FLAGCX_BLOCK_IDX_X cta
#define FLAGCX_THREAD_IDX_X lane
#define FLAGCX_SIMT_WIDTH 64
constexpr int kCompletionBits = 64;
enum { FLAGCX_UNIFIED_IR_SIGNAL_INC = 0, FLAGCX_UNIFIED_IR_SIGNAL_ADD = 1 };
static int cta, lane, rank, contexts;
struct flagcxDevComm {
  int getContextCount() const { return contexts; }
};
int flagcxDevCommGetRank(const void *) { return rank; }
int flagcxDevCommGetSize(const void *) { return 8; }
int flagcxDevCommGetIntraRank(const void *) { return rank % 2; }
int flagcxDevCommGetIntraSize(const void *) { return 2; }

enum Op {
  Delay,
  Sync,
  Reset,
  Read,
  Barrier,
  Inc,
  Add,
  Wait,
  IncreaseShadow,
  WaitShadow,
  Flush
};
static std::vector<uint64_t> trace;
template <class... Args>
void record(Op op, Args... args) {
  trace.insert(trace.end(), {uint64_t(op), uint64_t(args)...});
}
void flagcxTestSignalDelay(int r, int block, unsigned skew) {
  record(Delay, r, block, skew);
}
void flagcxCoopSyncS(int coop) { record(Sync, coop); }
static uint64_t received, shadow;
void flagcxDevResetSignal(const void *, int ctx, unsigned id) {
  record(Reset, ctx, id);
  received = 0;
  shadow = 0;
}
uint64_t flagcxDevReadSignal(const void *, unsigned id, int bits, int ctx,
                             int order) {
  record(Read, id, bits, ctx, order);
  return received;
}
void flagcxDevBarrierSync(const void *, int team, int block, int ctx, int coop,
                          int order, int scope) {
  record(Barrier, team, block, ctx, coop, order, scope);
}
void flagcxDevSignalInc(const void *, int team, int peer, unsigned id, int ctx,
                        int coop, int scope) {
  record(Inc, team, peer, id, ctx, coop, scope);
}
void flagcxDevSignalAdd(const void *, int team, int peer, unsigned id,
                        uint64_t delta, int ctx, int coop, int scope) {
  record(Add, team, peer, id, delta, ctx, coop, scope);
}
void flagcxDevWaitSignal(const void *, unsigned id, uint64_t target, int bits,
                         int ctx, int coop, int order) {
  record(Wait, id, target, bits, ctx, coop, order);
  received = target;
}
void flagcxDevIncreaseSignalShadow(const void *, int ctx, unsigned id,
                                   uint64_t delta) {
  record(IncreaseShadow, ctx, id, delta);
  shadow += delta;
}
void flagcxDevWaitSignalMeetShadow(const void *, int ctx, unsigned id, int bits,
                                   int coop, int order) {
  record(WaitShadow, ctx, id, bits, coop, order);
  received = shadow;
}
void flagcxDevFlush(const void *, int ctx, int coop, int order) {
  record(Flush, ctx, coop, order);
}

#include "standalone_kernels.inc"

int main() {
  flagcxDevComm comm;
  using Kernel = void (*)(const void *, int *, unsigned);
  const struct {
    const char *name;
    Kernel expanded, looped;
  } cases[] = {
      {"S20 INTRA", nvidia::kernelDevSignalStandaloneIntraWorldS,
       du::kernelDevSignalStandaloneIntraWorldS},
      {"S20 INTER", nvidia::kernelDevSignalStandaloneInterWorldS,
       du::kernelDevSignalStandaloneInterWorldS},
      {"S25 INTRA", nvidia::kernelDevSignalShadowFlushIntraWorldS,
       du::kernelDevSignalShadowFlushIntraWorldS},
      {"S25 INTER", nvidia::kernelDevSignalShadowFlushInterWorldS,
       du::kernelDevSignalShadowFlushInterWorldS},
  };
  for (const auto &test : cases) {
    for (contexts = 1; contexts <= 4; ++contexts)
      for (rank = 0; rank < flagcxDevCommGetSize(&comm); ++rank)
        for (cta = 0; cta < kFlagcxTestUnifiedCtas; ++cta)
          for (lane = 0; lane < 128; ++lane) {
            int baseline[kFlagcxTestUnifiedCtas] = {};
            int result[kFlagcxTestUnifiedCtas] = {};
            trace.clear();
            test.expanded(&comm, baseline, 100);
            const auto expected = trace;
            trace.clear();
            test.looped(&comm, result, 100);
            if (trace != expected) {
              std::fprintf(stderr,
                           "%s mismatch: contexts=%d rank=%d CTA=%d lane=%d\n",
                           test.name, contexts, rank, cta, lane);
              return 1;
            }
            for (int i = 0; i < kFlagcxTestUnifiedCtas; ++i) {
              assert(baseline[i] == (lane == 0 && i == cta));
              assert(result[i] == baseline[i]);
            }
          }
  }
  std::puts("HIP S20 and S25 match expanded kernels (INTRA/INTER, all slots "
            "and lanes)");
}
