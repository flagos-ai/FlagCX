// Compare the expanded and looped S5, S20 and S25 kernels at HIP wave width.
// The concurrent rank model exercises delivery, but only runs thread zero.
#include "device_api/flagcx_device_enums.h"
#include "device_signal_test_layout.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <utility>
#include <vector>

#define FLAGCX_IR_GLOBAL_PTR
#define FLAGCX_BLOCK_IDX_X cta
#define FLAGCX_THREAD_IDX_X lane
#define FLAGCX_SIMT_WIDTH 64
#define FLAGCX_BLOCK_DIM_X 128
#define FLAGCX_GRID_DIM_X 36
constexpr int kCompletionBits = 64;
enum { FLAGCX_UNIFIED_IR_SIGNAL_INC = 0, FLAGCX_UNIFIED_IR_SIGNAL_ADD = 1 };
static int cta, lane, rank, contexts;
struct flagcxDevComm {
  int getContextCount() const { return contexts; }
};
int flagcxDevCommGetRank(const void *) { return rank; }
constexpr int flagcxDevCommGetSize(const void *) { return 8; }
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
  Flush,
  ReadCounter,
  WaitCounter,
  Put,
  Stamp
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

// S5 uses a single Net context. Distinct nonzero baselines make swapped
// Signal and Counter targets visible in the per-lane trace.
enum class flagcxDevNetFenceLevel { Relaxed };
const void *flagcxDevNetGetFromCommS(const void *comm, int ctx) {
  assert(ctx == 0);
  return comm;
}
void flagcxWorldBarrierSyncS(const void *, int coop, int block, bool split,
                             int order, flagcxDevNetFenceLevel fence) {
  record(Barrier, coop, block, split, order, fence);
}
uint64_t flagcxDevNetReadSignalS(const void *, unsigned id, int bits,
                                 int order) {
  record(Read, id, bits, order);
  return 7;
}
uint64_t flagcxDevNetReadCounterS(const void *, unsigned id, int bits,
                                  int order) {
  record(ReadCounter, id, bits, order);
  return 13;
}
void flagcxDevNetPutS_RSigInc_LCtrInc(const void *, const void *, int team,
                                      int peer, const void *, size_t dst,
                                      const void *, size_t src, size_t bytes,
                                      int coop, unsigned sig, unsigned ctr) {
  record(Put, team, peer, dst, src, bytes, coop, sig, ctr);
}
void flagcxDevNetWaitCounterS(const void *, int coop, unsigned id,
                              uint64_t target, int bits, int order) {
  record(WaitCounter, coop, id, target, bits, order);
}
void flagcxDevNetWaitSignalS(const void *, int coop, unsigned id,
                             uint64_t target, int bits, int order) {
  record(Wait, coop, id, target, bits, order);
}
void *flagcxGetLocalPointerS(const void *mem, size_t offset) {
  record(Stamp, offset);
  return static_cast<char *>(const_cast<void *>(mem)) + offset;
}
void flagcxDevNetFlushS(const void *, int coop, int order) {
  record(Flush, coop, order);
}

#include "standalone_kernels.inc"

int main() {
  flagcxDevComm comm;
  constexpr int words = 8;
  auto pipeline = [&](auto kernel) {
    std::array<float, flagcxDevCommGetSize(nullptr) *words> send = {},
                                                            recv = {};
    std::array<uint64_t, FLAGCX_GRID_DIM_X *kFlagcxTestPipelineResultWords>
        results = {};
    trace.clear();
    kernel(&comm, send.data(), recv.data(), words, results.data(), 100);
    return std::make_pair(send, results);
  };
  for (rank = 0; rank < flagcxDevCommGetSize(&comm); ++rank)
    for (cta = 0; cta < FLAGCX_GRID_DIM_X; ++cta)
      for (lane = 0; lane < FLAGCX_BLOCK_DIM_X; ++lane) {
        const auto baseline = pipeline(nvidia::kernelNetCounterPipelineS);
        const auto expected = trace;
        const auto result = pipeline(du::kernelNetCounterPipelineS);
        if (trace != expected || result != baseline) {
          std::fprintf(stderr, "S5 mismatch: rank=%d CTA=%d lane=%d\n", rank,
                       cta, lane);
          return 1;
        }
      }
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
  std::puts(
      "HIP S5, S20 and S25 match expanded kernels (INTRA/INTER, all slots "
      "and lanes)");
}
