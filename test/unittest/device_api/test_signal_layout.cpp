#include "device_api_test_buffer.h"
#include "device_signal_test_layout.h"
#ifdef FLAGCX_ACLSHMEM_COUNTER_ALIGNMENT
#include "device_api/aclshmem_state_layout.h"
#endif
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <set>
#include <utility>
#include <vector>

int main() {
  const auto bufferBytes = [](size_t maximum, size_t resolutionTags) {
    return deviceApiUnifiedBufferSize(maximum, resolutionTags, 1,
                                      kFlagcxTestPayloadGroups,
                                      kFlagcxTestUnifiedCtas);
  };
  static_assert(kFlagcxTestUnifiedCtas == 4 && kFlagcxTestUnifiedSlots == 18,
                "four blocks with 18 logical completion slots each");
  static_assert(kFlagcxTestUnifiedCompletionCount == 72,
                "preserve the compact completion layout");
#ifdef FLAGCX_ACLSHMEM_COUNTER_ALIGNMENT
  static_assert(kFlagcxTestUnifiedCounterCount == 128,
                "four aligned Counter ranges");
  constexpr int lineWords = FLAGCX_ACLSHMEM_LINE_WORDS;
  static_assert(lineWords == FLAGCX_ACLSHMEM_COUNTER_ALIGNMENT,
                "Signal and Counter must use the same cache line size");
  const auto claimLine = [](std::vector<int> &owners, int index, int writer) {
    int &owner = owners.at(index / lineWords);
    if (owner != -1 && owner != writer)
      return false;
    owner = writer;
    return true;
  };
  std::vector<int> conflict(2, -1);
  assert(claimLine(conflict, 0, 0));
  assert(!claimLine(conflict, 1, 1));
  assert(claimLine(conflict, 1, 0));
  // Distinct destination PEs can share a sent-ticket line.
  assert(!claimLine(conflict, lineWords - 1, 1));
  assert(claimLine(conflict, lineWords, 1));
#else
  static_assert(kFlagcxTestUnifiedCounterCount == 72, "compact Counter layout");
#endif
  const size_t oneGiB = size_t(1) << 30;
  assert(2 * kFlagcxTestPayloadGroups * unifiedPayloadBytes(oneGiB) ==
         12 * oneGiB);
  assert(bufferBytes(oneGiB, 9 * 8) == 6 * oneGiB);
  assert(bufferBytes(1, 9 * 1024) == 9 * 1024 * sizeof(float));
  assert(bufferBytes(1, 1) >=
         size_t(kFlagcxTestUnifiedCtas) * 12 * sizeof(uint64_t));
  // Four-rank S18B clears/copies all six strided slots, even at tiny sizes.
  // Cover both drivers' rank-tag storage and the real Ascend four-block grid.
  for (size_t requested : {size_t(1), size_t(16), size_t(64)})
    for (size_t tags : {size_t(6 * 4), size_t(9 * 4)}) {
#ifdef FLAGCX_ASCEND_PUTVALUE_LINE_STRIDE
      assert(bufferBytes(requested, tags) == 768);
#else
      assert(bufferBytes(requested, tags) == 384);
#endif
    }
  assert(bufferBytes(128, 6 * 4) == 768);
  assert(bufferBytes(size_t(16) << 20, 6 * 4) == (size_t(96) << 20));
  assert(bufferBytes(SIZE_MAX, 1) == 0);
  assert(bufferBytes(1, SIZE_MAX) == 0);
  for (size_t requested : {size_t(0), size_t(1), size_t(15), size_t(16),
                           size_t(20), size_t(28), size_t(60), oneGiB}) {
    size_t bytes = unifiedPayloadBytes(requested), end = 0;
    for (int b = 0; b < kFlagcxTestUnifiedCtas; ++b) {
      auto slice = unifiedPayloadSlice(bytes, b);
      assert(slice.offset == end && slice.bytes >= sizeof(float));
      assert(slice.bytes % sizeof(float) == 0);
      end += slice.bytes;
    }
    assert(end == bytes);
  }
  for (int variants : {2, 3}) {
    std::set<int> combos;
    for (int v = 0; v < variants; ++v)
      for (int g = 0; g < kFlagcxTestPayloadGroups; ++g) {
        int combo = unifiedPayloadCombo(g, v, variants);
        assert(unifiedPayloadGroup(combo, variants) == g);
        assert((combo / 2) % variants == v);
        assert(combos.insert(combo).second);
      }
    assert(int(combos.size()) == variants * kFlagcxTestPayloadGroups);
  }
  // Compare the ownership formula against the actual grid-stride issue loop.
  for (int ctas : {1, 2, 4, 36})
    for (int threads : {1, 4, 128, 512})
      for (int ranks : {2, 8, 129, 513, 1031}) {
        std::vector<int> issued(ranks, -1);
        for (int b = 0; b < ctas; ++b) {
          int sent = 0;
          for (int t = 0; t < threads; ++t)
            for (int p = b * threads + t; p < ranks; p += ctas * threads) {
              assert(issued[p] == -1);
              issued[p] = b;
              if (p >= 2)
                ++sent;
            }
          assert(sent ==
                 countInterPeersAssignedTo(b, ctas, threads, ranks, 0, 2));
        }
        for (int p = 0; p < ranks; ++p)
          assert(issued[p] == signalOwnerCta(p, ctas, threads));
        std::set<int> slots;
        for (int kind = 0; kind < FlagcxTestSignalKinds; ++kind)
          for (int b = 0; b < ctas; ++b)
            assert(
                slots
                    .insert(legacySignalId(FlagcxTestSignalKind(kind), b, ctas))
                    .second);
        assert(slots.insert(dedicatedSignalId(ctas)).second);
        assert(int(slots.size()) == legacySignalCount(ctas));
      }

  // Enumerate all CTA arrival orders. Fast CTAs complete before slow CTAs
  // reset/read their slots, including with only one shared context.
  for (int contexts : {1, 2, 3, 4}) {
    std::vector<int> order(kFlagcxTestUnifiedCtas);
    for (int b = 0; b < kFlagcxTestUnifiedCtas; ++b)
      order[b] = b;
    do {
      std::set<std::pair<int, int>> owners;
#ifdef FLAGCX_ACLSHMEM_COUNTER_ALIGNMENT
      std::vector<int> lines(
          contexts * kFlagcxTestUnifiedCounterCount / lineWords, -1);
      constexpr int words = FLAGCX_ACLSHMEM_SIGNAL_SLOTS;
      std::vector<int> sentLines(
          contexts * kFlagcxTestUnifiedCompletionCount * words / lineWords, -1);
#endif
      for (int b : order)
        for (int combo = 0; combo < kFlagcxTestUnifiedSlots; ++combo) {
          assert(owners.emplace(b % contexts, unifiedCompletionId(b, combo))
                     .second);
          const int counter = unifiedCounterId(b, combo);
#ifdef FLAGCX_ACLSHMEM_COUNTER_ALIGNMENT
          const int signal =
              (b % contexts) * kFlagcxTestUnifiedCompletionCount +
              unifiedCompletionId(b, combo);
          const int sent = signal * words + FLAGCX_ACLSHMEM_MAX_PES;
          for (int pe = 0; pe < FLAGCX_ACLSHMEM_MAX_PES; ++pe)
            assert(claimLine(sentLines, sent + pe, b));
          assert(counter == b * 32 + combo);
          assert(claimLine(
              lines, (b % contexts) * kFlagcxTestUnifiedCounterCount + counter,
              b));
#else
          assert(counter == unifiedCompletionId(b, combo));
#endif
        }
      std::vector<int> signal(contexts * kFlagcxTestUnifiedCompletionCount, -1);
      for (int round = 0; round < 100; ++round)
        for (int b : order)
          for (int combo = 0; combo < 18; ++combo) {
            int id = (b % contexts) * kFlagcxTestUnifiedCompletionCount +
                     unifiedCompletionId(b, combo);
            signal[id] = 0;
            signal[id] += 3;
            assert(signal[id] == 3);
          }
      for (int b = 0; b < kFlagcxTestUnifiedCtas; ++b)
        for (int combo = 0; combo < 18; ++combo)
          assert(signal[(b % contexts) * kFlagcxTestUnifiedCompletionCount +
                        unifiedCompletionId(b, combo)] == 3);
      for (int ctx = 0; ctx < contexts; ++ctx)
        for (int id = 0; id < kFlagcxTestUnifiedCompletionCount; ++id)
          if (!owners.count({ctx, id}))
            assert(signal[ctx * kFlagcxTestUnifiedCompletionCount + id] == -1);
    } while (std::next_permutation(order.begin(), order.end()));
  }
  std::printf("signal ownership/payload capacity: PASS "
              "(grid stride, 1-4 contexts, all orders of %d CTA(s))\n",
              kFlagcxTestUnifiedCtas);
}
