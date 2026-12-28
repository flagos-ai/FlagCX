/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_COMPLETION_SEQUENCE_H_
#define FLAGCX_COMPLETION_SEQUENCE_H_

#include "flagcx_kernel_core.h"
#include <cstdint>

// The sequence domain belongs to a protocol, not to its API parameter.
// A 64-bit Default counter still has a 56-bit default argument. Its wait
// uses numeric ordering and must not straddle a uint64_t rollover.
namespace flagcxCompletion {
constexpr uint32_t half32 = uint32_t{1} << 31;
constexpr uint32_t maxOutstanding32 = half32 - 1;

FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool ambiguous32(uint32_t a,
                                                          uint32_t b) {
  return a - b == half32;
}

// Distances greater than a half turn cannot be disambiguated from old
// observations. Producers must bound the *aggregate* outstanding distance.
FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool before32(uint32_t a, uint32_t b) {
  return b - a != 0 && b - a <= maxOutstanding32;
}

template <class Word>
FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr Word advance(Word current,
                                                      Word delta) {
  return static_cast<Word>(current + delta);
}

template <class Word>
FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr Word distance(Word now,
                                                       Word previous) {
  return static_cast<Word>(now - previous);
}

// Form the product in the GM address domain even on xpu3 (32-bit size_t).
FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr uint64_t
offset(int context, uint64_t stride, unsigned slot, unsigned words = 1) {
  return (uint64_t(context) * stride + slot) * words;
}

// Only received tickets participate in the baseline. Readers retain their
// backend's address space and cache policy.
template <class Word, class Reader>
FLAGCX_DEVICE_INLINE_FUNC Word snapshot(Reader read, int sources) {
  Word sum = 0;
  for (int src = 0; src < sources; ++src)
    sum = advance(sum, read(src));
  return sum;
}
// One cooperative group owns the shadow for the duration of the call.
// Snapshot before the wait's entry sync. Publish once and use the existing
// shadow as a broadcast slot, including for per-thread output pointers.
template <class Word, class Net, class Coop, class Ptr, class Uint, class Order>
FLAGCX_DEVICE_INLINE_FUNC void follow(const Net &net, Coop coop, unsigned id,
                                      Ptr shadow, Uint leastDelta, Uint *before,
                                      Uint *delta, int bits, Order order) {
  coop.sync();
  const Word old = static_cast<Word>(*shadow);
  const Word target = advance(old, Word(leastDelta));
  coop.sync();
  net.waitSignal(coop, id, target, bits, order);
  if (coop.threadRank() == 0) {
    const Word observed = static_cast<Word>(net.readSignal(id, bits, order));
    // A provider can terminate the wait on error. Do not publish a target
    // it never observed.
    if (sizeof(Word) == 4 ? distance(observed, target) <= maxOutstanding32
                          : observed >= target)
      *shadow = observed;
  }
  coop.sync();
  const Word now = static_cast<Word>(*shadow);
  if (before)
    *before = static_cast<Uint>(old);
  if (delta)
    *delta = static_cast<Uint>(distance(now, old));
  coop.sync();
}
} // namespace flagcxCompletion
#endif
