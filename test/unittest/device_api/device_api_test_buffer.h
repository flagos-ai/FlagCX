#ifndef FLAGCX_TEST_DEVICE_API_BUFFER_H_
#define FLAGCX_TEST_DEVICE_API_BUFFER_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

// Payload groups are independent of completion slots. The default preserves
// the 18-combination layout; variant rounds use six groups split across CTAs.
// Small sweeps also accommodate rank tags, per-CTA S24 scalars and S18B.
inline size_t deviceApiUnifiedBufferSize(size_t maximum, size_t ranks,
                                         size_t rankTagCombos,
                                         size_t payloadGroups = 18,
                                         size_t payloadCtas = 1) {
  const size_t limit = std::numeric_limits<size_t>::max();
  if (payloadGroups == 0 || payloadCtas == 0 ||
      payloadCtas > limit / (12 * sizeof(uint64_t)))
    return 0;
  maximum = std::max(maximum, payloadCtas * sizeof(float));
  if (maximum > limit / payloadGroups || ranks == 0 || rankTagCombos == 0 ||
      ranks > limit / rankTagCombos ||
      ranks * rankTagCombos > limit / sizeof(float))
    return 0;
#ifdef FLAGCX_ASCEND_PUTVALUE_LINE_STRIDE
  const size_t putValueStride = 128;
#else
  const size_t putValueStride = sizeof(uint64_t);
#endif
  size_t capacity =
      std::max({payloadGroups * maximum, ranks * rankTagCombos * sizeof(float),
                payloadCtas * 12 * sizeof(uint64_t), 6 * putValueStride});
  // Host scratch uses float[]. Round the allocation up so it has the same
  // capacity as the registered device buffer, including for odd byte limits.
  const size_t tail = capacity % sizeof(float);
  if (tail != 0) {
    const size_t padding = sizeof(float) - tail;
    if (capacity > limit - padding)
      return 0;
    capacity += padding;
  }
  return capacity;
}

#endif // FLAGCX_TEST_DEVICE_API_BUFFER_H_
