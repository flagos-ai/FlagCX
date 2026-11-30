#ifndef FLAGCX_TEST_DEVICE_API_BUFFER_H_
#define FLAGCX_TEST_DEVICE_API_BUFFER_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

// Keep the existing 18-combination payload layout. Small sweeps must also
// accommodate rank tags, packed S24 scalars and the strided S18B readback.
inline size_t deviceApiUnifiedBufferSize(size_t maximum, size_t ranks,
                                         size_t rankTagCombos) {
  const size_t limit = std::numeric_limits<size_t>::max();
  maximum = std::max(maximum, sizeof(float));
  if (maximum > limit / 18 || ranks == 0 || rankTagCombos == 0 ||
      ranks > limit / rankTagCombos ||
      ranks * rankTagCombos > limit / sizeof(float))
    return 0;
#ifdef FLAGCX_ASCEND_PUTVALUE_LINE_STRIDE
  const size_t putValueStride = 128;
#else
  const size_t putValueStride = sizeof(uint64_t);
#endif
  size_t capacity =
      std::max({18 * maximum, ranks * rankTagCombos * sizeof(float),
                12 * sizeof(uint64_t), 6 * putValueStride});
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
