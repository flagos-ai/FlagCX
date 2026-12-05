#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

// Hardware-independent calculation shared with the suite's CPU contract tests.
struct PerfSuiteStats {
  double maximum, minimum, mean, algorithmBandwidth, busBandwidth;
};

inline PerfSuiteStats perfSuiteStats(const std::vector<double> &times,
                                     size_t bytes, double factor) {
  if (times.empty() || bytes == 0 || !std::isfinite(factor) || factor <= 0)
    throw std::invalid_argument("invalid performance measurement");
  double sum = 0;
  for (double time : times) {
    if (!std::isfinite(time) || time <= 0)
      throw std::invalid_argument("invalid rank elapsed time");
    sum += time;
  }
  const double maximum = *std::max_element(times.begin(), times.end());
  const double bandwidth = static_cast<double>(bytes) / 1e9 / maximum;
  return {maximum, *std::min_element(times.begin(), times.end()),
          sum / times.size(), bandwidth, bandwidth * factor};
}
