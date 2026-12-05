#pragma once

#include <chrono>
#include <fstream>
#include <glob.h>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

struct PerfSuiteCounter {
  std::string path;
  uint64_t idleBefore = 0, before = 0, after = 0, idleAfter = 0;
};

inline bool perfSuiteReadCounters(std::vector<PerfSuiteCounter> &counters,
                                  int phase) {
  bool valid = !counters.empty();
  for (auto &counter : counters) {
    uint64_t value = 0;
    std::ifstream input(counter.path);
    valid = static_cast<bool>(input >> value) && valid;
    switch (phase) {
      case 0:
        counter.idleBefore = value;
        break;
      case 1:
        counter.before = value;
        break;
      case 2:
        counter.after = value;
        break;
      case 3:
        counter.idleAfter = value;
        break;
    }
  }
  return valid;
}

inline bool perfSuiteCounterSelected(const std::string &path) {
  // A single physical host simulates both nodes. Sample the union of their
  // selected ports, rather than only rank zero's collective HCA.
  const char *selection = getenv("FLAGCX_PERF_PROBE_HCAS");
  if (selection == nullptr)
    selection = getenv("FLAGCX_IB_HCA");
  if (selection == nullptr || *selection == '\0')
    return true;
  std::string spec(selection);
  bool exclude = spec[0] == '^';
  if (exclude)
    spec.erase(0, 1);
  bool exact = !spec.empty() && spec[0] == '=';
  if (exact)
    spec.erase(0, 1);
  const size_t deviceStart = std::string("/sys/class/infiniband/").size();
  const size_t deviceEnd = path.find('/', deviceStart);
  const std::string device = path.substr(deviceStart, deviceEnd - deviceStart);
  const size_t portStart = path.find("/ports/", deviceEnd) + 7;
  const std::string port =
      path.substr(portStart, path.find('/', portStart) - portStart);
  std::istringstream entries(spec);
  std::string entry;
  bool matched = false;
  while (std::getline(entries, entry, ',')) {
    const size_t colon = entry.find(':');
    std::string name = entry.substr(0, colon);
    bool deviceMatches =
        exact ? device == name : device.compare(0, name.size(), name) == 0;
    matched = matched || (deviceMatches && (colon == std::string::npos ||
                                            entry.substr(colon + 1) == port));
  }
  return exclude ? !matched : matched;
}

inline std::string perfSuiteNativeProbe(PerfContext &ctx, PerfCollFn collFn) {
  const bool native = strcmp(perfSuiteEnv("FLAGCX_PERF_RUNNER"), "homo") == 0;
  const bool inter =
      strcmp(perfSuiteEnv("FLAGCX_PERF_TOPOLOGY"), "simulated-2x4") == 0;
  if (!native || !inter)
    return "{\"status\":\"NOT_REQUIRED\",\"scope\":\"node_mapping\"}";

  std::vector<PerfSuiteCounter> counters;
  if (ctx.proc == 0 && strcmp(perfSuiteEnv("FLAGCX_PERF_NATIVE_PROBE"),
                              "sysfs_ib_port_data") == 0) {
    for (const char *direction : {"xmit", "rcv"}) {
      glob_t paths = {};
      std::string pattern =
          std::string("/sys/class/infiniband/*/ports/*/counters/port_") +
          direction + "_data";
      if (glob(pattern.c_str(), 0, nullptr, &paths) == 0)
        for (size_t i = 0; i < paths.gl_pathc; ++i) {
          PerfSuiteCounter counter;
          counter.path = paths.gl_pathv[i];
          if (perfSuiteCounterSelected(counter.path))
            counters.push_back(counter);
        }
      globfree(&paths);
    }
  }
  // Counters are host-wide; read once, with all ranks idle in the controls.
  // Initialization, registration and first-use channel creation are completed.
  bool readable = true;
  int available = 0;
  MPI_Barrier(MPI_COMM_WORLD);
  if (ctx.proc == 0)
    available = perfSuiteReadCounters(counters, 0) ? 1 : 0;
  // Every rank must take the same branch before any probe collectives.
  MPI_Bcast(&available, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (!available) {
    if (ctx.proc != 0)
      return "{}";
    return "{\"status\":\"UNAVAILABLE\",\"scope\":\"aggregate_port_data_"
           "activity\","
           "\"provider\":\"sysfs_ib_port_data\",\"unit_bytes\":4,\"comm_"
           "bytes\":" +
           std::to_string(ctx.maxBytes) +
           ",\"readable\":false,\"reason\":\"No readable native port data "
           "counters\","
           "\"counters\":[]}";
  }
  if (ctx.proc == 0) {
    usleep(100000);
    readable = perfSuiteReadCounters(counters, 1);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  const uint64_t target = uint64_t{64} << 20;
  const int iterations = static_cast<int>(
      std::max<uint64_t>(1, (target + ctx.maxBytes - 1) / ctx.maxBytes));
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < iterations; ++i)
    collFn(ctx, ctx.maxBytes / sizeof(float));
  PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));
  MPI_Barrier(MPI_COMM_WORLD);
  double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  if (ctx.proc == 0) {
    readable = perfSuiteReadCounters(counters, 2) && readable;
    usleep(100000);
    readable = perfSuiteReadCounters(counters, 3) && readable;
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (ctx.proc != 0)
    return "{}";
  uint64_t idle = 0, active = 0;
  bool monotonic = true;
  for (auto &c : counters) {
    monotonic = monotonic && c.idleBefore <= c.before && c.before <= c.after &&
                c.after <= c.idleAfter;
    if (readable && monotonic) {
      idle += (c.before - c.idleBefore + c.idleAfter - c.after) * 4;
      active += (c.after - c.before) * 4;
    }
  }
  const uint64_t minimum =
      static_cast<uint64_t>(iterations) * ctx.maxBytes / 16;
  const double idleEstimate = idle * seconds / 0.2;
  bool verified = readable && monotonic && active >= minimum &&
                  active >= (uint64_t{1} << 20) && idleEstimate <= active * 0.1;
  const char *status =
      !readable ? "UNAVAILABLE" : (verified ? "VERIFIED" : "NOT_VERIFIED");
  const char *reason =
      !readable    ? "Native port data counters became unreadable"
      : !monotonic ? "Native data counter reset or wrapped"
      : active < minimum || active < (uint64_t{1} << 20)
          ? "Native data activity is insufficient"
      : !verified
          ? "Native data activity is indistinguishable from idle traffic"
          : "Aggregate port data activity observed";
  std::ostringstream result;
  result.precision(17);
  result << "{\"status\":\"" << status << "\",\"reason\":\"" << reason
         << "\",\"scope\":\"aggregate_port_data_activity\",\"provider\":"
            "\"sysfs_ib_port_data\",\"unit_bytes\":4"
         << ",\"comm_bytes\":" << ctx.maxBytes
         << ",\"iterations\":" << iterations << ",\"probe_seconds\":" << seconds
         << ",\"idle_seconds\":0.2"
         << ",\"readable\":" << (readable ? "true" : "false")
         << ",\"counters\":[";
  for (size_t i = 0; i < counters.size(); ++i) {
    auto &c = counters[i];
    result << (i ? "," : "") << "{\"path\":\"" << c.path
           << "\",\"idle_before\":" << c.idleBefore
           << ",\"before\":" << c.before << ",\"after\":" << c.after
           << ",\"idle_after\":" << c.idleAfter << "}";
  }
  result << "]}";
  return result.str();
}
