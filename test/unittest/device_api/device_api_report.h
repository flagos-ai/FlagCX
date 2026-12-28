#ifndef FLAGCX_TEST_DEVICE_API_REPORT_H_
#define FLAGCX_TEST_DEVICE_API_REPORT_H_

#include <cstddef>
#include <cstdio>
#include <map>
#include <string>
#include <utility>

// Report once after a required case's repetitions/subcases have been graded.
// Size is the requested sweep size, before payload rounding. All string fields
// are fixed test identifiers/status literals, so no JSON escaping is needed.
class DeviceApiReporter {
public:
  DeviceApiReporter(const char *binary, int rank)
      : binary_(binary), rank_(rank) {}

  void report(const char *caseId, size_t sizeBytes, const char *status,
              int rounds = 0, const char *reason = "",
              const std::string &executed = "") const {
    // S16 has no payload. Operation names and reasons are fixed identifiers.
    std::string extra;
    if (sizeBytes == 0)
      extra = ",\"rounds\":" + std::to_string(rounds) + ",\"reason\":\"" +
              reason + "\",\"executed\":[" + executed + "]";
    // One complete, flushed record; do not depend on other ranks' size banners.
    std::printf(
        "FLAGCX_DEVICE_API_RESULT {\"version\":1,\"binary\":\"%s\","
        "\"rank\":%d,\"case\":\"%s\",\"size_bytes\":%zu,\"status\":\"%s\"%s}\n",
        binary_, rank_, caseId, sizeBytes, status, extra.c_str());
    std::fflush(stdout);
  }

private:
  const char *binary_;
  int rank_;
};

// Keep actual operation coverage in the single S16 record for this rank.
// A missing or duplicate invocation in any round must not be masked by a
// later successful launch.
class DeviceApiBarrierReporter {
public:
  void record(const char *name, int round, bool ok) {
    int &count = counts_[name];
    passed_ &= ok && round == count;
    ++count;
  }

  bool finish(const char *binary, int rank, int rounds,
              const char *reason = "") const {
    std::string executed;
    bool pass = passed_ && !counts_.empty();
    for (const auto &item : counts_) {
      pass &= item.second == rounds;
      if (!executed.empty())
        executed += ",";
      executed += "\"" + item.first + "\"";
    }
    DeviceApiReporter(binary, rank)
        .report("S16", 0, pass ? "PASS" : "FAIL", rounds, reason, executed);
    return pass;
  }

private:
  bool passed_ = true;
  std::map<std::string, int> counts_;
};

// Internal stress rounds revisit every sweep size. Emit only after all rounds
// for a case/size have been graded; an earlier FAIL/SKIP cannot become PASS.
class DeviceApiRepeatedReporter {
public:
  DeviceApiRepeatedReporter(const char *binary, int rank, int repeats)
      : reporter_(binary, rank), repeats_(repeats) {}

  void report(const char *caseId, size_t sizeBytes, const char *status) {
    Result &result = results_[std::make_pair(sizeBytes, std::string(caseId))];
    result.failed |=
        std::string(status) != "PASS" && std::string(status) != "SKIP";
    result.skipped |= std::string(status) == "SKIP";
    ++result.rounds;
    if (result.rounds >= repeats_)
      reporter_.report(caseId, sizeBytes,
                       result.failed || result.rounds > repeats_ ? "FAIL"
                       : result.skipped                          ? "SKIP"
                                                                 : "PASS",
                       result.rounds);
  }

private:
  struct Result {
    int rounds = 0;
    bool failed = false, skipped = false;
  };
  DeviceApiReporter reporter_;
  int repeats_;
  std::map<std::pair<size_t, std::string>, Result> results_;
};

#endif // FLAGCX_TEST_DEVICE_API_REPORT_H_
