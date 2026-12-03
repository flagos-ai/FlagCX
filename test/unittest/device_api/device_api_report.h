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

  void report(const char *caseId, size_t sizeBytes, const char *status) const {
    // One complete, flushed record; do not depend on other ranks' size banners.
    std::printf(
        "FLAGCX_DEVICE_API_RESULT {\"version\":1,\"binary\":\"%s\","
        "\"rank\":%d,\"case\":\"%s\",\"size_bytes\":%zu,\"status\":\"%s\"}\n",
        binary_, rank_, caseId, sizeBytes, status);
    std::fflush(stdout);
  }

private:
  const char *binary_;
  int rank_;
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
                                                                 : "PASS");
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
