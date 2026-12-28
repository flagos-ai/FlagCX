#pragma once

#include "cleanup_flagcx.hpp"
#include "flagcx.h"
#include <c10/util/CallOnce.h>
#include <c10/util/Exception.h>
#include <optional>
#include <string>

// Macro to throw on a non-successful Flagcx return value.
#define C10D_FLAGCX_CHECK(cmd, failureReason)                                  \
  do {                                                                         \
    flagcxResult_t flagcxCheckResult_ =                                        \
        flagcxTorchCoreCall([&] { return (cmd); });                            \
    if (flagcxCheckResult_ != flagcxSuccess) {                                 \
      std::string err =                                                        \
          "FLAGCX error in: " + std::string(__FILE__) + ":" +                  \
          std::to_string(__LINE__) +                                           \
          ", " /*+ flagcxGetErrorWithVersion(result)*/ + "\n" +                \
          getFlagcxErrorDetailStr(flagcxCheckResult_, failureReason);          \
      TORCH_CHECK_WITH(DistBackendError, false, err);                          \
    }                                                                          \
  } while (0)

namespace c10d {

std::string getFlagcxVersion();

std::string flagcxGetErrorWithVersion(flagcxResult_t error);

// Provides additional detail into Flagcx error codes based on when these are
// thrown in the Flagcx codebase.
std::string getFlagcxErrorDetailStr(
    flagcxResult_t error,
    std::optional<std::string> processGroupFailureReason = std::nullopt);

} // namespace c10d
