// Real configuration-input cases for FlagCX's host parameter loader.

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <unistd.h>

#include <gtest/gtest.h>

#include "param.h"

namespace {

class ScopedEnvironmentVariable {
public:
  explicit ScopedEnvironmentVariable(std::string name)
      : name_(std::move(name)) {
    if (const char *value = std::getenv(name_.c_str()))
      previous_ = value;
  }

  ~ScopedEnvironmentVariable() {
    if (previous_)
      setenv(name_.c_str(), previous_->c_str(), 1);
    else
      unsetenv(name_.c_str());
  }

private:
  std::string name_;
  std::optional<std::string> previous_;
};

class ParamCoverageTest : public ::testing::Test {
protected:
  void SetUp() override {
    param_env_ = std::make_unique<ScopedEnvironmentVariable>(
        "FLAGCX_COVERAGE_PARAM_VALUE");
    unsetenv("FLAGCX_COVERAGE_PARAM_VALUE");
  }

  std::unique_ptr<ScopedEnvironmentVariable> param_env_;
};

TEST_F(ParamCoverageTest, EmptyEnvironmentValueUsesDefault) {
  setenv("FLAGCX_COVERAGE_PARAM_VALUE", "", 1);
  int64_t cache = std::numeric_limits<int64_t>::min();

  flagcxLoadParam("FLAGCX_COVERAGE_PARAM_VALUE", 17,
                  std::numeric_limits<int64_t>::min(), &cache);

  EXPECT_EQ(cache, 17);
}

TEST_F(ParamCoverageTest, NonNumericValueUsesStrtollResult) {
  setenv("FLAGCX_COVERAGE_PARAM_VALUE", "not-a-number", 1);
  int64_t cache = std::numeric_limits<int64_t>::min();

  flagcxLoadParam("FLAGCX_COVERAGE_PARAM_VALUE", 23,
                  std::numeric_limits<int64_t>::min(), &cache);

  EXPECT_EQ(cache, 0);
}

TEST_F(ParamCoverageTest, OutOfRangeValueUsesDefault) {
  setenv("FLAGCX_COVERAGE_PARAM_VALUE", "999999999999999999999999999999", 1);
  int64_t cache = std::numeric_limits<int64_t>::min();

  flagcxLoadParam("FLAGCX_COVERAGE_PARAM_VALUE", 23,
                  std::numeric_limits<int64_t>::min(), &cache);

  EXPECT_EQ(cache, 23);
}

TEST_F(ParamCoverageTest, CachedValueDoesNotChangeWithEnvironment) {
  constexpr int64_t uninitialized = std::numeric_limits<int64_t>::min();
  int64_t cache = uninitialized;
  setenv("FLAGCX_COVERAGE_PARAM_VALUE", "31", 1);
  flagcxLoadParam("FLAGCX_COVERAGE_PARAM_VALUE", 0, uninitialized, &cache);

  setenv("FLAGCX_COVERAGE_PARAM_VALUE", "47", 1);
  flagcxLoadParam("FLAGCX_COVERAGE_PARAM_VALUE", 0, uninitialized, &cache);

  EXPECT_EQ(cache, 31);
}

TEST_F(ParamCoverageTest,
       EnvironmentFileParsesValuesAndPreservesExistingVariables) {
  char path[] = "/tmp/flagcx-coverage-param-XXXXXX";
  const int fd = mkstemp(path);
  ASSERT_GE(fd, 0);
  close(fd);

  const std::string existing_name = "FLAGCX_COVERAGE_FILE_EXISTING";
  const std::string new_name = "FLAGCX_COVERAGE_FILE_NEW";
  ScopedEnvironmentVariable existing_env(existing_name);
  ScopedEnvironmentVariable new_env(new_name);
  setenv(existing_name.c_str(), "process-value", 1);
  unsetenv(new_name.c_str());
  {
    std::ofstream config(path);
    ASSERT_TRUE(config.good());
    config << "FLAGCX_COVERAGE_FILE_EXISTING=file-value\n";
    config << "FLAGCX_COVERAGE_FILE_NEW=left=right\n";
    config << "malformed-line\n";
  }

  setEnvFile(path);

  EXPECT_STREQ(getenv(existing_name.c_str()), "process-value");
  ASSERT_NE(getenv(new_name.c_str()), nullptr);
  EXPECT_STREQ(getenv(new_name.c_str()), "left=right");

  std::remove(path);
}

TEST_F(ParamCoverageTest, MissingEnvironmentFileLeavesProcessEnvironmentAlone) {
  const std::string name = "FLAGCX_COVERAGE_FILE_MISSING";
  ScopedEnvironmentVariable env(name);
  unsetenv(name.c_str());

  setEnvFile("/tmp/flagcx-coverage-file-that-does-not-exist");

  EXPECT_EQ(getenv(name.c_str()), nullptr);
}

} // namespace
