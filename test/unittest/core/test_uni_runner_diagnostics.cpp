#include "adaptor.h"
#include "uni_runner_impl.h"
#include <cstdlib>
#include <gtest/gtest.h>
#include <set>
#include <string>
#include <vector>

namespace {
class UniRunnerDiagnosticsTest : public ::testing::Test {
protected:
  inline static UniRunnerDiagnosticsTest *active;
  flagcxDeviceAdaptor fake{}, *saved = nullptr;
  flagcxUniRunnerState state{};
  uint64_t flags[3]{};
  void *addresses[3] = {flags, flags + 1, flags + 2};
  bool hadEnv = false;
  std::string savedEnv;
  std::set<void *> owners;
  std::vector<std::pair<void *, uint64_t>> writes;
  int allocations = 0, failWrite = 0;
  bool failAlloc = false, failAlias = false, failFree = false;

  void SetUp() override {
    active = this;
    saved = deviceAdaptor;
    const char *value = std::getenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS");
    hadEnv = value != nullptr;
    savedEnv = value == nullptr ? "" : value;
    setenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS", "1", 1);
    state.numDagNodes = 3;
    state.streamFlags = addresses;
    state.streamFlagsSize = 3;
    fake.deviceMalloc = [](void **ptr, size_t bytes, flagcxMemType_t type,
                           flagcxStream_t) {
      EXPECT_EQ(type, flagcxMemHost);
      *ptr = std::malloc(bytes);
      active->owners.insert(*ptr);
      ++active->allocations;
      return active->failAlloc ? flagcxRemoteError : flagcxSuccess;
    };
    fake.deviceFree = [](void *ptr, flagcxMemType_t type, flagcxStream_t) {
      EXPECT_EQ(type, flagcxMemHost);
      if (active->failFree)
        return flagcxInProgress;
      EXPECT_EQ(active->owners.erase(ptr), 1u);
      std::free(ptr);
      return flagcxSuccess;
    };
    fake.hostGetDevicePointer = [](void **device, void *host) {
      if (active->failAlias)
        return flagcxRemoteError;
      *device = static_cast<char *>(host) + 64;
      return flagcxSuccess;
    };
    fake.streamWriteValue64 = [](flagcxStream_t, void *ptr, uint64_t value,
                                 int flags) {
      EXPECT_EQ(flags, 0);
      active->writes.emplace_back(ptr, value);
      return active->writes.size() == static_cast<size_t>(active->failWrite)
                 ? flagcxRemoteError
                 : flagcxSuccess;
    };
    deviceAdaptor = &fake;
  }
  void TearDown() override {
    failFree = false;
    EXPECT_EQ(releaseUniRunnerDagDiagnostics(&state), flagcxSuccess);
    EXPECT_TRUE(owners.empty());
    deviceAdaptor = saved;
    if (hadEnv)
      setenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS", savedEnv.c_str(), 1);
    else
      unsetenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS");
  }
};

TEST_F(UniRunnerDiagnosticsTest, DisabledPublishesOnlyTheOriginalDoneFlag) {
  unsetenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS");
  ASSERT_EQ(prepareUniRunnerDagDiagnostics(&state, 2), flagcxSuccess);
  EXPECT_EQ(allocations, 0);
  EXPECT_EQ(publishUniRunnerDagDone(&state, 1, nullptr), flagcxSuccess);
  ASSERT_EQ(writes.size(), 1u);
  EXPECT_EQ(writes[0],
            std::make_pair(addresses[1], uint64_t(flagcxStreamFlagDone)));
}

TEST_F(UniRunnerDiagnosticsTest, DonePrecedesMarkerAndUsesMappedDeviceAlias) {
  ASSERT_EQ(prepareUniRunnerDagDiagnostics(&state, 2), flagcxSuccess);
  EXPECT_EQ(state.dagDiagnosticRank, 2);
  EXPECT_EQ(state.dagDiagnosticCapacity, 3u);
  const int before = allocations;
  EXPECT_EQ(publishUniRunnerDagDone(&state, 1, nullptr), flagcxSuccess);
  EXPECT_EQ(allocations, before);
  ASSERT_EQ(writes.size(), 2u);
  EXPECT_EQ(writes[0],
            std::make_pair(addresses[1], uint64_t(flagcxStreamFlagDone)));
  EXPECT_EQ(
      writes[1],
      std::make_pair(static_cast<void *>(
                         static_cast<char *>(state.dagDiagnosticDevice) + 128),
                     uint64_t(1)));
  EXPECT_EQ(*static_cast<uint64_t *>(state.dagDiagnosticHost), 0u);
}

TEST_F(UniRunnerDiagnosticsTest, FailedDoneCannotPublishMarker) {
  ASSERT_EQ(prepareUniRunnerDagDiagnostics(&state, 0), flagcxSuccess);
  failWrite = 1;
  EXPECT_EQ(publishUniRunnerDagDone(&state, 0, nullptr), flagcxRemoteError);
  EXPECT_EQ(writes.size(), 1u);
}

TEST_F(UniRunnerDiagnosticsTest, MarkerFailureRetainsOwnerUntilDrainCleanup) {
  ASSERT_EQ(prepareUniRunnerDagDiagnostics(&state, 0), flagcxSuccess);
  failWrite = 2;
  EXPECT_EQ(publishUniRunnerDagDone(&state, 0, nullptr), flagcxRemoteError);
  EXPECT_NE(state.dagDiagnosticHost, nullptr);
  failFree = true;
  EXPECT_EQ(releaseUniRunnerDagDiagnostics(&state), flagcxInProgress);
  EXPECT_NE(state.dagDiagnosticHost, nullptr);
  EXPECT_EQ(owners.size(), 1u);
}

TEST_F(UniRunnerDiagnosticsTest, InvalidBindingPublishesNothing) {
  ASSERT_EQ(prepareUniRunnerDagDiagnostics(&state, 0), flagcxSuccess);
  EXPECT_EQ(publishUniRunnerDagDone(&state, -1, nullptr),
            flagcxInvalidArgument);
  EXPECT_EQ(publishUniRunnerDagDone(&state, 3, nullptr), flagcxInvalidArgument);
  state.dagDiagnosticCapacity = 1;
  EXPECT_EQ(publishUniRunnerDagDone(&state, 1, nullptr), flagcxInvalidUsage);
  EXPECT_TRUE(writes.empty());
}

TEST_F(UniRunnerDiagnosticsTest, AliasFailureCanRetryWithoutReallocating) {
  failAlias = true;
  EXPECT_EQ(prepareUniRunnerDagDiagnostics(&state, 0), flagcxRemoteError);
  EXPECT_FALSE(state.dagDiagnosticsEnabled);
  EXPECT_NE(state.dagDiagnosticHost, nullptr);
  failAlias = false;
  EXPECT_EQ(prepareUniRunnerDagDiagnostics(&state, 0), flagcxSuccess);
  EXPECT_EQ(allocations, 1);
  *static_cast<uint64_t *>(state.dagDiagnosticHost) = 1;
  EXPECT_EQ(prepareUniRunnerDagDiagnostics(&state, 0), flagcxSuccess);
  EXPECT_EQ(*static_cast<uint64_t *>(state.dagDiagnosticHost), 0u);
  EXPECT_EQ(allocations, 1);
}

TEST_F(UniRunnerDiagnosticsTest, FailedAllocationOwnerIsReleasedBeforeRetry) {
  failAlloc = true;
  EXPECT_EQ(prepareUniRunnerDagDiagnostics(&state, 0), flagcxRemoteError);
  EXPECT_FALSE(state.dagDiagnosticAllocated);
  failAlloc = false;
  failFree = true;
  EXPECT_EQ(prepareUniRunnerDagDiagnostics(&state, 0), flagcxInProgress);
  EXPECT_EQ(allocations, 1);
  failFree = false;
  EXPECT_EQ(prepareUniRunnerDagDiagnostics(&state, 0), flagcxSuccess);
  EXPECT_EQ(allocations, 2);
  EXPECT_EQ(owners.size(), 1u);
}
} // namespace
