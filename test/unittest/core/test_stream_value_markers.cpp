#include "adaptor.h"
#include "launch_kernel.h"
#include <cstdlib>
#include <gtest/gtest.h>
#include <set>
#include <string>
#include <vector>

namespace {

class StreamValueMarkersTest : public ::testing::Test {
protected:
  inline static StreamValueMarkersTest *active;
  flagcxDeviceAdaptor fake{}, *savedAdaptor = nullptr;
  flagcxStreamValueSemaphore *semaphore = nullptr;
  bool hadEnv = false;
  std::string savedEnv;
  std::vector<std::string> commands;
  std::vector<void *> writeAddresses;
  std::set<void *> allocations;
  std::set<flagcxEvent_t> events;
  flagcxResult_t completionResult = flagcxSuccess, tailResult = flagcxSuccess;
  int mallocCalls = 0, writes = 0, records = 0;
  int originalQueries = 0, tailQueries = 0;
  int failAllocationCall = 0;
  flagcxResult_t allocationError = flagcxRemoteError;
  int failWrite = 0, failRecord = 0;
  bool failAlias = false, failAllocation = false, failCreate = false;
  bool failDestroy = false, failFree = false;
  char streamToken;
  flagcxStream_t stream() {
    return reinterpret_cast<flagcxStream_t>(&streamToken);
  }

  void SetUp() override {
    active = this;
    savedAdaptor = deviceAdaptor;
    ASSERT_EQ(streamValueBufferPool.clear(), flagcxSuccess);
    const char *value = std::getenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS");
    hadEnv = value != nullptr;
    savedEnv = value == nullptr ? "" : value;
    setenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS", "1", 1);
    fake.deviceMalloc = [](void **ptr, size_t bytes, flagcxMemType_t type,
                           flagcxStream_t) {
      EXPECT_EQ(type, flagcxMemHost);
      ++active->mallocCalls;
      *ptr = std::malloc(bytes);
      if (*ptr != nullptr)
        active->allocations.insert(*ptr);
      // Include an allocation owner returned together with an error.
      return active->failAllocation ||
                     active->mallocCalls == active->failAllocationCall
                 ? active->allocationError
                 : flagcxSuccess;
    };
    fake.deviceFree = [](void *ptr, flagcxMemType_t, flagcxStream_t) {
      if (active->failFree)
        return flagcxInProgress;
      EXPECT_EQ(active->allocations.erase(ptr), 1u);
      std::free(ptr);
      return flagcxSuccess;
    };
    fake.hostGetDevicePointer = [](void **ptr, void *host) {
      if (active->failAlias)
        return flagcxRemoteError;
      // Deliberately distinct aliases: commands must use the device address.
      *ptr = static_cast<char *>(host) + 64;
      return flagcxSuccess;
    };
    fake.eventCreate = [](flagcxEvent_t *event, flagcxEventType_t) {
      if (active->failCreate)
        return flagcxRemoteError;
      *event = reinterpret_cast<flagcxEvent_t>(std::malloc(1));
      active->events.insert(*event);
      return flagcxSuccess;
    };
    fake.eventDestroy = [](flagcxEvent_t event) {
      if (active->failDestroy)
        return flagcxInProgress;
      EXPECT_EQ(active->events.erase(event), 1u);
      std::free(event);
      return flagcxSuccess;
    };
    fake.streamWriteValue64 = [](flagcxStream_t stream, void *ptr,
                                 uint64_t value, int flags) {
      EXPECT_EQ(stream, active->stream());
      EXPECT_EQ(value, 1u);
      EXPECT_EQ(flags, 0);
      auto *sem = active->semaphore;
      const char *label = ptr == sem->dSignals             ? "start"
                          : ptr == sem->dDiagnosticMarkers ? "after_wait"
                                                           : "after_event";
      active->commands.emplace_back(label);
      active->writeAddresses.push_back(ptr);
      return ++active->writes == active->failWrite ? flagcxRemoteError
                                                   : flagcxSuccess;
    };
    fake.streamWaitValue64 = [](flagcxStream_t stream, void *ptr,
                                uint64_t value, int flags) {
      EXPECT_EQ(stream, active->stream());
      EXPECT_EQ(ptr, static_cast<char *>(active->semaphore->dSignals) + 8);
      EXPECT_EQ(value, 1u);
      EXPECT_EQ(flags, 0);
      active->commands.emplace_back("wait");
      return flagcxSuccess;
    };
    fake.eventRecord = [](flagcxEvent_t event, flagcxStream_t stream) {
      EXPECT_EQ(stream, active->stream());
      EXPECT_EQ(active->events.count(event), 1u);
      active->commands.emplace_back(
          event == active->semaphore->diagnosticTailEvent ? "tail" : "event");
      return ++active->records == active->failRecord ? flagcxRemoteError
                                                     : flagcxSuccess;
    };
    fake.eventQuery = [](flagcxEvent_t event) {
      EXPECT_EQ(active->events.count(event), 1u);
      if (event == active->semaphore->diagnosticTailEvent) {
        ++active->tailQueries;
        return active->tailResult;
      }
      ++active->originalQueries;
      return active->completionResult;
    };
    // Any new synchronizing/callback operation would call an unset adaptor
    // entry, rather than silently succeeding in this test.
    deviceAdaptor = &fake;
  }

  void TearDown() override {
    failFree = false;
    EXPECT_EQ(streamValueBufferPool.clear(), flagcxSuccess);
    EXPECT_TRUE(events.empty());
    EXPECT_TRUE(allocations.empty());
    deviceAdaptor = savedAdaptor;
    if (hadEnv)
      setenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS", savedEnv.c_str(), 1);
    else
      unsetenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS");
  }
};

TEST_F(StreamValueMarkersTest, DisabledKeepsOriginalCommandSequence) {
  setenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS", "0", 1);
  flagcxStreamValueSemaphore sem;
  semaphore = &sem;
  ASSERT_EQ(sem.initResult, flagcxSuccess);
  EXPECT_EQ(mallocCalls, 1);
  ASSERT_EQ(sem.enqueueCompletion(stream()), flagcxSuccess);
  EXPECT_EQ(commands, (std::vector<std::string>{"start", "wait", "event"}));
  EXPECT_EQ(sem.diagnosticMarkers, nullptr);
  EXPECT_EQ(sem.diagnosticTailEvent, nullptr);
  EXPECT_EQ(sem.pollEnd(), 1);
}

TEST_F(StreamValueMarkersTest,
       PreallocatedNativeMarkersUseDeviceAliasesInOrder) {
  ASSERT_EQ(streamValueBufferPool.reserve(3), flagcxSuccess);
  const int preallocated = mallocCalls;
  flagcxStreamValueSemaphore sem;
  semaphore = &sem;
  ASSERT_EQ(sem.initResult, flagcxSuccess);
  ASSERT_EQ(sem.enqueueCompletion(stream()), flagcxSuccess);
  EXPECT_EQ(mallocCalls, preallocated);
  EXPECT_EQ(commands,
            (std::vector<std::string>{"start", "wait", "after_wait", "event",
                                      "after_event", "tail"}));
  ASSERT_EQ(writeAddresses.size(), 3u);
  EXPECT_EQ(writeAddresses[1],
            reinterpret_cast<char *>(sem.diagnosticMarkers) + 64);
  EXPECT_EQ(writeAddresses[2], static_cast<char *>(sem.dDiagnosticMarkers) +
                                   sem.diagnosticMarkerStride);
  EXPECT_NE(sem.diagnosticMarkers, sem.signals);
  EXPECT_EQ(sem.diagnosticStream, stream());
  EXPECT_NE(sem.diagnosticId, 0u);
  EXPECT_EQ(sem.diagnosticMarkers[0], 0u);
  EXPECT_EQ(sem.pollEnd(),
            1); // A zero marker must not override a completed event.
}

TEST_F(StreamValueMarkersTest, PositiveMarkersCannotOverridePendingCompletion) {
  flagcxStreamValueSemaphore sem;
  semaphore = &sem;
  ASSERT_EQ(sem.enqueueCompletion(stream()), flagcxSuccess);
  sem.diagnosticMarkers[0] = 1;
  *reinterpret_cast<uint64_t *>(
      reinterpret_cast<char *>(sem.diagnosticMarkers) +
      sem.diagnosticMarkerStride) = 1;
  completionResult = flagcxInProgress;
  EXPECT_EQ(sem.pollEnd(), 0);
  EXPECT_EQ(sem.release(), flagcxInProgress);
  EXPECT_NE(sem.signals, nullptr);
  completionResult = flagcxSuccess;
  EXPECT_EQ(sem.pollEnd(), 1);
}

TEST_F(StreamValueMarkersTest, MarkerChangesProduceRateLimitedTraceSnapshots) {
  FILE *log = tmpfile();
  ASSERT_NE(log, nullptr);
  struct RestoreDebug {
    int level = flagcxDebugLevel;
    uint64_t mask = flagcxDebugMask;
    FILE *file = flagcxDebugFile;
    ~RestoreDebug() {
      fclose(flagcxDebugFile);
      flagcxDebugFile = file;
      flagcxDebugMask = mask;
      flagcxDebugLevel = level;
    }
  } restore;
  flagcxDebugLevel = FLAGCX_LOG_TRACE;
  flagcxDebugMask = FLAGCX_PROXY;
  flagcxDebugFile = log;
  flagcxStreamValueSemaphore sem;
  semaphore = &sem;
  ASSERT_EQ(sem.enqueueCompletion(stream()), flagcxSuccess);
  tailResult = flagcxRemoteError;
  sem.traceCompletion("event_pending", 0, 1, true, flagcxInProgress);
  EXPECT_EQ(tailQueries, 1);
  EXPECT_EQ(originalQueries, 0);
  EXPECT_EQ(sem.getNotificationError(), flagcxSuccess);
  const long initial = ftell(log);
  sem.traceCompletion("event_pending", 0, 1, true, flagcxInProgress);
  EXPECT_EQ(ftell(log), initial);
  EXPECT_EQ(tailQueries, 1);
  sem.diagnosticMarkers[0] = 1;
  sem.traceCompletion("event_pending", 0, 1, true, flagcxInProgress);
  EXPECT_GT(ftell(log), initial);
  rewind(log);
  char contents[8192] = {};
  ASSERT_GT(fread(contents, 1, sizeof(contents) - 1, log), 0u);
  const std::string trace(contents);
  EXPECT_NE(trace.find("diagnostics=1 diagnostic_id="), std::string::npos);
  EXPECT_NE(trace.find("after_wait=1 after_event=0"), std::string::npos);
  EXPECT_NE(trace.find("device_markers="), std::string::npos);
  EXPECT_NE(trace.find("tail_query=queried tail_result=" +
                       std::to_string(static_cast<int>(flagcxRemoteError))),
            std::string::npos);
  completionResult = flagcxInProgress;
  tailResult = flagcxSuccess;
  sem.traceTime -= std::chrono::seconds(6);
  EXPECT_EQ(sem.pollEnd(),
            0); // Tail success cannot complete the original event.
  EXPECT_EQ(tailQueries, 3);
  EXPECT_EQ(sem.getNotificationError(), flagcxSuccess);
  completionResult = flagcxSuccess;
  tailResult = flagcxInProgress;
  EXPECT_EQ(sem.pollEnd(), 1); // Tail pending cannot change pollEnd's proof.
  tailResult = flagcxSuccess;
}

TEST_F(StreamValueMarkersTest,
       TailEventProtectsSlotAfterOriginalEventCompletes) {
  auto owner = std::make_shared<flagcxStreamValueSemaphore>();
  semaphore = owner.get();
  ASSERT_EQ(owner->enqueueCompletion(stream()), flagcxSuccess);
  auto *signals = owner->signals;
  auto *markers = owner->diagnosticMarkers;
  const uint64_t id = owner->diagnosticId;
  std::shared_ptr<flagcxSemaphore> base = owner;
  owner.reset();
  tailResult = flagcxInProgress;
  EXPECT_EQ(base->pollEnd(), 1);
  EXPECT_EQ(flagcxReleaseSemaphore(&base), flagcxInProgress);
  ASSERT_NE(base, nullptr);
  EXPECT_EQ(semaphore->signals, signals);
  EXPECT_EQ(semaphore->diagnosticMarkers, markers);
  EXPECT_EQ(streamValueBufferPool.clear(), flagcxInvalidUsage);
  {
    flagcxStreamValueSemaphore other;
    EXPECT_NE(other.signals, signals);
  }
  tailResult = flagcxRemoteError;
  EXPECT_EQ(flagcxReleaseSemaphore(&base), flagcxRemoteError);
  EXPECT_NE(base, nullptr);
  tailResult = flagcxSuccess;
  failDestroy = true;
  EXPECT_EQ(flagcxReleaseSemaphore(&base), flagcxInProgress);
  EXPECT_NE(base, nullptr);
  failDestroy = false;
  EXPECT_EQ(flagcxReleaseSemaphore(&base), flagcxSuccess);
  EXPECT_EQ(base, nullptr);
  flagcxStreamValueSemaphore reused;
  semaphore = &reused;
  EXPECT_EQ(reused.signals, signals);
  ASSERT_EQ(reused.enqueueCompletion(stream()), flagcxSuccess);
  EXPECT_GT(reused.diagnosticId, id);
  EXPECT_EQ(reused.diagnosticMarkers[0], 0u);
}

TEST_F(StreamValueMarkersTest, PartialEnqueueRequiresCancellationTailProof) {
  for (int stage = 0; stage < 5; ++stage) {
    SCOPED_TRACE(stage);
    writes = records = 0;
    failWrite = stage < 3 ? stage + 1 : 0;
    failRecord = stage >= 3 ? stage - 2 : 0;
    flagcxStreamValueSemaphore sem;
    semaphore = &sem;
    sem.addCounter(7); // Includes an operation never accepted by the proxy.
    EXPECT_EQ(sem.enqueueCompletion(stream()), flagcxRemoteError);
    EXPECT_EQ(sem.completionState, 0);
    EXPECT_EQ(sem.pollEnd(), 0);
    EXPECT_EQ(sem.release(), flagcxInProgress);
    failWrite = failRecord = 0;
    sem.cancelNotifications();
    EXPECT_EQ(sem.captureCancellationCompletion(stream()), flagcxSuccess);
    completionResult = flagcxInProgress;
    EXPECT_EQ(sem.drainNotifications(), flagcxInProgress);
    completionResult = flagcxSuccess;
    EXPECT_EQ(sem.drainNotifications(), flagcxSuccess);
    tailResult = flagcxInProgress;
    const bool markerAttempted = stage != 0;
    EXPECT_EQ(sem.release(),
              markerAttempted ? flagcxInProgress : flagcxSuccess);
    tailResult = flagcxSuccess;
    EXPECT_EQ(sem.release(), flagcxSuccess);
    EXPECT_TRUE(events.empty());
  }
}

TEST_F(StreamValueMarkersTest, SetupErrorsFailWithoutSubmittingStreamWork) {
  // Pre-reserve markers, then reject the diagnostic event allocation.
  ASSERT_EQ(streamValueBufferPool.reserve(1), flagcxSuccess);
  flagcxStreamValueSemaphore sem;
  semaphore = &sem;
  failCreate = true;
  EXPECT_EQ(sem.enqueueCompletion(stream()), flagcxRemoteError);
  EXPECT_TRUE(commands.empty());
  EXPECT_EQ(sem.release(), flagcxSuccess);
}

TEST_F(StreamValueMarkersTest, FailedCancellationTailCaptureCanBeRetried) {
  flagcxStreamValueSemaphore sem;
  semaphore = &sem;
  failWrite = 3;
  ASSERT_EQ(sem.enqueueCompletion(stream()), flagcxRemoteError);
  sem.cancelNotifications();
  failWrite = 0;
  failRecord = records + 2; // Original cancellation event succeeds, tail fails.
  EXPECT_EQ(sem.captureCancellationCompletion(stream()), flagcxRemoteError);
  EXPECT_TRUE(sem.completionUnsafe);
  EXPECT_EQ(sem.drainNotifications(), flagcxInProgress);
  EXPECT_EQ(sem.release(), flagcxInProgress);
  failRecord = 0;
  EXPECT_EQ(sem.captureCancellationCompletion(stream()), flagcxSuccess);
  EXPECT_EQ(sem.drainNotifications(), flagcxSuccess);
  EXPECT_EQ(sem.release(), flagcxSuccess);
}

TEST_F(StreamValueMarkersTest,
       FailedMappedAliasRetainsAllocationForCleanupRetry) {
  // Reserve ordinary signal storage first; fail only the diagnostic alias.
  setenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS", "0", 1);
  ASSERT_EQ(streamValueBufferPool.reserve(1), flagcxSuccess);
  setenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS", "1", 1);
  failAlias = true;
  EXPECT_EQ(streamValueBufferPool.reserve(1), flagcxRemoteError);
  EXPECT_EQ(allocations.size(), 2u);
  EXPECT_TRUE(commands.empty());
  failFree = true;
  EXPECT_EQ(streamValueBufferPool.clear(), flagcxInProgress);
  EXPECT_EQ(allocations.size(), 2u);
  failFree = false;
  EXPECT_EQ(streamValueBufferPool.clear(), flagcxSuccess);
  EXPECT_TRUE(allocations.empty());
}

TEST_F(StreamValueMarkersTest, FailedAllocationOwnerIsNotPublishedAsUsable) {
  setenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS", "0", 1);
  ASSERT_EQ(streamValueBufferPool.reserve(1), flagcxSuccess);
  setenv("FLAGCX_STREAM_VALUE_DIAGNOSTICS", "1", 1);
  failAllocation = true;
  EXPECT_EQ(streamValueBufferPool.reserve(1), flagcxRemoteError);
  EXPECT_EQ(allocations.size(), 2u);
  failAllocation = false;
  failFree = true;
  EXPECT_EQ(streamValueBufferPool.reserve(1), flagcxInProgress);
  failFree = false;
  EXPECT_EQ(streamValueBufferPool.reserve(1), flagcxSuccess);
  EXPECT_EQ(allocations.size(), 2u);
  flagcxStreamValueSemaphore sem;
  semaphore = &sem;
  EXPECT_EQ(sem.initResult, flagcxSuccess);
  EXPECT_EQ(sem.enqueueCompletion(stream()), flagcxSuccess);
}

TEST_F(StreamValueMarkersTest,
       GrowingPoolPropagatesPendingDiagnosticAllocation) {
  for (bool reserveFirst : {false, true}) {
    SCOPED_TRACE(reserveFirst);
    ASSERT_EQ(streamValueBufferPool.clear(), flagcxSuccess);
    failAllocationCall =
        mallocCalls + 2; // Signals succeed; diagnostics return pending.
    allocationError = flagcxInProgress;
    if (reserveFirst) {
      EXPECT_EQ(streamValueBufferPool.reserve(1), flagcxInProgress);
    } else {
      flagcxStreamValueSemaphore sem;
      EXPECT_EQ(sem.initResult, flagcxInProgress);
      EXPECT_EQ(sem.signals, nullptr);
    }
    EXPECT_EQ(allocations.size(), 2u);
    EXPECT_TRUE(commands.empty());
    failAllocationCall = 0;
    EXPECT_EQ(streamValueBufferPool.reserve(1), flagcxSuccess);
  }
}

} // namespace
