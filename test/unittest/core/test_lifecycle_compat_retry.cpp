#include "ipc_lifecycle_mock.hpp"
#include <unistd.h>

TEST_F(IpcLifecycleMock, BuiltinCompatFinalizeDestroysNativeButKeepsBacking) {
  addBackingAndImport();
  comm->homoComm = comm->tunerInnerComm = (flagcxInnerComm_t)0x9000;
  comm->nativeDestroyFinalize = true;
  sdk.commFinalize = nullptr;
  sdk.commDestroy = [](flagcxInnerComm_t) {
    ++active->destroyCalls;
    return active->nativeResult;
  };
  nativeResult = flagcxInProgress;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxInProgress);
  EXPECT_NE(comm->homoComm, nullptr);
  EXPECT_TRUE(frees.empty());
  nativeResult = flagcxSuccess;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(comm->homoComm, nullptr);
  EXPECT_EQ(comm->tunerInnerComm, nullptr);
  EXPECT_TRUE(frees.empty());
  destroySuccessfully();
  EXPECT_EQ(destroyCalls, 2);
  EXPECT_EQ(finalizeCalls, 0);
  EXPECT_EQ(frees.size(), 2u);
}

TEST_F(IpcLifecycleMock, UnknownNativeUnsupportedFinalizeRetainsOwner) {
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  nativeResult = flagcxNotSupported;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxNotSupported);
  EXPECT_EQ(destroyCalls, 0);
  EXPECT_NE(comm->homoComm, nullptr);
  nativeResult = flagcxSuccess;
}

TEST_F(IpcLifecycleMock, InitRollbackDestroysHalfBuiltNativeWithoutFinalize) {
  comm->commType = flagcxCommunicatorUnknown;
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  comm->initRollbackPending = true;
  comm->closing = true;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxInvalidUsage);
  destroySuccessfully();
  EXPECT_EQ(finalizeCalls, 0);
  EXPECT_EQ(destroyCalls, 1);
}

TEST_F(IpcLifecycleMock, FailedNativeAbortRetainsOwnerForRetry) {
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  sdk.commAbort = [](flagcxInnerComm_t) {
    ++active->backendCleanups;
    return active->nativeResult;
  };
  nativeResult = flagcxRemoteError;
  EXPECT_EQ(flagcxCommAbort(comm), flagcxRemoteError);
  EXPECT_NE(comm->homoComm, nullptr);
  EXPECT_EQ(destroyCalls, 0);
  EXPECT_EQ(flagcxAllGather(nullptr, nullptr, 0, flagcxInt, comm, nullptr),
            flagcxInvalidUsage);
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxInProgress);
  EXPECT_EQ(finalizeCalls, 0);
  nativeResult = flagcxSuccess;
  ASSERT_EQ(flagcxCommAbort(comm), flagcxSuccess);
  comm = nullptr;
  EXPECT_EQ(backendCleanups, 2);
  EXPECT_EQ(finalizeCalls, 0);
  EXPECT_EQ(destroyCalls, 1);
}

TEST_F(IpcLifecycleMock,
       UnsupportedFirstAbortLeavesFinalizeAndNewAliasesUsable) {
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  sdk.commAbort = [](flagcxInnerComm_t) { return flagcxNotSupported; };
  EXPECT_EQ(flagcxCommAbort(comm), flagcxNotSupported);
  EXPECT_FALSE(comm->closing);
  EXPECT_FALSE(comm->nativeCatalogReady);
  comm->homoInterComm = (flagcxInnerComm_t)0xa000;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(finalizeCalls, 2);
}

class UnsupportedAbortRetry : public IpcLifecycleMock {
public:
  void verifyPendingFinalize() {
    comm->homoComm = (flagcxInnerComm_t)0x9000;
    comm->homoInterComm = (flagcxInnerComm_t)0xa000;
    sdk.commFinalize = [](flagcxInnerComm_t inner) {
      ++active->finalizeCalls;
      return inner == (flagcxInnerComm_t)0xa000 ? flagcxInProgress
                                                : flagcxSuccess;
    };
    asyncResult = flagcxInProgress;
    ASSERT_EQ(flagcxCommFinalize(comm), flagcxInProgress);
    ASSERT_TRUE(comm->nativeCatalogReady);
    ASSERT_EQ(comm->nativeOwnerCount, 2u);
    ASSERT_EQ(comm->nativeFinalizeIndex, 1u);
    ASSERT_EQ(comm->finalizePhase, 7);
    auto *catalog = comm->nativeOwners;
    for (int attempt = 0; attempt < 2; ++attempt) {
      EXPECT_EQ(flagcxCommAbort(comm), flagcxNotSupported);
      EXPECT_TRUE(comm->closing);
      EXPECT_FALSE(comm->abortStarted);
      EXPECT_TRUE(comm->nativeCatalogReady);
      EXPECT_EQ(comm->nativeOwners, catalog);
      EXPECT_EQ(comm->nativeOwnerCount, 2u);
      EXPECT_EQ(comm->nativeFinalizeIndex, 1u);
      EXPECT_EQ(comm->finalizePhase, 7);
      EXPECT_EQ(comm->abortIndex, 0u);
    }
    asyncResult = flagcxSuccess;
    EXPECT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
    EXPECT_EQ(finalizeCalls,
              2); // Accepted native Finalize calls are not repeated.
    destroySuccessfully();
    EXPECT_EQ(destroyCalls, 2);
  }
};

TEST_F(UnsupportedAbortRetry, MissingAbortPreservesPendingFinalizeCatalog) {
  sdk.commAbort = nullptr;
  verifyPendingFinalize();
}

TEST_F(UnsupportedAbortRetry, UnsupportedAbortPreservesPendingFinalizeCatalog) {
  sdk.commAbort = [](flagcxInnerComm_t) { return flagcxNotSupported; };
  verifyPendingFinalize();
}

TEST_F(IpcLifecycleMock, BatchPutRejectsParentClosedBeforeChildQuiescence) {
  addTransport();
  failDevice = true;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxRemoteError);
  EXPECT_TRUE(comm->closing);
  EXPECT_EQ(comm->finalizePhase, 0);
  EXPECT_FALSE(comm->heteroComm->closeStarted);
  EXPECT_FALSE(comm->heteroComm->registrationsClosed);
  EXPECT_FALSE(comm->heteroComm->importsClosedConfirmed);
  EXPECT_EQ(
      flagcxBatchPut(comm, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0),
      flagcxInvalidUsage);
  const size_t offsets[] = {0}, sizes[] = {8};
  const int mrIndexes[] = {0};
  EXPECT_EQ(
      flagcxBatchPut(comm, 0, offsets, offsets, sizes, mrIndexes, mrIndexes, 1),
      flagcxInvalidUsage);
  failDevice = false;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
}

TEST_F(IpcLifecycleMock, HeterogeneousAbortDoesNotConsumeNativeOwner) {
  addTransport();
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  sdk.commAbort = [](flagcxInnerComm_t) {
    ++active->backendCleanups;
    return flagcxSuccess;
  };
  EXPECT_EQ(flagcxCommAbort(comm), flagcxNotSupported);
  EXPECT_EQ(backendCleanups, 0);
  EXPECT_NE(comm->homoComm, nullptr);
}

TEST_F(IpcLifecycleMock, LocalAbortDoesNotInventPeerImportClosePermission) {
  comm->nranks = 2;
  comm->internalBuffersNeedPeerClose = true;
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  sdk.commAbort = [](flagcxInnerComm_t) { return flagcxSuccess; };
  EXPECT_EQ(flagcxCommAbort(comm), flagcxInProgress);
  EXPECT_FALSE(comm->internalImportsConfirmed);
  EXPECT_EQ(destroyCalls, 0);
  // Mock teardown only: there is no bootstrap peer in this unit test.
  comm->nranks = 1;
}

class ShmemLocalAbort : public IpcLifecycleMock,
                        public ::testing::WithParamInterface<flagcxShmemClose> {
};

TEST_P(ShmemLocalAbort, DefersCollectiveCloseAcrossRetries) {
  // No bootstrap peer. Entering close agreement would return invalid usage.
  comm->nranks = 2;
  comm->closeProgress.shmem = GetParam();
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  sdk.commAbort = [](flagcxInnerComm_t) {
    ++active->backendCleanups;
    return flagcxSuccess;
  };
  for (int attempt = 0; attempt < 2; ++attempt) {
    EXPECT_EQ(flagcxCommAbort(comm), flagcxInProgress);
    EXPECT_EQ(backendCleanups, 1);
    EXPECT_EQ(destroyCalls, 0);
    EXPECT_TRUE(comm->closing);
    EXPECT_FALSE(comm->ipcClosingImports);
    EXPECT_FALSE(comm->internalImportsConfirmed);
    EXPECT_EQ(comm->closeProgress.shmem, GetParam());
    EXPECT_EQ(comm->lastResult, flagcxInProgress);
    EXPECT_EQ(comm->lifecycleRunning, 0);
  }
  // Allow the fixture to finish cleanup without a bootstrap peer.
  comm->nranks = 1;
}

INSTANTIATE_TEST_SUITE_P(PendingClose, ShmemLocalAbort,
                         ::testing::Values(flagcxShmemClose::Prepare,
                                           flagcxShmemClose::Drain,
                                           flagcxShmemClose::Finish));

TEST_F(IpcLifecycleMock, LocalAbortCompletesWithoutPeerCloseRequirements) {
  comm->nranks = 2;
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  sdk.commAbort = [](flagcxInnerComm_t) { return flagcxSuccess; };
  ASSERT_EQ(flagcxCommAbort(comm), flagcxSuccess);
  comm = nullptr;
  EXPECT_EQ(destroyCalls, 1);
}

TEST_F(IpcLifecycleMock, ClosedDiagnosticsNeverTouchRetiredNativeState) {
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  comm->closing = true;
  comm->lastResult = flagcxRemoteError;
  sdk.getLastError = [](flagcxInnerComm_t) -> const char * {
    ADD_FAILURE() << "retired SDK state was queried";
    return "unexpected";
  };
  sdk.commGetAsyncError = [](flagcxInnerComm_t, flagcxResult_t *) {
    ADD_FAILURE() << "retired SDK state was queried";
    return flagcxInternalError;
  };
  EXPECT_STREQ(flagcxGetLastError(comm),
               flagcxGetErrorString(flagcxRemoteError));
  flagcxResult_t result;
  EXPECT_EQ(flagcxCommGetAsyncError(comm, &result), flagcxSuccess);
  EXPECT_EQ(result, flagcxRemoteError);
}

TEST_F(IpcLifecycleMock, RetiredProxyErrorIsReportedBeforeRetryCompletes) {
  addTransport();
  comm->heteroComm->proxyState->workerCleanupResult = flagcxRemoteError;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxRemoteError);
  EXPECT_NE(comm->heteroComm, nullptr);
  EXPECT_EQ(transportFrees, 0);
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  destroySuccessfully();
  EXPECT_EQ(transportFrees, 1);
}

TEST_F(IpcLifecycleMock, ClosedFusedAndAsyncGetEntriesRejectBeforePreparation) {
  comm->closing = true;
  EXPECT_EQ(flagcxAllGatherGemm(nullptr, nullptr, nullptr, 1, 1, 1, flagcxFloat,
                                comm, nullptr),
            flagcxInvalidUsage);
  EXPECT_EQ(flagcxGemmReduceScatter(nullptr, nullptr, nullptr, 1, 1, 1,
                                    flagcxFloat, flagcxSum, comm, nullptr),
            flagcxInvalidUsage);
  EXPECT_EQ(
      flagcxGetAsync(nullptr, 0, flagcxFloat, 0, nullptr, 0, 0, comm, nullptr),
      flagcxInvalidUsage);
}

TEST_F(IpcLifecycleMock, HostMappedBarrierRollbackRetainsPinnedMappingOwner) {
  // Re-exec isolates the cached runtime parameter from other test cases.
  std::string previous = ::testing::FLAGS_gtest_death_test_style;
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  flagcxDevCommRequirements requirements =
      FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  requirements.intraBarrierCount = 1;
  EXPECT_EXIT(
      {
        setenv("FLAGCX_SIGNAL_HOST_ENABLE", "1", 1);
        auto check = [](bool ok) {
          if (!ok)
            _exit(90);
        };
        comm->magic = (uint64_t)getpid();
        comm->localRankToRank = (int *)calloc(1, sizeof(int));
        device.hostRegister = [](void *, size_t) {
          ++active->transportCloses;
          return flagcxSuccess;
        };
        device.hostUnregister = [](void *) {
          ++active->backendCleanups;
          return active->failDevice ? flagcxInProgress : flagcxSuccess;
        };
        device.hostGetDevicePointer = [](void **, void *) {
          return flagcxRemoteError;
        };
        flagcxDevCommInternal view = {};
        view.barrierIpcIndex = view.signalIpcSlot = -1;
        check(backend.devCommCreate(comm, &requirements, sizeof(requirements),
                                    &view) == flagcxRemoteError);
        check(transportCloses == 1 && backendCleanups == 0);
        check(view.registeredBarrierShmCount == 1);
        check(view.myShmHandle != nullptr &&
              view.localBarrierShmPtr != nullptr);
        auto owner = view.myShmHandle;
        auto mapping = view.localBarrierShmPtr;
        failDevice = true;
        check(backend.devCommDestroy(comm, &view) == flagcxInProgress);
        check(view.myShmHandle == owner && view.localBarrierShmPtr == mapping);
        check(view.registeredBarrierShmCount == 1);
        failDevice = false;
        check(backend.devCommDestroy(comm, &view) == flagcxSuccess);
        check(view.myShmHandle == nullptr &&
              view.registeredBarrierShmCount == 0);
        check(backendCleanups == 2);
        _exit(0);
      },
      ::testing::ExitedWithCode(0), "");
  ::testing::FLAGS_gtest_death_test_style = previous;
}
