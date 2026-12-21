#include "ipc_lifecycle_mock.hpp"
#include "launch_kernel.h"
#include "reg_pool.h"
#include "runner.h"
#include "sym_heap.h"
#include <algorithm>

TEST_F(IpcLifecycleMock, FinalizeClosesImportsAndDestroyAloneFreesBacking) {
  addBackingAndImport();
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_TRUE(comm->finalized);
  EXPECT_TRUE(comm->internalImportsConfirmed);
  EXPECT_EQ(closes.size(), 1u);
  EXPECT_TRUE(frees.empty());
  EXPECT_EQ(destroyCalls, 0);
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(finalizeCalls, 1);
  destroySuccessfully();
  EXPECT_EQ(frees.size(), 2u);
  EXPECT_EQ(destroyCalls, 1);
  EXPECT_EQ(syncs, 0);
}

TEST_F(IpcLifecycleMock, FailedImportKeepsAdmissionClosedAndOwnerRetryable) {
  addBackingAndImport();
  failImport = true;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxRemoteError);
  EXPECT_FALSE(comm->finalized);
  EXPECT_FALSE(comm->internalImportsConfirmed);
  EXPECT_TRUE(frees.empty());
  EXPECT_EQ(flagcxAllGather(nullptr, nullptr, 0, flagcxFloat, comm, nullptr),
            flagcxInvalidUsage);
  EXPECT_EQ(flagcxGroupStart(comm), flagcxInvalidUsage);
  flagcxDevCommRequirements reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  flagcxDevComm_t view = nullptr;
  EXPECT_EQ(flagcxDevCommCreate(comm, &reqs, &view), flagcxInvalidUsage);
  EXPECT_EQ(view, nullptr);
  failImport = false;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(closes.size(), 2u);
}

TEST_F(IpcLifecycleMock, FreeFailureRetriesWithoutRepeatingFinalize) {
  addBackingAndImport();
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  failFree = true;
  EXPECT_EQ(flagcxCommDestroy(comm), flagcxRemoteError);
  EXPECT_NE(comm->internalBuffers, nullptr);
  EXPECT_EQ(finalizeCalls, 1);
  EXPECT_EQ(destroyCalls, 0);
  failFree = false;
  destroySuccessfully();
  EXPECT_EQ(finalizeCalls, 1);
  EXPECT_EQ(closes.size(), 1u);
}

TEST_F(IpcLifecycleMock, EveryNativeAliasIsFinalizedAndDestroyedOnce) {
  auto first = (flagcxInnerComm_t)0x9000, second = (flagcxInnerComm_t)0xa000;
  comm->homoComm = comm->tunerInnerComm = first;
  comm->homoCommMap[TunerCollCategory{}] = first;
  comm->commMap[flagcxCommTag{}] = second;
  comm->homoInterComm = second;
  comm->hostComm = (flagcxInnerComm_t)0xb000;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(finalizeCalls, 3);
  destroySuccessfully();
  EXPECT_EQ(destroyCalls, 3);
}

TEST_F(IpcLifecycleMock, AcceptedNativeFinalizeIsPolledWithoutResubmission) {
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  nativeResult = flagcxInProgress;
  pendingPolls = 1;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxInProgress);
  EXPECT_FALSE(comm->finalized);
  EXPECT_EQ(finalizeCalls, 1);
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(finalizeCalls, 1);
  EXPECT_EQ(asyncPolls, 2);
}

TEST_F(IpcLifecycleMock, AsyncErrorPollingCompletesAcceptedNativeFinalize) {
  addBackingAndImport();
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  nativeResult = flagcxInProgress;
  pendingPolls = 2;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxInProgress);
  flagcxResult_t result = flagcxSuccess;
  ASSERT_EQ(flagcxCommGetAsyncError(comm, &result), flagcxSuccess);
  EXPECT_EQ(result, flagcxInProgress);
  EXPECT_FALSE(comm->finalized);
  ASSERT_EQ(flagcxCommGetAsyncError(comm, &result), flagcxSuccess);
  EXPECT_EQ(result, flagcxSuccess);
  EXPECT_TRUE(comm->finalized);
  EXPECT_EQ(finalizeCalls, 1);
  EXPECT_EQ(asyncPolls, 3);
  EXPECT_TRUE(frees.empty());
  // Once complete, polling uses cached state instead of the SDK handle.
  ASSERT_EQ(flagcxCommGetAsyncError(comm, &result), flagcxSuccess);
  EXPECT_EQ(result, flagcxSuccess);
  EXPECT_EQ(asyncPolls, 3);
  destroySuccessfully();
}

TEST_F(IpcLifecycleMock, EarlierNativeOwnerCompletesBeforeNextFinalize) {
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  comm->homoInterComm = (flagcxInnerComm_t)0xa000;
  nativeResult = flagcxInProgress;
  pendingPolls = 1;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(finalizeCalls, 2);
  EXPECT_EQ(asyncPolls, 3);
}

TEST_F(IpcLifecycleMock, EarlierCompatOwnerCompletesBeforeNextDestroy) {
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  comm->homoInterComm = (flagcxInnerComm_t)0xa000;
  comm->nativeDestroyFinalize = true;
  sdk.commDestroy = [](flagcxInnerComm_t) {
    return ++active->destroyCalls == 1 ? flagcxInProgress : flagcxSuccess;
  };
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(destroyCalls, 3);
  EXPECT_EQ(comm->homoComm, nullptr);
  EXPECT_EQ(comm->homoInterComm, nullptr);
}

TEST_F(IpcLifecycleMock, AsyncFinalizeErrorRequiresExplicitRetry) {
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  nativeResult = flagcxInProgress;
  pendingPolls = 1;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxInProgress);
  asyncResult = flagcxRemoteError;
  flagcxResult_t result = flagcxSuccess;
  ASSERT_EQ(flagcxCommGetAsyncError(comm, &result), flagcxSuccess);
  EXPECT_EQ(result, flagcxRemoteError);
  EXPECT_FALSE(comm->finalized);
  asyncResult = flagcxSuccess;
  ASSERT_EQ(flagcxCommGetAsyncError(comm, &result), flagcxSuccess);
  EXPECT_EQ(result, flagcxRemoteError);
  EXPECT_EQ(asyncPolls, 2);
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(finalizeCalls, 1);
}

TEST_F(IpcLifecycleMock,
       AsyncErrorPollingDoesNotConvertPendingAbortToFinalize) {
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  comm->closing = comm->abortStarted = true;
  comm->lastResult = flagcxInProgress;
  flagcxResult_t result = flagcxSuccess;
  ASSERT_EQ(flagcxCommGetAsyncError(comm, &result), flagcxSuccess);
  EXPECT_EQ(result, flagcxInProgress);
  EXPECT_EQ(finalizeCalls, 0);
  EXPECT_EQ(asyncPolls, 0);
  comm->abortStarted = false; // Restore the fixture for explicit teardown.
}

TEST_F(IpcLifecycleMock, DeviceQueryUsesCachedOrdinalBeforeAndAfterFinalize) {
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  comm->deviceOrdinal = 7;
  sdk.commGetDeviceNumber = [](flagcxInnerComm_t, int *) {
    ADD_FAILURE() << "cached ordinal bypassed for an unsupported SDK query";
    return flagcxNotSupported;
  };
  int ordinal = -1;
  EXPECT_EQ(flagcxCommGetDeviceNumber(comm, &ordinal), flagcxSuccess);
  EXPECT_EQ(ordinal, 7);
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  ordinal = -1;
  EXPECT_EQ(flagcxCommGetDeviceNumber(comm, &ordinal), flagcxSuccess);
  EXPECT_EQ(ordinal, 7);
}

TEST_F(IpcLifecycleMock, SynchronousNativeFinalizeDoesNotRequireAsyncPoller) {
  comm->hostComm = (flagcxInnerComm_t)0x9000;
  host.commGetAsyncError = nullptr;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(finalizeCalls, 1);
  EXPECT_EQ(asyncPolls, 0);
  destroySuccessfully();
  EXPECT_EQ(destroyCalls, 1);
}

TEST_F(IpcLifecycleMock, HealthChecksAllAvailableTransportsAfterSubmission) {
  addTransport();
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  auto *proxy = comm->heteroComm->proxyState;
  sdk.commGetAsyncError = [](flagcxInnerComm_t, flagcxResult_t *status) {
    if (active->nativeResult == flagcxSuccess)
      *status = active->asyncResult;
    return active->nativeResult;
  };
  nativeResult = flagcxNotSupported;
  flagcxResult_t health = flagcxInternalError;
  // Waiting for GroupEnd must still require vendor confirmation.
  EXPECT_EQ(flagcxCommGetAsyncError(comm, &health), flagcxNotSupported);
  auto check = [&](flagcxResult_t expected) {
    EXPECT_EQ(flagcxCommGetAsyncError(comm, &health), flagcxSuccess);
    EXPECT_EQ(health, expected);
  };
  proxy->asyncResult = flagcxRemoteError;
  check(flagcxRemoteError);
  proxy->asyncResult = flagcxSuccess;
  proxy->kernelState.terminalResult = flagcxUnhandledDeviceError;
  check(flagcxUnhandledDeviceError);
  proxy->kernelState.terminalResult = flagcxSuccess;
  EXPECT_EQ(flagcxCommGetAsyncError(comm, &health), flagcxNotSupported);
  nativeResult = flagcxInProgress;
  proxy->kernelState.terminalResult = flagcxUnhandledDeviceError;
  check(flagcxUnhandledDeviceError);
  proxy->kernelState.terminalResult = flagcxSuccess;
  check(flagcxInProgress);
  // Pending can also arrive in the output of a successful SDK call.
  nativeResult = flagcxSuccess;
  asyncResult = flagcxInProgress;
  proxy->kernelState.terminalResult = flagcxUnhandledDeviceError;
  check(flagcxUnhandledDeviceError);
  proxy->kernelState.terminalResult = flagcxSuccess;
  flagcxRmaProxyState rma{};
  comm->heteroComm->rmaProxy = &rma;
  rma.rmaError = 1;
  check(flagcxInternalError);
  nativeResult = flagcxInProgress;
  check(flagcxInternalError);
  nativeResult = flagcxRemoteError;
  proxy->asyncResult = flagcxUnhandledDeviceError;
  EXPECT_EQ(flagcxCommGetAsyncError(comm, &health), flagcxRemoteError);
  comm->heteroComm->rmaProxy = nullptr;
  proxy->asyncResult = flagcxSuccess;
  nativeResult = asyncResult = flagcxSuccess;
  check(flagcxSuccess);
}

TEST_F(IpcLifecycleMock, HealthRequiresAtLeastOneLiveSource) {
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  flagcxResult_t health = flagcxSuccess;
  sdk.commGetAsyncError = [](flagcxInnerComm_t, flagcxResult_t *) {
    return flagcxInProgress;
  };
  EXPECT_EQ(flagcxCommGetAsyncError(comm, &health), flagcxInProgress);
  sdk.commGetAsyncError = nullptr;
  EXPECT_EQ(flagcxCommGetAsyncError(comm, &health), flagcxNotSupported);
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  // Polling a retired communicator returns its cached final result.
  EXPECT_EQ(flagcxCommGetAsyncError(comm, &health), flagcxSuccess);
  EXPECT_EQ(health, flagcxSuccess);
  EXPECT_EQ(asyncPolls, 0);
}

TEST_F(IpcLifecycleMock, HealthQueriesDistinctHandlesUntilTerminalError) {
  addTransport();
  auto *proxy = comm->heteroComm->proxyState;
  struct Reply {
    flagcxResult_t rc, status;
  } first{flagcxSuccess, flagcxSuccess},
      second{flagcxSuccess, flagcxRemoteError};
  auto main = reinterpret_cast<flagcxInnerComm_t>(&first);
  auto inter = reinterpret_cast<flagcxInnerComm_t>(&second);
  sdk.commGetAsyncError = [](flagcxInnerComm_t handle, flagcxResult_t *status) {
    auto *comm = active->comm;
    EXPECT_EQ(handle, active->asyncPolls == 0 && comm->homoComm
                          ? comm->homoComm
                          : comm->homoInterComm);
    ++active->asyncPolls;
    auto *reply = reinterpret_cast<Reply *>(handle);
    if (reply->rc == flagcxSuccess)
      *status = reply->status;
    return reply->rc;
  };
  auto check = [&](flagcxResult_t expected, int polls) {
    asyncPolls = 0;
    flagcxResult_t health = flagcxInternalError;
    EXPECT_EQ(flagcxCommGetAsyncError(comm, &health), flagcxSuccess);
    EXPECT_EQ(health, expected);
    EXPECT_EQ(asyncPolls, polls);
  };
  comm->homoComm = comm->homoInterComm = main;
  check(flagcxSuccess, 1);
  comm->homoComm = nullptr;
  comm->homoInterComm = inter;
  check(flagcxRemoteError, 1);
  comm->homoComm = main;
  first.status = flagcxInProgress;
  check(flagcxRemoteError, 2);
  second.rc = flagcxRemoteError;
  asyncPolls = 0;
  flagcxResult_t health = flagcxSuccess;
  EXPECT_EQ(flagcxCommGetAsyncError(comm, &health), flagcxRemoteError);
  EXPECT_EQ(asyncPolls, 2);

  first.rc = flagcxNotSupported;
  second = {flagcxSuccess, flagcxInProgress};
  check(flagcxInProgress, 2);
  first = {flagcxSuccess, flagcxRemoteError};
  proxy->asyncResult = flagcxUnhandledDeviceError;
  check(flagcxRemoteError, 1);
  proxy->asyncResult = flagcxSuccess;
  comm->homoComm = comm->homoInterComm = nullptr;
}

TEST_F(IpcLifecycleMock, HealthWithoutDeviceQueryStillChecksLocalSources) {
  addTransport();
  auto *proxy = comm->heteroComm->proxyState;
  sdk.commGetAsyncError = nullptr;
  flagcxResult_t health = flagcxInternalError;
  EXPECT_EQ(flagcxCommGetAsyncError(comm, &health), flagcxSuccess);
  EXPECT_EQ(health, flagcxSuccess);
  proxy->asyncResult = flagcxRemoteError;
  EXPECT_EQ(flagcxCommGetAsyncError(comm, &health), flagcxSuccess);
  EXPECT_EQ(health, flagcxRemoteError);
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  EXPECT_EQ(flagcxCommGetAsyncError(comm, &health), flagcxSuccess);
  EXPECT_EQ(health, flagcxRemoteError);
  proxy->asyncResult = flagcxSuccess;
  EXPECT_EQ(flagcxCommGetAsyncError(comm, &health), flagcxNotSupported);

  flagcxRmaProxyState rma{};
  rma.rmaError = 1;
  comm->heteroComm->proxyState = nullptr;
  comm->heteroComm->rmaProxy = &rma;
  cclAdaptors[flagcxCCLAdaptorDevice] = nullptr;
  auto rc = flagcxCommGetAsyncError(comm, &health);
  cclAdaptors[flagcxCCLAdaptorDevice] = &sdk;
  comm->heteroComm->rmaProxy = nullptr;
  comm->heteroComm->proxyState = proxy;
  EXPECT_EQ(rc, flagcxSuccess);
  EXPECT_EQ(health, flagcxInternalError);
}

TEST_F(IpcLifecycleMock,
       HybridBarrierKeepsScratchUntilQueryConfirmsCompletion) {
  addTransport();
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  auto *owner =
      (flagcxBarrierResources *)calloc(1, sizeof(flagcxBarrierResources));
  ASSERT_NE(owner, nullptr);
  comm->pendingBarrierResources = owner;
  owner->collectivePending = true;
  void *buffer = calloc(1, 1);
  ASSERT_NE(buffer, nullptr);
  owner->buffer = buffer;
  device.streamSynchronize = [](flagcxStream_t) {
    ++active->syncs;
    return flagcxSuccess;
  };
  sdk.commGetAsyncError = [](flagcxInnerComm_t, flagcxResult_t *status) {
    if (active->nativeResult == flagcxSuccess)
      *status = active->asyncResult;
    return active->nativeResult;
  };
  nativeResult = flagcxInProgress;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxInProgress);
  ASSERT_EQ(comm->pendingBarrierResources, owner);
  EXPECT_TRUE(owner->collectivePending);
  EXPECT_EQ(syncs, 0);
  EXPECT_TRUE(frees.empty());

  nativeResult = flagcxSuccess;
  asyncResult = flagcxInProgress;
  auto &kernel = comm->heteroComm->proxyState->kernelState;
  kernel.terminalResult = flagcxUnhandledDeviceError;
  auto rc = flagcxCommFinalize(comm);
  kernel.terminalResult = flagcxSuccess;
  EXPECT_EQ(rc, flagcxUnhandledDeviceError);
  ASSERT_EQ(comm->pendingBarrierResources, owner);
  EXPECT_TRUE(owner->collectivePending);
  EXPECT_EQ(syncs, 0);
  EXPECT_TRUE(frees.empty());

  asyncResult = flagcxSuccess;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(comm->pendingBarrierResources, nullptr);
  EXPECT_EQ(syncs, 1);
  EXPECT_EQ(std::count(frees.begin(), frees.end(), buffer), 1);
}

TEST_F(IpcLifecycleMock, PendingHostCleanupRetriesOnlyTheHostFinalizer) {
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  comm->hostComm = (flagcxInnerComm_t)0xb000;
  sdk.commFinalize = [](flagcxInnerComm_t) {
    ++active->finalizeCalls;
    return flagcxSuccess;
  };
  host.commGetAsyncError = [](flagcxInnerComm_t, flagcxResult_t *) {
    ++active->asyncPolls;
    return flagcxNotSupported;
  };
  // Fail the initial ungrouped drain, then drop the borrowed wrapper.
  host.getStagedBuffer = [](flagcxInnerComm_t, void **p, size_t, int) {
    *p = &active->pendingPolls;
    return flagcxSuccess;
  };
  host.recv = [](void *, size_t, flagcxDataType_t, int, flagcxInnerComm_t,
                 flagcxStream_t) { return flagcxSuccess; };
  device.deviceMemcpy = [](void *, void *, size_t, flagcxMemcpyType_t,
                           flagcxStream_t, void *) { return flagcxSuccess; };
  device.streamSynchronize = [](flagcxStream_t) {
    return flagcxUnhandledDeviceError;
  };
  device.eventCreate = [](flagcxEvent_t *event, flagcxEventType_t type) {
    EXPECT_EQ(type, flagcxEventDisableTiming);
    *event = reinterpret_cast<flagcxEvent_t>(active);
    return flagcxSuccess;
  };
  static flagcxStream_t expectedStream;
  device.eventRecord = [](flagcxEvent_t event, flagcxStream_t stream) {
    EXPECT_EQ(event, reinterpret_cast<flagcxEvent_t>(active));
    EXPECT_EQ(stream, expectedStream);
    return flagcxSuccess;
  };
  device.eventQuery = [](flagcxEvent_t event) {
    EXPECT_EQ(event, reinterpret_cast<flagcxEvent_t>(active));
    return active->asyncResult;
  };
  device.eventDestroy = [](flagcxEvent_t) {
    return active->failFree ? flagcxSystemError : flagcxSuccess;
  };
  int output = 0;
  {
    int wrapper = 0;
    auto stream = reinterpret_cast<flagcxStream_t>(&wrapper);
    expectedStream = stream;
    EXPECT_EQ(hostRunner.recv(&output, 1, flagcxInt, 0, comm, stream),
              flagcxUnhandledDeviceError);
    EXPECT_EQ(hostRunner.recv(&output, 1, flagcxInt, 0, comm, stream),
              flagcxInvalidUsage);
  }
  expectedStream = nullptr;
  ASSERT_NE(comm->hostCopyEvent, nullptr);
  EXPECT_EQ(comm->hostCopyStream, nullptr);
  for (auto status : {flagcxInProgress, flagcxUnhandledDeviceError}) {
    asyncResult = status;
    EXPECT_EQ(flagcxCommFinalize(comm), status);
    EXPECT_NE(comm->hostCopyEvent, nullptr);
    EXPECT_EQ(finalizeCalls, 0);
  }
  asyncResult = flagcxSuccess;
  failFree = true;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxSystemError);
  EXPECT_NE(comm->hostCopyEvent, nullptr);
  EXPECT_EQ(finalizeCalls, 0);
  failFree = false;
  nativeResult = flagcxInProgress;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxInProgress);
  EXPECT_FALSE(comm->finalized);
  EXPECT_EQ(finalizeCalls, 2);
  EXPECT_EQ(comm->hostCopyEvent, nullptr);
  EXPECT_EQ(syncs, 0);
  nativeResult = flagcxSuccess;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(finalizeCalls, 3);
  EXPECT_EQ(asyncPolls, 0);
  destroySuccessfully();
  EXPECT_EQ(destroyCalls, 2);
}

TEST_F(IpcLifecycleMock, NativePendingWithoutPollerNeverInventsCompletion) {
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  nativeResult = flagcxInProgress;
  sdk.commGetAsyncError = nullptr;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxNotSupported);
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxNotSupported);
  EXPECT_FALSE(comm->finalized);
  EXPECT_EQ(finalizeCalls, 1);
  EXPECT_EQ(destroyCalls, 0);
}

TEST_F(IpcLifecycleMock,
       ProxyCloseFailureAndLocalFreeFailureKeepTransportOwner) {
  addTransport();
  failTransportClose = true;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxRemoteError);
  EXPECT_EQ(transportCloses, 1);
  EXPECT_EQ(transportFrees, 0);
  failTransportClose = false;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(transportCloses, 2);
  failTransportFree = true;
  EXPECT_EQ(flagcxCommDestroy(comm), flagcxRemoteError);
  EXPECT_NE(comm->heteroComm, nullptr);
  EXPECT_EQ(transportCloses, 2);
  failTransportFree = false;
  destroySuccessfully();
  EXPECT_EQ(transportCloses, 2);
  EXPECT_EQ(transportFrees, 2);
}

TEST_F(IpcLifecycleMock, DeviceSelectionFailureDoesNotStartImportClosure) {
  addBackingAndImport();
  failDevice = true;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxRemoteError);
  EXPECT_TRUE(closes.empty());
  EXPECT_EQ(comm->finalizePhase, 0);
  failDevice = false;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
}

TEST_F(IpcLifecycleMock, PendingPrivateScratchFreeKeepsChildForLocalRetry) {
  addTransport();
  auto &state = comm->heteroComm->proxyState->uniRunnerState;
  state.groupedArScratch = calloc(1, 64);
  ASSERT_NE(state.groupedArScratch, nullptr);
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  failFree = true;
  freeError = flagcxInProgress;
  EXPECT_EQ(flagcxCommDestroy(comm), flagcxInProgress);
  EXPECT_NE(comm->heteroComm, nullptr);
  EXPECT_NE(state.groupedArScratch, nullptr);
  failFree = false;
  destroySuccessfully();
  EXPECT_EQ(frees.size(), 1u);
  EXPECT_EQ(transportFrees, 1);
}

TEST_F(IpcLifecycleMock, CancelledTransportRetiresBeforeAnyImportsClose) {
  addBackingAndImport();
  addTransport();
  auto *state = comm->heteroComm->proxyState;
  auto backing = comm->ipcTable[0].basePtr;
  state->asyncResult = flagcxRemoteError;
  state->pendingTransportOps = 1; // Includes deferred collective retirement.
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxInProgress);
  EXPECT_EQ(comm->finalizePhase, 0);
  EXPECT_FALSE(comm->finalized);
  EXPECT_EQ(backendCleanups, 0);
  EXPECT_EQ(transportCloses, 0);
  EXPECT_TRUE(closes.empty());
  EXPECT_TRUE(frees.empty());
  state->pendingTransportOps = 0;
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(closes.size(), 1u);
  for (auto pointer : frees)
    EXPECT_NE(pointer, backing);
  destroySuccessfully();
  EXPECT_EQ(transportFrees, 1);
}

TEST_F(IpcLifecycleMock, HealthyTransportAlsoRetiresBeforeRegistrationCleanup) {
  addTransport();
  comm->heteroComm->proxyState->pendingTransportOps = 1;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxInProgress);
  EXPECT_EQ(backendCleanups, 0);
  EXPECT_EQ(transportCloses, 0);
  comm->heteroComm->proxyState->pendingTransportOps = 0;
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
}

TEST_F(IpcLifecycleMock,
       PublicDeregistrationRetainsOwnersDuringTransportDrain) {
  addTransport();
  flagcxWindow window = {};
  window.ownerComm = comm;
  window.vendorBase = (flagcxInnerWindow_t)0x1000;
  auto *state = comm->heteroComm->proxyState;
  state->asyncResult = flagcxRemoteError;
  state->pendingTransportOps = 1;
  EXPECT_EQ(flagcxCommWindowDeregister(comm, &window, flagcxMemCCL),
            flagcxInProgress);
  EXPECT_EQ(window.vendorBase, (flagcxInnerWindow_t)0x1000);
  EXPECT_TRUE(window.cleanupStarted);
  EXPECT_EQ(flagcxCommDeregister(comm, (void *)0x2000, flagcxMemCCL),
            flagcxInProgress);
  EXPECT_EQ(backendCleanups, 0);
  EXPECT_TRUE(closes.empty());
  state->pendingTransportOps = 0;
}

TEST_F(IpcLifecycleMock, NativeRegistrationPreparationPrecedesSdkClose) {
  comm->homoComm = (flagcxInnerComm_t)0x9000;
  comm->nativeDestroyFinalize = true;
  void *data = (void *)0x98765000;
  ASSERT_EQ(globalRegPool.registerBuffer(nullptr, data, 64), flagcxSuccess);
  auto *token = globalRegPool.getItem(nullptr, data);
  std::unique_ptr<flagcxRegItem, void (*)(flagcxRegItem *)> reader(
      globalRegPool.acquireItem(nullptr, data),
      [](flagcxRegItem *item) { globalRegPool.releaseItem(item); });
  ASSERT_NE(reader, nullptr);
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxInProgress);
  EXPECT_EQ(comm->finalizePhase, 6);
  EXPECT_TRUE(comm->nativeCatalogReady);
  EXPECT_FALSE(comm->nativeOwners[0].registrationsReleased);
  EXPECT_EQ(finalizeCalls, 0);
  EXPECT_EQ(destroyCalls, 0);
  reader.reset();
  EXPECT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_EQ(destroyCalls, 1);
  EXPECT_EQ(comm->homoComm, nullptr);
  EXPECT_EQ(globalRegPool.deregisterBuffer(nullptr, token), flagcxSuccess);
  destroySuccessfully();
}

TEST_F(IpcLifecycleMock,
       StandaloneFinalizeDrainsRejectedOwnersBeforeReadiness) {
  addTransport();
  auto *child = comm->heteroComm;
  child->ownerComm = nullptr;
  auto *op = new flagcxProxyOp{};
  op->args.semaphore = std::make_shared<flagcxHostSemaphore>();
  op->args.semaphore->cancelNotifications();
  child->rejectedGroupOps = op;
  EXPECT_EQ(flagcxHeteroCommFinalize(child), flagcxSuccess);
  EXPECT_EQ(child->rejectedGroupOps, nullptr);
  EXPECT_TRUE(child->importsClosedConfirmed);
  EXPECT_TRUE(child->closeStarted);
  EXPECT_EQ(flagcxHeteroCommFinalize(child), flagcxSuccess);
}

TEST_F(IpcLifecycleMock, StandalonePartialFinalizeRejectsNewP2pSubmissions) {
  addTransport();
  auto *child = comm->heteroComm;
  child->ownerComm = nullptr;
  child->proxyState->pendingTransportOps = 1;
  ASSERT_EQ(flagcxHeteroCommFinalize(child), flagcxInProgress);
  EXPECT_TRUE(child->closeStarted);
  int buffer = 0;
  EXPECT_EQ(flagcxHeteroSend(&buffer, 1, flagcxInt, 0, child, nullptr),
            flagcxInvalidUsage);
  EXPECT_EQ(flagcxHeteroRecv(&buffer, 1, flagcxInt, 0, child, nullptr),
            flagcxInvalidUsage);
  EXPECT_EQ(flagcxGetGroupDepth(), 0);
  EXPECT_EQ(flagcxHeteroPut(child, 0, 0, 0, 1, 0, 0), flagcxInvalidUsage);
  EXPECT_EQ(flagcxHeteroGet(child, 0, 0, 0, 1, 0, 0), flagcxInvalidUsage);
  device.eventDestroy = [](flagcxEvent_t event) {
    EXPECT_EQ(event, (flagcxEvent_t)0x3000);
    ++active->backendCleanups;
    return flagcxSuccess;
  };
  EXPECT_EQ(
      flagcxHeteroGet(child, 0, 0, 0, 1, 0, 0, 0, false, (flagcxEvent_t)0x3000),
      flagcxInvalidUsage);
  EXPECT_EQ(backendCleanups, 1); // Rejected Get still consumes its event owner.
  child->proxyState->pendingTransportOps = 0;
  child->ownerComm = comm;
}

TEST_F(IpcLifecycleMock, TrackedBackingReleaseBeforeFinalizeRemainsCommOwned) {
  void *buffer = nullptr;
  ASSERT_EQ(flagcxCommAllocInternalBuffer(comm, &buffer, 64,
                                          flagcxInternalBufferDevice),
            flagcxSuccess);
  EXPECT_EQ(flagcxCommReleaseBuffer(comm, buffer, flagcxInternalBufferDevice),
            flagcxSuccess);
  EXPECT_TRUE(frees.empty());
  ASSERT_NE(comm->internalBuffers, nullptr);
  EXPECT_EQ(comm->internalBuffers->pointer, buffer);
  EXPECT_EQ(comm->internalBuffers->next, nullptr);
  EXPECT_EQ(flagcxCommReleaseBuffer(comm, buffer, flagcxInternalBufferGdr),
            flagcxInvalidUsage);
  EXPECT_TRUE(frees.empty());
  ASSERT_EQ(flagcxCommFinalize(comm), flagcxSuccess);
  EXPECT_TRUE(frees.empty());
  destroySuccessfully();
  ASSERT_EQ(frees.size(), 1u);
  EXPECT_EQ(frees[0], buffer);
}
