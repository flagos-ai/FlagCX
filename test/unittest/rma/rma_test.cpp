#include "rma_test.hpp"
#include "adaptor.h"
#include "comm.h"
#include "flagcx_hetero.h"
#include "global_comm.h"
#include "onesided_types.h"
#include "sym_heap.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

bool allRanksReady(bool localReady) {
  int local = localReady ? 1 : 0;
  int global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  return global != 0;
}

} // namespace

// Static member definitions
flagcxDeviceHandle_t RmaTest::devHandle = nullptr;
flagcxComm_t RmaTest::comm = nullptr;
flagcxStream_t RmaTest::stream = nullptr;
void *RmaTest::dataBuff = nullptr;
void *RmaTest::signalBuff = nullptr;
flagcxWindow_t RmaTest::dataWin = nullptr;
size_t RmaTest::size = 0;
size_t RmaTest::signalSize = 0;
bool RmaTest::requireIpc = false;
bool RmaTest::windowAvailable = false;
bool RmaTest::windowRegistrationAttempted = false;
flagcxResult_t RmaTest::windowRegistrationResult = flagcxInternalError;
bool RmaTest::networkRmaAvailable = false;
bool RmaTest::ipcRmaAvailable = false;
bool RmaTest::dataRmaAvailable = false;
const char *RmaTest::dataRmaSkipReason = "Data RMA setup not completed";
bool RmaTest::signalRmaAvailable = false;
bool RmaTest::signalRmaSetupFailed = false;
const char *RmaTest::signalRmaSkipReason = "Signal RMA setup not completed";

void RmaTest::SetUpTestSuite() {
  int rank, nranks;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nranks);

  size = RMA_TEST_SIZE;
  signalSize = sizeof(uint64_t) * nranks;
  const char *ibDisableEnv = std::getenv("FLAGCX_IB_DISABLE");
  const bool ibDisabled =
      ibDisableEnv != nullptr && std::strcmp(ibDisableEnv, "0") != 0;
  const char *p2pDisableEnv = std::getenv("FLAGCX_P2P_DISABLE");
  const bool p2pDisabled =
      p2pDisableEnv != nullptr && std::strcmp(p2pDisableEnv, "0") != 0;
  requireIpc = ibDisabled && !p2pDisabled;
  const bool requireNet = !ibDisabled && p2pDisabled;
  windowAvailable = false;
  windowRegistrationAttempted = false;
  windowRegistrationResult = flagcxInternalError;
  networkRmaAvailable = false;
  ipcRmaAvailable = false;
  dataRmaAvailable = false;
  dataRmaSkipReason = "Data RMA setup not completed";
  signalRmaAvailable = false;
  signalRmaSetupFailed = false;
  signalRmaSkipReason = "Signal RMA setup not completed";

  int localMode = requireIpc ? 1 : (requireNet ? 2 : 0);
  int minMode = 0;
  int maxMode = 0;
  MPI_Allreduce(&localMode, &minMode, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(&localMode, &maxMode, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  if (localMode == 0 || minMode != maxMode) {
    std::fprintf(stderr, "RMA setup rank=%d IB_DISABLE=%d P2P_DISABLE=%d\n",
                 rank, ibDisabled, p2pDisabled);
    dataRmaSkipReason =
        "All ranks must select the same single RMA transport mode";
    return;
  }
  if (rank == 0)
    std::printf("RMA transport under test: %s\n", requireIpc ? "IPC" : "NET");

  int numDevices = 0;
  int device = -1;
  // Log the local cause once before the collective propagates it to all ranks.
  auto setupReady = [&](bool ready, const char *stage, flagcxResult_t result) {
    if (!ready)
      std::fprintf(stderr,
                   "RMA setup rank=%d stage=%s device=%d deviceCount=%d "
                   "result=%d (%s) localReady=0\n",
                   rank, stage, device, numDevices, static_cast<int>(result),
                   flagcxGetErrorString(result));
    return allRanksReady(ready);
  };

  const char *stage = "flagcxDeviceHandleInit";
  flagcxResult_t res = flagcxDeviceHandleInit(&devHandle);
  bool localDeviceReady = res == flagcxSuccess && devHandle != nullptr;
  if (localDeviceReady) {
    stage = "getDeviceCount";
    res = devHandle->getDeviceCount(&numDevices);
    localDeviceReady = res == flagcxSuccess && numDevices > 0;
  }
  if (localDeviceReady) {
    stage = "setDevice";
    device = rank % numDevices;
    res = devHandle->setDevice(device);
    localDeviceReady = res == flagcxSuccess;
  }
  if (!setupReady(localDeviceReady, stage, res)) {
    dataRmaSkipReason =
        "Device adaptor initialization failed on at least one rank";
    return;
  }

  flagcxUniqueId uniqueId;
  bool localUniqueIdReady = true;
  if (rank == 0) {
    res = flagcxGetUniqueId(&uniqueId);
    localUniqueIdReady = res == flagcxSuccess;
  }
  if (!setupReady(localUniqueIdReady, "flagcxGetUniqueId", res)) {
    dataRmaSkipReason = "Unique ID creation failed";
    return;
  }
  MPI_Bcast((void *)&uniqueId, sizeof(flagcxUniqueId), MPI_BYTE, 0,
            MPI_COMM_WORLD);

  res = flagcxCommInitRank(&comm, nranks, &uniqueId, rank);
  bool localCommReady = res == flagcxSuccess && comm != nullptr;
  if (!setupReady(localCommReady, "flagcxCommInitRank", res)) {
    if (!localCommReady)
      comm = nullptr;
    dataRmaSkipReason =
        "Communicator initialization failed on at least one rank";
    return;
  }

  bool localProxyReady =
      comm->heteroComm != nullptr && comm->heteroComm->rmaProxy != nullptr;
  if (!allRanksReady(localProxyReady)) {
    if (!localProxyReady)
      std::fprintf(stderr, "RMA setup rank=%d device=%d missing=%s\n", rank,
                   device, comm->heteroComm ? "rmaProxy" : "heteroComm");
    dataRmaSkipReason =
        "Hetero communicator or RMA proxy unavailable on at least one rank";
    return;
  }

  stage = "streamCreate";
  res = devHandle->streamCreate(&stream);
  bool localDataReady = res == flagcxSuccess && stream != nullptr;
  if (localDataReady) {
    stage = "flagcxMemAlloc";
    res = flagcxMemAlloc(&dataBuff, size);
    localDataReady = res == flagcxSuccess && dataBuff != nullptr;
  }
  if (localDataReady) {
    stage = "deviceMemset";
    res = devHandle->deviceMemset(dataBuff, 0, size, flagcxMemDevice, nullptr);
    localDataReady = res == flagcxSuccess;
  }
  if (!setupReady(localDataReady, stage, res)) {
    dataRmaSkipReason =
        "RMA stream or data buffer setup failed on at least one rank";
    return;
  }

  // Register the data buffer only after every rank has allocated it.
  windowRegistrationAttempted = true;
  res = flagcxCommWindowRegister(comm, dataBuff, size, &dataWin,
                                 flagcxTestWindowFlags());
  windowRegistrationResult = res;
  bool localWindowReady = res == flagcxSuccess && dataWin != nullptr &&
                          dataWin->isSymmetricDefault &&
                          dataWin->defaultBase != nullptr;
  windowAvailable =
      setupReady(localWindowReady, "flagcxCommWindowRegister", res);
  if (!windowAvailable) {
    dataRmaSkipReason =
        "Symmetric window registration failed on at least one rank";
    return;
  }

  const bool localNetworkMrReady = dataWin->defaultBase->mrIndex >= 0;
  const bool allNetworkMrsReady = allRanksReady(localNetworkMrReady);
  const bool localNetworkGetReady =
      comm->heteroComm->netAdaptor != nullptr &&
      comm->heteroComm->netAdaptor->iget != nullptr;
  const bool allNetworkGetsReady = allRanksReady(localNetworkGetReady);
  networkRmaAvailable = allNetworkMrsReady && allNetworkGetsReady;

  if (!requireIpc) {
    if (!allNetworkMrsReady) {
      dataRmaSkipReason =
          "Symmetric window has no registered network MR on at least one rank";
      return;
    }
    if (!allNetworkGetsReady) {
      dataRmaSkipReason =
          "RDMA Get is unavailable on at least one rank's net adaptor";
      return;
    }
    dataRmaAvailable = true;
    dataRmaSkipReason = nullptr;
  } else {
    int peer = nranks == 2 ? 1 - rank : -1;
    bool peerIsLocal =
        peer >= 0 && comm->heteroComm->rankToNode != nullptr &&
        comm->heteroComm->rankToNode[peer] == comm->heteroComm->node;
    void *peerData = nullptr;
    bool localDataIpcReady =
        peerIsLocal && dataWin->defaultBase->ipcSlot >= 0 &&
        flagcxSymWindowResolveIpcPeerPtr(comm->heteroComm, dataWin->defaultBase,
                                         peer, 0, size,
                                         &peerData) == flagcxSuccess &&
        peerData != nullptr;
    ipcRmaAvailable = allRanksReady(localDataIpcReady);
    if (!ipcRmaAvailable) {
      dataRmaSkipReason = "RMA IPC mode requires a resolved peer data mapping";
      return;
    }
    dataRmaAvailable = true;
    dataRmaSkipReason = nullptr;
  }

  bool localSignalCapable =
      deviceAdaptor != nullptr && deviceAdaptor->streamWaitValue64 != nullptr;
  if (requireIpc) {
    localSignalCapable =
        localSignalCapable && deviceAdaptor->streamWriteValue64 != nullptr;
  } else {
    localSignalCapable = localSignalCapable &&
                         comm->heteroComm->netAdaptor != nullptr &&
                         comm->heteroComm->netAdaptor->iputSignal != nullptr;
  }
  const bool allSignalsCapable = allRanksReady(localSignalCapable);

  // Allocate signal buffers before entering collective registration so every
  // rank either participates or exits at the same phase.
  res = flagcxMemAlloc(&signalBuff, signalSize);
  bool localSignalBufferReady = res == flagcxSuccess && signalBuff != nullptr;
  if (localSignalBufferReady) {
    res = devHandle->deviceMemset(signalBuff, 0, signalSize, flagcxMemDevice,
                                  nullptr);
    localSignalBufferReady = res == flagcxSuccess;
  }
  if (!allRanksReady(localSignalBufferReady)) {
    signalRmaSetupFailed = true;
    signalRmaSkipReason = "Signal buffer setup failed on at least one rank";
    return;
  }

  res = flagcxOneSideSignalRegister(comm, signalBuff, signalSize,
                                    FLAGCX_PTR_CUDA);
  if (!allRanksReady(res == flagcxSuccess)) {
    signalRmaSetupFailed = true;
    signalRmaSkipReason =
        "Signal buffer registration failed on at least one rank";
    return;
  }

  // Verify the exact policy-selected acquire semantics required by
  // flagcxWaitSignal before a test can submit a network PUT/signal. The probe
  // waits on a value already stored in local device memory, so it cannot
  // depend on remote progress. Platforms with a deliberate NONE policy (PPU's
  // transitional BAREX path) must not be rejected by an unconditional strong
  // wait probe.
  int localSignalStatus = allSignalsCapable ? 0 : 1;
  if (localSignalStatus == 0) {
    uint64_t probeValue = 1;
    res = devHandle->deviceMemcpy(signalBuff, &probeValue, sizeof(probeValue),
                                  flagcxMemcpyHostToDevice, nullptr);
    if (res == flagcxSuccess) {
      const uint32_t requirements =
          comm->heteroComm->signalHandle == nullptr
              ? FLAGCX_GDR_WRITE_REQUIRES_FLUSH
              : comm->heteroComm->signalHandle->gdrFlushRequirements;
      const int waitFlags = (requirements & FLAGCX_GDR_WRITE_REQUIRES_FLUSH)
                                ? FLAGCX_STREAM_WAIT_VALUE_FLUSH_REMOTE_WRITES
                                : FLAGCX_STREAM_WAIT_VALUE_DEFAULT;
      res = deviceAdaptor->streamWaitValue64(stream, signalBuff, probeValue,
                                             waitFlags);
    }
    if (res == flagcxSuccess)
      res = devHandle->streamSynchronize(stream);

    localSignalStatus =
        res == flagcxSuccess ? 0 : (res == flagcxNotSupported ? 1 : 2);
  }

  int globalSignalStatus = 0;
  MPI_Allreduce(&localSignalStatus, &globalSignalStatus, 1, MPI_INT, MPI_MAX,
                MPI_COMM_WORLD);
  if (globalSignalStatus == 2) {
    signalRmaSetupFailed = true;
    signalRmaSkipReason =
        "Signal stream capability probe failed on at least one rank";
    return;
  }

  res = devHandle->deviceMemset(signalBuff, 0, signalSize, flagcxMemDevice,
                                nullptr);
  if (!allRanksReady(res == flagcxSuccess)) {
    signalRmaSetupFailed = true;
    signalRmaSkipReason =
        "Signal buffer reset failed after the capability probe";
    return;
  }

  if (!allSignalsCapable) {
    signalRmaSkipReason =
        "One-sided signal operations are unavailable on at least one rank";
  } else if (globalSignalStatus == 1) {
    signalRmaSkipReason =
        "Remote-write visibility flush is unavailable on at least one rank";
  } else {
    signalRmaAvailable = true;
    signalRmaSkipReason = nullptr;
  }

  if (requireIpc && signalRmaAvailable) {
    res = flagcxHeteroRmaIpcInit(comm->heteroComm);
    int peer = nranks == 2 ? 1 - rank : -1;
    struct flagcxRmaIpcState *ipc = comm->heteroComm->rmaProxy->ipcState;
    bool localSignalIpcReady = res == flagcxSuccess && peer >= 0 &&
                               ipc != nullptr && peer < ipc->nRanks &&
                               ipc->peerSignalBufs != nullptr &&
                               ipc->peerSignalBufs[peer] != nullptr;
    if (!allRanksReady(localSignalIpcReady)) {
      signalRmaAvailable = false;
      signalRmaSkipReason =
          "RMA IPC mode requires a resolved peer signal mapping";
    }
  }
}

void RmaTest::TearDownTestSuite() {
  if (devHandle == nullptr)
    return;

  const char *expectedRead =
      std::getenv("FLAGCX_CI_GDR_VISIBILITY_EXPECT_READ");
  const bool traceCleanup =
      expectedRead != nullptr && std::strcmp(expectedRead, "remote_error") == 0;
  int cleanupRank = -1;
  if (traceCleanup)
    MPI_Comm_rank(MPI_COMM_WORLD, &cleanupRank);
  auto trace = [&](const char *stage, const char *event,
                   flagcxResult_t result) {
    if (traceCleanup)
      std::fprintf(stderr, "RMA teardown rank=%d stage=%s %s result=%d\n",
                   cleanupRank, stage, event, static_cast<int>(result));
  };

  if (dataWin) {
    if (traceCleanup && dataWin->defaultBase != nullptr) {
      const flagcxSymWindow_t window = dataWin->defaultBase;
      std::fprintf(stderr,
                   "RMA teardown rank=%d window resourcePath=%d mrIndex=%d "
                   "mrRef=%d allocationLease=%d\n",
                   cleanupRank, static_cast<int>(window->resourcePath),
                   window->mrIndex, window->hasNetworkMrRef ? 1 : 0,
                   window->hasAllocationLease ? 1 : 0);
    }
    trace("window-deregister", "begin", flagcxSuccess);
    flagcxResult_t result = flagcxCommWindowDeregister(comm, dataWin);
    trace("window-deregister", "end", result);
    EXPECT_EQ(result, flagcxSuccess);
    if (result == flagcxSuccess)
      dataWin = nullptr;
  }

  bool signalRegistered = signalBuff && comm && comm->heteroComm;
  if (signalBuff && comm && comm->heteroComm) {
    trace("signal-deregister", "begin", flagcxSuccess);
    flagcxResult_t result = flagcxOneSideSignalDeregister(comm);
    trace("signal-deregister", "end", result);
    EXPECT_EQ(result, flagcxSuccess);
    signalRegistered = result != flagcxSuccess;
  }
  if (signalBuff && !signalRegistered) {
    flagcxResult_t result = flagcxMemFree(signalBuff);
    EXPECT_EQ(result, flagcxSuccess);
    if (result == flagcxSuccess)
      signalBuff = nullptr;
  }

  if (dataBuff && dataWin == nullptr) {
    flagcxResult_t result = flagcxMemFree(dataBuff);
    EXPECT_EQ(result, flagcxSuccess);
    if (result == flagcxSuccess)
      dataBuff = nullptr;
  }

  // Preserve the normal teardown order. If registration cleanup failed, keep
  // the stream until communicator destruction has retired the remaining work.
  if (dataWin == nullptr && !signalRegistered && stream) {
    flagcxResult_t result = devHandle->streamDestroy(stream);
    EXPECT_EQ(result, flagcxSuccess);
    if (result == flagcxSuccess)
      stream = nullptr;
  }

  if (comm) {
    trace("comm-destroy", "begin", flagcxSuccess);
    flagcxResult_t result = flagcxCommDestroy(comm);
    trace("comm-destroy", "end", result);
    EXPECT_EQ(result, flagcxSuccess);
    if (result == flagcxSuccess) {
      comm = nullptr;
      dataWin = nullptr;
    }
  }

  // A communicator may finish cleanup for a window whose earlier explicit
  // deregistration failed. Only then is its original allocation safe to free.
  if (comm == nullptr) {
    if (dataBuff) {
      flagcxResult_t result = flagcxMemFree(dataBuff);
      EXPECT_EQ(result, flagcxSuccess);
      if (result == flagcxSuccess)
        dataBuff = nullptr;
    }
    if (signalBuff) {
      flagcxResult_t result = flagcxMemFree(signalBuff);
      EXPECT_EQ(result, flagcxSuccess);
      if (result == flagcxSuccess)
        signalBuff = nullptr;
    }
  }

  if (comm == nullptr && stream) {
    flagcxResult_t result = devHandle->streamDestroy(stream);
    EXPECT_EQ(result, flagcxSuccess);
    if (result == flagcxSuccess)
      stream = nullptr;
  }

  if (comm == nullptr && stream == nullptr && dataBuff == nullptr &&
      signalBuff == nullptr) {
    flagcxResult_t result = flagcxDeviceHandleFree(devHandle);
    EXPECT_EQ(result, flagcxSuccess);
    if (result == flagcxSuccess)
      devHandle = nullptr;
  }
}

void RmaTest::SetUp() {
  FlagCXTest::SetUp();
  const char *setupExpectation =
      std::getenv("FLAGCX_CI_GDR_VISIBILITY_EXPECT_SETUP");
  if (setupExpectation != nullptr && setupExpectation[0] != '\0') {
    const bool requireUnsupported =
        std::strcmp(setupExpectation, "unsupported") == 0;
    const bool allowUnsupported =
        requireUnsupported ||
        std::strcmp(setupExpectation, "success_or_unsupported") == 0;
    ASSERT_TRUE(requireUnsupported ||
                std::strcmp(setupExpectation, "success") == 0 ||
                std::strcmp(setupExpectation, "success_or_unsupported") == 0)
        << "FLAGCX_CI_GDR_VISIBILITY_EXPECT_SETUP must be success, "
           "unsupported, or success_or_unsupported";
    ASSERT_TRUE(windowRegistrationAttempted) << dataRmaSkipReason;
    if (requireUnsupported) {
      ASSERT_EQ(windowRegistrationResult, flagcxNotSupported)
          << "strict VMM route must fail closed with NotSupported";
      GTEST_SKIP() << "strict VMM MR route is explicitly unsupported";
    }
    if (windowRegistrationResult == flagcxNotSupported && allowUnsupported) {
      GTEST_SKIP() << "strict VMM MR route is explicitly unsupported";
    }
    ASSERT_EQ(windowRegistrationResult, flagcxSuccess)
        << "strict VMM route failed with a non-capability error";
  }
  ASSERT_TRUE(windowAvailable)
      << "RMA data window is unavailable: " << dataRmaSkipReason;
  ASSERT_TRUE(dataRmaAvailable) << dataRmaSkipReason;
  ASSERT_NE(dataWin, nullptr);
}

bool RmaTest::hasHeteroComm() const {
  return comm != nullptr && comm->heteroComm != nullptr;
}
