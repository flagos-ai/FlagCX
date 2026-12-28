#pragma once

#include "flagcx.h"
#include "flagcx_kernel.h"
#include "flagcx_test.hpp"

// Buffer size for RMA tests (1 MB)
#ifndef RMA_TEST_SIZE
#define RMA_TEST_SIZE (1ULL * 1024 * 1024)
#endif

class RmaTest : public FlagCXTest {
protected:
  static void SetUpTestSuite();
  static void TearDownTestSuite();

  void SetUp() override;
  void TearDown() override {}

  bool hasHeteroComm() const;

  static flagcxDeviceHandle_t devHandle;
  static flagcxComm_t comm;
  static flagcxStream_t stream;
  // Data window buffer with independent IPC and optional network locators.
  static void *dataBuff;
  // Signal buffer (registered for one-sided signals)
  static void *signalBuff;
  static flagcxWindow_t dataWin;
  static size_t size;
  static size_t signalSize;
  // The same binary runs in two explicit modes. Network mode requires a valid
  // network MR; IPC mode requires a resolved peer data mapping. Signal
  // capability is tracked separately for platforms without stream signals.
  static bool requireIpc;
  static bool windowAvailable;
  static bool windowRegistrationAttempted;
  // Exact collective registration result retained so strict VMM route jobs
  // can distinguish a truthful capability miss from an unrelated setup error.
  static flagcxResult_t windowRegistrationResult;
  static bool networkRmaAvailable;
  static bool ipcRmaAvailable;
  static bool dataRmaAvailable;
  static const char *dataRmaSkipReason;
  static bool signalRmaAvailable;
  static bool signalRmaSetupFailed;
  static const char *signalRmaSkipReason;
};
