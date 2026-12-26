/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#ifndef FLAGCX_P2P_ENGINE_BACKEND_H_
#define FLAGCX_P2P_ENGINE_BACKEND_H_

#include "p2p_engine_core.h"

#include <mutex>

struct flagcxNetAdaptor;

struct flagcxP2pNetBackendContext {
  struct flagcxNetAdaptor *adaptor = NULL;
  void *sendComm = NULL;
  std::mutex *progressMutex = NULL;
  int write = 0;
  // A provider may expose pending errors only to the shared engine.
  flagcxResult_t (*testRequest)(void *request, int *done, int *sizes) = NULL;
  // Once an IB test consumes a request, retry only the communicator fence.
  flagcxResult_t fenceError = flagcxSuccess;
  flagcxResult_t (*quiesce)(void *sendComm) = NULL;
};

// For a bounded repoll batch only. The caller holds the context's
// progressMutex across every invocation.
flagcxResult_t flagcxP2pNetTestLocked(void *opaque, void *request, int *done);

flagcxResult_t
flagcxP2pNetBackendInit(struct flagcxP2pNetBackendContext *context,
                        struct flagcxNetAdaptor *adaptor, void *sendComm,
                        std::mutex *progressMutex, int write,
                        struct flagcxP2pTransferBackend *backend,
                        flagcxResult_t (*quiesce)(void *sendComm) = NULL);

#endif // FLAGCX_P2P_ENGINE_BACKEND_H_
