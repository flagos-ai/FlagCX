#pragma once
#include "flagcx_kernel.h"
#include <stdint.h>

enum class GdaProxyPutScope { Thread, Warp, Block };

inline bool gdaProxyValidProducers(GdaProxyPutScope scope, size_t producers) {
  return producers > 0 && producers <= FLAGCX_DEVICE_THREADS_PER_CTA &&
         (scope != GdaProxyPutScope::Warp ||
          producers % FLAGCX_SIMT_WIDTH == 0);
}

// One identical kernel for both Default Device API Net backends.
// A non-null mismatch counter enables untimed GPU validation after flush.
// elapsedNs records remote send + waitSignal + flush, excluding the self copy
// and the initial/final rank barriers.
// Validation and timing are separate launches and cannot both be requested.
flagcxResult_t
launchGdaProxyAlltoAll(flagcxDevMem_t send, flagcxDevMem_t recv,
                       size_t bytesPerPeer, size_t chunkBytes,
                       flagcxDevComm_t comm, flagcxStream_t stream,
                       uint64_t *mismatches, unsigned producers,
                       bool signalEveryChunk, uint64_t *elapsedNs = nullptr,
                       GdaProxyPutScope putScope = GdaProxyPutScope::Thread);
