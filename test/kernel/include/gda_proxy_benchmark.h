#pragma once
#include "flagcx_kernel.h"
#include <stdint.h>

// One identical kernel for both Default Device API Net backends.
// A non-null mismatch counter enables untimed, pre-flush GPU validation.
flagcxResult_t launchGdaProxyAlltoAll(flagcxDevMem_t send,
                                    flagcxDevMem_t recv,
                                    size_t bytesPerPeer, size_t chunkBytes,
                                    flagcxDevComm_t comm,
                                    flagcxStream_t stream,
                                    uint64_t *mismatches,
                                    unsigned producers,
                                    bool signalEveryChunk);
