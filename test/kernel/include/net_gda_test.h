/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 * Entry points for the independent NVIDIA GDA test program.
 ************************************************************************/
#ifndef FLAGCX_NET_GDA_TEST_H_
#define FLAGCX_NET_GDA_TEST_H_
#include "flagcx_kernel.h"
#include <stdint.h>

void runGdaPutSignalTests();
void runGdaWaitControlTests();

struct flagcxNetGdaVisibilityResult {
  uint64_t preReadChecksum;
  uint64_t checkedBytes;
  uint64_t mismatchCount;
  uint64_t firstMismatchOffset;
};

flagcxResult_t launchKernelGdaPutSignalInc(flagcxDevMem_t sendMem,
                                           flagcxDevMem_t recvMem, size_t count,
                                           flagcxDataType_t datatype,
                                           flagcxDevComm_t devComm,
                                           flagcxStream_t stream);

flagcxResult_t launchKernelGdaPutSignalAdd(flagcxDevMem_t sendMem,
                                           flagcxDevMem_t recvMem, size_t count,
                                           flagcxDataType_t datatype,
                                           flagcxDevComm_t devComm,
                                           flagcxStream_t stream);

flagcxResult_t
launchKernelGdaFlushDecouple(flagcxDevMem_t sendMem, flagcxDevMem_t recvMem,
                             size_t count, flagcxDataType_t datatype,
                             flagcxDevComm_t devComm, flagcxStream_t stream);

flagcxResult_t launchKernelGdaPutValue(flagcxDevMem_t recvMem,
                                       flagcxDevComm_t devComm,
                                       flagcxStream_t stream,
                                       size_t putValBase);

flagcxResult_t launchKernelGdaSignal(flagcxDevComm_t devComm,
                                     flagcxStream_t stream);

flagcxResult_t launchKernelGdaWaitSignalFlush(flagcxDevComm_t devComm,
                                              flagcxStream_t stream);

flagcxResult_t launchKernelGdaInterBarrier(flagcxDevComm_t devComm,
                                           int *results, int nIters,
                                           flagcxStream_t stream);

flagcxResult_t launchKernelGdaWorldBarrier(flagcxDevComm_t devComm,
                                           int *results, flagcxStream_t stream);

flagcxResult_t launchKernelGdaGetFromComm(flagcxDevComm_t devComm, int *results,
                                          flagcxStream_t stream);

flagcxResult_t launchKernelGdaAlltoAll(
    flagcxDevMem_t sendMem, flagcxDevMem_t recvMem, size_t count,
    flagcxDataType_t datatype, flagcxDevComm_t devComm, flagcxStream_t stream,
    size_t requestedChunk, flagcxNetGdaVisibilityResult *validation);

#endif
