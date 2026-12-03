#pragma once

#include "flagcx.h"

#include <functional>

// Only meaningful after a successful call. Inside a group the stream fence
// must wait for the outer boundary, even on a provider that submits eagerly.
struct flagcxBaseSubmission {
  bool grouped = false;
  bool streamOrdered = false;
};
using flagcxGroupCompletion = std::function<flagcxResult_t(flagcxResult_t)>;
void flagcxAfterGroup(flagcxGroupCompletion finish);

flagcxResult_t flagcxSubmitAllGather(const void *sendbuff, void *recvbuff,
                                     size_t sendcount,
                                     flagcxDataType_t datatype,
                                     flagcxComm_t comm, flagcxStream_t stream,
                                     flagcxBaseSubmission *receipt);
flagcxResult_t flagcxSubmitReduceScatter(const void *sendbuff, void *recvbuff,
                                         size_t recvcount,
                                         flagcxDataType_t datatype,
                                         flagcxRedOp_t op, flagcxComm_t comm,
                                         flagcxStream_t stream,
                                         flagcxBaseSubmission *receipt);

flagcxResult_t flagcxCommGetNameForAdaptor(flagcxComm_t comm,
                                           const char *required, char *name,
                                           size_t capacity);
