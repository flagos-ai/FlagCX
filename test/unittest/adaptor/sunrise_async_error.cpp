#include "sunrise_adaptor.h"
#include <cassert>

static int nativeComm;
static int calls;
static pcclResult_t queryResult = pcclSuccess;
static pcclResult_t commStatus = pcclRemoteError;

pcclResult_t pcclCommGetAsyncError(pcclComm_t comm, pcclResult_t *status) {
  assert(comm == &nativeComm);
  ++calls;
  *status = commStatus;
  return queryResult;
}

tangError_t tangSetDevice(int) { return tangSuccess; }

int main() {
  flagcxInnerComm comm{&nativeComm};
  auto query = pcclAdaptor.commGetAsyncError;
  flagcxResult_t status = flagcxSuccess;
  assert(query(&comm, &status) == flagcxSuccess && status == flagcxRemoteError);

  commStatus = pcclInProgress;
  assert(query(&comm, &status) == flagcxSuccess && status == flagcxInProgress);
  commStatus = pcclSuccess;
  assert(query(&comm, &status) == flagcxSuccess && status == flagcxSuccess);

  status = flagcxInProgress;
  queryResult = pcclSystemError;
  assert(query(&comm, &status) == flagcxSystemError &&
         status == flagcxInProgress);
  queryResult = pcclFixtureUnknown;
  assert(query(&comm, &status) == flagcxUnhandledDeviceError &&
         status == flagcxInProgress);
  queryResult = pcclSuccess;
  commStatus = pcclFixtureUnknown;
  assert(query(&comm, &status) == flagcxSuccess &&
         status == flagcxUnhandledDeviceError);

  assert(query(nullptr, &status) == flagcxInvalidArgument);
  assert(query(&comm, nullptr) == flagcxInvalidArgument);
  comm.base = nullptr;
  assert(query(&comm, &status) == flagcxInvalidArgument);
  assert(calls == 6);
}
