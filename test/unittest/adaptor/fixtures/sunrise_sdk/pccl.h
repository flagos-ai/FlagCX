#pragma once
// Host fixture for compiling Sunrise adaptors without the vendor SDK.
typedef void *pcclComm_t;
struct pcclUniqueId {
  char bytes[128];
};
enum pcclResult_t {
  pcclSuccess = 0,
  pcclUnhandledTangError = 21,
  pcclSystemError,
  pcclInternalError,
  pcclInvalidArgument,
  pcclInvalidUsage,
  pcclRemoteError,
  pcclInProgress,
  pcclInvalidDeviceIndex,
  pccl_NUM_RESULTS,
  pcclFixtureUnknown
};
enum pcclDataType_t {
  pcclInt8,
  pcclUint8,
  pcclInt,
  pcclInt32 = pcclInt,
  pcclUint32,
  pcclInt64,
  pcclUint64,
  pcclHalf,
  pcclFloat16 = pcclHalf,
  pcclBfloat16,
  pcclFloat32,
  pcclFloat = pcclFloat32,
  pcclTypesNum
};
enum pcclRedOp_t { pcclSum, pcclProd, pcclMax, pcclMin, pcclAvg };

pcclResult_t pcclCommGetAsyncError(pcclComm_t, pcclResult_t *);
