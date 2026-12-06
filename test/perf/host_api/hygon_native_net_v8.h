// SPDX-License-Identifier: Apache-2.0
// Stable NET v8 C ABI used by the Hygon perf-only rail adapter. No device SDK
// types are dereferenced here. Keep this layout compatible with nccl_net.h v8.
#pragma once
#include <cstddef>
#include <cstdint>

enum ncclResult_t {
  ncclSuccess = 0,
  ncclUnhandledCudaError = 1,
  ncclSystemError = 2,
  ncclInternalError = 3,
  ncclInvalidArgument = 4,
  ncclInvalidUsage = 5,
  ncclRemoteError = 6,
  ncclInProgress = 7,
  ncclNumResults = 8
};
enum ncclDebugLogLevel {
  NCCL_LOG_NONE = 0,
  NCCL_LOG_VERSION = 1,
  NCCL_LOG_WARN = 2,
  NCCL_LOG_INFO = 3,
  NCCL_LOG_ABORT = 4,
  NCCL_LOG_TRACE = 5
};
using ncclDebugLogger_t = void (*)(ncclDebugLogLevel, unsigned long,
                                   const char *, int, const char *, ...);
enum ncclNetDeviceType { NCCL_NET_DEVICE_HOST = 0, NCCL_NET_DEVICE_UNPACK = 1 };
struct ncclNetDeviceHandle_v8_t;
struct ncclNetProperties_v8_t {
  char *name;
  char *pciPath;
  uint64_t guid;
  int ptrSupport, regIsGlobal, speed, port;
  float latency;
  int maxComms, maxRecvs;
  ncclNetDeviceType netDeviceType;
  int netDeviceVersion;
};
struct ncclNet_v8_t {
  const char *name;
  ncclResult_t (*init)(ncclDebugLogger_t);
  ncclResult_t (*devices)(int *);
  ncclResult_t (*getProperties)(int, ncclNetProperties_v8_t *);
  ncclResult_t (*listen)(int, void *, void **);
  ncclResult_t (*connect)(int, void *, void **, ncclNetDeviceHandle_v8_t **);
  ncclResult_t (*accept)(void *, void **, ncclNetDeviceHandle_v8_t **);
  ncclResult_t (*regMr)(void *, void *, size_t, int, void **);
  ncclResult_t (*regMrDmaBuf)(void *, void *, size_t, int, uint64_t, int,
                              void **);
  ncclResult_t (*deregMr)(void *, void *);
  ncclResult_t (*isend)(void *, void *, int, int, void *, void **);
  ncclResult_t (*irecv)(void *, int, void **, int *, int *, void **, void **);
  ncclResult_t (*iflush)(void *, int, void **, int *, void **, void **);
  ncclResult_t (*test)(void *, int *, int *);
  ncclResult_t (*closeSend)(void *);
  ncclResult_t (*closeRecv)(void *);
  ncclResult_t (*closeListen)(void *);
  ncclResult_t (*getDeviceMr)(void *, void *, void **);
  ncclResult_t (*irecvConsumed)(void *, int, void *);
};
