#ifdef USE_ILUVATAR_ADAPTOR

#include "flagcx.h"
#include "nccl.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <map>
struct flagcxInnerDevComm {};

struct flagcxInnerComm {
  ncclComm_t base;
};

struct flagcxStream {
  cudaStream_t base;
};

struct flagcxEvent {
  cudaEvent_t base;
};

struct flagcxIpcMemHandle {
  cudaIpcMemHandle_t base;
};

#define DEVCHECK(func)                                                         \
  do {                                                                         \
    const auto flagcxDevErr = (func);                                          \
    if (flagcxDevErr != cudaSuccess) {                                         \
      WARN("%s failed: error=%d, %s", #func, static_cast<int>(flagcxDevErr),   \
           cudaGetErrorString(flagcxDevErr));                                  \
      return flagcxUnhandledDeviceError;                                       \
    }                                                                          \
  } while (0)

#endif // USE_ILUVATAR_ADAPTOR
