#ifdef USE_ASCEND_ADAPTOR
#include "acl/acl.h"
#include "flagcx.h"
// Device TUs include this header only for flagcxStream/flagcxEvent, and the
// bisheng aicore pass sees no HcclComm from CANN's hccl.h (g++ does).
#ifndef FLAGCX_ASCEND_DEVICE_COMPILE
#include "hccl/hccl.h"
#endif
#include <map>
struct flagcxInnerDevComm {};

struct flagcxInnerComm {
#ifndef FLAGCX_ASCEND_DEVICE_COMPILE
  HcclComm base;
#endif
};

struct flagcxStream {
  aclrtStream base;
};

struct flagcxEvent {
  aclrtEvent base;
};

struct flagcxIpcMemHandle {
  // AscendCL requires a 65-byte IPC key buffer, including its terminator.
  char key[65];
};

#define DEVCHECK(func)                                                         \
  {                                                                            \
    int ret = func;                                                            \
    if (ret != ACL_SUCCESS)                                                    \
      return flagcxUnhandledDeviceError;                                       \
  }
#endif // USE_ASCEND_ADAPTOR
