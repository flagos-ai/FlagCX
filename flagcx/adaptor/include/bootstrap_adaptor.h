#ifdef USE_BOOTSTRAP_ADAPTOR

#include "adaptor.h"
#include "alloc.h"
#include "check.h"
#include "comm.h"
#include "flagcx.h"
#include "utils.h"

#define BOOTSTRAP_ADAPTOR_SEND_RECV_TAG -6767
struct flagcxInnerDevComm {};

struct flagcxInnerComm {
  struct bootstrapState *base;
  struct hostStagingPool *staging = nullptr;
};

#endif // USE_BOOTSTRAP_ADAPTOR