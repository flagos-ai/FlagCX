#ifdef USE_BOOTSTRAP_ADAPTOR

#include "adaptor.h"
#include "alloc.h"
#include "check.h"
#include "comm.h"
#include "flagcx.h"
#include "utils.h"

#define BOOTSTRAP_ADAPTOR_SEND_RECV_TAG -6767
struct stagedBuffer {
  flagcxInnerComm_t owner;
  size_t offset;
  size_t size;
  void *buffer;
};
typedef struct stagedBuffer *stagedBuffer_t;

struct flagcxInnerDevComm {};

struct flagcxInnerComm {
  struct bootstrapState *base;
};

#endif // USE_BOOTSTRAP_ADAPTOR