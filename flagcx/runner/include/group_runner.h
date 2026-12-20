#ifndef FLAGCX_GROUP_RUNNER_H_
#define FLAGCX_GROUP_RUNNER_H_

#include "flagcx.h"
#include <stdbool.h>
#include <stdint.h>

#define NRUNNERS 4
#define flagcxHomoRunner 0
#define flagcxHostRunner 1
#define flagcxHybridRunner 2
#define flagcxUniRunner 3

// Internal, scoped to a synchronous GroupEnd call. Keep the slot in libflagcx
// so the Torch extension and the host adaptor share the same per-thread value.
struct flagcxGroupWait {
  uint64_t deadlineNs;
  bool timedOut;
  // Only the outer HostRunner close may isolate this single host owner.
  const void *detachOwner;
  bool groupDetached;
  // Native closes may isolate failed posts but keep retryable wait errors.
  bool isolationOnly;
};

#ifdef __cplusplus
extern "C" {
#endif
struct flagcxGroupWait *flagcxGroupWaitGet(void);
struct flagcxGroupWait *flagcxGroupWaitBegin(struct flagcxGroupWait *wait,
                                             uint64_t budgetNs);
void flagcxGroupWaitEnd(struct flagcxGroupWait *previous);

#ifdef __cplusplus
} // extern "C"

// Internal routing shared by GroupStart, GroupEnd and Torch cleanup.
bool flagcxGroupIsOpen(void);
bool useHeteroComm(void);
bool useHomoComm(flagcxComm_t comm);
bool useHostComm(void);

static inline int flagcxGroupRunnerIndex(flagcxComm_t comm) {
  if (useHeteroComm())
    return flagcxUniRunner;
  if (comm == NULL || useHomoComm(comm))
    return flagcxHomoRunner;
  if (useHostComm())
    return flagcxHostRunner;
  return flagcxHybridRunner;
}
#endif // __cplusplus

#endif
