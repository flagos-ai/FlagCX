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
  // HostRunner clears this authorization while a DMA drain is pending.
  const void *detachOwner;
  bool groupDetached;
  // Native closes may isolate failed posts but keep retryable wait errors.
  bool isolationOnly;
  // The outer Host caller may own the group without posting any P2P.
  bool outerOwnerMatched;
};

#ifdef __cplusplus
extern "C" {
#endif
struct flagcxGroupWait *flagcxGroupWaitGet(void);
struct flagcxGroupWait *flagcxGroupWaitBegin(struct flagcxGroupWait *wait,
                                             uint64_t budgetNs);
void flagcxGroupWaitEnd(struct flagcxGroupWait *previous);

// Internal Torch cleanup. All peers of a communicator must use this path.
// InProgress retains the handle and its current close agreement for retry.
// Only a broken close exchange sets error. An SDK can return the same
// status without invalidating the agreement protocol.
// Keep one zero-initialized step per closing communicator across retries.
// Voting can still have partial ring frames. Only Ready accepts a decision
// from the caller, for the same pre-vote round. Finishing must keep polling.
typedef enum {
  flagcxCloseIdle,
  flagcxCloseVoting,
  flagcxCloseReady,
  flagcxCloseCommit,
  flagcxCloseCancel,
  flagcxCloseFinishing
} flagcxCloseGate_t;

struct flagcxCloseStepInfo {
  flagcxResult_t error;
  int rank, phase;
  bool afterLocal;
  uint64_t round;
  bool advanced; // A phase, ring hop or partial frame advanced.
  flagcxCloseGate_t gate;
};
flagcxResult_t flagcxCommDestroyStep(flagcxComm_t comm,
                                     struct flagcxCloseStepInfo *step);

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
