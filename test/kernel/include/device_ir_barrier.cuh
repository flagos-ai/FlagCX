/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#pragma once

#if !defined(USE_ENFLAME_ADAPTOR)
#include "device_launch_status.h"
#endif

// S16. A negative selector runs the concurrent case. Otherwise isolate one
// logical index, including its original context and result slot.
FLAGCX_GLOBAL_FUNC void
kernelDevBarrierS(const void FLAGCX_IR_GLOBAL_PTR *commPtr, int *results,
                  flagcxDevTeamKind_t team, bool split, int selected) {
  if (!commPtr)
    return;
  const auto *comm = (const flagcxDevComm *)commPtr;
  const int contexts = comm->getContextCount();
  const uint32_t index = selected < 0 ? FLAGCX_BLOCK_IDX_X : selected;
  const flagcxDevContext_t context = contexts > 0 ? index % contexts : 0;
  // Keep the checks in their respective branches. Hoisting them above the
  // split leaves CoreX 5.0.1 unable to annotate the inlined IR control flow.
  if (split) {
    if (team != FLAGCX_TEAM_INTRA)
      return;
    flagcxDevBarrierArrive(commPtr, team, index, context, FLAGCX_COOP_BLOCK,
                           flagcxDeviceMemoryOrderRelease,
                           flagcxDeviceScopeSystem);
    flagcxDevBarrierWait(commPtr, team, index, context, FLAGCX_COOP_BLOCK,
                         flagcxDeviceMemoryOrderAcquire,
                         flagcxDeviceScopeSystem);
  } else {
    if (!flagcxValidTeamKind(team))
      return;
    flagcxDevBarrierSync(commPtr, team, index, context, FLAGCX_COOP_BLOCK,
                         flagcxDeviceMemoryOrderAcqRel,
                         flagcxDeviceScopeSystem);
  }
  if (FLAGCX_THREAD_IDX_X == 0 && (selected < 0 || FLAGCX_BLOCK_IDX_X == 0))
    results[index] = 1;
}

static flagcxResult_t launchBarrierS(const void FLAGCX_IR_GLOBAL_PTR *comm,
                                     int *results, flagcxDevTeamKind_t team,
                                     bool split, int selected,
                                     flagcxStream_t stream) {
  if (!comm || (split && team != FLAGCX_TEAM_INTRA) ||
      (team != FLAGCX_TEAM_INTRA && team != FLAGCX_TEAM_INTER &&
       team != FLAGCX_TEAM_WORLD))
    return flagcxInvalidArgument;
#if defined(USE_ENFLAME_ADAPTOR)
  if (selected < 0)
    return launchKernelExC<4, 1, 8>(kernelDevBarrierS, stream, comm, results,
                                    team, split, selected);
  return launchKernelExC<1, 1, 8>(kernelDevBarrierS, stream, comm, results,
                                  team, split, selected);
#else
#if defined(USE_NVIDIA_ADAPTOR) && defined(FLAGCX_COMM_TRAITS_SHMEM)
  // NVSHMEM advances one generation counter per physical CTA. Keep all
  // counters aligned when alternating isolated and concurrent launches.
  const int blocks = 4;
#else
  const int blocks = selected < 0 ? 4 : 1;
#endif
  kernelDevBarrierS<<<blocks, 128, 0, stream->base>>>(comm, results, team,
                                                      split, selected);
  return flagcxTestLaunchStatus();
#endif
}

flagcxResult_t
launchKernelDevBarrierIntraWorldS(const void FLAGCX_IR_GLOBAL_PTR *comm,
                                  int *results, bool world, int selected,
                                  flagcxStream_t stream) {
  return launchBarrierS(comm, results,
                        world ? FLAGCX_TEAM_WORLD : FLAGCX_TEAM_INTRA, false,
                        selected, stream);
}

flagcxResult_t
launchKernelDevBarrierInterWorldS(const void FLAGCX_IR_GLOBAL_PTR *comm,
                                  int *results, bool world, int selected,
                                  flagcxStream_t stream) {
  return launchBarrierS(comm, results,
                        world ? FLAGCX_TEAM_WORLD : FLAGCX_TEAM_INTER, false,
                        selected, stream);
}

flagcxResult_t
launchKernelDevBarrierArriveWaitIntraS(const void FLAGCX_IR_GLOBAL_PTR *comm,
                                       int *results, int selected,
                                       flagcxStream_t stream) {
  return launchBarrierS(comm, results, FLAGCX_TEAM_INTRA, true, selected,
                        stream);
}
