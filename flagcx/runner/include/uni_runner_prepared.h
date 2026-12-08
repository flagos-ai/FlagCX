#ifndef FLAGCX_UNI_RUNNER_PREPARED_H_
#define FLAGCX_UNI_RUNNER_PREPARED_H_

#include "uni_runner_helper.h"
#include <atomic>

// A single active, synchronously completed plan per communicator. A binding
// change rebuilds the instance/registrations; capacity-owned memory survives.
struct uniRunnerPreparedRuntime {
  flagcxComm_t owner = nullptr;
  std::atomic<bool> active{true};
  bool bound = false;
  bool connectionsReady = false;
  bool laneStreams = false;
  uint32_t laneMask = 0;
  size_t executorCapacity = 0;
  uniRunnerDagCacheKey key{};
  uniRunnerDagRuntimeBindings bindings{};
  // Runtime plans borrow topoOrder/ringLaneOffsets from this immutable owner.
  std::shared_ptr<const uniRunnerCompiledDagTemplate> compiled;
  uint64_t maxThreads = 0, maxBlocks = 0, redSliceSize = 0;
  flagcxStream_t streams[32] = {};
  flagcxEvent_t done[32] = {};
  flagcxEvent_t inputReady = nullptr;
  void *scratch = nullptr;
  size_t scratchCapacity = 0;
};

inline bool uniRunnerBindingsEqual(const uniRunnerDagRuntimeBindings &a,
                                   const uniRunnerDagRuntimeBindings &b) {
  return a.inputBase == b.inputBase && a.outputBase == b.outputBase &&
         a.weightBase == b.weightBase && a.scratchBase == b.scratchBase &&
         a.inputBytes == b.inputBytes && a.outputBytes == b.outputBytes &&
         a.weightBytes == b.weightBytes && a.scratchBytes == b.scratchBytes &&
         a.localRanks == b.localRanks;
}

#endif
