#ifndef FLAGCX_UNI_RUNNER_PREPARED_H_
#define FLAGCX_UNI_RUNNER_PREPARED_H_

#include "uni_runner_helper.h"
#include <atomic>

struct flagcxPreparedGroup;

// A single active, synchronously completed plan per communicator. A binding
// change rebuilds the instance/registrations; capacity-owned memory survives.
enum class uniRunnerHostCommandType {
  Write,
  Wait,
  WaitEvent,
  Record,
  Copy,
  Group
};
struct uniRunnerHostCommand {
  uniRunnerHostCommandType type;
  flagcxStream_t stream;
  bool callerStream;
  void *address = nullptr;
  const void *source = nullptr;
  uint64_t value = 0;
  flagcxEvent_t event = nullptr;
  flagcxPreparedGroup *group = nullptr;
};

struct uniRunnerPreparedRuntime {
  flagcxComm_t owner = nullptr;
  std::atomic<bool> active{true};
  bool bound = false;
  bool connectionsReady = false;
  bool groupsReady = false;
  // A partially retired command list must never become a cache hit/replay.
  bool groupsRetiring = false;
  uint64_t registrationEpoch = 0;
  std::vector<flagcxPreparedGroup *> groups;
  std::vector<uniRunnerHostCommand> commands;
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

struct uniRunnerPreparedP2p {
  flagcxPreparedGroup *group = nullptr;
  std::atomic<bool> active{false};
  const void *input = nullptr;
  void *output = nullptr;
  uint64_t registrationEpoch = 0;
  size_t count = 0;
  flagcxDataType_t datatype = flagcxFloat32;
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
