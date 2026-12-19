// Standalone host test. Only this process replaces the runner callbacks.
#include "comm.h"
#include "dev_comm_state.h"
#include "runner.h"
#include <cstdio>
#include <cstdlib>

static int observed;
template <int path, typename... Args>
static flagcxResult_t record(Args...) {
  observed = path;
  return flagcxSuccess;
}

template <int path>
static void install(flagcxRunner &runner) {
  runner.reduce = record<path>;
  runner.gather = record<path>;
  runner.scatter = record<path>;
  runner.broadcast = record<path>;
  runner.allReduce = record<path>;
  runner.reduceScatter = record<path>;
  runner.allGather = record<path>;
  runner.alltoAll = record<path>;
  runner.alltoAllv = record<path>;
  runner.send = record<path>;
  runner.recv = record<path>;
}

#define CHECK(call, expected)                                                  \
  do {                                                                         \
    observed = -1;                                                             \
    if ((call) != flagcxSuccess || observed != (expected)) {                   \
      fprintf(stderr, "%s expected runner %d, observed %d\n", #call,           \
              (expected), observed);                                           \
      return false;                                                            \
    }                                                                          \
  } while (0)

static bool check(flagcxComm_t comm, int path) {
  float x = 0;
  size_t counts[4] = {}, offsets[4] = {};
  int fallback = comm->hasSingleRankHomoComm ? flagcxHostRunner : path;
  if (path != flagcxUniRunner) {
    CHECK(flagcxReduce(&x, &x, 1, flagcxFloat32, flagcxSum, 0, comm, nullptr),
          fallback);
    CHECK(flagcxAllReduce(&x, &x, 1, flagcxFloat32, flagcxSum, comm, nullptr),
          fallback);
    CHECK(
        flagcxReduceScatter(&x, &x, 1, flagcxFloat32, flagcxSum, comm, nullptr),
        fallback);
  }
  CHECK(flagcxGather(&x, &x, 1, flagcxFloat32, 0, comm, nullptr), fallback);
  CHECK(flagcxScatter(&x, &x, 1, flagcxFloat32, 0, comm, nullptr), fallback);
  CHECK(flagcxBroadcast(&x, &x, 1, flagcxFloat32, 0, comm, nullptr), fallback);
  CHECK(flagcxAllGather(&x, &x, 1, flagcxFloat32, comm, nullptr), path);
  CHECK(flagcxAlltoAll(&x, &x, 1, flagcxFloat32, comm, nullptr), path);
  CHECK(flagcxAlltoAllv(&x, counts, offsets, &x, counts, offsets, flagcxFloat32,
                        comm, nullptr),
        path);
  CHECK(flagcxSend(&x, 1, flagcxFloat32, 1, comm, nullptr), path);
  CHECK(flagcxRecv(&x, 1, flagcxFloat32, 3, comm, nullptr), path);
  return true;
}

static bool checkCustom(flagcxComm_t comm) {
  flagcxDevCommState state = {};
  comm->devCommState = &state;
  state.stagedBuffSize = sizeof(float);
  constexpr int custom = NRUNNERS;
  state.customAllReduce = record<custom>;
  CHECK(flagcxAllReduce(nullptr, nullptr, 1, flagcxFloat32, flagcxSum, comm,
                        nullptr),
        custom);
  state.customAllReduce = [](const void *, void *, size_t, flagcxDataType_t,
                             flagcxRedOp_t, flagcxComm_t,
                             flagcxStream_t) { return flagcxNotSupported; };
  CHECK(flagcxAllReduce(nullptr, nullptr, 1, flagcxFloat32, flagcxSum, comm,
                        nullptr),
        flagcxHybridRunner);
  comm->devCommState = nullptr;
  return true;
}

int main() {
  install<flagcxHomoRunner>(homoRunner);
  install<flagcxHybridRunner>(hybridRunner);
  install<flagcxUniRunner>(uniRunner);
  install<flagcxHostRunner>(hostRunner);
  flagcxComm comm = {};
  comm.nranks = comm.localRanks = 4;
  setenv("FLAGCX_USE_HOST_COMM", "0", 1);
  setenv("FLAGCX_USE_HETERO_COMM", "0", 1);
  comm.commType = flagcxCommunicatorHomo;
  if (!check(&comm, flagcxHomoRunner))
    return 1;
  comm.commType = flagcxCommunicatorHybrid;
  if (!check(&comm, flagcxHybridRunner) || !checkCustom(&comm))
    return 1;
  setenv("FLAGCX_USE_HETERO_COMM", "1", 1);
  if (!check(&comm, flagcxUniRunner))
    return 1;
  setenv("FLAGCX_USE_HETERO_COMM", "0", 1);
  setenv("FLAGCX_USE_HOST_COMM", "1", 1);
  if (!check(&comm, flagcxHostRunner))
    return 1;
  setenv("FLAGCX_USE_HOST_COMM", "0", 1);
  comm.hasSingleRankHomoComm = 1;
  return check(&comm, flagcxHybridRunner) ? 0 : 1;
}
