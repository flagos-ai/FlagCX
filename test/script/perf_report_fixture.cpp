// Exercise the real host perf sample writer without linking MPI or a device
// SDK.
#include <cstdio>
#include <cstdlib>
#include <cstring>

constexpr int MPI_COMM_WORLD = 0, MPI_SUCCESS = 0;
int MPI_Barrier(int) { return MPI_SUCCESS; }

enum {
  flagcxCommunicatorHomo,
  flagcxCommunicatorHybrid,
  flagcxFloat32,
  flagcxSum
};
enum { TRANSPORT_P2P = 0, TRANSPORT_NET = 2 };
struct Connector {
  int connected = 1;
  struct {
    int transport = TRANSPORT_P2P;
    bool initialized = true;
    const void *connection = this;
  } proxyConn;
};
struct Peer {
  Connector send[1], recv[1];
};
struct Channel {
  Peer storage[4];
  Peer *peers[4] = {storage, storage + 1, storage + 2, storage + 3};
};
struct Comm {
  int queries = 0;
  Channel channels[1];
  Comm *heteroComm = this;
  int commType = flagcxCommunicatorHybrid, nclusters = 2, homoRanks = 2;
  int deviceOrdinal = -1;
  bool deviceOrdinalValid = true;
  bool hasSingleRankHomoComm = false;
  int clusterIds[4] = {0, 0, 1, 1}, clusterSizes[2] = {2, 2};
};
enum flagcxResult_t {
  flagcxSuccess = 0,
  flagcxSystemError = 2,
  flagcxInternalError = 3,
  flagcxRemoteError = 6,
  flagcxInProgress = 7,
  flagcxNotSupported = 9
};
flagcxResult_t flagcxCommGetAsyncError(Comm *comm, flagcxResult_t *error) {
  const char *fault = getenv("ASYNC_FAULT");
  ++comm->queries;
  *error = flagcxSuccess;
  if (!fault)
    return flagcxSuccess;
  if (!strcmp(fault, "unsupported"))
    return flagcxNotSupported;
  if (comm->deviceOrdinal != 2)
    return flagcxSuccess;
  if (!strcmp(fault, "remote"))
    *error = flagcxRemoteError;
  if (!strcmp(fault, "query_error"))
    return flagcxSystemError;
  if (!strcmp(fault, "async_unsupported"))
    *error = flagcxNotSupported;
  if (!strcmp(fault, "progress")) {
    if (comm->queries == 1)
      return flagcxInProgress;
    if (comm->queries == 2)
      *error = flagcxInProgress;
  }
  if (!strcmp(fault, "pending"))
    *error = flagcxInProgress;
  return flagcxSuccess;
}
struct PerfContext {
  Comm *comm;
  int worldRank, proc;
  int worldSize = 4, totalProcs = 4, datatype = flagcxFloat32,
      redOp = flagcxSum;
  bool verifyData = true, accuracyFailed = false;
  int numIters = 20;
  size_t typeSize = 4;
  size_t sendcounts[4], recvcounts[4], sdispls[4], rdispls[4];
};
void perfAbort(const char *message, const char *, int) {
  fprintf(stderr, "%s\n", message);
  exit(1);
}

static void injectSetting(const char *stage, int overwrite) {
  const char *value = getenv("OVERRIDE_VALUE");
  if (const char *key = getenv(stage))
    setenv(key, value ? value : "1", overwrite);
}

const char *flagcxGetEnv(const char *name) {
  // setEnvFile only fills missing keys.
  injectSetting("CONFIG_OVERRIDE", 0);
  return getenv(name);
}

#include "perf_ci.h"

int main(int argc, char **argv) {
  Comm comm;
  const char *runner = getenv("FLAGCX_CI_EXPECT_API_RUNNER");
  const bool homo = runner && !strcmp(runner, "HOMO");
  preparePerfCI(argc, argv, FIXTURE_OPERATION);
  if (!planId)
    return 0; // Non-regular benchmarks skip the CI setup checks.
  puts("initializing fixture communicator");
  injectSetting("INIT_OVERRIDE", 1);
  if (homo) {
    comm.commType = flagcxCommunicatorHomo;
    comm.nclusters = 1;
    comm.homoRanks = comm.clusterSizes[0] = 4;
    comm.clusterIds[2] = comm.clusterIds[3] = 0;
  }
  PerfContext ctx;
  ctx.comm = &comm;
  for (int rank = 0; rank < 4; ++rank) {
    ctx.proc = ctx.worldRank = rank;
    comm.queries = 0;
    comm.deviceOrdinal = getenv("DUPLICATE_DEVICE") ? 0 : rank;
    comm.deviceOrdinalValid = !getenv("INVALID_DEVICE");
    for (int peer = 0; peer < 4; ++peer) {
      auto &edge = comm.channels[0].storage[peer];
      const bool hetero = !strcmp(runner, "UNI") ||
                          comm.clusterIds[rank] != comm.clusterIds[peer];
      edge.send[0].connected = edge.recv[0].connected = hetero;
      edge.send[0].proxyConn.transport = edge.recv[0].proxyConn.transport =
          forceNet ? TRANSPORT_NET : TRANSPORT_P2P;
    }
    if (rank == 0 && getenv("WRONG_LOCAL_SEND"))
      comm.channels[0].peers[1]->send[0].proxyConn.transport =
          forceNet ? TRANSPORT_P2P : TRANSPORT_NET;
    if (rank == 0 && getenv("MISSING_CROSS_RECV"))
      comm.channels[0].peers[3]->recv[0].proxyConn.connection = nullptr;
    checkPerfSetup(ctx, 4);
    for (size_t bytes = 128u << 20; bytes <= (1u << 30); bytes *= 2) {
      perfStage(ctx, "measure", bytes);
      std::string op(operation);
      int root = op == "reduce" || op == "gather" || op == "scatter" ||
                         op == "broadcast"
                     ? 0
                     : -1;
      if (op == "alltoallv") {
        const auto block = bytes / 8;
        for (int peer = 0; peer < 4; ++peer) {
          ctx.sendcounts[peer] = ctx.recvcounts[peer] =
              peer == (rank ^ 2) ? block : 0;
          ctx.sdispls[peer] = ctx.rdispls[peer] =
              (peer + 1 - rank % 2) / 2 * block;
        }
      }
      double bw = bytes / 1e9 / 0.01;
      double factor = op == "allreduce" ? 1.5
                      : op == "sendrecv" || op == "reduce" || op == "broadcast"
                          ? 1.0
                          : 0.75;
      writePerfSample(ctx, bytes, root, 0.01, bw, bw * factor, true);
    }
    if (fclose(report))
      return 1;
    const char *fault = getenv("ASYNC_FAULT");
    const int retries =
        fault && !strcmp(fault, "progress") && rank == 2 ? 2 : 0;
    if (comm.queries != 4 + retries)
      return 2; // One query per size, not one per API row.
  }
}
