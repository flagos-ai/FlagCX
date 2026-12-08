#pragma once

// Opt-in implementation for the five-algorithm CI suite. Legacy perf paths
// retain their original allocation, warmup, verification and timing behavior.
#include "adaptor.h"
#include "comm.h"
#include "flagcx_kernel_internal.h"
#include "global_comm.h"
#include "net.h"
#include "perf_suite_stats.h"
#include "topo.h"
#include "transport.h"
#include "utils.h"
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

inline bool perfSuiteEnabled() {
  const char *value = getenv("FLAGCX_PERF_SUITE");
  return value != nullptr && strcmp(value, "1") == 0;
}

inline const char *perfSuiteEnv(const char *name) {
  const char *value = getenv(name);
  if (value == nullptr)
    perfAbort("missing suite metadata", __FILE__, __LINE__);
  return value;
}

inline void perfSuiteRequire(bool condition, const char *message) {
  int valid = condition ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!valid)
    perfAbort(message, __FILE__, __LINE__);
}

inline bool perfSuiteInfoDiagnostic() {
  const char *value = getenv("FLAGCX_PERF_INFO_DIAGNOSTIC");
  return value != nullptr && strcmp(value, "1") == 0;
}

inline void perfSuiteInfoTopology(PerfContext &ctx) {
  if (!perfSuiteInfoDiagnostic() ||
      strcmp(perfSuiteEnv("FLAGCX_PERF_RUNNER"), "uni") != 0)
    return;
  auto *comm = ctx.comm->heteroComm;
  // The library's initialization print covers world rank 0 only. Print the
  // complete local tree/paths once on each logical node in this diagnostic.
  if (comm != nullptr && comm->topoServer != nullptr &&
      ctx.comm->localRank == 0) {
    printf("FLAGCX_PERF_TOPO rank=%d node=%d BEGIN\n", ctx.proc, comm->node);
    fflush(stdout);
    PERF_CHECK(flagcxTopoPrint(comm->topoServer));
    printf("FLAGCX_PERF_TOPO rank=%d node=%d END\n", ctx.proc, comm->node);
    fflush(stdout);
  }
}

inline void perfSuiteInfoNics(PerfContext &ctx) {
  if (!perfSuiteInfoDiagnostic())
    return;
  if (strcmp(perfSuiteEnv("FLAGCX_PERF_RUNNER"), "uni") != 0)
    return; // Native NIC evidence comes from its own INFO log, not FlagCX.
  auto *comm = ctx.comm->heteroComm;
  if (comm == nullptr || comm->netAdaptor == nullptr ||
      comm->netAdaptor->getProperties == nullptr)
    return;
  int device = 0;
  char gpu[32] = {};
  PERF_CHECK(ctx.devHandle->getDevice(&device));
  PERF_CHECK(deviceAdaptor->getDevicePciBusId(gpu, sizeof(gpu), device));
  auto print = [&](int netDev, const char *scope, int peer, int channel,
                   int connection, const char *direction) {
    flagcxNetProperties_t props = {};
    if (netDev < 0 || comm->netAdaptor->getProperties(netDev, &props) != 0) {
      printf("FLAGCX_PERF_NIC rank=%d gpu=%s scope=%s netDev=%d "
             "status=UNAVAILABLE\n",
             ctx.proc, gpu, scope, netDev);
      return;
    }
    printf("FLAGCX_PERF_NIC rank=%d gpu=%s scope=%s peer=%d channel=%d "
           "connection=%d direction=%s netDev=%d hca=%s pci_path=%s port=%d "
           "guid=%llu\n",
           ctx.proc, gpu, scope, peer, channel, connection, direction, netDev,
           props.name ? props.name : "unknown",
           props.pciPath ? props.pciPath : "unknown", props.port,
           static_cast<unsigned long long>(props.guid));
  };
  print(comm->netDev, "comm_default", -1, -1, -1, "none");
  for (int channel = 0; channel < MAXCHANNELS; ++channel) {
    if (comm->channels[channel].peers == nullptr)
      continue;
    for (int peer = 0; peer < 8; ++peer) {
      if (peer == ctx.proc || comm->channels[channel].peers[peer] == nullptr)
        continue;
      for (int index = 0; index < FLAGCX_MAX_CONNS; ++index) {
        auto *entry = comm->channels[channel].peers[peer];
        for (int send = 0; send < 2; ++send) {
          auto &proxy =
              (send ? entry->send[index] : entry->recv[index]).proxyConn;
          if (proxy.initialized && proxy.transport == TRANSPORT_NET)
            print(proxy.netDev, "connector", peer, channel, index,
                  send ? "send" : "recv");
        }
      }
    }
  }
  fflush(stdout);
}

inline void perfSuiteSetup(PerfContext &ctx) {
  const bool uni = strcmp(perfSuiteEnv("FLAGCX_PERF_RUNNER"), "uni") == 0;
  const int selector = atoi(perfSuiteEnv("FLAGCX_PERF_SELECTOR"));
  const bool intra = strcmp(perfSuiteEnv("FLAGCX_PERF_TOPOLOGY"), "intra") == 0;
  const bool ar =
      strcmp(perfSuiteEnv("FLAGCX_PERF_COLLECTIVE"), "allreduce") == 0;
  const char *selected = getenv("FLAGCX_UNIRUNNER_ALGO");
  const char *hetero = getenv("FLAGCX_USE_HETERO_COMM");
  perfSuiteRequire(
      ctx.worldSize == 8 && ctx.totalProcs == 8 && ctx.splitMask == 0 &&
          ctx.datatype == flagcxFloat32 && ctx.redOp == flagcxSum &&
          ctx.minBytes == ctx.maxBytes && ctx.minBytes >= 65536 &&
          ctx.maxBytes <= (uint64_t{4} << 30) && ctx.numIters > 0 &&
          ctx.verifyData && ctx.localRegister == 0 &&
          ctx.comm->tuner == nullptr &&
          ctx.comm->localRanks == (intra ? 8 : 4) &&
          (uni ? (hetero != nullptr && strcmp(hetero, "1") == 0 &&
                  selected != nullptr && atoi(selected) == selector &&
                  (selector == 2 || selector == 4 || selector == 6 ||
                   selector == 7 || selector == 8) &&
                  !(selector == 2 && !intra) &&
                  ar == (selector == 2 || selector == 6))
               : ((hetero == nullptr || strcmp(hetero, "0") == 0) &&
                  selected == nullptr && selector == -1 &&
                  ctx.comm->commType == flagcxCommunicatorHomo &&
                  ctx.comm->homoRanks == 8)),
      "invalid suite algorithm, topology, runner or benchmark arguments");
  // Check physical PCI IDs across the entire world, including logical nodes.
  char bus[32] = {};
  int device = 0;
  PERF_CHECK(ctx.devHandle->getDevice(&device));
  PERF_CHECK(deviceAdaptor->getDevicePciBusId(bus, sizeof(bus), device));
  std::vector<char> buses(8 * sizeof(bus));
  MPI_Allgather(bus, sizeof(bus), MPI_BYTE, buses.data(), sizeof(bus), MPI_BYTE,
                MPI_COMM_WORLD);
  bool unique = bus[0] != '\0';
  for (int a = 0; a < 8; ++a)
    for (int b = a + 1; b < 8; ++b)
      unique = unique &&
               strcmp(&buses[a * sizeof(bus)], &buses[b * sizeof(bus)]) != 0;
  perfSuiteRequire(unique, "suite requires eight distinct physical GPUs");
  uint64_t hash = getHostHash();
  uint64_t hashes[8];
  MPI_Allgather(&hash, sizeof(hash), MPI_BYTE, hashes, sizeof(hash), MPI_BYTE,
                MPI_COMM_WORLD);
  bool topology = true;
  for (int a = 0; a < 8; ++a)
    for (int b = 0; b < 8; ++b)
      topology =
          topology && ((hashes[a] == hashes[b]) == (intra || a / 4 == b / 4));
  perfSuiteRequire(topology,
                   "suite host hashes do not match the requested nodes");
  printf("FLAGCX_PERF_RANK rank=%d pci=%s local_ranks=%d host_hash=%llu\n",
         ctx.proc, bus, ctx.comm->localRanks,
         static_cast<unsigned long long>(hash));
  fflush(stdout);
  perfSuiteInfoTopology(ctx);
}

inline void perfSuiteMemoryCheck(PerfContext &ctx, size_t send, size_t recv,
                                 size_t host) {
  // Runtime APIs are resolved from the already loaded device SDK. This avoids
  // including a vendor header in the platform-independent host benchmarks.
  using MemInfo = int (*)(size_t *, size_t *);
  MemInfo query = nullptr;
  for (const char *symbol :
       {"cudaMemGetInfo", "hipMemGetInfo", "musaMemGetInfo", "mcMemGetInfo",
        "hggcMemGetInfo"}) {
    query = reinterpret_cast<MemInfo>(dlsym(RTLD_DEFAULT, symbol));
    if (query != nullptr)
      break;
  }
  size_t freeBytes = 0, totalBytes = 0;
  const bool queried = query != nullptr && query(&freeBytes, &totalBytes) == 0;
  const size_t reserve = size_t{512} << 20;
  const char *topologyFile = getenv("FLAGCX_UNIRUNNER_TOPOLOGY_FILE");
  const size_t workspace =
      topologyFile != nullptr && topologyFile[0] != '\0' &&
              strcmp(perfSuiteEnv("FLAGCX_PERF_SELECTOR"), "6") == 0
          ? send
          : 0;
  perfSuiteRequire(!queried || (freeBytes >= send + recv + workspace &&
                                freeBytes - send - recv - workspace >= reserve),
                   "insufficient free device memory for suite buffers");
  uint64_t available = 0;
  std::ifstream memory("/proc/meminfo");
  std::string line;
  while (std::getline(memory, line)) {
    if (line.compare(0, 13, "MemAvailable:") == 0) {
      std::istringstream value(line.substr(13));
      value >> available;
      available *= 1024;
      break;
    }
  }
  perfSuiteRequire(available == 0 || available >= host * 8 + reserve,
                   "insufficient host memory for suite staging buffers");
  if (ctx.proc == 0)
    printf("# allocation: send=%zu recv=%zu host=%zu device_free=%zu "
           "device_query=%s\n",
           send, recv, host, freeBytes, queried ? "available" : "unavailable");
}

// Each rank's value also varies with its element index. All values and their
// eight-rank sums are exactly representable as float32.
inline float perfSuiteInput(int rank, size_t index) {
  return static_cast<float>((rank + 1) * 128 + index % 97);
}

inline void perfSuiteInitialize(PerfContext &ctx) {
  const int selector = atoi(perfSuiteEnv("FLAGCX_PERF_SELECTOR"));
  const bool ar =
      strcmp(perfSuiteEnv("FLAGCX_PERF_COLLECTIVE"), "allreduce") == 0;
  const size_t count = ctx.maxBytes / sizeof(float);
  const size_t input = ar || selector == 4 ? count : count / 8;
  const size_t chunk =
      std::min<size_t>(ctx.maxBytes, size_t{4} << 20) / sizeof(float);
  float *host = static_cast<float *>(ctx.hello);
  for (size_t begin = 0; begin < input; begin += chunk) {
    const size_t n = std::min(chunk, input - begin);
    for (size_t i = 0; i < n; ++i)
      host[i] = perfSuiteInput(
          ctx.proc, selector == 4 ? (begin + i) % (count / 8) : begin + i);
    PERF_CHECK(ctx.devHandle->deviceMemcpy(
        static_cast<char *>(ctx.sendbuff) + begin * sizeof(float), host,
        n * sizeof(float), flagcxMemcpyHostToDevice, ctx.stream));
    PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));
  }
  PERF_CHECK(ctx.devHandle->deviceMemset(ctx.recvbuff, 0, ctx.maxBytes,
                                         flagcxMemDevice, ctx.stream));
  PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));
}

inline void perfSuiteVerify(PerfContext &ctx) {
  const bool ar =
      strcmp(perfSuiteEnv("FLAGCX_PERF_COLLECTIVE"), "allreduce") == 0;
  const size_t count = ctx.maxBytes / sizeof(float);
  const size_t chunk =
      std::min<size_t>(ctx.maxBytes, size_t{4} << 20) / sizeof(float);
  float *host = static_cast<float *>(ctx.hello);
  bool correct = true;
  for (size_t begin = 0; begin < count; begin += chunk) {
    const size_t n = std::min(chunk, count - begin);
    PERF_CHECK(ctx.devHandle->deviceMemcpy(
        host, static_cast<char *>(ctx.recvbuff) + begin * sizeof(float),
        n * sizeof(float), flagcxMemcpyDeviceToHost, ctx.stream));
    PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));
    for (size_t i = 0; i < n; ++i) {
      const size_t index = begin + i;
      const float expected =
          ar ? 128 * 36 + 8 * (index % 97)
             : perfSuiteInput(index / (count / 8), index % (count / 8));
      if (host[i] != expected) {
        if (correct)
          fprintf(stderr, "rank %d suite mismatch at %zu: got %f expected %f\n",
                  ctx.proc, index, host[i], expected);
        correct = false;
      }
    }
  }
  perfSuiteRequire(correct, "suite data verification failed");
}

inline void perfSuiteRoutes(PerfContext &ctx, int *local, int *network) {
  *local = *network = 0;
  if (strcmp(perfSuiteEnv("FLAGCX_PERF_RUNNER"), "uni") != 0)
    return;
  auto *comm = ctx.comm->heteroComm;
  bool valid = comm != nullptr && comm->peerInfo != nullptr;
  if (valid) {
    for (int channel = 0; channel < MAXCHANNELS; ++channel) {
      if (comm->channels[channel].peers == nullptr)
        continue;
      for (int peer = 0; peer < 8; ++peer) {
        if (peer == ctx.proc || comm->channels[channel].peers[peer] == nullptr)
          continue;
        for (int index = 0; index < FLAGCX_MAX_CONNS; ++index) {
          for (auto *conn :
               {&comm->channels[channel].peers[peer]->send[index],
                &comm->channels[channel].peers[peer]->recv[index]}) {
            if (!conn->proxyConn.initialized)
              continue;
            const bool same = comm->peerInfo[peer].hostHash ==
                              comm->peerInfo[ctx.proc].hostHash;
            valid = valid && conn->proxyConn.transport ==
                                 (same ? TRANSPORT_P2P : TRANSPORT_NET);
            same ? ++*local : ++*network;
          }
        }
      }
    }
  }
  perfSuiteRequire(valid, "suite detected a connection on the wrong transport");
  MPI_Allreduce(MPI_IN_PLACE, local, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, network, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  const bool intra = strcmp(perfSuiteEnv("FLAGCX_PERF_TOPOLOGY"), "intra") == 0;
  const int selector = atoi(perfSuiteEnv("FLAGCX_PERF_SELECTOR"));
  // IpcRingAR uses its own IPC ring rather than host P2P connectors.
  perfSuiteRequire(intra ? *network == 0 && (selector == 2 || *local > 0)
                         : *local > 0 && *network > 0,
                   "suite did not observe the requested data transports");
}

#include "group_resource.h"
#include "perf_suite_probe.h"

inline void perfSuiteExecutionEvidence(PerfContext &ctx) {
  auto &evidence = ctx.comm->perfEvidence;
  evidence.enabled = false;
  const bool uni = strcmp(perfSuiteEnv("FLAGCX_PERF_RUNNER"), "uni") == 0;
  const bool ar =
      strcmp(perfSuiteEnv("FLAGCX_PERF_COLLECTIVE"), "allreduce") == 0;
  perfSuiteRequire(evidence.runner == (uni ? 1 : 2) &&
                       evidence.algorithm ==
                           atoi(perfSuiteEnv("FLAGCX_PERF_SELECTOR")) &&
                       evidence.operation == (ar ? 1 : 2),
                   "actual runner/algorithm differs from requested case");
}

inline void perfSuiteBenchmark(PerfContext &ctx, PerfCollFn collFn) {
  perfSuiteInitialize(ctx);
  const size_t count = ctx.maxBytes / sizeof(float);
  ctx.comm->perfEvidence = {};
  ctx.comm->perfEvidence.enabled = true;
  ctx.tim.reset();
  double firstCallSeconds = 0;
  for (int i = 0; i < ctx.numWarmupIters; ++i) {
    collFn(ctx, count);
    if (i == 0) {
      PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));
      firstCallSeconds = ctx.tim.elapsed();
    }
  }
  PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));
  const double warmupSeconds = ctx.tim.elapsed();
  perfSuiteExecutionEvidence(ctx);
  perfSuiteInfoNics(ctx);
  perfSuiteVerify(ctx);
  int local = 0, network = 0;
  perfSuiteRoutes(ctx, &local, &network);
  const std::string nativeProbe = perfSuiteNativeProbe(ctx, collFn);
  perfSuiteVerify(ctx);
  MPI_Barrier(MPI_COMM_WORLD);
  const char *topologyFile = getenv("FLAGCX_UNIRUNNER_TOPOLOGY_FILE");
  const int selector = atoi(perfSuiteEnv("FLAGCX_PERF_SELECTOR"));
  const bool preparedGroupsRequired =
      strcmp(perfSuiteEnv("FLAGCX_PERF_RUNNER"), "uni") == 0 &&
      ((topologyFile != nullptr && topologyFile[0] != '\0' &&
        (selector == 4 || selector == 6 || selector == 7)) ||
       (selector == 8 && ctx.comm->streamValueSupported));
  const bool preparedRequired =
      strcmp(perfSuiteEnv("FLAGCX_PERF_RUNNER"), "uni") == 0 &&
      topologyFile != nullptr && topologyFile[0] != '\0' &&
      (selector == 4 || selector == 6 || selector == 7);
  uint64_t before[5] = {}, after[5] = {};
  bool prepared = false;
  int lanes = 0;
  if (preparedRequired) {
    PERF_CHECK(
        flagcxUniRunnerResourceSnapshot(ctx.comm, before, &prepared, &lanes));
    perfSuiteRequire(prepared,
                     "UniRunner resources were not prepared by warmup");
  }
  uint64_t groupBefore[flagcxGroupResourceCount] = {};
  uint64_t groupAfter[flagcxGroupResourceCount] = {};
  bool groupsReady = false;
  int preparedGroups = 0, preparedOps = 0;
  if (preparedGroupsRequired) {
    PERF_CHECK(flagcxUniRunnerGroupSnapshot(ctx.comm, groupBefore, &groupsReady,
                                            &preparedGroups, &preparedOps));
    perfSuiteRequire(
        groupsReady && preparedGroups > 0 && preparedOps > 0,
        "UniRunner groups were not prepared and retired by warmup");
  }
  ctx.tim.reset();
  for (int i = 0; i < ctx.numIters; ++i)
    collFn(ctx, count);
  PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));
  double elapsed = ctx.tim.elapsed() / ctx.numIters;
  if (preparedRequired) {
    PERF_CHECK(
        flagcxUniRunnerResourceSnapshot(ctx.comm, after, &prepared, &lanes));
    bool reused = prepared;
    for (int i = 0; i < 5; ++i)
      reused = reused && before[i] == after[i];
    perfSuiteRequire(reused,
                     "UniRunner rebuilt DAG resources during measurement");
  }
  if (preparedGroupsRequired) {
    int groups = 0, ops = 0;
    PERF_CHECK(flagcxUniRunnerGroupSnapshot(ctx.comm, groupAfter, &groupsReady,
                                            &groups, &ops));
    bool reused = groupsReady && groups == preparedGroups && ops == preparedOps;
    for (int i = 0; i < flagcxGroupResourceCount; ++i)
      reused = reused && groupBefore[i] == groupAfter[i];
    perfSuiteRequire(
        reused,
        "UniRunner rebuilt group/transport resources during measurement");
  }
  std::vector<double> times(8);
  MPI_Allgather(&elapsed, 1, MPI_DOUBLE, times.data(), 1, MPI_DOUBLE,
                MPI_COMM_WORLD);
  perfSuiteVerify(ctx);
  const bool ar =
      strcmp(perfSuiteEnv("FLAGCX_PERF_COLLECTIVE"), "allreduce") == 0;
  const double factor = ar ? 1.75 : 0.875;
  PerfSuiteStats stats;
  try {
    stats = perfSuiteStats(times, ctx.maxBytes, factor);
  } catch (const std::exception &) {
    perfAbort("non-finite or non-positive suite measurement", __FILE__,
              __LINE__);
  }
  if (ctx.proc == 0) {
    printf("Comm size: %zu bytes; Elapsed time: %lf sec; Algo bandwidth: %lf "
           "GB/s; Bus bandwidth: %lf GB/s\n",
           ctx.maxBytes, stats.maximum, stats.algorithmBandwidth,
           stats.busBandwidth);
    std::ostringstream record;
    record.precision(17);
    record << "FLAGCX_PERF_RESULT {\"schema_version\":2,\"comm_bytes\":"
           << ctx.maxBytes << ",\"ranks\":8,\"selector\":"
           << perfSuiteEnv("FLAGCX_PERF_SELECTOR") << ",\"runner\":\""
           << perfSuiteEnv("FLAGCX_PERF_RUNNER") << "\",\"collective\":\""
           << perfSuiteEnv("FLAGCX_PERF_COLLECTIVE") << "\",\"topology\":\""
           << perfSuiteEnv("FLAGCX_PERF_TOPOLOGY")
           << "\",\"requested_algorithm\":"
           << perfSuiteEnv("FLAGCX_PERF_SELECTOR")
           << ",\"actual_algorithm\":" << ctx.comm->perfEvidence.algorithm
           << ",\"actual_runner\":\""
           << (ctx.comm->perfEvidence.runner == 1 ? "uni" : "homo")
           << "\",\"evidence_phase\":\"warmup\",\"evidence_ranks\":8,"
              "\"evidence_agreed\":true"
           << ",\"native_probe\":" << nativeProbe
           << ",\"verified\":true,\"elapsed_sec\":" << stats.maximum
           << ",\"elapsed_mean_sec\":" << stats.mean
           << ",\"elapsed_min_sec\":" << stats.minimum
           << ",\"algo_bw_gbs\":" << stats.algorithmBandwidth
           << ",\"bus_bw_gbs\":" << stats.busBandwidth
           << ",\"bus_factor\":" << factor << ",\"local_connections\":" << local
           << ",\"net_connections\":" << network << ",\"rank_times\":[";
    for (int i = 0; i < 8; ++i)
      record << (i ? "," : "") << times[i];
    record << "]";
    if (preparedRequired) {
      record << ",\"resource_reuse\":{\"ready\":true,\"ranks\":8,\"lanes\":"
             << lanes << ",\"before\":[";
      for (int i = 0; i < 5; ++i)
        record << (i ? "," : "") << before[i];
      record << "],\"after\":[";
      for (int i = 0; i < 5; ++i)
        record << (i ? "," : "") << after[i];
      record << "]}";
    }
    if (preparedGroupsRequired) {
      record
          << ",\"prepared_groups\":{\"version\":1,\"ready\":true,\"ranks\":8,"
             "\"groups\":"
          << preparedGroups << ",\"ops\":" << preparedOps << ",\"before\":[";
      for (int i = 0; i < flagcxGroupResourceCount; ++i)
        record << (i ? "," : "") << groupBefore[i];
      record << "],\"after\":[";
      for (int i = 0; i < flagcxGroupResourceCount; ++i)
        record << (i ? "," : "") << groupAfter[i];
      record << "]}";
    }
    record << ",\"first_call_seconds\":" << firstCallSeconds
           << ",\"warmup_seconds\":" << warmupSeconds;
    record << "}";
    printf("%s\n", record.str().c_str());
    fflush(stdout);
  }
}
