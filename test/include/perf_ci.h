#pragma once

#include <chrono>
#include <string>
#include <thread>

extern "C" char **environ;

namespace {
static const char *planId;
static const char *invocationId;
static const char *operation;
static const char *expected;
static const char *variant;
static bool forceNet;
static bool allowAsyncNotSupported;
static FILE *report;

void perfStage(const PerfContext &ctx, const char *phase, size_t bytes) {
  if (planId && ctx.proc == 0) {
    printf("[PERF STAGE] phase=%s bytes=%zu\n", phase, bytes);
    fflush(stdout);
  }
}

bool matches(const char *key, const char *value) {
  const char *actual = getenv(key);
  return actual && !strcmp(actual, value);
}

bool allowedPerfExpectation(const std::string &key) {
  return key == "FLAGCX_CI_EXPECT_API_RUNNER" ||
         key == "FLAGCX_CI_EXPECT_ASYNC_POLICY" ||
         (strcmp(expected, "HOMO") && key == "FLAGCX_CI_EXPECT_PEER_TRANSPORT");
}

void checkModeSelectors() {
  const bool homo = !strcmp(expected, "HOMO");
  const bool uni = !strcmp(expected, "UNI");
  if ((homo && forceNet) ||
      (!homo &&
       !matches("FLAGCX_CI_EXPECT_PEER_TRANSPORT", forceNet ? "NET" : "P2P")) ||
      (forceNet && matches("FLAGCX_CI_PLATFORM", "ascend") &&
       !matches("FLAGCX_IB_PCI_RELAXED_ORDERING", "1")))
    perfAbort("unexpected perf transport configuration", __FILE__, __LINE__);
  if ((!homo && !uni && strcmp(expected, "HYBRID")) ||
      !matches("FLAGCX_USE_HETERO_COMM", uni ? "1" : "0") ||
      !matches("FLAGCX_USE_HOST_COMM", "0") ||
      !matches("FLAGCX_CUSTOM_OP_ENABLE", "0") ||
      !matches("FLAGCX_USE_TUNER", "0") ||
      (homo ? getenv("FLAGCX_P2P_DISABLE") != nullptr
            : !matches("FLAGCX_P2P_DISABLE", forceNet ? "1" : "0")) ||
      (homo ? getenv("FLAGCX_CLUSTER_SPLIT_LIST") != nullptr
            : !matches("FLAGCX_CLUSTER_SPLIT_LIST", "2")))
    perfAbort("unexpected effective perf environment", __FILE__, __LINE__);
  // Config files can restore keys removed by the rank launcher. Some legacy
  // checks activate on presence alone, including an empty value or "0".
  for (char **entry = environ; *entry; ++entry) {
    const std::string key(*entry, strcspn(*entry, "="));
    const char *error = nullptr;
    if (key.find("FLAGCX_C2C_") == 0)
      error = "unexpected C2C algorithm override";
    else if (key.find("FLAGCX_UNIRUNNER_") == 0)
      error = "unexpected UniRunner algorithm override";
    else if (key.find("FLAGCX_CI_EXPECT_") == 0 && !allowedPerfExpectation(key))
      error = "unexpected CI expectation override";
    if (error) {
      const char *rank = getenv("OMPI_COMM_WORLD_RANK");
      fprintf(stderr, "[PERF ENV] rank=%d operation=%s key=%s\n",
              rank ? atoi(rank) : -1, operation, key.c_str());
      perfAbort(error, __FILE__, __LINE__);
    }
  }
}

// Regular perf opts in via rank arguments. Load the library's config before
// creating devices or communicators so an unwanted selector fails early.
void preparePerfCI(int argc, char **argv, const char *benchmark) {
  if (!getenv("FLAGCX_CI_SAMPLE_DIR") && !getenv("FLAGCX_CI_PERF_PLAN_ID"))
    return;
  flagcxGetEnv("FLAGCX_USE_HETERO_COMM");
  if (const auto *missing = getenv("FLAGCX_CI_PERF_UNSET")) {
    std::string names(missing);
    for (size_t start = 0; start < names.size();) {
      size_t end = names.find(',', start);
      auto key = names.substr(start, end - start);
      if (getenv(key.c_str())) {
        fprintf(stderr, "[PERF ENV] unexpected config key=%s\n", key.c_str());
        perfAbort("unexpected config override", __FILE__, __LINE__);
      }
      if (end == std::string::npos)
        break;
      start = end + 1;
    }
  }
  planId = getenv("FLAGCX_CI_PERF_PLAN_ID");
  if (!planId || strlen(planId) != 64 ||
      strspn(planId, "0123456789abcdef") != 64)
    perfAbort("missing or invalid CI perf plan_id", __FILE__, __LINE__);
  invocationId = getenv("FLAGCX_CI_PERF_INVOCATION_ID");
  if (!invocationId || strlen(invocationId) != 64 ||
      strspn(invocationId, "0123456789abcdef") != 64)
    perfAbort("missing or invalid CI perf invocation_id", __FILE__, __LINE__);
  expected = getenv("FLAGCX_CI_EXPECT_API_RUNNER");
  // The filename and the requested operation can agree even if the wrong
  // executable was installed. Only the benchmark identifies its implementation.
  const char *requested = getenv("FLAGCX_CI_PERF_OPERATION");
  if (!benchmark || !requested || strcmp(benchmark, requested)) {
    fprintf(stderr, "[PERF ENV] compiled=%s requested=%s\n",
            benchmark ? benchmark : "<unset>",
            requested ? requested : "<unset>");
    perfAbort("benchmark operation mismatch", __FILE__, __LINE__);
  }
  operation = benchmark;
  variant = getenv("FLAGCX_CI_PERF_VARIANT");
  const char *dir = getenv("FLAGCX_CI_SAMPLE_DIR");
  const char *binary = argc ? strrchr(argv[0], '/') : nullptr;
  if (!expected || !variant || !dir || !argc ||
      std::string("perf_") + operation != (binary ? binary + 1 : argv[0]))
    perfAbort("missing CI settings or unexpected benchmark", __FILE__,
              __LINE__);
  bool homo = !strcmp(expected, "HOMO");
  bool uni = !strcmp(expected, "UNI");
  const std::string mode = homo ? "homo" : uni ? "unirunner" : "hybrid";
  const std::string key = mode + "/" + variant + "/" + operation;
  if (!matches("FLAGCX_CI_PERF_OPERATION_KEY", key.c_str()))
    perfAbort("unexpected CI perf operation key", __FILE__, __LINE__);
  allowAsyncNotSupported =
      homo && matches("FLAGCX_CI_EXPECT_ASYNC_POLICY", "allow_not_supported");
  if (!allowAsyncNotSupported &&
      !matches("FLAGCX_CI_EXPECT_ASYNC_POLICY", "required"))
    perfAbort("invalid async check policy", __FILE__, __LINE__);
  forceNet = !strcmp(variant, "forced-net");
  if (!forceNet && strcmp(variant, "default"))
    perfAbort("unexpected perf variant", __FILE__, __LINE__);
  checkModeSelectors();
}

void checkPerfSetup(const PerfContext &ctx, int devices) {
  if (!planId)
    return;
  checkModeSelectors();
  auto comm = ctx.comm;
  const bool homo = !strcmp(expected, "HOMO");
  if (ctx.worldSize != 4 || ctx.totalProcs != 4 || devices < 4 ||
      !ctx.verifyData || (!homo && !comm->heteroComm))
    perfAbort("missing verification, devices or communicator", __FILE__,
              __LINE__);
  if (!comm->deviceOrdinalValid || comm->deviceOrdinal != ctx.worldRank)
    perfAbort("invalid logical device mapping", __FILE__, __LINE__);
  if (comm->commType !=
          (homo ? flagcxCommunicatorHomo : flagcxCommunicatorHybrid) ||
      comm->nclusters != (homo ? 1 : 2) || comm->homoRanks != (homo ? 4 : 2) ||
      comm->hasSingleRankHomoComm)
    perfAbort("unexpected perf topology", __FILE__, __LINE__);
  for (int rank = 0; rank < 4; ++rank) {
    int cluster = homo ? 0 : rank / 2;
    if (comm->clusterIds[rank] != cluster ||
        comm->clusterSizes[cluster] != (homo ? 4 : 2))
      perfAbort("unexpected rank grouping", __FILE__, __LINE__);
  }
  std::string path = std::string(getenv("FLAGCX_CI_SAMPLE_DIR")) + "/rank-" +
                     std::to_string(ctx.proc) + ".jsonl";
  report = fopen(path.c_str(), "wx");
  if (!report)
    perfAbort("cannot create rank report", __FILE__, __LINE__);
}

flagcxResult_t checkPerfAsyncError(const PerfContext &ctx, size_t bytes,
                                   int root) {
  perfStage(ctx, "async-check", bytes);
  // The MPI watchdog bounds both a blocked query and repeated InProgress.
  for (;;) {
    flagcxResult_t error = flagcxInternalError;
    const auto query = flagcxCommGetAsyncError(ctx.comm, &error);
    if (query == flagcxSuccess && error == flagcxSuccess)
      return query;
    if (query == flagcxNotSupported && allowAsyncNotSupported)
      return query;
    if (query == flagcxInProgress ||
        (query == flagcxSuccess && error == flagcxInProgress)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }
    fprintf(stderr,
            "[PERF ASYNC ERROR] rank=%d runner=%s operation=%s bytes=%zu "
            "root=%d query_result=%d async_error=%d\n",
            ctx.proc, expected, operation, bytes, root, static_cast<int>(query),
            query == flagcxSuccess ? static_cast<int>(error) : -1);
    perfAbort("communicator async check failed", __FILE__, __LINE__);
  }
}

// Only the ring SendRecv benchmark uses these fixed peers on channel zero.
// Inspect local connector metadata after timing. Hybrid uses the vendor CCL
// within a cluster, so those edges have no heterogeneous connector to check.
const char *checkPerfPeer(const PerfContext &ctx, int peer, bool send) {
  auto comm = ctx.comm;
  if (comm->clusterIds[ctx.proc] == comm->clusterIds[peer] &&
      strcmp(expected, "UNI"))
    return nullptr;
  auto peers = comm->heteroComm->channels[0].peers;
  if (!peers || !peers[peer])
    perfAbort("missing SendRecv peer", __FILE__, __LINE__);
  const auto &conn = send ? peers[peer]->send[0] : peers[peer]->recv[0];
  const auto &proxy = conn.proxyConn;
  if (!conn.connected || !proxy.initialized || !proxy.connection ||
      proxy.transport != (forceNet ? TRANSPORT_NET : TRANSPORT_P2P)) {
    fprintf(stderr,
            "[PERF TRANSPORT] rank=%d %s peer=%d expected=%s "
            "transport=%d connected=%d initialized=%d\n",
            ctx.proc, send ? "send" : "recv", peer, forceNet ? "NET" : "P2P",
            proxy.transport, conn.connected, proxy.initialized);
    perfAbort("invalid SendRecv connector", __FILE__, __LINE__);
  }
  return proxy.transport == TRANSPORT_NET ? "NET" : "P2P";
}

void writePerfSample(const PerfContext &ctx, size_t bytes, int root,
                     double elapsed, double algBw, double busBw,
                     bool verified) {
  if (!report)
    return;
  if (!verified || ctx.accuracyFailed || ctx.datatype != flagcxFloat32 ||
      ctx.redOp != flagcxSum)
    perfAbort("unverified perf sample", __FILE__, __LINE__);
  // All API rows of a grouped SendRecv share one measurement and one query.
  const auto query = checkPerfAsyncError(ctx, bytes, root);
  // Keep successful ranks from publishing the size or starting the next one
  // while another rank is still polling or about to abort.
  if (MPI_Barrier(MPI_COMM_WORLD) != MPI_SUCCESS)
    perfAbort("failed to synchronize async checks", __FILE__, __LINE__);
  const bool supported = query == flagcxSuccess;
  // These are benchmark payloads, not intercepted runner arguments.
  const size_t chunk = bytes / ctx.totalProcs;
  const bool grouped = !strcmp(operation, "sendrecv");
  const char *group[] = {"groupStart", "send", "recv", "groupEnd"};
  for (int i = 0; i < (grouped ? 4 : 1); ++i) {
    const std::string api = grouped ? group[i] : operation;
    const bool marker = api == "groupStart" || api == "groupEnd";
    const bool reduction =
        api == "allreduce" || api == "reduce" || api == "reducescatter";
    size_t input = bytes, output = bytes, countBytes = bytes;
    int peer = -1;
    std::string extra;
    if (marker) {
      input = output = countBytes = 0;
    } else if (api == "send") {
      output = 0;
      peer = (ctx.proc + 1) % ctx.totalProcs;
    } else if (api == "recv") {
      input = 0;
      peer = (ctx.proc + ctx.totalProcs - 1) % ctx.totalProcs;
    } else if (api == "alltoallv") {
      auto append = [&](const char *name, const size_t *values) {
        if (!values)
          perfAbort("missing AlltoAllv layout", __FILE__, __LINE__);
        extra += std::string(",\"") + name + "\":[";
        for (int p = 0; p < ctx.totalProcs; ++p)
          extra += (p ? "," : "") + std::to_string(values[p]);
        extra += "]";
      };
      append("sendcounts", ctx.sendcounts);
      append("recvcounts", ctx.recvcounts);
      append("sdispls", ctx.sdispls);
      append("rdispls", ctx.rdispls);
      input = output = 0;
      for (int p = 0; p < ctx.totalProcs; ++p) {
        input += ctx.sendcounts[p] * ctx.typeSize;
        output += ctx.recvcounts[p] * ctx.typeSize;
      }
      countBytes = input;
    } else if (api == "alltoall") {
      countBytes = chunk;
    } else if (api == "gather" || api == "allgather") {
      input = countBytes = chunk;
      if (api == "gather" && ctx.proc != root)
        output = 0;
    } else if (api == "scatter" || api == "reducescatter") {
      output = countBytes = chunk;
      if (api == "scatter" && ctx.proc != root)
        input = 0;
    } else if (api == "reduce" && ctx.proc != root) {
      output = 0;
    } else if (api == "broadcast" && ctx.proc != root) {
      input = 0;
    }
    if (peer >= 0) {
      if (const char *transport = checkPerfPeer(ctx, peer, api == "send"))
        extra = std::string(",\"peer_transport\":\"") + transport + "\"";
    }
    if (fprintf(
            report,
            "{\"plan_id\":\"%s\",\"invocation_id\":\"%s\",\"rank\":%d,"
            "\"device\":%d,\"device_valid\":%s,"
            "\"clusters\":%d,\"operation\":\"%s\","
            "\"comm_type\":\"%s\",\"cluster_id\":%d,\"dtype\":%s,"
            "\"red_op\":%s,\"peer\":%d%s,\"configured_runner\":\"%s\",\"api\":"
            "\"%s\","
            "\"iterations\":%d,\"bytes\":%zu,\"root\":%d,"
            "\"input_bytes\":%zu,\"output_bytes\":%zu,\"count\":%zu,"
            "\"elapsed\":%.12g,\"alg_bw\":%.12g,\"bus_bw\":%.12g,"
            "\"async_check\":\"%s\",\"async_query_result\":%d,"
            "\"async_error\":%s,\"verified\":true,\"variant\":\"%s\","
            "\"use_hetero_comm\":%s,\"cluster_split\":%s,\"p2p_disabled\":%s}"
            "\n",
            planId, invocationId, ctx.proc, ctx.comm->deviceOrdinal,
            ctx.comm->deviceOrdinalValid ? "true" : "false",
            ctx.comm->nclusters, operation,
            ctx.comm->commType == flagcxCommunicatorHomo ? "HOMO" : "HYBRID",
            ctx.comm->clusterIds[ctx.proc], marker ? "null" : "\"float32\"",
            reduction ? "\"sum\"" : "null", peer, extra.c_str(), expected,
            api.c_str(), ctx.numIters, bytes, root, input, output,
            countBytes / ctx.typeSize, elapsed, algBw, busBw,
            supported ? "PASS" : "NOT_SUPPORTED", static_cast<int>(query),
            supported ? "0" : "null", variant, getenv("FLAGCX_USE_HETERO_COMM"),
            getenv("FLAGCX_CLUSTER_SPLIT_LIST") ? "2" : "null",
            matches("FLAGCX_P2P_DISABLE", "1") ? "true" : "false") < 0)
      perfAbort("failed writing rank report", __FILE__, __LINE__);
  }
  if (fflush(report))
    perfAbort("failed flushing rank report", __FILE__, __LINE__);
}
} // namespace
