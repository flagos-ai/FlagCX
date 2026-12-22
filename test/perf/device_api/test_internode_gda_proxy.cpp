#include "device_api/comm_traits.h"
#include "device_api/devnet/xpu_netio_gda_host.h"
#include "device_api_test_session.hpp"
#include "device_api_window.h"
#include "gda_proxy_benchmark.h"
#include "global_comm.h"
#include "utils.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <limits>

static void cudaCheck(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
}

static bool readPositiveSetting(const char *name, size_t *value) {
  const char *text = std::getenv(name);
  if (!text)
    return true;
  char *end = nullptr;
  errno = 0;
  const unsigned long long parsed = std::strtoull(text, &end, 10);
  if (errno || !*text || *text == '-' || *end || !parsed ||
      parsed > std::numeric_limits<size_t>::max())
    return false;
  *value = static_cast<size_t>(parsed);
  return true;
}

static int benchmark(int argc, char **argv, DeviceApiTestSession &s) {
  parser args(argc, argv, 2);
  int windowMode;
  if (!deviceApiWindowMode(args, &windowMode))
    return 1;
  const size_t minBytes = args.getMinBytes(), maxBytes = args.getMaxBytes();
  const int factor = args.getStepFactor(), warmup = args.getWarmupIters();
  const int iterations = args.getTestIters();
  if (!minBytes || maxBytes < minBytes || factor < 2 || warmup < 0 ||
      iterations < 1)
    return 1;
  size_t chunk = 65536;
  size_t producers = 1;
  if (!readPositiveSetting("FLAGCX_BENCH_CHUNK_BYTES", &chunk) ||
      !readPositiveSetting("FLAGCX_BENCH_PRODUCERS", &producers))
    return 1;
  GdaProxyPutScope putScope = GdaProxyPutScope::Thread;
  const char *putScopeName = "thread";
  if (const char *scope = std::getenv("FLAGCX_BENCH_PUT_SCOPE")) {
    if (std::strcmp(scope, "warp") == 0)
      putScope = GdaProxyPutScope::Warp;
    else if (std::strcmp(scope, "block") == 0)
      putScope = GdaProxyPutScope::Block;
    else if (std::strcmp(scope, "thread") != 0)
      return 1;
    putScopeName = scope;
  }
  if (!gdaProxyValidProducers(putScope, producers)) {
    std::fprintf(stderr,
                 "Invalid FLAGCX_BENCH_PRODUCERS=%zu for scope %s. "
                 "Use 1 to %d producers and a multiple of %d for warp scope.\n",
                 producers, putScopeName, FLAGCX_DEVICE_THREADS_PER_CTA,
                 FLAGCX_SIMT_WIDTH);
    return 1;
  }
  bool signalEveryChunk = true;
  if (const char *mode = std::getenv("FLAGCX_BENCH_SIGNAL_MODE")) {
    if (std::strcmp(mode, "chunk") == 0)
      signalEveryChunk = true;
    else if (std::strcmp(mode, "batch") == 0)
      signalEveryChunk = false;
    else
      return 1;
  }
  int worldRank, worldSize, rank, nranks, color = 0;
  initMpiEnv(argc, argv, worldRank, worldSize, rank, nranks, color, s.group, 0);
  s.check(flagcxDeviceHandleInit(&s.devHandle));
  int ngpu = 0;
  s.check(s.devHandle->getDeviceCount(&ngpu));
  s.check(ngpu > 0 ? flagcxSuccess : flagcxInvalidArgument);
  s.check(s.devHandle->setDevice(worldRank % ngpu));
  flagcxUniqueId id;
  if (rank == 0)
    s.check(flagcxGetUniqueId(&id));
  else
    s.check(flagcxSuccess);
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, s.group);
  s.checkInit(flagcxCommInitRank(&s.comm, nranks, &id, rank));
  s.check(nranks >= 2 && s.comm->localRanks == 1 ? flagcxSuccess
                                                 : flagcxInvalidArgument);
  int requestedGda = 0;
  // Require an explicit path so accidental fallback cannot produce a sample.
  s.check(std::getenv("FLAGCX_GDA_ENABLE") ? flagcxSuccess
                                           : flagcxInvalidArgument);
  s.check(flagcxReadGdaConfig(&requestedGda));
  flagcxDevCommRequirements req = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  req.intraBarrierCount = 1;
  req.interBarrierCount = 1;
  req.interContextCount = 1;
  req.interSignalCount = 1;
  req.interCounterCount = 0;
  req.interForceEnable = true;
  s.check(flagcxDevCommCreate(s.comm, &req, &s.devComm));
  const bool gda = s.devComm->netUseGda != 0;
  s.check(gda == (requestedGda != 0) ? flagcxSuccess : flagcxInvalidArgument);
  s.check(gda || putScope == GdaProxyPutScope::Thread ? flagcxSuccess
                                                      : flagcxNotSupported);
  unsigned alignment = sizeof(float);
  if (gda) {
    unsigned capabilities = 0;
    uint32_t *error = nullptr;
    uint64_t maxChunk = 0;
    s.check(XpuNetioGda::queryComm(s.devComm, &capabilities, &error, &maxChunk,
                                   &alignment));
    const unsigned required = DefaultNetGdaPut | DefaultNetGdaSignal |
                              DefaultNetGdaSignalCompletion |
                              DefaultNetGdaFlush | DefaultNetGdaBarrier;
    s.check((capabilities & required) == required && alignment &&
                    chunk <= maxChunk && chunk % alignment == 0
                ? flagcxSuccess
                : flagcxNotSupported);
  }
  s.check(minBytes % (nranks * sizeof(float)) == 0 &&
                  maxBytes % (nranks * sizeof(float)) == 0 &&
                  chunk % sizeof(float) == 0
              ? flagcxSuccess
              : flagcxInvalidArgument);
  s.check(s.devHandle->streamCreate(&s.stream));
  const cudaStream_t stream = *reinterpret_cast<cudaStream_t *>(s.stream);
  s.check(flagcxMemAlloc(&s.sendBuff, maxBytes, s.memAllocator));
  s.check(flagcxMemAlloc(&s.recvBuff, maxBytes, s.memAllocator));
  s.check(flagcxCommWindowRegister(s.comm, s.sendBuff, maxBytes, &s.sendWin,
                                   windowMode, s.memAllocator));
  s.check(flagcxCommWindowRegister(s.comm, s.recvBuff, maxBytes, &s.recvWin,
                                   windowMode, s.memAllocator));
  s.check(
      flagcxDevMemCreate(s.comm, s.sendBuff, maxBytes, s.sendWin, &s.sendMem));
  s.check(
      flagcxDevMemCreate(s.comm, s.recvBuff, maxBytes, s.recvWin, &s.recvMem));
  s.hostBuff = std::malloc(maxBytes);
  s.check(s.hostBuff ? flagcxSuccess : flagcxSystemError);
  s.check(s.devHandle->deviceMalloc(reinterpret_cast<void **>(&s.dResultBuf),
                                    (size_t(iterations) + 1) * sizeof(uint64_t),
                                    flagcxMemDevice, s.stream));
  // Slot 0 belongs to the untimed validation launch. Every timed launch writes
  // one independent nanosecond sample to the remaining slots.
  std::vector<uint64_t> elapsedNs(iterations);
  cudaEvent_t begin, end;
  cudaCheck(cudaEventCreate(&begin));
  cudaCheck(cudaEventCreate(&end));
  auto launch = [&](size_t peerBytes, uint64_t *validation = nullptr,
                    uint64_t *timing = nullptr) {
    const flagcxResult_t status = launchGdaProxyAlltoAll(
        s.sendMem, s.recvMem, peerBytes, std::min(chunk, peerBytes), s.devComm,
        s.stream, validation, static_cast<unsigned>(producers),
        signalEveryChunk, timing, putScope);
    if (status != flagcxSuccess)
      MPI_Abort(s.group, static_cast<int>(status));
  };
  auto sync = [&]() {
    s.check(s.devHandle->streamSynchronize(s.stream));
    if (gda)
      s.check(XpuNetioGda::pollError(s.devComm));
  };
  if (rank == 0) {
    std::printf("# backend=%s ranks=%d CTA=1 threads=%d contexts=1 "
                "chunk=%zu warmup=%d iterations=%d producers=%zu "
                "sharing=GPU signal_mode=%s put_scope=%s primary=CommTime "
                "timing_scope=send+waitSignal+flush include_self=0 "
                "self_transfer=copy\n",
                gda ? "GDA" : "Proxy", nranks, static_cast<int>(producers),
                chunk, warmup, iterations, producers,
                signalEveryChunk ? "chunk" : "batch", putScopeName);
    std::printf(
        "# Size(B) Peer(B) Chunk(B) CommTime(us) KernelTime(us) HostTime(us) "
        "NetBW(GB/s) Result ActiveProducers EffectiveScope\n");
  }
  bool allPass = true;
  for (size_t size = minBytes; size <= maxBytes;) {
    const size_t peerBytes = size / nranks;
    s.check(peerBytes % alignment == 0 ? flagcxSuccess : flagcxInvalidArgument);
    auto *host = static_cast<float *>(s.hostBuff);
    const size_t count = peerBytes / sizeof(float);
    for (int peer = 0; peer < nranks; ++peer)
      for (size_t i = 0; i < count; ++i)
        host[peer * count + i] =
            static_cast<float>(rank * 1000 + peer * 100 + static_cast<int>(i));
    cudaCheck(cudaMemcpyAsync(s.sendBuff, host, size, cudaMemcpyHostToDevice,
                              stream));
    cudaCheck(cudaMemsetAsync(s.recvBuff, 0xff, size, stream));
    cudaCheck(cudaMemsetAsync(s.dResultBuf, 0, sizeof(uint64_t), stream));
    sync();
    MPI_Barrier(s.group);
    launch(peerBytes, s.dResultBuf);
    sync();
    uint64_t wrong = 0;
    cudaCheck(cudaMemcpy(&wrong, s.dResultBuf, sizeof(wrong),
                         cudaMemcpyDeviceToHost));
    cudaCheck(cudaMemcpy(host, s.recvBuff, size, cudaMemcpyDeviceToHost));
    bool correct = wrong == 0;
    for (int source = 0; source < nranks; ++source)
      for (size_t i = 0; i < count; ++i)
        correct &= host[source * count + i] ==
                   static_cast<float>(source * 1000 + rank * 100 +
                                      static_cast<int>(i));
    int pass = correct ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &pass, 1, MPI_INT, MPI_MIN, s.group);
    allPass &= pass != 0;
    if (!pass) {
      std::fprintf(stderr, "rank=%d size=%zu payload check failed wrong=%llu\n",
                   rank, size, static_cast<unsigned long long>(wrong));
      break;
    }
    for (int i = 0; i < warmup; ++i)
      launch(peerBytes);
    sync();
    MPI_Barrier(s.group);
    const double start = MPI_Wtime();
    cudaCheck(cudaEventRecord(begin, stream));
    for (int i = 0; i < iterations; ++i)
      launch(peerBytes, nullptr, s.dResultBuf + 1 + i);
    cudaCheck(cudaEventRecord(end, stream));
    cudaCheck(cudaEventSynchronize(end));
    double hostUs = (MPI_Wtime() - start) * 1e6 / iterations;
    float ms = 0;
    cudaCheck(cudaEventElapsedTime(&ms, begin, end));
    double gpuUs = ms * 1000.0 / iterations;
    sync();
    cudaCheck(cudaMemcpy(elapsedNs.data(), s.dResultBuf + 1,
                         elapsedNs.size() * sizeof(uint64_t),
                         cudaMemcpyDeviceToHost));
    double commUs = 0;
    bool timingValid = true;
    for (uint64_t ns : elapsedNs) {
      timingValid &= ns != 0;
      commUs += static_cast<double>(ns) / 1000.0 / iterations;
    }
    // Keep every rank in the same error path if a timing sample is invalid.
    s.check(timingValid ? flagcxSuccess : flagcxInternalError);
    MPI_Allreduce(MPI_IN_PLACE, &commUs, 1, MPI_DOUBLE, MPI_MAX, s.group);
    MPI_Allreduce(MPI_IN_PLACE, &gpuUs, 1, MPI_DOUBLE, MPI_MAX, s.group);
    MPI_Allreduce(MPI_IN_PLACE, &hostUs, 1, MPI_DOUBLE, MPI_MAX, s.group);
    const size_t actualChunk = std::min(chunk, peerBytes);
    const size_t chunks = (peerBytes - 1) / actualChunk + 1;
    const size_t fullWaveChunks =
        (peerBytes / actualChunk) / producers * producers;
    const char *effectiveScope =
        putScope == GdaProxyPutScope::Thread || fullWaveChunks == 0 ? "thread"
        : fullWaveChunks == chunks ? putScopeName
                                   : "mixed";
    if (rank == 0)
      std::printf("%zu %zu %zu %.3f %.3f %.3f %.6f %s %zu %s\n", size,
                  peerBytes, actualChunk, commUs, gpuUs, hostUs,
                  peerBytes * (nranks - 1) / (commUs * 1000.0),
                  pass ? "PASS" : "FAIL",
                  std::min(producers, chunks * (nranks - 1)), effectiveScope);
    if (size > maxBytes / static_cast<size_t>(factor))
      break;
    size *= factor;
  }
  cudaCheck(cudaEventDestroy(begin));
  cudaCheck(cudaEventDestroy(end));
  s.check(s.finish());
  return allPass ? 0 : 1;
}

int main(int argc, char **argv) {
  return deviceApiTestMain(argc, argv, benchmark);
}
