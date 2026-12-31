#include "perf_common.h"
#include "comm.h"
#include "global_comm.h"
#include "param.h"
#include "transport.h"

#include "perf_ci.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>

[[noreturn]] void perfAbort(const char *message, const char *file, int line) {
  fprintf(stderr, "Perf test failure at %s:%d: %s\n", file, line, message);
  fflush(stderr);
  int mpiInitialized = 0;
  MPI_Initialized(&mpiInitialized);
  if (mpiInitialized)
    MPI_Abort(MPI_COMM_WORLD, 1);
  abort();
}

void perfCheck(flagcxResult_t result, const char *expression, const char *file,
               int line) {
  if (result == flagcxSuccess)
    return;
  char message[1024];
  snprintf(message, sizeof(message), "%s returned %d (%s)", expression,
           static_cast<int>(result), flagcxGetErrorString(result));
  perfAbort(message, file, line);
}

namespace {

static uint16_t floatToHalfBits(float value) {
  uint32_t bits = 0;
  memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int exponent = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t mantissa = bits & 0x7fffffu;
  if (exponent >= 31)
    return static_cast<uint16_t>(sign | 0x7c00u);
  if (exponent <= 0) {
    if (exponent < -10)
      return static_cast<uint16_t>(sign);
    mantissa |= 0x800000u;
    const int shift = 14 - exponent;
    uint32_t halfMantissa = mantissa >> shift;
    if (((mantissa >> (shift - 1)) & 1u) != 0)
      ++halfMantissa;
    return static_cast<uint16_t>(sign | halfMantissa);
  }
  uint32_t halfMantissa = mantissa >> 13;
  if ((mantissa & 0x1000u) != 0)
    ++halfMantissa;
  if (halfMantissa == 0x400u)
    return static_cast<uint16_t>(sign | ((exponent + 1) << 10));
  return static_cast<uint16_t>(sign | (exponent << 10) | halfMantissa);
}

static float halfBitsToFloat(uint16_t value) {
  const uint32_t sign = (static_cast<uint32_t>(value & 0x8000u)) << 16;
  uint32_t exponent = (value >> 10) & 0x1fu;
  uint32_t mantissa = value & 0x3ffu;
  uint32_t bits = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      int exp = -14;
      while ((mantissa & 0x400u) == 0) {
        mantissa <<= 1;
        --exp;
      }
      mantissa &= 0x3ffu;
      bits = sign | (static_cast<uint32_t>(exp + 127) << 23) | (mantissa << 13);
    }
  } else if (exponent == 0x1fu) {
    bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
  }
  float result = 0.0f;
  memcpy(&result, &bits, sizeof(result));
  return result;
}

static uint16_t floatToBfloat16Bits(float value) {
  uint32_t bits = 0;
  memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

static float bfloat16BitsToFloat(uint16_t value) {
  uint32_t bits = static_cast<uint32_t>(value) << 16;
  float result = 0.0f;
  memcpy(&result, &bits, sizeof(result));
  return result;
}

template <typename T>
static void storeRaw(void *buffer, size_t index, T value) {
  memcpy(static_cast<char *>(buffer) + index * sizeof(T), &value, sizeof(T));
}

template <typename T>
static T loadRaw(const void *buffer, size_t index) {
  T value{};
  memcpy(&value, static_cast<const char *>(buffer) + index * sizeof(T),
         sizeof(T));
  return value;
}

static void storeValue(void *buffer, flagcxDataType_t datatype, size_t index,
                       long double value) {
  switch (datatype) {
    case flagcxInt8:
      storeRaw<int8_t>(buffer, index, static_cast<int8_t>(value));
      break;
    case flagcxUint8:
      storeRaw<uint8_t>(buffer, index, static_cast<uint8_t>(value));
      break;
    case flagcxInt32:
      storeRaw<int32_t>(buffer, index, static_cast<int32_t>(value));
      break;
    case flagcxUint32:
      storeRaw<uint32_t>(buffer, index, static_cast<uint32_t>(value));
      break;
    case flagcxInt64:
      storeRaw<int64_t>(buffer, index, static_cast<int64_t>(value));
      break;
    case flagcxUint64:
      storeRaw<uint64_t>(buffer, index, static_cast<uint64_t>(value));
      break;
    case flagcxFloat16:
      storeRaw<uint16_t>(buffer, index,
                         floatToHalfBits(static_cast<float>(value)));
      break;
    case flagcxFloat32:
      storeRaw<float>(buffer, index, static_cast<float>(value));
      break;
    case flagcxFloat64:
      storeRaw<double>(buffer, index, static_cast<double>(value));
      break;
    case flagcxBfloat16:
      storeRaw<uint16_t>(buffer, index,
                         floatToBfloat16Bits(static_cast<float>(value)));
      break;
    default:
      break;
  }
}

static long double loadValue(const void *buffer, flagcxDataType_t datatype,
                             size_t index) {
  switch (datatype) {
    case flagcxInt8:
      return loadRaw<int8_t>(buffer, index);
    case flagcxUint8:
      return loadRaw<uint8_t>(buffer, index);
    case flagcxInt32:
      return loadRaw<int32_t>(buffer, index);
    case flagcxUint32:
      return loadRaw<uint32_t>(buffer, index);
    case flagcxInt64:
      return static_cast<long double>(loadRaw<int64_t>(buffer, index));
    case flagcxUint64:
      return static_cast<long double>(loadRaw<uint64_t>(buffer, index));
    case flagcxFloat16:
      return halfBitsToFloat(loadRaw<uint16_t>(buffer, index));
    case flagcxFloat32:
      return loadRaw<float>(buffer, index);
    case flagcxFloat64:
      return loadRaw<double>(buffer, index);
    case flagcxBfloat16:
      return bfloat16BitsToFloat(loadRaw<uint16_t>(buffer, index));
    default:
      return 0.0L;
  }
}

static bool valueMatches(flagcxDataType_t datatype, long double actual,
                         long double expected) {
  const bool integral = datatype <= flagcxUint64;
  if (integral)
    return actual == expected;
  if (std::isnan(actual) || std::isnan(expected))
    return false;
  if (std::isinf(actual) || std::isinf(expected))
    return actual == expected;
  const long double diff = fabsl(actual - expected);
  const long double scale = std::max(1.0L, fabsl(expected));
  long double tolerance = 1e-5L;
  if (datatype == flagcxFloat16)
    tolerance = 2e-2L;
  else if (datatype == flagcxBfloat16)
    tolerance = 1e-1L;
  else if (datatype == flagcxFloat64)
    tolerance = 1e-12L;
  return diff <= tolerance * scale;
}

} // namespace

const char *perfDataTypeName(flagcxDataType_t datatype) {
  switch (datatype) {
    case flagcxInt8:
      return "int8";
    case flagcxUint8:
      return "uint8";
    case flagcxInt32:
      return "int32";
    case flagcxUint32:
      return "uint32";
    case flagcxInt64:
      return "int64";
    case flagcxUint64:
      return "uint64";
    case flagcxFloat16:
      return "float16";
    case flagcxFloat32:
      return "float32";
    case flagcxFloat64:
      return "float64";
    case flagcxBfloat16:
      return "bfloat16";
    default:
      return "unknown";
  }
}

const char *perfRedOpName(flagcxRedOp_t op) {
  switch (op) {
    case flagcxSum:
      return "sum";
    case flagcxProd:
      return "prod";
    case flagcxMax:
      return "max";
    case flagcxMin:
      return "min";
    case flagcxAvg:
      return "avg";
    default:
      return "unknown";
  }
}

void perfInitReductionBuffers(PerfContext &ctx, size_t size, size_t count,
                              bool initializeRecvWithLocalInput) {
  const long double localValue = static_cast<long double>(ctx.proc + 1);
  for (size_t i = 0; i < count; ++i)
    storeValue(ctx.hello, ctx.datatype, i, localValue);
  PERF_CHECK(ctx.devHandle->deviceMemcpy(ctx.sendbuff, ctx.hello, size,
                                         flagcxMemcpyHostToDevice, NULL));

  if (initializeRecvWithLocalInput) {
    memset(ctx.hello, 0, size);
    for (size_t i = 0; i < count; ++i)
      storeValue(ctx.hello, ctx.datatype, i, localValue);
    PERF_CHECK(ctx.devHandle->deviceMemcpy(ctx.recvbuff, ctx.hello, size,
                                           flagcxMemcpyHostToDevice, NULL));
  }
}

long double perfReduceAcrossRanks(flagcxRedOp_t op, int nranks) {
  if (nranks <= 0)
    return 0.0L;
  long double result = static_cast<long double>(1);
  switch (op) {
    case flagcxSum:
    case flagcxAvg:
      result = 0.0L;
      for (int rank = 1; rank <= nranks; ++rank)
        result += static_cast<long double>(rank);
      if (op == flagcxAvg)
        result /= static_cast<long double>(nranks);
      return result;
    case flagcxProd:
      for (int rank = 1; rank <= nranks; ++rank)
        result *= static_cast<long double>(rank);
      return result;
    case flagcxMax:
      return static_cast<long double>(nranks);
    case flagcxMin:
      return 1.0L;
    default:
      return 0.0L;
  }
}

long double perfReduceBinary(flagcxRedOp_t op, long double value) {
  switch (op) {
    case flagcxSum:
      return value + value;
    case flagcxProd:
      return value * value;
    case flagcxMax:
    case flagcxMin:
    case flagcxAvg:
      return value;
    default:
      return 0.0L;
  }
}

bool perfCheckUniformReduction(PerfContext &ctx, size_t count,
                               long double expected, const char *label) {
  uint64_t expectedStorage[2] = {0, 0};
  storeValue(expectedStorage, ctx.datatype, 0, expected);
  const long double normalizedExpected =
      loadValue(expectedStorage, ctx.datatype, 0);
  const size_t size = count * ctx.typeSize;
  if (size != 0) {
    PERF_CHECK(ctx.devHandle->deviceMemcpy(ctx.hello, ctx.recvbuff, size,
                                           flagcxMemcpyDeviceToHost, NULL));
    PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));
  }
  for (size_t i = 0; i < count; ++i) {
    const long double actual = loadValue(ctx.hello, ctx.datatype, i);
    if (!valueMatches(ctx.datatype, actual, normalizedExpected)) {
      if (ctx.proc == 0 && ctx.color == 0) {
        fprintf(stderr,
                "%s failed (%s/%s) at element %zu: expected %.12Lg, got "
                "%.12Lg\n",
                label, perfDataTypeName(ctx.datatype), perfRedOpName(ctx.redOp),
                i, normalizedExpected, actual);
      }
      ctx.accuracyFailed = true;
      return false;
    }
  }
  return true;
}

bool perfCheckLocalReduction(PerfContext &ctx, size_t count,
                             const char *label) {
  const size_t size = count * ctx.typeSize;
  if (size != 0) {
    PERF_CHECK(ctx.devHandle->deviceMemcpy(ctx.hello, ctx.recvbuff, size,
                                           flagcxMemcpyDeviceToHost, NULL));
    PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));
  }
  const size_t ranks = static_cast<size_t>(ctx.totalProcs);
  const size_t rank = static_cast<size_t>(ctx.proc);
  const size_t base = count / ranks;
  const size_t remainder = count % ranks;
  const size_t begin = rank * base + std::min(rank, remainder);
  const size_t end = begin + base + (rank < remainder ? 1 : 0);
  for (size_t i = 0; i < count; ++i) {
    const long double local = static_cast<long double>(ctx.proc + 1);
    const long double expected =
        (i >= begin && i < end) ? perfReduceBinary(ctx.redOp, local) : local;
    uint64_t expectedStorage[2] = {0, 0};
    storeValue(expectedStorage, ctx.datatype, 0, expected);
    const long double normalizedExpected =
        loadValue(expectedStorage, ctx.datatype, 0);
    const long double actual = loadValue(ctx.hello, ctx.datatype, i);
    if (!valueMatches(ctx.datatype, actual, normalizedExpected)) {
      if (ctx.proc == 0 && ctx.color == 0) {
        fprintf(stderr,
                "%s failed (%s/%s) at element %zu: expected %.12Lg, got "
                "%.12Lg\n",
                label, perfDataTypeName(ctx.datatype), perfRedOpName(ctx.redOp),
                i, normalizedExpected, actual);
      }
      ctx.accuracyFailed = true;
      return false;
    }
  }
  return true;
}

bool perfCheckRingGather(PerfContext &ctx, size_t count, const char *label) {
  const size_t size = count * ctx.typeSize;
  if (size != 0) {
    PERF_CHECK(ctx.devHandle->deviceMemcpy(ctx.hello, ctx.recvbuff, size,
                                           flagcxMemcpyDeviceToHost, NULL));
    PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));
  }
  const size_t ranks = static_cast<size_t>(ctx.totalProcs);
  const size_t baseCount = count / ranks;
  const size_t extraRanks = count % ranks;
  const size_t extraElements = extraRanks * (baseCount + 1);
  for (size_t i = 0; i < count; ++i) {
    const size_t source = i < extraElements
                              ? i / (baseCount + 1)
                              : extraRanks + (i - extraElements) / baseCount;
    const long double expected = static_cast<long double>(source + 1);
    const long double actual = loadValue(ctx.hello, ctx.datatype, i);
    if (!valueMatches(ctx.datatype, actual, expected)) {
      if (ctx.proc == 0 && ctx.color == 0) {
        fprintf(stderr,
                "%s failed (%s) at element %zu: expected %.12Lg, got "
                "%.12Lg\n",
                label, perfDataTypeName(ctx.datatype), i, expected, actual);
      }
      ctx.accuracyFailed = true;
      return false;
    }
  }
  return true;
}

void perfPrintBuffer(const PerfContext &ctx, size_t count, const char *label) {
  if (!ctx.printBuffer || ctx.proc != 0 || ctx.color != 0)
    return;
  const size_t size = count * ctx.typeSize;
  if (size != 0) {
    PERF_CHECK(ctx.devHandle->deviceMemcpy(ctx.hello, ctx.recvbuff, size,
                                           flagcxMemcpyDeviceToHost, NULL));
    PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));
  }
  printf("rank %d %s (%s/%s) = ", ctx.proc, label,
         perfDataTypeName(ctx.datatype), perfRedOpName(ctx.redOp));
  for (size_t i = 0; i < std::min<size_t>(count, 10); ++i)
    printf("%.6Lf ", loadValue(ctx.hello, ctx.datatype, i));
  printf("\n");
}

void perfSetup(PerfContext &ctx, int argc, char **argv, PerfBufSizeFn bufSizeFn,
               const char *benchmark) {
  preparePerfCI(argc, argv, benchmark);
  // Parse arguments
  ctx.args = new parser(argc, argv);
  ctx.minBytes = ctx.args->getMinBytes();
  ctx.maxBytes = ctx.args->getMaxBytes();
  ctx.stepFactor = ctx.args->getStepFactor();
  ctx.numWarmupIters = ctx.args->getWarmupIters();
  ctx.numIters = ctx.args->getTestIters();
  ctx.printBuffer = ctx.args->isPrintBuffer();
  ctx.root = ctx.args->getRootRank();
  ctx.splitMask = ctx.args->getSplitMask();
  ctx.localRegister = ctx.args->getLocalRegister();
  ctx.verifyData = ctx.args->isVerificationEnabled();
  ctx.datatype = ctx.args->getDataType();
  ctx.redOp = ctx.args->getRedOp();
  ctx.typeSize = getFlagcxDataTypeSize(ctx.datatype);
  if (ctx.typeSize == 0)
    perfAbort("invalid datatype size", __FILE__, __LINE__);
  ctx.accuracyFailed = false;

  // Initialize FlagCX device handle
  PERF_CHECK(flagcxDeviceHandleInit(&ctx.devHandle));

  // Initialize MPI environment
  ctx.color = 0;
  ctx.worldSize = 1;
  ctx.worldRank = 0;
  ctx.totalProcs = 1;
  ctx.proc = 0;
  initMpiEnv(argc, argv, ctx.worldRank, ctx.worldSize, ctx.proc, ctx.totalProcs,
             ctx.color, ctx.splitComm, ctx.splitMask);

  // Adjust root for totalProcs
  if (ctx.root >= 0)
    ctx.root = ctx.root % ctx.totalProcs;

  // GPU setup
  int nGpu;
  PERF_CHECK(ctx.devHandle->getDeviceCount(&nGpu));
  if (nGpu <= 0)
    perfAbort("no accelerator devices are visible", __FILE__, __LINE__);
  PERF_CHECK(ctx.devHandle->setDevice(ctx.worldRank % nGpu));

  // Create and broadcast uniqueId
  flagcxUniqueId uniqueId;
  if (ctx.proc == 0)
    PERF_CHECK(flagcxGetUniqueId(&uniqueId));
  MPI_Bcast((void *)&uniqueId, sizeof(flagcxUniqueId), MPI_BYTE, 0,
            ctx.splitComm);
  MPI_Barrier(MPI_COMM_WORLD);

  perfStage(ctx, "init", 0);
  // Initialize communicator
  PERF_CHECK(
      flagcxCommInitRank(&ctx.comm, ctx.totalProcs, &uniqueId, ctx.proc));
  checkPerfSetup(ctx, nGpu);
  if (const char *expected = getenv("FLAGCX_CI_EXPECT_RUNNER_MODE")) {
    const bool matches = (strcmp(expected, "HYBRID") == 0 &&
                          ctx.comm->commType == flagcxCommunicatorHybrid) ||
                         (strcmp(expected, "HOMO") == 0 &&
                          ctx.comm->commType == flagcxCommunicatorHomo);
    if (!matches)
      perfAbort("unexpected communicator mode", __FILE__, __LINE__);
  }
  if (getenv("FLAGCX_CI_EXPECT_UNIRUNNER_KERNEL") != nullptr) {
    const char *selectedRunner = getenv("FLAGCX_USE_HETERO_COMM");
    if (selectedRunner == nullptr || strcmp(selectedRunner, "1") != 0 ||
        !ctx.comm->uniRunnerKernelSupported)
      perfAbort("UniRunner device execution is unavailable", __FILE__,
                __LINE__);
  }
  if (getenv("FLAGCX_CI_EXPECT_STREAM_VALUE") != nullptr &&
      !ctx.comm->streamValueSupported)
    perfAbort("stream value operations are unavailable", __FILE__, __LINE__);
  if (getenv("FLAGCX_CI_EXPECT_LOCAL_P2P") != nullptr) {
    if (ctx.comm->heteroComm == nullptr ||
        ctx.comm->heteroComm->peerInfo == nullptr ||
        getenv("FLAGCX_P2P_DISABLE") == nullptr ||
        strcmp(getenv("FLAGCX_P2P_DISABLE"), "0") != 0)
      perfAbort("local P2P route was not requested", __FILE__, __LINE__);
    for (int peer = 0; peer < ctx.totalProcs; ++peer) {
      if (ctx.comm->heteroComm->peerInfo[peer].hostHash !=
          ctx.comm->heteroComm->peerInfo[ctx.proc].hostHash)
        perfAbort("a peer is outside the local P2P node", __FILE__, __LINE__);
    }
  }

  // Create stream
  PERF_CHECK(ctx.devHandle->streamCreate(&ctx.stream));

  // maxBytes is a byte capacity. The loops derive element counts from the
  // active datatype, so count * typeSize never exceeds this capacity.
  // Call bufSizeFn after MPI init, when totalProcs is known.
  size_t sBufSize = ctx.maxBytes;
  size_t rBufSize = ctx.maxBytes;
  if (bufSizeFn) {
    bufSizeFn(ctx, sBufSize, rBufSize);
  }
  size_t hBufSize = ctx.maxBytes; // host buffer always maxBytes

  // Allocate buffers
  ctx.sendbuff = nullptr;
  ctx.recvbuff = nullptr;
  ctx.sendHandle = nullptr;
  ctx.recvHandle = nullptr;

  if (ctx.localRegister) {
    PERF_CHECK(flagcxMemAlloc(&ctx.sendbuff, sBufSize));
    PERF_CHECK(flagcxMemAlloc(&ctx.recvbuff, rBufSize));
    PERF_CHECK(
        flagcxCommRegister(ctx.comm, ctx.sendbuff, sBufSize, &ctx.sendHandle));
    PERF_CHECK(
        flagcxCommRegister(ctx.comm, ctx.recvbuff, rBufSize, &ctx.recvHandle));
  } else {
    PERF_CHECK(ctx.devHandle->deviceMalloc(&ctx.sendbuff, sBufSize,
                                           flagcxMemDevice, NULL));
    PERF_CHECK(ctx.devHandle->deviceMalloc(&ctx.recvbuff, rBufSize,
                                           flagcxMemDevice, NULL));
  }
  ctx.hello = malloc(hBufSize);
  if (ctx.hello == nullptr)
    perfAbort("failed to allocate host staging buffer", __FILE__, __LINE__);
  memset(ctx.hello, 0, hBufSize);

  ctx.userData = nullptr;
}

void perfTeardown(PerfContext &ctx) {
  perfStage(ctx, "teardown", 0);
  if (report && fclose(report))
    perfAbort("failed closing rank report", __FILE__, __LINE__);
  report = nullptr;
  if (ctx.localRegister) {
    PERF_CHECK(flagcxCommDeregister(ctx.comm, ctx.sendHandle));
    PERF_CHECK(flagcxCommDeregister(ctx.comm, ctx.recvHandle));
    PERF_CHECK(flagcxMemFree(ctx.sendbuff));
    PERF_CHECK(flagcxMemFree(ctx.recvbuff));
  } else {
    PERF_CHECK(ctx.devHandle->deviceFree(ctx.sendbuff, flagcxMemDevice, NULL));
    PERF_CHECK(ctx.devHandle->deviceFree(ctx.recvbuff, flagcxMemDevice, NULL));
  }
  free(ctx.hello);
  PERF_CHECK(ctx.devHandle->streamDestroy(ctx.stream));
  // Keep ranks in lockstep; a successful rank must not poll a freed Comm.
  bool commDestroyed = false;
  const double destroyDeadline = MPI_Wtime() + 30.0;
  while (true) {
    flagcxResult_t localResult =
        commDestroyed ? flagcxSuccess : flagcxCommDestroy(ctx.comm);
    if (localResult == flagcxSuccess)
      commDestroyed = true;
    if (localResult == flagcxInProgress && MPI_Wtime() >= destroyDeadline)
      localResult = flagcxSystemError;

    int localStatus[2] = {localResult != flagcxSuccess &&
                                  localResult != flagcxInProgress
                              ? static_cast<int>(localResult)
                              : 0,
                          localResult == flagcxInProgress};
    int commonStatus[2] = {};
    if (MPI_Allreduce(localStatus, commonStatus, 2, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD) != MPI_SUCCESS)
      perfAbort("MPI_Allreduce failed during communicator destroy", __FILE__,
                __LINE__);
    if (commonStatus[0] != 0)
      perfCheck(static_cast<flagcxResult_t>(commonStatus[0]),
                "flagcxCommDestroy", __FILE__, __LINE__);
    if (commonStatus[1] == 0)
      break;
    std::this_thread::yield();
  }
  PERF_CHECK(flagcxDeviceHandleFree(ctx.devHandle));
  delete ctx.args;

  MPI_Finalize();
}

void perfWarmup(PerfContext &ctx, PerfCollFn fn) {
  const size_t elementSize = ctx.typeSize;
  // Warmup for large size
  perfStage(ctx, "warmup-large", ctx.maxBytes);
  size_t largeCount = ctx.maxBytes / elementSize;
  for (int i = 0; i < ctx.numWarmupIters; i++) {
    fn(ctx, largeCount);
  }
  PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));

  // Warmup for small size
  perfStage(ctx, "warmup-small", ctx.minBytes);
  size_t smallCount = ctx.minBytes / elementSize;
  for (int i = 0; i < ctx.numWarmupIters; i++) {
    fn(ctx, smallCount);
  }
  PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));
}

template <typename Fn>
static void perfForEachCase(PerfContext &ctx, bool iterateOps, Fn runCase) {
  static const flagcxDataType_t types[] = {
      flagcxInt8,    flagcxUint8,   flagcxInt32,   flagcxUint32,
      flagcxInt64,   flagcxUint64,  flagcxFloat16, flagcxFloat32,
      flagcxFloat64, flagcxBfloat16};
  // Keep the historical "all" sweep limited to the four broadly supported
  // reduction operations. An explicit -o avg still runs avg.
  static const flagcxRedOp_t ops[] = {flagcxSum, flagcxProd, flagcxMax,
                                      flagcxMin};
  const flagcxDataType_t selectedType = ctx.datatype;
  const flagcxRedOp_t selectedOp = ctx.redOp;
  const size_t typeCount =
      ctx.args->allDataTypes() ? sizeof(types) / sizeof(types[0]) : 1;
  const size_t opCount =
      iterateOps && ctx.args->allRedOps() ? sizeof(ops) / sizeof(ops[0]) : 1;
  for (size_t ti = 0; ti < typeCount; ++ti) {
    ctx.datatype = ctx.args->allDataTypes() ? types[ti] : selectedType;
    ctx.typeSize = getFlagcxDataTypeSize(ctx.datatype);
    if (ctx.typeSize == 0)
      perfAbort("invalid datatype size", __FILE__, __LINE__);
    for (size_t oi = 0; oi < opCount; ++oi) {
      ctx.redOp = iterateOps && ctx.args->allRedOps() ? ops[oi] : selectedOp;
      if (ctx.proc == 0 && ctx.color == 0)
        printf("#\n# datatype: %s, op: %s\n#\n", perfDataTypeName(ctx.datatype),
               perfRedOpName(ctx.redOp));
      runCase();
    }
  }
  ctx.datatype = selectedType;
  ctx.redOp = selectedOp;
  ctx.typeSize = getFlagcxDataTypeSize(ctx.datatype);
}

void perfBenchmarkLoop(PerfContext &ctx, PerfCollFn collFn,
                       PerfBwFactorFn bwFactorFn, PerfDataInitFn dataInitFn,
                       PerfPostIterFn postIterFn, bool iterateOps) {
  if (ctx.stepFactor <= 1) {
    perfAbort("stepFactor must be greater than 1", __FILE__, __LINE__);
  }
  perfForEachCase(ctx, iterateOps, [&]() {
    const size_t elementSize = ctx.typeSize;
    for (size_t size = ctx.minBytes; size <= ctx.maxBytes;
         size *= ctx.stepFactor) {
      size_t count = size / elementSize;
      size_t actualSize = count * elementSize;

      // Optional data initialization
      if (dataInitFn) {
        dataInitFn(ctx, actualSize, count);
      }

      // Rank zero flushes the stage log before all ranks start timing.
      perfStage(ctx, "measure", actualSize);
      MPI_Barrier(MPI_COMM_WORLD);
      ctx.tim.reset();
      for (int i = 0; i < ctx.numIters; i++) {
        collFn(ctx, count);
      }
      PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));

      // Compute average elapsed time across all ranks
      double elapsedTime = ctx.tim.elapsed() / ctx.numIters;
      MPI_Allreduce(MPI_IN_PLACE, (void *)&elapsedTime, 1, MPI_DOUBLE, MPI_SUM,
                    MPI_COMM_WORLD);
      elapsedTime /= ctx.worldSize;

      // Bandwidth calculation
      double baseBw = (double)(actualSize) / 1.0E9 / elapsedTime;
      double algBw = baseBw;
      double factor = bwFactorFn ? bwFactorFn(ctx.totalProcs) : 1.0;
      double busBw = baseBw * factor;

      if (ctx.proc == 0 && ctx.color == 0) {
        printf("Comm size: %zu bytes; Elapsed time: %lf sec; Algo bandwidth: "
               "%lf GB/s; Bus bandwidth: %lf GB/s\n",
               actualSize, elapsedTime, algBw, busBw);
      }

      MPI_Barrier(MPI_COMM_WORLD);

      // Optional post-iteration callback
      perfStage(ctx, "verify", actualSize);
      if (ctx.verifyData && postIterFn) {
        postIterFn(ctx, actualSize, count);
      }
      writePerfSample(ctx, actualSize, -1, elapsedTime, algBw, busBw,
                      ctx.verifyData && postIterFn);
    }
  });
}

void perfRootBenchmarkLoop(PerfContext &ctx, PerfRootCollFn collFn,
                           PerfBwFactorFn bwFactorFn,
                           PerfRootDataInitFn dataInitFn,
                           PerfRootPostIterFn postIterFn, bool iterateOps) {
  if (ctx.stepFactor <= 1) {
    perfAbort("stepFactor must be greater than 1", __FILE__, __LINE__);
  }
  perfForEachCase(ctx, iterateOps, [&]() {
    const size_t elementSize = ctx.typeSize;
    for (size_t size = ctx.minBytes; size <= ctx.maxBytes;
         size *= ctx.stepFactor) {
      const size_t reportedSize = (size / elementSize) * elementSize;
      int beginRoot, endRoot;
      double sumAlgBw = 0;
      double sumBusBw = 0;
      double sumTime = 0;
      int testCount = 0;

      if (ctx.root != -1) {
        beginRoot = endRoot = ctx.root;
      } else {
        beginRoot = 0;
        endRoot = ctx.totalProcs - 1;
      }

      for (int r = beginRoot; r <= endRoot; r++) {
        size_t count = size / elementSize;
        size_t actualSize = count * elementSize;

        if (dataInitFn) {
          dataInitFn(ctx, actualSize, count, r);
        }

        perfStage(ctx, "measure", actualSize);
        MPI_Barrier(MPI_COMM_WORLD);
        ctx.tim.reset();
        for (int i = 0; i < ctx.numIters; i++) {
          collFn(ctx, count, r);
        }
        PERF_CHECK(ctx.devHandle->streamSynchronize(ctx.stream));

        MPI_Barrier(MPI_COMM_WORLD);

        double elapsedTime = ctx.tim.elapsed() / ctx.numIters;
        MPI_Allreduce(MPI_IN_PLACE, (void *)&elapsedTime, 1, MPI_DOUBLE,
                      MPI_SUM, MPI_COMM_WORLD);
        elapsedTime /= ctx.worldSize;

        double baseBw = (double)(actualSize) / 1.0E9 / elapsedTime;
        double algBw = baseBw;
        double factor = bwFactorFn ? bwFactorFn(ctx.totalProcs) : 1.0;
        double busBw = baseBw * factor;
        sumAlgBw += algBw;
        sumBusBw += busBw;
        sumTime += elapsedTime;
        testCount++;

        perfStage(ctx, "verify", actualSize);
        if (ctx.verifyData && postIterFn) {
          postIterFn(ctx, actualSize, count, r);
        }
        writePerfSample(ctx, actualSize, r, elapsedTime, algBw, busBw,
                        ctx.verifyData && postIterFn);
      }

      if (ctx.proc == 0 && ctx.color == 0) {
        double algBw = sumAlgBw / testCount;
        double busBw = sumBusBw / testCount;
        double elapsedTime = sumTime / testCount;
        printf("Comm size: %zu bytes; Elapsed time: %lf sec; Algo bandwidth: "
               "%lf GB/s; Bus bandwidth: %lf GB/s\n",
               reportedSize, elapsedTime, algBw, busBw);
      }
    }
  });
}
