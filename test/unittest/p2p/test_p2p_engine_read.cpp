// Unit tests for the FlagCX P2P engine one-sided READ path.
// These mirror the UCCL test flow: remote metadata exchange, connect/accept,
// remote descriptor handoff, initiator-side read, and async completion polling.
//
// The data-plane coverage includes GPU and host registrations. GPU
// tests use pinned host staging buffers to initialize device data and verify
// the final contents after the read completes.

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iomanip>
#include <memory>
#include <sched.h>
#include <string>
#include <strings.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include <gtest/gtest.h>

#include "adaptor.h"
#include "flagcx.h"
#include "flagcx_net_adaptor.h"
#include "flagcx_p2p.h"
#ifdef USE_ACCL_BAREX
#include "barex_runtime.h"
#endif

extern struct flagcxNetAdaptor flagcxNetIb;

namespace {

bool gpuReadVisibilityUnavailable() {
#ifdef USE_ACCL_BAREX
  const char *transport = std::getenv("FLAGCX_P2P_TRANSPORT");
  if (transport != nullptr && (strcasecmp(transport, "accl") == 0 ||
                               strcasecmp(transport, "barex") == 0))
    return true;
#endif
  const uint32_t requirements = flagcxResolveGdrFlushRequirements(
      deviceAdaptor == nullptr ? FLAGCX_GDR_FLUSH_NONE
                               : deviceAdaptor->gdrFlushRequirements);
  return (requirements & FLAGCX_GDR_READ_REQUIRES_FLUSH) != 0 &&
         ((flagcxNetIb.gdrFlushCaps & FLAGCX_NET_GDR_FLUSH_READ) == 0 ||
          flagcxNetIb.iflush == nullptr);
}

bool usesCannAdaptor() {
  return deviceAdaptor != nullptr &&
         std::strcmp(deviceAdaptor->name, "CANN") == 0;
}

struct ParsedEngineMetadata {
  std::string ip;
  int rdmaPort = -1;
  int remoteGpuIdx = -1;
  int notifPort = -1;
};

struct AcceptResult {
  FlagcxP2pConn *conn = nullptr;
  std::string remoteIp;
  int remoteGpuIdx = -1;
};

class ScopedAllocation {
public:
  ScopedAllocation() = default;

  ~ScopedAllocation() { reset(); }

  ScopedAllocation(const ScopedAllocation &) = delete;
  ScopedAllocation &operator=(const ScopedAllocation &) = delete;

  void allocPageAlignedHost(size_t bytes) {
    reset();
    const long pageSize = sysconf(_SC_PAGESIZE);
    ASSERT_GT(pageSize, 0);
    ASSERT_EQ(posix_memalign(&ptr, static_cast<size_t>(pageSize), bytes), 0);
    allocKind = AllocKind::PageAlignedHost;
  }

  flagcxResult_t allocDevice(flagcxDeviceHandle_t devHandleArg, size_t sizeArg,
                             flagcxMemType_t memTypeArg,
                             flagcxStream_t streamArg) {
    const int savedDeviceIdx = deviceIdx;
    reset();
    devHandle = devHandleArg;
    deviceIdx = savedDeviceIdx;
    memType = memTypeArg;
    stream = streamArg;
    allocKind = AllocKind::DeviceMalloc;
    return devHandle->deviceMalloc(&ptr, sizeArg, memTypeArg, streamArg);
  }

  flagcxResult_t allocFlagcxMem(size_t sizeArg) {
    flagcxDeviceHandle_t savedDevHandle = devHandle;
    const int savedDeviceIdx = deviceIdx;
    flagcxStream_t savedStream = stream;
    const flagcxMemType_t savedMemType = memType;
    reset();
    devHandle = savedDevHandle;
    deviceIdx = savedDeviceIdx;
    stream = savedStream;
    memType = savedMemType;
    allocKind = AllocKind::FlagcxMemAlloc;
    if (devHandle != nullptr && deviceIdx >= 0) {
      const flagcxResult_t setRes = devHandle->setDevice(deviceIdx);
      if (setRes != flagcxSuccess) {
        allocKind = AllocKind::None;
        return setRes;
      }
    }
    return flagcxMemAlloc(&ptr, sizeArg);
  }

  void configure(flagcxDeviceHandle_t devHandleArg, int deviceIdxArg,
                 flagcxStream_t streamArg, flagcxMemType_t memTypeArg) {
    devHandle = devHandleArg;
    deviceIdx = deviceIdxArg;
    stream = streamArg;
    memType = memTypeArg;
  }

  void *get() const { return ptr; }

  template <typename T>
  T *as() const {
    return static_cast<T *>(ptr);
  }

  void reset() {
    if (ptr == nullptr) {
      allocKind = AllocKind::None;
      devHandle = nullptr;
      deviceIdx = -1;
      stream = nullptr;
      memType = flagcxMemDevice;
      return;
    }

    if (devHandle != nullptr && deviceIdx >= 0) {
      devHandle->setDevice(deviceIdx);
    }

    if (allocKind == AllocKind::PageAlignedHost) {
      std::free(ptr);
    } else if (allocKind == AllocKind::FlagcxMemAlloc) {
      flagcxMemFree(ptr);
    } else if (allocKind == AllocKind::DeviceMalloc && devHandle != nullptr) {
      devHandle->deviceFree(ptr, memType, stream);
    }

    ptr = nullptr;
    allocKind = AllocKind::None;
    devHandle = nullptr;
    deviceIdx = -1;
    stream = nullptr;
    memType = flagcxMemDevice;
  }

private:
  enum class AllocKind {
    None,
    PageAlignedHost,
    DeviceMalloc,
    FlagcxMemAlloc,
  };

  void *ptr = nullptr;
  AllocKind allocKind = AllocKind::None;
  flagcxDeviceHandle_t devHandle = nullptr;
  int deviceIdx = -1;
  flagcxStream_t stream = nullptr;
  flagcxMemType_t memType = flagcxMemDevice;
};

class ScopedMr {
public:
  ScopedMr() = default;

  ~ScopedMr() { reset(); }

  ScopedMr(const ScopedMr &) = delete;
  ScopedMr &operator=(const ScopedMr &) = delete;

  void set(FlagcxP2pEngine *engineArg, FlagcxP2pMr mrArg) {
    reset();
    engine = engineArg;
    mr = mrArg;
    active = true;
  }

  void reset() {
    if (active && engine != nullptr) {
      flagcxP2pEngineMrDestroy(engine, mr);
    }
    engine = nullptr;
    mr = 0;
    active = false;
  }

private:
  FlagcxP2pEngine *engine = nullptr;
  FlagcxP2pMr mr = 0;
  bool active = false;
};

bool parseEngineMetadata(const char *metadata, ParsedEngineMetadata *out) {
  if (metadata == nullptr || out == nullptr) {
    return false;
  }

  const std::string text(metadata);
  const size_t firstSep = text.find('?');
  const size_t secondSep = firstSep == std::string::npos
                               ? std::string::npos
                               : text.find('?', firstSep + 1);
  if (firstSep == std::string::npos || secondSep == std::string::npos) {
    return false;
  }

  const std::string endpoint = text.substr(0, firstSep);
  const std::string gpuPart =
      text.substr(firstSep + 1, secondSep - firstSep - 1);
  const std::string notifPart = text.substr(secondSep + 1);

  try {
    if (!endpoint.empty() && endpoint.front() == '[') {
      const size_t closeBracket = endpoint.find(']');
      if (closeBracket == std::string::npos ||
          closeBracket + 1 >= endpoint.size() ||
          endpoint[closeBracket + 1] != ':') {
        return false;
      }
      out->ip = endpoint.substr(1, closeBracket - 1);
      out->rdmaPort = std::stoi(endpoint.substr(closeBracket + 2));
    } else {
      const size_t colon = endpoint.rfind(':');
      if (colon == std::string::npos) {
        return false;
      }
      out->ip = endpoint.substr(0, colon);
      out->rdmaPort = std::stoi(endpoint.substr(colon + 1));
    }
    out->remoteGpuIdx = std::stoi(gpuPart);
    out->notifPort = std::stoi(notifPart);
  } catch (...) {
    return false;
  }

  return !out->ip.empty() && out->rdmaPort >= 0;
}

bool pollTransferDone(FlagcxP2pConn *conn, uint64_t transferId,
                      std::chrono::milliseconds timeout) {
  if (transferId == 0) {
    return true;
  }

  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    int done = 0;
    const int result = flagcxP2pEngineTest(conn, transferId, &done);
    if (result != flagcxSuccess) {
      ADD_FAILURE() << "P2P Engine transfer failed: " << result;
      return false;
    }
    if (done)
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  int done = 0;
  const int result = flagcxP2pEngineTest(conn, transferId, &done);
  if (result != flagcxSuccess)
    ADD_FAILURE() << "P2P Engine transfer failed: " << result;
  return result == flagcxSuccess && done;
}

class FlagcxP2pEngineReadTest : public ::testing::Test {
protected:
  static constexpr int kClientGpuIdx = 0;
  static constexpr int kServerGpuIdx = 1;

  void SetUp() override {
    if (!hasEngineDevices()) {
      GTEST_SKIP() << "No selected transport devices available, skipping P2P "
                      "read tests";
    }

    ASSERT_EQ(flagcxDeviceHandleInit(&devHandle), flagcxSuccess);
    ASSERT_NE(devHandle, nullptr);

    int numDevices = 0;
    flagcxResult_t countRes = devHandle->getDeviceCount(&numDevices);
    if (countRes != flagcxSuccess) {
      flagcxDeviceHandleFree(devHandle);
      devHandle = nullptr;
      GTEST_SKIP() << "GPU device enumeration failed, skipping P2P read tests";
    }
    if (numDevices <= kServerGpuIdx) {
      flagcxDeviceHandleFree(devHandle);
      devHandle = nullptr;
      GTEST_SKIP() << "At least 2 GPU devices are required";
    }

    ASSERT_EQ(devHandle->setDevice(kServerGpuIdx), flagcxSuccess);
    ASSERT_EQ(devHandle->streamCreate(&serverStream), flagcxSuccess);
    serverEngine = flagcxP2pEngineCreate();
    ASSERT_EQ(devHandle->setDevice(kClientGpuIdx), flagcxSuccess);
    ASSERT_EQ(devHandle->streamCreate(&clientStream), flagcxSuccess);
    clientEngine = flagcxP2pEngineCreate();
    if (serverEngine == nullptr || clientEngine == nullptr ||
        serverStream == nullptr || clientStream == nullptr) {
      if (serverEngine != nullptr) {
        flagcxP2pEngineDestroy(serverEngine);
        serverEngine = nullptr;
      }
      if (clientEngine != nullptr) {
        flagcxP2pEngineDestroy(clientEngine);
        clientEngine = nullptr;
      }
      if (serverStream != nullptr) {
        devHandle->setDevice(kServerGpuIdx);
        devHandle->streamDestroy(serverStream);
        serverStream = nullptr;
      }
      if (clientStream != nullptr) {
        devHandle->setDevice(kClientGpuIdx);
        devHandle->streamDestroy(clientStream);
        clientStream = nullptr;
      }
      flagcxDeviceHandleFree(devHandle);
      devHandle = nullptr;
      GTEST_SKIP()
          << "Unable to create FlagCX P2P engines; selected transport has no "
             "usable device";
    }
  }

  void TearDown() override {
    if (serverConn != nullptr) {
      flagcxP2pEngineConnDestroy(serverConn);
      serverConn = nullptr;
    }
    if (clientConn != nullptr) {
      flagcxP2pEngineConnDestroy(clientConn);
      clientConn = nullptr;
    }
    if (serverEngine != nullptr) {
      flagcxP2pEngineDestroy(serverEngine);
      serverEngine = nullptr;
    }
    if (clientEngine != nullptr) {
      flagcxP2pEngineDestroy(clientEngine);
      clientEngine = nullptr;
    }
    if (serverStream != nullptr && devHandle != nullptr) {
      devHandle->setDevice(kServerGpuIdx);
      devHandle->streamDestroy(serverStream);
      serverStream = nullptr;
    }
    if (clientStream != nullptr && devHandle != nullptr) {
      devHandle->setDevice(kClientGpuIdx);
      devHandle->streamDestroy(clientStream);
      clientStream = nullptr;
    }
    if (devHandle != nullptr) {
      flagcxDeviceHandleFree(devHandle);
      devHandle = nullptr;
    }
  }

  void connectViaClientMetadata(bool sameProcess = false) {
    ASSERT_NE(serverEngine, nullptr);
    ASSERT_NE(clientEngine, nullptr);

    char *metadataRaw = nullptr;
    ASSERT_EQ(flagcxP2pEngineGetMetadata(clientEngine, &metadataRaw), 0);
    ASSERT_NE(metadataRaw, nullptr);
    std::unique_ptr<char[]> metadata(metadataRaw);

    ParsedEngineMetadata parsed;
    ASSERT_TRUE(parseEngineMetadata(metadata.get(), &parsed))
        << "metadata=" << metadata.get();

    auto acceptFuture = std::async(std::launch::async, [this]() {
      char ipBuf[256] = {};
      int remoteGpuIdx = -1;
      AcceptResult result;
      result.conn = flagcxP2pEngineAccept(clientEngine, ipBuf, sizeof(ipBuf),
                                          &remoteGpuIdx);
      result.remoteIp = ipBuf;
      result.remoteGpuIdx = remoteGpuIdx;
      return result;
    });

    serverConn = flagcxP2pEngineConnect(serverEngine, parsed.ip.c_str(),
                                        parsed.remoteGpuIdx, parsed.rdmaPort,
                                        sameProcess);
    ASSERT_NE(serverConn, nullptr);

    ASSERT_EQ(acceptFuture.wait_for(std::chrono::seconds(10)),
              std::future_status::ready)
        << "flagcxP2pEngineAccept timed out";
    AcceptResult accepted = acceptFuture.get();
    clientConn = accepted.conn;
    ASSERT_NE(clientConn, nullptr);
    EXPECT_FALSE(accepted.remoteIp.empty());
    EXPECT_GE(accepted.remoteGpuIdx, 0);
  }

  void allocGpuBuffer(ScopedAllocation *buffer, size_t bytes) {
    allocGpuBufferOnDevice(buffer, bytes, kClientGpuIdx, clientStream);
  }

  void allocGpuBufferOnDevice(ScopedAllocation *buffer, size_t bytes,
                              int deviceIdx, flagcxStream_t stream) {
    ASSERT_NE(buffer, nullptr);
    ASSERT_NE(devHandle, nullptr);
    buffer->configure(devHandle, deviceIdx, stream, flagcxMemDevice);
    ASSERT_EQ(buffer->allocFlagcxMem(bytes), flagcxSuccess);
    ASSERT_NE(buffer->get(), nullptr);
  }

  void allocHostBuffer(ScopedAllocation *buffer, size_t bytes, int deviceIdx,
                       flagcxStream_t stream) {
    ASSERT_NE(buffer, nullptr);
    ASSERT_NE(devHandle, nullptr);
    ASSERT_EQ(devHandle->setDevice(deviceIdx), flagcxSuccess);
    buffer->configure(devHandle, deviceIdx, stream, flagcxMemHost);
    ASSERT_EQ(buffer->allocDevice(devHandle, bytes, flagcxMemHost, stream),
              flagcxSuccess);
    ASSERT_NE(buffer->get(), nullptr);
  }

  void allocHostMrBuffer(ScopedAllocation *buffer, size_t bytes, int deviceIdx,
                         flagcxStream_t stream) {
    // Ascend CI's mlx5 rejects aclrtMallocHost pages. Let the HCA register
    // ordinary host pages while keeping CANN staging buffers pinned.
    if (usesCannAdaptor())
      buffer->allocPageAlignedHost(bytes);
    else
      allocHostBuffer(buffer, bytes, deviceIdx, stream);
  }

  void copyHostToDevice(int deviceIdx, flagcxStream_t stream, void *devicePtr,
                        void *hostPtr, size_t bytes) {
    ASSERT_NE(devHandle, nullptr);
    ASSERT_EQ(devHandle->setDevice(deviceIdx), flagcxSuccess);
    ASSERT_EQ(devHandle->deviceMemcpy(devicePtr, hostPtr, bytes,
                                      flagcxMemcpyHostToDevice, stream),
              flagcxSuccess);
    ASSERT_EQ(devHandle->streamSynchronize(stream), flagcxSuccess);
  }

  void copyDeviceToHost(int deviceIdx, flagcxStream_t stream, void *hostPtr,
                        void *devicePtr, size_t bytes) {
    ASSERT_NE(devHandle, nullptr);
    ASSERT_EQ(devHandle->setDevice(deviceIdx), flagcxSuccess);
    ASSERT_EQ(devHandle->deviceMemcpy(hostPtr, devicePtr, bytes,
                                      flagcxMemcpyDeviceToHost, stream),
              flagcxSuccess);
    ASSERT_EQ(devHandle->streamSynchronize(stream), flagcxSuccess);
  }

  flagcxDeviceHandle_t devHandle = nullptr;
  flagcxComm_t comm = nullptr;
  flagcxStream_t clientStream = nullptr;
  flagcxStream_t serverStream = nullptr;
  FlagcxP2pEngine *serverEngine = nullptr;
  FlagcxP2pEngine *clientEngine = nullptr;
  FlagcxP2pConn *serverConn = nullptr;
  FlagcxP2pConn *clientConn = nullptr;

private:
  static bool hasEngineDevices() {
    struct flagcxNetAdaptor *adaptor = &flagcxNetIb;
#ifdef USE_ACCL_BAREX
    const char *transport = std::getenv("FLAGCX_P2P_TRANSPORT");
    if (transport != nullptr && (strcasecmp(transport, "accl") == 0 ||
                                 strcasecmp(transport, "barex") == 0))
      adaptor = getNetAdaptor(RDMA);
#endif
    int nDevs = 0;
    return adaptor != nullptr && adaptor->init() == flagcxSuccess &&
           adaptor->devices(&nDevs) == flagcxSuccess && nDevs > 0;
  }
};

TEST_F(FlagcxP2pEngineReadTest,
       ReadsWholeRegisteredGpuBufferAfterMetadataHandshake) {
  if (gpuReadVisibilityUnavailable())
    GTEST_SKIP()
        << "GPU READ visibility flush is unavailable on this transport";
  ASSERT_NO_FATAL_FAILURE(connectViaClientMetadata());

  const size_t testSizes[] = {1024, 2048, 2052, 2304, 4096, 8192};
  uint64_t previousId = 0;
  for (size_t bytes : testSizes) {
    SCOPED_TRACE(::testing::Message() << "READ bytes=" << bytes);

    ScopedAllocation remoteSource;
    ScopedAllocation localDestination;
    ScopedAllocation hostExpected;
    ScopedAllocation hostSourceActual;
    ScopedAllocation hostActual;

    allocGpuBufferOnDevice(&remoteSource, bytes, kClientGpuIdx, clientStream);
    allocGpuBufferOnDevice(&localDestination, bytes, kServerGpuIdx,
                           serverStream);
    allocHostBuffer(&hostExpected, bytes, kClientGpuIdx, clientStream);
    allocHostBuffer(&hostSourceActual, bytes, kClientGpuIdx, clientStream);
    allocHostBuffer(&hostActual, bytes, kServerGpuIdx, serverStream);

    uint32_t *expected = hostExpected.as<uint32_t>();
    uint32_t *actual = hostActual.as<uint32_t>();
    const size_t words = bytes / sizeof(uint32_t);
    for (size_t i = 0; i < words; ++i) {
      expected[i] = 0x9e3779b9u * static_cast<uint32_t>(i + 1) ^
                    static_cast<uint32_t>(bytes);
      actual[i] = 0;
    }

    copyHostToDevice(kClientGpuIdx, clientStream, remoteSource.get(),
                     hostExpected.get(), bytes);
    copyDeviceToHost(kClientGpuIdx, clientStream, hostSourceActual.get(),
                     remoteSource.get(), bytes);
    ASSERT_EQ(memcmp(hostSourceActual.get(), hostExpected.get(), bytes), 0)
        << "Remote source data was incorrect before the P2P Engine read";
    copyHostToDevice(kServerGpuIdx, serverStream, localDestination.get(),
                     hostActual.get(), bytes);

    FlagcxP2pMr remoteMr = 0;
    FlagcxP2pMr localMr = 0;
    ScopedMr remoteMrGuard;
    ScopedMr localMrGuard;
    ASSERT_EQ(flagcxP2pEngineReg(
                  clientEngine, reinterpret_cast<uintptr_t>(remoteSource.get()),
                  bytes, remoteMr),
              0);
    remoteMrGuard.set(clientEngine, remoteMr);
    ASSERT_EQ(
        flagcxP2pEngineReg(serverEngine,
                           reinterpret_cast<uintptr_t>(localDestination.get()),
                           bytes, localMr),
        0);
    localMrGuard.set(serverEngine, localMr);

    char descBuf[FLAGCX_P2P_DESC_SIZE] = {};
    ASSERT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, remoteMr,
                                         remoteSource.get(), bytes, descBuf),
              0);
    FlagcxP2pRdmaDesc remoteDesc;
    flagcxP2pDeserializeRdmaDesc(descBuf, &remoteDesc);

    uint64_t transferId = 0;
    ASSERT_EQ(flagcxP2pEngineRead(serverConn, localMr, localDestination.get(),
                                  bytes, remoteDesc, &transferId),
              0);
    ASSERT_NE(transferId, 0u);
    if (previousId) {
      // A new READ may reuse storage, but never the consumed result or ID.
      int done = 0;
      EXPECT_NE(previousId, transferId);
      EXPECT_EQ(flagcxP2pEngineTest(serverConn, previousId, &done),
                flagcxInvalidArgument);
    }
    previousId = transferId;
    ASSERT_TRUE(
        pollTransferDone(serverConn, transferId, std::chrono::seconds(10)))
        << "Timed out waiting for flagcxP2pEngineRead completion";

    copyDeviceToHost(kServerGpuIdx, serverStream, hostActual.get(),
                     localDestination.get(), bytes);
    size_t firstMismatch = words;
    for (size_t i = 0; i < words; ++i) {
      if (actual[i] != expected[i]) {
        firstMismatch = i;
        break;
      }
    }
    if (firstMismatch != words) {
      size_t apparentSourceIndex = words;
      for (size_t i = 0; i < words; ++i) {
        if (expected[i] == actual[firstMismatch]) {
          apparentSourceIndex = i;
          break;
        }
      }
      const long long apparentByteShift =
          apparentSourceIndex == words
              ? -1
              : (static_cast<long long>(apparentSourceIndex) -
                 static_cast<long long>(firstMismatch)) *
                    static_cast<long long>(sizeof(uint32_t));
      ADD_FAILURE() << "First word mismatch at byte offset "
                    << firstMismatch * sizeof(uint32_t) << ": actual=0x"
                    << std::hex << actual[firstMismatch] << " expected=0x"
                    << expected[firstMismatch] << std::dec
                    << ", apparent source byte shift=" << apparentByteShift
                    << ", shiftedBy2304=" << (apparentByteShift == 2304)
                    << ", remote source=" << remoteSource.get()
                    << ", local destination=" << localDestination.get()
                    << ", descriptor address=0x" << std::hex << remoteDesc.addr
                    << std::dec << ", descriptor size=" << remoteDesc.size;
    }
  }
}

TEST_F(FlagcxP2pEngineReadTest, TwoIndependent2KiBReadsCover4KiBBuffer) {
  if (gpuReadVisibilityUnavailable())
    GTEST_SKIP()
        << "GPU READ visibility flush is unavailable on this transport";
  ASSERT_NO_FATAL_FAILURE(connectViaClientMetadata());

  constexpr size_t kChunkBytes = 2048;
  constexpr size_t kTotalBytes = 2 * kChunkBytes;
  ScopedAllocation remoteSource;
  ScopedAllocation localDestination;
  ScopedAllocation hostExpected;
  ScopedAllocation hostActual;
  allocGpuBufferOnDevice(&remoteSource, kTotalBytes, kClientGpuIdx,
                         clientStream);
  allocGpuBufferOnDevice(&localDestination, kTotalBytes, kServerGpuIdx,
                         serverStream);
  allocHostBuffer(&hostExpected, kTotalBytes, kClientGpuIdx, clientStream);
  allocHostBuffer(&hostActual, kTotalBytes, kServerGpuIdx, serverStream);

  for (size_t i = 0; i < kTotalBytes; ++i) {
    hostExpected.as<uint8_t>()[i] =
        static_cast<uint8_t>((i * 29 + i / 127 + 7) & 0xff);
    hostActual.as<uint8_t>()[i] = 0;
  }
  copyHostToDevice(kClientGpuIdx, clientStream, remoteSource.get(),
                   hostExpected.get(), kTotalBytes);
  copyHostToDevice(kServerGpuIdx, serverStream, localDestination.get(),
                   hostActual.get(), kTotalBytes);

  FlagcxP2pMr remoteMr = 0;
  FlagcxP2pMr localMr = 0;
  ScopedMr remoteMrGuard;
  ScopedMr localMrGuard;
  ASSERT_EQ(flagcxP2pEngineReg(clientEngine,
                               reinterpret_cast<uintptr_t>(remoteSource.get()),
                               kTotalBytes, remoteMr),
            0);
  remoteMrGuard.set(clientEngine, remoteMr);
  ASSERT_EQ(
      flagcxP2pEngineReg(serverEngine,
                         reinterpret_cast<uintptr_t>(localDestination.get()),
                         kTotalBytes, localMr),
      0);
  localMrGuard.set(serverEngine, localMr);

  char descBuf[FLAGCX_P2P_DESC_SIZE] = {};
  ASSERT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, remoteMr,
                                       remoteSource.get(), kTotalBytes,
                                       descBuf),
            0);
  FlagcxP2pRdmaDesc remoteDesc;
  flagcxP2pDeserializeRdmaDesc(descBuf, &remoteDesc);

  uint64_t firstTransfer = 0;
  FlagcxP2pRdmaDesc firstDesc = remoteDesc;
  firstDesc.size = kChunkBytes;
  ASSERT_EQ(flagcxP2pEngineRead(serverConn, localMr, localDestination.get(),
                                kChunkBytes, firstDesc, &firstTransfer),
            0);

  uint64_t secondTransfer = 0;
  FlagcxP2pRdmaDesc secondDesc = remoteDesc;
  secondDesc.addr += kChunkBytes;
  secondDesc.size = kChunkBytes;
  void *secondDestination = static_cast<void *>(
      static_cast<char *>(localDestination.get()) + kChunkBytes);
  ASSERT_EQ(flagcxP2pEngineRead(serverConn, localMr, secondDestination,
                                kChunkBytes, secondDesc, &secondTransfer),
            0);
  ASSERT_TRUE(
      pollTransferDone(serverConn, firstTransfer, std::chrono::seconds(10)));
  ASSERT_TRUE(
      pollTransferDone(serverConn, secondTransfer, std::chrono::seconds(10)));

  copyDeviceToHost(kServerGpuIdx, serverStream, hostActual.get(),
                   localDestination.get(), kTotalBytes);
  EXPECT_EQ(memcmp(hostActual.get(), hostExpected.get(), kTotalBytes), 0);

  // The vector uses two GPU destinations in one registration. Completion
  // must include their shared post-READ visibility flush.
  memset(hostActual.get(), 0, kTotalBytes);
  copyHostToDevice(kServerGpuIdx, serverStream, localDestination.get(),
                   hostActual.get(), kTotalBytes);
  uint64_t vectorTransfer = 0;
  ASSERT_EQ(flagcxP2pEngineReadVector(
                serverConn, {localMr, localMr},
                {localDestination.get(), secondDestination},
                {kChunkBytes, kChunkBytes}, {firstDesc, secondDesc}, 2,
                &vectorTransfer, {}),
            0);
  ASSERT_TRUE(
      pollTransferDone(serverConn, vectorTransfer, std::chrono::seconds(10)));
  copyDeviceToHost(kServerGpuIdx, serverStream, hostActual.get(),
                   localDestination.get(), kTotalBytes);
  EXPECT_EQ(memcmp(hostActual.get(), hostExpected.get(), kTotalBytes), 0);
}

TEST_F(FlagcxP2pEngineReadTest, ReadsWholeRegisteredHostBuffer) {
  ASSERT_NO_FATAL_FAILURE(connectViaClientMetadata());

  // A live connection must still register new buffers and refresh its peer
  // table.
  flagcxP2pEngineStopAccept(clientEngine);
  flagcxP2pEngineStopAccept(serverEngine);

  constexpr size_t kBytes = 4096;
  ScopedAllocation remoteSource;
  ScopedAllocation localDestination;
  ASSERT_NO_FATAL_FAILURE(
      allocHostMrBuffer(&remoteSource, kBytes, kClientGpuIdx, clientStream));
  ASSERT_NO_FATAL_FAILURE(allocHostMrBuffer(&localDestination, kBytes,
                                            kServerGpuIdx, serverStream));
  for (size_t i = 0; i < kBytes; ++i) {
    remoteSource.as<uint8_t>()[i] =
        static_cast<uint8_t>((i * 17 + i / 113 + 3) & 0xff);
    localDestination.as<uint8_t>()[i] = 0;
  }

  FlagcxP2pMr remoteMr = 0;
  FlagcxP2pMr localMr = 0;
  ScopedMr remoteMrGuard;
  ScopedMr localMrGuard;
  ASSERT_EQ(flagcxP2pEngineReg(clientEngine,
                               reinterpret_cast<uintptr_t>(remoteSource.get()),
                               kBytes, remoteMr),
            0);
  remoteMrGuard.set(clientEngine, remoteMr);
  ASSERT_EQ(
      flagcxP2pEngineReg(serverEngine,
                         reinterpret_cast<uintptr_t>(localDestination.get()),
                         kBytes, localMr),
      0);
  localMrGuard.set(serverEngine, localMr);

  char descBuf[FLAGCX_P2P_DESC_SIZE] = {};
  ASSERT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, remoteMr,
                                       remoteSource.get(), kBytes, descBuf),
            0);
  FlagcxP2pRdmaDesc remoteDesc;
  flagcxP2pDeserializeRdmaDesc(descBuf, &remoteDesc);
  uint64_t transferId = 0;
  ASSERT_EQ(flagcxP2pEngineRead(serverConn, localMr, localDestination.get(),
                                kBytes, remoteDesc, &transferId),
            0);
  ASSERT_TRUE(
      pollTransferDone(serverConn, transferId, std::chrono::seconds(10)));
  EXPECT_EQ(memcmp(localDestination.get(), remoteSource.get(), kBytes), 0);

  // Reuse the connection in the opposite direction. Polling a stale ID or
  // a different connection must not consume the new WRITE's completion.
  for (int round = 0; round < 3; ++round) {
    const uint64_t previous = transferId;
    memset(localDestination.get(), 0x50 + round, kBytes);
    ASSERT_EQ(flagcxP2pEngineWrite(serverConn, localMr, localDestination.get(),
                                   kBytes, remoteDesc, &transferId),
              0);
    ASSERT_NE(transferId, 0u);
    ASSERT_NE(transferId, previous);
    int done = 0;
    EXPECT_EQ(flagcxP2pEngineTest(serverConn, previous, &done),
              flagcxInvalidArgument);
    EXPECT_EQ(flagcxP2pEngineTest(clientConn, transferId, &done),
              flagcxInvalidArgument);
    ASSERT_TRUE(
        pollTransferDone(serverConn, transferId, std::chrono::seconds(10)));
    EXPECT_EQ(memcmp(localDestination.get(), remoteSource.get(), kBytes), 0);
  }
}

TEST_F(FlagcxP2pEngineReadTest,
       ReadsHostBufferRegisteredAfterNonemptyMetadataHandshake) {
  constexpr size_t kBytes = 4096;
  ScopedAllocation advertisedRemote;
  ASSERT_NO_FATAL_FAILURE(allocHostMrBuffer(&advertisedRemote, kBytes,
                                            kClientGpuIdx, clientStream));
  FlagcxP2pMr advertisedMr = 0;
  ScopedMr advertisedMrGuard;
  ASSERT_EQ(
      flagcxP2pEngineReg(clientEngine,
                         reinterpret_cast<uintptr_t>(advertisedRemote.get()),
                         kBytes, advertisedMr),
      0);
  advertisedMrGuard.set(clientEngine, advertisedMr);

  ASSERT_NO_FATAL_FAILURE(connectViaClientMetadata());

  ScopedAllocation remoteSource;
  ScopedAllocation localDestination;
  ASSERT_NO_FATAL_FAILURE(
      allocHostMrBuffer(&remoteSource, kBytes, kClientGpuIdx, clientStream));
  ASSERT_NO_FATAL_FAILURE(allocHostMrBuffer(&localDestination, kBytes,
                                            kServerGpuIdx, serverStream));
  for (size_t i = 0; i < kBytes; ++i) {
    remoteSource.as<uint8_t>()[i] = static_cast<uint8_t>((i * 31 + 11) & 0xff);
    localDestination.as<uint8_t>()[i] = 0;
  }

  FlagcxP2pMr remoteMr = 0;
  FlagcxP2pMr localMr = 0;
  ScopedMr remoteMrGuard;
  ScopedMr localMrGuard;
  ASSERT_EQ(flagcxP2pEngineReg(clientEngine,
                               reinterpret_cast<uintptr_t>(remoteSource.get()),
                               kBytes, remoteMr),
            0);
  remoteMrGuard.set(clientEngine, remoteMr);
  ASSERT_EQ(
      flagcxP2pEngineReg(serverEngine,
                         reinterpret_cast<uintptr_t>(localDestination.get()),
                         kBytes, localMr),
      0);
  localMrGuard.set(serverEngine, localMr);

  char descBuf[FLAGCX_P2P_DESC_SIZE] = {};
  ASSERT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, remoteMr,
                                       remoteSource.get(), kBytes, descBuf),
            0);
  FlagcxP2pRdmaDesc remoteDesc;
  flagcxP2pDeserializeRdmaDesc(descBuf, &remoteDesc);

  uint64_t transferId = 0;
  ASSERT_EQ(flagcxP2pEngineRead(serverConn, localMr, localDestination.get(),
                                kBytes, remoteDesc, &transferId),
            0);
  ASSERT_TRUE(
      pollTransferDone(serverConn, transferId, std::chrono::seconds(10)));
  EXPECT_EQ(memcmp(localDestination.get(), remoteSource.get(), kBytes), 0);
}

TEST_F(FlagcxP2pEngineReadTest, RejectsOutOfBoundsReadBeforeSubmission) {
  ASSERT_NO_FATAL_FAILURE(connectViaClientMetadata());

  constexpr size_t kBytes = 4096;
  ScopedAllocation remoteSource;
  ScopedAllocation localDestination;
  allocGpuBufferOnDevice(&remoteSource, kBytes, kClientGpuIdx, clientStream);
  allocGpuBufferOnDevice(&localDestination, kBytes, kServerGpuIdx,
                         serverStream);

  FlagcxP2pMr remoteMr = 0;
  FlagcxP2pMr localMr = 0;
  ScopedMr remoteMrGuard;
  ScopedMr localMrGuard;
  ASSERT_EQ(flagcxP2pEngineReg(clientEngine,
                               reinterpret_cast<uintptr_t>(remoteSource.get()),
                               kBytes, remoteMr),
            0);
  remoteMrGuard.set(clientEngine, remoteMr);
  ASSERT_EQ(
      flagcxP2pEngineReg(serverEngine,
                         reinterpret_cast<uintptr_t>(localDestination.get()),
                         kBytes, localMr),
      0);
  localMrGuard.set(serverEngine, localMr);

  char descBuf[FLAGCX_P2P_DESC_SIZE] = {};
  ASSERT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, remoteMr,
                                       remoteSource.get(), kBytes, descBuf),
            0);
  FlagcxP2pRdmaDesc remoteDesc;
  flagcxP2pDeserializeRdmaDesc(descBuf, &remoteDesc);

  uint64_t transferId = 123;
  FlagcxP2pRdmaDesc shortDesc = remoteDesc;
  shortDesc.size = kBytes / 2;
  EXPECT_EQ(flagcxP2pEngineRead(serverConn, localMr, localDestination.get(),
                                kBytes, shortDesc, &transferId),
            -1);
  EXPECT_EQ(transferId, 0u);

  transferId = 456;
  void *pastLocalRange = static_cast<void *>(
      static_cast<char *>(localDestination.get()) + kBytes / 2);
  EXPECT_EQ(flagcxP2pEngineRead(serverConn, localMr, pastLocalRange, kBytes,
                                remoteDesc, &transferId),
            -1);
  EXPECT_EQ(transferId, 0u);
}

TEST_F(FlagcxP2pEngineReadTest, WriteVectorPublishesIdAfterReadingInputs) {
  ASSERT_NO_FATAL_FAILURE(connectViaClientMetadata(true));

  constexpr size_t kBytes = 4096;
  ScopedAllocation src, dst;
  ASSERT_NO_FATAL_FAILURE(
      allocHostMrBuffer(&src, kBytes, kServerGpuIdx, serverStream));
  ASSERT_NO_FATAL_FAILURE(
      allocHostMrBuffer(&dst, kBytes, kClientGpuIdx, clientStream));
  FlagcxP2pMr localMr = 0, remoteMr = 0;
  ScopedMr localGuard, remoteGuard;
  ASSERT_EQ(flagcxP2pEngineReg(serverEngine,
                               reinterpret_cast<uintptr_t>(src.get()), kBytes,
                               localMr),
            0);
  localGuard.set(serverEngine, localMr);
  ASSERT_EQ(flagcxP2pEngineReg(clientEngine,
                               reinterpret_cast<uintptr_t>(dst.get()), kBytes,
                               remoteMr),
            0);
  remoteGuard.set(clientEngine, remoteMr);
  char buf[FLAGCX_P2P_DESC_SIZE]{};
  ASSERT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, remoteMr, dst.get(),
                                       kBytes, buf),
            0);
  FlagcxP2pRdmaDesc full;
  flagcxP2pDeserializeRdmaDesc(buf, &full);
  auto *data = src.as<uint8_t>();
  std::vector<void *> inputs{data, data + 1, data + 2};
  std::vector<FlagcxP2pRdmaDesc> descs(3, full);
  for (int i = 0; i < 3; ++i) {
    data[i] = 41 + i;
    ASSERT_EQ(flagcxP2pEngineUpdateDesc(descs[i], full.addr + i, 1), 0);
  }

  // Overwriting the middle length early silently skips only that byte.
  std::vector<FlagcxP2pMr> ids(3, localMr);
  std::vector<size_t> sizes(3, 1);
  auto check = [&](uint64_t *output) {
    memset(dst.get(), 0, kBytes);
    ASSERT_EQ(flagcxP2pEngineWriteVector(serverConn, ids, inputs, sizes, descs,
                                         3, output),
              0);
    ASSERT_TRUE(
        pollTransferDone(serverConn, *output, std::chrono::seconds(10)));
    EXPECT_EQ(memcmp(dst.get(), data, 3), 0);
    EXPECT_EQ(dst.as<uint8_t>()[3], 0);
  };
  if (std::is_same<size_t, uint64_t>::value) {
    ASSERT_NO_FATAL_FAILURE(check(reinterpret_cast<uint64_t *>(&sizes[1])));
    sizes[1] = 1;
  }
  ASSERT_NO_FATAL_FAILURE(check(&ids[1]));
  ids[1] = localMr;
  ASSERT_NO_FATAL_FAILURE(check(&descs[1].idx));
  descs[1].idx = full.idx;

  // Read back the same three bytes with the output aliasing a local MR ID.
  memset(data, 0, 3);
  ASSERT_EQ(flagcxP2pEngineReadVector(serverConn, ids, inputs, sizes, descs, 3,
                                      &ids[1]),
            0);
  ASSERT_TRUE(pollTransferDone(serverConn, ids[1], std::chrono::seconds(10)));
  EXPECT_EQ(memcmp(dst.get(), data, 3), 0);
  ids[1] = localMr;
  sizes[1] = 2;
  EXPECT_EQ(flagcxP2pEngineWriteVector(serverConn, ids, inputs, sizes, descs, 3,
                                       &ids[1]),
            -1);
  EXPECT_EQ(ids[1], 0u);
  ids[1] = localMr;
  EXPECT_EQ(flagcxP2pEngineReadVector(serverConn, ids, inputs, sizes, descs, 3,
                                      &ids[1]),
            -1);
  EXPECT_EQ(ids[1], 0u);
}

#ifdef USE_SHARED_P2P_ENGINE
TEST_F(FlagcxP2pEngineReadTest,
       SameProcessCopyValidatesBothRangesAndLocalMrIdentity) {
  ASSERT_NO_FATAL_FAILURE(connectViaClientMetadata(true));

  constexpr size_t kBytes = 4096;
  ScopedAllocation remoteSource;
  ScopedAllocation localDestination;
  ScopedAllocation unrelatedLocal;
  ASSERT_NO_FATAL_FAILURE(
      allocHostMrBuffer(&remoteSource, kBytes, kClientGpuIdx, clientStream));
  ASSERT_NO_FATAL_FAILURE(allocHostMrBuffer(&localDestination, kBytes,
                                            kServerGpuIdx, serverStream));
  ASSERT_NO_FATAL_FAILURE(
      allocHostMrBuffer(&unrelatedLocal, kBytes, kServerGpuIdx, serverStream));

  FlagcxP2pMr remoteMr = 0;
  FlagcxP2pMr localMr = 0;
  FlagcxP2pMr unrelatedMr = 0;
  ScopedMr remoteMrGuard;
  ScopedMr localMrGuard;
  ScopedMr unrelatedMrGuard;
  ASSERT_EQ(flagcxP2pEngineReg(clientEngine,
                               reinterpret_cast<uintptr_t>(remoteSource.get()),
                               kBytes, remoteMr),
            0);
  remoteMrGuard.set(clientEngine, remoteMr);
  ASSERT_EQ(
      flagcxP2pEngineReg(serverEngine,
                         reinterpret_cast<uintptr_t>(localDestination.get()),
                         kBytes, localMr),
      0);
  localMrGuard.set(serverEngine, localMr);
  ASSERT_EQ(flagcxP2pEngineReg(
                serverEngine, reinterpret_cast<uintptr_t>(unrelatedLocal.get()),
                kBytes, unrelatedMr),
            0);
  unrelatedMrGuard.set(serverEngine, unrelatedMr);

  char descBuf[FLAGCX_P2P_DESC_SIZE] = {};
  ASSERT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, remoteMr,
                                       remoteSource.get(), kBytes, descBuf),
            0);
  FlagcxP2pRdmaDesc remoteDesc;
  flagcxP2pDeserializeRdmaDesc(descBuf, &remoteDesc);

  uint64_t transferId = 1;
  EXPECT_EQ(flagcxP2pEngineRead(serverConn, unrelatedMr, localDestination.get(),
                                kBytes, remoteDesc, &transferId),
            -1);
  EXPECT_EQ(transferId, 0u);

  FlagcxP2pRdmaDesc pastRemoteEnd = remoteDesc;
  pastRemoteEnd.addr += kBytes / 2;
  transferId = 2;
  EXPECT_EQ(flagcxP2pEngineRead(serverConn, localMr, localDestination.get(),
                                kBytes, pastRemoteEnd, &transferId),
            -1);
  EXPECT_EQ(transferId, 0u);

  // The prefix fits, but the full descriptor extends beyond its registration.
  auto oversized = remoteDesc;
  ++oversized.size;
  remoteSource.as<uint8_t>()[0] = 31;
  localDestination.as<uint8_t>()[0] = 47;
  EXPECT_EQ(flagcxP2pEngineRead(serverConn, localMr, localDestination.get(), 1,
                                oversized, &transferId),
            -1);
  EXPECT_EQ(transferId, 0u);
  EXPECT_EQ(localDestination.as<uint8_t>()[0], 47);
  EXPECT_EQ(flagcxP2pEngineWriteVector(
                serverConn, {localMr, localMr},
                {localDestination.get(), localDestination.get()}, {1, 1},
                {remoteDesc, oversized}, 2, &transferId),
            -1);
  EXPECT_EQ(transferId, 0u);
  EXPECT_EQ(remoteSource.as<uint8_t>()[0], 31);

  auto missingId = remoteDesc;
  missingId.idx = 0;
  EXPECT_EQ(flagcxP2pEngineWrite(serverConn, localMr, localDestination.get(), 1,
                                 missingId, &transferId),
            -1);
  EXPECT_EQ(transferId, 0u);
  EXPECT_EQ(remoteSource.as<uint8_t>()[0], 31);
  ASSERT_EQ(flagcxP2pEngineWrite(serverConn, localMr, localDestination.get(), 1,
                                 remoteDesc, &transferId),
            0);
  ASSERT_TRUE(
      pollTransferDone(serverConn, transferId, std::chrono::seconds(10)));
  EXPECT_EQ(remoteSource.as<uint8_t>()[0], 47);

  ASSERT_EQ(devHandle->setDevice(kClientGpuIdx), flagcxSuccess);
  FlagcxP2pEngine *thirdEngine = flagcxP2pEngineCreate();
  ASSERT_NE(thirdEngine, nullptr);
  ScopedAllocation thirdBuffer;
  ASSERT_NO_FATAL_FAILURE(
      allocHostMrBuffer(&thirdBuffer, kBytes, kClientGpuIdx, clientStream));
  FlagcxP2pMr thirdMr = 0;
  ASSERT_EQ(flagcxP2pEngineReg(thirdEngine,
                               reinterpret_cast<uintptr_t>(thirdBuffer.get()),
                               kBytes, thirdMr),
            0);
  ASSERT_EQ(flagcxP2pEnginePrepareDesc(thirdEngine, thirdMr, thirdBuffer.get(),
                                       kBytes, descBuf),
            0);
  FlagcxP2pRdmaDesc thirdDesc;
  flagcxP2pDeserializeRdmaDesc(descBuf, &thirdDesc);
  transferId = 3;
  EXPECT_EQ(flagcxP2pEngineRead(serverConn, localMr, localDestination.get(),
                                kBytes, thirdDesc, &transferId),
            -1);
  EXPECT_EQ(transferId, 0u);
  flagcxP2pEngineMrDestroy(thirdEngine, thirdMr);
  flagcxP2pEngineDestroy(thirdEngine);
}

TEST_F(FlagcxP2pEngineReadTest,
       DescriptorExchangePublishesOnlyConnectionEngineRegistrations) {
  constexpr size_t kBytes = 4096;
  ScopedAllocation serverBuffer;
  ScopedAllocation clientBuffer;
  ASSERT_NO_FATAL_FAILURE(
      allocHostMrBuffer(&serverBuffer, kBytes, kServerGpuIdx, serverStream));
  ASSERT_NO_FATAL_FAILURE(
      allocHostMrBuffer(&clientBuffer, kBytes, kClientGpuIdx, clientStream));

  FlagcxP2pMr serverMr = 0;
  FlagcxP2pMr clientMr = 0;
  ScopedMr serverMrGuard;
  ScopedMr clientMrGuard;
  ASSERT_EQ(flagcxP2pEngineReg(serverEngine,
                               reinterpret_cast<uintptr_t>(serverBuffer.get()),
                               kBytes, serverMr),
            0);
  serverMrGuard.set(serverEngine, serverMr);
  ASSERT_EQ(flagcxP2pEngineReg(clientEngine,
                               reinterpret_cast<uintptr_t>(clientBuffer.get()),
                               kBytes, clientMr),
            0);
  clientMrGuard.set(clientEngine, clientMr);

  ASSERT_NO_FATAL_FAILURE(connectViaClientMetadata());

  FlagcxP2pRdmaDesc desc = {};
  EXPECT_EQ(flagcxP2pEngineMakeDesc(
                serverConn, reinterpret_cast<uintptr_t>(clientBuffer.get()),
                kBytes, &desc),
            0);
  EXPECT_EQ(flagcxP2pEngineMakeDesc(
                serverConn, reinterpret_cast<uintptr_t>(serverBuffer.get()),
                kBytes, &desc),
            -1);
  EXPECT_EQ(flagcxP2pEngineMakeDesc(
                clientConn, reinterpret_cast<uintptr_t>(serverBuffer.get()),
                kBytes, &desc),
            0);
  EXPECT_EQ(flagcxP2pEngineMakeDesc(
                clientConn, reinterpret_cast<uintptr_t>(clientBuffer.get()),
                kBytes, &desc),
            -1);
}

TEST_F(FlagcxP2pEngineReadTest,
       DestroyingOneEnginePreservesOtherRegistrationsAndDuplicateRefs) {
  constexpr size_t kBytes = 4096;
  ScopedAllocation serverBuffer;
  ScopedAllocation clientBuffer;
  ASSERT_NO_FATAL_FAILURE(
      allocHostMrBuffer(&serverBuffer, kBytes, kServerGpuIdx, serverStream));
  ASSERT_NO_FATAL_FAILURE(
      allocHostMrBuffer(&clientBuffer, kBytes, kClientGpuIdx, clientStream));

  FlagcxP2pMr serverMr = 0;
  FlagcxP2pMr clientMr = 0;
  FlagcxP2pMr duplicateClientMr = 0;
  ASSERT_EQ(flagcxP2pEngineReg(serverEngine,
                               reinterpret_cast<uintptr_t>(serverBuffer.get()),
                               kBytes, serverMr),
            0);
  ASSERT_EQ(flagcxP2pEngineReg(clientEngine,
                               reinterpret_cast<uintptr_t>(clientBuffer.get()),
                               kBytes, clientMr),
            0);
  ASSERT_EQ(flagcxP2pEngineReg(clientEngine,
                               reinterpret_cast<uintptr_t>(clientBuffer.get()),
                               kBytes, duplicateClientMr),
            0);
  ASSERT_EQ(clientMr, duplicateClientMr);

  flagcxP2pEngineDestroy(serverEngine);
  serverEngine = nullptr;

  char descBuf[FLAGCX_P2P_DESC_SIZE] = {};
  EXPECT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, clientMr,
                                       clientBuffer.get(), kBytes, descBuf),
            0);
  flagcxP2pEngineMrDestroy(clientEngine, clientMr);
  EXPECT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, duplicateClientMr,
                                       clientBuffer.get(), kBytes, descBuf),
            0);
  flagcxP2pEngineMrDestroy(clientEngine, duplicateClientMr);
  EXPECT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, duplicateClientMr,
                                       clientBuffer.get(), kBytes, descBuf),
            -1);
}
#endif

TEST_F(FlagcxP2pEngineReadTest, RejectsInvalidRegistrationAndDescriptorRanges) {
  constexpr size_t kBytes = 4096;
  ScopedAllocation allocation;
  allocGpuBufferOnDevice(&allocation, kBytes, kClientGpuIdx, clientStream);

  FlagcxP2pMr mr = 0;
  EXPECT_EQ(flagcxP2pEngineReg(clientEngine,
                               reinterpret_cast<uintptr_t>(allocation.get()), 0,
                               mr),
            -1);

  ASSERT_EQ(flagcxP2pEngineReg(clientEngine,
                               reinterpret_cast<uintptr_t>(allocation.get()),
                               kBytes, mr),
            0);
  ScopedMr mrGuard;
  mrGuard.set(clientEngine, mr);

  char descBuf[FLAGCX_P2P_DESC_SIZE] = {};
  void *pastHalf = static_cast<char *>(allocation.get()) + kBytes / 2;
  EXPECT_EQ(
      flagcxP2pEnginePrepareDesc(clientEngine, mr, pastHalf, kBytes, descBuf),
      -1);
  EXPECT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, mr, allocation.get(),
                                       static_cast<size_t>(UINT32_MAX) + 1,
                                       descBuf),
            -1);
}

#ifdef USE_SHARED_P2P_ENGINE
TEST_F(FlagcxP2pEngineReadTest, AcceptsZeroLengthDescriptorAtRegistrationEnd) {
  constexpr size_t kBytes = 4096;
  ScopedAllocation allocation;
  allocGpuBufferOnDevice(&allocation, kBytes, kClientGpuIdx, clientStream);

  FlagcxP2pMr mr = 0;
  ASSERT_EQ(flagcxP2pEngineReg(clientEngine,
                               reinterpret_cast<uintptr_t>(allocation.get()),
                               kBytes, mr),
            0);
  ScopedMr mrGuard;
  mrGuard.set(clientEngine, mr);

  char descBuf[FLAGCX_P2P_DESC_SIZE] = {};
  void *end = static_cast<char *>(allocation.get()) + kBytes;
  EXPECT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, mr, end, 0, descBuf), 0);
}
#endif

TEST_F(FlagcxP2pEngineReadTest, RejectsOutOfBoundsWriteBeforeSubmission) {
  ASSERT_NO_FATAL_FAILURE(connectViaClientMetadata());

  constexpr size_t kBytes = 4096;
  ScopedAllocation remoteDestination;
  ScopedAllocation localSource;
  allocGpuBufferOnDevice(&remoteDestination, kBytes, kClientGpuIdx,
                         clientStream);
  allocGpuBufferOnDevice(&localSource, kBytes, kServerGpuIdx, serverStream);

  FlagcxP2pMr remoteMr = 0;
  FlagcxP2pMr localMr = 0;
  ScopedMr remoteMrGuard;
  ScopedMr localMrGuard;
  ASSERT_EQ(
      flagcxP2pEngineReg(clientEngine,
                         reinterpret_cast<uintptr_t>(remoteDestination.get()),
                         kBytes, remoteMr),
      0);
  remoteMrGuard.set(clientEngine, remoteMr);
  ASSERT_EQ(flagcxP2pEngineReg(serverEngine,
                               reinterpret_cast<uintptr_t>(localSource.get()),
                               kBytes, localMr),
            0);
  localMrGuard.set(serverEngine, localMr);

  char descBuf[FLAGCX_P2P_DESC_SIZE] = {};
  ASSERT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, remoteMr,
                                       remoteDestination.get(), kBytes,
                                       descBuf),
            0);
  FlagcxP2pRdmaDesc remoteDesc;
  flagcxP2pDeserializeRdmaDesc(descBuf, &remoteDesc);
  FlagcxP2pRdmaDesc shortDesc = remoteDesc;
  shortDesc.size = kBytes / 2;

  uint64_t transferId = 123;
  EXPECT_EQ(flagcxP2pEngineWrite(serverConn, localMr, localSource.get(), kBytes,
                                 shortDesc, &transferId),
            -1);
  EXPECT_EQ(transferId, 0u);

  transferId = 456;
  void *pastLocalRange = static_cast<char *>(localSource.get()) + kBytes / 2;
  EXPECT_EQ(flagcxP2pEngineWrite(serverConn, localMr, pastLocalRange, kBytes,
                                 remoteDesc, &transferId),
            -1);
  EXPECT_EQ(transferId, 0u);

  transferId = 789;
  EXPECT_EQ(flagcxP2pEngineWriteVector(serverConn, {localMr},
                                       {localSource.get()}, {kBytes},
                                       {shortDesc}, 1, &transferId),
            -1);
  EXPECT_EQ(transferId, 0u);
}

TEST_F(FlagcxP2pEngineReadTest,
       ReadsRetargetedRemoteGpuSubrangeIntoLocalWindow) {
  if (gpuReadVisibilityUnavailable())
    GTEST_SKIP()
        << "GPU READ visibility flush is unavailable on this transport";
  ASSERT_NO_FATAL_FAILURE(connectViaClientMetadata());

  constexpr size_t kSourceElems = 256;
  constexpr size_t kDestElems = 128;
  constexpr size_t kSrcOffsetElems = 37;
  constexpr size_t kDstOffsetElems = 19;
  constexpr size_t kReadElems = 48;
  const size_t sourceBytes = kSourceElems * sizeof(uint32_t);
  const size_t destBytes = kDestElems * sizeof(uint32_t);
  const size_t readBytes = kReadElems * sizeof(uint32_t);

  ScopedAllocation remoteSource;
  ScopedAllocation localDestination;
  ScopedAllocation hostExpectedSource;
  ScopedAllocation hostExpectedDestination;
  ScopedAllocation hostActualDestination;

  allocGpuBufferOnDevice(&remoteSource, sourceBytes, kClientGpuIdx,
                         clientStream);
  allocGpuBufferOnDevice(&localDestination, destBytes, kServerGpuIdx,
                         serverStream);
  allocHostBuffer(&hostExpectedSource, sourceBytes, kClientGpuIdx,
                  clientStream);
  allocHostBuffer(&hostExpectedDestination, destBytes, kServerGpuIdx,
                  serverStream);
  allocHostBuffer(&hostActualDestination, destBytes, kServerGpuIdx,
                  serverStream);

  uint32_t *expectedSource = hostExpectedSource.as<uint32_t>();
  uint32_t *expectedDestination = hostExpectedDestination.as<uint32_t>();
  uint32_t *actualDestination = hostActualDestination.as<uint32_t>();
  for (size_t i = 0; i < kSourceElems; ++i) {
    expectedSource[i] = static_cast<uint32_t>(1000 + i);
  }
  for (size_t i = 0; i < kDestElems; ++i) {
    expectedDestination[i] = 0xDEADBEEFu;
    actualDestination[i] = 0;
  }

  copyHostToDevice(kClientGpuIdx, clientStream, remoteSource.get(),
                   hostExpectedSource.get(), sourceBytes);
  copyHostToDevice(kServerGpuIdx, serverStream, localDestination.get(),
                   hostExpectedDestination.get(), destBytes);

  FlagcxP2pMr remoteMr = 0;
  FlagcxP2pMr localMr = 0;
  ScopedMr remoteMrGuard;
  ScopedMr localMrGuard;

  ASSERT_EQ(flagcxP2pEngineReg(clientEngine,
                               reinterpret_cast<uintptr_t>(remoteSource.get()),
                               sourceBytes, remoteMr),
            0);
  remoteMrGuard.set(clientEngine, remoteMr);

  ASSERT_EQ(
      flagcxP2pEngineReg(serverEngine,
                         reinterpret_cast<uintptr_t>(localDestination.get()),
                         destBytes, localMr),
      0);
  localMrGuard.set(serverEngine, localMr);

  char descBuf[FLAGCX_P2P_DESC_SIZE] = {};
  ASSERT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, remoteMr,
                                       remoteSource.get(), sourceBytes,
                                       descBuf),
            0);

  FlagcxP2pRdmaDesc remoteDesc;
  flagcxP2pDeserializeRdmaDesc(descBuf, &remoteDesc);
  ASSERT_EQ(flagcxP2pEngineUpdateDesc(
                remoteDesc,
                reinterpret_cast<uint64_t>(remoteSource.as<uint32_t>() +
                                           kSrcOffsetElems),
                static_cast<uint32_t>(readBytes)),
            0);

  uint64_t transferId = 0;
  ASSERT_EQ(
      flagcxP2pEngineRead(serverConn, localMr,
                          localDestination.as<uint32_t>() + kDstOffsetElems,
                          readBytes, remoteDesc, &transferId),
      0);
  ASSERT_TRUE(
      pollTransferDone(serverConn, transferId, std::chrono::seconds(10)))
      << "Timed out waiting for retargeted flagcxP2pEngineRead completion";

  copyDeviceToHost(kServerGpuIdx, serverStream, hostActualDestination.get(),
                   localDestination.get(), destBytes);
  for (size_t i = 0; i < kDstOffsetElems; ++i) {
    EXPECT_EQ(actualDestination[i], expectedDestination[i]);
  }
  for (size_t i = 0; i < kReadElems; ++i) {
    EXPECT_EQ(actualDestination[kDstOffsetElems + i],
              expectedSource[kSrcOffsetElems + i]);
  }
  for (size_t i = kDstOffsetElems + kReadElems; i < kDestElems; ++i) {
    EXPECT_EQ(actualDestination[i], expectedDestination[i]);
  }
}

#if defined(USE_ACCL_BAREX) && defined(USE_SHARED_P2P_ENGINE)
TEST_F(FlagcxP2pEngineReadTest,
       SharedBarexRejectsWrongGpuBeforeAndAfterRegistration) {
  const char *transport = std::getenv("FLAGCX_P2P_TRANSPORT");
  if (!transport ||
      (strcasecmp(transport, "accl") && strcasecmp(transport, "barex")))
    GTEST_SKIP() << "Requires FLAGCX_P2P_TRANSPORT=barex";

  constexpr size_t bytes = 4096;
  ScopedAllocation buffer;
  ASSERT_EQ(devHandle->setDevice(kClientGpuIdx), flagcxSuccess);
  buffer.configure(devHandle, kClientGpuIdx, nullptr, flagcxMemDevice);
  ASSERT_EQ(buffer.allocDevice(devHandle, bytes, flagcxMemDevice, nullptr),
            flagcxSuccess);
  const auto addr = reinterpret_cast<uintptr_t>(buffer.get());
  FlagcxP2pMr rejected = 0, accepted = 0;
  ScopedMr guard;
  ASSERT_EQ(flagcxP2pEngineReg(serverEngine, addr, bytes, rejected), -1);
  EXPECT_EQ(rejected, 0u);
  ASSERT_EQ(flagcxP2pEngineReg(clientEngine, addr, bytes, accepted), 0);
  guard.set(clientEngine, accepted);
  EXPECT_EQ(flagcxP2pEngineReg(serverEngine, addr, bytes, rejected), -1);
  EXPECT_EQ(rejected, 0u);
}
#endif

TEST_F(FlagcxP2pEngineReadTest, SharedBarexRefreshesPostHandshakeSegmentTable) {
#if !defined(USE_ACCL_BAREX) || !defined(USE_SHARED_P2P_ENGINE)
  GTEST_SKIP() << "Requires the shared BAREX Engine build";
#else
  const char *transport = std::getenv("FLAGCX_P2P_TRANSPORT");
  if (transport == nullptr || (strcasecmp(transport, "accl") != 0 &&
                               strcasecmp(transport, "barex") != 0))
    GTEST_SKIP() << "Requires FLAGCX_P2P_TRANSPORT=barex";
  if (gpuReadVisibilityUnavailable())
    GTEST_SKIP()
        << "GPU READ visibility flush is unavailable on this transport";

  ASSERT_NO_FATAL_FAILURE(connectViaClientMetadata());
  constexpr size_t kHalfTransfer = 4096;
  constexpr size_t kTransferBytes = 2 * kHalfTransfer;
  const size_t segmentBytes = flagcxBarexRuntimeMrSegmentSize(FLAGCX_PTR_CUDA);
  if (segmentBytes < kHalfTransfer || segmentBytes > (size_t{512} << 20))
    GTEST_SKIP() << "Configured BAREX segment size is unsuitable for this test";

  const size_t allocationBytes = segmentBytes + kHalfTransfer;
  ScopedAllocation remoteSource;
  ScopedAllocation localDestination;
  ScopedAllocation hostExpected;
  ScopedAllocation hostActual;
  allocGpuBufferOnDevice(&remoteSource, allocationBytes, kClientGpuIdx,
                         clientStream);
  allocGpuBufferOnDevice(&localDestination, kTransferBytes, kServerGpuIdx,
                         serverStream);
  allocHostBuffer(&hostExpected, kTransferBytes, kClientGpuIdx, clientStream);
  allocHostBuffer(&hostActual, kTransferBytes, kServerGpuIdx, serverStream);

  for (size_t i = 0; i < kTransferBytes; ++i)
    hostExpected.as<unsigned char>()[i] =
        static_cast<unsigned char>((i * 29 + 7) & 0xff);
  memset(hostActual.get(), 0, kTransferBytes);
  void *remoteRange =
      static_cast<char *>(remoteSource.get()) + segmentBytes - kHalfTransfer;
  copyHostToDevice(kClientGpuIdx, clientStream, remoteRange, hostExpected.get(),
                   kTransferBytes);
  copyHostToDevice(kServerGpuIdx, serverStream, localDestination.get(),
                   hostActual.get(), kTransferBytes);

  FlagcxP2pMr remoteMr = 0;
  FlagcxP2pMr localMr = 0;
  ScopedMr remoteMrGuard;
  ScopedMr localMrGuard;
  ASSERT_EQ(flagcxP2pEngineReg(clientEngine,
                               reinterpret_cast<uintptr_t>(remoteSource.get()),
                               allocationBytes, remoteMr),
            0);
  remoteMrGuard.set(clientEngine, remoteMr);
  ASSERT_EQ(
      flagcxP2pEngineReg(serverEngine,
                         reinterpret_cast<uintptr_t>(localDestination.get()),
                         kTransferBytes, localMr),
      0);
  localMrGuard.set(serverEngine, localMr);

  char descBuf[FLAGCX_P2P_DESC_SIZE] = {};
  ASSERT_EQ(flagcxP2pEnginePrepareDesc(clientEngine, remoteMr, remoteRange,
                                       kTransferBytes, descBuf),
            0);
  FlagcxP2pRdmaDesc remoteDesc;
  flagcxP2pDeserializeRdmaDesc(descBuf, &remoteDesc);
  FlagcxP2pRdmaDesc missingDesc = remoteDesc;
  ++missingDesc.idx;
  if (missingDesc.idx == 0)
    ++missingDesc.idx;
  uint64_t rejectedTransferId = 0;
  EXPECT_EQ(flagcxP2pEngineRead(serverConn, localMr, localDestination.get(),
                                kTransferBytes, missingDesc,
                                &rejectedTransferId),
            -1);
  EXPECT_EQ(rejectedTransferId, 0u);

  // A normal negative dynamic-MR lookup must leave the multiplexed control
  // socket usable for the following valid lookup and data transfer.
  uint64_t transferId = 0;
  ASSERT_EQ(flagcxP2pEngineRead(serverConn, localMr, localDestination.get(),
                                kTransferBytes, remoteDesc, &transferId),
            0);
  ASSERT_TRUE(
      pollTransferDone(serverConn, transferId, std::chrono::seconds(10)));
  copyDeviceToHost(kServerGpuIdx, serverStream, hostActual.get(),
                   localDestination.get(), kTransferBytes);
  EXPECT_EQ(memcmp(hostActual.get(), hostExpected.get(), kTransferBytes), 0);
#endif
}

} // namespace
