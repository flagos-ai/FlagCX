#include "device_api/flagcx_device.h"
#include "gda_proxy_benchmark.h"
#include <cuda_runtime.h>

namespace {
using Clock = PlatformTraits<NvidiaPlatform>::Clock;

FLAGCX_DEVICE_INLINE_DECORATOR uint64_t timestamp() {
  asm volatile("" : : : "memory");
  return Clock::now();
}

FLAGCX_DEVICE_INLINE_DECORATOR uint8_t loadByte(const uint8_t *data) {
  return DeviceAPI::CoopOps::load<uint8_t, Scalar, flagcxDeviceMemoryGlobal,
                                  flagcxDeviceMemoryOrderWeak>(
      DeviceAPI::CoopThread{}, data);
}

FLAGCX_DEVICE_INLINE_DECORATOR void checkPayload(const uint8_t *data,
                                                 size_t peerBytes, int rank,
                                                 int nranks,
                                                 uint64_t *mismatches) {
  flagcxCoopBlock block;
  uint64_t wrong = 0;
  for (size_t i = block.threadRank(); i < peerBytes * nranks;
       i += block.size()) {
    const float wanted = static_cast<float>(
        (i / peerBytes) * 1000 + rank * 100 + (i % peerBytes) / sizeof(float));
    wrong += loadByte(data + i) !=
             reinterpret_cast<const uint8_t *>(&wanted)[i % sizeof(float)];
  }
  DeviceAPI::Atomic::fetchAdd(mismatches, wrong,
                              flagcxDeviceMemoryOrderRelaxed);
}

template <typename Coop>
FLAGCX_DEVICE_INLINE_DECORATOR void
putChunk(flagcxDevNet &net, flagcxTeam team, int peer, const flagcxDevMem &send,
         const flagcxDevMem &recv, size_t srcOffset, size_t dstOffset,
         size_t bytes, bool notify, Coop coop) {
  if (notify)
    net.put(team, peer, recv, dstOffset, send, srcOffset, bytes,
            flagcxDevNet_SignalInc{0}, flagcxDevNet_None{}, coop);
  else
    net.put(team, peer, recv, dstOffset, send, srcOffset, bytes,
            flagcxDevNet_None{}, flagcxDevNet_None{}, coop);
}

template <typename Coop>
__global__ __launch_bounds__(FLAGCX_DEVICE_THREADS_PER_CTA) void alltoall(
    flagcxDevMem send, flagcxDevMem recv, size_t peerBytes, size_t chunkBytes,
    flagcxDevComm comm, uint64_t *mismatches, bool signalEveryChunk,
    uint64_t *elapsedNs) {
  flagcxCoopBlock block;
  flagcxDevNet net(comm, 0);
  const auto team = flagcxTeamWorld(comm);
  const int rank = comm.getRank(), nranks = comm.getSize();
  const unsigned tid = block.threadRank(), producers = block.size();
  const size_t rankOffset = size_t(rank) * peerBytes;
  const size_t chunks = (peerBytes - 1) / chunkBytes + 1;
  const size_t fullWaveChunks = (peerBytes / chunkBytes) / producers * producers;
  const uint64_t expected =
      net.readSignal(0) + (signalEveryChunk ? chunks : 1) * (nranks - 1);
  auto *dst = static_cast<uint8_t *>(recv.getRawPtr());
  auto *src = static_cast<const uint8_t *>(send.getRawPtr());

  if (mismatches) {
    uint64_t checksum = 0;
    for (size_t i = tid; i < peerBytes * nranks; i += producers)
      checksum += loadByte(dst + i);
    asm volatile("" : : "l"(checksum) : "memory");
  }
  DeviceAPI::CoopOps::copy(block._base, dst + rankOffset, src + rankOffset,
                           peerBytes);
  flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> barrier(
      block, flagcxTeamTagWorld{}, net, 0);
  barrier.sync(flagcxDeviceMemoryOrderAcqRel, flagcxDevNetFenceLevel::Relaxed);

  // Core timing excludes self copy, rank barriers and payload validation.
  const uint64_t start = elapsedNs && tid == 0 ? timestamp() : 0;
  block.sync();
  for (int peer = 0; peer < nranks; ++peer) {
    if (peer == rank)
      continue;
    for (size_t first = 0; first < fullWaveChunks; first += producers) {
      const size_t offset = (first + tid) * chunkBytes;
      putChunk(net, team, peer, send, recv, size_t(peer) * peerBytes + offset,
               rankOffset + offset, chunkBytes, signalEveryChunk, Coop{});
      if constexpr (!std::is_same_v<Coop, flagcxCoopBlock>)
        block.sync();
    }
    if (fullWaveChunks != chunks) {
      // A short final chunk or an incomplete wave uses independent puts.
      if (tid < chunks - fullWaveChunks) {
        const size_t offset = (fullWaveChunks + tid) * chunkBytes;
        const size_t remaining = peerBytes - offset;
        putChunk(net, team, peer, send, recv, size_t(peer) * peerBytes + offset,
                 rankOffset + offset, remaining < chunkBytes ? remaining : chunkBytes,
                 signalEveryChunk, flagcxCoopThread{});
      }
      block.sync();
    }
  }
  if (!signalEveryChunk && tid == 0)
    for (int peer = 0; peer < nranks; ++peer)
      if (peer != rank)
        net.signal(team, peer, flagcxDevNet_SignalInc{0}, flagcxCoopThread{});
  net.waitSignal(block, 0, expected);
  net.flush(block);
  if (elapsedNs && tid == 0)
    *elapsedNs = Clock::elapsedNs(start, timestamp());

  block.sync();
  if (mismatches)
    checkPayload(dst, peerBytes, rank, nranks, mismatches);
  barrier.sync(flagcxDeviceMemoryOrderAcqRel, flagcxDevNetFenceLevel::Relaxed);
}
} // namespace

flagcxResult_t launchGdaProxyAlltoAll(
    flagcxDevMem_t send, flagcxDevMem_t recv, size_t bytesPerPeer,
    size_t chunkBytes, flagcxDevComm_t comm, flagcxStream_t stream,
    uint64_t *mismatches, unsigned producers, bool signalEveryChunk,
    uint64_t *elapsedNs, GdaProxyPutScope putScope) {
  if (!send || !recv || !comm || !stream || !bytesPerPeer || !chunkBytes ||
      comm->contextCount != 1 || !producers ||
      producers > FLAGCX_DEVICE_THREADS_PER_CTA || (mismatches && elapsedNs))
    return flagcxInvalidArgument;
  const auto cudaStream = *reinterpret_cast<cudaStream_t *>(stream);
  auto launch = [&](auto coop) {
    alltoall<decltype(coop)><<<1, producers, 0, cudaStream>>>(
        flagcxDevMem(*send), flagcxDevMem(*recv), bytesPerPeer, chunkBytes,
        flagcxDevComm(*comm), mismatches, signalEveryChunk, elapsedNs);
  };
  switch (putScope) {
    case GdaProxyPutScope::Thread:
      launch(flagcxCoopThread{});
      break;
    case GdaProxyPutScope::Warp:
      launch(flagcxCoopWarp{});
      break;
    case GdaProxyPutScope::Block:
      launch(flagcxCoopBlock{});
      break;
    default:
      return flagcxInvalidArgument;
  }
  return cudaGetLastError() == cudaSuccess ? flagcxSuccess
                                           : flagcxUnhandledDeviceError;
}
