#include "device_api/flagcx_device.h"
#include "gda_proxy_benchmark.h"
#include <cuda_runtime.h>

namespace {
__global__ void alltoall(flagcxDevMem send, flagcxDevMem recv,
                       size_t bytesPerPeer, size_t chunkBytes,
                       flagcxDevComm comm, uint64_t *mismatches,
                       bool signalEveryChunk) {
  flagcxCoopBlock block;
  flagcxDevNet net(comm, 0);
  const int rank = comm.getRank(), nranks = comm.getSize();
  const auto team = flagcxTeamWorld(comm);
  const size_t rankOffset = static_cast<size_t>(rank) * bytesPerPeer;
  const uint64_t before = net.readSignal(0);
  const uint64_t chunks = (bytesPerPeer - 1) / chunkBytes + 1;
  const uint64_t expected = before +
      (signalEveryChunk ? chunks : 1) * (nranks - 1);
  auto *dst = static_cast<uint8_t *>(recv.getRawPtr());
  auto *src = static_cast<const uint8_t *>(send.getRawPtr());

  // Warm ordinary GPU loads before the notification visibility check.
  if (mismatches) {
    uint64_t checksum = 0;
    for (size_t i = block.threadRank(); i < bytesPerPeer * nranks;
         i += block.size())
      checksum += DeviceAPI::CoopOps::load<uint8_t, Scalar,
          flagcxDeviceMemoryGlobal, flagcxDeviceMemoryOrderWeak>(
              DeviceAPI::CoopThread{}, dst + i);
    // Keep the loads observable without changing the mismatch counter.
    asm volatile("" : : "l"(checksum) : "memory");
  }
  DeviceAPI::CoopOps::copy(block._base, dst + rankOffset, src + rankOffset,
                          bytesPerPeer);
  block.sync();
  flagcxDevBarrier<flagcxTeamTagWorld, flagcxCoopBlock> barrier(
      block, flagcxTeamTagWorld{}, net, 0);
  barrier.sync(flagcxDeviceMemoryOrderAcqRel, flagcxDevNetFenceLevel::Relaxed);
  // All producers share context 0 and the peer QP, with GPU-scope protection.
  const unsigned tid = block.threadRank();
  const unsigned producers = block.size();
  // Each wave submits one independent put per active thread to the peer QP.
  for (int peer = 0; peer < nranks; ++peer) {
    if (peer == rank)
      continue;
    for (uint64_t first = 0; first < chunks; first += producers) {
      const unsigned active = static_cast<unsigned>(
          chunks - first < producers ? chunks - first : producers);
      const uint64_t task = first + tid;
      const size_t offset = task < chunks ? task * chunkBytes : 0;
      const size_t remaining = bytesPerPeer - offset;
      const size_t bytes = remaining < chunkBytes ? remaining : chunkBytes;
      if (net.context().useGda && active == producers) {
        if (signalEveryChunk)
          DefaultNetProvider<NvidiaPlatform>::putBatch(
              net.context(), net, team._teamBase, peer, recv._winBase,
              rankOffset + offset, send._winBase,
              size_t(peer) * bytesPerPeer + offset, bytes,
              flagcxDevNet_SignalInc{0}, block._base);
        else
          DefaultNetProvider<NvidiaPlatform>::putBatch(
              net.context(), net, team._teamBase, peer, recv._winBase,
              rankOffset + offset, send._winBase,
              size_t(peer) * bytesPerPeer + offset, bytes,
              flagcxDevNet_None{}, block._base);
      } else {
        // Proxy and partial GDA batches issue one put per active thread.
        if (tid < active) {
          if (signalEveryChunk)
            net.put(team, peer, recv, rankOffset + offset, send,
                    size_t(peer) * bytesPerPeer + offset, bytes,
                    flagcxDevNet_SignalInc{0}, flagcxDevNet_None{},
                    flagcxCoopThread{});
          else
            net.put(team, peer, recv, rankOffset + offset, send,
                    size_t(peer) * bytesPerPeer + offset, bytes,
                    flagcxDevNet_None{}, flagcxDevNet_None{},
                    flagcxCoopThread{});
        }
        block.sync();
      }
    }
  }
  block.sync();
  if (!signalEveryChunk && tid == 0) {
    for (int peer = 0; peer < nranks; ++peer)
      if (peer != rank)
        net.signal(team, peer, flagcxDevNet_SignalInc{0},
                   flagcxCoopThread{});
  }
  block.sync();
  net.waitSignal(block, 0, expected);
  if (mismatches) {
    uint64_t wrong = 0;
    for (size_t i = block.threadRank(); i < bytesPerPeer * nranks;
         i += block.size()) {
      const int source = i / bytesPerPeer;
      const size_t element = (i % bytesPerPeer) / sizeof(float);
      const float wanted = static_cast<float>(source * 1000 + rank * 100 +
                                               static_cast<int>(element));
      const uint8_t expectedByte =
          reinterpret_cast<const uint8_t *>(&wanted)[i % sizeof(float)];
      const uint8_t actual = DeviceAPI::CoopOps::load<uint8_t, Scalar,
          flagcxDeviceMemoryGlobal, flagcxDeviceMemoryOrderWeak>(
              DeviceAPI::CoopThread{}, dst + i);
      wrong += actual != expectedByte;
    }
    DeviceAPI::Atomic::fetchAdd(mismatches, wrong,
                                flagcxDeviceMemoryOrderRelaxed);
  }
  net.flush(block);
  barrier.sync(flagcxDeviceMemoryOrderAcqRel, flagcxDevNetFenceLevel::Relaxed);
}
} // namespace

flagcxResult_t launchGdaProxyAlltoAll(flagcxDevMem_t send,
                                    flagcxDevMem_t recv,
                                    size_t bytesPerPeer, size_t chunkBytes,
                                    flagcxDevComm_t comm,
                                    flagcxStream_t stream,
                                    uint64_t *mismatches, unsigned producers,
                                    bool signalEveryChunk) {
  if (!send || !recv || !comm || !stream || !bytesPerPeer || !chunkBytes ||
      comm->contextCount != 1 || !producers ||
      producers > FLAGCX_DEVICE_THREADS_PER_CTA)
    return flagcxInvalidArgument;
  alltoall<<<1, producers, 0,
             *reinterpret_cast<cudaStream_t *>(stream)>>>(
      flagcxDevMem(*send), flagcxDevMem(*recv), bytesPerPeer, chunkBytes,
      flagcxDevComm(*comm), mismatches, signalEveryChunk);
  return cudaGetLastError() == cudaSuccess ? flagcxSuccess
                                         : flagcxUnhandledDeviceError;
}
