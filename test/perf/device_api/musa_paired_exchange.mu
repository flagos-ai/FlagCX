/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#include "device_api/flagcx_device.h"
#include "device_api_test_session.hpp"
#include "flagcx.h"
#include <array>
#include <musa_runtime.h>
#include <vector>

namespace {
constexpr int kCapacity = 4096;
constexpr int kHeader = 16;
constexpr unsigned char kUnused = 0xdf;

__host__ __device__ int packetSize(int frame, int rank) {
  switch ((frame + rank) % 3) {
    case 0:
      return kCapacity;
    case 1:
      return kHeader;
    default:
      return kHeader + 128;
  }
}

__host__ __device__ unsigned char packetByte(int frame, int rank, int byte) {
  return (frame * 17 + rank * 13 + byte) % 211;
}

__global__ void writePacket(unsigned char *send, const int *frame, int rank) {
  int bytes = packetSize(*frame, rank);
  for (int i = threadIdx.x; i < bytes; i += blockDim.x)
    send[i] = packetByte(*frame, rank, i);
}

__global__ void postCredit(flagcxDevComm comm, int peer) {
  flagcxDevNet net(comm, 0);
  if (threadIdx.x == 0)
    flagcxDevNetPairedExchange{net, flagcxTeamWorld(comm), peer, 0, 1}
        .postReceiveCredit();
}

__global__ void exchangePacket(flagcxDevComm comm, flagcxDevMem send,
                               flagcxDevMem recv, const int *frame, int peer) {
  flagcxDevNet net(comm, 0);
  flagcxDevNetPairedExchange{net, flagcxTeamWorld(comm), peer, 0, 1}.exchange(
      recv, 0, send, 0, packetSize(*frame, comm.getRank()));
}

flagcxResult_t checkMusa(musaError_t status) {
  if (status == musaSuccess)
    return flagcxSuccess;
  std::fprintf(stderr, "%s\n", musaGetErrorString(status));
  return flagcxUnhandledDeviceError;
}

struct ReplayGraph {
  musaGraph_t graph = nullptr;
  musaGraphExec_t executable = nullptr;
  ~ReplayGraph() {
    if (executable)
      musaGraphExecDestroy(executable);
    if (graph)
      musaGraphDestroy(graph);
  }
};

int run(int argc, char **argv, DeviceApiTestSession &session) {
  MPI_Init(&argc, &argv);
  int rank, world;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world);

  MPI_Comm local;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL,
                      &local);
  int localRank, localSize;
  MPI_Comm_rank(local, &localRank);
  MPI_Comm_size(local, &localSize);
  int leader = rank;
  MPI_Bcast(&leader, 1, MPI_INT, 0, local);
  const std::array<int, 3> placement{leader, localRank, localSize};
  std::vector<std::array<int, 3>> all(world);
  MPI_Allgather(placement.data(), 3, MPI_INT, all.data(), 3, MPI_INT,
                MPI_COMM_WORLD);
  MPI_Comm_free(&local);
  int peer = -1, matches = 0;
  for (int i = 0; i < world; ++i) {
    if (all[i][0] != leader && all[i][1] == localRank &&
        all[i][2] == localSize) {
      peer = i;
      ++matches;
    }
  }
  if (world != 2 * localSize || matches != 1)
    std::fprintf(stderr, "Run on two nodes with the same MPI ranks per node.\n");
  session.check(world == 2 * localSize && matches == 1 ? flagcxSuccess
                                                       : flagcxInvalidArgument);

  auto &device = session.devHandle;
  session.check(flagcxDeviceHandleInit(&device));
  int devices = 0;
  session.check(device->getDeviceCount(&devices));
  session.check(localSize <= devices ? flagcxSuccess : flagcxInvalidArgument);
  session.check(device->setDevice(localRank));
  flagcxUniqueId id;
  session.check(rank == 0 ? flagcxGetUniqueId(&id) : flagcxSuccess);
  MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
  session.checkInit(flagcxCommInitRank(&session.comm, world, &id, rank));

  flagcxDevCommRequirements req = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  req.interForceEnable = true;
  req.interContextCount = 1;
  req.interSignalCount = 2;
  session.check(flagcxDevCommCreate(session.comm, &req, &session.devComm));
  session.check(device->streamCreate(&session.stream));
  session.check(flagcxMemAlloc(&session.sendBuff, kCapacity, flagcxMemCCL));
  session.check(flagcxMemAlloc(&session.recvBuff, kCapacity, flagcxMemCCL));
  session.check(flagcxCommWindowRegister(session.comm, session.sendBuff,
                                         kCapacity, &session.sendWin,
                                         FLAGCX_WIN_ASYMMETRIC, flagcxMemCCL));
  session.check(flagcxCommWindowRegister(session.comm, session.recvBuff,
                                         kCapacity, &session.recvWin,
                                         FLAGCX_WIN_ASYMMETRIC, flagcxMemCCL));
  session.check(flagcxDevMemCreate(session.comm, session.sendBuff, kCapacity,
                                  session.sendWin, &session.sendMem));
  session.check(flagcxDevMemCreate(session.comm, session.recvBuff, kCapacity,
                                  session.recvWin, &session.recvMem));
  session.check(device->deviceMalloc(reinterpret_cast<void **>(&session.devResults),
                                     sizeof(int), flagcxMemDevice, nullptr));

  const flagcxDevComm comm(*session.devComm);
  const flagcxDevMem send(*session.sendMem);
  const flagcxDevMem recv(*session.recvMem);
  auto *sendBytes = static_cast<unsigned char *>(session.sendBuff);
  auto *frameOnDevice = session.devResults;
  auto stream = *reinterpret_cast<musaStream_t *>(session.stream);
  auto launch = [&] {
    postCredit<<<1, 32, 0, stream>>>(comm, peer);
    writePacket<<<1, 128, 0, stream>>>(sendBytes, frameOnDevice, rank);
    exchangePacket<<<1, 128, 0, stream>>>(comm, send, recv, frameOnDevice, peer);
    return musaGetLastError();
  };
  ReplayGraph graph;
  for (int frame = 0; frame < 8; ++frame) {
    session.check(checkMusa(musaMemcpyAsync(frameOnDevice, &frame, sizeof(frame),
                                           musaMemcpyHostToDevice, stream)));
    session.check(checkMusa(musaMemsetAsync(session.recvBuff, kUnused, kCapacity,
                                           stream)));
    if (frame == 0) {
      session.check(checkMusa(launch()));
    } else {
      if (frame == 1) {
        session.check(checkMusa(
            musaStreamBeginCapture(stream, musaStreamCaptureModeThreadLocal)));
        const auto launchStatus = launch();
        const auto captureStatus = musaStreamEndCapture(stream, &graph.graph);
        session.check(checkMusa(launchStatus));
        session.check(checkMusa(captureStatus));
        session.check(checkMusa(musaGraphInstantiate(
            &graph.executable, graph.graph, nullptr, nullptr, 0)));
      }
      session.check(checkMusa(musaGraphLaunch(graph.executable, stream)));
    }
    std::array<unsigned char, kCapacity> actual{};
    session.check(checkMusa(musaMemcpyAsync(actual.data(), session.recvBuff,
                                           actual.size(), musaMemcpyDeviceToHost,
                                           stream)));
    session.check(checkMusa(musaStreamSynchronize(stream)));
    bool correct = true;
    const int bytes = packetSize(frame, peer);
    for (int i = 0; i < kCapacity; ++i) {
      const unsigned char want = i < bytes ? packetByte(frame, peer, i) : kUnused;
      if (actual[i] != want) {
        std::fprintf(stderr, "Rank %d frame %d byte %d got %u expected %u\n",
                     rank, frame, i, actual[i], want);
        correct = false;
        break;
      }
    }
    session.check(correct ? flagcxSuccess : flagcxUnhandledDeviceError);
  }
  if (rank == 0)
    std::printf("Paired window exchange passed on %d ranks, 7 Graph replays\n",
                world);
  return 0;
}
} // namespace

int main(int argc, char **argv) { return deviceApiTestMain(argc, argv, run); }
