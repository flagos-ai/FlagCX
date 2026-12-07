// Independent, bounded NET reachability probe. --device additionally validates
// a GPU allocation/MR and checks the received bytes after device visibility.
#include "adaptor.h"
#include "flagcx_net.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mpi.h>
#include <thread>
#include <vector>

namespace {
int rank = -1;
auto deadline = std::chrono::steady_clock::now();

void check(flagcxResult_t result) {
  if (result != flagcxSuccess && result != flagcxInProgress) {
    fprintf(stderr, "NET pair rank %d failed: %d\n", rank, result);
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
  }
  if (std::chrono::steady_clock::now() >= deadline) {
    fprintf(stderr, "NET pair rank %d deadline expired\n", rank);
    MPI_Abort(MPI_COMM_WORLD, 124);
    std::abort();
  }
}

struct Identity {
  char name[128];
  uint64_t guid;
  int port;
  char gpu[32];
};
} // namespace

int main(int argc, char **argv) {
  if (MPI_Init(&argc, &argv) != MPI_SUCCESS)
    return 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  int ranks = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  const char *hca = nullptr;
  int sender = -1, port = 0, device = -1;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (strcmp(argv[i], "--hca") == 0)
      hca = argv[i + 1];
    else if (strcmp(argv[i], "--sender") == 0)
      sender = atoi(argv[i + 1]);
    else if (strcmp(argv[i], "--port") == 0)
      port = atoi(argv[i + 1]);
    else if (strcmp(argv[i], "--device") == 0)
      device = atoi(argv[i + 1]);
    else
      MPI_Abort(MPI_COMM_WORLD, 2);
  }
  if (ranks != 2 || hca == nullptr || (sender != 0 && sender != 1) || port < 1)
    MPI_Abort(MPI_COMM_WORLD, 2);
  deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  flagcxDeviceHandle_t deviceHandle = nullptr;
  if (device >= 0) {
    check(flagcxDeviceHandleInit(&deviceHandle));
    check(deviceHandle->setDevice(device));
  }
  auto *net = getNetAdaptor(RDMA);
  if (net == nullptr)
    MPI_Abort(MPI_COMM_WORLD, 1);
  check(net->init());
  int devices = 0, selected = -1;
  check(net->devices(&devices));
  flagcxNetProperties_t props = {};
  for (int dev = 0; dev < devices; ++dev) {
    flagcxNetProperties_t candidate = {};
    check(net->getProperties(dev, &candidate));
    if (candidate.name != nullptr && strcmp(candidate.name, hca) == 0 &&
        candidate.port == port) {
      selected = dev;
      props = candidate;
      break;
    }
  }
  const int pointerType = device >= 0 ? FLAGCX_PTR_CUDA : FLAGCX_PTR_HOST;
  if (selected < 0 || props.guid == 0 || !(props.ptrSupport & pointerType))
    MPI_Abort(MPI_COMM_WORLD, 1);
  Identity own = {};
  snprintf(own.name, sizeof(own.name), "%s", hca);
  own.guid = props.guid;
  own.port = props.port;
  if (device >= 0)
    check(deviceAdaptor->getDevicePciBusId(own.gpu, sizeof(own.gpu), device));
  Identity identities[2] = {};
  MPI_Allgather(&own, sizeof(own), MPI_BYTE, identities, sizeof(own), MPI_BYTE,
                MPI_COMM_WORLD);
  char handle[FLAGCX_NET_HANDLE_MAXSIZE] = {};
  void *listener = nullptr, *comm = nullptr;
  if (rank != sender)
    check(net->listen(selected, handle, &listener));
  MPI_Bcast(handle, sizeof(handle), MPI_BYTE, 1 - sender, MPI_COMM_WORLD);
  while (comm == nullptr) {
    check(rank == sender ? net->connect(selected, handle, &comm)
                         : net->accept(listener, &comm));
    std::this_thread::yield();
  }
  constexpr size_t bytes = 65536;
  std::vector<unsigned char> data(bytes, 0);
  if (rank == sender) {
    for (size_t i = 0; i < bytes; ++i)
      data[i] = static_cast<unsigned char>((i * 17 + sender * 31 + 1) % 251);
  }
  void *mr = nullptr, *deviceBuffer = nullptr;
  if (device >= 0) {
    check(deviceAdaptor->gdrMemAlloc(&deviceBuffer, bytes, nullptr));
    check(deviceAdaptor->deviceMemcpy(deviceBuffer, data.data(), bytes,
                                      flagcxMemcpyHostToDevice, nullptr,
                                      nullptr));
  }
  void *request = nullptr, *buffer = device >= 0 ? deviceBuffer : data.data();
  check(net->regMr(comm, buffer, bytes, pointerType, 0, &mr));
  size_t length = bytes;
  int tag = 771;
  while (request == nullptr) {
    check(rank == sender
              ? net->isend(comm, buffer, bytes, tag, mr, nullptr, &request)
              : net->irecv(comm, 1, &buffer, &length, &tag, &mr, nullptr,
                           &request));
    std::this_thread::yield();
  }
  int done = 0, received = 0;
  while (!done) {
    check(net->test(request, &done, &received));
    std::this_thread::yield();
  }
  int valid = 1;
  if (rank != sender) {
    if (device >= 0) {
      if (net->iflush == nullptr)
        MPI_Abort(MPI_COMM_WORLD, 1);
      request = nullptr;
      int flushBytes = static_cast<int>(bytes), flushed = 0;
      check(net->iflush(comm, 1, &buffer, &flushBytes, &mr, &request));
      done = request == nullptr;
      while (!done) {
        check(net->test(request, &done, &flushed));
        std::this_thread::yield();
      }
      check(deviceAdaptor->deviceSynchronize());
      check(deviceAdaptor->deviceMemcpy(data.data(), buffer, bytes,
                                        flagcxMemcpyDeviceToHost, nullptr,
                                        nullptr));
    }
    valid = received == static_cast<int>(bytes);
    for (size_t i = 0; i < bytes && valid; ++i)
      valid = data[i] ==
              static_cast<unsigned char>((i * 17 + sender * 31 + 1) % 251);
  }
  MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!valid)
    MPI_Abort(MPI_COMM_WORLD, 1);
  check(net->deregMr(comm, mr));
  check(rank == sender ? net->closeSend(comm) : net->closeRecv(comm));
  if (listener != nullptr)
    check(net->closeListen(listener));
  if (deviceBuffer != nullptr)
    check(deviceAdaptor->gdrMemFree(deviceBuffer, nullptr));
  if (deviceHandle != nullptr)
    check(flagcxDeviceHandleFree(deviceHandle));
  if (rank == 0) {
    auto &src = identities[sender];
    auto &dst = identities[1 - sender];
    printf("FLAGCX_PERF_NET_PAIR {\"sender\":%d,\"send_hca\":\"%s\","
           "\"recv_hca\":\"%s\",\"send_guid\":\"%llu\","
           "\"recv_guid\":\"%llu\",\"send_port\":%d,\"recv_port\":%d,"
           "\"bytes\":65536,\"memory\":\"%s\",\"send_gpu_pci\":\"%s\","
           "\"recv_gpu_pci\":\"%s\",\"verified\":true}\n",
           sender, src.name, dst.name,
           static_cast<unsigned long long>(src.guid),
           static_cast<unsigned long long>(dst.guid), src.port, dst.port,
           device >= 0 ? "device" : "host", src.gpu, dst.gpu);
    fflush(stdout);
  }
  return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
}
