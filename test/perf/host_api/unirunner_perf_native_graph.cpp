// Initialize/destroy the real native communicator to export/import graphs.
// No native GPU collective or performance measurement is executed here.
#include "adaptor.h"
#include "flagcx.h"
#include "global_comm.h"
#include <cstdio>
#include <cstdlib>
#include <mpi.h>
#include <unistd.h>

namespace {
void agree(bool success, const char *stage) {
  int valid = success ? 1 : 0;
  if (MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN,
                    MPI_COMM_WORLD) != MPI_SUCCESS ||
      !valid) {
    fprintf(stderr, "Native graph initialization failed at %s\n", stage);
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
  }
}
} // namespace

int main(int argc, char **argv) {
  if (MPI_Init(&argc, &argv) != MPI_SUCCESS)
    return 1;
  int rank = -1, ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  agree(ranks == 8 && rank >= 0 && rank < 8, "eight-rank world");
  flagcxDeviceHandle_t device = nullptr;
  agree(flagcxDeviceHandleInit(&device) == flagcxSuccess, "device handle");
  int count = 0;
  agree(device->getDeviceCount(&count) == flagcxSuccess && count == 4,
        "four visible devices per node");
  agree(device->setDevice(rank % 4) == flagcxSuccess, "set device");
  char pci[32] = {};
  agree(deviceAdaptor->getDevicePciBusId(pci, sizeof(pci), rank % 4) ==
            flagcxSuccess,
        "GPU PCI identity");
  flagcxUniqueId id = {};
  agree(rank != 0 || flagcxGetUniqueId(&id) == flagcxSuccess, "unique ID");
  agree(MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD) == MPI_SUCCESS,
        "broadcast ID");
  flagcxComm_t comm = nullptr;
  agree(flagcxCommInitRank(&comm, ranks, &id, rank) == flagcxSuccess,
        "native communicator");
  agree(comm && comm->commType == flagcxCommunicatorHomo &&
            comm->homoRanks == 8 && comm->localRanks == 4,
        "native simulated 4+4 mapping");
  agree(flagcxCommDestroy(comm) == flagcxSuccess, "destroy communicator");
  agree(flagcxDeviceHandleFree(device) == flagcxSuccess, "release device");
  printf("FLAGCX_NATIVE_GRAPH_INIT {\"rank\":%d,\"node\":%d,\"pid\":%ld,"
         "\"pci\":\"%s\",\"ranks\":8,\"local_ranks\":4,\"native\":true}\n",
         rank, rank / 4, static_cast<long>(getpid()), pci);
  fflush(stdout);
  return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
}
