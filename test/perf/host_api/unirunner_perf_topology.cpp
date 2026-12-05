// Runtime-only inventory and MPI bootstrap preflight for the CI perf suite.
#include "adaptor.h"
#include "flagcx.h"
#include <cstdio>
#include <cstring>
#include <mpi.h>
#include <unistd.h>

int main(int argc, char **argv) {
  if (argc == 2 && strcmp(argv[1], "--mpi") == 0) {
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS)
      return 1;
    int rank = 0, ranks = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    char hostname[256] = {};
    if (gethostname(hostname, sizeof(hostname) - 1) != 0)
      MPI_Abort(MPI_COMM_WORLD, 1);
    MPI_Barrier(MPI_COMM_WORLD);
    printf("FLAGCX_PERF_BOOTSTRAP "
           "{\"rank\":%d,\"ranks\":%d,\"hostname\":\"%s\"}\n",
           rank, ranks, hostname);
    fflush(stdout);
    return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
  }
  flagcxDeviceHandle_t handle = nullptr;
  if (flagcxDeviceHandleInit(&handle) != flagcxSuccess)
    return 1;
  int count = 0;
  char buses[8][32] = {};
  bool valid = handle->getDeviceCount(&count) == flagcxSuccess && count == 8;
  for (int device = 0; valid && device < count; ++device)
    valid = handle->setDevice(device) == flagcxSuccess &&
            deviceAdaptor->getDevicePciBusId(
                buses[device], sizeof(buses[device]), device) == flagcxSuccess;
  if (flagcxDeviceHandleFree(handle) != flagcxSuccess || !valid)
    return 1;
  printf("FLAGCX_PERF_DEVICES {\"devices\":[");
  for (int device = 0; device < count; ++device)
    printf("%s{\"ordinal\":%d,\"pci\":\"%s\"}", device ? "," : "", device,
           buses[device]);
  printf("]}\n");
  return 0;
}
