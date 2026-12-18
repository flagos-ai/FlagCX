/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#ifndef FLAGCX_TEST_DEVICE_API_INTER_TOPOLOGY_H_
#define FLAGCX_TEST_DEVICE_API_INTER_TOPOLOGY_H_

#include <cstdio>
#include <mpi.h>

// The INTER kernels compute peers as node * intraSize + intraRank.
// Check logical FlagCX nodes, including multiple logical nodes on one host.
inline bool flagcxTestInterTopology(MPI_Comm group, int intraSize,
                                    int intraRank) {
  int rank, size, low, high;
  MPI_Comm_rank(group, &rank);
  MPI_Comm_size(group, &size);
  MPI_Allreduce(&intraSize, &low, 1, MPI_INT, MPI_MIN, group);
  MPI_Allreduce(&intraSize, &high, 1, MPI_INT, MPI_MAX, group);

  const char *reason = nullptr;
  if (low <= 0 || low > size)
    reason = "invalid_intra_size";
  else if (low != high)
    reason = "non_uniform_intra_size";
  else if (size % low != 0)
    reason = "invalid_intra_size";
  else if (low == size)
    reason = "insufficient_nodes";
  else if (intraRank != rank % low)
    reason = "invalid_rank_mapping";

  if (reason)
    std::fprintf(stderr,
                 "[rank %d] INTER topology FAIL reason=%s totalRanks=%d "
                 "intraRank=%d intraSize=%d minIntraSize=%d maxIntraSize=%d\n",
                 rank, reason, size, intraRank, intraSize, low, high);

  // Even ranks in other split groups must take the same exit: the session
  // and the tests perform subsequent collectives on MPI_COMM_WORLD.
  int valid = reason == nullptr;
  MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  return valid != 0;
}

// Both scalar IR drivers return the context flag and device intraSize in S1.
inline bool flagcxTestInterReady(MPI_Comm group, int intraSize, int net,
                                 int deviceSize) {
  int rank;
  MPI_Comm_rank(group, &rank);
  int ready = net == 1 && deviceSize == intraSize;
  if (!ready)
    std::fprintf(
        stderr, "[rank %d] S1 reason=%s net=%d intraSize=%d deviceSize=%d\n",
        rank, net != 1 ? "missing_net_context" : "device_topology_mismatch",
        net, intraSize, deviceSize);
  MPI_Allreduce(MPI_IN_PLACE, &ready, 1, MPI_INT, MPI_MIN, group);
  std::printf("[rank %d] S1  DevNetGetFromCommS: %s (intraSize=%d)\n", rank,
              ready ? "PASS" : "FAIL", deviceSize);
  return ready != 0;
}

#endif
