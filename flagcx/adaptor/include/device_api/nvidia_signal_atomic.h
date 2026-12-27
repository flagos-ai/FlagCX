/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#pragma once

#include <cuda_runtime_api.h>
#include <new>
#include <vector>

// Only a failed PCI lookup can mean the peer is hidden by CUDA_VISIBLE_DEVICES.
// Preserve unrelated errors for the caller and report them to the other ranks.
static flagcxResult_t nvidiaSignalProbeError(cudaError_t error, bool lookup) {
  if (error != cudaErrorNotSupported &&
      !(lookup && error == cudaErrorInvalidDevice)) {
    WARN("Signal atomic query failed: %s", cudaGetErrorString(error));
    return flagcxUnhandledDeviceError;
  }
  cudaError_t pending = cudaPeekAtLastError();
  if (pending == error)
    pending = cudaGetLastError();
  return pending == cudaSuccess || pending == error
             ? flagcxSuccess
             : flagcxUnhandledDeviceError;
}

static flagcxResult_t
nvidiaSignalAtomicSupport(flagcxComm_t comm, bool hostMapped, bool *supported) {
  const int source = comm->deviceOrdinal;
  *supported = false;
  // Do not consume an earlier error, even if it matches a probe error.
  flagcxResult_t status = cudaPeekAtLastError() == cudaSuccess
                              ? flagcxSuccess
                              : flagcxUnhandledDeviceError;
  if (hostMapped) {
    if (status != flagcxSuccess || !comm->deviceOrdinalValid)
      return status;
    int native = 0;
    cudaError_t error = cudaDeviceGetAttribute(
        &native, cudaDevAttrHostNativeAtomicSupported, source);
    if (error != cudaSuccess)
      return nvidiaSignalProbeError(error, false);
    *supported = native != 0;
    return flagcxSuccess;
  }

  // Device ordinals are process-local. All ranks exchange PCI addresses,
  // including ranks that cannot participate in the direct path.
  struct Address {
    char pci[32];
  };
  std::vector<Address> addresses;
  try {
    addresses.resize(comm->nranks);
  } catch (const std::bad_alloc &) {
    status = flagcxSystemError;
  }
  flagcxResult_t common = flagcxSuccess;
  FLAGCXCHECK(flagcxConvergeBootstrapStatus(comm, status, &common));
  if (common != flagcxSuccess)
    return common;

  // An optional plugin callback may be absent. Publish an empty address
  // so every rank participates in the exchange and falls back together.
  auto &mine = addresses[comm->rank];
  if (comm->deviceOrdinalValid && deviceAdaptor->getDevicePciBusId)
    status =
        deviceAdaptor->getDevicePciBusId(mine.pci, sizeof(mine.pci), source);
  if (status != flagcxSuccess)
    mine.pci[0] = 0;
  FLAGCXCHECK(bootstrapCollAllGather(comm->bootstrap, addresses.data(),
                                     sizeof(Address)));
  if (status != flagcxSuccess || !mine.pci[0])
    return status;

  for (int rank = 0; rank < comm->nranks; ++rank) {
    if (rank == comm->rank)
      continue;
    const char *pci = addresses[rank].pci;
    if (!pci[0])
      return flagcxSuccess;
    int target = -1;
    cudaError_t error = cudaDeviceGetByPCIBusId(&target, pci);
    if (error != cudaSuccess)
      return nvidiaSignalProbeError(error, true);
    if (target == source)
      return flagcxSuccess;
    int native = 0;
    error = cudaDeviceGetP2PAttribute(
        &native, cudaDevP2PAttrNativeAtomicSupported, source, target);
    if (error != cudaSuccess)
      return nvidiaSignalProbeError(error, false);
    if (!native)
      return flagcxSuccess;
  }
  *supported = true;
  return flagcxSuccess;
}
