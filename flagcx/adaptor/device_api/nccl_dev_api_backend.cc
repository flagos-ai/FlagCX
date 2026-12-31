/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * NCCL (vendor) Device API backend for flagcxDevComm lifecycle.
 * Linked when FLAGCX_COMM_TRAITS_CCL is defined (NCCL >= 2.29).
 ************************************************************************/

#include "adaptor.h"
#include "dev_api_backend.h"
#include "device_api/flagcx_device.h"
#include "device_api/gin_dev_api_cache.h"
#include "vendor_dev_mem.h"

static flagcxResult_t
ncclDevApiCommCreate(flagcxComm_t comm,
                     const struct flagcxDevCommRequirements *reqs,
                     size_t reqsSize, flagcxDevComm_t devComm) {
  // Keep the existing CCL adaptor ABI unchanged; it consumes only the frozen
  // requirements prefix.
  (void)reqsSize;
  flagcxInnerComm_t innerComm = comm->homoComm;
  if (innerComm == nullptr ||
      cclAdaptors[flagcxCCLAdaptorDevice]->devCommCreate == NULL) {
    return flagcxInternalError;
  }

  flagcxInnerDevComm_t innerDevComm = nullptr;
  flagcxResult_t ret = cclAdaptors[flagcxCCLAdaptorDevice]->devCommCreate(
      innerComm, reqs, &innerDevComm);
  if (ret != flagcxSuccess) {
    return ret;
  }

  devComm->devComm = innerDevComm;
  // The native GIN allocation uses these limits. Keep them in the existing
  // wrapper fields so IR can validate both actions before copying data.
  devComm->signalCount = reqs->interSignalCount;
  devComm->counterCount = reqs->interCounterCount;

  // Populate inter-node peer info so kernels know to use GIN transport path.
  // Derive from uniform node layout: nNodes = nranks / localRanks.
  int nRanks = comm->nranks;
  int localRanks = comm->localRanks;

  if (localRanks > 0 && nRanks > localRanks) {
    int nNodes = nRanks / localRanks;
    devComm->nInterPeers = nNodes - 1;
    devComm->teamRank = comm->rank / localRanks;
    devComm->nTeamRanks = nNodes;
  }

  return flagcxSuccess;
}

static flagcxResult_t ncclDevApiCommDestroy(flagcxComm_t comm,
                                            flagcxDevComm_t devComm) {
  if (comm != nullptr && devComm->devComm != nullptr) {
    flagcxInnerComm_t innerComm = comm->homoComm;
    if (innerComm != nullptr &&
        cclAdaptors[flagcxCCLAdaptorDevice]->devCommDestroy != NULL) {
      flagcxResult_t result =
          cclAdaptors[flagcxCCLAdaptorDevice]->devCommDestroy(innerComm,
                                                              devComm->devComm);
      if (result != flagcxSuccess)
        return result;
      devComm->devComm = nullptr;
    }
  }
  return flagcxSuccess;
}

static flagcxResult_t ncclCommCleanup(flagcxComm_t comm) {
  (void)comm;
  return flagcxSuccess;
}

static struct flagcxDevApiBackend ncclBackend = {
    .name = "nccl",
    .devCommCreate = ncclDevApiCommCreate,
    .devCommDestroy = ncclDevApiCommDestroy,
    .devMemCreate = flagcxVendorDevMemCreate,
    .devMemDestroy = flagcxVendorDevMemDestroy,
    .devCommGetDevicePtr = flagcxGetGinCommCache,
    .devCommFreeDevicePtr = flagcxFreeCommCache,
    .devMemGetDevicePtr = flagcxGetMemCache,
    .devMemFreeDevicePtr = flagcxFreeMemCache,
    .commQuiesce = ncclCommCleanup,
    .commCleanup = ncclCommCleanup,
    .kind = flagcxDevApiVendor,
};

struct flagcxDevApiBackend *devApiBackend = &ncclBackend;
