/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * ECCL (vendor) Device API backend for flagcxDevComm / flagcxDevMem lifecycle.
 * Linked when FLAGCX_COMM_TRAITS_CCL is defined on Enflame.
 *
 * Structure mirrors nccl_dev_api_backend.cc. The one thing worth spelling out
 * is how the opaque vendor handles reach the device:
 *   - Comm: flagcxInnerDevComm holds ecclDevComm_t by value and is
 *     layout-compatible with CommTraits<EcclBackend>::Comm, so the by-value
 *     copy performed here is exactly what the device pass reinterprets.
 *   - Window: flagcxInnerWindow holds the registration's ecclWindow_t, and
 *     flagcxVendorDevMemCreate stores the handle and the view displacement.
 ************************************************************************/

#include "adaptor.h"
#include "dev_api_backend.h"
#include "device_api/flagcx_device.h"
#include "device_api/gin_dev_api_cache.h"
#include "vendor_dev_mem.h"

static flagcxResult_t
ecclDevApiCommCreate(flagcxComm_t comm,
                     const struct flagcxDevCommRequirements *reqs,
                     size_t reqsSize, flagcxDevComm_t devComm) {
  // The CCL adaptor consumes only the frozen requirements prefix.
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

  // Inter-node peer info, derived from the uniform node layout
  // (nNodes = nRanks / localRanks). Kernels use it to decide whether a peer is
  // reachable through LSA or has to go over GIN.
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

static flagcxResult_t ecclDevApiCommDestroy(flagcxComm_t comm,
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

static flagcxResult_t ecclCommCleanup(flagcxComm_t comm) {
  (void)comm;
  return flagcxSuccess;
}

static struct flagcxDevApiBackend ecclBackend = {
    .name = "eccl",
    .devCommCreate = ecclDevApiCommCreate,
    .devCommDestroy = ecclDevApiCommDestroy,
    .devMemCreate = flagcxVendorDevMemCreate,
    .devMemDestroy = flagcxVendorDevMemDestroy,
    .devCommGetDevicePtr = flagcxGetGinCommCache,
    .devCommFreeDevicePtr = flagcxFreeCommCache,
    .devMemGetDevicePtr = flagcxGetMemCache,
    .devMemFreeDevicePtr = flagcxFreeMemCache,
    .commCleanup = ecclCommCleanup,
    .kind = flagcxDevApiVendor,
};

struct flagcxDevApiBackend *devApiBackend = &ecclBackend;
