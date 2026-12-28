/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Common DevNet configuration for the build-selected host/device binding.
 ************************************************************************/
#include <cstddef>

#include "adaptor.h"
#include "bootstrap.h"
#include "device_api/devnet/flagcx_dev_net_adaptor.h"
#include "device_api/flagcx_device_internal.h"
#include "flagcx_kernel_internal.h"
#include "global_comm.h"
#include "utils.h"
#include <cstring>
#include <new>
#include <vector>

struct flagcxDevNetConfig {
  int enabled;
  int gda; // Whether every rank has the same compiled GDA candidate.
  char binding[32];
  int wantsNet;
  int forceOneSidedNet;
  int interSignalCount;
  int interBarrierCount;
  int signalContexts;
  int signalHostEnable;
  int ipcBarriers;
  int oneSided;
  int valid;
};

flagcxResult_t flagcxDevNetConfigure(flagcxComm_t comm,
                                     const flagcxDevCommRequirements &reqs,
                                     int contextCount, bool wantsNet,
                                     bool forceOneSidedNet, bool *attemptGda) {
  if (comm == nullptr || attemptGda == nullptr || comm->nranks <= 0 ||
      comm->rank < 0 || comm->rank >= comm->nranks)
    return flagcxInvalidArgument;
  flagcxDevNetConfig local{};
  local.enabled = 1;
  local.gda = devNetAdaptor.isGda ? 1 : 0;
  local.wantsNet = wantsNet ? 1 : 0;
  local.forceOneSidedNet = forceOneSidedNet ? 1 : 0;
  // User slots precede barrier slots in every context. Even when wantsNet
  // agrees, different requests can enter different bootstrap collectives.
  const bool hasSignals =
      reqs.interSignalCount > 0 || reqs.interBarrierCount > 0;
  local.interSignalCount = reqs.interSignalCount;
  local.interBarrierCount = reqs.interBarrierCount;
  local.signalContexts = hasSignals ? contextCount : 0;
  local.ipcBarriers = reqs.intraBarrierCount > 0 || reqs.interBarrierCount > 0;
  local.signalHostEnable =
      (hasSignals || local.ipcBarriers) && flagcxParamSignalHostEnable() != 0;
  // Counter slots are local. Only participation in one-sided setup is shared.
  local.oneSided = reqs.interSignalCount > 0 || reqs.interCounterCount > 0;
  std::strncpy(local.binding, devNetAdaptor.name, sizeof(local.binding) - 1);
  local.valid =
      flagcxReadGdaConfig(&local.enabled) == flagcxSuccess &&
      reqs.interBarrierCount >= 0 && reqs.interSignalCount >= 0 &&
      reqs.interCounterCount >= 0 &&
      uint64_t(reqs.interSignalCount) <=
          flagcxDeviceTriggerCompletionCapacity &&
      uint64_t(reqs.interCounterCount) <= flagcxDeviceTriggerCompletionCapacity;
  // A single rank has no peer configuration to compare and needs no
  // bootstrap transport (also used by host-only cleanup tests).
  if (comm->nranks == 1) {
    if (!local.valid)
      return flagcxInvalidArgument;
    *attemptGda = wantsNet && local.enabled && local.gda;
    return flagcxSuccess;
  }
  std::vector<flagcxDevNetConfig> all;
  flagcxResult_t allocation = flagcxSuccess;
  try {
    all.resize(comm->nranks);
  } catch (const std::bad_alloc &) {
    allocation = flagcxSystemError;
  }
  flagcxResult_t common = flagcxSuccess;
  FLAGCXCHECK(flagcxConvergeBootstrapStatus(comm, allocation, &common));
  if (common != flagcxSuccess)
    return common;
  all[comm->rank] = local;
  FLAGCXCHECK(
      bootstrapCollAllGather(comm->bootstrap, all.data(), sizeof(local)));
  for (const flagcxDevNetConfig &peer : all) {
    if (!peer.valid)
      return flagcxInvalidArgument;
  }
  bool compatible = local.gda != 0;
  for (const flagcxDevNetConfig &peer : all) {
    if (peer.enabled != local.enabled || peer.wantsNet != local.wantsNet ||
        peer.forceOneSidedNet != local.forceOneSidedNet ||
        peer.interSignalCount != local.interSignalCount ||
        peer.interBarrierCount != local.interBarrierCount ||
        peer.signalContexts != local.signalContexts ||
        peer.signalHostEnable != local.signalHostEnable ||
        peer.ipcBarriers != local.ipcBarriers ||
        peer.oneSided != local.oneSided)
      return flagcxInvalidUsage;
    compatible =
        compatible && peer.gda != 0 &&
        std::memcmp(peer.binding, local.binding, sizeof(local.binding)) == 0;
  }
  *attemptGda = wantsNet && local.enabled && compatible;
  return flagcxSuccess;
}

flagcxResult_t
flagcxDevNetCreateComm(flagcxComm_t comm, flagcxDevComm_t devComm,
                       const flagcxDevCommRequirements *requirements) {
  if (comm == nullptr || devComm == nullptr || requirements == nullptr)
    return flagcxInvalidArgument;
  flagcxResult_t local = devNetAdaptor.createComm(comm, devComm, requirements);
  flagcxResult_t common = flagcxSuccess;
  FLAGCXCHECK(flagcxConvergeBootstrapStatus(comm, local, &common));
  if (common == flagcxSuccess) {
    local =
        devComm->gdaDeviceContext != nullptr && devComm->gdaHostOwner != nullptr
            ? flagcxSuccess
            : flagcxInternalError;
    FLAGCXCHECK(flagcxConvergeBootstrapStatus(comm, local, &common));
    if (common == flagcxSuccess) {
      devComm->netUseGda = 1;
      return flagcxSuccess;
    }
    // A provider must not report success before every resource is published.
    // Roll back locally, then agree before considering any other path.
    local = devNetAdaptor.destroyComm(devComm);
    flagcxResult_t cleanup = flagcxSuccess;
    FLAGCXCHECK(flagcxConvergeBootstrapStatus(comm, local, &cleanup));
    return cleanup == flagcxSuccess ? common : cleanup;
  }
  // createComm retains cleanup-only ownership on a failed release. Never
  // start Proxy while any rank still owns candidate GDA resources.
  local =
      devComm->gdaHostOwner == nullptr && devComm->gdaDeviceContext == nullptr
          ? flagcxSuccess
          : common;
  flagcxResult_t cleanup = flagcxSuccess;
  FLAGCXCHECK(flagcxConvergeBootstrapStatus(comm, local, &cleanup));
  if (cleanup != flagcxSuccess)
    return cleanup;
  if (common != flagcxNotSupported && common != flagcxSystemError &&
      common != flagcxRemoteError && common != flagcxUnhandledDeviceError)
    return common;
  INFO(FLAGCX_INIT, "DevNet GDA candidate %s unavailable (%d); using Proxy",
       devNetAdaptor.name, static_cast<int>(common));
  return flagcxSuccess;
}
