/*************************************************************************
 * Copyright (c) 2025 BAAI. All rights reserved.
 ************************************************************************/

#include "p2p_topo.h"
#include "adaptor.h"
#include "flagcx_net.h"
#include "graph.h"
#include "net.h"
#include "utils.h"
#include "xml.h"

// Build the XML topology for all local GPUs and NICs without a communicator.
// Mirrors the logic in flagcxTopoGetXmlTopo (topo.cc) but uses deviceAdaptor
// for GPU enumeration and the provided netAdaptor for NIC enumeration.
static flagcxResult_t flagcxP2pTopoBuildXml(struct flagcxNetAdaptor *netAdaptor,
                                            struct flagcxXml *xml,
                                            flagcxP2pTopoManager *mgr,
                                            bool *unavailable) {
  // Create root node
  struct flagcxXmlNode *top;
  FLAGCXCHECK(xmlAddNode(xml, NULL, "system", &top));
  FLAGCXCHECK(xmlSetAttrInt(top, "version", FLAGCX_TOPO_XML_VERSION));

  // Enumerate local GPUs
  int nGpus = 0;
  auto countResult = deviceAdaptor->getDeviceCount(&nGpus);
  if (countResult == flagcxNotSupported)
    *unavailable = true;
  if (countResult != flagcxSuccess)
    return countResult;
  INFO(FLAGCX_INIT, "P2P topo: detected %d GPUs", nGpus);

  if (nGpus < 0)
    return flagcxInvalidArgument;
  mgr->nGpus = nGpus;
  if (nGpus > 0)
    FLAGCXCHECK(flagcxCalloc(&mgr->gpuRanks, nGpus));
  for (int i = 0; i < nGpus; i++) {
    mgr->gpuRanks[i] = i;
    char busId[FLAGCX_DEVICE_PCI_BUSID_BUFFER_SIZE];
    auto rc = deviceAdaptor->getDevicePciBusId(busId, sizeof(busId), i);
    if (rc == flagcxNotSupported)
      *unavailable = true;
    FLAGCXCHECK(rc);

    struct flagcxXmlNode *node;
    FLAGCXCHECK(flagcxTopoFillApu(xml, busId, &node));
    if (node == NULL) {
      continue;
    }

    // XML deduplicates APUs by PCI address. Preserve the first rank and
    // use it only for path lookup, never as the logical device identity.
    int rank = -1;
    FLAGCXCHECK(xmlGetAttrIntDefault(node, "rank", &rank, -1));
    if (rank >= 0) {
      mgr->gpuRanks[i] = rank;
      continue;
    }
    int devLogicalIdx = 0;
    rc = deviceAdaptor->getDeviceByPciBusId(&devLogicalIdx, busId);
    if (rc == flagcxNotSupported)
      *unavailable = true;
    FLAGCXCHECK(rc);
    FLAGCXCHECK(xmlSetAttrInt(node, "dev", devLogicalIdx));
    FLAGCXCHECK(xmlSetAttrInt(node, "rank", i));
  }

  // Enumerate NICs
  int netDevCount = 0;
  FLAGCXCHECK(netAdaptor->devices(&netDevCount));
  INFO(FLAGCX_INIT, "P2P topo: detected %d NICs", netDevCount);

  for (int n = 0; n < netDevCount; n++) {
    flagcxNetProperties_t props;
    FLAGCXCHECK(netAdaptor->getProperties(n, (void *)&props));

    // Each plugin device is enumerated once. Unmerged ports can share both
    // the HCA name and PCI path, but need separate NET nodes for selection.
    struct flagcxXmlNode *netNode;
    FLAGCXCHECK(flagcxTopoAppendNet(xml, props.pciPath, props.name, &netNode));
    FLAGCXCHECK(xmlSetAttrInt(netNode, "dev", n));
    FLAGCXCHECK(xmlSetAttrInt(netNode, "speed", props.speed));
    FLAGCXCHECK(xmlSetAttrFloat(netNode, "latency", props.latency));
    FLAGCXCHECK(xmlSetAttrInt(netNode, "port", props.port));
    FLAGCXCHECK(xmlInitAttrUint64(netNode, "guid", props.guid));
    FLAGCXCHECK(xmlSetAttrInt(netNode, "maxConn", props.maxComms));
    FLAGCXCHECK(xmlSetAttrInt(netNode, "gdr",
                              flagcxNetCanUseDeviceMemory(netAdaptor, &props)));
  }

  return flagcxSuccess;
}

flagcxResult_t flagcxP2pTopoInit(struct flagcxNetAdaptor *netAdaptor,
                                 struct flagcxP2pTopoManager **mgr) {
  bool unavailable;
  return flagcxP2pTopoInit(netAdaptor, mgr, &unavailable);
}

flagcxResult_t flagcxP2pTopoInit(struct flagcxNetAdaptor *netAdaptor,
                                 struct flagcxP2pTopoManager **mgr,
                                 bool *unavailable) {
  if (!mgr || !unavailable)
    return flagcxInvalidArgument;
  *unavailable = false;
  *mgr = NULL;
  if (deviceAdaptor == NULL || deviceAdaptor->getDeviceCount == NULL ||
      deviceAdaptor->getDevicePciBusId == NULL ||
      deviceAdaptor->getDeviceByPciBusId == NULL || netAdaptor == NULL ||
      netAdaptor->devices == NULL || netAdaptor->getProperties == NULL) {
    WARN("P2P topo: required device or network topology callbacks are "
         "unavailable");
    *unavailable = true;
    return flagcxNotSupported;
  }

  struct flagcxP2pTopoManager *m = NULL;
  struct flagcxXml *xml = NULL;
  flagcxResult_t result = flagcxSuccess;
  uint64_t localHostHash = 0;
  FLAGCXCHECKGOTO(flagcxCalloc(&m, 1), result, fail);

  // Build XML topology
  FLAGCXCHECKGOTO(xmlAlloc(&xml, FLAGCX_TOPO_XML_MAX_NODES), result, fail);

  try {
    result = flagcxP2pTopoBuildXml(netAdaptor, xml, m, unavailable);
  } catch (...) {
    result = flagcxSystemError;
  }
  if (result != flagcxSuccess)
    goto fail;

  // Convert XML to server topology
  localHostHash = getHostHash();
  FLAGCXCHECKGOTO(
      flagcxTopoGetServerTopoFromXml(xml, &m->topoServer, localHostHash),
      result, fail);

  free(xml);
  xml = NULL;

  // Compute shortest paths between all nodes
  FLAGCXCHECKGOTO(flagcxTopoComputePaths(m->topoServer, NULL), result, fail);

  *mgr = m;

  INFO(FLAGCX_INIT, "P2P topo manager initialized: %d GPUs", m->nGpus);
  return flagcxSuccess;

fail:
  free(xml);
  flagcxP2pTopoDestroy(m);
  return result;
}

flagcxResult_t flagcxP2pTopoGetNetDev(struct flagcxP2pTopoManager *mgr,
                                      int gpuDev, int *netDev) {
  return flagcxP2pTopoGetNetDevFiltered(mgr, gpuDev, nullptr, 0, netDev);
}

flagcxResult_t flagcxP2pTopoGetNetDevFiltered(struct flagcxP2pTopoManager *mgr,
                                              int gpuDev, const bool *eligible,
                                              int nDevs, int *netDev) {
  if (!mgr || !mgr->topoServer || !netDev || (eligible && nDevs <= 0)) {
    return flagcxInvalidArgument;
  }
  if (gpuDev < 0 || gpuDev >= mgr->nGpus) {
    WARN("P2P topo: gpuDev %d out of range [0, %d)", gpuDev, mgr->nGpus);
    return flagcxInvalidArgument;
  }
  return flagcxTopoGetLocalNetFiltered(mgr->topoServer, mgr->gpuRanks[gpuDev],
                                       eligible, nDevs, netDev);
}

flagcxResult_t flagcxP2pTopoDestroy(struct flagcxP2pTopoManager *mgr) {
  if (mgr == NULL) {
    return flagcxSuccess;
  }
  if (mgr->topoServer != NULL)
    flagcxTopoFree(mgr->topoServer);
  free(mgr->gpuRanks);
  free(mgr);
  return flagcxSuccess;
}
