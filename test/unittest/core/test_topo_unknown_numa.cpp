#include <cstdlib>
#include <memory>

#include <gtest/gtest.h>

#include "graph.h"
#include "topo.h"
#include "xml.h"

namespace {

flagcxResult_t addCpuXml(flagcxXml *xml, flagcxXmlNode *system,
                         const char *hostHash, const char *numaId) {
  flagcxXmlNode *cpu = nullptr;
  FLAGCXCHECK(xmlAddNode(xml, system, "cpu", &cpu));
  FLAGCXCHECK(xmlSetAttr(cpu, "host_hash", hostHash));
  FLAGCXCHECK(xmlSetAttr(cpu, "numaid", numaId));
  // A synthetic CPU architecture keeps this test independent of the host.
  FLAGCXCHECK(xmlSetAttr(cpu, "arch", "arm64"));
  return flagcxSuccess;
}

flagcxResult_t connectBothWays(flagcxTopoNode *first, flagcxTopoNode *second) {
  FLAGCXCHECK(flagcxTopoConnectNodes(first, second, LINK_PCI, PCI_BW));
  FLAGCXCHECK(flagcxTopoConnectNodes(second, first, LINK_PCI, PCI_BW));
  return flagcxSuccess;
}

TEST(TopoUnknownNuma, SameHostCanReachNicWithoutConnectingOtherHost) {
  flagcxXml *rawXml = nullptr;
  ASSERT_EQ(xmlAlloc(&rawXml, 5), flagcxSuccess);
  std::unique_ptr<flagcxXml, decltype(&std::free)> xml(rawXml, &std::free);

  flagcxXmlNode *system = nullptr;
  ASSERT_EQ(xmlAddNode(xml.get(), nullptr, "system", &system), flagcxSuccess);
  ASSERT_EQ(addCpuXml(xml.get(), system, "11", "-1"), flagcxSuccess);
  ASSERT_EQ(addCpuXml(xml.get(), system, "11", "5"), flagcxSuccess);
  ASSERT_EQ(addCpuXml(xml.get(), system, "22", "-1"), flagcxSuccess);
  ASSERT_EQ(addCpuXml(xml.get(), system, "22", "6"), flagcxSuccess);

  flagcxTopoServer *rawTopo = nullptr;
  ASSERT_EQ(flagcxTopoGetServerTopoFromXml(xml.get(), &rawTopo, 0x11),
            flagcxSuccess);
  std::unique_ptr<flagcxTopoServer, decltype(&flagcxTopoFree)> topo(
      rawTopo, &flagcxTopoFree);
  ASSERT_EQ(topo->nodes[CPU].count, 4);
  flagcxTopoNode *cpus = topo->nodes[CPU].nodes;

  EXPECT_EQ(FLAGCX_TOPO_ID_SERVER_ID(cpus[0].id), 0);
  EXPECT_EQ(FLAGCX_TOPO_ID_LOCAL_ID(cpus[0].id), 0x00ffffffffffffffLL);
  EXPECT_EQ(cpus[1].id, FLAGCX_TOPO_ID(0, 5));
  EXPECT_EQ(FLAGCX_TOPO_ID_SERVER_ID(cpus[2].id), 1);
  EXPECT_EQ(FLAGCX_TOPO_ID_LOCAL_ID(cpus[2].id), 0x00ffffffffffffffLL);
  EXPECT_EQ(cpus[3].id, FLAGCX_TOPO_ID(1, 6));

  flagcxTopoNode *apu = nullptr;
  ASSERT_EQ(flagcxTopoCreateNode(topo.get(), &apu, APU, FLAGCX_TOPO_ID(0, 1)),
            flagcxSuccess);
  apu->apu.rank = 0;
  apu->apu.dev = 0;
  ASSERT_EQ(connectBothWays(apu, cpus + 0), flagcxSuccess);

  flagcxTopoNode *localNet = nullptr;
  ASSERT_EQ(
      flagcxTopoCreateNode(topo.get(), &localNet, NET, FLAGCX_TOPO_ID(0, 1)),
      flagcxSuccess);
  localNet->net.dev = 3;
  ASSERT_EQ(connectBothWays(localNet, cpus + 1), flagcxSuccess);

  flagcxTopoNode *remoteNet = nullptr;
  ASSERT_EQ(
      flagcxTopoCreateNode(topo.get(), &remoteNet, NET, FLAGCX_TOPO_ID(1, 1)),
      flagcxSuccess);
  remoteNet->net.dev = 4;
  ASSERT_EQ(connectBothWays(remoteNet, cpus + 3), flagcxSuccess);

  ASSERT_EQ(flagcxTopoComputePaths(topo.get(), nullptr), flagcxSuccess);
  ASSERT_NE(apu->paths[NET], nullptr);
  EXPECT_GT(apu->paths[NET][0].bw, 0);
  EXPECT_EQ(apu->paths[NET][1].bw, 0);
  int netDev = -1;
  EXPECT_EQ(flagcxTopoGetLocalNet(topo.get(), 0, &netDev), flagcxSuccess);
  EXPECT_EQ(netDev, 3);
}


// A parent can be moved when an earlier child is removed from the PCI array.
// The flattening pass must re-resolve the parent before processing another
// child, and the first PCI node must not be skipped on restart.
TEST(TopoSplitPciSwitch, CompactionAndRestartPreserveLinks) {
  flagcxXml *rawXml = nullptr;
  ASSERT_EQ(xmlAlloc(&rawXml, 2), flagcxSuccess);
  std::unique_ptr<flagcxXml, decltype(&std::free)> xml(rawXml, &std::free);
  flagcxXmlNode *system = nullptr;
  ASSERT_EQ(xmlAddNode(xml.get(), nullptr, "system", &system), flagcxSuccess);
  ASSERT_EQ(addCpuXml(xml.get(), system, "11", "0"), flagcxSuccess);

  flagcxTopoServer *rawTopo = nullptr;
  ASSERT_EQ(flagcxTopoGetServerTopoFromXml(xml.get(), &rawTopo, 0x11),
            flagcxSuccess);
  std::unique_ptr<flagcxTopoServer, decltype(&flagcxTopoFree)> topo(
      rawTopo, &flagcxTopoFree);
  flagcxTopoNode *first = nullptr, *child1 = nullptr, *parent = nullptr;
  flagcxTopoNode *child2 = nullptr, *apu1 = nullptr, *apu2 = nullptr;
  ASSERT_EQ(flagcxTopoCreateNode(topo.get(), &first, PCI, 1), flagcxSuccess);
  ASSERT_EQ(flagcxTopoCreateNode(topo.get(), &child1, PCI, 2), flagcxSuccess);
  ASSERT_EQ(flagcxTopoCreateNode(topo.get(), &parent, PCI, 3), flagcxSuccess);
  ASSERT_EQ(flagcxTopoCreateNode(topo.get(), &child2, PCI, 4), flagcxSuccess);
  ASSERT_EQ(flagcxTopoCreateNode(topo.get(), &apu1, APU, 5), flagcxSuccess);
  ASSERT_EQ(flagcxTopoCreateNode(topo.get(), &apu2, APU, 6), flagcxSuccess);

  // Gen5 encodes the base and subordinate switch levels separately.
  parent->pci.device = 0x1000c03010000000ULL;
  child1->pci.device = 0x1000c03010001000ULL;
  child2->pci.device = 0x1000c03010001000ULL;
  ASSERT_EQ(connectBothWays(parent, child1), flagcxSuccess);
  ASSERT_EQ(connectBothWays(parent, child2), flagcxSuccess);
  ASSERT_EQ(connectBothWays(child1, apu1), flagcxSuccess);
  ASSERT_EQ(connectBothWays(child2, apu2), flagcxSuccess);

  ASSERT_EQ(flagcxTopoFlattenBcmSwitches(topo.get()), flagcxSuccess);
  ASSERT_EQ(topo->nodes[PCI].count, 2);
  flagcxTopoNode *flattened = nullptr;
  ASSERT_EQ(flagcxTopoGetNode(topo.get(), &flattened, PCI, 3), flagcxSuccess);
  ASSERT_NE(flattened, nullptr);
  EXPECT_EQ(flattened->nlinks, 2);
  EXPECT_EQ(apu1->nlinks, 1);
  EXPECT_EQ(apu2->nlinks, 1);
  EXPECT_EQ(apu1->links[0].remNode, flattened);
  EXPECT_EQ(apu2->links[0].remNode, flattened);
  EXPECT_FLOAT_EQ(apu1->links[0].bw, PCI_BW);
  EXPECT_FLOAT_EQ(apu2->links[0].bw, PCI_BW);
  EXPECT_EQ(flagcxTopoFlattenBcmSwitches(topo.get()), flagcxSuccess);
  EXPECT_EQ(topo->nodes[PCI].count, 2);
}

} // namespace
