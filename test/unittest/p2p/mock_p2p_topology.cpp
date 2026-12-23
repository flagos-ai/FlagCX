// Supply synthetic devices and exercise the real P2P XML builder, graph
// conversion, path computation and shared engine device selection.
#include "adaptor.h"
#include "flagcx_p2p.h"
#include "ib_common.h"
#include "p2p_topo.h"
#include "xml.h"
#include <cassert>
#include <cstring>
#include <initializer_list>

static char virtualPath[] = "/mock/virtual";
static char emptyPath[] = "";

flagcxResult_t flagcxTopoGetSubsystem(const char *path, char *subsystem) {
  assert(path && *path);
  std::strcpy(subsystem, path == virtualPath ? "virtual" : "pci");
  return flagcxSuccess;
}

flagcxResult_t flagcxTopoGetXmlFromSys(flagcxXmlNode *pci, flagcxXml *xml) {
  if (pci->parent)
    return flagcxSuccess;
  flagcxXmlNode *cpu = nullptr;
  FLAGCXCHECK(xmlFindTag(xml, "cpu", &cpu));
  if (!cpu) {
    flagcxXmlNode *system = nullptr;
    FLAGCXCHECK(xmlFindTag(xml, "system", &system));
    FLAGCXCHECK(xmlAddNode(xml, system, "cpu", &cpu));
    FLAGCXCHECK(xmlSetAttrInt(cpu, "numaid", 0));
    FLAGCXCHECK(xmlSetAttr(cpu, "arch", "arm64"));
  }
  assert(cpu->nSubs < MAX_SUBS);
  cpu->subs[cpu->nSubs++] = pci;
  pci->parent = cpu;
  FLAGCXCHECK(xmlSetAttrInt(pci, "link_width", 16));
  return xmlSetAttr(pci, "link_speed", "16.0 GT/s");
}

static char firstPci[] = "/mock/0000:41:00.0";
static char secondPci[] = "/mock/0000:42:00.0";
struct Endpoint {
  char *pciPath;
  int port;
};

static void checkTopology(std::initializer_list<Endpoint> endpoints,
                          int expectedNics, int preferredDev) {
  static char name[] = "mlx5_0";
  static flagcxNetProperties_t devices[2];
  static int deviceCount;
  assert(endpoints.size() <= 2);
  deviceCount = 0;
  for (const auto &endpoint : endpoints) {
    auto &props = devices[deviceCount++];
    props.name = name;
    props.pciPath = endpoint.pciPath;
    props.port = endpoint.port;
    props.speed = props.port == 1 ? 25000 : 100000;
    props.guid = 123;
  }
  flagcxNetAdaptor net{};
  net.devices = [](int *count) {
    *count = deviceCount;
    return flagcxSuccess;
  };
  net.getProperties = [](int dev, void *out) {
    assert(dev >= 0 && dev < deviceCount);
    *static_cast<flagcxNetProperties_t *>(out) = devices[dev];
    return flagcxSuccess;
  };

  flagcxP2pTopoManager *mgr = nullptr;
  assert(flagcxP2pTopoInit(&net, &mgr) == flagcxSuccess);
  auto *server = mgr->topoServer;
  assert(server->nodes[NIC].count == expectedNics);
  assert(server->nodes[NET].count == deviceCount);
  bool seen[2]{};
  for (int i = 0; i < deviceCount; ++i) {
    const auto &node = server->nodes[NET].nodes[i];
    const int dev = node.net.dev;
    assert(dev >= 0 && dev < deviceCount && !seen[dev]);
    seen[dev] = true;
    assert(node.net.port == devices[dev].port);
    assert(node.nlinks == 1 && node.links[0].remNode->type == NIC);
    const auto nicId = FLAGCX_TOPO_ID_LOCAL_ID(node.links[0].remNode->id);
    const auto path = devices[dev].pciPath;
    assert(nicId == (path == firstPci    ? 0x41000
                     : path == secondPci ? 0x42000
                                         : 0));
  }

  if (preferredDev == -1) {
    assert(server->nodes[CPU].count == 1);
    if (devices[0].pciPath != firstPci && devices[0].pciPath != secondPci)
      assert(FLAGCX_TOPO_ID_LOCAL_ID(server->nodes[CPU].nodes[0].id) ==
             FLAGCX_TOPO_ID_LOCAL_ID((int64_t)-1));
    assert(!mgr->nGpus && !mgr->gpuRanks && !server->nodes[APU].count);
    assert(flagcxP2pTopoDestroy(mgr) == flagcxSuccess);
    return;
  }
  assert(mgr->nGpus == 3 && server->nodes[APU].count == 2);
  for (int gpu = 0; gpu < mgr->nGpus; ++gpu) {
    int selected = -1;
    assert(flagcxP2pTopoGetNetDev(mgr, gpu, &selected) == flagcxSuccess);
    assert(selected == preferredDev);
    for (int port : {1, 2, 3}) {
      bool eligible[2]{};
      int expected = -1;
      for (int i = 0; i < deviceCount; ++i)
        if (devices[i].port == port) {
          eligible[i] = true;
          expected = i;
        }
      selected = -1;
      const auto rc = flagcxP2pTopoGetNetDevFiltered(mgr, gpu, eligible,
                                                     deviceCount, &selected);
      assert((rc == flagcxSuccess) == (expected >= 0));
      assert(selected == expected);
    }
  }
  assert(flagcxP2pTopoDestroy(mgr) == flagcxSuccess);
}

// Keep the real topology builder and engine in the same process. Supply a
// single synthetic NIC so PCI callbacks are present in every count scenario.
extern flagcxNetAdaptor flagcxNetIb;
static void checkEngineEnumeration(flagcxDeviceAdaptor &gpu) {
  unsetenv("FLAGCX_P2P_IB_PORT");
  unsetenv("FLAGCX_P2P_TRANSPORT");
  flagcxIbIfAddr.sin.sin_family = AF_INET;
  flagcxIbIfAddr.sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  flagcxNetIb.init = [] { return flagcxSuccess; };
  flagcxNetIb.devices = [](int *n) {
    *n = 1;
    return flagcxSuccess;
  };
  static char *path;
  flagcxNetIb.getProperties = [](int, void *out) {
    static char name[] = "mlx5_0";
    auto *props = static_cast<flagcxNetProperties_t *>(out);
    *props = {};
    props->name = name;
    props->pciPath = path;
    props->port = 1;
    props->speed = 25000;
    return flagcxSuccess;
  };
  enum Mode { Devices, Empty, Negative, Unsupported, Error, Throws, Missing };
  static Mode mode;
  static int queries;
  gpu.getDevice = [](int *device) {
    assert(mode != Empty);
    ++queries;
    *device = 0;
    return flagcxSuccess;
  };
  for (auto scenario :
       {Devices, Empty, Negative, Unsupported, Error, Throws, Missing}) {
    mode = scenario;
    queries = 0;
    gpu.getDeviceCount = [](int *out) {
      if (mode == Unsupported)
        return flagcxNotSupported;
      if (mode == Error)
        return flagcxSystemError;
      if (mode == Throws)
        throw flagcxSystemError;
      *out = mode == Negative ? -1 : mode == Empty ? 0 : 3;
      return flagcxSuccess;
    };
    if (mode == Missing)
      gpu.getDeviceCount = nullptr;
    for (auto *nic :
         {firstPci, static_cast<char *>(nullptr), emptyPath, virtualPath}) {
      path = nic;
      auto *engine = flagcxP2pEngineCreate();
      const bool success = mode == Devices || mode == Empty ||
                           mode == Unsupported || mode == Missing;
      assert(bool(engine) == success);
      assert((queries > 0) == (success && mode != Empty));
      if (engine)
        flagcxP2pEngineDestroy(engine);
      if (mode != Empty)
        break;
    }
  }
}

int main() {
  flagcxDeviceAdaptor gpu{};
  gpu.getDeviceCount = [](int *count) {
    *count = 3;
    return flagcxSuccess;
  };
  gpu.getDevicePciBusId = [](char *bus, int len, int gpu) {
    assert(len >= int(sizeof("0000:01:00.0")));
    // Logical GPUs 0 and 2 share a physical device.
    std::strcpy(bus, gpu == 1 ? "0000:02:00.0" : "0000:01:00.0");
    return flagcxSuccess;
  };
  gpu.getDeviceByPciBusId = [](int *dev, const char *bus) {
    *dev = !std::strcmp(bus, "0000:02:00.0");
    return flagcxSuccess;
  };
  deviceAdaptor = &gpu;
  auto original = gpu;
  // Port 2 has higher bandwidth in either enumeration order.
  checkTopology({{firstPci, 1}, {firstPci, 2}}, 1, 1);
  checkTopology({{firstPci, 2}, {firstPci, 1}}, 1, 0);
  checkTopology({{firstPci, 1}, {secondPci, 2}}, 2, 1);
  // A merged adaptor exposes only one logical device.
  checkTopology({{firstPci, 1}}, 1, 0);
  flagcxNetAdaptor net{};
  net.devices = [](int *) { return flagcxNotSupported; };
  net.getProperties = [](int, void *) { return flagcxSuccess; };
  bool unavailable = true;
  flagcxP2pTopoManager *mgr = nullptr;
  auto countGpus = gpu.getDeviceCount;
  gpu.getDeviceCount = [](int *count) {
    *count = 0;
    return flagcxSuccess;
  };
  checkTopology({{firstPci, 1}}, 1, -1);
  checkTopology({{nullptr, 1}}, 1, -1);
  checkTopology({{emptyPath, 1}, {virtualPath, 2}}, 1, -1);
  checkTopology({{nullptr, 1}, {firstPci, 2}}, 2, -1);
  checkTopology({{firstPci, 1}, {nullptr, 2}}, 2, -1);
  gpu.getDeviceCount = [](int *) -> flagcxResult_t { throw flagcxSystemError; };
  assert(flagcxP2pTopoInit(&net, &mgr, &unavailable) == flagcxSystemError);
  assert(!mgr && !unavailable);
  gpu.getDeviceCount = countGpus;
  // An unsupported NIC query must not masquerade as absent PCI support.
  assert(flagcxP2pTopoInit(&net, &mgr, &unavailable) == flagcxNotSupported);
  assert(!mgr && !unavailable);
  static flagcxResult_t error;
  gpu.getDeviceByPciBusId = [](int *, const char *) { return error; };
  for (int reverse : {1, 0}) {
    if (!reverse)
      gpu.getDevicePciBusId = [](char *, int, int) { return error; };
    for (auto rc : {flagcxNotSupported, flagcxSystemError}) {
      error = rc;
      assert(flagcxP2pTopoInit(&net, &mgr, &unavailable) == rc);
      assert(!mgr && unavailable == (rc == flagcxNotSupported));
    }
  }
  gpu = original;
  checkEngineEnumeration(gpu);
  return 0;
}
