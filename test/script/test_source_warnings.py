"""Exercise error propagation, parsing and device-copy contracts behind CI warnings."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")


def function(source, name):
    start = source.index(name + "(")
    start = source.rfind("\n", 0, start) + 1
    previous = source.rfind("\n", 0, start - 1) + 1
    if source[previous:start].strip() in ("flagcxResult_t", "static flagcxResult_t",
                                          "static inline flagcxResult_t"):
        start = previous
    opening = source.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]


@unittest.skipUnless(CXX, "C++ compiler required")
class SourceWarningTest(unittest.TestCase):
    def compile_run(self, source, headers=None, flags=()):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            for name, content in (headers or {}).items():
                header = tmp / name
                header.parent.mkdir(parents=True, exist_ok=True)
                header.write_text(content)
            cpp = tmp / "test.cpp"
            cpp.write_text(source)
            result = subprocess.run(
                [CXX, "-std=c++11", "-Wall", "-Wextra", "-Werror",
                 "-pthread", "-I" + str(tmp),
                 "-I" + str(ROOT / "flagcx/adaptor/device"),
                 str(cpp), "-o", str(tmp / "test"), *flags],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            subprocess.run([str(tmp / "test")], check=True)

    def test_v1_device_plugin_installs_its_own_allocation_policy(self):
        headers = {
            "adaptor.h": '#include "flagcx_device_adaptor.h"\n',
            "alloc.h": r"""
#include <cstdlib>
template <class T> flagcxResult_t flagcxCalloc(T **out, size_t count) {
  *out = static_cast<T *>(std::calloc(count, sizeof(T)));
  return *out ? flagcxSuccess : flagcxSystemError;
}
""",
            "core.h": r"""
#define WARN(...) ((void)0)
#define INFO(...) ((void)0)
#define FLAGCXCHECK(call) do { auto r = (call); \
  if (r != flagcxSuccess) return r; } while (0)
""",
            "launch_kernel.h": r"""
struct FakePool { flagcxResult_t clear() { return flagcxSuccess; } };
static FakePool streamValueBufferPool, deviceSemaphoreBufferPool;
inline flagcxResult_t flagcxStreamValueProbeCleanup() { return flagcxSuccess; }
inline void flagcxClearStreamValueProbeCache() {}
""",
            "dlfcn.h": r"""
void *dlsym(void *, const char *);
const char *dlerror();
""",
        }
        self.compile_run(r"""
#include "flagcx_device_adaptor.h"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
static flagcxDeviceAdaptor builtin{};
flagcxDeviceAdaptor *deviceAdaptor = &builtin;
static flagcxDeviceAdaptor_v1 legacy{};
static int opens, closes, rebuilds, allocations, builtinAllocations;
static size_t lastSize;
static flagcxMemType_t lastType;
static flagcxStream_t lastStream;
static flagcxResult_t allocationResult = flagcxSuccess;
template <class... Args> flagcxResult_t noop(Args...) { return flagcxSuccess; }
static flagcxResult_t allocate(void **ptr, size_t size, flagcxMemType_t type,
                                flagcxStream_t stream) {
  ++allocations;
  lastSize = size; lastType = type; lastStream = stream;
  if (allocationResult != flagcxSuccess) return allocationResult;
  *ptr = std::malloc(size);
  return *ptr ? flagcxSuccess : flagcxSystemError;
}
void *flagcxAdaptorOpenPluginLib(const char *) { ++opens; return &legacy; }
flagcxResult_t flagcxAdaptorClosePluginLib(void *) {
  ++closes; return flagcxSuccess;
}
void *dlsym(void *handle, const char *name) {
  assert(handle == &legacy);
  assert(std::strcmp(name, "flagcxDeviceAdaptorPlugin_v1") == 0);
  return &legacy;
}
const char *dlerror() { return ""; }
void flagcxRebuildGlobalDeviceHandle() {
  ++rebuilds;
  if (deviceAdaptor != &builtin)
    assert(deviceAdaptor->deviceMallocWithFlags != nullptr);
}
#include "device_plugin_load.cc"
int main() {
  builtin.deviceMalloc = [](void **, size_t, flagcxMemType_t, flagcxStream_t) {
    ++builtinAllocations; return flagcxInternalError;
  };
  setenv("FLAGCX_DEVICE_ADAPTOR_PLUGIN", "fixture", 1);
  // An invalid plugin must leave the current adaptor untouched.
  assert(flagcxDeviceAdaptorPluginLoad() == flagcxSuccess);
  assert(deviceAdaptor == &builtin && opens == 1 && closes == 1);
  std::strcpy(legacy.name, "allocation-fixture");
  legacy.deviceSynchronize = noop;
  legacy.deviceMemcpy = noop;
  legacy.deviceMemset = noop;
  legacy.deviceMalloc = allocate;
  legacy.deviceFree = noop;
  legacy.setDevice = noop;
  legacy.getDevice = noop;
  legacy.getDeviceCount = noop;
  legacy.getVendor = noop;
  legacy.gdrMemAlloc = noop;
  legacy.gdrMemFree = noop;
  legacy.streamCreate = noop;
  legacy.streamDestroy = noop;
  legacy.streamCopy = noop;
  legacy.streamFree = noop;
  legacy.streamSynchronize = noop;
  legacy.streamQuery = noop;
  legacy.streamWaitEvent = noop;
  legacy.streamWaitValue64 = noop;
  legacy.streamWriteValue64 = noop;
  legacy.eventCreate = noop;
  legacy.eventDestroy = noop;
  legacy.eventRecord = noop;
  legacy.eventSynchronize = noop;
  legacy.eventQuery = noop;
  legacy.eventElapsedTime = noop;
  legacy.ipcMemHandleCreate = noop;
  legacy.ipcMemHandleGet = noop;
  legacy.ipcMemHandleOpen = noop;
  legacy.ipcMemHandleClose = noop;
  legacy.ipcMemHandleFree = noop;
  legacy.launchHostFunc = noop;
  assert(flagcxDeviceAdaptorPluginInit() == flagcxSuccess);
  auto *loaded = deviceAdaptor;
  assert(loaded != &builtin && loaded->deviceMallocWithFlags != nullptr);
  void *ptr = nullptr;
  auto stream = reinterpret_cast<flagcxStream_t>(&legacy);
  // Routing stays bound to the loaded plugin during adaptor transitions.
  deviceAdaptor = &builtin;
  assert(loaded->deviceMallocWithFlags(&ptr, 19, flagcxMemManaged, stream,
      FLAGCX_DEVICE_ALLOC_UNIRUNNER) == flagcxSuccess);
  assert(allocations == 1 && builtinAllocations == 0 && lastSize == 19);
  assert(lastType == flagcxMemManaged && lastStream == stream);
  std::free(ptr); ptr = nullptr;
  deviceAdaptor = loaded;
  assert(loaded->deviceMallocWithFlags(&ptr, 8, flagcxMemHost, nullptr,
      FLAGCX_DEVICE_ALLOC_DEFAULT) == flagcxSuccess);
  assert(allocations == 2 && lastType == flagcxMemHost && !lastStream);
  std::free(ptr); ptr = nullptr;
  assert(loaded->deviceMallocWithFlags(nullptr, 8, flagcxMemDevice, nullptr,
      FLAGCX_DEVICE_ALLOC_UNIRUNNER) == flagcxInvalidArgument);
  assert(loaded->deviceMallocWithFlags(&ptr, 8, flagcxMemDevice, nullptr,
      2u) == flagcxInvalidArgument);
  assert(allocations == 2);
  for (auto error : {flagcxUnhandledDeviceError, flagcxInProgress}) {
    allocationResult = error;
    assert(loaded->deviceMallocWithFlags(&ptr, 23, flagcxMemDevice, stream,
        FLAGCX_DEVICE_ALLOC_UNIRUNNER) == error);
    assert(!ptr && lastSize == 23 && lastStream == stream);
  }
  assert(allocations == 4 && builtinAllocations == 0);
  assert(flagcxDeviceAdaptorPluginFinalize() == flagcxSuccess);
  assert(deviceAdaptor == &builtin && closes == 2 && rebuilds == 2);
  // A second load binds the newly upgraded adaptor as well.
  allocationResult = flagcxSuccess;
  assert(flagcxDeviceAdaptorPluginInit() == flagcxSuccess);
  assert(deviceAdaptor->deviceMallocWithFlags(&ptr, 11, flagcxMemDevice,
      nullptr, FLAGCX_DEVICE_ALLOC_UNIRUNNER) == flagcxSuccess);
  std::free(ptr);
  assert(flagcxDeviceAdaptorPluginFinalize() == flagcxSuccess);
  assert(deviceAdaptor == &builtin && closes == 3 && rebuilds == 4);
  assert(allocations == 5 && builtinAllocations == 0);
}
""", headers=headers, flags=(
            "-I" + str(ROOT / "flagcx/include"),
            "-I" + str(ROOT / "flagcx/adaptor/include"),
        ))

    def test_failed_barrier_attachment_retains_partial_owner_outputs(self):
        source = (ROOT / "flagcx/adaptor/device_api/default_dev_api_backend.cc").read_text()
        body = function(source, "setupIpcBarriers")
        harness = r"""
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
using flagcxResult_t = int;
using flagcxShmHandle_t = void *;
constexpr int flagcxSuccess=0, flagcxSystemError=1, flagcxRemoteError=2;
constexpr int flagcxMemDevice=0, flagcxInternalBufferDevice=0;
constexpr int flagcxMemcpyHostToDevice=0, FLAGCX_DEVICE_CTA_COUNT=1;
constexpr int SHM_PATH_MAX=128;
#define FLAGCX_INIT 0
#define INFO(...) ((void)0)
#define FLAGCXCHECK(call) do { int result=(call); if(result) return result; } while(0)
#define FLAGCXCHECKGOTO(call, result, label) do { result=(call); if(result) goto label; } while(0)
struct Comm {
  int localRanks, nranks, rank, localRank;
  int *localRankToRank;
  void *bootstrap;
  uint64_t magic;
  struct { void *devPeerPtrs; } ipcTable[1];
};
using flagcxComm_t = Comm *;
struct View {
  int nLocalRanks, nBarriers, barrierIpcIndex, registeredBarrierShmCount;
  uint64_t shmGeneration;
  int *localRankToRank;
  uint64_t *localBarrierFlags;
  uint64_t **barrierPeers, **barrierDevPeerPtrsRaw;
  bool localBarrierFlagsDeviceAllocated;
  void *localBarrierShmPtr;
  void **peerBarrierShmPtrs;
  size_t barrierShmSize;
  flagcxShmHandle_t myShmHandle, *peerShmHandles;
};
using flagcxDevComm_t = View *;
struct Adaptor {
  int (*deviceMemset)(void *, int, size_t, int, void *);
  int (*deviceMalloc)(void **, size_t, int, void *);
  int (*deviceMemcpy)(void *, void *, size_t, int, void *, void *);
  int (*hostGetDevicePointer)(void **, void *);
} adaptor;
Adaptor *deviceAdaptor = &adaptor;
int flagcxParamSignalHostEnable() { return 1; }
template<class... A> int flagcxCommAllocInternalBuffer(A...) { return flagcxSystemError; }
template<class... A> int flagcxConvergeBootstrapStatus(A...) { return flagcxSystemError; }
struct Ipc { int slot; int result() { return flagcxSystemError; } };
template<class... A> Ipc flagcxCommWindowRegisterIpcInternal(A...) { return {0}; }
template<class... A> int bootstrapCollBarrier(A...) { return flagcxSuccess; }
int shmHostRegister(void *, size_t) { return flagcxSuccess; }
int ownStorage, partialStorage, opens=0;
int flagcxShmOpen(char *, size_t, size_t, void **mapping, void **,
                 int references, flagcxShmHandle_t *owner) {
  ++opens;
  *mapping = references>0 ? &ownStorage : &partialStorage;
  *owner = reinterpret_cast<void *>(references>0 ? 0x11 : 0x22);
  // Attachment failed and its own rollback could not close this output.
  return references>0 ? flagcxSuccess : flagcxRemoteError;
}
"""
        self.compile_run(harness + body + r"""
int main() {
  int ranks[] = {0,1};
  Comm comm = {}; comm.localRanks=comm.nranks=2; comm.localRankToRank=ranks;
  View view = {};
  assert(setupIpcBarriers(&comm, &view)==flagcxRemoteError);
  assert(opens==2 && view.nLocalRanks==2);
  assert(view.myShmHandle==reinterpret_cast<void *>(0x11));
  assert(view.peerShmHandles[1]==reinterpret_cast<void *>(0x22));
  assert(view.peerBarrierShmPtrs[1]==&partialStorage);
  assert(view.registeredBarrierShmCount==0);
  free(view.peerShmHandles); free(view.peerBarrierShmPtrs);
  free(view.localRankToRank);
}
""")

    def test_gda_enable_and_build_binding_agreement(self):
        utils = (ROOT / "flagcx/service/utils.cc").read_text()
        common = (ROOT / "flagcx/adaptor/device_api/devnet/dev_net.cc").read_text()
        config = common[common.index("struct flagcxDevNetConfig {"):
                        common.index(function(common, "flagcxDevNetCreateComm"))]
        self.compile_run(r"""
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>
enum flagcxResult_t {
  flagcxSuccess, flagcxInvalidArgument, flagcxSystemError,
  flagcxInvalidUsage, flagcxNotSupported
};
struct Comm { int nranks, rank; void *bootstrap; };
typedef Comm *flagcxComm_t;
struct flagcxDevCommRequirements {
  int intraBarrierCount, interBarrierCount, interSignalCount, interCounterCount;
};
constexpr unsigned flagcxDeviceTriggerCompletionCapacity = 1u << 24;
int flagcxParamSignalHostEnable() { return 0; }
struct Adaptor { const char *name; bool isGda; };
static Adaptor devNetAdaptor = {"Mock GDA", false};
static int mismatch, gathers;
const char *flagcxGetEnv(const char *name) { return std::getenv(name); }
flagcxResult_t flagcxConvergeBootstrapStatus(Comm *, flagcxResult_t local,
                                            flagcxResult_t *common) {
  *common = local; return flagcxSuccess;
}
flagcxResult_t bootstrapCollAllGather(void *, void *, size_t);
#define FLAGCXCHECK(call) do { flagcxResult_t r = (call); \
  if (r != flagcxSuccess) return r; } while (0)
""" + function(utils, "flagcxReadGdaInteger") + "\n" +
            function(utils, "flagcxReadGdaConfig") + "\n" + config + r"""
flagcxResult_t bootstrapCollAllGather(void *, void *data, size_t bytes) {
  assert(bytes == sizeof(flagcxDevNetConfig)); ++gathers;
  flagcxDevNetConfig *all = static_cast<flagcxDevNetConfig *>(data);
  all[1] = all[0];
  switch (mismatch) {
    case 1: all[1].enabled ^= 1; break;
    case 2: all[1].gda ^= 1; break;
    case 3: all[1].wantsNet ^= 1; break;
    case 4: all[1].forceOneSidedNet ^= 1; break;
    case 5: all[1].valid = 0; break;
    case 6: all[1].binding[0] ^= 1; break;
    case 7: all[1].interSignalCount = 1; break;
    case 8: all[1].interBarrierCount = 2; break;
    case 9: all[1].signalContexts++; break;
    case 10: all[1].signalHostEnable ^= 1; break;
    case 11: all[1].ipcBarriers ^= 1; break;
    case 12: all[1].oneSided ^= 1; break;
  }
  return flagcxSuccess;
}
int main() {
  assert(flagcxReadGdaConfig(nullptr) == flagcxInvalidArgument);
  // The old name is ignored, even when it conflicts with the new setting.
  for (const char *old : {"0", "1", "garbage"}) {
    setenv("FLAGCX_DEVNET_ENABLE", old, 1);
    int value = -1;
    unsetenv("FLAGCX_GDA_ENABLE");
    assert(flagcxReadGdaConfig(&value) == flagcxSuccess && value == 1);
    setenv("FLAGCX_GDA_ENABLE", "", 1);
    assert(flagcxReadGdaConfig(&value) == flagcxSuccess && value == 1);
    setenv("FLAGCX_GDA_ENABLE", "0", 1);
    assert(flagcxReadGdaConfig(&value) == flagcxSuccess && value == 0);
    setenv("FLAGCX_GDA_ENABLE", "1", 1);
    assert(flagcxReadGdaConfig(&value) == flagcxSuccess && value == 1);
  }
  unsetenv("FLAGCX_DEVNET_ENABLE");
  Comm comm = {1, 0, nullptr};
  bool enabled = false;
  flagcxDevCommRequirements reqs{0, 1, 0, 0};
  auto configure = [&](bool wantsNet, bool force) {
    return flagcxDevNetConfigure(&comm, reqs, 2, wantsNet, force, &enabled);
  };
  for (int binding = 0; binding != 2; ++binding) {
    devNetAdaptor.isGda = binding != 0;
    unsetenv("FLAGCX_GDA_ENABLE");
    assert(configure(true, true) == flagcxSuccess);
    assert(enabled == (binding != 0) && gathers == 0);
    setenv("FLAGCX_GDA_ENABLE", "0", 1);
    assert(configure(false, false) == flagcxSuccess);
    assert(!enabled);
    assert(configure(true, false) == flagcxSuccess);
    assert(!enabled);
    for (const char *text : {"-1", "2", "garbage", "1x", "999999999999999999999999"}) {
      setenv("FLAGCX_GDA_ENABLE", text, 1);
      assert(configure(true, false) == flagcxInvalidArgument);
    }
  }
  setenv("FLAGCX_GDA_ENABLE", "1", 1);
  comm.nranks = 2;
  for (mismatch = 0; mismatch != 13; ++mismatch) {
    flagcxResult_t expected = mismatch == 0 || mismatch == 2 || mismatch == 6
                                 ? flagcxSuccess : mismatch == 5
                                 ? flagcxInvalidArgument : flagcxInvalidUsage;
    assert(configure(true, false) == expected);
    if (expected == flagcxSuccess) assert(enabled == (mismatch == 0));
  }
  assert(gathers == 13);
  mismatch = 7;
  reqs.interSignalCount = 2;
  assert(configure(true, false) == flagcxInvalidUsage);
  reqs.interSignalCount = -1;
  assert(configure(true, false) == flagcxInvalidArgument);
  reqs.interSignalCount = 1;
  assert(configure(true, false) == flagcxSuccess);
}
""")

    def test_gda_creation_fallback_requires_collective_cleanup(self):
        source = (ROOT / "flagcx/adaptor/device_api/devnet/dev_net.cc").read_text()
        self.compile_run(r"""
#include <cassert>
#include <initializer_list>
#include <vector>
enum flagcxResult_t {
  flagcxSuccess, flagcxInvalidArgument, flagcxSystemError, flagcxInvalidUsage,
  flagcxNotSupported, flagcxInternalError, flagcxRemoteError,
  flagcxUnhandledDeviceError
};
struct Comm {};
typedef Comm *flagcxComm_t;
struct DevComm {
  int netUseGda;
  void *gdaHostOwner, *gdaDeviceContext;
};
typedef DevComm *flagcxDevComm_t;
struct flagcxDevCommRequirements {};
static flagcxResult_t createResult, destroyResult;
static bool retainOwner, missingContext;
static int destroys;
static unsigned convergenceRound;
static std::vector<flagcxResult_t> peer;
flagcxResult_t create(Comm *, DevComm *dev,
                      const flagcxDevCommRequirements *) {
  if (createResult == flagcxSuccess || retainOwner) {
    dev->gdaHostOwner = dev;
    if (!missingContext) dev->gdaDeviceContext = dev;
  }
  return createResult;
}
flagcxResult_t destroy(DevComm *dev) {
  ++destroys;
  if (destroyResult == flagcxSuccess)
    dev->gdaHostOwner = dev->gdaDeviceContext = nullptr;
  return destroyResult;
}
struct Adaptor {
  const char *name;
  flagcxResult_t (*createComm)(Comm *, DevComm *, const flagcxDevCommRequirements *);
  flagcxResult_t (*destroyComm)(DevComm *);
};
static Adaptor devNetAdaptor = {"Mock GDA", create, destroy};
flagcxResult_t flagcxConvergeBootstrapStatus(Comm *, flagcxResult_t local,
                                            flagcxResult_t *common) {
  assert(convergenceRound < peer.size());
  *common = local != flagcxSuccess ? local : peer[convergenceRound];
  ++convergenceRound;
  return flagcxSuccess;
}
#define FLAGCXCHECK(call) do { flagcxResult_t r = (call); \
  if (r != flagcxSuccess) return r; } while (0)
#define INFO(...) ((void)0)
""" + function(source, "flagcxDevNetCreateComm") + r"""
int main() {
  Comm comm;
  flagcxDevCommRequirements req;
  auto run = [&](flagcxResult_t result, std::initializer_list<flagcxResult_t> peers,
                 flagcxResult_t expected, bool useGda) {
    createResult = result; peer = peers; convergenceRound = 0; destroys = 0;
    DevComm dev = {};
    assert(flagcxDevNetCreateComm(&comm, &dev, &req) == expected);
    assert((dev.netUseGda != 0) == useGda);
    assert(convergenceRound == peer.size());
    return dev;
  };
  destroyResult = flagcxSuccess;
  run(flagcxSuccess, {flagcxSuccess, flagcxSuccess}, flagcxSuccess, true);
  // Clean capability, device, and resource failures select Proxy.
  for (auto failure : {flagcxNotSupported, flagcxSystemError, flagcxRemoteError,
                       flagcxUnhandledDeviceError})
    run(failure, {failure, flagcxSuccess}, flagcxSuccess, false);
  // Local resources or a peer's retained owner must prevent fallback.
  retainOwner = true;
  DevComm dev = run(flagcxNotSupported, {flagcxNotSupported, flagcxSuccess},
                    flagcxNotSupported, false);
  assert(dev.gdaHostOwner != nullptr);
  retainOwner = false;
  run(flagcxNotSupported, {flagcxNotSupported, flagcxRemoteError},
      flagcxRemoteError, false);
  run(flagcxInvalidArgument, {flagcxSuccess, flagcxSuccess},
      flagcxInvalidArgument, false);
  // A broken publication contract is an error, never a successful fallback.
  missingContext = true;
  dev = run(flagcxSuccess, {flagcxSuccess, flagcxSuccess, flagcxSuccess},
            flagcxInternalError, false);
  assert(destroys == 1 && dev.gdaHostOwner == nullptr);
  missingContext = false;
  destroyResult = flagcxRemoteError;
  dev = run(flagcxSuccess, {flagcxSuccess, flagcxInternalError, flagcxSuccess},
            flagcxRemoteError, false);
  assert(destroys == 1 && dev.gdaHostOwner != nullptr);
}
""")

    def test_gda_signal_storage_without_barrier_channels(self):
        source = (ROOT / "flagcx/adaptor/device_api/devnet/xpu_netio_gda_host.cc").read_text()
        start = source.index("    const bool barrierStorageValid =")
        end = source.index("    if ((owner->caps.operation_bits", start)
        self.compile_run(r"""
#include <cassert>
#include <climits>
#include <cstdint>
struct DevComm {
  int interBarrierCount, nTeamRanks, barrierSignalBase, signalCount;
};
bool valid(const DevComm *devComm) {
""" + source[start:end] + r"""
  return barrierStorageValid;
}
int main() {
  DevComm dev = {0, 0, 2, 2};
  assert(valid(&dev)); // Two indexed user signals, no Barrier storage.
  dev.interBarrierCount = 1;
  assert(!valid(&dev));
  dev.nTeamRanks = 4; dev.signalCount = 6;
  assert(valid(&dev));
  dev.signalCount = 5; assert(!valid(&dev));
  dev.interBarrierCount = -1; assert(!valid(&dev));
  dev = {INT_MAX, INT_MAX, 0, INT_MAX}; assert(!valid(&dev));
  dev = {0, 1, -1, 1}; assert(!valid(&dev));
}
""")

    def test_custom_op_agrees_before_collective_dev_comm_creation(self):
        source = (ROOT / "flagcx/flagcx.cc").read_text()
        init = function(source, "flagcxCommInitRankInternal")
        # Include the actual dispatch and final status vote, not just the helpers.
        dispatch = init[init.rindex("  flagcxDevCommRequirements reqs ="):]
        self.compile_run(r"""
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <future>
#include <thread>
#define FLAGCX_DEVICE_API_VENDOR 1
#define FLAGCX_DEVICE_CTA_COUNT 8
#define FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER {}
#define INFO(...) ((void)0)
enum flagcxResult_t { flagcxSuccess, flagcxSystemError, flagcxNotSupported };
struct flagcxDevCommRequirements { int intraBarrierCount; bool intraMulticast; };
struct flagcxDevCommState { bool hasMulticast; void *devComm; };
struct Comm {
  int rank, nranks, round, creates;
  bool nativeDestroyFinalize, internalBuffersNeedPeerClose, nativeCloseNeedsAgreement;
  bool initRollbackPending, initRollbackNeedsAgreement;
  void *heteroComm, *hostComm, *homoComm;
  Comm *bootstrap;
};
using flagcxComm_t = Comm *;
enum Case { Ready, Disabled, NoKernel, BadReqs, Fallback, NoMemory, CreateFailed };
static thread_local Case mode;
static thread_local void *flagcxCustomAllReduceImpl;
static thread_local int live;
bool flagcxParamCustomOpEnable() { return mode != Disabled; }
struct Adaptor {
  flagcxResult_t (*devCommReqsInit)(void *, flagcxDevCommRequirements *);
  int (*symMulticastSupported)(int *);
} sdk = {[](void *, flagcxDevCommRequirements *r) {
  r->intraBarrierCount = 3;
  return mode == BadReqs ? flagcxSystemError :
         mode == Fallback ? flagcxNotSupported : flagcxSuccess;
}, nullptr};
Adaptor *cclAdaptors[] = {&sdk}, *deviceAdaptor = &sdk;
constexpr int flagcxCCLAdaptorDevice = 0;
bool builtinCompatFinalize(Adaptor *) { return false; }
template<class T> flagcxResult_t flagcxCalloc(T **p, int n) {
  *p = static_cast<T *>(calloc(n, sizeof(T)));
  assert(*p);
  ++live;
  return flagcxSuccess;
}
flagcxResult_t flagcxCalloc(flagcxDevCommState **p, int n) {
  if (mode == NoMemory) return flagcxSystemError;
  return flagcxCalloc<flagcxDevCommState>(p, n);
}
void release(void *p) { if (p) --live; std::free(p); }
#define free release
// Match collectives by sequence, including the outer initialization vote.
enum Op { Status, Policy, Create };
using Message = std::pair<Op, int>;
static std::promise<Message> (*mailbox)[5];
int exchange(Comm *c, Op op, int value) {
  int i = c->round++;
  assert(i < 5);
  mailbox[c->rank][i].set_value({op, value});
  auto peer = mailbox[1-c->rank][i].get_future();
  assert(peer.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
  auto msg = peer.get();
  assert(msg.first == op);
  return msg.second;
}
flagcxResult_t bootstrapCollAllGather(Comm *c, int *flags, size_t bytes) {
  assert(bytes == sizeof(int));
  flags[1-c->rank] = exchange(c, Policy, flags[c->rank]);
  return flagcxSuccess;
}
flagcxResult_t flagcxConvergeBootstrapStatus(Comm *c, flagcxResult_t local,
                                             flagcxResult_t *common) {
  auto peer = static_cast<flagcxResult_t>(exchange(c, Status, local));
  *common = local == flagcxSuccess ? peer : local;
  return flagcxSuccess;
}
flagcxResult_t flagcxDevCommCreate(Comm *c, const flagcxDevCommRequirements *r, void **) {
  ++c->creates;
  assert(r->intraBarrierCount == (mode == Fallback ? FLAGCX_DEVICE_CTA_COUNT : 3));
  int peerFailed = exchange(c, Create, mode == CreateFailed);
  return peerFailed || mode == CreateFailed ? flagcxSystemError : flagcxSuccess;
}
flagcxResult_t flagcxDevCommStateInitStaging(Comm *, flagcxDevCommState *s) {
  assert(!s->hasMulticast && live == 1);
  free(s);
  return flagcxSuccess;
}
""" + "\n".join(function(source, name) for name in (
            "flagcxCustomOpRequirements", "flagcxCommInitPolicy",
            "flagcxDevCommStateInit")) + r"""
flagcxResult_t initRank(Comm **comm) {
""" + dispatch + r"""
int main() {
  for (Case scenario : {Ready, Disabled, NoKernel, BadReqs, Fallback, NoMemory, CreateFailed}) {
    std::promise<Message> messages[2][5];
    mailbox = messages;
    auto run = [&](int rank) {
      Comm c{};
      Comm *comm = &c;
      c.rank = rank;
      c.nranks = 2;
      c.bootstrap = &c;
      // Keep failure cases homogeneous. Exercise both existing policy bits
      // alongside the new opt-out bit when the peer disables custom ops.
      if (scenario == Disabled) {
        c.heteroComm = rank ? &c : nullptr;
        c.hostComm = rank ? nullptr : &c;
      }
      mode = rank ? scenario : Ready;
      flagcxCustomAllReduceImpl = mode == NoKernel ? nullptr : &c;
      bool skip = scenario == Disabled || scenario == NoKernel || scenario == BadReqs;
      bool failed = scenario == NoMemory;
      assert(initRank(&comm) == (failed ? flagcxSystemError : flagcxSuccess));
      assert(c.initRollbackPending == failed && c.initRollbackNeedsAgreement);
      assert(c.internalBuffersNeedPeerClose == (scenario == Disabled));
      assert(c.nativeCloseNeedsAgreement == (scenario == Disabled));
      assert(c.creates == (!skip && !failed) && !live);
      assert(c.round == (skip ? 3 : failed ? 4 : 5));
    };
    std::thread peer(run, 1);
    run(0);
    peer.join();
  }
}
""")

    def test_gda_finalize_retries_retire_qps_before_local_cleanup(self):
        lifecycle = (ROOT / "flagcx/adaptor/flagcx_device.cc").read_text()
        source = (ROOT / "flagcx/flagcx.cc").read_text()
        destroy = function(lifecycle[lifecycle.index(
            'extern "C" flagcxResult_t flagcxDevCommDestroy('):],
            "flagcxDevCommDestroy")
        admission = destroy[destroy.index("  devComm->cleanupStarted = true;"):
                            destroy.index("  const bool internalOwner")]
        header = (ROOT / "flagcx/core/include/global_comm.h").read_text()
        stages = next(line for line in header.splitlines()
                      if line.startswith("enum class flagcxShmemClose "))
        phases = source.index("enum {", source.index("static flagcxResult_t flagcxCommProgressClose("))
        decisions = source[phases:source.index("static flagcxResult_t flagcxCommAgreeIpcClose(")]
        program = stages + r"""
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
enum flagcxResult_t {
  flagcxSuccess, flagcxRemoteError, flagcxInvalidUsage, flagcxInProgress
};
struct DevComm {
  bool cleanupStarted;
  void *gdaHostOwner;
  int gdaDraining, gdaQuiesced;
  DevComm *previousActive, *retiredNext;
  bool backendDestroyed;
  int id;
};
typedef DevComm *flagcxDevComm_t;
struct Hetero {
  bool importsClosedConfirmed;
  DevComm *devCommHandle;
};
struct Comm {
  int rank, nranks, deviceOrdinal, finalizePhase;
  bool internalBuffersNeedPeerClose, nativeCloseNeedsAgreement;
  void *bootstrap;
  bool deviceOrdinalValid, finalizeLocalDone, finalized, closing;
  bool ipcClosingImports, internalImportsConfirmed, initRollbackNeedsAgreement;
  Hetero *heteroComm;
  struct Mem { Mem *activeNext; bool runnerOwned; } *activeDevMems;
  struct State { DevComm *devComm; Mem *sendStagedMem, *recvStagedMem; } *devCommState;
  void *internalBuffers;
  int localFrees, cacheFrees, failRank;
  std::vector<int> collective;
  DevComm *devNetCommHandle, *pendingDevCommCleanup, *activeDevComms;
  DevComm *retiredDevComms;
  struct {
    bool managed, active, postPending, ownerPending, awaitingDecision, relayCleanupAgreed;
    flagcxShmemClose shmem;
    flagcxResult_t frozen;
  } closeProgress;
};
typedef Comm *flagcxComm_t;
using flagcxDevMem_t = Comm::Mem *;
// Match the production macro: InProgress needs an explicit return check.
#define FLAGCXCHECK(call) do { flagcxResult_t r = (call); \
  if (r != flagcxSuccess && r != flagcxInProgress) return r; } while (0)
struct Rendezvous {
  std::mutex mutex;
  std::condition_variable changed;
  int arrived = 0;
  flagcxResult_t pending = flagcxSuccess;
  std::vector<flagcxResult_t> results;
  flagcxResult_t converge(flagcxResult_t local) {
    std::unique_lock<std::mutex> lock(mutex);
    size_t round = results.size();
    if (local != flagcxSuccess) pending = local;
    if (++arrived == 2) {
      results.push_back(pending);
      pending = flagcxSuccess; arrived = 0;
      changed.notify_all();
    } else {
      bool ready = changed.wait_for(lock, std::chrono::seconds(5), [&] {
        return results.size() > round;
      });
      assert(ready && "ranks entered different destruction collectives");
    }
    return results[round];
  }
};
static Rendezvous *rendezvous;
static int scenario, prepareCalls[2], nicRetired[2], released[2];
static bool failed[2];
static thread_local Comm *current;
flagcxResult_t prepare(DevComm *dev) {
  int rank = current->rank;
  ++prepareCalls[rank];
  dev->gdaDraining = 1;
  flagcxResult_t local = flagcxSuccess;
  if (scenario == 1 && rank == 0 && !failed[rank]) {
    failed[rank] = true; local = flagcxRemoteError;
  }
  flagcxResult_t common = rendezvous->converge(local);
  if (common != flagcxSuccess) return common;
  local = flagcxSuccess;
  if (scenario == 2 && rank == 0 && !failed[rank]) {
    failed[rank] = true; local = flagcxRemoteError;
  } else if (!nicRetired[rank]) {
    ++nicRetired[rank];
  }
  common = rendezvous->converge(local);
  if (common == flagcxSuccess) dev->gdaQuiesced = 1;
  return common;
}
struct Adaptor { flagcxResult_t (*prepareCommDestroy)(DevComm *); };
static Adaptor devNetAdaptor = {prepare};
flagcxResult_t flagcxDevMemDestroy(Comm *c, Comm::Mem *mem) {
  assert(mem == c->activeDevMems && !mem->runnerOwned);
  if (c->rank == c->failRank && !failed[c->rank]) {
    failed[c->rank] = true;
    return flagcxRemoteError;
  }
  c->activeDevMems = mem->activeNext;
  ++c->localFrees;
  return flagcxSuccess;
}
flagcxResult_t flagcxDevCommRetryPendingCleanup(Comm *c) {
  assert(c->pendingDevCommCleanup);
  c->collective.push_back(3);
  c->pendingDevCommCleanup = nullptr;
  return flagcxSuccess;
}
flagcxResult_t flagcxDevCommDestroy(Comm *c, DevComm *owner) {
  assert(owner == c->activeDevComms && owner);
  if (!owner->backendDestroyed) {
    c->collective.push_back(owner->id);
    owner->backendDestroyed = true;
    if (owner->id == 2 && c->rank == c->failRank)
      return flagcxInProgress; // One cache release must be retried.
  }
  c->activeDevComms = owner->previousActive;
  ++c->cacheFrees;
  return flagcxSuccess;
}
""" + function(source, "flagcxCommCloseLocalDevMems") + "\n" + function(
            source, "flagcxCommCloseShmemOwners") + "\n" + function(
            lifecycle, "flagcxCommPrepareGdaDestroy") + r"""
flagcxResult_t flagcxCommFinalizePhase(Comm *comm, int phase) {
  if (phase != 2) return flagcxSuccess;
  if (comm->closeProgress.shmem == flagcxShmemClose::Finish) {
    assert(!comm->devCommState->devComm && !comm->activeDevComms);
    return flagcxSuccess;
  }
  if (comm->closeProgress.shmem != flagcxShmemClose::Inactive)
    return flagcxCommCloseShmemOwners(comm);
  int rank = comm->rank;
  if ((scenario == 0 || scenario == 7) && rank == 0 && !failed[rank]) {
    failed[rank] = true;
    return scenario == 7 ? flagcxInProgress : flagcxRemoteError;
  }
  // Local release must never enter a collective, even after a partial failure.
  auto release = [&](DevComm *dev) {
    if (dev->gdaHostOwner != nullptr) {
      assert(dev->gdaQuiesced && nicRetired[rank] == 1);
      ++released[rank];
      dev->gdaHostOwner = nullptr;
    }
  };
  for (DevComm *dev = comm->activeDevComms; dev; dev = dev->previousActive)
    release(dev);
  for (DevComm *dev = comm->retiredDevComms; dev; dev = dev->retiredNext)
    release(dev);
  comm->activeDevComms = comm->retiredDevComms = nullptr;
  comm->devNetCommHandle = comm->pendingDevCommCleanup = nullptr;
  if (scenario == 3 && rank == 1 && !failed[rank]) {
    failed[rank] = true; return flagcxRemoteError;
  }
  return flagcxSuccess;
}
struct DeviceAdaptor { flagcxResult_t (*setDevice)(int); };
static DeviceAdaptor *deviceAdaptor;
bool flagcxGroupIsOpen() { return false; }
""" + decisions + r"""
flagcxResult_t flagcxConvergeBootstrapStatus(Comm *, flagcxResult_t local,
                                            flagcxResult_t *common) {
  *common = rendezvous->converge(local);
  return flagcxSuccess;
}
flagcxResult_t flagcxCommProgressClose(Comm *c, flagcxResult_t local) {
  auto &p = c->closeProgress;
  if (!p.active) {
    p.active = true;
    p.frozen = local;
    return flagcxInProgress;
  }
  p.active = false;
  return rendezvous->converge(p.frozen);
}
""" + function(source, "flagcxCommAgreeIpcClose") + r"""
flagcxResult_t flagcxHeteroCommRollbackInit(Hetero **) { return flagcxSuccess; }
flagcxResult_t flagcxCommCatalogNativeOwners(Comm *) { return flagcxSuccess; }
""" + function(source, "flagcxCommRunClosePhases") + "\n" + function(
            source, "flagcxCommFinalizeInternal") + "\n" + function(
            source, "flagcxCommRollbackInit") + r"""
flagcxResult_t drainBeforeDestroy(Comm *comm, DevComm *devComm) {
""" + admission + r"""
  return flagcxSuccess;
}
int main() {
  // Native Finalize still needs a decision only for managed peer closes.
  Comm native{};
  native.finalizePhase = flagcxNativeFinalizePhase;
  native.nranks = 2;
  assert(!flagcxCommNeedsCloseDecision(&native));
  native.closeProgress.managed = true;
  assert(flagcxCommNeedsCloseDecision(&native));
  native.nranks = 1;
  assert(!flagcxCommNeedsCloseDecision(&native));
  for (int rollback = 0; rollback != 2; ++rollback)
  for (scenario = 0; scenario != 8; ++scenario) {
    Rendezvous exchange; rendezvous = &exchange;
    DevComm gda[2] = {}, proxy[2] = {};
    Comm comm[2] = {};
    for (int rank = 0; rank != 2; ++rank) {
      prepareCalls[rank] = nicRetired[rank] = released[rank] = 0;
      failed[rank] = false;
      gda[rank].gdaHostOwner = &gda[rank];
      proxy[rank].previousActive = &gda[rank];
      comm[rank].rank = rank;
      comm[rank].nranks = 2;
      comm[rank].bootstrap = &exchange;
      comm[rank].internalBuffersNeedPeerClose = true;
      comm[rank].finalizePhase = 2;
      comm[rank].initRollbackNeedsAgreement = true;
      comm[rank].activeDevComms = &proxy[rank];
      comm[rank].devNetCommHandle = &gda[rank];
      if (scenario == 4) {
        comm[rank].devNetCommHandle = nullptr;
        comm[rank].pendingDevCommCleanup = &gda[rank];
        gda[rank].gdaDraining = 1;
      } else if (scenario == 5) {
        comm[rank].devNetCommHandle = nullptr;
        proxy[rank].previousActive = nullptr;
      } else if (scenario == 6) {
        comm[rank].devNetCommHandle = nullptr;
        comm[rank].activeDevComms = nullptr;
        comm[rank].retiredDevComms = &gda[rank];
      }
    }
    auto run = [&](flagcxResult_t expected) {
      std::thread ranks[2];
      for (int rank = 0; rank != 2; ++rank)
        ranks[rank] = std::thread([&, rank] {
          current = &comm[rank];
          auto result = rollback ? flagcxCommRollbackInit(current)
                                 : flagcxCommFinalizeInternal(current);
          assert(result == expected);
        });
      for (auto &rank : ranks) rank.join();
    };
    if (scenario < 4 || scenario == 7) {
      run(scenario == 7 ? flagcxInProgress : flagcxRemoteError);
      for (int rank = 0; rank != 2; ++rank) {
        assert(prepareCalls[rank] == 1);
        assert(released[rank] ==
               ((scenario == 0 || scenario == 7) ? rank : scenario == 3));
      }
    }
    run(flagcxSuccess);
    for (int rank = 0; rank != 2; ++rank) {
      assert(comm[rank].finalizePhase == (rollback ? 6 : 8));
      assert(comm[rank].internalImportsConfirmed);
      assert(comm[rank].devNetCommHandle == nullptr);
      assert(comm[rank].pendingDevCommCleanup == nullptr);
      assert(prepareCalls[rank] == (scenario == 5 ? 0 :
                                  scenario == 1 || scenario == 2 ? 2 : 1));
      assert(nicRetired[rank] == (scenario == 5 ? 0 : 1));
      assert(released[rank] == (scenario == 5 ? 0 : 1));
    }
  }
  // Run the same phase driver with partial managed votes and blocking votes.
  for (int bad : {0, 1}) for (bool managed : {false, true}) {
    Rendezvous exchange; rendezvous = &exchange;
    Comm comm[2]{};
    std::thread ranks[2];
    for (int rank = 0; rank != 2; ++rank) {
      failed[rank] = false;
      ranks[rank] = std::thread([&, rank] {
        auto &c = comm[rank];
        c.rank = rank;
        c.nranks = 2;
        c.bootstrap = &exchange;
        c.failRank = bad;
        c.finalizePhase = 2;
        c.closeProgress.managed = managed;
        c.closeProgress.shmem = flagcxShmemClose::Prepare;
        DevComm first{}, second{}, pending{}, shell{};
        first.id = 1;
        second.id = 2;
        second.previousActive = &first;
        shell.backendDestroyed = true;
        shell.previousActive = &second;
        c.activeDevComms = rank == bad ? &second : &shell;
        c.pendingDevCommCleanup = &pending;
        Comm::Mem runner{nullptr,true}, staged{&runner,false}, window{&staged,false};
        Comm::State state{&first,&staged,nullptr};
        c.devCommState = &state;
        c.activeDevMems = rank == bad ? &window : &staged;
        auto run = [&] {
          for (int step=0; step<80; ++step) {
            auto r = flagcxCommRunClosePhases(&c, 3);
            if (r != flagcxInProgress) return r;
            // This model always commits. The socket-pair test exercises
            // the actual DestroyStep decision handshake and cancellation.
            if (c.closeProgress.awaitingDecision) {
              assert(managed && !c.closeProgress.postPending);
              assert(c.closeProgress.shmem == flagcxShmemClose::Drain);
              c.closeProgress.awaitingDecision = false;
              c.closeProgress.ownerPending = true;
            }
            if (c.closeProgress.shmem == flagcxShmemClose::Drain &&
                c.activeDevComms == &second && second.backendDestroyed)
              assert(c.collective == std::vector<int>({3,2}));
          }
          assert(false);
          return flagcxInvalidUsage;
        };
        assert(run() == flagcxRemoteError);
        assert(c.collective.empty() && c.pendingDevCommCleanup);
        assert(run() == flagcxSuccess);
        assert(c.collective == std::vector<int>({3,2,1}));
        assert(c.localFrees == (rank == bad) && c.activeDevMems == &staged);
        assert(c.cacheFrees == (rank == bad ? 2 : 3) && !state.devComm);
        assert(c.finalizePhase == 3 && c.closeProgress.shmem == flagcxShmemClose::Inactive);
      });
    }
    for (auto &rank : ranks) rank.join();
  }
  // Standalone destruction must retire before it can transfer IPC owners.
  scenario = 4;
  Rendezvous exchange; rendezvous = &exchange;
  Comm comm[2]{};
  DevComm dev[2]{};
  std::thread ranks[2];
  for (int rank = 0; rank != 2; ++rank) {
    prepareCalls[rank] = nicRetired[rank] = 0;
    comm[rank].rank = rank;
    comm[rank].devNetCommHandle = &dev[rank];
    dev[rank].gdaHostOwner = &dev[rank];
    ranks[rank] = std::thread([&, rank] {
      current = &comm[rank];
      assert(drainBeforeDestroy(current, &dev[rank]) == flagcxSuccess);
    });
  }
  for (auto &rank : ranks) rank.join();
  // After collective retirement, a rank-local retry must not rendezvous again.
  for (int rank = 0; rank != 2; ++rank) {
    current = &comm[rank];
    assert(dev[rank].cleanupStarted && dev[rank].gdaQuiesced);
    assert(drainBeforeDestroy(current, &dev[rank]) == flagcxSuccess);
    assert(prepareCalls[rank] == 1);
  }
}
"""
        self.compile_run(program)

    def test_default_host_backends_exclude_device_completions(self):
        adaptor = ROOT / "flagcx/adaptor"
        source = (adaptor / "flagcx_device.cc").read_text()
        program = r"""
#include <cassert>
#include "device_utils.h"
static_assert(FLAGCX_DEVICE_HAS_NET_TRANSPORT == EXPECT_TRANSPORT, "wrong backend");
struct Comm { bool hasNonContiguousRanks, hasUnequalNodeSizes; };
using flagcxComm_t = Comm *;
struct flagcxDevCommRequirements {
  int interBarrierCount, interSignalCount, interCounterCount;
  bool interForceEnable;
};
enum flagcxResult_t { flagcxSuccess, flagcxNotSupported };
enum { flagcxDevApiDefault, vendor };
struct Backend { int kind; } backend, *devApiBackend = &backend;
#define WARN(...)
""" + function(source, "flagcxCheckDeviceRequirements") + r"""
int main() {
  Comm comm{};
  flagcxDevCommRequirements reqs{};
  backend.kind = EXPECT_TRANSPORT ? vendor : flagcxDevApiDefault;
  assert(flagcxCheckDeviceRequirements(&comm, &reqs) == flagcxSuccess);
  assert(flagcxCheckDeviceRequirements(&comm) == flagcxSuccess);
  for (int mask = 1; mask < 16; ++mask) {
    reqs = {mask & 1, (mask >> 1) & 1, (mask >> 2) & 1, bool(mask & 8)};
    assert((flagcxCheckDeviceRequirements(&comm, &reqs) == flagcxSuccess)
           == EXPECT_TRANSPORT);
  }
}
"""
        for platform in ("ASCEND", "KUNLUNXIN", "ENFLAME"):
            for enabled in (0, 1):
                mode = ("FLAGCX_ENFLAME_DEVICE_API" if platform == "ENFLAME"
                        else "FLAGCX_COMM_TRAITS_SHMEM")
                with self.subTest(platform=platform, enabled=enabled):
                    self.compile_run(program, {"tops/tops_runtime.h": ""}, flags=(
                        "-I" + str(adaptor / "include"), f"-DUSE_{platform}_ADAPTOR",
                        f"-DEXPECT_TRANSPORT={enabled}",
                        "-D" + (mode if enabled else "FLAGCX_COMM_TRAITS_DEFAULT")))

    def test_local_buffer_failures_converge_before_signal_setup(self):
        backend = (ROOT / "flagcx/adaptor/device_api/default_dev_api_backend.cc").read_text()
        layout = (ROOT / "flagcx/core/include/kernel_proxy_completion.h").read_text()
        program = r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#define WARN(...) ((void)0)
constexpr int FLAGCX_DEVICE_CTA_COUNT = 1;
constexpr unsigned flagcxDeviceTriggerCompletionCapacity = 64;
enum flagcxResult_t { flagcxSuccess, flagcxInvalidArgument, flagcxNotSupported,
                      flagcxSystemError, flagcxRemoteError };
enum { flagcxMemDevice, flagcxMemHost };
struct Comm { int nranks; };
using flagcxComm_t = Comm *;
struct Device {
  int counterCount, signalCount, nTeamRanks;
  uint64_t *epochBuffer, *counterBuffer, *counterDeviceBuffer;
  void *completionCounterBuffer;
};
using flagcxDevComm_t = Device *;
struct flagcxDevCommRequirements { int interSignalCount, interBarrierCount, interCounterCount; };
struct Adaptor {
  int step, fault;
  uint64_t buffers[3][4];
  flagcxResult_t deviceMalloc(void **ptr, size_t bytes, int, void *) {
    assert(bytes <= sizeof(buffers[0]));
    if (++step == fault) return flagcxSystemError;
    *ptr = buffers[step == 1 ? 0 : step == 3 ? 1 : 2];
    return flagcxSuccess;
  }
  flagcxResult_t deviceMemset(void *ptr, int, size_t bytes, int, void *) {
    assert(ptr && bytes <= sizeof(buffers[0]));
    return ++step == fault ? flagcxSystemError : flagcxSuccess;
  }
  flagcxResult_t (*hostGetDevicePointer)(void **, void *);
} adaptor, *deviceAdaptor = &adaptor;
int votes;
flagcxResult_t localResult, peerResult, bootstrapResult;
flagcxResult_t flagcxConvergeBootstrapStatus(Comm *comm, flagcxResult_t local,
                                              flagcxResult_t *common) {
  assert(comm->nranks == 2);
  ++votes;
  localResult = local;
  *common = local == flagcxSuccess ? peerResult : local;
  return bootstrapResult;
}
""" + function(layout, "flagcxKernelCompletionBytes") + function(
            layout, "flagcxKernelCompletionLayout") + function(backend, "setupLocalBuffers") + r"""
int main() {
  Comm comm{2};
  flagcxDevCommRequirements reqs{1,0,2};
  auto create = [&](int fault, bool mapped = false) {
    Device dc{};
    size_t bytes = 0;
    votes = adaptor.step = 0;
    adaptor.fault = fault;
    return setupLocalBuffers(&comm, &dc, &reqs, 2, mapped, &bytes);
  };
  // Exercise each local allocation and clear, then a peer-only failure.
  for (int fault = 1; fault <= 5; ++fault) {
    peerResult = flagcxSuccess;
    assert(create(fault) == flagcxSystemError);
    assert(votes == 1 && localResult == flagcxSystemError && adaptor.step == fault);
  }
  peerResult = flagcxSystemError;
  assert(create(0) == flagcxSystemError);
  assert(votes == 1 && localResult == flagcxSuccess && adaptor.step == 5);
  peerResult = flagcxSuccess;
  assert(create(0, true) == flagcxNotSupported && votes == 1);
  assert(create(0) == flagcxSuccess && votes == 1);
  reqs.interCounterCount = 0;
  peerResult = flagcxSystemError;
  assert(create(0) == flagcxSystemError && votes == 1 && adaptor.step == 2);
  bootstrapResult = flagcxRemoteError;
  assert(create(1) == flagcxRemoteError && votes == 1);
  comm.nranks = 1;
  assert(create(0) == flagcxSuccess && votes == 0);
}
"""
        for word in ("uint32_t", "uint64_t"):
            with self.subTest(word=word):
                self.compile_run(program, flags=(f"-DDefaultCompletionWord={word}",))

    def test_cuda_ipc_clears_only_its_own_recoverable_errors(self):
        source = (ROOT / "flagcx/adaptor/device/cuda_adaptor.cc").read_text()
        ipc = "\n".join(function(source, name) for name in (
            "cudaIpcResult", "cudaAdaptorIpcMemHandleGet", "cudaAdaptorIpcMemHandleOpen"))
        self.compile_run(r"""
#include <cassert>
#include <cstddef>
#include <initializer_list>
enum flagcxResult_t {flagcxSuccess, flagcxInvalidArgument, flagcxUnhandledDeviceError};
enum cudaError_t {cudaSuccess, cudaErrorInvalidValue, cudaErrorInvalidDevice,
                  cudaErrorInvalidResourceHandle, cudaErrorTooManyPeers,
                  cudaErrorPeerAccessUnsupported, cudaErrorNotSupported, cudaErrorUnknown};
struct Handle { int base; };
using flagcxIpcMemHandle_t = Handle *;
constexpr int cudaIpcMemLazyEnablePeerAccess = 1;
cudaError_t pending, result;
cudaError_t cudaPeekAtLastError() { return pending; }
cudaError_t cudaGetLastError() {
  auto err = pending; pending = cudaSuccess; return err;
}
cudaError_t cudaIpcGetMemHandle(int *, void *) { return pending = result; }
cudaError_t cudaIpcOpenMemHandle(void **, int, int) { return pending = result; }
""" + ipc + r"""
int main() {
  Handle handle{};
  void *ptr = nullptr;
  for (auto err : {cudaErrorInvalidValue, cudaErrorInvalidDevice, cudaErrorInvalidResourceHandle,
                   cudaErrorTooManyPeers, cudaErrorPeerAccessUnsupported, cudaErrorNotSupported}) {
    result = err;
    assert(cudaAdaptorIpcMemHandleGet(&handle, &handle) == flagcxUnhandledDeviceError);
    assert(pending == cudaSuccess);
    assert(cudaAdaptorIpcMemHandleOpen(&handle, &ptr) == flagcxUnhandledDeviceError);
    assert(pending == cudaSuccess);
  }
  pending = result = cudaErrorInvalidValue;
  assert(cudaAdaptorIpcMemHandleOpen(&handle, &ptr) == flagcxUnhandledDeviceError);
  assert(pending == cudaErrorInvalidValue);
  pending = cudaSuccess;
  result = cudaErrorUnknown;
  assert(cudaAdaptorIpcMemHandleGet(&handle, &handle) == flagcxUnhandledDeviceError);
  assert(pending == cudaErrorUnknown);
  assert(cudaIpcResult(cudaSuccess, cudaErrorInvalidValue) == flagcxUnhandledDeviceError);
  assert(pending == cudaErrorUnknown);
  pending = result = cudaSuccess;
  assert(cudaAdaptorIpcMemHandleOpen(&handle, &ptr) == flagcxSuccess);
}
""")

    def test_signal_atomic_agreement_uses_physical_devices(self):
        api = ROOT / "flagcx/adaptor/device_api"
        source = (api / "default_dev_api_backend.cc").read_text()
        create = function(source, "defaultDevApiCommCreate")
        start = create.rindex("  if (sizeof(DefaultCompletionWord)", 0,
                              create.index("signalAtomicAgreement("))
        routing = create[start:create.index("  if (oneSidedRequested && forceOneSidedNet", start)]
        program = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
enum flagcxResult_t {flagcxSuccess, flagcxNotSupported, flagcxSystemError,
                     flagcxUnhandledDeviceError};
#define FLAGCXCHECK(expr) do { auto rc = (expr); if (rc != flagcxSuccess) return rc; } while (0)
#define WARN(...) ((void)0)
struct Comm { int rank, nranks, localRanks, commType, deviceOrdinal; bool deviceOrdinalValid; void *bootstrap; };
using flagcxComm_t = Comm *;
enum {flagcxCommunicatorHomo, mixed};
int votes = 0;
int failVote = 0;
flagcxResult_t peer = flagcxSuccess;
flagcxResult_t flagcxConvergeBootstrapStatus(Comm *, flagcxResult_t local, flagcxResult_t *common) {
  *common = ++votes == failVote ? peer : local;
  return flagcxSuccess;
}
#ifdef USE_NVIDIA_ADAPTOR
#include <cstdlib>
#include <new>
bool failAllocation = false;
void *operator new(std::size_t bytes) {
  if (!failAllocation)
    if (void *ptr = std::malloc(bytes ? bytes : 1)) return ptr;
  throw std::bad_alloc();
}
void operator delete(void *ptr) noexcept { std::free(ptr); }
enum cudaError_t {cudaSuccess, cudaErrorInvalidDevice, cudaErrorNotSupported, cudaErrorUnknown};
enum {cudaDevP2PAttrNativeAtomicSupported, cudaDevAttrHostNativeAtomicSupported};
int native = 1, host = 0, queries = 0, gathers = 0, clears = 0;
cudaError_t pending = cudaSuccess, lookup = cudaSuccess, attribute = cudaSuccess;
cudaError_t cudaPeekAtLastError() { return pending; }
cudaError_t cudaGetLastError() {
  auto err = pending; ++clears; pending = cudaSuccess; return err;
}
flagcxResult_t pciStatus = flagcxSuccess;
flagcxResult_t pciId(char *pci, int, int dev) {
  assert(dev == 5); pci[0] = 'a'; return pciStatus;
}
struct Adaptor {
  decltype(&pciId) getDevicePciBusId = pciId;
} adaptor, *deviceAdaptor = &adaptor;
char peerAddress = 'b';
cudaError_t cudaDeviceGetByPCIBusId(int *dev, const char *pci) {
  assert(pci[0] == 'b'); *dev = 3; return pending = lookup;
}
cudaError_t cudaDeviceGetP2PAttribute(int *out, int kind, int src, int dst) {
  assert(kind == cudaDevP2PAttrNativeAtomicSupported && src == 5 && dst == 3);
  ++queries; *out = native; return pending = attribute;
}
cudaError_t cudaDeviceGetAttribute(int *out, int kind, int dev) {
  assert(kind == cudaDevAttrHostNativeAtomicSupported && dev == 5);
  *out = host; return pending = attribute;
}
flagcxResult_t bootstrapCollAllGather(void *, void *all, size_t stride) {
  ++gathers;
  auto *p = static_cast<char *>(all);
  assert(p[stride] == (deviceAdaptor->getDevicePciBusId && pciStatus == flagcxSuccess ? 'a' : 0));
  p[0] = peerAddress; return flagcxSuccess;
}
#include "device_api/nvidia_signal_atomic.h"
#endif
""" + function(source, "signalAtomicAgreement") + r"""
int main() {
  Comm comm{1, 2, 2, mixed, 5, true, nullptr};
  int allowed;
  auto agree = [&](bool candidate = true, bool mapped = false,
                   int vote = 0, flagcxResult_t remote = flagcxSuccess) {
    votes = 0;
    failVote = vote;
    peer = remote;
    allowed = candidate;
    return signalAtomicAgreement(&comm, mapped, &allowed);
  };
  assert(agree() == flagcxSuccess && !allowed && !votes);
  comm.commType = flagcxCommunicatorHomo;
  assert(agree() == flagcxSuccess && allowed && votes);
#ifdef USE_NVIDIA_ADAPTOR
  pending = cudaErrorUnknown;
#endif
  // Either rank can rule out the route. Neither should enter the probe.
  assert(agree(false) == flagcxSuccess && !allowed && votes == 1);
  assert(agree(true, false, 1, flagcxNotSupported) == flagcxSuccess && !allowed && votes == 1);
  assert(agree(true, false, 1, flagcxSystemError) == flagcxSystemError && votes == 1);
#ifdef USE_NVIDIA_ADAPTOR
  assert(queries == 1 && gathers == 1 && !clears && pending == cudaErrorUnknown);
  pending = cudaSuccess;
  // Address storage must be ready on both ranks before all-gather.
  failAllocation = true;
  assert(agree() == flagcxSystemError);
  failAllocation = false;
  assert(agree(true, false, 2, flagcxSystemError) == flagcxSystemError);
  assert(gathers == 1);
  adaptor.getDevicePciBusId = nullptr;
  assert(agree() == flagcxSuccess && !allowed);
  adaptor.getDevicePciBusId = pciId;
  peerAddress = 0;
  assert(agree() == flagcxSuccess && !allowed);
  peerAddress = 'b';
  assert(queries == 1 && gathers == 3);
  pciStatus = flagcxSystemError;
  assert(agree() == flagcxSystemError);
  pciStatus = flagcxSuccess;
  assert(agree() == flagcxSuccess && allowed);
  // An absent capability must not mask a remote probe failure.
  native = 0;
  assert(agree(true, false, 3, flagcxUnhandledDeviceError) == flagcxUnhandledDeviceError);
  assert(agree() == flagcxSuccess && !allowed);
  native = 1;
  assert(agree(true, false, 4, flagcxNotSupported) == flagcxSuccess && !allowed);
  assert(agree(true, true) == flagcxSuccess && !allowed);
  host = 1;
  assert(agree(true, true) == flagcxSuccess && allowed);
  lookup = cudaErrorInvalidDevice;
  assert(agree() == flagcxSuccess && !allowed);
  assert(pending == cudaSuccess && clears == 1);
  lookup = cudaSuccess;
  attribute = cudaErrorNotSupported;
  assert(agree(true, true) == flagcxSuccess && !allowed);
  assert(pending == cudaSuccess && clears == 2);
  attribute = cudaErrorInvalidDevice;
  assert(agree() == flagcxUnhandledDeviceError);
  assert(pending == cudaErrorInvalidDevice && clears == 2);
  attribute = cudaSuccess;
  assert(agree(true, true) == flagcxUnhandledDeviceError);
  assert(pending == cudaErrorInvalidDevice && clears == 2);

  // Two local ranks, IPC mapped, no native peer atomic support.
  pending = cudaSuccess;
  native = 0;
  using DefaultCompletionWord = uint64_t;
  struct Requests { int interBarrierCount, interSignalCount; } request{1, 0};
  struct Device {
    int signalIpcSlot, nInterPeers, useP2pSignals, netUseGda, netSignalReady;
    void *signalDevPeerPtrsRaw;
    void *signalBuffer;
  } device{0, 0, 0, 0, 0, nullptr, &request};
  auto route = [&](Comm *comm, int signals, bool forceOneSidedNet = false) {
    const bool hostMappedSignals = false;
    auto *devComm = &device;
    auto *reqs = &request;
    reqs->interSignalCount = signals;
""" + routing + r"""
    return flagcxSuccess;
  };
  votes = queries = gathers = 0;
  assert(route(&comm, 0) == flagcxSuccess);
  assert(!votes && !queries && !gathers);
  device.netUseGda = 1;
  pciStatus = flagcxSystemError;
  assert(route(&comm, 1) == flagcxSuccess && !votes && !queries && !gathers);
  device.netUseGda = 0;
  assert(route(&comm, 1) == flagcxSystemError);
  pciStatus = flagcxSuccess;
  assert(route(&comm, 1, true) == flagcxNotSupported && !queries);
  assert(route(&comm, 1) == flagcxNotSupported && queries == 1);
  device.netSignalReady = 1;
  assert(route(&comm, 1) == flagcxSuccess && !device.useP2pSignals);
  comm.nranks = 4;
  device.nInterPeers = 1;
  device.netSignalReady = 0;
  assert(route(&comm, 0) == flagcxNotSupported);
  device.netSignalReady = 1;
  assert(route(&comm, 0) == flagcxSuccess);
#endif
}
"""
        self.compile_run(program)
        self.compile_run(program, {"cuda_runtime_api.h": ""},
                         flags=("-DUSE_NVIDIA_ADAPTOR", "-I" + str(api.parent / "include")))

    def test_unified_net_forwarding_preserves_context_coop_and_flush_guards(self):
        source = (ROOT / "bindings/ir/flagcx_device_unified_ir_impl.h").read_text()
        backend = (ROOT / "flagcx/adaptor/device_api/default_dev_api_backend.cc").read_text()
        traits = (ROOT / "flagcx/adaptor/include/device_api/default_comm_traits.h").read_text()
        proxy = backend.index("  if (!devComm->netUseGda && comm->heteroComm != nullptr &&")

        readiness = backend[backend.index("  // GDA readiness comes from its published device context") :
                            backend.index("  if (!devComm->netUseGda && oneSidedRequested && forceOneSidedNet &&", proxy)]
        copy_ready = next(line for line in traits.splitlines()
                          if "dc.netOneSidedReady = di.netOneSidedReady;" in line)
        utils = (ROOT / "flagcx/adaptor/include/device_utils.h").read_text()
        macros = utils[utils.index("#if FLAGCX_DEVICE_REQUIRES_LOCAL_NET_DESCRIPTOR"):
                       utils.index("// IR extern")]
        names = ("flagcxDevWaitSignal", "flagcxDevWaitCounter",
                 "flagcxDevReadSignal", "flagcxDevReadCounter", "flagcxDevFlush")
        bodies = "\n".join(
            ("void " if name in (names[0], names[1], names[4]) else "") +
            function(source, name) for name in names)
        harness = r"""
#include <cstdint>
#include <cassert>
#define FLAGCX_IR_EXTERN_C
#define FLAGCX_DEVICE_INLINE_FUNC
#define FLAGCX_IR_GLOBAL_PTR
using flagcxDevSignal_t = int;
using flagcxDevCounter_t = int;
using flagcxDevContext_t = int;
using flagcxDevCoopKind_t = int;
using flagcxDevMemoryOrder_t = int;
static int syncs;
struct flagcxCoopAny {
  int kind;
  void sync() const { ++syncs; }
};
flagcxCoopAny flagcxMakeCoopFromKind(int kind) { return {kind}; }
static int seenContext, seenCoop, seenSlot, seenBits, seenOrder, calls, fences;
static uint64_t seenLeast;
enum flagcxResult_t { flagcxSuccess, flagcxInternalError };
struct Registration { void *fullSendComms; };
struct Hetero { int oneSideHandleCount; Registration *oneSideHandles[1]; };
struct HostComm { Hetero *heteroComm; };
struct HostDevComm {
  int contextCount, netOneSidedReady, netUseGda;
  void *gdaDeviceContext, *fifoBuffers[2];
};
flagcxResult_t publishReadiness(HostComm *comm, HostDevComm *devComm) {
""" + readiness + r"""
  return flagcxSuccess;
}
struct Base {
  int netOneSidedReady;
""" + function(traits, "isOneSidedTransportReady") + r"""
  static void populateFromInternal(Base &dc, const HostDevComm &di) {
""" + copy_ready + r"""
  }
};
struct flagcxDevComm { Base _commBase; bool hasNet; int _contextCount, _counterCount, _signalCount; };
void flagcxRejectDeviceOperation() {}
bool flagcxDevCommHasNetContexts(const flagcxDevComm &comm) { return comm.hasNet && comm._contextCount > 0; }
namespace DeviceAPI { namespace Intrin {
void threadfenceSystem() { ++fences; }
void threadfenceDevice() { ++fences; }
} }
struct flagcxDevNet {
  int context;
  bool ready;
  flagcxDevNet(const flagcxDevComm &dc, int id)
      : context(id), ready(dc._commBase.isOneSidedTransportReady()) {}
  bool usesGda() const { return TEST_GDA_BINDING; }
  bool isDataTransportReady() const { return ready; }
  void record(int coop, int slot, uint64_t least, int bits, int order) const {
    seenContext = context; seenCoop = coop; seenSlot = slot;
    seenLeast = least; seenBits = bits; seenOrder = order; ++calls;
  }
  void waitSignal(flagcxCoopAny coop, int slot, uint64_t least, int bits, int order) const {
    record(coop.kind, slot, least, bits, order);
  }
  void waitCounter(flagcxCoopAny coop, int slot, uint64_t least, int bits, int order) const {
    record(coop.kind, slot, least, bits, order);
  }
  uint64_t readSignal(int slot, int bits, int order) const {
    record(-1, slot, 0, bits, order); return UINT64_C(0xfedcba9876543210);
  }
  uint64_t readCounter(int slot, int bits, int order) const {
    record(-1, slot, 0, bits, order); return UINT64_C(0xabcdef0123456789);
  }
  void flush(flagcxCoopAny coop, int order) const {
    coop.sync(); record(coop.kind, -1, 0, 0, order); coop.sync();
  }
};
const void *flagcxDevNetGetFromCommS(const void *comm, int context) {
  static flagcxDevNet net(*(const flagcxDevComm *)comm, 0);
  net = flagcxDevNet(*(const flagcxDevComm *)comm,context); return &net;
}
// Reintroducing a dependency on any legacy entry must fail this compilation.
__attribute__((deprecated)) void flagcxDevNetWaitSignalS(const void *, int, int, uint64_t, int, int);
__attribute__((deprecated)) void flagcxDevNetWaitCounterS(const void *, int, int, uint64_t, int, int);
__attribute__((deprecated)) uint64_t flagcxDevNetReadSignalS(const void *, int, int, int);
__attribute__((deprecated)) uint64_t flagcxDevNetReadCounterS(const void *, int, int, int);
__attribute__((deprecated)) void flagcxDevNetFlushS(const void *, int, int);
"""
        main = r"""
int main() {
  void *handle = reinterpret_cast<void *>(0x1000);
  Registration registration = {handle};
  Hetero hetero = {1, {&registration}};
  HostComm hostComm = {&hetero};
  HostDevComm host = {}; host.contextCount = 1;
#if TEST_GDA_BINDING
  host.netUseGda = 1; host.gdaDeviceContext = handle;
  hostComm.heteroComm = nullptr; // GDA has no Proxy mesh or FIFO.
#else
  host.fifoBuffers[0] = handle;
#endif
  assert(publishReadiness(&hostComm, &host) == flagcxSuccess);
  flagcxDevComm comm = {}; comm.hasNet = true;
  comm._contextCount = 2; comm._counterCount = 11; comm._signalCount = 10;
  flagcxDevWaitCounter(&comm, 11, 0, 32, 1, 1, 2);
  assert(!flagcxDevReadSignal(&comm, 10, 64, 1, 2) && !calls);
  Base::populateFromInternal(comm._commBase, host);
  assert(comm._commBase.isOneSidedTransportReady());
  const uint64_t least = UINT64_C(0x123456789abcdef0);
  flagcxDevWaitSignal(&comm, 7, least, 64, 3, 2, 4);
  assert(seenContext == 3 && seenSlot == 7 && seenLeast == least);
  assert(seenCoop == 2 && seenBits == 64 && seenOrder == 4);
  flagcxDevWaitCounter(&comm, 8, least + 1, 32, 4, 3, 5);
  assert(seenContext == 4 && seenSlot == 8 && seenLeast == least + 1);
  assert(seenCoop == 3 && seenBits == 32 && seenOrder == 5);
  assert(flagcxDevReadSignal(&comm, 9, 64, 5, 6) == UINT64_C(0xfedcba9876543210));
  assert(seenContext == 5 && seenSlot == 9 && seenBits == 64 && seenOrder == 6);
  assert(flagcxDevReadCounter(&comm, 10, 32, 6, 7) == UINT64_C(0xabcdef0123456789));
  assert(seenContext == 6 && seenSlot == 10 && seenBits == 32 && seenOrder == 7);
  int before = calls;
  flagcxDevFlush(&comm, 7, 4, 8);
  assert(calls == before + FLAGCX_DEVICE_HAS_NET_TRANSPORT);
  assert(syncs == 2 * FLAGCX_DEVICE_HAS_NET_TRANSPORT);
  if (FLAGCX_DEVICE_HAS_NET_TRANSPORT) {
    assert(seenContext == 7 && seenCoop == 4 && seenOrder == 8);
  }
  before = calls;
  comm._commBase.netOneSidedReady = 0;
  flagcxDevFlush(&comm, 7, 4, 8);
  assert(calls == before);
  comm._commBase.netOneSidedReady = 1; comm.hasNet = false;
  flagcxDevFlush(&comm, 7, 4, 8);
  assert(calls == before && fences == 3);
  // Proxy still requires its mesh and every context's FIFO.
  for (int missing = 0; missing != 3; ++missing) {
    host = {}; host.contextCount = 1;
    host.fifoBuffers[0] = missing == 1 ? nullptr : handle;
    hostComm.heteroComm = missing == 2 ? nullptr : &hetero;
    assert(publishReadiness(&hostComm, &host) == flagcxSuccess);
    Base::populateFromInternal(comm._commBase, host);
    assert(comm._commBase.isOneSidedTransportReady() == (missing == 0));
    comm.hasNet = true; before = calls;
    int beforeSync = syncs;
    flagcxDevFlush(&comm, 7, 4, 8);
    int expected = (missing == 0) * FLAGCX_DEVICE_HAS_NET_TRANSPORT;
    assert(calls == before + expected && syncs == beforeSync + 2 * expected);
  }
#if TEST_GDA_BINDING
  for (int missing = 0; missing != 2; ++missing) {
    host = {}; host.netUseGda = 1;
    host.gdaDeviceContext = missing == 0 ? nullptr : handle;
    host.contextCount = missing == 0 ? 1 : 0;
    assert(publishReadiness(&hostComm, &host) == flagcxInternalError);
    assert(host.netOneSidedReady == 0);
  }
#endif
}
"""
        for local, transport, gda in ((0, 1, 1), (1, 1, 1), (1, 0, 1),
                                      (0, 1, 0), (1, 1, 0)):
            with self.subTest(local_descriptor=local, net_transport=transport, gda=gda):
                self.compile_run(harness + macros + "static bool " +
                                 function(source, "flagcxValidCompletionContext") + "static bool " +
                                 function(source, "flagcxValidCompletionSlot") + "static bool " +
                                 function(source, "flagcxValidSignalRequest") + bodies + main, flags=(
                    f"-DFLAGCX_DEVICE_REQUIRES_LOCAL_NET_DESCRIPTOR={local}",
                    f"-DFLAGCX_DEVICE_HAS_NET_TRANSPORT={transport}",
                ) + (f"-DTEST_GDA_BINDING={gda}",))

    def test_unified_barrier_dispatch_preserves_split_operations_and_parameters(self):
        source = (ROOT / "bindings/ir/flagcx_device_unified_ir_impl.h").read_text()
        scalar = (ROOT / "bindings/ir/flagcx_device_scalar_ir_impl.h").read_text()
        utils = (ROOT / "flagcx/adaptor/include/device_utils.h").read_text()
        macros = utils[utils.index("#if FLAGCX_DEVICE_REQUIRES_LOCAL_NET_DESCRIPTOR"):
                       utils.index("// IR extern")]
        names = ["flagcxDevBarrierArrive", "flagcxDevBarrierWait",
                 "flagcxDevBarrierSync"]
        legacy = "\n".join(
            f"__attribute__((deprecated)) void flagcx{team}Barrier{op}S(...);"
            for team in ("Intra", "Inter", "World") for op in ("Arrive", "Wait", "Sync"))
        self_source = r"""
#include <cassert>
#include <cstdint>
#define FLAGCX_IR_EXTERN_C
#define FLAGCX_DEVICE_INLINE_FUNC
#define FLAGCX_IR_GLOBAL_PTR
int rejected;
bool ready = true;
bool flagcxValidCompletionContext(const void *) { return ready; }
void flagcxRejectDeviceOperation() { ++rejected; }
enum { FLAGCX_COOP_BLOCK = 2, FLAGCX_MEMORY_SCOPE_THREAD = 3,
       FLAGCX_MEMORY_ORDER_RELAXED = 1, FLAGCX_MEMORY_ORDER_ACQUIRE,
       FLAGCX_MEMORY_ORDER_RELEASE, FLAGCX_MEMORY_ORDER_ACQ_REL };
using flagcxDevTeamKind_t = int;
using flagcxDevContext_t = int;
using flagcxDevCoopKind_t = int;
using flagcxDevMemoryOrder_t = int;
using flagcxDevMemoryScope_t = int;
enum { FLAGCX_TEAM_INTRA, FLAGCX_TEAM_INTER, FLAGCX_TEAM_WORLD };
enum class flagcxDevNetFenceLevel { Relaxed, Put, Get };
struct flagcxTeamTagIntra { enum { kind = 0 }; };
struct flagcxTeamTagInter { enum { kind = 1 }; };
struct flagcxTeamTagWorld { enum { kind = 2 }; };
struct flagcxCoopAny { int kind; };
flagcxCoopAny flagcxMakeCoopFromKind(int kind) { return {kind}; }
struct CommBase {
  int teamRank = 2;
  int getRank() const { return 9; }
  int getSize() const { return 16; }
  int getIntraSize() const { return 4; }
};
struct flagcxDevComm { CommBase _commBase; };
namespace DeviceAPI { using Comm = CommBase; }
struct flagcxTeam {
  struct { int nRanks, rank, stride; } _teamBase;
  flagcxTeam(int n, int r, int s) : _teamBase{n, r, s} {}
  flagcxTeam(decltype(_teamBase) team) : _teamBase(team) {}
};
flagcxTeam flagcxTeamIntra(const flagcxDevComm &) { return {{4, 1, 1}}; }
struct flagcxDevNet {
  CommBase _dc;
  int context;
  flagcxDevNet(const flagcxDevComm &, int id) : context(id) {}
};
const void *flagcxDevNetGetFromCommS(const void *comm, int id) {
  static flagcxDevNet net(*(const flagcxDevComm *)comm, 0);
  net.context = id; return &net;
}
struct Trace { int team, coop, context, index, count, rank, stride, op, order;
  bool multimem; flagcxDevNetFenceLevel fence;
};
static Trace seen;
void record(int tag, int coop, int context, uint32_t index, flagcxTeam team, bool multi) {
  seen = {tag, coop, context, (int)index, team._teamBase.nRanks,
          team._teamBase.rank, team._teamBase.stride, -1, -1, multi,
          flagcxDevNetFenceLevel::Put};
}
struct Backend {
  void arrive(int order, flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    seen.op = 0; seen.order = order; seen.fence = fence;
  }
  void wait(int order, flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    seen.op = 1; seen.order = order; seen.fence = fence;
  }
  void sync(int order, flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    seen.op = 2; seen.order = order; seen.fence = fence;
  }
};
template <typename Tag, typename Coop> struct flagcxDevBarrier {
  flagcxDevBarrier(Coop coop, const flagcxDevNet &net, flagcxTeam team, uint32_t index) {
    assert((int)Tag::kind == FLAGCX_TEAM_INTER);
    record(Tag::kind, coop.kind, net.context, index, team, false);
  }
  flagcxDevBarrier(Coop coop, flagcxTeamTagWorld, const flagcxDevNet &net,
                    uint32_t index, bool multi) {
    assert((int)Tag::kind == FLAGCX_TEAM_WORLD);
    record(Tag::kind, coop.kind, net.context, index, {{16, 9, 1}}, multi);
  }
  void sync(int order, flagcxDevNetFenceLevel fence) {
    seen.op = 2; seen.order = order; seen.fence = fence;
  }
};
template <typename Coop> struct flagcxDevBarrier<flagcxTeamTagIntra, Coop> {
  Backend _impl;
  flagcxDevBarrier(Coop coop, const flagcxDevComm &, flagcxTeam team,
                    uint32_t index, bool multi) {
    record(FLAGCX_TEAM_INTRA, coop.kind, -1, index, team, multi);
  }
  void arrive(int order) { _impl.arrive(order); }
  void wait(int order) { _impl.wait(order); }
  void sync(int order) { _impl.sync(order); }
};
"""
        main = r"""
int main() {
  flagcxDevComm comm;
  flagcxDevBarrierSync(nullptr, 0, 0, 0, 2, 4, 0);
  flagcxDevBarrierSync(&comm, 0, 0, 0, 3, 4, 0);
  flagcxDevBarrierSync(&comm, 0, 0, 0, 2, 4, 4);
  flagcxDevBarrierSync(&comm, 0, 0, 0, 2, 5, 0);
  flagcxDevBarrierArrive(&comm, 0, 0, 0, 2, 2, 0);
  flagcxDevBarrierWait(&comm, 0, 0, 0, 2, 3, 0);
  ready = false;
  flagcxDevBarrierSync(&comm, 1, 0, 0, 2, 4, 0);
  flagcxDevBarrierSync(&comm, 2, 0, 0, 2, 4, 0);
  ready = true;
  assert(rejected == 8 && seen.count == 0);
  for (int order = -1; order <= 6; ++order) {
    assert(flagcxValidBarrierArriveOrder(order) == (order == 1 || order == 3 || order == 4));
    assert(flagcxValidBarrierWaitOrder(order) == (order == 1 || order == 2 || order == 4));
    assert(flagcxValidBarrierSyncOrder(order) == (order >= 1 && order <= 4));
  }
  for (int team = 0; team < 3; ++team)
    for (int op = team == FLAGCX_TEAM_INTRA ? 0 : 2; op < 3; ++op)
    for (int coop = 0; coop < 3; ++coop) for (int scope = 0; scope < 4; ++scope) {
      if (op == 0) flagcxDevBarrierArrive(&comm, team, 7, 5, coop, 4, scope);
      if (op == 1) flagcxDevBarrierWait(&comm, team, 7, 5, coop, 4, scope);
      if (op == 2) flagcxDevBarrierSync(&comm, team, 7, 5, coop, 4, scope);
      assert(seen.team == team && seen.coop == coop && seen.op == op);
      assert(seen.context == (team == FLAGCX_TEAM_INTRA ? -1 : 5));
      assert(seen.index == 7 && !seen.multimem && seen.order == 4);
      assert(seen.fence == flagcxDevNetFenceLevel::Relaxed);
      assert(seen.count == (team == FLAGCX_TEAM_WORLD ? 16 : 4));
      assert(seen.rank == (team == FLAGCX_TEAM_INTRA ? 1 : team == FLAGCX_TEAM_INTER ? 2 : 9));
      assert(seen.stride == (team == FLAGCX_TEAM_INTER ? 4 : 1));
    }
}
"""
        traits = (ROOT / "flagcx/adaptor/include/device_api/comm_traits.h").read_text()
        self_source += "using flagcxMemoryOrder_t = int;\n"
        self_source += function(traits, "flagcxBarrierCheck") + "\n"
        for op in ("Sync", "Arrive", "Wait"):
            self_source += "constexpr bool " + function(traits, f"flagcxValidBarrier{op}Order") + "\n"
        # A long IR signature can wrap immediately after its return type.
        source = source.replace("FLAGCX_DEVICE_INLINE_FUNC void\n",
                                "FLAGCX_DEVICE_INLINE_FUNC void ")
        bodies = "\n".join(function(source, name) for name in names)
        core = (ROOT / "flagcx/adaptor/include/device_api/flagcx_device_core.h").read_text()
        helper = ("\nflagcxTeam " + function(core, "flagcxInterTeamFromComm") +
                  "\nflagcxTeam " + function(scalar, "flagcxMakeInterTeamFromNet"))
        for local in (0, 1):
            with self.subTest(local_descriptor=local):
                self.compile_run(self_source + macros + legacy + helper + bodies + main,
                                 flags=(f"-DFLAGCX_DEVICE_REQUIRES_LOCAL_NET_DESCRIPTOR={local}",))

    def test_size_suffix_preserves_whitespace_and_numeric_parsing(self):
        source = (ROOT / "test/tools.cc").read_text()
        self.compile_run("#include <cstdio>\n#include <cassert>\n" +
                         function(source, "parsesize") + r"""
int main() {
  assert(parsesize("1G") == 1073741824.0);
  assert(parsesize("1.5 M") == 1572864.0);
  assert(parsesize(" 2\tk ") == 2048.0);
  assert(parsesize("3") == 3.0);
  assert(parsesize("3  ") == 3.0);
  assert(parsesize("4x") == -1.0);
  assert(parsesize("invalid") == -1.0);
}
""")

    def test_torch_check_propagates_outer_result_and_evaluates_once(self):
        source = (ROOT / "plugin/torch/flagcx/include/utils_flagcx.hpp").read_text()
        macro = source[source.index("#define C10D_FLAGCX_CHECK"):
                       source.index("namespace c10d")]
        self.compile_run(r"""
#include <string>
#include <stdexcept>
#include <cassert>
enum flagcxResult_t { flagcxSuccess = 0, flagcxRemoteError = 6 };
template <class F> auto flagcxTorchCoreCall(F fn) -> decltype(fn()) { return fn(); }
static int seenError = -1, reasonCalls = 0, commandCalls = 0;
std::string getFlagcxErrorDetailStr(flagcxResult_t value, int reason) {
  seenError = value; assert(reason == 42); return "failure";
}
#define TORCH_CHECK_WITH(type, predicate, text) \
  do { if (!(predicate)) throw std::runtime_error(text); } while (0)
int reason() { ++reasonCalls; return 42; }
flagcxResult_t command(flagcxResult_t value) { ++commandCalls; return value; }
""" + macro + r"""
int main() {
  flagcxResult_t result = flagcxRemoteError;
  bool threw = false;
  try { C10D_FLAGCX_CHECK(result, reason()); }
  catch (const std::runtime_error &) { threw = true; }
  assert(threw && seenError == flagcxRemoteError && reasonCalls == 1);
  assert(result == flagcxRemoteError);
  C10D_FLAGCX_CHECK(command(flagcxSuccess), reason());
  assert(commandCalls == 1 && reasonCalls == 1);
  try { C10D_FLAGCX_CHECK(command(flagcxRemoteError), reason()); }
  catch (const std::runtime_error &) {}
  assert(commandCalls == 2 && reasonCalls == 2);
}
""")

    def test_staging_arithmetic_on_32_and_64_bit_size_types(self):
        source = (ROOT / "flagcx/adaptor/include/device_api/flagcx_device_internal.h").read_text()
        helpers = (function(source, "flagcxPutValueStagingLayout") + "\n" +
                   function(source, "flagcxKernelPutValueStagingOffset"))
        # Include the split return type, which is on the line before the name.
        helpers = helpers.replace("flagcxKernelPutValueStagingOffset(",
                                  "bool flagcxKernelPutValueStagingOffset(", 1)
        for size_type in ("uint32_t", "uint64_t"):
            with self.subTest(size_type=size_type):
                self.compile_run(r"""
#include <cstdint>
#include <climits>
#include <cassert>
using Size = SIZE_TYPE;
struct flagcxDevCommInternal {
  int putValueStagingContextCount, putValueStagingSlotCount;
  Size putValueStagingKernelBaseSlot, putValueStagingTotalSlotCount;
};
#define size_t Size
""".replace("SIZE_TYPE", size_type) + helpers + r"""
#undef size_t
int main() {
  Size base, slots, bytes;
  assert(flagcxPutValueStagingLayout(8, 2, 4, &base, &slots, &bytes));
  assert(base == 8 && slots == 16 && bytes == 128);
  assert(!flagcxPutValueStagingLayout(-1, 2, 4, &base, &slots, &bytes));
  assert(!flagcxPutValueStagingLayout(INT_MAX, INT_MAX, INT_MAX,
                                    &base, &slots, &bytes));
  flagcxDevCommInternal comm = {2, 4, 8, 16};
  uint64_t offset = 999;
  assert(flagcxKernelPutValueStagingOffset(&comm, 1, 3, &offset));
  assert(offset == 120);
  assert(!flagcxKernelPutValueStagingOffset(&comm, 2, 0, &offset));
  comm.putValueStagingKernelBaseSlot = Size(-2);
  comm.putValueStagingTotalSlotCount = Size(-1);
  assert(!flagcxKernelPutValueStagingOffset(&comm, 1, 3, &offset));
}
""")

    def test_inter_alltoall_verifiers_preserve_peer_scope(self):
        source = (ROOT / "test/unittest/device_api/test_device_api_inter.cpp").read_text()
        helpers = (function(source, "verifyAlltoAll") + "\n" +
                   function(source, "verifyInterAlltoAll"))
        self.compile_run(r"""
#include <cstddef>
#include <cmath>
#include <cassert>
""" + helpers + r"""
int main() {
  float payload[] = {100, 101, 102, 1100, 1101, 1102,
                     2100, 2101, 2102, 3100, 3101, 3102};
  assert(verifyAlltoAll(payload, 3, 4, 1));
  assert(verifyInterAlltoAll(payload, 3, 4, 1, 2));
  payload[0] = -1; // Local peers are excluded from the inter-only check.
  assert(!verifyAlltoAll(payload, 3, 4, 1));
  assert(verifyInterAlltoAll(payload, 3, 4, 1, 2));
  payload[0] = 100;
  payload[6] = -1;
  assert(!verifyInterAlltoAll(payload, 3, 4, 1, 2));
  payload[6] = 2100;
  for (float &value : payload) value += 17;
  assert(!verifyAlltoAll(payload, 3, 4, 1));
}
""")

    def test_inter_alltoall_executes_and_reports_once_per_size(self):
        self.check_alltoall_host_block(gda=False)

    def test_gda_alltoall_checks_immediate_visibility_and_reports_once(self):
        self.check_alltoall_host_block(gda=True)

    def check_alltoall_host_block(self, gda):
        filename = "test_device_api_gda.cpp" if gda else "test_device_api_inter.cpp"
        source = (ROOT / "test/unittest/device_api" / filename).read_text()
        start = source.index("    // --- K14:")
        end = source.index("    if (proc == 0 && color == 0)", start) if gda else source.index("    // --- K15:", start)
        block = source[start:end]
        header = (ROOT / "test/kernel/include/net_gda_test.h").read_text()
        start = header.index("struct flagcxNetGdaVisibilityResult {")
        diagnostic = header[start:header.index("};", start) + 2]
        start = header.index("flagcxResult_t launchKernelGdaAlltoAll(")
        declaration = header[start:header.index(";", start)]
        harness = r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <string>
""" + diagnostic + r"""
enum { flagcxMemDevice, flagcxMemcpyDeviceToHost, flagcxMemcpyHostToDevice };
static int launches;
static bool corrupt;
struct Handle {
  int deviceMemset(void *p, int value, size_t bytes, int, void *) {
    std::memset(p, value, bytes); return 0;
  }
  int deviceMemcpy(void *dst, const void *src, size_t bytes, int, void *) {
    std::memcpy(dst, src, bytes); return 0;
  }
  int streamSynchronize(void *) { return 0; }
};
using flagcxDeviceHandle_t = Handle *;
using flagcxStream_t = void *;
using flagcxDevMem_t = void *;
using flagcxDevComm_t = void *;
using flagcxDataType_t = int;
using flagcxResult_t = int;
struct Resources { void check(int status) { assert(status == 0); } };
struct Reporter {
  int calls = 0;
  std::string status;
  void report(const char *name, size_t size, const char *value) {
    assert(std::string(name) == "K14" && size == 16);
    ++calls; status = value;
  }
};
template<class... T> void printResult(T...) {}
template<class... T> void printSkip(T...) {}
template<class... T> int synchronizeGdaTest(T...) { return 0; }
int MPI_Barrier(int) { return 0; }
int launchKernelNetOneSidedAlltoAll(void *, void *recv, size_t count,
                                    int, void *, void *) {
  ++launches;
  float *values = static_cast<float *>(recv);
  for (int rank = 0; rank != 2; ++rank)
    for (size_t i = 0; i != count; ++i)
      values[rank * count + i] = rank * 1000 + i;
  if (corrupt) values[0] = -1;
  return 0;
}
""" + declaration + r""" {
  (void)requestedChunk;
  int status = launchKernelNetOneSidedAlltoAll(sendMem, recvMem, count, datatype, devComm, stream);
  validation->checkedBytes = 2 * count * sizeof(float);
  validation->mismatchCount = corrupt ? 1 : 0;
  return status;
}
#define fprintf(...) ((void)0)
""" + function(source, "initSendBuff") + "\n" + function(
            source, "verifyAlltoAll") + r"""
void run(bool aligned, bool bad) {
  enum { proc = 0, totalProcs = 2, DATATYPE = 0, splitComm = 0, MPI_COMM_WORLD = 0 };
  float send[4] = {}, recv[4] = {}, host[4] = {};
  void *sendBuff = send, *recvBuff = recv, *hostBuff = host;
  void *sendMem = send, *recvMem = recv, *devComm = nullptr, *stream = nullptr;
  Handle handle;
  Handle *devHandle = &handle;
  Resources resources;
  Reporter reporter;
  const size_t countPerPeer = 2, floatSize = sizeof(recv), size = 16;
  bool allPass = true;
"""
        if gda:
            harness += r"""
  const bool supportsSignal = true;
  unsigned requiredAlignment = aligned ? 4 : 16;
  unsigned alltoallRuns = 0;
  uint64_t deviceResult[4] = {}, hResultBuf[4] = {};
  uint64_t *dResultBuf = deviceResult;
  size_t gdaChunkBytes = 4;
"""
        else:
            harness += "  (void)aligned;\n"
        harness += "  launches = 0; corrupt = bad;\n" + block
        if gda:
            harness += r"""
  assert(launches == (aligned ? 1 : 0));
  assert(alltoallRuns == (aligned ? 1u : 0u));
  assert(reporter.status == (!aligned ? "SKIP" : bad ? "FAIL" : "PASS"));
  assert(allPass == (!aligned || !bad));
"""
        else:
            harness += r"""
  assert(launches == 1);
  assert(reporter.status == (bad ? "FAIL" : "PASS"));
  assert(allPass == !bad);
"""
        harness += r"""
  assert(reporter.calls == 1);
}
int main() {
  run(true, false);
  run(true, true);
  run(false, false);
}
"""
        self.compile_run(harness)

    def test_shmem_signal_consumption(self):
        api = ROOT / "flagcx/adaptor/include/device_api"
        for backend in ("nvshmem", "dushmem"):
            src = (api / (backend + "_comm_traits.h")).read_text()
            methods = src[src.index("// ---- Wait: waitSignal ----"):
                          src.index("// ---- Counter: waitCounter ----")]
            with self.subTest(backend=backend):
                self.compile_run(r"""
#include <cassert>
#include <cstdint>
#define FLAGCX_DEVICE_INLINE_FUNC inline
#define FLAGCX_HOST_DEVICE_INLINE_FUNC inline
#include "completion_sequence.h"
using flagcxDevSignal_t = unsigned;
enum flagcxDeviceMemoryOrder_t { acquire, flagcxDeviceMemoryOrderRelease };
void flagcxRejectDeviceOperation() { throw 1; }
struct Atomic {
  static uint64_t load(uint64_t *p, flagcxDeviceMemoryOrder_t o) {
    assert(o == acquire);
    return *p;
  }
  static void store(uint64_t *p, uint64_t value, flagcxDeviceMemoryOrder_t o) {
    assert(o == flagcxDeviceMemoryOrderRelease);
    *p = value;
  }
};
uint64_t signals[4], shadows[4], waited;
int syncs;
struct Group {
  void sync() const { ++syncs; }
  int threadRank() const { return 0; }
};
enum { """ + backend.upper() + r"""_CMP_GE = 3 };
void """ + backend + r"""_uint64_wait_until(uint64_t *p, int cmp, uint64_t target) {
  assert(p == signals+3 && cmp == 3 && *p >= target && syncs > 0);
  waited = target;
}
struct Net {
  struct { uint64_t *signalBuffer, *shadowBuffer; int signalCount; } _dc;
  int _contextId;
  int """ + function(src[src.index("    signalIndex(flagcxDevSignal_t"):], "signalIndex") + r"""
  uint64_t *""" + function(src, "getSignalPtr") + methods + r"""
};
int main() {
  Net n{{signals, shadows, 2}, 1};
  Group group;
  signals[1] = shadows[1] = 15;
  n.increaseSignalShadow(1, 5);
  assert(!signals[3] && shadows[3] == 5);
  signals[3] = 10;
  n.waitSignalMeetShadow(group, 1, 64, acquire);
  assert(syncs == 2 && waited == 5 && shadows[3] == 5);
  uint64_t before, delta;
  n.waitSignalFollowShadow(group, 1, uint64_t(2), &before, &delta, 64, acquire);
  assert(waited == 7 && before == 5 && delta == 5 && shadows[3] == 10);
  const uint64_t large = (uint64_t(1) << 32) + 9;
  signals[3] += large;
  n.waitSignalFollowShadow(group, 1, uint64_t(1), &before, &delta, 64, acquire);
  assert(before == 10 && delta == large && shadows[3] == signals[3]);
  signals[3] += large;
  uint64_t *unused = nullptr;
  n.waitSignalFollowShadow(group, 1, large, &before, unused, 64, acquire);
  assert(before == large + 10 && shadows[3] == signals[3]);
  ++signals[3];
  n.waitSignalFollowShadow(group, 1, uint64_t(1), unused, unused, 64, acquire);
  assert(shadows[3] == signals[3]);
  assert(!n.getSignalShadowPtr(2));
  n._dc.shadowBuffer = nullptr;
  try { n.resetSignal(1); assert(false); } catch (int) {}
  assert(signals[3] == 2 * large + 11);
  n._dc.shadowBuffer = shadows;
  n.resetSignal(1);
  assert(!shadows[3] && !signals[3] && shadows[1] == 15 && signals[1] == 15);
}
""", headers={"flagcx_kernel_core.h": ""}, flags=("-I" + str(api),))

    def test_follow_shadow_output_width(self):
        api = ROOT / "flagcx/adaptor/include/device_api"
        header = r"""
#define FLAGCX_DEVICE_INLINE_FUNC inline
#define FLAGCX_HOST_DEVICE_INLINE_FUNC inline
#include "completion_sequence.h"
"""
        self.compile_run(header + r"""
#include <cassert>
int main() {
  uint32_t before, delta;
  uint64_t wideBefore, wideDelta;
  flagcxCompletion::reportFollow<uint32_t>(UINT32_MAX, 2, &before, &delta);
  flagcxCompletion::reportFollow<uint32_t>(UINT32_MAX, 2, &wideBefore, &wideDelta);
  assert(before == UINT32_MAX && delta == 3);
  assert(wideBefore == before && wideDelta == delta);
}
""", headers={"flagcx_kernel_core.h": ""}, flags=("-I" + str(api),))
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "flagcx_kernel_core.h").touch()
            for word, output in (("uint64_t", "uint32_t"), ("uint32_t", "uint16_t"),
                                 ("uint64_t", "int64_t"), ("uint64_t", "double")):
                with self.subTest(word=word, output=output):
                    source = header + f"""
void invalid({output} *p) {{
  flagcxCompletion::reportFollow<{word}>(0, 1, p, p);
}}
"""
                    result = subprocess.run(
                        [CXX, "-std=c++11", "-I" + directory, "-I" + str(api),
                         "-x", "c++", "-fsyntax-only", "-"],
                        input=source, capture_output=True, text=True,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("FollowShadow requires an unsigned integer", result.stderr)

    def test_dushmem_strided_barrier_channel(self):
        src = (ROOT / "flagcx/adaptor/include/device_api/dushmem_comm_traits.h").read_text()
        common = (ROOT / "flagcx/adaptor/include/device_api/comm_traits.h").read_text()
        first = common.rindex("template <", 0, common.index("bool flagcxValidTeamPeer("))
        end = common.index("static FLAGCX_HOST_DEVICE_INLINE_FUNC bool\nflagcxValidRange", first)
        body = common[first:end] + src[src.index("// Base of one barrier kind"):src.rindex("#endif")]
        self.compile_run(r"""
#include <cassert>
#include <cstdint>
#include <cstddef>
#define __HIPCC__ 1
#define FLAGCX_DEVICE_INLINE_FUNC inline
#define FLAGCX_HOST_DEVICE_INLINE_FUNC inline
#include "completion_sequence.h"
#define FLAGCX_DEVICE_CTA_COUNT 2
#define FLAGCX_DEVICE_TRAP() throw 1
enum flagcxDeviceMemoryOrder_t { flagcxDeviceMemoryOrderAcqRel };
enum class flagcxDevNetFenceLevel { Relaxed, Get };
struct DushmemBackend {};
struct flagcxTeamTagIntra {};
struct flagcxTeamTagInter {};
struct flagcxTeamTagWorld {};
struct Group {
  void sync() {}
  int threadRank() { return 0; }
  int size() { return 1; }
};
template<class> struct CommTraits {
  using BarrierNotification = flagcxCompletion::PushAtomic;
  struct Comm { uint64_t *gridSyncState; int nRanks, rank, intraSize, intraRank; };
  struct Team { int nRanks, rank, stride; };
  struct Net {};
  struct Multimem {};
};
template<class, class, class> struct Barrier;
enum { DUSHMEM_SIGNAL_ADD = 1 };
int mask;
void dushmemx_signal_op(uint64_t *, uint64_t delta, int op, int pe) {
  assert(delta == 1 && op == DUSHMEM_SIGNAL_ADD);
  mask |= 1 << pe;
}
void dushmem_quiet() {}
""" + body + r"""
int main() {
  uint64_t storage[3 * 2 * 4 * 2] = {};
  CommTraits<DushmemBackend>::Comm dc{storage,4,2,2,1};
  using Inter = Barrier<DushmemBackend,flagcxTeamTagInter,Group>;
  using World = Barrier<DushmemBackend,flagcxTeamTagWorld,Group>;
  Inter inter({}, {}, dc, {2,1,2}, 1);
  World partial({}, flagcxTeamTagInter{}, {}, dc, 1, false, 0);
  assert(inter._base == 0 && partial._base == 0);
  assert(inter._counter == storage + 2*4*2 && partial._counter == inter._counter);
  for (int pe=0; pe<4; ++pe) inter._counter[2*pe+1] = 3;
  inter.sync();
  assert(mask == 5 && inter._epoch[1] == 1 && !inter._epoch[0]);
  mask = 0;
  partial.sync();
  assert(mask == 5 && inter._epoch[1] == 2 && !inter._epoch[0]);
  mask = 0;
  try { inter.sync(flagcxDeviceMemoryOrderAcqRel, flagcxDevNetFenceLevel::Get); assert(false); }
  catch (int) {}
  try { Inter({}, {}, dc, {2,1,2}, 2); assert(false); }
  catch (int) {}
  assert(!mask && inter._epoch[1] == 2);
  using Intra = Barrier<DushmemBackend,flagcxTeamTagIntra,Group>;
  using Team = CommTraits<DushmemBackend>::Team;
  // Two nodes, four local PEs. Node 1 starts at world PE 4.
  for (int stride = -2; stride <= 2; ++stride) {
    if (!stride) continue;
    const bool full = stride == 1 || stride == -1;
    int count = full ? 4 : 2;
    int start = stride < 0 ? 3 : (full ? 0 : 1);
    for (int rank=0; rank<count; ++rank) {
      uint64_t words[3*2*8*2] = {};
      int local = start + rank*stride;
      CommTraits<DushmemBackend>::Comm node{words,8,4+local,4,local};
      Intra b({},node,{count,rank,stride},0);
      assert(b._base == 4+start && b._stride == stride && b._nPes == count);
      mask = 0;
      b.arrive();
      assert(mask == (full ? 0xf0 : 0xa0));
      for (int pe=0; pe<8; ++pe)
        if (mask & (1<<pe)) b._counter[2*pe] = 1;
      b.wait();
      assert(b._epoch[2*node.rank] == 1 && !b._epoch[2*node.rank+1]);
    }
  }
  for (int pe=0; pe<8; ++pe) {
    uint64_t words[3*2*8*2] = {};
    CommTraits<DushmemBackend>::Comm node{words,8,pe,2,pe%2};
    Inter reverse({}, {}, node, {4,3-pe/2,-2}, 1);
    assert(reverse._base == 6+pe%2 && reverse._stride == -2);
    for (int i=pe%2; i<8; i+=2) reverse._counter[2*i+1] = 1;
    mask = 0;
    reverse.sync();
    assert(mask == (pe%2 ? 0xaa : 0x55));
    assert(reverse._epoch[2*pe+1] == 1 && !reverse._epoch[2*pe]);
  }
  mask = 0;
  // The original dc has local rank 1. Reject either endpoint outside the node.
  Team invalidIntra[] = {{2,0,0},{2,0,1},{2,1,-1},{2,0,-2},
                         {2,0,INT32_MIN},{INT32_MIN,0,1}};
  for (Team team : invalidIntra) {
    try { Intra({},dc,team,0); assert(false); } catch (int) {}
  }
  Team invalidInter[] = {{2,0,-1},{2,1,-2},{2,1,0},{1,0,-2}};
  for (Team team : invalidInter) {
    try { Inter({}, {},dc,team,0); assert(false); } catch (int) {}
  }
  assert(!mask);
}
""", headers={"flagcx_kernel_core.h": ""},
            flags=("-Wno-unused-parameter", "-I" + str(ROOT / "flagcx/adaptor/include/device_api")))

    def test_nvshmem_grid_release_can_precede_the_wait(self):
        src = (ROOT / "flagcx/adaptor/include/device_api/nvshmem_comm_traits.h").read_text()
        body = src[src.index("FLAGCX_DEVICE_INLINE_FUNC void\nflagcxNvshmemRequireRelaxedFence"):src.rindex("#endif")]
        self.compile_run(r"""
#include <cassert>
#include <cstdint>
#define __CUDACC__ 1
#define FLAGCX_DEVICE_INLINE_FUNC inline
#define FLAGCX_DEVICE_CTA_COUNT 2
#define FLAGCX_GRID_DIM_X 2
#define FLAGCX_BLOCK_IDX_X (::block)
#define FLAGCX_BLOCK_DIM_X 1
#define FLAGCX_DEVICE_TRAP() throw 1
using nvshmem_team_t = int;
enum { NVSHMEM_TEAM_INVALID = -1, flagcxDeviceMemoryOrderRelaxed,
       flagcxDeviceMemoryOrderRelease, flagcxDeviceMemoryOrderAcquire,
       flagcxDeviceMemoryOrderAcqRel };
using flagcxDeviceMemoryOrder_t = int;
enum class flagcxDevNetFenceLevel { Relaxed, Put };
struct NvshmemBackend {};
struct flagcxTeamTagInter {};
struct flagcxTeamTagIntra {};
struct flagcxTeamTagWorld {};
template<class> struct CommTraits {
  struct Team {};
  struct Net {};
  struct Multimem {};
  struct Comm {
    int rank, nRanks, intraRank, intraSize;
    int intraTeam, interTeam, worldTeam;
    uint64_t *gridSyncState;
  };
};
template<class, class, class> struct Barrier;
int block, reads, native;
uint64_t words[4] = {};
struct NvidiaPlatform {};
template<class> struct PlatformTraits {
  struct Intrin {};
  struct Atomic {
    static uint64_t load(uint64_t *p, int) {
      assert(++reads < 32);
      return *p;
    }
    static void store(uint64_t *p, uint64_t v, int) {
      *p = v;
      // Block 0 releases the delayed CTA before its first load.
      if (block == 1 && p == words + 1) words[3] = v;
    }
  };
};
struct Group { void sync() {} int threadRank() {return 0;} int size() {return 1;} };
void nvshmemx_barrier_block(int) { ++native; }
""" + body + r"""
int main() {
  Group group;
  block = 1;
  nvshmemGridSync(group, 1, words);
  assert(!native && words[1] == 1 && words[3] == 1);
  // Different CTAs can have different generations after a smaller launch.
  block = 0;
  words[0] = words[2] = 7;
  words[1] = 2;
  nvshmemGridSync(group, 1, words);
  assert(native == 1 && words[2] == 8 && words[3] == 2);
  // Both public INTER forms still rendezvous locally when the host omits
  // the singleton native team. Simulate CTA 1 arriving before CTA 0.
  using Inter = Barrier<NvshmemBackend, flagcxTeamTagInter, Group>;
  using World = Barrier<NvshmemBackend, flagcxTeamTagWorld, Group>;
  uint64_t planes[12] = {};
  CommTraits<NvshmemBackend>::Comm dc{0,2,0,2,1,NVSHMEM_TEAM_INVALID,1,planes};
  auto syncInter = [&] { Inter(group, {}, dc, {}, 0).sync(); };
  auto syncPartial = [&] { World(group, flagcxTeamTagInter{}, {}, dc, 0, false, 0).sync(); };
  auto *inter = planes + 4;
  reads = 0;
  inter[1] = 1;
  syncInter();
  assert(native == 1 && inter[2] == 1 && inter[3] == 1);
  inter[1] = 2;
  syncPartial();
  assert(native == 1 && inter[2] == 2 && inter[3] == 2);
  dc.nRanks = 4;
  try { syncInter(); assert(false); } catch (int) {}
  try { syncPartial(); assert(false); } catch (int) {}
  assert(native == 1 && inter[0] == 2 && inter[2] == 2);
  dc.interTeam = 2;
  inter[1] = 3;
  syncInter();
  assert(native == 2 && inter[2] == 3 && inter[3] == 3);
}
""", flags=("-Wno-unused-parameter",))

    def test_aclshmem_counter_capacity_and_failure_cleanup(self):
        src = (ROOT / "flagcx/adaptor/shmem/aclshmem_adaptor.cc").read_text()
        init = (ROOT / "flagcx/adaptor/include/device_api/shmem_init.h").read_text()
        self.compile_run(r"""
#include "aclshmem_adaptor.h"
#include "flagcx_ascend_counter.h"
#include "device_api/aclshmem_state_layout.h"
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <new>
#define WARN(...) ((void)0)
int aclshmem_my_pe() { return 0; }
int aclshmem_n_pes() { return 2; }
enum flagcxResult_t {flagcxSuccess,flagcxInternalError,flagcxInvalidArgument,flagcxSystemError,flagcxUnhandledDeviceError};
struct Comm { int rank,nranks,localRank,localRanks; };
using flagcxComm_t = Comm *;
using flagcxShmemComm_t = flagcxShmemCommInternal *;
struct flagcxDevCommRequirements { int barrierCount,intraBarrierCount,interBarrierCount,interSignalCount,interCounterCount,interContextCount; };
#define FLAGCX_DEV_COMM_REQUIREMENTS_LEGACY_SIZE sizeof(flagcxDevCommRequirements)
enum { ACL_SUCCESS, ACL_MEM_MALLOC_HUGE_FIRST };
flagcxResult_t flagcxShmemStatus(Comm *,flagcxResult_t r){return r;}
alignas(64) unsigned char storage[3*128*4 + 8];
size_t bytes;
int failure;
bool live;
constexpr size_t signalBytes = 3 * 2 * FLAGCX_ACLSHMEM_SIGNAL_SLOTS * sizeof(uint32_t);
alignas(64) unsigned char signals[signalBytes + 8];
bool signalLive;
constexpr size_t gridBytes = FLAGCX_ACLSHMEM_BARRIER_KINDS *
    FLAGCX_ACLSHMEM_BARRIER_INDICES * FLAGCX_ACLSHMEM_BARRIER_SLOTS * sizeof(uint32_t);
alignas(64) unsigned char grid[gridBytes + 8];
bool gridLive;
void *aclshmem_malloc(size_t n) {
  if (n == gridBytes) {
    assert(!gridLive);
    gridLive = true;
    return grid + (failure == 7 ? 8 : 0);
  }
  if (n != signalBytes) return malloc(n);
  if (failure == 4) return nullptr;
  assert(!signalLive);
  signalLive=true;
  return signals + (failure == 5 ? 8 : 0);
}
void aclshmem_free(void *p) {
  if (p == grid || p == grid+8) {
    assert(gridLive);
    gridLive = false;
  } else if (p == signals || p == signals+8) {
    assert(signalLive);
    signalLive=false;
  } else free(p);
}
int aclrtMalloc(void **p,size_t n,int) {
  bytes=n;
  if (failure == 1 || n > sizeof(storage)) return 1;
  assert(!live);
  live=true;
  *p=storage+(failure == 2 ? 8 : 0);
  return 0;
}
int aclrtMemset(void *p,size_t n,int value,size_t count) {
  if (p == storage && failure == 3) return 1;
  if (p == signals && failure == 6) return 1;
  assert(n == count);
  memset(p,value,n);
  return 0;
}
int aclrtFree(void *p) {
  assert(live && (p == storage || p == storage+8));
  live=false;
  return 0;
}
template <typename State>
""" + function(init, "flagcxShmemAllocHostState") + "\n" + function(
            src, "aclshmemAdaptorDevCommCreate") + "\n" + function(src, "aclshmemAdaptorDevCommDestroy") + r"""
int main() {
  Comm c{0,2,0,2};
  flagcxShmemComm_t sc = nullptr;
  flagcxDevCommRequirements r{};
  r.interContextCount=3;
  const int counts[] = {0,1,15,16,17,31,32,33,72,128};
  for (int n : counts) {
    bytes=0;
    r.interCounterCount=n;
    memset(storage,7,sizeof(storage));
    assert(aclshmemAdaptorDevCommCreate(&c,&r,sizeof(r),&sc)==flagcxSuccess);
    assert(sc->counterCount == n && bytes == size_t((n+15)/16)*3*64);
    assert(live == (n != 0));
    for (size_t i=0;i<sizeof(storage);++i) assert(storage[i] == (i<bytes ? 0 : 7));
    assert(aclshmemAdaptorDevCommDestroy(sc)==flagcxSuccess && !live);
  }
  for (failure=1; failure<=3; ++failure) {
    assert(aclshmemAdaptorDevCommCreate(&c,&r,sizeof(r),&sc)==flagcxSystemError);
    assert(sc && aclshmemAdaptorDevCommDestroy(sc)==flagcxSuccess && !live);
  }
  r.interCounterCount=INT_MAX;
  assert(aclshmemAdaptorDevCommCreate(&c,&r,sizeof(r),&sc)==flagcxSystemError);
  assert(bytes == (uint64_t{1}<<31)*3*4 && !sc->counterBuffer);
  assert(aclshmemAdaptorDevCommDestroy(sc)==flagcxSuccess);
  r.interSignalCount=2;
  failure=0;
  for (int n=0; n<=1; ++n) {
    r.interCounterCount=n;
    bytes=0;
    memset(signals,7,sizeof(signals));
    assert(aclshmemAdaptorDevCommCreate(&c,&r,sizeof(r),&sc)==flagcxSuccess);
    assert(signalLive && !sc->shadowBuffer && live == (n != 0));
    assert(bytes == size_t(n)*3*64);
    for (size_t i=0;i<sizeof(signals);++i) assert(signals[i] == (i<signalBytes ? 0 : 7));
    assert(aclshmemAdaptorDevCommDestroy(sc)==flagcxSuccess && !signalLive && !live);
  }
  for (failure=1; failure<=6; ++failure) {
    assert(aclshmemAdaptorDevCommCreate(&c,&r,sizeof(r),&sc)==flagcxSystemError);
    assert(sc && !sc->shadowBuffer && !sc->gridSyncState);
    assert(aclshmemAdaptorDevCommDestroy(sc)==flagcxSuccess && !signalLive && !live);
  }
  // An unaligned barrier allocation must remain owned for collective rollback.
  failure=7;
  memset(grid,7,sizeof(grid));
  assert(aclshmemAdaptorDevCommCreate(&c,&r,sizeof(r),&sc)==flagcxSystemError);
  assert(sc && sc->gridSyncState == reinterpret_cast<uint64_t *>(grid+8));
  assert(gridLive && grid[8] == 7 && !sc->scratchBuffer);
  assert(aclshmemAdaptorDevCommDestroy(sc)==flagcxSuccess);
  assert(!gridLive && !signalLive && !live);
}
""", flags=("-I" + str(ROOT / "flagcx/adaptor/shmem"),
            "-I" + str(ROOT / "flagcx/adaptor/include"),
            "-I" + str(ROOT / "flagcx/include")))

    def test_shmem_collective_allocation_and_cleanup_retry(self):
        root = ROOT / "flagcx/adaptor"
        api = root / "include/device_api"
        common = (root / "flagcx_device.cc").read_text()
        xpu = (root / "shmem/xshmem_adaptor.cc").read_text()
        backend = (api / "shmem_backend.h").read_text()
        self.compile_run(r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include "device_api/xshmem_state_layout.h"
#include "device_api/aclshmem_state_layout.h"
#define FLAGCX_DEVICE_CTA_COUNT 4
#define WARN(...) ((void)0)
#define FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER {}
#define FLAGCX_DEV_COMM_REQUIREMENTS_LEGACY_SIZE offsetof(flagcxDevCommRequirements, intraScratchBytes)
enum flagcxResult_t { flagcxSuccess, flagcxInvalidArgument, flagcxInvalidUsage,
                      flagcxSystemError, flagcxInternalError, flagcxUnhandledDeviceError,
                      flagcxNotSupported };
struct flagcxDevCommRequirements {
  int barrierCount, intraBarrierCount, interBarrierCount, interContextCount,
      interSignalCount, interCounterCount;
  size_t intraScratchBytes;
};
struct Comm {
  int rank, nranks, homoRank, homoRanks, localRank, localRanks;
  int *localRankToRank;
  void *bootstrap;
};
using flagcxComm_t = Comm *;
struct Backend {const char *name;} config, *devApiBackend = &config;
static int phase, peerFailure, calls, failure, symmetric, local, finalized;
static bool failFree;
static flagcxDevCommRequirements remote;
static int remoteContexts;
static const char *remoteBackend;
flagcxResult_t flagcxConvergeBootstrapStatus(Comm *, flagcxResult_t result, flagcxResult_t *out) {
  *out = ++phase == peerFailure ? flagcxSystemError : result;
  return flagcxSuccess;
}
template<typename Layout>
flagcxResult_t bootstrapCollAllGather(void *, Layout *layouts, size_t) {
  layouts[1] = layouts[0];
  if (remoteBackend) {
    memset(layouts[1].backend, 0, sizeof(layouts[1].backend));
    strcpy(layouts[1].backend, remoteBackend);
  }
  layouts[1].scratch = remote.intraScratchBytes;
  layouts[1].counters = remote.interCounterCount;
  layouts[1].contexts = remoteContexts;
  return flagcxSuccess;
}
""" + function(common, "flagcxCheckShmemLayout") + "\n" + function(
            (api / "shmem_init.h").read_text(), "flagcxShmemStatus") + r"""
enum { XSHMEM_TEAM_INVALID = -1, XSHMEMX_TEAM_NODE, XSHMEM_TEAM_WORLD,
       cudaSuccess = 0, cudaMemcpyHostToDevice };
#include "xshmem_adaptor.h"
using flagcxShmemComm_t = flagcxShmemCommInternal *;
using flagcxInnerDevComm_t = void *;
struct Handle { int contextCount; bool shmemInitHeld; void *devComm; };
using flagcxDevComm_t = Handle *;
void *xshmem_malloc(size_t bytes) {
  if (++calls == failure) return nullptr;
  ++symmetric;
  return malloc(bytes);
}
void xshmem_free(void *p) { assert(symmetric-- > 0); free(p); }
template<class T> int cudaMalloc(T **p, size_t bytes) {
  if (++calls == failure) return 1;
  ++local;
  *p = static_cast<T *>(malloc(bytes));
  return 0;
}
int cudaFree(void *p) {
  if (failFree) return 1;
  assert(local-- > 0); free(p); return 0;
}
int cudaMemcpy(void *, void *, size_t, int) { return ++calls == failure; }
int cudaMemset(void *, int, size_t) { return ++calls == failure; }
void *xshmem_get_xshmemi_device_state_h() { return ++calls == failure ? nullptr : &phase; }
""" + function(xpu, "xshmemAdaptorDevCommCreate") + "\n" + function(
            xpu, "xshmemAdaptorDevCommDestroy") + r"""
struct Adaptor {
  decltype(&xshmemAdaptorDevCommCreate) devCommCreate;
  decltype(&xshmemAdaptorDevCommDestroy) devCommDestroy;
  struct Runtime { int refs, failed; } *runtime;
  flagcxResult_t finalize() { ++finalized; return flagcxSuccess; }
} adaptor{ xshmemAdaptorDevCommCreate, xshmemAdaptorDevCommDestroy, nullptr }, *shmemAdaptor = &adaptor;
""" + function(backend, "flagcxCreateShmemState") + "\n" + function(
            backend, "flagcxDestroyShmemState") + r"""
int main() {
  int map[] = {0,1};
  Comm comm{0,2,0,2,0,2,map,map};
  flagcxDevCommRequirements r{1,2,3,2,3,2,128};
  config.name = "xshmem";
  remoteContexts = 2;
  remote = r;
  auto layout = [&] { return flagcxCheckShmemLayout(&comm,&r,sizeof(r),2); };
  assert(layout() == flagcxSuccess);
  ++remoteContexts;
  assert(layout() == flagcxInvalidUsage);
  --remoteContexts;
  remote.intraScratchBytes = 0;
  assert(layout() == flagcxInvalidUsage);
  assert(flagcxCheckShmemLayout(&comm,&r,FLAGCX_DEV_COMM_REQUIREMENTS_LEGACY_SIZE,2)
         == flagcxSuccess);
  remote.interCounterCount = 0;
  assert(layout() == flagcxInvalidUsage);
  config.name = "dushmem";
  assert(layout() == flagcxSuccess); // local counter
  // Same dimensions in either direction. Reject before either implementation
  // can enter a backend-specific bootstrap or a symmetric allocation.
  const auto saved = r;
  remote = r = {};
  remoteContexts = 0;
  for (auto name : {"dushmem", "xshmem"}) {
    config.name = name;
    remoteBackend = !strcmp(name, "xshmem") ? "dushmem" : "xshmem";
    assert(layout() == flagcxNotSupported && !calls);
    remoteBackend = name;
    assert(layout() == flagcxSuccess);
  }
  remoteBackend = nullptr;
  r = saved;
  // Sweep every allocation, copy, clear and the device-state lookup.
  int stages = 0, agreements = 0;
  auto run = [&](int fail, int peer) {
    calls = phase = finalized = 0;
    failure = fail;
    peerFailure = peer;
    Handle owner{2,false,nullptr};
    flagcxShmemComm_t state = nullptr;
    auto result = flagcxCreateShmemState(&comm,&r,sizeof(r),&owner,flagcxSuccess,&state);
    if (fail || peer) assert(result == flagcxSystemError);
    else {
      assert(result == flagcxSuccess && symmetric == 4 && local == 2);
      stages = calls; agreements = phase;
    }
    peerFailure = 0;
    failFree = true;
    if (local) {
      assert(flagcxDestroyShmemState(&comm,&owner) == flagcxUnhandledDeviceError);
      assert(!symmetric && owner.devComm && owner.shmemInitHeld && !finalized);
    }
    failFree = false;
    assert(flagcxDestroyShmemState(&comm,&owner) == flagcxSuccess);
    assert(flagcxDestroyShmemState(&comm,&owner) == flagcxSuccess);
    assert(!owner.devComm && !owner.shmemInitHeld && !symmetric && !local && finalized == 1);
  };
  run(0,0);
  for (int stage=1; stage<=stages; ++stage) run(stage,0);
  for (int n=1; n<=agreements; ++n) run(0,n);
  run(0,0);
}
""", headers={"xshmem/xshmem.h": "using xshmem_team_t = int;\n"},
                         flags=("-I" + str(root / "include"), "-I" + str(root / "shmem")))

    def test_device_comm_copy_initializes_net_contexts_and_rolls_back(self):
        source = (ROOT / "flagcx/adaptor/device_api/default_dev_api_backend.cc").read_text()
        self.compile_run(r"""
#include <pthread.h>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <type_traits>
enum flagcxResult_t {
  flagcxSuccess, flagcxInvalidArgument, flagcxUnhandledDeviceError,
  flagcxInvalidUsage
};
enum { flagcxMemDevice, flagcxMemcpyHostToDevice };
struct flagcxDevCommInternal {
  pthread_mutex_t cachedPtrMutex;
  void *cachedDevicePtr, *cachedNetContextsPtr, *cachedGridBarrierPtr;
  int contexts, gdaDraining;
  bool cachedDevicePtrReady;
};
using flagcxDevComm_t = flagcxDevCommInternal *;
struct flagcxDevComm {
private:
  int padding;
public:
  int _contextCount;
  void *_netContexts;
  unsigned *_gridBarrierState;
  explicit flagcxDevComm(const flagcxDevCommInternal &comm)
      : padding(7), _contextCount(comm.contexts), _netContexts(nullptr),
        _gridBarrierState(nullptr) { assert(padding == 7); }
};
static_assert(!std::is_standard_layout<flagcxDevComm>::value, "exercise nonstandard layout");
static_assert(std::is_trivially_copyable<flagcxDevComm>::value, "byte copy contract");
static void *live[3];
static int liveCount;
bool isLive(void *ptr) {
  for (int i = 0; i < 3; ++i) if (live[i] == ptr) return true;
  return false;
}
static int allocationCount, failAllocation, constructCalls;
static bool failCopy, failMemset, failSynchronize;
struct Adaptor {
  flagcxResult_t deviceMalloc(void **ptr, size_t bytes, int, void *) {
    if (++allocationCount == failAllocation) return flagcxUnhandledDeviceError;
    *ptr = malloc(bytes); assert(*ptr);
    for (int i = 0; i < 3; ++i) if (!live[i]) {
      live[i] = *ptr; ++liveCount; return flagcxSuccess;
    }
    abort();
  }
  flagcxResult_t deviceMemset(void *ptr, int value, size_t bytes, int, void *) {
    if (failMemset) return flagcxUnhandledDeviceError;
    memset(ptr, value, bytes); return flagcxSuccess;
  }
  flagcxResult_t deviceMemcpy(void *dst, const void *src, size_t bytes,
                             int, void *, void *) {
    if (failCopy) return flagcxUnhandledDeviceError;
    memcpy(dst, src, bytes); return flagcxSuccess;
  }
  flagcxResult_t deviceFree(void *ptr, int, void *) {
    for (int i = 0; i < 3; ++i) if (live[i] == ptr) {
      live[i] = nullptr; --liveCount; free(ptr); return flagcxSuccess;
    }
    abort();
  }
  flagcxResult_t deviceSynchronize() {
    return failSynchronize ? flagcxUnhandledDeviceError : flagcxSuccess;
  }
};
static Adaptor adaptor, *deviceAdaptor = &adaptor;
size_t flagcxDevNetSizeOf() { return 64; }
void flagcxDevNetLaunchConstruct(void *net, void *comm, int count, void *) {
  flagcxDevCommInternal di = {}; flagcxDevComm snapshot(di);
  memcpy(&snapshot, comm, sizeof(snapshot));
  assert(snapshot._netContexts == net && snapshot._contextCount == count);
  assert(isLive(snapshot._gridBarrierState));
  ++constructCalls;
}
#define FLAGCXCHECKGOTO(call, result, label) \
  do { result = (call); if (result != flagcxSuccess) goto label; } while (0)
""" + function((ROOT / "flagcx/adaptor/include/device_api/dev_api_cache.h").read_text(), "flagcxFreeCommCacheLocked") + function(source, "defaultDevApiCommGetDevicePtr") + r"""
int main() {
  for (int scenario = 0; scenario < 8; ++scenario) {
    flagcxDevCommInternal di = {}; di.contexts = scenario == 7 ? 0 : 2;
    pthread_mutex_init(&di.cachedPtrMutex, nullptr);
    allocationCount = constructCalls = 0;
    failAllocation = scenario >= 1 && scenario <= 3 ? scenario : 0;
    failCopy = scenario == 4; failMemset = scenario == 5;
    failSynchronize = scenario == 6;
    void *device = nullptr;
    flagcxResult_t result = defaultDevApiCommGetDevicePtr(&di, &device);
    if (scenario == 0 || scenario == 7) {
      assert(result == flagcxSuccess && device == di.cachedDevicePtr);
      int calls = allocationCount;
      assert(defaultDevApiCommGetDevicePtr(&di, &device) == flagcxSuccess);
      assert(allocationCount == calls);
      assert(constructCalls == (di.contexts ? 1 : 0));
      void *cached[3] = {di.cachedDevicePtr, di.cachedNetContextsPtr,
                         di.cachedGridBarrierPtr};
      di.gdaDraining = 1;
      device = reinterpret_cast<void *>(1);
      assert(defaultDevApiCommGetDevicePtr(&di, &device) == flagcxInvalidUsage);
      assert(device == nullptr && allocationCount == calls);
      assert(constructCalls == (di.contexts ? 1 : 0));
      assert(di.cachedDevicePtr == cached[0] && di.cachedNetContextsPtr == cached[1] &&
             di.cachedGridBarrierPtr == cached[2]);
      for (int i = 0; i < 3; ++i) {
        if (cached[i]) adaptor.deviceFree(cached[i], flagcxMemDevice, nullptr);
      }
    } else {
      assert(result != flagcxSuccess && device == nullptr);
      assert(!di.cachedDevicePtr && !di.cachedNetContextsPtr && !di.cachedGridBarrierPtr);
    }
    assert(liveCount == 0);
    pthread_mutex_destroy(&di.cachedPtrMutex);
  }
  flagcxDevCommInternal shared = {};
  shared.contexts = 2;
  pthread_mutex_init(&shared.cachedPtrMutex, nullptr);
  allocationCount = constructCalls = 0;
  std::thread workers[8];
  void *copies[8] = {};
  for (int i = 0; i < 8; ++i)
    workers[i] = std::thread([&, i] {
      assert(defaultDevApiCommGetDevicePtr(&shared, &copies[i]) == flagcxSuccess);
    });
  for (auto &worker : workers) worker.join();
  assert(allocationCount == 3 && constructCalls == 1 && shared.cachedDevicePtrReady);
  for (auto copy : copies) assert(copy == shared.cachedDevicePtr);
  assert(flagcxFreeCommCacheLocked(&shared) == flagcxSuccess && liveCount == 0);
  pthread_mutex_destroy(&shared.cachedPtrMutex);

  flagcxDevCommInternal draining = {};
  draining.contexts = 2;
  draining.gdaDraining = 1;
  pthread_mutex_init(&draining.cachedPtrMutex, nullptr);
  allocationCount = constructCalls = 0;
  void *device = reinterpret_cast<void *>(1);
  assert(defaultDevApiCommGetDevicePtr(&draining, &device) == flagcxInvalidUsage);
  assert(device == nullptr && allocationCount == 0 && constructCalls == 0);
  assert(!draining.cachedDevicePtr && !draining.cachedNetContextsPtr &&
         !draining.cachedGridBarrierPtr && liveCount == 0);
  pthread_mutex_destroy(&draining.cachedPtrMutex);
}
""")



if __name__ == "__main__":
    unittest.main()
