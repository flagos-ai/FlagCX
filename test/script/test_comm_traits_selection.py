"""Compile the real backend selectors with SDK-independent dependency shims."""

from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest


TRAITS = Path(__file__).resolve().parents[2] / "flagcx/adaptor/include/device_api"
CXX = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")


@unittest.skipUnless(CXX, "C++ compiler required")
class CommTraitsSelectionTest(unittest.TestCase):
    def test_aclshmem_net_accepts_legacy_and_shared_resource_constructors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "shmem.h").write_text("#pragma once\n")
            sync_header = root / "host/data_plane/shmem_host_p2p_sync.h"
            sync_header.parent.mkdir(parents=True)
            sync_header.write_text(
                "#pragma once\n#include <stdint.h>\n"
                "inline uint64_t util_get_ffts_config() { return 0; }\n"
            )
            # Compile the real public wrapper and ACLSHMEM traits. Only the
            # vendor host headers are shimmed; no transport calls are executed.
            # Read the production host images too: matching total size alone
            # cannot detect a misplaced sharing field or wrong array stride.
            images = []
            for backend in ("nvshmem", "aclshmem", "xshmem"):
                path = (TRAITS.parents[1] / "device_api" /
                        f"{backend}_dev_api_backend.cc")
                body = path.read_text()
                start = body.index("    struct HostNet {")
                end = body.index("    };", start) + len("    };")
                images.append(body[start:end].replace(
                    "HostNet", backend + "HostNet").replace("XshmemComm", "Comm"))
            source = root / "test.cpp"
            source.write_text("""
#include "device_api/flagcx_device.h"
#include <cassert>
#include <cstring>
#include <initializer_list>
#include <type_traits>
static_assert(std::is_same<DeviceAPI, CommTraits<AclshmemBackend>>::value,
              "incorrect ACLSHMEM backend selected");
using Comm = DeviceAPI::Comm;
""" + "\n".join(images) + """
template <typename HostNet>
void checkHostNetLayout(const flagcxDevComm &comm) {
  static_assert(sizeof(HostNet) == sizeof(flagcxDevNet), "Net size mismatch");
  static_assert(alignof(HostNet) == alignof(flagcxDevNet), "Net alignment mismatch");
  static_assert(std::is_trivially_copyable<flagcxDevNet>::value,
                "cached Net must support byte copying");
  HostNet host[2] = {};
  flagcxDevNet device[2] = {flagcxDevNet(comm, 0), flagcxDevNet(comm, 1)};
#define CHECK_OFFSET(member) \\
  assert(reinterpret_cast<const char *>(&host[0].member) - \\
             reinterpret_cast<const char *>(&host[0]) == \\
         reinterpret_cast<const char *>(&device[0].member) - \\
             reinterpret_cast<const char *>(&device[0]))
  CHECK_OFFSET(_dc);
  CHECK_OFFSET(_contextId);
  CHECK_OFFSET(_sharingMode);
  CHECK_OFFSET(_nInterPeers);
  CHECK_OFFSET(_gridBarrierState);
#undef CHECK_OFFSET
  unsigned int grid = 0;
  for (int i = 0; i != 2; ++i) {
    host[i]._dc = comm._commBase;
    host[i]._contextId = i;
    host[i]._sharingMode = flagcxDevNetResourceSharingDevice;
    host[i]._nInterPeers = 3 + i;
    host[i]._gridBarrierState = &grid;
  }
  std::memcpy(device, host, sizeof(host));
  for (int i = 0; i != 2; ++i) {
    assert(device[i].getContextId() == i);
    assert(device[i].getResourceSharingMode() == flagcxDevNetResourceSharingDevice);
    assert(device[i]._nInterPeers == 3 + i);
    assert(device[i]._gridBarrierState == &grid);
  }
}
int main() {
  flagcxDevComm comm;
  // Drive the actual 32-bit device algorithm through its host GM accessors.
  alignas(64) uint32_t slots[4 * FLAGCX_ACLSHMEM_SIGNAL_SLOTS] = {};
  alignas(64) uint32_t shadows[4 * FLAGCX_ACLSHMEM_LINE_WORDS] = {};
  Comm dc{};
  dc.signalBuffer = reinterpret_cast<uint64_t *>(slots);
  dc.shadowBuffer = reinterpret_cast<uint64_t *>(shadows);
  dc.nRanks = 2;
  dc.signalCount = 2;
  DeviceAPI::Net n(dc, 1);
  auto *tickets = slots + 2 * FLAGCX_ACLSHMEM_SIGNAL_SLOTS;
  const auto acquire = flagcxDeviceMemoryOrderAcquire;
  tickets[0] = UINT32_MAX - 2;
  tickets[1] = 1;
  for (int round = 0; round < 4; ++round) {
    n.resetSignal(0);
    assert(n.readSignal(0, 32, acquire) == 0);
    tickets[0] += 3;
    tickets[1] += 5;
    assert(n.readSignal(0, 32, acquire) == 8);
    uint64_t before, delta;
    n.waitSignalFollowShadow(DeviceAPI::CoopThread{}, 0, uint64_t(2),
                             &before, &delta, 32, acquire);
    assert(before == 0 && delta == 8 && shadows[2 * FLAGCX_ACLSHMEM_LINE_WORDS] == 8);
    n.waitSignalFollowShadow(DeviceAPI::CoopThread{}, 0, uint64_t(0),
                             &before, &delta, 32, acquire);
    assert(before == 8 && delta == 0 && !shadows[0] && !slots[0]);
  }
  // Adjacent signal IDs must not share a cache line, even within one context.
  tickets[FLAGCX_ACLSHMEM_SIGNAL_SLOTS] = 5;
  uint64_t before, delta;
  n.waitSignalFollowShadow(DeviceAPI::CoopThread{}, 1, uint64_t(1),
                           &before, &delta, 32, acquire);
  assert(before == 0 && delta == 5);
  assert(shadows[3 * FLAGCX_ACLSHMEM_LINE_WORDS] == 5);
  assert(shadows[2 * FLAGCX_ACLSHMEM_LINE_WORDS] == 8);
  assert(!shadows[FLAGCX_ACLSHMEM_LINE_WORDS]);
  n.resetSignal(0);
  assert(!shadows[2 * FLAGCX_ACLSHMEM_LINE_WORDS]);
  n.waitSignalFollowShadow(DeviceAPI::CoopThread{}, 1, uint64_t(0),
                           &before, &delta, 32, acquire);
  assert(before == 5 && !delta);
  uint64_t storage[3 * FLAGCX_ACLSHMEM_BARRIER_SLOTS] = {};
  dc.gridSyncState = storage;
  dc.barrierCapacity = 1;
  dc.nRanks = 4;
  dc.intraSize = 2;
  dc.rank = 2;
  dc.intraRank = 1;
  using Inter = DeviceAPI::Barrier<flagcxTeamTagInter, DeviceAPI::CoopThread>;
  using World = DeviceAPI::Barrier<flagcxTeamTagWorld, DeviceAPI::CoopThread>;
  Inter inter({}, n, dc, DeviceAPI::Team{2,1,2}, 0);
  World partial({}, flagcxTeamTagInter{}, n, dc, 0, false, 0);
  assert(inter._base == 0 && partial._base == inter._base);
  assert(inter._state == partial._state && partial._teamRank == 1);
  using Intra = DeviceAPI::Barrier<flagcxTeamTagIntra, DeviceAPI::CoopThread>;
  dc.rank = 3;
  DeviceAPI::Team beyond{2,0,1}; // first PE 3 is valid, last PE 4 is invalid
  Intra badIntra({}, dc, beyond, 0);
  Inter badInter({}, n, dc, beyond, 0);
  World badIndex({}, flagcxTeamTagWorld{}, n, dc, 1, false, 0);
  assert(!badIntra._state && !badInter._state && !badIndex._state);
  badIntra.arrive();
  badIntra.wait();
  badInter.sync();
  badIndex.sync();
  for (auto word : storage) assert(!word);
  checkHostNetLayout<nvshmemHostNet>(comm);
  checkHostNetLayout<aclshmemHostNet>(comm);
  checkHostNetLayout<xshmemHostNet>(comm);
  flagcxDevNet legacy(comm, 0);
  assert(legacy.getResourceSharingMode() == flagcxDevNetResourceSharingDevice);
  for (auto mode : {flagcxDevNetResourceSharingDevice,
                    flagcxDevNetResourceSharingBlock,
                    flagcxDevNetResourceSharingThread}) {
    DeviceAPI::Net native(comm._commBase, 3, mode);
    flagcxDevNet wrapped(comm, 0, mode);
    assert(native.getContextId() == 3);
    assert(native.getResourceSharingMode() == mode);
    assert(wrapped.getResourceSharingMode() == mode);
  }
}
""")
            repo = TRAITS.parents[3]
            result = subprocess.run(
                [CXX, "-std=c++17", "-DUSE_ASCEND_ADAPTOR",
                 "-DFLAGCX_COMM_TRAITS_SHMEM", "-DFLAGCX_DEVICE_COMPILE",
                 "-D__clang_llvm_bitcode_lib__", "-I" + str(root),
                 "-I" + str(repo / "flagcx/include"),
                 "-I" + str(repo / "flagcx/adaptor/include"),
                 str(source), "-o", str(root / "test")],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            subprocess.run([str(root / "test")], check=True)

    def test_nccl_rejects_old_sdk_and_forced_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("comm_traits.h", "flagcx_device_enums.h",
                         "nvidia_comm_traits.h", "nccl_comm_traits.h"):
                shutil.copyfile(TRAITS / name, root / name)
            (root / "devnet").mkdir()
            shutil.copyfile(TRAITS / "devnet/nvidia_net_provider.h",
                            root / "devnet/nvidia_net_provider.h")
            # Exercise the real selectors without a CUDA or NCCL SDK. The
            # complete type below is available only if fallback includes it.
            (root / "platform_traits.h").write_text("""
#define FLAGCX_HOST_DEVICE_INLINE_FUNC inline
struct NvidiaPlatform {};
""")
            (root / "default_comm_traits.h").write_text("""
#pragma once
template <typename P> struct CommTraits<DefaultBackend<P>> {
  struct Comm { int rank; };
};
""")
            (root / "nccl.h").write_text("""
#define NCCL_VERSION_CODE FLAGCX_TEST_NCCL_VERSION
#define NCCL_VERSION(major, minor, patch) ((major)*10000+(minor)*100+(patch))
""")
            for name in ("flagcx.h", "nvidia_adaptor.h", "sym_heap.h"):
                (root / name).write_text("#pragma once\n")
            source = root / "test.cpp"
            source.write_text('#include "comm_traits.h"\\n')
            for version, force in ((22800, False), (22900, True)):
                with self.subTest(version=version, force_default=force):
                    command = [CXX, "-std=c++17", "-fsyntax-only", str(source),
                               "-DUSE_NVIDIA_ADAPTOR", "-DFLAGCX_COMM_TRAITS_CCL",
                               f"-DFLAGCX_TEST_NCCL_VERSION={version}"]
                    if force:
                        command.append("-DFLAGCX_FORCE_DEFAULT_PATH")
                    result = subprocess.run(command, capture_output=True,
                                            text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("was removed" if force else "requires NCCL >= 2.29",
                                  result.stderr)

    def test_backend_selection_preserves_enflame_host_and_device_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("comm_traits.h", "flagcx_device_enums.h",
                         "musa_comm_traits.h", "ascend_comm_traits.h",
                         "enflame_comm_traits.h"):
                shutil.copyfile(TRAITS / name, root / name)
            # Only the selected platform exists, just as in platform_traits.h.
            # SDK operations are irrelevant to checking the dispatch boundary.
            (root / "platform_traits.h").write_text("""
#define FLAGCX_HOST_DEVICE_INLINE_FUNC inline
#if defined(USE_MUSA_ADAPTOR)
struct MusaPlatform {};
#elif defined(USE_ASCEND_ADAPTOR)
struct AscendPlatform {};
#elif defined(USE_ENFLAME_ADAPTOR)
struct EnflamePlatform {};
#else
struct DefaultPlatform {};
#endif
""")
            (root / "default_comm_traits.h").write_text("""
template <typename P> struct CommTraits<DefaultBackend<P>> {};
""")
            (root / "eccl_comm_traits.h").write_text("""
struct EcclBackend {};
using DeviceAPI = CommTraits<EcclBackend>;
""")
            cases = (
                ((), "DefaultBackend<DefaultPlatform>"),
                (("USE_MUSA_ADAPTOR",), "DefaultBackend<MusaPlatform>"),
                (("USE_MUSA_ADAPTOR", "FLAGCX_MUSA_PROXY_COMPLETION_SYNC=0"),
                 "DefaultBackend<MusaPlatform>"),
                (("USE_ASCEND_ADAPTOR",), "DefaultBackend<AscendPlatform>"),
                (("USE_ENFLAME_ADAPTOR",), "DefaultBackend<EnflamePlatform>"),
                (("USE_ENFLAME_ADAPTOR", "FLAGCX_ENFLAME_DEVICE_API"),
                 "EcclBackend"),
            )
            for defines, backend in cases:
                with self.subTest(backend=backend):
                    source = root / "test.cpp"
                    source.write_text(
                        '#include "comm_traits.h"\n#include <type_traits>\n'
                        f"static_assert(std::is_same<DeviceAPI, CommTraits<{backend}>>"
                        '::value, "incorrect backend selected");\n'
                    )
                    result = subprocess.run(
                        [CXX, "-std=c++17", "-fsyntax-only", str(source),
                         *(f"-D{define}" for define in defines)],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
