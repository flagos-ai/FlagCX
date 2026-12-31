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
#include "device_signal_test_layout.h"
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
  constexpr unsigned words = FLAGCX_ACLSHMEM_SIGNAL_SLOTS;
  constexpr unsigned shadow = FLAGCX_ACLSHMEM_SIGNAL_SHADOW;
  constexpr unsigned baseline = FLAGCX_ACLSHMEM_SIGNAL_RESET_BASELINE;
  static_assert(shadow == 512 && baseline == 513 && words == 528, "Signal layout");
  Comm dc{};
  dc.signalBuffer = reinterpret_cast<uint64_t *>(slots);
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
    assert(before == 0 && delta == 8 && tickets[shadow] == 8);
    n.waitSignalFollowShadow(DeviceAPI::CoopThread{}, 0, uint64_t(0),
                             &before, &delta, 32, acquire);
    assert(before == 8 && delta == 0 && !slots[shadow] && !slots[0]);
  }
  // Adjacent signal IDs must not share a cache line, even within one context.
  tickets[FLAGCX_ACLSHMEM_SIGNAL_SLOTS] = 5;
  uint64_t before, delta;
  n.waitSignalFollowShadow(DeviceAPI::CoopThread{}, 1, uint64_t(1),
                           &before, &delta, 32, acquire);
  assert(before == 0 && delta == 5);
  assert(tickets[words + shadow] == 5);
  assert(tickets[shadow] == 8);
  assert(!slots[words + shadow]);
  n.resetSignal(0);
  assert(!tickets[shadow]);
  n.waitSignalFollowShadow(DeviceAPI::CoopThread{}, 1, uint64_t(0),
                           &before, &delta, 32, acquire);
  assert(before == 5 && !delta);
  // Consumer state stays local even with the maximum number of senders.
  Comm full = dc;
  full.nRanks = FLAGCX_ACLSHMEM_MAX_PES;
  DeviceAPI::Net consumer(full, 0);
  slots[full.nRanks - 1] = UINT32_MAX;
  slots[shadow - 1] = 71;
  slots[baseline + 1] = 73;
  consumer.resetSignal(0);
  assert(slots[baseline] == UINT32_MAX && !slots[shadow]);
  consumer.increaseSignalShadow(0, 3);
  assert(!consumer.readSignal(0, 32, acquire));
  slots[0] += 5;
  consumer.waitSignalMeetShadow(DeviceAPI::CoopThread{}, 0, 32, acquire);
  assert(slots[shadow] == 3 && slots[baseline] == UINT32_MAX);
  consumer.waitSignalFollowShadow(DeviceAPI::CoopThread{}, 0, uint64_t(1),
                                 &before, &delta, 32, acquire);
  assert(before == 3 && delta == 2 && slots[shadow] == 5);
  slots[shadow] = UINT32_MAX;
  consumer.increaseSignalShadow(0, 2);
  assert(slots[shadow] == 1);
  consumer.increaseSignalShadow(0, 1ull << 31);
  assert(slots[shadow] == 1 && slots[shadow-1] == 71 && slots[baseline+1] == 73);
  consumer.resetSignal(0);
  assert(!slots[shadow] && slots[baseline] == 4 && slots[shadow-1] == 71);
  assert(!dc.shadowBuffer);
  // Missing or out-of-range staging must not fall through to an MTE put.
  n.putValue(DeviceAPI::Team{2,0,1}, 1, DeviceAPI::Window{}, 0, 7u,
             flagcxDevNet_None{}, DeviceAPI::CoopThread{}, 0,
             flagcxDeviceScopeSystem, flagcxDeviceScopeSystem);
  alignas(64) uint64_t staging[8] = {};
  dc.scratchBuffer = staging;
  dc.stagingCapacity = 1;
  assert(dc.putValueStaging(0) && !dc.putValueStaging(1));
  // Invalid follow requests leave both outputs and the shadow untouched.
  before = 43;
  delta = 47;
  tickets[0] += uint32_t(1) << 31;
  n.waitSignalFollowShadow(DeviceAPI::CoopThread{}, 2, uint64_t(0),
                           &before, &delta, 32, acquire);
  for (int bits : {32, 64})
    n.waitSignalFollowShadow(DeviceAPI::CoopThread{}, 0, uint64_t(0),
                             &before, &delta, bits, acquire);
  assert(before == 43 && delta == 47 && !tickets[shadow]);
  n.waitSignal(DeviceAPI::CoopThread{}, 0, UINT64_MAX, 32, acquire);
  constexpr int line = FLAGCX_ACLSHMEM_LINE_WORDS;
  // The host MTE shim does not copy. Preload the expected peer confirmation
  // and drive the production sender across a cache-line boundary.
  {
    constexpr int pes = FLAGCX_ACLSHMEM_MAX_PES;
    alignas(64) uint32_t block[2 * words] = {};
    Comm sender{};
    sender.nRanks = pes;
    sender.signalCount = 2;
    sender.signalBuffer = reinterpret_cast<uint64_t *>(block);
    DeviceAPI::Net net(sender, 0);
    DeviceAPI::Team world{pes, 0, 1};
    auto *sent = block + pes;
    auto lineOf = [](uint32_t *p) { return reinterpret_cast<uintptr_t>(p) / 64; };
    assert(reinterpret_cast<uintptr_t>(sent) % 64 == 0);
    assert(lineOf(sent) == lineOf(sent + 15));
    assert(lineOf(sent + 15) != lineOf(sent + 16));
    assert(lineOf(sent + pes - 1) < lineOf(block + shadow));
    assert(lineOf(block + shadow) == lineOf(block + baseline));
    assert(lineOf(block + baseline) < lineOf(block + words));
    block[shadow] = 7;
    block[baseline] = 9;
    block[words] = 11;
    for (int pe = 0; pe < pes; ++pe) {
      block[0] = 1;
      net.signal(world, pe, flagcxDevNet_SignalInc{0}, DeviceAPI::CoopThread{},
                 flagcxDevNet_None{}, flagcxDeviceScopeSystem, flagcxDeviceScopeSystem);
      assert(sent[pe] == 1);
      block[0] = pe + 2;
      net.signal(world, pe, flagcxDevNet_SignalAdd{0, uint64_t(pe + 1)},
                 DeviceAPI::CoopThread{}, flagcxDevNet_None{},
                 flagcxDeviceScopeSystem, flagcxDeviceScopeSystem);
      assert(sent[pe] == uint32_t(pe + 2));
    }
    for (int pe = 0; pe < pes; ++pe)
      assert(sent[pe] == uint32_t(pe + 2));
    assert(block[shadow] == 7 && block[baseline] == 9 && block[words] == 11);
  }
  static_assert(FLAGCX_ACLSHMEM_COUNTER_STRIDE(INT32_MAX) == (1ull << 31),
                "round up before narrowing");
  alignas(64) uint32_t counters[2 * 128] = {};
  dc.counterBuffer = reinterpret_cast<uint64_t *>(counters);
  for (int count : {0, 1, 2, 15, 16, 17, 31, 32, 33, 72, 128}) {
    const int row = (count + line - 1) / line * line;
    assert(FLAGCX_ACLSHMEM_COUNTER_STRIDE(count) == uint64_t(row));
    dc.counterCount = count;
    memset(counters, 0, sizeof(counters));
    for (int ctx = 0; ctx < 2; ++ctx) {
      DeviceAPI::Net writer(dc, ctx);
      assert(reinterpret_cast<uintptr_t>(counters + ctx * row) % 64 == 0);
      for (int id = 0; id < count; ++id)
        writer.completeCounter(id, ctx * row + id + 1);
    }
    for (int ctx = 0; ctx < 2; ++ctx) {
      DeviceAPI::Net reader(dc, ctx);
      for (int id = 0; id < row; ++id) {
        const int word = ctx * row + id;
        assert(counters[word] == (id < count ? uint32_t(word+1) : 0u));
        if (id < count)
          assert(reader.readCounter(id, 32, acquire) == uint32_t(word+1));
      }
    }
  }
  dc.counterCount = 2;
  memset(counters, 0, sizeof(counters));
  DeviceAPI::Net c0(dc, 0), c1(dc, 1);
  c0.completeCounter(1, 3);
  c1.completeCounter(0, 4);
  c1.completeCounter(1, 5);
  c1.resetCounter(0);
  assert(!counters[0] && counters[1] == 3 && !counters[line] &&
         counters[line+1] == 5);
  c1.completeCounter(1, UINT64_MAX);
  assert(c1.readCounter(1, 32, acquire) == 5);
  c1.waitCounter(DeviceAPI::CoopThread{}, 1, 5 + (1u << 31), 32, acquire);
  // Four CTA writers share a context. Only Counters have gaps between IDs.
  constexpr int count = kFlagcxTestUnifiedCompletionCount;
  alignas(64) static uint32_t recv[count * FLAGCX_ACLSHMEM_SIGNAL_SLOTS];
  Comm shared = dc;
  shared.signalCount = count;
  shared.counterCount = kFlagcxTestUnifiedCounterCount;
  shared.signalBuffer = reinterpret_cast<uint64_t *>(recv);
  memset(counters, 0xff, sizeof(counters));
  DeviceAPI::Net writer(shared, 0), reader(shared, 0);
  for (int slot = 0; slot < kFlagcxTestUnifiedSlots; ++slot)
    for (int block = 0; block < kFlagcxTestUnifiedCtas; ++block) {
      const int id = unifiedCompletionId(block, slot);
      const int ctr = unifiedCounterId(block, slot);
      writer.resetCounter(ctr);
      writer.completeCounter(ctr, id + 1);
      recv[id * FLAGCX_ACLSHMEM_SIGNAL_SLOTS] = id + 2;
      writer.waitSignalFollowShadow(DeviceAPI::CoopThread{}, id, uint64_t(1),
                                   &before, &delta, 32, acquire);
      reader.waitCounter(DeviceAPI::CoopThread{}, ctr, id + 1, 32, acquire);
    }
  for (int block = 0; block < kFlagcxTestUnifiedCtas; ++block)
    for (int slot = 0; slot < kFlagcxTestUnifiedCounterStride; ++slot) {
      const int ctr = block * kFlagcxTestUnifiedCounterStride + slot;
      if (slot >= kFlagcxTestUnifiedSlots) {
        assert(counters[ctr] == UINT32_MAX);
        continue;
      }
      const int id = unifiedCompletionId(block, slot);
      assert(counters[ctr] == uint32_t(id + 1));
      assert(recv[id * words + shadow] == uint32_t(id + 2));
    }
  constexpr int stride = FLAGCX_ACLSHMEM_BARRIER_SLOTS;
  static_assert(stride % line == 0 && stride > FLAGCX_ACLSHMEM_MAX_PES,
                "each channel owns whole lines including its final ticket");
  alignas(64) uint64_t storage[3 * stride] = {};
  dc.gridSyncState = storage;
  dc.barrierCapacity = 1;
  assert(DeviceAPI::Net(dc, 0).isValid());
  assert(!DeviceAPI::Net(dc, 0, static_cast<flagcxDevNetResourceSharingMode_t>(3)).isValid());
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
  // A strong network fence must be rejected before publishing any generation.
  inter.sync(flagcxDeviceMemoryOrderAcqRel, flagcxDevNetFenceLevel::Put);
  partial.sync(flagcxDeviceMemoryOrderAcqRel, flagcxDevNetFenceLevel::Get);
  for (auto word : storage) assert(!word);
  dc.nRanks = 2;
  for (int pe : {0, 1}) {
    dc.rank = dc.intraRank = pe;
    DeviceAPI::Team reversed{2,1-pe,-1};
    Intra split({}, dc, reversed, 0);
    Inter sync({}, n, dc, reversed, 0);
    assert(split._base == 1 && sync._base == 1);
    memset(storage, 0, sizeof(storage));
    const int peer = 1 - pe;
    const int consumed = FLAGCX_ACLSHMEM_BARRIER_CONSUMED + peer;
    split.arrive();
    assert(split._state[peer] == 1 && !split._state[consumed]);
    // The host peer accessor mirrors the other PE's publication to us.
    split._state[pe] = 1;
    split.wait();
    assert(split._state[consumed] == 1);
    sync._state[pe] = 1;
    sync.sync();
    assert(sync._state[peer] == 1 && sync._state[consumed] == 1);
    Intra zero({}, dc, DeviceAPI::Team{2,pe,0}, 0);
    assert(!zero._state);
  }
  dc.barrierCapacity = 2;
  auto *first = dc.barrierState(0, 0);
  auto *last = dc.barrierState(0, 1);
  assert(last - first == stride && !dc.barrierState(0, 2));
  assert(reinterpret_cast<uintptr_t>(first + stride - 1)/64 !=
         reinterpret_cast<uintptr_t>(last)/64);
  assert(dc.barrierState(2, 1) - first == 5 * stride);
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
                 "-I" + str(repo / "test/kernel/include"),
                 str(source), "-o", str(root / "test")],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            subprocess.run([str(root / "test")], check=True, timeout=10)

    def test_nccl_rejects_old_sdk_and_forced_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("comm_traits.h", "flagcx_device_enums.h", "notification.h",
                         "nvidia_comm_traits.h", "nccl_comm_traits.h"):
                shutil.copyfile(TRAITS / name, root / name)
            (root / "devnet").mkdir()
            shutil.copyfile(TRAITS / "devnet/nvidia_net_provider.h",
                            root / "devnet/nvidia_net_provider.h")
            # Exercise the real selectors without a CUDA or NCCL SDK. The
            # complete type below is available only if fallback includes it.
            (root / "platform_traits.h").write_text("""
#define FLAGCX_HOST_DEVICE_INLINE_FUNC inline
#define FLAGCX_DEVICE_INLINE_FUNC inline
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
            for name in ("comm_traits.h", "flagcx_device_enums.h", "notification.h",
                         "musa_comm_traits.h", "ascend_comm_traits.h",
                         "enflame_comm_traits.h"):
                shutil.copyfile(TRAITS / name, root / name)
            # Only the selected platform exists, just as in platform_traits.h.
            # SDK operations are irrelevant to checking the dispatch boundary.
            (root / "platform_traits.h").write_text("""
#define FLAGCX_HOST_DEVICE_INLINE_FUNC inline
#define FLAGCX_DEVICE_INLINE_FUNC inline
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
