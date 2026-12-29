"""Host checks for Device IR build dependencies, buffers and readback."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "test/unittest/device_api"
CXX = shutil.which(os.environ.get("CXX", "c++"))


@unittest.skipUnless(shutil.which("make"), "GNU make is required")
class DeviceIrBuildTest(unittest.TestCase):
    def test_barrier_headers_recompile_and_relink_host_tests(self):
        for platform, suffix in (("NVIDIA", ""), ("ENFLAME", "_enflame")):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as tmp:
                build = Path(tmp).resolve()
                obj, bin_dir = build / "obj", build / "bin"
                obj.mkdir()
                bin_dir.mkdir()
                unified = ["test_device_ir_unified_" + team + suffix
                           for team in ("inter", "intra")]
                names = ["test_device_ir_inter" + suffix, *unified]
                # Hold the device submake, tools and configuration fixed. Only
                # host header changes should trigger compilation and linking.
                cmd = ["make", "-n", "--no-print-directory", f"USE_{platform}=1",
                       "DEVICE_API_BACKEND=" + ("ccl" if suffix else "default"), "COMPILE_KERNEL=1", "CXX=host-cxx",
                       f"BUILDDIR={build}", f"KERNEL_OBJ_DIR={obj}"]
                for dep in (".device_test_config", "device_ir.o", "tools.o"):
                    (obj / dep).touch()
                    cmd.extend(["-o", str(obj / dep)])
                for name in names:
                    (obj / (name + ".o")).touch()
                    (bin_dir / name).touch()
                    cmd.append(str(bin_dir / name))

                for header, affected in (
                    (None, []),
                    ("device_api_barrier.h", unified if platform == "ENFLAME" else names),
                    (ROOT / "test/kernel/include/device_ir.h", names),
                ):
                    with self.subTest(header=header):
                        flags = ["-W", str(header)] if header else []
                        # Do not inherit the runner's platform selection or MAKEFLAGS.
                        result = subprocess.run(cmd + flags, cwd=TESTS, text=True,
                                                env={"PATH": os.environ["PATH"]},
                                                capture_output=True, timeout=15)
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        commands = [line.split() for line in result.stdout.splitlines()
                                    if line.startswith("host-cxx ")]
                        outputs = [args[args.index("-o") + 1] for args in commands]
                        expected = [str(obj / (name + ".o")) for name in affected]
                        expected += [str(bin_dir / name) for name in affected]
                        self.assertCountEqual(outputs, expected, result.stdout)


@unittest.skipUnless(CXX, "A host C++ compiler is required")
class DeviceApiBufferTest(unittest.TestCase):
    def compile_and_run(self, source, *flags):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            cpp = directory / "check.cpp"
            binary = directory / "check"
            cpp.write_text(source)
            build = subprocess.run(
                [CXX, "-std=c++11", "-Wall", "-Wextra", "-Werror",
                 "-I", str(TESTS), *flags, str(cpp), "-o", str(binary)],
                capture_output=True, text=True,
            )
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True,
                                 timeout=10)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_unified_capacity_covers_existing_payloads_and_scalar_slots(self):
        source = r'''
#include "device_api_test_buffer.h"
#include <cassert>
#include <cstring>
#include <vector>
int main() {
  const size_t limit = std::numeric_limits<size_t>::max();
#ifdef FLAGCX_ASCEND_PUTVALUE_LINE_STRIDE
  const size_t stride = 128;
#else
  const size_t stride = sizeof(uint64_t);
#endif
  for (size_t ranks : {size_t(4), size_t(128)})
    for (size_t tagCombos : {size_t(6), size_t(9)})
      for (size_t groups : {size_t(6), size_t(18)})
        for (size_t ctas : {size_t(1), size_t(4)})
          for (size_t maximum : {size_t(1), size_t(2), size_t(3), size_t(4),
                                 size_t(5), size_t(16), size_t(32), size_t(64),
                                 size_t(128), size_t(1024), size_t(1) << 30}) {
            const size_t capacity =
                deviceApiUnifiedBufferSize(maximum, ranks, tagCombos, groups, ctas);
            assert(capacity >= groups * maximum);
            assert(capacity >= groups * ctas * sizeof(float));
            assert(capacity >= ranks * tagCombos * sizeof(float));
            assert(capacity >= ctas * 12 * sizeof(uint64_t) && capacity >= 6 * stride);
            assert(capacity % sizeof(float) == 0);
            if (maximum <= 1024) {
              std::vector<unsigned char> memory(capacity + 32, 0xAB);
              // Existing S18B clears/copies six strided slots, including padding.
              std::memset(memory.data() + 16, 0xAA, 6 * stride);
              for (size_t i = 0; i < 16; ++i)
                assert(memory[i] == 0xAB && memory[16 + capacity + i] == 0xAB);
            }
          }
  assert(deviceApiUnifiedBufferSize(size_t(16) << 20, 4, 9) ==
         18 * (size_t(16) << 20));
  assert(deviceApiUnifiedBufferSize(limit / 18 + 1, 4, 9) == 0);
  assert(deviceApiUnifiedBufferSize(16, limit, 9) == 0);
  assert(deviceApiUnifiedBufferSize(16, 4, limit) == 0);
  assert(deviceApiUnifiedBufferSize(16, 0, 9) == 0);
  assert(deviceApiUnifiedBufferSize(16, 4, 9, 0, 4) == 0);
  assert(deviceApiUnifiedBufferSize(16, 4, 9, 6, 0) == 0);
  assert(deviceApiUnifiedBufferSize(16, 4, 9, 6, limit) == 0);
  assert(deviceApiUnifiedBufferSize(limit / 6 + 1, 4, 9, 6, 4) == 0);
  assert(deviceApiUnifiedBufferSize(size_t(16) << 20, 4, 9, 6, 4) ==
         (size_t(96) << 20));
  assert(deviceApiUnifiedBufferSize(size_t(1) << 30, 4, 9, 6, 4) ==
         (size_t(6) << 30));
}
'''
        for flags in ((), ("-DFLAGCX_ASCEND_PUTVALUE_LINE_STRIDE",)):
            with self.subTest(flags=flags):
                self.compile_and_run(source, *flags)

    def compile_ascend(self, source, *flags):
        self.compile_and_run(source, "-DUSE_ASCEND_ADAPTOR", *flags,
                             "-I" + str(ROOT / "test/kernel/include"),
                             "-I" + str(ROOT / "flagcx/adaptor/include"),
                             "-I" + str(ROOT / "flagcx/include"))

    def test_ascend_ipc_kernel_declarations_without_net(self):
        self.compile_ascend(r'''
#include "device_utils.h"
#define FLAGCX_DEVICE_COMPILE 1
#include "device_ir.h"
static_assert(!FLAGCX_DEVICE_HAS_NET_TRANSPORT, "expected IPC only");
int main() {}
''', "-DFLAGCX_COMM_TRAITS_DEFAULT")

    def test_ascend_unified_requirements(self):
        source = r'''
#include <cassert>
#include "device_ir.h"
#include "flagcx_device_api.h"
#include "flagcx_kernel_core.h"
int main() {
  struct { int contexts; } signalOptions{3};
  (void)signalOptions;
// INSERT_SETUP
#ifdef FLAGCX_TEST_NO_CROSS_RANK_COMM
  assert(!reqs.barrierCount && !reqs.intraBarrierCount && !reqs.interBarrierCount);
  assert(!reqs.interSignalCount && !reqs.interCounterCount && !reqs.interForceEnable);
#else
  assert(reqs.barrierCount == FLAGCX_DEVICE_CTA_COUNT);
  assert(reqs.intraBarrierCount == FLAGCX_DEVICE_CTA_COUNT);
  assert(reqs.interBarrierCount == FLAGCX_DEVICE_CTA_COUNT);
  assert(reqs.interContextCount == signalOptions.contexts);
  assert(reqs.interSignalCount == 72);
  assert(reqs.interCounterCount == 128);
#endif
}
'''
        for team, mode in (("intra", "FLAGCX_TEST_NO_CROSS_RANK_COMM"),
                           ("intra", "FLAGCX_TEST_ALLOCATOR_SHMEM"),
                           ("inter", "FLAGCX_TEST_ALLOCATOR_SHMEM")):
            with self.subTest(team=team, mode=mode):
                host = (TESTS / f"test_device_ir_unified_{team}.cpp").read_text()
                setup = host[host.index("  flagcxDevCommRequirements reqs ="):
                             host.index("  auto &devComm = resources.devComm;")]
                self.compile_ascend(source.replace("// INSERT_SETUP", setup), "-D" + mode)

    def test_ascend_shmem_s16_dispatches_world(self):
        host = (TESTS / "test_device_ir_unified_intra.cpp").read_text()
        cases = host[host.index("// S16:"):host.index("// S17:")]
        self.assertIn("FLAGCX_TEST_NO_CROSS_RANK_COMM", cases)
        self.assertIn("flagcxTestIntraBarriers(", cases)
        self.assertLess(cases.index("flagcxTestIntraBarriers("), cases.index("for (size_t size"))
        shared = (TESTS / "device_api_barrier.h").read_text()
        self.assertIn("S16_WORLD_SYNC", shared[shared.index("bool flagcxTestIntraBarriers"):
                                                shared.index("bool flagcxTestInterBarriers")])
        self.assertNotIn("USE_ASCEND_ADAPTOR", cases)
        source = (ROOT / "test/kernel/ascend/device_ir.asc").read_text()
        body = source[source.index("void flagcxAscendDevBarrierKernel("):
                      source.index("void flagcxAscendDevBarrierArriveWaitKernel(")]
        self.assertIn("args.world = world;", body)
        self.assertNotIn("if (world) return", body)
        branch = body[body.index("#if defined(FLAGCX_COMM_TRAITS_SHMEM)"):]
        self.assertIn("a.world ? TW : TI", branch.split("#else")[0])
        self.assertNotIn("TW", branch.split("#else")[1])

    def test_shared_s16_preserves_selected_context_and_slot(self):
        source = r'''
#include <cassert>
#include <cstdint>
#define FLAGCX_GLOBAL_FUNC
#define FLAGCX_IR_GLOBAL_PTR
#define FLAGCX_BLOCK_IDX_X block
#define FLAGCX_THREAD_IDX_X 0
using flagcxStream_t = void *;
using flagcxResult_t = int;
using flagcxDevTeamKind_t = int;
using flagcxDevContext_t = uint32_t;
enum { flagcxSuccess, flagcxInvalidArgument, flagcxUnhandledDeviceError };
enum { FLAGCX_TEAM_INTRA, FLAGCX_TEAM_INTER, FLAGCX_TEAM_WORLD, FLAGCX_COOP_BLOCK,
       flagcxDeviceMemoryOrderRelease, flagcxDeviceMemoryOrderAcquire,
       flagcxDeviceMemoryOrderAcqRel, flagcxDeviceScopeSystem };
bool flagcxValidTeamKind(int team) {
  return team == FLAGCX_TEAM_INTRA || team == FLAGCX_TEAM_INTER || team == FLAGCX_TEAM_WORLD;
}
struct flagcxDevComm { int getContextCount() const { return 2; } };
static int block, calls, expectedTeam, selected;
static bool split;
static void check(int team, unsigned index, unsigned context, int coop, int order, int scope) {
  assert(team == expectedTeam && index == unsigned(selected < 0 ? block : selected));
  assert(context == index % 2 && coop == FLAGCX_COOP_BLOCK && scope == flagcxDeviceScopeSystem);
  assert(order == (split ? (calls % 2 ? flagcxDeviceMemoryOrderAcquire :
                             flagcxDeviceMemoryOrderRelease) : flagcxDeviceMemoryOrderAcqRel));
  ++calls;
}
void flagcxDevBarrierSync(const void *, int team, unsigned i, unsigned c,
                          int k, int o, int s) { assert(!split); check(team, i, c, k, o, s); }
void flagcxDevBarrierArrive(const void *, int team, unsigned i, unsigned c,
                            int k, int o, int s) { assert(split && calls % 2 == 0); check(team, i, c, k, o, s); }
void flagcxDevBarrierWait(const void *, int team, unsigned i, unsigned c,
                            int k, int o, int s) { assert(split && calls % 2 == 1); check(team, i, c, k, o, s); }
#if defined(USE_ILUVATAR_ADAPTOR)
enum { cudaSuccess = 0 };
static int launchError;
int cudaGetLastError() { return launchError; }
#else
template<int Grid, int Blocks, int Threads, class Kernel, class... Args>
int launchKernelExC(Kernel kernel, void *, Args &...args) {
  for (block = 0; block < Grid; ++block) kernel(args...);
  return 0;
}
#endif
#include "device_ir_barrier.cuh"
int main() {
  flagcxDevComm comm;
  for (selected = -1; selected < 4; ++selected) {
    for (int op = 0; op < 5; ++op) {
      int results[4] = {};
      calls = 0;
      split = op == 4;
      expectedTeam = op == 1 || op == 3 ? FLAGCX_TEAM_WORLD :
                     op == 2 ? FLAGCX_TEAM_INTER : FLAGCX_TEAM_INTRA;
      if (op < 2)
        assert(!launchKernelDevBarrierIntraWorldS(&comm, results, op == 1, selected, nullptr));
      else if (op < 4)
        assert(!launchKernelDevBarrierInterWorldS(&comm, results, op == 3, selected, nullptr));
      else
        assert(!launchKernelDevBarrierArriveWaitIntraS(&comm, results, selected, nullptr));
      assert(calls == (op == 4 ? 2 : 1) * (selected < 0 ? 4 : 1));
      for (int i = 0; i < 4; ++i)
        assert(results[i] == int(selected == -1 || i == selected));
    }
  }
  int results[4] = {};
  calls = 0;
  assert(launchBarrierS(nullptr, results, FLAGCX_TEAM_INTRA, false, 0, nullptr) == flagcxInvalidArgument);
  assert(launchBarrierS(&comm, results, FLAGCX_TEAM_INTER, true, 0, nullptr) == flagcxInvalidArgument);
  assert(launchBarrierS(&comm, results, FLAGCX_TEAM_WORLD, true, 0, nullptr) == flagcxInvalidArgument);
  assert(launchBarrierS(&comm, results, -1, false, 0, nullptr) == flagcxInvalidArgument);
  // Bypass the launcher to exercise each device guard independently.
  block = 0;
  kernelDevBarrierS(nullptr, results, FLAGCX_TEAM_INTRA, false, 0);
  kernelDevBarrierS(&comm, results, FLAGCX_TEAM_INTER, true, 0);
  kernelDevBarrierS(&comm, results, FLAGCX_TEAM_WORLD, true, 0);
  kernelDevBarrierS(&comm, results, -1, false, 0);
  assert(calls == 0 && results[0] == 0);
#if defined(USE_ILUVATAR_ADAPTOR)
  launchError = 1;
  selected = 0;
  expectedTeam = FLAGCX_TEAM_INTRA;
  split = true;
  assert(launchKernelDevBarrierArriveWaitIntraS(&comm, results, 0, nullptr) == flagcxUnhandledDeviceError);
  assert(calls == 2 && results[0] == 1);
#endif
}
'''
        include = ROOT / "test/kernel/include"
        self.compile_and_run(source, "-DUSE_ENFLAME_ADAPTOR", "-I", str(include))
        # Emulate only the launch syntax. Exercise the same runtime team
        # and split arguments as the CoreX device compiler.
        header = (include / "device_ir_barrier.cuh").read_text()
        header, count = re.subn(
            r"(kernelDevBarrierS)\s*<<<blocks,\s*128,\s*0,\s*stream->base>>>",
            r"(void)stream; for (block = 0; block < blocks; ++block) \1", header)
        self.assertEqual(count, 1)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "device_ir_barrier.cuh").write_text(header)
            self.compile_and_run(source, "-DUSE_ILUVATAR_ADAPTOR", "-I", tmp, "-I", str(include))

    def build_barrier_mpi(self, directory, *flags):
        if not (shutil.which("mpic++") and shutil.which("mpirun")):
            self.skipTest("MPI compiler and launcher are required")
        binary = Path(directory) / "barrier_mpi"
        subprocess.run(["mpic++", "-std=c++17", "-DOMPI_SKIP_MPICXX",
                        "-DMPICH_SKIP_MPICXX", *flags, "-I", str(ROOT / "flagcx/include"),
                        str(TESTS / "test_barrier_mpi.cpp"), "-o", str(binary)],
                       check=True, timeout=30)
        env = {**os.environ, "OMPI_ALLOW_RUN_AS_ROOT": "1",
               "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
               "OMPI_MCA_rmaps_base_oversubscribe": "1",
               "CUDA_LAUNCH_BLOCKING": "1"}
        return binary, env

    def test_ascend_s16_completion_before_done(self):
        with tempfile.TemporaryDirectory() as directory:
            binary, env = self.build_barrier_mpi(directory, "-DUSE_ASCEND_ADAPTOR")

            def run(fault, ranks=2):
                return subprocess.run(["mpirun", "-np", str(ranks), str(binary), "ascend", fault],
                                      capture_output=True, text=True, env=env, timeout=30)

            missing = "completion marker missing before DONE"
            for fault, rank, index, reason in (
                    ("late", 0, -1, missing + " slots=[0,0,0,0] slot=0 expected=1 actual=0"),
                    ("early", 1, 2, missing + " slots=[0,0,0,0] slot=2 expected=1 actual=0"),
                    ("gather", 0, -1, missing + " slots=[1,1,1,0] slot=3 expected=1 actual=0"),
                    ("copy", 0, -1, "readback failed before DONE"),
                    ("drain", 0, -1, "readback failed before DONE")):
                with self.subTest(fault=fault):
                    result = run(fault)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"[rank {rank}] S16_WORLD_SYNC index={index} round=0 "
                                  f"active_rail=-1 {reason}", result.stderr)
                    self.assertNotIn("FLAGCX_DEVICE_API_RESULT", result.stdout)
            extra = run("extra")
            self.assertEqual(extra.returncode, 0, extra.stdout + extra.stderr)
            self.assertIn("slot=3 expected=0 actual=1", extra.stderr)
            rails = run("rails", 4)
            self.assertEqual(rails.returncode, 0, rails.stdout + rails.stderr)
            for rail in (0, 1):
                self.assertIn(f"rail isolation active_rail={rail} PASS", rails.stdout)
            schedule = subprocess.run(["mpirun", "-np", "2", str(binary), "schedule"],
                                      capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(schedule.returncode, 0, schedule.stdout + schedule.stderr)
            self.assertEqual(schedule.stdout.count('"case":"S16"'), 4)

    def test_s16_synchronous_launch_and_per_index_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            binary, env = self.build_barrier_mpi(directory)
            mismatch = subprocess.run(["mpirun", "-np", "2", str(binary), "mismatched-skip"],
                                      capture_output=True, text=True, env=env, timeout=30)
            self.assertNotEqual(mismatch.returncode, 0)
            self.assertIn("Inconsistent barrier capabilities across ranks", mismatch.stderr)
            self.assertNotIn("FLAGCX_DEVICE_API_RESULT", mismatch.stdout)
            for ranks in (2, 4):
                with self.subTest(ranks=ranks):
                    schedule = subprocess.run(["mpirun", "-np", str(ranks), str(binary), "schedule"],
                                              capture_output=True, text=True, env=env, timeout=30)
                    self.assertEqual(schedule.returncode, 0, schedule.stdout + schedule.stderr)
                    rows = [json.loads(line.split(" ", 1)[1]) for line in schedule.stdout.splitlines()
                            if line.startswith("FLAGCX_DEVICE_API_RESULT ")]
                    self.assertEqual(len(rows), 2 * ranks)
                    for team, repeats, cases in (
                        ("intra", 2, ["S16_INTRA_SYNC", "S16_WORLD_SYNC", "S16_INTRA_SPLIT"]),
                        ("inter", 1, ["S16_INTER_SYNC", "S16_WORLD_SYNC"]),
                    ):
                        actual = [(r["rank"], r["case"], r["size_bytes"], r["rounds"], r["status"],
                                   sorted(r["executed"]))
                                  for r in rows if r["binary"] == "test_device_ir_unified_" + team]
                        self.assertCountEqual(actual, [(rank, "S16", 0, repeats * ranks, "PASS", sorted(cases))
                                                       for rank in range(ranks)])
                    result = subprocess.run(["mpirun", "-np", str(ranks), str(binary)],
                                            capture_output=True, text=True, env=env,
                                            timeout=30)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    # Both blocking and deferred launches bypass all four waits
                    # while still writing a full set of successful results.
                    concurrent = [line for line in result.stderr.splitlines()
                                  if "S16_TEST premature completion index=-1 " in line]
                    self.assertEqual(len(concurrent), 2, result.stderr)
                    for line in concurrent:
                        self.assertIn("late_member=1", line)
                        self.assertIn("active_rail=-1", line)
                    for index in range(4):
                        self.assertIn(f"premature completion index={index}", result.stderr)
                    self.assertIn("slot=3 expected=1 actual=0", result.stderr)
                    reports = [json.loads(line.split(" ", 1)[1])
                               for line in result.stdout.splitlines()
                               if line.startswith("FLAGCX_DEVICE_API_RESULT ")
                               and '"case":"S16"' in line]
                    expected = ["PASS"] if ranks == 2 else ["PASS", "FAIL", "FAIL"]
                    for rank in range(ranks):
                        self.assertEqual([r["status"] for r in reports if r["rank"] == rank],
                                         expected)
                    if ranks == 2:
                        self.assertIn("rail isolation SKIP reason=single_rail", result.stdout)
                    else:
                        for rail in (0, 1):
                            self.assertIn(f"rail isolation active_rail={rail} PASS",
                                          result.stdout)
                        self.assertEqual(result.stdout.count("rail isolation active_rail=1 FAIL"), 2)
                        self.assertNotIn("rail isolation active_rail=0 FAIL", result.stdout)
                        self.assertRegex(result.stderr, r"S16_INTER_SYNC premature completion "
                                         r"index=-1 round=0 late_member=0 early_member=1 active_rail=1")
                        self.assertIn("active_rail=1 slot=3 expected=1 actual=0", result.stderr)

            for team in ("world", "crossed"):
                with self.subTest(wrong_team=team):
                    result = subprocess.run(["mpirun", "-np", "4", str(binary), team],
                                            capture_output=True, text=True, env=env,
                                            timeout=30)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"isolated INTER timeout team={team} rail=0",
                                  result.stderr, result.stdout + result.stderr)

    def test_actual_ascend_late_and_tail_readbacks_wait_for_async_copies(self):
        source = (TESTS / "test_device_ir_unified_intra.cpp").read_text()
        late = source.index("flagcxResult_t readbackStatus = flagcxSuccess;")
        checked = source.index("resources.check(readbackStatus);", late)
        late_end = source.index("if (!s18bOk)", checked)
        tail = source.index("unsigned char tailHost[kSubwordTailBytes];")
        tail_end = source.index("// The 2-byte value", tail)
        model = r'''
#include <cstring>
#include <functional>
#include <vector>
#include <cassert>
#include <cstdint>
enum { flagcxMemcpyDeviceToHost, flagcxSuccess = 0 };
using flagcxResult_t = int;
void usleep(unsigned) {}
struct Handle {
  std::vector<std::function<void()>> pending;
  int deviceMemcpy(void *dst, void *src, size_t size, int, void *) {
    pending.push_back([=] { std::memcpy(dst, src, size); }); return 0;
  }
  int streamSynchronize(void *) {
    for (auto &copy : pending) {
      copy();
    }
    pending.clear();
    return 0;
  }
};
struct Resources { void check(int result) { assert(result == 0); } };
int main() {
  Handle handle; Handle *devHandle = &handle; Resources resources;
  void *stream = nullptr;
'''
        with self.subTest(readback="late"):
            self.compile_and_run(model + r'''
  constexpr size_t kPutValueStrideBytes = 128;
  uint64_t device[96], hostRecvV[96] = {};
  std::memset(device, 0x5A, sizeof(device));
  void *recvBuff = device; bool s18bOk = false;
''' + source[late:late_end] + r'''
  assert(handle.pending.empty());
  assert(std::memcmp(hostRecvV, device, sizeof(device)) == 0);
}
''')
        with self.subTest(readback="tail"):
            self.compile_and_run(model + r'''
  constexpr size_t kSubwordTailBytes = 14;
  unsigned char device[kSubwordTailBytes];
  std::memset(device, 0x5A, sizeof(device)); void *tailBuff = device;
''' + source[tail:tail_end] + r'''
  assert(handle.pending.empty());
  assert(std::memcmp(tailHost, device, sizeof(device)) == 0);
}
''')


if __name__ == "__main__":
    unittest.main()
