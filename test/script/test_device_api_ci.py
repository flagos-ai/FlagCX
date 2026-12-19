"""Check native Device API MPI coverage and the MUSA suite configuration."""

import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github/scripts/ci"
SPEC = importlib.util.spec_from_file_location("device_api_checked", CI / "run_device_api_checked.py")
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


def result_record(binary, rank, case, size, status="PASS"):
    return "FLAGCX_DEVICE_API_RESULT " + json.dumps({
        "version": 1, "binary": binary, "rank": rank, "case": case,
        "size_bytes": size, "status": status,
    })


def result_log(binary, ranks, sizes):
    lines = []
    for size in sizes:
        lines.append(f"# Size = {size} bytes, count = {size // 4}")
        for rank in range(ranks):
            for case in CHECK.REQUIRED[binary]:
                lines.append(f"[rank {rank}] {case} operation: PASS")
                lines.append(result_record(binary, rank, case, size))
    if "unified" in binary:
        lines.append("=== Final Result: ALL PASS ===")
    else:
        lines += [f"[rank {rank}] === Overall: PASS ===" for rank in range(ranks)]
    return "\n".join(lines) + "\n"


class DeviceApiCiTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("make"), "GNU make is required")
    def test_dushmem_state_object_rebuilds_when_sdk_config_changes(self):
        source = (ROOT / "test/unittest/device_api/Makefile").read_text()
        self.assertIn("$(SHMEM_SYNC_OBJ): $(SHMEM_SYNC_SRC) $(DEVICE_TEST_CONFIG_STAMP)", source)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            makefile = root / "Makefile"
            makefile.write_text("""\
DEVICE_TEST_CONFIG_STAMP := build/.device_test_config
SHMEM_SYNC_OBJ := build/dushmem_state_sync.o
SHMEM_SYNC_SRC := dushmem_state_sync.cc
CONFIG ?= dushmem-3.2.5
.PHONY: unit_config_force
unit_config_force:
$(DEVICE_TEST_CONFIG_STAMP): unit_config_force
\t@mkdir -p build
\t@printf '%s\\n' '$(CONFIG)' | cmp -s - $@ || printf '%s\\n' '$(CONFIG)' > $@
$(SHMEM_SYNC_OBJ): $(SHMEM_SYNC_SRC) $(DEVICE_TEST_CONFIG_STAMP)
\t@echo 'compile $(CONFIG)' >> build/compile.log
\t@touch $@
""")
            (root / "dushmem_state_sync.cc").write_text("// config dependent\\n")
            for config in ("dushmem-3.2.5", "dushmem-new-sdk"):
                result = subprocess.run(
                    ["make", "--no-print-directory", "-f", str(makefile),
                     f"CONFIG={config}", "build/dushmem_state_sync.o"],
                    cwd=root, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            self.assertEqual((root / "build/compile.log").read_text().splitlines(), [
                "compile dushmem-3.2.5", "compile dushmem-new-sdk",
            ])

    @unittest.skipUnless(shutil.which("c++") and shutil.which("readelf")
                         and shutil.which("nm") and shutil.which("make"),
                         "C++, binutils and GNU make are required")
    def test_du_shmem_symbol_map_preserves_flagcx_copy_relocations(self):
        makefile = ROOT / "Makefile"
        map_file = ROOT / "makefiles/du_dushmem.map"
        source = (ROOT / "makefiles/du.mk").read_text()
        self.assertIn("dushmemi_*;", map_file.read_text())
        self.assertIn("dushmemx_*;", map_file.read_text())
        self.assertNotIn("-Bsymbolic", source)

        with tempfile.TemporaryDirectory() as directory:
            sdk = Path(directory)
            (sdk / "lib").mkdir()
            (sdk / "include").mkdir()
            (sdk / "lib/libdushmem_device.a").touch()
            (sdk / "lib/libdushmem_host.so.3.2.5").touch()
            environment = dict(os.environ)
            environment.pop("PROJECT_ROOT", None)
            result = subprocess.run(
                ["make", "-C", str(ROOT), "-pn", "USE_DU=1", "DEVICE_API_BACKEND=shmem",
                 f"SHMEM_HOME={sdk}", "DEVICE_HOME=/opt/dtk", "CCL_HOME=/opt/dtk"],
                env=environment, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            expected_map = str(map_file.resolve())
            self.assertIn(f"DU_SHMEM_SYMBOL_MAP_FILE := {expected_map}", result.stdout)
            self.assertIn(f"-Wl,--version-script={expected_map}", result.stdout)
            library_rule = next(
                line for line in result.stdout.splitlines()
                if line.startswith(str(ROOT / "build/lib/libflagcx.so") + ":")
            )
            self.assertIn(expected_map, library_rule)

            # A link target with the same prerequisite filtering as the top-level
            # shared-library rule must relink when only the map changes.
            fixture_map = sdk / "du_dushmem.map"
            fixture_map.write_text(map_file.read_text())
            fixture_makefile = sdk / "Makefile"
            fixture_makefile.write_text(f"""\
MAP := {fixture_map}
TARGET := libflagcx.so
.PHONY: p2p_engine_mode_force
$(TARGET): $(MAP) p2p_engine_mode_force
\t@if [ -n "$(filter-out p2p_engine_mode_force,$?)" ]; then echo relink; touch $@; fi
""")
            (sdk / "libflagcx.so").touch()
            future = time.time_ns() + 2_000_000_000
            os.utime(fixture_map, ns=(future, future))
            result = subprocess.run(
                ["make", "--no-print-directory", "-f", str(fixture_makefile), "libflagcx.so"],
                cwd=sdk, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(result.stdout.splitlines(), ["relink"])

            (sdk / "library.cpp").write_text(
                'struct Backend { int value; };\n'
                'Backend *devApiBackend = nullptr;\n'
                'extern "C" int dushmemi_device_state = 7;\n'
                'extern "C" int public_flagcx_api() { return devApiBackend != nullptr && dushmemi_device_state == 7; }\n'
            )
            (sdk / "consumer.cpp").write_text(
                'struct Backend { int value; };\n'
                'extern Backend *devApiBackend;\n'
                'extern "C" int public_flagcx_api();\n'
                'int main() { Backend replacement{1}; devApiBackend = &replacement; '
                'return public_flagcx_api() == 1 ? 0 : 1; }\n'
            )
            library = sdk / "libflagcx_fixture.so"
            result = subprocess.run(
                ["c++", "-fPIC", "-shared", str(sdk / "library.cpp"),
                 f"-Wl,--version-script={expected_map}", "-o", str(library)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            dynamic_symbols = subprocess.run(
                ["nm", "-D", "--defined-only", str(library)],
                capture_output=True, text=True, check=True,
            ).stdout
            self.assertIn("devApiBackend", dynamic_symbols)
            self.assertNotIn("dushmemi_device_state", dynamic_symbols)

            executable = sdk / "consumer"
            result = subprocess.run(
                ["c++", str(sdk / "consumer.cpp"), "-L", str(sdk), "-lflagcx_fixture",
                 f"-Wl,-rpath,{sdk}", "-o", str(executable)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            relocations = subprocess.run(
                ["readelf", "-rW", str(executable)], capture_output=True, text=True,
                check=True,
            ).stdout.splitlines()
            self.assertTrue(
                any("R_X86_64_COPY" in line and "devApiBackend + 0" in line
                    for line in relocations),
                relocations,
            )
            result = subprocess.run([str(executable)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
    def test_flush_completion_models(self):
        script = ROOT / "test/unittest/device_api/check_flush_completion.py"
        subprocess.run([sys.executable, str(script), "--cxx", os.environ.get("CXX") or "c++"],
                       check=True, timeout=180)

    @unittest.skipUnless(shutil.which("c++"), "C++ compiler is required")
    def test_musa_flush_observes_unmodified_proxy_fifo(self):
        # Compile both kernel bodies against the real Put and Flush headers.
        # The CPU stands in for the proxy and refuses to advance an unpublished
        # slot. Drop just the target Flush once to exercise failure cleanup.
        harness = r"""
#include "flagcx.h"
#include "device_api/flagcx_device_enums.h"
#include "device_api/platform_traits.h"
#include "flagcx_kernel_core.h"
#include <cassert>
#include <initializer_list>

static uint64_t fifo[flagcxFifoIdxData + 3];
static int polls, completeAt;
struct MusaPlatform {};
template<> struct PlatformTraits<MusaPlatform> : PlatformTraits<DefaultPlatform> {
  struct Intrin : PlatformTraits<DefaultPlatform>::Intrin {
    static void threadfenceSystem() {}
    static void threadfenceDevice() {}
    static void spinBackoff(int i) {
      assert(i < 3);
      assert(fifo[flagcxFifoIdxData + 2] & flagcxDeviceTriggerValidMask);
      assert(!fifo[flagcxFifoIdxProducerState]);
      ++polls;
      if (i == completeAt) {
        fifo[flagcxFifoIdxCompleted] = fifo[flagcxFifoIdxProduced];
        fifo[flagcxFifoIdxConsumed] = fifo[flagcxFifoIdxCompleted];
        fifo[flagcxFifoIdxData + 2] = 0;
      }
    }
  };
};
#define USE_MUSA_ADAPTOR
#define __device__
#define __global__
#include "device_api/comm_traits.h"
// Only the device view is needed. GCC rejects deprecation attributes
// before extern "C" in the bitcode-only exported declarations.
#undef FLAGCX_IR_EXTERN_C
#define FLAGCX_IR_EXTERN_C
#undef FLAGCX_CHECK_DEVICE_CC
#define FLAGCX_CHECK_DEVICE_CC 1
#include "flagcx_device_wrapper_impl.h"
static bool dropTarget;
#include "observe.inc"

int main() {
  flagcxDevComm dc;
  dc._commBase.nRanks = 2;
  dc._commBase.intraSize = 1;
  dc._commBase.contextCount = dc._contextCount = 1;
  dc._commBase.fifoBuffers[0] = fifo;
  dc._commBase.netOneSidedReady = 1;
  flagcxDevNet net(dc, 0);
  dc._netContexts = &net;
  flagcxDevMem dst{}, src{};
  fifo[flagcxFifoIdxCapacity] = 1;
  // The regular enqueue publishes the slot immediately.
  assert(DeviceAPI::ProxyProvider::fifoEnqueue(fifo, 1, 2, 3) == flagcxSuccess);
  assert(fifo[flagcxFifoIdxData + 2] == (3 | flagcxDeviceTriggerValidMask));
  assert(!fifo[flagcxFifoIdxProducerState]);
  fifo[flagcxFifoIdxData + 2] = 0;
  fifo[flagcxFifoIdxCompleted] = fifo[flagcxFifoIdxConsumed] = 1;
  // Complete on the first poll or require another poll. Neither timing
  // may change the result, including after cleanup of a missing Flush.
  for (int delay : {0, 1}) {
    completeAt = delay;
    for (int scenario : {0, 1, 2, 0}) {
      bool bypass = scenario == 1;
      dropTarget = scenario == 2;
      int result = -1;
      polls = 0;
#ifdef FLAGCX_TEST_FLUSH_IR
      devFlushCompletion(&dc, &dst, &src, 4, 1, bypass, &result);
#else
      netFlushCompletion(dc, dst, src, 4, 1, bypass, &result);
#endif
      assert(result == (dropTarget || bypass ? FlushStillPending : FlushCompleted));
      assert(polls == 1 + delay);
      assert(fifo[flagcxFifoIdxCompleted] == fifo[flagcxFifoIdxProduced]);
    }
  }
}
"""
        api = ROOT / "flagcx/adaptor/include/device_api"
        kernel = ROOT / "test/kernel/include"
        body = (kernel / "flush_completion_kernel.h").read_text()
        body = body[:body.index("#ifdef FLAGCX_TEST_FLUSH_IR\nvoid launchDevFlushCompletion")]
        self.assertEqual(body.count("if (!bypass) {"), 1)
        body = body.replace("if (!bypass) {", "if (!bypass && !dropTarget) {")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "observe.inc").write_text(body + "\n#endif\n")
            paths = (work, ROOT / "flagcx/include", api.parent, api, kernel,
                     ROOT / "bindings/ir")
            for case in ("K16", "S26"):
                with self.subTest(case=case):
                    flags = ["-DFLAGCX_TEST_FLUSH_IR"] if case == "S26" else []
                    exe = work / case
                    subprocess.run(["c++", "-std=c++17", "-x", "c++", "-",
                                    "-DFLAGCX_DEVICE_COMPILE=1", "-D__clang_llvm_bitcode_lib__",
                                    "-DFLAGCX_COMM_TRAITS_DEFAULT", *flags,
                                    *[f"-I{path}" for path in paths], "-o", str(exe)],
                                   input=harness, text=True, check=True)
                    subprocess.run([str(exe)], check=True, timeout=10)

    @unittest.skipUnless(shutil.which("c++"), "C++ compiler is required")
    def test_shmem_first_observation_precedes_cleanup(self):
        # Run the actual device body with one pending word. Even a broken
        # target can deliver the right payload during the later cleanup.
        include = ROOT / "test/kernel/include"
        harness = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
using flagcxStream_t = void *;
#define FLAGCX_DEVICE_INLINE_DECORATOR inline
#define FLAGCX_ACLSHMEM_GM
enum { flagcxDeviceMemoryOrderAcquire, flagcxDeviceMemoryOrderAcqRel,
       FLAGCX_COOP_THREAD, flagcxDeviceMemoryAccessIntentReadOnly };
struct flagcxDevComm {
  struct Base { bool isOneSidedTransportReady() const { return true; } } _commBase;
  int getRank() const { return 0; }
  int getIntraRank() const { return 0; }
  int getIntraSize() const { return 1; }
  int getSize() const { return 2; }
};
struct flagcxDevMem { struct { void *symBase, *rawPtr; } _winBase; };
bool flagcxDevCommHasNetContexts(const flagcxDevComm &) { return true; }
struct flagcxCoopThread {};
struct flagcxDevNet_None {};
static uint32_t value, remote;
static bool readable, early, broken;
static int cppCalls, irCalls, firstOrder;
void post(uint32_t x) { value = x; if (early) remote = x; }
void drain(int order) {
  if (cppCalls + irCalls == 1) {
    firstOrder = order;
    if (broken) return;
  }
  remote = value;
}
int flagcxTeamWorld(const flagcxDevComm &) { return 0; }
void *flagcxGetPeerPointerWithAccess(const flagcxDevMem &, int, int, int, int) {
  return readable ? &remote : nullptr;
}
struct flagcxDevNet {
  flagcxDevNet(const flagcxDevComm &, int) {}
  void putValue(int, int, const flagcxDevMem &, int, uint32_t word,
                flagcxDevNet_None, flagcxCoopThread) { post(word); }
  void flush(flagcxCoopThread, int order) { ++cppCalls; drain(order); }
};
void flagcxDevFlush(const void *, int, int, int order) { ++irCalls; drain(order); }
uint32_t *aclshmemPeerWord(uint32_t *, int) { return readable ? &remote : nullptr; }
uint32_t aclshmemGmLoad32(uint32_t *p) { return *p; }
void aclshmemPutMemNbi(uint32_t *, uint32_t *p, size_t bytes, int peer) {
  assert(bytes == sizeof(*p) && peer == 1);
  post(*p);
}
#include "shmem_flush_completion.h"
int main() {
  flagcxDevComm dc;
  uint32_t payload = 42;
  flagcxDevMem mem{{&remote, &payload}};
  const int expected[] = {FlushCompleted, FlushStillPending, FlushStillPending,
                          FlushTooEarly, FlushUnobservable, FlushInvalid};
  for (int mode = 0; mode < 6; ++mode) {
    remote = value = cppCalls = irCalls = 0;
    broken = mode == 2;
    early = mode == 3;
    readable = mode != 4;
    int result = -1;
    ShmemFlushArgs a{&dc, &mem, &mem, &result, mode == 5 ? 0 : 1, mode == 1, 0, 0};
#ifdef USE_DU_ADAPTOR
    a.acquire = 1;
#endif
    checkShmemFlushWord(a);
    assert(result == expected[mode]);
    if (mode == 5) { assert(!value && !cppCalls && !irCalls); continue; }
    assert(remote == payload);
    assert(cppCalls + irCalls == 1 + broken);
#ifdef FLAGCX_TEST_FLUSH_IR
    assert(irCalls == !a.bypass);
#else
    assert(irCalls == 0);
#endif
    assert(firstOrder == (a.acquire && !a.bypass ? flagcxDeviceMemoryOrderAcquire
                                                 : flagcxDeviceMemoryOrderAcqRel));
  }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "probe"
            for platform in ("DU", "ASCEND"):
                for ir in (False, True):
                    with self.subTest(platform=platform, ir=ir):
                        flags = ["-DFLAGCX_TEST_FLUSH_IR"] if ir else []
                        subprocess.run(["c++", "-std=c++11", "-x", "c++", "-",
                                        "-I", str(include), "-DFLAGCX_COMM_TRAITS_SHMEM",
                                        f"-DUSE_{platform}_ADAPTOR", *flags, "-o", str(exe)],
                                       input=harness, text=True, check=True)
                        subprocess.run([str(exe)], timeout=10, check=True)

    @unittest.skipUnless(shutil.which("clang++"), "Clang address spaces are required")
    def test_corex_flush_ir_address_spaces(self):
        # Check the actual S26 calls against the exported IR pointer types.
        kernel = (ROOT / "test/kernel/include/flush_completion_kernel.h").read_text()
        ir = (ROOT / "bindings/ir/flagcx_device_unified_ir.h").read_text()

        def statement(source, name):
            start = source.index(name + "(")
            return source[start:source.index(";", start) + 1]

        names = ("flagcxDevPut", "flagcxDevFlush")
        source = """
#include <stddef.h>
#include "device_utils.h"
using flagcxDevTeamKind_t = int;
using flagcxDevContext_t = int;
using flagcxDevCoopKind_t = int;
using flagcxDevMemoryScope_t = int;
using flagcxDevMemoryOrder_t = int;
enum { FLAGCX_TEAM_WORLD, FLAGCX_COOP_THREAD, flagcxDeviceScopeSystem,
       flagcxDeviceMemoryOrderRelease, flagcxDeviceMemoryOrderAcqRel };
""" + "\n".join("void " + statement(ir, name) for name in names) + """
void probe(const void *comm, const void *dst, const void *src, size_t bytes, int peer) {
""" + "\n".join(statement(kernel, name) for name in names) + "\n}"
        with tempfile.TemporaryDirectory() as tmp:
            for header in ("cuda.h", "cuda_runtime.h"):
                (Path(tmp) / header).touch()
            check = subprocess.run([
                "clang++", "-std=c++11", "-fsyntax-only", "-x", "c++", "-",
                "-I", tmp, "-I", str(ROOT / "flagcx/adaptor/include"),
                "-DUSE_ILUVATAR_ADAPTOR", "-DFLAGCX_ILUVATAR_DEVICE_COMPILE"],
                input=source, text=True, capture_output=True)
            self.assertEqual(check.returncode, 0, check.stderr)

    @unittest.skipUnless(shutil.which("g++"), "C++ compiler is required")
    def test_stress_round_reports_are_unique_and_keep_earlier_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "report.cpp"
            source.write_text('''
#include "device_api_report.h"
#include <cstdlib>
int main(int argc, char **argv) {
  int injected = std::atoi(argv[1]);
  DeviceApiRepeatedReporter reporters[] = {
    {"test_device_ir_unified_intra", 0, 3},
    {"test_device_ir_unified_intra", 1, 3}};
  for (int round = 0; round < 3; ++round)
    for (size_t bytes : {size_t(1024), size_t(2048)}) {
      if (round == 0) std::printf("# Size = %zu bytes\\n", bytes);
      for (auto &reporter : reporters)
        for (int c = 16; c <= 25; ++c) {
          char name[8]; std::snprintf(name, sizeof(name), "S%d", c);
          const char *status = round == 0 && c == 21 && bytes == 1024
              ? injected == 1 ? "FAIL" : injected == 2 ? "SKIP" : "PASS"
              : "PASS";
          reporter.report(name, bytes, status);
        }
    }
  std::puts("=== Final Result: ALL PASS ===");
}
''')
            binary = directory / "report"
            subprocess.run(["g++", "-std=c++11", "-I" + str(
                ROOT / "test/unittest/device_api"), str(source), "-o", str(binary)],
                check=True, capture_output=True, text=True)
            for injected in (0, 1, 2):
                log = subprocess.run([str(binary), str(injected)], check=True,
                                     capture_output=True, text=True).stdout
                records = [json.loads(line.split(" ", 1)[1])
                           for line in log.splitlines()
                           if line.startswith("FLAGCX_DEVICE_API_RESULT ")]
                self.assertEqual(len(records), 40)
                errors = CHECK.check_results(log, "test_device_ir_unified_intra",
                                             2, [1024, 2048])
                self.assertEqual(bool(errors), injected != 0, errors)

    def test_musa_configuration_rejects_non_four_gpu_layouts(self):
        for devices in ("0,1", "0,1,2,3,4,5,6,7"):
            result = subprocess.run(
                ["bash", "-eu", "-c", 'source "$ENV_SCRIPT"'],
                env={**os.environ, "ENV_SCRIPT": str(ROOT / ".github/scripts/set_env/mthreads.sh"),
                     "FLAGCX_CI_MUSA_DEVICES": devices}, capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("exactly four", result.stderr)

    def test_native_test_kernels_keep_host_cpp_header_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("device_api", "device_ir"):
                with self.subTest(kernel=name):
                    result = subprocess.run(
                        ["make", "-n", "-B", "-C", str(ROOT / "test/kernel/musa"),
                         f"{directory}/obj/{name}.device.o", f"BUILDDIR={directory}",
                         "USE_MUSA=1", "COMPILE_KERNEL=1", "DEVICE_HOME=/fixture/musa", "MUSA_RESOURCE_DIR=/fixture/resource",
                         "MUSA_TEST_CXX_ISYSTEM=-isystem /fixture/host-cxx"],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("-isystem /fixture/host-cxx", result.stdout)
                    self.assertLess(result.stdout.index("-isystem /fixture/resource/include/cuda_wrappers"),
                                    result.stdout.index("-isystem /fixture/host-cxx"))
                    self.assertIn("--cuda-device-only", result.stdout)
                    self.assertIn("-DCOMPILE_KERNEL", result.stdout)

    @unittest.skipUnless(shutil.which("make"), "GNU make is required")
    def test_parent_build_rechecks_kernel_header_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kernels = root / "kernels"
            objects = kernels / "musa/build/obj"
            objects.mkdir(parents=True)
            (kernels / "musa/Makefile").touch()
            header = kernels / "traits.h"
            header.write_text("before")
            rules = []
            for name in ("device_api", "device_ir"):
                source = kernels / "musa" / (name + ".mu")
                source.touch()
                os.utime(source, (1, 1))
                target = objects / (name + ".o")
                rules += [f".PHONY: {name}.o", f"{name}.o: {target}",
                          f"{target}: traits.h",
                          chr(9) + "@cp $< $@"]
            (kernels / "Makefile").write_text(chr(10).join(rules) + chr(10))
            common = ["make", "--no-print-directory", "-C",
                      str(ROOT / "test/unittest/device_api"),
                      "USE_MUSA=1", "COMPILE_KERNEL=1",
                      f"BUILDDIR={root / 'parent'}",
                      f"KERNEL_DIR={kernels}", f"KERNEL_OBJ_DIR={objects}"]
            for version in ("before", "after"):
                header.write_text(version)
                os.utime(header, (3, 3))
                stamp = root / "parent/obj/.device_test_config"
                if stamp.exists():
                    os.utime(stamp, (1, 1))
                for name in ("device_api", "device_ir"):
                    target = objects / (name + ".o")
                    if target.exists():
                        os.utime(target, (2, 2))
                    result = subprocess.run(common + [str(target)],
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(target.read_text(), version)

    @unittest.skipUnless(shutil.which("make"), "GNU make is required")
    def test_shmem_kernel_pairs_share_coordinator_under_parallel_make(self):
        source = (ROOT / "test/unittest/device_api/Makefile").read_text()
        start = source.index("# Always enter the kernel submake")
        end = source.index("$(TOOLS_OBJ):", start)
        rules = source[start:end]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kernels = root / "kernels"
            kernels.mkdir()
            for name in ("device_api", "dlink_api", "device_ir", "dlink_ir"):
                (kernels / f"{name}.o").write_text("old")
            (kernels / "Makefile").write_text("""\
.PHONY: device_api.o dlink_api.o device_ir.o dlink_ir.o
device_api.o dlink_api.o device_ir.o dlink_ir.o:
	@python3 -c 'import pathlib,time; p=pathlib.Path("$(MAKELOG)"); p.open("a").write("$@\\n"); time.sleep(.05); pathlib.Path("$@").write_text("built")'
""")
            parent = root / "Makefile"
            parent.write_text(f"""\
export MAKELOG := {root / 'make.log'}
KERNEL_DIR := {kernels}
KERNEL_API_SRCS := api.mu
KERNEL_IR_SRCS := ir.mu
DEVICE_TEST_CONFIG_STAMP := config
DEVICE_API_OBJ := {kernels / 'device_api.o'}
DEVICE_IR_OBJ := {kernels / 'device_ir.o'}
DLINK_API_OBJ := {kernels / 'dlink_api.o'}
DLINK_IR_OBJ := {kernels / 'dlink_ir.o'}
api.mu ir.mu config:
	@touch $@
.PHONY: require-compile-kernel
require-compile-kernel:
	@:
{rules}""")
            result = subprocess.run(
                ["make", "--no-print-directory", "-j4", "-f", str(parent),
                 str(kernels / "device_api.o"), str(kernels / "dlink_api.o"),
                 str(kernels / "device_ir.o"), str(kernels / "dlink_ir.o")],
                cwd=root, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            built = (root / "make.log").read_text().splitlines()
            self.assertCountEqual(built, ["device_api.o", "dlink_api.o", "device_ir.o", "dlink_ir.o"])

    def test_missing_musa_compiler_fails_instead_of_skipping(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                ["bash", "-c", '''set -euo pipefail
source "$ENV_SCRIPT"
flagcx_ci_configure_suite device_api
if declare -F flagcx_ci_skip_suite >/dev/null; then exit 99; fi
mpirun() { :; }
g++() { :; }
flagcx_ci_prepare device_api
'''],
                env={**os.environ, "ENV_SCRIPT": str(ROOT / ".github/scripts/set_env/mthreads.sh"),
                     "DEVICE_HOME": directory}, capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0, result.stderr)
            self.assertNotEqual(result.returncode, 99, result.stderr)
            self.assertIn("Building native Device API", result.stdout)

    def test_per_rank_and_sweep_coverage_for_all_six_programs(self):
        for binary in CHECK.REQUIRED:
            with self.subTest(binary=binary):
                good = result_log(binary, 4, [1024, 2048])
                self.assertEqual(CHECK.check_results(good, binary, 4, [1024, 2048]), [])
                case = CHECK.REQUIRED[binary][0]
                required = result_record(binary, 3, case, 1024)
                for bad in ("", good.replace(required, "", 1),
                            good.replace(required, required.replace("PASS", "SKIP"), 1),
                            good.replace(required, required.replace("PASS", "FAIL"), 1),
                            good + required, good.replace("Size = 2048", "Size = 4096"),
                            good.replace("Overall: PASS", "Overall: FAIL"),
                            good.replace("ALL PASS", "NO CASES GRADED"),
                            good + "[rank 0] S1 optional: FAIL\n"):
                    if bad == good:
                        continue
                    self.assertTrue(CHECK.check_results(bad, binary, 4, [1024, 2048]))

    def test_independent_flush_results_are_required_only_inter(self):
        for binary, case in (("test_device_api_inter", "K16"),
                             ("test_device_ir_unified_inter", "S26")):
            self.assertIn(case, CHECK.REQUIRED[binary])
            self.assertNotIn(case, CHECK.REQUIRED[binary.replace("inter", "intra")])
            good = result_log(binary, 2, [1024])
            record = result_record(binary, 1, case, 1024)
            skipped = good.replace(record, record.replace("PASS", "SKIP"))
            skipped = skipped.replace(f"[rank 1] {case} operation: PASS",
                                      f"[rank 1] {case} operation: SKIP")
            self.assertEqual(CHECK.check_results(skipped, binary, 2, [1024]), [])
            for replacement in ("", record * 2, record.replace("PASS", "FAIL"),
                                record.replace("PASS", "UNKNOWN")):
                bad = good.replace(record, replacement, 1)
                self.assertTrue(CHECK.check_results(bad, binary, 2, [1024]))
            for other in CHECK.REQUIRED[binary]:
                if other != case:
                    original = result_record(binary, 1, other, 1024)
                    bad = skipped.replace(original, original.replace("PASS", "SKIP"))
                    self.assertTrue(CHECK.check_results(bad, binary, 2, [1024]))
            self.assertTrue(CHECK.check_results(
                skipped + f"[rank 0] {case} operation: FAIL\n", binary, 2, [1024]))

    def test_missing_size_cannot_be_masked_by_another_size(self):
        for binary, cases in CHECK.REQUIRED.items():
            with self.subTest(binary=binary):
                good = result_log(binary, 4, [1024, 2048])
                # Keep all size banners, human results and final summaries.
                bad = good.replace(result_record(binary, 3, cases[0], 1024),
                                   result_record(binary, 3, cases[0], 2048), 1)
                self.assertTrue(CHECK.check_results(bad, binary, 4, [1024, 2048]))

    def test_records_are_independent_of_stdout_order(self):
        for binary in CHECK.REQUIRED:
            with self.subTest(binary=binary):
                lines = result_log(binary, 4, [1024, 2048]).splitlines()
                random.Random(42).shuffle(lines)
                self.assertEqual(CHECK.check_results("\n".join(lines), binary, 4, [1024, 2048]), [])

    def test_structured_records_fail_closed(self):
        for binary, cases in CHECK.REQUIRED.items():
            good = result_log(binary, 4, [1024, 2048])
            required = result_record(binary, 3, cases[0], 1024)
            record = json.loads(required.split(" ", 1)[1])
            mutations = {"version": (2, True), "binary": ("other_binary",),
                         "rank": (-1, 4, "3", True), "case": ("S999",),
                         "size_bytes": (4096, "1024", True),
                         "status": ("FAIL", "SKIP", "UNKNOWN")}
            bad_records = ["FLAGCX_DEVICE_API_RESULT {broken", "FLAGCX_DEVICE_API_RESULT []",
                           "FLAGCX_DEVICE_API_RESULT", "FLAGCX_DEVICE_API_RESULT {}"]
            for field, values in mutations.items():
                for value in values:
                    bad_records.append("FLAGCX_DEVICE_API_RESULT " + json.dumps({**record, field: value}))
            for bad_record in bad_records:
                with self.subTest(binary=binary, bad_record=bad_record):
                    self.assertTrue(CHECK.check_results(good.replace(required, bad_record, 1),
                                                       binary, 4, [1024, 2048]))
            with self.subTest(binary=binary, mode="old binary without records"):
                human_only = "\n".join(line for line in good.splitlines()
                                       if not line.startswith("FLAGCX_DEVICE_API_RESULT"))
                self.assertTrue(CHECK.check_results(human_only, binary, 4, [1024, 2048]))

    def test_compiled_reporter_matches_checker_for_all_programs(self):
        compiler = shutil.which(os.environ.get("CXX", "c++"))
        if compiler is None:
            self.skipTest("A host C++ compiler is required")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "report.cpp"
            source.write_text(r'''#include "device_api_report.h"
#include <initializer_list>
int main(int argc, char **argv) {
  for (size_t size : {size_t(1024), size_t(2048)}) {
    std::printf("# Size = %zu bytes\n", size);
    for (int rank = 0; rank < 4; ++rank) {
      const DeviceApiReporter reporter(argv[1], rank);
      // Repetitions belong inside each case; report only its final grade.
      for (int caseIndex = 3; caseIndex < argc; ++caseIndex)
        reporter.report(argv[caseIndex], size, argv[2]);
    }
  }
}
''')
            executable = root / "report"
            build = subprocess.run([compiler, "-std=c++11", "-Wall", "-Wextra", "-Werror",
                                    "-I", str(ROOT / "test/unittest/device_api"),
                                    str(source), "-o", str(executable)], capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            for binary, cases in CHECK.REQUIRED.items():
                summaries = "\n".join(line for line in result_log(binary, 4, []).splitlines())
                for status in ("PASS", "FAIL", "SKIP"):
                    with self.subTest(binary=binary, status=status):
                        run = subprocess.run([str(executable), binary, status, *cases],
                                             capture_output=True, text=True, check=True)
                        errors = CHECK.check_results(run.stdout + summaries, binary, 4, [1024, 2048])
                        self.assertEqual(bool(errors), status != "PASS", errors)

    def test_mpi_app_contexts_must_match(self):
        first = ["-np", "2", "build/bin/test_device_api_inter", "-b", "1K", "-e", "16M", "-f", "2", "-R", "2"]
        binary, ranks, sizes = CHECK.invocation([*first, ":", *first])
        self.assertEqual((binary, ranks, len(sizes)), ("test_device_api_inter", 4, 15))
        for args in ([], first[:-4], [*first, ":", *first[:-1], "1" , "-b", "2K"],
                     [*first, ":", *["test_device_api_intra" if x.endswith("test_device_api_inter") else x for x in first]],
                     ["-np", "0", *first[2:]], [x if x != "16M" else "1" for x in first]):
            with self.subTest(args=args), self.assertRaises((ValueError, IndexError)):
                CHECK.invocation(args)

    def test_checked_runner_rounds_and_mpi_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "run_device_api_checked.py"
            runner.write_text((CI / runner.name).read_text())
            mpi = root / "run_mpi_with_timeout.sh"
            mpi.write_text(f"#!{sys.executable}\n" + '''import os, pathlib, sys
with open(os.environ["CAPTURE"], "a") as out:
    out.write(os.environ["FLAGCX_CI_TEST_MAX_ATTEMPTS"] + "\\n")
print(pathlib.Path(os.environ["RESULT_LOG"]).read_text(), end="")
sys.exit(int(os.environ.get("MPI_STATUS", "0")))
''')
            mpi.chmod(0o755)
            log = root / "fixture.log"
            capture = root / "calls"
            binary = "test_device_ir_unified_inter"
            app = ["-np", "2", f"build/bin/{binary}", "-b", "1K", "-e", "2K", "-f", "2"]
            for rounds, status, missing in ((3, 0, False), (3, 19, False), (1, 0, True), (0, 0, False)):
                with self.subTest(rounds=rounds, status=status, missing=missing):
                    log.write_text("" if missing else result_log(binary, 4, [1024, 2048]))
                    capture.write_text("")
                    result = subprocess.run([sys.executable, str(runner), *app, ":", *app],
                                            env={**os.environ, "CAPTURE": str(capture), "RESULT_LOG": str(log),
                                                 "MPI_STATUS": str(status), "FLAGCX_CI_DEVICE_API_ROUNDS": str(rounds),
                                                 "FLAGCX_CI_LOG_DIR": str(root / "logs")},
                                            text=True, capture_output=True)
                    expected = 2 if rounds == 0 else status or (1 if missing else 0)
                    self.assertEqual(result.returncode, expected, result.stderr)
                    calls = capture.read_text().splitlines()
                    self.assertEqual(calls, ["1"] * (0 if rounds == 0 else 1 if status or missing else rounds))

    def test_musa_shared_runner_uses_native_programs_and_four_ranks(self):
        source = (CI / "run_unit_test.sh").read_text()
        functions = source[source.index("flagcx_ci_backend() {"):
                           source.index("if ! declare -p FLAGCX_CI_IBUC_ENV")]
        functions += source[source.index("flagcx_ci_device_api_intra_only() {"):source.index("run_suite() {")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / ".github/scripts/ci"
            scripts.mkdir(parents=True)
            (scripts / "ignore_test.py").write_text((CI / "ignore_test.py").read_text())
            (root / "test/unittest/device_api").mkdir(parents=True)
            mpi = root / "mpi"
            mpi.write_text(f"#!{sys.executable}\n" + '''import json, os, sys
with open(os.environ["CAPTURE"], "a") as out:
    out.write(json.dumps({"args": sys.argv[1:], "rounds": os.environ["FLAGCX_CI_DEVICE_API_ROUNDS"]}) + "\\n")
''')
            mpi.chmod(0o755)
            capture = root / "calls"
            for count in (4,):
                for suite in ("device_api", "device_api_unified_ir"):
                    with self.subTest(count=count, suite=suite):
                        capture.write_text("")
                        command = '''set -euo pipefail
source "$ENV_SCRIPT"
flagcx_ci_configure_suite "$SUITE"
MPI_RUNNER=/must-not-run
FLAGCX_CI_DEVICE_API_MPI_RUNNER=$MOCK_MPI
SET_ENV_SCRIPT=mthreads.sh
''' + functions + '\nrun_' + suite
                        env = {k: v for k, v in os.environ.items()
                               if k not in ("FLAGCX_CI_DEVICE_API_ROUNDS", "UNIFIED_IR_NP")}
                        env.update(ENV_SCRIPT=str(ROOT / ".github/scripts/set_env/mthreads.sh"),
                                   SUITE=suite, PROJECT_ROOT=str(root), MOCK_MPI=str(mpi),
                                   CAPTURE=str(capture), FLAGCX_CI_MUSA_DEVICES=",".join(map(str, range(count))))
                        result = subprocess.run(["bash", "-c", command], env=env, text=True, capture_output=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        calls = [json.loads(line) for line in capture.read_text().splitlines()]
                        self.assertEqual(len(calls), 4)
                        binaries = []
                        for call in calls:
                            binary, ranks, sizes = CHECK.invocation(call["args"])
                            for name in ("FLAGCX_TEST_SIGNAL_DEBUG", "FLAGCX_TEST_CONTEXTS",
                                         "FLAGCX_TEST_SIGNAL_REPEATS", "FLAGCX_TEST_SIGNAL_SKEW"):
                                self.assertFalse(any(arg.startswith(name + "=")
                                                     for arg in call["args"]))
                            binaries.append(binary)
                            self.assertEqual(ranks, count)
                            self.assertEqual(call["rounds"], "1")
                            self.assertIn("FLAGCX_VMM_ENABLE=0", call["args"])
                            self.assertEqual(call["args"].count("FLAGCX_SIGNAL_HOST_ENABLE=0"),
                                             call["args"].count(":") + 1)
                            self.assertEqual(len(sizes), 2 if
                                             "FLAGCX_DEVICE_ONE_SIDED_FORCE_NET=1" in call["args"] else 15)
                        if suite == "device_api":
                            self.assertEqual(set(binaries), set(CHECK.REQUIRED) - {b for b in CHECK.REQUIRED if "unified" in b})
                            self.assertIn("FLAGCX_P2P_DISABLE=0", calls[0]["args"])
                        else:
                            self.assertEqual(set(binaries), {b for b in CHECK.REQUIRED if "unified" in b})
                            for call in calls[2:]:
                                self.assertIn("FLAGCX_DEVICE_ONE_SIDED_FORCE_NET=1", call["args"])
