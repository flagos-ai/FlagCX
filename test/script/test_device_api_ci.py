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
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github/scripts/ci"
SPEC = importlib.util.spec_from_file_location("device_api_checked", CI / "run_device_api_checked.py")
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


def result_record(binary, rank, case, size, status="PASS", rounds=2, reason=""):
    executed = sorted(CHECK.BARRIER_OPS.get(binary, ()))
    if reason == "nvshmem_local_arrival":
        executed.remove("S16_INTRA_SPLIT")
    if status == "SKIP":
        executed = []
    return "FLAGCX_DEVICE_API_RESULT " + json.dumps({
        "version": 1, "binary": binary, "rank": rank, "case": case,
        "size_bytes": size, "status": status,
        **({"rounds": rounds, "reason": reason, "executed": executed} if case == "S16" else {}),
    })


def result_log(binary, ranks, sizes):
    lines = []
    for size in sizes:
        lines.append(f"# Size = {size} bytes, count = {size // 4}")
        for rank in range(ranks):
            for case in CHECK.REQUIRED[binary]:
                if case.startswith("S16"):
                    if size == sizes[0]:
                        lines.append(result_record(binary, rank, case, 0, rounds=max(2, ranks)))
                    continue
                lines.append(f"[rank {rank}] {case} operation: PASS")
                lines.append(result_record(binary, rank, case, size))
    if "unified" in binary:
        lines.append("=== Final Result: ALL PASS ===")
    else:
        lines += [f"[rank {rank}] === Overall: PASS ===" for rank in range(ranks)]
    return "\n".join(lines) + "\n"


class DeviceApiCiTest(unittest.TestCase):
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
#undef FLAGCX_DEVICE_TRAP
#define FLAGCX_DEVICE_TRAP() __builtin_unreachable()
#define FLAGCX_DEPRECATED(msg)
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
  // A reachable invalid Put must not flow through MUSA's unreachable
  // marker or bind a reference to a missing context before rejection.
  for (auto kind : {FLAGCX_COOP_TILE_SPAN, FLAGCX_COOP_LANES}) {
    flagcxDevNetPutS(&net, &dc, FLAGCX_TEAM_WORLD, 1, &dst, 0, &src, 0, 4, kind);
    flagcxDevPut(&dc, &dst, 0, &src, 0, 4, FLAGCX_TEAM_WORLD, 1, 0, kind,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
    assert(fifo[flagcxFifoIdxProduced] == 0);
  }
  dc._netContexts = nullptr;
  for (auto kind : {FLAGCX_COOP_LANES, FLAGCX_COOP_THREAD}) {
    flagcxDevPut(&dc, &dst, 0, &src, 0, 4, FLAGCX_TEAM_WORLD, 1, 0, kind,
                 flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
    flagcxDevNetPutS(nullptr, &dc, FLAGCX_TEAM_WORLD, 1, &dst, 0, &src, 0, 4, kind);
    assert(fifo[flagcxFifoIdxProduced] == 0);
  }
  dc._netContexts = &net;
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
                    subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-O2",
                                    "-fsanitize=undefined", "-fno-sanitize-recover=undefined",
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
  for (int rank = 0; rank < 2; ++rank) {
    DeviceApiBarrierReporter barriers;
    for (int round = 0; round < 2; ++round)
      for (auto name : {"S16_INTRA_SYNC", "S16_WORLD_SYNC", "S16_INTRA_SPLIT"})
        barriers.record(name, round, !(round == 0 && injected == 3));
    barriers.finish("test_device_ir_unified_intra", rank, 2);
  }
  for (int round = 0; round < 3; ++round)
    for (size_t bytes : {size_t(1024), size_t(2048)}) {
      if (round == 0) std::printf("# Size = %zu bytes\\n", bytes);
      for (auto &reporter : reporters)
        for (int c = 17; c <= 25; ++c) {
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
            for injected in (0, 1, 2, 3):
                log = subprocess.run([str(binary), str(injected)], check=True,
                                     capture_output=True, text=True).stdout
                records = [json.loads(line.split(" ", 1)[1])
                           for line in log.splitlines()
                           if line.startswith("FLAGCX_DEVICE_API_RESULT ")]
                self.assertEqual(len(records), 38)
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

    @unittest.skipUnless(shutil.which("make") and shutil.which("c++"), "Make and C++ required")
    def test_fifo_build_tracks_producer_and_consumer_headers(self):
        for platform in ("NVIDIA", "ILUVATAR", "DU", "METAX", "MUSA", "PPU"):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as directory:
                self.check_fifo_incremental_build(platform, Path(directory).resolve())

    def check_fifo_incremental_build(self, platform, root):
        # Use the real parent, dispatcher and platform Makefiles. Provide a
        # private include tree so changing layout never touches project files.
        (root / "makefiles").symlink_to(ROOT / "makefiles", target_is_directory=True)
        (root / "test").mkdir()
        shutil.copy(ROOT / "test/make.inc", root / "test")
        api = root / "flagcx/adaptor/include/device_api"
        api.mkdir(parents=True)
        (api.parent / "device_utils.h").touch()
        layout = root / "flagcx/include/flagcx_kernel_core.h"
        layout.parent.mkdir()
        layout.write_text("layout_one\n")
        word = api / "platform_traits.h"
        word.write_text("word32_one\n" if platform == "ILUVATAR" else "word64_one\n")
        traits = api / "default_comm_traits.h"
        gate = api / "fifo_producer_gate.h"
        traits.write_text('#include "fifo_producer_gate.h"\ntraits_one\n')
        gate.write_text("gate_one\n")
        shared = '#include "platform_traits.h"\n#include "../../../include/flagcx_kernel_core.h"\n'
        (api / "completion_word.h").write_text(shared)
        host = root / "host.h"
        host.write_text("host_one\n")
        (api / "consumer.cpp").write_text(f'#include "{host}"\n#include "completion_word.h"\n')
        (api / "producer.cpp").write_text('#include "default_comm_traits.h"\n' + shared)

        # Let the real preprocessor generate dependencies from the flags of
        # each compiler invocation. Carry both versions through the mock link.
        tool = root / "compiler"
        tool.write_text(r'''#!/usr/bin/env python3
import os, subprocess, sys
from pathlib import Path
args = sys.argv[1:]
if "-o" not in args:
    sys.exit(0)
root = Path(__file__).parent
out = Path(args[args.index("-o") + 1])
with (root / "calls").open("a") as log:
    log.write(out.name + "\n")
if out.name in ("device_api.o", "device_api.device.o", "test_device_api_fifo_publish.o"):
    side = "consumer" if out.name.startswith("test_") else "producer"
    flags = [a for a in args if a in ("-MMD", "-MP")]
    for flag in ("-MF", "-MT"):
        if flag in args:
            flags.extend([flag, args[args.index(flag) + 1]])
    # GCC -E defaults to the fixture source basename, unlike the -c builds
    # used by the device compilers. Reproduce their implicit object target.
    if side == "producer" and "-MMD" in flags and "-MT" not in flags:
        flags.extend(["-MT", str(out)])
    source = root / "flagcx/adaptor/include/device_api" / (side + ".cpp")
    subprocess.run(["c++", "-E", "-P", *flags, source, "-o", out], check=True)
    if os.environ.get("FAIL_SIDE") == side:
        out.write_text("partial")
        sys.exit(1)
elif out.name == "test_device_api_fifo_publish":
    out.write_text(" ".join(Path(a).read_text() for a in args
                            if a.endswith(("/device_api.o", "/test_device_api_fifo_publish.o"))))
else:
    out.touch()
''')
        tool.chmod(0o755)
        build = root / "build"
        binary = build / "bin/test_device_api_fifo_publish"
        objects = build / "obj"
        consumer = "test_device_api_fifo_publish.o"
        producer = "device_api.o"
        host_dep = objects / (consumer + ".d")
        other = "test_device_api_intra.o"
        cmd = ["make", "--no-print-directory", "-j4", "-C", str(ROOT / "test/unittest/device_api"),
               "fifo-publish-build", "USE_" + platform + "=1", "DEVICE_API_BACKEND=default",
               "COMPILE_KERNEL=1", f"BUILDDIR={build}",
               f"PROJECT_ROOT={root}", f"KERNEL_DIR={ROOT / 'test/kernel'}",
               f"KERNEL_OBJ_DIR={objects}", f"CXX={tool}", f"DEVICE_COMPILER={tool}",
               f"MUSA_DEVICE_LD={tool}", f"MUSA_TRAP_HANDLER={tool}"]
        if platform == "PPU":
            cmd.append(str(objects / other))

        def run(expected, fail=""):
            log = root / "calls"
            log.write_text("")
            result = subprocess.run(cmd, env={**os.environ, "FAIL_SIDE": fail},
                                    capture_output=True, text=True, timeout=45)
            self.assertEqual(result.returncode == 0, not fail, result.stdout + result.stderr)
            calls = log.read_text().splitlines()
            tracked = (consumer, producer, binary.name, other)
            self.assertCountEqual([c for c in calls if c in tracked], expected, calls)
            if not fail:
                common = [word.read_text().strip(), layout.read_text().strip()]
                self.assertEqual(binary.read_text().split(),
                                 [host.read_text().strip(), *common, gate.read_text().strip(),
                                  traits.read_text().splitlines()[-1], *common])

        def advance_clock():
            # GNU Make 3.81 compares timestamps at one-second resolution.
            time.sleep(max(0, int(binary.stat().st_mtime) + 1.05 - time.time()))

        run([consumer, producer, binary.name] + ([other] if platform == "PPU" else []))
        (root / "unrelated.h").touch()
        run([])
        for header, affected in [(layout, [consumer, producer]), (word, [consumer, producer]),
                                 (host, [consumer]), (traits, [producer]), (gate, [producer])]:
            advance_clock()
            header.write_text(header.read_text().replace("_one", "_two"))
            run(affected + [binary.name])
            run([])

        # Upgrade old objects. A failed compiler may leave both outputs behind.
        cases = [(host_dep, consumer, "consumer", host)]
        if platform in ("NVIDIA", "ILUVATAR"):
            cases.append((objects / "device_api.o.d", producer, "producer", gate))
        for dep, obj, side, header in cases:
            advance_clock()
            dep.unlink()
            run([obj, binary.name])
            run([])
            advance_clock()
            header.write_text(header.read_text().replace("_two", "_three"))
            run([obj], fail=side)
            self.assertFalse(dep.exists())
            if side == "consumer":
                self.assertFalse(Path(str(dep) + ".tmp").exists())
            run([obj, binary.name])
            run([])

    @unittest.skipUnless(shutil.which("make"), "GNU make is required")
    def test_unified_ir_relinks_on_first_incremental_build(self):
        for shmem in (0, 1):
            with self.subTest(shmem=shmem), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                kernels = root / "test/kernel"
                (kernels / "nvidia").mkdir(parents=True)
                for path in ("../make.inc", "Makefile", "nvidia/Makefile", "nvidia/device_ir.cu"):
                    shutil.copy(ROOT / "test/kernel" / path, kernels / path)
                shutil.copytree(ROOT / "test/kernel/include", kernels / "include")
                header = kernels / "include/device_ir_barrier.cuh"
                header.write_text("v1")
                # Let the real recursive Make rules drive compilation and both
                # links. Carry the input versions through to the two binaries.
                tool = root / "compiler"
                tool.write_text(r'''#!/usr/bin/env python3
import os, sys
from pathlib import Path
if "-o" not in sys.argv:
    sys.exit(0)
out = Path(sys.argv[sys.argv.index("-o") + 1])
root = Path(__file__).parent
if out.name in ("device_ir.o", "dlink_ir.o"):
    if os.environ.get("OMIT_OUTPUT") == out.name:
        sys.exit(0)
    if os.environ.get("FAIL_OUTPUT") == out.name:
        sys.exit(1)
    if out.name == "device_ir.o":
        data = (root / "test/kernel/include/device_ir_barrier.cuh").read_text()
    else:
        data = "dlink-" + (out.parent / "device_ir.o").read_text()
elif out.name in ("test_device_ir_unified_intra", "test_device_ir_unified_inter"):
    data = " ".join(Path(a).read_text() for a in sys.argv if a.endswith(("/device_ir.o", "/dlink_ir.o")))
else:
    out.touch()
    sys.exit(0)
with (root / "calls").open("a") as log:
    log.write(out.name + "\n")
out.write_text(data)
''')
                tool.chmod(0o755)
                build = root / "build"
                objects = build / "obj"
                programs = [build / "bin" / ("test_device_ir_unified_" + team)
                            for team in ("intra", "inter")]
                cmd = ["make", "--no-print-directory", "-j4", "-C", str(ROOT / "test/unittest/device_api"),
                       "USE_NVIDIA=1", "COMPILE_KERNEL=1", "DEVICE_API_BACKEND=" + ("shmem" if shmem else "default"),
                       f"PROJECT_ROOT={ROOT}", f"KERNEL_DIR={kernels}", f"KERNEL_OBJ_DIR={objects}",
                       f"BUILDDIR={build}", f"CXX={tool}", f"DEVICE_COMPILER={tool}"]
                log = root / "calls"
                links = [p.name for p in programs]
                outputs = ["device_ir.o"] + (["dlink_ir.o"] if shmem else [])

                def run(expected):
                    log.write_text("")
                    result = subprocess.run(cmd + list(map(str, programs)), capture_output=True,
                                            text=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertCountEqual(log.read_text().splitlines(), expected)
                    version = header.read_text()
                    for program in programs:
                        self.assertEqual(program.read_text(), version + (" dlink-" + version if shmem else ""))

                def next_second():
                    # GNU Make 3.81 compares mtimes at one-second resolution.
                    stamp = max(p.stat().st_mtime for p in programs)
                    time.sleep(max(0, int(stamp) + 1.05 - time.time()))

                run(outputs + links)
                run([])
                next_second()
                header.write_text("v2")
                run(outputs + links)
                run([])
                if shmem:
                    # Force only the device link to run inside the submake.
                    next_second()
                    os.utime(objects / "dlink_ir.o", (1, 1))
                    run(["dlink_ir.o"] + links)
                    run([])

                # A successful submake that leaves no output must fail in
                # the parent, even when no consumer link was requested.
                missing = objects / outputs[-1]
                missing.unlink()
                for fault in ("OMIT_OUTPUT", "FAIL_OUTPUT"):
                    result = subprocess.run(cmd + [str(missing)], capture_output=True, text=True,
                                            env={**os.environ, fault: missing.name}, timeout=30)
                    self.assertNotEqual(result.returncode, 0)
                next_second()
                run([missing.name] + links)
                run([])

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
                    original = result_record(binary, 1, other, 0 if other == "S16" else 1024)
                    self.assertIn(original, skipped)
                    bad = skipped.replace(original, original.replace("PASS", "SKIP"))
                    self.assertTrue(CHECK.check_results(bad, binary, 2, [1024]))
            self.assertTrue(CHECK.check_results(
                skipped + f"[rank 0] {case} operation: FAIL\n", binary, 2, [1024]))

    def test_barrier_subcases_are_required_and_inter_world_split_is_forbidden(self):
        for team in ("intra", "inter"):
            binary = "test_device_ir_unified_" + team
            log = result_log(binary, 2, [1024])
            item = result_record(binary, 0, "S16", 0)
            self.assertIn(item, log)
            for op in CHECK.BARRIER_OPS[binary]:
                for bad in ("S16_WORLD_SPLIT", "S16_INTER_SPLIT", "S16_WORLD_SYNC", ""):
                    if bad != op:
                        self.assertTrue(CHECK.check_results(log.replace(op, bad), binary, 2, [1024]))
            for bad in ([], ["S16_WORLD_SYNC"], None, [1], {}):
                record = json.loads(item.split(" ", 1)[1])
                record["executed"] = bad
                replacement = "FLAGCX_DEVICE_API_RESULT " + json.dumps(record)
                self.assertTrue(CHECK.check_results(log.replace(item, replacement), binary, 2, [1024]))

    def test_intra_delivery_probes_are_not_required_for_s16(self):
        binary = "test_device_ir_unified_intra"
        good = result_log(binary, 2, [1024])
        for case in ("K16", "S26"):
            for status in ("SKIP", "FAIL"):
                row = result_record(binary, 0, case, 1024, status)
                errors = CHECK.check_results(good + row, binary, 2, [1024], s16_only=True)
                self.assertEqual(bool(errors), status == "FAIL", errors)
        unknown = result_record(binary, 0, "S999", 1024, "SKIP")
        self.assertTrue(CHECK.check_results(good + unknown, binary, 2, [1024], s16_only=True))

    def test_s16_independent_of_sweep_and_capability_gates(self):
        binary = "test_device_ir_unified_intra"
        for ranks in (2, 4):
            log = result_log(binary, ranks, [1024, 2048])
            def check(text, skip=""):
                return CHECK.check_results(text, binary, ranks, [1024, 2048],
                                           s16_only=True, skip=skip)
            self.assertFalse(check(log))
            item = result_record(binary, 0, "S16", 0, rounds=ranks)
            for bad in ("", item + "\n" + item, item.replace('"size_bytes": 0', '"size_bytes": 1024'),
                        item.replace(f'"rounds": {ranks}', '"rounds": 1'), item.replace("PASS", "FAIL")):
                self.assertTrue(check(log.replace(item, bad)))
            split = log
            for rank in range(ranks):
                before = result_record(binary, rank, "S16", 0, rounds=ranks)
                after = result_record(binary, rank, "S16", 0, "PASS", ranks, "nvshmem_local_arrival")
                split = split.replace(before, after)
            self.assertFalse(check(split, "nvshmem_local_arrival"))
            self.assertTrue(check(split))
            self.assertTrue(check(split.replace(after, before), "nvshmem_local_arrival"))
            self.assertTrue(check(split.replace("nvshmem_local_arrival", "wrong"), "nvshmem_local_arrival"))
            self.assertTrue(check(split.replace("S16_INTRA_SYNC", "S16_INTER_SPLIT"), "nvshmem_local_arrival"))
            isolated = [result_record(binary, rank, "S16", 0, "SKIP", 0, "ci_ignore")
                        for rank in range(ranks)]
            isolated += [result_record(binary, 0, "S19", 1024, "SKIP"), "=== Final Result: ALL PASS ==="]
            self.assertFalse(check("\n".join(isolated), "ci_ignore"))
            self.assertTrue(check("\n".join(isolated)))
            self.assertTrue(check("\n".join(isolated[1:]), "ci_ignore"))
            self.assertTrue(check(log, "ci_ignore"))
            no_peer = "\n".join(isolated).replace("ci_ignore", "no_peer").replace(
                "ALL PASS", "NO CASES GRADED (all capability-gated SKIP)")
            self.assertFalse(check(no_peer, "no_peer"))
            self.assertTrue(check(no_peer, "ci_ignore"))

    def test_single_rail_diagnostic_does_not_skip_inter_sync(self):
        binary = "test_device_ir_unified_inter"
        log = result_log(binary, 2, [1024])
        log += "[rank 0] INTER rail isolation SKIP reason=single_rail\n"
        self.assertFalse(CHECK.check_results(log, binary, 2, [1024]))
        inter = result_record(binary, 0, "S16", 0)
        self.assertIn(inter, log)
        for status in ("FAIL", "SKIP"):
            self.assertTrue(CHECK.check_results(
                log.replace(inter, inter.replace("PASS", status)), binary, 2, [1024]))

    @unittest.skipUnless(shutil.which("make"), "GNU make is required")
    def test_fifo_rejects_non_default_backends_without_blocking_mpi(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "include").mkdir()
            (root / "include/pccl_device.h").touch()
            (root / "include/nccl_device.h").touch()
            (root / "include/nccl.h").write_text("#define NCCL_MAJOR 2\n#define NCCL_MINOR 29\n")
            (root / "lib").mkdir()
            (root / "lib/libdushmem_device.a").touch()
            # A previous Default build must not satisfy a vendor FIFO request.
            binary = root / "build/bin/test_device_api_fifo_publish"
            binary.parent.mkdir(parents=True)
            binary.touch()
            common = ["make", "-C", str(ROOT / "test/unittest/device_api"),
                      "COMPILE_KERNEL=1", f"BUILDDIR={root / 'build'}",
                      f"DEVICE_HOME={root}", f"CCL_HOME={root}", f"SHMEM_HOME={root}"]
            for platform, backend in (("NVIDIA", "shmem"), ("DU", "shmem"),
                                      ("NVIDIA", "ccl"), ("PPU", "ccl")):
                flags = [f"USE_{platform}=1", f"DEVICE_API_BACKEND={backend}"]
                with self.subTest(flags=flags):
                    def run(*targets):
                        return subprocess.run(common + flags + list(targets), text=True,
                                              capture_output=True, timeout=15,
                                              env={"PATH": os.environ["PATH"]})
                    mpi = run("-n", "-B", "mpi")
                    self.assertEqual(mpi.returncode, 0, mpi.stdout + mpi.stderr)
                    self.assertNotIn(binary.name, mpi.stdout)
                    for goal in ("fifo-publish-build", "fifo-publish-test", str(binary)):
                        result = run(goal)
                        self.assertNotEqual(result.returncode, 0, goal)
                        self.assertIn("requires DEVICE_API_BACKEND=default", result.stderr)
                        self.assertIn("selected " + backend, result.stderr)

    def test_fifo_is_limited_to_the_six_default_device_jobs(self):
        script = (CI / "run_unit_test.sh").read_text()
        function = script[script.index("flagcx_ci_fifo_publish_enabled() {"):
                          script.index("build_suite() {")]
        for platform in ("cuda", "hygon", "iluvatar", "metax", "mthreads", "ppu",
                         "ascend", "kunlunxin", "enflame"):
            for suite in ("device_api", "device_api_host", "device_api_shmem",
                          "device_api_unified_ir", "device_api_unified_ir_shmem"):
                result = subprocess.run(["bash", "-eu", "-c", function + "\nflagcx_ci_fifo_publish_enabled"],
                                        env={**os.environ, "SUITE": suite,
                                             "platform_from_script": platform,
                                             "FLAGCX_CI_DEVICE_API_BACKEND": "default"})
                enabled = suite == "device_api" and platform not in ("ascend", "kunlunxin", "enflame")
                self.assertEqual(result.returncode, 0 if enabled else 1, (platform, suite))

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
      for (int caseIndex = 3; caseIndex < argc; ++caseIndex) {
        const bool barrier = std::string(argv[caseIndex]).find("S16") == 0;
        if (!barrier) {
          reporter.report(argv[caseIndex], size, argv[2]);
        } else if (size == 1024) {
          DeviceApiBarrierReporter s16;
          for (int r = 0; r < 4; ++r) {
            const bool pass = std::string(argv[2]) == "PASS";
            s16.record("S16_WORLD_SYNC", r, pass);
            if (std::string(argv[1]).find("intra") != std::string::npos) {
              s16.record("S16_INTRA_SYNC", r, pass);
              s16.record("S16_INTRA_SPLIT", r, pass);
            } else {
              s16.record("S16_INTER_SYNC", r, pass);
            }
          }
          s16.finish(argv[1], rank, 4);
        }
      }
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
        binary, ranks, sizes, repeats = CHECK.invocation([*first, ":", *first])
        self.assertEqual((binary, ranks, len(sizes), repeats), ("test_device_api_inter", 4, 15, 1))
        enflame = ["-np", "2", "test_device_ir_unified_intra_enflame", *first[3:]]
        self.assertEqual(CHECK.invocation(enflame)[0], "test_device_ir_unified_intra")
        for args in ([], first[:-4], [*first, ":", *first[:-1], "1" , "-b", "2K"],
                     [*first, ":", *["test_device_api_intra" if x.endswith("test_device_api_inter") else x for x in first]],
                     ["-np", "0", *first[2:]], [x if x != "16M" else "1" for x in first]):
            with self.subTest(args=args), self.assertRaises((ValueError, IndexError)):
                CHECK.invocation(args)

    def test_s16_repeats_per_mpi_app_context(self):
        name = "FLAGCX_TEST_SIGNAL_REPEATS"

        def app(*options):
            return ["-np", "2", *options, "test_device_ir_unified_inter",
                    "-b", "1K", "-e", "2K", "-f", "2"]

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(CHECK.invocation(app())[-1], 1)
            twice = app("-x", "OTHER=1", "-x", name + "=2")
            self.assertEqual(CHECK.invocation(twice)[-1], 2)
            with self.assertRaisesRegex(ValueError, name):
                CHECK.invocation(app("-x", name + "=2", "-x", name + "=3"))
            os.environ[name] = "3"
            self.assertEqual(CHECK.invocation(app("-x", name))[-1], 3)
            self.assertEqual(CHECK.invocation([*twice, ":", *twice])[-1], 2)
            self.assertEqual(CHECK.invocation([*app(), ":", *app("-x", name + "=3")])[-1], 3)
            for other in (app(), app("-x", name + "=4")):
                with self.assertRaisesRegex(ValueError, name):
                    CHECK.invocation([*twice, ":", *other])
            self.assertEqual(CHECK.invocation(app("-x", name + "=10000"))[-1], 10000)
            for value in ("", "0", "-1", "10001", "1_0", "2x"):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, name):
                    CHECK.invocation(app("-x", name + "=" + value))
            os.environ[name] = "invalid"
            self.assertEqual(CHECK.invocation(twice)[-1], 2)
            with self.assertRaisesRegex(ValueError, name):
                CHECK.invocation(app())

    def test_checked_runner_rounds_and_mpi_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "run_device_api_checked.py"
            runner.write_text((CI / runner.name).read_text())
            mpi = root / "run_mpi_with_timeout.sh"
            mpi.write_text(f"#!{sys.executable}\n" + '''import os, pathlib, sys
with open(os.environ["CAPTURE"], "a") as out:
    out.write(os.environ["FLAGCX_CI_TEST_MAX_ATTEMPTS"] + "\\n")
text = pathlib.Path(os.environ["RESULT_LOG"]).read_text()
print(text, end="")
if os.environ["FLAGCX_CI_TEST_MAX_ATTEMPTS"] == "2":
    directory = pathlib.Path(os.environ["FLAGCX_CI_LOG_DIR"]) / "mpi.test"
    directory.mkdir(parents=True)
    (directory / "attempt-1.log").write_text(text)
    if os.environ["PARTIAL"] == "1":
        text = "".join(line for line in text.splitlines(True) if "S16_WORLD_SYNC" not in line)
    (directory / "attempt-2.log").write_text(text)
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

            # MPI overrides the parent's repeat count for both logical nodes.
            repeated = ["-x", "FLAGCX_TEST_SIGNAL_REPEATS=2", *app]
            env = dict(os.environ, CAPTURE=str(capture), RESULT_LOG=str(log),
                       FLAGCX_CI_LOG_DIR=str(root / "logs"), FLAGCX_TEST_SIGNAL_REPEATS="1",
                       FLAGCX_CI_DEVICE_API_ROUNDS="1", FLAGCX_CI_DEVICE_API_CHECK="s16",
                       FLAGCX_CI_TEST_MAX_ATTEMPTS="1")
            for second, rounds, expected in ((repeated, 8, 0), (repeated, 7, 1), (app, 8, 2)):
                with self.subTest(rounds=rounds, expected=expected):
                    log.write_text("\n".join(result_record(binary, rank, "S16", 0, rounds=rounds)
                                             for rank in range(4)) + "\n=== Final Result: ALL PASS ===\n")
                    capture.write_text("")
                    result = subprocess.run([sys.executable, str(runner), *repeated, ":", *second],
                                            env=env, text=True, capture_output=True)
                    self.assertEqual(result.returncode, expected, result.stderr)
                    self.assertEqual(capture.read_text().splitlines(), [] if expected == 2 else ["1"])

            # A complete first attempt must not mask a partial retry.
            log.write_text(result_log(binary, 4, [1024, 2048]))
            for partial in (0, 1):
                env = dict(os.environ, CAPTURE=str(capture), RESULT_LOG=str(log),
                           FLAGCX_CI_LOG_DIR=str(root / "logs"), PARTIAL=str(partial),
                           FLAGCX_CI_TEST_MAX_ATTEMPTS="2", FLAGCX_CI_DEVICE_API_CHECK="s16")
                result = subprocess.run([sys.executable, str(runner), *app, ":", *app],
                                        env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, partial, result.stderr)
                if partial:
                    self.assertIn("S16", result.stderr)

    def test_musa_shared_runner_uses_native_programs_and_four_ranks(self):
        source = (CI / "run_unit_test.sh").read_text()
        functions = source[source.index("flagcx_ci_backend() {"):
                           source.index("if ! declare -p FLAGCX_CI_IBUC_ENV")]
        functions += source[source.index("flagcx_ci_fifo_publish_enabled() {"):source.index("build_suite() {")]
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
platform_from_script=mthreads
TEST_RUNNER=mock_fifo
mock_fifo() {
  [[ "$1" == env && "$2" == FLAGCX_GDA_ENABLE=0 && "$3" == FLAGCX_KERNEL_FIFO_CAPACITY=1 ]]
  [[ "$4" == */test_device_api_fifo_publish && ! -s "$CAPTURE" ]]
  echo fifo-publish
}
''' + functions + '\nrun_' + suite
                        env = {k: v for k, v in os.environ.items()
                               if k not in ("FLAGCX_CI_DEVICE_API_ROUNDS", "UNIFIED_IR_NP")}
                        env.update(ENV_SCRIPT=str(ROOT / ".github/scripts/set_env/mthreads.sh"),
                                   SUITE=suite, PROJECT_ROOT=str(root), MOCK_MPI=str(mpi),
                                   CAPTURE=str(capture), FLAGCX_CI_MUSA_DEVICES=",".join(map(str, range(count))))
                        result = subprocess.run(["bash", "-c", command], env=env, text=True, capture_output=True)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(result.stdout.count("fifo-publish"), int(suite == "device_api"))
                        calls = [json.loads(line) for line in capture.read_text().splitlines()]
                        self.assertEqual(len(calls), 4)
                        binaries = []
                        for call in calls:
                            binary, ranks, sizes, _ = CHECK.invocation(call["args"])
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
