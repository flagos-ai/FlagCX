"""GDA test isolation and the actual cached-load visibility kernel, without a GPU."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
CXX = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++")


class GdaTestIsolation(unittest.TestCase):
    def test_cuda_traits_use_selected_net_provider(self):
        for gda in ("0", "1"):
            for standard in ("c++11", "c++17"):
                with self.subTest(gda=gda, standard=standard):
                    result = subprocess.run(
                        ["make", "-nB", "device_api_public_header", "device_api_traits_build",
                         "device_api.o", "USE_NVIDIA=1", "DEVICE_API_BACKEND=default",
                         f"USE_XPUNETIO={gda}", f"TRAITS_CXX_STD={standard}",
                         "GDA_PROVIDER_HOME=/fixture/xpu-netio", "DEVICE_COMPILER=nvcc"],
                        cwd=ROOT / "test/kernel/nvidia", text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    commands = result.stdout.replace("\\\n", " ").splitlines()
                    for source in ("device_api_public_header.cu", "device_api_traits.cu",
                                   "device_api.cu"):
                        matches = [c.split() for c in commands if c.startswith("nvcc ")
                                   and source in c.split()]
                        self.assertEqual(len(matches), 1, result.stdout)
                        args = matches[0]
                        self.assertEqual(args.count("-DUSE_NVIDIA_ADAPTOR"), 1)
                        self.assertEqual(args.count("-DFLAGCX_COMM_TRAITS_DEFAULT"), 1)
                        self.assertEqual(args.count("-DFLAGCX_USE_XPU_NETIO"), int(gda))
                        if source != "device_api.cu":
                            self.assertEqual([a for a in args if a.startswith("-std=")],
                                             ["-std=" + standard])
                            self.assertEqual("-DFLAGCX_CHECK_CXX11" in args, standard == "c++11")

    def test_traits_rebuild_when_net_provider_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "bin/test_device_api_traits"
            log = root / "builds"
            compiler = root / "nvcc"
            compiler.write_text("""#!/bin/sh
set -eu
args="$*"
while [ "$1" != -o ]; do shift; done
echo "$args" >> "$BUILD_LOG"
touch "$2"
""")
            compiler.chmod(0o755)
            for gda, count in ((0, 1), (0, 1), (1, 2), (1, 2), (0, 3)):
                with self.subTest(gda=gda, builds=count):
                    result = subprocess.run(
                        ["make", str(binary), "USE_NVIDIA=1", "DEVICE_API_BACKEND=default",
                         f"BUILDDIR={root}", f"DEVICE_COMPILER={compiler}",
                         f"USE_XPUNETIO={gda}", "DEVICE_COMPILER_GENCODE=-arch=sm_80"],
                        cwd=ROOT / "test/kernel/nvidia", text=True, capture_output=True,
                        env={**os.environ, "BUILD_LOG": str(log)})
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    builds = log.read_text().splitlines()
                    self.assertEqual(len(builds), count)
                    self.assertEqual("-DFLAGCX_USE_XPU_NETIO" in builds[-1].split(), bool(gda))

    def make_preview(self, target):
        result = subprocess.run(
            ["make", "-n", "-B", "-C", str(ROOT / "test/unittest/device_api"),
             target, "USE_NVIDIA=1", "USE_XPUNETIO=1", "COMPILE_KERNEL=1",
             "GDA_PROVIDER_HOME=/fixture/xpu-netio"],
            text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_gda_build_and_launch_are_independent(self):
        output = self.make_preview("run-mpi-gda")
        self.assertIn("device_api_gda.cu", output)
        self.assertIn("test_device_api_gda.cpp", output)
        self.assertNotIn("/device_api.o", output)
        self.assertNotIn("/device_ir.o", output)
        self.assertNotIn("test_device_api_inter", output)
        launch = output[output.index("mpirun --allow-run-as-root"):]
        self.assertNotIn("FLAGCX_DEVNET_ENABLE", launch)
        self.assertEqual(launch.count("FLAGCX_GDA_ENABLE=1"), 2)
        self.assertNotIn("FLAGCX_GDA_ENABLE=0", launch)
        self.assertEqual(launch.count("/test_device_api_gda "), 2)

    def test_synthetic_and_host_control_share_only_the_test_target(self):
        output = self.make_preview("gda-device-tests")
        self.assertIn("/test_device_api_gda --synthetic", output)
        self.assertIn("test_net_gda_host_control.cpp", output)
        self.assertNotIn("net_gda_put_signal.cu", output)
        self.assertNotIn("net_gda_wait_control.cu", output)
        self.assertNotIn("mpirun --allow-run-as-root", output)
        self.assertNotIn("/device_api.o", output)

    @unittest.skipUnless(CXX, "C++ compiler required")
    def test_unified_signal_errors_reach_gda_provider(self):
        # Compile the real IR + Default dispatch and GDA signal operations
        # with host atomics. Replace only SDK state, clock and queue posting.
        api = ROOT / "flagcx/adaptor/include/device_api"
        source = (api / "devnet/nvidia_xpu_netio_gda.h").read_text()

        def method(signature, template=False):
            start = source.index(signature)
            start = source.rindex("  template <" if template else
                                  "  FLAGCX_DEVICE_INLINE_FUNC", 0, start)
            return source[start:source.index("\n  }", start) + 4]

        methods = "\n".join([
            method("view(DefaultNetContext ctx)"),
            method("fail(const flagcxXpuNetioDeviceContext"),
            method("ready(const flagcxXpuNetioDeviceContext"),
            method("signal(DefaultNetContext ctx, const Net &net", True),
            method("waitSignal(DefaultNetContext ctx, const Net &", True),
            method("pollSignal(const flagcxXpuNetioDeviceContext"),
            method("readSignal(DefaultNetContext ctx, const Net &"),
            *(method(f"dispatch(Net::{op}Op *", True)
              for op in ("Signal", "WaitSignal", "ReadSignal")),
        ])
        harness = r"""
#include "flagcx.h"
#include "device_api/platform_traits.h"
#include "flagcx_kernel_core.h"
#include <cassert>
#include <cstdlib>
#include <initializer_list>
struct MusaPlatform {};
template<> struct PlatformTraits<MusaPlatform> : PlatformTraits<DefaultPlatform> {};
#define USE_MUSA_ADAPTOR
#define __device__
#define __global__
#include "device_api/comm_traits.h"
#include "device_api/devnet/default_net_gda_policy.h"
template<> struct DefaultNetProviderPolicy<MusaPlatform> : DefaultNetGdaPolicy {};
template<> struct PlatformTraits<NvidiaPlatform> : PlatformTraits<DefaultPlatform> {
  struct Intrin : PlatformTraits<DefaultPlatform>::Intrin {
    static void spinBackoff(int) {}
  };
};
enum xpu_netio_status_t { XPU_NETIO_INVALID_ARGUMENT = 1, XPU_NETIO_ABORTED, XPU_NETIO_TIMEOUT };
struct flagcxXpuNetioDeviceContext {
  unsigned userSignalCount, signalCount;
  uint64_t *signalBuffer, timeoutNs;
  uint32_t *errorFlag, *abortFlag;
  void *contexts;
};
static int posts;
static uint64_t clockTick;
static uint32_t *abortAtDeadline;
template<> struct DefaultNetProvider<MusaPlatform> : DefaultNetProvider<DefaultPlatform> {
  using Api = CommTraits<DefaultBackend<MusaPlatform>>;
  using Net = Api::Net;
  using Team = Api::Team;
  using Atomic = PlatformTraits<MusaPlatform>::Atomic;
  struct Clock {
    static uint64_t now() {
      if (clockTick == 2 && abortAtDeadline)
        *abortAtDeadline = 1;
      return clockTick++;
    }
    static uint64_t elapsedNs(uint64_t start, uint64_t end) {
      return end - start;
    }
  };
  static constexpr bool isGda = true;
  template<class N> static bool isValid(DefaultNetContext ctx, const N &, bool) {
    return ctx.handle && view(ctx).errorFlag;
  }
  template<class... A> static bool validDestination(A...) { return false; }
  template<class... A> static void postSignal(A...) { ++posts; }
  // The wrappers also instantiate barrier-only overloads.
  template<class Coop, class... A>
  static void signal(DefaultNetContext, const Barrier<DefaultBackend<MusaPlatform>,
                     flagcxTeamTagInter, Coop> &, A&&...) { std::abort(); }
  template<class Coop, class... A>
  static void waitSignal(DefaultNetContext, const Barrier<DefaultBackend<MusaPlatform>,
                         flagcxTeamTagInter, Coop> &, A&&...) { std::abort(); }
  template<class Op, class... A>
  static auto call(DefaultNetContext ctx, A&&... args)
      -> decltype(DefaultNetProxyApi<Op>::call(ctx,static_cast<A&&>(args)...)) {
    return dispatch(static_cast<Op *>(nullptr),ctx,static_cast<A&&>(args)...);
  }
  template<class Op, class... A>
  static auto dispatch(Op *, DefaultNetContext ctx, A&&... args)
      -> decltype(DefaultNetProxyApi<Op>::call(ctx,static_cast<A&&>(args)...)) {
    std::abort();
  }
""" + methods + r"""
};
#define FLAGCX_USE_XPU_NETIO
#undef FLAGCX_IR_EXTERN_C
#define FLAGCX_IR_EXTERN_C
#undef FLAGCX_CHECK_DEVICE_CC
#define FLAGCX_CHECK_DEVICE_CC 1
#define FLAGCX_DEPRECATED(msg)
#include "flagcx_device_wrapper_impl.h"
int main() {
  uint32_t error = 0;
  uint64_t signals[] = {7, 77};
  flagcxXpuNetioDeviceContext state{1,2,signals,1,&error,nullptr,signals};
  flagcxDevComm dc;
  auto &c = dc._commBase;
  c.nRanks = c.intraSize = 2;
  c.contextCount = dc._contextCount = 1;
  c.signalCount = 2;
  dc._signalCount = 1; // Slot 1 belongs to the barrier.
  c.netUseGda = true;
  c.netOneSidedReady = 1;
  c.gdaDeviceContext = &state;
  flagcxDevNet net(dc, 0);
  dc._netContexts = &net;
  constexpr auto acquire = flagcxDeviceMemoryOrderAcquire;
  for (auto kind : {FLAGCX_COOP_THREAD, FLAGCX_COOP_WARP, FLAGCX_COOP_BLOCK}) {
    for (auto id : {0u,1u,UINT32_MAX}) {
      unsigned expected = id ? XPU_NETIO_INVALID_ARGUMENT : 0;
      posts = error = 0;
      flagcxDevSignalInc(&dc,FLAGCX_TEAM_WORLD,1,id,0,kind,flagcxDeviceScopeSystem);
      assert(error == expected && posts == !id);
      posts = error = 0;
      flagcxDevSignalAdd(&dc,FLAGCX_TEAM_WORLD,1,id,5,0,kind,flagcxDeviceScopeSystem);
      assert(error == expected && posts == !id);
      for (int bits : {-1,0,32,64,65}) {
        unsigned readError = (id || bits != 64) ? XPU_NETIO_INVALID_ARGUMENT : 0;
        error = 0;
        flagcxDevWaitSignal(&dc,id,7,bits,0,kind,acquire);
        assert(error == readError);
        error = 0;
        assert(flagcxDevReadSignal(&dc,id,bits,0,acquire) == (readError ? 0 : 7));
        assert(error == readError && signals[1] == 77);
      }
    }
  }
  uint32_t aborted = 1;
  state.abortFlag = &aborted;
  state.timeoutNs = 2;
  for (auto kind : {FLAGCX_COOP_THREAD, FLAGCX_COOP_WARP, FLAGCX_COOP_BLOCK}) {
    aborted = 1;
    for (uint64_t wanted : {7u, 8u}) {
      error = 0;
      flagcxDevWaitSignal(&dc, 0, wanted, 64, 0, kind, acquire);
      assert(error == XPU_NETIO_ABORTED);
    }
    posts = error = 0;
    flagcxDevSignalInc(&dc, FLAGCX_TEAM_WORLD, 1, 1, 0, kind,
                       flagcxDeviceScopeSystem);
    assert(error == XPU_NETIO_ABORTED && posts == 0);
    error = 0;
    flagcxDevSignalAdd(&dc, FLAGCX_TEAM_WORLD, 1, 1, 5, 0, kind,
                       flagcxDeviceScopeSystem);
    assert(error == XPU_NETIO_ABORTED && posts == 0);

    // The deadline and optional abort arrive on the second missed poll.
    for (bool raiseAbort : {false, true}) {
      aborted = error = 0;
      clockTick = 0;
      abortAtDeadline = raiseAbort ? &aborted : nullptr;
      flagcxDevWaitSignal(&dc, 0, 8, 64, 0, kind, acquire);
      assert(error == (raiseAbort ? XPU_NETIO_ABORTED : XPU_NETIO_TIMEOUT));
    }
    abortAtDeadline = nullptr;
  }
  state.abortFlag = nullptr;
  // Release is invalid for a load, even with provider-owned width checks.
  error = 0;
  assert(!flagcxDevReadSignal(&dc,0,64,0,flagcxDeviceMemoryOrderRelease));
  flagcxDevWaitSignal(&dc,0,7,0,0,FLAGCX_COOP_THREAD,flagcxDeviceMemoryOrderRelease);
  assert(error == 0);
  assert(!flagcxDevReadCounter(&dc,0,64,0,acquire));
  assert(!flagcxDevReadSignal(nullptr,1,64,0,acquire));
  dc._netContexts = nullptr;
  assert(!flagcxDevReadSignal(&dc,1,64,0,acquire));
  dc._netContexts = &net;
  c.netOneSidedReady = 0;
  assert(!flagcxDevReadSignal(&dc,1,64,0,acquire));
  c.netOneSidedReady = 1;
  net._dc.gdaDeviceContext = nullptr;
  assert(!flagcxDevReadSignal(&dc,1,64,0,acquire));
  assert(error == 0);
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "signal"
            paths = (ROOT / "flagcx/include", api.parent, api, ROOT / "bindings/ir")
            result = subprocess.run(
                [CXX, "-std=c++11", "-x", "c++", "-", "-DFLAGCX_DEVICE_COMPILE=1",
                 "-D__clang_llvm_bitcode_lib__", "-DFLAGCX_COMM_TRAITS_DEFAULT",
                 *[f"-I{p}" for p in paths], "-o", str(exe)],
                input=harness, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            subprocess.run([str(exe)], check=True, timeout=10)

    def test_ordinary_launchers_select_proxy(self):
        for target in ("run-mpi-inter", "run-mpi-unified-inter"):
            with self.subTest(target=target):
                output = self.make_preview(target)
                launch = output[output.index("mpirun --allow-run-as-root"):]
                self.assertNotIn("FLAGCX_DEVNET_ENABLE", launch)
                self.assertIn("FLAGCX_GDA_ENABLE=0", launch)
                self.assertNotIn("FLAGCX_GDA_ENABLE=1", launch)
                self.assertNotIn("device_api_gda", output)

    def test_gda_relinks_after_device_header_change(self):
        # Exercise the real recursive make. Mirror a device-only dependency
        # in the leaf's depfile and copy its value through the simulated link.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = root / "provider.cuh"
            obj = root / "kernel/obj/gda_proxy_benchmark.o"
            binary = root / "bin/perf_internode_gda_proxy"
            compiler = root / "compiler"
            compiler.write_text("""#!/bin/sh
set -eu
while [ "$1" != -o ]; do shift; done
case "$2" in
  *.o) echo "$2: $HEADER" > "$2.d"; cp "$HEADER" "$2" ;;
  *) cp "$OBJECT" "$2" ;;
esac
echo "$2" >> "$LOG"
""")
            compiler.chmod(0o755)
            log = root / "build.log"

            def build():
                log.write_text("")
                result = subprocess.run(
                    ["make", "-j4", "gda_proxy", "USE_NVIDIA=1", "USE_XPUNETIO=1",
                     "DEVICE_API_BACKEND=default", "COMPILE_KERNEL=1",
                     f"BUILDDIR={root}", f"KERNEL_OBJ_DIR={obj.parent}",
                     f"DEVICE_COMPILER={compiler}", f"CXX={compiler}"],
                    cwd=ROOT / "test/perf/device_api", text=True, capture_output=True,
                    env=dict(os.environ, HEADER=str(header), OBJECT=str(obj),
                             LOG=str(log)), timeout=45)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                return log.read_text().splitlines()

            header.write_text("v1")
            self.assertEqual(build(), [str(obj), str(binary)])
            self.assertEqual(build(), [])
            time.sleep(1.05)  # Older Make versions compare whole seconds.
            header.write_text("v2")
            self.assertEqual(build(), [str(obj), str(binary)])
            self.assertEqual(binary.read_text(), "v2")
            self.assertEqual(build(), [])

    def test_gda_benchmark_requires_nvidia_and_xpu_netio(self):
        for platform in (
            ("USE_NVIDIA=1", "USE_XPUNETIO=1"),
            ("USE_NVIDIA=1", "USE_XPUNETIO=0"),
            ("USE_DU=1", "USE_XPUNETIO=0"),
        ):
            with self.subTest(platform=platform):
                result = subprocess.run(
                    ["make", "-n", "-B", "-C",
                     str(ROOT / "test/perf/device_api"), "all", *platform,
                     "COMPILE_KERNEL=1", "GDA_PROVIDER_HOME=/fixture/xpu-netio"],
                    text=True, capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                if platform == ("USE_NVIDIA=1", "USE_XPUNETIO=1"):
                    self.assertIn("test_internode_gda_proxy.cpp", result.stdout)
                    self.assertIn("gda_proxy_benchmark.cu", result.stdout)
                    self.assertIn("/bin/perf_internode_gda_proxy ", result.stdout)
                else:
                    self.assertNotIn("test_internode_gda_proxy.cpp", result.stdout)
                    self.assertNotIn("gda_proxy_benchmark.cu", result.stdout)
                    self.assertNotIn("/bin/perf_internode_gda_proxy ", result.stdout)

    @unittest.skipUnless(CXX, "C++ compiler required")
    def test_actual_launcher_abi_and_single_cta_profile(self):
        source = (ROOT / "test/kernel/nvidia/device_api_gda.cu").read_text()
        entry = re.search(r"flagcxResult_t\s+launchKernelGdaPutSignalInc\(", source)
        self.assertIsNotNone(entry)
        launchers = source[entry.start():]
        calls = []

        def lower_launch(match):
            calls.append(match.group(1))
            return "recordLaunch(" + match.group(2).split(",")[0] + "); " + match.group(1) + "("

        launchers = re.sub(r"(\w+)<<<(.*?)>>>\s*\(", lower_launch,
                           launchers, flags=re.S)
        stubs = []
        for name in calls:
            start = source.index(name + "(")
            end = source.index("{", start)
            stubs.append("void " + source[start:end] + "{}")
        harness = r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
struct RawComm {
  int netUseGda = 1, contextCount = 1, interBarrierCount = 1, barrierSignalBase = 3;
  void *gdaDeviceContext = this;
};
struct RawMem {};
using flagcxDevComm_t = RawComm *;
using flagcxDevMem_t = RawMem *;
using flagcxStream_t = void *;
using flagcxDataType_t = int;
using flagcxResult_t = int;
using cudaStream_t = void *;
using cudaError_t = int;
enum { flagcxSuccess, flagcxInvalidArgument, flagcxNotSupported,
       flagcxUnhandledDeviceError, flagcxFloat = 0, cudaSuccess = 0 };
enum { DefaultNetGdaPut = 1, DefaultNetGdaSignal = 2,
       DefaultNetGdaSignalCompletion = 4, DefaultNetGdaFlush = 8,
       DefaultNetGdaBarrier = 16 };
struct flagcxDevComm { explicit flagcxDevComm(RawComm &) {} };
struct flagcxDevMem { explicit flagcxDevMem(RawMem &) {} };
static int launches = 0, cudaStatus = 0;
static unsigned capabilities = 31;
static uint32_t error = 0;
void recordLaunch(unsigned grid) { assert(grid == 1); ++launches; }
int cudaGetLastError() { return cudaStatus; }
size_t getFlagcxDataTypeSize(int) { return sizeof(float); }
#define FLAGCXCHECK(call) do { int status = (call); if (status) return status; } while (0)
namespace XpuNetioGda {
int queryComm(RawComm *, unsigned *caps, uint32_t **flag,
              uint64_t *maximum, unsigned *alignment) {
  *caps = capabilities; *flag = &error; *maximum = 64; *alignment = 4;
  return 0;
}
}
#include "net_gda_test.h"
""" + "\n".join(stubs) + "\n" + launchers + r"""
void exercise(RawComm &comm, RawMem &mem, void *stream, int expected) {
  int result = 0;
  assert(launchKernelGdaPutSignalInc(&mem, &mem, 4, flagcxFloat, &comm, stream) == expected);
  assert(launchKernelGdaPutSignalAdd(&mem, &mem, 4, flagcxFloat, &comm, stream) == expected);
  assert(launchKernelGdaFlushDecouple(&mem, &mem, 4, flagcxFloat, &comm, stream) == expected);
  assert(launchKernelGdaPutValue(&mem, &comm, stream, 64) == expected);
  assert(launchKernelGdaSignal(&comm, stream) == expected);
  assert(launchKernelGdaWaitSignalFlush(&comm, stream) == expected);
  assert(launchKernelGdaInterBarrier(&comm, &result, 3, stream) == expected);
  assert(launchKernelGdaWorldBarrier(&comm, &result, stream) == expected);
  assert(launchKernelGdaGetFromComm(&comm, &result, stream) == expected);
  assert(launchKernelGdaAlltoAll(&mem, &mem, 4, flagcxFloat, &comm, stream, 8, nullptr) == expected);
}
int main() {
  RawComm comm;
  RawMem mem;
  cudaStream_t nativeStream = nullptr;
  void *stream = &nativeStream;
  exercise(comm, mem, stream, flagcxSuccess);
  assert(launches == 10);
  comm.netUseGda = 0; exercise(comm, mem, stream, flagcxInvalidArgument);
  comm.netUseGda = 1;
  comm.contextCount = 2; exercise(comm, mem, stream, flagcxInvalidArgument);
  comm.contextCount = 1;
  comm.gdaDeviceContext = nullptr; exercise(comm, mem, stream, flagcxInvalidArgument);
  comm.gdaDeviceContext = &comm;
  exercise(comm, mem, nullptr, flagcxInvalidArgument);
  assert(launches == 10);
  assert(launchKernelGdaAlltoAll(&mem, &mem, 4, flagcxFloat, &comm, stream, 6, nullptr) == flagcxInvalidArgument);
  capabilities = 0;
  assert(launchKernelGdaAlltoAll(&mem, &mem, 4, flagcxFloat, &comm, stream, 8, nullptr) == flagcxNotSupported);
  capabilities = 31;
  cudaStatus = 99;
  exercise(comm, mem, stream, flagcxUnhandledDeviceError);
  assert(launches == 20);
  cudaStatus = 0;
  uint64_t verdict = 0;
  assert(launchKernelGdaPutSignalInc(&mem, &mem, 4, flagcxFloat, &comm,
                                     stream, &comm, &verdict) == flagcxSuccess);
  assert(launches == 21);
}
"""
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / "flagcx_kernel.h").write_text("#pragma once\n")
            (directory / "net_gda_test.h").write_text(
                (ROOT / "test/kernel/include/net_gda_test.h").read_text())
            cpp, binary = directory / "launchers.cpp", directory / "launchers"
            cpp.write_text(harness)
            result = subprocess.run(
                [CXX, "-std=c++11", "-Wall", "-Wextra", "-Werror",
                 "-Wno-unused-parameter", "-I" + str(directory),
                 str(cpp), "-o", str(binary)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            subprocess.run([str(binary)], check=True)

    @unittest.skipUnless(CXX, "C++ compiler required")
    def test_actual_alltoall_checks_cached_payload_before_flush(self):
        source = (ROOT / "test/kernel/nvidia/device_api_gda.cu").read_text()
        start = source.index("flagcxInterGdaAlltoAllKernel(")
        start = source.rfind("FLAGCX_GLOBAL_FUNC", 0, start)
        opening = source.index("{", start)
        depth, end = 1, opening + 1
        while depth:
            depth += (source[end] == "{") - (source[end] == "}")
            end += 1
        kernel = source[start:end]
        header = (ROOT / "test/kernel/include/net_gda_test.h").read_text()
        start = header.index("struct flagcxNetGdaVisibilityResult {")
        result_type = header[start:header.index("};", start) + 2]
        # One CPU thread models one cooperative CTA. Deliberately stale remote
        # bytes become correct only at flush, so moving validation after flush
        # would make the corrupt case pass and fail this regression test.
        harness = r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#define FLAGCX_GLOBAL_FUNC
#define FLAGCX_DEVICE_TRAP() std::abort()
enum { flagcxDeviceMemoryOrderAcquire, flagcxDeviceMemoryOrderAcqRel,
       flagcxDeviceMemoryOrderRelaxed, flagcxDeviceMemoryOrderWeak,
       flagcxDeviceMemoryGlobal };
struct Scalar {};
struct flagcxTeam {};
struct flagcxTeamTagWorld {};
struct flagcxDevNet_None {};
struct flagcxDevNet_SignalInc { unsigned signal; };
struct flagcxCoopThread {};
enum class flagcxDevNetFenceLevel { Relaxed };
static int ranks, barriers;
static size_t peerBytes, cachedChecks;
static uint64_t signalValue, expectedTarget;
static bool baselineRead, afterSignal, flushed, corrupt;
static uint8_t *receive;
static void fillPeer(int peer, size_t done, size_t bytes) {
  for (size_t b = done; b != done + bytes; ++b) {
    const float value = float(peer * 1000 + int(b / sizeof(float)));
    receive[size_t(peer) * peerBytes + b] =
        reinterpret_cast<const uint8_t *>(&value)[b % sizeof(float)];
  }
}
struct flagcxDevMem {
  uint8_t *data;
  void *getRawPtr() const { return data; }
};
struct flagcxDevComm {
  struct { int barrierSignalBase = 3; int interBarrierCount = 1; } _commBase;
  int getRank() const { return 0; }
  int getSize() const { return ranks; }
  int getContextCount() const { return 1; }
};
flagcxTeam flagcxTeamWorld(flagcxDevComm) { return {}; }
struct flagcxCoopBlock {
  int _base = 0;
  unsigned threadRank() const { return 0; }
  unsigned size() const { return 1; }
  void sync() const {}
};
namespace DeviceAPI {
struct CoopThread {};
struct CoopOps {
  template<class T, class Shape, int Space, int Order>
  static T load(CoopThread, const T *p) {
    if (afterSignal) {
      assert(!flushed); ++cachedChecks;
    }
    return *p;
  }
  static void copy(int, void *dst, const void *src, size_t bytes) {
    std::memcpy(dst, src, bytes);
  }
};
struct Atomic {
  static uint32_t load(uint32_t *p, int) { return *p; }
  static void fetchAdd(uint64_t *p, uint64_t value, int) { *p += value; }
  static void compareExchange(uint64_t *p, uint64_t &old, uint64_t value, int) {
    if (*p == old) *p = value;
  }
};
}
struct flagcxDevNet {
  struct Context { bool useGda = true; };
  flagcxDevNet(flagcxDevComm, int context) { assert(context == 0); }
  bool isValid() const { return true; }
  Context context() const { return {}; }
  uint64_t readSignal(int slot) {
    assert(slot == 0 && barriers == 0); baselineRead = true;
    return signalValue;
  }
  void put(flagcxTeam, int peer, flagcxDevMem, size_t offset,
           flagcxDevMem, size_t, size_t bytes, flagcxDevNet_SignalInc action,
           flagcxDevNet_None, flagcxCoopThread) {
    assert(barriers == 1 && action.signal == 0);
    assert(peer > 0 && peer < ranks);
    if (!corrupt) fillPeer(peer, offset, bytes);
    ++signalValue;
  }
  void waitSignal(flagcxCoopBlock, int slot, uint64_t target) {
    assert(slot == 0 && target == expectedTarget && signalValue == target);
    afterSignal = true;
  }
  void flush(flagcxCoopBlock) {
    assert(afterSignal && cachedChecks == peerBytes * size_t(ranks));
    flushed = true;
    for (int peer = 1; peer != ranks; ++peer) fillPeer(peer, 0, peerBytes);
  }
};
template<class Team, class Coop> struct flagcxDevBarrier {
  flagcxDevBarrier(Coop, Team, flagcxDevNet &, int channel) { assert(channel == 0); }
  void sync(int, flagcxDevNetFenceLevel) {
    assert(baselineRead);
    if (barriers == 1) assert(flushed);
    ++barriers;
  }
};
""" + result_type + "\n" + kernel + r"""
int main() {
  for (int count : {5, 7, 16})
    for (int peers : {2, 4})
      for (size_t chunk : {size_t(8), size_t(12), size_t(64)})
        for (bool stale : {false, true}) {
          ranks = peers; peerBytes = size_t(count) * sizeof(float);
          corrupt = stale; barriers = 0; cachedChecks = 0;
          baselineRead = afterSignal = flushed = false;
          signalValue = 100;
          expectedTarget = signalValue + ((peerBytes - 1) / chunk + 1) * (ranks - 1);
          std::vector<float> send(size_t(count * ranks));
          std::vector<float> recv(size_t(count * ranks), 0);
          for (int peer = 0; peer < ranks; ++peer)
            for (int i = 0; i < count; ++i) send[size_t(peer * count + i)] = float(peer * 100 + i);
          receive = reinterpret_cast<uint8_t *>(recv.data());
          flagcxNetGdaVisibilityResult result{0, 0, 0, UINT64_MAX};
          uint32_t error = 0;
          flagcxInterGdaAlltoAllKernel(
              {reinterpret_cast<uint8_t *>(send.data())}, {receive},
              peerBytes, chunk, {}, &error, &result);
          assert(barriers == 2 && flushed);
          assert(result.checkedBytes == size_t(ranks) * peerBytes);
          assert((result.mismatchCount > 0) == stale);
          assert((result.firstMismatchOffset != UINT64_MAX) == stale);
        }
}
"""
        with tempfile.TemporaryDirectory() as directory:
            cpp, binary = Path(directory) / "model.cpp", Path(directory) / "model"
            cpp.write_text(harness)
            result = subprocess.run(
                [CXX, "-std=c++11", "-Wall", "-Wextra", "-Werror",
                 "-fsanitize=address,undefined", str(cpp), "-o", str(binary)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
