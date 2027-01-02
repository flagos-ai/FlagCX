"""Exercise real Device IR Make rules with configuration-marked tool substitutes."""
import ast
import contextlib
import csv
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import zipfile

if __package__:
    from .device_build_matrix import NATIVE, SPECS
else:
    from device_build_matrix import NATIVE, SPECS

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "tools/device_ir_build_state.py"
RETIRED_BARRIERS = ("flagcxInterBarrierArriveS", "flagcxInterBarrierWaitS",
                    "flagcxWorldBarrierArriveS", "flagcxWorldBarrierWaitS",
                    "flagcxDevIntraBarrierArrive", "flagcxDevIntraBarrierWait")
TOOL = r'''#!/usr/bin/env python3
import json, os, subprocess, sys
from pathlib import Path
a = sys.argv[1:]
if '--version' in a:
    print('fixture version 1'); sys.exit(0)
if '-print-resource-dir' in a:
    print('/fixture/resource'); sys.exit(0)
if Path(sys.argv[0]).name == 'nm':
    sys.exit(0)
compile_step = any('flagcx_device_wrapper_impl.h' in v for v in a) or (
    os.environ['TEST_PLATFORM'] == 'ppu' and '-keep-dir' in a)
verify = '--passes=verify' in a
optimize = any(v.startswith('--passes=') for v in a) and not verify
kind = 'compile' if compile_step else 'verify' if verify else 'opt' if optimize else 'convert'
with open(os.environ['CALL_LOG'], 'a') as f:
    f.write(json.dumps({'kind': kind, 'args': a}) + '\n')
failure = os.environ.get('FAIL_TOOL')
dependency_cpp = os.environ.get('DU_DEPENDENCY_CXX') if os.environ['TEST_PLATFORM'] == 'du' else ''
if compile_step:
    arch = next((v.split('=',1)[1] for v in a if v.startswith(('--cuda-gpu-arch=', '--offload-arch=', '--ppu-arch=', '-offload-arch=', '--xpu-arch=', '--npu-soc='))), None)
    if '-arch' in a:
        arch = a[a.index('-arch') + 1]
    if os.environ['TEST_PLATFORM'] == 'ppu':
        target = next(v.split('=', 1)[1] for v in a if v.startswith('-arch='))
        arch = {'ppu_10': 'ppu001', 'ppu_15': 'ppu0015'}[target]
    metadata = {'arch': arch, 'args': a}
    platform = os.environ['TEST_PLATFORM']
    if dependency_cpp:
        # Exercise the real project's include graph with vendor header shims.
        # The IR below is still a fixture, not a DTK compilation result.
        includes = [v for v in a if v.startswith(('-I', '-D'))]
        depflags = []
        for flag in ('-MF', '-MT'):
            if flag in a:
                value = a[a.index(flag) + 1]
                if flag == '-MF':
                    Path(value).parent.mkdir(parents=True, exist_ok=True)
                depflags += [flag, value]
        source = next(v for v in a if 'flagcx_device_wrapper_impl.h' in v)
        subprocess.run([dependency_cpp, '-E', '-x', 'c++', '-std=c++17',
                        '-DFLAGCX_DEVICE_COMPILE=1', *includes, '-MMD', '-MP', *depflags,
                        '-include', os.environ['EXTRA_HEADER'], source, '-o', os.devnull], check=True)
    triple = {'nvidia':'nvptx64-nvidia-cuda', 'du':'amdgcn-amd-amdhsa',
              'musa':'mtgpu-mt-musa', 'ppu':'alippu', 'metax':'maca',
              'ascend':'aarch64-unknown-linux-gnu', 'kunlunxin':'xpu-xpu3-baidu-none-gnu',
              'iluvatar':'ivcore', 'enflame':'gcu-enflame-tops'}[platform]
    symbols = Path(os.environ['PUBLIC_SYMBOLS']).read_text().splitlines()
    if platform == 'kunlunxin':
        symbols += Path(os.environ['KLX_SPECIAL_SYMBOLS']).read_text().splitlines()
    def module(core=''):
        if core == 'vec':
            core = 'vector'
        suffix = '.' + core if core else ''
        text = '; metadata=' + json.dumps(metadata) + '\n'
        text += 'target triple = "' + triple + '"\n'
        if platform == 'ppu':
            text += 'attributes #0 = { "target-cpu"="' + arch + '" }\n'
        if failure == 'retired' + suffix:
            for name in os.environ['RETIRED_EXPORTS'].split():
                text += 'define void @' + name + suffix + '() {}\n'
        for symbol in symbols:
            if symbol and not symbol.startswith('#'):
                result = 'void'
                parameters = 'ptr addrspace(1) %p, i64 %n, i32 %i'
                if symbol in ('flagcxDevBarrierArrive', 'flagcxDevBarrierWait', 'flagcxDevBarrierSync'):
                    pointer = 'ptr addrspace(1)' if platform in ('iluvatar', 'kunlunxin') else 'ptr'
                    parameters = pointer + ' %p, i32 %team, i32 %index, i32 %ctx, i32 %coop, i32 %order, i32 %scope'
                if platform == 'kunlunxin':
                    if symbol in ('flagcxGetIntraPointerC', 'flagcxGetIntraPointerWithAccessC'):
                        result = 'ptr addrspace(1)'
                    if symbol == 'flagcxGetIntraPointerWithAccessC':
                        parameters += ', i32 %access'
                    if symbol == 'flagcxDevInit':
                        parameters = 'ptr addrspace(1) %p, ptr %localBuf'
                if os.environ.get('FIXTURE_TYPED_POINTERS'):
                    parameters = parameters.replace('ptr addrspace(1)', 'i8 addrspace(1)*')
                    parameters = parameters.replace('ptr', 'i8*')
                text += 'define ' + result + ' @' + symbol + suffix + '(' + parameters + ') {}\n'
        if core:
            text += '; __init_kfc_workspace_addr.' + core + '\n'
        return text
    if platform == 'ppu':
        outputs = [(Path(a[a.index('-keep-dir')+1]) / ('device-opt-' + arch + '.bc'), '')]
    elif '-o' in a:
        outputs = [(Path(a[a.index('-o')+1]), '')]
    elif platform == 'musa':
        outputs = [(Path('flagcx_device_wrapper_impl-musa-mtgpu-mt-musa-' + arch + '.bc'), '')]
    else:
        outputs = [(Path('wrapper-' + c + '.bc'), c) for c in ('vec','cube')]
    for out, core in outputs:
        if failure == 'cube' and core == 'cube':
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(module(core))
    if '-MF' in a and not dependency_cpp:
        dep = Path(a[a.index('-MF')+1])
        dep.parent.mkdir(parents=True, exist_ok=True)
        dep.write_text(a[a.index('-MT')+1] + ': ' + os.environ['EXTRA_HEADER'] + '\n')
elif '-o' in a:
    out = Path(a[a.index('-o')+1])
    source = next(Path(v) for v in a if not v.startswith('-') and Path(v).is_file())
    out.parent.mkdir(parents=True, exist_ok=True)
    exports = next((v.split('=', 1)[1] for v in a if v.startswith('-internalize-public-api-file=')), None)
    if optimize and os.environ['TEST_PLATFORM'] == 'kunlunxin' and exports:
        # The fixture definitions have no callers. globaldce removes every
        # function internalized by the actual list passed to the optimizer.
        public = set(Path(exports).read_text().splitlines())
        out.write_text(''.join(line for line in source.read_text().splitlines(True)
                               if not line.startswith('define ') or
                               line.split('@', 1)[1].split('(', 1)[0] in public))
    else:
        out.write_bytes(source.read_bytes())
if failure == kind:
    sys.exit(9)
'''


class DeviceIrCacheTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name).resolve()
        self.tool = self.directory / "tool"
        self.tool.write_text(TOOL)
        self.tool.chmod(0o755)
        self.nm = self.directory / "nm"
        self.nm.symlink_to(self.tool)
        self.log = self.directory / "calls"
        self.header = self.directory / "header.h"
        self.header.write_text("// original\n")
        self.build = self.directory / "build"
        self.build.mkdir()
        (self.build / ".build-config").write_text("fixture native configuration\n")

    def calls(self, kind=None):
        rows = [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        return [row for row in rows if kind is None or row["kind"] == kind]

    def make(self, platform, overrides=None, *, target="llvm_ir", failure="", check=True,
             newer=None, env_extra=None):
        compiler, archvar, arch, _ = SPECS[platform]
        values = {"BUILDDIR": str(self.build), compiler: str(self.tool),
                  archvar: arch, "OPT": str(self.tool), "LLVM_AS": str(self.tool),
                  "LLVM_DIS": str(self.tool), "LLVM_NM": str(self.nm),
                  "CUDA_MAJOR": "12", "DEVICE_HOME": str(self.directory / "sdk"),
                  "CCL_HOME": str(self.directory / "ccl"),
                  "MUSA_HOST_CXX_INCLUDES": "", "MUSA_CXX_WRAPPER_DIR": "/fixture/wrappers",
                  "IR_NATIVE_CONFIG": str(self.build / ".build-config")}
        values.update(overrides or {})
        flags = values.get("ADAPTOR_FLAG", "")
        if "FLAGCX_COMM_TRAITS_SHMEM" in flags or platform == "kunlunxin":
            values["DEVICE_API_BACKEND"] = "shmem"
        elif "FLAGCX_COMM_TRAITS_CCL" in flags or platform == "enflame":
            values["DEVICE_API_BACKEND"] = "ccl"
        if "FLAGCX_USE_XPU_NETIO" in flags:
            values["USE_XPUNETIO"] = "1"
        result = subprocess.run(
            ["make", "--no-print-directory", "-j4", "-C", str(ROOT / "bindings/ir" / platform),
             target] + (["-W", str(newer)] if newer else []) +
            [f"{k}={v}" for k, v in values.items()],
            env={**os.environ, "TEST_PLATFORM": platform, "CALL_LOG": str(self.log),
                 "PUBLIC_SYMBOLS": str(ROOT / "bindings/ir/public_symbols.txt"),
                 "KLX_SPECIAL_SYMBOLS": str(ROOT / "bindings/ir/kunlunxin/special_symbols.txt"),
                 "FAIL_TOOL": failure, "EXTRA_HEADER": str(self.header), **(env_extra or {})},
            capture_output=True, text=True,
        )
        if check:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def manifest(self):
        return self.build / "lib/.flagcx_device_build"

    def metadata(self):
        first = (self.build / "lib/libflagcx_device.bc").read_text().splitlines()[0]
        return json.loads(first[len("; metadata="):])

    def verify(self, platform, arch, check=True):
        result = subprocess.run([sys.executable, str(STATE), "verify", "--build-dir", str(self.build),
                                 "--platform", platform, "--arch", arch], capture_output=True, text=True)
        if check:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)

    def test_all_platforms_reuse_same_configuration_and_track_changes(self):
        for platform, (compiler, archvar, arch, other) in SPECS.items():
            with self.subTest(platform=platform):
                before = len(self.calls("compile"))
                self.make(platform)
                self.assertEqual(len(self.calls("compile")), before + 1)
                self.verify(platform, arch)
                conversions = len(self.calls("convert"))
                self.make(platform)
                self.assertEqual(len(self.calls("compile")), before + 1)
                # Parallel symbol and ABI checks share one fresh disassembly per image.
                images = [".vec", ".cube"] if platform == "ascend" else [""]
                reads = self.calls("convert")[conversions:]
                self.assertEqual(len(reads), len(images))
                for image in images:
                    bc = self.build / "lib" / ("libflagcx_device" + image + ".bc")
                    self.assertTrue(any(str(bc) in call["args"] for call in reads))
                if other:
                    self.make(platform, {archvar: other})
                    self.assertEqual(self.metadata()["arch"], other)
                    self.make(platform)
                    self.assertEqual(self.metadata()["arch"], arch)
                for changes in ({"ADAPTOR_FLAG": "-DFIXTURE_OTHER_BACKEND"},
                                {"DEVICE_HOME": str(self.directory / "sdk-other")},
                                {"DEVICE_IR_SDK_REVISION": "2"},
                                {"OPT_PASSES": "--passes=inline"}):
                    count = len(self.calls("compile"))
                    self.make(platform, changes)
                    self.assertEqual(len(self.calls("compile")), count + 1)
                    self.make(platform)
                other_tool = self.directory / "other-tool"
                other_tool.write_bytes(self.tool.read_bytes())
                other_tool.chmod(0o755)
                for changes in ({compiler: str(other_tool)}, {"OPT": str(other_tool)}):
                    count = len(self.calls("compile"))
                    self.make(platform, changes)
                    self.assertEqual(len(self.calls("compile")), count + 1)
                    self.make(platform)
                count = len(self.calls("compile"))
                (self.build / "lib/libflagcx_device.bc").unlink()
                self.make(platform)
                self.assertEqual(len(self.calls("compile")), count)
                self.verify(platform, arch)

    def test_deprecated_backend_alias_reuses_canonical_ir(self):
        self.make("nvidia", {"USE_SHMEM": "1"})
        self.assertIn("-DFLAGCX_COMM_TRAITS_SHMEM", self.metadata()["args"])
        self.make("nvidia", {"DEVICE_API_BACKEND": "shmem"})
        self.assertEqual(len(self.calls("compile")), 1)
        self.make("nvidia", {"USE_SHMEM": "0"})
        self.assertEqual(len(self.calls("compile")), 2)
        self.assertIn("-DFLAGCX_COMM_TRAITS_DEFAULT", self.metadata()["args"])

    def test_sdk_version_symlink_and_tool_replacement(self):
        sdk_a, sdk_b = self.directory / "sdk-a", self.directory / "sdk-b"
        sdk_a.mkdir()
        sdk_b.mkdir()
        link = self.directory / "sdk"
        link.symlink_to(sdk_a)
        self.make("metax")
        (sdk_a / "version.info").write_text("2\n")
        self.make("metax")
        link.unlink()
        link.symlink_to(sdk_b)
        self.make("metax")
        self.tool.write_text(TOOL + "\n# replaced in place\n")
        self.make("metax")
        self.assertEqual(len(self.calls("compile")), 4)

    def test_configuration_failure_revokes_previous_success(self):
        self.make("metax")
        # Simulate a toolchain identity changing between parse and configure.
        rejected = self.make("metax", {"IR_CONFIG_SIGNATURE": "stale-signature"}, check=False)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertFalse(self.manifest().exists())
        count = len(self.calls("compile"))
        self.make("metax")
        self.assertEqual(len(self.calls("compile")), count + 1)
        self.verify("metax", "xcore1000")
        self.make("metax")
        self.assertEqual(len(self.calls("compile")), count + 1)

    def test_source_path_and_compile_arguments_change(self):
        self.make("metax", {"BITCODE_CXX_STD": "gnu++17"})
        source = self.directory / "flagcx_device_wrapper_impl.h"
        source.write_text("// substitute source\n")
        os.utime(source, (1, 1))
        options = {"LLVM_SRC": str(source), "BITCODE_CXX_STD": "gnu++17"}
        self.make("metax", options)
        self.assertIn(str(source), self.metadata()["args"])
        self.assertEqual(len(self.calls("compile")), 2)
        self.make("metax", options)
        self.assertEqual(len(self.calls("compile")), 2)
        options["BITCODE_CXX_STD"] = "c++17"
        self.make("metax", options)
        self.assertIn("-std=c++17", self.metadata()["args"])
        self.assertEqual(len(self.calls("compile")), 3)
        options["DEVICE_IR_SDK_REVISION"] = "release's revision"
        self.make("metax", options)
        self.assertEqual(len(self.calls("compile")), 4)
        self.make("metax", options)
        self.assertEqual(len(self.calls("compile")), 4)
        self.verify("metax", "xcore1000")

    def test_project_dependency_and_failed_pipeline_retry(self):
        self.make("metax")
        self.header.write_text("// modified dependency\n")
        # -W exercises the generated dependency graph without relying on
        # sub-second filesystem timestamps (not supported by older Make).
        self.make("metax", newer=self.header)
        self.assertEqual(len(self.calls("compile")), 2)

    def test_platform_pipeline_failure_retry(self):
        for platform, (_, _, arch, _) in SPECS.items():
            # CCE publishes the pair of compiler outputs directly. XPU uses
            # opt for disassembly without a separate verify pass.
            stages = ["compile", "convert"]
            if platform != "ascend":
                stages.append("opt")
            if platform not in ("ascend", "kunlunxin"):
                stages.append("verify")
            self.make(platform)
            for stage in stages:
                with self.subTest(platform=platform, stage=stage):
                    changes = {"DEVICE_IR_SDK_REVISION": "fail-" + stage}
                    before = len(self.calls(stage))
                    result = self.make(platform, changes, failure=stage, check=False)
                    self.assertGreater(len(self.calls(stage)), before, result.stderr)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(self.manifest().exists())
                    count = len(self.calls("compile"))
                    self.make(platform, changes)
                    self.assertEqual(len(self.calls("compile")), count + 1)
                    self.verify(platform, arch)

    @unittest.skipUnless(shutil.which("c++"), "C++ compiler required")
    def test_ir_v2_barrier_consumer(self):
        self.make("nvidia", target="headers")
        self.check_ir_v2_barrier_consumer()

    def check_ir_v2_barrier_consumer(self, include=None):
        # Supply only the host platform stub in place of a vendor SDK.
        # All IR declarations must resolve from the exported include tree.
        shutil.copy(ROOT / "flagcx/adaptor/include/device_api/default_platform_traits.h",
                    self.directory)
        include = include or self.build / "include"
        probe = ROOT / "test/unittest/device_api/ir_v2_consumer.cpp"
        source = self.directory / "barrier-consumer.cpp"
        source.write_text(probe.read_text() + '''
#include <type_traits>
// These declarations must not collide with retired C entry points.
constexpr int flagcxDevIntraBarrierArrive = 0, flagcxDevIntraBarrierWait = 0;
constexpr int flagcxInterBarrierArriveS = 0, flagcxInterBarrierWaitS = 0;
constexpr int flagcxWorldBarrierArriveS = 0, flagcxWorldBarrierWaitS = 0;
static_assert(FLAGCX_DEVICE_IR_ABI_VERSION == 2, "expected Device IR ABI v2");
using Split = void (*)(const void *, flagcxDevTeamKind_t, uint32_t, flagcxDevContext_t,
                       flagcxDevCoopKind_t, flagcxDevMemoryOrder_t, flagcxDevMemoryScope_t);
static_assert(std::is_same<decltype(&flagcxDevBarrierArrive), Split>::value, "arrive");
static_assert(std::is_same<decltype(&flagcxDevBarrierWait), Split>::value, "wait");
''')
        result = subprocess.run(
            ["c++", "-std=c++17", "-fsyntax-only", "-DFLAGCX_DEVICE_COMPILE=1",
             "-D__clang_llvm_bitcode_lib__", "-DFLAGCX_COMM_TRAITS_DEFAULT",
             "-I" + str(include), "-I" + str(self.directory), str(source)],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        exports = (ROOT / "bindings/ir/public_symbols.txt").read_text().splitlines()
        for name in ("flagcxDevBarrierArrive", "flagcxDevBarrierWait",
                     "flagcxDevBarrierSync"):
            self.assertIn(name, exports)

    @unittest.skipUnless(shutil.which("c++"), "C++ compiler required")
    def test_republish_repairs_stale_abi_headers(self):
        self.make("nvidia")
        include = self.build / "include"
        fixtures = [
            (ROOT / "bindings/ir/flagcx_device_unified_ir.h",
             "flagcxDevBarrier", "flagcxDevIntraBarrier"),
            (ROOT / "bindings/ir/flagcx_device_scalar_ir.h",
             "flagcxIntraBarrier", "flagcxWorldBarrier"),
            (ROOT / "flagcx/adaptor/include/device_api/flagcx_device_enums.h",
             "FLAGCX_DEVICE_IR_ABI_VERSION 2", "FLAGCX_DEVICE_IR_ABI_VERSION 1"),
        ]
        for delta, stale in [(0, [f]) for f in fixtures] + [
                (0, fixtures), (5, fixtures), (-5, fixtures)]:
            with self.subTest(delta=delta, headers=[f[0].name for f in stale]):
                for source, current, retired in stale:
                    exported = include / source.name
                    content = source.read_text()
                    self.assertIn(current, content)
                    exported.write_text(content.replace(current, retired))
                    stamp = source.stat().st_mtime_ns + delta * 10**9
                    os.utime(exported, ns=(stamp, stamp))
                self.make("nvidia")
                # Check this exact publication before any standalone headers build.
                self.verify("nvidia", "sm_80")
                for source, _, _ in fixtures:
                    self.assertEqual((include / source.name).read_bytes(), source.read_bytes())
                self.check_ir_v2_barrier_consumer()

    def test_export_repair_reuses_cached_images(self):
        source = ROOT / "bindings/ir/flagcx_device_unified_ir.h"
        exported = self.build / "include" / source.name
        for platform, (_, _, arch, _) in SPECS.items():
            with self.subTest(platform=platform):
                self.make(platform)
                count = len(self.calls("compile"))
                images = {p: p.stat().st_mtime_ns for p in (self.build / "lib").glob("*.bc")}
                stamp = exported.stat().st_mtime_ns
                self.make(platform)
                self.assertEqual(exported.stat().st_mtime_ns, stamp)
                exported.write_text("stale\n")
                self.make(platform)
                self.assertEqual(exported.read_bytes(), source.read_bytes())
                self.verify(platform, arch)
                self.assertEqual(len(self.calls("compile")), count)
                for path, stamp in images.items():
                    self.assertEqual(path.stat().st_mtime_ns, stamp)

    def test_parallel_header_failure_invalidates_publication(self):
        self.make("nvidia")
        source = ROOT / "bindings/ir/flagcx_device_scalar_ir.h"
        exported = self.build / "include" / source.name
        listing = exported.parent / ".flagcx_device_headers"
        for command, target in (("cmp", exported), ("cp", exported),
                                ("mv", exported), ("mv", listing)):
            with self.subTest(command=command, target=target.name):
                self.verify("nvidia", "sm_80")
                exported.write_text("stale\n")
                previous = target.read_bytes()
                shim = self.directory / command
                shim.write_text(f'''#!/bin/sh
case "$*" in
    *{target.name}*)
        test ! -e "{self.manifest()}" || exit 3
        echo "injected {command} failure" >&2
        exit 2;;
esac
exec "{shutil.which(command)}" "$@"
''')
                shim.chmod(0o755)
                result = self.make("nvidia", check=False, env_extra={
                    "PATH": f"{self.directory}:{os.environ['PATH']}"})
                shim.unlink()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"injected {command} failure", result.stderr)
                self.assertFalse(self.manifest().exists())
                self.assertFalse(self.manifest().with_suffix(".json").exists())
                self.assertEqual(target.read_bytes(), previous)
                self.assertFalse(list(exported.parent.rglob(".device-ir.*")))
                self.make("nvidia")
                self.verify("nvidia", "sm_80")
                self.assertEqual(exported.read_bytes(), source.read_bytes())

    @unittest.skipUnless(shutil.which("clang++"), "Clang address spaces required")
    def test_kunlunxin_intra_barrier_consumer(self):
        # Compile the bitcode-only wrapper branch and link a separate consumer.
        # The fixture suppresses CommTraits to avoid XTDK dependencies. Keep
        # the wrapper's real order checks, including their dependency on Sync.
        traits = (ROOT / "flagcx/adaptor/include/device_api/comm_traits.h").read_text()
        validators = []
        for check in ("flagcxBarrierCheck", "flagcxValidBarrierSyncOrder",
                      "flagcxValidBarrierArriveOrder", "flagcxValidBarrierWaitOrder"):
            name = traits.index(check + "(")
            start = traits.rindex("static ", 0, name)
            validators.append(traits[start:traits.index("\n}", name) + 2])
        provider = self.directory / "provider.cpp"
        provider.write_text('''
#include <cstddef>
#include "flagcx_device_unified_ir.h"
#define FLAGCX_DEVICE_WRAPPER_H_
#define FLAGCX_KUNLUNXIN_IR_VIEWS_H_
''' + "\n".join(validators) + '''
void flagcxRejectDeviceOperation() { __builtin_trap(); }
using KlxCommPtr = const void FLAGCX_IR_GLOBAL_PTR *;
using KlxMemPtr = KlxCommPtr;
using flagcxCoopAny = flagcxCoopKind_t;
flagcxCoopAny klxMakeCoopFromKind(flagcxCoopKind_t kind) { return kind; }
extern int phase;
extern int FLAGCX_IR_GLOBAL_PTR token;
struct KlxCommView {
  KlxCommPtr p;
  int intraRank() const { return 0; }
  int intraSize() const { return 1; }
  KlxCommView barrier(flagcxCoopAny coop, unsigned index) const {
    if (coop != FLAGCX_COOP_BLOCK || index != 3) phase = -1;
    return *this;
  }
  void arrive(int order) const {
    phase = p == &token && order == FLAGCX_MEMORY_ORDER_RELEASE && phase == 0 ? 1 : -1;
  }
  void wait(int order) const {
    phase = p == &token && order == FLAGCX_MEMORY_ORDER_ACQUIRE && phase == 1 ? 2 : -1;
  }
  void sync(int) const { phase = -1; }
};
struct KlxMemView {
  KlxMemPtr p;
  void FLAGCX_IR_GLOBAL_RETURN_PTR *intraPointer(int64_t, int) const { return nullptr; }
};
#include "flagcx_device_wrapper_impl.h"
''')
        consumer = self.directory / "consumer.cpp"
        consumer.write_text('''
#include <cstddef>
#include "flagcx_device_unified_ir.h"
int phase;
int FLAGCX_IR_GLOBAL_PTR token;
int main() {
  flagcxDevBarrierArrive(&token, FLAGCX_TEAM_INTRA, 3, 1, FLAGCX_COOP_BLOCK,
                              FLAGCX_MEMORY_ORDER_RELEASE, FLAGCX_MEMORY_SCOPE_SYSTEM);
  if (phase != 1) return 1;
  flagcxDevBarrierWait(&token, FLAGCX_TEAM_INTRA, 3, 1, FLAGCX_COOP_BLOCK,
                            FLAGCX_MEMORY_ORDER_ACQUIRE, FLAGCX_MEMORY_SCOPE_SYSTEM);
  return phase == 2 ? 0 : 2;
}
''')
        binary = self.directory / "consumer"
        result = subprocess.run(
            ["clang++", "-std=c++17", "-O1", "-DUSE_KUNLUNXIN_ADAPTOR",
             "-D__clang_llvm_bitcode_lib__", "-DFLAGCX_COMM_TRAITS_SHMEM",
             "-DFLAGCX_COMM_TRAITS_H_", "-I" + str(ROOT / "bindings/ir"),
             "-I" + str(ROOT / "flagcx/adaptor/include"),
             "-I" + str(ROOT / "flagcx/adaptor/include/device_api"),
             str(provider), str(consumer), "-o", str(binary)],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        subprocess.run([str(binary)], check=True, timeout=10)

    def test_kunlunxin_repairs_cached_symbol_list(self):
        shared = self.directory / "shared.txt"
        special = self.directory / "special.txt"
        shutil.copyfile(ROOT / "bindings/ir/public_symbols.txt", shared)
        shutil.copyfile(ROOT / "bindings/ir/kunlunxin/special_symbols.txt", special)
        settings = {"SHARED_SYMBOLS_FILE": shared, "SPECIAL_SYMBOLS_FILE": special}
        self.make("kunlunxin", settings)
        obj = self.build / "obj/llvm_ir"
        merged = obj / "public_symbols.txt"
        final = self.build / "lib/libflagcx_device.bc"
        old = merged.read_text().replace("flagcxDevBarrier", "flagcxDevIntraBarrier")
        stamp = max(shared.stat().st_mtime_ns, special.stat().st_mtime_ns)
        for case in ("equal", "newer", "retry", "truncated", "missing", "shared", "special"):
            with self.subTest(case=case):
                if case in ("shared", "special"):
                    source = shared if case == "shared" else special
                    source.write_text(source.read_text() + "extra_" + case + "\n")
                    os.utime(source, ns=(stamp, stamp))
                elif case == "missing":
                    merged.unlink()
                else:
                    merged.write_text(old if case != "truncated" else "flagcxDevInit\n")
                    when = stamp if case == "equal" else stamp + 5 * 10**9
                    os.utime(merged, ns=(when, when))
                if case == "retry":
                    self.manifest().unlink()
                # A freshly repaired list may be older than all cached outputs.
                future = stamp + 3600 * 10**9
                for path in (obj / "libflagcx_device.bc.optimized", obj / "libflagcx_device.ll"):
                    os.utime(path, ns=(future, future))
                final.write_text("stale image\n")
                os.utime(final, ns=(future, future))
                compiles, opts = len(self.calls("compile")), len(self.calls("opt"))
                self.make("kunlunxin", settings)
                self.assertEqual(merged.read_bytes(), shared.read_bytes() + special.read_bytes())
                for name in ("flagcxDevBarrierArrive", "flagcxDevBarrierWait", "flagcxDevInit"):
                    self.assertIn("@" + name + "(", final.read_text())
                self.verify("kunlunxin", "xpu3")
                mtime = merged.stat().st_mtime_ns
                self.make("kunlunxin", settings)
                self.assertEqual(merged.stat().st_mtime_ns, mtime)
                self.assertEqual(len(self.calls("compile")), compiles + int(case == "retry"))
                self.assertEqual(len(self.calls("opt")), opts + 1)

    def test_kunlunxin_symbol_replacement_failure(self):
        self.make("kunlunxin")
        merged = self.build / "obj/llvm_ir/public_symbols.txt"
        merged.write_text("old\n")
        shim = self.directory / "mv"
        shim.write_text(f'''#!/bin/sh
case "$*" in
    *"{merged}") test ! -e "{self.manifest()}" || exit 3
                  echo "symbol replacement failed" >&2
                  exit 2;;
esac
exec "{shutil.which('mv')}" "$@"
''')
        shim.chmod(0o755)
        result = self.make("kunlunxin", check=False,
                           env_extra={"PATH": f"{self.directory}:{os.environ['PATH']}"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("symbol replacement failed", result.stderr)
        self.assertEqual(merged.read_text(), "old\n")
        self.assertFalse(self.manifest().exists())
        self.assertFalse(list(merged.parent.glob(".device-ir.*")))
        self.make("kunlunxin")
        self.verify("kunlunxin", "xpu3")

        # A failed cat of the second source must not match a truncated cache.
        merged.write_bytes((ROOT / "bindings/ir/public_symbols.txt").read_bytes())
        result = self.make("kunlunxin", {"SPECIAL_SYMBOLS_FILE": self.directory / "absent"},
                           check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Cannot refresh KunlunXin exports", result.stderr)
        self.assertFalse(self.manifest().exists())
        self.make("kunlunxin")
        self.verify("kunlunxin", "xpu3")

    def test_kunlunxin_requires_intra_barrier_exports(self):
        platform = "kunlunxin"
        self.make(platform)
        bc = self.build / "lib/libflagcx_device.bc"
        original = bc.read_text()
        for symbol in ("flagcxDevBarrierArrive", "flagcxDevBarrierWait"):
            for fault in ("missing", "internal", "wrong_address_space"):
                with self.subTest(symbol=symbol, fault=fault):
                    signature = "@" + symbol + "(ptr addrspace(1)"
                    self.assertIn(signature, original)
                    if fault == "missing":
                        changed = original.replace(signature, "@removed(ptr addrspace(1)")
                        error = "Missing public Device IR symbol"
                    elif fault == "internal":
                        changed = original.replace("define void " + signature,
                                                   "define internal void " + signature)
                        error = "Public Device IR symbol not exported"
                    else:
                        changed = original.replace(signature, "@" + symbol + "(ptr")
                        error = "Missing AS1 descriptor parameter"
                    bc.write_text(changed)
                    result = self.make(platform, check=False)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(f"{error}: {symbol}", result.stdout)
                    self.assertFalse(self.manifest().exists())
                    self.make(platform)
                    self.verify(platform, SPECS[platform][2])

    def test_cached_barrier_abi(self):
        # The direct AWK tests below cover signature combinations. Here inject
        # one bad definition per independently published image, preserving mtime.
        faults = (
            # platform, image, operation, original fragment, replacement, diagnostic
            ("nvidia", "", "Wait", "i32 %index", "i32 signext %index", "incompatible attribute signext"),
            ("du", "", "Arrive", "i32 %index", "i32 (i8*, i32)* %index", "Parameter 3: expected i32"),
            ("iluvatar", "", "Wait", "ptr addrspace(1)", "ptr addrspace(3)", "Parameter 1:"),
            ("musa", "", "Arrive", "void @", "hidden fastcc void @", "expected ccc, got fastcc"),
            ("ppu", "", "Wait", " %p", " preallocated(i8) %p", "incompatible attribute preallocated"),
            ("metax", "", "Arrive", "%scope)", "%scope, i32 %extra)", "Invalid Device IR ABI"),
            ("kunlunxin", "", "Arrive", "ptr addrspace(1) %p", "i8 addrspace(1)* swifterror %p",
             "incompatible attribute swifterror"),
            ("ascend", ".vec", "Wait", " %p", " swiftasync %p", "incompatible attribute swiftasync"),
            ("ascend", ".cube", "Arrive", " %p", " swiftself %p", "incompatible attribute swiftself"),
            ("enflame", "", "Wait", ") {", ") addrspace(1) {", "expected addrspace(0), got addrspace(1)"),
        )
        self.assertEqual({row[0] for row in faults}, set(SPECS))
        for platform, image, op, old, new, diagnostic in faults:
            with self.subTest(platform=platform, image=image, op=op):
                env = {"FIXTURE_TYPED_POINTERS": "1"} if platform == "du" else {}
                self.make(platform, env_extra=env)
                bc = self.build / "lib" / ("libflagcx_device" + image + ".bc")
                stamp = bc.stat().st_mtime_ns
                module = bc.read_text()
                suffix = ".vector" if image == ".vec" else image
                name = "flagcxDevBarrier" + op + suffix
                line = next(line for line in module.splitlines()
                            if line.startswith(f"define void @{name}("))
                self.assertEqual(line.count(old), 1)
                invalid = line.replace(old, new)
                bc.write_text(module.replace(line, invalid))
                os.utime(bc, ns=(stamp, stamp))
                result = self.make(platform, check=False, env_extra=env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(f"[{platform}] {bc.name}: Invalid Device IR", result.stdout)
                self.assertIn(diagnostic, result.stdout)
                self.assertIn(invalid, result.stdout)
                self.assertFalse(self.manifest().exists())
                self.make(platform, env_extra=env)
                self.verify(platform, SPECS[platform][2])

    def check_barrier_definition(self, platform, name, line, valid):
        symbols = self.directory / "symbols"
        symbols.write_text(name + "\n")
        result = subprocess.run(
            ["awk", "-v", "platform=" + platform, "-f",
             ROOT / "bindings/ir/check_public_symbols.awk", symbols, "-"],
            input=line + "\n", text=True, capture_output=True)
        self.assertEqual(result.returncode == 0, valid, result.stdout + result.stderr)
        return result.stdout

    def test_barrier_calling_convention_prefixes(self):
        good = ("", "ccc", "cc 0", "cc0", "hidden", "dso_local hidden ccc",
                "weak_odr dso_local protected", "linkonce_odr hidden cc 0")
        bad = ("fastcc", "coldcc", "hidden fastcc", "dso_local cc 8",
               "cc123", "cc 123", "ptx_kernel", "unknown_cc")
        for op in ("Arrive", "Wait"):
            name = "flagcxDevBarrier" + op
            for prefix in good + bad:
                with self.subTest(prefix=prefix):
                    line = f"define {prefix} void @{name}(ptr, i32, i32, i32, i32, i32, i32) {{ ret void }}"
                    output = self.check_barrier_definition("nvidia", name, line, prefix in good)
                    if prefix in bad:
                        self.assertIn("Invalid Device IR calling convention", output)

    def test_barrier_function_address_space(self):
        for op in ("Arrive", "Wait"):
            name = "flagcxDevBarrier" + op
            for platform, pointer in (("nvidia", "ptr"), ("du", "i8*"),
                                      ("iluvatar", "ptr addrspace(1)"),
                                      ("kunlunxin", "i8 addrspace(1)*")):
                head = f"define void @{name}({pointer}, i32, i32, i32, i32, i32, i32)"
                for marker in ("", "unnamed_addr ", "local_unnamed_addr "):
                    for space in (None, 0, 1, 13):
                        with self.subTest(name=name, platform=platform, marker=marker, space=space):
                            suffix = "" if space is None else f"addrspace({space}) "
                            line = head + " " + marker + suffix + '#0 section "addrspace(7)" {'
                            output = self.check_barrier_definition(platform, name, line, not space)
                            if space:
                                self.assertIn(f"expected addrspace(0), got addrspace({space})", output)
                                self.assertNotIn("Missing AS1 descriptor parameter", output)

    def test_barrier_parameter_types_must_be_complete(self):
        for op in ("Arrive", "Wait"):
            name = "flagcxDevBarrier" + op
            for position in range(1, 8):
                bad_types = (("i8**", "i8* ()*", "i8* addrspace(1)*") if position == 1
                             else ("i32 ()*", "i32 (i8*, i32)*", "i32 addrspace(1)*"))
                for bad_type in bad_types:
                    with self.subTest(op=op, position=position, bad_type=bad_type):
                        args = ["i8*"] + ["i32"] * 6
                        args[position - 1] = bad_type
                        line = f"define void @{name}({', '.join(args)}) {{ ret void }}"
                        output = self.check_barrier_definition("nvidia", name, line, False)
                        self.assertIn(f"Parameter {position}: expected ", output)
                        self.assertIn("Actual: " + line, output)

    def test_barrier_calling_attributes(self):
        for op in ("Arrive", "Wait"):
            name = "flagcxDevBarrier" + op
            for platform, pointer in (("nvidia", "ptr"), ("du", "i8*"),
                                      ("iluvatar", "ptr addrspace(1)"),
                                      ("kunlunxin", "i8 addrspace(1)*")):
                for position in range(1, 8):
                    params = [pointer] + ["i32"] * 6
                    valid = ('"tag"="nest inreg" %inreg', '%"a nest, inreg"', "%nest")
                    invalid = {"inreg": "inreg", "inreg noundef %p": "inreg",
                               'noundef inreg "k"="v" %p': "inreg"}
                    if position > 1:
                        valid += ("%signext", '%"a zeroext"', '"tag"="signext zeroext" %i')
                        for attr in ("signext", "zeroext"):
                            if platform == "nvidia":
                                invalid[attr + " noundef %i"] = attr
                            else:
                                valid += (attr + " %i",)
                    if position == 1:
                        valid += ("%swiftself", '%"a swiftasync, b"',
                                  '"tag"="swiftself swiftasync" %comm')
                        for attr in ("nest", "swiftself", "swiftasync"):
                            invalid[attr] = attr
                            invalid[f"nocapture {attr} %comm"] = attr
                    for attributes in (*valid, *invalid):
                        with self.subTest(name=name, platform=platform, position=position,
                                          attributes=attributes):
                            args = params.copy()
                            args[position - 1] += " " + attributes
                            line = f"define void @{name}({', '.join(args)}) {{ ret void }}"
                            output = self.check_barrier_definition(
                                platform, name, line, attributes in valid)
                            if attributes in invalid:
                                attr = invalid[attributes]
                                self.assertIn(f"Parameter {position}: incompatible attribute {attr}",
                                              output)
                                self.assertNotIn("Missing AS1 descriptor parameter", output)
                                self.assertIn("Actual: " + line, output)

    def test_barrier_parameter_types_and_attributes(self):
        for platform in ("nvidia", "iluvatar", "kunlunxin"):
            space = "" if platform == "nvidia" else " addrspace(1)"
            args = (f"ptr{space} nocapture dereferenceable(8) %p, i32 %team, i32 noundef %i, "
                    "i32 range(i32 0, 8) %c, i32 %k, i32 %o, i32 %s")
            for op in ("Arrive", "Wait"):
                name = "flagcxDevBarrier" + op
                good = f"define hidden void @{name}({args}) #0 {{"
                typed = good.replace("ptr" + space, "i8" + space + "*")
                for line in (good, typed, good.replace("void @", "i32 @"),
                             good.replace("i32 %k", "i64 %k"), good.replace("i32 %o", "i32* %o"),
                             good.replace(", i32 %s", ""), good.replace(") #0", ", ...) #0"),
                             good.replace(") #0", ", i32 %team) #0"),
                             good.replace("ptr" + space, "ptr addrspace(3)"),
                             good.replace(" %p", " preallocated(i8) %p"),
                             typed.replace(" %p", " preallocated(i8) %p")):
                    with self.subTest(platform=platform, line=line):
                        self.check_barrier_definition(platform, name, line, line in (good, typed))

                # Only attributes on comm affect this check. Identifiers and
                # quoted attribute values may contain the same words.
                valid = ("%swifterror", '%"a swifterror z"',
                         '"tag"="a swifterror z, preallocated(i8)" %p')
                invalid = ("swifterror %p", "swifterror", "nocapture swifterror %p",
                           'swifterror "tag"="x" %p', "byval(i8) %p", "sret(i8) %p",
                           "inalloca(i8) %p", "byref(i8) %p", "preallocated(i8) %p")
                for pointer in ("ptr" + space, "i8" + space + "*"):
                    for param in valid + invalid:
                        line = f"define void @{name}({pointer} {param}, i32, i32, i32, i32, i32, i32) {{"
                        with self.subTest(platform=platform, line=line):
                            output = self.check_barrier_definition(
                                platform, name, line, param in valid)
                            if param in invalid:
                                self.assertIn("Actual: " + line, output)

    def test_retired_barrier_exports_rejected_before_publication(self):
        for platform, suffix in (("nvidia", ""), ("ascend", ".vector"),
                                 ("ascend", ".cube")):
            with self.subTest(platform=platform, suffix=suffix):
                self.make(platform)
                result = self.make(platform, {"DEVICE_IR_SDK_REVISION": "stale" + suffix},
                                   failure="retired" + suffix, check=False,
                                   env_extra={"RETIRED_EXPORTS": " ".join(RETIRED_BARRIERS)})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Retired barrier entry point", result.stderr)
                for name in RETIRED_BARRIERS:
                    self.assertIn("@" + name + suffix + "(", result.stdout)
                self.assertFalse(self.manifest().exists())

    def test_retired_barrier_global_data(self):
        definitions = ("global i32 0", "constant i32 1", "hidden constant i32 0",
                       "weak global i32 0", "common global i32 0", "internal constant i32 0",
                       "addrspace(1) global i32 0", "externally_initialized global i32 0")
        declarations = ("external global i32", "extern_weak constant i32",
                        "external hidden addrspace(1) global i32",
                        "external externally_initialized global i32")
        for suffix in ("", ".vector", ".cube"):
            platform = "ascend" if suffix else "nvidia"
            for name in RETIRED_BARRIERS:
                symbol = "@" + name + suffix
                # A declaration immediately before the definition must not exempt it.
                base = ("define void @helper() { ret void }\n"
                        "@flagcxOther = external global i32\n")
                for rhs in declarations + definitions:
                    with self.subTest(symbol=symbol, rhs=rhs):
                        line = f"{symbol} = {rhs}"
                        output = self.check_barrier_definition(
                            platform, "helper", base + line, rhs in declarations)
                        if rhs in definitions:
                            self.assertIn(line, output)

    def test_retired_barrier_indirect_exports(self):
        for platform, image, suffix in (("nvidia", "", ""), ("ascend", ".vec", ".vector"),
                                        ("ascend", ".cube", ".cube")):
            self.make(platform)
            bc = self.build / "lib" / ("libflagcx_device" + image + ".bc")
            # Only a definition's own name counts. Ignore RHS references,
            # similar names, declarations and comments.
            base = bc.read_text() + """
define void @helper() { ret void }
define ptr @resolver() { ret ptr @helper }
"""
            module = base + f"""
declare void @flagcxDevIntraBarrierWait{suffix}()
; @flagcxDevIntraBarrierWait{suffix} = alias void (), ptr @helper
define void @caller() {{
  call void @flagcxDevIntraBarrierWait{suffix}()
  ret void
}}
@flagcxDevIntraBarrierWaitHelper = alias void (), ptr @helper
@flagcxReference = global ptr @flagcxDevIntraBarrierWait{suffix}
@flagcxDevIntraBarrierWaitData = constant ptr @flagcxDevIntraBarrierWait{suffix}
@flagcxDevIntraBarrierArrive{suffix} = external global i32
@flagcxWorldBarrierWaitS{suffix} = extern_weak constant i32
"""
            bc.write_text(module)
            self.make(platform)
            self.verify(platform, SPECS[platform][2])
            for kind, value in (("alias", "void (), ptr @helper"),
                                ("ifunc", "void (), ptr @resolver"),
                                ("global", "i32 0"), ("constant", "i32 1")):
                with self.subTest(platform=platform, image=image, kind=kind):
                    stamp = bc.stat().st_mtime_ns
                    bad = base + "".join(
                        f"@{name}{suffix} = hidden {kind} {value}\n"
                        for name in RETIRED_BARRIERS)
                    bc.write_text(bad)
                    os.utime(bc, ns=(stamp, stamp))
                    result = self.make(platform, check=False)
                    self.assertNotEqual(result.returncode, 0)
                    for name in RETIRED_BARRIERS:
                        self.assertIn(f"[{platform}] {bc.name}: Retired barrier entry point: "
                                      f"{name}{suffix} ({kind})", result.stderr)
                        self.assertIn(f"@{name}{suffix} = hidden {kind} {value}", result.stdout)
                    self.assertFalse(self.manifest().exists())
                    self.make(platform)
                    self.verify(platform, SPECS[platform][2])

    def test_cached_public_definitions_must_be_linkable(self):
        # Exercise each published image, including both independent Ascend cores.
        faults = (("flagcxDevBarrierArrive", "internal"),
                  ("flagcxDevBarrierWait", "private"),
                  ("flagcxDevCommGetIntraRank", "available_externally"))
        for platform in SPECS:
            images = ((".vec", ".vector"), (".cube", ".cube")) if platform == "ascend" else (("", ""),)
            for image, suffix in images:
                with self.subTest(platform=platform, image=image):
                    self.make(platform)
                    bc = self.build / "lib" / ("libflagcx_device" + image + ".bc")
                    stamp = bc.stat().st_mtime_ns
                    module = bc.read_text()
                    for name, linkage in faults:
                        signature = "void @" + name + suffix + "("
                        self.assertIn("define " + signature, module)
                        module = module.replace("define " + signature,
                                                "define " + linkage + " " + signature)
                    bc.write_text(module)
                    os.utime(bc, ns=(stamp, stamp))
                    result = self.make(platform, check=False)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(self.manifest().exists())
                    for name, linkage in faults:
                        self.assertIn(f"Public Device IR symbol not exported: {name}{suffix} ({linkage})",
                                      result.stdout)
                    self.assertIn(bc.name, result.stdout)
                    self.make(platform)
                    self.verify(platform, SPECS[platform][2])

    def test_public_linkage_is_distinct_from_visibility(self):
        self.make("nvidia")
        bc = self.build / "lib/libflagcx_device.bc"
        name = "flagcxDevBarrierWait"
        signature = "void @" + name + "("
        hidden = bc.read_text().replace("define " + signature, "define hidden " + signature)
        hidden += "define internal void @" + name + "Helper() {}\n"
        bc.write_text(hidden)
        self.make("nvidia")
        self.assertEqual(bc.read_text(), hidden)
        self.verify("nvidia", "sm_80")

        # A declaration, a reference in another definition and a similarly
        # named helper must not satisfy the public definition requirement.
        declaration = "declare " + signature + "ptr, i32, i32, i32, i32, i32, i32)"
        caller = "define void @caller() { call void @" + name + "(ptr null" + ", i32 0" * 6 + ") }"
        lines = [declaration if line.startswith("define hidden " + signature) else line
                 for line in hidden.splitlines()]
        bc.write_text("\n".join(lines + [caller, ""]))
        result = self.make("nvidia", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing public Device IR symbol: " + name, result.stdout)
        self.assertFalse(self.manifest().exists())

    def test_cached_final_images_rechecked_before_publication(self):
        # Replace only the published module. The assembly input (or a previous
        # disassembly on Ascend) still describes a valid module.
        for platform, image, suffix in (("nvidia", "", ""), ("ascend", ".vec", ".vector"),
                                        ("ascend", ".cube", ".cube")):
            with self.subTest(platform=platform, image=image):
                self.make(platform)
                bc = self.build / "lib" / ("libflagcx_device" + image + ".bc")
                stamp = bc.stat().st_mtime_ns
                # Recompilation changes the temporary depfile path in the metadata line.
                original = bc.read_text()
                bc.write_text(original + "define void @flagcxDevIntraBarrierWait" + suffix + "() {}\n")
                os.utime(bc, ns=(stamp, stamp))
                count = len(self.calls("compile"))
                result = self.make(platform, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Retired barrier entry point", result.stderr)
                self.assertFalse(self.manifest().exists())
                self.assertEqual(len(self.calls("compile")), count)
                self.make(platform)
                self.assertEqual(bc.read_text().splitlines()[1:], original.splitlines()[1:])
                self.verify(platform, SPECS[platform][2])

    def test_cached_module_must_pass_public_and_target_checks(self):
        self.make("nvidia")
        bc = self.build / "lib/libflagcx_device.bc"
        original = bc.read_text()
        for old, new, error in (("@flagcxDevBarrierArrive(", "@removed(", "Missing public"),
                                ("nvptx64-nvidia-cuda", "invalid-target", "does not target NVPTX")):
            with self.subTest(error=error):
                changed = original.replace(old, new)
                self.assertNotEqual(changed, original)
                bc.write_text(changed)
                result = self.make("nvidia", check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stdout + result.stderr)
                self.assertFalse(self.manifest().exists())
                self.make("nvidia")
                self.assertEqual(bc.read_text().splitlines()[1:], original.splitlines()[1:])

        # A failed disassembler must never fall back to a previous valid .ll.
        result = self.make("nvidia", failure="convert", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.manifest().exists())
        self.make("nvidia")
        bc.write_bytes(b"corrupt")
        os.utime(bc, (1, 1))
        self.make("nvidia")
        self.assertEqual(bc.read_text().splitlines()[1:], original.splitlines()[1:])
        self.verify("nvidia", "sm_80")

    def test_ascend_requires_both_modules_and_recovers_missing_staging(self):
        self.make("ascend")
        stage = self.build / "obj/llvm_ir/ascend/stage"
        (stage / "device-cube.bc").unlink()
        self.make("ascend")
        self.assertEqual(len(self.calls("compile")), 2)
        result = self.make("ascend", {"DEVICE_IR_SDK_REVISION": "bad"}, failure="cube", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.manifest().exists())
        self.make("ascend", {"DEVICE_IR_SDK_REVISION": "bad"})
        self.assertEqual(len(self.calls("compile")), 4)
        self.verify("ascend", "Ascend910_9382")

    def test_ascend_named_modules_default_alias_and_cache_recovery(self):
        self.make("ascend")
        lib = self.build / "lib"
        alias = lib / "libflagcx_device.bc"
        vector = lib / "libflagcx_device.vec.bc"
        cube = lib / "libflagcx_device.cube.bc"
        self.assertEqual(os.readlink(alias), vector.name)
        self.assertIn(".vector(", vector.read_text())
        self.assertIn(".cube(", cube.read_text())
        self.verify("ascend", "Ascend910_9382")
        record = json.loads((lib / ".flagcx_device_build.json").read_text())["files"]
        self.assertEqual(record["lib/" + alias.name], record["lib/" + vector.name])
        for artifact in (alias, vector, cube):
            artifact.unlink()
            self.make("ascend")
            self.verify("ascend", "Ascend910_9382")
            self.assertEqual(os.readlink(alias), vector.name)
            self.assertEqual(len(self.calls("compile")), 1)

        outside = self.directory / "outside.bc"
        outside.write_bytes(vector.read_bytes())
        for target in (cube.name, str(vector), "missing.bc", str(outside), str(self.directory)):
            with self.subTest(alias_target=target):
                alias.unlink()
                alias.symlink_to(target)
                self.verify("ascend", "Ascend910_9382", check=False)
                self.make("ascend")
                self.assertEqual(os.readlink(alias), vector.name)
                self.verify("ascend", "Ascend910_9382")
                self.assertEqual(len(self.calls("compile")), 1)
        alias.unlink()
        alias.write_bytes(vector.read_bytes())
        self.verify("ascend", "Ascend910_9382", check=False)
        for name in ("libflagcx_device-vec.bc", "libflagcx_device-cube.bc"):
            (lib / name).write_text("legacy")
        self.make("ascend")
        self.assertTrue(alias.is_symlink())
        self.assertFalse(list(lib.glob("libflagcx_device-*.bc")))
        # A correctly named alias must not allow its target to escape the build.
        vector.unlink()
        vector.symlink_to(outside)
        self.verify("ascend", "Ascend910_9382", check=False)

    def test_payload_checks_and_header_only_disabled_paths(self):
        for platform in SPECS:
            self.make(platform, target="headers")
            self.make(platform, {"EMIT_LLVM_IR": "0"})
        self.assertEqual(self.calls(), [])
        self.make("metax")
        self.verify("metax", "xcore2000", check=False)
        exported = self.build / "include/metax_comm_traits.h"
        exported.write_text("tampered\n")
        self.verify("metax", "xcore1000", check=False)
        exported.unlink()
        self.make("metax")
        self.verify("metax", "xcore1000")
        (self.build / ".build-config").write_text("another native configuration\n")
        self.verify("metax", "xcore1000", check=False)

    def nvidia_consumer(self, include, flags):
        # Only vendor headers are shimmed. All FlagCX headers must resolve
        # from the export/package directory, including the SDK's callback.
        sdk = self.directory / "cuda-sdk/include"
        for name in ("cuda.h", "cuda_runtime.h", "cuda/atomic", "nvshmem.h",
                     "nvshmemx.h", "nccl_device.h", "xpu_netio/device.h"):
            path = sdk / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        (sdk / "nccl.h").write_text(
            "#pragma once\n#define NCCL_VERSION(a,b,c) ((a)*10000+(b)*100+(c))\n"
            "#ifndef NCCL_VERSION_CODE\n#define NCCL_VERSION_CODE 22900\n#endif\n")
        (sdk / "xpu_netio/device_api.cuh").write_text(
            "#pragma once\n#include XPU_NETIO_DEVICE_PLATFORM_HEADER\n")
        (sdk / "xpu_netio/platform_contract.h").write_text(
            "#pragma once\n"
            "enum class xpu_netio_memory_space { Local, Scratchpad, Global };\n")
        source = self.directory / "nvidia-consumer.cpp"
        source.write_text('#include "flagcx_device_wrapper.h"\n')
        return subprocess.run(
            [shutil.which("c++"), "-E", "-x", "c++", "-std=c++17", "-D__CUDACC__",
             "-DFLAGCX_DEVICE_COMPILE=1", "-D__clang_llvm_bitcode_lib__",
             "-DUSE_NVIDIA_ADAPTOR", *flags.split(), "-I" + str(include),
             "-I" + str(sdk), str(source), "-o", os.devnull], capture_output=True, text=True)

    @unittest.skipUnless(shutil.which("c++"), "C++ preprocessor required")
    def test_nvidia_exports_resolve_all_backend_project_headers(self):
        variants = ("-DFLAGCX_COMM_TRAITS_DEFAULT", "-DFLAGCX_COMM_TRAITS_CCL",
                    "-DFLAGCX_COMM_TRAITS_SHMEM",
                    "-DFLAGCX_COMM_TRAITS_DEFAULT -DFLAGCX_USE_XPU_NETIO")
        for index, flags in enumerate(variants):
            with self.subTest(flags=flags):
                build = self.directory / "exports" / str(index)
                config = {"BUILDDIR": str(build), "ADAPTOR_FLAG": "-DUSE_NVIDIA_ADAPTOR " + flags}
                self.make("nvidia", config, target="headers")
                include = build / "include"
                self.assertTrue((include / "nvidia_ptx_memory.h").is_file())
                result = self.nvidia_consumer(include, flags)
                self.assertEqual(result.returncode, 0, result.stderr)
                required = ("device_api/devnet/nvidia_xpu_netio_platform.cuh"
                            if "FLAGCX_USE_XPU_NETIO" in flags else "nvidia_ptx_memory.h")
                if required.endswith(".cuh"):
                    (include / required).write_text('#error stale export\n')
                    self.make("nvidia", config, target="headers")
                    self.assertEqual((include / required).read_bytes(),
                                     (ROOT / "flagcx/adaptor/include" / required).read_bytes())
                # Prove the consumer actually traverses exported dependencies.
                (include / required).unlink()
                self.assertNotEqual(self.nvidia_consumer(include, flags).returncode, 0)

    @unittest.skipUnless(shutil.which("c++"), "C++ preprocessor required")
    def test_du_backend_switches_track_sdk_headers_and_wheel_payload(self):
        hip = self.directory / "sdk/include/hip/hip_runtime.h"
        hip.parent.mkdir(parents=True)
        hip.touch()
        installs = [self.directory / name for name in ("dushmem-a", "dushmem-b")]
        for install in installs:
            (install / "include").mkdir(parents=True)
            (install / "include/dushmem.h").write_text("#pragma once\n")
            (install / "include/dushmemx.h").write_text("#pragma once\n")
        environment = {"DU_DEPENDENCY_CXX": shutil.which("c++")}
        base = "-DUSE_DU_ADAPTOR -D__HIP_PLATFORM_AMD__"
        for install in (None, installs[0], installs[1], installs[0], None):
            flags = base + (" -DFLAGCX_COMM_TRAITS_SHMEM" if install else "")
            values = {"ADAPTOR_FLAG": flags, "SHMEM_HOME": str(install or self.directory / "absent")}
            with self.subTest(install=install):
                count = len(self.calls("compile"))
                self.make("du", values, env_extra=environment)
                self.assertEqual(len(self.calls("compile")), count + 1)
                self.make("du", values, env_extra=environment)
                self.assertEqual(len(self.calls("compile")), count + 1)
                args = self.calls("compile")[-1]["args"]
                self.assertEqual("-I" + values["SHMEM_HOME"] + "/include" in args, bool(install))
                self.verify("du", "gfx906")
                (self.build / "lib/libflagcx.so").write_bytes(b"native library fixture")
                commands = []
                builder = self.wheel_builder("du", commands.append)
                with mock.patch.dict(os.environ, FLAGCX_BITCODE_ARCH="gfx906",
                                     COMPILE_KERNEL="1", DEVICE_API_BACKEND="shmem" if install else "default",
                                     FORCE_DEFAULT_PATH="0" if install else "1",
                                     SHMEM_HOME=values["SHMEM_HOME"]), \
                        contextlib.redirect_stdout(io.StringIO()):
                    builder.build_extensions()
                self.assertEqual(commands[0].count("DEVICE_API_BACKEND=" + ("shmem" if install else "default")), 1)
                self.assertEqual(commands[0].count("FORCE_DEFAULT_PATH=" + ("0" if install else "1")), 1)
                self.assertEqual(commands[0].count("SHMEM_HOME=" + values["SHMEM_HOME"]), 1)
                for target in (self.build, self.directory / "src/flagcx", self.directory / "wheel/flagcx"):
                    manifest = json.loads((target / "lib/.flagcx_device_build.json").read_text())
                    self.assertEqual("include/dushmem_comm_traits.h" in manifest["files"], bool(install))
                # Preprocess with only packaged FlagCX headers + vendor SDK:
                # no repository include fallback can conceal missing exports.
                consumer = self.directory / "consumer.cpp"
                consumer.write_text('#include "flagcx_device_wrapper.h"\n')
                command = [shutil.which("c++"), "-E", "-x", "c++", "-std=c++17",
                           "-DFLAGCX_DEVICE_COMPILE=1", *flags.split(),
                           "-I" + str(self.directory / "wheel/flagcx/include"),
                           "-I" + str(hip.parents[1]), str(consumer), "-o", os.devnull]
                if install:
                    command += ["-I" + str(install / "include")]
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual((self.directory / "wheel/flagcx/include/dushmem_comm_traits.h").exists(), bool(install))
                if install:
                    (self.build / "lib/libflagcx_device.bc").unlink()
                    self.make("du", values, env_extra=environment)
                    self.assertEqual(len(self.calls("compile")), count + 1)

        values = {"ADAPTOR_FLAG": base + " -DFLAGCX_COMM_TRAITS_SHMEM", "SHMEM_HOME": str(installs[0])}
        self.make("du", values, env_extra=environment)
        # Real preprocessor dependencies track vendor-header edits/removal.
        sdk_header = installs[0] / "include/dushmem.h"
        sdk_header.write_text("#pragma once\n// changed SDK header\n")
        count = len(self.calls("compile"))
        self.make("du", values, env_extra=environment, newer=sdk_header)
        self.assertEqual(len(self.calls("compile")), count + 1)
        sdk_header.unlink()
        result = self.make("du", values, env_extra=environment, newer=sdk_header, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.manifest().exists())
        sdk_header.write_text("#pragma once\n")
        self.make("du", values, env_extra=environment)
        self.verify("du", "gfx906")

    def test_du_native_configuration_preserves_backend_and_toolchain_tracking(self):
        installs = [self.directory / name for name in ("dushmem-a", "dushmem-b")]
        for install in installs:
            (install / "lib").mkdir(parents=True)
            (install / "lib/libdushmem_device.a").touch()
        state = self.build / ".build-config"

        def configure(backend, install, *extra):
            command = ["make", "--no-print-directory", "-C", str(ROOT), str(state),
                       "USE_DU=1", "DEVICE_API_BACKEND=" + ("shmem" if backend else "default"), f"SHMEM_HOME={install}",
                       f"BUILDDIR={self.build}", f"DEVICE_HOME={self.directory / 'sdk'}",
                       f"HOST_COMPILER={self.tool}", f"DEVICE_COMPILER={self.tool}", *extra]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            content = state.read_text()
            for field in ("TOOLCHAIN_SIGNATURE=", "DEVICE_API_BACKEND=" + ("shmem" if backend else "default"),
                          f"SHMEM_HOME={install}", "PLATFORM_EXTRA_SRCS="):
                self.assertIn(field, content)
            return state.read_bytes(), state.stat().st_mtime_ns

        default = configure(0, installs[0])
        self.assertEqual(configure(0, installs[0]), default)
        shmem_a = configure(1, installs[0])
        self.assertNotEqual(shmem_a[0], default[0])
        self.assertIn(b"dushmem_dev_api_backend.cc", shmem_a[0])
        self.assertEqual(configure(1, installs[0]), shmem_a)
        self.assertNotEqual(configure(1, installs[1])[0], shmem_a[0])
        self.assertEqual(configure(1, installs[0])[0], shmem_a[0])
        self.assertNotEqual(configure(1, installs[0], "PLATFORM_EXTRA_SRCS=fixture.cc")[0], shmem_a[0])
        self.tool.write_text(TOOL + "\n# changed compiler identity\n")
        self.assertNotEqual(configure(1, installs[0])[0], shmem_a[0])
        self.assertEqual(configure(0, installs[0])[0].count(b"dushmem_dev_api_backend.cc"), 0)

    def test_kunlunxin_root_bitcode_route_selects_xshmem(self):
        for target, extra, shmem in (("all", (), False),
                                     ("device_bitcode", ("DEVICE_API_BACKEND=shmem",), True)):
            with self.subTest(target=target, extra=extra):
                result = subprocess.run(
                    ["make", "-qp", "-C", str(ROOT), "USE_KUNLUNXIN=1",
                     f"BUILDDIR={self.build}", "DEVICE_BITCODE_ARCH=xpu3", *extra, target],
                    capture_output=True, text=True)
                self.assertIn(result.returncode, (0, 1), result.stderr)
                flags = next(line for line in result.stdout.splitlines()
                             if line.startswith("ADAPTOR_FLAG :="))
                self.assertEqual("-DFLAGCX_COMM_TRAITS_SHMEM" in flags, shmem)
                helpers = next(line for line in result.stdout.splitlines()
                               if line.startswith("PLATFORM_KERNEL_SRCS :="))
                self.assertEqual("device_api_host_helpers.xpu" in helpers, shmem)
                self.assertIn("DEVICE_BITCODE_DIR := kunlunxin", result.stdout)
                self.assertIn("DEVICE_BITCODE_ARCH_ARG := XPU_ARCH=xpu3", result.stdout)
        rejected = subprocess.run(
            ["make", "-qp", "-C", str(ROOT), "USE_KUNLUNXIN=1", "DEVICE_API_BACKEND=default",
             "DEVICE_BITCODE_ARCH=xpu3", "device_bitcode"], capture_output=True, text=True)
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("requires DEVICE_API_BACKEND=shmem", rejected.stderr)

    def test_kunlunxin_native_and_ir_share_architecture_and_sdk(self):
        for extra, arch in (((), "xpu3"), (("DEVICE_BITCODE_ARCH=xpu2",), "xpu2"),
                            (("XPU_ARCH=xpu2",), "xpu2")):
            with self.subTest(extra=extra):
                target = "device_bitcode" if any(arg.startswith("DEVICE_BITCODE_ARCH=")
                                               for arg in extra) else "all"
                result = subprocess.run(
                    ["make", "-qp", "-C", str(ROOT), "USE_KUNLUNXIN=1", "DEVICE_API_BACKEND=shmem",
                     f"BUILDDIR={self.build}", "XTDK_HOME=/fixture/xtdk", *extra, target],
                    capture_output=True, text=True)
                self.assertIn(result.returncode, (0, 1), result.stderr)
                flags = next(line for line in result.stdout.splitlines()
                             if line.startswith("DEVICE_COMPILE_FLAG :="))
                self.assertIn("--xpu-arch=" + arch + " ", flags)
                self.assertIn("DEVICE_COMPILER := /fixture/xtdk/bin/clang++", result.stdout)

        for extra in (("XPU_ARCH=xpu2",), ("XPU_ARCH=",),
                      ("DEVICE_BITCODE_ARCH=xpu2 xpu3",)):
            result = subprocess.run(
                ["make", "-qp", "-C", str(ROOT), "USE_KUNLUNXIN=1", "DEVICE_API_BACKEND=shmem",
                 "DEVICE_BITCODE_ARCH=xpu3", *extra, "device_bitcode"],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stdout)
            self.assertRegex(result.stderr, "must (match|select a single)")

        # Skip native compilation, but execute the actual root recursive IR
        # recipe and real IR rules with substituted SDK tools.
        xtdk = self.directory / "xtdk"
        (xtdk / "bin").mkdir(parents=True)
        for name in ("clang++", "opt", "llvm-as", "llvm-dis"):
            (xtdk / "bin" / name).symlink_to(self.tool)
        result = subprocess.run(
            ["make", "--no-print-directory", "-j4", "-C", str(ROOT), "-o", "all",
             "USE_KUNLUNXIN=1", "DEVICE_API_BACKEND=shmem", "DEVICE_BITCODE_ARCH=xpu3",
             f"BUILDDIR={self.build}", f"XTDK_HOME={xtdk}",
             "DEVICE_HOME=/fixture/xre", "CCL_HOME=/fixture/xccl", "device_bitcode"],
            env={**os.environ, "TEST_PLATFORM": "kunlunxin", "CALL_LOG": str(self.log),
                 "PUBLIC_SYMBOLS": str(ROOT / "bindings/ir/public_symbols.txt"),
                 "KLX_SPECIAL_SYMBOLS": str(ROOT / "bindings/ir/kunlunxin/special_symbols.txt"),
                 "EXTRA_HEADER": str(self.header)}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.verify("kunlunxin", "xpu3")
        args = self.calls("compile")[-1]["args"]
        for value in ("--xpu-arch=xpu3", "-I/fixture/xre/include", "-I/fixture/xccl/include",
                      "-DFLAGCX_COMM_TRAITS_SHMEM"):
            self.assertIn(value, args)

    def test_enflame_native_architectures_match_the_bitcode_target(self):
        cases = (
            ((), ("gcu400", "gcu410")),
            (("TOPSCC_ARCH=gcu410",), ("gcu410",)),
            (("DEVICE_BITCODE_ARCH=gcu400",), ("gcu400",)),
            (("DEVICE_BITCODE_ARCH=gcu410",), ("gcu410",)),
            (("DEVICE_BITCODE_ARCH=gcu400", "TOPSCC_ARCH=gcu410 gcu400"),
             ("gcu410", "gcu400")),
        )
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                bitcode_arch = next((arg.split("=", 1)[1] for arg in arguments
                                     if arg.startswith("DEVICE_BITCODE_ARCH=")), None)
                target = "device_bitcode" if bitcode_arch else "all"
                result = subprocess.run(
                    ["make", "-qp", "-C", str(ROOT), "USE_ENFLAME=1", "DEVICE_API_BACKEND=ccl",
                     f"BUILDDIR={self.build}", *arguments, target],
                    capture_output=True, text=True,
                )
                # Query mode returns 1 when targets would need rebuilding.
                self.assertIn(result.returncode, (0, 1), result.stderr)
                flags = next(line.split(":=", 1)[1].split()
                             for line in result.stdout.splitlines()
                             if line.startswith("DEVICE_COMPILE_FLAG :="))
                actual = tuple(flags[index + 1] for index, flag in enumerate(flags)
                               if flag == "-arch")
                self.assertEqual(actual, expected)
                if bitcode_arch:
                    self.assertIn("DEVICE_BITCODE_ARCH_ARG := BITCODE_LIB_ARCH=" +
                                  bitcode_arch, result.stdout)

        for arguments, message in (
                (("TOPSCC_ARCH=gcu410",), "must include DEVICE_BITCODE_ARCH"),
                (("TOPSCC_ARCH=gcu4000",), "must include DEVICE_BITCODE_ARCH"),
                (("TOPSCC_ARCH=",), "must include DEVICE_BITCODE_ARCH"),
                (("DEVICE_BITCODE_ARCH=gcu400 gcu410",), "must select a single")):
            with self.subTest(rejected=arguments):
                result = subprocess.run(
                    ["make", "-qp", "-C", str(ROOT), "USE_ENFLAME=1", "DEVICE_API_BACKEND=ccl",
                     f"BUILDDIR={self.build}", "DEVICE_BITCODE_ARCH=gcu400",
                     *arguments, "device_bitcode"], capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)

    def test_native_configuration_tracks_sdk_and_compiler_identity(self):
        sdk = self.directory / "sdk"
        (sdk / "mxgpu_llvm/bin").mkdir(parents=True)
        compiler = sdk / "mxgpu_llvm/bin/mxcc"
        compiler.symlink_to(self.tool)
        state = self.build / ".build-config"
        command = ["make", "--no-print-directory", "-C", str(ROOT), str(state),
                   "USE_METAX=1", f"BUILDDIR={self.build}", f"DEVICE_HOME={sdk}",
                   f"CCL_HOME={sdk}", f"HOST_COMPILER={self.tool}"]

        def configure():
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return state.read_bytes(), state.stat().st_mtime_ns

        original = configure()
        self.assertEqual(configure(), original)
        # The deprecated option selects the same backend and must reuse the cache.
        command.append("FORCE_DEFAULT_PATH=1")
        self.assertEqual(configure(), original)
        command.pop()
        (sdk / "VERSION").write_text("new SDK")
        changed = configure()
        self.assertNotEqual(changed[0], original[0])
        self.tool.write_text(TOOL + "\n# compiler replaced\n")
        self.assertNotEqual(configure()[0], changed[0])

    def test_native_and_all_ir_entries_do_not_invoke_python(self):
        blocked = self.directory / "blocked"
        blocked.mkdir()
        forbidden = self.directory / "python-called"
        for name in ("python", "python3"):
            path = blocked / name
            path.write_text('#!/bin/sh\nprintf called >> "$FORBIDDEN_LOG"\nexit 99\n')
            path.chmod(0o755)
        tool = self.directory / "shell-tool"
        tool.write_text(r'''#!/bin/sh
set -eu
case "${0##*/}" in shell-nm) exit 0;; esac
output= arch= keep_dir= previous= compile=0
for argument do
    case "$previous" in
        -o) output=$argument;;
        -arch) arch=$argument;;
        -keep-dir) keep_dir=$argument;;
    esac
    case "$argument" in
        --version) printf 'shell fixture 1\n'; exit 0;;
        -print-resource-dir) printf '/fixture/resource\n'; exit 0;;
        *flagcx_device_wrapper_impl.h) compile=1;;
        --offload-arch=*) arch=${argument#*=};;
        -arch=ppu_10) arch=ppu001;;
        -arch=ppu_15) arch=ppu0015;;
    esac
    previous=$argument
done
if [ -n "$keep_dir" ] && [ "$TEST_PLATFORM" = ppu ]; then
    cp "$SHELL_MODULE" "$keep_dir/device-opt-$arch.bc"
fi
if [ -n "$output" ]; then
    cp "$SHELL_MODULE" "$output"
elif [ "$compile" = 1 ]; then
    if [ "$TEST_PLATFORM" = musa ]; then
        cp "$SHELL_MODULE" "flagcx_device_wrapper_impl-musa-mtgpu-mt-musa-$arch.bc"
    else
        cp "$SHELL_VECTOR" wrapper-vec.bc
        cp "$SHELL_CUBE" wrapper-cube.bc
    fi
fi
''')
        tool.chmod(0o755)
        nm = self.directory / "shell-nm"
        nm.symlink_to(tool)
        environment = {"PATH": f"{blocked}:{os.environ['PATH']}", "FORBIDDEN_LOG": str(forbidden)}
        symbols = (ROOT / "bindings/ir/public_symbols.txt").read_text().splitlines()
        triples = dict(nvidia="nvptx64-nvidia-cuda", du="amdgcn-amd-amdhsa",
                       iluvatar="ivcore", musa="mtgpu-mt-musa", ppu="alippu", metax="maca",
                       kunlunxin="xpu-xpu3-baidu-none-gnu", ascend="aarch64-unknown-linux-gnu",
                       enflame="gcu-enflame-tops")
        for platform, (compiler, _, _, _) in SPECS.items():
            with self.subTest(platform=platform):
                platform_symbols = list(symbols)
                if platform == "kunlunxin":
                    platform_symbols += (ROOT / "bindings/ir/kunlunxin/special_symbols.txt").read_text().splitlines()
                for key, core in (("SHELL_MODULE", ""), ("SHELL_VECTOR", "vector"),
                                  ("SHELL_CUBE", "cube")):
                    module = self.directory / key
                    suffix = "." + core if core else ""
                    content = f'target triple = "{triples[platform]}"\n'
                    if platform == "ppu":
                        content += 'attributes #0 = { "target-cpu"="ppu001" }\n'
                    for name in platform_symbols:
                        if not name or name.startswith("#"):
                            continue
                        result = "void"
                        parameters = "ptr addrspace(1) %p, i64 %n, i32 %i"
                        if name in ("flagcxDevBarrierArrive", "flagcxDevBarrierWait", "flagcxDevBarrierSync"):
                            pointer = "ptr addrspace(1)" if platform in ("iluvatar", "kunlunxin") else "ptr"
                            parameters = pointer + " %p, i32 %team, i32 %index, i32 %ctx, i32 %coop, i32 %order, i32 %scope"
                        if platform == "kunlunxin":
                            if name in ("flagcxGetIntraPointerC", "flagcxGetIntraPointerWithAccessC"):
                                result = "ptr addrspace(1)"
                            if name == "flagcxGetIntraPointerWithAccessC":
                                parameters += ", i32 %access"
                            if name == "flagcxDevInit":
                                parameters = "ptr addrspace(1) %p, ptr %localBuf"
                        content += f"define {result} @{name}{suffix}({parameters}) {{}}\n"
                    if core:
                        content += f"; __init_kfc_workspace_addr.{core}\n"
                    module.write_text(content)
                    environment[key] = str(module)
                # bisheng disassembly must preserve the selected core module.
                if platform == "ascend":
                    base_tool = tool.read_text()
                    tool.write_text(base_tool.replace('cp "$SHELL_MODULE" "$output"',
                                                       'if [ "$compile" = 0 ]; then\n'
                                                       '  for argument do\n'
                                                       '    case "$argument" in *.bc) input=$argument; break;; esac\n'
                                                       '  done\n'
                                                       '  cp "$input" "$output"\n'
                                                       'else cp "$SHELL_MODULE" "$output"; fi'))
                self.make(platform, {compiler: str(tool), "OPT": str(tool), "LLVM_AS": str(tool),
                                     "LLVM_DIS": str(tool), "LLVM_NM": str(nm)}, env_extra=environment)
                if platform == "ascend":
                    tool.write_text(base_tool)
        state = self.build / ".build-config"
        result = subprocess.run(
            ["make", "--no-print-directory", "-C", str(ROOT), str(state), "USE_METAX=1",
             f"BUILDDIR={self.build}", f"HOST_COMPILER={tool}", f"DEVICE_COMPILER={tool}",
             f"DEVICE_HOME={self.directory / 'sdk'}", f"CCL_HOME={self.directory / 'ccl'}"],
            env={**os.environ, **environment}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(forbidden.exists())

    def wheel_builder(self, adaptor="nvidia", make_callback=None):
        # Execute the packaging method; only native make/Torch compilation are
        # stubbed. IR rules and the payload validator run normally.
        definition = next(node for node in ast.walk(ast.parse((ROOT / "setup.py").read_text()))
                          if isinstance(node, ast.ClassDef) and node.name == "BuildExtWithMake")
        (self.directory / "tools").mkdir(exist_ok=True)
        shutil.copyfile(STATE, self.directory / "tools/device_ir_build_state.py")
        json_dir = self.directory / "json"
        (json_dir / "nlohmann").mkdir(parents=True, exist_ok=True)
        (json_dir / "nlohmann/json.hpp").touch()

        class Base:
            def build_extensions(self):
                pass

        def check_call(command):
            if command[0] == "make":
                if make_callback:
                    make_callback(command)
            else:
                subprocess.check_call(command)

        namespace = dict(BuildExtension=Base, ROOT_DIR=str(self.directory),
                         JSON_INCLUDE_DIR=str(json_dir), VENDORED_JSON_INCLUDE_DIR=str(json_dir),
                         adaptor=adaptor, adaptor_make_flag="USE_" + {
                             "klx": "KUNLUNXIN"}.get(adaptor, adaptor.upper()), os=os, shutil=shutil,
                         multiprocessing=multiprocessing, subprocess=SimpleNamespace(check_call=check_call))
        exec(compile(ast.Module(body=[definition], type_ignores=[]), "setup.py", "exec"), namespace)
        builder = namespace["BuildExtWithMake"]()
        builder.extensions = []
        builder.build_lib = str(self.directory / "wheel")
        return builder

    def test_wheel_forwards_p2p_engine_selection(self):
        commands = []
        builder = self.wheel_builder("musa", commands.append)
        lib = self.build / "lib/libflagcx.so"
        lib.parent.mkdir(parents=True, exist_ok=True)
        lib.write_bytes(b"test library")
        with mock.patch.dict(os.environ, FLAGCX_BITCODE_ARCH=""), contextlib.redirect_stdout(io.StringIO()):
            for mode in (None, "0", "1"):
                if mode is None:
                    os.environ.pop("USE_SHARED_P2P_ENGINE", None)
                else:
                    os.environ["USE_SHARED_P2P_ENGINE"] = mode
                builder.build_extensions()
                self.assertIn("USE_SHARED_P2P_ENGINE=" + (mode or "1"), commands[-1])
            os.environ["USE_SHARED_P2P_ENGINE"] = "invalid"
            with self.assertRaisesRegex(RuntimeError, "USE_SHARED_P2P_ENGINE"):
                builder.build_extensions()
            self.assertEqual(len(commands), 3)

    def test_wheel_new_adaptors_reach_bitcode_and_canonical_verifier(self):
        for adaptor, platform in (("ascend", "ascend"), ("klx", "kunlunxin")):
            with self.subTest(adaptor=adaptor):
                commands = []
                builder = self.wheel_builder(adaptor, commands.append)
                arch = SPECS[platform][2]
                # Existing Make rules provide the payload while the root call
                # is recorded to test argument forwarding independently.
                self.make(platform, {"DEVICE_API_BACKEND": "shmem"})
                (self.build / "lib/libflagcx.so").write_bytes(b"native library fixture")
                with mock.patch.dict(os.environ, FLAGCX_BITCODE_ARCH=arch,
                                     XTDK_HOME="/fixture/xtdk", SHMEM_HOME="/fixture/shmem",
                                     DEVICE_API_BACKEND="shmem"), contextlib.redirect_stdout(io.StringIO()):
                    builder.build_extensions()
                self.assertIn("device_bitcode", commands[0])
                self.assertIn("USE_" + ("KUNLUNXIN" if adaptor == "klx" else "ASCEND") + "=1", commands[0])
                self.assertIn("DEVICE_BITCODE_ARCH=" + arch, commands[0])
                for value in ("XTDK_HOME=/fixture/xtdk", "SHMEM_HOME=/fixture/shmem", "DEVICE_API_BACKEND=shmem"):
                    self.assertIn(value, commands[0])
                for base in (self.directory / "wheel", self.directory / "src"):
                    package = base / "flagcx"
                    metadata = json.loads((package / "lib/.flagcx_device_build.json").read_text())
                    for name, expected in metadata["files"].items():
                        artifact = package / name
                        self.assertFalse(artifact.is_symlink())
                        self.assertEqual(hashlib.sha256(artifact.read_bytes()).hexdigest(), expected)
                    modules = {path.name for path in (package / "lib").glob("*.bc")}
                    expected_modules = {"libflagcx_device.bc"}
                    if adaptor == "ascend":
                        expected_modules.update({"libflagcx_device.vec.bc", "libflagcx_device.cube.bc"})
                    self.assertEqual(modules, expected_modules)

    def test_wheel_platform_and_plain_transitions_remove_stale_artifacts(self):
        outside = self.directory / "old-link-target"
        outside.write_bytes(b"preserve old link target")
        for adaptor, backend in (("ascend", "SHMEM"), ("klx", "SHMEM"),
                                 ("klx", ""), ("ascend", "DEFAULT")):
            platform = "kunlunxin" if adaptor == "klx" else adaptor
            arch = SPECS[platform][2] if backend else ""
            builder = self.wheel_builder(adaptor)
            if arch:
                self.make(platform, {"ADAPTOR_FLAG": "-DFLAGCX_COMM_TRAITS_" + backend})
            (self.build / "lib/libflagcx.so").write_bytes(b"native library fixture")
            for base in (self.directory / "wheel", self.directory / "src"):
                lib = base / "flagcx/lib"
                lib.mkdir(parents=True, exist_ok=True)
                for name in ("libflagcx_device.bc", "libflagcx_device.cube.bc",
                             "libflagcx_device-vec.bc", "libflagcx_device-cube.bc"):
                    path = lib / name
                    path.unlink(missing_ok=True)
                    path.symlink_to(outside if name == "libflagcx_device.bc" else "missing.bc")
            with mock.patch.dict(os.environ, FLAGCX_BITCODE_ARCH=arch), \
                    contextlib.redirect_stdout(io.StringIO()):
                builder.build_extensions()
            self.assertEqual(outside.read_bytes(), b"preserve old link target")
            for base in (self.directory / "wheel", self.directory / "src"):
                package = base / "flagcx"
                expected = {"libflagcx.so"}
                headers = set()
                if arch:
                    metadata = json.loads((package / "lib/.flagcx_device_build.json").read_text())
                    expected |= {Path(name).name for name in metadata["files"] if name.startswith("lib/")}
                    expected.add(".flagcx_device_build.json")
                    headers = {Path(name).name for name in metadata["files"] if name.startswith("include/")}
                self.assertEqual({path.name for path in (package / "lib").iterdir()}, expected)
                self.assertEqual({path.name for path in (package / "include").iterdir()}, headers)

    def test_wheel_rejects_previous_backend_before_copy(self):
        self.make("nvidia")
        (self.build / "lib/libflagcx.so").write_bytes(b"native library fixture")
        builder = self.wheel_builder()
        with mock.patch.dict(os.environ, FLAGCX_BITCODE_ARCH="sm_80", DEVICE_API_BACKEND="ccl"), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                builder.build_extensions()
        self.assertFalse((self.directory / "wheel/flagcx/lib/libflagcx_device.bc").exists())

    def test_wheel_backend_and_sdk_matrix(self):
        for platform, (_, _, arch, _) in SPECS.items():
            adaptor = "klx" if platform == "kunlunxin" else platform
            for backend in NATIVE[platform].backends:
                with self.subTest(platform=platform, backend=backend):
                    builder = self.wheel_builder(adaptor)
                    self.make(platform, {"DEVICE_API_BACKEND": backend})
                    self.make(platform, {"DEVICE_API_BACKEND": backend, "DEVICE_IR_SDK_REVISION": "next"})
                    (self.build / "lib/libflagcx.so").write_bytes(b"native library fixture")
                    with mock.patch.dict(os.environ, FLAGCX_BITCODE_ARCH=arch, DEVICE_API_BACKEND=backend), \
                            contextlib.redirect_stdout(io.StringIO()):
                        builder.build_extensions()
                    for base in ("src", "wheel"):
                        package = self.directory / base / "flagcx"
                        manifest = json.loads((package / "lib/.flagcx_device_build.json").read_text())
                        self.assertEqual(manifest["signature"], (self.build / "obj/llvm_ir/.config").read_text().strip())
                        actual = {str(p.relative_to(package)) for folder in ("lib", "include")
                                  for p in (package / folder).rglob("*") if p.is_file()}
                        self.assertEqual(actual, set(manifest["files"]) |
                                         {"lib/libflagcx.so", "lib/.flagcx_device_build.json"})
                        for name, expected in manifest["files"].items():
                            self.assertEqual(hashlib.sha256((package / name).read_bytes()).hexdigest(), expected)

    def test_wheel_rejects_invalid_ascend_payload_before_copy(self):
        self.make("ascend")
        (self.build / "lib/libflagcx.so").write_bytes(b"native library fixture")
        builder = self.wheel_builder("ascend")
        cube = self.build / "lib/libflagcx_device.cube.bc"
        original = cube.read_bytes()
        for invalid in (None, b"tampered"):
            if invalid is None:
                cube.unlink()
            else:
                cube.write_bytes(invalid)
            with mock.patch.dict(os.environ, FLAGCX_BITCODE_ARCH=SPECS["ascend"][2]), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaises(subprocess.CalledProcessError):
                builder.build_extensions()
            self.assertFalse((self.directory / "wheel/flagcx/lib").exists())
            cube.write_bytes(original)

    def test_ascend_wheel_archive_and_installed_default_match_vec(self):
        # Use the real packaging method and the project's package-data rules;
        # only native/Torch compilation is substituted for this CPU fixture.
        self.make("ascend")
        (self.build / "lib/libflagcx.so").write_bytes(b"native library fixture")
        builder = self.wheel_builder("ascend")
        with mock.patch.dict(os.environ, FLAGCX_BITCODE_ARCH=SPECS["ascend"][2]), \
                contextlib.redirect_stdout(io.StringIO()):
            builder.build_extensions()
        installed = self.install_fixture_wheel()
        self.assertEqual((installed / "flagcx/lib/libflagcx_device.bc").read_bytes(),
                         (installed / "flagcx/lib/libflagcx_device.vec.bc").read_bytes())

    def install_fixture_wheel(self):
        (self.directory / "src/flagcx/__init__.py").touch()
        setup_call = next(node.value for node in ast.parse((ROOT / "setup.py").read_text()).body
                          if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                          and isinstance(node.value.func, ast.Name) and node.value.func.id == "setup")
        keywords = {item.arg: ast.literal_eval(item.value) for item in setup_call.keywords
                    if item.arg in ("package_dir", "packages", "package_data")}
        fixture = self.directory / "setup.py"
        fixture.write_text("from setuptools import setup\nsetup(name='flagcx', version='0.0.0', **" +
                           repr(keywords) + ")\n")
        result = subprocess.run([sys.executable, str(fixture), "bdist_wheel"],
                                cwd=self.directory, capture_output=True, text=True)
        if result.returncode and "invalid command 'bdist_wheel'" in result.stderr:
            self.skipTest("wheel build command is unavailable in this test environment")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        archive = next((self.directory / "dist").glob("*.whl"))
        with zipfile.ZipFile(archive) as wheel:
            record = next(name for name in wheel.namelist() if name.endswith(".dist-info/RECORD"))
            recorded = {row[0] for row in csv.reader(io.StringIO(wheel.read(record).decode()))}
            metadata = json.loads(wheel.read("flagcx/lib/.flagcx_device_build.json"))
            for name, expected in metadata["files"].items():
                member = "flagcx/" + name
                self.assertIn(member, recorded)
                self.assertEqual(hashlib.sha256(wheel.read(member)).hexdigest(), expected)
        installed = self.directory / "installed"
        result = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index",
                                 "--no-compile", "--disable-pip-version-check", "--target", str(installed),
                                 str(archive)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for name, expected in metadata["files"].items():
            artifact = installed / "flagcx" / name
            self.assertFalse(artifact.is_symlink())
            self.assertEqual(hashlib.sha256(artifact.read_bytes()).hexdigest(), expected)
        return installed

    @unittest.skipUnless(shutil.which("c++"), "C++ preprocessor required")
    def test_nvidia_wheel_preserves_nested_headers_and_cleans_backend_changes(self):
        outside = self.directory / "outside"
        outside.mkdir()
        (outside / "keep.cuh").write_text("preserve outside directory\n")
        for base in (self.directory / "wheel", self.directory / "src"):
            include = base / "flagcx/include"
            include.mkdir(parents=True)
            (include / "devnet").symlink_to(outside, target_is_directory=True)
            (include / "device_api").symlink_to("missing", target_is_directory=True)
        variants = (("nvidia", "-DFLAGCX_COMM_TRAITS_DEFAULT -DFLAGCX_USE_XPU_NETIO"),
                    ("nvidia", "-DFLAGCX_COMM_TRAITS_DEFAULT"),
                    ("nvidia", "-DFLAGCX_COMM_TRAITS_SHMEM"),
                    ("metax", "-DUSE_METAX_ADAPTOR"), ("nvidia", ""))
        for platform, flags in variants:
            with self.subTest(platform=platform, flags=flags):
                arch = SPECS[platform][2] if flags else ""
                if flags:
                    self.make(platform, {"ADAPTOR_FLAG": "-DUSE_" + platform.upper() + "_ADAPTOR " + flags})
                (self.build / "lib/libflagcx.so").write_bytes(b"native library fixture")
                builder = self.wheel_builder(platform)
                with mock.patch.dict(os.environ, FLAGCX_BITCODE_ARCH=arch, COMPILE_KERNEL="1"), \
                        contextlib.redirect_stdout(io.StringIO()):
                    builder.build_extensions()
                expected = set()
                if flags:
                    metadata = json.loads((self.build / "lib/.flagcx_device_build.json").read_text())
                    expected = {name[len("include/"):] for name in metadata["files"]
                                if name.startswith("include/")}
                for base in (self.directory / "wheel", self.directory / "src"):
                    package = base / "flagcx"
                    include = package / "include"
                    self.assertEqual({str(path.relative_to(include)) for path in include.rglob("*")
                                      if path.is_file()}, expected)
                    self.assertFalse(any(path.is_symlink() for path in include.rglob("*")))
                    if flags:
                        for name in expected:
                            self.assertEqual(hashlib.sha256((include / name).read_bytes()).hexdigest(),
                                             metadata["files"]["include/" + name])
                    if platform == "nvidia" and flags:
                        result = self.nvidia_consumer(include, flags)
                        self.assertEqual(result.returncode, 0, result.stderr)
                if "FLAGCX_USE_XPU_NETIO" in flags:
                    installed = self.install_fixture_wheel()
                    include = installed / "flagcx/include"
                    self.check_ir_v2_barrier_consumer(include)
                    result = self.nvidia_consumer(include, flags)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    (include / "device_api/devnet/nvidia_xpu_netio_platform.cuh").unlink()
                    self.assertNotEqual(self.nvidia_consumer(include, flags).returncode, 0)
        self.assertEqual((outside / "keep.cuh").read_text(), "preserve outside directory\n")
        self.assertEqual({path.name for path in outside.iterdir()}, {"keep.cuh"})

    def test_wheel_payload_follows_last_architecture_and_backend(self):
        builder = self.wheel_builder()
        for arch, backend in (("sm_80", "DEFAULT"), ("sm_90", "CCL"), ("sm_80", "SHMEM")):
            self.make("nvidia", {"BITCODE_LIB_ARCH": arch,
                                "ADAPTOR_FLAG": "-DUSE_NVIDIA_ADAPTOR -DFLAGCX_COMM_TRAITS_" + backend})
            (self.build / "lib/libflagcx.so").write_bytes(b"native library fixture")
            with mock.patch.dict(os.environ, FLAGCX_BITCODE_ARCH=arch, COMPILE_KERNEL="1"), \
                    contextlib.redirect_stdout(io.StringIO()):
                builder.build_extensions()
            for base in (self.directory / "wheel", self.directory / "src"):
                package = base / "flagcx"
                self.assertEqual((package / "lib/libflagcx_device.bc").read_bytes(),
                                 (self.build / "lib/libflagcx_device.bc").read_bytes())
                names = (self.build / "include/.flagcx_device_headers").read_text().splitlines()
                include = package / "include"
                self.assertEqual({str(p.relative_to(include)) for p in include.rglob("*")
                                  if p.is_file()}, set(names))
                self.assertTrue((package / "lib/.flagcx_device_build.json").exists())


if __name__ == "__main__":
    unittest.main()
