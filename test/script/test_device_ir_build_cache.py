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

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "tools/device_ir_build_state.py"
SPECS = {
    "nvidia": ("CLANG", "BITCODE_LIB_ARCH", "sm_80", "sm_90"),
    "du": ("HIP_CLANG", "BITCODE_LIB_ARCH", "gfx906", "gfx928"),
    "iluvatar": ("COREX_CLANG", "BITCODE_LIB_ARCH", "ivcore11", None),
    "musa": ("MCC", "MUSA_ARCH", "mp_31", "mp_32"),
    "ppu": ("PPU_CLANG", "BITCODE_LIB_ARCH", "ppu001", None),
    "metax": ("MXCC", "BITCODE_LIB_ARCH", "xcore1000", "xcore2000"),
    "kunlunxin": ("XPU_CLANG", "XPU_ARCH", "xpu3", None),
    "ascend": ("BISHENG", "ASCEND_SOC", "Ascend910_9382", "Ascend910B1"),
    "enflame": ("TOPSCC", "BITCODE_LIB_ARCH", "gcu400", "gcu410"),
}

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
compile_step = any('flagcx_device_wrapper_impl.h' in v for v in a)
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
        for symbol in symbols:
            if symbol and not symbol.startswith('#'):
                result = 'void'
                parameters = 'ptr addrspace(1) %p, i64 %n, i32 %i'
                if platform == 'kunlunxin':
                    if symbol in ('flagcxGetIntraPointerC', 'flagcxGetIntraPointerWithAccessC'):
                        result = 'ptr addrspace(1)'
                    if symbol == 'flagcxGetIntraPointerWithAccessC':
                        parameters += ', i32 %access'
                    if symbol == 'flagcxDevInit':
                        parameters = 'ptr addrspace(1) %p, ptr %localBuf'
                text += 'define ' + result + ' @' + symbol + suffix + '(' + parameters + ') {}\n'
        if core:
            text += '; __init_kfc_workspace_addr.' + core + '\n'
        return text
    if '-o' in a:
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
                self.make(platform)
                self.assertEqual(len(self.calls("compile")), before + 1)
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
        for index, failure in enumerate(("compile", "opt", "convert", "verify")):
            with self.subTest(failure=failure):
                changes = {"DEVICE_IR_SDK_REVISION": str(index)}
                result = self.make("metax", changes, failure=failure, check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.manifest().exists())
                count = len(self.calls("compile"))
                self.make("metax", changes)
                self.assertEqual(len(self.calls("compile")), count + 1)
                self.verify("metax", "xcore1000")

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
                result = self.make("nvidia", {"BUILDDIR": str(build),
                                   "ADAPTOR_FLAG": "-DUSE_NVIDIA_ADAPTOR " + flags}, target="headers")
                include = build / "include"
                self.assertTrue((include / "nvidia_ptx_memory.h").is_file())
                result = self.nvidia_consumer(include, flags)
                self.assertEqual(result.returncode, 0, result.stderr)
                # Prove the consumer actually traverses exported dependencies.
                required = ("device_api/devnet/nvidia_xpu_netio_platform.cuh"
                            if "FLAGCX_USE_XPU_NETIO" in flags else "nvidia_ptx_memory.h")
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
output= arch= previous= compile=0
for argument do
    case "$previous" in -o) output=$argument;; -arch) arch=$argument;; esac
    case "$argument" in
        --version) printf 'shell fixture 1\n'; exit 0;;
        -print-resource-dir) printf '/fixture/resource\n'; exit 0;;
        *flagcx_device_wrapper_impl.h) compile=1;;
        --offload-arch=*) arch=${argument#*=};;
    esac
    previous=$argument
done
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

    def test_wheel_new_adaptors_reach_bitcode_and_canonical_verifier(self):
        for adaptor, platform in (("ascend", "ascend"), ("klx", "kunlunxin")):
            with self.subTest(adaptor=adaptor):
                commands = []
                builder = self.wheel_builder(adaptor, commands.append)
                arch = SPECS[platform][2]
                # Existing Make rules provide the payload while the root call
                # is recorded to test argument forwarding independently.
                self.make(platform)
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
