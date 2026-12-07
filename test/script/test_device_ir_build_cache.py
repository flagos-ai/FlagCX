"""Exercise real Device IR Make rules with configuration-marked tool substitutes."""
import ast
import contextlib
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
import json, os, sys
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
if compile_step:
    arch = next((v.split('=',1)[1] for v in a if v.startswith(('--cuda-gpu-arch=', '--offload-arch=', '--ppu-arch=', '-offload-arch=', '--xpu-arch=', '--npu-soc='))), None)
    if '-arch' in a:
        arch = a[a.index('-arch') + 1]
    metadata = {'arch': arch, 'args': a}
    platform = os.environ['TEST_PLATFORM']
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
    if '-MF' in a:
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
                    ["make", "-qp", "-C", str(ROOT), "USE_ENFLAME=1",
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
                    ["make", "-qp", "-C", str(ROOT), "USE_ENFLAME=1",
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

    def test_wheel_payload_follows_last_architecture_and_backend(self):
        # Execute the packaging method; only native make/Torch compilation are
        # stubbed. IR rules and the payload validator run normally.
        definition = next(node for node in ast.walk(ast.parse((ROOT / "setup.py").read_text()))
                          if isinstance(node, ast.ClassDef) and node.name == "BuildExtWithMake")
        (self.directory / "tools").mkdir()
        shutil.copyfile(STATE, self.directory / "tools/device_ir_build_state.py")
        json_dir = self.directory / "json"
        (json_dir / "nlohmann").mkdir(parents=True)
        (json_dir / "nlohmann/json.hpp").touch()

        class Base:
            def build_extensions(self):
                pass

        def check_call(command):
            if command[0] != "make":
                subprocess.check_call(command)

        namespace = dict(BuildExtension=Base, ROOT_DIR=str(self.directory),
                         JSON_INCLUDE_DIR=str(json_dir), VENDORED_JSON_INCLUDE_DIR=str(json_dir),
                         adaptor="nvidia", adaptor_make_flag="USE_NVIDIA", os=os, shutil=shutil,
                         multiprocessing=multiprocessing, subprocess=SimpleNamespace(check_call=check_call))
        exec(compile(ast.Module(body=[definition], type_ignores=[]), "setup.py", "exec"), namespace)
        builder = namespace["BuildExtWithMake"]()
        builder.extensions = []
        builder.build_lib = str(self.directory / "wheel")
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
                self.assertEqual({p.name for p in (package / "include").iterdir()}, set(names))
                self.assertTrue((package / "lib/.flagcx_device_build.json").exists())


if __name__ == "__main__":
    unittest.main()
