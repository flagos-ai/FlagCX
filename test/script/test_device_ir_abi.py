"""Link an independent v2 consumer with the actual IR wrappers on the host."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

if __package__:
    from .test_default_net_put import HOST_PLATFORM, ROOT
else:
    from test_default_net_put import HOST_PLATFORM, ROOT


# a00e0806, LP64 host model. SDK-specific address spaces and the Ascend
# suffixes are independently checked by the platform bitcode tests.
FROZEN = (ROOT / "test/unittest/device_api/ir_v2_abi.txt").read_text().splitlines()
NAMES = [line.split("@")[1].split("(")[0] for line in FROZEN]
CLANG = shutil.which("clang++")
LINK = Path(CLANG).with_name("llvm-link") if CLANG else None
LAYOUT = r"""
static_assert(FLAGCX_DEVICE_IR_ABI_VERSION == 2, "v2 consumer");
static_assert(sizeof(flagcxDevComm) == 472 && alignof(flagcxDevComm) == 8, "comm");
static_assert(offsetof(flagcxDevComm, _signalCount) == 440 &&
              offsetof(flagcxDevComm, _counterCount) == 444 &&
              offsetof(flagcxDevComm, _contextCount) == 448 &&
              offsetof(flagcxDevComm, _nInterPeers) == 452 &&
              offsetof(flagcxDevComm, _netContexts) == 456 &&
              offsetof(flagcxDevComm, _gridBarrierState) == 464, "comm fields");
static_assert(sizeof(flagcxDevMem) == 120 && alignof(flagcxDevMem) == 8 &&
              offsetof(flagcxDevMem, _rawPtr) == 112, "mem");
static_assert(sizeof(flagcxDevNet) == 512 && alignof(flagcxDevNet) == 8, "net");
static_assert(sizeof(flagcxCoopAny) == 24 && FLAGCX_COOP_THREAD == 0 &&
              FLAGCX_COOP_WARP == 1 && FLAGCX_COOP_BLOCK == 2, "coop");
static_assert(FLAGCX_TEAM_INTRA == 0 && FLAGCX_TEAM_INTER == 1 &&
              FLAGCX_TEAM_WORLD == 2, "team");
"""


def signatures(ir):
    # Ignore SSA names, optimization attributes and LLVM's typed pointer
    # spelling. Keep widths, address spaces, calling convention and extensions.
    for line in ir.splitlines():
        if not re.match(r"^(define|declare) .*@flagcx\w+\(", line):
            continue
        head = line[:line.rindex(")") + 1]
        head = re.sub(r"^(define|declare) (?:dso_local )?", "declare ", head)
        head = re.sub(r" (?:noundef|%[0-9]+)\b", "", head)
        yield head.replace("i8*", "ptr")


class DeviceIrV2(unittest.TestCase):
    def test_export_set(self):
        self.assertEqual(148, len(set(NAMES)))
        self.assertCountEqual(NAMES, (ROOT / "bindings/ir/public_symbols.txt").read_text().splitlines())

    @unittest.skipUnless(CLANG, "Clang required for bitcode")
    def test_host_abi(self):
        api = ROOT / "flagcx/adaptor/include/device_api"
        paths = (ROOT / "flagcx/include", api.parent, api, ROOT / "bindings/ir")
        flags = ["-DFLAGCX_DEVICE_COMPILE=1", "-D__clang_llvm_bitcode_lib__",
                 "-DFLAGCX_COMM_TRAITS_DEFAULT", "-Wno-invalid-offsetof",
                 *[f"-I{p}" for p in paths]]
        refs = "".join(f"auto use_{name} = &{name};\n" for name in NAMES)
        with tempfile.TemporaryDirectory() as tmp:
            def compile_ir(name, source, includes):
                path = Path(tmp) / (name + ".ll")
                subprocess.run([CLANG, "-std=c++11", "-x", "c++", "-", "-S",
                                "-emit-llvm", *includes, "-o", path],
                               input=source, text=True, cwd=tmp, check=True)
                self.assertCountEqual(list(signatures(path.read_text())), FROZEN)
                return path

            compile_ir("current", HOST_PLATFORM + """
#include "flagcx_device_wrapper.h"
#include "flagcx_device_scalar_ir.h"
#include "flagcx_device_unified_ir.h"
""" + LAYOUT + refs, flags)
            impl = compile_ir("provider", HOST_PLATFORM +
                              '#include "flagcx_device_wrapper_impl.h"\n' + LAYOUT, flags)
            # Compile independently, without the source tree or any FlagCX header.
            types = {"ptr": "void*", "i32": "int", "i64": "unsigned long long",
                     "i1 zeroext": "bool", "void": "void"}
            source = ""
            for name, line in zip(NAMES, FROZEN):
                args = line.split("(")[1][:-1]
                params = ",".join(types[a] for a in args.split(", ") if a)
                source += f'extern "C" {types[line.split()[1]]} {name}({params});\n'
            source += "void *probe(void *m) { return flagcxGetLocalPointerS(m, 4294967313ULL); }"
            consumer = compile_ir("consumer", source + refs, [])
            if not LINK.is_file():
                self.skipTest("matching llvm-link unavailable after signature checks")
            linked = subprocess.check_output([LINK, "-S", consumer, impl, "-o", "-"], text=True)
            self.assertNotRegex(linked, r"(?m)^declare .*@flagcx")
            self.assertIn("4294967313", linked)
            self.assertCountEqual(list(signatures(linked)), FROZEN)
