"""Exercise repository Makefiles in isolation. Only external tools and SDKs are fake."""
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from .device_build_matrix import NATIVE
else:
    from device_build_matrix import NATIVE

ROOT = Path(__file__).resolve().parents[2]

COMPILER = r'''
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
if "-o" not in args:
    if "--version" in args:
        print("Fixture 1.0")
    sys.exit(0)
out = Path(args[args.index("-o")+1]).resolve()
inputs = [Path(a) for a in args if not a.startswith("-") and
          Path(a).suffix in (".o", ".mubin", ".cu", ".cpp", ".cc", ".hip", ".mu", ".asc", ".xpu", ".tops")
          and Path(a).resolve() != out]
assert (inputs or "-" in args) and all(p.is_file() for p in inputs), (args, inputs)
assert not any(a.endswith(".config") or "config_force" in a for a in args), args
entry = dict(output=str(out), args=args, compiler=sys.argv[0],
             failed=os.getenv("FAIL_OUTPUT") == out.name)
fd = os.open(os.environ["CALL_LOG"], os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
os.write(fd, (json.dumps(entry) + "\n").encode())
os.close(fd)
if entry["failed"]:
    if os.getenv("PARTIAL_WRITE"):
        out.write_text("truncated")
    sys.exit(1)
if "-MMD" in args or "-MD" in args:
    dep = Path(args[args.index("-MF")+1]) if "-MF" in args else out.with_suffix(".d")
    dep.write_text(str(out) + ": " + str(inputs[0]) + " " + os.getenv("EXTRA_DEP", "") + "\n")
out.write_text(json.dumps(entry))
if "FLAGCX_TEST_MTIME_NS" in os.environ:
    stamp = int(os.environ["FLAGCX_TEST_MTIME_NS"])
    os.utime(out, ns=(stamp, stamp))
'''


class KernelBuildCase(unittest.TestCase):
    platform = "ppu"

    def setUp(self):
        self.maxDiff = None
        self.make = shutil.which("make")
        if not self.make or "GNU Make" not in subprocess.check_output(
                [self.make, "--version"], text=True):
            self.skipTest("GNU Make required")
        sandbox = tempfile.TemporaryDirectory(dir=os.environ.get("PPU_MAKE_TEST_TMPDIR"))
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name).resolve()
        self.project = self.root / "project"
        for name in ("makefiles", "test/kernel", "test/unittest/device_api", "test/unittest/shmem_adaptor", "test/fixtures",
                     "test/include", "flagcx", "bindings/ir"):
            shutil.copytree(ROOT / name, self.project / name, symlinks=True,
                            ignore=shutil.ignore_patterns("build", "__pycache__", ".git"))
        for name in ("test/make.inc", "test/tools.cc"):
            shutil.copy2(ROOT / name, self.project / name)
        sdk = self.root / "sdk"
        for stub in ("include/pccl_device.h", "include/nccl_device.h", "lib/libdushmem_device.a",
                     "lib/libnvshmem_device.a", "lib/linux/trap_handler.o"):
            (sdk / stub).parent.mkdir(parents=True, exist_ok=True)
            (sdk / stub).touch()
        (sdk / "include/nccl.h").write_text("#define NCCL_MAJOR 2\n#define NCCL_MINOR 29\n")
        self.log = self.root / "compiler.jsonl"
        self.compiler = self.root / "fake-compiler"
        self.alternate_compiler = self.root / "fake-compiler-alt"
        for compiler in (self.compiler, self.alternate_compiler):
            compiler.write_text(f"#!{sys.executable}\n" + COMPILER)
            compiler.chmod(0o700)
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("USE_", "MAKE", "DEVICE_", "FLAGCX_")) and k not in
                    ("MFLAGS", "PPU_HGCC_ARCH", "FORCE_DEFAULT_PATH", "FAIL_OUTPUT", "EXTRA_DEP")}
        self.env["CALL_LOG"] = str(self.log)

    @property
    def kernel(self):
        return self.project / "test/kernel" / NATIVE[self.platform].directory

    def _command(self, scope, config=None, targets=None):
        spec = NATIVE[self.platform]
        parent = scope == "parent"
        directory = {"parent": self.project / "test/unittest/device_api",
                     "dispatch": self.project / "test/kernel", "leaf": self.kernel}[scope]
        sdk = str(self.root / "sdk")
        values = {
            "USE_" + self.platform.upper(): 1, "COMPILE_KERNEL": 1,
            "DEVICE_API_BACKEND": spec.backends[0], spec.compiler: str(self.compiler),
            "CXX": str(self.compiler), "CCL_HOME": sdk, "PCCL_HOME": sdk,
            "PPU_HGCC_ARCH": "ppu_10", "PPU_SDK_ROOT": sdk, "SHMEM_HOME": sdk,
            "MPI_HOME": self.root / "mpi", "MUSA_DEVICE_LD": self.compiler,
            "MUSA_RESOURCE_DIR": sdk, "MUSA_TEST_CXX_ISYSTEM": "",
        }
        if self.platform == "ppu":
            values["BUILDDIR"] = self.root / "host" if parent else self.kernel / "build"
        values.update(config or {})
        return ([self.make, "--no-print-directory", "-j4", "-C", str(directory)]
                + [f"{k}={v}" for k, v in values.items()]
                + (targets if targets is not None else ["mpi" if parent else "all"]))

    def _build(self, scope, config=None, targets=None, success=True):
        self.log.write_text("")
        result = subprocess.run(self._command(scope, config, targets), env=self.env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
        self.last_output = result.stdout
        self.assertEqual(result.returncode == 0, success, result.stdout)
        entries = [json.loads(line) for line in self.log.read_text().splitlines()]
        if "FAIL_OUTPUT" in self.env:
            self.assertTrue(any(e["failed"] for e in entries), "failure never injected: " + result.stdout)
        return entries

    def _assert_outputs(self, entries, names):
        self.assertEqual(Counter(Path(e["output"]).name for e in entries), Counter(names),
                         self.last_output)
