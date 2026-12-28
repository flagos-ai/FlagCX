"""Compile production flush bodies against deterministic pending transports."""
import argparse
from pathlib import Path
import shlex
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
API = ROOT / "flagcx/adaptor/include/device_api"
DEFAULT = API / "default_comm_traits.h"


def function(path, marker):
    text = path.read_text()
    start = text.index(marker)
    # The closing brace of each method is at the declaration indentation.
    line = text[text.rfind("\n", 0, start) + 1:start]
    indent = line[:len(line) - len(line.lstrip())]
    end = text.index("\n" + indent + "}", start)
    return text[start:end + len(indent) + 2] + "\n"


def check(cxx, directory):
    def write(name, body):
        (directory / (name + ".inc")).write_text(body)

    write("wrapper", function(API / "flagcx_device_core.h", "void flush("))
    write("ir", "void " + function(
        ROOT / "bindings/ir/flagcx_device_unified_ir_impl.h", "flagcxDevFlush("))
    write("proxy", function(DEFAULT, "static flagcxResult_t fifoFlush("))
    xshmem = API / "xshmem_comm_traits.h"
    write("scope", "template<class Coop> " + function(xshmem, "bool usesCluster(") +
          "template<class Coop> " + function(xshmem, "void quietForCoop("))
    write("dispatch", function(DEFAULT, "struct FlushOp {") + ";\n" +
          "template<class Coop> void " + function(DEFAULT, "proxyFlush(Coop"))
    write("gda", function(API / "devnet/nvidia_xpu_netio_gda.h",
                          "static void flush(DefaultNetContext"))
    for backend in ("proxy", "gda", "nccl", "ppu_pccl", "eccl", "nvshmem",
                    "xshmem", "dushmem", "aclshmem", "ipc"):
        source = DEFAULT if backend in ("proxy", "gda", "ipc") else (
            API / (backend + "_comm_traits.h"))
        write("provider", "template<class Coop> void " +
              function(source, "flush(Coop"))
        exe = directory / backend
        subprocess.run(shlex.split(cxx) + [
            "-std=c++11", "-I", str(directory), "-DMODEL_" + backend.upper(),
            str(HERE / "test_flush_completion.cpp"), "-o", str(exe)
        ], check=True)
        for case in (("S26",) if backend == "ipc" else ("K16", "S26")):
            modes = ["normal", "bypass"]
            if backend == "xshmem":
                modes.append("cluster")
            if backend == "dushmem":
                modes.append("acquire")
            if case == "S26" and backend == "proxy":
                modes.extend(["not-ready", "no-context"])
            if backend != "ipc":
                modes.append("no-drain")
            if case == "S26":
                modes.append("no-fence")
            for mode in modes:
                run = subprocess.run([str(exe), case, mode], timeout=10,
                                     capture_output=True, text=True)
                fence_only = backend == "ipc" or mode == "no-fence"
                expected = (0, "") if mode not in ("bypass", "no-drain", "no-fence") else (
                    42, "missing fence\n" if fence_only else "pending request\n")
                if (run.returncode, run.stderr) != expected:
                    raise RuntimeError((backend, case, mode, run.returncode, run.stderr))
            print("HOST MODEL", backend, case, *modes, "PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cxx", default="c++")
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args().cxx, Path(tmp))
