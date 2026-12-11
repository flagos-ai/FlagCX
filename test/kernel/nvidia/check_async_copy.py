#!/usr/bin/env python3
"""Check the NVIDIA byte-copy contract for every target of the selected NVCC."""

import argparse
import itertools
from pathlib import Path
import re
import shlex
import subprocess
import tempfile


def run(command):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            universal_newlines=True)
    if result.returncode:
        raise RuntimeError(" ".join(command) + "\n" + result.stdout)
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", required=True)
    parser.add_argument("--gencode", default="")
    parser.add_argument("flags", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    nvcc = shlex.split(args.compiler)
    flags = args.flags[1:] if args.flags[:1] == ["--"] else args.flags
    version = run(nvcc + ["--version"])
    print(version.strip(), flush=True)
    major, minor = map(int, re.search(r"release (\d+)\.(\d+)", version).groups())
    virtual = set(run(nvcc + ["--list-gpu-arch"]).split())
    real = set(run(nvcc + ["--list-gpu-code"]).split())
    if not virtual or not real:
        raise RuntimeError("NVCC returned an empty target list")
    # The list options omit architecture-/family-specific variants. Preserve
    # variants advertised by --help and targets explicitly requested by gencode.
    help_text = run(nvcc + ["--help"])
    virtual.update(re.findall(r"'(compute_\d+[af])'", help_text))
    real.update(re.findall(r"'(sm_\d+[af])'", help_text))
    configured = re.findall(r"\b(compute|sm)_(\d+[af]?)\b", args.gencode)
    for prefix, arch in configured:
        (virtual if prefix == "compute" else real).add(prefix + "_" + arch)
    targets = {name.split("_")[1] for name in virtual | real}
    print("Project gencode:", args.gencode, flush=True)
    print("Virtual targets:", " ".join(sorted(virtual)), flush=True)
    print("Native targets:", " ".join(sorted(real)), flush=True)
    common_flags = ["-DUSE_NVIDIA_ADAPTOR", "-DFLAGCX_COMM_TRAITS_DEFAULT",
                     "-DFLAGCX_FORCE_DEFAULT_PATH", "-DCOMPILE_KERNEL"] + flags
    common = nvcc + ["-std=c++17"] + common_flags
    ordinary = ("cp.async.ca.shared.global", "cp.async.commit_group;", "cp.async.wait_group 0;")
    bulk = ("cp.async.bulk.global.shared::cta.bulk_group", "cp.async.bulk.commit_group;",
            "cp.async.bulk.wait_group 0;")
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "probe.cu"
        ptx = source.with_suffix(".ptx")
        cubin = source.with_suffix(".cubin")

        def write(body):
            source.write_text('#include "device_api/platform_traits.h"\n'
                              'using PT = PlatformTraits<NvidiaPlatform>;\n'
                              'constexpr auto G = flagcxDeviceMemoryGlobal;\n'
                              'constexpr auto S = flagcxDeviceMemoryScratchpad;\n'
                              'constexpr auto L = flagcxDeviceMemoryLocal;\n'
                              'extern "C" __global__ void probe(void *d, const void *s) {\n'
                              + body + '\n}\n')

        def positive(arch, body, required=(), forbidden=()):
            write(body)
            run(common + ["-ptx", "-arch=compute_" + arch, str(source), "-o", str(ptx)])
            code = ptx.read_text()
            if any(s not in code for s in required) or any(s in code for s in forbidden):
                raise RuntimeError("unexpected PTX for compute_" + arch + ": " + body)
            if "sm_" + arch in real:
                run(nvcc + ["-cubin", "-arch=sm_" + arch, str(ptx), "-o", str(cubin)])

        def reject(arch, body, diagnostic, compiler=common):
            write(body)
            result = subprocess.run(compiler + ["-ptx", "-arch=compute_" + arch,
                                    str(source), "-o", str(ptx)], stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, universal_newlines=True)
            if not result.returncode or diagnostic not in result.stdout:
                raise RuntimeError("expected " + diagnostic + " on compute_" + arch +
                                   " for " + body + "\n" + result.stdout)

        null_copy_sync = "PT::CoopOps::copyBytes<G,S>(PT::CoopBlock{}, nullptr, nullptr, 0);"
        sync = "PT::Intrin::copyBytes<G,G>(d,s,64);\n" + null_copy_sync
        if (major, minor) == (12, 8):
            for arch, standard in itertools.product(("80", "90"), ("c++11", "c++14", "c++17")):
                compiler = nvcc + ["-std=" + standard] + common_flags
                write(null_copy_sync)
                run(compiler + ["-cubin", "-arch=sm_" + arch, str(source), "-o", str(cubin)])
                reject(arch, "PT::CoopOps::copyBytes<G,S>(PT::CoopBlock{},s,s,16);",
                       "const void", compiler)
                print(f"PASS sync copyBytes sm_{arch} {standard}: nullptr and const destination",
                      flush=True)
        if major < 13:
            # Host consumers can include the traits without enabling C++17.
            write(sync)
            header = source.read_text().split('extern "C"')[0]
            host = source.with_suffix(".cpp")
            host.write_text(header)
            run(nvcc + ["-std=c++14", "-Xcompiler=-Werror",
                        "-DUSE_NVIDIA_ADAPTOR", *flags, "-c", str(host),
                        "-o", str(source.with_suffix(".o"))])
            # NVCC diagnoses device-side "if constexpr" separately from the
            # host compiler. Turn its C++17-extension diagnostic into an error.
            arch = "compute_80" if "compute_80" in virtual else sorted(virtual)[-1]
            run(nvcc + ["-std=c++14", "--diag-error", "2912", "-ptx", "-arch=" + arch,
                        "-DUSE_NVIDIA_ADAPTOR", *flags, str(source), "-o", str(ptx)])
        if args.gencode:
            write(sync)
            run(common + shlex.split(args.gencode) + ["--fatbin", str(source),
                                                      "-o", str(source.with_suffix(".fatbin"))])
        ordered = sorted(targets, key=lambda a: (int(a.rstrip("af")), a))
        for arch in ordered:
            level = int(arch.rstrip("af"))
            if level < 60:
                # Some libcu++ versions reject <cuda/atomic> for pre-Pascal
                # targets even though NVCC still advertises those targets.
                source.write_text("#include <cuda/atomic>\n")
                control = subprocess.run(common + ["-ptx", "-arch=compute_" + arch,
                                         str(source), "-o", str(ptx)], stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, universal_newlines=True)
                if control.returncode:
                    diagnostic = "CUDA atomics are only supported for sm_60"
                    if diagnostic not in control.stdout:
                        raise RuntimeError(control.stdout)
                    reject(arch, sync, diagnostic)
                    print("UNSUPPORTED compute_" + arch + ": " + diagnostic,
                          flush=True)
                    continue
            positive(arch, sync)
            for pair, minimum, required, forbidden in (
                    ("G,S", 80, ordinary, bulk), ("S,G", 90, bulk, ordinary)):
                operations = (
                    f"PT::Intrin::copyBytesAsync<{pair}>(d,s,64);",
                    f"PT::Intrin::commitAsync<{pair}>();",
                    f"PT::Intrin::waitAsync<{pair}>();",
                )
                if level >= minimum and (pair == "G,S" or major >= 12):
                    null_copy = (f"PT::CoopOps::copyBytesAsync<{pair}>"
                                 "(PT::CoopBlock{}, nullptr, nullptr, 0);")
                    positive(arch, "\n".join((*operations, null_copy)), required, forbidden)
                else:
                    error = "requires sm_80" if level < 80 else "requires sm_90"
                    if level >= 90:
                        error = "requires CUDA 12"
                    for operation in operations:
                        reject(arch, operation, error)
            print("PASS compute_" + arch + (" + sm_" + arch if "sm_" + arch in real else
                  " (PTX only)") + f" | async load={level >= 80} store={level >= 90 and major >= 12}", flush=True)

        arch = ordered[-1]
        for src, dst in itertools.product("LSG", repeat=2):
            if (src, dst) in (("G", "S"), ("S", "G")):
                continue
            for caller, coop in (("Intrin", ""), ("CoopOps", "PT::CoopBlock{}, ")):
                reject(arch, f"PT::{caller}::copyBytesAsync<{src},{dst}>({coop}d,s,64);",
                       "async copy supports")
            for op in ("commitAsync", "waitAsync"):
                reject(arch, f"PT::Intrin::{op}<{src},{dst}>();", "async copy supports")
        for op in ("commitAsync", "waitAsync"):
            reject(arch, f"PT::Intrin::{op}();", op)
        for signature in ("copyBytes", "copyBytes<G,G>", "copyBytesAsync<G,S>"):
            reject(arch, f"PT::Intrin::{signature}(s,s,16);", "const void")
        for op in ("copyBytes", "copyBytesAsync"):
            reject(arch, f"PT::CoopOps::{op}<G,S>(PT::CoopBlock{{}},s,s,16);", "const void")
        print("PASS direction, completion and const-destination checks", flush=True)


if __name__ == "__main__":
    main()
