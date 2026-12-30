import os
import sys
import subprocess
import shutil
import multiprocessing

# Disable auto load flagcx when setup
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

# Disable build isolation for torch dependency
if "PIP_NO_BUILD_ISOLATION" not in os.environ:
    os.environ["PIP_NO_BUILD_ISOLATION"] = "1"

from setuptools import setup

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PLUGIN_DIR = os.path.join(ROOT_DIR, "plugin", "torch")

# Make the shared helper importable
sys.path.insert(0, PLUGIN_DIR)

from _build_config import (
    ADAPTOR_MAP,
    ADAPTOR_TO_MAKE_FLAG,
    detect_adaptor,
    torch_cxx_standard,
    get_device_config,
    get_device_rpath_dirs,
    get_ext_classes,
    resolve_torch_backend,
)

try:
    from _version_scheme import version_scheme
except ImportError as exc:
    # --no-build-isolation (the documented install path) skips [build-system]
    # requires, and setuptools would then silently build a 0.0.0 artifact.
    raise SystemExit(
        "setuptools_scm is required to build FlagCX from a git checkout; "
        "install it with: pip install 'setuptools_scm>=8'"
    ) from exc

# ---------------------------------------------------------------------------
# Adaptor & torch detection
# ---------------------------------------------------------------------------

adaptor = detect_adaptor()
print(f"[flagcx] Using {adaptor} adaptor")

adaptor_flag = ADAPTOR_MAP[adaptor]
adaptor_make_flag = ADAPTOR_TO_MAKE_FLAG[adaptor]
torch_backend = resolve_torch_backend(adaptor)
torch_backend_flags = list(torch_backend.compile_flags)
print(f"[flagcx] Using {torch_backend.name} torch backend")

# ---------------------------------------------------------------------------
# Extension sources and include dirs
# ---------------------------------------------------------------------------

sources = [
    os.path.join("plugin", "torch", "flagcx", "src", "runtime_flagcx.cpp"),
    os.path.join("plugin", "torch", "flagcx", "src", "backend_flagcx.cpp"),
    os.path.join("plugin", "torch", "flagcx", "src", "utils_flagcx.cpp"),
]

VENDORED_JSON_INCLUDE_DIR = os.path.join(
    ROOT_DIR, "third-party", "json", "single_include"
)
JSON_INCLUDE_DIR = os.environ.get("JSON_INCLUDE_DIR") or VENDORED_JSON_INCLUDE_DIR

include_dirs = [
    os.path.join(PLUGIN_DIR, "flagcx", "include"),
    os.path.join(ROOT_DIR, "flagcx", "include"),
    os.path.join(ROOT_DIR, "flagcx", "runner", "include"),
    JSON_INCLUDE_DIR,
]

# Will be updated in build_ext to point at the built libflagcx.so
library_dirs = []
libs = ["flagcx"]

# Add device-specific paths
dev_includes, dev_libdirs, dev_libs = get_device_config(
    adaptor_flag, torch_backend
)
include_dirs += dev_includes
library_dirs += dev_libdirs
libs += dev_libs

# ---------------------------------------------------------------------------
# Build extension classes
# ---------------------------------------------------------------------------

CppExtension, BuildExtension = get_ext_classes(adaptor_flag, torch_backend)

# ---------------------------------------------------------------------------
# Custom build_ext: run make first, then build torch extension
# ---------------------------------------------------------------------------

if BuildExtension is not None:
    class BuildExtWithMake(BuildExtension):
        def build_extensions(self):
            # -- Step 0: Resolve nlohmann-json headers --
            json_header = os.path.join(JSON_INCLUDE_DIR, "nlohmann", "json.hpp")
            if (
                JSON_INCLUDE_DIR == VENDORED_JSON_INCLUDE_DIR
                and not os.path.isfile(json_header)
            ):
                print("[flagcx] Initializing git submodules ...")
                subprocess.check_call(
                    ["git", "submodule", "update", "--init", "--recursive"],
                    cwd=ROOT_DIR,
                )
            if not os.path.isfile(json_header):
                raise RuntimeError(
                    f"nlohmann/json.hpp not found under JSON_INCLUDE_DIR={JSON_INCLUDE_DIR}"
                )

            # -- Step 1: Build libflagcx.so, optionally with device bitcode --
            bitcode_arch = os.environ.get("FLAGCX_BITCODE_ARCH", "")
            bitcode_platforms = {
                name: name for name in
                ("nvidia", "iluvatar", "du", "musa", "ppu", "metax", "enflame", "ascend")
            }
            bitcode_platforms["klx"] = "kunlunxin"
            if bitcode_arch and adaptor not in bitcode_platforms:
                raise RuntimeError(
                    "FLAGCX_BITCODE_ARCH is set but this build is for the "
                    f"{adaptor} adaptor, which has no wheel bitcode build route"
                )
            requested_kernel_mode = os.environ.get("COMPILE_KERNEL", "")
            if bitcode_arch and requested_kernel_mode not in ("", "1"):
                raise RuntimeError(
                    "Device bitcode requires COMPILE_KERNEL=1 so libflagcx.so "
                    "creates device net contexts"
                )

            build_dir = os.path.join(ROOT_DIR, "build")
            lib_dir = os.path.join(build_dir, "lib")

            p2p_engine = os.environ.get("USE_SHARED_P2P_ENGINE", "1")
            if p2p_engine not in ("0", "1"):
                raise RuntimeError("USE_SHARED_P2P_ENGINE must be 0 or 1")
            make_args = [
                f"USE_SHARED_P2P_ENGINE={p2p_engine}",
                f"BUILDDIR={build_dir}",
                f"{adaptor_make_flag}=1",
                f"JSON_INCLUDE_DIR={JSON_INCLUDE_DIR}",
            ]

            # Forward additional env vars to make
            env_to_make = [
                "DEVICE_HOME", "CCL_HOME", "HOST_CCL_HOME", "MPI_HOME", "UCX_HOME",
                "XTDK_HOME", "SHMEM_HOME", "GDA_PROVIDER_HOME", "USE_XPUNETIO",
                "DEVICE_API_BACKEND", "FORCE_DEFAULT_PATH",
                "USE_GLOO", "USE_BOOTSTRAP", "USE_MPI", "USE_UCX", "USE_IBUC",
            ]
            for var in env_to_make:
                val = os.environ.get(var, "")
                if val:
                    make_args.append(f"{var}={val}")
            if bitcode_arch:
                make_args.append(f"DEVICE_BITCODE_ARCH={bitcode_arch}")
            elif requested_kernel_mode:
                make_args.append(f"COMPILE_KERNEL={requested_kernel_mode}")

            nproc = str(multiprocessing.cpu_count())
            target = "device_bitcode" if bitcode_arch else "all"
            make_cmd = ["make", "-C", ROOT_DIR, "-j", nproc]
            make_cmd += make_args + [target]
            print(f"[flagcx] Running: {' '.join(make_cmd)}")
            subprocess.check_call(make_cmd)

            src_so = os.path.join(lib_dir, "libflagcx.so")
            bitcode_bc = os.path.join(lib_dir, "libflagcx_device.bc") if bitcode_arch else ""
            if bitcode_bc:
                if not os.path.isfile(bitcode_bc):
                    raise RuntimeError(
                        "device_bitcode exited 0 but produced no "
                        f"{bitcode_bc}"
                    )
                import sys
                backend = os.environ.get("DEVICE_API_BACKEND", "").strip()
                subprocess.check_call([
                    sys.executable, os.path.join(ROOT_DIR, "tools", "device_ir_build_state.py"),
                    "verify", f"--build-dir={build_dir}",
                    f"--platform={bitcode_platforms[adaptor]}", f"--arch={bitcode_arch}",
                ] + ([f"--backend={backend}"] if backend else []))
                import json
                with open(os.path.join(lib_dir, ".flagcx_device_build.json"), encoding="utf-8") as file:
                    bitcode_manifest = json.load(file)

            # -- Step 2: Update library_dirs and rpath for the extension --
            for ext in self.extensions:
                if lib_dir not in ext.library_dirs:
                    ext.library_dirs.insert(0, lib_dir)
                # Set $ORIGIN/lib rpath so _C.so finds libflagcx.so in the
                # package's lib/ directory
                # Preserve device-specific rpaths so runtime linker can find device libs
                origin_rpath = "-Wl,-rpath,$ORIGIN/lib"
                dev_rpaths = [
                    "-Wl,-rpath," + d
                    for d in get_device_rpath_dirs(
                        adaptor_flag, dev_libdirs, torch_backend
                    )
                ]
                ext.extra_link_args = [
                    arg for arg in ext.extra_link_args
                    if not arg.startswith("-Wl,-rpath,")
                ]
                ext.extra_link_args.append(origin_rpath)
                ext.extra_link_args.extend(dev_rpaths)

            # -- Step 3: Build the torch C++ extension --
            super().build_extensions()

            # -- Step 4: Copy the built payload into the package --
            # Both trees, because `package_dir={"": "src"}` has setuptools
            # collect package_data from the source tree while a wheel is
            # assembled out of build_lib: a file in only one of them is a file
            # that ships or a file that imports, never both.
            #
            # All of it is data rather than an entry point, so nothing at import
            # time notices any of it is missing. Use the bitcode build's header
            # manifest so stale files from another backend cannot enter a wheel.
            payload = [src_so]
            headers = []
            if bitcode_bc:
                # The verifier certifies the complete platform-specific file
                # set, including both named Ascend modules and its vec alias.
                for name in sorted(bitcode_manifest["files"]):
                    path = os.path.join(build_dir, name)
                    if name.startswith("lib/"):
                        payload.append(path)
                    else:
                        headers.append(path)
                payload.append(os.path.join(lib_dir, ".flagcx_device_build.json"))

            for base in (self.build_lib, os.path.join(ROOT_DIR, "src")):
                dst_lib = os.path.join(base, "flagcx", "lib")
                os.makedirs(dst_lib, exist_ok=True)
                selected_names = {os.path.basename(path) for path in payload}
                for name in ("libflagcx_device.bc", "libflagcx_device.vec.bc",
                             "libflagcx_device.cube.bc", "libflagcx_device-vec.bc",
                             "libflagcx_device-cube.bc", ".flagcx_device_build.json"):
                    stale_bc = os.path.join(dst_lib, name)
                    if name not in selected_names and os.path.lexists(stale_bc):
                        os.remove(stale_bc)
                # Editable installs keep _C.so in-tree and reach the library
                # through its $ORIGIN/lib rpath, so the source tree is not a
                # convenience here — it is where the loader looks.
                for path in payload:
                    print(f"[flagcx] Copying {path} -> {dst_lib}")
                    destination = os.path.join(dst_lib, os.path.basename(path))
                    if os.path.islink(destination):
                        os.remove(destination)
                    # Wheel installers need not preserve symlinks. Flatten
                    # Ascend's default alias into an ordinary vec-content file.
                    shutil.copy2(path, dst_lib)
                dst_inc = os.path.join(base, "flagcx", "include")
                header_dir = os.path.join(build_dir, "include")
                selected_headers = {os.path.relpath(path, header_dir) for path in headers}
                if os.path.islink(dst_inc):
                    os.remove(dst_inc)
                # These directories contain generated consumer headers. Clean
                # nested exports too when switching backend/platform or
                # building a plain wheel; never follow old directory links.
                if os.path.isdir(dst_inc):
                    for directory, subdirs, files in os.walk(dst_inc, topdown=False):
                        for name in files:
                            existing = os.path.join(directory, name)
                            if (os.path.islink(existing) or
                                    (name.endswith((".h", ".cuh")) and
                                     os.path.relpath(existing, dst_inc) not in selected_headers)):
                                os.remove(existing)
                        for name in subdirs:
                            existing = os.path.join(directory, name)
                            if os.path.islink(existing):
                                os.remove(existing)
                            elif not os.listdir(existing):
                                os.rmdir(existing)
                if headers:
                    os.makedirs(dst_inc, exist_ok=True)
                    for path in headers:
                        destination = os.path.join(dst_inc, os.path.relpath(path, header_dir))
                        print(f"[flagcx] Copying {path} -> {destination}")
                        os.makedirs(os.path.dirname(destination), exist_ok=True)
                        if os.path.islink(destination):
                            os.remove(destination)
                        shutil.copy2(path, destination)
else:
    BuildExtWithMake = None

# ---------------------------------------------------------------------------
# Extension module
# ---------------------------------------------------------------------------

ext_modules = []
if CppExtension is not None:
    import torch
    module = CppExtension(
        name="flagcx._C",
        sources=sources,
        include_dirs=include_dirs,
        extra_compile_args={
            "cxx": [adaptor_flag, torch_cxx_standard(torch.__version__), "-fvisibility=hidden"]
            + torch_backend_flags
        },
        extra_link_args=[],
        library_dirs=library_dirs,
        libraries=libs,
    )
    ext_modules.append(module)

cmdclass = {}
if BuildExtWithMake is not None:
    cmdclass["build_ext"] = BuildExtWithMake

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

# Ensure build/ exists so egg_info can write there (via setup.cfg egg_base)
os.makedirs(os.path.join(ROOT_DIR, "build"), exist_ok=True)

setup(
    name="flagcx",
    author="The FlagOS contributors",
    author_email="contact@flagos.io",
    use_scm_version={
        "version_scheme": version_scheme,
        "local_scheme": "no-local-version",
    },
    description="FlagCX: A unified collective communication library",
    package_dir={"": "src"},
    packages=["flagcx"],
    package_data={"flagcx": ["lib/*.so", "lib/*.bc", "lib/.flagcx_device_build.json",
                             "include/*.h", "include/**/*.h", "include/*.cuh", "include/**/*.cuh"]},
    ext_modules=ext_modules,
    cmdclass=cmdclass,
    entry_points={"torch.backends": ["flagcx = flagcx:init"]},
)
