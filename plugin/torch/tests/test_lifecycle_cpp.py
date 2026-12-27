"""Build/run the actual C++ backend with libtorch and a controlled runtime."""
import os
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
VENDOR_SDK_FIXTURES = ("METAX", "SUNRISE", "KUNLUNXIN", "MUSA")


class LifecycleCppTest(unittest.TestCase):
    def test_actual_backend_lifecycle(self):
        adaptors = {"vendor": ("NVIDIA", "ILUVATAR", *VENDOR_SDK_FIXTURES),
                    "flagos": ("METAX", "ENFLAME")}
        selected = os.environ.get("FLAGCX_TORCH_BACKEND")
        version = os.getenv("CONTRACT_TORCH")
        if version:
            adaptors["vendor"] = ["NVIDIA"]
            if version in ("2.10.0", "2.13.0"):
                adaptors["vendor"] += ["ILUVATAR", "METAX"]
            if version == "2.11.0":
                adaptors["vendor"].append("SUNRISE")
            if version == "2.9.0":
                adaptors["vendor"].append("KUNLUNXIN")
            if version in ("2.9.1", "2.13.0"):
                adaptors["vendor"].append("MUSA")
        for backend in ([selected] if selected else adaptors):
            for adaptor in adaptors[backend]:
                with self.subTest(backend=backend, adaptor=adaptor):
                    self.build_and_run(backend, adaptor)

    def build_and_run(self, backend, adaptor):
        try:
            import torch
        except ImportError:
            if os.getenv("CONTRACT_TORCH"):
                self.fail("Host contract dependencies unavailable")
            self.skipTest("libtorch headers/libraries unavailable")
        compiler = os.environ.get("CXX") or shutil.which("c++")
        if not compiler:
            if os.getenv("CONTRACT_TORCH"):
                self.fail("Host contract dependencies unavailable")
            self.skipTest("C++ compiler unavailable")
        import importlib.util
        config_path = ROOT / "plugin/torch/_build_config.py"
        spec = importlib.util.spec_from_file_location("flagcx_build_config", config_path)
        config = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config)
        torch_dir = Path(torch.__file__).parent
        config_args = [config.torch_cxx_standard(torch.__version__)]
        if adaptor in ("METAX", "NVIDIA"):
            json_headers = Path(os.environ.get("JSON_INCLUDE_DIR") or
                                ROOT / "third-party/json/single_include")
            if not (json_headers / "nlohmann/json.hpp").is_file():
                import nlohmann_json
                json_headers = nlohmann_json.get_include()
            config_args += ["-I", str(json_headers)]
        print(json.dumps(dict(torch=torch.__version__, torch_sha=torch.version.git_version,
                              compiler=compiler, standard=config_args[0],
                              cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI,
                              backend=backend, adaptor=adaptor)), flush=True)
        with tempfile.TemporaryDirectory(prefix="flagcx-lifecycle-") as directory:
            executable = Path(directory) / "lifecycle_test"
            command = shlex.split(compiler) + config_args + [
                "-O0", "-g0", "-DUSE_" + adaptor + "_ADAPTOR",
                "-DTORCH_EXTENSION_NAME=_C", "-DFLAGCX_TEST_LIFECYCLE",
                "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
            ]
            # The embedded interpreter casts objects registered by torch._C.
            # Use the same pybind11 internals as that extension (not the host
            # compiler's default C++ ABI tag).
            for name in ("COMPILER_TYPE", "STDLIB", "BUILD_ABI"):
                value = getattr(torch._C, "_PYBIND11_" + name, None)
                if value is not None:
                    command.append(f'-DPYBIND11_{name}="{value}"')
            if backend == "flagos":
                command += ["-DFLAGCX_TORCH_BACKEND_FLAGOS",
                            "-I", str(ROOT / "plugin/torch/tests/cpp")]
            if backend == "vendor" and adaptor in VENDOR_SDK_FIXTURES:
                command += ["-I", str(ROOT / "plugin/torch/tests/cpp/vendor_sdk")]
            if backend == "flagos" or adaptor in VENDOR_SDK_FIXTURES:
                command += ["-DFLAGCX_TEST_PRODUCTION_RUNTIME",
                            str(ROOT / "plugin/torch/flagcx/src/runtime_flagcx.cpp")]
            for path in (
                torch_dir / "include", torch_dir / "include/torch/csrc/api/include",
                Path(sysconfig.get_path("include")),
                ROOT / "plugin/torch/flagcx/include", ROOT / "flagcx/include",
                ROOT / "flagcx/runner/include",
            ):
                command += ["-I", str(path)]
            command += [
                str(ROOT / "plugin/torch/tests/cpp/lifecycle_test.cpp"),
                str(ROOT / "plugin/torch/flagcx/src/backend_flagcx.cpp"),
                str(ROOT / "plugin/torch/flagcx/src/utils_flagcx.cpp"),
                "-L", str(torch_dir / "lib"), "-ltorch_cpu", "-ltorch",
                "-lc10", "-ltorch_python",
                "-Wl,-rpath," + str(torch_dir / "lib"),
            ]
            libdir = sysconfig.get_config_var("LIBDIR")
            library = sysconfig.get_config_var("LDLIBRARY") or ""
            framework = sysconfig.get_config_var("PYTHONFRAMEWORK")
            if framework:
                command += ["-F", sysconfig.get_config_var("PYTHONFRAMEWORKPREFIX"),
                            "-framework", framework]
            elif libdir and library.startswith("lib"):
                name = library[3:].split(".so")[0].split(".dylib")[0].split(".a")[0]
                command += ["-L", libdir, "-l" + name]
            command += ["-o", str(executable)]
            build = subprocess.run(command, capture_output=True, text=True, timeout=180)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            environment = os.environ.copy()
            environment["FLAGCX_TORCH_BACKEND"] = backend
            for name in ("FLAGCX_USE_HETERO_COMM", "FLAGCX_CLUSTER_SPLIT_LIST",
                         "FLAGCX_BLOCKING_WAIT"):
                environment.pop(name, None)
            callbacks = subprocess.run(
                [str(executable), "--status-callbacks"], capture_output=True,
                text=True, timeout=20, env=environment)
            self.assertEqual(callbacks.returncode, 0, callbacks.stdout + callbacks.stderr)
            run = subprocess.run([str(executable)], capture_output=True, text=True,
                                 timeout=30, env=environment)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("lifecycle:", run.stdout)
            if backend == "vendor" or adaptor == "ENFLAME":
                environment["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
                environment["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), *sys.path])
                environment["FLAGCX_TEST_PACKAGE"] = str(ROOT / "src/flagcx/__init__.py")
                for flags in ([], ["--null-default"]):
                    run = subprocess.run([str(executable), "--python-shutdown", *flags],
                                         capture_output=True, text=True, timeout=20,
                                         env=environment)
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
