"""Check backend selection without requiring a device or proprietary SDK."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class BackendSelection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.sdk = Path(tmp.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("USE_")
                    and k not in ("DEVICE_API_BACKEND", "MAKEFLAGS", "MAKEOVERRIDES",
                                  "FORCE_DEFAULT_PATH", "FLAGCX_FORCE_DEFAULT_PATH",
                                  "PPU_VENDOR_DEVICE_API", "ENFLAME_DEVICE_API")}
        (self.sdk / "include").mkdir()
        for name in ("nccl_device.h", "pccl_device.h", "eccl_device.h"):
            (self.sdk / "include" / name).touch()
        (self.sdk / "include/nccl.h").write_text(
            "#define NCCL_MAJOR 2\n#define NCCL_MINOR 29\n")

    def query(self, platform, *options, cwd=ROOT, target="all", error=None, env=None,
              warning=None):
        args = ["make", "-qp", f"USE_{platform}=1", f"CCL_HOME={self.sdk}",
                f"BUILDDIR={self.sdk / 'build'}", *options, target]
        result = subprocess.run(args, cwd=cwd, text=True, env={**self.env, **(env or {})},
                                capture_output=True)
        if error:
            self.assertEqual(result.returncode, 2)
            self.assertIn(error, result.stderr)
            return
        self.assertIn(result.returncode, (0, 1), result.stderr)
        if warning:
            self.assertIn(warning, result.stderr)
        return result.stdout

    def test_native_sources_and_macros(self):
        for platform, backend, source in (
                ("NVIDIA", "", "default"), ("NVIDIA", "ccl", "nccl"),
                ("NVIDIA", "shmem", "nvshmem"), ("PPU", "default", "default"),
                ("PPU", "ccl", "ppu_pccl"), ("ASCEND", "shmem", "aclshmem"),
                ("ENFLAME", "ccl", "eccl"), ("KUNLUNXIN", "shmem", "xshmem"),
                ("MUSA", "default", "default"), ("METAX", "default", "default"),
                ("ILUVATAR", "default", "default"), ("DU", "default", "default")):
            with self.subTest(platform=platform, backend=backend):
                args = ["DEVICE_API_BACKEND=" + backend] if backend else []
                text = self.query(platform, *args, "device_trait=-DBOGUS",
                                  f"device_trait_{backend or 'default'}=-DBOGUS")
                flags = next(x for x in text.splitlines() if x.startswith("ADAPTOR_FLAG :="))
                self.assertEqual(flags.count("-DFLAGCX_COMM_TRAITS_"), 1)
                self.assertIn("-DFLAGCX_COMM_TRAITS_" + (backend or "default").upper(), flags)
                sources = next(x for x in text.splitlines() if x.startswith("PLATFORM_EXTRA_SRCS :="))
                self.assertIn("/" + source + "_dev_api_backend.cc", sources)
                self.assertEqual(sources.count("_dev_api_backend.cc"), 1)

    def test_invalid_and_legacy_selectors(self):
        for option in ("", "auto", "CCL", "default ccl", "shmem"):
            self.query("PPU", "DEVICE_API_BACKEND=" + option, error="DEVICE_API_BACKEND")
        self.query("PPU", "FLAGCX_FORCE_DEFAULT_PATH=0", error="FLAGCX_FORCE_DEFAULT_PATH")
        self.query("NVIDIA", "DEVICE_API_BACKEND=ccl", "USE_XPUNETIO=1", error="USE_XPUNETIO")
        self.query("MUSA", "DEVICE_API_BACKEND=ccl", error="Unsupported")
        self.query("PPU", "DEVICE_API_BACKEND=shmem", cwd=ROOT / "test/kernel/ppu",
                   error="Unsupported")
        self.query("NVIDIA", "ADAPTOR_FLAG=-DFLAGCX_COMM_TRAITS_CCL",
                   cwd=ROOT / "bindings/ir/nvidia", target="headers", error="conflicts")
        self.query("NVIDIA", "ADAPTOR_FLAG=-DUSE_PPU_ADAPTOR",
                   cwd=ROOT / "bindings/ir/nvidia", target="headers", error="conflicts")
        self.query("NVIDIA", "ADAPTOR_FLAG=-DFLAGCX_USE_XPU_NETIO=0",
                   cwd=ROOT / "bindings/ir/nvidia", target="headers", error="USE_XPUNETIO")
        self.query("NVIDIA", "ADAPTOR_FLAG=-D FLAGCX_USE_XPU_NETIO=1", "USE_XPUNETIO=1",
                   cwd=ROOT / "bindings/ir/nvidia", target="headers")
        self.query("PPU", "ADAPTOR_FLAG=-D FLAGCX_COMM_TRAITS_CCL",
                   cwd=ROOT / "bindings/ir/ppu", target="headers", error="conflicts")

    def test_deprecated_backend_aliases(self):
        for platform, old, backend, source in (
                ("NVIDIA", "USE_SHMEM", "shmem", "nvshmem"),
                ("PPU", "PPU_VENDOR_DEVICE_API", "ccl", "ppu_pccl"),
                ("ENFLAME", "ENFLAME_DEVICE_API", "ccl", "eccl")):
            with self.subTest(platform=platform, old=old):
                warning = old + " deprecated"
                selected = "DEVICE_API_BACKEND=" + backend
                trait = "-DFLAGCX_COMM_TRAITS_" + backend.upper()
                native = self.query(platform, old + "=1", warning=warning)
                self.assertIn("/" + source + "_dev_api_backend.cc", native)
                self.assertIn(trait, native)
                test = self.query(platform, "-e", cwd=ROOT / "test/unittest/device_api",
                                  env={old: "1"}, target="unit-build", warning=warning)
                self.assertIn(trait, test)
                ir = ROOT / "bindings/ir" / platform.lower()
                for extra in ([], [selected]):
                    flags = self.query(platform, old + "=1", *extra, cwd=ir,
                                       target="headers", warning=warning)
                    self.assertIn(trait, flags)
                default = self.query(platform, old + "=0", warning=warning)
                self.assertIn("/default_dev_api_backend.cc", default)
                self.assertIn("-DFLAGCX_COMM_TRAITS_DEFAULT", default)
                self.query(platform, old + "=0", selected, error="conflicts")
                self.query(platform, old + "=1", "DEVICE_API_BACKEND=default",
                           error="requires DEVICE_API_BACKEND")
                for value in ("", "2", "true", "0 1"):
                    self.query(platform, old + "=" + value, error=old + " must be 0 or 1")
        self.query("NVIDIA", "USE_SHMEM=0", "DEVICE_API_BACKEND=ccl",
                   warning="USE_SHMEM deprecated")
        self.query("NVIDIA", "USE_SHMEM=1", "FORCE_DEFAULT_PATH=1",
                   error="requires DEVICE_API_BACKEND=default")
        for option in ("PPU_VENDOR_DEVICE_API", "ENFLAME_DEVICE_API"):
            self.query("NVIDIA", option + "=1", error=option + "=1 requires")
            self.query("NVIDIA", "USE_SHMEM=1", option + "=1", error="requires DEVICE_API_BACKEND")

    def test_deprecated_force_default_path(self):
        warning = "FORCE_DEFAULT_PATH deprecated"
        text = self.query("NVIDIA", "FORCE_DEFAULT_PATH=1", warning=warning)
        self.assertIn("-DFLAGCX_COMM_TRAITS_DEFAULT", text)
        self.assertNotIn("-DFLAGCX_FORCE_DEFAULT_PATH", text)
        self.query("NVIDIA", "-e", "DEVICE_API_BACKEND=default", env={"FORCE_DEFAULT_PATH": "1"},
                   cwd=ROOT / "test/kernel/nvidia", target="device_api.o", warning=warning)
        ir = ROOT / "bindings/ir/nvidia"
        for backend in ("ccl", "shmem"):
            arg = "DEVICE_API_BACKEND=" + backend
            text = self.query("NVIDIA", "FORCE_DEFAULT_PATH=0", arg, cwd=ir, target="headers",
                              warning=warning)
            self.assertIn("-DFLAGCX_COMM_TRAITS_" + backend.upper(), text)
            self.query("NVIDIA", "FORCE_DEFAULT_PATH=1", arg, cwd=ir, target="headers",
                       error="requires DEVICE_API_BACKEND=default")
        for value in ("", "true", "2", "0 1"):
            self.query("NVIDIA", "FORCE_DEFAULT_PATH=" + value,
                       error="FORCE_DEFAULT_PATH must be 0 or 1")

    def test_ir_adaptor_definitions(self):
        cwd = ROOT / "bindings/ir/ppu"
        self.query("PPU", "ADAPTOR_FLAG=-D USE_NVIDIA_ADAPTOR=0",
                   cwd=cwd, target="headers", error="conflicts")
        for suffix in ("", "=1", "=0"):
            with self.subTest(suffix=suffix):
                self.query("PPU", "ADAPTOR_FLAG=-DUSE_NVIDIA_ADAPTOR" + suffix,
                           cwd=cwd, target="headers", error="conflicts")
                local = "-DUSE_PPU_ADAPTOR" + suffix
                text = self.query("PPU", "ADAPTOR_FLAG=-DOTHER=42 " + local,
                                  cwd=cwd, target="headers")
                flags = next(line for line in text.splitlines()
                             if line.startswith("COMMON_CLANG_FLAGS :=")).split()
                self.assertEqual([f for f in flags if f.startswith("-DUSE_PPU_ADAPTOR")],
                                 [local])
                self.assertIn("-DOTHER=42", flags)

    def test_ir_backend_definitions(self):
        cwd = ROOT / "bindings/ir/nvidia"
        for backend in ("default", "ccl", "shmem"):
            selection = "DEVICE_API_BACKEND=" + backend
            name = "FLAGCX_COMM_TRAITS_" + backend.upper()
            other = "CCL" if backend == "default" else "DEFAULT"
            for definition in (f"-D{name}", f"-D{name}=1", f"-D {name}=1",
                               f"-D{name}=1 -D {name} -D{name}=1"):
                with self.subTest(backend=backend, definition=definition):
                    text = self.query("NVIDIA", selection, f"ADAPTOR_FLAG=-DOTHER=42 {definition}",
                                      cwd=cwd, target="headers")
                    flags = next(line for line in text.splitlines()
                                 if line.startswith("COMMON_CLANG_FLAGS :=")).split()
                    self.assertEqual([f for f in flags if f.startswith("-DFLAGCX_COMM_TRAITS_")],
                                     ["-D" + name])
                    self.assertIn("-DOTHER=42", flags)
                    self.assertEqual(flags.count("-DUSE_NVIDIA_ADAPTOR"), 1)
            for conflict in (f"-D{name}=0", f"-D {name}=2", f"-DFLAGCX_COMM_TRAITS_{other}=1"):
                with self.subTest(backend=backend, conflict=conflict):
                    self.query("NVIDIA", selection, f"ADAPTOR_FLAG=-D{name}=1 {conflict}",
                               cwd=cwd, target="headers", error="conflicts")

    def test_ir_cannot_undefine_selection(self):
        for platform in ("nvidia", "ppu", "du", "ascend", "kunlunxin",
                         "iluvatar", "metax", "musa", "enflame"):
            backend = {"nvidia": "shmem", "kunlunxin": "shmem",
                       "enflame": "ccl"}.get(platform, "default")
            cwd = ROOT / "bindings/ir" / platform
            for name in ("FLAGCX_COMM_TRAITS_" + backend.upper(),
                         f"USE_{platform.upper()}_ADAPTOR",
                         "FLAGCX_USE_XPU_NETIO", "FLAGCX_ENFLAME_DEVICE_API"):
                for option in ("-U", "-U "):
                    with self.subTest(platform=platform, name=name, option=option):
                        self.query(platform.upper(), "DEVICE_API_BACKEND=" + backend,
                                   f"ADAPTOR_FLAG=-D{name} {option}{name}",
                                   cwd=cwd, target="headers", error="cannot undefine")
        self.query("NVIDIA", "ADAPTOR_FLAG=-UOTHER -U DEBUG",
                   cwd=ROOT / "bindings/ir/nvidia", target="headers")

    def test_kernel_defines_preserve_selection(self):
        (self.sdk / "lib").mkdir()
        (self.sdk / "lib/libdushmem_device.a").touch()
        trap = self.sdk / "trap_handler.o"
        trap.touch()
        for platform, backend in (
                ("NVIDIA", "shmem"), ("NVIDIA", "ccl"), ("NVIDIA", "default"),
                ("DU", "shmem"), ("ASCEND", "shmem"), ("KUNLUNXIN", "shmem"),
                ("PPU", "ccl"), ("ENFLAME", "ccl"), ("MUSA", "default"),
                ("METAX", "default"), ("ILUVATAR", "default")):
            with self.subTest(platform=platform, backend=backend):
                adaptor = f"-DUSE_{platform}_ADAPTOR"
                trait = "-DFLAGCX_COMM_TRAITS_" + backend.upper()
                args = ["make", "-nB", f"USE_{platform}=1", f"CCL_HOME={self.sdk}",
                        f"SHMEM_HOME={self.sdk}", f"BUILDDIR={self.sdk / 'build'}",
                        f"MUSA_TRAP_HANDLER={trap}", f"MUSA_RESOURCE_DIR={self.sdk}",
                        "DEVICE_API_BACKEND=" + backend, "COMPILE_KERNEL=1",
                        "DEVICE_COMPILER=fixture-compiler",
                        f"device_trait_{backend}=-DBOGUS", "test_merge_defines=-DBOGUS",
                        f"ADAPTOR_DEFINE={adaptor} -DTEST_CONFIG=7 -UDEBUG",
                        "device_api.o", "device_ir.o"]
                result = subprocess.run(args, cwd=ROOT / "test/kernel", env=self.env,
                                        text=True, capture_output=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stderr)
                commands = result.stdout.replace("\\\n", " ").splitlines()
                compiles = [line.split() for line in commands
                            if "-DCOMPILE_KERNEL" in line and "printf" not in line]
                self.assertGreaterEqual(len(compiles), 2, result.stdout)
                for flags in compiles:
                    self.assertEqual(flags.count(adaptor), 1)
                    self.assertEqual([f for f in flags if f.startswith("-DFLAGCX_COMM_TRAITS_")],
                                     [trait])
                    self.assertIn("-DTEST_CONFIG=7", flags)
                    self.assertIn("-UDEBUG", flags)
                    if platform == "ENFLAME":
                        self.assertIn("-DFLAGCX_ENFLAME_DEVICE_API", flags)

    def test_adaptor_define_conflicts(self):
        cwd = ROOT / "test/kernel/nvidia"
        for variable in ("ADAPTOR_DEFINE", "HOST_ADAPTOR_DEFINE"):
            for option in ("-DFLAGCX_COMM_TRAITS_DEFAULT", "-D USE_DU_ADAPTOR=0",
                           "-D FLAGCX_COMM_TRAITS_CCL=0",
                           "-UFLAGCX_COMM_TRAITS_SHMEM", "-U USE_NVIDIA_ADAPTOR",
                           "-DFLAGCX_USE_XPU_NETIO=1", "-DFLAGCX_ENFLAME_DEVICE_API",
                           "-U FLAGCX_TEST_ALLOCATOR_SHMEM"):
                with self.subTest(variable=variable, option=option):
                    self.query("NVIDIA", "DEVICE_API_BACKEND=shmem",
                               f"{variable}={option}", cwd=cwd, error=variable)
        self.query("NVIDIA", "DEVICE_API_BACKEND=shmem",
                   "HOST_ADAPTOR_DEFINE=-DFLAGCX_COMM_TRAITS_SHMEM",
                   cwd=cwd, error="HOST_ADAPTOR_DEFINE")
        text = self.query("NVIDIA", "DEVICE_API_BACKEND=shmem",
                          "ADAPTOR_DEFINE=-D FLAGCX_COMM_TRAITS_SHMEM -DTEST_CONFIG",
                          "HOST_ADAPTOR_DEFINE=-DHOST_ONLY", cwd=cwd)

        def flags(name):
            return next(line.split()[2:] for line in text.splitlines()
                        if line.startswith(name + " :="))

        self.assertEqual(flags("ADAPTOR_DEFINE").count("-DFLAGCX_COMM_TRAITS_SHMEM"), 1)
        self.assertNotIn("-DHOST_ONLY", flags("ADAPTOR_DEFINE"))
        self.assertIn("-DUSE_NVIDIA_ADAPTOR", flags("HOST_ADAPTOR_DEFINE"))
        self.assertIn("-DHOST_ONLY", flags("HOST_ADAPTOR_DEFINE"))
        self.assertNotIn("-DFLAGCX_COMM_TRAITS_SHMEM", flags("HOST_ADAPTOR_DEFINE"))

    def test_native_adaptor_flag_precedence(self):
        foreign = {"ADAPTOR_FLAG": "-DUSE_NVIDIA_ADAPTOR"}
        for cwd, target in ((ROOT, "print_var"), (ROOT / "test/kernel/musa", "device_api.o")):
            for args, env in ((["-e"], foreign), (["ADAPTOR_FLAG=-DUSE_NVIDIA_ADAPTOR"], {}),
                              (["-e"], dict(foreign, DEVICE_API_IR="1")),
                              (["ADAPTOR_FLAG=-DUSE_NVIDIA_ADAPTOR"], {"DEVICE_API_IR": "1"})):
                with self.subTest(cwd=cwd, args=args, env=env):
                    self.query("MUSA", *args, "DEVICE_API_BACKEND=shmem",
                               cwd=cwd, target=target, env=env, error="overriding ADAPTOR_FLAG")
            self.query("MUSA", "DEVICE_API_BACKEND=shmem", cwd=cwd, target=target,
                       env=foreign, error="Unsupported")
            text = self.query("MUSA", "MUSA_RESOURCE_DIR=/fixture",
                              "MUSA_TRAP_HANDLER=/dev/null", cwd=cwd, target=target, env=foreign)
            self.assertIn("ADAPTOR_FLAG := -DUSE_MUSA_ADAPTOR -DFLAGCX_COMM_TRAITS_DEFAULT", text)

    def test_internal_backend_settings_do_not_override_platform(self):
        for cwd, target in ((ROOT, "print_var"), (ROOT / "test/kernel/musa", "device_api.o"),
                            (ROOT / "bindings/ir/musa", "headers")):
            for name, value in (("DEVICE_API_PLATFORM", "NVIDIA"),
                                ("device_backends", "default shmem")):
                for args, env in (([f"{name}={value}"], {}), (["-e"], {name: value})):
                    with self.subTest(cwd=cwd, name=name, args=args):
                        self.query("MUSA", *args, "DEVICE_API_BACKEND=shmem", cwd=cwd,
                                   target=target, env=env, error="Unsupported")
        self.query("MUSA", "legacy_device_options=", "USE_SHMEM=1", error="USE_SHMEM")
        self.query("MUSA", "ADAPTOR_DEFINE=-UFLAGCX_COMM_TRAITS_DEFAULT",
                   "test_selection_flags=", "test_define_name=", cwd=ROOT / "test/kernel/musa",
                   error="ADAPTOR_DEFINE cannot override")

    def test_ir_mode_and_macro_validation_cannot_be_overridden(self):
        for platform in ("nvidia", "ppu", "du", "ascend", "kunlunxin",
                         "iluvatar", "metax", "musa", "enflame"):
            backend = {"kunlunxin": "shmem", "enflame": "ccl"}.get(platform, "default")
            cwd = ROOT / "bindings/ir" / platform
            args = ["DEVICE_API_BACKEND=" + backend, "DEVICE_API_IR=0",
                    "DEVICE_API_PLATFORM=OTHER", "ir_adaptor=-DUSE_OTHER_ADAPTOR"]
            with self.subTest(platform=platform):
                text = self.query(platform.upper(), *args, "ADAPTOR_FLAG=-DUSER_OPTION",
                                  cwd=cwd, target="headers")
                self.assertIn(f"-DUSE_{platform.upper()}_ADAPTOR", text)
                self.query(platform.upper(), *args, "ADAPTOR_FLAG=-DUSE_OTHER_ADAPTOR",
                           "device_define_names=", "ir_adaptors=", cwd=cwd,
                           target="headers", error="conflicts")
                self.query(platform.upper(), "DEVICE_API_BACKEND=" + backend,
                           "ADAPTOR_FLAG=-U FLAGCX_COMM_TRAITS_" + backend.upper(),
                           "device_undefines=", "device_reserved_undefines=",
                           cwd=cwd, target="headers", error="cannot undefine")

    def test_environment_define_precedence(self):
        args = ["make", "-nB", "USE_NVIDIA=1", "DEVICE_API_BACKEND=shmem", "device_api.o"]
        for extra, value, expected in (([], "-DCUSTOM", 0), (["-e"], "-DCUSTOM", 0),
                                       (["-e"], "-U FLAGCX_COMM_TRAITS_SHMEM", 2)):
            with self.subTest(extra=extra, value=value):
                result = subprocess.run([*args, *extra], cwd=ROOT / "test/kernel/nvidia",
                                        env=dict(self.env, ADAPTOR_DEFINE=value),
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stderr)
                if expected:
                    self.assertIn("ADAPTOR_DEFINE cannot override", result.stderr)
                else:
                    self.assertIn("-DFLAGCX_COMM_TRAITS_SHMEM", result.stdout)
                    self.assertEqual("-DCUSTOM" in result.stdout, bool(extra))

    def test_platform_free_clean(self):
        for backend in ("shmem", "ccl"):
            for goals in (["clean"], ["clean", "all"]):
                result = subprocess.run(["make", "-n", *goals], cwd=ROOT / "test/kernel",
                                        env=dict(self.env, DEVICE_API_BACKEND=backend),
                                        capture_output=True, text=True)
                if goals == ["clean"]:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("/nvidia clean", result.stdout)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("No platform selected", result.stderr)

    def test_missing_sdk_does_not_change_selection(self):
        (self.sdk / "include/pccl_device.h").unlink()
        self.query("PPU", "DEVICE_API_BACKEND=ccl", error="pccl_device.h")
        (self.sdk / "include/nccl.h").write_text(
            "#define NCCL_MAJOR 2\n#define NCCL_MINOR 28\n")
        self.query("NVIDIA", "DEVICE_API_BACKEND=ccl", error="NCCL >= 2.29")
        self.query("KUNLUNXIN", target="device_bitcode", error="requires DEVICE_API_BACKEND=shmem")
        self.query("ENFLAME", target="device_bitcode", error="requires DEVICE_API_BACKEND=ccl")
