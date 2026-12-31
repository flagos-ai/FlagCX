"""Native Device API kernel incremental builds against real parent and leaf rules."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

if __package__:
    from .device_build_fixture import KernelBuildCase, NATIVE
    from .device_build_matrix import SPECS
else:
    from device_build_fixture import KernelBuildCase, NATIVE
    from device_build_matrix import SPECS


class NativeBuildTest(KernelBuildCase):
    def outputs(self, backend, *names):
        names = names or ("device_api", "device_ir")
        stages = (".device.o", ".mubin", ".o") if self.platform == "musa" else (".o",)
        outputs = [name + suffix for name in names for suffix in stages]
        if self.platform == "nvidia" and backend == "shmem":
            outputs.append("dlink.o")
        return outputs

    def test_native_matrix(self):
        self.assertEqual(set(NATIVE), set(SPECS))
        self.assertEqual(sum(len(s.backends) for s in NATIVE.values()), 14)
        for self.platform, spec in NATIVE.items():
            for backend in spec.backends:
                with self.subTest(platform=self.platform, backend=backend):
                    cfg = {"DEVICE_API_BACKEND": backend}
                    objects = self.kernel / "build/obj"
                    if objects.exists():
                        shutil.rmtree(objects)
                    self.env["FAIL_OUTPUT"] = "device_api.o"
                    try:
                        self._build("leaf", cfg, success=False)
                    finally:
                        del self.env["FAIL_OUTPUT"]
                    entries = self._build("dispatch", cfg)
                    self.assertIn("device_api.o", [Path(e["output"]).name for e in entries])
                    self.assertEqual(self._build("leaf", cfg), [])
                    for name in ("device_api", "device_ir"):
                        obj = objects / (name + ".o")
                        self.assertIn("-DFLAGCX_COMM_TRAITS_" + backend.upper(),
                                      json.loads(obj.read_text())["args"])
                        source = name + "." + spec.suffix
                        entries = self._build("leaf", cfg, ["-W", source, "all"])
                        self._assert_outputs(entries, self.outputs(backend, name))
                    alt = dict(cfg, **{spec.compiler: str(self.alternate_compiler)})
                    self._assert_outputs(self._build("leaf", alt), self.outputs(backend))
                    for name in ("device_api.o", "device_ir.o"):
                        entry = json.loads((objects / name).read_text())
                        self.assertEqual(entry["compiler"], str(self.alternate_compiler))
                    self.assertEqual(self._build("leaf", alt), [])
                    self.env.update(FAIL_OUTPUT="device_ir.o", PARTIAL_WRITE="1")
                    try:
                        self._build("leaf", cfg, ["device_ir.o"], success=False)
                    finally:
                        del self.env["FAIL_OUTPUT"], self.env["PARTIAL_WRITE"]
                    self._assert_outputs(self._build("leaf", alt), self.outputs(backend, "device_ir"))
                    (objects / "device_api.o").unlink()
                    self.assertTrue(self._build("leaf", alt, ["device_api.o"]))
                    self.assertEqual(self._build("leaf", alt, ["device_api.o"]), [])
            for unsupported in set(("default", "shmem", "ccl")) - set(spec.backends):
                with self.subTest(platform=self.platform, invalid=unsupported):
                    self.assertEqual(self._build("leaf", {"DEVICE_API_BACKEND": unsupported},
                                                 success=False), [])

    def test_parent_relinks_only_affected_consumers(self):
        # Simulate one filesystem tick, including the parent's recursive rebuild.
        # Backdating just the executables can make unrelated objects look newer.
        self.env["FLAGCX_TEST_MTIME_NS"] = str(time.time_ns())
        for self.platform, spec in NATIVE.items():
            if self.platform == "ppu":
                continue  # The original PPU suite checks all six launchers.
            for backend in spec.backends:
                with self.subTest(platform=self.platform, backend=backend):
                    cfg = {"DEVICE_API_BACKEND": backend}
                    # Use the real default object directory shared with the dispatcher.
                    result = self._build("parent", cfg)
                    programs = [Path(e["output"]) for e in result if "/bin/test_device_" in e["output"]]
                    self.assertTrue(programs)
                    self.assertEqual(self._build("parent", cfg), [])
                    for program in programs:
                        obj = "device_ir.o" if "device_ir" in program.name else "device_api.o"
                        self.assertIn(str(self.kernel / "build/obj" / obj),
                                      json.loads(program.read_text())["args"])
                    self._build("leaf", dict(cfg, **{spec.compiler: self.alternate_compiler}),
                                ["device_ir.o"])
                    result = self._build("parent", cfg)
                    self.assertCountEqual([Path(e["output"]) for e in result if "/bin/" in e["output"]],
                                          [p for p in programs if "device_ir" in p.name])
                    self.assertEqual(self._build("parent", cfg), [])

    def test_fast_backend_switch_and_partial_build(self):
        self.env["FLAGCX_TEST_MTIME_NS"] = str(time.time_ns())
        for self.platform in ("nvidia", "du", "ascend"):
            backends = NATIVE[self.platform].backends
            for source in backends:
                for target in backends:
                    if source == target:
                        continue
                    with self.subTest(platform=self.platform, old=source, new=target):
                        cfg = {"DEVICE_API_BACKEND": target}
                        self._build("leaf", {"DEVICE_API_BACKEND": source})
                        self._assert_outputs(self._build("leaf", cfg, ["device_api.o"]), ["device_api.o"])
                        self._assert_outputs(self._build("leaf", cfg), self.outputs(target, "device_ir"))
                        self.assertEqual(self._build("leaf", cfg), [])

    def test_musa_image_dependencies(self):
        self.platform = "musa"
        self._build("leaf")
        (self.kernel / "build/obj/device_ir.mubin").unlink()
        self._assert_outputs(self._build("leaf"), ["device_ir.mubin", "device_ir.o"])
        cfg = {"MUSA_DEVICE_LD": self.alternate_compiler}
        self._assert_outputs(self._build("leaf", cfg),
                             ["device_ir.mubin", "device_ir.o", "device_api.mubin", "device_api.o"])
        self.assertEqual(self._build("leaf", cfg), [])

    def test_real_shared_headers(self):
        for self.platform in ("nvidia", "du", "iluvatar", "metax", "musa", "ppu"):
            with self.subTest(platform=self.platform):
                self._build("leaf")
                changed = self._build("leaf", targets=["-W", "../include/flush_completion_kernel.h", "all"])
                self._assert_outputs(changed, self.outputs("default"))
        (self.kernel.parent / "include/device_ir_barrier.cuh").unlink()
        self._build("leaf", success=False)
        self.assertIn("device_ir_barrier.cuh", self.last_output)

    def test_traits_chain(self):
        for self.platform in ("nvidia", "du", "musa", "metax", "iluvatar", "ascend", "ppu"):
            with self.subTest(platform=self.platform):
                spec = NATIVE[self.platform]
                cfg = {"DEVICE_API_BACKEND": "shmem" if self.platform == "ascend" else "default"}
                # The CUDA phony target additionally invokes negative compiler
                # probes. Only the binary is cacheable with a tool substitute.
                targets = [str(self.kernel / "build/bin/test_device_api_traits")]
                initial = self._build("leaf", cfg, targets)
                self.assertEqual(Path(initial[-1]["output"]).name, "test_device_api_traits")
                self.assertEqual(self._build("leaf", cfg, targets), [])
                cfg[spec.compiler] = self.alternate_compiler
                changed = self._build("leaf", cfg, targets)
                self._assert_outputs(changed, [Path(e["output"]).name for e in initial])
                self.assertEqual(self._build("leaf", cfg, targets), [])

    def test_cuda_traits_cuobjdump_selection(self):
        self.platform = "nvidia"
        sdk = self.root / "sdk"
        cfg = {"DEVICE_HOME": sdk, "TRAITS_FORCE_JIT": 1, "EXPECT_ARCH": 800}
        binary = self.kernel / "build/bin/test_device_api_traits"
        self._build("leaf", cfg, [str(binary)])
        binary.write_text('#!/bin/sh\ntest "$CUDA_FORCE_PTX_JIT:$1" = 1:800 && echo JIT_OK\n')
        binary.chmod(0o700)
        self.env.pop("CUOBJDUMP", None)
        self.env["PATH"] = str(self.root) + os.pathsep + self.env["PATH"]
        target = ["device_api_traits_run"]
        for tool in (self.root / "cuobjdump", sdk / "bin/cuobjdump", self.root / "override"):
            tool.parent.mkdir(exist_ok=True)
            tool.write_text('#!/bin/sh\ntest "$1" = -lptx || exit 1\necho "PTX file 1"\n')
            tool.chmod(0o700)
            if tool.name == "override":
                cfg["CUOBJDUMP"] = tool
            self._build("leaf", cfg, target)
            self.assertIn("JIT_OK", self.last_output)
            # Leave a failing lower-priority tool in place for the next run.
            tool.write_text('#!/bin/sh\necho "PTX file 1"\nexit 1\n')
            self._build("leaf", cfg, target, success=False)
            self.assertNotIn("JIT_OK", self.last_output)
        tool.write_text('#!/bin/sh\necho "no PTX"\n')
        self._build("leaf", cfg, target, success=False)
        self.assertNotIn("JIT_OK", self.last_output)

    def test_parent_build_rechecks_kernel_header_dependencies(self):
        for self.platform in ("nvidia", "du", "musa", "metax", "iluvatar", "enflame"):
            with self.subTest(platform=self.platform):
                extra = self.root / "private.h"
                extra.write_text("before")
                self.env["EXTRA_DEP"] = str(extra)
                obj = self.kernel / "build/obj/device_ir.o"
                config = {"BUILDDIR": self.root / "consumer"}
                self._build("parent", config, [str(obj)])
                self.assertEqual(self._build("parent", config, [str(obj)]), [])
                extra.write_text("after")
                stamp = int(time.time()) + 1
                os.utime(extra, (stamp, stamp))
                calls = self._build("parent", config, [str(obj)])
                self._assert_outputs(calls, self.outputs("default", "device_ir"))
                os.utime(extra, (1, 1))
                self.assertEqual(self._build("parent", config, [str(obj)]), [])

    def test_parallel_consumers_and_isolated_configurations(self):
        self.platform = "nvidia"
        goals = ["device_api.o", "dlink_api.o", "device_ir.o", "dlink_ir.o"]
        cfg = {"DEVICE_API_BACKEND": "shmem"}
        self._assert_outputs(self._build("dispatch", cfg, goals), goals)
        self.assertEqual(self._build("dispatch", cfg, goals), [])

        # Independent jobs use separate host and kernel roots. Reuse the
        # source tree to catch recursive makes that drop KERNEL_OBJ_DIR.
        def build(backend):
            root = self.root / backend
            cfg = {"DEVICE_API_BACKEND": backend, "BUILDDIR": root / "host",
                   "KERNEL_OBJ_DIR": root / "kernel/obj"}
            binary = root / "host/bin/test_device_ir_unified_intra"
            cmd = self._command("parent", cfg, [str(binary)])
            run = subprocess.run(cmd, env=self.env, text=True, capture_output=True, timeout=90)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            obj = root / "kernel/obj/device_ir.o"
            self.assertIn(str(obj), json.loads(binary.read_text())["args"])
            self.assertIn("-DFLAGCX_COMM_TRAITS_" + backend.upper(),
                          json.loads(obj.read_text())["args"])

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(build, ["default", "ccl"]))
        self.log.write_text("")
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(build, ["default", "default"]))
        self.assertFalse(self.log.read_text())

    def test_gda_consumer_uses_selected_kernel_directory(self):
        self.platform = "nvidia"
        build = self.root / "gda"
        cfg = {"USE_XPUNETIO": 1, "BUILDDIR": build,
               "KERNEL_OBJ_DIR": build / "kernels/obj"}
        targets = [str(build / "bin/test_device_api_gda")]
        calls = self._build("parent", cfg, targets)
        self.assertIn(str(build / "kernels/obj/device_api_gda.o"), calls[-1]["args"])
        self.assertEqual(self._build("parent", cfg, targets), [])
        cfg["DEVICE_COMPILER"] = self.alternate_compiler
        calls = self._build("parent", cfg, targets)
        self.assertEqual(calls[-1]["output"], targets[0])
        self.assertEqual(self._build("parent", cfg, targets), [])
