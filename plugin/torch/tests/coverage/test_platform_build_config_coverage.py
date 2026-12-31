import os
import sys
import types
import unittest
from unittest import mock


PLUGIN_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if PLUGIN_DIR not in sys.path:
    sys.path.insert(0, PLUGIN_DIR)

import _build_config as build_config


def fake_module(name, path):
    module = types.ModuleType(name)
    module.__file__ = path
    return module


class PlatformBuildConfigCoverageTest(unittest.TestCase):
    def setUp(self):
        self.environment = mock.patch.dict(
            os.environ,
            {
                "FLAGCX_TORCH_BACKEND": "vendor",
                "CUDA_PATH": "",
                "CUDA_HOME": "/opt/cuda",
                "NEUWARE_HOME": "/opt/neuware",
                "CMAKE_TANG_TOOLKIT_DIR": "/opt/tangrt",
                # Keep host CANN installations from changing this vendor path
                # expectation. The CANN include branch has its own coverage.
                "ASCEND_HOME_PATH": "",
            },
            clear=False,
        )
        self.environment.start()
        self.modules = mock.patch.dict(
            sys.modules,
            {
                "torch": fake_module(
                    "torch", "/opt/torch/lib/python/torch/__init__.py"
                ),
                "torch_mlu": fake_module(
                    "torch_mlu", "/opt/torch_mlu/torch_mlu/__init__.py"
                ),
                "torch_musa": fake_module(
                    "torch_musa", "/opt/torch_musa/torch_musa/__init__.py"
                ),
                "torch_npu": fake_module(
                    "torch_npu", "/opt/torch_npu/torch_npu/__init__.py"
                ),
                "torch_gcu": fake_module(
                    "torch_gcu", "/opt/torch_gcu/torch_gcu/__init__.py"
                ),
                "torch_txda": fake_module(
                    "torch_txda", "/opt/torch_txda/torch_txda/__init__.py"
                ),
            },
        )
        self.modules.start()

    def tearDown(self):
        self.modules.stop()
        self.environment.stop()

    def test_vendor_paths_cover_non_cuda_platforms(self):
        cases = {
            "nvidia": (
                ["/usr/local/cuda/include"],
                ["/usr/local/cuda/lib64"],
                ["cuda", "cudart", "c10_cuda", "torch_cuda"],
            ),
            "iluvatar": (
                ["/usr/local/corex/include"],
                ["/usr/local/corex/lib64"],
                ["cuda", "cudart", "c10_cuda", "torch_cuda"],
            ),
            "cambricon": (
                [
                    "/opt/neuware/include",
                    "/opt/torch_mlu/torch_mlu/csrc/",
                    "/opt/torch_mlu/torch_mlu/csrc/include",
                ],
                ["/opt/neuware/lib64", "/opt/torch_mlu/torch_mlu/csrc/lib/"],
                ["cnrt", "cncl", "torch_mlu"],
            ),
            "metax": (
                ["/opt/maca/include", "/opt/cuda/include"],
                ["/opt/maca/lib64", "/opt/torch/lib/python/torch/lib"],
                ["c10_cuda", "torch_cuda"],
            ),
            "musa": (
                [],
                ["/usr/local/musa/lib/", "/opt/torch_musa/torch_musa/lib"],
                ["musa", "musart"],
            ),
            "du": (
                ["/opt/cuda/include"],
                ["/opt/cuda/lib64", "/opt/torch/lib/python/torch/lib"],
                ["cuda", "cudart", "c10_cuda", "torch_cuda"],
            ),
            "klx": (
                ["/opt/kunlun/include"],
                ["/opt/kunlun/lib"],
                ["cuda", "cudart", "c10_cuda", "torch_cuda"],
            ),
            "amd": (
                ["/opt/rocm/include"],
                ["/opt/rocm/lib"],
                ["hiprtc", "c10_hip", "torch_hip"],
            ),
            "sunrise": (
                ["/opt/torch_ptpu/torch_ptpu/include", "/opt/tangrt/include"],
                [
                    "/opt/torch_ptpu/torch_ptpu",
                    "/opt/tangrt/lib",
                    "/opt/tangrt/lib/linux-x86_64",
                ],
                [":libtorch_ptpu.so", "tangrt_shared"],
            ),
            "ascend": (
                ["/opt/torch_npu/torch_npu/include"],
                ["/opt/torch_npu/torch_npu/lib"],
                ["torch_npu"],
            ),
            "enflame": (
                ["/opt/tops/include", "/opt/torch_gcu/torch_gcu/include"],
                ["/opt/tops/lib", "/opt/torch_gcu/torch_gcu/lib"],
                ["topsrt", "torch_gcu"],
            ),
            "tsm": (
                ["/usr/local/kuiper/include", "/opt/torch_txda/torch_txda/include"],
                ["/usr/local/kuiper/lib", "/opt/torch_txda/torch_txda"],
                ["torch_txda", "hpgr"],
            ),
        }
        torch_ptpu = fake_module(
            "torch_ptpu", "/opt/torch_ptpu/torch_ptpu/__init__.py"
        )
        torch_ptpu._C = types.SimpleNamespace(
            __file__="/opt/torch_ptpu/torch_ptpu/libtorch_ptpu.so"
        )
        with mock.patch.dict(sys.modules, {"torch_ptpu": torch_ptpu}):
            for adaptor, expected in cases.items():
                with self.subTest(adaptor=adaptor):
                    result = build_config.get_device_config(
                        build_config.ADAPTOR_MAP[adaptor]
                    )
                    self.assertEqual(result, expected)

    def test_ppu_uses_overridden_device_and_ccl_roots(self):
        with mock.patch.dict(
            os.environ,
            {"DEVICE_HOME": "/opt/ppu", "CCL_HOME": "/opt/pccl"},
        ):
            self.assertEqual(
                build_config.get_device_config(build_config.ADAPTOR_MAP["ppu"]),
                (
                    [
                        "/opt/ppu/include",
                        "/opt/ppu/CUDA_SDK/include",
                        "/opt/pccl/include",
                    ],
                    [
                        "/opt/ppu/lib",
                        "/opt/ppu/CUDA_SDK/lib64",
                        "/opt/pccl/lib",
                    ],
                    [
                        "hggc_wrapper",
                        "hg_wrapper",
                        "cuda",
                        "cudart",
                        "c10_cuda",
                        "torch_cuda",
                    ],
                ),
            )

    def test_hygon_uses_hip_libraries_when_torch_hip_exists(self):
        torch_hip_library = "/opt/torch/lib/python/torch/lib/libtorch_hip.so"
        with mock.patch(
            "_build_config.os.path.exists",
            side_effect=lambda path: path == torch_hip_library,
        ):
            includes, libraries, libs = build_config.get_device_config(
                build_config.ADAPTOR_MAP["du"]
            )
        self.assertEqual(includes, ["/opt/cuda/include"])
        self.assertEqual(
            libraries, ["/opt/cuda/lib64", "/opt/torch/lib/python/torch/lib"]
        )
        self.assertEqual(libs, ["cuda", "cudart", "c10_hip", "torch_hip"])

    def test_detection_checks_each_platform_command(self):
        expected_platforms = [
            ("ixsmi", "iluvatar"), ("cnmon", "cambricon"),
            ("mx-smi", "metax"), ("hy-smi", "du"),
            ("xpu-smi", "klx"), ("mthreads-gmi", "musa"),
            ("npu-smi", "ascend"), ("tsm_smi", "tsm"),
            ("efsmi", "enflame"), ("rocm-smi", "amd"),
            ("ppu-smi", "ppu"), ("nvidia-smi", "nvidia"),
            ("pt-smi", "sunrise"),
        ]
        for command, expected in expected_platforms:
            with self.subTest(command=command):
                def which(candidate, selected=command):
                    return "/usr/bin/tool" if candidate == selected else None

                with mock.patch.object(build_config.shutil, "which", side_effect=which):
                    self.assertEqual(build_config._detect_platform(), expected)

        available = {"hy-smi", "nvidia-smi"}
        with mock.patch.object(
            build_config.shutil,
            "which",
            side_effect=lambda command: "/usr/bin/tool" if command in available else None,
        ):
            self.assertEqual(build_config._detect_platform(), "du")

    def test_detect_adaptor_accepts_cli_and_deprecated_environment_names(self):
        original_argv = list(sys.argv)
        try:
            sys.argv[:] = ["setup.py", "--adaptor", "musa", "build_ext"]
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(build_config.detect_adaptor(), "musa")
            self.assertNotIn("--adaptor", sys.argv)

            with mock.patch.dict(
                os.environ,
                {"FLAGCX_ADAPTOR": "iluvatar_corex"},
                clear=True,
            ):
                self.assertEqual(build_config.detect_adaptor(), "iluvatar")
        finally:
            sys.argv[:] = original_argv

    def test_flagos_paths_report_missing_header(self):
        with self.assertRaisesRegex(RuntimeError, "requires flagos.h"):
            with mock.patch.dict(
                os.environ,
                {
                    "FLAGCX_TORCH_BACKEND": "flagos",
                    "FLAGOS_INCLUDE_DIR": "/opt/flagos/include",
                    "FLAGOS_LIBRARY_DIR": "/opt/flagos/lib",
                    "ASCEND_HOME_PATH": "/opt/ascend",
                },
                clear=False,
            ), mock.patch.object(
                build_config.os.path, "isfile", return_value=False
            ):
                build_config.get_device_config(build_config.ADAPTOR_MAP["ascend"])

    def test_flagos_paths_report_missing_library(self):
        def runtime_file_exists(path):
            return path == "/opt/flagos/include/flagos.h"

        with self.assertRaisesRegex(RuntimeError, "requires libflagos.so"):
            with mock.patch.dict(
                os.environ,
                {
                    "FLAGCX_TORCH_BACKEND": "flagos",
                    "FLAGOS_INCLUDE_DIR": "/opt/flagos/include",
                    "FLAGOS_LIBRARY_DIR": "/opt/flagos/lib",
                    "ASCEND_HOME_PATH": "/opt/ascend",
                },
                clear=False,
            ), mock.patch.object(
                build_config.os.path, "isfile", side_effect=runtime_file_exists
            ):
                build_config.get_device_config(build_config.ADAPTOR_MAP["ascend"])


if __name__ == "__main__":
    unittest.main()
