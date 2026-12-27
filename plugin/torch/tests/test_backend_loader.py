import os
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest import mock


# This module has no extension dependency. Loading the package would import
# flagcx._C and make these loader tests require an installed device build.
_spec = importlib.util.spec_from_file_location(
    "flagcx_backend_loader_test", Path(__file__).resolve().parents[3]
    / "src/flagcx/_backend_loader.py"
)
backend_loader = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(backend_loader)


class BackendLoaderTest(unittest.TestCase):
    def import_until_provider(self, version, backend, provider):
        # Execute the package entry point with a controlled Torch version.
        # Stop at the provider so supported releases need no vendor SDK.
        spec = importlib.util.spec_from_file_location(
            "_flagcx_import_test", Path(_spec.origin).with_name("__init__.py")
        )
        torch = ModuleType("torch")
        torch.__version__ = version
        package = importlib.util.module_from_spec(spec)
        with self.backend_environment(backend), mock.patch.dict(
            sys.modules, {"torch": torch, spec.name: package}
        ), mock.patch("importlib.import_module", provider):
            spec.loader.exec_module(package)

    def test_rejects_old_torch_before_loading_provider_or_extension(self):
        for backend in ("vendor", "flagos"):
            for version in ("2.4.1", "2.8.1+vendor", "invalid"):
                with self.subTest(backend=backend, version=version):
                    provider = mock.Mock(side_effect=AssertionError("provider loaded"))
                    with self.assertRaisesRegex(RuntimeError, "PyTorch >= 2.9") as error:
                        self.import_until_provider(version, backend, provider)
                    self.assertIn(version, str(error.exception))
                    provider.assert_not_called()

    def test_supported_torch_reaches_provider(self):
        for version in ("2.9.0", "2.9.0+cu129", "2.9.1+musa5.2.0", "2.10.0",
                        "2.13.0.post1+musa20261110", "2.14.1", "2.15.0"):
            with self.subTest(version=version):
                provider = mock.Mock(side_effect=ImportError("provider reached"))
                with self.assertRaisesRegex(ImportError, "provider reached"):
                    self.import_until_provider(version, "flagos", provider)
                provider.assert_called_once_with("torch_fl")

    def backend_environment(self, value=None):
        environment = dict(os.environ)
        environment.pop("FLAGCX_TORCH_BACKEND", None)
        if value is not None:
            environment["FLAGCX_TORCH_BACKEND"] = value
        return mock.patch.dict(os.environ, environment, clear=True)

    def test_vendor_is_the_runtime_default(self):
        with self.backend_environment():
            self.assertEqual(backend_loader.selected_torch_backend(), "vendor")

    def test_flagos_loads_only_torch_fl(self):
        with self.backend_environment("flagos"), mock.patch.object(
            backend_loader.importlib, "import_module"
        ) as import_module:
            loaded = backend_loader.load_torch_device_backend()

        self.assertEqual(loaded, "torch_fl")
        import_module.assert_called_once_with("torch_fl")

    def test_vendor_keeps_existing_probe_order(self):
        def import_package(package):
            if package == "torch_gcu":
                return mock.sentinel.torch_gcu
            raise ModuleNotFoundError(name=package)

        with self.backend_environment("vendor"), mock.patch.object(
            backend_loader.importlib,
            "import_module",
            side_effect=import_package,
        ) as import_module:
            loaded = backend_loader.load_torch_device_backend()

        self.assertEqual(loaded, "torch_gcu")
        self.assertEqual(
            [call.args[0] for call in import_module.call_args_list],
            ["torch_npu", "torch_mlu", "torch_musa", "torch_txda", "torch_gcu"],
        )

    def test_installed_vendor_initialization_failure_propagates(self):
        with self.backend_environment("vendor"), mock.patch.object(
            backend_loader.importlib, "import_module",
            side_effect=ModuleNotFoundError(name="vendor_sdk"),
        ) as importer:
            with self.assertRaises(ModuleNotFoundError):
                backend_loader.load_torch_device_backend()
            importer.assert_called_once_with("torch_npu")

    def test_invalid_backend_is_rejected_before_import(self):
        with self.backend_environment("torch_npu"), mock.patch.object(
            backend_loader.importlib, "import_module"
        ) as import_module:
            with self.assertRaisesRegex(RuntimeError, "Valid values"):
                backend_loader.load_torch_device_backend()

        import_module.assert_not_called()


if __name__ == "__main__":
    unittest.main()
