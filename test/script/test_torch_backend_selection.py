"""Check runtime selection through preflight, builds and device-test launch."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
PREFLIGHT = ROOT / ".github/scripts/ci/torch_runtime_preflight.py"
spec = importlib.util.spec_from_file_location("torch_preflight", PREFLIGHT)
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


class RuntimePreflightTest(unittest.TestCase):
    def modules(self, *, count=4, compiled="flagos"):
        device = mock.Mock()
        device.device_count.return_value = count
        device.is_available.return_value = True
        torch = types.SimpleNamespace(__version__="test", ones=mock.Mock(),
                                      cuda=device, npu=device, flagos=device, musa=device)
        torch.ones.return_value.sum.return_value.item.return_value = 4
        return {"torch": torch, "torch_npu": types.SimpleNamespace(__version__="npu"),
                "torch_musa": types.SimpleNamespace(__version__="musa"),
                "torch_fl": types.SimpleNamespace(__version__="fl"),
                "flagcx._C": types.SimpleNamespace(_torch_backend=compiled, __file__="flagcx.so")}

    def test_flagos_imports_only_unified_runtime_on_both_platforms(self):
        for adaptor in ("ascend", "iluvatar", "musa", "ppu"):
            modules = self.modules()
            with self.subTest(adaptor=adaptor), mock.patch.dict(os.environ), \
                    mock.patch.object(preflight.importlib, "import_module",
                                      side_effect=modules.__getitem__) as loader:
                report = preflight.check_runtime(adaptor, "flagos", extension=True)
            self.assertEqual(loader.call_args_list,
                             [mock.call("torch_fl"), mock.call("torch"), mock.call("flagcx._C")])
            self.assertEqual(report["backend"], "flagos")
            self.assertEqual(report["device"], "flagos")
            self.assertEqual(modules["torch"].ones.call_args_list,
                             [mock.call(4, device=f"flagos:{i}") for i in range(4)])

    def test_matrix_requires_exact_wheel_provider_and_compiled_backend(self):
        packages = {"torch": "2.13.0.post1+musa20261110", "torch_musa": "2.13.0.post1+musa20261110"}
        compiled = types.SimpleNamespace(_torch_backend="vendor", __file__="flagcx.so")
        with mock.patch.object(preflight, "version", side_effect=packages.__getitem__), \
                mock.patch.object(preflight.importlib, "import_module", return_value=compiled):
            expected = packages["torch"]
            provider = "torch_musa==" + expected
            self.assertEqual(preflight.verify_matrix_runtime(expected, provider)["packages"], packages)
            with self.assertRaisesRegex(RuntimeError, "torch: expected"):
                preflight.verify_matrix_runtime("2.13.0", provider)
            with self.assertRaisesRegex(RuntimeError, "torch_musa: expected"):
                preflight.verify_matrix_runtime(expected, "torch_musa==2.13.0")
            compiled._torch_backend = "flagos"
            with self.assertRaisesRegex(RuntimeError, "flagos extension"):
                preflight.verify_matrix_runtime(expected, provider)

    def test_matrix_imports_once_and_preserves_device_checks(self):
        for platform in ("ascend", "iluvatar", "mthreads", "ppu", "metax"):
            modules = self.modules(compiled="vendor")
            compiled = modules["flagcx._C"]
            compiled._pool_stream_info = mock.Mock(side_effect=lambda i: {
                "device": f"cuda:{i}", "caller_restored": True,
                "pool_stream_id": 1, "native_handle": 42})
            compiled._current_stream_info = mock.Mock(side_effect=lambda i: {
                "device": f"cuda:{i}", "native_handle": 0,
                "is_default": True, "allows_null_default": False, "sync_uses_pool": True})
            with self.subTest(platform=platform), mock.patch.dict(os.environ, FLAGCX_CI_PLATFORM=platform), \
                    mock.patch.object(preflight, "version", return_value="2.13.0"), \
                    mock.patch.object(preflight.importlib, "import_module",
                                      side_effect=modules.__getitem__) as loader:
                report = preflight.verify_matrix_runtime("2.13.0", "")
                self.assertEqual(report["extension"], "flagcx.so")
                self.assertEqual(loader.call_args_list.count(mock.call("flagcx._C")), 1)
                probes = 4 if platform == "metax" else 0
                self.assertEqual(modules["torch"].ones.call_count, probes)
                self.assertEqual(compiled._pool_stream_info.call_count, probes)
                self.assertEqual(compiled._current_stream_info.call_count, probes)
                compiled._torch_backend = "flagos"
                with self.assertRaisesRegex(RuntimeError, "flagos"):
                    preflight.verify_matrix_runtime("2.13.0", "")

    def test_package_preflight_before_extension_build_reports_missing_provider(self):
        provider = "torch_musa==2.9.1"
        with mock.patch.object(preflight, "version", side_effect=[
                "2.9.1+musa5.2.0", preflight.PackageNotFoundError("torch_musa")]), \
                mock.patch.object(preflight.importlib, "import_module") as loader:
            with self.assertRaisesRegex(RuntimeError, "expected torch_musa==2.9.1, package missing") as error:
                preflight.verify_packages("2.9.1+musa5.2.0", provider)
            self.assertIn(sys.executable, str(error.exception))
            loader.assert_not_called()

    def test_matrix_selects_release_interpreter_before_platform_handler(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            envdir = root / "release venv"
            subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(envdir)], check=True)
            python = envdir / "bin/python3"
            site = Path(subprocess.check_output([python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                                                text=True).strip())
            metadata = site / "torch-1.0+fixture.dist-info"
            metadata.mkdir()
            (metadata / "METADATA").write_text("Name: torch\nVersion: 1.0+fixture\n")
            ci = root / ".github/scripts/ci"
            ci.mkdir(parents=True)
            for name in ("timeouts.sh", "torch_runtime_preflight.py"):
                (ci / name).symlink_to(PREFLIGHT.with_name(name))
            (ci / "run_with_timeout.sh").write_text('exec "$@"\n')
            (ci / "run_iluvatar_workload.sh").write_text('echo "handler Python: $PYTHON_BIN"\n')
            env = dict(os.environ, GITHUB_WORKSPACE=tmp, VIRTUAL_ENV=str(envdir),
                       FLAGCX_EXPECT_TORCH="1.0+fixture", FLAGCX_EXPECT_PROVIDERS="")
            env.pop("PYTHON_BIN", None)
            command = ["bash", str(PREFLIGHT.with_name("run_hardware_workload.sh")),
                       "iluvatar", "torch-api", "unused", ""]
            result = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"handler Python: {python}", result.stdout)
            env.update(PYTHON_BIN=str(python), FLAGCX_EXPECT_PROVIDERS="torch_musa==1.0")
            result = subprocess.run(command, env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("expected torch_musa==1.0, package missing", result.stderr)
            self.assertNotIn("handler Python:", result.stdout)

    def test_vendor_preflight_uses_platform_runtime(self):
        for adaptor, package, device in (("ascend", "torch_npu", "npu"),
                                         ("iluvatar", None, "cuda"), ("ppu", None, "cuda"),
                                         ("musa", "torch_musa", "musa")):
            modules = self.modules(compiled="vendor")
            with self.subTest(adaptor=adaptor), mock.patch.dict(os.environ), \
                    mock.patch.object(preflight.importlib, "import_module",
                                      side_effect=modules.__getitem__) as loader:
                preflight.check_runtime(adaptor, "vendor")
            expected = ([mock.call(package)] if package else []) + [mock.call("torch")]
            if adaptor == "musa":
                expected = [mock.call("torch"), mock.call("torch_musa")]
            self.assertEqual(loader.call_args_list, expected)
            self.assertEqual(modules["torch"].ones.call_args_list,
                             [mock.call(4, device=f"{device}:{i}") for i in range(4)])

    def test_vendor_stream_export_preflight(self):
        for adaptor, name in (("metax", "cuda"), ("sunrise", "ptpu")):
            modules = self.modules(compiled="vendor")
            modules["torch_ptpu"] = types.SimpleNamespace()
            modules["torch"].ptpu = modules["torch"].cuda
            extension = modules["flagcx._C"]
            extension._pool_stream_info = lambda i: dict(
                device=f"{name}:{i}", pool_stream_id=4, native_handle=88, caller_restored=True)
            extension._current_stream_info = lambda i: dict(device=f"{name}:{i}", native_handle=42)
            with self.subTest(adaptor=adaptor), mock.patch.dict(os.environ), mock.patch.object(
                    preflight.importlib, "import_module", side_effect=modules.__getitem__):
                self.assertEqual(preflight.check_runtime(adaptor, "vendor", 2, True)["backend"], "vendor")
                caller = dict(native_handle=0, is_default=True, allows_null_default=False,
                              sync_uses_pool=True)
                extension._current_stream_info = lambda i: dict(device=f"{name}:{i}", **caller)
                preflight.check_runtime(adaptor, "vendor", 2, True)
                for invalid in (dict(is_default=False), dict(sync_uses_pool=False)):
                    with mock.patch.dict(caller, invalid), self.assertRaisesRegex(
                            RuntimeError, "unusable stream export"):
                        preflight.check_runtime(adaptor, "vendor", 2, True)
                with mock.patch.dict(caller, allows_null_default=True, sync_uses_pool=False):
                    preflight.check_runtime(adaptor, "vendor", 2, True)
                extension._pool_stream_info = lambda i: dict(
                    device=f"{name}:{i}", pool_stream_id=4, native_handle=0, caller_restored=True)
                with self.assertRaisesRegex(RuntimeError, "unusable stream export"):
                    preflight.check_runtime(adaptor, "vendor", 2, True)
                extension._pool_stream_info = mock.Mock(side_effect=RuntimeError("no native export"))
                with self.assertRaisesRegex(RuntimeError, f"{adaptor}/vendor, torch=test.*no native export"):
                    preflight.check_runtime(adaptor, "vendor", 2, True)

    def test_missing_flagos_runtime_does_not_fall_back(self):
        with mock.patch.dict(os.environ), mock.patch.object(
                preflight.importlib, "import_module", side_effect=ImportError("not installed")) as loader:
            with self.assertRaisesRegex(RuntimeError, "flagos requires torch_fl"):
                preflight.check_runtime("ascend", "flagos")
        loader.assert_called_once_with("torch_fl")

    def test_insufficient_devices_fail_before_compute(self):
        modules = self.modules(count=3)
        with mock.patch.dict(os.environ), mock.patch.object(
                preflight.importlib, "import_module", side_effect=modules.__getitem__):
            with self.assertRaisesRegex(RuntimeError, "requires 4 devices; found 3"):
                preflight.check_runtime("ascend", "flagos")
        modules["torch"].ones.assert_not_called()

    def test_extension_built_for_wrong_backend_is_rejected(self):
        modules = self.modules(compiled="vendor")
        with mock.patch.dict(os.environ), mock.patch.object(
                preflight.importlib, "import_module", side_effect=modules.__getitem__):
            with self.assertRaisesRegex(RuntimeError, "Requested flagos.*vendor"):
                preflight.check_runtime("ascend", "flagos", extension=True)


class WorkloadBackendSelectionTest(unittest.TestCase):
    def run_workload(self, adaptor, *, backend=None, failure=""):
        with tempfile.TemporaryDirectory(prefix="flagcx-backend-selection-") as directory:
            root = Path(directory)
            ci = root / ".github/scripts/ci"
            ci.mkdir(parents=True)
            shutil.copy(ROOT / f".github/scripts/ci/run_{adaptor}_workload.sh", ci)
            shutil.copy(PREFLIGHT, ci)
            # Execute the real workload and preflight. Replace SDK preparation
            # and command timeouts so this test needs neither hardware nor GNU timeout.
            (ci / "timeouts.sh").write_text('flagcx_ci_run() { shift; "$@"; }\n')
            (root / "environment.sh").write_text(
                'export MPI_HOME=/mock/mpi\nFLAGCX_CI_PROJECT_MAKE_ARGS=(USE_FAKE=1)\n'
                'flagcx_ci_configure_suite() { :; }\nflagcx_ci_prepare() { :; }\n'
                'flagcx_ci_validate_rdma() { :; }\n')
            tools = root / "bin"
            tools.mkdir()
            logger = f'''#!{sys.executable}
import json, os, runpy, sys, types
from pathlib import Path
kind, args = Path(sys.argv[0]).name, sys.argv[1:]
with open(os.environ['CALLS'], 'a') as output:
    output.write(json.dumps(dict(kind=kind, args=args,
        backend=os.environ.get('FLAGCX_TORCH_BACKEND'))) + '\\n')
if kind == 'nproc':
    print(2)
if kind == 'python' and args and args[0].endswith('torch_runtime_preflight.py'):
    failure = os.environ['FAILURE']
    device = types.SimpleNamespace(device_count=lambda: 4, is_available=lambda: True,
                                   synchronize=lambda index: None)
    torch = types.ModuleType('torch')
    torch.__version__ = 'controlled'
    torch.cuda = torch.npu = torch.flagos = device
    torch.ones = lambda *a, **kw: types.SimpleNamespace(
        sum=lambda: types.SimpleNamespace(item=lambda: 4))
    sys.modules['torch'] = torch
    sys.modules['torch_fl'] = types.ModuleType('torch_fl')
    sys.modules['torch_npu'] = types.ModuleType('torch_npu')
    compiled = types.ModuleType('flagcx._C')
    compiled.__file__ = 'controlled/flagcx.so'
    compiled._torch_backend = 'wrong' if failure == 'mismatch' else os.environ['FLAGCX_TORCH_BACKEND']
    sys.modules['flagcx._C'] = compiled
    if failure == 'missing-runtime':
        required = 'torch_fl' if os.environ['FLAGCX_TORCH_BACKEND'] == 'flagos' else (
            'torch_npu' if os.environ['TEST_ADAPTOR'] == 'ascend' else 'torch')
        sys.modules[required] = None
    sys.argv = args
    runpy.run_path(args[0], run_name='__main__')
'''
            for tool in ("make", "python", "nproc"):
                path = tools / tool
                path.write_text(logger)
                path.chmod(0o755)
            api = root / "test/script/torch_api_test.sh"
            api.parent.mkdir(parents=True)
            api.write_text('exec "$PYTHON_BIN" api\n')
            calls = root / "calls"
            environment = dict(os.environ, PATH=f"{tools}:{os.environ['PATH']}",
                               GITHUB_WORKSPACE=str(root), FLAGCX_CI_SET_ENV="environment.sh",
                               PYTHON_BIN=str(tools / "python"), CALLS=str(calls),
                               FLAGCX_CI_TORCH_COVERAGE="0", FAILURE=failure,
                               TEST_ADAPTOR=adaptor)
            environment.pop("FLAGCX_TORCH_BACKEND", None)
            if backend is not None:
                environment["FLAGCX_TORCH_BACKEND"] = backend
            result = subprocess.run(["bash", str(ci / f"run_{adaptor}_workload.sh"), "torch-api"],
                                    env=environment, text=True, capture_output=True, timeout=15)
            records = [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []
            return result, records

    def test_selection_survives_preflight_build_import_and_api(self):
        for adaptor in ("ascend", "iluvatar"):
            for backend in (None, "vendor", "flagos"):
                with self.subTest(adaptor=adaptor, backend=backend):
                    result, calls = self.run_workload(adaptor, backend=backend)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertTrue(calls)
                    self.assertTrue(all(call["backend"] == (backend or "vendor") for call in calls))
                    self.assertTrue(any(call["kind"] == "make" for call in calls))
                    self.assertTrue(any("--extension" in call["args"] for call in calls))
                    self.assertTrue(any(call["args"] == ["api"] for call in calls))
                    self.assertIn(f'"backend": "{backend or "vendor"}"', result.stdout)

    def test_invalid_selection_fails_before_build(self):
        for adaptor in ("ascend", "iluvatar"):
            result, calls = self.run_workload(adaptor, backend="unknown")
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(calls, [])

    def test_missing_runtime_fails_before_build_or_api(self):
        for adaptor in ("ascend", "iluvatar"):
            for backend in ("vendor", "flagos"):
                with self.subTest(adaptor=adaptor, backend=backend):
                    result, calls = self.run_workload(adaptor, backend=backend, failure="missing-runtime")
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(any(call["kind"] == "make" or call["args"] == ["api"] for call in calls))
                    self.assertIn("requires", result.stderr)

    def test_mismatched_extension_stops_before_device_suite(self):
        for adaptor in ("ascend", "iluvatar"):
            result, calls = self.run_workload(adaptor, backend="flagos", failure="mismatch")
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(any(call["kind"] == "make" for call in calls))
            self.assertFalse(any(call["args"] == ["api"] for call in calls))
            self.assertIn("Requested flagos", result.stderr)


if __name__ == "__main__":
    unittest.main()
