import ctypes
import ctypes.util
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch.distributed import ReduceOp

API_PATH = Path(__file__).resolve().parents[4] / "src" / "flagcx" / "api.py"
API_SPEC = importlib.util.spec_from_file_location("flagcx_api_coverage_existing", API_PATH)
api = importlib.util.module_from_spec(API_SPEC)
sys.modules[API_SPEC.name] = api
API_SPEC.loader.exec_module(api)
FLAGCX_UNIQUE_ID_BYTES = api.FLAGCX_UNIQUE_ID_BYTES
FLAGCXLibrary = api.FLAGCXLibrary
flagcxDataTypeEnum = api.flagcxDataTypeEnum
flagcxRedOpTypeEnum = api.flagcxRedOpTypeEnum


class TorchEnumConversionTest(unittest.TestCase):
    def test_supported_tensor_dtypes_map_to_flagcx_values(self):
        expected = {
            torch.int8: flagcxDataTypeEnum.flagcxInt8,
            torch.uint8: flagcxDataTypeEnum.flagcxUint8,
            torch.int32: flagcxDataTypeEnum.flagcxInt32,
            torch.int64: flagcxDataTypeEnum.flagcxInt64,
            torch.float16: flagcxDataTypeEnum.flagcxFloat16,
            torch.float32: flagcxDataTypeEnum.flagcxFloat32,
            torch.float64: flagcxDataTypeEnum.flagcxFloat64,
            torch.bfloat16: flagcxDataTypeEnum.flagcxBfloat16,
            torch.bool: flagcxDataTypeEnum.flagcxUint8,
        }

        for dtype, flagcx_dtype in expected.items():
            with self.subTest(dtype=dtype):
                self.assertEqual(flagcxDataTypeEnum.from_torch(dtype), flagcx_dtype)

    def test_unsupported_tensor_dtype_reports_the_value(self):
        with self.assertRaisesRegex(ValueError, "Unsupported dtype"):
            flagcxDataTypeEnum.from_torch(torch.complex64)

    def test_supported_reduction_operations_map_to_flagcx_values(self):
        expected = {
            ReduceOp.SUM: flagcxRedOpTypeEnum.flagcxSum,
            ReduceOp.PRODUCT: flagcxRedOpTypeEnum.flagcxProd,
            ReduceOp.MAX: flagcxRedOpTypeEnum.flagcxMax,
            ReduceOp.MIN: flagcxRedOpTypeEnum.flagcxMin,
            ReduceOp.AVG: flagcxRedOpTypeEnum.flagcxAvg,
        }

        for operation, flagcx_operation in expected.items():
            with self.subTest(operation=operation):
                self.assertEqual(
                    flagcxRedOpTypeEnum.from_torch(operation), flagcx_operation
                )

    def test_unsupported_reduction_operation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported op"):
            flagcxRedOpTypeEnum.from_torch(ReduceOp.BAND)


class UniqueIdConversionTest(unittest.TestCase):
    def test_exact_size_bytes_round_trip(self):
        payload = bytes(range(256))
        library = object.__new__(FLAGCXLibrary)

        unique_id = library.unique_id_from_bytes(payload)

        self.assertEqual(ctypes.sizeof(unique_id), FLAGCX_UNIQUE_ID_BYTES)
        self.assertEqual(bytes(unique_id.internal), payload)

    def test_short_and_long_payloads_are_rejected(self):
        library = object.__new__(FLAGCXLibrary)
        for payload in (b"short", bytes(FLAGCX_UNIQUE_ID_BYTES + 1)):
            with self.subTest(size=len(payload)):
                with self.assertRaisesRegex(ValueError, "Expected 256 bytes"):
                    library.unique_id_from_bytes(payload)


class DefaultLibraryDiscoveryTest(unittest.TestCase):
    def test_flagcx_path_checks_supported_install_layouts_in_order(self):
        candidates = [
            "/opt/flagcx/lib/libflagcx.so",
            "/opt/flagcx/build/lib/libflagcx.so",
            "/opt/flagcx/lib/libflagcx.so.0",
        ]
        with mock.patch.dict(os.environ, {"FLAGCX_PATH": "/opt/flagcx"}), \
                mock.patch(
                    "os.path.isfile", side_effect=lambda path: path in candidates
                ), \
                mock.patch.object(ctypes.util, "find_library") as find_library:
            self.assertEqual(FLAGCXLibrary._find_default_library(), candidates[0])
            find_library.assert_not_called()

        for index, expected_path in enumerate(candidates[1:], start=1):
            available_paths = set(candidates[index:])
            with self.subTest(expected_path=expected_path), \
                    mock.patch.dict(os.environ, {"FLAGCX_PATH": "/opt/flagcx"}), \
                    mock.patch("os.path.isfile",
                               side_effect=lambda path: path in available_paths), \
                    mock.patch.object(ctypes.util, "find_library") as find_library:
                self.assertEqual(FLAGCXLibrary._find_default_library(), expected_path)
                find_library.assert_not_called()

    def test_package_library_is_checked_before_system_lookup(self):
        package_library = os.path.join(
            os.path.dirname(os.path.abspath(api.__file__)), "lib", "libflagcx.so"
        )
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch(
                    "os.path.isfile", side_effect=lambda path: path == package_library
                ), \
                mock.patch.object(ctypes.util, "find_library") as find_library:
            self.assertEqual(FLAGCXLibrary._find_default_library(), package_library)
            find_library.assert_not_called()

    def test_system_library_lookup_is_used_after_package_paths(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch("os.path.isfile", return_value=False), \
                mock.patch.object(ctypes.util, "find_library", return_value="libflagcx.so"):
            self.assertEqual(FLAGCXLibrary._find_default_library(), "libflagcx.so")

    def test_missing_library_error_lists_flagcx_path_guidance(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch("os.path.isfile", return_value=False), \
                mock.patch.object(ctypes.util, "find_library", return_value=None):
            with self.assertRaisesRegex(FileNotFoundError, "Set FLAGCX_PATH"):
                FLAGCXLibrary._find_default_library()


if __name__ == "__main__":
    unittest.main()
