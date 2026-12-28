import ctypes
import os
import tempfile
import unittest
from unittest import mock


import flagcx.api as flagcx_api
from flagcx.api import (
    FLAGCX_UNIQUE_ID_BYTES,
    FLAGCXLibrary,
    flagcxUniqueId,
)


class FlagcxUniqueIdTest(unittest.TestCase):
    def test_size_matches_public_abi(self):
        self.assertEqual(FLAGCX_UNIQUE_ID_BYTES, 256)
        self.assertEqual(ctypes.sizeof(flagcxUniqueId), FLAGCX_UNIQUE_ID_BYTES)

    def test_round_trip_preserves_public_id(self):
        data = bytes(i % 256 for i in range(FLAGCX_UNIQUE_ID_BYTES))

        unique_id = FLAGCXLibrary.unique_id_from_bytes(None, data)

        round_trip = bytes(unique_id.internal)
        self.assertEqual(round_trip, data)

    def test_rejects_incorrect_sizes(self):
        for size in (FLAGCX_UNIQUE_ID_BYTES - 1, FLAGCX_UNIQUE_ID_BYTES + 1):
            with self.subTest(size=size):
                with self.assertRaisesRegex(ValueError, str(size)):
                    FLAGCXLibrary.unique_id_from_bytes(None, bytes(size))


class FlagcxP2pDrainTest(unittest.TestCase):
    def test_drain_distinguishes_progress_errors_from_unsupported_backends(self):
        lib = FLAGCXLibrary.__new__(FLAGCXLibrary)
        for name in ("flagcxP2pEngineDrain", "flagcxP2pEngineConnDrain"):
            with self.subTest(name=name):
                drain = getattr(lib, name)
                handle = ctypes.c_void_p(1)
                lib._funcs = {
                    name: mock.Mock(side_effect=[7, 1, 0, 9]),
                    "flagcxGetErrorString": lambda code: b"device failure",
                }
                self.assertIs(drain(handle), False)
                with self.assertRaisesRegex(RuntimeError, "device failure"):
                    drain(handle)
                self.assertIs(drain(handle), True)
                with self.assertRaises(NotImplementedError):
                    drain(handle)
                del lib._funcs[name]
                with self.assertRaises(NotImplementedError):
                    drain(handle)


class FlagcxDefaultLibraryTest(unittest.TestCase):
    """The resolver must keep searching when FLAGCX_PATH is set but unusable."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name
        # A second, distinct root for the module itself: the resolver's
        # repo-root fallback must land outside FLAGCX_PATH, or its path is
        # indistinguishable from the FLAGCX_PATH candidates.
        pkg = tempfile.TemporaryDirectory()
        self.addCleanup(pkg.cleanup)
        self.pkg_root = pkg.name
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("FLAGCX_PATH", None)
        # Move the package directory out of the source tree so the search is
        # not satisfied by this checkout's own build/ directory.
        self.module_file = os.path.join(
            self.pkg_root, "src", "flagcx", "api.py"
        )
        module_file = mock.patch.object(
            flagcx_api, "__file__", self.module_file
        )
        module_file.start()
        self.addCleanup(module_file.stop)

    @staticmethod
    def _touch(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w"):
            pass
        return path

    def test_flagcx_path_lib_dir_wins(self):
        os.environ["FLAGCX_PATH"] = self.root
        expected = self._touch(
            os.path.join(self.root, "lib", "libflagcx.so")
        )

        self.assertEqual(FLAGCXLibrary._find_default_library(), expected)

    def test_packaged_soname_under_flagcx_path(self):
        os.environ["FLAGCX_PATH"] = self.root
        expected = self._touch(
            os.path.join(self.root, "lib", "libflagcx.so.0")
        )

        self.assertEqual(FLAGCXLibrary._find_default_library(), expected)

    def test_unusable_flagcx_path_still_searches_package_dir(self):
        barren = self._touch(os.path.join(self.root, "keep", "file"))
        os.environ["FLAGCX_PATH"] = os.path.dirname(barren)
        expected = self._touch(
            os.path.join(os.path.dirname(self.module_file), "lib", "libflagcx.so")
        )

        self.assertEqual(FLAGCXLibrary._find_default_library(), expected)

    def test_falls_back_to_system_library(self):
        with mock.patch(
            "ctypes.util.find_library", return_value="libflagcx.so.0"
        ) as find_library:
            found = FLAGCXLibrary._find_default_library()

        find_library.assert_called_once_with("flagcx")
        self.assertEqual(found, "libflagcx.so.0")

    def test_reports_every_searched_location(self):
        os.environ["FLAGCX_PATH"] = self.root
        with mock.patch("ctypes.util.find_library", return_value=None):
            with self.assertRaises(FileNotFoundError) as caught:
                FLAGCXLibrary._find_default_library()

        message = str(caught.exception)
        for path in (
            os.path.join(self.root, "lib", "libflagcx.so"),
            os.path.join(self.root, "build", "lib", "libflagcx.so"),
            os.path.join(self.root, "lib", "libflagcx.so.0"),
            os.path.join(
                os.path.dirname(self.module_file), "lib", "libflagcx.so"
            ),
            os.path.join(self.pkg_root, "build", "lib", "libflagcx.so"),
        ):
            self.assertIn(path, message)
        self.assertIn("system library lookup", message)


class FlagcxDataTypeEnumTest(unittest.TestCase):
    def test_bool_maps_to_uint8(self):
        import torch

        enum = flagcx_api.flagcxDataTypeEnum
        for dtype in (torch.uint8, torch.bool):
            with self.subTest(dtype=dtype):
                self.assertEqual(enum.from_torch(dtype), enum.flagcxUint8)

    def test_unsupported_dtype_raises(self):
        import torch

        # FP8 stays rejected: a reduction on its encoded bytes as uint8 would
        # silently produce wrong values.
        for dtype in (torch.complex64, torch.float8_e4m3fn, torch.float8_e5m2):
            with self.subTest(dtype=dtype):
                with self.assertRaisesRegex(ValueError, "Unsupported dtype"):
                    flagcx_api.flagcxDataTypeEnum.from_torch(dtype)


if __name__ == "__main__":
    unittest.main()
