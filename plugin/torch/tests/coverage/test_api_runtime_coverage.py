import ctypes
import importlib.util
import sys
import unittest
from pathlib import Path


API_PATH = Path(__file__).resolve().parents[4] / "src" / "flagcx" / "api.py"
API_SPEC = importlib.util.spec_from_file_location("flagcx_api_coverage", API_PATH)
api = importlib.util.module_from_spec(API_SPEC)
sys.modules[API_SPEC.name] = api
API_SPEC.loader.exec_module(api)


class FlagCXApiRuntimeCoverageTest(unittest.TestCase):
    def make_library(self, functions):
        library = object.__new__(api.FLAGCXLibrary)
        library._funcs = functions
        return library

    def test_version_call_decodes_numeric_version(self):
        def get_version(version_pointer):
            version = ctypes.cast(version_pointer, ctypes.POINTER(ctypes.c_int))
            version.contents.value = 20407
            return 0

        library = self.make_library({"flagcxGetVersion": get_version})

        self.assertEqual(library.flagcxGetVersion(), "2.4.7")

    def test_collective_wrapper_forwards_arguments_and_propagates_native_error(self):
        calls = []

        def all_reduce(*args):
            calls.append(args)
            return 17

        library = self.make_library(
            {
                "flagcxAllReduce": all_reduce,
                "flagcxGetErrorString": lambda result: b"invalid communicator",
            }
        )
        send = ctypes.c_void_p(0x1000)
        receive = ctypes.c_void_p(0x2000)
        communicator = ctypes.c_void_p(0x3000)
        stream = ctypes.c_void_p(0x4000)

        with self.assertRaisesRegex(RuntimeError, "invalid communicator"):
            library.flagcxAllReduce(send, receive, 16, 7, 0, communicator, stream)

        self.assertEqual(
            calls,
            [(send, receive, 16, 7, 0, communicator, stream)],
        )

    def test_communication_initialization_returns_native_handle(self):
        received = {}

        def init_rank(communicator_pointer, world_size, unique_id_pointer, rank):
            received["world_size"] = world_size
            received["rank"] = rank
            communicator = ctypes.cast(
                communicator_pointer, ctypes.POINTER(ctypes.c_void_p)
            )
            communicator.contents.value = 0x1234
            received["unique_id"] = ctypes.cast(
                unique_id_pointer, ctypes.POINTER(api.flagcxUniqueId)
            ).contents
            return 0

        library = self.make_library({"flagcxCommInitRank": init_rank})
        unique_id = api.flagcxUniqueId()

        communicator = library.flagcxCommInitRank(4, unique_id, 2)

        self.assertEqual(communicator.value, 0x1234)
        self.assertEqual(received["world_size"], 4)
        self.assertEqual(received["rank"], 2)
        self.assertEqual(
            ctypes.addressof(received["unique_id"]), ctypes.addressof(unique_id)
        )

    def test_device_memory_creation_handles_optional_window(self):
        calls = []

        def create_device_memory(communicator, buffer, size, window, memory_pointer):
            calls.append((communicator, buffer.value, size.value, window))
            memory = ctypes.cast(memory_pointer, ctypes.POINTER(ctypes.c_void_p))
            memory.contents.value = 0x5678
            return 0

        library = self.make_library({"flagcxDevMemCreate": create_device_memory})
        communicator = ctypes.c_void_p(0x1234)
        window = ctypes.c_void_p(0x4321)

        memory = library.flagcxDevMemCreate(communicator, 0x2000, 4096, window)

        self.assertEqual(memory.value, 0x5678)
        self.assertEqual(calls[0][:3], (communicator, 0x2000, 4096))
        self.assertEqual(calls[0][3], window)

    def test_device_memory_creation_uses_null_window_by_default(self):
        captured_windows = []

        def create_device_memory(communicator, buffer, size, window, memory_pointer):
            captured_windows.append(window)
            return 0

        library = self.make_library({"flagcxDevMemCreate": create_device_memory})

        library.flagcxDevMemCreate(ctypes.c_void_p(1), 0x2000, 64)

        self.assertEqual(len(captured_windows), 1)
        self.assertIsInstance(captured_windows[0], ctypes.c_void_p)
        self.assertIsNone(captured_windows[0].value)


if __name__ == "__main__":
    unittest.main()
