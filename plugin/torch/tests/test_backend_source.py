"""Architectural boundaries; lifecycle behavior is tested in real C++."""
from pathlib import Path
import unittest

PLUGIN_DIR = Path(__file__).resolve().parents[1]
SOURCE = (PLUGIN_DIR / "flagcx/src/backend_flagcx.cpp").read_text()
HEADER = (PLUGIN_DIR / "flagcx/include/backend_flagcx.hpp").read_text()

def function_body(text, begin, end):
    return text.split(begin, 1)[1].split(end, 1)[0]

class BackendBoundaryTest(unittest.TestCase):
    def test_no_plugin_owned_native_communication_stream(self):
        self.assertNotIn("->streamCreate", SOURCE)
        self.assertNotIn("->streamDestroy", SOURCE)
        self.assertNotIn("aclStreams_", HEADER)

    def test_public_lifecycle_has_no_vendor_runtime_headers(self):
        for name in ["stream_guard_flagcx.hpp", "event_fence_flagcx.hpp", "execution_flagcx.hpp"]:
            text = (PLUGIN_DIR / "flagcx/include" / name).read_text()
            for native in ["acl/acl", "cuda_runtime", "tops_runtime", "tx_runtime", "torch_npu", "torch_gcu"]:
                self.assertNotIn(native, text)

    def test_enflame_gather_and_scatter_avoid_broken_eccl_primitives(self):
        gather = function_body(
            SOURCE,
            "flagcxBackend::gather",
            "c10::intrusive_ptr<Work> flagcxBackend::reduce",
        )
        scatter = function_body(
            SOURCE,
            "flagcxBackend::scatter",
            "c10::intrusive_ptr<Work> flagcxBackend::send",
        )

        for body in (gather, scatter):
            self.assertIn(
                "defined(FLAGCX_TORCH_BACKEND_FLAGOS) && defined(USE_ENFLAME_ADAPTOR)",
                body,
            )
        self.assertIn("flagcxAllGather", gather)
        self.assertIn("flagcxGather", gather)
        self.assertIn("flagcxBroadcast", scatter)
        self.assertIn("flagcxScatter", scatter)
