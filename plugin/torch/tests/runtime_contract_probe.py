"""Diagnostic for real Torch pool identity; requires the built FlagCX extension."""
from contextlib import contextmanager, nullcontext
import argparse
import importlib
import json
import os

VENDOR_PACKAGES = {
    "ascend": "torch_npu", "cambricon": "torch_mlu", "musa": "torch_musa",
    "tsm": "torch_txda", "enflame": "torch_gcu", "sunrise": "torch_ptpu",
}
ADAPTORS = (
    "auto", "nvidia", "ppu", "iluvatar", "klx", "metax", "amd", "du",
    "cambricon", "musa", "ascend", "enflame", "tsm", "sunrise",
)


def load_runtime(backend, adaptor):
    os.environ["FLAGCX_TORCH_BACKEND"] = backend
    if backend == "flagos":
        importlib.import_module("torch_fl")
    elif adaptor in VENDOR_PACKAGES:
        if adaptor == "musa":
            # Keep Torch from loading FlagCX while torch_musa is initializing.
            os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
            importlib.import_module("torch")
        importlib.import_module(VENDOR_PACKAGES[adaptor])
    import torch
    import flagcx
    from flagcx import _C
    compiled = getattr(_C, "_torch_backend", None)
    if compiled != backend:
        raise RuntimeError(f"Requested {backend!r}, loaded {compiled!r} "
                           f"from {getattr(_C, '__file__', '<unknown>')}")
    return torch, _C


def probe(torch, extension, device, samples):
    observations = [dict(extension._pool_stream_info(device)) for _ in range(samples)]
    if not all(item["caller_restored"] for item in observations):
        raise AssertionError("Pool acquisition/native export changed the caller stream")
    if len({item["device"] for item in observations}) != 1:
        raise AssertionError("Pool returned inconsistent devices")
    if observations[0]["device"].rpartition(":")[2] != str(device):
        raise AssertionError("Pool returned a device other than the requested device")
    if any(item["pool_stream_id"] == 0 for item in observations):
        raise AssertionError("Default-stream ID 0 cannot establish the pool contract")
    if any(not item["native_handle"] for item in observations):
        raise AssertionError("Pool returned a null native handle")
    by_stream = {}
    by_handle = {}
    for item in observations:
        key = (item["device"], item["pool_stream_id"])
        handle = item["native_handle"]
        previous = by_stream.setdefault(key, handle)
        if previous != handle:
            raise AssertionError(
                f"{key[0]} pool stream {key[1]} changed native handle from {previous} to {handle}"
            )
        previous_id = by_handle.setdefault(handle, item["pool_stream_id"])
        if previous_id != item["pool_stream_id"]:
            raise AssertionError(
                f"{key[0]} pool streams {previous_id} and {key[1]} exported the same handle {handle}"
            )
    if len(by_stream) == samples:
        raise AssertionError("No pool stream ID reuse observed; increase samples or fix pool")
    return {
        "torch": torch.__version__, "device": observations[0]["device"],
        "samples": samples, "native_handles": len(by_handle),
        "stream_identities": len(by_stream), "caller_restored": True,
    }


@contextmanager
def measured_default_stream(extension, module, device):
    # Some private-use modules only expose their current stream. A fresh
    # worker can still measure it if c10 independently confirms its identity.
    context = (module.stream(module.default_stream(device))
               if hasattr(module, "default_stream") else nullcontext())
    with context:
        info = dict(extension._current_stream_info(device.index))
        if info["device"] != str(device) or not info["is_default"]:
            raise AssertionError(f"Unable to select the device's c10 default stream: {info}")
        yield info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("vendor", "flagos"),
                        default=os.getenv("FLAGCX_TORCH_BACKEND", "vendor"))
    parser.add_argument("--adaptor", choices=ADAPTORS, default="auto")
    parser.add_argument("--device", type=int, default=int(os.getenv("LOCAL_RANK", "0")))
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--device-count", action="store_true")
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    torch, extension = load_runtime(args.backend, args.adaptor)
    if args.device_count:
        device = torch.device(extension._pool_stream_info(args.device)["device"])
        # Vendor libraries can write to stdout on both startup and teardown.
        count = getattr(torch, device.type).device_count()
        print(f"\nFLAGCX_DEVICE_COUNT={count}", flush=True)
        return
    report = probe(torch, extension, args.device, args.samples)
    device = torch.device(report["device"])
    with measured_default_stream(extension, getattr(torch, device.type), device) as info:
        report["default_stream"] = info
    report.update(requested_backend=args.backend, compiled_backend=extension._torch_backend)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
