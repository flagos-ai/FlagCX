#!/usr/bin/env python3
"""Validate the selected Torch integration before build and after import."""
import argparse
import importlib
import json
import os
import sys


def check_runtime(adaptor, backend, devices=4, extension=False, check_tensors=True):
    if backend not in ("vendor", "flagos"):
        raise RuntimeError(f"Invalid FLAGCX_TORCH_BACKEND={backend!r}; expected vendor or flagos")
    os.environ["FLAGCX_TORCH_BACKEND"] = backend
    vendor_runtimes = {"ascend": ("torch_npu", "npu"), "iluvatar": (None, "cuda"),
                       "musa": ("torch_musa", "musa"), "ppu": (None, "cuda"),
                       "metax": (None, "cuda"), "sunrise": ("torch_ptpu", "ptpu")}
    if backend == "flagos":
        package, device_name = "torch_fl", "flagos"
    else:
        package, device_name = vendor_runtimes[adaptor]
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    try:
        runtime = importlib.import_module(package) if package else None
        torch = importlib.import_module("torch")
    except ImportError as error:
        raise RuntimeError(f"{adaptor}/{backend} requires {package or 'torch'}: {error}") from error
    device_module = getattr(torch, device_name, None)
    if device_module is None:
        raise RuntimeError(f"{adaptor}/{backend} did not register torch.{device_name}")
    if hasattr(device_module, "is_available") and not device_module.is_available():
        raise RuntimeError(f"{adaptor}/{backend} cannot access the accelerator")
    count = device_module.device_count()
    if count < devices:
        raise RuntimeError(f"{adaptor}/{backend} requires {devices} devices; found {count}")
    for index in range(devices) if check_tensors else ():
        tensor = torch.ones(4, device=f"{device_name}:{index}")
        if tensor.sum().item() != 4:
            raise RuntimeError(f"{adaptor}/{backend} device {index} produced an invalid result")
        device_module.synchronize(index)
    report = dict(adaptor=adaptor, backend=backend, device=device_name,
                  devices=count, torch=torch.__version__, python=sys.executable)
    if runtime is not None:
        report["runtime"] = package
        report["runtime_version"] = getattr(runtime, "__version__", "unknown")
    if extension:
        compiled = importlib.import_module("flagcx._C")
        actual = getattr(compiled, "_torch_backend", None)
        if actual != backend:
            raise RuntimeError(f"Requested {backend} but loaded FlagCX extension reports {actual!r}")
        report["extension"] = compiled.__file__
        if backend == "vendor" and adaptor in ("metax", "sunrise"):
            for index in range(devices):
                try:
                    pool = compiled._pool_stream_info(index)
                    caller = compiled._current_stream_info(index)
                    if (not pool["caller_restored"] or not pool["pool_stream_id"]
                            or not pool["native_handle"] or not caller["native_handle"]
                            or pool["device"] != f"{device_name}:{index}"
                            or caller["device"] != pool["device"]):
                        raise RuntimeError(f"unusable stream export: current={caller}, pool={pool}")
                except RuntimeError as error:
                    raise RuntimeError(f"{adaptor}/{backend}, torch={torch.__version__}, "
                                       f"device={index}: native stream export failed: {error}") from error
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptor", choices=("ascend", "iluvatar", "musa", "ppu", "metax", "sunrise"), required=True)
    parser.add_argument("--devices", type=int, default=4)
    parser.add_argument("--extension", action="store_true")
    parser.add_argument("--devices-already-checked", action="store_true")
    args = parser.parse_args()
    backend = os.getenv("FLAGCX_TORCH_BACKEND", "vendor")
    print(json.dumps(check_runtime(args.adaptor, backend, devices=args.devices, extension=args.extension,
                                   check_tensors=not args.devices_already_checked),
                     sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
