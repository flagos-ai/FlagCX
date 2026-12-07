#!/usr/bin/env python3
"""Probe one physical CoreX device through the CUDA driver API."""

import ctypes
import os
import re
import subprocess
import sys

CUDA_SUCCESS = 0


def call(lib, name, *args):
    fn = getattr(lib, name)
    fn.restype = ctypes.c_int
    return fn(*args)


def probe():
    lib = ctypes.CDLL("libcuda.so.1")
    if call(lib, "cuInit", ctypes.c_uint(0)) != CUDA_SUCCESS:
        return 1
    count = ctypes.c_int()
    if call(lib, "cuDeviceGetCount", ctypes.byref(count)) != CUDA_SUCCESS or count.value < 1:
        return 1
    device = ctypes.c_int()
    if call(lib, "cuDeviceGet", ctypes.byref(device), ctypes.c_int(0)) != CUDA_SUCCESS:
        return 1
    context = ctypes.c_void_p()
    if call(lib, "cuDevicePrimaryCtxRetain", ctypes.byref(context), device) != CUDA_SUCCESS:
        return 1
    if call(lib, "cuCtxSetCurrent", context) != CUDA_SUCCESS:
        return 1
    pointer = ctypes.c_uint64()
    if call(lib, "cuMemAlloc_v2", ctypes.byref(pointer), ctypes.c_size_t(4096)) != CUDA_SUCCESS:
        return 1
    if call(lib, "cuMemFree_v2", pointer) != CUDA_SUCCESS:
        return 1
    return 0 if call(lib, "cuDevicePrimaryCtxRelease", device) == CUDA_SUCCESS else 1


def main():
    if "--report" not in sys.argv:
        return probe()
    report = sys.stdin.read().splitlines()
    allowed = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
    allowed = None if allowed == "all" else set(allowed.split(","))
    devices = []
    seen = set()
    for index, line in enumerate(report[:-1]):
        match = re.match(r"\s*\|\s*(\d+)\s+Iluvatar\s+", line)
        if match is None:
            continue
        memory = re.search(r"(\d+)MiB\s*/\s*(\d+)MiB", report[index + 1])
        if memory is None:
            continue
        physical, used = int(match.group(1)), int(memory.group(1))
        if physical in seen or (allowed is not None and str(physical) not in allowed):
            continue
        seen.add(physical)
        if used > 256:
            print(f"GPU {physical}: {used} MiB in use; skipping", file=sys.stderr, flush=True)
            continue
        env = dict(os.environ, COREX_VISIBLE_DEVICES="all", CUDA_VISIBLE_DEVICES=str(physical))
        result = subprocess.run(
            ["timeout", "--signal=TERM", "--kill-after=3s", "15s", sys.executable, __file__],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if result.returncode == 0:
            devices.append(physical)
            print(f"GPU {physical}: idle and healthy", file=sys.stderr, flush=True)
        else:
            print(f"GPU {physical}: context probe failed; skipping", file=sys.stderr, flush=True)
        if len(devices) == 4:
            print(",".join(map(str, devices)))
            return 0
    print(f"Found only {len(devices)} idle healthy GPUs; four required", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
