#!/usr/bin/env python3
"""Validate native shell build records and prepare wheel-only JSON metadata."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checksum(path):
    with Path(path).open("rb") as source:
        result = subprocess.check_output(["cksum"], stdin=source)
    return tuple(int(value) for value in result.split())


def configuration(signature):
    records = bytes.fromhex(signature).decode("ascii").splitlines()
    result = {}
    for record in records:
        kind, name, value = record.split(" ", 2)
        result.setdefault(kind, {})[name] = bytes.fromhex(value).decode("utf-8")
    if result.get("schema", {}).get("version") != "2":
        raise ValueError("unsupported Device IR configuration")
    return result


def verify(args):
    build = Path(args.build_dir).resolve()
    lines = (build / "lib/.flagcx_device_build").read_text().splitlines()
    if not lines or lines[0] != "flagcx-device-ir-build-v2":
        raise ValueError("missing or unsupported Device IR build record")
    signature = None
    native_sum = None
    files = {}
    for line in lines[1:]:
        words = line.split(" ", 3)
        if words[0] == "config" and signature is None:
            signature = words[1]
        elif words[0] == "native" and native_sum is None:
            native_sum = tuple(words[1:])
        elif words[0] == "file" and len(words) == 4 and words[3] not in files:
            files[words[3]] = (int(words[1]), int(words[2]))
        else:
            raise ValueError("invalid or duplicate Device IR build record")
    details = configuration(signature)
    fields = details.get("field", {})
    if fields.get("platform") != args.platform or fields.get("arch") != args.arch:
        raise ValueError("Device IR payload does not match the requested platform/architecture")
    if args.backend:
        expected_trait = "-DFLAGCX_COMM_TRAITS_" + args.backend.upper()
        if expected_trait not in fields.get("backend", "").split():
            raise ValueError("Device IR payload does not match the requested backend")
    state = (build / "obj/llvm_ir/.config").read_text().strip()
    if state != signature:
        raise ValueError("Device IR payload has an outdated configuration")
    native = build / ".build-config"
    if (not native.is_file() or native_sum is None or "-" in native_sum
            or tuple(map(int, native_sum)) != checksum(native)):
        raise ValueError("Device IR payload does not match the native library build")
    names = (build / "include/.flagcx_device_headers").read_text().splitlines()
    expected = {"lib/libflagcx_device.bc"} | {"include/" + name for name in names}
    if args.platform == "ascend":
        expected.update({"lib/libflagcx_device.vec.bc", "lib/libflagcx_device.cube.bc"})
        alias = build / "lib/libflagcx_device.bc"
        if not alias.is_symlink() or os.readlink(alias) != "libflagcx_device.vec.bc":
            raise ValueError("Ascend default bitcode must be a relative symlink to libflagcx_device.vec.bc")
    if not names or set(files) != expected:
        raise ValueError("Device IR payload/header manifest is incomplete or outdated")
    payload = {}
    for name, recorded in files.items():
        path = (build / name).resolve()
        path.relative_to(build)
        if checksum(path) != recorded:
            raise ValueError(f"Device IR payload checksum mismatch: {name}")
        payload[name] = digest(path)
    # JSON is produced only by the wheel's existing Python interpreter.
    result = {"schema": 2, "configuration": details, "signature": signature,
              "native_config_sha256": digest(native), "files": payload}
    manifest = build / "lib/.flagcx_device_build.json"
    fd, temporary = tempfile.mkstemp(prefix=manifest.name + ".", dir=manifest.parent)
    try:
        with os.fdopen(fd, "w") as output:
            json.dump(result, output, sort_keys=True, indent=2)
            output.write("\n")
        os.replace(temporary, manifest)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify"])
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--backend", choices=("default", "ccl", "shmem"))
    verify(parser.parse_args())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, IndexError,
            subprocess.CalledProcessError) as error:
        print(f"Device IR package: {error}", file=sys.stderr)
        sys.exit(1)
