"""Restore the omitted development header in the matching cann-shmem wheel."""
import hashlib
from importlib import metadata
import os
from pathlib import Path
import subprocess
import tempfile


COMMIT = "aee374a396b389626f68fab74ec8c555e18978a7"
HEADER = "src/host_device/shmemi_host_device_constant.h"
HEADER_SHA = "8607945f626688165956e30bdd1a1ed43c8247503195afbaa6f497cab47c8755"
CONSUMER = "src/device/gm2gm/engine/shmem_device_udma.hpp"
CONSUMER_SHA = "cffb8ef0039b465d88d25a492bb8363d34774a30e3c8b06856cbd497a2441a41"


def upstream_header():
    with tempfile.TemporaryDirectory() as tmp:
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=tmp, timeout=180)
        git("init", "-q")
        git("fetch", "--quiet", "--depth=1", "https://gitcode.com/cann/shmem.git",
            "refs/tags/v1.6.0")
        if git("rev-parse", "FETCH_HEAD^{commit}").decode().strip() != COMMIT:
            raise ValueError("unexpected upstream cann-shmem v1.6.0 commit")
        return git("show", COMMIT + ":" + HEADER)


def verify(data, expected, path):
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, got {actual}")


def repair(home, version, fetch=upstream_header):
    dest = home / HEADER
    if version != "1.6.0":
        if not dest.is_file():
            raise ValueError(f"no repair defined for cann-shmem {version}")
        return
    verify((home / CONSUMER).read_bytes(), CONSUMER_SHA, CONSUMER)
    if not dest.exists():
        data = fetch()
        verify(data, HEADER_SHA, HEADER)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            staged = Path(tmp) / dest.name
            staged.write_bytes(data)
            staged.chmod(0o644)
            # Atomic publication without replacing an existing installation.
            os.link(staged, dest)
    verify(dest.read_bytes(), HEADER_SHA, dest)


if __name__ == "__main__":
    dist = metadata.distribution("cann-shmem")
    home = Path(dist.locate_file("shmem")).resolve(strict=True)
    print(f"cann-shmem {dist.version} at {home}", flush=True)
    for entry in ("RECORD", "direct_url.json"):
        record = dist.read_text(entry)
        if record:
            print(f"{entry} sha256={hashlib.sha256(record.encode()).hexdigest()}")
    for library in sorted(home.rglob("libshmem*.so")):
        print(f"{library} sha256={hashlib.sha256(library.read_bytes()).hexdigest()}")
    repair(home, dist.version)
    print(f"{home / HEADER} sha256={hashlib.sha256((home / HEADER).read_bytes()).hexdigest()}")
