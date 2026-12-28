import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "repair", ROOT / ".github/docker/repair_cann_shmem.py")
repair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair)


class WheelRepair(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.header = self.home / repair.HEADER
        consumer = self.home / repair.CONSUMER
        consumer.parent.mkdir(parents=True)
        consumer.write_bytes(b"consumer")
        patch = mock.patch.multiple(
            repair, HEADER_SHA=hashlib.sha256(b"header").hexdigest(),
            CONSUMER_SHA=hashlib.sha256(b"consumer").hexdigest())
        patch.start()
        self.addCleanup(patch.stop)

    def test_idempotent_and_preserves_conflicts(self):
        library = self.home / "libshmem.so"
        library.write_bytes(b"installed runtime")
        original = library.stat()
        repair.repair(self.home, "1.6.0", lambda: b"header")
        repair.repair(self.home, "1.6.0", self.fail)
        self.assertEqual(library.read_bytes(), b"installed runtime")
        self.assertEqual(library.stat().st_mtime_ns, original.st_mtime_ns)
        self.assertEqual(self.header.read_bytes(), b"header")
        self.header.write_bytes(b"other")
        with self.assertRaises(ValueError):
            repair.repair(self.home, "1.6.0", self.fail)
        self.assertEqual(self.header.read_bytes(), b"other")
        repair.repair(self.home, "1.7.0", self.fail)

    def test_reject_unknown_or_corrupt_input(self):
        with self.assertRaises(ValueError):
            repair.repair(self.home, "1.7.0", self.fail)
        with self.assertRaises(ValueError):
            repair.repair(self.home, "1.6.0", lambda: b"truncated")
        (self.home / repair.CONSUMER).write_bytes(b"different build")
        with self.assertRaises(ValueError):
            repair.repair(self.home, "1.6.0", self.fail)
        self.assertFalse(self.header.exists())

    def test_strict_probe_does_not_skip_compilation(self):
        repair.repair(self.home, "1.6.0", lambda: b"header")
        (self.home / "include/device").mkdir(parents=True)
        (self.home / "include/shmem.h").touch()
        (self.home / "libshmem.so").touch()
        result = subprocess.run(
            ["bash", str(ROOT / ".github/scripts/ci/check_shmem.sh")],
            env=dict(os.environ, SHMEM_HOME=str(self.home),
                     DEVICE_HOME=str(self.home), FLAGCX_SHMEM_STRICT="1",
                     PATH="/usr/bin:/bin"), text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot compile", result.stderr)


@unittest.skipUnless(sys.platform == "linux" and all(
    shutil.which(tool) for tool in ("g++", "nm", "ldd")), "Linux ELF tools required")
class ShmemLinkProbe(unittest.TestCase):
    """Use real ELF dependencies and the system loader. Only bisheng is stubbed."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.home = self.base / "shmem"
        (self.home / "include/device").mkdir(parents=True)
        (self.home / "include/shmem.h").touch()
        (self.base / "bisheng").symlink_to("/bin/true")
        self.main = self.home / "libshmem.so"
        self.utils = self.home / "libshmem_utils.so"

    def library(self, path, soname, dependency=None):
        source = 'extern "C" void aclshmem_probe() {}'
        if dependency:
            source = ('extern "C" void helper();\n'
                      'extern "C" void aclshmem_probe() { helper(); }')
        elif path.name.startswith("libshmem_utils"):
            source = 'extern "C" void helper() {}'
        subprocess.run(["g++", "-shared", "-fPIC", f"-Wl,-soname,{soname}",
                        "-o", str(path), "-x", "c++", "-", "-x", "none",
                        *([str(dependency)] if dependency else [])],
                       input=source, text=True, check=True)

    def probe(self, error=None, strict=True):
        env = dict(os.environ, SHMEM_HOME=str(self.home), DEVICE_HOME=str(self.base),
                   FLAGCX_SHMEM_STRICT=str(int(strict)), BASH_ENV="",
                   PATH=str(self.base) + os.pathsep + os.environ["PATH"])
        result = subprocess.run(["bash", str(ROOT / ".github/scripts/ci/check_shmem.sh")],
                                env=env, capture_output=True, text=True, timeout=30)
        if error:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertIn(error, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), str(self.home))

    def test_wheel_accepts_versioned_and_absolute_dependencies(self):
        versioned = self.home / "libshmem_utils.so.1"
        self.library(versioned, versioned.name)
        self.library(self.main, self.main, versioned)
        self.probe()

    def test_absolute_soname_outside_installation(self):
        outside = self.base / self.main.name
        self.library(self.main, outside)
        shutil.copy2(self.main, outside)
        self.probe("SHMEM dependency outside")

    def test_absolute_utils_outside_installation(self):
        outside = self.base / self.utils.name
        self.library(outside, outside)
        self.library(self.main, self.main.name, outside)
        self.probe("SHMEM dependency outside")

    def test_loader_selects_different_main_in_same_installation(self):
        other = self.home / "libshmem.so.1"
        self.library(self.utils, self.utils.name)
        self.library(self.main, other.name, self.utils)
        shutil.copy2(self.main, other)
        self.probe("instead of selected")

    def test_wheel_with_local_soname_symlink(self):
        versioned = self.home / "libshmem.so.1"
        self.library(self.utils, self.utils.name)
        self.library(versioned, versioned.name, self.utils)
        self.main.symlink_to(versioned)
        self.probe()

    def test_utils_symlink_outside_installation(self):
        outside = self.base / self.utils.name
        self.library(outside, self.utils.name)
        self.utils.symlink_to(outside)
        self.library(self.main, self.main.name, self.utils)
        self.probe("SHMEM dependency outside")

    def test_wheel_requires_loaded_utils_even_if_file_exists(self):
        self.library(self.utils, self.utils.name)
        self.library(self.main, self.main.name)
        self.probe("missing loaded libshmem_utils.so")
        self.probe(strict=False)

    def test_unrecognized_main_soname(self):
        other = self.home / "libother.so"
        self.library(self.main, other.name)
        other.symlink_to(self.main)
        self.probe("missing loaded libshmem.so")

    def test_source_install_without_separate_utils(self):
        lib = self.home / "lib"
        lib.mkdir()
        self.library(lib / self.main.name, self.main.name)
        self.probe()
