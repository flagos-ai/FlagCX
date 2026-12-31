#!/usr/bin/env python3
"""Read platform ignore_test, exported from configs/<platform>.yml by CI."""

import argparse
import json
import os
import sys
from pathlib import Path


ADAPTOR_PLATFORMS = {
    "nvidia": "cuda",
    "du": "hygon",
    "iluvatar": "iluvatar",
    "metax": "metax",
    "klx": "kunlunxin",
    "musa": "mthreads",
    "ppu": "ppu",
    "ascend": "ascend",
    "enflame": "enflame",
}


def config(platform=None):
    raw = os.environ.get("FLAGCX_CI_IGNORE_TEST")
    if raw is None:
        # Local execution can read YAML directly. Hardware jobs receive JSON
        # from load_platform_config.rb and need no YAML package in the image.
        explicit = platform is not None
        platform = platform or os.environ.get("FLAGCX_CI_PLATFORM")
        if not platform:
            platform = ADAPTOR_PLATFORMS.get(os.environ.get("FLAGCX_ADAPTOR", ""))
        if not platform:
            return {}
        config_root = Path(
            os.environ.get(
                "FLAGCX_CI_CONFIG_DIR",
                Path(__file__).resolve().parents[2] / "configs",
            )
        )
        path = config_root / f"{platform}.yml"
        # An explicit platform requires a real policy. Generic callers may
        # still run in lightweight test harnesses without the config tree.
        if not path.is_file():
            if explicit:
                raise FileNotFoundError(f"missing platform configuration: {path}")
            return {}
        try:
            import yaml
        except ImportError:
            import subprocess

            reader = (
                'require "yaml"; require "json"; '
                'doc = YAML.safe_load(File.read(ARGV.fetch(0))); '
                'abort "expected a YAML mapping" unless doc.is_a?(Hash); '
                'puts JSON.generate(doc.fetch("ignore_test", {}))'
            )
            try:
                raw = subprocess.check_output(
                    ["ruby", "-e", reader, str(path)], text=True, stderr=subprocess.PIPE
                )
                value = json.loads(raw)
            except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
                detail = getattr(error, "stderr", None) or str(error)
                raise SystemExit(f"{path}: cannot load YAML policy: {detail.strip()}") from error
        else:
            try:
                document = yaml.safe_load(path.read_text())
            except yaml.YAMLError as error:
                raise SystemExit(f"{path}: invalid YAML: {error}") from error
            if not isinstance(document, dict):
                raise SystemExit(f"{path}: expected a YAML mapping")
            value = document.get("ignore_test", {})
        if not isinstance(value, dict):
            raise SystemExit(f"{path}: ignore_test must be a map")
        return value
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise SystemExit(f"Invalid FLAGCX_CI_IGNORE_TEST JSON: {error}")
    if not isinstance(value, dict):
        raise SystemExit("ignore_test must be a JSON object")
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "kind",
        choices=("gtest", "phase", "case", "perf", "torch", "torch-hetero-skip-ops", "runner", "export"),
    )
    parser.add_argument("suite", nargs="?")
    parser.add_argument("mode", nargs="?")
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    if args.kind == "torch-hetero-skip-ops":
        override = os.environ.get("FLAGCX_TORCH_HETERO_SKIP_OPS")
        if override:
            operations = override.split(",")
        else:
            data = config().get("torch", {})
            operations = (
                data.get("operations", []) if "heterogeneous" in data.get("modes", []) else []
            )
        print(",".join(op.strip().lower() for op in operations if op.strip()))
        return

    if args.kind == "export":
        if not args.suite or args.mode or args.name:
            parser.error("export requires a platform")
        from perf_plan import inventory
        policy = config(args.suite)
        inventory(args.suite, policy)  # Validate regular perf exclusions before Docker starts.
        print(json.dumps(policy, sort_keys=True, separators=(",", ":"), allow_nan=False))
        return

    section = {"phase": "phases", "case": "cases"}.get(args.kind, args.kind)
    policy = config()
    data = policy.get(section, {})

    if args.kind == "gtest":
        patterns = [
            test
            for entry in data
            if entry.get("suite") == args.suite
            for test in entry.get("tests", [])
        ]
        print(":".join(patterns))
        return

    if args.kind == "phase":
        match = next(
            (entry for entry in data
             if entry.get("suite") == args.suite
             and entry.get("name") == args.mode
             and all(
                 os.environ.get(key) == str(value)
                 for key, value in entry.get("when", {}).items()
             )),
            None,
        )
        print(match.get("reason", "") if match else "")
        return

    if args.kind == "case":
        match = next(
            (
                entry
                for entry in data
                if entry.get("suite") == args.suite
                and args.mode in entry.get("tests", [])
            ),
            None,
        )
        print(match.get("reason", "") if match else "")
        return

    if args.kind == "perf":
        from perf_plan import exclusions
        mode = {"homogeneous": "homo", "heterogeneous": "unirunner"}.get(args.suite, args.suite)
        print(" ".join(op for m, op in exclusions(policy) if m == mode))
        return

    if args.kind == "torch":
        if args.suite in data.get("modes", []):
            print(" ".join(data.get("operations", [])))
        return

    for entry in data:
        if entry.get("test") == args.name and args.mode in entry.get("modes", []):
            print(entry.get("reason", ""))
            return
    print("")


if __name__ == "__main__":
    main()
