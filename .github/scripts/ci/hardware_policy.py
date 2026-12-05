#!/usr/bin/env python3
"""Filter and verify planned workloads, or reject disabled hardware requests."""
import argparse
import json
from pathlib import Path
import sys

POLICY = json.loads((Path(__file__).resolve().parents[2] / "configs/hardware_workloads.json").read_text())
LEGACY = ("unittest", "perf", "perf-test-experimental", "torch-api", "coverage")

def allowed(platform, workload):
    return workload in POLICY.get("mthreads" if platform == "musa" else platform, LEGACY)


def parse_platforms(selection):
    platforms = json.loads(selection)
    if not isinstance(platforms, list) or any(not isinstance(p, str) for p in platforms):
        raise ValueError("Platform selection must be a list of names")
    return platforms


def verify_platforms(workload, selection, actual):
    requested = parse_platforms(selection)
    expected = [p for p in requested if allowed(p, workload)]
    # An empty request skips the loader entirely, so it has no output.
    platforms = [] if not requested and actual == "" else parse_platforms(actual)
    if platforms != expected:
        raise ValueError(f"Hardware platform selection mismatch for {workload}: "
                         f"expected {json.dumps(expected)}, got {json.dumps(platforms)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "filter", "verify"))
    parser.add_argument("workload")
    parser.add_argument("selection")
    parser.add_argument("actual", nargs="?")
    args = parser.parse_args()
    if args.mode == "verify":
        if args.actual is None:
            parser.error("verify requires the loader's actual platform output")
        verify_platforms(args.workload, args.selection, args.actual)
    elif args.actual is not None:
        parser.error("Only verify accepts an actual platform output")
    elif args.mode == "check":
        if not allowed(args.selection, args.workload):
            raise ValueError(f"Hardware workload {args.workload} is disabled for {args.selection}; see hardware_workloads.json")
    else:
        requested = parse_platforms(args.selection)
        platforms = [p for p in requested if allowed(p, args.workload)]
        for platform in requested:
            if platform not in platforms:
                print(f"{platform}: {args.workload} intentionally disabled by hardware_workloads.json", file=sys.stderr)
        print("platforms=" + json.dumps(platforms, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(str(error))
