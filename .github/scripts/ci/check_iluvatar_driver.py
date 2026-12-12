"""Report the CoreX host driver version without blocking usable devices."""

import re
import sys


def check(report):
    match = re.search(r"Driver Version:\s*([0-9]+(?:\.[0-9]+){2})", report)
    if match is None:
        raise ValueError("Cannot read the Iluvatar host driver version from ixsmi")
    return match.group(1)


if __name__ == "__main__":
    try:
        version = check(sys.stdin.read())
    except ValueError as error:
        print("Iluvatar driver preflight warning: " + str(error), file=sys.stderr, flush=True)
        sys.exit(0)
    if tuple(int(part) for part in version.split(".")) < (5, 0, 1):
        print(
            "Iluvatar driver preflight warning: loaded host driver is "
            f"{version}; the image uses CoreX 5.0.1. Checking device health instead of rejecting by version.",
            file=sys.stderr,
            flush=True,
        )
    else:
        print("Iluvatar host driver prerequisite passed: " + version, flush=True)
