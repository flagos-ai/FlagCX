"""Check the host-driver prerequisite for the CoreX 5.0.1 CI image."""
import re
import sys


def check(report):
    match = re.search(r"Driver Version:\s*([0-9]+(?:\.[0-9]+){2})", report)
    if match is None:
        raise ValueError("Cannot read the Iluvatar host driver version from ixsmi")
    actual = tuple(int(part) for part in match.group(1).split("."))
    if actual < (5, 0, 1):
        raise ValueError(
            f"CoreX 5.0.1 CI requires host driver >= 5.0.1; loaded driver is {match.group(1)}. "
            "Upgrade the host kernel driver and reload it during a maintenance window. "
            "Rebuilding the container or increasing test timeouts does not update the host driver."
        )
    return match.group(1)


if __name__ == "__main__":
    try:
        print("Iluvatar host driver prerequisite passed: " + check(sys.stdin.read()), flush=True)
    except ValueError as error:
        print("Iluvatar driver preflight failed: " + str(error), file=sys.stderr, flush=True)
        sys.exit(1)
