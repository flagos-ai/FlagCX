"""Compare the last observed P2P step on each rank across isolated torchruns."""
from pathlib import Path
import re
import sys


def summarize(directory, mode, code):
    # Worker output can interleave. Watchdog updates are independent of the
    # application thread and must not replace its last observed step.
    marker = re.compile(rf"\[P2P rank=(\d+) mode={mode}(?: peer=(\d+))?\] ([^\[\r\n]+)")
    steps = {}
    active_peer = {}
    with (directory / f"{mode}.log").open(errors="replace") as log:
        for line in log:
            for rank, peer, phase in marker.findall(line):
                if phase.startswith("watchdog "):
                    continue
                # Native GroupEnd traces omit the peer. Each rank processes
                # one pair at a time after its ring has finished.
                if phase.startswith("batch_isend_irecv begin"):
                    active_peer[rank] = peer
                steps[rank, peer or active_peer.get(rank, "")] = phase.strip()
    result = {"0": "PASS", "124": "TIMEOUT"}.get(code, "FAIL")
    for rank in "0123":
        ring = steps.get((rank, ""), "no trace")
        pairs = {peer: phase for (r, peer), phase in steps.items() if r == rank and peer}
        verified = sum(phase == "verified" for phase in pairs.values())
        pending = ", ".join(f"peer {peer} {phase}" for peer, phase in pairs.items()
                            if phase != "verified")
        status = "INCOMPLETE" if code == "0" and (ring != "verified" or verified != 3) else result
        print(f"| {mode} | {status} ({code}) | {rank} | {ring} | {verified}/3 | {pending} |")


if __name__ == "__main__":
    codes = sys.argv[2:]
    if len(codes) not in (3, 4):
        sys.exit("Expected a trace directory and exit codes for A B C [E]")
    print("### Heterogeneous P2P comparison")
    print("A waits on Future, B uses Work.wait(), C uses Work.wait(timeout=30s).")
    if len(codes) == 4:
        print("E repeats A on a non-default CUDA stream for submission, Future.wait() and CPU readback.")
    print()
    print("| Mode | API run (exit) | Rank | Ring last step | Pairs verified | Unfinished pair |")
    print("|---|---|---|---|---|---|")
    for mode, code in zip("ABCE", codes):
        summarize(Path(sys.argv[1]), mode, code)
