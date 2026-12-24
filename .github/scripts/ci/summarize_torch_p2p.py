"""Compare the last observed P2P step on each rank across isolated torchruns."""
from pathlib import Path
import re
import sys


def summarize(directory, mode, code):
    # Worker output can interleave. Watchdog updates are independent of the
    # application thread and must not replace its last observed step.
    marker = re.compile(rf"\[P2P rank=(\d+) mode={mode}(?: peer=(\d+))?\] ([^\[\r\n]+)")
    steps = {}
    streams = {}
    active_peer = {}
    with (directory / f"{mode}.log").open(errors="replace") as log:
        for line in log:
            for rank, peer, phase in marker.findall(line):
                if phase.startswith("watchdog "):
                    continue
                if not peer:
                    stream = re.match(r"(submit|wait|readback) stream=(\d+)", phase)
                    if stream:
                        streams[rank, stream[1]] = stream[2]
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
        handles = " → ".join(streams.get((rank, phase), "-")
                             for phase in ("submit", "wait", "readback"))
        print(f"| {mode} | {status} ({code}) | {rank} | {handles} | {ring} | {verified}/3 | {pending} |")


if __name__ == "__main__":
    codes = sys.argv[2:]
    # Older launches passed only the ABC or ABCE exit codes.
    if codes and codes[0] in ("ABC", "ABCE", "ABCEFG", "FG"):
        modes = codes.pop(0)
    else:
        modes = {3: "ABC", 4: "ABCE"}.get(len(codes))
    if not modes or len(codes) != len(modes):
        sys.exit("Expected one exit code per P2P mode")
    print("### Heterogeneous P2P comparison")
    if "A" in modes:
        print("A waits on Future, B uses Work.wait(), C uses Work.wait(timeout=30s).")
    if "E" in modes:
        print("E repeats A on a non-default CUDA stream.")
    if "F" in modes:
        print("F submits on the default stream and consumes on a side stream. G reverses them.")
    print()
    print("| Mode | API run (exit) | Rank | Ring streams (submit → wait → readback) "
          "| Ring last step | Pairs verified | Unfinished pair |")
    print("|---|---|---|---|---|---|---|")
    for mode, code in zip(modes, codes):
        summarize(Path(sys.argv[1]), mode, code)
