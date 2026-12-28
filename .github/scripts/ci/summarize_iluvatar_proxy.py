"""Summarize the per-process P2P traces, including interrupted operations."""

from collections import Counter
from pathlib import Path
import sys


def summarize(directory):
    print("### Iluvatar Hybrid proxy retirement")
    print("| Rank | Trace | Queued | Entered retirement | Released before unlink | Deferred | Retired | Pending |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    ranks = []
    pending = []
    errors = []
    for path in sorted(directory.glob("proxy-*.log")):
        counts = Counter()
        active = {}
        previous = {}
        rank = None
        with path.open(errors="replace") as stream:
            for line in stream:
                _, marker, payload = line.partition("IPROXY ")
                if not marker:
                    continue
                fields = dict(item.split("=", 1) for item in payload.split() if "=" in item)
                if not {"rank", "op", "conn", "stage", "cleanup"} <= fields.keys():
                    errors.append(f"{path.name} has an incomplete record")
                    continue
                op, stage = fields["op"], fields["stage"]
                if rank is None:
                    rank = fields["rank"]
                new_op = stage == "queued"
                if rank != fields["rank"] or (new_op and op in active) or (not new_op and op not in active):
                    errors.append(f"{path.name} has inconsistent operation records for {op}")
                    continue
                counts[stage] += 1
                # An address can be reused as soon as the previous op is retired.
                if new_op:
                    active[op] = {}
                    # Keep a live reference to the preceding op on this connection.
                    if fields["conn"] in previous:
                        active[op]["previous"] = previous[fields["conn"]]
                    active[op]["status"] = {}
                    previous[fields["conn"]] = active[op]["status"]
                history = active[op]
                history["status"]["last"] = payload.strip()
                if stage == "release-return" and fields["cleanup"] == "0":
                    history["released"] = True
                    if "unlinked" not in history:
                        counts["early"] += 1
                history[stage] = payload.strip()
                if stage == "retired":
                    if not {"retire-enter", "unlinked", "released"} <= history.keys():
                        errors.append(f"{path.name} has incomplete retirement evidence for {op}")
                    del active[op]
        if rank is None:
            continue
        ranks.append(rank)
        print(f"| {rank} | {path.name} | {counts['queued']} | {counts['retire-enter']} | "
              f"{counts['early']} | {counts['deferred']} | {counts['retired']} | {len(active)} |")
        for history in active.values():
            if "previous" in history:
                pending.append("previous " + history["previous"]["last"])
            pending.append("pending  " + history["status"]["last"])
            if "check" in history and history["status"]["last"] != history["check"]:
                pending.append("condition " + history["check"])
    if sorted(ranks) != ["0", "1", "2", "3"]:
        errors.append("Expected P2P traces from all four ranks")
    if pending:
        print("\nLast observations for outstanding operations\n\n```")
        print("\n".join(pending[:20]))
        print("```")
    for error in sorted(set(errors))[:10]:
        print(f"- {error}")
    return int(bool(errors or pending))


if __name__ == "__main__":
    sys.exit(summarize(Path(sys.argv[1])))
