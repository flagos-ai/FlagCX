#!/usr/bin/env python3
"""Compare repeated Device API benchmark runs with identical workloads."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median


def samples(path):
    """Keep different transports, chunk sizes and producer counts separate."""
    result = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if re.search(r"\b(FAIL|MISMATCH|FAILED|SKIP)\b", line):
            raise ValueError(f"{path}: unsuccessful run: {line}")
        if "PASS" not in line:
            continue
        fields = line.split()
        if len(fields) == 10 and fields[7] == "PASS":
            key = ("gda_proxy", *fields[:3], *fields[8:])
            metrics = dict(zip(("time_us", "gpu_us", "host_us", "net_GBs"), fields[3:7]))
        elif line.startswith("ctx="):
            ctx, size, _, us, _, bw, _, _ = line[4:].split()
            key, metrics = ("multi_fifo", size, ctx), dict(time_us=us, bw_GBs=bw)
        elif " AlltoAll " in line:
            mode, _, size, _, us, _, bw, _, _ = fields
            key, metrics = ("two_sided", size, mode), dict(time_us=us, bw_GBs=bw)
        elif len(fields) == 4:
            key = ("one_sided", fields[0])
            metrics = dict(time_us=fields[1], bw_GBs=fields[2])
        elif len(fields) == 5:
            key = ("allreduce", fields[0])
            metrics = dict(time_us=fields[1], alg_GBs=fields[2], bus_GBs=fields[3])
        else:
            raise ValueError(f"{path}: unrecognized sample: {line}")
        if key in result or fields.count("PASS") != 1 or int(key[1]) <= 0:
            raise ValueError(f"{path}: invalid or duplicate sample: {line}")
        values = {k: float(v) for k, v in metrics.items()}
        if any(not math.isfinite(v) or v < 0 for v in values.values()) or values["time_us"] == 0:
            raise ValueError(f"{path}: invalid measurements: {line}")
        result[key] = values
    if not result:
        raise ValueError(f"{path}: no results")
    return result


def distribution(values):
    mid = median(values)
    return dict(samples=values, p50=mid, p95=sorted(values)[math.ceil(.95 * len(values)) - 1],
                mad=median(abs(v - mid) for v in values))


def compare(baseline, candidate):
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("supply one baseline and one candidate log per round")
    old, new = [samples(p) for p in baseline], [samples(p) for p in candidate]
    if any(run.keys() != old[0].keys() for run in old + new):
        raise ValueError("benchmark cases differ between runs")
    for key, metrics in old[0].items():
        for metric in metrics:
            before = distribution([r[key][metric] for r in old])
            after = distribution([r[key][metric] for r in new])
            delta = (after["p50"] / before["p50"] - 1) * 100 if before["p50"] else None
            yield dict(case=key, metric=metric, baseline=before, candidate=after,
                       change_percent=delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate"):
        parser.add_argument("--" + name, type=Path, nargs="+", required=True)
    args = parser.parse_args()
    print(json.dumps(list(compare(args.baseline, args.candidate)), indent=2))
