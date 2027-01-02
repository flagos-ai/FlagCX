# SPDX-License-Identifier: Apache-2.0
"""Host-side selection policy for the KunlunXin TLE AllGather benchmark."""

import hashlib
import json
import statistics
from pathlib import Path

SCREEN_ROUNDS = 3
SCREEN_ITERS = 5
CONFIRM_ROUNDS = 6
CONFIRM_ITERS = 40


def fingerprint(paths):
    """Identify the code used to select a configuration, outside timing."""
    digest = hashlib.sha256()
    for path in paths:
        if not path or not Path(path).is_file():
            return None
        try:
            with Path(path).open("rb") as stream:
                for data in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(data)
        except OSError:
            return None
    return digest.hexdigest()


def read_winners(path, environment):
    """Treat an incompatible report as a miss. Never execute a saved grid."""
    if not environment["build"]:
        return {}
    try:
        report = json.loads(path.read_text())
        if report["environment"] != environment:
            return {}
        return {tuple(case["shape"]): tuple(case["configs"]["selected"])
                for case in report["cases"]}
    except (OSError, KeyError, TypeError, ValueError):
        return {}


def striped_configs(world, count, itemsize, rendezvous):
    """Use one full-team channel per CTA, including the local copy."""
    if world < 2 or count <= 0:
        return
    large = 131072 // itemsize
    if count < large:
        block = 1 << (count.bit_length() - 1)
        blocks = [(block, 2048)]
        if block > 1:
            blocks.append((block // 2, 2048))
    else:
        limits = (2048, 1024, 512) if count <= 64 * large else (2048,)
        blocks = [(64 * limit // itemsize, limit) for limit in limits]
        # Decouple per-core buffer capacity from the transfer size. The
        # 128 KiB tile can use a larger buffer without doubling the tile.
        if count % large == 0:
            blocks.append((large, 4096))
    for block, limit in blocks:
        for stripes in range(1, min(count // block, 8 // world) + 1):
            yield "split", block, limit, stripes
            if rendezvous:
                yield "pipeline", block, limit, stripes
        # One local CTA can keep up with multiple remote writers on large
        # transfers. The local copy still owns a full-team channel.
        if count > 64 * large:
            for stripes in range(2, min(4, 7 // (world - 1)) + 1):
                yield "asymmetric", block, limit, stripes


def rotated(items, rnd):
    """Rotate the first method and reverse each successive cycle."""
    start = rnd % len(items)
    order = items[start:] + items[:start]
    return order if (rnd // len(items)) % 2 == 0 else order[::-1]


def grid_probes(configs):
    """Start each striped grid with its largest tile at the lower buffer limit."""
    probes = {}
    for c in configs:
        mode, block, limit, stripes = c
        if mode in ("split", "pipeline", "asymmetric"):
            grid = mode, stripes
            old = probes.get(grid)
            if old is None or (block, -limit) > (old[1], -old[2]):
                probes[grid] = c
    return probes


def select_config(configs, validate, measure, *, exhaustive=False):
    """All decisions use reduced samples so ranks launch the same grids."""
    screen = {}
    scores = {}

    def probe(c):
        validate(c)
        screen[c] = [measure(c, SCREEN_ITERS, 2) for _ in range(SCREEN_ROUNDS)]
        scores[c] = statistics.median(screen[c])

    grids = {} if exhaustive else grid_probes(configs)
    for c in configs:
        if c == grids.get((c[0], c[3]), c):
            probe(c)

    # Refine the two best stripe counts per mode. Other grids keep their
    # first measurement and can still win confirmation. Small search spaces
    # and non-striped routes incur no pruning.
    refine = set()
    for mode in {m for m, _ in grids}:
        keys = [key for key in grids if key[0] == mode]
        refine.update(sorted(keys, key=lambda key: scores[grids[key]])[:2])
    for c in configs:
        if c not in screen and (c[0], c[3]) in refine:
            probe(c)

    ranked = sorted(screen, key=scores.get)
    best = scores[ranked[0]]
    # A relative-only margin would recheck nearly every multi-ms transfer.
    cutoff = best + min(best * 0.05, 8.0)
    finalists = [c for i, c in enumerate(ranked) if i < 2 or scores[c] <= cutoff]
    confirm = {c: [] for c in finalists}
    for rnd in range(CONFIRM_ROUNDS):
        for config in rotated(finalists, rnd):
            confirm[config].append(measure(config, CONFIRM_ITERS, 5))

    medians = {c: statistics.median(v) for c, v in confirm.items()}
    jitter = {c: statistics.median(abs(t - medians[c]) for t in v) for c, v in confirm.items()}
    # A 1% tie on a large message can hide tens of microseconds.
    best = min(medians.values())
    close = best + min(best * 0.01, 0.5)
    tied = [c for c in finalists if medians[c] <= close]
    # Penalize high variability only within the latency tie window.
    # Prefer fewer stripes, then larger tiles and smaller buffers.
    stable = min(jitter[c] for c in tied) + min(best * 0.005, 0.25)
    winner = min((c for c in tied if jitter[c] <= stable),
                 key=lambda c: (c[3], -c[1], c[2], medians[c]))
    details = [{"config": c, "screen_us": screen[c], "confirm_us": confirm.get(c, []),
                "mad_us": jitter.get(c)} for c in configs if c in screen]
    return winner, details
