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


def rotated(items, rnd):
    """Rotate the first method and reverse each successive cycle."""
    start = rnd % len(items)
    order = items[start:] + items[:start]
    return order if (rnd // len(items)) % 2 == 0 else order[::-1]


def select_config(configs, validate, measure):
    """Callbacks must check data and reduce timings across all ranks."""
    screen = {}
    for config in configs:
        validate(config)
        screen[config] = [measure(config, SCREEN_ITERS, 2) for _ in range(SCREEN_ROUNDS)]

    scores = {c: statistics.median(v) for c, v in screen.items()}
    ranked = sorted(configs, key=scores.get)
    best = scores[ranked[0]]
    # A relative-only margin would recheck nearly every multi-ms transfer.
    cutoff = best + min(best * 0.05, 8.0)
    finalists = [c for i, c in enumerate(ranked) if i < 2 or scores[c] <= cutoff]
    confirm = {c: [] for c in finalists}
    for rnd in range(CONFIRM_ROUNDS):
        for config in rotated(finalists, rnd):
            confirm[config].append(measure(config, CONFIRM_ITERS, 5))

    medians = {c: statistics.median(v) for c, v in confirm.items()}
    # A 1% tie on a large message can hide tens of microseconds.
    best = min(medians.values())
    close = best + min(best * 0.01, 0.5)
    winner = min((c for c in finalists if medians[c] <= close),
                 key=lambda c: (c[3], -c[1], medians[c]))
    details = [{"config": c, "screen_us": screen[c], "confirm_us": confirm.get(c, [])} for c in configs]
    return winner, details
