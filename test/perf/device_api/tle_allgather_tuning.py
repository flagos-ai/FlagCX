# SPDX-License-Identifier: Apache-2.0
"""Host-side selection policy for the KunlunXin TLE AllGather benchmark."""

import statistics

SCREEN_ROUNDS = 3
SCREEN_ITERS = 5
CONFIRM_ROUNDS = 6
CONFIRM_ITERS = 40


def striped_configs(world, count, itemsize, rendezvous):
    """Keep each stripe on a separate channel, with the entire grid resident."""
    large = 131072 // itemsize
    if not large <= count <= 64 * large:
        return
    for stripes in (1, 2):
        if stripes * large > count or stripes * world > 12 or stripes * (world - 1) > 8:
            continue
        yield "split", large, 2048, stripes
        if rendezvous:
            yield "ready", large, 2048, stripes
            yield "pipeline", large, 2048, stripes
    if rendezvous:
        for limit in (2048, 1024, 512):
            block = 64 * limit // itemsize
            for stripes in (1, 2, 3, 4, 6):
                if stripes * block > count or stripes * world > 12 or stripes * (world - 1) > 8:
                    break
                yield "peer", block, limit, stripes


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
    cutoff = scores[ranked[0]] * 1.05
    finalists = [c for i, c in enumerate(ranked) if i < 2 or scores[c] <= cutoff]
    confirm = {c: [] for c in finalists}
    for rnd in range(CONFIRM_ROUNDS):
        for config in rotated(finalists, rnd):
            confirm[config].append(measure(config, CONFIRM_ITERS, 5))

    medians = {c: statistics.median(v) for c, v in confirm.items()}
    # Avoid spending extra CTAs on differences below one percent.
    close = min(medians.values()) * 1.01
    winner = min((c for c in finalists if medians[c] <= close),
                 key=lambda c: (c[3], -c[1], medians[c]))
    details = [{"config": c, "screen_us": screen[c], "confirm_us": confirm.get(c, [])} for c in configs]
    return winner, details
