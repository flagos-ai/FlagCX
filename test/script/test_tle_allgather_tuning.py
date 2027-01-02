# SPDX-License-Identifier: Apache-2.0
"""CPU-only coverage for the XPU TLE AllGather search policy."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


path = Path(__file__).resolve().parents[1] / "perf/device_api/tle_allgather_tuning.py"
spec = importlib.util.spec_from_file_location("tle_allgather_tuning", path)
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class TuningTest(unittest.TestCase):
    def test_recheck_can_reverse_noisy_screen(self):
        one, two, three, four = [("split", 65536, 2048, s) for s in range(1, 5)]
        short = {one: 43.39, two: 43.25, three: 44.0, four: 52.0}
        long = {one: 35.58, two: 36.78, three: 40.0}
        validated = []
        calls = []

        def measure(config, iters, warmup):
            self.assertIn(config, validated)
            if iters == policy.SCREEN_ITERS:
                self.assertEqual(warmup, 2)
                return short[config]
            self.assertEqual((iters, warmup), (policy.CONFIRM_ITERS, 5))
            calls.append(config)
            return long[config]

        winner, details = policy.select_config(list(short), validated.append, measure)
        self.assertEqual(winner, one)
        self.assertEqual(validated, list(short))
        self.assertEqual(len(calls), 3 * policy.CONFIRM_ROUNDS)
        for i in range(0, len(calls), 3):
            self.assertCountEqual(calls[i:i+3], long)
        self.assertEqual(details[-1]["confirm_us"], [])
        self.assertEqual(len(details[-1]["screen_us"]), policy.SCREEN_ROUNDS)

    def test_top_two_and_tie_break(self):
        a, b = ("split", 65536, 2048, 1), ("split", 65536, 2048, 2)
        for ratio, expected in ((1.005, a), (1.02, b)):
            def measure(c, iters, warmup):
                if iters == policy.SCREEN_ITERS:
                    return 100.0 if c == a else 40.0
                return ratio if c == a else 1.0
            winner, details = policy.select_config([b, a], lambda _: None, measure)
            self.assertEqual(winner, expected)
            self.assertTrue(all(d["confirm_us"] for d in details))

    def test_invalid_candidate_stops_search(self):
        def reject(_):
            raise ValueError("wrong output")
        with self.assertRaisesRegex(ValueError, "wrong output"):
            policy.select_config([("split", 65536, 2048, 1)], reject, self.fail)

    def test_rotated_order(self):
        for n in (1, 2, 3, 5):
            methods = list(range(n))
            rounds = [policy.rotated(methods, i) for i in range(2*n)]
            for row in rounds:
                self.assertCountEqual(row, methods)
            for column in zip(*rounds):
                self.assertCountEqual(column, methods * 2)

    def test_persistent_winners_are_scoped_to_the_build_and_device_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            build = policy.fingerprint([__file__])
            env = dict(build=build, visible="0,1", prepare=False)
            config = ("split", 2048, 2048, 1)
            record = dict(shape=[64, 64], configs=dict(selected=config))
            path.write_text(json.dumps(dict(environment=env, cases=[record])))
            self.assertEqual(policy.read_winners(path, env), {(64, 64): config})
            for override in (dict(visible="2,3"), dict(build=None), dict(prepare=True)):
                self.assertFalse(policy.read_winners(path, {**env, **override}))
            self.assertIsNone(policy.fingerprint([None]))
            self.assertNotEqual(build, policy.fingerprint([path]))
            path.write_text("{")
            self.assertFalse(policy.read_winners(path, env))

    def test_team_small_and_large(self):
        for count in (1, 2047, 2048, 65535, 2**23, 48 * 2**20):
            configs = list(policy.striped_configs(2, count, 2, True))
            modes = {"split", "asymmetric"} if count > 2**22 else {"split"}
            self.assertEqual({c[0] for c in configs}, modes | {"pipeline"})
            self.assertEqual({c[0] for c in policy.striped_configs(2, count, 2, False)}, modes)
            self.assertTrue(all(c[1] * c[3] <= count for c in configs))
        self.assertIn(("split", 2048, 2048, 1), policy.striped_configs(2, 2048, 2, True))
        self.assertIn(("split", 65536, 2048, 2), policy.striped_configs(2, 2**23, 2, True))

    def test_large_transfers_do_not_hide_microsecond_gaps(self):
        a, b, c = [("split", 65536, 2048, s) for s in (1, 2, 3)]
        times = {a: 3542.0, b: 3537.0, c: 3560.0}
        selected, details = policy.select_config(
            [a, b, c], lambda _: None, lambda cfg, *_: times[cfg])
        self.assertEqual(selected, b)
        self.assertEqual(details[-1]["confirm_us"], [])

    def test_independent_buffer_limit_for_full_tiles(self):
        for itemsize in (2, 4):
            tile = 131072 // itemsize
            for count in (tile, 4 * tile, 128 * tile):
                configs = list(policy.striped_configs(4, count, itemsize, False))
                for stripes in range(1, min(count // tile, 2) + 1):
                    for limit in (2048, 4096):
                        self.assertIn(("split", tile, limit, stripes), configs)
                self.assertFalse(any(c[2] == 4096 for c in
                                     policy.striped_configs(4, count - 1, itemsize, True)))

    def test_asymmetric_grid_coverage(self):
        for world in range(2, 9):
            configs = policy.striped_configs(world, 2**23 + 1, 2, False)
            stripes = {c[3] for c in configs if c[0] == "asymmetric"}
            self.assertEqual(stripes, set(range(2, min(4, 7 // (world - 1)) + 1)))
            for n in stripes:
                channels = (world - 1) * n + 1
                self.assertLessEqual(channels, 8)
                for rank in range(world):
                    targets = []
                    for index in range(channels):
                        peer = (rank + index // n + 1) % world
                        step = 1 if peer == rank else n
                        targets.extend((peer, t) for t in range(index % n, 17, step))
                    self.assertCountEqual(targets, [(peer, t) for peer in range(world)
                                                    for t in range(17)])

    def test_grid_refinement_preserves_all_modes_and_exhaustive_search(self):
        configs = [(mode, 65536, limit, stripe) for mode in ("split", "pipeline")
                   for limit in (4096, 2048) for stripe in range(1, 5)]
        for exhaustive in (False, True):
            validated = []
            def measure(c, *_):
                self.assertIn(c, validated)
                return 20.0 + c[3] - (2 if c[2] == 4096 else 0)
            winner, details = policy.select_config(configs, validated.append, measure,
                                                   exhaustive=exhaustive)
            self.assertEqual(winner[2:], (4096, 1))
            self.assertEqual(len(details), 16 if exhaustive else 12)
            self.assertCountEqual(validated, [c for c in configs
                                             if exhaustive or c[2] == 2048 or c[3] <= 2])

    def test_unstable_candidate_loses_only_in_latency_tie(self):
        a, b = ("split", 65536, 2048, 1), ("split", 65536, 2048, 2)
        for typical, expected in ((10.05, b), (10.2, a)):
            samples = iter([9., 11.] * 3)
            def measure(c, iters, warmup):
                if iters == policy.SCREEN_ITERS:
                    return 10.
                return next(samples) if c == a else typical
            selected, results = policy.select_config([a, b], lambda _: None, measure)
            self.assertEqual(selected, expected)
            self.assertEqual([item["mad_us"] for item in results], [1., 0.])

    def test_stable_tie_prefers_smaller_buffer(self):
        larger = ("split", 65536, 4096, 1)
        smaller = ("split", 65536, 2048, 1)
        selected, _ = policy.select_config([larger, smaller], lambda _: None,
                                           lambda c, *_: 35. if c == larger else 35.05)
        self.assertEqual(selected, smaller)

    def test_legal_grids_and_modes(self):
        for size in (2, 4):
            for world in (2, 4, 8):
                for count in (2048, 65536, 131072, 2**20, 2**23):
                    configs = list(policy.striped_configs(world, count, size, True))
                    self.assertEqual(len(configs), len(set(configs)))
                    for mode, block, limit, stripes in configs:
                        channels = (world - 1) * stripes + 1 if mode == "asymmetric" else world * stripes
                        self.assertLessEqual(channels, 8)
                        self.assertLessEqual(stripes * block, count)
                        self.assertLessEqual(block * size, 64 * limit)
                        self.assertIn(mode, ("split", "pipeline", "asymmetric"))
                    symmetric = [c for c in configs if c[0] != "asymmetric"]
                    self.assertEqual(max(c[3] for c in symmetric),
                                     min(8 // world, max(count // c[1] for c in symmetric)))
        grids = [(b, l, s) for m, b, l, s in policy.striped_configs(2, 2**20, 2, True) if m == "split"]
        self.assertEqual({s for _, _, s in grids}, {1, 2, 3, 4})
        self.assertEqual({l for _, l, _ in grids}, {512, 1024, 2048, 4096})
        self.assertEqual({c[0] for c in policy.striped_configs(2, 2**20, 2, False)}, {"split"})


if __name__ == "__main__":
    unittest.main()
