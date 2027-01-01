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
            self.assertEqual({c[0] for c in configs}, {"split", "pipeline"})
            self.assertEqual({c[0] for c in policy.striped_configs(2, count, 2, False)}, {"split"})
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

    def test_legal_grids_and_modes(self):
        for size in (2, 4):
            for world in (2, 4, 8):
                for count in (2048, 65536, 131072, 2**20, 2**23):
                    configs = list(policy.striped_configs(world, count, size, True))
                    self.assertEqual(len(configs), len(set(configs)))
                    for mode, block, limit, stripes in configs:
                        self.assertLessEqual(world * stripes, 12)
                        self.assertLessEqual(world * stripes, 8)
                        self.assertLessEqual(stripes * block, count)
                        self.assertLessEqual(block * size, 64 * limit)
                        self.assertIn(mode, ("split", "pipeline"))
                    self.assertEqual(max(c[3] for c in configs), min(8 // world, max(count // c[1] for c in configs)))
        grids = [(b, l, s) for m, b, l, s in policy.striped_configs(2, 2**20, 2, True) if m == "split"]
        self.assertEqual({s for _, _, s in grids}, {1, 2, 3, 4})
        self.assertEqual({l for _, l, _ in grids}, {512, 1024, 2048, 4096})
        self.assertEqual({c[0] for c in policy.striped_configs(2, 2**20, 2, False)}, {"split"})


if __name__ == "__main__":
    unittest.main()
