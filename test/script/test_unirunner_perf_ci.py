"""Hardware-free tests for the five-algorithm performance suite."""

import contextlib
import importlib.util
import io
import itertools
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / ".github/scripts/ci"
sys.path.insert(0, str(CI))


def module(name):
    spec = importlib.util.spec_from_file_location(name, CI / f"{name}.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


matrix = module("unirunner_perf_matrix")
checker = module("check_unirunner_perf_results")
executor = module("run_unirunner_perf")


def measurement_log(run):
    times = [0.001 * (rank + 1) for rank in range(8)]
    factor = 1.75 if run["collective"] == "allreduce" else 0.875
    value = dict(schema_version=2, comm_bytes=run["comm_bytes"], ranks=8, selector=run["selector"] if run["selector"] is not None else -1,
                 runner=run["runner"], collective=run["collective"], topology=run["topology"], verified=True,
                 rank_times=times, elapsed_sec=max(times), elapsed_mean_sec=sum(times) / 8,
                 elapsed_min_sec=min(times), bus_factor=factor,
                 algo_bw_gbs=run["comm_bytes"] / max(times) / 1e9,
                 bus_bw_gbs=run["comm_bytes"] / max(times) / 1e9 * factor,
                 local_connections=16, net_connections=0 if run["topology"] == "intra" else 8)
    ranks = "\n".join(f"FLAGCX_PERF_RANK rank={rank} pci=0000:{rank:02x}:00.0 local_ranks={8 if run['topology'] == 'intra' else 4} host_hash={42 if run['topology'] == 'intra' else 42 + rank // 4}" for rank in range(8))
    value.update(requested_algorithm=value["selector"], actual_algorithm=value["selector"],
                 actual_runner=run["runner"], evidence_phase="warmup", evidence_ranks=8, evidence_agreed=True)
    probe = dict(status="NOT_REQUIRED", scope="node_mapping")
    if run["runner"] == "homo" and run["topology"] != "intra":
        iterations = max(1, ((64 << 20) + run["comm_bytes"] - 1) // run["comm_bytes"])
        probe = dict(status="VERIFIED", scope="aggregate_port_data_activity", provider="sysfs_ib_port_data",
                     readable=True, unit_bytes=4, comm_bytes=run["comm_bytes"], iterations=iterations,
                     probe_seconds=0.1, idle_seconds=0.2,
                     counters=[dict(path="/sys/class/infiniband/mock0/ports/1/counters/port_xmit_data",
                                    idle_before=100, before=100, after=100 + iterations * run["comm_bytes"] // 4, idle_after=100 + iterations * run["comm_bytes"] // 4)])
    value["native_probe"] = probe
    if run.get('prepared_resources'):
        value['resource_reuse'] = dict(ready=True, ranks=8, lanes=0 if run['selector']==7 else
            (7 if run['device_profile']=='mtlink' else 3) if run['selector']==4 and run['topology']=='intra' else 4,
            before=[1,9,9,1,1],after=[1,9,9,1,1])
    if run.get('prepared_groups'):
        value['prepared_groups'] = dict(version=1, ready=True, ranks=8, groups=28, ops=56,
                                        before=[1]*12, after=[1]*12)
    row = f"Comm size: {run['comm_bytes']} bytes; Elapsed time: {value['elapsed_sec']:.6f} sec; Algo bandwidth: {value['algo_bw_gbs']:.6f} GB/s; Bus bandwidth: {value['bus_bw_gbs']:.6f} GB/s"
    return ranks + "\n" + row + "\nFLAGCX_PERF_RESULT " + json.dumps(value) + "\n"


class UniRunnerPerfMatrixTest(unittest.TestCase):
    def test_prepared_evidence_cannot_hide_rebuilds_or_invalid_counters(self):
        manifest=matrix.make_manifest('mthreads',self.config('mthreads'),'smoke')
        run=next(r for r in manifest['runs'] if r.get('prepared_resources'))
        text=measurement_log(run)
        checker.validate_measurement(run,text)
        for mutate in (
            lambda v:v.pop('resource_reuse'),
            lambda v:v['resource_reuse'].update(ready=False),
            lambda v:v['resource_reuse'].update(ranks=True),
            lambda v:v['resource_reuse'].update(lanes=0),
            lambda v:v['resource_reuse'].update(before='invalid'),
            lambda v:v['resource_reuse']['before'].__setitem__(1,True),
            lambda v:v['resource_reuse']['after'].__setitem__(3,2)):
            value=json.loads(text.split('FLAGCX_PERF_RESULT ',1)[1]);mutate(value)
            bad=text.split('FLAGCX_PERF_RESULT ',1)[0]+'FLAGCX_PERF_RESULT '+json.dumps(value)+'\n'
            with self.assertRaises(ValueError):checker.validate_measurement(run,bad)

    def test_prepared_groups_require_retirement_and_all_resource_counters(self):
        plan = matrix.make_manifest('mthreads', self.config('mthreads'), 'smoke')
        for selector in (4, 6, 7, 8):
            run = next(r for r in plan['runs'] if r['selector'] == selector)
            self.assertTrue(run['prepared_groups'])
            text = measurement_log(run)
            for mutate in (
                lambda v: v.pop('prepared_groups'),
                lambda v: v['prepared_groups'].update(ready=False),
                lambda v: v['prepared_groups'].update(ranks=True),
                lambda v: v['prepared_groups'].update(version=True),
                lambda v: v['prepared_groups'].update(groups=0),
                lambda v: v['prepared_groups'].update(ops=True),
                lambda v: v['prepared_groups'].update(before=[1]*11),
                lambda v: v['prepared_groups']['after'].__setitem__(2, True),
                lambda v: v['prepared_groups']['after'].__setitem__(4, 2),
                lambda v: v['prepared_groups']['after'].__setitem__(8, 2),
                lambda v: v['prepared_groups']['after'].__setitem__(11, 2)):
                value = json.loads(text.split('FLAGCX_PERF_RESULT ', 1)[1])
                mutate(value)
                damaged = text.split('FLAGCX_PERF_RESULT ', 1)[0] + 'FLAGCX_PERF_RESULT ' + json.dumps(value)
                with self.assertRaises(ValueError):
                    checker.validate_measurement(run, damaged)
        # Old downloaded v2 artifacts remain independently checkable.
        old = dict(run)
        old.pop('prepared_groups')
        value = json.loads(text.split('FLAGCX_PERF_RESULT ', 1)[1])
        value.pop('prepared_groups')
        checker.validate_measurement(old, text.split('FLAGCX_PERF_RESULT ', 1)[0] + 'FLAGCX_PERF_RESULT ' + json.dumps(value))

    def config(self, platform="cuda"):
        return yaml.safe_load((ROOT / f".github/configs/{platform}.yml").read_text())["unirunner_perf"]

    def test_each_algorithm_completes_its_size_scan_before_the_next(self):
        for platform in sorted(matrix.PLATFORMS):
            for profile in ('full', 'smoke'):
                plan = matrix.make_manifest(platform, self.config(platform), profile)
                for topology in matrix.TOPOLOGIES:
                    runs = [r for r in plan['runs'] if r['topology'] == topology]
                    if not runs:
                        continue
                    blocks = [(key, list(group)) for key, group in itertools.groupby(
                        runs, key=lambda r: (r['runner'], r['selector'], r['collective'], r.get('device_profile', '')))]
                    enabled = {r['selector'] for r in runs if r['runner'] == 'uni'}
                    expected = [('homo', None, op, '') for op in sorted(
                        {r['collective'] for r in runs if r['runner'] == 'uni'})]
                    if self.config(platform).get('topology_profiles'):
                        expected = [('homo', None, op, name) for name, op in sorted({
                            (r['device_profile'], r['collective']) for r in runs if r['runner'] == 'uni'})]
                    expected += [('uni', selector, 'allreduce' if selector in (2, 6) else 'allgather',
                                  next(r.get('device_profile','') for r in runs if r['selector'] == selector))
                                 for selector in (2, 4, 6, 8, 7) if selector in enabled]
                    with self.subTest(platform=platform, profile=profile, topology=topology):
                        self.assertEqual([key for key, _ in blocks], expected)
                        for _, block in blocks:
                            self.assertEqual([r['comm_bytes'] for r in block], plan['sizes'])

    def test_all_platform_full_matrix(self):
        for platform in sorted(matrix.PLATFORMS):
            with self.subTest(platform=platform):
                plan = matrix.make_manifest(platform, self.config(platform))
                self.assertEqual(plan["sizes"], [1 << i for i in range(16, 33)])
                self.assertEqual(plan["repeats"], 1)
                intra_count = 136 if platform == 'ppu' else 119
                network_count = 119 if platform == 'ppu' else 102
                self.assertEqual(len(plan["runs"]), intra_count + network_count)
                self.assertEqual(len({r["case_id"] for r in plan["runs"]}), intra_count + network_count)
                self.assertTrue(all(r["repeat"] == 0 and r["warmup"] == 20 and r["iterations"] == 5 for r in plan["runs"]))
                self.assertEqual(sum(r["topology"] == "intra" for r in plan["runs"]), intra_count)
                self.assertEqual(sum(r["topology"] == "simulated-2x4" for r in plan["runs"]), network_count)
                self.assertEqual({r["selector"] for r in plan["runs"] if r["runner"] == "uni"},
                                 matrix.SELECTORS - {2} if not intra_count else matrix.SELECTORS)
                self.assertTrue(any(e["selector"] == 2 and e["topology"] == "simulated-2x4"
                                    for e in plan["exclusions"]))
                for topology, count in (("intra", 85 if intra_count else 0), ("simulated-2x4", 68)):
                    runs = [r for r in plan["runs"] if r["runner"] == "uni" and r["topology"] == topology and r["repeat"] == 0]
                    self.assertEqual(len(runs), count)
                    p2p = [r for r in runs if r["selector"] == 8]
                    self.assertEqual(len(p2p), 17 if count else 0)
                    self.assertTrue(all(r["binary"] == "perf_allgather" for r in p2p))
                self.assertTrue(all(r["collective"] == "allgather" for r in plan["runs"] if r["selector"] == 4))

    def test_missing_unknown_empty_capabilities_rejected(self):
        for mutate in (lambda c: c["perf_cases"].pop("8"),
                       lambda c: c["perf_cases"].update({"9": c["perf_cases"]["8"]}),
                       lambda c: c["perf_cases"]["8"]["intra"].update(reason=""),
                       lambda c: c.update(devices=[0] * 8),
                       lambda c: c.update(debug_level="INFO"),
                       lambda c: c.update(debug_level=["TRACE"]),
                       lambda c: c["environment"].update(FLAGCX_USE_HETERO_COMM="1"),
                       lambda c: c["perf_cases"]["2"]["simulated-2x4"].update(status="supported")):
            config = self.config()
            mutate(config)
            with self.assertRaises(ValueError):
                matrix.make_manifest("cuda", config)

    def test_topology_prefix_rejects_exact_matching_and_node_pins(self):
        for mutate in (lambda c: c['network_binding'].update(hca_prefix='=mlx5'),
                       lambda c: c['network_binding'].update(hca_prefix='mlx5_0,mlx5_1'),
                       lambda c: c['network_binding'].update(hca_prefix=''),
                       lambda c: c['environment'].update(FLAGCX_IB_HCA='shca_0'),
                       lambda c: c.update(node_environment=[{'MCCL_IB_HCA': 'bnxt_roce0'}, {}])):
            config = self.config('metax')
            mutate(config)
            with self.assertRaises(ValueError):
                matrix.make_manifest('metax', config)

    def test_platform_specific_exclusion_does_not_affect_other_platforms(self):
        config = self.config("metax")
        config["perf_cases"]["8"]["simulated-2x4"] = dict(status="unsupported", reason="test transport limitation")
        plan = matrix.make_manifest("metax", config)
        self.assertFalse(any(r["selector"] == 8 and r["topology"] == "simulated-2x4" for r in plan["runs"]))
        self.assertTrue(any(r["selector"] == 8 for r in matrix.make_manifest("cuda", self.config())["runs"]))

    def test_unsupported_network_topology_keeps_supported_local_work(self):
        config = self.config()
        for selector in ("4", "6", "7", "8"):
            config["perf_cases"][selector]["simulated-2x4"] = dict(status="unsupported", reason="test-only missing network capability")
        plan = matrix.make_manifest("cuda", config)
        self.assertEqual({r["topology"] for r in plan["runs"]}, {"intra"})
        self.assertEqual(len(plan["runs"]), 119)
        self.assertEqual(len(plan["exclusions"]), 5)
        with self.assertRaises(ValueError):
            matrix.make_manifest("cuda", config, topology="simulated-2x4")

    def test_ppu_disjoint_device_groups_and_enabled_intra(self):
        plan = matrix.make_manifest("ppu", self.config("ppu"))
        self.assertEqual(len(plan["runs"]), 255)
        self.assertEqual({r["topology"] for r in plan["runs"]}, {"intra", "simulated-2x4"})
        self.assertFalse(any(e["topology"] == "intra" for e in plan["exclusions"]))
        for run in plan["runs"]:
            command = matrix.command_for(run, plan, Path("/ci-logs/case"))
            if run['topology'] == 'intra':
                self.assertIn('CUDA_VISIBLE_DEVICES=' + ','.join(map(str, run['devices'])), command)
                self.assertEqual([command[i+1] for i, v in enumerate(command) if v == '-np'], ['8'])
                self.assertNotIn(':', command)
                continue
            contexts = [command[:command.index(":")], command[command.index(":") + 1:]]
            if run['device_profile'] == 'network-direct':
                self.assertIn("CUDA_VISIBLE_DEVICES=2,3,10,11", contexts[0])
                self.assertIn("CUDA_VISIBLE_DEVICES=6,7,14,15", contexts[1])
                for node, pool in enumerate(('vsolar_2,vsolar_3','vsolar_0,vsolar_1')):
                    self.assertIn('FLAGCX_IB_HCA==' + pool, contexts[node])
                    self.assertIn('ACCL_USE_NICS=' + pool, contexts[node])
                    for prefix in ('NCCL','MCCL','PCCL'):
                        self.assertIn(prefix+'_IB_HCA==' + pool, contexts[node])
                self.assertIn(run['selector'], (None, 8))
            else:
                self.assertIn("CUDA_VISIBLE_DEVICES=2,6,15,11", contexts[0])
                self.assertIn("CUDA_VISIBLE_DEVICES=3,7,14,10", contexts[1])
            self.assertNotIn("CUDA_VISIBLE_DEVICES=4,5,6,7", command)
        intra = matrix.make_manifest("ppu", self.config("ppu"), topology="intra")
        self.assertEqual(len(intra['runs']), 136)
        self.assertEqual({r['selector'] for r in intra['runs'] if r['runner'] == 'uni'}, matrix.SELECTORS)

    def test_ppu_direct_pool_validation(self):
        for pools in (None, [], [['vsolar_2'], ['vsolar_0']],
                      [['vsolar_2','vsolar_3'], ['vsolar_3','vsolar_0']],
                      [['vsolar_2','vsolar_2'], ['vsolar_0','vsolar_1']],
                      [['other_2','vsolar_3'], ['vsolar_0','vsolar_1']]):
            config = self.config('ppu')
            config['topology_profiles']['simulated-2x4']['network-direct']['node_hcas'] = pools
            with self.subTest(pools=pools), self.assertRaisesRegex(ValueError, 'two-HCA pools'):
                matrix.make_manifest('ppu', config)

    def test_all_platforms_disable_trace(self):
        for platform in sorted(matrix.PLATFORMS):
            plan = matrix.make_manifest(platform, self.config(platform), "smoke")
            for run in plan["runs"]:
                command = matrix.command_for(run, plan, Path("/ci-logs/case"))
                contexts = 1 if run["topology"] == "intra" else 2
                self.assertEqual(command.count("FLAGCX_DEBUG=NONE"), contexts)
                self.assertNotIn("FLAGCX_DEBUG=TRACE", command)
                self.assertNotIn("FLAGCX_DEBUG_SUBSYS=ALL", command)
                self.assertIn("MCCL_DEBUG=WARN", command)
        plan = matrix.make_manifest("metax", self.config("metax"), "smoke", "intra")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            runs = iter(plan["runs"])
            def invoke(command, **kwargs):
                kwargs["stdout"].write(measurement_log(next(runs)))
                return subprocess.CompletedProcess(command, 0)
            self.assertEqual(executor.execute(plan, Path(tmp), invoke), 0)
            self.assertNotIn("Timings include trace logging overhead", (Path(tmp) / "summary.md").read_text())

    def test_formal_logging_config_is_rejected_before_planning(self):
        for platform in sorted(matrix.PLATFORMS):
            for level in ("TRACE", "INFO", "WARN", None, ["TRACE"]):
                with self.subTest(platform=platform, level=level):
                    config = self.config(platform)
                    config["debug_level"] = level
                    with self.assertRaisesRegex(ValueError, "debug_level must be NONE.*info_diagnostics"):
                        matrix.make_manifest(platform, config, "smoke")
            for explicit in (False, True):
                config = self.config(platform)
                config.pop("debug_level", None)
                if explicit:
                    config["debug_level"] = "NONE"
                plan = matrix.make_manifest(platform, config, "smoke")
                self.assertIn("FLAGCX_DEBUG=NONE", matrix.command_for(plan["runs"][0], plan, Path("/results/case")))
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = self.config()
            config["debug_level"] = "TRACE"
            path = directory / "config.json"
            path.write_text(json.dumps(config))
            output = directory / "planned.json"
            result = subprocess.run([sys.executable, "-B", str(CI / "unirunner_perf_matrix.py"),
                "--platform", "cuda", "--config-json", str(path), "--output", str(output)],
                capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("debug_level must be NONE", result.stderr)
            self.assertFalse(output.exists())

    @unittest.skipUnless(shutil.which("ruby"), "Ruby required")
    def test_workflow_planning_rejects_trace_config(self):
        config = yaml.safe_load((ROOT / ".github/configs/cuda.yml").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            configs = directory / ".github/configs"
            configs.mkdir(parents=True)
            (configs / "platforms.yml").write_text("platforms:\n  cuda: {}\n")
            for level in ("TRACE", "INFO", ["TRACE"], None, "NONE", "default"):
                with self.subTest(level=level):
                    config["unirunner_perf"].pop("debug_level", None)
                    if level != "default":
                        config["unirunner_perf"]["debug_level"] = level
                    (configs / "cuda.yml").write_text(yaml.safe_dump(config))
                    result = subprocess.run(["ruby", str(CI / "prepare_unirunner_perf.rb"), "cuda", "intra"],
                        cwd=directory, capture_output=True, text=True)
                    if level in ("NONE", "default"):
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertEqual(len(json.loads(json.loads(result.stdout)["matrix"])["include"]), 1)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn("debug_level must be NONE", result.stderr)
                        self.assertNotIn('"matrix"', result.stdout)

    def test_formal_measurements_reject_info_and_trace(self):
        plan = matrix.make_manifest("cuda", self.config(), "smoke", "intra")
        run = plan["runs"][0]
        text = measurement_log(run)
        checker.validate_measurement(run, text)
        for library in ("FLAGCX", "NCCL", "MCCL", "PCCL"):
            for level in ("INFO", "TRACE"):
                with self.subTest(library=library, level=level):
                    logged = f"{library} {level} unintended logging\n" + text
                    with self.assertRaisesRegex(ValueError, "debug output must be disabled"):
                        checker.validate_measurement(run, logged)

    def test_reenabled_intra_completes_without_network_preflight_artifacts(self):
        for platform in ('hygon', 'ppu', 'mthreads'):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                config = self.config(platform)
                config.pop('topology_profiles', None)  # Legacy execution contract; profiles have dedicated integration tests.
                plan = matrix.make_manifest(platform, config, topology='intra')
                by_id = {run['case_id']: run for run in plan['runs']}
                output = Path(tmp)/'results'
                def invoke(command, **kwargs):
                    run = by_id[Path(kwargs['stdout'].name).parent.name]
                    self.assertEqual([command[i+1] for i, v in enumerate(command) if v == '-np'], ['8'])
                    self.assertNotIn(':', command)
                    self.assertFalse(any(v.startswith(('NCCL_GRAPH_FILE=', 'FLAGCX_PERF_SHCA_')) for v in command))
                    info = 'FLAGCX_PERF_INFO_DIAGNOSTIC=1' in command
                    text = ('FLAGCX INFO local topology\n' if info else '')+measurement_log(run)
                    kwargs['stdout'].write(text)
                    return subprocess.CompletedProcess(command, 0)
                self.assertEqual(executor.execute(plan, output, invoke), 0)
                records = [json.loads(line) for line in (output/'results.jsonl').read_text().splitlines()]
                self.assertEqual(len(records), 119)
                self.assertTrue(all(r['status'] == 'PASS' and r['info_diagnostic']['status'] == 'PASS' for r in records))
                self.assertEqual(len((output/'comparison.csv').read_text().splitlines()), 86)
                self.assertFalse((output/'network-pairs.json').exists())
                self.assertFalse(list(output.glob('network-preflight-*')))
                checked = subprocess.run([sys.executable, str(CI/'check_unirunner_perf_results.py'),
                    '--manifest', str(output/'manifest.json'), '--results', str(output/'results.jsonl'),
                    '--output', str(Path(tmp)/'recheck')], cwd='/', capture_output=True, text=True)
                self.assertEqual(checked.returncode, 0, checked.stdout+checked.stderr)

    def test_info_diagnostics_are_separate_and_portable(self):
        config = self.config("mthreads")
        config.pop('topology_profiles')
        plan = matrix.make_manifest("mthreads", config, "smoke")
        by_id = {run["case_id"]: run for run in plan["runs"]}
        calls = []
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp) / "original"
            def invoke(command, **kwargs):
                run = by_id[Path(kwargs["stdout"].name).parent.name]
                info = "FLAGCX_PERF_INFO_DIAGNOSTIC=1" in command
                calls.append((run["case_id"], info))
                self.assertNotIn("FLAGCX_PERF_INFO_DIAGNOSTIC", kwargs["env"])
                text = measurement_log(run)
                if info:
                    contexts = 1 if run['topology'] == 'intra' else 2
                    self.assertEqual(command.count("FLAGCX_DEBUG=INFO"), contexts)
                    self.assertEqual(command.count("MCCL_DEBUG=INFO"), contexts)
                    self.assertEqual([command[i+1] for i, arg in enumerate(command[:-1]) if arg == "-n"], ["1"] * contexts)
                    prefix, raw = text.split("FLAGCX_PERF_RESULT ")
                    value = json.loads(raw)
                    for key in ("elapsed_sec", "elapsed_mean_sec", "elapsed_min_sec"):
                        value[key] *= 10
                    value["rank_times"] = [t * 10 for t in value["rank_times"]]
                    for key in ("algo_bw_gbs", "bus_bw_gbs"):
                        value[key] /= 10
                    row = f"Comm size: {run['comm_bytes']} bytes; Elapsed time: {value['elapsed_sec']:.6f} sec; Algo bandwidth: {value['algo_bw_gbs']:.6f} GB/s; Bus bandwidth: {value['bus_bw_gbs']:.6f} GB/s"
                    prefix = re.sub(r"Comm size: [^\n]+", row, prefix)
                    text = "FLAGCX INFO topology and NIC selection\nMCCL INFO native NET selection\n" + prefix + "FLAGCX_PERF_RESULT " + json.dumps(value) + "\n"
                else:
                    self.assertIn("FLAGCX_DEBUG=NONE", command)
                    self.assertNotIn("FLAGCX_DEBUG=INFO", command)
                    self.assertIn("MCCL_DEBUG=WARN", command)
                kwargs["stdout"].write(text)
                return subprocess.CompletedProcess(command, 0)
            self.assertEqual(executor.execute(plan, output, invoke), 0)
            self.assertEqual(calls, [(r["case_id"], info) for r in plan["runs"] for info in (True, False)])
            records = [json.loads(s) for s in (output / "results.jsonl").read_text().splitlines()]
            self.assertTrue(all(r["elapsed_sec"] == .008 for r in records))
            self.assertTrue(all(not Path(r["info_diagnostic"]["log"]).is_absolute() for r in records))
            first = records[0]
            diag_text = (output / first["info_diagnostic"]["log"]).read_text()
            with self.assertRaisesRegex(ValueError, "debug output"):
                checker.validate_measurement(plan["runs"][0], diag_text)
            for changes in ({"iterations": True}, {"exit_code": 1}, {"log": "../escape"}):
                with self.assertRaises(ValueError):
                    checker.validate_info_diagnostic(plan["runs"][0], dict(first["info_diagnostic"], **changes), output)
            command_path = output / first["info_diagnostic"]["command"]
            command_text = command_path.read_text()
            command_path.write_text(json.dumps([None, *json.loads(command_text)]))
            with self.assertRaisesRegex(ValueError, "diagnostic command"):
                checker.validate_info_diagnostic(plan["runs"][0], first["info_diagnostic"], output)
            command_path.write_text(command_text)
            bad = diag_text.replace('"verified": true', '"verified": false')
            with self.assertRaisesRegex(ValueError, "correctness"):
                checker.validate_measurement(plan["runs"][0], bad, allow_library_logs=True)
            expected = (output / "comparison.csv").read_bytes()
            moved = Path(tmp) / "moved artifact with spaces"
            output.rename(moved)
            result = subprocess.run([sys.executable, "-B", str(CI / "check_unirunner_perf_results.py"),
                                     "--manifest", str(moved / "manifest.json"), "--results", str(moved / "results.jsonl"),
                                     "--output", str(Path(tmp) / "recheck")], cwd="/", capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual((Path(tmp) / "recheck/comparison.csv").read_bytes(), expected)
            self.assertIn("Diagnostic timings are excluded", (moved / "summary.md").read_text())

    def test_failed_info_diagnostic_stops_before_formal_gpu_work(self):
        plan = matrix.make_manifest("hygon", self.config("hygon"), "smoke")
        calls = []
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            def invoke(command, **kwargs):
                calls.append(command)
                kwargs["stdout"].write("FLAGCX INFO failed diagnostic\n" + measurement_log(plan["runs"][0]))
                return subprocess.CompletedProcess(command, 1)
            output = Path(tmp)
            self.assertEqual(executor.execute(plan, output, invoke), 1)
            self.assertEqual(len(calls), 1)
            record = json.loads((output / "results.jsonl").read_text())
            self.assertEqual(record["status"], "FAIL")
            self.assertEqual(record["failure_phase"], "info_diagnostic")
            self.assertEqual(record["exit_code"], 1)
            self.assertTrue(record["log"].endswith("diagnostic.log"))
            self.assertFalse((output / record["case_id"] / "mpi.log").exists())

    def test_mpmd_native_environment_and_p2pag(self):
        plan = matrix.make_manifest("cuda", self.config(), "smoke")
        for run in plan["runs"]:
            command = matrix.command_for(run, plan, Path("/ci-logs/case"))
            self.assertEqual(command.count(":"), int(run["topology"] != "intra"))
            counts = [command[i + 1] for i, arg in enumerate(command) if arg == "-np"]
            self.assertEqual(counts, ["8"] if run["topology"] == "intra" else ["4", "4"])
            exports = [command[i + 1] for i, arg in enumerate(command) if arg == "-x"]
            if run["topology"] != "intra":
                self.assertIn("CUDA_VISIBLE_DEVICES=0,1,2,3", exports)
                self.assertIn("CUDA_VISIBLE_DEVICES=4,5,6,7", exports)
            self.assertIn("FLAGCX_DEBUG=NONE", exports)
            self.assertFalse(any("DEBUG" in e and e not in {"FLAGCX_DEBUG=NONE", "NCCL_DEBUG=WARN", "MCCL_DEBUG=WARN", "PCCL_DEBUG=WARN"} for e in exports))
            if run["runner"] == "homo":
                self.assertFalse(any(e.startswith(("FLAGCX_USE_HETERO_COMM=", "FLAGCX_CLUSTER_SPLIT_LIST=", "FLAGCX_UNIRUNNER_")) for e in exports))
            if run["selector"] == 7:
                self.assertIn("FLAGCX_UNIRUNNER_GROUPSIZE=1", exports)

    def test_clean_inherited_modes(self):
        dirty = {"PATH": "/bin", "FLAGCX_UNIRUNNER_ALGO": "9", "FLAGCX_USE_HETERO_COMM": "1",
                 "FLAGCX_CI_EXPECT_STREAM_VALUE": "1", "FLAGCX_HOSTID": "old", "MUSA_VISIBLE_DEVICES": "0,1", **{prefix + suffix: "INFO" for prefix in ("FLAGCX", "NCCL", "MCCL", "PCCL") for suffix in ("_DEBUG", "_DEBUG_SUBSYS", "_DEBUG_FILE")}}
        self.assertEqual(matrix.clean_environment(dirty), {"PATH": "/bin"})

    def test_smoke_is_explicit_and_full_not_truncated(self):
        full = matrix.make_manifest("cuda", self.config(), "full", "intra")
        smoke = matrix.make_manifest("cuda", self.config(), "smoke", "intra")
        self.assertEqual(full["sizes"][-1], 4294967296)
        self.assertEqual(smoke["profile"], "smoke")
        self.assertEqual(smoke["repeats"], 1)

    def test_full_matches_smoke_conditions_for_each_platform_and_topology(self):
        for platform in sorted(matrix.PLATFORMS):
            for topology in matrix.TOPOLOGIES:
                with self.subTest(platform=platform, topology=topology):
                    config = self.config(platform)
                    full = matrix.make_manifest(platform, config, "full", topology)
                    smoke = matrix.make_manifest(platform, config, "smoke", topology)
                    self.assertEqual(full["repeats"], smoke["repeats"])
                    self.assertTrue(all(r["warmup"] == 20 and r["iterations"] == 5 for r in full["runs"]))
                    common = [r for r in full["runs"] if r["comm_bytes"] in smoke["sizes"]]
                    self.assertEqual(common, smoke["runs"])
                    for run in common:
                        command = matrix.command_for(run, full, Path("/ci-logs/case"))
                        self.assertEqual(command, matrix.command_for(run, smoke, Path("/ci-logs/case")))
                        for flag, expected in (("-w", "20"), ("-n", "5")):
                            values = [command[i + 1] for i, arg in enumerate(command) if arg == flag]
                            self.assertEqual(values, [expected] * (1 if topology == "intra" else 2))

    def test_workflow_and_cli_default_to_full(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/unirunner-perf.yml").read_text())
        triggers = workflow.get("on", workflow.get(True))
        for trigger in ("workflow_call", "workflow_dispatch"):
            self.assertEqual(triggers[trigger]["inputs"]["profile"]["default"], "full")
        result = subprocess.run([sys.executable, "-B", str(CI / "unirunner_perf_matrix.py"),
                                 "--platform", "cuda"],
                                env={**os.environ, "FLAGCX_CI_UNIRUNNER_CONFIG": json.dumps(self.config())},
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads(result.stdout)
        self.assertEqual(manifest["profile"], "full")
        self.assertEqual(manifest["sizes"], [1 << exponent for exponent in range(16, 33)])
        self.assertEqual(manifest["repeats"], 1)
        for event in ("pull_request", "push", "schedule"):
            with self.subTest(event=event), tempfile.TemporaryDirectory() as tmp:
                context, output = Path(tmp) / "context.json", Path(tmp) / "output"
                context.write_text(json.dumps(dict(event_name=event, labels=["platform:hygon"])))
                resolved = subprocess.run(["ruby", str(CI / "resolve_ci_matrix.rb"),
                                           str(ROOT / ".github/configs"), str(context)],
                                          env={**os.environ, "GITHUB_OUTPUT": str(output)},
                                          capture_output=True, text=True)
                self.assertEqual(resolved.returncode, 0, resolved.stderr)
                values = dict(line.split("=", 1) for line in output.read_text().splitlines())
                self.assertEqual(values["unirunner_perf_profile"], "full")

    def test_native_counters_are_auxiliary_and_recomputed(self):
        plan = matrix.make_manifest("cuda", self.config(), "smoke", "simulated-2x4")
        run = next(r for r in plan["runs"] if r["runner"] == "homo")
        good = measurement_log(run)
        self.assertEqual(checker.validate_measurement(run, good)["network_diagnostic"]["status"], "VERIFIED")
        def changed(modify):
            prefix, raw = good.split("FLAGCX_PERF_RESULT ")
            value = json.loads(raw)
            modify(value["native_probe"])
            return prefix + "FLAGCX_PERF_RESULT " + json.dumps(value) + "\n"
        def unavailable(probe):
            probe.clear()
            probe.update(status="UNAVAILABLE", readable=False, reason="Port counters missing", counters=[],
                         scope="aggregate_port_data_activity", provider="sysfs_ib_port_data",
                         unit_bytes=4, comm_bytes=run["comm_bytes"])
        cases = [
            (unavailable, "UNAVAILABLE", "missing"),
            (lambda p: p.update(status="NOT_VERIFIED", counters=[]), "UNAVAILABLE", "readable"),
            (lambda p: p.update(readable=False), "UNAVAILABLE", "readable"),
            (lambda p: p["counters"][0].update(before=1000000000), "NOT_VERIFIED", "reset"),
            (lambda p: p["counters"][0].update(after=100), "NOT_VERIFIED", "insufficient"),
            (lambda p: p["counters"][0].update(idle_before=0, before=100000000, after=200000000, idle_after=300000000), "NOT_VERIFIED", "idle"),
            (lambda p: p.update(status="NOT_VERIFIED"), "NOT_VERIFIED", "Runtime probe"),
        ]
        for modify, status, reason in cases:
            with self.subTest(status=status, reason=reason):
                value = checker.validate_measurement(run, changed(modify))
                self.assertEqual(value["network_diagnostic"]["status"], status)
                self.assertIn(reason, value["network_diagnostic"]["reason"])
        for bad in (good.replace('"actual_runner": "homo"', '"actual_runner": "uni"'),
                    good.replace('"verified": true', '"verified": false'),
                    good.replace('local_ranks=4', 'local_ranks=8'),
                    changed(lambda p: p.update(status="UNAVAILABLE", readable=False, reason="")),
                    changed(lambda p: p.update(unit_bytes=1)),
                    changed(lambda p: p.update(status={})),
                    changed(lambda p: p.update(reason={})),
                    changed(lambda p: p["counters"][0].update(path=[])),
                    changed(lambda p: p.update(iterations=0)),
                    changed(lambda p: p.update(counters=[p["counters"][0]] * 2))):
            with self.subTest(bad=bad[-200:]), self.assertRaises(ValueError):
                checker.validate_measurement(run, bad)

    def test_performance_scan_continues_without_counters_and_reports_diagnostics(self):
        config = self.config("ppu")
        config.pop("topology_profiles")
        plan = matrix.make_manifest("ppu", config, "smoke", "simulated-2x4")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp)
            by_id = {run["case_id"]: run for run in plan["runs"]}
            def invoke(command, **kwargs):
                run = by_id[Path(kwargs["stdout"].name).parent.name]
                text = measurement_log(run)
                if run["runner"] == "homo":
                    prefix, raw = text.split("FLAGCX_PERF_RESULT ")
                    value = json.loads(raw)
                    value["native_probe"].update(status="NOT_VERIFIED", readable=False, counters=[])
                    text = prefix + "FLAGCX_PERF_RESULT " + json.dumps(value) + "\n"
                kwargs["stdout"].write(text)
                return subprocess.CompletedProcess(command, 0)
            self.assertEqual(executor.execute(plan, output, invoke), 0)
            records = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), len(plan["runs"]))
            native = [r for r in records if r["runner"] == "homo"]
            self.assertTrue(all(r["status"] == "PASS" and r["network_diagnostic"]["status"] == "UNAVAILABLE" for r in native))
            summary = (output / "summary.md").read_text()
            self.assertIn("**PASS**", summary)
            self.assertIn("| UNAVAILABLE | No readable native port data counters", summary)
            # Offline rechecking must derive diagnostics from the raw logs too.
            self.assertEqual(checker.summarize(plan, records, output / "recheck", artifact_root=output), [])

    def test_native_probe_checks_all_supplied_fields_before_advisory_returns(self):
        plan = matrix.make_manifest("cuda", self.config(), "smoke", "simulated-2x4")
        run = next(r for r in plan["runs"] if r["runner"] == "homo")
        prefix, raw = measurement_log(run).split("FLAGCX_PERF_RESULT ")
        mutations = [
            ("container", lambda p: p.update(counters="not a counter list")),
            ("null_container", lambda p: p.update(counters=None)),
            ("member", lambda p: p["counters"].__setitem__(1, None)),
            ("path_type", lambda p: p["counters"][1].update(path=[])),
            ("path_format", lambda p: p["counters"][1].update(path="/tmp/not-a-counter")),
            ("duplicate", lambda p: p["counters"][1].update(path=p["counters"][0]["path"])),
            ("unit_type", lambda p: p.update(unit_bytes=4.0)),
            ("comm_type", lambda p: p.update(comm_bytes=float(run["comm_bytes"]))),
        ]
        for field in ("idle_before", "before", "after", "idle_after"):
            for bad in (None, -1, True, 1.5, "100"):
                mutations.append((f"{field}={bad!r}", lambda p, field=field, bad=bad: p["counters"][1].update({field: bad})))
            mutations.append((f"missing_{field}", lambda p, field=field: p["counters"][1].pop(field)))
        for field, values in (("iterations", (None, 0, True, 1.5, "1024")),
                              ("probe_seconds", (None, 0, -1, True, "1", float("nan"), float("inf"), 10**400)),
                              ("idle_seconds", (None, 0, True, "0.2", float("nan"), float("inf")))):
            for bad in values:
                mutations.append((f"{field}={bad!r}", lambda p, field=field, bad=bad: p.update({field: bad})))
            mutations.append((f"missing_{field}", lambda p, field=field: p.pop(field)))
        for state in ("unavailable", "unreadable", "reset"):
            for name, mutate in mutations:
                with self.subTest(state=state, mutation=name):
                    value = json.loads(raw)
                    probe = value["native_probe"]
                    probe["counters"].append(dict(probe["counters"][0], path="/sys/class/infiniband/mock1/ports/1/counters/port_xmit_data"))
                    if state == "unavailable":
                        probe.update(status="UNAVAILABLE", readable=False, reason="Counters unavailable")
                    elif state == "unreadable":
                        probe.update(status="NOT_VERIFIED", readable=False)
                    else:
                        probe["counters"][0].update(before=probe["counters"][0]["after"] + 1)
                    mutate(probe)
                    with self.assertRaises(ValueError):
                        checker.validate_measurement(run, prefix + "FLAGCX_PERF_RESULT " + json.dumps(value) + "\n")

    def test_executor_and_offline_checker_reject_malformed_advisory_records(self):
        plan = matrix.make_manifest("cuda", self.config(), "smoke", "simulated-2x4")
        run = next(r for r in plan["runs"] if r["runner"] == "homo")
        plan["runs"] = [run]
        for state in ("unavailable", "reset"):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                output = Path(tmp)
                prefix, raw = measurement_log(run).split("FLAGCX_PERF_RESULT ")
                value = json.loads(raw)
                probe = value["native_probe"]
                if state == "unavailable":
                    probe.update(status="UNAVAILABLE", readable=False, reason="No counters", counters="not a counter list")
                else:
                    probe["counters"].append(dict(probe["counters"][0], path="/sys/class/infiniband/mock1/ports/1/counters/port_xmit_data", after="broken"))
                    probe["counters"][0].update(before=probe["counters"][0]["after"] + 1)
                text = prefix + "FLAGCX_PERF_RESULT " + json.dumps(value) + "\n"
                def invoke(command, **kwargs):
                    kwargs["stdout"].write(text)
                    return subprocess.CompletedProcess(command, 0)
                self.assertEqual(executor.execute(plan, output, invoke), 1)
                record = json.loads((output / "results.jsonl").read_text())
                self.assertEqual(record["status"], "FAIL")
                self.assertIn("Invalid native data counter", record["reason"])
                # Previously accepted artifacts may claim PASS; recheck raw logs.
                record["status"] = "PASS"
                (output / "results.jsonl").write_text(json.dumps(record) + "\n")
                rechecked = subprocess.run([sys.executable, "-B", str(CI / "check_unirunner_perf_results.py"),
                                            "--manifest", str(output / "manifest.json"),
                                            "--results", str(output / "results.jsonl"),
                                            "--output", str(output / "offline")], capture_output=True, text=True)
                self.assertEqual(rechecked.returncode, 1, rechecked.stderr)
                self.assertIn("Invalid native data counter", rechecked.stdout)
                self.assertIn("**FAIL**", (output / "offline/summary.md").read_text())

    def test_measurement_rejects_missing_or_inconsistent_evidence(self):
        plan = matrix.make_manifest("cuda", self.config(), "smoke", "simulated-2x4")
        run = next(r for r in plan["runs"] if r["selector"] == 8)
        good = measurement_log(run)
        checker.validate_measurement(run, good)
        for bad in ("FLAGCX INFO unintended logging\n" + good,
                    good.replace('"verified": true', '"verified": false'),
                    good.replace('"schema_version": 2', '"schema_version": 1'),
                    good.replace('"evidence_agreed": true', '"evidence_agreed": false'),
                    good.replace('"evidence_phase": "warmup"', '"evidence_phase": "timed"'),
                    good.replace('"elapsed_sec": 0.008', '"elapsed_sec": 0.001'),
                    good.replace('"comm_bytes": 65536', '"comm_bytes": 4294967296'),
                    good.replace('"actual_algorithm": 8', '"actual_algorithm": 7'),
                    good.replace('pci=0000:07:00.0', 'pci=0000:00:00.0'),
                    good.replace('"net_connections": 8', '"net_connections": 0'),
                    good.replace('"elapsed_sec": 0.008', '"elapsed_sec": NaN')):
            with self.subTest(bad=bad[-150:]), self.assertRaises(ValueError):
                checker.validate_measurement(run, bad)

    def test_end_to_end_mock_performance_and_report(self):
        plan = matrix.make_manifest("cuda", self.config(), "smoke")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp)
            by_size = iter(plan["runs"])

            def invoke(command, **kwargs):
                run = next(by_size)
                self.assertEqual(Path(kwargs['stdout'].name).parent.name, run['case_id'])
                kwargs["stdout"].write(measurement_log(run))
                self.assertNotIn("FLAGCX_UNIRUNNER_ALGO", kwargs["env"])
                return subprocess.CompletedProcess(command, 0)

            self.assertEqual(executor.execute(plan, output, invoke), 0)
            records = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 39)
            self.assertEqual(len((output / "comparison.csv").read_text().splitlines()), 28)
            self.assertIn("**PASS**", (output / "summary.md").read_text())
            # Reuse of stale logs/results must never manufacture a successful run.
            with self.assertRaises(FileExistsError):
                executor.execute(plan, output, invoke)

    def test_full_single_repetition_requires_every_case_and_native_baseline(self):
        plan = matrix.make_manifest("cuda", self.config(), "full")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            output = Path(tmp)
            runs = iter(plan["runs"])
            def invoke(command, **kwargs):
                kwargs["stdout"].write(measurement_log(next(runs)))
                return subprocess.CompletedProcess(command, 0)
            self.assertEqual(executor.execute(plan, output, invoke), 0)
            records = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 221)
            self.assertTrue(all(record["status"] == "PASS" for record in records))
            self.assertEqual(len((output / "comparison.csv").read_text().splitlines()), 154)
            self.assertIn("**PASS**", (output / "summary.md").read_text())
            # Missing the final 4 GiB case must still fail offline validation.
            self.assertEqual(records[-1]["comm_bytes"], 4294967296)
            errors = checker.summarize(plan, records[:-1], output / "missing", artifact_root=output)
            self.assertIn(f"Missing result: {records[-1]['case_id']}", errors)

    def test_artifact_relocation_from_different_cwd_and_report_output(self):
        plan = matrix.make_manifest("cuda", self.config(), "smoke")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            original = Path(tmp) / "original"
            runs = iter(plan["runs"])
            def invoke(command, **kwargs):
                kwargs["stdout"].write(measurement_log(next(runs)))
                return subprocess.CompletedProcess(command, 0)
            self.assertEqual(executor.execute(plan, original, invoke), 0)
            expected = (original / "comparison.csv").read_bytes()
            moved = Path(tmp) / "moved artifact with spaces"
            original.rename(moved)
            output = Path(tmp) / "separate report"
            result = subprocess.run([sys.executable, str(CI / "check_unirunner_perf_results.py"),
                                     "--manifest", str(moved / "manifest.json"),
                                     "--results", str(moved / "results.jsonl"), "--output", str(output)],
                                    cwd="/", text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual((output / "comparison.csv").read_bytes(), expected)
            for record in map(json.loads, (moved / "results.jsonl").read_text().splitlines()):
                self.assertFalse(Path(record["log"]).is_absolute())
                self.assertNotIn("native_log", record)

    def test_artifact_reference_boundaries_and_old_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "artifact"
            root.mkdir()
            outside = Path(tmp) / "outside.log"
            outside.write_text("must not be read")
            (root / "escape.log").symlink_to(outside)
            for reference in (str(outside), "../outside.log", "escape.log", "x/../../outside.log"):
                with self.subTest(reference=reference), self.assertRaises(ValueError):
                    checker.artifact_path(root, reference)
            with self.assertRaises(FileNotFoundError):
                checker.artifact_path(root, "missing/mpi.log").read_text()
            with self.assertRaisesRegex(ValueError, "v2 required"):
                checker.summarize({"schema_version": 1}, [], root, artifact_root=root)

    def test_disabled_workloads_rejected_before_hardware_access(self):
        for platform in matrix.PLATFORMS:
            for workload in ("unittest", "perf", "perf-test-experimental", "torch-api"):
                args = [platform, workload] + (["core"] if workload == "unittest" else [])
                result = subprocess.run(["bash", str(CI / "run_hardware_container.sh"), *args],
                                        cwd=ROOT, text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("disabled for " + platform, result.stderr)
                result = subprocess.run(["bash", str(CI / "run_hardware_workload.sh"), platform, workload, "unused.sh", "core"],
                                        cwd=ROOT, text=True, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("disabled for " + platform, result.stderr)

    def test_failure_stops_gpu_work_and_reports_missing_results(self):
        plan = matrix.make_manifest("cuda", self.config(), "smoke", "intra")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            calls = []

            def invoke(command, **kwargs):
                calls.append(command)
                kwargs["stdout"].write("injected MPI failure\n")
                return subprocess.CompletedProcess(command, 124)

            self.assertEqual(executor.execute(plan, Path(tmp), invoke), 1)
            self.assertEqual(len(calls), 1)
            summary = (Path(tmp) / "summary.md").read_text()
            self.assertIn("**FAIL**", summary)
            self.assertIn("Missing result", summary)

    def test_routing_groups_levels_and_completion(self):
        policy = module("hardware_policy")
        for selection in ("cuda", "cuda,metax", "cuda,ascend", "all"):
            for level in ("L0", "L1", "L2", "L3"):
                with self.subTest(selection=selection, level=level), tempfile.TemporaryDirectory() as tmp:
                    context = Path(tmp) / "context.json"
                    output = Path(tmp) / "output"
                    plan_file = Path(tmp) / "plan.json"
                    context.write_text(json.dumps(dict(event_name="workflow_dispatch", selection=selection, level=level)))
                    result = subprocess.run(["ruby", str(CI / "resolve_ci_matrix.rb"), str(ROOT / ".github/configs"), str(context)],
                                            env={**os.environ, "GITHUB_OUTPUT": str(output), "FLAGCX_CI_PLAN_PATH": str(plan_file)},
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
                    selected = json.loads(values["platforms"])
                    legacy = json.loads(values["legacy_platforms"])
                    new = json.loads(values["unirunner_perf_platforms"])
                    self.assertEqual(legacy, [p for p in selected if policy.allowed(p, "unittest")])
                    self.assertEqual(new, [p for p in selected if policy.allowed(p, "unirunner-perf")])
                    plan = json.loads(plan_file.read_text())
                    self.assertEqual(set(plan["unit_suites"]), set(legacy))
                    self.assertEqual(values["unirunner_perf_profile"], "full")
                    self.assertEqual(plan["unirunner_perf"]["profile"], "full")
                    required = bool(new) and level in ("L2", "L3")
                    if required:
                        self.assertIn("UniRunner performance (full)", plan["planned_groups"])
                    old_results = ["success" if legacy and level != "L0" else "skipped"]
                    old_results += ["success" if legacy and level in ("L2", "L3") else "skipped"] * 2
                    args = ["bash", str(CI / "check_ci_results.sh"), "true", str(bool(legacy)).lower(),
                            "success", *old_results, "success", level]
                    env = {**os.environ, "UNIRUNNER_PERF_REQUIRED": str(required).lower(),
                           "UNIRUNNER_PERF_RESULT": "success" if required else "skipped"}
                    self.assertEqual(subprocess.run(args, env=env, capture_output=True).returncode, 0)
                    if required:
                        for outcome in ("skipped", "failure", "cancelled"):
                            self.assertNotEqual(subprocess.run(args, env={**env, "UNIRUNNER_PERF_RESULT": outcome}, capture_output=True).returncode, 0)

    def test_reusable_and_coverage_entry_points_share_policy(self):
        for workflow in ("test.yml", "torch-api-test.yml"):
            jobs = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text())["jobs"]
            for name, job in jobs.items():
                if "runs_on" in str(job.get("runs-on", "")):
                    self.assertIn("needs.load-hardware-container-configs.outputs.platforms", job["if"])
            self.assertTrue(any("hardware_policy.py filter" in step.get("run", "") for step in jobs["load-hardware-container-configs"]["steps"]))
        common = yaml.safe_load((ROOT / ".github/workflows/unit_tests_common.yml").read_text())
        self.assertIn("legacy_allowed == 'true'", common["jobs"]["unit_test"]["if"])
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(["ruby", str(CI / "load_platform_matrix.rb"), str(ROOT / ".github/configs"), "cuda,metax", "coverage"],
                                    cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["include"], [])
        wrapper = (CI / "run_hardware_container.sh").read_text()
        self.assertIn("flock --exclusive", wrapper)
        self.assertIn("/var/lock/flagcx-performance.lock", wrapper)

    def test_workflow_and_required_gate(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/unirunner-perf.yml").read_text())
        self.assertEqual(workflow["jobs"]["benchmark"]["strategy"]["fail-fast"], False)
        self.assertTrue(any(step.get("if") == "always()" and "upload-artifact" in step.get("uses", "") for step in workflow["jobs"]["benchmark"]["steps"]))
        result = subprocess.run(["bash", str(CI / "check_ci_results.sh"), "true", "true", "success", "success", "success", "success", "success", "L3"],
                                env={**__import__("os").environ, "UNIRUNNER_PERF_REQUIRED": "true", "UNIRUNNER_PERF_RESULT": "skipped"}, capture_output=True)
        self.assertNotEqual(result.returncode, 0)

    def test_suite_build_dispatch_and_eight_device_visibility(self):
        for platform in sorted(matrix.PLATFORMS):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                scripts = root / ".github/scripts/ci"
                scripts.mkdir(parents=True)
                for name in ("run_unirunner_perf_suite.sh", "unirunner_perf_matrix.py"):
                    shutil.copyfile(CI / name, scripts / name)
                definitions = root / ".github/configs"
                definitions.mkdir()
                shutil.copyfile(ROOT / ".github/configs/unirunner_perf_cases.yml", definitions / "unirunner_perf_cases.yml")
                (scripts / "timeouts.sh").write_text('''nproc() { echo 2; }
flagcx_ci_start_budget() { :; }
flagcx_ci_run() { printf '%s\\n' "$*" >> "$BUILD_LOG"; }
''')
                environment = root / "platform.sh"
                environment.write_text('''FLAGCX_CI_PROJECT_MAKE_ARGS=(USE_TEST=1)
FLAGCX_CI_TEST_MAKE_ARGS=(USE_TEST=1)
MPI_HOME=/fake/mpi
flagcx_ci_configure_suite() { echo "configure:$1" >> "$BUILD_LOG"; }
flagcx_ci_prepare() { echo "prepare:$1" >> "$BUILD_LOG"; }
flagcx_ci_validate_rdma() { echo "rdma:$1" >> "$BUILD_LOG"; }
''')
                (scripts / "run_unirunner_perf.py").write_text('''import json,os,sys
from pathlib import Path
config=json.loads(os.environ['FLAGCX_CI_UNIRUNNER_CONFIG'])
assert os.environ[config['visible_env']]==','.join(map(str,config['devices']))
assert os.environ['FLAGCX_CI_WORKLOAD']=='unirunner-perf'
assert os.environ['NP']=='8'
Path(os.environ['REACHED']).write_text(json.dumps(sys.argv))
''')
                tools = root / "bin"
                tools.mkdir()
                (tools / "ldd").write_text('#!/bin/sh\nexit 0\n')
                (tools / "ldd").chmod(0o755)
                result = subprocess.run(["bash", str(scripts / "run_unirunner_perf_suite.sh")],
                                        env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}",
                                             "GITHUB_WORKSPACE": str(root), "FLAGCX_CI_PLATFORM": platform,
                                             "FLAGCX_CI_SET_ENV": "platform.sh", "FLAGCX_CI_LOG_DIR": str(root / "logs"),
                                             "FLAGCX_CI_UNIRUNNER_CONFIG": json.dumps(self.config(platform)),
                                             "FLAGCX_CI_UNIRUNNER_PROFILE": "smoke", "FLAGCX_CI_UNIRUNNER_TOPOLOGY": "simulated-2x4",
                                             "BUILD_LOG": str(root / "builds"), "REACHED": str(root / "reached")},
                                        capture_output=True, text=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                builds = (root / "builds").read_text()
                self.assertIn("configure:unirunner-perf", builds)
                self.assertIn("rdma:unirunner-perf", builds)
                self.assertIn("unshare --uts", builds)
                self.assertIn("COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1", builds)
                self.assertIn("perf_allreduce", builds)
                self.assertIn("perf_allgather", builds)
                self.assertIn("perf_net_pair", builds)
                self.assertEqual('perf_native_graph' in builds, platform == 'hygon')
                self.assertTrue((root / "reached").exists())

    def test_musa_old_and_new_device_counts(self):
        for workload, devices, success in (("perf", "0,1,2,3", True),
                                           ("perf", "0,1,2,3,4,5,6,7", False),
                                           ("unirunner-perf", "0,1,2,3,4,5,6,7", True),
                                           ("unirunner-perf", "0,1,2,3", False)):
            result = subprocess.run(["bash", "-eu", "-c", 'source "$1"; printf "%s" "$MUSA_VISIBLE_DEVICES"', "bash",
                                     str(ROOT / ".github/scripts/set_env/mthreads.sh")],
                                    env={**os.environ, "FLAGCX_CI_WORKLOAD": workload, "FLAGCX_CI_MUSA_DEVICES": devices},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode == 0, success, result.stderr)
            if success:
                self.assertEqual(result.stdout, devices)

    @unittest.skipUnless(shutil.which("ruby"), "Ruby required")
    def test_workflow_matrix_filters_and_topologies(self):
        def prepare(selection, topology):
            return subprocess.run(["ruby", str(CI / "prepare_unirunner_perf.rb"), selection, topology], cwd=ROOT, text=True, capture_output=True)
        value = prepare('["cuda","metax","ascend"]', "both")
        self.assertEqual(value.returncode, 0, value.stderr)
        self.assertEqual(len(json.loads(json.loads(value.stdout)["matrix"])["include"]), 4)
        self.assertEqual(json.loads(prepare('["ascend"]', "both").stdout)["has_platforms"], "false")
        for platform in ('ppu', 'hygon', 'mthreads'):
            value = prepare(json.dumps([platform]), "both")
            self.assertEqual(value.returncode, 0, value.stderr)
            rows = json.loads(json.loads(value.stdout)["matrix"])["include"]
            self.assertEqual([(row["platform"], row["topology"]) for row in rows],
                             [(platform, "intra"), (platform, "simulated-2x4")])
            self.assertIs(json.loads(rows[0]["config"])["info_diagnostics"], True)
            if platform == 'ppu':
                self.assertEqual(json.loads(rows[0]["config"])["devices"], [2, 6, 15, 11, 3, 7, 14, 10])
            self.assertEqual(json.loads(prepare(json.dumps([platform]), "intra").stdout)["has_platforms"], "true")
        self.assertNotEqual(prepare("unknown", "both").returncode, 0)


class HardwareWorkflowPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflows = []
        for filename, workload, complete in (("test.yml", "perf", "perf_complete"),
                                             ("torch-api-test.yml", "torch-api", "torch_api_complete")):
            jobs = yaml.safe_load((ROOT / ".github/workflows" / filename).read_text())["jobs"]
            policy = next(step for step in jobs["load-hardware-container-configs"]["steps"]
                          if step.get("id") == "policy")
            cls.workflows.append((filename, workload, policy, jobs[complete]))

    def run_script(self, script, env):
        return subprocess.run(["bash", "-euo", "pipefail", "-c", script], cwd=ROOT,
                              env={**os.environ, **env}, capture_output=True, text=True)

    def run_completion(self, complete, requested, actual, *, config="success", outcomes=None):
        env = {name: "skipped" for name in complete["env"] if name.endswith("_RESULT")}
        env.update(REQUESTED_PLATFORMS=json.dumps(requested), FILTERED_PLATFORMS=actual,
                   PLATFORMS=actual or "[]", CONFIG_RESULT=config)
        env.update(outcomes or {})
        result = None
        for step in complete["steps"]:
            if "run" in step:
                result = self.run_script(step["run"], env)
                if result.returncode:
                    break
        return result

    def test_policy_input_comes_from_caller_and_completion_checks_raw_output(self):
        for filename, workload, policy, complete in self.workflows:
            with self.subTest(workflow=filename):
                self.assertEqual(policy["env"]["REQUESTED_PLATFORMS"], "${{ inputs.platforms }}")
                gate = next(s for s in complete["steps"] if s.get("name") == "Validate configuration and workload policy")
                self.assertEqual(gate["env"]["REQUESTED_PLATFORMS"], "${{ inputs.platforms }}")
                self.assertEqual(gate["env"]["FILTERED_PLATFORMS"],
                                 "${{ needs.load-hardware-container-configs.outputs.platforms }}")
                self.assertIn(f"hardware_policy.py verify {workload} ", gate["run"])

    def test_filter_preserves_legacy_platforms_and_allows_intentional_empty_selection(self):
        all_platforms = list(yaml.safe_load((ROOT / ".github/configs/platforms.yml").read_text())["platforms"])
        cases = [(["cuda", "metax"], []), (["ascend"], ["ascend"]),
                 (["cuda", "ascend"], ["ascend"]),
                 (["iluvatar", "kunlunxin"], ["iluvatar", "kunlunxin"]), ([], []),
                 (all_platforms, ["iluvatar", "kunlunxin", "ascend", "enflame"])]
        outcomes = {"ASCEND_RESULT": "success", "ILUVATAR_RESULT": "success", "KUNLUNXIN_RESULT": "success"}
        for filename, _, policy, complete in self.workflows:
            for requested, expected in cases:
                with self.subTest(workflow=filename, requested=requested), tempfile.TemporaryDirectory() as tmp:
                    output = Path(tmp) / "github-output"
                    result = self.run_script(policy["run"], {"REQUESTED_PLATFORMS": json.dumps(requested),
                                                             "GITHUB_OUTPUT": str(output)})
                    self.assertEqual(result.returncode, 0, result.stderr)
                    actual = dict(line.split("=", 1) for line in output.read_text().splitlines())["platforms"]
                    self.assertEqual(json.loads(actual), expected)
                    checked = self.run_completion(complete, requested, actual, outcomes=outcomes)
                    self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            # Empty caller input skips the loader, yielding a missing output.
            checked = self.run_completion(complete, [], "", config="skipped")
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)

    def test_completion_rejects_missing_extra_invalid_platforms_and_loader_failure(self):
        cases = [(["cuda", "ascend"], "[]"), (["ascend"], '["ascend","iluvatar"]'),
                 (["cuda", "metax"], '["cuda"]'), (["ascend"], ""),
                 (["ascend"], "not-json"), (["ascend"], "null"), (["ascend"], "[1]")]
        for filename, _, _, complete in self.workflows:
            for requested, actual in cases:
                with self.subTest(workflow=filename, requested=requested, actual=actual):
                    checked = self.run_completion(complete, requested, actual,
                                                  outcomes={"ASCEND_RESULT": "success", "ILUVATAR_RESULT": "success"})
                    self.assertNotEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            for status in ("skipped", "failure", "cancelled"):
                checked = self.run_completion(complete, ["ascend"], '["ascend"]', config=status,
                                              outcomes={"ASCEND_RESULT": "success"})
                self.assertNotEqual(checked.returncode, 0)
            checked = self.run_completion(complete, [], "", config="failure")
            self.assertNotEqual(checked.returncode, 0)

    def test_completion_requires_each_selected_legacy_job_to_succeed(self):
        for filename, _, _, complete in self.workflows:
            for platform in ("ascend", "iluvatar", "kunlunxin"):
                for status in ("skipped", "failure", "cancelled"):
                    with self.subTest(workflow=filename, platform=platform, status=status):
                        checked = self.run_completion(complete, ["cuda", platform], json.dumps([platform]),
                                                      outcomes={platform.upper() + "_RESULT": status})
                        self.assertNotEqual(checked.returncode, 0, checked.stdout + checked.stderr)


if __name__ == "__main__":
    unittest.main()
