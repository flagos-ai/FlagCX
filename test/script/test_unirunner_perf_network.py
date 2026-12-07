"""Hardware-free verification of runtime GPU/NIC binding and MPI bootstrap."""
from copy import deepcopy
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / '.github/scripts/ci'
sys.path.insert(0, str(CI))
from unirunner_perf_network import resolve_bindings, prepare_network_config
from unirunner_perf_matrix import make_manifest, command_for, launch_environment
from run_unirunner_perf import bootstrap_network, verify_native_network


def fixture(root, config):
    sysroot = root / 'sys'
    inventory = {'devices': []}
    names = ['mlx5_0', 'mlx5_1']
    if config['network_binding'].get('hca_prefix') == 'shca': names = ['shca_0', 'shca_2']
    if config['visible_env'] == 'MACA_VISIBLE_DEVICES': names = ['bnxt_roce0', 'bnxt_roce1']
    if config['environment'].get('FLAGCX_CI_EXPECT_NET_ADAPTOR') == 'BAREX': names = ['vsolar_0', 'vsolar_1']
    for node in range(2):
        branch = sysroot / 'devices/pci0000:00' / f'0000:0{node+1}:00.0'
        branch.mkdir(parents=True)
        hca_device = branch / f'0000:1{node}:00.0'
        hca_device.mkdir()
        hca = sysroot / 'class/infiniband' / names[node]
        (hca / 'ports/1/counters').mkdir(parents=True)
        (hca / 'device').symlink_to(hca_device)
        (hca / 'ports/1/state').write_text('4: ACTIVE')
        (hca / 'ports/1/link_layer').write_text('Ethernet')
        for direction in ('xmit', 'rcv'):
            (hca / f'ports/1/counters/port_{direction}_data').write_text('100')
        for index in range(4):
            ordinal = node * 4 + index
            pci = f'0000:{ordinal+32:02x}:00.0'
            gpu = branch / pci
            gpu.mkdir()
            link = sysroot / 'bus/pci/devices' / pci
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(gpu)
            inventory['devices'].append(dict(ordinal=ordinal, pci=pci))
    if config['network_binding'].get('node_hcas'):
        for node, name in enumerate(('shca_1', 'shca_3')):
            device = sysroot / 'devices/pci0000:00' / f'0000:0{node+1}:00.0' / f'0000:7{node}:00.0'
            device.mkdir()
            hca = sysroot / 'class/infiniband' / name
            (hca / 'ports/1/counters').mkdir(parents=True)
            (hca / 'device').symlink_to(device)
            (hca / 'ports/1/state').write_text('4: ACTIVE')
            (hca / 'ports/1/link_layer').write_text('InfiniBand')
        names = ['shca_0', 'shca_1', 'shca_2', 'shca_3']
    if names[0] == 'vsolar_0':
        for index in (2, 3):
            device = sysroot / 'devices' / f'0000:{index+64:02x}:00.0'
            device.mkdir()
            hca = sysroot / 'class/infiniband' / f'vsolar_{index}'
            (hca / 'ports/1/counters').mkdir(parents=True)
            (hca / 'device').symlink_to(device)
            (hca / 'ports/1/state').write_text('4: ACTIVE')
            (hca / 'ports/1/link_layer').write_text('InfiniBand')
            names.append(f'vsolar_{index}')
    return sysroot, inventory, names


class UniRunnerPerfNetworkTest(unittest.TestCase):
    def config(self, platform='cuda'):
        return yaml.safe_load((ROOT / f'.github/configs/{platform}.yml').read_text())['unirunner_perf']

    def test_each_platform_uses_configured_nic_visibility(self):
        for platform in ('cuda', 'hygon', 'metax', 'mthreads', 'ppu'):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as tmp:
                config = self.config(platform)
                sysroot, inventory, names = fixture(Path(tmp), config)
                resolved = resolve_bindings(config, inventory, sysroot)
                nodes = resolved['resolved_network_binding']['nodes']
                automatic = config['network_binding']['strategy'] == 'topology'
                if automatic:
                    for index, entry in enumerate(nodes):
                        pool = config['network_binding'].get('node_hcas', [names, names])[index]
                        self.assertEqual(entry['hcas'], [dict(hca=n, port=1) for n in pool])
                        self.assertNotIn('hca', entry)
                else:
                    self.assertEqual([n['hca'] for n in nodes], names)
                self.assertEqual([n['devices'] for n in nodes], [config['devices'][:4], config['devices'][4:]])
                plan = make_manifest(platform, resolved, 'smoke', 'simulated-2x4')
                for run in plan['runs']:
                    self.assertEqual(run['network_binding'], nodes)
                    command = command_for(run, plan, Path(tmp))
                    contexts = [command[:command.index(':')], command[command.index(':')+1:]]
                    profile = config.get('topology_profiles', {}).get('simulated-2x4', {}).get(run.get('device_profile'), {})
                    configured_pool = profile.get('node_hcas', config['network_binding'].get('node_hcas'))
                    for index, context in enumerate(contexts):
                        for prefix in ('FLAGCX', 'NCCL', 'MCCL', 'PCCL'):
                            pool = configured_pool
                            setting = '=' + ','.join(pool[index]) if pool else config['network_binding']['hca_prefix'] if automatic else f'={names[index]}:1'
                            self.assertIn(f'{prefix}_IB_HCA={setting}', context)
                        probe_names = configured_pool[index] if configured_pool else names
                        self.assertIn('FLAGCX_PERF_PROBE_HCAS==' + ','.join(n + ':1' for n in probe_names), context)
                        if platform == 'ppu':
                            self.assertIn('ACCL_USE_NICS=' + ','.join(probe_names), context)
                            devices = ','.join(map(str, run['devices'][index*4:index*4+4]))
                            self.assertIn(f'CUDA_VISIBLE_DEVICES={devices}', context)
                    dirty = {'OMPI_MCA_btl': '^openib', 'ACCL_USE_NICS': 'stale',
                             **{p + '_IB_HCA': '=stale0' for p in ('FLAGCX', 'NCCL', 'MCCL', 'PCCL')}}
                    env = launch_environment(run, plan, dirty)
                    self.assertNotIn('ACCL_USE_NICS', env)
                    self.assertFalse(any(k.endswith('_IB_HCA') for k in env))
                    if platform == 'metax':
                        self.assertEqual(env['OMPI_MCA_btl'], 'self,tcp')
                        self.assertEqual(env['OMPI_MCA_pml'], 'ob1')
                        self.assertEqual(command.count('OMPI_MCA_btl=self,tcp'), 2)
                    else:
                        self.assertEqual(env['OMPI_MCA_btl'], '^openib')
                intra = make_manifest(platform, resolved, 'smoke', 'intra')
                self.assertNotIn('network_binding', intra['runs'][0])
                self.assertNotIn('OMPI_MCA_btl=self,tcp', command_for(intra['runs'][0], intra, Path(tmp)))
                if platform == 'ppu':
                    self.assertIn('ACCL_USE_NICS=' + ','.join(names), command_for(intra['runs'][0], intra, Path(tmp)))

    def test_disabled_intra_stops_before_hardware_access(self):
        import run_unirunner_perf as executor
        for platform in ('ppu', 'hygon', 'mthreads'):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as tmp:
                config = self.config(platform)
                # Explicitly excluded configurations still fail before any
                # hardware access, independently of the enabled defaults.
                for case in config['perf_cases'].values():
                    case['intra'] = dict(status='unsupported', reason='test-only disabled intra')
                argv = ['run_unirunner_perf.py', '--platform', platform, '--topology', 'intra',
                        '--output', tmp]
                with patch.object(sys, 'argv', argv), patch.dict(os.environ, FLAGCX_CI_UNIRUNNER_CONFIG=json.dumps(config)), \
                     patch('unirunner_perf_network.prepare_network_config') as discover, \
                     patch.object(executor, 'execute') as execute:
                    with self.assertRaises(ValueError):
                        executor.main()
                    discover.assert_not_called()
                    execute.assert_not_called()

    def test_topology_pool_can_be_shared_and_does_not_pin_nics(self):
        for platform, prefix in (('ppu', 'vsolar'), ('mthreads', 'mlx5'),
                                 ('metax', 'bnxt_roce')):
            with self.subTest(platform=platform), tempfile.TemporaryDirectory() as tmp:
                config = self.config(platform)
                self.assertEqual(config['network_binding']['hca_prefix'], prefix)
                sysroot, inventory, names = fixture(Path(tmp), config)
                # Unlike the legacy pair policy, topology selection permits
                # both logical nodes to see even a single available HCA.
                for name in names[1:]:
                    (sysroot / f'class/infiniband/{name}/ports/1/state').write_text('1: DOWN')
                resolved = resolve_bindings(config, inventory, sysroot)
                nodes = resolved['resolved_network_binding']['nodes']
                self.assertEqual(nodes[0]['hcas'], [dict(hca=names[0], port=1)])
                self.assertEqual(nodes[0]['hcas'], nodes[1]['hcas'])
                plan = make_manifest(platform, resolved, 'smoke', 'simulated-2x4')
                command = command_for(plan['runs'][0], plan, Path(tmp))
                self.assertEqual(command.count(f'FLAGCX_IB_HCA={prefix}'), 2)
                self.assertFalse(any(a.startswith('FLAGCX_IB_HCA==') for a in command))
                (sysroot / f'class/infiniband/{names[0]}/ports/1/state').write_text('1: DOWN')
                with self.assertRaisesRegex(ValueError, 'active matching HCA'):
                    resolve_bindings(config, inventory, sysroot)

    def test_missing_pci_inactive_or_shared_nic_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.config()
            sysroot, inventory, names = fixture(Path(tmp), config)
            duplicate = deepcopy(inventory)
            duplicate['devices'][7]['pci'] = duplicate['devices'][0]['pci']
            with self.assertRaisesRegex(ValueError, 'distinct SDK'):
                resolve_bindings(config, duplicate, sysroot)
            (sysroot / f'class/infiniband/{names[1]}/ports/1/state').write_text('1: DOWN')
            with self.assertRaisesRegex(ValueError, 'two distinct active'):
                resolve_bindings(config, inventory, sysroot)
            (sysroot / f'class/infiniband/{names[1]}/ports/1/state').write_text('4: ACTIVE')
            (sysroot / 'bus/pci/devices' / inventory['devices'][0]['pci']).unlink()
            with self.assertRaisesRegex(ValueError, 'PCI topology is unavailable'):
                resolve_bindings(config, inventory, sysroot)

    def test_missing_counter_capability_is_recorded_not_faked(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.config('ppu')
            sysroot, inventory, names = fixture(Path(tmp), config)
            for name in names:
                for counter in (sysroot / f'class/infiniband/{name}/ports/1/counters').iterdir():
                    counter.unlink()
            resolved = resolve_bindings(config, inventory, sysroot)
            for candidate in resolved['resolved_network_binding']['candidates']:
                self.assertTrue(all(not c['readable'] and 'reason' in c for c in candidate['counters']))

    def test_shared_pool_measurements_survive_offline_recheck(self):
        spec = importlib.util.spec_from_file_location('shared_pool_contract', ROOT / 'test/script/test_unirunner_perf_ci.py')
        contract = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(contract)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            config = self.config('mthreads')
            config.pop('topology_profiles', None)  # Legacy binding contract.
            sysroot, inventory, names = fixture(Path(tmp), config)
            plan = make_manifest('mthreads', resolve_bindings(config, inventory, sysroot), 'smoke', 'simulated-2x4')
            by_id = {run['case_id']: run for run in plan['runs']}
            output = Path(tmp) / 'output'
            def invoke(command, **kwargs):
                run = by_id[Path(kwargs['stdout'].name).parent.name]
                text = contract.measurement_log(run)
                for rank in range(8):
                    text = text.replace(f'pci=0000:{rank:02x}:00.0', 'pci=' + inventory['devices'][rank]['pci'])
                if run['runner'] == 'homo':
                    prefix, raw = text.split('FLAGCX_PERF_RESULT ')
                    value = json.loads(raw)
                    counter = value['native_probe']['counters'][0]
                    value['native_probe']['counters'] = [dict(counter, path=f'/sys/class/infiniband/{name}/ports/1/counters/port_xmit_data') for name in names]
                    text = prefix + 'FLAGCX_PERF_RESULT ' + json.dumps(value) + '\n'
                kwargs['stdout'].write(text)
                return subprocess.CompletedProcess(command, 0)
            self.assertEqual(contract.executor.execute(plan, output, invoke), 0)
            result = subprocess.run([sys.executable, '-B', str(CI / 'check_unirunner_perf_results.py'),
                                     '--manifest', str(output / 'manifest.json'),
                                     '--results', str(output / 'results.jsonl'), '--output', str(output / 'offline')],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual((output / 'comparison.csv').read_bytes(), (output / 'offline/comparison.csv').read_bytes())
            for entries in ([], 'mlx5', [{'hca': 'mlx5_0', 'port': True}],
                            [{'hca': 'mlx5_0', 'port': 1}] * 2):
                with self.assertRaises(ValueError):
                    contract.checker.node_ports(dict(hcas=entries))

    def test_inventory_command_is_bounded_and_saves_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'output'
            config = self.config()
            sysroot, inventory, _ = fixture(Path(tmp), config)
            def invoke(command, **kwargs):
                self.assertEqual(kwargs['timeout'], 60)
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '0,1,2,3,4,5,6,7')
                self.assertEqual(kwargs['env']['FLAGCX_DEBUG'], 'NONE')
                return subprocess.CompletedProcess(command, 0, 'FLAGCX_PERF_DEVICES ' + json.dumps(inventory) + '\n', '')
            prepare_network_config(config, output, ROOT, {}, invoke=invoke, sys_root=sysroot)
            self.assertTrue((output / 'network-binding.json').is_file())
            inventory['devices'].pop()
            with self.assertRaises(ValueError):
                prepare_network_config(config, output, ROOT, {}, invoke=invoke, sys_root=sysroot)
            self.assertIn('eight distinct', (output / 'network-binding-error.json').read_text())

    def test_mpi_bootstrap_fails_before_collective_or_accepts_correct_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.config('metax')
            sysroot, inventory, _ = fixture(Path(tmp), config)
            plan = make_manifest('metax', resolve_bindings(config, inventory, sysroot), 'full', 'simulated-2x4')
            def invoke(command, **kwargs):
                self.assertEqual(kwargs['env']['FLAGCX_CI_MPI_TIMEOUT'], '60s')
                self.assertEqual(kwargs['env']['OMPI_MCA_btl'], 'self,tcp')
                self.assertEqual(command.count('--mpi'), 2)
                self.assertEqual(command.count('FLAGCX_DEBUG=NONE'), 2)
                self.assertNotIn('FLAGCX_DEBUG_SUBSYS=ALL', command)
                for rank in range(8):
                    kwargs['stdout'].write('FLAGCX_PERF_BOOTSTRAP ' + json.dumps(dict(rank=rank,ranks=8,hostname=f'flagcx-perf-node{rank//4}')) + '\n')
                return subprocess.CompletedProcess(command, 0)
            bootstrap_network(plan, Path(tmp), invoke)
            def timeout(command, **kwargs):
                return subprocess.CompletedProcess(command, 124)
            with self.assertRaisesRegex(ValueError, 'bootstrap failed before benchmarking'):
                bootstrap_network(plan, Path(tmp), timeout)
            def empty(command, **kwargs):
                return subprocess.CompletedProcess(command, 0)
            with self.assertRaisesRegex(ValueError, 'two-host mapping'):
                bootstrap_network(plan, Path(tmp), empty)

    def test_native_preflight_checks_both_operations_and_stops_on_failure(self):
        spec = importlib.util.spec_from_file_location('perf_contract', ROOT / 'test/script/test_unirunner_perf_ci.py')
        contract = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(contract)
        with tempfile.TemporaryDirectory() as tmp:
            config = self.config()
            config['info_diagnostics'] = True
            sysroot, inventory, names = fixture(Path(tmp), config)
            plan = make_manifest('cuda', resolve_bindings(config, inventory, sysroot), 'full', 'simulated-2x4')
            calls = []
            mode = 'verified'
            def invoke(command, **kwargs):
                operation = 'allreduce' if any(str(arg).endswith('/perf_allreduce') for arg in command) else 'allgather'
                calls.append(operation)
                self.assertEqual(command.count('FLAGCX_DEBUG=INFO'), 2)
                self.assertEqual(command.count('MCCL_DEBUG=INFO'), 2)
                self.assertEqual(kwargs['env']['FLAGCX_CI_MPI_TIMEOUT'], '2m')
                run = next(r for r in plan['runs'] if r['runner']=='homo' and r['collective']==operation)
                text = contract.measurement_log(run)
                for rank in range(8):
                    text = text.replace(f'pci=0000:{rank:02x}:00.0', 'pci=' + inventory['devices'][rank]['pci'])
                prefix, raw = text.split('FLAGCX_PERF_RESULT ')
                value = json.loads(raw)
                counter = value['native_probe']['counters'][0]
                value['native_probe']['counters'] = [dict(counter, path=f'/sys/class/infiniband/{name}/ports/1/counters/port_xmit_data') for name in names]
                if mode != 'verified':
                    value['native_probe'].update(status='UNAVAILABLE', readable=False,
                                                 reason='No readable native port data counters', counters=[])
                if mode == 'bad_correctness':
                    value['verified'] = False
                kwargs['stdout'].write('FLAGCX INFO topology\nMCCL INFO native NIC selection\n' + prefix + 'FLAGCX_PERF_RESULT ' + json.dumps(value) + '\n')
                return subprocess.CompletedProcess(command, 0)
            verify_native_network(plan, Path(tmp), invoke)
            self.assertEqual(calls, ['allreduce','allgather'])
            self.assertTrue((Path(tmp)/'network-preflight-allgather.json').is_file())
            mode = 'unavailable'
            calls.clear()
            verify_native_network(plan, Path(tmp), invoke)
            self.assertEqual(calls, ['allreduce','allgather'])
            for operation in calls:
                preflight = json.loads((Path(tmp)/f'network-preflight-{operation}.json').read_text())
                self.assertEqual(preflight['status'], 'PASS')
                self.assertEqual(preflight['measurement']['network_diagnostic']['status'], 'UNAVAILABLE')
            mode = 'bad_correctness'
            calls.clear()
            with self.assertRaisesRegex(ValueError, 'correctness agreement'):
                verify_native_network(plan, Path(tmp), invoke)
            self.assertEqual(calls, ['allreduce'])
            calls.clear()
            def timeout(command, **kwargs):
                calls.append(command)
                return subprocess.CompletedProcess(command, 124)
            with self.assertRaisesRegex(ValueError, 'Bound network preflight failed'):
                verify_native_network(plan, Path(tmp), timeout)
            self.assertEqual(len(calls), 1)
            self.assertEqual(json.loads((Path(tmp)/'network-preflight-failure.json').read_text())['status'], 'FAIL')

    def test_checker_matches_gpu_and_both_bound_counter_ports(self):
        spec = importlib.util.spec_from_file_location('perf_contract', ROOT / 'test/script/test_unirunner_perf_ci.py')
        contract = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(contract)
        with tempfile.TemporaryDirectory() as tmp:
            config = self.config()
            sysroot, inventory, names = fixture(Path(tmp), config)
            plan = make_manifest('cuda', resolve_bindings(config, inventory, sysroot), 'smoke', 'simulated-2x4')
            run = plan['runs'][0]
            text = contract.measurement_log(run)
            for rank in range(8):
                text = text.replace(f'pci=0000:{rank:02x}:00.0', 'pci=' + inventory['devices'][rank]['pci'])
            def patch(text, modify):
                prefix, raw = text.split('FLAGCX_PERF_RESULT ')
                value = json.loads(raw)
                modify(value)
                return prefix + 'FLAGCX_PERF_RESULT ' + json.dumps(value) + '\n'
            def both(value):
                counter = value['native_probe']['counters'][0]
                value['native_probe']['counters'] = [dict(counter, path=f'/sys/class/infiniband/{name}/ports/1/counters/port_{direction}_data')
                                                     for name in names for direction in ('xmit', 'rcv')]
            text = patch(text, both)
            contract.checker.validate_measurement(run, text)
            diagnostic = contract.checker.validate_measurement(run, patch(text, lambda value: value['native_probe'].update(counters=value['native_probe']['counters'][:2])))['network_diagnostic']
            self.assertEqual(diagnostic['status'], 'NOT_VERIFIED')
            self.assertIn('configured HCA port pool', diagnostic['reason'])
            with self.assertRaisesRegex(ValueError, 'GPU identities'):
                contract.checker.validate_measurement(run, text.replace('pci=0000:20:00.0','pci=0000:ff:00.0'))


if __name__ == '__main__':
    unittest.main()
