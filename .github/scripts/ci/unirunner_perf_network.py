#!/usr/bin/env python3
"""Inventory GPU/NIC topology and resolve the configured NIC visibility policy."""

from copy import deepcopy
import json
from pathlib import Path
import re
import subprocess


def pci_distance(left, right):
    a, b = Path(left).parts, Path(right).parts
    common = 0
    for x, y in zip(a, b):
        if x != y:
            break
        common += 1
    return len(a) + len(b) - 2 * common


def resolve_bindings(config, inventory, sys_root=Path('/sys')):
    config = deepcopy(config)
    policy = config['network_binding']
    devices = inventory.get('devices', [])
    if (len(devices) != 8 or [d.get('ordinal') for d in devices] != list(range(8))
            or len({d.get('pci', '').lower() for d in devices}) != 8):
        raise ValueError('Network binding requires eight distinct SDK GPU PCI identities')
    gpu_paths = []
    for device in devices:
        pci = device.get('pci', '').lower()
        if not re.fullmatch(r'[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]', pci):
            raise ValueError(f'Invalid GPU PCI identity: {pci}')
        path = sys_root / 'bus/pci/devices' / pci
        if not path.is_dir():
            raise ValueError(f'GPU PCI topology is unavailable: {path}')
        gpu_paths.append(path.resolve())
    candidates = []
    for hca in sorted((sys_root / 'class/infiniband').glob('*')):
        matches = (hca.name.startswith(policy['hca_prefix']) if policy['strategy'] == 'topology'
                   else re.fullmatch(policy['hca_pattern'], hca.name))
        if not matches or not (hca / 'device').is_dir():
            continue
        for port in sorted((hca / 'ports').glob('*')):
            try:
                active = (port / 'state').read_text().strip().startswith('4:')
                layer = (port / 'link_layer').read_text().strip().lower()
            except OSError:
                continue
            if not active or layer not in {'ethernet', 'infiniband'} or not port.name.isdigit():
                continue
            pci_path = (hca / 'device').resolve()
            # Do not infer locality from a virtual device without a PCI ancestor.
            if not any(re.fullmatch(r'[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]', p)
                       for p in pci_path.parts):
                continue
            counters = []
            for direction in ('xmit', 'rcv'):
                counter = port / 'counters' / f'port_{direction}_data'
                try:
                    value = int(counter.read_text().strip())
                    counters.append(dict(path=str(counter), readable=value >= 0, unit_bytes=4))
                except (OSError, ValueError) as error:
                    counters.append(dict(path=str(counter), readable=False, reason=str(error), unit_bytes=4))
            available = []
            for directory in ('counters', 'hw_counters'):
                for path in sorted((port / directory).glob('*')):
                    if path.is_file():
                        available.append(str(path))
            candidates.append(dict(hca=hca.name, port=int(port.name), pci_path=str(pci_path),
                                   available_counter_files=available,
                                   costs=[sum(pci_distance(p, pci_path) for p in gpu_paths[n:n+4]) for n in (0, 4)],
                                   counters=counters))
    if policy['strategy'] == 'topology':
        if not candidates:
            raise ValueError('Topology selection requires an active matching HCA with PCI topology')
        # FlagCX/native picks within the shared family or configured node pool;
        # this inventory must not claim a particular rank's actual NIC choice.
        ports = [dict(hca=c['hca'], port=c['port']) for c in candidates]
        nodes = []
        for node in range(2):
            pool = policy.get('node_hcas', [None, None])[node]
            selected = [p for p in ports if pool is None or p['hca'] in pool]
            if pool is not None and {p['hca'] for p in selected} != set(pool):
                raise ValueError(f'Node {node} HCA pool has missing/inactive devices: {pool}')
            nodes.append(dict(node=node, devices=config['devices'][node*4:node*4+4],
                              gpu_pcis=[d['pci'].lower() for d in devices[node*4:node*4+4]],
                              hcas=deepcopy(selected)))
        config['resolved_network_binding'] = dict(
            strategy='topology', hca_prefix=policy['hca_prefix'], nodes=nodes, candidates=candidates)
        return config
    if policy['strategy'] == 'explicit':
        selected = []
        for node in config['node_environment']:
            spec = node['FLAGCX_IB_HCA'].removeprefix('=')
            name, _, port = spec.partition(':')
            matches = [c for c in candidates if c['hca'] == name and (not port or c['port'] == int(port))]
            if not matches:
                raise ValueError(f'Configured node HCA has no active usable port: {spec}')
            selected.append(matches[0])
    else:
        pairs = [(a['costs'][0] + b['costs'][1], a['hca'], a['port'], b['hca'], b['port'], a, b)
                 for a in candidates for b in candidates if a['hca'] != b['hca']]
        if not pairs:
            raise ValueError('Simulated nodes require two distinct active HCA devices with PCI topology')
        pair = min(pairs, key=lambda p: p[:5])
        selected = pair[-2:]
    if selected[0]['hca'] == selected[1]['hca']:
        raise ValueError('The two simulated nodes must bind distinct HCA devices')
    nodes = []
    for node, hca in enumerate(selected):
        entry = dict(node=node, devices=config['devices'][node*4:node*4+4],
                     gpu_pcis=[d['pci'].lower() for d in devices[node*4:node*4+4]],
                     **hca)
        nodes.append(entry)
    config['resolved_network_binding'] = dict(strategy=policy['strategy'], nodes=nodes, candidates=candidates)
    return config


def prepare_network_config(config, output, root, environ, invoke=subprocess.run, sys_root=Path("/sys")):
    """Query SDK ordinals without MPI/collectives, then resolve the host mapping."""
    output.mkdir(parents=True, exist_ok=True)
    env = dict(environ)
    env[config['visible_env']] = ','.join(map(str, config['devices']))
    env['FLAGCX_DEBUG'] = 'NONE'
    for prefix in ('NCCL', 'MCCL', 'PCCL'):
        env[prefix + '_DEBUG'] = 'WARN'
    try:
        result = invoke([str(root / 'test/perf/host_api/build/bin/perf_topology')],
                        env=env, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as error:
        text = error.stdout or ''
        if isinstance(text, bytes):
            text = text.decode(errors='replace')
        (output / 'gpu-inventory.log').write_text(text + '\nSDK topology discovery timed out after 60 seconds\n')
        raise ValueError('SDK topology discovery timed out; see gpu-inventory.log') from error
    (output / 'gpu-inventory.log').write_text(result.stdout + result.stderr)
    if result.returncode:
        raise ValueError(f'SDK GPU topology discovery failed: exit {result.returncode}')
    records = re.findall(r'^FLAGCX_PERF_DEVICES (\{[^\n]+\})$', result.stdout, re.M)
    if len(records) != 1:
        raise ValueError('Missing unique SDK GPU topology inventory')
    inventory = json.loads(records[0])
    (output / 'gpu-inventory.json').write_text(json.dumps(inventory, indent=2) + '\n')
    try:
        resolved = resolve_bindings(config, inventory, sys_root)
    except (OSError, ValueError, KeyError) as error:
        (output / 'network-binding-error.json').write_text(json.dumps(dict(status='FAIL', reason=str(error)), indent=2) + '\n')
        raise
    (output / 'network-binding.json').write_text(json.dumps(resolved['resolved_network_binding'], indent=2) + '\n')
    return resolved
