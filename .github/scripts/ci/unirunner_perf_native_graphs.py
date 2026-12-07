"""Export, round-trip and constrain real RCCL graphs before any GPU collective."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET


PHASES = ('export', 'roundtrip', 'verify')


def files(phase):
    return [f'native-graphs/{phase}/node{node}.xml' for node in range(2)]


def canonical(root):
    return root.tag, tuple(sorted(root.attrib.items())), tuple(canonical(c) for c in root)


def parse_graph(path, rails):
    if not path.is_file() or path.stat().st_size > 1 << 20:
        raise ValueError(f'Missing/oversized RCCL graph: {path.name}; SDK export may be unsupported')
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as error:
        raise ValueError(f'Invalid RCCL graph XML: {path.name}') from error
    if root.tag != 'graphs' or root.attrib != {'version': '1'}:
        raise ValueError('Unsupported RCCL graph root/version')
    if any((n.text and n.text.strip()) or (n.tail and n.tail.strip()) for n in root.iter()):
        raise ValueError('Unexpected text in RCCL graph')
    active, seen = {}, {}
    for graph in root:
        if graph.tag != 'graph':
            raise ValueError('Unexpected RCCL graph member')
        try:
            ident = int(graph.attrib['id'])
            pattern = int(graph.attrib['pattern'])
            count = int(graph.attrib['nchannels'])
        except (KeyError, ValueError) as error:
            raise ValueError('Invalid RCCL graph ID/pattern/channel count') from error
        if count < 0 or count > 256 or count != len(graph):
            raise ValueError('Inconsistent graph channel count')
        # Some vendor SDKs share an ID between inactive CollNet variants.
        # Only distinct patterns with no channels may share it; active IDs
        # remain unique and cannot alias inactive entries in either order.
        if ident in seen and (count > 0 or ident in active or pattern in seen[ident]):
            raise ValueError('Duplicate graph identity or active graph ID')
        seen.setdefault(ident, set()).add(pattern)
        if count == 0:
            continue
        if ident not in (0, 1) or graph.get('crossnic') != '0':
            raise ValueError('Only active ring/tree graphs with crossnic=0 are supported')
        try:
            for attr in ('speedintra', 'speedinter'):
                value = float(graph.attrib[attr])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError('Invalid graph bandwidth')
            if graph.get('pattern') is None or graph.get('samechannels') not in ('0', '1'):
                raise ValueError('Missing graph pattern/channel properties')
        except (KeyError, ValueError) as error:
            raise ValueError('Invalid graph attributes') from error
        used, gpu_set = set(), None
        for channel in graph:
            if channel.tag != 'channel' or channel.attrib or [c.tag for c in channel] != ['net']+['gpu']*4+['net']:
                raise ValueError('Expected four GPU nodes between two NET endpoints')
            values = []
            for child in channel:
                if len(child) or set(child.attrib) != {'dev'} or not re.fullmatch(r'(?:0x)?[0-9a-fA-F]+', child.get('dev', '')):
                    raise ValueError('Invalid graph device node')
                values.append(int(child.get('dev'), 16))
            if values[0] != values[-1] or values[0] not in range(len(rails)):
                raise ValueError('Unsupported NET ID encoding or cross-rail channel')
            current_gpus = set(values[1:-1])
            if len(current_gpus) != 4 or (gpu_set is not None and gpu_set != current_gpus):
                raise ValueError('Graph channels do not cover the same four distinct GPUs')
            gpu_set = current_gpus
            used.add(values[0])
        if used != set(range(len(rails))):
            raise ValueError('Graph does not use every configured native rail')
        active[ident] = graph
    if set(active) != {0, 1}:
        raise ValueError('Both active ring and tree graphs are required')
    return root


def correct_graphs(originals, rails):
    """Mirror node0's channel rail on node1; preserve all other graph content."""
    result = [deepcopy(root) for root in originals]
    active = [{int(g.get('id')): g for g in root if len(g)} for root in result]
    for ident in (0, 1):
        a, b = active[0][ident], active[1][ident]
        for attr in ('pattern', 'crossnic', 'nchannels', 'samechannels'):
            if a.get(attr) is None or a.get(attr) != b.get(attr):
                raise ValueError(f'Incompatible per-node graph {ident}: {attr}')
        # Read the SDK's own NET spelling instead of editing GPU IDs or making
        # assumptions about decimal/hex serialization and PCI/GUID identities.
        names = {int(c[0].get('dev'), 16): c[0].get('dev') for c in b}
        if set(names) != set(range(len(rails[1]))):
            raise ValueError('Incomplete node1 NET ID mapping')
        for left, right in zip(a, b):
            logical = int(left[0].get('dev'), 16)
            if logical >= len(rails[1]):
                raise ValueError('No peer rail for graph endpoint')
            right[0].set('dev', names[logical])
            right[-1].set('dev', names[logical])
    return result


def validate_loaded(text, graphs, expected_pids=None):
    """Require each of the four processes on each node to load both graphs."""
    found = {}
    pattern = re.compile(r'flagcx-perf-node([01]):(\d+):\d+.*?'
                         r'Search (\d+) : (\d+) channels loaded from XML graph')
    for line in text.splitlines():
        m = pattern.search(line)
        if m:
            node, pid, ident, channels = map(int, m.groups())
            key = node, pid, ident
            if key in found and found[key] != channels:
                raise ValueError('Conflicting native graph import receipt')
            found[key] = channels
    for node, root in enumerate(graphs):
        counts = {int(g.get('id')): len(g) for g in root if len(g)}
        if any(value != counts[ident] for (n, _, ident), value in found.items()
               if n == node and ident in counts):
            raise ValueError('Native graph import reported an unexpected channel count')
        previous = None
        for ident, count in counts.items():
            pids = {pid for (n, pid, i), value in found.items()
                    if n == node and i == ident and value == count}
            if len(pids) != 4 or (previous is not None and previous != pids):
                raise ValueError(f'Native graph import not confirmed for all ranks: node{node}/graph{ident}')
            if expected_pids is not None and pids != expected_pids[node]:
                raise ValueError('Graph import receipts differ from probe process identities')
            previous = pids


def validate_init(text, manifest):
    records = []
    for raw in re.findall(r'^FLAGCX_NATIVE_GRAPH_INIT ([^\n]+)$', text, re.M):
        row = json.loads(raw)
        if not isinstance(row, dict) or any(type(row.get(k)) is not int for k in ('rank', 'node', 'pid', 'ranks', 'local_ranks')):
            raise ValueError('Invalid native graph probe identity')
        if (row['rank'] not in range(8) or row['node'] != row['rank']//4
                or row['pid'] <= 0 or row['ranks'] != 8 or row['local_ranks'] != 4
                or row.get('native') is not True or not isinstance(row.get('pci'), str)):
            raise ValueError('Native graph probe did not establish native 4+4')
        node = manifest['config']['resolved_network_binding']['nodes'][row['node']]
        if row['pci'].lower() != node['gpu_pcis'][row['rank'] % 4].lower():
            raise ValueError('Native graph probe used an unexpected physical GPU')
        records.append(row)
    if (len(records) != 8 or {r['rank'] for r in records} != set(range(8))
            or len({r['pid'] for r in records}) != 8):
        raise ValueError('Incomplete native graph initialization agreement')
    if 'FLAGCX_PERF_RESULT ' in text:
        raise ValueError('Graph initialization probe must not run a performance collective')
    return [{r['pid'] for r in records if r['node'] == node} for node in range(2)]


def graph_command(manifest, output):
    from unirunner_perf_matrix import ROOT, command_for
    run = next(r for r in manifest['runs'] if r['runner'] == 'homo' and r['topology'] == 'simulated-2x4')
    command = command_for(dict(run, comm_bytes=65536), manifest, output, diagnostic=True, artifact_root=output)
    split = command.index(':')
    result = []
    for node, context in enumerate([command[:split], command[split+1:]]):
        index = next(i for i, arg in enumerate(context) if arg.endswith('/'+run['binary']))
        context[index:] = [str(ROOT/'test/perf/host_api/build/bin/perf_native_graph')]
        if node:
            result.append(':')
        result.extend(context)
    return run, result


def _validate_phase(manifest, output, phase, inputs=None):
    from check_unirunner_perf_results import artifact_path
    from unirunner_perf_native_rails import channel_report, validate_channels
    rails = manifest['config']['native_rails']
    meta = json.loads(artifact_path(output, f'native-graphs/{phase}/result.json').read_text())
    if (not isinstance(meta, dict) or meta.get('status') != 'PASS'
            or type(meta.get('exit_code')) is not int or meta['exit_code'] != 0):
        raise ValueError(f'Native graph {phase} probe did not complete')
    text = artifact_path(output, f'native-graphs/{phase}/init.log').read_text(errors='replace')
    pids = validate_init(text, manifest)
    graphs = [parse_graph(artifact_path(output, f), rails[node]) for node, f in enumerate(files(phase))]
    identities = channel_report(text, rails)
    other = [e for e in identities['errors'] if not e.startswith('Unreachable native channel')]
    if other:
        raise ValueError('; '.join(other[:4]))
    if inputs is not None:
        validate_loaded(text, inputs, pids)
        if [canonical(g) for g in graphs] != [canonical(g) for g in inputs]:
            raise ValueError(f'Native graph {phase} re-export differs from imported graphs')
    if phase == 'verify':
        report = validate_channels(text, rails)
        for node in range(2):
            used = {end['endpoint']['device'] for row in report['channels']
                    for end in (row['send'], row['receive']) if end['endpoint']['rank']//4 == node}
            if used != set(range(len(rails[node]))):
                raise ValueError('Corrected graph did not exercise both native rails')
    return graphs


def prepare_native_graphs(manifest, output, invoke=subprocess.run):
    from unirunner_perf_matrix import launch_environment
    from unirunner_perf_native_rails import channel_report
    record = dict(schema_version=1, status='FAIL', strategy='mirror_node0_channel_rails')
    directory = output/'native-graphs'
    directory.mkdir()
    phase = 'export'
    try:
        original = corrected = None
        for phase in PHASES:
            stage = directory/phase
            stage.mkdir()
            plan = deepcopy(manifest)
            inputs = None
            if phase == 'roundtrip':
                plan['config']['native_graph_files'] = files('export')
                inputs = original
            elif phase == 'verify':
                corrected = correct_graphs(original, manifest['config']['native_rails'])
                (directory/'corrected').mkdir()
                for graph, name in zip(corrected, files('corrected')):
                    ET.ElementTree(graph).write(output/name, encoding='unicode')
                plan['config']['native_graph_files'] = files('corrected')
                inputs = corrected
            else:
                plan['config'].pop('native_graph_files', None)
            plan['config']['native_graph_dump'] = files(phase)
            run, command = graph_command(plan, output)
            (stage/'command.json').write_text(json.dumps(command, indent=2)+'\n')
            env = launch_environment(run, plan, os.environ)
            env.update(FLAGCX_CI_MPI_TIMEOUT='2m', FLAGCX_CI_MPI_KILL_AFTER='5s',
                       FLAGCX_CI_TEST_MAX_ATTEMPTS='1', FLAGCX_CI_MPI_LABEL=f'Hygon native graph {phase}')
            with (stage/'init.log').open('w') as handle:
                result = invoke(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
            # Retain the actual endpoint diagnosis even when initialization
            # times out before the graph/identity gates can be completed.
            report = channel_report((stage/'init.log').read_text(errors='replace'),
                                    manifest['config']['native_rails'])
            (stage/'rails.json').write_text(json.dumps(report, indent=2)+'\n')
            (stage/'result.json').write_text(json.dumps(dict(
                status='PASS' if result.returncode == 0 else 'FAIL', exit_code=result.returncode), indent=2)+'\n')
            if result.returncode:
                raise ValueError(f'Native graph {phase} initialization exited {result.returncode}')
            graphs = _validate_phase(plan, output, phase, inputs)
            if phase == 'export':
                original = graphs
            print(f'[UNIRUNNER PERF] Native graph {phase} PASS', flush=True)
        result = deepcopy(manifest)
        result['config']['native_graph_files'] = files('corrected')
        record.update(status='PASS', graphs=files('corrected'))
        return result
    except (ValueError, OSError, ET.ParseError, subprocess.SubprocessError) as error:
        record.update(phase=phase, reason=str(error))
        raise ValueError(f'Native RCCL graph preparation failed at {phase}: {error}; see native-graphs/{phase}/init.log') from error
    finally:
        (directory/'manifest.json').write_text(json.dumps(record, indent=2)+'\n')


def validate_graph_artifacts(manifest, output):
    from check_unirunner_perf_results import artifact_path
    if not manifest['config']['network_binding'].get('align_native_graphs'):
        return
    record = json.loads(artifact_path(output, 'native-graphs/manifest.json').read_text())
    if (not isinstance(record, dict) or type(record.get('schema_version')) is not int
            or record['schema_version'] != 1 or record.get('status') != 'PASS'
            or record.get('strategy') != 'mirror_node0_channel_rails'
            or record.get('graphs') != files('corrected')
            or manifest['config'].get('native_graph_files') != files('corrected')):
        raise ValueError('Missing or invalid native graph preparation evidence')
    original = _validate_phase(manifest, output, 'export')
    _validate_phase(manifest, output, 'roundtrip', original)
    corrected = correct_graphs(original, manifest['config']['native_rails'])
    saved = [parse_graph(artifact_path(output, f), manifest['config']['native_rails'][node])
             for node, f in enumerate(files('corrected'))]
    if [canonical(g) for g in saved] != [canonical(g) for g in corrected]:
        raise ValueError('Corrected graph changed GPU order, attributes or unapproved NET endpoints')
    _validate_phase(manifest, output, 'verify', corrected)


def validate_case_graphs(text, config, output):
    if not config.get('native_graph_files'):
        return
    from check_unirunner_perf_results import artifact_path
    graphs = [parse_graph(artifact_path(output, f), config['native_rails'][node])
              for node, f in enumerate(config['native_graph_files'])]
    validate_loaded(text, graphs)
