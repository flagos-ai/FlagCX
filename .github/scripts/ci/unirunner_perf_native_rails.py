"""Hygon perf-only native rail mapping, with replayable channel evidence."""
from copy import deepcopy
import itertools
import json
import os
from pathlib import Path
import re
import shlex
import subprocess


def derive_rails(nodes, records):
    # Validate the complete matrix, statuses and GUID ownership before matching.
    from check_unirunner_perf_results import route_tree, validate_pair
    tree = route_tree(nodes, records)
    allowed = {(p[0].attrib['guid'], p[1].attrib['guid']) for p in tree[0]}
    identities = {}
    for record in records:
        if record['status'] == 'PASS':
            data = validate_pair(record['evidence'], record['ports'], record['sender'])
            for direction, node in [('send', record['sender']), ('recv', 1-record['sender'])]:
                p = record['ports'][node]
                identities[(node, p['hca'], p['port'])] = data[direction+'_guid']
    groups = [[dict(p, guid=identities[(node, p['hca'], p['port'])])
               for p in nodes[node]['hcas']] for node in range(2)]
    if len(groups[0]) != len(groups[1]) or len(groups[0]) > 8:
        raise ValueError('Native rails require equal HCA pool sizes, at most eight')
    for remote in itertools.permutations(groups[1]):
        if all((a['guid'], b['guid']) in allowed for a, b in zip(groups[0], remote)):
            return [groups[0], list(remote)]
    raise ValueError('No complete native rail matching; refusing to drop configured HCAs')


def prepare_native_rails(manifest, output, vendor, invoke=subprocess.run):
    from unirunner_perf_matrix import ROOT
    pairs = json.loads((output/'network-pairs.json').read_text())
    rails = derive_rails(manifest['config']['resolved_network_binding']['nodes'], pairs['records'])
    directory = output/'native-rail-plugin'
    directory.mkdir()
    library = directory/'librccl-net-flagcx_rail.so'
    compiler = shlex.split(os.environ.get('CXX', 'c++'))
    command = compiler + ['-std=c++17', '-O2', '-fPIC', '-shared', '-pthread',
                         str(ROOT/'test/perf/host_api/hygon_native_rail_plugin.cpp'),
                         '-ldl', '-o', str(library)]
    (directory/'build.command.json').write_text(json.dumps(command, indent=2)+'\n')
    try:
        with (directory/'build.log').open('w') as handle:
            result = invoke(command, stdout=handle, stderr=subprocess.STDOUT, timeout=120)
    except subprocess.TimeoutExpired as error:
        raise ValueError('Native rail adapter build timed out; see native-rail-plugin/build.log') from error
    if result.returncode:
        raise ValueError('Native rail adapter build failed; see native-rail-plugin/build.log')
    # Support either loader soname while forwarding the same original SHCA ABI.
    (directory/'libnccl-net-flagcx_rail.so').symlink_to(library.name)
    result = deepcopy(manifest)
    result['config']['native_rails'] = rails
    result['config']['native_rail_plugin'] = library.relative_to(output).as_posix()
    result['config']['native_rail_vendor'] = str(Path(vendor).resolve())
    (output/'native-rail-mapping.json').write_text(json.dumps(dict(
        schema_version=1, abi=8, vendor=result['config']['native_rail_vendor'],
        plugin=result['config']['native_rail_plugin'], rails=rails), indent=2)+'\n')
    return result


def channel_report(text, rails, *, wrapper=True):
    """Join both channel endpoints; never infer reachability from NIC pools alone."""
    errors, mappings, raw, connections = [], {}, {}, {}
    # The wrapper emits GUID identity once per rank/logical device. The vendor
    # enumeration describes *vendor* indices and must not override this map.
    for value in re.findall(r'^FLAGCX_NATIVE_RAIL ([^\n]*)$', text, re.M):
        try:
            row = json.loads(value)
            rank, node, logical = (row[k] for k in ('rank', 'node', 'logical'))
            if (any(type(x) is not int for x in (rank, node, logical))
                    or rank not in range(8) or node != rank//4
                    or logical not in range(len(rails[node]))
                    or type(row.get('vendor_dev')) is not int or row['vendor_dev'] < 0
                    or type(row.get('port')) is not int or not isinstance(row.get('guid'), str)
                    or not isinstance(row.get('pci'), str) or not row['pci']):
                raise ValueError('Invalid native rail identity')
            if {k: row.get(k) for k in ('hca', 'port', 'guid')} != rails[node][logical]:
                raise ValueError('Native rail identity differs from verified mapping')
            key = (rank, logical)
            if key in mappings and mappings[key] != row:
                raise ValueError('Conflicting native rail identity')
            mappings[key] = row
        except (ValueError, KeyError, TypeError, IndexError) as error:
            errors.append(str(error))
    enumeration = re.compile(r'flagcx-perf-node([01]):.*?NET/IB : Using (.*?)(?:;|$)')
    edge = re.compile(r'flagcx-perf-node([01]):.*?Channel (\d+)/(\d+) : '
                      r'(\d+)\[[0-9a-fA-F]+\] -> (\d+)\[[0-9a-fA-F]+\] '
                      r'\[(send|receive)\] via NET/([^/\s]+)/([0-9]+)')
    for line, value in enumerate(text.splitlines(), 1):
        match = enumeration.search(value)
        if match and not wrapper:
            node = int(match[1])
            devices = {int(i): dict(hca=h, port=int(p)) for i, h, p in
                       re.findall(r'\[(\d+)\](shca_\d+):(\d+)/', match[2])}
            if not devices or (node in raw and raw[node] != devices):
                errors.append('Missing/conflicting native vendor device enumeration')
            raw[node] = devices
        match = edge.search(value)
        if not match:
            continue
        node, channel, conn, src, dst = map(int, match.groups()[:5])
        direction, backend, dev = match[6], match[7], int(match[8])
        if src//4 == dst//4:
            continue
        rank = src if direction == 'send' else dst
        if src not in range(8) or dst not in range(8) or rank//4 != node:
            errors.append('Native channel rank/node mismatch')
            continue
        identity = mappings.get((rank, dev)) if wrapper else raw.get(node, {}).get(dev)
        if identity is None:
            errors.append(f'Missing native NIC identity at line {line}')
            continue
        endpoint = dict(hca=identity['hca'], port=identity['port'], device=dev,
                        backend=backend, rank=rank)
        key = (channel, conn, src, dst)
        previous = connections.setdefault(key, {}).get(direction)
        if previous and previous['endpoint'] != endpoint:
            errors.append('Conflicting native channel endpoint')
        connections[key][direction] = dict(endpoint=endpoint, line=line)
    if wrapper:
        expected = {(rank, dev) for rank in range(8) for dev in range(len(rails[rank//4]))}
        if set(mappings) != expected:
            errors.append('Incomplete native rail identities for eight ranks')
        for rank in range(8):
            used = [v['vendor_dev'] for (r, _), v in mappings.items() if r == rank]
            if len(used) != len(set(used)):
                errors.append('Native logical rails alias the same vendor device')
    else:
        for node in range(2):
            if sorted((p['hca'], p['port']) for p in raw.get(node, {}).values()) != sorted(
                    (p['hca'], p['port']) for p in rails[node]):
                errors.append('Native single-rail filter did not select the expected HCA/port')
    allowed = {(a['hca'], a['port'], b['hca'], b['port']) for a, b in zip(*rails)}
    allowed |= {(c, d, a, b) for a, b, c, d in list(allowed)}
    rows = []
    for key, ends in connections.items():
        row = dict(channel=key[0], connection=key[1], src=key[2], dst=key[3], **ends)
        if set(ends) != {'send', 'receive'}:
            errors.append(f'Unpaired native channel {key}')
        else:
            a, b = (ends[d]['endpoint'] for d in ('send', 'receive'))
            if (a['hca'], a['port'], b['hca'], b['port']) not in allowed:
                errors.append(f"Unreachable native channel {key}: {a['hca']}:{a['port']} -> {b['hca']}:{b['port']}")
            if any(p['backend'].lower().startswith('socket') for p in (a, b)):
                errors.append('Native channel used Socket')
        rows.append(row)
    if not rows:
        errors.append('No matched native cross-node channels')
    return dict(status='FAIL' if errors else 'PASS', errors=list(dict.fromkeys(errors)),
                wrapper=wrapper, rails=rails, identities=list(mappings.values()), channels=rows)


def validate_channels(text, rails, *, wrapper=True):
    report = channel_report(text, rails, wrapper=wrapper)
    if report['status'] != 'PASS':
        raise ValueError('; '.join(report['errors'][:4]))
    return report


def single_rail_manifests(manifest):
    """Diagnostic only: keep eight GPUs and use one verified pair at a time."""
    for a, b in zip(*manifest['config']['native_rails']):
        result = deepcopy(manifest)
        for key in ('native_rails', 'native_rail_plugin', 'native_rail_vendor'):
            result['config'].pop(key)
        result['config']['network_binding']['align_native_rails'] = False
        result['config']['network_binding']['align_native_graphs'] = False
        result['config'].pop('native_graph_files', None)
        result['config'].pop('native_graph_dump', None)
        result['config']['network_binding']['node_hcas'] = [[a['hca']], [b['hca']]]
        result['config']['native_single_rail'] = [[a], [b]]
        yield result


def validate_native_artifacts(manifest, root):
    from check_unirunner_perf_results import (artifact_path, validate_measurement,
                                            validate_native_rdma_log, validate_info_diagnostic)
    if not manifest['config']['network_binding'].get('align_native_rails'):
        return
    config = manifest['config']
    pairs = json.loads(artifact_path(root, 'network-pairs.json').read_text())
    rails = derive_rails(config['resolved_network_binding']['nodes'], pairs['records'])
    mapping = json.loads(artifact_path(root, 'native-rail-mapping.json').read_text())
    if not isinstance(mapping, dict):
        raise ValueError('Invalid native rail mapping container')
    if (json.dumps(config.get('native_rails'), sort_keys=True) != json.dumps(rails, sort_keys=True)
            or json.dumps(mapping.get('rails'), sort_keys=True) != json.dumps(rails, sort_keys=True)
            or type(mapping.get('schema_version')) is not int or mapping['schema_version'] != 1
            or type(mapping.get('abi')) is not int or mapping['abi'] != 8
            or mapping.get('plugin') != config.get('native_rail_plugin')
            or mapping.get('vendor') != config.get('native_rail_vendor')):
        raise ValueError('Native rail mapping differs from verified probe evidence')
    from unirunner_perf_native_graphs import validate_graph_artifacts, validate_case_graphs
    validate_graph_artifacts(manifest, root)
    # Recompute all diagnoses from portable source logs, not cached verdicts.
    checks = [(manifest, root, rails, True)]
    checks += [(single, artifact_path(root, f'native-single-rail-{i}'),
                single['config']['native_single_rail'], False)
               for i, single in enumerate(single_rail_manifests(manifest))]
    for plan, directory, expected, wrapper in checks:
        for op in ('allreduce', 'allgather'):
            meta = json.loads(artifact_path(directory, f'network-preflight-{op}.json').read_text())
            if (not isinstance(meta, dict) or meta.get('status') != 'PASS'
                    or type(meta.get('exit_code')) is not int or meta['exit_code'] != 0
                    or meta.get('comparison_sample') is not False or meta.get('logging') != 'INFO'
                    or meta.get('log') != f'network-preflight-{op}.log'):
                raise ValueError('Invalid native preflight completion record')
            text = artifact_path(directory, f'network-preflight-{op}.log').read_text(errors='replace')
            run = next(r for r in plan['runs'] if r['runner'] == 'homo'
                       and r['topology'] == 'simulated-2x4' and r['collective'] == op)
            validate_measurement(dict(run, comm_bytes=65536, warmup=2, iterations=1),
                                 text, allow_library_logs=True)
            validate_native_rdma_log(text)
            validate_channels(text, expected, wrapper=wrapper)
            if wrapper:
                validate_case_graphs(text, config, root)
    grouped = next(r for r in manifest['runs'] if r['selector'] == 7
                   and r['topology'] == 'simulated-2x4' and r['comm_bytes'] == 65536)
    record = json.loads(artifact_path(root, 'groupedag-preflight/diagnostic.json').read_text())
    validate_info_diagnostic(grouped, record, root)
