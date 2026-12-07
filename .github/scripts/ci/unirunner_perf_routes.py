"""Probe independent HCA pairs and publish only bidirectionally verified GUID routes."""
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

from unirunner_perf_matrix import ROOT, command_for, launch_environment
from check_unirunner_perf_results import validate_pair, route_tree


def pair_command(run, manifest, output, ports, sender, devices=None):
    command = command_for(run, manifest, output, bootstrap=True)
    split = command.index(':')
    contexts = [command[:split], command[split + 1:]]
    result = []
    for node, context in enumerate(contexts):
        context = list(context)
        context[context.index('-np') + 1] = '1'
        for i, value in enumerate(context):
            if value.startswith('FLAGCX_IB_HCA='):
                context[i] = f"FLAGCX_IB_HCA=={ports[node]['hca']}:{ports[node]['port']}"
        binary = next(i for i, value in enumerate(context) if value.endswith('/perf_topology'))
        context[binary:] = [str(ROOT / 'test/perf/host_api/build/bin/perf_net_pair'),
                            '--hca', ports[node]['hca'], '--port', str(ports[node]['port']),
                            '--sender', str(sender)]
        if devices is not None:
            context += ['--device', str(devices[node])]
        if node:
            result.append(':')
        result.extend(context)
    return result


def verify_routes(manifest, output, invoke=subprocess.run):
    policy = manifest['config']['network_binding']
    if not policy.get('verify_routes'):
        return manifest
    template = next(r for r in manifest['runs'] if r['topology'] == 'simulated-2x4')
    nodes = manifest['config']['resolved_network_binding']['nodes']
    records = []
    for a in nodes[0]['hcas']:
        for b in nodes[1]['hcas']:
            for sender in (0, 1):
                name = f"net-pair-{a['hca']}-{a['port']}-{b['hca']}-{b['port']}-sender{sender}"
                command = pair_command(template, manifest, output, [a, b], sender)
                (output / f'{name}.command.json').write_text(json.dumps(command, indent=2)+'\n')
                env = launch_environment(template, manifest, os.environ)
                env.update(FLAGCX_CI_MPI_TIMEOUT='45s', FLAGCX_CI_TEST_MAX_ATTEMPTS='1',
                           FLAGCX_CI_MPI_KILL_AFTER='5s',
                           FLAGCX_CI_MPI_LABEL=name)
                log = output / f'{name}.log'
                record = dict(ports=[a, b], sender=sender, log=log.name, status='FAIL')
                try:
                    with log.open('w') as handle:
                        # The MPI wrapper owns the process group, deadline and
                        # TERM/KILL cleanup. Do not kill only its parent here.
                        result = invoke(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
                    record['exit_code'] = result.returncode
                    evidence = log.read_text(errors='replace')
                    if result.returncode:
                        raise ValueError(f'NET pair exited {result.returncode}')
                    data = validate_pair(evidence, [a, b], sender)
                    # Retain the exact result line; do not duplicate the full log.
                    record.update(status='PASS', evidence='FLAGCX_PERF_NET_PAIR '+json.dumps(data))
                except (ValueError, OSError, subprocess.TimeoutExpired) as error:
                    record['reason'] = str(error)
                records.append(record)
                (output / 'network-pairs.json').write_text(json.dumps(dict(
                    provider='flagcx_net_host', bytes=65536, records=records), indent=2)+'\n')
                print(f"[UNIRUNNER PERF] {name}: {record['status']}", flush=True)
    tree = route_tree(nodes, records)
    route = output / 'verified-routes.xml'
    ET.ElementTree(tree).write(route, encoding='unicode', xml_declaration=True)
    result = deepcopy(manifest)
    result['config']['verified_route_file'] = route.name
    return result
