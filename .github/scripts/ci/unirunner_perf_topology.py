"""Generate fingerprinted, PCI-bound plans from live link and GDR evidence."""
from collections import Counter
from copy import deepcopy
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from unirunner_perf_matrix import ROOT, command_for, launch_environment, profile_config
from unirunner_perf_network import pci_distance, prepare_network_config


def fingerprint(plan):
    text = json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    value = 14695981039346656037
    for byte in text.encode():
        value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return value


def bus_id(pci):
    pci = re.sub(r"^[0]+(?=[0-9a-fA-F]{4}:)", "", pci)
    if not re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", pci):
        raise ValueError("Invalid GPU PCI identity")
    return format(int(pci.replace(":", "").replace(".", ""), 16), "x")


def ppu_links(text, devices):
    matrix = {}
    for line in text.splitlines():
        row = re.match(r"\s*PPU(\d+)\s+(.*)", line)
        if row:
            fields = row[2].split()
            if fields and all(x in {"X", "ICN1", "ICN2", "PIX", "PXB", "PHB", "SYS", "NODE"} for x in fields[:16]):
                matrix[int(row[1])] = fields
    if any(d not in matrix for d in devices):
        raise ValueError("Live PPU topology does not cover selected physical GPUs")
    weights = [[int(matrix[a][b][-1]) if matrix[a][b].startswith("ICN") else 0
                for b in devices] for a in devices]
    paths = [[matrix[a][b] for b in devices] for a in devices]
    if any(weights[a][b] != weights[b][a] for a in range(8) for b in range(8)):
        raise ValueError("Asymmetric PPU link inventory")
    return weights, paths


def musa_links(text, inventory):
    by_bus = {bus_id(d["pci"]): d["ordinal"] for d in inventory["devices"]}
    processes = {}
    for line in text.splitlines():
        row = re.search(r"([^ :]+):(\d+):\d+ \[\d+\].*?comm .*rank (\d+) nranks 8.*busId ([0-9a-fA-F]+)", line)
        if row and format(int(row[4], 16), "x") in by_bus:
            processes[row[1], row[2]] = by_bus[format(int(row[4], 16), "x")]
    weights = [[0] * 8 for _ in range(8)]
    for line in text.splitlines():
        row = re.search(r"([^ :]+):(\d+):\d+ \[\d+\] MCCL INFO MTLink \d+ target busId ([0-9a-fA-F:.]+)", line)
        if row and (row[1], row[2]) in processes:
            target = by_bus.get(bus_id(row[3]))
            if target is not None:
                weights[processes[row[1], row[2]]][target] += 1
    # Symmetric minimum avoids treating duplicate or one-sided logs as links.
    return [[min(weights[a][b], weights[b][a]) for b in range(8)] for a in range(8)]


def rings_for(weights, nodes, routes, count):
    """Capacity/load-aware Hamilton rings; eight-rank CI only, deterministic."""
    candidates = []
    route_map = {(r["src"], r["dst"]): r for r in routes}
    network = len(set(nodes)) > 1
    for tail in itertools.permutations(range(1, 8)):
        ring = (0,) + tail
        edges = list(zip(ring, ring[1:] + ring[:1]))
        cross = [(a, b) for a, b in edges if nodes[a] != nodes[b]]
        if network and len(cross) != 2:
            continue
        if any((a, b) not in route_map if nodes[a] != nodes[b] else weights[a][b] <= 0
               for a, b in edges):
            continue
        candidates.append((ring, edges, cross))
    if not candidates:
        raise ValueError("Selected GPUs have no complete fast-link ring with verified NET boundaries")
    link_load, port_load, endpoint_load = Counter(), Counter(), Counter()
    chosen = []
    for _ in range(count):
        def cost(candidate):
            ring, edges, cross = candidate
            loads = [(link_load[tuple(sorted((a, b)))] + 1) / weights[a][b]
                     for a, b in edges if nodes[a] == nodes[b]]
            ports = [(route_map[a, b]["send_hca"], route_map[a, b]["send_port"]) for a, b in cross]
            ports += [(route_map[a, b]["recv_hca"], route_map[a, b]["recv_port"]) for a, b in cross]
            network_load = [port_load[p] + ports.count(p) for p in ports]
            endpoints = [(a, 'send') for a,b in cross] + [(b, 'recv') for a,b in cross]
            endpoint_cost = max((endpoint_load[e]+1 for e in endpoints), default=0)
            return (max(network_load, default=0), endpoint_cost, max(loads, default=0), sum(loads), ring)
        ring, edges, cross = min(candidates, key=cost)
        chosen.append(list(ring))
        for a, b in edges:
            if nodes[a] == nodes[b]:
                link_load[tuple(sorted((a, b)))] += 1
            else:
                r = route_map[a, b]
                port_load[r["send_hca"], r["send_port"]] += 1
                port_load[r["recv_hca"], r["recv_port"]] += 1
                endpoint_load[a, 'send'] += 1
                endpoint_load[b, 'recv'] += 1
    return chosen


def fast_group(members, weights):
    cycles = []
    for tail in itertools.permutations(members[1:]):
        ring = [members[0], *tail]
        links = [weights[a][b] for a,b in zip(ring,ring[1:]+ring[:1])]
        if min(links) > 0:
            cycles.append((-min(links), -sum(links), ring))
    if not cycles:
        raise ValueError('No fast local group ring')
    return min(cycles)[2]


def local_groups(platform, topology, weights, rings):
    if platform == 'mthreads' and topology == 'intra':
        return [rings[0]]
    if topology != 'intra':
        return [fast_group(list(range(4)),weights), fast_group(list(range(4,8)),weights)]
    # Intra grouping follows the GPU graph, not contiguous rank numbers.
    choices = []
    for tail in itertools.combinations(range(1,8),3):
        a = [0,*tail]
        b = [r for r in range(8) if r not in a]
        try:
            ga,gb = fast_group(a,weights),fast_group(b,weights)
        except ValueError:
            continue
        if not any(all(weights[x][y]>0 for x,y in zip(ga,right)) for right in itertools.permutations(gb)):
            continue
        strength = sum(weights[x][y] for group in (ga,gb) for x,y in itertools.combinations(group,2))
        choices.append((-strength,ga,gb))
    if not choices:
        raise ValueError('No fast intra groups with a complete lane matching')
    _,a,b = min(choices)
    return [a,b]


def make_plan(platform, topology, inventory, weights, routes):
    nodes = [0] * 8 if topology == "intra" else [r // 4 for r in range(8)]
    if len(inventory["devices"]) != 8 or len(weights) != 8 or any(len(w) != 8 for w in weights):
        raise ValueError("Eight-rank topology required")
    rings = rings_for(weights, nodes, routes, 4 if topology != "intra" else 7 if platform == "mthreads" else 3)
    groups = local_groups(platform, topology, weights, rings)
    peers = list(range(8))
    if len(groups) == 2:
        mapping = {(r["src"], r["dst"]): r for r in routes}
        choices = []
        for right in itertools.permutations(groups[1]):
            edges = list(zip(groups[0], right))
            if all(((a, b) in mapping and (b, a) in mapping) if topology != "intra" else weights[a][b] > 0
                   for a, b in edges):
                cost = sum(mapping[a, b].get("cost", 0) + mapping[b, a].get("cost", 0) for a, b in edges) if topology != "intra" else -sum(weights[a][b] for a, b in edges)
                choices.append((cost, right))
        if not choices:
            raise ValueError("No bidirectional four-lane matching")
        for a, b in zip(groups[0], min(choices)[1]):
            peers[a], peers[b] = b, a
    plan = dict(pipeline_version=1, buses=[bus_id(d["pci"]) for d in inventory["devices"]], nodes=nodes,
                rings=rings, groups=groups, lane_peers=peers, links=weights,
                routes=[{k: v for k, v in r.items() if k != "cost"} for r in routes])
    return dict(schema_version=1, hash=str(fingerprint(plan)), plan=plan)


def write_topology_dag(run, manifest, directory):
    key = run["topology"] + "/" + run["device_profile"]
    config = manifest["config"].get("profile_configs", {}).get(key)
    if config is None:
        raise ValueError("Executable topology profile has not been prepared")
    sys.path.insert(0, str(ROOT / "flagcx/tools"))
    from builders_topology import build_topology
    workflow = build_topology(run, dict(plan=config["topology_plan"], hash=config["topology_hash"]))
    workflow.validate_structure()
    workflow.write_rank_files(str(directory / "topology-dag"))


def expected_dag(run, envelope):
    sys.path.insert(0, str(ROOT / 'flagcx/tools'))
    from builders_topology import build_topology
    workflow = build_topology(run, envelope)
    workflow.validate_structure()
    return workflow


def validate_direct_routes(plan, pools):
    """The two-rail direct profile must retain every near-NIC GDR edge."""
    near = plan.get('near_hcas', [])
    if (not isinstance(near, list) or len(near) != 8
            or any(not isinstance(p, dict) or not isinstance(p.get('hca'), str)
                            or type(p.get('port')) is not int or p['port'] < 1 for p in near)
            or any({p['hca'] for p in near[n*4:n*4+4]} != set(pools[n]) for n in range(2))):
        raise ValueError('PPU direct profile must cover its configured near HCA pools')
    expected = {(a,b) for a in range(8) for b in range(8) if a//4 != b//4}
    routes = plan.get('routes')
    if (not isinstance(routes, list) or len(routes) != 32
            or any(not isinstance(e, dict)
                   or any(type(e.get(k)) is not int for k in ('src','dst','send_port','recv_port'))
                   for e in routes)
            or {(e['src'],e['dst']) for e in routes} != expected):
        raise ValueError('PPU direct profile requires all 32 directed GPU/GDR routes')
    for edge in routes:
        for direction, rank in (('send', edge['src']), ('recv', edge['dst'])):
            if (edge[direction+'_hca'], edge[direction+'_port']) != (near[rank]['hca'], near[rank]['port']):
                raise ValueError('PPU direct route must use each GPU\'s near HCA')


def validate_topology_evidence(run, manifest, root, text, *, diagnostic=False):
    """Same relative-artifact checks online and after moving downloaded logs."""
    from check_unirunner_perf_results import artifact_path, validate_pair
    if not manifest["config"].get("topology_profiles"):
        return
    key = run["topology"] + "/" + run["device_profile"]
    config = manifest["config"].get("profile_configs", {}).get(key)
    if not config:
        raise ValueError("Missing executable topology profile")
    source = artifact_path(root, config["topology_file"])
    envelope = json.loads(source.read_text())
    plan = envelope["plan"]
    if (envelope["schema_version"] != 1 or envelope["hash"] != str(fingerprint(plan))
            or envelope["hash"] != config["topology_hash"] or plan != config["topology_plan"]
            or run["devices"] != config["devices"] or run["topology_hash"] != envelope["hash"]):
        raise ValueError("Topology profile/fingerprint mismatch")
    entry = manifest['config']['topology_profiles'][run['topology']][run['device_profile']]
    if run.get('prepared_resources'):
        result = json.loads(re.findall(r'FLAGCX_PERF_RESULT (\{[^\n]+\})',text)[0])
        expected_lanes = len(plan['rings']) if run['selector']==4 else int(run['environment'].get('FLAGCX_UNIRUNNER_NSLICES','1')) if run['selector']==6 else 0
        if result.get('resource_reuse',{}).get('lanes') != expected_lanes:
            raise ValueError('Actual execution lanes differ from the topology DAG')
    if 'node_hcas' in entry:
        if (config['network_binding'].get('node_hcas') != entry['node_hcas']
                or config['devices'] != entry['devices'] or run['devices'] != entry['devices']):
            raise ValueError('PPU direct profile HCA pool mismatch')
        validate_direct_routes(plan, entry['node_hcas'])
    ranks = re.findall(r"FLAGCX_PERF_RANK rank=(\d+) pci=(\S+)", text)
    if len(ranks) != 8 or {int(r) for r, _ in ranks} != set(range(8)):
        raise ValueError("Missing topology rank identities")
    if any(bus_id(pci) != plan["buses"][int(rank)] for rank, pci in ranks):
        raise ValueError("Actual GPU differs from topology profile")
    expected_connections = None
    if run['runner'] == 'uni' and run['selector'] in (4, 6, 7):
        workflow = expected_dag(run, envelope)
        expected_connections = set()
        for rank in range(8):
            path = artifact_path(root, run['case_id'] + '/topology-dag/' + workflow.cache_key(rank).file_name())
            if json.loads(path.read_text()) != workflow.runtime_entry(rank):
                raise ValueError('Generated topology DAG differs from its plan')
            for node in workflow.rank_templates()[rank].nodes:
                for op in node.p2p_ops:
                    if plan['nodes'][rank] != plan['nodes'][op.peer_rank]:
                        expected_connections.add((rank, op.peer_rank, op.type, op.channel_id))
    if run["topology"] != "intra":
        records = json.loads((source.parent / "gdr-pairs.json").read_text())
        if not isinstance(records, list):
            raise ValueError("Invalid GPU/GDR probe records")
        passed, seen = set(), set()
        for record in records:
            if (not isinstance(record, dict) or record.get("status") not in {"PASS", "FAIL"}
                    or type(record.get("src")) is not int or type(record.get("dst")) is not int
                    or not 0 <= record["src"] < 8 or not 0 <= record["dst"] < 8
                    or type(record.get("exit_code")) is not int
                    or type(record.get("sender")) is not int or record["sender"] != record["src"] // 4):
                raise ValueError("Invalid GPU/GDR probe structure")
            ports = record.get('ports')
            if (not isinstance(ports, list) or len(ports) != 2
                    or any(not isinstance(p, dict) or not isinstance(p.get('hca'), str)
                           or not p['hca'] or type(p.get('port')) is not int or p['port'] < 1 for p in ports)
                    or record['src'] // 4 == record['dst'] // 4):
                raise ValueError('Invalid GPU/GDR ports or endpoints')
            probe_key = (record['src'], record['dst'], tuple((p['hca'], p['port']) for p in ports))
            if probe_key in seen:
                raise ValueError('Duplicate GPU/GDR probe')
            seen.add(probe_key)
            artifact_path(root, record['log'])
            if record["status"] == "PASS":
                evidence = validate_pair(artifact_path(root, record["log"]).read_text(), record["ports"], record["sender"])
                if record["exit_code"] != 0 or evidence.get("memory") != "device" or evidence != record.get("evidence"):
                    raise ValueError("Invalid GPU/GDR probe evidence")
                for direction, rank in (("send", record["src"]), ("recv", record["dst"])):
                    if bus_id(evidence.get(direction + "_gpu_pci", "")) != plan["buses"][rank]:
                        raise ValueError("GPU/GDR probe PCI mismatch")
                passed.add((record["src"], record["dst"], evidence["send_hca"], evidence["send_port"], evidence["recv_hca"], evidence["recv_port"], evidence['send_guid'], evidence['recv_guid']))
        for edge in plan["routes"]:
            if tuple(edge[k] for k in ("src", "dst", "send_hca", "send_port", "recv_hca", "recv_port", "send_guid", "recv_guid")) not in passed:
                raise ValueError("Topology route lacks successful GPU/GDR evidence")
    if diagnostic and run["runner"] == "uni":
        hashes = re.findall(r"UniRunner topology rank=(\d+) hash=(\d+) rings=(\d+)", text)
        if (set(hashes) != {(str(r), envelope["hash"], str(len(plan["rings"]))) for r in range(8)}):
            raise ValueError("UniRunner did not initialize the requested topology on every rank")
        edges = {(e["src"], e["dst"]): e for e in plan["routes"]}
        observed_connections = set()
        for line in text.splitlines():
            if not line.startswith("FLAGCX_PERF_NIC ") or "scope=connector " not in line:
                continue
            data = dict(x.split("=", 1) for x in line.split()[1:])
            if data.get('status') == 'UNAVAILABLE':
                raise ValueError('Actual NET connector identity unavailable')
            rank, peer = int(data["rank"]), int(data["peer"])
            direction = data["direction"]
            src, dst = (rank, peer) if direction == "send" else (peer, rank)
            edge = edges.get((src, dst))
            if edge is None or direction not in {"send", "recv"} or data["hca"] != edge[direction + "_hca"] or int(data["port"]) != edge[direction + "_port"] or data['guid'] != edge[direction + '_guid']:
                raise ValueError("Actual NET connector differs from topology route")
            observed_connections.add((rank, peer, direction, int(data['channel'])))
        if expected_connections is not None and observed_connections != expected_connections:
            raise ValueError('Actual NET edges/channels differ from the topology DAG')
        if run['topology'] != 'intra' and not observed_connections:
            raise ValueError('Missing actual NET connector evidence')


def prepare_profiles(manifest, output, invoke=subprocess.run, sys_root=Path("/sys")):
    """Complete inventory/probes before publishing the executable manifest."""
    if not manifest["config"].get("topology_profiles"):
        return manifest
    from unirunner_perf_routes import pair_command
    from check_unirunner_perf_results import validate_pair
    result = deepcopy(manifest)
    configs = {}
    ppu_text = None
    if manifest["platform"] == "ppu":
        observed = invoke(["ppu-smi", "topo", "-m"], capture_output=True, text=True, timeout=30)
        (output / "ppu-topology.log").write_text(observed.stdout + observed.stderr)
        if observed.returncode:
            raise ValueError("PPU SMI topology query failed")
        ppu_text = observed.stdout
    keys = dict.fromkeys((r["topology"], r["device_profile"]) for r in manifest["runs"])
    for topology, name in keys:
        template = next(r for r in manifest["runs"] if r["topology"] == topology and r["device_profile"] == name and r["runner"] == "homo")
        directory = output / "topology" / topology / name
        directory.mkdir(parents=True, exist_ok=True)
        config = profile_config(manifest["config"], topology, name)
        config["devices"] = template["devices"]
        config = prepare_network_config(config, directory, ROOT, launch_environment(template, manifest, os.environ), invoke=invoke, sys_root=sys_root)
        inventory = json.loads((directory / "gpu-inventory.json").read_text())
        local_manifest = deepcopy(manifest)
        local_manifest["config"] = config
        if ppu_text is not None:
            weights, paths = ppu_links(ppu_text, template["devices"])
            if ((name == "numa-direct" and any(p == "SYS" for row in paths for p in row))
                    or ('node_hcas' in config['network_binding'] and any(
                        paths[a][b] == 'SYS' for n in (0,4) for a in range(n,n+4) for b in range(n,n+4)))):
                raise ValueError("PPU direct profile unexpectedly contains SYS paths")
        else:
            from run_unirunner_perf import run_info_diagnostic
            diagnostic = run_info_diagnostic(dict(template, comm_bytes=65536, warmup=2, iterations=1), local_manifest, directory, output, invoke)
            if diagnostic["status"] != "PASS":
                raise ValueError("Native MTLink topology discovery failed")
            weights = musa_links((output / diagnostic["log"]).read_text(), inventory)
        routes, records = [], []
        if topology != "intra":
            candidates = config["resolved_network_binding"]["candidates"]
            gpu_paths = [(sys_root / "bus/pci/devices" / d["pci"]).resolve() for d in inventory["devices"]]
            nearest = [min(candidates, key=lambda c: (pci_distance(gpu,c['pci_path']), c['hca'], c['port'])) for gpu in gpu_paths]
            pools = [{(p['hca'],p['port']) for p in nearest[n:n+4]} for n in (0,4)]
            configured = config['network_binding'].get('node_hcas')
            if configured:
                if any({p[0] for p in pools[n]} != set(configured[n]) for n in range(2)):
                    raise ValueError('PPU direct profile must cover its configured near HCA pools')
            elif any(len(pool)!=4 for pool in pools) or (manifest['platform']=='mthreads' and pools[0]&pools[1]):
                raise ValueError('GPU profile must cover four distinct near HCAs per group; MUSA groups must be disjoint')
            for src in range(8):
                for dst in range(8):
                    if src // 4 == dst // 4:
                        continue
                    pairs = sorted((pci_distance(gpu_paths[src], a["pci_path"]) + pci_distance(gpu_paths[dst], b["pci_path"]), a["hca"], a["port"], b["hca"], b["port"])
                                   for a in ([nearest[src]] if configured else candidates)
                                   for b in ([nearest[dst]] if configured else candidates)
                                   if (a["hca"], a["port"]) != (b["hca"], b["port"]))
                    selected = None
                    for cost, send_hca, send_port, recv_hca, recv_port in pairs:
                        ports = [None, None]
                        ports[src // 4] = dict(hca=send_hca, port=send_port)
                        ports[dst // 4] = dict(hca=recv_hca, port=recv_port)
                        devices = [None, None]
                        devices[src // 4], devices[dst // 4] = src % 4, dst % 4
                        probe_name = f"gdr-{src}-{dst}-{send_hca}-{send_port}-{recv_hca}-{recv_port}"
                        command = pair_command(template, local_manifest, directory, ports, src // 4, devices=devices)
                        (directory / (probe_name + ".command.json")).write_text(json.dumps(command, indent=2) + "\n")
                        env = launch_environment(template, local_manifest, os.environ)
                        env.update(FLAGCX_CI_MPI_TIMEOUT="45s", FLAGCX_CI_TEST_MAX_ATTEMPTS="1", FLAGCX_CI_MPI_KILL_AFTER="5s")
                        log = directory / (probe_name + ".log")
                        with log.open("w") as handle:
                            done = invoke(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
                        record = dict(src=src, dst=dst, sender=src // 4, ports=ports, log=log.relative_to(output).as_posix(), exit_code=done.returncode, status="FAIL")
                        if done.returncode == 0:
                            try:
                                evidence = validate_pair(log.read_text(errors="replace"), ports, src // 4)
                                if evidence.get("memory") != "device":
                                    raise ValueError("GPU/GDR evidence required")
                                for direction, rank in (("send", src), ("recv", dst)):
                                    if bus_id(evidence.get(direction + "_gpu_pci", "")) != bus_id(inventory["devices"][rank]["pci"]):
                                        raise ValueError("GPU/GDR probe used an unexpected GPU")
                                record.update(status="PASS", evidence=evidence)
                                selected = dict(src=src, dst=dst, send_hca=send_hca, send_port=send_port,
                                                recv_hca=recv_hca, recv_port=recv_port, cost=cost,
                                                send_guid=evidence['send_guid'], recv_guid=evidence['recv_guid'])
                            except ValueError as error:
                                record["reason"] = str(error)
                        records.append(record)
                        (directory / "gdr-pairs.json").write_text(json.dumps(records, indent=2) + "\n")
                        if selected:
                            break
                    if selected is None:
                        raise ValueError(f"No GPU/GDR route for {src}→{dst}; see {directory}")
                    routes.append(selected)
        envelope = make_plan(manifest["platform"], topology, inventory, weights, routes)
        if topology != 'intra':
            envelope['plan']['near_hcas'] = [dict(hca=p['hca'],port=p['port'],pci=next(
                part for part in reversed(Path(p['pci_path']).parts)
                if re.fullmatch(r'[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]',part))) for p in nearest]
            envelope['hash'] = str(fingerprint(envelope['plan']))
            if configured:
                validate_direct_routes(envelope['plan'], configured)
        plan_file = directory / "plan.json"
        plan_file.write_text(json.dumps(envelope, indent=2) + "\n")
        (directory / "links.json").write_text(json.dumps(weights, indent=2) + "\n")
        config.update(topology_file=plan_file.relative_to(output).as_posix(), topology_hash=envelope["hash"], topology_plan=envelope["plan"])
        configs[topology + "/" + name] = config
    result["config"]["profile_configs"] = configs
    for run in result["runs"]:
        config = configs[run["topology"] + "/" + run["device_profile"]]
        run["topology_hash"] = config["topology_hash"]
        if run['topology'] == 'simulated-2x4':
            run['network_binding'] = config['resolved_network_binding']['nodes']
    return result
