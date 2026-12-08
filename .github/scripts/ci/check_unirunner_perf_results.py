#!/usr/bin/env python3
"""Validate measured suite records against their manifest and write comparisons."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys
import xml.etree.ElementTree as ET


RANK = re.compile(r"FLAGCX_PERF_RANK rank=(\d+) pci=(\S+) local_ranks=(\d+) host_hash=(\d+)")


def validate_pair(text, ports, sender):
    lines = re.findall(r'^FLAGCX_PERF_NET_PAIR (\{[^\n]+\})$', text, re.M)
    if len(lines) != 1:
        raise ValueError('Missing unique NET pair result')
    data = json.loads(lines[0])
    if (type(data.get('sender')) is not int or data['sender'] != sender
            or data.get('verified') is not True or type(data.get('bytes')) is not int
            or data['bytes'] != 65536):
        raise ValueError('Invalid NET pair data verification')
    for direction, node in [('send', sender), ('recv', 1 - sender)]:
        if (data.get(direction + '_hca') != ports[node]['hca']
                or type(data.get(direction + '_port')) is not int
                or data[direction + '_port'] != ports[node]['port']):
            raise ValueError('NET pair used an unexpected HCA/port')
        guid = data.get(direction + '_guid')
        if (not isinstance(guid, str) or not re.fullmatch(r'[1-9][0-9]*', guid)
                or int(guid) >= 1 << 64):
            raise ValueError('Invalid NET pair GUID')
    if data['send_guid'] == data['recv_guid']:
        raise ValueError('Disjoint HCA pools must have distinct GUIDs')
    return data


def route_tree(nodes, records):
    """Reject changing identities; require two-direction evidence per XML edge."""
    if not isinstance(records, list):
        raise ValueError('Invalid NET pair record container')
    identities, passed = {}, {}
    expected = {(a['hca'], a['port'], b['hca'], b['port'], sender)
                for a in nodes[0]['hcas'] for b in nodes[1]['hcas'] for sender in (0, 1)}
    seen = set()
    for record in records:
        if (not isinstance(record, dict) or not isinstance(record.get('ports'), list)
                or len(record['ports']) != 2 or type(record.get('sender')) is not int
                or record['sender'] not in (0, 1) or record.get('status') not in {'PASS', 'FAIL'}):
            raise ValueError('Invalid NET pair record')
        for port in record['ports']:
            if (not isinstance(port, dict) or not isinstance(port.get('hca'), str)
                    or type(port.get('port')) is not int or port['port'] < 1):
                raise ValueError('Invalid NET pair HCA/port')
        if 'exit_code' in record and type(record['exit_code']) is not int:
            raise ValueError('Invalid NET pair exit code')
        a, b = record['ports']
        key = (a['hca'], a['port'], b['hca'], b['port'], record['sender'])
        if key not in expected or key in seen:
            raise ValueError('Unexpected/duplicate network pair')
        seen.add(key)
        if record['status'] != 'PASS':
            if 'evidence' in record:
                validate_pair(record['evidence'], record['ports'], record['sender'])
            continue
        if record.get('exit_code', 0) != 0:
            raise ValueError('Passing NET pair has nonzero exit code')
        data = validate_pair(record['evidence'], record['ports'], record['sender'])
        for direction, node in [('send', record['sender']), ('recv', 1 - record['sender'])]:
            identity = (node, record['ports'][node]['hca'], record['ports'][node]['port'])
            guid = data[direction + '_guid']
            if identity in identities and identities[identity] != guid:
                raise ValueError('HCA GUID changed between probes')
            identities[identity] = guid
        passed[key] = True
    if seen != expected:
        raise ValueError('Incomplete HCA pair probe matrix')
    if len(set(identities.values())) != len(identities):
        raise ValueError('Ambiguous HCA GUID ownership')
    root = ET.Element('interserver_route')
    pairs = ET.SubElement(root, 'nic_pairs')
    covered = set()
    for a in nodes[0]['hcas']:
        for b in nodes[1]['hcas']:
            key = (a['hca'], a['port'], b['hca'], b['port'])
            if all(passed.get((*key, sender)) for sender in (0, 1)):
                pair = ET.SubElement(pairs, 'pair')
                for node, port in enumerate((a, b)):
                    ident = (node, port['hca'], port['port'])
                    ET.SubElement(pair, f'nic{node+1}', guid=identities[ident])
                    covered.add(ident)
                # No switch bandwidth measurement is inferred. The topology
                # parser uses the two physical NIC rates with zero switches.
                ET.SubElement(pair, 'interSwitch', count='0')
    required = {(n, p['hca'], p['port']) for n in range(2) for p in nodes[n]['hcas']}
    if covered != required:
        raise ValueError('No bidirectionally verified route for every configured HCA')
    return root


def validate_native_rdma_log(text):
    networks = re.findall(r'NCCL INFO Using network (\S+)', text)
    edges = re.findall(r'(\d+)\[[0-9a-fA-F]+\] -> (\d+)\[[0-9a-fA-F]+\].*?via NET/(\S+)', text)
    cross = [backend for src, dst, backend in edges if int(src)//4 != int(dst)//4]
    if (not any(not name.lower().startswith('socket') for name in networks) or not cross
            or any(backend.lower().startswith('socket') for backend in cross)):
        raise ValueError('Native SHCA RDMA evidence missing or Socket fallback observed; check vendor network plugin')


def validate_route_artifacts(manifest, artifact_root):
    config = manifest['config']
    if not config['network_binding'].get('verify_routes'):
        return
    nodes = config['resolved_network_binding']['nodes']
    pairs = json.loads(artifact_path(artifact_root, 'network-pairs.json').read_text())
    if (not isinstance(pairs, dict) or pairs.get('provider') != 'flagcx_net_host'
            or type(pairs.get('bytes')) is not int or pairs['bytes'] != 65536):
        raise ValueError('Invalid network pair provider/size')
    expected = route_tree(nodes, pairs['records'])
    route = ET.parse(artifact_path(artifact_root, config['verified_route_file'])).getroot()
    def edges(tree):
        if tree.tag != 'interserver_route' or len(tree) != 1 or tree[0].tag != 'nic_pairs':
            raise ValueError('Invalid verified route XML')
        result = []
        for pair in tree[0]:
            if pair.tag != 'pair' or [n.tag for n in pair] != ['nic1', 'nic2', 'interSwitch']:
                raise ValueError('Invalid verified route pair')
            if pair[2].attrib != {'count': '0'} or len(pair[2]):
                raise ValueError('Unexpected switch data in verified routes')
            result.append((pair[0].attrib['guid'], pair[1].attrib['guid']))
        if len(set(result)) != len(result):
            raise ValueError('Duplicate verified route')
        return set(result)
    if edges(route) != edges(expected):
        raise ValueError('Verified route XML differs from bidirectional probe evidence')
    for record in pairs['records']:
        path = artifact_path(artifact_root, record['log'])
        if record['status'] == 'PASS':
            data = validate_pair(path.read_text(errors='replace'), record['ports'], record['sender'])
            if data != validate_pair(record['evidence'], record['ports'], record['sender']):
                raise ValueError('NET pair log differs from recorded evidence')


def node_ports(node):
    """Read a shared candidate pool or an archived single-HCA binding."""
    entries = node.get("hcas", [node])
    if not isinstance(entries, list) or not entries:
        raise ValueError("Invalid network port pool")
    ports = set()
    for entry in entries:
        if (not isinstance(entry, dict) or not isinstance(entry.get("hca"), str)
                or not re.fullmatch(r"[A-Za-z0-9_.-]+", entry["hca"])
                or type(entry.get("port")) is not int or entry["port"] <= 0):
            raise ValueError("Invalid network port identity")
        identity = (entry["hca"], entry["port"])
        if identity in ports:
            raise ValueError("Duplicate network port identity")
        ports.add(identity)
    return ports


def artifact_path(artifact_root, reference):
    """Only portable relative references inside the downloaded result tree."""
    path = Path(reference)
    if not reference or path.is_absolute() or ".." in path.parts or "\\" in reference:
        raise ValueError("Artifact references must be relative paths without parent traversal (v2 required)")
    root = artifact_root.resolve()
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("Artifact reference escapes the result directory")
    return resolved


def validate_native_probe_record(probe, run):
    """Validate every supplied field before interpreting auxiliary activity."""
    if (not isinstance(probe, dict) or probe.get("status") not in ("VERIFIED", "NOT_VERIFIED", "UNAVAILABLE")
            or probe.get("scope") != "aggregate_port_data_activity"
            or probe.get("provider") != "sysfs_ib_port_data"
            or type(probe.get("unit_bytes")) is not int or probe["unit_bytes"] != 4
            or type(probe.get("comm_bytes")) is not int or probe["comm_bytes"] != run["comm_bytes"]
            or type(probe.get("readable")) is not bool
            or ("reason" in probe and not isinstance(probe["reason"], str))):
        raise ValueError("Invalid native network diagnostic record")
    if probe["status"] == "UNAVAILABLE":
        if probe["readable"] or not isinstance(probe.get("reason"), str) or not probe["reason"]:
            raise ValueError("Invalid unavailable native network diagnostic")

    # Initial read failures emit a compact UNAVAILABLE record without probe
    # dimensions. If any dimension is supplied, validate the complete set.
    dimensions = ("iterations", "probe_seconds", "idle_seconds")
    if probe["status"] != "UNAVAILABLE" or any(key in probe for key in dimensions):
        iterations, seconds, idle_seconds = (probe.get(key) for key in dimensions)
        if (type(iterations) is not int or iterations != max(1, ((64 << 20) + run["comm_bytes"] - 1) // run["comm_bytes"])
                or type(seconds) not in (int, float) or seconds <= 0
                or seconds > sys.float_info.max or not math.isfinite(seconds)
                or type(idle_seconds) not in (int, float) or idle_seconds != 0.2):
            raise ValueError("Invalid native probe dimensions")
    counters = probe.get("counters", [])
    if not isinstance(counters, list) or any(not isinstance(c, dict) for c in counters):
        raise ValueError("Invalid native data counters")
    paths = set()
    for counter in counters:
        path = counter.get("path")
        if not isinstance(path, str) or not re.fullmatch(r"/sys/class/infiniband/[^/]+/ports/\d+/counters/port_(xmit|rcv)_data", path):
            raise ValueError("Not an IB port data counter")
        if path in paths:
            raise ValueError("Duplicate native data counters")
        paths.add(path)
        values = [counter.get(k) for k in ("idle_before", "before", "after", "idle_after")]
        if any(type(v) is not int or v < 0 for v in values):
            raise ValueError("Invalid native data counter values")
    return counters


def validate_native_probe(probe, run):
    """Recompute auxiliary NIC diagnostics without gating benchmark success."""
    if run["topology"] == "intra":
        if probe != {"status": "NOT_REQUIRED", "scope": "node_mapping"}:
            raise ValueError("Invalid native intra-node evidence scope")
        return dict(probe)
    counters = validate_native_probe_record(probe, run)

    def diagnostic(status, reason):
        return dict(status=status, reason=reason, scope=probe["scope"], provider=probe["provider"])

    if probe["status"] == "UNAVAILABLE":
        return diagnostic("UNAVAILABLE", probe["reason"])
    if not counters or probe["readable"] is False:
        return diagnostic("UNAVAILABLE", "No readable native port data counters")
    iterations, seconds, idle_seconds = (probe[key] for key in ("iterations", "probe_seconds", "idle_seconds"))
    idle = active = 0
    reset = False
    for counter in counters:
        values = [counter[k] for k in ("idle_before", "before", "after", "idle_after")]
        if values != sorted(values):
            reset = True
        else:
            a, b, c, d = values
            idle += (b - a + d - c) * 4
            active += (c - b) * 4
    if reset:
        return diagnostic("NOT_VERIFIED", "Native data counter reset or wrapped")
    if run.get("network_binding"):
        expected_ports = set().union(*(node_ports(n) for n in run["network_binding"]))
        actual_ports = set()
        for counter in counters:
            parts = counter["path"].split("/")
            actual_ports.add((parts[4], int(parts[6])))
        if actual_ports != expected_ports:
            return diagnostic("NOT_VERIFIED", "Native probe does not cover the configured HCA port pool")
    if active < max(1 << 20, iterations * run["comm_bytes"] // 16):
        return diagnostic("NOT_VERIFIED", "Native data activity is insufficient")
    if idle * seconds / idle_seconds > active * 0.1:
        return diagnostic("NOT_VERIFIED", "Native data activity is indistinguishable from idle traffic")
    if probe["status"] != "VERIFIED":
        return diagnostic("NOT_VERIFIED", probe.get("reason") or "Runtime probe did not verify native data activity")
    return diagnostic("VERIFIED", "Aggregate port data activity observed; not a per-edge route proof")


def validate_measurement(run, text, *, allow_library_logs=False):
    if not allow_library_logs and re.search(r"\b(?:FLAGCX|NCCL|MCCL|PCCL)\s+(?:INFO|TRACE)\b|UniRunner actual algorithm=|FLAGCX_NATIVE_(?:RAIL|INIT|GRAPH_INIT) ", text):
        raise ValueError("Library debug output must be disabled for performance measurements")
    records = re.findall(r"FLAGCX_PERF_RESULT (\{[^\n]+\})", text)
    if len(records) != 1:
        raise ValueError(f"Expected one verified performance record, got {len(records)}")
    value = json.loads(records[0])
    if value.get("schema_version") != 2:
        raise ValueError("Measurement schema v2 required; regenerate v1 artifacts")
    reuse = value.get('resource_reuse')
    if reuse is not None or run.get('prepared_resources'):
        if (not isinstance(reuse, dict) or reuse.get('ready') is not True or type(reuse.get('ranks')) is not int or reuse['ranks'] != 8
                or type(reuse.get('lanes')) is not int or not 0 <= reuse['lanes'] <= 31):
            raise ValueError('Invalid prepared resource evidence')
        for phase in ('before','after'):
            values = reuse.get(phase)
            if (not isinstance(values, list) or len(values) != 5
                    or any(type(n) is not int or n < 0 for n in values)):
                raise ValueError('Invalid prepared resource counters')
        if reuse['before'][0] < 1 or reuse['before'] != reuse['after']:
            raise ValueError('UniRunner rebuilt DAG resources during measurement')
        if run.get('prepared_resources') and run['selector'] in (4,6) and reuse['lanes'] < 1:
            raise ValueError('Missing independent communication lanes')
    groups = value.get('prepared_groups')
    if groups is not None or run.get('prepared_groups'):
        if (not isinstance(groups, dict) or type(groups.get('version')) is not int
                or groups['version'] != 1 or groups.get('ready') is not True
                or type(groups.get('ranks')) is not int or groups['ranks'] != 8
                or any(type(groups.get(k)) is not int or groups[k] < 1 for k in ('groups', 'ops'))):
            raise ValueError('Invalid prepared group evidence')
        for phase in ('before', 'after'):
            values = groups.get(phase)
            if (not isinstance(values, list) or len(values) != 12
                    or any(type(n) is not int or n < 0 for n in values)):
                raise ValueError('Invalid prepared group counters')
        if groups['before'] != groups['after']:
            raise ValueError('UniRunner rebuilt group/transport resources during measurement')
        # group, proxy, semaphore, ready/completion events must actually exist.
        if any(groups['before'][i] < 1 for i in (0, 2, 3, 4, 5)):
            raise ValueError('Missing prepared group resource construction')
    for key in ("comm_bytes", "runner", "collective", "topology"):

        if value.get(key) != run[key]:
            raise ValueError(f"Measurement {key} differs from the manifest")
    if value.get("selector") != (run["selector"] if run["selector"] is not None else -1):
        raise ValueError("Wrong algorithm selector")
    if value.get("ranks") != 8 or value.get("verified") is not True:
        raise ValueError("Missing eight-rank correctness agreement")
    ranks = RANK.findall(text)
    if len(ranks) != 8 or {int(r[0]) for r in ranks} != set(range(8)) or len({r[1] for r in ranks}) != 8:
        raise ValueError("Missing, duplicate or aliased physical rank mapping")
    ranks = sorted(ranks, key=lambda r: int(r[0]))
    intra = run["topology"] == "intra"
    if any(int(r[2]) != (8 if intra else 4) for r in ranks):
        raise ValueError("Wrong local rank count")
    for a in range(8):
        for b in range(8):
            if (ranks[a][3] == ranks[b][3]) != (intra or a // 4 == b // 4):
                raise ValueError("Logical host mapping differs from the requested topology")
    if run.get("network_binding"):
        nodes = run["network_binding"]
        if (intra or len(nodes) != 2 or [n.get("node") for n in nodes] != [0, 1]
                or [r[1].lower() for r in ranks] != [pci for n in nodes for pci in n["gpu_pcis"]]):
            raise ValueError("Measured GPU identities differ from the resolved GPU/NIC mapping")
        for node in nodes:
            node_ports(node)
        if all("hcas" not in n for n in nodes) and nodes[0]["hca"] == nodes[1]["hca"]:
            raise ValueError("Archived node bindings must use distinct HCA devices")
    times = value.get("rank_times", [])
    if len(times) != 8 or any(not isinstance(t, (float, int)) or not math.isfinite(t) or t <= 0 for t in times):
        raise ValueError("Invalid per-rank timing")
    factor = 1.75 if run["collective"] == "allreduce" else 0.875
    expected = dict(elapsed_sec=max(times), elapsed_min_sec=min(times),
                    elapsed_mean_sec=statistics.mean(times), bus_factor=factor,
                    algo_bw_gbs=run["comm_bytes"] / max(times) / 1e9,
                    bus_bw_gbs=run["comm_bytes"] / max(times) / 1e9 * factor)
    for key, number in expected.items():
        actual = value.get(key)
        if not isinstance(actual, (float, int)) or not math.isfinite(actual) or not math.isclose(actual, number, rel_tol=1e-10, abs_tol=1e-14):
            raise ValueError(f"Invalid/inconsistent {key}")
    rows = re.findall(r"Comm size: (\d+) bytes; Elapsed time: ([\d.eE+-]+) sec; Algo bandwidth: ([\d.eE+-]+) GB/s; Bus bandwidth: ([\d.eE+-]+) GB/s", text)
    if len(rows) != 1:
        raise ValueError("Missing or duplicate human-readable performance row")
    row = rows[0]
    if int(row[0]) != run["comm_bytes"] or any(
            not math.isclose(float(actual), value[key], rel_tol=1e-12, abs_tol=0.00000051)
            for actual, key in zip(row[1:], ("elapsed_sec", "algo_bw_gbs", "bus_bw_gbs"))):
        raise ValueError("Human-readable performance row differs from JSON measurement")
    expected_selector = run["selector"] if run["selector"] is not None else -1
    if (value.get("requested_algorithm") != expected_selector
            or value.get("actual_algorithm") != expected_selector
            or value.get("actual_runner") != run["runner"]
            or value.get("evidence_phase") != "warmup" or value.get("evidence_ranks") != 8
            or value.get("evidence_agreed") is not True):
        raise ValueError("Actual runner/algorithm evidence differs from the manifest")
    if run["runner"] == "uni":
        local, network = value.get("local_connections", -1), value.get("net_connections", -1)
        if not isinstance(local, int) or not isinstance(network, int) or min(local, network) < 0:
            raise ValueError("Invalid connection evidence")
        if intra:
            if network != 0 or (run["selector"] != 2 and local == 0):
                raise ValueError("Incorrect UniRunner local route")
        elif local <= 0 or network <= 0:
            raise ValueError("Missing UniRunner local/NET data routes")
    else:
        value["network_diagnostic"] = validate_native_probe(value.get("native_probe", {}), run)
    value["rank_mapping"] = [dict(rank=int(r), pci=pci, local_ranks=int(local), host_hash=host)
                              for r, pci, local, host in ranks]
    return value


def validate_info_diagnostic(run, diagnostic, artifact_root, *, native_rails=None, native_graph_config=None):
    if (not isinstance(diagnostic, dict) or diagnostic.get("status") != "PASS"
            or diagnostic.get("logging") != "INFO"
            or type(diagnostic.get("iterations")) is not int or diagnostic["iterations"] != 1
            or type(diagnostic.get("exit_code")) is not int or diagnostic["exit_code"] != 0
            or type(diagnostic.get("warmup")) is not int or diagnostic["warmup"] != run["warmup"]
            or any(not isinstance(diagnostic.get(k), str) for k in ("command", "log"))):
        raise ValueError("Missing or invalid separate INFO diagnostic")
    command = json.loads(artifact_path(artifact_root, diagnostic["command"]).read_text())
    if not isinstance(command, list) or not command or any(not isinstance(arg, str) for arg in command):
        raise ValueError("Invalid INFO diagnostic command")
    contexts = 1 if run["topology"] == "intra" else 2
    for setting in ("FLAGCX_PERF_INFO_DIAGNOSTIC=1", "FLAGCX_DEBUG=INFO",
                    "FLAGCX_DEBUG_SUBSYS=INIT,NET,GRAPH,P2P,UNIRUNNER",
                    "NCCL_DEBUG=INFO", "MCCL_DEBUG=INFO", "PCCL_DEBUG=INFO"):
        if command.count(setting) != contexts:
            raise ValueError("Invalid INFO diagnostic command")
    for flag, expected in (("-n", "1"), ("-w", str(run["warmup"])),
                           ("-b", str(run["comm_bytes"])), ("-e", str(run["comm_bytes"]))):
        values = [command[i + 1] for i, arg in enumerate(command[:-1]) if arg == flag]
        if values != [expected] * contexts:
            raise ValueError("INFO diagnostic arguments differ from the case")
    text = artifact_path(artifact_root, diagnostic["log"]).read_text(errors="replace")
    result = validate_measurement(dict(run, iterations=1), text, allow_library_logs=True)
    if native_rails and run['runner'] == 'homo' and run['topology'] == 'simulated-2x4':
        from unirunner_perf_native_rails import validate_channels
        validate_native_rdma_log(text)
        validate_channels(text, native_rails)
        if native_graph_config:
            from unirunner_perf_native_graphs import validate_case_graphs
            validate_case_graphs(text, native_graph_config, artifact_root)
    return result


def summarize(manifest, records, output, *, artifact_root):
    output.mkdir(parents=True, exist_ok=True)
    if manifest.get("schema_version") != 2:
        raise ValueError("Artifact schema v2 required; regenerate or explicitly migrate v1 artifacts")
    expected = {r["case_id"]: r for r in manifest["runs"]}
    seen, errors, groups, diagnostics = set(), [], {}, {}
    try:
        if any(run['topology'] == 'simulated-2x4' for run in manifest['runs']):
            validate_route_artifacts(manifest, artifact_root)
            from unirunner_perf_native_rails import validate_native_artifacts
            validate_native_artifacts(manifest, artifact_root)
            if manifest['config']['network_binding'].get('require_native_rdma'):
                for operation in ('allreduce', 'allgather'):
                    native = artifact_path(artifact_root, f'network-preflight-{operation}.log')
                    validate_native_rdma_log(native.read_text(errors='replace'))
    except (ValueError, OSError, KeyError, TypeError, ET.ParseError) as error:
        errors.append(f"Invalid verified network routes: {error}")
    for record in records:
        case_id = record.get("case_id")
        if case_id not in expected or case_id in seen:
            errors.append(f"Unknown/duplicate result: {case_id}")
            continue
        seen.add(case_id)
        run = expected[case_id]
        if record.get("status") != "PASS":
            errors.append(f"{case_id}: {record.get('reason', 'did not pass')}")
            continue
        try:
            if record.get("schema_version") != 2:
                raise ValueError("Result schema v2 required")
            measured = validate_measurement(run, artifact_path(artifact_root, record["log"]).read_text(errors="replace"))
            if manifest['config'].get('topology_profiles'):
                from unirunner_perf_topology import validate_topology_evidence
                validate_topology_evidence(run, manifest, artifact_root,
                    artifact_path(artifact_root, record['log']).read_text(errors='replace'))
            if manifest["config"].get("info_diagnostics", False) or "info_diagnostic" in record:
                validate_info_diagnostic(run, record.get("info_diagnostic"), artifact_root,
                                         native_rails=manifest['config'].get('native_rails'),
                                         native_graph_config=manifest['config'])
                if manifest['config'].get('topology_profiles'):
                    validate_topology_evidence(run, manifest, artifact_root,
                        artifact_path(artifact_root, record['info_diagnostic']['log']).read_text(errors='replace'), diagnostic=True)
        except (ValueError, KeyError, OSError, TypeError, IndexError) as error:
            errors.append(f"{case_id}: {error}")
            continue
        key = run["topology"], run["runner"], run["collective"], run["selector"], run["comm_bytes"], run.get("device_profile", "")
        groups.setdefault(key, []).append(measured)
        diagnostic = measured.get("network_diagnostic", {})
        if run["topology"] == "simulated-2x4" and diagnostic:
            key = diagnostic["status"], diagnostic["reason"]
            diagnostics[key] = diagnostics.get(key, 0) + 1
    errors.extend(f"Missing result: {case_id}" for case_id in sorted(set(expected) - seen))
    comparisons = []
    ordered = sorted(groups.items(), key=lambda item: (item[0][0], -1 if item[0][3] is None else item[0][3], item[0][4]))
    for (topo, runner, collective, selector, size, device_profile), values in ordered:
        if runner != "uni":
            continue
        native = groups.get((topo, "homo", collective, None, size, device_profile), [])
        if len(values) != manifest["repeats"] or len(native) != manifest["repeats"]:
            errors.append(f"Incomplete repetitions/native baseline: {topo}/{selector}/{size}")
            continue
        latency = statistics.median(v["elapsed_sec"] for v in values)
        baseline = statistics.median(v["elapsed_sec"] for v in native)
        comparisons.append(dict(platform=manifest["platform"], topology=topo, selector=selector,
                                device_profile=device_profile,
                                collective=collective, comm_bytes=size, elapsed_sec=latency,
                                homo_elapsed_sec=baseline, speedup=baseline / latency,
                                algo_bw_gbs=size / latency / 1e9,
                                bus_bw_gbs=size / latency / 1e9 * values[0]["bus_factor"],
                                relative_spread=(max(v["elapsed_sec"] for v in values) - min(v["elapsed_sec"] for v in values)) / latency))
    fields = list(comparisons[0]) if comparisons else ["platform", "topology", "selector", "comm_bytes", "speedup"]
    with (output / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparisons)
    lines = [f"# UniRunner performance {manifest['platform']} {manifest['profile']}", "",
             f"Commit: `{manifest['commit']}`. Simulated nodes share one physical host.", "",
             f"Orchestration: {manifest.get('orchestration', 'legacy')}. Native comparisons use the same device profile.", "",
             f"Status: **{'FAIL' if errors else 'PASS'}**. Results: {len(seen)}/{len(expected)}; comparisons: {len(comparisons)}.", ""]
    if manifest["config"].get("info_diagnostics", False):
        lines += ["Separate INFO diagnostics: each case saves diagnostic.log and diagnostic.command.json. "
                  "Diagnostic timings are excluded from all performance comparisons.", ""]
    lines += ["| Topology | Device profile | Selector | Bytes | Uni seconds | Native seconds | Speedup |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {c['topology']} | {c['device_profile'] or 'legacy'} | {c['selector']} | {c['comm_bytes']} | {c['elapsed_sec']:.9f} | {c['homo_elapsed_sec']:.9f} | {c['speedup']:.3f} |" for c in comparisons]
    lines += ["", "Exclusions:", ""] + [f"- {e['topology']} / {e['selector']}: {e['status']} — {e['reason']}" for e in manifest["exclusions"]]
    if diagnostics:
        lines += ["", "Native network counter diagnostics (auxiliary):", "",
                  "Counter availability/activity does not determine benchmark PASS/FAIL or prove per-edge network routing.", "",
                  "| Counter status | Reason | Native cases |", "| --- | --- | --- |"]
        lines += [f"| {status} | {reason.replace('|', '/').replace(chr(10), ' ')} | {count} |"
                  for (status, reason), count in sorted(diagnostics.items())]
    if errors:
        lines += ["", "Failures:", ""] + [f"- {error}" for error in errors]
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
    errors = summarize(json.loads(args.manifest.read_text()), records, args.output, artifact_root=args.results.resolve().parent)
    for error in errors:
        print(error)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
