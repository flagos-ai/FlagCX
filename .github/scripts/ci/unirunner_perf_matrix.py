#!/usr/bin/env python3
"""Five-algorithm performance manifests and OpenMPI app contexts (stdlib only)."""

import argparse
from copy import deepcopy
import json
import os
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SELECTORS = {2, 4, 6, 7, 8}
PLATFORMS = {"cuda", "hygon", "ppu", "mthreads", "metax"}
TOPOLOGIES = ("intra", "simulated-2x4")
VISIBLE_ENVS = ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES", "MUSA_VISIBLE_DEVICES", "MACA_VISIBLE_DEVICES")


def valid_devices(devices):
    return (isinstance(devices, list) and len(devices) == 8
            and all(type(d) is int and d >= 0 for d in devices)
            and len(set(devices)) == 8)


def valid_hca_pools(pools, prefix):
    return (isinstance(prefix, str) and bool(prefix)
            and isinstance(pools, list) and len(pools) == 2
            and all(isinstance(pool, list) and pool
                    and all(isinstance(hca, str) and re.fullmatch(r"[A-Za-z0-9_]+", hca)
                            and hca.startswith(prefix) for hca in pool)
                    and len(set(pool)) == len(pool) for pool in pools)
            and not set(pools[0]) & set(pools[1]))


def profile_config(config, topology, name):
    """Apply a profile before inventory as well as before every MPI launch."""
    result = deepcopy(config)
    entry = config.get("topology_profiles", {}).get(topology, {}).get(name, {})
    if entry:
        result["devices"] = entry["devices"]
        if "node_hcas" in entry:
            result["network_binding"]["node_hcas"] = entry["node_hcas"]
    result.update(config.get("profile_configs", {}).get(topology + "/" + name, {}))
    return result


def validate_config(platform, config):
    if platform not in PLATFORMS:
        raise ValueError(f"Unsupported UniRunner performance platform: {platform}")
    if config.get("visible_env") not in VISIBLE_ENVS:
        raise ValueError("A native visible-device variable is required")
    if config.get("debug_level", "NONE") != "NONE":
        raise ValueError("debug_level must be NONE for performance measurements; use info_diagnostics for separate INFO logs")
    if type(config.get("info_diagnostics", False)) is not bool:
        raise ValueError("info_diagnostics must be boolean")
    devices = config.get("devices", [])
    if not valid_devices(devices):
        raise ValueError("Exactly eight distinct physical device IDs are required")
    profiles = config.get("topology_profiles")
    if profiles is not None:
        if platform not in {"mthreads", "ppu"} or not isinstance(profiles, dict) or set(profiles) != set(TOPOLOGIES):
            raise ValueError("Topology profiles require MUSA/PPU and both topology declarations")
        for topology, entries in profiles.items():
            covered = []
            if not isinstance(entries, dict) or not entries:
                raise ValueError("Each topology needs device profiles")
            for name, entry in entries.items():
                if not isinstance(name, str) or not isinstance(entry, dict):
                    raise ValueError("Invalid topology profile container")
                ids = entry.get("devices", [])
                selectors = entry.get("selectors", [])
                if (not re.fullmatch(r"[a-z][a-z0-9-]*", name)
                        or not valid_devices(ids) or not isinstance(selectors, list) or not selectors
                        or any(type(s) is not int or s not in SELECTORS for s in selectors)):
                    raise ValueError("Invalid topology device profile")
                if "node_hcas" in entry:
                    binding = config.get("network_binding", {})
                    if (platform != "ppu" or topology != "simulated-2x4" or selectors != [8]
                            or binding.get("strategy") != "topology"
                            or not valid_hca_pools(entry["node_hcas"], binding.get("hca_prefix", ""))
                            or any(len(pool) != 2 for pool in entry["node_hcas"])):
                        raise ValueError("PPU direct profile requires two disjoint two-HCA pools")
                covered.extend(selectors)
            wanted = SELECTORS if topology == "intra" else SELECTORS - {2}
            if len(covered) != len(set(covered)) or set(covered) != wanted:
                raise ValueError("Topology profiles must cover each applicable algorithm exactly once")
    cases = config.get("perf_cases", {})
    if set(cases) != {str(s) for s in SELECTORS}:
        raise ValueError("Every platform must declare exactly selectors 2,4,6,7,8")
    for selector, topologies in cases.items():
        if set(topologies) != set(TOPOLOGIES):
            raise ValueError(f"Selector {selector} needs both topology declarations")
        for topology, capability in topologies.items():
            if capability.get("status") not in {"candidate", "supported", "unsupported", "not_applicable"}:
                raise ValueError("Unknown capability status")
            if not capability.get("reason"):
                raise ValueError("Capability evidence/reason must not be empty")
            if selector == "2" and topology == "simulated-2x4" and capability["status"] != "not_applicable":
                raise ValueError("IpcRingAR is intra-node only")
    for values in [config.get("environment", {}), *config.get("node_environment", [{}, {}])]:
        for key, value in values.items():
            if not isinstance(value, str) or any(c in value for c in "\r\n\0") or not key.replace("_", "").isalnum():
                raise ValueError("Environment settings must be string-valued variable names")
            if (key.startswith(("FLAGCX_DEBUG", "NCCL_DEBUG", "MCCL_DEBUG", "PCCL_DEBUG", "FLAGCX_UNIRUNNER_", "FLAGCX_PERF_", "FLAGCX_CI_EXPECT_"))
                    or key in (*VISIBLE_ENVS, "FLAGCX_USE_HETERO_COMM", "FLAGCX_USE_HOST_COMM",
                               "FLAGCX_CLUSTER_SPLIT_LIST", "FLAGCX_HOSTID", "NCCL_HOSTID", "MCCL_HOSTID", "PCCL_HOSTID", "FLAGCX_INTERSERVER_ROUTE_FILE")):
                # EXPECT_NET_ADAPTOR is the one platform-level assertion.
                if key != "FLAGCX_CI_EXPECT_NET_ADAPTOR":
                    raise ValueError(f"Platform environment cannot override case identity: {key}")
    binding = config.get("network_binding", {})
    if binding.get("strategy") not in {"explicit", "pci_distance", "topology"} or not binding.get("hca_pattern"):
        raise ValueError("Explicit network binding policy is required")
    re.compile(binding["hca_pattern"])
    pools = binding.get("node_hcas")
    if pools is not None:
        if (binding["strategy"] != "topology"
                or not valid_hca_pools(pools, binding.get("hca_prefix", ""))):
            raise ValueError("node_hcas requires two disjoint nonempty HCA name pools")
    for key in ("verify_routes", "require_native_rdma", "align_native_rails", "align_native_graphs"):
        if type(binding.get(key, False)) is not bool:
            raise ValueError(f"{key} must be boolean")
    if binding.get("verify_routes") and pools is None:
        raise ValueError("Verified routes require disjoint node_hcas")
    if binding.get('align_native_rails') and (platform != 'hygon'
            or not binding.get('verify_routes') or not binding.get('require_native_rdma')
            or not config.get('info_diagnostics')):
        raise ValueError('Native rail alignment requires Hygon verified routes and INFO diagnostics')
    if binding.get('align_native_graphs') and not binding.get('align_native_rails'):
        raise ValueError('Native graph alignment requires verified native rails')
    if binding.get('align_native_graphs') and any(
            k in values for values in [config.get('environment', {}), *config.get('node_environment', [{}, {}])]
            for k in ('NCCL_GRAPH_FILE', 'NCCL_GRAPH_DUMP_FILE', 'NCCL_GRAPH_DUMP_FILE_RANK')):
        raise ValueError('Native graph settings are managed by the verified graph pipeline')
    if config.get("verified_route_file", "verified-routes.xml") != "verified-routes.xml":
        raise ValueError("Verified route artifact must be verified-routes.xml")
    if binding["strategy"] == "topology":
        if (not isinstance(binding.get("hca_prefix"), str)
                or not re.fullmatch(r"[A-Za-z0-9_]+", binding["hca_prefix"])):
            raise ValueError("Topology selection requires a plain HCA prefix")
        overrides = [config.get("environment", {}), *config.get("node_environment", [{}, {}])]
        if any(key in values for values in overrides for key in
               ("FLAGCX_IB_HCA", "NCCL_IB_HCA", "MCCL_IB_HCA", "PCCL_IB_HCA", "ACCL_USE_NICS")):
            raise ValueError("Topology HCA prefix cannot be overridden by platform/node environment")
    mpi_env = binding.get("mpi_environment", {})
    if (not isinstance(mpi_env, dict) or set(mpi_env) - {"OMPI_MCA_pml", "OMPI_MCA_btl", "OMPI_MCA_osc"}
            or any(not isinstance(v, str) or any(c in v for c in "\r\n\0") for v in mpi_env.values())):
        raise ValueError("Invalid MPI control-transport configuration")
    if len(config.get("node_environment", [{}, {}])) != 2:
        raise ValueError("node_environment needs exactly two maps")


def make_manifest(platform, config, profile="full", topology="both", commit="unknown", orchestration="auto"):
    if orchestration not in {"auto", "legacy", "topology"}:
        raise ValueError("Unknown orchestration")
    if orchestration == "legacy":
        config = deepcopy(config)
        config.pop("topology_profiles", None)
        config.pop("profile_configs", None)
    if orchestration == "topology" and not config.get("topology_profiles"):
        raise ValueError("Topology orchestration requires configured device profiles")
    validate_config(platform, config)
    if profile not in {"full", "smoke"} or topology not in (*TOPOLOGIES, "both"):
        raise ValueError("Unknown profile/topology")
    definitions = json.loads((ROOT / ".github/configs/unirunner_perf_cases.yml").read_text())["algorithms"]
    if len(definitions) != 5 or {a["selector"] for a in definitions} != SELECTORS:
        raise ValueError("The suite definition must contain exactly five algorithms")
    sizes = [1 << exponent for exponent in range(16, 33)] if profile == "full" else [65536, 1048576, 4194304]
    # Both profiles use smoke sampling; full only expands the size coverage.
    repeats = 1
    runs, exclusions = [], []
    for topo in TOPOLOGIES if topology == "both" else (topology,):
        allowed = []
        for algorithm in definitions:
            capability = config["perf_cases"][str(algorithm["selector"])][topo]
            if capability["status"] in {"candidate", "supported"}:
                allowed.append(algorithm)
            else:
                exclusions.append(dict(topology=topo, selector=algorithm["selector"], **capability))
        if not allowed:
            # An explicitly unsupported topology must not prevent the same
            # platform's supported topology from running.
            continue
        profiles = config.get("topology_profiles", {}).get(topo)
        def with_profile(algorithm):
            if not profiles:
                return dict(algorithm)
            name, entry = next((n, e) for n, e in profiles.items()
                               if algorithm["selector"] in e["selectors"])
            env = dict(algorithm["environment"])
            # Topology groups are structural, not a GROUPSIZE parameter sweep.
            env.pop("FLAGCX_UNIRUNNER_GROUPSIZE", None)
            env.pop("FLAGCX_UNIRUNNER_LOCAL_NSLICES", None)
            return dict(algorithm, environment=env, device_profile=name, devices=entry["devices"],
                        variant="topology-v1")
        allowed = [with_profile(a) for a in allowed]
        native_keys = sorted({(a.get("device_profile", ""), a["collective"]) for a in allowed})
        natives = []
        for name, op in native_keys:
            native = dict(selector=None, name="native", collective=op, binary=f"perf_{op}", environment={})
            if profiles:
                native.update(device_profile=name, devices=profiles[name]["devices"], variant="native")
            natives.append(native)
        sequence = [("homo", a) for a in natives] + [("uni", a) for a in allowed]
        for repeat in range(repeats):
            # Complete one baseline/algorithm's entire size scan before the
            # next one, so a late GroupedAG failure cannot hide earlier scans.
            for runner, algorithm in sequence:
                for size in sizes:
                    selector = algorithm["selector"]
                    key = str(selector) if selector is not None else algorithm["collective"]
                    if profiles:
                        key += "-" + algorithm["device_profile"]
                    runs.append(dict(case_id=f"{topo}-{runner}-{key}-{size}-r{repeat}",
                                     runner=runner, topology=topo, comm_bytes=size,
                                     repeat=repeat, warmup=20, iterations=5,
                                     simulated_nodes=1 if topo == "intra" else 2,
                                     dtype="float32", op="sum" if algorithm["collective"] == "allreduce" else None,
                                     input_bytes=size if algorithm["collective"] == "allreduce" else size // 8,
                                     output_bytes=size, buffer="out-of-place", registration=0,
                                     **algorithm))
                    runs[-1]['prepared_resources'] = bool(profiles and runner == 'uni' and selector in (4, 6, 7))
                    runs[-1]['prepared_groups'] = bool(
                        runner == 'uni' and (runs[-1]['prepared_resources'] or
                                             (selector == 8 and platform in ('mthreads', 'ppu'))))
    if not runs:
        raise ValueError(f"{platform} has no runnable algorithms for the requested topology")
    resolved = config.get("resolved_network_binding")
    if resolved:
        for run in runs:
            if run["topology"] == "simulated-2x4":
                run["network_binding"] = resolved["nodes"]
    return dict(schema_version=2, platform=platform, commit=commit, profile=profile,
                orchestration="topology" if config.get("topology_profiles") else "legacy",
                config=config, sizes=sizes, repeats=repeats, runs=runs, exclusions=exclusions)


def clean_environment(environ):
    result = dict(environ)
    for key in list(result):
        native_override = any(key == prefix + suffix for prefix in ("NCCL", "MCCL", "PCCL")
                              for suffix in ("_ALGO", "_PROTO", "_NET", "_NET_PLUGIN", "_IB_HCA", "_IB_DISABLE", "_P2P_DISABLE", "_SHM_DISABLE", "_NVLS_ENABLE", "_GRAPH_FILE", "_GRAPH_DUMP_FILE", "_GRAPH_DUMP_FILE_RANK"))
        if (native_override or key.startswith(("FLAGCX_DEBUG", "NCCL_DEBUG", "MCCL_DEBUG", "PCCL_DEBUG", "FLAGCX_UNIRUNNER_", "FLAGCX_CI_EXPECT_", "FLAGCX_PERF_"))
                or key in (*VISIBLE_ENVS, "FLAGCX_USE_HETERO_COMM", "FLAGCX_USE_HOST_COMM",
                           "FLAGCX_CLUSTER_SPLIT_LIST", "FLAGCX_IB_HCA", "FLAGCX_P2P_DISABLE", "FLAGCX_P2P_TRANSPORT", "FLAGCX_HOSTID",
                           "NCCL_HOSTID", "MCCL_HOSTID", "PCCL_HOSTID", "FLAGCX_USE_TUNER",
                           "FLAGCX_CUSTOM_OP_ENABLE", "ACCL_USE_NICS", "FLAGCX_INTERSERVER_ROUTE_FILE")):
            result.pop(key)
    return result


def launch_environment(run, manifest, environ):
    env = clean_environment(environ)
    if run["topology"] == "simulated-2x4":
        env.update(manifest["config"]["network_binding"].get("mpi_environment", {}))
    return env


def command_for(run, manifest, output_dir, root=ROOT, bootstrap=False, diagnostic=False, *, artifact_root=None):
    config = profile_config(manifest["config"], run["topology"], run.get("device_profile", ""))
    config["devices"] = run.get("devices", config["devices"])
    artifact_root = artifact_root or (output_dir.parent if output_dir.name == run['case_id'] else output_dir)
    binary = root / "test/perf/host_api/build/bin" / run["binary"]
    args = ["-b", str(run["comm_bytes"]), "-e", str(run["comm_bytes"]), "-f", "2",
            "-d", "float32", "-o", "sum", "-R", "0", "-p", "0", "-v", "1",
            "-w", str(run["warmup"]), "-n", str(run["iterations"])]
    if bootstrap:
        binary = root / "test/perf/host_api/build/bin/perf_topology"
        args = ["--mpi"]
    command = ["bash", str(root / ".github/scripts/ci/run_mpi_with_timeout.sh"), "--allow-run-as-root", "--bind-to", "none"]
    groups = [config["devices"]] if run["topology"] == "intra" else [config["devices"][:4], config["devices"][4:]]
    for node, devices in enumerate(groups):
        if node:
            command.append(":")
        host = f"flagcx-perf-node{node}"
        env = dict(config.get("environment", {}))
        env.update(config.get("node_environment", [{}, {}])[node])
        env.update({config["visible_env"]: ",".join(map(str, devices)),
                    "FLAGCX_HOSTID": host, "NCCL_HOSTID": host, "MCCL_HOSTID": host,
                    "PCCL_HOSTID": host, "FLAGCX_PERF_SUITE": "1",
                    "FLAGCX_PERF_TOPOLOGY": run["topology"], "FLAGCX_PERF_RUNNER": run["runner"],
                    "FLAGCX_PERF_COLLECTIVE": run["collective"],
                    "FLAGCX_PERF_SELECTOR": str(run["selector"]) if run["selector"] is not None else "-1",
                    "FLAGCX_USE_TUNER": "0", "FLAGCX_CUSTOM_OP_ENABLE": "0",
                    "FLAGCX_MEM_ENABLE": "1", "FLAGCX_VMM_ENABLE": "0", "FLAGCX_P2P_DISABLE": "0",
                    "FLAGCX_DEBUG": "NONE",
                    "FLAGCX_IB_DISABLE": "0"})
        for prefix in ("NCCL", "MCCL", "PCCL"):
            # Retain error reporting, overriding SDK config-file INFO defaults.
            env[prefix + "_DEBUG"] = "WARN"
            env[prefix + "_IB_DISABLE"] = "0"
            hca = env.get("FLAGCX_IB_HCA", os.environ.get("FLAGCX_IB_HCA"))
            if hca:
                env.setdefault(prefix + "_IB_HCA", hca)
        probe = config.get("native_network_probe", {})
        env["FLAGCX_PERF_NATIVE_PROBE"] = probe.get("provider", "unavailable")
        policy = config["network_binding"]
        if policy["strategy"] == "topology":
            # Select within a family prefix or an explicitly configured node
            # pool. Exact pool names prevent shca_1 from also matching shca_10.
            pool = policy.get("node_hcas", [None, None])[node] if run["topology"] != "intra" else None
            for prefix in ("FLAGCX", "NCCL", "MCCL", "PCCL"):
                env[prefix + "_IB_HCA"] = "=" + ",".join(pool) if pool else policy["hca_prefix"]
            route = config.get("verified_route_file")
            if route and run["runner"] == "uni" and not bootstrap:
                env["FLAGCX_INTERSERVER_ROUTE_FILE"] = str((artifact_root / route).resolve())
            if policy.get('require_native_rdma'):
                env['NCCL_NET_PLUGIN'] = 'shca'
            if (config.get('native_rails') and run['runner'] == 'homo'
                    and run['topology'] == 'simulated-2x4' and not bootstrap):
                library = (artifact_root / config['native_rail_plugin']).resolve()
                env.update(NCCL_NET_PLUGIN='flagcx_rail', NCCL_NET='FlagCX_SHCA_Rails_v8',
                           FLAGCX_PERF_SHCA_VENDOR=config['native_rail_vendor'],
                           FLAGCX_PERF_SHCA_RAILS=','.join(
                               f"{p['hca']}:{p['port']}:{p['guid']}" for p in config['native_rails'][node]),
                           LD_LIBRARY_PATH=str(library.parent)+':'+os.environ.get('LD_LIBRARY_PATH', ''))
                if config.get('native_graph_files'):
                    env['NCCL_GRAPH_FILE'] = str((artifact_root / config['native_graph_files'][node]).resolve())
                if config.get('native_graph_dump'):
                    env['NCCL_GRAPH_DUMP_FILE'] = str((artifact_root / config['native_graph_dump'][node]).resolve())
                    env['NCCL_GRAPH_DUMP_FILE_RANK'] = str(node * 4)
            resolved = config.get("resolved_network_binding")
            if manifest["platform"] == "ppu" and (pool or resolved):
                # Local ACCL communication also consumes explicit device
                # names, even when no simulated-node NET preflight is needed.
                env["ACCL_USE_NICS"] = ",".join(pool or dict.fromkeys(c["hca"] for c in resolved["candidates"]))
        binding = config.get("resolved_network_binding") if run["topology"] == "simulated-2x4" else None
        if binding:
            selected = binding["nodes"][node]
            if policy["strategy"] == "topology":
                ports = selected["hcas"]
                if pool:
                    ports = [p for p in ports if p["hca"] in pool]
            else:
                hca = f"={selected['hca']}:{selected['port']}"
                env["FLAGCX_IB_HCA"] = hca
                for prefix in ("NCCL", "MCCL", "PCCL"):
                    env[prefix + "_IB_HCA"] = hca
                if manifest["platform"] == "ppu":
                    env["ACCL_USE_NICS"] = selected["hca"]
                ports = binding["nodes"]
            env["FLAGCX_PERF_PROBE_HCAS"] = "=" + ",".join(
                dict.fromkeys(f"{p['hca']}:{p['port']}" for p in ports))
        if run["topology"] == "simulated-2x4":
            env.update(config["network_binding"].get("mpi_environment", {}))
        if run["runner"] == "uni":
            env.update({"FLAGCX_USE_HETERO_COMM": "1", "FLAGCX_CLUSTER_SPLIT_LIST": "2",
                        "FLAGCX_UNIRUNNER_ALGO": str(run["selector"]),
                        "FLAGCX_CI_EXPECT_RUNNER_MODE": "HYBRID",
                        "FLAGCX_CI_EXPECT_UNIRUNNER_KERNEL": "1",
                        "FLAGCX_CI_EXPECT_STREAM_VALUE": "1"})
            env.update(run["environment"])
            if config.get("topology_file") and not bootstrap:
                env["FLAGCX_UNIRUNNER_TOPOLOGY_FILE"] = str((artifact_root / config["topology_file"]).resolve())
                if run["selector"] in (4, 6, 7):
                    env["FLAGCX_UNIRUNNER_ALGO_PATH"] = str((output_dir / "topology-dag").resolve())
        else:
            env["FLAGCX_CI_EXPECT_RUNNER_MODE"] = "HOMO"
        if diagnostic:
            env["FLAGCX_PERF_INFO_DIAGNOSTIC"] = "1"
            env["FLAGCX_DEBUG"] = "INFO"
            env["FLAGCX_DEBUG_SUBSYS"] = "INIT,NET,GRAPH,P2P,UNIRUNNER"
            for prefix in ("NCCL", "MCCL", "PCCL"):
                env[prefix + "_DEBUG"] = "INFO"
                env[prefix + "_DEBUG_SUBSYS"] = "INIT,NET,GRAPH"
        command += ["-np", str(len(devices))]
        for key, value in sorted(env.items()):
            command += ["-x", f"{key}={value}"]
        command += ["bash", str(root / ".github/scripts/ci/run_unirunner_perf_rank.sh"),
                    run["topology"], host, str(binary), *args]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True, choices=sorted(PLATFORMS))
    parser.add_argument("--config-json", type=Path, help="Exported unirunner_perf platform object")
    parser.add_argument("--profile", choices=("full", "smoke"), default="full")
    parser.add_argument("--topology", choices=(*TOPOLOGIES, "both"), default="both")
    parser.add_argument("--commit", default="unknown")
    parser.add_argument("--orchestration", choices=("auto", "legacy", "topology"), default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config_json.read_text() if args.config_json else os.environ["FLAGCX_CI_UNIRUNNER_CONFIG"])
    result = make_manifest(args.platform, config, args.profile, args.topology, args.commit, args.orchestration)
    data = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(data)
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
