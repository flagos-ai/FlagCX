#!/usr/bin/env python3
"""Execute a manifest in isolated MPI processes; preserve failures and logs."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from check_unirunner_perf_results import summarize, validate_measurement, validate_info_diagnostic, validate_native_rdma_log
from unirunner_perf_matrix import ROOT, clean_environment, command_for, make_manifest, launch_environment


def run_info_diagnostic(run, manifest, directory, output, invoke=subprocess.run):
    """A separate process group; its INFO timing is never a baseline/sample."""
    diagnostic_run = dict(run, iterations=1)
    command = command_for(diagnostic_run, manifest, directory, diagnostic=True, artifact_root=output)
    command_path, log = directory / "diagnostic.command.json", directory / "diagnostic.log"
    command_path.write_text(json.dumps(command, indent=2) + "\n")
    record = dict(status="FAIL", logging="INFO", warmup=run["warmup"], iterations=1,
                  exit_code=None, command=command_path.relative_to(output).as_posix(),
                  log=log.relative_to(output).as_posix())
    env = launch_environment(run, manifest, os.environ)
    env.update(FLAGCX_CI_TEST_MAX_ATTEMPTS="1", FLAGCX_CI_MPI_TIMEOUT="15m",
               FLAGCX_CI_MPI_LABEL=f"unirunner-perf INFO diagnostic {run['case_id']}")
    try:
        with log.open("w") as handle:
            completed = invoke(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
        record["exit_code"] = completed.returncode
        if completed.returncode:
            raise ValueError(f"INFO diagnostic MPI exited {completed.returncode}")
        record["status"] = "PASS"
        validate_info_diagnostic(run, record, output,
                                 native_rails=manifest['config'].get('native_rails'),
                                 native_graph_config=manifest['config'])
        if manifest['config'].get('profile_configs'):
            from unirunner_perf_topology import validate_topology_evidence
            validate_topology_evidence(run, manifest, output, log.read_text(errors='replace'), diagnostic=True)
    except (OSError, ValueError) as error:
        record.update(status="FAIL", reason=str(error))
        if log.exists():
            print("\n".join(log.read_text(errors="replace").splitlines()[-80:]), flush=True)
    (directory / "diagnostic.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(f"[UNIRUNNER PERF] {run['case_id']}: separate INFO diagnostic {record['status']}", flush=True)
    return record


def execute(manifest, output, invoke=subprocess.run):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "manifest.json").open("x") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    records = []
    with (output / "results.jsonl").open("x") as results:
        for run in manifest["runs"]:
            directory = output / run["case_id"]
            directory.mkdir()
            if (run["runner"] == "uni" and run["selector"] in (4, 6, 7)
                    and manifest["config"].get("topology_profiles")):
                from unirunner_perf_topology import write_topology_dag
                write_topology_dag(run, manifest, directory)
            log = directory / "mpi.log"
            command = command_for(run, manifest, directory)
            (directory / "command.json").write_text(json.dumps(command, indent=2) + "\n")
            env = launch_environment(run, manifest, os.environ)
            env.update(FLAGCX_CI_TEST_MAX_ATTEMPTS="1", FLAGCX_CI_MPI_TIMEOUT="15m",
                       FLAGCX_CI_MPI_LABEL=f"unirunner-perf {run['case_id']}")
            record = dict(run, platform=manifest["platform"], commit=manifest["commit"],
                          profile=manifest["profile"], schema_version=2, log=log.relative_to(output).as_posix(), status="FAIL")
            try:
                if manifest["config"].get("info_diagnostics", False):
                    diagnostic = run_info_diagnostic(run, manifest, directory, output, invoke)
                    record["info_diagnostic"] = diagnostic
                    if (manifest['config']['network_binding'].get('align_native_rails')
                            and run['selector'] == 7 and run['topology'] == 'simulated-2x4'
                            and run['comm_bytes'] == 65536):
                        # Qualify GroupedAG when its scan is reached, never
                        # before the preceding algorithms (including P2pAG).
                        qualification = output/'groupedag-preflight'
                        qualification.mkdir(exist_ok=True)
                        (qualification/'diagnostic.json').write_text(
                            json.dumps(diagnostic, indent=2, allow_nan=False)+'\n')
                    if diagnostic["status"] != "PASS":
                        record.update(failure_phase="info_diagnostic", log=diagnostic["log"],
                                      exit_code=diagnostic["exit_code"])
                        raise ValueError(diagnostic["reason"])
                with log.open("w") as handle:
                    completed = invoke(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
                record["exit_code"] = completed.returncode
                text = log.read_text(errors="replace")
                for line in text.splitlines():
                    if line.startswith(("Comm size:", "FLAGCX_PERF_RESULT ")):
                        print(line, flush=True)
                if completed.returncode:
                    print("\n".join(text.splitlines()[-80:]), flush=True)
                if completed.returncode:
                    raise ValueError(f"MPI exited {completed.returncode}")
                measured = validate_measurement(run, text)
                if manifest['config'].get('topology_profiles'):
                    from unirunner_perf_topology import validate_topology_evidence
                    validate_topology_evidence(run, manifest, output, text)
                record.update(measured, selector=run["selector"], status="PASS",
                              qualification="validated_by_this_run")
                if run["topology"] == "simulated-2x4" and "network_diagnostic" in measured:
                    diagnostic = measured["network_diagnostic"]
                    print(f"[UNIRUNNER PERF] {run['case_id']}: network counters {diagnostic['status']}: {diagnostic['reason']}", flush=True)
            except (OSError, ValueError) as error:
                record["reason"] = str(error)
            records.append(record)
            results.write(json.dumps(record, allow_nan=False) + "\n")
            results.flush()
            print(f"[UNIRUNNER PERF] {run['case_id']}: {record['status']}", flush=True)
            # Never submit more GPU work after a failed MPI invocation; cleanup
            # or device completion may not be safe. Missing cases remain errors.
            if record["status"] != "PASS":
                break
    errors = summarize(manifest, records, output, artifact_root=output)
    print((output / "summary.md").read_text(), flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as handle:
            handle.write((output / "summary.md").read_text())
    return int(bool(errors))


def bootstrap_network(manifest, output, invoke=subprocess.run):
    run = next((run for run in manifest["runs"] if run["topology"] == "simulated-2x4"), None)
    if run is None:
        return
    env = launch_environment(run, manifest, os.environ)
    env.update(FLAGCX_CI_MPI_TIMEOUT="60s", FLAGCX_CI_TEST_MAX_ATTEMPTS="1",
               FLAGCX_CI_MPI_LABEL="unirunner-perf MPI bootstrap")
    command = command_for(run, manifest, output, bootstrap=True)
    (output / "mpi-bootstrap.command.json").write_text(json.dumps(dict(
        command=command, launcher_overrides=manifest["config"]["network_binding"].get("mpi_environment", {})), indent=2) + "\n")
    with (output / "mpi-bootstrap.log").open("w") as handle:
        completed = invoke(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise ValueError(f"MPI bootstrap failed before benchmarking: exit {completed.returncode}; see mpi-bootstrap.log")
    import re
    text = (output / "mpi-bootstrap.log").read_text(errors="replace")
    ranks = [json.loads(record) for record in re.findall(r"FLAGCX_PERF_BOOTSTRAP (\{[^\n]+\})", text)]
    if (len(ranks) != 8 or {r.get("rank") for r in ranks} != set(range(8))
            or any(r.get("ranks") != 8 or r.get("hostname") != f"flagcx-perf-node{r['rank'] // 4}" for r in ranks)):
        raise ValueError("MPI bootstrap did not establish the requested eight-rank/two-host mapping")


def verify_native_network(manifest, output, invoke=subprocess.run):
    """Check native operations before a full scan; NIC counters are diagnostic."""
    for operation in ("allreduce", "allgather"):
        template = next((r for r in manifest["runs"] if r["runner"] == "homo"
                         and r["topology"] == "simulated-2x4" and r["collective"] == operation), None)
        if template is None:
            continue
        run = dict(template, comm_bytes=65536, warmup=2, iterations=1)
        info = manifest["config"].get("info_diagnostics", False)
        command = command_for(run, manifest, output, diagnostic=info)
        env = launch_environment(run, manifest, os.environ)
        env.update(FLAGCX_CI_MPI_TIMEOUT="2m", FLAGCX_CI_TEST_MAX_ATTEMPTS="1",
                   FLAGCX_CI_MPI_LABEL=f"unirunner-perf bound native {operation} preflight")
        (output / f"network-preflight-{operation}.command.json").write_text(json.dumps(dict(
            command=command, launcher_overrides=manifest["config"]["network_binding"].get("mpi_environment", {})), indent=2) + "\n")
        log = output / f"network-preflight-{operation}.log"
        try:
            with log.open("w") as handle:
                completed = invoke(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
            text = log.read_text(errors='replace')
            rail_error = None
            rails = manifest['config'].get('native_rails') or manifest['config'].get('native_single_rail')
            if rails:
                from unirunner_perf_native_rails import channel_report
                report = channel_report(text, rails, wrapper='native_rails' in manifest['config'])
                (output / f'network-preflight-{operation}.rails.json').write_text(json.dumps(report, indent=2)+'\n')
                if report['status'] != 'PASS':
                    rail_error = '; '.join(report['errors'][:4])
            if manifest['config'].get('native_graph_files'):
                from unirunner_perf_native_graphs import validate_case_graphs
                try:
                    validate_case_graphs(text, manifest['config'], output)
                except ValueError as error:
                    rail_error = (rail_error+'; ' if rail_error else '')+str(error)
            if completed.returncode:
                raise ValueError(f"Native {operation} preflight exited {completed.returncode}"
                                 + (f'; rail validation: {rail_error}' if rail_error else ''))
            if rail_error:
                raise ValueError(rail_error)
            measured = validate_measurement(run, text, allow_library_logs=info)
            if manifest['config']['network_binding'].get('require_native_rdma'):
                validate_native_rdma_log(log.read_text(errors='replace'))
            diagnostic = measured["network_diagnostic"]
            print(f"[UNIRUNNER PERF] Native {operation} preflight PASS; network counters {diagnostic['status']}: {diagnostic['reason']}", flush=True)
            (output / f"network-preflight-{operation}.json").write_text(json.dumps(
                dict(status="PASS", log=log.name, logging="INFO" if info else "NONE",
                     exit_code=0, comparison_sample=False, measurement=measured), indent=2, allow_nan=False) + "\n")
        except (OSError, ValueError) as error:
            (output / "network-preflight-failure.json").write_text(json.dumps(
                dict(status="FAIL", collective=operation, reason=str(error), log=log.name), indent=2) + "\n")
            raise ValueError(f"Bound network preflight failed: {error}; see {log.name}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--profile", choices=("full", "smoke"), default="full")
    parser.add_argument("--topology", choices=("intra", "simulated-2x4", "both"), default="both")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--orchestration", choices=("auto", "legacy", "topology"), default="auto")
    args = parser.parse_args()
    config = json.loads(os.environ["FLAGCX_CI_UNIRUNNER_CONFIG"])
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = make_manifest(args.platform, config, args.profile, args.topology, commit, args.orchestration)
    config = manifest['config']
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return 0
    output = args.output.resolve()
    if any((output / name).exists() for name in ("manifest.json", "results.jsonl", "gpu-inventory.log", "mpi-bootstrap.log", "topology", "ppu-topology.log")):
        raise FileExistsError("Use a fresh performance results directory; existing measurement/preflight data found")
    network_runs = any(run["topology"] == "simulated-2x4" for run in manifest["runs"])
    if config.get("topology_profiles"):
        from unirunner_perf_topology import prepare_profiles
        output.mkdir(parents=True, exist_ok=True)
        if network_runs:
            bootstrap_network(manifest, output)
        manifest = prepare_profiles(manifest, output)
        if network_runs:
            verify_native_network(manifest, output)
        return execute(manifest, output)
    # PPU's local ACCL/BAREX path also needs an expanded device-name pool;
    # collecting it does not turn an intra run into a network preflight.
    if network_runs or args.platform == "ppu":
        from unirunner_perf_network import prepare_network_config
        config = prepare_network_config(config, output, ROOT, clean_environment(os.environ))
        manifest = make_manifest(args.platform, config, args.profile, args.topology, commit)
        (output / "planned-network.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if network_runs:
        bootstrap_network(manifest, output)
        from unirunner_perf_routes import verify_routes
        manifest = verify_routes(manifest, output)
        if manifest['config']['network_binding'].get('require_native_rdma'):
            from prepare_hygon_native_net import prepare
            plugin_env = output / 'native-net-plugin.env'
            align = manifest['config']['network_binding'].get('align_native_rails', False)
            prepare(plugin_env, require_v8=align)
            for line in plugin_env.read_text().splitlines():
                key, value = line.split('=', 1)
                os.environ[key] = value
            if align:
                from unirunner_perf_native_rails import prepare_native_rails, single_rail_manifests
                plugin = json.loads(plugin_env.with_suffix('.json').read_text())['plugin']
                manifest = prepare_native_rails(manifest, output, plugin)
                for rail, single in enumerate(single_rail_manifests(manifest)):
                    directory = output / f'native-single-rail-{rail}'
                    directory.mkdir()
                    verify_native_network(single, directory)
                if manifest['config']['network_binding'].get('align_native_graphs'):
                    from unirunner_perf_native_graphs import prepare_native_graphs
                    manifest = prepare_native_graphs(manifest, output)
        verify_native_network(manifest, output)
    return execute(manifest, output)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
        print(f"UniRunner performance failed: {error}", file=sys.stderr)
        sys.exit(1)
