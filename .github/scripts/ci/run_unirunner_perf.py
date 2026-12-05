#!/usr/bin/env python3
"""Execute a manifest in isolated MPI processes; preserve failures and logs."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from check_unirunner_perf_results import summarize, validate_measurement
from unirunner_perf_matrix import ROOT, clean_environment, command_for, make_manifest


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
            log = directory / "mpi.log"
            command = command_for(run, manifest, directory)
            (directory / "command.json").write_text(json.dumps(command, indent=2) + "\n")
            env = clean_environment(os.environ)
            env.update(FLAGCX_CI_TEST_MAX_ATTEMPTS="1", FLAGCX_CI_MPI_TIMEOUT="15m",
                       FLAGCX_CI_MPI_LABEL=f"unirunner-perf {run['case_id']}")
            record = dict(run, platform=manifest["platform"], commit=manifest["commit"],
                          profile=manifest["profile"], schema_version=2, log=log.relative_to(output).as_posix(), status="FAIL")
            try:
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
                record.update(measured, selector=run["selector"], status="PASS",
                              qualification="validated_by_this_run")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--profile", choices=("full", "smoke"), default="full")
    parser.add_argument("--topology", choices=("intra", "simulated-2x4", "both"), default="both")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = json.loads(os.environ["FLAGCX_CI_UNIRUNNER_CONFIG"])
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = make_manifest(args.platform, config, args.profile, args.topology, commit)
    if args.dry_run:
        print(json.dumps(manifest, indent=2))
        return 0
    return execute(manifest, args.output.resolve())


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as error:
        print(f"UniRunner performance failed: {error}", file=sys.stderr)
        sys.exit(1)
