"""Check benchmark measurements and rank configuration, including every MPI rank and message size."""

from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

from perf_execution import (DEADLINES, EVIDENCE_VERSION, Invocation, check_single_attempt, parse_timeout,
                            read_launch, recover_result, stages, validate_timeout_result)
from perf_plan import (EXPERIMENTAL, MPI_EXPORTS, OPERATIONS, PLATFORMS, REDUCTIONS,
                       benchmark_args, directory, inventory, load_verified_plan, rank_options, write_json)

FLAGCX_NOT_SUPPORTED = 9  # flagcxResult_t in flagcx/include/flagcx.h


def payload(api, size, rank, root):
    """Logical input bytes, output bytes and FP32 count for one four-rank API call."""
    chunk = size // 4
    if api in ("groupStart", "groupEnd"):
        return 0, 0, 0
    if api == "alltoallv":
        # test_alltoallv.cpp sends two chunks to the other same-parity peer.
        return 2 * chunk, 2 * chunk, 2 * chunk // 4
    if api == "alltoall":
        return size, size, chunk // 4
    if api in ("gather", "allgather"):
        return chunk, size if api == "allgather" or rank == root else 0, chunk // 4
    if api in ("scatter", "reducescatter"):
        return size if api == "reducescatter" or rank == root else 0, chunk, chunk // 4
    if api in ("reduce", "send"):
        return size, size if api == "reduce" and rank == root else 0, size // 4
    if api in ("broadcast", "recv"):
        return size if api == "broadcast" and rank == root else 0, size, size // 4
    if api == "allreduce":
        return size, size, size // 4
    raise ValueError(f"unexpected perf API {api}")


def valid_metrics(row, op):
    # The benchmark attaches the whole SendRecv timing to both calls and both group markers.
    elapsed, alg, bus = row["elapsed"], row["alg_bw"], row["bus_bw"]
    if not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in (elapsed, alg, bus)):
        return False
    factor = {"allreduce": 1.5, "broadcast": 1.0, "reduce": 1.0, "sendrecv": 1.0}.get(op, 0.75)
    return (math.isclose(alg, row["bytes"] / 1e9 / elapsed, rel_tol=1e-8)
            and math.isclose(bus, alg * factor, rel_tol=1e-8))


def check_layout(row, rank, count):
    fields = ("sendcounts", "recvcounts", "sdispls", "rdispls")
    if row["api"] != "alltoallv":
        if any(name in row for name in fields):
            raise ValueError("unexpected AlltoAllv layout")
        return
    counts = [count if peer == (rank ^ 2) else 0 for peer in range(4)]
    offsets = [0, 0, count, count] if rank % 2 else [0, count, count, 2 * count]
    for name, expected in zip(fields, (counts, counts, offsets, offsets)):
        if row.get(name) != expected or any(type(n) is not int for n in row[name]):
            raise ValueError(f"rank {rank} invalid AlltoAllv {name}")


def samples(folder, case, invocation):
    key = invocation.key
    _, variant, op = key.split("/")
    forced_net = variant == "forced-net"
    if case["variant"] != variant or case["expected_transport"] != ("NET" if forced_net else None):
        raise ValueError(f"{key}: inconsistent transport plan")
    apis = ("groupStart", "send", "recv", "groupEnd") if op == "sendrecv" else (op,)
    expected = Counter((size, api) for size in case["sizes"] for api in apis)
    # MPI_Allreduce produces one mean per size and root, shared by all ranks
    # and by all four API records of a grouped SendRecv.
    measurements = {}
    async_fields = None
    if len(list(folder.glob("rank-*.jsonl"))) != 4:
        raise ValueError(f"{key}: expected four rank reports")
    for rank in range(4):
        rows = [json.loads(line) for line in
                (folder / f"rank-{rank}.jsonl").read_text().splitlines()]
        if Counter((r["bytes"], r["api"]) for r in rows) != expected:
            raise ValueError(f"{key}: rank {rank} incomplete or duplicate measurements")
        for row in rows:
            invocation.check_sample(row, f"rank-{rank}.jsonl")
            homo = case["runner"] == "HOMO"
            # Each invocation uses one communicator. Its capability must agree
            # across all sizes, ranks and grouped API rows.
            if async_fields is None:
                if (row.get("async_check") == "NOT_SUPPORTED" and homo
                        and case["async_check_policy"] == "allow_not_supported"):
                    async_fields = dict(async_check="NOT_SUPPORTED", async_query_result=FLAGCX_NOT_SUPPORTED,
                                        async_error=None)
                else:
                    async_fields = dict(async_check="PASS", async_query_result=0, async_error=0)
            input_bytes, output_bytes, count = payload(row["api"], row["bytes"], rank, case["root"])
            check_layout(row, rank, count)
            peer = {"send": (rank + 1) % 4, "recv": (rank - 1) % 4}.get(row["api"], -1)
            required = {"rank": rank, "device": rank, "operation": op, "configured_runner": case["runner"],
                        "use_hetero_comm": int(case["runner"] == "UNI"),
                        "cluster_split": None if homo else 2, "p2p_disabled": forced_net,
                        "variant": variant, **async_fields,
                        "clusters": 1 if homo else 2, "cluster_id": 0 if homo else rank // 2,
                        "comm_type": "HOMO" if homo else "HYBRID",
                        "dtype": None if row["api"] in ("groupStart", "groupEnd") else "float32",
                        "red_op": "sum" if op in REDUCTIONS else None, "peer": peer,
                        "iterations": case["iterations"], "root": case["root"],
                        "input_bytes": input_bytes, "output_bytes": output_bytes, "count": count}
            if ({"runner", "hits", "args_observed", "args_mismatches", "transport"}.intersection(row)
                    or row["verified"] is not True or row["device_valid"] is not True
                    or any(k not in row or type(row[k]) is not type(v) or row[k] != v for k, v in required.items())
                    or not valid_metrics(row, op)):
                raise ValueError(f"{key}: invalid rank {rank} sample {row}")
            reference = measurements.setdefault((row["bytes"], row["root"]), row)
            for field in ("elapsed", "alg_bw", "bus_bw"):
                if not math.isclose(row[field], reference[field], rel_tol=1e-8):
                    raise ValueError(
                        f"{key}: bytes={row['bytes']} root={row['root']} rank={rank} api={row['api']} "
                        f"inconsistent {field}={row[field]}, expected {reference[field]} "
                        f"from rank={reference['rank']} api={reference['api']}")


def validate_argv(platform, folder, key, case, plan_id):
    args = json.loads((folder / "argv.json").read_text())
    if (not isinstance(args, list) or not all(isinstance(arg, str) for arg in args)
            or len(args) < 9 or Path(args[0]).name != "run_mpi_with_timeout.sh"
            or args[1:4] != ["-np", "4", "--allow-run-as-root"]):
        raise ValueError("invalid MPI wrapper or rank count in argv.json")
    # The host and container can have different library and debug settings.
    index = 4
    exports = set()
    while index < len(args) and args[index] == "-x":
        if index + 1 >= len(args) or args[index + 1] not in MPI_EXPORTS or args[index + 1] in exports:
            raise ValueError("invalid MPI export in argv.json")
        exports.add(args[index + 1])
        index += 2
    if (args[index:index + 2] != ["python3", "-B"] or index + 2 >= len(args)
            or Path(args[index + 2]).name != "run_perf_rank.py" or "--" not in args):
        raise ValueError("invalid rank entry point in argv.json")
    separator = args.index("--")
    # Docker mounts the host's log root at /ci-logs. Compare explicit options
    # as a complete sequence so duplicate assignments cannot override the plan.
    for sample_dir in (folder, Path("/ci-logs/perf") / platform / key):
        options = rank_options(platform, key, case, sample_dir, plan_id)
        if args[index + 3:separator] == [f"{k}={v}" for k, v in options.items()]:
            break
    else:
        raise ValueError("rank settings in argv.json disagree with the plan")
    op = key.split("/")[-1]
    if (separator + 1 >= len(args) or Path(args[separator + 1]).name != "perf_" + op
            or args[separator + 2:] != benchmark_args(key, case)):
        raise ValueError("benchmark command in argv.json disagrees with the plan")


def validate_attempt_logs(folder, case, policy, deadlines, invocation, *, started_at=None):
    # Regular perf always sets FLAGCX_CI_TEST_MAX_ATTEMPTS=1.
    attempts = [p for p in folder.iterdir() if p.is_dir()]
    if len(attempts) != 1:
        raise ValueError(f"expected one attempt directory, found {len(attempts)}")
    attempt = attempts[0]
    check_single_attempt(attempt)
    if any(attempt.glob("budget-exhausted-*.log")):
        raise ValueError("unexpected budget exhaustion marker for successful invocation")
    timeout = parse_timeout((attempt / "timeout.log").read_text(), policy, deadlines=deadlines,
                            invocation=invocation, started_at=started_at)
    watchdog = attempt / "watchdog-attempt-1.log"
    if (attempt / "timeout-expired-1.log").exists():
        raise ValueError("unexpected timeout-expired-1.log for successful invocation")
    if not watchdog.is_file() or watchdog.stat().st_size:
        raise ValueError("missing or nonempty watchdog-attempt-1.log for successful invocation")
    measured = Counter()
    last_stage = None
    for phase, size in stages(attempt, invocation):
        last_stage = (phase, size)
        if phase == "measure":
            measured[size] += 1
    if not last_stage or measured != Counter(case["sizes"]):
        raise ValueError(f"unexpected measurement counts in attempt-1.log: {dict(measured)}")
    return timeout, last_stage


def validate_pass_record(result, case):
    expected = {"configured_runner": case["runner"], "status": "PASS", "reason": ""}
    for name, value in expected.items():
        if result.get(name) != value:
            raise ValueError(f"invalid PASS field {name}: expected {value!r}")
    if "actual" in result:
        raise ValueError("invalid PASS field actual: runtime dispatch is not observed")
    # JSON false and 0.0 both compare equal to Python's integer zero.
    if type(result.get("exit")) is not int or result["exit"] != 0:
        raise ValueError("PASS requires an integer exit code of 0")
    if result.get("recovered", False) is not False:
        raise ValueError("PASS requires recovered to be absent or false")


def validate_pass_evidence(folder, invocation, case, ip, policy):
    """Read the same evidence independently at launch completion and at the final gate."""
    launch = read_launch(folder, invocation, case, ip)
    validate_argv(invocation.platform, folder, invocation.key, case, invocation.plan_id)
    timeout, (phase, size) = validate_attempt_logs(
        folder, case, policy, launch["deadlines"], invocation, started_at=launch["started_at"])
    samples(folder, case, invocation)
    evidence = dict(timeout, last_stage=phase, last_bytes=size, rank_reports_present=list(range(4)))
    return launch["deadlines"], evidence


def check_shared_deadlines(seen, group, deadlines):
    # A new mode/variant gets its own clock. The parent deadlines, including
    # whether they were set, are inherited by every launch in this plan.
    for name in DEADLINES:
        scope = group if name == "mode" else None
        value = deadlines.get(name)
        expected = seen.setdefault((name, scope), value)
        if value != expected:
            raise ValueError(f"inconsistent {name} deadline: expected {expected!r}, got {value!r}")


def validate_exclusion(folder, case, ip, result, invocation):
    rule = case["exclusion"]
    expected = dict(invocation.record(case, ip), status=rule["status"], reason=rule["reason"])
    if result != expected:
        raise ValueError(f"invalid {rule['status']} record, expected only the planned exclusion fields")
    extras = sorted(p.name for p in folder.iterdir() if p.name != "result.json")
    if extras:
        raise ValueError(f"{rule['status']} case contains unexpected artifacts: {extras}")


def load_result(folder, plan, key, case, *, root=None):
    """Keep saved evidence immutable. Recover only after verifying its origin."""
    path = folder / "result.json"
    plan_id, ip = plan["plan_id"], plan["runner_ip"]
    if path.exists():
        saved = json.loads(path.read_text())
        Invocation(plan["platform"], key, plan_id).check(saved, f"{path.name} ({saved['status']})", case, ip)
        wrapper_skip = saved["status"] == "NOT_RUN" and (
            "budget_checked_at" in saved or (folder / "launch.json").exists())
        if saved["status"] != "TIMEOUT" and not wrapper_skip:
            return saved
    elif case["exclusion"]:
        raise ValueError("missing exclusion result")
    else:
        saved = None

    platform = plan["platform"]
    if (folder / "argv.json").exists():
        validate_argv(platform, folder, key, case, plan_id)
    if root is None:
        root = Path(os.environ["FLAGCX_CI_LOG_DIR"])
    evidence = recover_result(platform, root, key, case, ip, plan["timeout_policy"], plan_id)
    if saved is None:
        folder.mkdir(parents=True, exist_ok=True)
        write_json(path, evidence)
        return evidence
    if saved["status"] == "TIMEOUT":
        validate_timeout_result(saved, evidence)
        # Report only diagnostics supported by the collected artifacts. The
        # saved file and its verified exit status remain untouched.
        for name in ("last_stage", "last_bytes", "rank_reports_present", "truncated_rank_reports"):
            saved.pop(name, None)
            if name in evidence:
                saved[name] = evidence[name]
        return saved
    if saved.get("recovered") is not True:
        evidence.pop("recovered")
        evidence["exit"] = 124
    if "budget_checked_at" not in evidence or saved != evidence:
        raise ValueError("unconfirmed pre-launch budget exhaustion")
    return saved


def validation_root(platform):
    root = Path(os.environ["FLAGCX_CI_LOG_DIR"])
    attempts = root / f"{platform}-perf-attempts"
    if not attempts.exists() and not attempts.is_symlink():
        return root
    if attempts.is_symlink() or directory(platform, root).exists():
        raise ValueError("ambiguous perf evidence directories")
    # Never search for an older successful plan if the last launch failed.
    last = (attempts / "last-attempt").read_text().strip()
    if last not in ("1", "2") or (last == "1" and (attempts / "attempt-2").exists()):
        raise ValueError("invalid last perf attempt")
    selected = attempts / f"attempt-{last}"
    if selected.is_symlink() or not selected.is_dir():
        raise ValueError("missing or invalid perf attempt directory")
    return selected


def validate(platform):
    # This step also runs after failed initialization. Never recover into an old run.
    try:
        root = validation_root(platform)
        folder = directory(platform, root)
        plan = load_verified_plan(platform, root=root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        publish([f"### Perf · {platform}", f"**FAIL** · {exc}", "Existing perf evidence preserved."])
        return 1

    ip = plan["runner_ip"]
    plan_id = plan["plan_id"]
    cases = plan["cases"]
    errors = []
    # Interrupted launches can leave an operation directory without a result.
    # Also reject result files misplaced above or below the operation level.
    observed = {str(p.relative_to(folder)) for p in folder.glob("*/*/*") if p.is_dir()}
    observed.update(str(p.parent.relative_to(folder)) for p in folder.rglob("result.json"))
    unexpected = observed - cases.keys()
    if unexpected:
        errors.append(f"unexpected operation directories or results: {sorted(unexpected)}")
    groups = {}
    summary = [f"### Perf · {platform} · {plan['runner_name']} · {ip}",
               f"Checkout `{plan.get('checkout_sha') or 'local'}`", "",
               f"Plan `{plan_id}`", "Runner coverage is based on rank configuration and topology.", "",
               "| Mode / variant | Passed / required | Exceptions | Failed |",
               "|---|---:|---:|---:|"]
    details = []
    shared_deadlines = {}
    for key, case in cases.items():
        group = key.rsplit("/", 1)[0]
        counts = groups.setdefault(group, Counter())
        exclusion = case["exclusion"]
        counts["required"] += int(not exclusion)
        try:
            operation = folder / key
            result = load_result(operation, plan, key, case, root=root)
            status = result["status"]
            if exclusion:
                validate_exclusion(operation, case, ip, result, Invocation(platform, key, plan_id))
                counts["excluded"] += 1
                details.append(f"- {key} · {status} · {result['reason']}")
            elif status == "PASS":
                validate_pass_record(result, case)
                deadlines, evidence = validate_pass_evidence(
                    operation, Invocation(platform, key, plan_id), case, ip, plan["timeout_policy"])
                for name, expected in evidence.items():
                    actual = result.get(name)
                    if (type(actual) is not type(expected) or actual != expected
                            or (name == "rank_reports_present" and any(type(rank) is not int for rank in actual))):
                        raise ValueError(f"PASS evidence mismatch for {name}")
                check_shared_deadlines(shared_deadlines, group, deadlines)
                counts["passed"] += 1
            else:
                detail = " ".join(f"{k}={result[k]}" for k in
                                  ("last_stage", "last_bytes", "timeout_source", "watchdog_scope",
                                   "rank_reports_present", "truncated_rank_reports")
                                  if k in result)
                raise ValueError(f"{status} {result.get('reason', '')} {detail}".strip())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            counts["failed"] += 1
            errors.append(f"{key}: {exc}")
    for group, counts in groups.items():
        progress = f"{counts['passed']} / {counts['required']}" if counts["required"] else "BLOCKED"
        summary.append(f"| {group} | {progress} | {counts['excluded']} | {counts['failed']} |")
    if not any(groups[f"{m}/default"]["passed"] for m in OPERATIONS):
        errors.append("no successful baseline operations")
    status = "FAIL" if errors else ("PARTIAL" if details else "PASS")
    relative = folder.relative_to(os.environ["FLAGCX_CI_LOG_DIR"])
    summary += ["", f"**{status}** · logs under `{relative}/<mode>/<variant>/<operation>/`",
                *details, *["- " + e for e in errors]]
    write_json(folder / "summary.json", {"evidence_version": EVIDENCE_VERSION, "status": status,
                                        "runner_ip": ip, "plan_id": plan_id,
                                        "run_id": plan["run_id"], "attempt": plan["attempt"],
                                        "checkout_sha": plan.get("checkout_sha"), "groups": groups, "errors": errors})
    publish(summary)
    if errors:
        return 1
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print("coverage=" + json.dumps(groups, separators=(",", ":")), file=output)
    return 0


def publish(lines):
    print("\n".join(lines))
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            print("\n".join(lines), file=out)


def gate(selected, needs):
    if not isinstance(selected, list) or not set(selected) <= set(PLATFORMS):
        raise ValueError("invalid performance platform selection")
    if selected and needs["load-hardware-container-configs"]["result"] != "success":
        raise ValueError("hardware configuration failed")
    lines = ["### Selected perf jobs", "| Platform | Homo | Hybrid | UniRunner | Experimental |",
             "|---|---|---|---|---|"]
    configs = needs["load-hardware-container-configs"]["outputs"] if selected else {}
    for platform in selected:
        job = needs[f"perf-test-{platform}"]
        if job["result"] != "success":
            raise ValueError(f"{platform} perf job: {job['result']}")
        coverage = job.get("outputs", {}).get("coverage")
        if not coverage:
            raise ValueError(f"{platform}: missing perf validation output")
        groups = json.loads(coverage)
        cases = inventory(platform, json.loads(configs[f"{platform}_ignore_test"]))
        expected = Counter(k.rsplit("/", 1)[0] for k in cases)
        required = Counter(k.rsplit("/", 1)[0] for k, case in cases.items() if not case["exclusion"])
        if groups.keys() != expected.keys():
            raise ValueError(f"{platform}: unexpected or missing modes")
        cells = []
        for name, total in expected.items():
            group = groups[name]
            passed = group.get("passed", 0)
            if (group.get("failed") or passed != group["required"] or passed != required[name]
                    or passed + group.get("excluded", 0) != total):
                raise ValueError(f"{platform} incomplete {name} results")
            if name.endswith("/default"):
                cells.append(f"{passed}/{total}" if passed else "BLOCKED")
        if all(cell == "BLOCKED" for cell in cells):
            raise ValueError(f"{platform}: no baseline executed")
        if platform in EXPERIMENTAL:
            result = needs[f"perf-test-experimental-{platform}"]["result"]
            if result != "success":
                raise ValueError(f"{platform} experimental: {result}")
        lines.append("| " + " | ".join([platform, *cells, "PASS" if platform in EXPERIMENTAL else "—"]) + " |")
    publish(lines)
    return 0


if __name__ == "__main__":
    if sys.argv[1] == "gate":
        sys.exit(gate(json.loads(os.environ["PLATFORMS"]), json.loads(os.environ["PERF_NEEDS"])))
    sys.exit(validate(sys.argv[1]))
