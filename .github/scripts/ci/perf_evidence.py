"""Validate regular perf commands, attempts and rank samples at execution and at the final gate."""

from collections import Counter
import json
import math
from pathlib import Path

from perf_execution import (attempt_directories, check_single_attempt, evidence_stat, parse_timeout,
                            read_evidence, read_launch, stages)
from perf_plan import MPI_EXPORTS, REDUCTIONS, benchmark_args, rank_options

UNOBSERVED_FIELDS = {"actual", "runner", "hits", "args_observed", "args_mismatches", "transport"}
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
    try:
        if not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in (elapsed, alg, bus)):
            return False
    except OverflowError:
        # JSON integers can exceed the float range used by math.isfinite.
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
    mode, variant, op = key.split("/")
    forced_net = variant == "forced-net"
    transport = None if mode == "homo" else ("NET" if forced_net else "P2P")
    if case["variant"] != variant or case["expected_transport"] != transport:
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
                read_evidence(folder / f"rank-{rank}.jsonl").splitlines()]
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
            if peer >= 0 and (mode == "unirunner" or (mode == "hybrid" and peer // 2 != rank // 2)):
                required["peer_transport"] = transport
            elif "peer_transport" in row:
                raise ValueError(f"{key}: unexpected peer transport for rank {rank} {row['api']}")
            if (UNOBSERVED_FIELDS.intersection(row)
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


def validate_argv(folder, invocation, case):
    platform, key, plan_id = invocation
    args = json.loads(read_evidence(folder / "argv.json"))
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
    attempts = attempt_directories(folder)
    if len(attempts) != 1:
        raise ValueError(f"expected one attempt directory, found {len(attempts)}")
    attempt = attempts[0]
    check_single_attempt(attempt)
    if any(attempt.glob("budget-exhausted-*.log")):
        raise ValueError("unexpected budget exhaustion marker for successful invocation")
    timeout = parse_timeout(read_evidence(attempt / "timeout.log"), policy, deadlines=deadlines,
                            invocation=invocation, started_at=started_at)
    watchdog = attempt / "watchdog-attempt-1.log"
    if (attempt / "timeout-expired-1.log").exists():
        raise ValueError("unexpected timeout-expired-1.log for successful invocation")
    if not watchdog.is_file() or evidence_stat(watchdog).st_size:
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


def validate_pass_evidence(folder, invocation, case, ip, policy, *, launch=None):
    """The gate also verifies the persisted command and launch against the plan."""
    if (folder / "launch.pending").exists() or any(folder.glob("budget-exhausted-*.log")):
        raise ValueError("pre-launch evidence conflicts with PASS")
    if launch is None:
        launch = read_launch(folder, invocation, case, ip)
        validate_argv(folder, invocation, case)
    timeout, (phase, size) = validate_attempt_logs(
        folder, case, policy, launch["deadlines"], invocation, started_at=launch["started_at"])
    samples(folder, case, invocation)
    evidence = dict(timeout, last_stage=phase, last_bytes=size, rank_reports_present=list(range(4)))
    return launch["deadlines"], evidence
