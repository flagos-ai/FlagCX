"""Regular host API perf inventory. The experimental suite has its own gate."""

import datetime
from decimal import Decimal
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys

import ignore_test
from perf_execution import Invocation, check_evidence_directory, read_evidence, seconds


PLAN_VERSION = 8
PLATFORMS = ("cuda", "hygon", "metax", "iluvatar", "mthreads", "ppu",
             "ascend", "kunlunxin", "enflame")
EXPERIMENTAL = {"cuda", "hygon", "metax", "mthreads", "ppu"}
BASE = ("alltoall", "alltoallv", "sendrecv", "allgather", "broadcast", "gather", "scatter")
REDUCTIONS = ("allreduce", "reducescatter", "reduce")
OPERATIONS = {"homo": BASE + REDUCTIONS, "hybrid": BASE + REDUCTIONS, "unirunner": BASE}
RUNNERS = {"homo": "HOMO", "hybrid": "HYBRID", "unirunner": "UNI"}
ROOTED = {"broadcast", "gather", "scatter", "reduce"}
MPI_EXPORTS = ("LD_LIBRARY_PATH", "LD_PRELOAD", "XPU_VISIBLE_DEVICES", "FLAGCX_DEBUG", "FLAGCX_DEBUG_SUBSYS")
EXTRAS = {"ascend": ("unirunner", "forced-net", BASE),
          "kunlunxin": ("homo", "documented", ("allreduce", "alltoall"))}


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def exclusions(config):
    rules = config.get("perf", [])
    if not isinstance(rules, list) or any(p["suite"] == "perf" for p in config.get("phases", [])):
        raise ValueError("perf exclusions require per-mode rules")
    result = {}
    for rule in rules:
        mode, status, ops = rule["mode"], rule["status"], rule["operations"]
        if mode not in OPERATIONS or status not in ("BLOCKED", "TEMP_SKIP", "UNSUPPORTED"):
            raise ValueError(f"invalid perf exclusion: {rule}")
        if not isinstance(ops, list) or not ops or not all(
                isinstance(rule.get(key), str) and rule[key].strip()
                for key in ("reason", "evidence", "restore_when")):
            raise ValueError(f"incomplete perf exclusion: {rule}")
        if status == "TEMP_SKIP":
            owner = rule.get("owner")
            if not isinstance(owner, str) or not owner.strip():
                raise ValueError(f"TEMP_SKIP requires a nonblank owner: {rule}")
            if datetime.date.fromisoformat(rule["expires"]) < datetime.date.today():
                raise ValueError(f"expired perf exclusion: {rule}")
        if ops == ["*"] and status == "BLOCKED":
            ops = OPERATIONS[mode]
        for op in ops:
            if op not in OPERATIONS[mode] or (mode, op) in result:
                raise ValueError(f"unknown or duplicate perf exclusion: {mode}/{op}")
            result[mode, op] = rule
    for mode, ops in OPERATIONS.items():
        if all((mode, op) in result for op in ops) and not all(
                result[mode, op]["operations"] == ["*"] for op in ops):
            raise ValueError(f"{mode}: whole-mode exclusion needs explicit BLOCKED rule")
    return result


SIZE_UNITS = {"G": 1 << 30, "M": 1 << 20, "K": 1 << 10, "": 1}


def parse_perf_size(value):
    value = (value or "").strip() or "1G"
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)\s*([KMG]?)", value, re.IGNORECASE | re.ASCII)
    if not match:
        raise ValueError(f"invalid perf size: {value}")
    size = Decimal(match[1]) * SIZE_UNITS[match[2].upper()]
    if not 128 << 20 <= size <= 1 << 30:
        raise ValueError(f"invalid perf range: {value}")
    return int(size)


def format_perf_size(size):
    for suffix, unit in SIZE_UNITS.items():
        if size % unit == 0:
            return f"{size // unit}{suffix}"


def execution_groups(platform):
    if platform not in PLATFORMS:
        raise ValueError(f"unknown perf platform {platform}")
    groups = [(m, "default", ops) for m, ops in OPERATIONS.items()]
    if platform in EXTRAS:
        groups.append(EXTRAS[platform])
    return groups


def inventory(platform, config):
    excluded = exclusions(config)
    cases = {}
    for mode, variant, ops in execution_groups(platform):
        # XCCL has no async query. Still call it so newer SDKs can report errors.
        async_policy = "allow_not_supported" if platform == "kunlunxin" and mode == "homo" else "required"
        for op in ops:
            documented = variant == "documented"
            rule = excluded.get((mode, op))
            limit = 1 << 30
            if mode == "unirunner" and op == "sendrecv" and not rule:
                limit = parse_perf_size(os.getenv("FLAGCX_CI_HETERO_SENDRECV_MAX_BYTES"))
            sizes = [1 << power for power in range(20 if documented else 27, 31)
                     if 1 << power <= limit]
            cases[f"{mode}/{variant}/{op}"] = {
                "runner": RUNNERS[mode], "sizes": sizes, "end": format_perf_size(limit),
                "async_check_policy": async_policy,
                "variant": variant, "expected_transport": "NET" if variant == "forced-net" else None,
                "iterations": 5 if documented else 20, "warmup": 2 if documented else 5,
                "root": 0 if op in ROOTED else -1,
                "exclusion": rule,
            }
    return cases


def rank_options(platform, key, case, folder, plan_id):
    mode, variant, op = key.split("/")
    invocation = Invocation(platform, key, plan_id)
    options = dict(FLAGCX_CI_PLATFORM=platform, FLAGCX_CI_PERF_PLAN_ID=plan_id,
                   FLAGCX_CI_PERF_INVOCATION_ID=invocation.id, FLAGCX_CI_PERF_OPERATION_KEY=key,
                   FLAGCX_USE_HOST_COMM="0",
                   FLAGCX_CUSTOM_OP_ENABLE="0", FLAGCX_USE_TUNER="0",
                   FLAGCX_USE_HETERO_COMM="1" if mode == "unirunner" else "0",
                   FLAGCX_CI_EXPECT_API_RUNNER=case["runner"], FLAGCX_CI_PERF_OPERATION=op,
                   FLAGCX_CI_EXPECT_ASYNC_POLICY=case["async_check_policy"],
                   FLAGCX_CI_PERF_VARIANT=variant, FLAGCX_CI_SAMPLE_DIR=str(folder))
    if mode != "homo":
        options.update(FLAGCX_CLUSTER_SPLIT_LIST="2", FLAGCX_MEM_ENABLE="1", FLAGCX_P2P_DISABLE="0")
    if platform in ("iluvatar", "hygon", "mthreads", "ppu", "enflame"):
        options["FLAGCX_VMM_ENABLE"] = "0"
    if platform == "mthreads":
        # Keep the platform's ordinary MR route even after MPI imports its environment.
        options["FLAGCX_DMABUF_ENABLE"] = "0"
    if platform == "ppu":
        options["FLAGCX_IB_DISABLE"] = "0"
        if mode != "homo":
            options["FLAGCX_P2P_TRANSPORT"] = "accl"
    if platform == "metax" and mode == "homo":
        options.update(MCCL_DEBUG="TRACE", MCCL_DEBUG_SUBSYS="ALL")
    if platform == "ascend" and mode == "unirunner" and op == "sendrecv":
        options.update(FLAGCX_DEBUG="TRACE", FLAGCX_DEBUG_SUBSYS="NET")
    if variant == "forced-net":
        options.update(FLAGCX_P2P_DISABLE="1", FLAGCX_IB_PCI_RELAXED_ORDERING="1",
                       FLAGCX_CI_EXPECT_PEER_TRANSPORT=case["expected_transport"])
    return options


def benchmark_args(key, case):
    _, variant, op = key.split("/")
    args = ["-b", "1M" if variant == "documented" else "128M",
            "-e", case["end"], "-f", "2", "-v", "1", "-d", "float32",
            "-w", str(case["warmup"]), "-n", str(case["iterations"])]
    if variant != "documented":
        args.extend(["-p", "1"])
    if case["root"] >= 0:
        args.extend(["-r", str(case["root"])])
    if op in REDUCTIONS:
        args.extend(["-o", "sum"])
    return args


def valid_ip(value):
    try:
        addr = ipaddress.ip_address(value)
        return not (addr.is_loopback or addr.is_unspecified or addr.is_multicast or addr.is_link_local)
    except ValueError:
        return False


def runner_ip(platform):
    # Enflame's job container uses a bridge. Never report its container IP.
    explicit = os.getenv("FLAGCX_CI_RUNNER_IP")
    if (platform == "enflame" and explicit == "unknown" and os.getenv("RUNNER_NAME", "").strip()
            and os.getenv("FLAGCX_CI_IP_SOURCE") == "runner-name-only"):
        return explicit, "runner-name-only"
    if explicit:
        if not valid_ip(explicit):
            return "unknown", "invalid configured address"
        return explicit, os.getenv("FLAGCX_CI_IP_SOURCE", "configured")
    mapped = os.getenv("FLAGCX_CI_MAPPED_IP")
    if platform == "enflame" and mapped:
        if not valid_ip(mapped):
            return "unknown", "invalid mapped address"
        return mapped, "runner-map"
    name = os.getenv("RUNNER_NAME", "")
    if valid_ip(name):
        return name, "runner-name"
    if platform == "enflame" and name.strip():
        return "unknown", "runner-name-only"
    if platform != "enflame":
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(("192.0.2.1", 9))  # route lookup, no packets sent
                return sock.getsockname()[0], "host-route"
        except OSError:
            pass
    return "unknown", "host address unavailable"


def resolve_valid_runner_address(platform):
    ip, source = runner_ip(platform)
    if platform == "enflame" and (ip, source) == ("unknown", "runner-name-only"):
        return ip, source
    if not valid_ip(ip) or any(c.isspace() for c in ip) or not re.fullmatch(r"[a-zA-Z0-9_-]+", source):
        raise ValueError(f"Cannot resolve perf runner IP for {platform}: {source}")
    return ip, source


def publish_runner_ip(platform):
    """Run once in the host network or with the Enflame runner mapping."""
    try:
        ip, source = resolve_valid_runner_address(platform)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if ip == "unknown":
        print(f"[PERF] Enflame host IP unavailable, runner={os.environ['RUNNER_NAME']}", file=sys.stderr)
    # Publish before the build so validation after a workload failure uses the
    # original host address, even if it runs in a different network namespace.
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"runner_ip={ip}\nip_source={source}", file=output)
    print(ip, source)


def configured_runner_address(platform):
    # Never infer a missing Actions output from the validator's network.
    ip = os.getenv("FLAGCX_CI_RUNNER_IP")
    if os.getenv("GITHUB_ACTIONS") == "true" and not ip:
        raise ValueError("missing or invalid expected runner_ip in CI")
    if ip or (platform == "enflame" and os.getenv("FLAGCX_CI_MAPPED_IP")):
        return resolve_valid_runner_address(platform)
    return None


def directory(platform, root=None):
    if root is None:
        root = Path(os.environ["FLAGCX_CI_LOG_DIR"])
    folder = root / "perf" / platform
    check_evidence_directory(root, folder)
    return folder


def revision():
    checkout = os.getenv("FLAGCX_CI_CHECKOUT_SHA")
    requested = os.getenv("FLAGCX_CI_REQUESTED_REF")
    # The caller resolves PR heads and event refs to full commit IDs.
    if os.getenv("GITHUB_ACTIONS") == "true" or checkout or requested:
        if not re.fullmatch(r"[a-fA-F0-9]{40}", checkout or "") or checkout != requested:
            raise ValueError(f"missing or mismatched checkout: HEAD={checkout}, requested={requested}")
    return {"checkout_sha": checkout, "requested_ref": requested, "event_sha": os.getenv("GITHUB_SHA"),
            "run_id": os.getenv("GITHUB_RUN_ID"), "attempt": os.getenv("GITHUB_RUN_ATTEMPT")}


def timeout_policy(platform):
    # Resolve defaults on both sides of Docker using the same shell policy.
    script = Path(__file__).with_name("timeouts.sh")
    command = r"""
        source "$1"
        printf '%s\n' "$FLAGCX_CI_PERF_TIMEOUT" "$FLAGCX_CI_MPI_KILL_AFTER" \
            "$FLAGCX_CI_PERF_MODE_BUDGET" "$(flagcx_ci_workload_limit perf "$2")" "$FLAGCX_CI_TEST_KILL_AFTER"
    """
    try:
        values = subprocess.check_output(["bash", "-ec", command, "bash", str(script), platform], text=True)
    except subprocess.CalledProcessError as exc:
        raise ValueError("cannot resolve regular perf timeout policy") from exc
    invocation, kill, mode, workload, outer_kill = map(seconds, values.splitlines())
    return dict(invocation_seconds=invocation, mpi_kill_after_seconds=kill,
                mode_budget_seconds=mode, workload_seconds=workload,
                workload_kill_after_seconds=outer_kill)


def validate_timeout_policy(platform, plan):
    expected = timeout_policy(platform)
    if plan.get("timeout_policy") != expected or any(
            type(v) not in (int, float) for v in plan["timeout_policy"].values()):
        raise ValueError("missing or mismatched perf plan field timeout_policy")
    return expected


def _check_plan_field(field, expected, actual):
    # JSON booleans and floats can compare equal to integers in Python.
    # Keep the exact benchmark argument types and report the first difference.
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key, value in expected.items():
            if key not in actual:
                raise ValueError(f"missing perf plan field {field}.{key}")
            _check_plan_field(f"{field}.{key}", value, actual[key])
        for key in actual:
            if key not in expected:
                raise ValueError(f"unexpected perf plan field {field}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for index, value in enumerate(expected):
            _check_plan_field(f"{field}[{index}]", value, actual[index])
    elif type(actual) is not type(expected) or actual != expected:
        if isinstance(expected, dict):
            expected = expected.get("status", "object")
        if isinstance(actual, dict):
            actual = actual.get("status", "object")
        raise ValueError(f"mismatched perf plan field {field}: expected={expected!r} actual={actual!r}")


def calculate_plan_id(plan):
    """Bind all plan fields, including the per-initialization nonce, to the evidence."""
    identity = {k: v for k, v in plan.items() if k != "plan_id"}
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_plan(platform, plan, cases):
    if not isinstance(plan, dict):
        raise ValueError("expected a JSON object in plan.json")
    for key, value in {"version": PLAN_VERSION, "platform": platform, **revision(), "cases": cases}.items():
        if key not in plan:
            raise ValueError(f"missing perf plan field {key}")
        _check_plan_field(key, value, plan[key])
    entry = plan.get("entry")
    if entry not in ("modes", "direct", "docker") or (entry == "docker") != bool(plan.get("host_run")):
        raise ValueError("invalid perf launch entry")
    if plan.get("container_attempt") not in (("single", "1", "2") if entry == "docker" else ("single",)):
        raise ValueError("invalid container attempt")
    validate_timeout_policy(platform, plan)
    if not isinstance(plan.get("runner_name"), str):
        raise ValueError("missing runner name")
    address = configured_runner_address(platform)
    if (platform == "enflame" and plan.get("runner_ip") == "unknown"
            and plan.get("ip_source") == "runner-name-only" and plan["runner_name"].strip()):
        if os.getenv("GITHUB_ACTIONS") == "true":
            _check_plan_field("runner_name", os.getenv("RUNNER_NAME"), plan["runner_name"])
    elif not isinstance(plan.get("runner_ip"), str) or not valid_ip(plan["runner_ip"]):
        raise ValueError("missing or invalid runner_ip in perf plan")
    if address is not None:
        _check_plan_field("runner_ip", address[0], plan["runner_ip"])
    if os.getenv("FLAGCX_CI_IP_SOURCE"):
        _check_plan_field("ip_source", os.environ["FLAGCX_CI_IP_SOURCE"], plan.get("ip_source"))
    if not isinstance(plan.get("nonce"), str) or not re.fullmatch("[0-9a-f]{32}", plan["nonce"]):
        raise ValueError("missing or invalid perf plan nonce")
    _check_plan_field("plan_id", calculate_plan_id(plan), plan.get("plan_id"))


def load_verified_plan(platform, *, root=None):
    """Read a fresh snapshot before each mode and again at the final gate."""
    if platform not in PLATFORMS:
        raise ValueError(f"unknown perf platform {platform}")
    plan = json.loads(read_evidence(directory(platform, root) / "plan.json"))
    try:
        config = ignore_test.config(platform)
    except SystemExit as error:
        # The shared CLI helper reports invalid injected configuration via SystemExit.
        raise ValueError(str(error)) from error
    cases = inventory(platform, config)
    validate_plan(platform, plan, cases)
    return plan


def initialize(platform, *, workload=False):
    provenance = revision()
    cases = inventory(platform, ignore_test.config(platform))
    ip, source = configured_runner_address(platform) or resolve_valid_runner_address(platform)
    plan = {
        "version": PLAN_VERSION, "nonce": secrets.token_hex(16), "platform": platform, "cases": cases,
        "runner_ip": ip, "ip_source": source, "runner_name": os.getenv("RUNNER_NAME", socket.gethostname()),
        "timeout_policy": timeout_policy(platform), **provenance,
    }
    plan.update(entry="direct" if workload else "modes", container_attempt="single")
    if os.getenv("FLAGCX_CI_PERF_HOST_RUN"):
        plan.update(entry="docker", host_run=os.environ["FLAGCX_CI_PERF_HOST_RUN"],
                    container_attempt=os.getenv("FLAGCX_CI_PERF_ATTEMPT", "single"))
    plan["plan_id"] = calculate_plan_id(plan)
    folder = directory(platform)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "plan.json", plan)
    print(f"[PERF PLAN] {platform} runner_ip={ip} source={source} cases={len(cases)} plan_id={plan['plan_id']}",
          file=sys.stderr if workload else sys.stdout)
    return plan["plan_id"]


def workload_result(plan, status):
    result = {key: plan[key] for key in ("platform", "plan_id", "run_id", "attempt", "container_attempt")}
    return dict(result, exit=status, cleanup_confirmed=True, cause="complete" if not status else "failed")


def finish_workload(platform, plan_id, status):
    folder = directory(platform)
    ack = folder / "workload.tmp"
    if not ack.is_file() or ack.is_symlink() or read_evidence(ack) != f"{plan_id} {status}\n":
        raise ValueError("missing or mismatched workload cleanup acknowledgement")
    plan = load_verified_plan(platform)
    _check_plan_field("plan_id", plan_id, plan["plan_id"])
    # write_json replaces the private acknowledgement with the final record.
    write_json(folder / "workload.json", workload_result(plan, status))


def check_workload(folder, plan, status):
    path = folder / "workload.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing workload completion")
    actual = json.loads(read_evidence(path))
    _check_plan_field("workload", workload_result(plan, status), actual)


def check_retry(platform, status):
    root = Path(os.environ["FLAGCX_CI_LOG_DIR"])
    folder = directory(platform)
    token = os.environ["FLAGCX_CI_PERF_HOST_RUN"]
    pending = root / "workload.pending"
    if pending.is_file() and not pending.is_symlink() and not folder.exists() and not folder.is_symlink():
        # The container must consume this token before entering the workload.
        _check_plan_field("pending", token, read_evidence(pending).strip())
        return
    plan = load_verified_plan(platform)
    if (plan.get("host_run") != token or plan["container_attempt"] != "1"
            or pending.exists() or pending.is_symlink()):
        raise ValueError("wrong workload attempt")
    check_workload(folder, plan, status)


if __name__ == "__main__":
    if sys.argv[1] == "--workload":
        print(initialize(sys.argv[2], workload=True))
    elif sys.argv[1] in ("--finish", "--check-retry"):
        try:
            if sys.argv[1] == "--finish":
                finish_workload(sys.argv[2], sys.argv[3], int(sys.argv[4]))
            else:
                check_retry(sys.argv[2], int(sys.argv[3]))
        except (OSError, ValueError, TypeError, KeyError) as error:
            sys.exit(f"Perf workload handoff failed: {error}")
    elif sys.argv[1] == "--groups":
        for mode, variant, _ in execution_groups(sys.argv[2]):
            print(mode, variant)
    elif sys.argv[1] == "--runner-ip":
        publish_runner_ip(sys.argv[2])
    else:
        initialize(sys.argv[1])
