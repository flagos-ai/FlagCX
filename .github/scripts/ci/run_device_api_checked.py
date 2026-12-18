#!/usr/bin/env python3
"""Run the shared MPI wrapper and require native Device API case coverage."""

from collections import Counter
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile


REQUIRED = {
    "test_device_api_intra": ("K10",),
    "test_device_api_inter": ("K14", "K16"),
    "test_device_ir_intra": ("S10",),
    "test_device_ir_inter": ("S14",),
    "test_device_ir_unified_intra": tuple(f"S{i}" for i in range(17, 26)) + ("S16",),
    "test_device_ir_unified_inter": tuple(f"S{i}" for i in range(17, 27)) + ("S16",),
}

# These inter cases still owe one record per rank and size. The common
# Proxy test reports SKIP only after exhausting its observation attempts.
FLUSH_SKIP = {
    "test_device_api_inter": "K16",
    "test_device_ir_unified_inter": "S26",
}


BARRIER_OPS = {
    "test_device_ir_unified_intra": {"S16_INTRA_SYNC", "S16_WORLD_SYNC", "S16_INTRA_SPLIT"},
    "test_device_ir_unified_inter": {"S16_INTER_SYNC", "S16_WORLD_SYNC"},
}


def byte_count(value):
    match = re.fullmatch(r"([1-9][0-9]*)([KMG]?)", value.upper())
    if not match:
        raise ValueError(f"Invalid byte count: {value}")
    return int(match[1]) * 1024 ** ("", "K", "M", "G").index(match[2])


def binary_name(path):
    name = Path(path).name
    if name in ("test_device_ir_unified_intra_enflame", "test_device_ir_unified_inter_enflame"):
        return name[:-len("_enflame")]
    return name


def signal_repeats(mpi_args):
    """Resolve the per-rank count used by flagcxSignalTestOptions."""
    name = "FLAGCX_TEST_SIGNAL_REPEATS"
    # A bare -x NAME exports the parent value. Only -x NAME=value overrides it.
    overrides = [arg.split("=", 1)[1] for flag, arg in zip(mpi_args, mpi_args[1:])
                 if flag == "-x" and arg.startswith(name + "=")]
    counts = set()
    for value in overrides or [os.environ.get(name, "1")]:
        # Match the base-10 strtol syntax and bounds in device_signal_test.h.
        count = int(value) if re.fullmatch(r"\s*\+?[0-9]+", value, re.ASCII) else 0
        if not 1 <= count <= 10000:
            raise ValueError(f"{name} must be an integer from 1 to 10000, got {value!r}")
        counts.add(count)
    if len(counts) != 1:
        raise ValueError(f"Conflicting -x assignments for {name}")
    return counts.pop()


def invocation(args):
    """Read the actual MPI app contexts, including the two logical nodes."""
    apps = [[]]
    for arg in args:
        if arg == ":":
            apps.append([])
        else:
            apps[-1].append(arg)
    ranks, signature = 0, None
    for app in apps:
        binaries = [i for i, arg in enumerate(app) if binary_name(arg) in REQUIRED]
        if len(binaries) != 1:
            raise ValueError("Expected one Device API binary in each MPI app context")
        index = binaries[0]
        rank_flags = [i for i, arg in enumerate(app[:index]) if arg in ("-np", "-n")]
        if len(rank_flags) != 1:
            raise ValueError("Expected one MPI rank count per app context")
        count = int(app[rank_flags[0] + 1])
        if count <= 0:
            raise ValueError("MPI rank count must be positive")
        ranks += count
        flags = app[index + 1:]
        def option(name):
            if flags.count(name) != 1:
                raise ValueError(f"Expected one {name} test option")
            return flags[flags.index(name) + 1]
        binary = binary_name(app[index])
        repeats = signal_repeats(app[:index]) if binary in BARRIER_OPS else 1
        current = (binary, byte_count(option("-b")), byte_count(option("-e")),
                   int(option("-f")), repeats)
        if signature is not None and current != signature:
            raise ValueError("MPI app contexts must agree on binary, size sweep "
                             "and FLAGCX_TEST_SIGNAL_REPEATS")
        signature = current
    binary, low, high, factor, repeats = signature
    if factor <= 1 or high < low:
        raise ValueError("Invalid size sweep")
    sizes = []
    while low <= high:
        sizes.append(low)
        low *= factor
    return binary, ranks, sizes, repeats


def check_results(text, binary, ranks, sizes, *, s16_only=False, skip="", repeats=1):
    errors = []
    if s16_only and binary not in BARRIER_OPS:
        return ["S16 requires a Unified IR binary"]
    required = ("S16",) if s16_only else REQUIRED[binary]
    operations = BARRIER_OPS.get(binary, set())
    # Intra-only PPU and XSHMEM jobs also report delivery probes. They
    # cannot establish NET completion. Never turn a delivery failure green.
    optional = ()
    if binary == "test_device_ir_unified_intra":
        optional = ("K16", "S26")
        if skip == "nvshmem_local_arrival":
            operations = operations - {"S16_INTRA_SPLIT"}
        elif skip in ("ci_ignore", "no_peer"):
            operations = set()
        elif skip:
            return [f"Unknown S16 skip policy: {skip}"]
    else:
        skip = ""
    skip_barrier = skip in ("ci_ignore", "no_peer")

    def failed(case, status):
        if status == "SKIP":
            return (case in required and case != FLUSH_SKIP.get(binary)
                    and not (case == "S16" and skip_barrier))
        return status == "FAIL"

    records = re.findall(r"\[rank (\d+)\]\s+([KS]\d+[ab]?)\b[^\n]*?\b(PASS|FAIL|SKIP)\b", text)
    for rank, case, result in records:
        if failed(case, result):
            errors.append(f"rank {rank}: {case} {result}")
    # MPI stdout may interleave ranks and sizes. Each final case result must
    # carry its own size; rank-0 banners cannot identify another rank's case.
    prefix = "FLAGCX_DEVICE_API_RESULT"
    observed = Counter()
    for line in text.splitlines():
        if prefix not in line:
            continue
        try:
            if not line.startswith(prefix + " "):
                raise ValueError("invalid record prefix")
            record = json.loads(line[len(prefix) + 1:])
            if not isinstance(record, dict):
                raise ValueError("expected a result object")
            if (type(record.get("version")) is not int or record["version"] != 1
                    or record.get("binary") != binary
                    or type(record.get("rank")) is not int
                    or type(record.get("size_bytes")) is not int
                    or record.get("case") not in REQUIRED[binary] + optional
                    or record.get("status") not in ("PASS", "FAIL", "SKIP")):
                raise ValueError("invalid result fields")
        except (ValueError, TypeError) as error:
            errors.append(f"Malformed Device API result: {error}: {line}")
            continue
        case = record["case"]
        key = (record["rank"], case, record["size_bytes"])
        status = record["status"]
        if failed(case, status):
            errors.append(f"Result {key}: {status}")
        if case not in required:
            continue
        observed[key] += 1
        if case == "S16":
            rounds = 0 if skip_barrier else max(2, ranks) * repeats
            executed = record.get("executed")
            if (status != ("SKIP" if skip_barrier else "PASS")
                    or type(record.get("rounds")) is not int or record["rounds"] != rounds
                    or record.get("reason") != skip or not isinstance(executed, list)
                    or not all(isinstance(op, str) for op in executed)
                    or Counter(executed) != Counter(operations)):
                errors.append(f"Result {key}: invalid S16 coverage, rounds or reason: {record}")
    expected = Counter((rank, case, size) for rank in range(ranks)
                       for case in required
                       for size in ([0] if case == "S16" else sizes))
    for key in sorted(expected.keys() | observed.keys()):
        if observed[key] != expected[key]:
            errors.append(f"Result {key}: count {observed[key]}, expected {expected[key]}")
    observed_sizes = Counter(map(int, re.findall(r"# Size = (\d+) bytes", text)))
    if not s16_only and observed_sizes != Counter(sizes):
        errors.append(f"Size sweep {dict(observed_sizes)}, expected {sizes}")
    if "unified" in binary:
        verdict = ("NO CASES GRADED (all capability-gated SKIP)"
                   if skip == "no_peer" else "ALL PASS")
        if re.findall(r"=== Final Result: (.+?) ===", text) != [verdict]:
            errors.append(f"Expected one unified IR {verdict} summary")
    else:
        overall = Counter(map(int, re.findall(r"\[rank (\d+)\]\s+=== Overall: PASS ===", text)))
        if overall != Counter(range(ranks)):
            errors.append("Expected one Overall PASS from every rank")
    return errors


def main():
    try:
        binary, ranks, sizes, repeats = invocation(sys.argv[1:])
        s16_only = os.environ.get("FLAGCX_CI_DEVICE_API_CHECK") == "s16"
        skip = os.environ.get("FLAGCX_CI_S16_SKIP", "")
        rounds = int(os.environ.get("FLAGCX_CI_DEVICE_API_ROUNDS", "1"))
        if rounds <= 0:
            raise ValueError("FLAGCX_CI_DEVICE_API_ROUNDS must be positive")
    except (ValueError, IndexError) as error:
        print(error, file=sys.stderr)
        return 2
    root = Path(os.environ.get("FLAGCX_CI_LOG_DIR", tempfile.gettempdir()))
    root.mkdir(parents=True, exist_ok=True)
    label = re.sub(r"[^A-Za-z0-9_.-]", "_", os.environ.get("FLAGCX_CI_MPI_LABEL", binary))
    output = Path(tempfile.mkdtemp(prefix=f"checked-{label}.", dir=root))
    runner = Path(__file__).with_name("run_mpi_with_timeout.sh")
    # Every acceptance round must pass; do not combine partial retry output
    # into apparently complete per-rank coverage.
    env = os.environ.copy()
    if not s16_only:
        env["FLAGCX_CI_TEST_MAX_ATTEMPTS"] = "1"
    for round_id in range(1, rounds + 1):
        print(f"Device API {binary}: round {round_id}/{rounds}; logs: {output}", flush=True)
        log = output / f"round-{round_id}.log"
        attempts = output / f"attempts-{round_id}"
        retry = env.get("FLAGCX_CI_TEST_MAX_ATTEMPTS", "1") != "1"
        if retry:
            env["FLAGCX_CI_LOG_DIR"] = str(attempts)
        with log.open("w") as transcript:
            process = subprocess.Popen([str(runner), *sys.argv[1:]], env=env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, errors="replace")
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    transcript.write(line)
                status = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                try:
                    process.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                return 130
            finally:
                process.stdout.close()
        # The shared timeout wrapper writes a complete, separate file for
        # each attempt. Never let a failed attempt fill holes in a retry.
        logs = sorted(attempts.glob("*/attempt-[12].log")) if retry else [log]
        errors = check_results(logs[-1].read_text() if logs else "", binary, ranks,
                               sizes, s16_only=s16_only, skip=skip, repeats=repeats)
        if status:
            errors.insert(0, f"MPI exited with status {status}")
        (output / f"round-{round_id}.json").write_text(json.dumps({
            "binary": binary, "ranks": ranks, "sizes": sizes, "round": round_id,
            "exit": status, "errors": errors,
        }, indent=2) + "\n")
        if errors:
            print("\n".join(errors), file=sys.stderr)
            return status if 0 < status < 256 else 1
    return 0


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    sys.exit(main())
