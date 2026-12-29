"""Read regular perf execution evidence, including interrupted MPI attempts."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
import re
import stat
from typing import NamedTuple


EVIDENCE_VERSION = 3


def check_evidence_directory(root, folder):
    """Trust the selected log root, but never follow a link below it."""
    current = root
    for part in folder.relative_to(root).parts:
        current /= part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            # A planned operation may not have started yet.
            break
        if not stat.S_ISDIR(mode):
            raise ValueError(f"{current}: expected a real directory")


def attempt_directories(folder):
    attempts = []
    for path in folder.glob("*"):
        if path.is_symlink():
            raise ValueError(f"{path}: expected a regular file or directory")
        if path.is_dir():
            attempts.append(path)
    return attempts


def evidence_stat(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{path}: expected a regular file")
    return info


@contextmanager
def open_evidence(path, mode="r", **kwargs):
    # Reject special files before opening, and handle replacement between
    # lstat and open without following a link or waiting for a FIFO writer.
    evidence_stat(path)

    def opener(name, flags):
        return os.open(name, flags | os.O_NONBLOCK | os.O_NOFOLLOW)

    with open(path, mode, opener=opener, **kwargs) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"{path}: expected a regular file")
        yield stream


def read_evidence(path, **kwargs):
    with open_evidence(path, **kwargs) as stream:
        return stream.read()


class Invocation(NamedTuple):
    platform: str
    key: str
    plan_id: str

    @property
    def id(self):
        payload = json.dumps(self._asdict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    @property
    def label(self):
        return f"platform={self.platform} key={self.key} plan_id={self.plan_id} invocation_id={self.id}"

    def check_sample(self, row, path):
        if not isinstance(row, dict) or row.get("plan_id") != self.plan_id or row.get("invocation_id") != self.id:
            raise ValueError(f"{path}: mismatched plan_id or invocation_id")

    def record(self, case, ip):
        return dict(evidence_version=EVIDENCE_VERSION, plan_id=self.plan_id, invocation_id=self.id,
                    key=self.key, expected=case["runner"], runner_ip=ip)

    def check(self, record, path, case, ip):
        for field, value in self.record(case, ip).items():
            actual = record.get(field) if isinstance(record, dict) else None
            if actual != value or type(actual) is not type(value):
                raise ValueError(f"{path}: {field} mismatch, expected={value} actual={actual!r}")

    def strip_label(self, line, path):
        suffix = " " + self.label
        if len(line.splitlines()) != 1 or not line.endswith(suffix):
            raise ValueError(f"{path}: missing or mismatched invocation identity")
        payload = line[:-len(suffix)]
        if re.search(r"(?:platform|key|plan_id|invocation_id)=", payload):
            raise ValueError(f"{path}: duplicate invocation identity")
        return payload


def read_launch(folder, invocation, case, ip):
    record = json.loads(read_evidence(folder / "launch.json"))
    invocation.check(record, "launch.json", case, ip)
    if (record.get("launcher_started") is not True
            or type(record.get("started_at")) not in (float, int)
            or not 0 < record["started_at"] < math.inf):
        raise ValueError("invalid launch.json")
    deadlines = record.get("deadlines")
    if not isinstance(deadlines, dict) or "mode" not in deadlines or not deadlines.keys() <= DEADLINES.keys():
        raise ValueError("invalid deadlines in launch.json")
    for value in deadlines.values():
        timestamp(value)
    return record


def seconds(duration):
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)([smhd]?)", duration)
    if match:
        value = float(match[1]) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[match[2]]
        if math.isfinite(value) and value > 0:
            return value
    raise ValueError(f"invalid duration in timeout.log: {duration}")


DEADLINES = {"workload": "WORKLOAD", "suite": "TEST", "mode": "MODE"}


def launch_deadlines(env):
    return {name: env[f"FLAGCX_CI_{var}_DEADLINE"] for name, var in DEADLINES.items()
            if env.get(f"FLAGCX_CI_{var}_DEADLINE")}


def timestamp(value):
    if (not isinstance(value, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", value)
            or not 0 < float(value) < math.inf):
        raise ValueError(f"invalid timeout timestamp: {value}")
    return float(value)


def read_budget_exhaustion(folder, deadlines, invocation):
    """Only the wrapper can attest it ran out of budget before starting MPI."""
    attempts = attempt_directories(folder)
    markers = [path for directory in [folder, *attempts] for path in directory.glob("budget-exhausted-*.log")]
    if not markers:
        return None
    marker = markers[0]
    if (marker.name != "budget-exhausted-1.log" or len(markers) != 1
            or len(attempts) > 1
            or (marker.parent != folder and list(marker.parent.iterdir()) != [marker])
            or any(p.name not in ("argv.json", "launch.json", "result.json")
                   and p not in (marker, marker.parent) and not (p.is_dir() and not any(p.iterdir()))
                   for p in folder.iterdir())):
        raise ValueError("conflicting evidence for pre-launch budget exhaustion")
    match = re.fullmatch(
        r"status=NOT_RUN reason=budget_exhausted source=(workload|suite|mode) checked_at=(\S+) "
        r"workload=(\S+) suite=(\S+) mode=(\S+)", invocation.strip_label(read_evidence(marker).strip(), marker.name))
    if not match:
        raise ValueError("invalid budget exhaustion marker")
    source, checked, *limits = match.groups()
    observed = {k: v for k, v in zip(DEADLINES, limits) if v != "-"}
    if observed != deadlines or "mode" not in observed:
        raise ValueError("budget exhaustion marker disagrees with launch deadlines")
    earliest = min(observed, key=lambda k: timestamp(observed[k]))
    if source != earliest or timestamp(observed[source]) > timestamp(checked):
        raise ValueError("unconfirmed budget exhaustion")
    return dict(status="NOT_RUN", reason=f"{source} budget exhausted", timeout_source=source,
                budget_checked_at=checked)


def parse_timeout(text, policy, *, invocation, deadlines=None, started_at=None):
    timeout = invocation.strip_label(text.strip(), "timeout.log")
    match = re.fullmatch(
        r"configured=(\S+) effective=(\S+) source=(invocation|mode|suite|workload) kill_after=(\S+)"
        r"(?: checked_at=(\S+) workload=(\S+) suite=(\S+) mode=(\S+))?", timeout)
    if not match:
        raise ValueError(f"invalid timeout.log: {timeout}")
    configured, effective, source, kill_after, checked_at, *limits = match.groups()
    limit = policy["invocation_seconds"]
    kill = policy["mpi_kill_after_seconds"]
    if seconds(configured) != limit or seconds(kill_after) != kill:
        raise ValueError(f"timeout.log disagrees with timeout policy: {timeout}")
    observed = {k: v for k, v in zip(DEADLINES, limits) if v and v != "-"}
    if deadlines is not None and observed != deadlines:
        raise ValueError("timeout.log deadlines disagree with launch.json")
    # Mirror the wrapper's strict '<' tie breaking and microsecond precision.
    expected_source, expected = "invocation", round(limit, 6)
    if started_at is not None and not checked_at:
        raise ValueError("missing watchdog check time")
    if checked_at:
        if not observed:
            raise ValueError("missing budget deadlines")
        now = timestamp(checked_at)
        for name, deadline in observed.items():
            remaining = timestamp(deadline) - now
            maximum = {"workload": policy["workload_seconds"],
                       "mode": policy["mode_budget_seconds"]}.get(name)
            if maximum is not None and remaining > maximum + 1e-6:
                raise ValueError(f"{name} deadline exceeds timeout policy")
            if remaining < expected:
                expected_source, expected = name, remaining
    if expected <= 0 or source != expected_source or abs(seconds(effective) - expected) > 0.51e-6:
        raise ValueError(f"inconsistent timeout.log: {timeout}")
    if started_at is not None and started_at >= now + expected:
        # Popen can return after the child checks its budget. The effective
        # expiry already accounts for all active deadlines.
        raise ValueError("launch at or after MPI watchdog expiry")
    return dict(configured_timeout=configured, effective_timeout=effective, timeout_source=source,
                kill_after=kill_after)


def check_single_attempt(attempt):
    """Regular MPI perf uses one attempt in its assigned log directory."""
    if (attempt / "cleanup-failed").exists():
        raise ValueError("workload cleanup unconfirmed")
    for path in attempt.iterdir():
        if path.suffix == ".log":
            evidence_stat(path)
        match = re.fullmatch(
            r"(?:(?:watchdog-|diagnostics-)?attempt|timeout-expired|budget-exhausted)-([0-9]+)(?:-stacks)?\.log",
            path.name)
        if match and match[1] != "1":
            raise ValueError(f"unexpected retry logs for a single-attempt perf case: {path.name}")


def check_attempt_header(stream, invocation):
    # Older v3 logs used a perf-specific prefix for the same identity.
    line = stream.readline().rstrip("\n")
    if line not in ("[ATTEMPT] " + invocation.label, "[PERF ATTEMPT] " + invocation.label):
        raise ValueError("attempt-1.log: missing or mismatched invocation header")


def stages(attempt, invocation):
    with open_evidence(attempt / "attempt-1.log", errors="replace") as stream:
        check_attempt_header(stream, invocation)
        for line in stream:
            # A truncated log can be joined to another without a newline.
            if "[ATTEMPT]" in line or "[PERF ATTEMPT]" in line:
                raise ValueError("attempt-1.log: unexpected second invocation header")
            for stage in re.finditer(r"\[PERF STAGE\] phase=([a-z-]+) bytes=([0-9]+)\b", line):
                yield stage[1], int(stage[2])


def watchdog_expiry(attempt):
    # Keep older GNU timeout logs readable, but never confirm a forwarded TERM.
    signals = read_evidence(attempt / "watchdog-attempt-1.log", errors="replace")
    if "forwarded:" not in signals and re.search(r"\bTERM\b", signals):
        return read_evidence(attempt / "timeout-expired-1.log")
    return None


def inspect_execution_evidence(folder, policy, deadlines=None, *, invocation, started_at=None):
    """Best-effort diagnostics only. PASS always requires complete, valid logs."""
    info = {"rank_reports_present": [rank for rank in range(4)
                                     if (folder / f"rank-{rank}.jsonl").is_file()]}
    attempts = attempt_directories(folder)
    if len(attempts) > 1:
        raise ValueError(f"expected at most one attempt directory, found {len(attempts)}")
    if not attempts:
        return info, False
    attempt = attempts[0]
    check_single_attempt(attempt)
    # A reserved empty log cannot confirm MPI expiry.
    path = attempt / "attempt-1.log"
    logged = path.exists() and evidence_stat(path).st_size > 0
    if logged:
        for phase, size in stages(attempt, invocation):
            info.update(last_stage=phase, last_bytes=size)
    try:
        text = read_evidence(attempt / "timeout.log")
        info.update(parse_timeout(text, policy, deadlines=deadlines, invocation=invocation, started_at=started_at))
        # The marker must match the validated MPI timeout exactly.
        return info, logged and watchdog_expiry(attempt) == text
    except (OSError, ValueError):
        return info, False
