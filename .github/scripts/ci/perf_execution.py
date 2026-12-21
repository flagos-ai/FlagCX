"""Read regular perf execution evidence, including interrupted MPI attempts."""

import codecs
import hashlib
import json
import math
import re
from typing import NamedTuple


EVIDENCE_VERSION = 3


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
    record = json.loads((folder / "launch.json").read_text())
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
    markers = list(folder.glob("*/budget-exhausted-*.log"))
    if not markers:
        return None
    marker = markers[0]
    if (marker.name != "budget-exhausted-1.log" or list(marker.parent.iterdir()) != [marker]
            or any(p.name not in ("argv.json", "launch.json", "result.json") and p != marker.parent
                   for p in folder.iterdir())):
        raise ValueError("conflicting evidence for pre-launch budget exhaustion")
    match = re.fullmatch(
        r"status=NOT_RUN reason=budget_exhausted source=(workload|suite|mode) checked_at=(\S+) "
        r"workload=(\S+) suite=(\S+) mode=(\S+)", invocation.strip_label(marker.read_text().strip(), marker.name))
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


def check_outer_window(scope, launch, observed, checked_at, duration):
    deadlines = launch["deadlines"]
    if "workload" not in observed or observed["workload"] != deadlines.get("workload"):
        raise ValueError("outer workload deadline disagrees with launch.json")
    # Docker forwards the workload deadline, but a host suite can stop at
    # the container boundary. The perf wrapper shares its suite with MPI.
    if scope == "perf" or "suite" in deadlines:
        if observed.get("suite") != deadlines.get("suite"):
            raise ValueError("outer suite deadline disagrees with launch.json")
    # The mode driver can create or shorten a deadline inherited from perf.
    if (scope == "perf" and "mode" in observed
            and timestamp(deadlines["mode"]) > timestamp(observed["mode"]) + 1e-6):
        raise ValueError("launch extends the outer mode deadline")
    if not checked_at <= launch["started_at"] < checked_at + duration:
        raise ValueError("launch outside outer watchdog window")


def parse_timeout(text, policy, *, outer=None, deadlines=None, invocation=None, started_at=None):
    timeout = text.strip()
    if not outer:
        if invocation is None:
            raise ValueError("missing MPI invocation identity")
        timeout = invocation.strip_label(timeout, "timeout.log")
    match = re.fullmatch(
        r"configured=(\S+) effective=(\S+) source=(invocation|mode|suite|workload) kill_after=(\S+)"
        r"(?: checked_at=(\S+) workload=(\S+) suite=(\S+) mode=(\S+))?", timeout)
    if not match:
        raise ValueError(f"invalid timeout.log: {timeout}")
    configured, effective, source, kill_after, checked_at, *limits = match.groups()
    limit = policy["workload_seconds" if outer else "invocation_seconds"]
    kill = policy["workload_kill_after_seconds" if outer else "mpi_kill_after_seconds"]
    if seconds(configured) != limit or seconds(kill_after) != kill:
        raise ValueError(f"timeout.log disagrees with timeout policy: {timeout}")
    observed = {k: v for k, v in zip(DEADLINES, limits) if v and v != "-"}
    if deadlines is not None and observed != deadlines:
        raise ValueError("timeout.log deadlines disagree with launch.json")
    # Mirror the wrapper's strict '<' tie breaking and microsecond precision.
    expected_source, expected = "invocation", round(limit, 6)
    if (outer or started_at is not None) and not checked_at:
        raise ValueError("missing watchdog check time")
    if checked_at:
        if not observed:
            raise ValueError("missing budget deadlines")
        now = timestamp(checked_at)
        for name, deadline in observed.items():
            remaining = timestamp(deadline) - now
            # The mode driver shortens an inherited deadline only when it
            # starts a mode. The outer watchdog still uses its original value.
            maximum = {"workload": policy["workload_seconds"],
                       "mode": None if outer else policy["mode_budget_seconds"]}.get(name)
            if maximum is not None and remaining > maximum + 1e-6:
                raise ValueError(f"{name} deadline exceeds timeout policy")
            if remaining < expected:
                expected_source, expected = name, remaining
    if expected <= 0 or source != expected_source or abs(seconds(effective) - expected) > 0.51e-6:
        raise ValueError(f"inconsistent timeout.log: {timeout}")
    if outer:
        scope, launch = outer
        check_outer_window(scope, launch, observed, now, expected)
    elif started_at is not None and started_at >= now + expected:
        # Popen can return after the child checks its budget. The effective
        # expiry already accounts for all active deadlines.
        raise ValueError("launch at or after MPI watchdog expiry")
    return dict(configured_timeout=configured, effective_timeout=effective, timeout_source=source,
                kill_after=kill_after)


def check_single_attempt(attempt):
    """Regular MPI perf uses one attempt, including during interrupted recovery."""
    for path in attempt.iterdir():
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
    with (attempt / "attempt-1.log").open(errors="replace") as stream:
        check_attempt_header(stream, invocation)
        for line in stream:
            # A truncated log can be joined to another without a newline.
            if "[ATTEMPT]" in line or "[PERF ATTEMPT]" in line:
                raise ValueError("attempt-1.log: unexpected second invocation header")
            for stage in re.finditer(r"\[PERF STAGE\] phase=([a-z-]+) bytes=([0-9]+)\b", line):
                yield stage[1], int(stage[2])


def watchdog_expiry(attempt):
    # GNU timeout can log a forwarded signal. Require the wrapper's confirmation too.
    signals = (attempt / "watchdog-attempt-1.log").read_text(errors="replace")
    if re.search(r"\b(?:TERM|KILL)\b", signals):
        return (attempt / "timeout-expired-1.log").read_text()
    return None


def outer_timeout(platform, root, launch, policy):
    # Both the host Docker wrapper and the workload wrapper tee the child's
    # output. Attribute their timeout only to the last still-active launch.
    start = (f"[PERF START] {platform} {launch['runner_ip']} {launch['key']} started_at={launch['started_at']} "
             f"plan_id={launch['plan_id']} invocation_id={launch['invocation_id']} ")
    for label in ("perf", "container"):
        for attempt in root.glob(f"{platform}_{label}.*"):
            active = False
            try:
                marker = watchdog_expiry(attempt)
                if not marker:
                    continue
                expiry = parse_timeout(marker, policy, outer=(label, launch))
                with (attempt / "attempt-1.log").open(errors="replace") as stream:
                    for line in stream:
                        if line.startswith(("[PERF START]", "[PERF EXIT]", "[PERF RESULT]")):
                            active = line.startswith(start)
            except (OSError, ValueError):
                continue
            if active:
                return dict(expiry, watchdog_scope=label)
    return None


def inspect_execution_evidence(folder, policy, deadlines=None, *, invocation, started_at=None):
    """Best-effort diagnostics only. PASS always requires complete, valid logs."""
    info = {"rank_reports_present": [rank for rank in range(4)
                                     if (folder / f"rank-{rank}.jsonl").is_file()]}
    attempts = [p for p in folder.iterdir() if p.is_dir()] if folder.is_dir() else []
    if len(attempts) > 1:
        raise ValueError(f"expected at most one attempt directory, found {len(attempts)}")
    if not attempts:
        return info, False
    attempt = attempts[0]
    check_single_attempt(attempt)
    # A reserved empty log cannot confirm MPI expiry. An independent outer
    # watchdog may still confirm the interruption.
    path = attempt / "attempt-1.log"
    logged = path.is_file() and path.stat().st_size > 0
    if logged:
        for phase, size in stages(attempt, invocation):
            info.update(last_stage=phase, last_bytes=size)
    try:
        text = (attempt / "timeout.log").read_text()
        info.update(parse_timeout(text, policy, deadlines=deadlines, invocation=invocation, started_at=started_at))
        # The marker must match the validated MPI timeout exactly.
        return info, logged and watchdog_expiry(attempt) == text
    except (OSError, ValueError):
        return info, False


def truncated_sample(line, error, invocation):
    # The writer always emits both identities first. Even a prefix of an
    # identity must agree. Accept cuts before the end of that header too.
    header = json.dumps(dict(plan_id=invocation.plan_id, invocation_id=invocation.id),
                        separators=(",", ":"))[:-1] + ","
    prefix = re.sub(r'([,:]) *', r'\1', line, count=4)
    if not (header.startswith(prefix) or prefix.startswith(header)):
        return False
    if error.pos == len(line) or error.msg.startswith("Unterminated string"):
        return True
    tail = line[error.pos:]
    if error.msg == "Expecting value":
        return tail == "-" or any(word.startswith(tail) for word in ("null", "true", "false"))
    # A cut in a floating-point suffix leaves the integer part parseable.
    return (error.msg == "Expecting ',' delimiter" and error.pos > 0
            and line[error.pos - 1].isdigit() and re.fullmatch(r"\.|[eE][+-]?", tail) is not None)


def interrupted_reports(folder, invocation):
    """Inspect failed launches without modifying or counting a partial sample."""
    truncated = []
    for path in sorted(folder.glob("rank-*.jsonl")):
        match = re.fullmatch(r"rank-([0-3])\.jsonl", path.name)
        if not match:
            raise ValueError(f"unexpected rank report: {path.name}")
        rank = int(match[1])
        with path.open("rb") as stream:
            for number, raw in enumerate(stream, 1):
                # Allow a split UTF-8 character only inside a truncated string.
                line, consumed = codecs.utf_8_decode(raw, "strict", raw.endswith(b"\n"))
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    if (raw.endswith(b"\n") or not truncated_sample(line, error, invocation)
                            or (consumed < len(raw) and not error.msg.startswith("Unterminated string"))):
                        raise ValueError(f"{path.name}:{number}: invalid rank record") from error
                    truncated.append(dict(rank=rank, line=number, complete_records=number - 1))
                    continue
                if consumed != len(raw):
                    raise ValueError(f"{path.name}:{number}: invalid trailing bytes")
                invocation.check_sample(row, f"{path.name}:{number}")
    return truncated


def recover_result(platform, log_root, key, case, ip, policy, plan_id):
    """Derive only unsuccessful outcomes, without adopting another plan's files."""
    folder = log_root / "perf" / platform / key
    invocation = Invocation(platform, key, plan_id)
    launch = read_launch(folder, invocation, case, ip) if (folder / "launch.json").exists() else None
    deadlines = launch["deadlines"] if launch else None
    result = dict(invocation.record(case, ip), recovered=True)
    exhausted = read_budget_exhaustion(folder, deadlines, invocation)
    if exhausted:
        return dict(result, **exhausted)
    for path in folder.glob("*/timeout*.log"):
        line = path.read_text().strip()
        if re.search(r"(?:^| )(platform|key|plan_id|invocation_id)=", line):
            invocation.strip_label(line, path.name)
    truncated = interrupted_reports(folder, invocation)
    if truncated:
        result["truncated_rank_reports"] = truncated
    info, timed_out = inspect_execution_evidence(
        folder, policy, deadlines, invocation=invocation, started_at=launch["started_at"] if launch else None)
    result.update(info)
    outer = outer_timeout(platform, log_root, launch, policy) if launch else None
    if outer:
        result.update(status="TIMEOUT", reason=f"{outer['watchdog_scope']} watchdog expired", **outer)
    elif launch and timed_out:
        result.update(status="TIMEOUT", watchdog_scope="mpi", reason="MPI watchdog expired")
    elif info["rank_reports_present"] or "last_stage" in info:
        result.update(status="FAIL", reason="execution interrupted before final result")
    elif launch or any(folder.glob("*/attempt-*.log")):
        result.update(status="FAIL", reason="launcher interrupted before final result")
    elif (folder / "argv.json").exists():
        result.update(status="NOT_RUN", reason="launch prepared but unconfirmed")
    else:
        result.update(status="NOT_RUN", reason="invocation not started")
    return result


def validate_timeout_result(result, evidence):
    """Compare a saved timeout to independently reconstructed watchdog evidence."""
    if evidence["status"] != "TIMEOUT":
        raise ValueError("unconfirmed timeout: missing or invalid watchdog evidence")
    for name in ("expected", "watchdog_scope", "configured_timeout", "effective_timeout", "timeout_source", "kill_after"):
        if result.get(name) != evidence[name]:
            raise ValueError(f"timeout evidence mismatch: {name}")
    if result.get("recovered") is True:
        if "exit" in result:
            raise ValueError("recovered timeout cannot infer an exit code")
    elif (result.get("recovered", False) is not False or evidence["watchdog_scope"] != "mpi"
          or type(result.get("exit")) is not int
          or result["exit"] not in (124, 137)):
        raise ValueError("invalid watchdog scope or MPI timeout exit")
