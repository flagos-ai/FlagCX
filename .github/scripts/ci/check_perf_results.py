"""Verify regular perf results and enforce coverage for all selected jobs."""

from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile

from perf_evidence import UNOBSERVED_FIELDS, validate_pass_evidence
from perf_execution import (DEADLINES, EVIDENCE_VERSION, Invocation, check_evidence_directory,
                            inspect_execution_evidence, read_evidence)
from perf_plan import (EXPERIMENTAL, OPERATIONS, PLATFORMS, check_workload, directory, inventory,
                       load_verified_plan, write_json)


def validate_pass_record(result, case):
    expected = {"configured_runner": case["runner"], "status": "PASS", "reason": ""}
    for name, value in expected.items():
        if result.get(name) != value:
            raise ValueError(f"invalid PASS field {name}: expected {value!r}")
    for name in ("watchdog_scope", "budget_checked_at", "truncated_rank_reports"):
        if name in result:
            raise ValueError(f"invalid PASS field {name}")
    for name in UNOBSERVED_FIELDS.intersection(result):
        raise ValueError(f"invalid PASS field {name}: runtime dispatch is not observed")
    # JSON false and 0.0 both compare equal to Python's integer zero.
    if type(result.get("exit")) is not int or result["exit"] != 0:
        raise ValueError("PASS requires an integer exit code of 0")
    if result.get("recovered", False) is not False:
        raise ValueError("PASS requires recovered to be absent or false")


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


def load_result(folder, plan, key, case, *, root):
    """Only the driver can publish an outcome. Logs supply diagnostics only."""
    check_evidence_directory(root, folder)
    path = folder / "result.json"
    invocation = Invocation(plan["platform"], key, plan["plan_id"])
    if path.exists():
        saved = json.loads(read_evidence(path))
        if not isinstance(saved, dict):
            raise ValueError("expected an object in result.json")
        invocation.check(saved, f"{path.name} ({saved['status']})", case, plan["runner_ip"])
        return saved
    if case["exclusion"]:
        raise ValueError("missing exclusion result")
    try:
        info, _ = inspect_execution_evidence(folder, plan["timeout_policy"], invocation=invocation)
    except (OSError, ValueError) as error:
        raise ValueError(f"INCOMPLETE missing result.json ({error})") from error
    return dict(info, status="INCOMPLETE", reason="missing result.json")


def validation_root(platform):
    root = Path(os.environ["FLAGCX_CI_LOG_DIR"])
    attempts = root / f"{platform}-perf-attempts"
    if not attempts.exists() and not attempts.is_symlink():
        return root
    if attempts.is_symlink() or directory(platform, root).exists():
        raise ValueError("ambiguous perf evidence directories")
    # Never search for an older successful plan if the last launch failed.
    last = read_evidence(attempts / "last-attempt").strip()
    if last not in ("1", "2") or (last == "1" and (attempts / "attempt-2").exists()):
        raise ValueError("invalid last perf attempt")
    selected = attempts / f"attempt-{last}"
    if selected.is_symlink() or not selected.is_dir():
        raise ValueError("missing or invalid perf attempt directory")
    return selected


def check_host_result(platform, root, plan):
    base = Path(os.environ["FLAGCX_CI_LOG_DIR"])
    path = base / f"{platform}-perf-host"
    token = plan.get("host_run")
    if plan["entry"] == "modes":
        if "FLAGCX_CI_PERF_RUN_OUTCOME" in os.environ:
            raise ValueError("standalone modes cannot attest an Actions workload")
    else:
        check_workload(directory(platform, root), plan, 0)
    if not (token or path.exists() or path.is_symlink() or any(root.glob(f"{platform}_container.*"))):
        return  # Direct workload, without a host Docker wrapper.
    selected = "single" if root == base else root.name.split("-")[-1]
    if (not isinstance(token, str) or not token or path.is_symlink() or not path.is_file()
            or selected != plan["container_attempt"]):
        raise ValueError("missing host perf outcome or run identity")
    actual = read_evidence(path).strip()
    if actual != f"{token} {selected} exit=0 workload=0 cleanup=0 owner=0":
        raise ValueError(f"failed or mismatched host perf outcome: {actual!r}")


def validate(platform):
    # This step also runs after failed initialization. Do not use an old run.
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
    try:
        check_host_result(platform, root, plan)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        errors.append(str(exc))
    outcome = os.environ.get("FLAGCX_CI_PERF_RUN_OUTCOME", "success")
    if outcome != "success":
        errors.append(f"perf_run outcome: {outcome!r}")
    # Only inspect outer watchdogs in the selected attempt, never a previous retry.
    for stage in ("perf", "container"):
        for log in root.glob(f"{platform}_{stage}.*"):
            if log.is_symlink():
                errors.append(f"invalid outer watchdog directory: {log.name}")
                continue
            for marker in ("cleanup-failed", "timeout-expired-1.log"):
                if (log / marker).exists():
                    errors.append(f"outer watchdog: {log.name}/{marker}")
    # A mode can expire after writing its last successful operation.
    if (folder / "cleanup-failed").exists():
        errors.append("mode supervisor cleanup unconfirmed")
    mode_timeouts = folder / "mode-timeouts.log"
    if mode_timeouts.exists() or mode_timeouts.is_symlink():
        try:
            errors.append("mode budget exceeded: " + read_evidence(mode_timeouts, errors="replace").strip())
        except (OSError, ValueError) as exc:
            errors.append(f"invalid mode timeout log: {exc}")
    # Interrupted launches can leave an operation directory without a result.
    # Also reject result files misplaced above or below the operation level.
    # Recursive glob skips directory links. Fixed */*/* patterns follow them.
    observed = set()
    for path in folder.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            errors.append(f"{path}: expected a regular file or directory")
        elif path.name == "result.json":
            observed.add(str(path.parent.relative_to(folder)))
        elif len(path.relative_to(folder).parts) == 3 and path.is_dir():
            observed.add(str(path.relative_to(folder)))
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
                                   "rank_reports_present")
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
    report = {"evidence_version": EVIDENCE_VERSION, "status": status, "runner_ip": ip, "plan_id": plan_id,
              "run_id": plan["run_id"], "attempt": plan["attempt"], "checkout_sha": plan.get("checkout_sha"),
              "groups": groups, "errors": errors}
    # Concurrent validators must not share a writable summary.tmp.
    try:
        check_evidence_directory(root, folder)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / "summary.json"
            write_json(staged, report)
            staged.replace(folder / "summary.json")
    except (OSError, ValueError) as exc:
        publish([f"### Perf · {platform}", f"**FAIL** · cannot publish summary: {exc}"])
        return 1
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
    lines = ["### Selected perf jobs", "| Platform | Homo | Hybrid | UniRunner | Extras | Experimental |",
             "|---|---|---|---|---|---|"]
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
        if not isinstance(groups, dict) or groups.keys() != expected.keys():
            raise ValueError(f"{platform}: unexpected or missing modes")
        cells, extras = [], []
        for name, total in expected.items():
            group = groups[name]
            if (not isinstance(group, dict) or "required" not in group or
                    any(type(value) is not int or value < 0 for value in group.values())):
                raise ValueError(f"{platform} invalid {name} counts")
            passed = group.get("passed", 0)
            if (group.get("failed") or passed != group["required"] or passed != required[name]
                    or passed + group.get("excluded", 0) != total):
                raise ValueError(f"{platform} incomplete {name} results")
            progress = f"{passed}/{required[name]}" if required[name] else "BLOCKED"
            if passed and total > required[name]:
                progress += f" ({total - required[name]} excluded)"
            _, variant = name.split("/")
            if variant == "default":
                cells.append(progress)
            else:
                extras.append(f"{variant} {progress}")
        if all(cell == "BLOCKED" for cell in cells):
            raise ValueError(f"{platform}: no baseline executed")
        cells.append(", ".join(extras) or "—")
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
