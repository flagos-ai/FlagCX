"""Verify regular perf results and enforce coverage for all selected jobs."""

from collections import Counter
import json
import os
from pathlib import Path
import sys

from perf_evidence import validate_argv, validate_pass_evidence
from perf_execution import (DEADLINES, EVIDENCE_VERSION, Invocation, recover_result,
                            validate_timeout_result)
from perf_plan import (EXPERIMENTAL, OPERATIONS, PLATFORMS, directory, inventory, load_verified_plan,
                       write_json)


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
    invocation = Invocation(plan["platform"], key, plan_id)
    if path.exists():
        saved = json.loads(path.read_text())
        invocation.check(saved, f"{path.name} ({saved['status']})", case, ip)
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
        validate_argv(folder, invocation, case)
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
