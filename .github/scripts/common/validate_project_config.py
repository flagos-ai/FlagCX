#!/usr/bin/env python3
"""Validate the repository-level FlagCICD catalog without running hardware tests."""

import re
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT / ".flagcicd/project.yaml"
PLATFORM_CONFIGS = ROOT / ".github/configs"


def fail(message):
    raise SystemExit(f"{PROJECT}: {message}")


data = yaml.safe_load(PROJECT.read_text(encoding="utf-8")) or {}
if data.get("schema_version") != "flagcicd.project/v1":
    fail("schema_version must be flagcicd.project/v1")
groups = data.get("test_groups")
if not isinstance(groups, list) or not groups:
    fail("test_groups must be a non-empty list")
names = [group.get("name") for group in groups if isinstance(group, dict)]
if len(names) != len(set(names)) or any(not name for name in names):
    fail("test_groups must have unique names")
known = set(names)
execution_groups = set()
for group in groups:
    if not isinstance(group, dict):
        fail("each test group must be a map")
    for dependency in group.get("depends_on", []):
        if dependency not in known:
            fail(f"{group['name']} depends on unknown group {dependency}")
    execution_group = group.get("execution_group")
    if execution_group and execution_group not in {
        "adaptor", "coll", "core", "device_api", "host_api", "kv_transfer",
        "p2p", "rma", "runner", "service", "symmem",
    }:
        fail(f"{group['name']} maps to unknown unit/perf group {execution_group}")
    if group.get("status") == "active" and not execution_group:
        fail(f"active group {group['name']} must map to an executable group")
    if group.get("status") == "active":
        execution_groups.add(execution_group)
    if group.get("status") not in {"active", "planned"}:
        fail(f"{group['name']} has invalid status")
    for path in group.get("paths", []):
        if not isinstance(path, str) or not path:
            fail(f"{group['name']} contains an invalid path")
        if group.get("status") == "active" and not list(ROOT.glob(path)):
            fail(f"active group {group['name']} points to missing path {path}")
levels = data.get("levels", {})
if set(levels) != {"L0", "L1", "L2", "L3"}:
    fail("levels must match the workflow's L0, L1, L2, and L3 levels")
for level, definition in levels.items():
    for group in definition.get("required_groups", []):
        if group not in known:
            fail(f"{level} requires unknown group {group}")
for stage, definition in data.get("stages", {}).items():
    if definition.get("default_level") not in levels:
        fail(f"{stage} uses an unknown default level")
expected_defaults = {"pr": "L2", "branch": "L3", "nightly": "L3", "manual": "L2"}
for stage, expected in expected_defaults.items():
    if data.get("stages", {}).get(stage, {}).get("default_level") != expected:
        fail(f"{stage} default_level must match the workflow's {expected} default")

platforms = yaml.safe_load(
    (PLATFORM_CONFIGS / "platforms.yml").read_text(encoding="utf-8")
)
registered = platforms.get("platforms", {})
unit_groups = set()
for platform, settings in registered.items():
    if isinstance(settings, dict) and not settings.get("enabled", True):
        continue
    path = PLATFORM_CONFIGS / f"{platform}.yml"
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    matrix = config.get("test_matrix", {})
    unit_groups.update(
        item["name"] for item in matrix.get("unit", {}).get("groups", [])
    )
perf_groups = {
    path.name for path in (ROOT / "test/perf").iterdir() if path.is_dir()
}
configured_groups = unit_groups | perf_groups
for execution_group in execution_groups:
    if execution_group not in configured_groups:
        fail(f"active execution group {execution_group} is absent from platform configs")
for platform in registered:
    path = PLATFORM_CONFIGS / f"{platform}.yml"
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    setup_script = config.get("setup_script")
    if not isinstance(setup_script, str) or not (ROOT / setup_script).is_file():
        fail(f"{platform} setup_script must point to an existing file")
    for group in config.get("test_matrix", {}).get("unit", {}).get("groups", []):
        relative = group.get("path")
        if relative and not (ROOT / relative).exists():
            fail(f"{platform}/{group['name']} points to missing path {relative}")

for dockerfile in (ROOT / ".github/docker").glob("*/Dockerfile"):
    extras = [path.name for path in dockerfile.parent.iterdir() if path != dockerfile]
    if extras:
        fail(f"{dockerfile.parent.relative_to(ROOT)} must contain only Dockerfile")
    contents = dockerfile.read_text(encoding="utf-8")
    stage_names = re.findall(r"(?im)^FROM\s+.+\s+AS\s+([a-zA-Z0-9_-]+)\s*$", contents)
    for stage in ("base", "dev", "test"):
        if stage not in stage_names:
            fail(f"{dockerfile.relative_to(ROOT)} is missing the {stage} stage")
    if not re.search(r"(?m)^ENV\s+PYTHONPATH=/opt/triton(?:\s|$)", contents):
        fail(f"{dockerfile.relative_to(ROOT)} must set PYTHONPATH=/opt/triton")

for workflow in (ROOT / ".github/workflows").glob("*.yml"):
    contents = workflow.read_text(encoding="utf-8")
    for relative in re.findall(r"uses:\s+\./(\.github/workflows/[\w.-]+)", contents):
        if not (ROOT / relative).is_file():
            fail(f"{workflow.name} calls missing workflow {relative}")

print(f"FlagCICD project catalog is valid: {len(groups)} groups, {len(levels)} levels")
