#!/usr/bin/env python3
"""Require named GoogleTest cases to run and pass in every supplied XML file."""

from __future__ import annotations

import argparse
import os
import stat
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def open_report(name, flags):
    # Keep this checker standalone for unit suites that copy it without Perf.
    if not stat.S_ISREG(os.lstat(name).st_mode):
        raise ValueError("expected a regular file")
    return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)


def check_file(path: Path, required: list[str], *, publish_only=False) -> list[str]:
    try:
        with open(path, "rb", opener=open_report) as report:
            fd = report.fileno()
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("expected a regular file")
            if publish_only:
                os.fchmod(fd, 0o644)
                return []
            root = ET.parse(report).getroot()
    except (OSError, ValueError, LookupError, ET.ParseError) as error:
        return [f"{path}: cannot read GoogleTest XML: {error}"]

    cases: dict[str, list[ET.Element]] = {}
    for suite in root.iter("testsuite"):
        suite_name = suite.get("name")
        for case in suite.findall("testcase"):
            name = f"{suite_name}.{case.get('name')}"
            cases.setdefault(name, []).append(case)

    errors = []
    for name in required:
        matches = cases.get(name, [])
        if len(matches) != 1:
            errors.append(f"{path}: {name}: expected once, found {len(matches)}")
            continue
        case = matches[0]
        if case.find("failure") is not None or case.find("error") is not None:
            errors.append(f"{path}: {name}: failed")
        elif (case.find("skipped") is not None or
              case.get("status") != "run" or
              case.get("result") != "completed"):
            errors.append(f"{path}: {name}: skipped or not run")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", required=True, dest="cases")
    parser.add_argument("xml", nargs="*", type=Path)
    parser.add_argument("--rank-root", type=Path)
    parser.add_argument("--ranks", type=int)
    parser.add_argument("--attempt", type=int, choices=(1, 2))
    parser.add_argument("--publish-only", action="store_true")
    args = parser.parse_args()
    errors = []
    if args.rank_root is not None:
        if args.xml or not args.attempt or not args.ranks or args.ranks < 1:
            parser.error("expected a final attempt and a positive rank count")
        # Publish every attempt before parsing. Cancellation or a slow
        # final report must not make earlier artifacts unreadable.
        for attempt in range(1, args.attempt + 1):
            directory = args.rank_root / f"attempt-{attempt}"
            try:
                is_directory = stat.S_ISDIR(directory.lstat().st_mode)
            except FileNotFoundError:
                # An earlier launch may have failed before creating its directory.
                if attempt < args.attempt:
                    continue
                is_directory = False
            if not is_directory:
                errors.append(f"{directory}: expected a report directory")
                continue
            reports = sorted(directory.glob("rank-*.xml"))
            for path in reports:
                errors.extend(check_file(path, args.cases, publish_only=True))
            if attempt == args.attempt and not args.publish_only:
                expected = {f"rank-{rank}.xml" for rank in range(args.ranks)}
                if {path.name for path in reports} != expected:
                    errors.append(f"{directory}: expected {args.ranks} rank XML reports")
                else:
                    args.xml = reports
    elif not args.xml or args.ranks is not None or args.attempt is not None or args.publish_only:
        parser.error("expected XML files")
    if not errors:
        for path in args.xml:
            errors.extend(check_file(path, args.cases))
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    if args.publish_only:
        return 0
    print(f"Required GoogleTest cases passed in {len(args.xml)} report(s): "
          f"{', '.join(args.cases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
