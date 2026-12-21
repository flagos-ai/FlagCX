"""Process groups and watchdog timing for run_with_timeout.sh."""
import os
import sys


def process_groups(root):
    from pathlib import Path

    parents = {}
    proc = Path("/proc")
    if proc.is_dir():
        for process in proc.iterdir():
            if not process.name.isdigit():
                continue
            try:
                fields = (process / "stat").read_text().rsplit(")", 1)[1].split()
                parents[int(process.name)] = int(fields[1])
            except (OSError, IndexError, ValueError):
                pass
    owned = {root}
    while True:
        expanded = owned | {pid for pid, parent in parents.items() if parent in owned}
        if expanded == owned:
            break
        owned = expanded
    groups = {root}
    for pid in owned:
        try:
            groups.add(os.getpgid(pid))
        except ProcessLookupError:
            pass
    groups.discard(os.getpgrp())
    for group in sorted(groups):
        print(group)


def monitor(log_path):
    import re
    import time

    # Keep the diagnostic pipe open on group cancellation. Otherwise verbose
    # GNU timeout can die from SIGPIPE before reaping the workload.
    os.setpgid(0, 0)
    with open(os.fsencode(log_path), "wb", buffering=0) as log:
        print("ready", flush=True)
        config = sys.stdin.buffer.readline()
        if not config:
            return 1
        # Relay the launch sample to the parent. Only subsequent lines are
        # diagnostics from GNU timeout.
        start, checked, limit, source = config.decode("ascii").split()
        deadline = float(start) + float(limit)
        print(checked, limit, source, float(checked) + float(limit), flush=True)
        first_term = None
        for line in sys.stdin.buffer:
            observed = time.monotonic()
            if first_term is None and re.search(rb"\bTERM\b", line):
                first_term = observed
            log.write(line)
    return 0 if first_term is not None and first_term >= deadline else 1


def launch(seconds, source, cutoff, context, last_attempt, *command):
    import signal
    import time

    command = list(command)
    watchdog_fd = 3
    limit = float(seconds)
    end = float(cutoff) if cutoff != "-" else float("inf")
    header = ("[ATTEMPT] " + context + "\n").encode() if context else b""
    # Preserve normal shell pipeline behavior across the Python exec.
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    now, start = time.time(), time.monotonic()
    remaining = end - now
    if remaining < limit:
        limit = remaining
    else:
        source = "invocation"
    # GNU timeout interprets a rounded zero as unlimited.
    duration = "0" if limit <= 0 else format(limit, ".6f" if limit >= 1e-6 else ".9f")
    os.write(watchdog_fd, f"{start} {now} {duration} {source}\n".encode())
    if limit <= 0:
        return 124
    if last_attempt:
        # Publish only after the budget check, before the command can run.
        os.replace(last_attempt + ".tmp", last_attempt)
    if header:
        os.write(1, header)
    command[command.index("DURATION")] = duration + "s"
    # Only GNU timeout diagnostics belong on the watchdog pipe after the sample.
    os.dup2(watchdog_fd, 2)
    os.close(watchdog_fd)
    os.execv(command[0], command)


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "groups":
        process_groups(int(sys.argv[2]))
    elif action == "monitor":
        sys.exit(monitor(sys.argv[2]))
    elif action == "launch":
        sys.exit(launch(*sys.argv[2:]))
    else:
        sys.exit("expected groups, monitor or launch")
