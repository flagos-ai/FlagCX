#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/timeouts.sh"
test_timeout="$FLAGCX_CI_TEST_TIMEOUT"
test_kill_after="${FLAGCX_CI_TEST_KILL_AFTER:-30s}"
test_label="${FLAGCX_CI_TEST_LABEL:-test invocation}"
max_attempts="${FLAGCX_CI_TEST_MAX_ATTEMPTS:-1}"
diagnostics_after="${FLAGCX_CI_TEST_DIAGNOSTICS_AFTER:-auto}"
log_root="${FLAGCX_CI_LOG_DIR:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}/flagcx-ci-attempts}"
safe_label=$(printf '%s' "$test_label" | tr -c 'A-Za-z0-9_.-' '_')

attempts_dir=
retry_report=
if [[ "${1:-}" == --isolate-attempts || "${1:-}" == --defer-retry-report ]]; then
  if [[ -z "${2:-}" ]]; then
    echo "$1 requires a path" >&2
    exit 2
  fi
  case "$1" in
    --isolate-attempts) attempts_dir=$2 ;;
    --defer-retry-report) retry_report=$2 ;;
  esac
  shift 2
fi
if [[ $# -eq 0 ]]; then
  echo "Usage: $0 [--isolate-attempts DIR | --defer-retry-report FILE] <command> [arguments...]" >&2
  exit 2
fi
if [[ "$max_attempts" != 1 && "$max_attempts" != 2 ]]; then
  echo "FLAGCX_CI_TEST_MAX_ATTEMPTS must be 1 or 2" >&2
  exit 2
fi
if ! timeout_program=$(type -P timeout); then
  echo "GNU timeout is required to run CI tests" >&2
  exit 1
fi
mkdir -p "$log_root"
if [[ -n "$attempts_dir" ]]; then
  mkdir "$attempts_dir"
else
  log_dir=$(mktemp -d "$log_root/$safe_label.XXXXXX")
  chmod 755 "$log_dir"
fi

active_pid=
diagnostic_pid=
cleanup_workload() {
  if [[ -n "$diagnostic_pid" ]]; then
    kill -TERM "$diagnostic_pid" 2>/dev/null || true
    wait "$diagnostic_pid" 2>/dev/null || true
    diagnostic_pid=
  fi
  if [[ -n "$active_pid" ]]; then
    # Nested timeout wrappers own separate process groups. Snapshot all of
    # them before stopping the root, while their parent links still exist.
    local -a workload_groups=()
    local groups_text
    groups_text=$(python3 - "$active_pid" <<'PYGROUPS'
import os
from pathlib import Path
import sys
root = int(sys.argv[1])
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
PYGROUPS
    )
    while IFS= read -r group_id; do
      [[ -n "$group_id" ]] && workload_groups+=("$group_id")
    done <<< "$groups_text"
    for group_id in "${workload_groups[@]}"; do
      kill -TERM -- "-$group_id" 2>/dev/null || true
    done
    timeout --signal=TERM --kill-after=1s "$test_kill_after" \
      bash -c 'for group_id; do
        while kill -0 -- "-$group_id" 2>/dev/null; do sleep 0.05; done
      done' bash "${workload_groups[@]}" >/dev/null 2>&1 || true
    for group_id in "${workload_groups[@]}"; do
      kill -KILL -- "-$group_id" 2>/dev/null || true
    done
    wait "$active_pid" 2>/dev/null || true
    active_pid=
  fi
}
cancel_workload() {
  trap '' INT TERM
  cleanup_workload
  exit "$1"
}
watchdog_pid=
preparing=0
cleanup_on_exit() {
  cleanup_workload
  # Budget exhaustion, cancellation or a setup error can leave the monitor
  # waiting for its configuration. Never leave it behind on an early exit.
  if [[ -n "$watchdog_pid" ]]; then
    kill -TERM "$watchdog_pid" 2>/dev/null || true
    wait "$watchdog_pid" 2>/dev/null || true
  fi
  if ((preparing)); then
    # Only discard this unlaunched attempt. Keep a previous retry and any
    # budget-exhausted marker intact.
    exec {log_fd}>&-
    wait "$log_pid" 2>/dev/null || true
    rm -f -- "$attempt_log" "$watchdog_log"
    if [[ -n "$attempts_dir" ]]; then
      rmdir "$log_dir" "$FLAGCX_CI_LOG_DIR"
    fi
  fi
}
trap cleanup_on_exit EXIT
trap 'cancel_workload 130' INT
trap 'cancel_workload 143' TERM

# Callers can bind the attempt and deadline logs to the same invocation.
attempt_context=${FLAGCX_CI_ATTEMPT_CONTEXT:-}
unset FLAGCX_CI_ATTEMPT_CONTEXT

attempt=1
while ((attempt <= max_attempts)); do
  log_index=$attempt
  if [[ -n "$attempts_dir" ]]; then
    # A separate mount holds one local watchdog and its workload logs.
    export FLAGCX_CI_LOG_DIR="$attempts_dir/attempt-$attempt"
    mkdir "$FLAGCX_CI_LOG_DIR"
    log_dir=$(mktemp -d "$FLAGCX_CI_LOG_DIR/$safe_label.XXXXXX")
    chmod 755 "$log_dir"
    log_index=1
  fi
  attempt_log="$log_dir/attempt-$log_index.log"
  if ((attempt == 1)); then first_log=$attempt_log; fi
  watchdog_log="$log_dir/watchdog-attempt-$log_index.log"
  # Reserve the log before sampling the budget. Drain tee before discarding
  # it on a pre-launch exit, even if tee has not finished opening the file.
  : >"$attempt_log"
  exec {log_fd}> >(tee -a "$attempt_log")
  log_pid=$!
  preparing=1
  # GNU timeout also reports forwarded TERM. Anchor the first signal to the
  # same clock sample as the budget, even if the monitor reads the limit late.
  coproc WATCHDOG {
    exec python3 -c '
import os
import re
import sys
import time

with open(os.fsencode(sys.argv[1]), "wb", buffering=0) as log:
    print("ready", flush=True)
    config = sys.stdin.buffer.readline()
    if not config:
        sys.exit(1)
    # Relay the launch sample to the parent. Only subsequent lines are
    # diagnostics from GNU timeout.
    start, checked, limit, source = config.decode("ascii").split()
    deadline = float(start) + float(limit)
    print(checked, limit, source, flush=True)
    first_term = None
    for line in sys.stdin.buffer:
        observed = time.monotonic()
        if first_term is None and re.search(rb"\bTERM\b", line):
            first_term = observed
        log.write(line)
sys.exit(0 if first_term is not None and first_term >= deadline else 1)
' "$watchdog_log"
  }
  watchdog_pid=$!
  if [[ -z "${WATCHDOG[0]:-}" ]] || ! read -r state <&"${WATCHDOG[0]}" || [[ "$state" != ready ]]; then
    echo "$test_label: watchdog initialization failed" >&2
    exit 1
  fi
  # Parse durations and prepare descriptors before the final clock sample.
  bounds=$(flagcx_ci_limit_timeout "$test_timeout" bounds 0) || {
    echo "$test_label: invalid timeout or deadline; invocation not run" >&2
    exit 2
  }
  read -r seconds source cutoff <<< "$bounds"
  # Preserve heredoc input. Bash closes coprocess descriptors for background
  # commands and can release them as soon as the monitor finishes.
  exec {input_fd}<&0 {sample_fd}<&"${WATCHDOG[0]}"
  watchdog_in=${WATCHDOG[1]}
  exec {watchdog_fd}>&"$watchdog_in" {watchdog_in}>&-
  # Replace the launcher in place so shell scheduling and command preparation
  # cannot grant extra time. The monitor and evidence use the same sample.
  python3 -c '
import os
import signal
import sys
import time

seconds, source, cutoff, context = sys.argv[1:5]
command = sys.argv[5:]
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
os.write(2, f"{start} {now} {duration} {source}\n".encode())
if limit <= 0:
    sys.exit(124)
if header:
    os.write(1, header)
command[command.index("DURATION")] = duration + "s"
os.execv(command[0], command)
' "$seconds" "$source" "$cutoff" "$attempt_context" \
    "$timeout_program" --verbose --signal=TERM --kill-after="$test_kill_after" \
    DURATION bash -c 'exec "$@" 2>&1' bash "$@" \
    <&"$input_fd" >&"$log_fd" 2>&"$watchdog_fd" {watchdog_fd}>&- &
  active_pid=$!
  exec {watchdog_fd}>&- {input_fd}<&-
  if ! read -r checked_at duration timeout_source <&"$sample_fd"; then
    echo "$test_label: could not obtain watchdog launch time" >&2
    exit 1
  fi
  exec {sample_fd}<&-
  deadline_record="checked_at=$checked_at workload=${FLAGCX_CI_WORKLOAD_DEADLINE:--}"
  deadline_record+=" suite=${FLAGCX_CI_TEST_DEADLINE:--} mode=${FLAGCX_CI_MODE_DEADLINE:--}"
  if [[ "$duration" == 0 ]]; then
    wait "$active_pid" || true
    active_pid=
    if [[ -n "$attempt_context" ]]; then
      marker="${attempts_dir:-$log_dir}/budget-exhausted-$attempt.log"
      printf 'status=NOT_RUN reason=budget_exhausted source=%s %s %s\n' \
        "$timeout_source" "$deadline_record" "$attempt_context" >"$marker.tmp"
      mv "$marker.tmp" "$marker"
    fi
    echo "$test_label: $timeout_source cumulative budget exhausted; invocation not run" >&2
    exit 124
  fi
  preparing=0
  effective_timeout="${duration}s"
  printf -v timeout_record 'configured=%s effective=%s source=%s kill_after=%s' \
    "$test_timeout" "$effective_timeout" "$timeout_source" "$test_kill_after"
  if [[ -n "${FLAGCX_CI_WORKLOAD_DEADLINE:-}${FLAGCX_CI_TEST_DEADLINE:-}${FLAGCX_CI_MODE_DEADLINE:-}" ]]; then
    timeout_record+=" $deadline_record"
  fi
  if [[ -n "$attempt_context" ]]; then
    timeout_record+=" $attempt_context"
  fi
  if [[ -n "$attempts_dir" ]]; then
    echo "$attempt" >"$attempts_dir/last-attempt"
    echo "$test_label attempt $attempt logs: $FLAGCX_CI_LOG_DIR"
  fi
  if [[ -n "$attempt_context" ]]; then
    printf '%s\n' "$timeout_record" >"$log_dir/timeout.log"
  fi
  echo "Starting $test_label (attempt $attempt/$max_attempts, timeout=$test_timeout, kill-after=$test_kill_after, effective-timeout=$effective_timeout, limit-source=$timeout_source)"
  if [[ "$diagnostics_after" != off ]]; then
    if diagnostic_delay=$(awk -v requested="$diagnostics_after" -v limit="${effective_timeout%s}" \
      'BEGIN { ceiling = limit * 0.75; print ((requested == "auto" || requested + 0 > ceiling) ? ceiling : requested + 0) }') &&
       [[ -n "$diagnostic_delay" ]]; then
      python3 "$script_dir/collect_process_stacks.py" \
        --pid "$active_pid" --delay "$diagnostic_delay" \
        --label "$test_label" --output "$log_dir/attempt-$attempt-stacks.log" &
      diagnostic_pid=$!
    else
      echo "$test_label: stack sampler unavailable; retaining workload status" >&2
    fi
  fi
  status=0
  wait "$active_pid" || status=$?
  cleanup_workload
  expired=0
  if wait "$watchdog_pid"; then expired=1; fi
  watchdog_pid=
  cat "$watchdog_log" >&"$log_fd"
  exec {log_fd}>&-
  wait "$log_pid"
  if [[ "$status" == 0 && "${FLAGCX_CI_REQUIRE_GTEST_PASS:-0}" == 1 ]] &&
     ! grep -Eq '\[ *PASSED *\] +[1-9][0-9]* tests?\.' "$attempt_log"; then
    echo "$test_label exited successfully without a passing GTest case" >&2
    status=1
  fi
  if [[ "$status" == 0 ]]; then
    if ((attempt > 1)); then
      if [[ -n "$retry_report" ]]; then
        # The caller still needs to validate the command's output.
        printf '%s %s\n' "$((attempt - 1))" "$first_log" >"$retry_report"
      else
        flagcx_ci_report_retry "$test_label" "$((attempt - 1))" "$first_log"
      fi
    fi
    exit 0
  fi
  if [[ ( "$status" == 124 || "$status" == 137 ) && "$expired" == 1 ]]; then
    printf '%s\n' "$timeout_record" >"$log_dir/timeout-expired-$log_index.log" || echo "Could not save watchdog evidence" >&2
    echo "$test_label watchdog expired on attempt $attempt (effective-timeout=$effective_timeout, limit-source=$timeout_source, configured-timeout=$test_timeout)" >&2
  elif [[ "$status" == 124 || "$status" == 137 ]]; then
    echo "$test_label command exited with status=$status; watchdog expiry not confirmed" >&2
  fi
  echo "$test_label attempt $attempt failed with exit=$status; log saved to $attempt_log" >&2
  if [[ -n "${FLAGCX_CI_ATTEMPT_FAILURE_HOOK:-}" ]]; then
    diagnostic_log="$log_dir/diagnostics-attempt-$attempt.log"
    diagnostic_status=0
    bash "$FLAGCX_CI_ATTEMPT_FAILURE_HOOK" "$test_label" "$attempt" \
      "$status" >"$diagnostic_log" 2>&1 || diagnostic_status=$?
    cat "$diagnostic_log"
    if ((diagnostic_status == 86)); then
      echo "$test_label: RDMA devices disappeared before retry; diagnostics saved to $diagnostic_log" >&2
      exit "$status"
    fi
  fi
  if ((attempt == max_attempts)) || [[ "$status" == 130 || "$status" == 143 || "$status" == 126 || "$status" == 127 ]]; then
    exit "$status"
  fi
  echo "$test_label failed with exit=$status; retrying once" >&2
  attempt=$((attempt + 1))
done
