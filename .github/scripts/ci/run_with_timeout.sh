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
stop_helper() {
  # TERM can arrive before the background shell resets the parent's traps.
  # Bound cleanup even if a just-forked sampler misses that first signal.
  local pid=$1 delay
  if kill -TERM "$pid" 2>/dev/null && [[ -n "$pending_cancel" ]]; then
    for delay in 0.01 0.05 0.1 0.2; do
      if ! kill -0 "$pid" 2>/dev/null; then break; fi
      sleep "$delay"
    done
    if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null || true; fi
  fi
  wait "$pid" 2>/dev/null || true
}
finish_targets() {
  local start=$1 grace=$test_kill_after target
  shift
  # A bare return inside an EXIT trap can inherit the original failure and
  # abort the rest of cleanup under set -e.
  if (($# == 0)); then return 0; fi
  if [[ -n "$start" ]]; then
    grace=$(awk -v start="$start" -v now="${EPOCHREALTIME:-$(flagcx_ci_now)}" \
      -v limit="$(flagcx_ci_seconds "$test_kill_after")" 'BEGIN {
        remaining = limit - (now > start ? now - start : 0)
        if (remaining >= 0.000001) printf "%.6fs", remaining
      }') || grace=
  fi
  # Zero means unlimited to GNU timeout. KILL bounds the poll even when
  # cancellation has disabled TERM in the parent shell.
  # Only the final log wait needs a second interruptible wrapper. During
  # workload shutdown the WATCHDOG coprocess can still be active.
  local -a poll=(timeout)
  if [[ -z "$active_pid" && -z "$pending_cancel" ]]; then
    poll=(flagcx_ci_run_interruptible timeout)
  fi
  if [[ -n "$grace" ]] && "${poll[@]}" --signal=KILL "$grace" \
      bash -c 'for target; do
        while kill -0 -- "$target" 2>/dev/null; do
          # Older Bash can leave a finished tee as a zombie until wait.
          # Only single processes can be checked this way, never groups.
          if [[ "$target" != -* && $(ps -o stat= -p "$target" 2>/dev/null) == *Z* ]]; then
            break
          fi
          sleep 0.05
        done
      done' bash "$@" >/dev/null 2>&1; then
    return 0
  fi
  for target; do
    kill -KILL -- "$target" 2>/dev/null || true
  done
}
cleanup_workload() {
  local -a targets=()
  if [[ -n "$diagnostic_pid" ]]; then
    stop_helper "$diagnostic_pid"
    diagnostic_pid=
  fi
  if [[ -n "$active_pid" ]]; then
    # Nested timeout wrappers own separate process groups. Snapshot all of
    # them before stopping the root, while their parent links still exist.
    # Until GNU timeout creates its own group the launcher's group is ours.
    # Stop it directly before the process scan, and bound the wait for it too.
    if [[ ${1:-} != reaped ]] && ! kill -0 -- "-$active_pid" 2>/dev/null; then
      kill -TERM "$active_pid" 2>/dev/null || true
      # Close the handshake reader too. A launcher ignoring TERM must fail
      # its pending write instead of starting the command during the grace period.
      if ((preparing)); then
        kill -TERM "$watchdog_pid" 2>/dev/null || true
      fi
      targets+=("$active_pid")
    fi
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
      if [[ -n "$group_id" ]]; then
        targets+=("-$group_id")
        kill -TERM -- "-$group_id" 2>/dev/null || true
      fi
    done <<< "$groups_text"
  fi
  # An orphaned writer can outlive every group we found. Let tee drain
  # concurrently with workload shutdown, under the same cancellation limit.
  if [[ -n "$pending_cancel" && -n "$log_pid" ]]; then
    close_log_writer
    targets+=("$log_pid")
  fi
  # Before Bash 4.4, nounset rejects expansion of an empty array.
  if ((${#targets[@]})); then
    finish_targets "${cancel_started:-}" "${targets[@]}"
  fi
  if [[ -n "$active_pid" ]]; then
    wait "$active_pid" 2>/dev/null || true
    active_pid=
  fi
}
# Bash can run a trap after fork but before the assignment from $!.
# Defer exit only until registration, never across a read or wait.
registering=0
pending_cancel=
cancel_started=
cancel_workload() {
  pending_cancel=${pending_cancel:-$1}
  if ((registering)); then return; fi
  trap '' INT TERM
  cancel_started=${EPOCHREALTIME:-$(flagcx_ci_now)}
  flagcx_ci_cancel_child "$pending_cancel"
}
finish_registration() {
  registering=0
  if [[ -n "$pending_cancel" ]]; then cancel_workload "$pending_cancel"; fi
}
log_pid=
close_log_writer() {
  if [[ -n "$log_fd" ]]; then
    exec {log_fd}>&-
    log_fd=
  fi
}
drain_log() {
  local rc=0
  close_log_writer
  # Cancellation already bounds tee together with the process groups.
  # Otherwise a detached descendant can keep stdout open after any exit.
  if [[ -z "$pending_cancel" ]] && kill -0 "$log_pid" 2>/dev/null; then
    finish_targets "${1:-}" "$log_pid"
  fi
  wait "$log_pid" 2>/dev/null || rc=$?
  log_pid=
  return "$rc"
}
watchdog_pid=
watchdog_fd=
last_attempt=
preparing=0
cleanup_on_exit() {
  local launcher_pid=$active_pid
  cleanup_workload
  # Budget exhaustion, cancellation or a setup error can leave the monitor
  # waiting for its configuration. Never leave it behind on an early exit.
  if [[ -n "$watchdog_fd" ]]; then exec {watchdog_fd}>&-; fi
  if [[ -n "$watchdog_pid" ]]; then
    stop_helper "$watchdog_pid"
  fi
  if [[ -n "$log_pid" ]]; then drain_log 2>/dev/null || true; fi
  if [[ -n "$last_attempt" && -f "$last_attempt.tmp" ]]; then
    # The launcher has been reaped without publishing this isolated attempt.
    rm -f -- "$last_attempt.tmp"
  elif [[ -n "$launcher_pid" ]]; then
    # The command can exec before this shell reads the clock sample.
    # Preserve even empty logs if launch cannot be ruled out.
    return 0
  fi
  if ((preparing)); then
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
    last_attempt="$attempts_dir/last-attempt"
    printf '%s\n' "$attempt" >"$last_attempt.tmp"
  fi
  attempt_log="$log_dir/attempt-$log_index.log"
  if ((attempt == 1)); then first_log=$attempt_log; fi
  watchdog_log="$log_dir/watchdog-attempt-$log_index.log"
  # Reserve the log before sampling the budget. Drain tee before discarding
  # it on a pre-launch exit, even if tee has not finished opening the file.
  : >"$attempt_log"
  registering=1
  # Bash 4.3 can lose the exit status of a process substitution. Start
  # tee as a waitable child. Open both ends before forking so neither end
  # can block on open if cancellation arrives during setup.
  fifo="$log_dir/.attempt.pipe"
  mkfifo -m 600 "$fifo"
  exec {anchor}<>"$fifo" {log_input}<"$fifo" {log_fd}>"$fifo" {anchor}>&-
  rm -f -- "$fifo"
  tee -a "$attempt_log" <&"$log_input" {log_input}<&- {log_fd}>&- &
  log_pid=$!
  exec {log_input}<&-
  preparing=1
  finish_registration
  # GNU timeout also reports forwarded TERM. Anchor the first signal to the
  # same clock sample as the budget, even if the monitor reads the limit late.
  registering=1
  coproc WATCHDOG {
    exec {log_fd}>&-
    exec python3 -c '
import os
import re
import sys
import time

# Keep the diagnostic pipe open on group cancellation. Otherwise verbose
# GNU timeout can die from SIGPIPE before reaping the workload.
os.setpgid(0, 0)
with open(os.fsencode(sys.argv[1]), "wb", buffering=0) as log:
    print("ready", flush=True)
    config = sys.stdin.buffer.readline()
    if not config:
        sys.exit(1)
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
sys.exit(0 if first_term is not None and first_term >= deadline else 1)
' "$watchdog_log"
  }
  watchdog_pid=$!
  finish_registration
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
  # Route the pipe through stdout to clear the coprocess close-on-exec flag
  # on fd 3, then restore workload stdout before Python starts.
  registering=1
  python3 -c '
import os
import signal
import sys
import time

seconds, source, cutoff, context, last_attempt = sys.argv[1:6]
command = sys.argv[6:]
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
    sys.exit(124)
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
' "$seconds" "$source" "$cutoff" "$attempt_context" "$last_attempt" \
    "$timeout_program" --verbose --signal=TERM --kill-after="$test_kill_after" \
    DURATION bash -c 'exec "$@" 2>&1' bash "$@" \
    <&"$input_fd" >&"$watchdog_fd" 3>&1 >&"$log_fd" \
    {watchdog_fd}>&- {input_fd}<&- {sample_fd}<&- {log_fd}>&- &
  active_pid=$!
  exec {watchdog_fd}>&- {input_fd}<&-
  watchdog_fd=
  finish_registration
  if ! read -r checked_at duration timeout_source command_deadline <&"$sample_fd"; then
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
      registering=1
      python3 "$script_dir/collect_process_stacks.py" \
        --pid "$active_pid" --delay "$diagnostic_delay" \
        --label "$test_label" --output "$log_dir/attempt-$attempt-stacks.log" {log_fd}>&- &
      diagnostic_pid=$!
      finish_registration
    else
      echo "$test_label: stack sampler unavailable; retaining workload status" >&2
    fi
  fi
  status=0
  wait "$active_pid" || status=$?
  cleanup_workload reaped
  expired=0
  if wait "$watchdog_pid"; then expired=1; fi
  watchdog_pid=
  cat "$watchdog_log" >&"$log_fd"
  log_failed=0
  # Give tee at most one grace period, deducting any time already spent
  # past the effective command deadline, including workload shutdown.
  if ! drain_log "$command_deadline"; then
    echo "$test_label: log drain failed on attempt $attempt; partial log saved to $attempt_log" >&2
    log_failed=1
    if ((status == 0)); then exit 1; fi
  fi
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
  if ((log_failed || status == 130 || status == 143)); then exit "$status"; fi
  if [[ -n "${FLAGCX_CI_ATTEMPT_FAILURE_HOOK:-}" ]]; then
    diagnostic_log="$log_dir/diagnostics-attempt-$attempt.log"
    diagnostic_status=0
    if hook_timeout=$(flagcx_ci_limit_timeout "$test_timeout") && [[ "$hook_timeout" != 0.000000s ]]; then
      flagcx_ci_run_interruptible "$timeout_program" --signal=TERM --kill-after="$test_kill_after" \
        "$hook_timeout" bash "$FLAGCX_CI_ATTEMPT_FAILURE_HOOK" "$test_label" "$attempt" \
        "$status" >"$diagnostic_log" 2>&1 || diagnostic_status=$?
    else
      echo "$test_label: no remaining budget for failure diagnostics" >"$diagnostic_log"
    fi
    cat "$diagnostic_log"
    if ((diagnostic_status == 86)); then
      echo "$test_label: RDMA devices disappeared before retry; diagnostics saved to $diagnostic_log" >&2
      exit "$status"
    fi
  fi
  if ((attempt == max_attempts)) || [[ "$status" == 126 || "$status" == 127 ]]; then
    exit "$status"
  fi
  echo "$test_label failed with exit=$status; retrying once" >&2
  attempt=$((attempt + 1))
done
