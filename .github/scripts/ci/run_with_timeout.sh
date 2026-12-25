#!/usr/bin/env bash

set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/timeouts.sh"
test_timeout="$FLAGCX_CI_TEST_TIMEOUT"
test_kill_after="${FLAGCX_CI_TEST_KILL_AFTER:-30s}"
grace_seconds=$(flagcx_ci_seconds "$test_kill_after") || exit 2
[[ "$grace_seconds" != 0.000000 ]] || exit 2
test_label="${FLAGCX_CI_TEST_LABEL:-test invocation}"
max_attempts="${FLAGCX_CI_TEST_MAX_ATTEMPTS:-1}"
diagnostics_after="${FLAGCX_CI_TEST_DIAGNOSTICS_AFTER:-auto}"
log_root="${FLAGCX_CI_LOG_DIR:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}/flagcx-ci-attempts}"
safe_label=$(printf '%s' "$test_label" | tr -c 'A-Za-z0-9_.-' '_')

attempts_dir=
xml_check=()
if [[ "${1:-}" == --check-rank-xml ]]; then
  xml_root="$log_root/${2:?Expected a report type}"
  xml_check=(python3 "$script_dir/check_required_gtests.py")
  shift 2
  while (($#)) && [[ "$1" != -- ]]; do
    xml_check+=("$1")
    shift
  done
  (($# && ${#xml_check[@]} > 2)) || exit 2
  shift
  xml_args=("$@")
elif [[ "${1:-}" == --isolate-attempts ]]; then
  if [[ -z "${2:-}" ]]; then
    echo "$1 requires a path" >&2
    exit 2
  fi
  attempts_dir=$2
  shift 2
fi
retry_container=
if [[ -n "$attempts_dir" && "${1:-}" == --retry-container ]]; then
  retry_container=${2:?Expected a container name}
  shift 2
fi
if [[ $# -eq 0 ]]; then
  echo "Usage: $0 [--isolate-attempts DIR | --check-rank-xml TYPE CHECK ... -- INDEX] <command> [arguments...]" >&2
  exit 2
fi
if [[ "$max_attempts" != 1 && "$max_attempts" != 2 ]]; then
  echo "FLAGCX_CI_TEST_MAX_ATTEMPTS must be 1 or 2" >&2
  exit 2
fi
if ! type -P timeout >/dev/null; then
  echo "GNU timeout is required to run CI tests" >&2
  exit 1
fi
active_pid=
authorized=0
flagcx_ci_check_suite
suite=${FLAGCX_CI_SUITE_CONTROL:-}
suite_claimed=0
completion_fd=${FLAGCX_CI_COMPLETION_FD:-}
workload_id=${FLAGCX_CI_PERF_WORKLOAD_ID:-}
unset FLAGCX_CI_SUITE_CONTROL FLAGCX_CI_COMPLETION_FD FLAGCX_CI_PERF_WORKLOAD_ID
disposition=complete
diagnostic_pid=
cleanup_started=
remaining_grace() {
  awk -v start="$cleanup_started" -v now="${EPOCHREALTIME:-$(flagcx_ci_now)}" \
    -v limit="$grace_seconds" 'BEGIN {
      remaining = limit - (now > start ? now - start : 0)
      if (remaining >= 0.000001) printf "%.6fs", remaining
    }'
}
wait_for_cleanup() {
  # A foreground timeout defers cancellation until the entire grace period
  # elapses. Use an interruptible wait for the cleanup poll. During cancellation traps are disabled.
  if [[ -n "$pending_cancel" ]]; then
    timeout "$@"
    return
  fi
  local rc=0 owns_timeout_group=1
  registering=1
  timeout "$@" &
  flagcx_ci_child_pid=$!
  finish_registration
  wait "$flagcx_ci_child_pid" || rc=$?
  flagcx_ci_child_pid=
  return "$rc"
}
finish_targets() {
  local grace target
  grace=$(remaining_grace) || grace=
  # Zero means unlimited to GNU timeout. KILL bounds the poll even when
  # cancellation has disabled TERM in the parent shell.
  if [[ -n "$grace" ]] && wait_for_cleanup --signal=KILL "$grace" \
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
  local sampler_rc=0
  cleanup_started=${cleanup_started:-${EPOCHREALTIME:-$(flagcx_ci_now)}}
  if [[ -n "$log_pid" ]]; then
    close_log_writer
    targets+=("$log_pid")
  fi
  if [[ -n "$diagnostic_pid" ]]; then
    kill -TERM "$diagnostic_pid" 2>/dev/null || true
    targets+=("$diagnostic_pid")
  fi
  if [[ -n "$active_pid" ]]; then
    # Keep the supervisor alive to reap ranks in other process groups.
    if ((!authorized)); then
      # Startup code may still ignore TERM. No payload can exist yet.
      kill -KILL "$active_pid" 2>/dev/null || true
    else
      flagcx_ci_terminate_child "$active_pid"
    fi
    targets+=("$active_pid")
  fi
  if ((${#targets[@]})); then finish_targets "${targets[@]}"; fi
  if [[ -n "$diagnostic_pid" ]]; then
    wait "$diagnostic_pid" 2>/dev/null || sampler_rc=$?
    if ((sampler_rc != 0 && sampler_rc != 143)); then
      echo "$test_label: stack sampler exit=$sampler_rc; retaining workload status" >&2
    fi
    diagnostic_pid=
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
cancel_workload() {
  pending_cancel=${pending_cancel:-$1}
  if ((registering)); then return; fi
  trap '' INT TERM
  cleanup_started=${cleanup_started:-${EPOCHREALTIME:-$(flagcx_ci_now)}}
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
last_attempt=
staging=
log_dir=
preparing=0
cleanup_on_exit() {
  if [[ -n "${permit:-}" ]]; then exec {permit}>&-; fi
  cleanup_workload
  if [[ -n "$log_pid" ]]; then wait "$log_pid" 2>/dev/null || true; fi
  # Preserve even empty logs whenever the command may have started.
  if ((authorized)) || [[ -z "$staging" && "$preparing" == 0 ]]; then return 0; fi
  local left selector= dir=
  if ((preparing)); then selector=$last_attempt; dir=$log_dir; fi
  left=$(remaining_grace)
  [[ -n "$left" ]] || return 1
  # Rollback can touch the same stalled filesystem as setup. Share the
  # cleanup deadline and restore readiness only after all other repairs.
  timeout --signal=KILL "$left" bash -ec '
    staging=$1 label=$2 selector=$3 attempt=$4 dir=$5 published=$6
    if [[ -n "$staging" && -d "$staging" ]]; then
      rmdir -- "$staging"/"$label".?????? 2>/dev/null || true
      rmdir -- "$staging"
    fi
    if [[ -n "$selector" ]]; then
      if [[ -f "$selector.tmp" ]]; then
        rm -f -- "$selector.tmp"
      elif ((attempt == 1)); then
        rm -f -- "$selector"
      else
        printf "%s\n" "$((attempt - 1))" >"$selector.tmp"
        mv -- "$selector.tmp" "$selector"
      fi
    fi
    if [[ -n "$dir" && -d "$dir" ]]; then
      rm -f -- "$7" "$8" "$dir/.attempt.pipe" "$dir/.attempt.pipe.start"
      if [[ -n "$selector" ]]; then rmdir -- "$dir" "$published"; fi
    fi
  ' bash "$staging" "$safe_label" "$selector" "$attempt" "$dir" "${FLAGCX_CI_LOG_DIR:-}" \
    "${attempt_log:-}" "${watchdog_log:-}"
}
cleanup_marker() {
  local end
  end=$(awk -v start="$cleanup_started" -v grace="$grace_seconds" 'BEGIN {printf "%.6f", start + grace}')
  flagcx_ci_marker "$end" "$@"
}
report_completion() {
  local rc=$?
  trap - EXIT
  if ! cleanup_on_exit; then
    echo "$test_label: startup rollback unconfirmed" >&2
    disposition=pending
    rc=125
  elif ((!authorized)) && [[ "$disposition" == pending ]]; then
    disposition=complete
  fi
  if ((${#xml_check[@]} && authorized)) && [[ "$disposition" != pending ]]; then
    # On interruption publish whatever exists, without validating or
    # announcing success. Never extend the existing cleanup grace.
    local left
    left=$(remaining_grace)
    if [[ -n "$left" ]]; then
      timeout --signal=KILL "$left" "${xml_check[@]}" --attempt "$attempt" --publish-only || true
    fi
  fi
  if [[ -n "$pending_cancel" || "$disposition" == cancelled ]]; then
    disposition=cancelled
    rc=${pending_cancel:-$rc}
    if [[ -n "$suite" ]]; then cleanup_marker "$suite/cancelled-$rc" || true; fi
  fi
  # Suite readiness, workload receipt and MPI completion must all withhold
  # confirmation on a failed drain. Preserve the original exit and cancellation.
  if [[ "$disposition" == complete && "${log_failed:-0}" != 0 ]]; then
    disposition=pending
  fi
  if [[ -n "$workload_id" && "$disposition" == complete && "${log_failed:-1}" == 0 ]] &&
     ((authorized && rc != 125 && rc != 130 && rc != 143)); then
    cleanup_marker "$log_root/perf/$FLAGCX_CI_PLATFORM/workload.tmp" "$workload_id $rc" || {
      if ((rc == 0)); then rc=125; fi
    }
  fi
  if ((suite_claimed)) && [[ "$disposition" == complete ]]; then
    if ! cleanup_marker "$suite/ready"; then
      echo "$test_label: cannot restore suite readiness" >&2
      disposition=pending
      rc=125
    fi
  fi
  if [[ -n "$completion_fd" && "$disposition" != pending ]]; then
    printf '%s %s\n' "$disposition" "$rc" >&"$completion_fd"
  fi
  exit "$rc"
}
trap report_completion EXIT
trap 'cancel_workload 130' INT
trap 'cancel_workload 143' TERM

# Callers can bind the attempt and deadline logs to the same invocation.
attempt_context=${FLAGCX_CI_ATTEMPT_CONTEXT:-}
unset FLAGCX_CI_ATTEMPT_CONTEXT

budget_exhausted() {
  if [[ -n "$attempt_context" ]]; then
    local marker="${attempts_dir:-${log_dir:-$log_root}}/budget-exhausted-$attempt.log"
    cleanup_started=${cleanup_started:-$(flagcx_ci_now)}
    timeout --signal=KILL "$(remaining_grace)" bash -ec '
      printf "status=NOT_RUN reason=budget_exhausted source=%s checked_at=%s %s %s\n" \
        "$2" "$3" "$4" "$5" >"$1.tmp"
      mv -- "$1.tmp" "$1"
    ' bash "$marker" "$1" "$2" "$deadline_fields" "$attempt_context" || exit 125
  fi
  echo "$test_label: $1 cumulative budget exhausted; invocation not run" >&2
  exit 124
}

# Bound supervisor startup and command preparation by the earliest deadline.
startup_remaining() {
  local now
  now=$(flagcx_ci_now)
  wait_seconds=$(awk -v now="$now" -v begin="$startup_begin" -v seconds="$seconds" -v end="$cutoff" '
    BEGIN {
      left = seconds - (now - begin)
      if (end != "-" && end - now <= 0) print "expired"
      else if (left <= 0) print "timeout"
      else printf "%.6f", (end != "-" && end - now < left) ? end - now : left
    }')
  if [[ "$wait_seconds" == expired ]]; then
    budget_exhausted "$source" "$now"
  elif [[ "$wait_seconds" == timeout || "$wait_seconds" == 0.000000 ]]; then
    echo "$test_label: watchdog startup timed out" >&2
    exit 124
  fi
}

startup_step() {
  local rc
  flagcx_ci_setup "" "$startup_end" "$@" || {
    rc=$?
    startup_remaining
    exit "$rc"
  }
}

unconfirmed_cleanup() {
  echo "$test_label: watchdog completion unconfirmed on attempt $attempt ($1)" >&2
  disposition=pending
  cleanup_started=${cleanup_started:-$(flagcx_ci_now)}
  # Begin termination immediately. Record the failure before EXIT drains tee,
  # which can consume the entire remaining grace if a writer was detached.
  if [[ -n "$active_pid" ]]; then flagcx_ci_terminate_child "$active_pid"; fi
  cleanup_marker "$log_dir/cleanup-failed" || echo "$test_label: cannot record cleanup failure" >&2
  exit 125
}

startup_failed() {
  if (($1 == 124 || $1 > 128)); then
    echo "$test_label: watchdog startup timed out waiting for $2" >&2
    exit 124
  fi
  echo "$test_label: watchdog initialization failed waiting for $2" >&2
  exit 1
}

# Reuse the mode supervisor for post-processing. It reaps orphaned workers
# even when the diagnostic shell exits before its TERM-ignoring children.
run_auxiliary() {
  local end=$1 limit rc=0 cause reported
  auxiliary_completed=0
  shift
  limit=$(flagcx_ci_remaining_until "$end") || return 124
  cleanup_started=
  flagcx_ci_open_control "$fifo" "$end" || return "$?"
  registering=1
  FLAGCX_CI_TEST_DEADLINE="$end" python3 -B "$script_dir/timeout_helper.py" mode \
    "${limit%s}" "$grace_seconds" "$@" </dev/null 3>&"$control" 4<&"$permit_in" \
    {permit}>&- {permit_in}<&- {control}>&- {sample_fd}<&- &
  active_pid=$!
  finish_registration
  if ! flagcx_ci_ready "$(flagcx_ci_wait_seconds "$end" 0)" ||
     ! flagcx_ci_authorize; then
    kill -KILL "$active_pid" 2>/dev/null || true
    wait "$active_pid" 2>/dev/null || true
    active_pid=
    exec {sample_fd}<&-
    if [[ -n "$permit" ]]; then exec {permit}>&-; permit=; fi
    flagcx_ci_remaining_until "$end" >/dev/null || return 124
    return 125
  fi
  flagcx_ci_read_completion "$end" "$grace_seconds" ||
    unconfirmed_cleanup "lost post-processing supervisor"
  exec {sample_fd}<&-
  wait "$active_pid" || rc=$?
  active_pid=
  [[ "$reported" == "$rc" ]] || unconfirmed_cleanup "post-processing exit=$rc"
  if [[ "$cause" == cancelled ]]; then
    disposition=cancelled
    exit "$rc"
  fi
  if [[ "$cause" == complete ]]; then auxiliary_completed=1; fi
  if ((rc == 0)); then flagcx_ci_remaining_until "$end" >/dev/null || return 124; fi
  return "$rc"
}

finish_attempts() {
  local rc=$1 check_rc=0
  if ((${#xml_check[@]})); then
    # Validation consumes only the final attempt's remaining time. The
    # suite stays claimed until this check and any retry report have exited.
    run_auxiliary "$command_deadline" "${xml_check[@]}" --attempt "$attempt" || check_rc=$?
    # A completed checker already published permissions. If the deadline
    # prevented completion (even before launch), EXIT can still publish
    # within the remaining grace, without parsing or retrying validation.
    if ((auxiliary_completed)); then xml_check=(); fi
    if ((check_rc == 124)); then echo "$test_label: XML validation timed out" >&2; fi
    if ((rc == 0)); then rc=$check_rc; fi
  fi
  if ((rc == 0 && attempt > 1)); then
    # Opening the summary can block even after the workload has exited.
    cleanup_started=
    flagcx_ci_setup "" "$command_deadline" bash -ec \
      'source "$1"; flagcx_ci_report_retry "$2" "$3" "$4"' \
      bash "$script_dir/timeouts.sh" "$test_label" "$((attempt - 1))" "$first_log" || rc=$?
    if ((rc == 124)); then echo "$test_label: retry report timed out" >&2; fi
  fi
  exit "$rc"
}

attempt=1
while ((attempt <= max_attempts)); do
  cleanup_started=
  authorized=0
  startup_begin=$(flagcx_ci_now)
  bounds=$(flagcx_ci_limit_timeout "$test_timeout" bounds 0) || {
    echo "$test_label: invalid timeout or deadline; invocation not run" >&2
    exit 2
  }
  read -r seconds source cutoff <<< "$bounds"
  deadline_fields="workload=${FLAGCX_CI_WORKLOAD_DEADLINE:--} suite=${FLAGCX_CI_TEST_DEADLINE:--} mode=${FLAGCX_CI_MODE_DEADLINE:--}"
  if [[ "$cutoff" != - ]] && awk -v start="$startup_begin" -v end="$cutoff" 'BEGIN {exit (end > start)}'; then
    # No preparation time remains. Only a NOT_RUN record can require a directory.
    if [[ -z "$attempt_context" ]]; then budget_exhausted "$source" "$startup_begin"; fi
  fi
  startup_end=$(awk -v grace="$grace_seconds" -v start="$startup_begin" -v limit="$seconds" -v end="$cutoff" '
    BEGIN {
      # Even an already expired request may need a directory for NOT_RUN.
      stop = start + limit
      if (end != "-" && end <= start) stop = start + grace
      else if (end != "-" && end < stop) stop = end
      printf "%.6f", stop
    }')
  log_index=$attempt
  if ((${#xml_check[@]})); then
    # XML setup, MPI and final validation share this attempt's deadline.
    if [[ "$cutoff" == - ]] || awk -v end="$startup_end" -v outer="$cutoff" 'BEGIN {exit !(end < outer)}'; then
      cutoff=$startup_end
      source=invocation
    fi
    if ((attempt == 1)); then
      flagcx_ci_setup xml_dir "$startup_end" bash -ec '
        mkdir -p "$2"
        dir=$(mktemp -d "$2/results.XXXXXX")
        # Host artifact uploads must be able to read root-created reports.
        chmod 0755 "$1" "$2" "$dir"
        echo "$dir"
      ' bash "$log_root" "$xml_root" || exit "$?"
      xml_check+=(--rank-root "$xml_dir")
    fi
    set -- bash "$script_dir/run_gtest_rank_xml.sh" --launch "$xml_dir/attempt-$attempt" "${xml_args[@]}"
  fi
  if [[ -n "$attempts_dir" ]]; then
    export FLAGCX_CI_LOG_DIR="$attempts_dir/attempt-$attempt"
    log_index=1
    last_attempt="$attempts_dir/last-attempt"
  fi
  if ((attempt == 1)) || [[ -n "$attempts_dir" ]]; then
    if [[ -n "$attempts_dir" ]]; then staging="$attempts_dir/.preparing-$attempt-$$-$RANDOM"; fi
    flagcx_ci_setup log_dir "$startup_end" bash -ec '
      mkdir -p "$1"
      root=$1
      if [[ -n "$2" ]]; then
        if [[ "$3" == 1 ]]; then mkdir "$2"; fi
        root=$5
        mkdir "$root"
      fi
      dir=$(mktemp -d "$root/$4.XXXXXX")
      chmod 755 "$dir"
      echo "$dir"
    ' bash "$log_root" "$attempts_dir" "$attempt" "$safe_label" "$staging" || {
      rc=$?
      log_dir=
      startup_remaining
      exit "$rc"
    }
    if [[ -n "$attempts_dir" ]]; then
      log_dir="$FLAGCX_CI_LOG_DIR/${log_dir##*/}"
    fi
  fi
  attempt_log="$log_dir/attempt-$log_index.log"
  if ((attempt == 1)); then first_log=$attempt_log; fi
  watchdog_log="$log_dir/watchdog-attempt-$log_index.log"
  # Reserve the log before sampling the budget. Drain tee before discarding
  # it on a pre-launch exit, even if tee has not finished opening the file.
  preparing=1
  startup_remaining
  fifo="$log_dir/.attempt.pipe"
  startup_step bash -ec '
    if [[ -n "$1" ]]; then
      printf "%s\n" "$2" >"$1.tmp"
      mv -- "$3" "$4"
    fi
    : >"$5"
    exec mkfifo -m 600 "$6"
  ' bash "$last_attempt" "$attempt" "$staging" "${FLAGCX_CI_LOG_DIR:-}" "$attempt_log" "$fifo"
  staging=
  registering=1
  exec {anchor}<>"$fifo" {log_input}<"$fifo" {log_fd}>"$fifo" {anchor}>&-
  tee -a "$attempt_log" <&"$log_input" {log_input}<&- {log_fd}>&- &
  log_pid=$!
  exec {log_input}<&-
  finish_registration
  startup_step rm -f -- "$fifo"
  startup_remaining
  flagcx_ci_open_control "$fifo" "$startup_end" || {
    rc=$?
    startup_remaining
    exit "$rc"
  }
  exec {input_fd}<&0
  startup_remaining
  registering=1
  python3 -B "$script_dir/timeout_helper.py" launch "$seconds" "$source" "$cutoff" "$attempt_context" "$last_attempt" \
    "$grace_seconds" "$watchdog_log" "$startup_end" bash -c 'exec "$@" 2>&1' bash "$@" \
    <&"$input_fd" 3>&"$control" 4<&"$permit_in" >&"$log_fd" \
    {permit}>&- {permit_in}<&- {control}>&- {input_fd}<&- {sample_fd}<&- {log_fd}>&- &
  active_pid=$!
  exec {input_fd}<&-
  finish_registration
  flagcx_ci_ready "$wait_seconds" || {
    rc=$?
    startup_remaining
    startup_failed "$rc" supervisor
  }
  startup_remaining
  # The runner must also stop if this shell dies before it can report failure.
  disposition=pending
  # Hold the suite across retries and log drain. If cancellation consumes
  # the remaining grace, a missing ready marker still stops the next phase.
  if [[ -n "$suite" ]] && ((!suite_claimed)); then
    suite_claimed=1
    startup_step rm -- "$suite/ready"
  fi
  startup_remaining
  flagcx_ci_authorize || startup_failed "$?" supervisor
  read -r -t "$wait_seconds" checked_at duration timeout_source command_deadline <&"$sample_fd" ||
    unconfirmed_cleanup "lost launch sample"
  [[ -n "$command_deadline" ]] || unconfirmed_cleanup "invalid launch sample"
  deadline_record="checked_at=$checked_at $deadline_fields"
  if [[ "$duration" == 0 ]]; then
    # The helper explicitly declined launch. No payload exists.
    authorized=0
    if [[ "$timeout_source" == invocation ]]; then startup_failed 124 supervisor; fi
    budget_exhausted "$timeout_source" "$checked_at"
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
    record_deadline=$command_deadline
    flagcx_ci_start_budget record_deadline "$test_kill_after"
    flagcx_ci_marker "$record_deadline" "$log_dir/timeout.log" "$timeout_record" ||
      unconfirmed_cleanup "cannot publish timeout record"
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
  close_log_writer
  # A missing acknowledgement after granting permission cannot prove
  # that MPI never started. Leave recovery to the enclosing subreaper.
  flagcx_ci_read_completion "$command_deadline" "$grace_seconds" ||
    unconfirmed_cleanup "lost supervisor"
  exec {sample_fd}<&-
  status=0
  wait "$active_pid" || status=$?
  active_pid=
  [[ "$reported" == "$status" ]] || unconfirmed_cleanup "exit=$status"
  if [[ "$cause" == cancelled ]]; then
    disposition=cancelled
  else
    disposition=complete
  fi
  completed_at=${EPOCHREALTIME:-$(flagcx_ci_now)}
  expired=0
  log_failed=0
  if [[ "$cause" == timeout && ( "$status" == 124 || "$status" == 137 ) ]] &&
     awk -v done_at="$completed_at" -v end="$command_deadline" 'BEGIN {exit (done_at < end)}'; then
    expired=1
    # Preserve confirmed expiry even when tee uses the rest of the grace.
    cleanup_marker "$log_dir/timeout-expired-$log_index.log" "$timeout_record" || {
      echo "Could not save watchdog evidence" >&2
      log_failed=1
    }
  elif [[ "$cause" != complete ]]; then
    log_failed=1
  fi
  cleanup_workload
  if ! wait "$log_pid" 2>/dev/null; then
    echo "$test_label: log drain failed on attempt $attempt; partial log saved to $attempt_log" >&2
    log_failed=1
  fi
  log_pid=
  if ((log_failed && status == 0)); then exit 1; fi
  if [[ "$status" == 0 && "${FLAGCX_CI_REQUIRE_GTEST_PASS:-0}" == 1 ]] &&
     ! grep -Eq '\[ *PASSED *\] +[1-9][0-9]* tests?\.' "$attempt_log"; then
    echo "$test_label exited successfully without a passing GTest case" >&2
    status=1
  fi
  if [[ "$status" == 0 ]]; then finish_attempts 0; fi
  if ((expired)); then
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
      hook_end=${FLAGCX_CI_TEST_DEADLINE:-}
      flagcx_ci_start_budget hook_end "$hook_timeout"
      run_auxiliary "$hook_end" bash -c '
          log=$1; shift
          rc=0
          bash "$@" >"$log" 2>&1 || rc=$?
          cat "$log"
          exit "$rc"
        ' bash "$diagnostic_log" "$FLAGCX_CI_ATTEMPT_FAILURE_HOOK" "$test_label" "$attempt" "$status" ||
        diagnostic_status=$?
    else
      echo "$test_label: no remaining budget for failure diagnostics" >&2
    fi
    if ((diagnostic_status == 86)); then
      echo "$test_label: RDMA devices disappeared before retry; diagnostics saved to $diagnostic_log" >&2
      finish_attempts "$status"
    fi
  fi
  if ((attempt == max_attempts)) || [[ "$status" == 126 || "$status" == 127 ]]; then
    finish_attempts "$status"
  fi
  if [[ -n "$retry_container" ]]; then
    # The CLI exiting does not establish that the daemon stopped its container.
    # Keep the absolute outer cutoff even if publishing the marker is slow.
    cleanup_limit=$cutoff
    if [[ "$cleanup_limit" == - ]]; then cleanup_limit=; fi
    if ! flagcx_ci_start_budget cleanup_limit "$test_kill_after" ||
       ! flagcx_ci_marker "$cleanup_limit" "$attempts_dir/cleanup-deadline" "$cleanup_limit" ||
       ! flagcx_ci_setup "" "$cleanup_limit" \
         bash "$script_dir/run_hardware_container.sh" --before-perf-retry "$retry_container" "$FLAGCX_CI_LOG_DIR" "$status"; then
      echo "$test_label: cleanup unconfirmed, refusing container retry" >&2
      exit "$status"
    fi
    flagcx_ci_setup "" "$cleanup_limit" rm -- "$attempts_dir/cleanup-deadline" || exit "$status"
  fi
  echo "$test_label failed with exit=$status; retrying once" >&2
  attempt=$((attempt + 1))
done
