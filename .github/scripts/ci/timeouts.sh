#!/usr/bin/env bash

# Shared stage limits. Absolute deadlines survive nested wrappers and MPI modes.
if [[ "${FLAGCX_CI_COVERAGE:-0}" == 1 ]]; then
  : "${FLAGCX_CI_BUILD_TIMEOUT:=20m}"
  : "${FLAGCX_CI_TEST_TIMEOUT:=10m}"
  : "${FLAGCX_CI_MPI_TIMEOUT:=15m}"
  : "${FLAGCX_CI_SUITE_TEST_BUDGET:=30m}"
  : "${FLAGCX_CI_RUNNER_PER_TEST_TIMEOUT:=5m}"
  : "${FLAGCX_CI_RUNNER_STAGE_BUDGET:=900}"
else
  : "${FLAGCX_CI_BUILD_TIMEOUT:=15m}"
  : "${FLAGCX_CI_TEST_TIMEOUT:=3m}"
  : "${FLAGCX_CI_MPI_TIMEOUT:=8m}"
  : "${FLAGCX_CI_SUITE_TEST_BUDGET:=20m}"
  : "${FLAGCX_CI_RUNNER_PER_TEST_TIMEOUT:=2m}"
  : "${FLAGCX_CI_RUNNER_STAGE_BUDGET:=600}"
fi
: "${FLAGCX_CI_BUILD_TEST_TIMEOUT:=10m}"
: "${FLAGCX_CI_PREFLIGHT_TIMEOUT:=3m}"
: "${FLAGCX_CI_IMPORT_TIMEOUT:=2m}"
: "${FLAGCX_CI_TORCH_BUILD_TIMEOUT:=15m}"
: "${FLAGCX_CI_TORCH_MODE_TIMEOUT:=20m}"
: "${FLAGCX_CI_TORCH_COVERAGE_TIMEOUT:=20m}"
: "${FLAGCX_CI_PERF_TIMEOUT:=15m}"
: "${FLAGCX_CI_PERF_MODE_BUDGET:=25m}"
: "${FLAGCX_CI_MPI_KILL_AFTER:=30s}"
: "${FLAGCX_CI_TEST_KILL_AFTER:=30s}"
export FLAGCX_CI_TEST_TIMEOUT FLAGCX_CI_MPI_TIMEOUT
export FLAGCX_CI_PERF_TIMEOUT FLAGCX_CI_PERF_MODE_BUDGET
export FLAGCX_CI_MPI_KILL_AFTER FLAGCX_CI_TEST_KILL_AFTER
export FLAGCX_CI_RUNNER_PER_TEST_TIMEOUT FLAGCX_CI_RUNNER_STAGE_BUDGET

# A sequential suite owns this directory across make, XML checks and
# platform overrides. Only the wrapper which consumed ready may restore it.
flagcx_ci_check_suite() {
  local dir=${FLAGCX_CI_SUITE_CONTROL:-}
  [[ -n "$dir" ]] || return 0
  if [[ -f "$dir/cancelled-130" ]]; then exit 130; fi
  if [[ -f "$dir/cancelled-143" ]]; then exit 143; fi
  if [[ ! -f "$dir/ready" ]]; then
    echo "cleanup unconfirmed, stopping suite" >&2
    exit 125
  fi
}

flagcx_ci_start_suite() {
  FLAGCX_CI_SUITE_CONTROL=$(mktemp -d) || exit 125
  export FLAGCX_CI_SUITE_CONTROL
  : >"$FLAGCX_CI_SUITE_CONTROL/ready"
}

flagcx_ci_end_suite() {
  local dir=$FLAGCX_CI_SUITE_CONTROL
  unset FLAGCX_CI_SUITE_CONTROL
  rm -f -- "$dir/ready" "$dir/cancelled-130" "$dir/cancelled-143"
  rmdir "$dir"
}

# Bash defers traps while waiting for a foreground command. Callers that
# own a watchdog install flagcx_ci_cancel_child for INT/TERM and use wait
# so that even a signal sent only to the parent reaches the watchdog.
flagcx_ci_child_pid=
flagcx_ci_cancel_deadline=
# Resume stopped supervisors so they can handle TERM and reap their workers.
flagcx_ci_terminate_child() {
  kill -TERM "$1" 2>/dev/null || true
  kill -CONT "$1" 2>/dev/null || true
}

# Leave wait to the caller so it can inspect the child's exit status.
flagcx_ci_child_exited() {
  local pid=$1 end=$2
  while kill -0 "$pid" 2>/dev/null; do
    # Older Bash may leave the child waitable until an explicit wait.
    if [[ $(ps -o stat= -p "$pid" 2>/dev/null) == *Z* ]]; then break; fi
    awk -v end="$end" -v now="$(flagcx_ci_now)" 'BEGIN {exit !(now < end)}' || return 1
    command -p sleep 0.01
  done
}

flagcx_ci_stop_child() {
  local pid=$flagcx_ci_child_pid start grace limit force
  start=${cleanup_started:-$(flagcx_ci_now)}
  grace=$(flagcx_ci_seconds "$FLAGCX_CI_TEST_KILL_AFTER") || grace=0
  # Reserve the end of the same grace for reaping, and a share for the host.
  read -r flagcx_ci_cancel_deadline limit force < <(
    awk -v start="$start" -v grace="$grace" -v share="${1:-1}" 'BEGIN {
      budget = grace * share
      reserve = budget < 0.5 ? budget / 5 : 0.1
      printf "%.6f %.6f %.6f\n", start + grace, start + budget, start + budget - reserve
    }')
  if [[ "${in_setup:-}" != 1 ]]; then
    flagcx_ci_terminate_child "$pid"
    if flagcx_ci_child_exited "$pid" "$force"; then
      wait "$pid" 2>/dev/null || true
      flagcx_ci_child_pid=
      return 0
    fi
  fi
  # GNU timeout creates its own process group. Our grace can expire
  # before its --kill-after, leaving a TERM-ignoring client behind.
  if [[ "${in_setup:-}" == 1 || "${owns_timeout_group:-}" == 1 ]]; then
    kill -KILL -- "-$pid" 2>/dev/null || true
  fi
  kill -KILL "$pid" 2>/dev/null || true
  flagcx_ci_child_pid=
  flagcx_ci_child_exited "$pid" "$limit" || {
    echo "CI child $pid cleanup unconfirmed" >&2
    return 125
  }
  wait "$pid" 2>/dev/null || true
}

flagcx_ci_cancel_child() {
  trap '' INT TERM
  # coproc publishes COPROC_PID before the assignment from $!. Closing
  # its input prevents launch even if the child has yet to reset traps.
  flagcx_ci_child_pid=${flagcx_ci_child_pid:-${COPROC_PID:-}}
  if [[ -n "${COPROC[1]:-}" ]]; then
    local input=${COPROC[1]}
    exec {input}>&-
  fi
  if [[ -n "$flagcx_ci_child_pid" ]]; then
    flagcx_ci_stop_child "${2:-1}" || true
  fi
  exit "$1"
}

flagcx_ci_wait_for_start() {
  local input_fd=$1 output_fd=$2 start
  shift 2
  echo ready
  read -r start && [[ "$start" == start ]] || exit 143
  if [[ "${in_setup:-}" == 1 ]]; then
    # Charge the handshake to the same deadline as the command and its output.
    local remaining
    remaining=$(flagcx_ci_remaining_until "$setup_end") || exit "$?"
    set -- timeout --signal=KILL --kill-after="$FLAGCX_CI_TEST_KILL_AFTER" "$remaining" "$@"
  fi
  if [[ "$output_fd" == capture ]]; then
    exec "$@" <&"$input_fd" {input_fd}<&-
  fi
  exec "$@" <&"$input_fd" >&"$output_fd" {input_fd}<&- {output_fd}>&-
}

flagcx_ci_run_interruptible() {
  local child_status=0 ready input_fd output_fd response text left= read_status=0
  local owns_timeout_group=0
  if [[ "${1##*/}" == timeout ]]; then owns_timeout_group=1; fi
  exec {input_fd}<&0
  if [[ -n "${setup_output:-}" ]]; then
    output_fd=capture
  else
    exec {output_fd}>&1
  fi
  coproc flagcx_ci_wait_for_start "$input_fd" "$output_fd" "$@"
  flagcx_ci_child_pid=$!
  exec {input_fd}<&-
  if [[ "$output_fd" != capture ]]; then exec {output_fd}>&-; fi
  if [[ "${in_setup:-}" == 1 ]]; then left=$(flagcx_ci_wait_seconds "$setup_end" 0); fi
  read -r ${left:+-t "$left"} ready <&"${COPROC[0]}" || read_status=$?
  if ((read_status)) || [[ "$ready" != ready ]]; then
    flagcx_ci_stop_child || return 125
    if ((read_status > 128)); then return 124; fi
    return 1
  fi
  if [[ "$output_fd" == capture ]]; then exec {response}<&"${COPROC[0]}"; fi
  echo start >&"${COPROC[1]}"
  if [[ "$output_fd" == capture ]]; then
    left=$(flagcx_ci_wait_seconds "$setup_end" 0)
    IFS= read -r -t "$left" -d '' text <&"$response" || read_status=$?
    exec {response}<&-
    # Only EOF terminates a complete text response. Never publish a prefix.
    if ((read_status != 1)); then
      flagcx_ci_stop_child || return 125
      if ((read_status > 128)); then return 124; fi
      return 1
    fi
  fi
  wait "$flagcx_ci_child_pid" || child_status=$?
  flagcx_ci_child_pid=
  if ((child_status == 0)) && [[ "$output_fd" == capture ]]; then
    printf -v "$setup_output" '%s' "${text%$'\n'}"
  fi
  return "$child_status"
}

# Avoid starting another Python interpreter while checking Python startup.
flagcx_ci_now() {
  local stamp
  stamp=${EPOCHREALTIME:-$(date +%s.%N)} || return 1
  if [[ "$stamp" == *N* ]]; then
    # Older Bash on macOS has neither EPOCHREALTIME nor GNU date.
    perl -MTime::HiRes=time -e 'print time'
  else
    echo "$stamp"
  fi
}

# Bound setup/teardown utilities which run outside the workload supervisor.
# Use a shared absolute deadline and never pass zero (unlimited) to timeout.
flagcx_ci_remaining_until() {
  awk -v end="$1" -v now="$(flagcx_ci_now)" 'BEGIN {
    if (end - now < 0.000001) exit 124
    printf "%.6fs", end - now
  }'
}

flagcx_ci_bounded() {
  local remaining rc=0
  remaining=$(flagcx_ci_remaining_until "$1") || return "$?"
  shift
  timeout --signal=KILL "$remaining" "$@" || rc=$?
  if ((rc == 137)); then return 124; fi
  return "$rc"
}

# Assign captured output in the owning shell. A command substitution would
# hide the running timeout PID from its cancellation trap.
flagcx_ci_setup() {
  local setup_output=$1 setup_end=$2 in_setup=1 rc=0
  shift 2
  flagcx_ci_run_interruptible "$@" || rc=$?
  if ((rc == 137)); then return 124; fi
  return "$rc"
}

# Redirect inside the bounded process. An open in the caller can otherwise
# block cancellation or cleanup indefinitely, even before printf is run.
flagcx_ci_marker() {
  flagcx_ci_setup "" "$1" bash -ec '
    [[ ! -e "$1" || -f "$1" ]] || exit 1
    if [[ "$3" == append ]]; then
      printf "%s\n" "$2" >>"$1"
    elif [[ -n "$2" ]]; then
      printf "%s\n" "$2" >"$1"
    else
      : >"$1"
    fi
  ' bash "$2" "${3:-}" "${4:-}"
}

# Unlinked, per-invocation pipes. The helper closes both descriptors on
# exec of the workload. Only the supervising shell can grant permission.
flagcx_ci_open_control() {
  local pipe=$1 anchor
  flagcx_ci_setup "" "$2" mkfifo -m 600 "$pipe" "$pipe.start" || return "$?"
  exec {anchor}<>"$pipe" {sample_fd}<"$pipe" {control}>"$pipe" {anchor}>&- || return "$?"
  exec {anchor}<>"$pipe.start" {permit_in}<"$pipe.start" {permit}>"$pipe.start" {anchor}>&- || return "$?"
  flagcx_ci_setup "" "$2" rm -f -- "$pipe" "$pipe.start"
}

flagcx_ci_ready() {
  local ready
  exec {control}>&- {permit_in}<&-
  read -r -t "$1" ready <&"$sample_fd" || return "$?"
  [[ "$ready" == ready ]]
}

flagcx_ci_authorize() {
  # A supervisor that dies between ready and the write must not deliver
  # SIGPIPE to the scheduling shell.
  authorized=1
  if ! (printf + >&"$permit"); then
    authorized=0
    return 1
  fi
  exec {permit}>&-
  permit=
}

# A nonpositive timeout means an unlimited wait in several shell utilities.
# At the deadline, allow a millisecond to read queued data or EOF.
flagcx_ci_wait_seconds() {
  awk -v now="$(flagcx_ci_now)" -v end="$1" -v reserve="$2" \
    'BEGIN { left = end - now + reserve; printf "%.6f", (left > 0.001 ? left : 0.001) }'
}

# Both mode and command owners send the time cleanup began, then the
# disposition after reaping. The pipe stays open until interpreter exit.
flagcx_ci_read_completion() {
  local deadline=$1 grace=$2 phase started left extra rc=0
  left=$(flagcx_ci_wait_seconds "$deadline" "$grace") || return 1
  if ! read -r -t "$left" phase started <&"$sample_fd" ||
     [[ "$phase" != stopping || ! "$started" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    # EOF may be immediate. A timed-out read already spent the grace.
    cleanup_started=$(awk -v end="$deadline" -v now="$(flagcx_ci_now)" \
      'BEGIN {printf "%.6f", (now < end ? now : end)}')
    return 1
  fi
  cleanup_started=$started
  left=$(flagcx_ci_wait_seconds "$started" "$grace") || return 1
  read -r -t "$left" cause reported <&"$sample_fd" || return 1
  left=$(flagcx_ci_wait_seconds "$started" "$grace") || return 1
  read -r -t "$left" extra <&"$sample_fd" || rc=$?
  [[ "$rc" == 1 && -z "$extra" && "$cause" =~ ^(complete|timeout|cancelled)$ ]]
}

flagcx_ci_workload_limit() {
  local limit=60m
  case "$1" in
    unittest) if [[ "${FLAGCX_CI_COVERAGE:-0}" != 1 ]]; then limit=45m; fi ;;
    perf)
      case "$2" in
        kunlunxin|enflame) limit=130m ;;
        *) limit=180m ;;
      esac
      ;;
  esac
  printf '%s\n' "${FLAGCX_CI_WORKLOAD_TIMEOUT:-$limit}"
}

flagcx_ci_seconds() {
  awk -v duration="$1" 'BEGIN {
    if (duration !~ /^([0-9]+([.][0-9]*)?|[.][0-9]+)[smhd]?$/) exit 2;
    unit = substr(duration, length(duration));
    scale = unit == "d" ? 86400 : unit == "h" ? 3600 : unit == "m" ? 60 : 1;
    seconds = (duration + 0) * scale;
    if (seconds <= 0) exit 2;
    printf "%.6f", seconds;
  }'
}

flagcx_ci_start_budget() {
  local variable=$1 seconds deadline
  seconds=$(flagcx_ci_seconds "$2") || return 2
  deadline=$(awk -v now="$(flagcx_ci_now)" -v seconds="$seconds" \
    -v previous="${!variable:-}" 'BEGIN {
      limit = now + seconds;
      if (previous != "" && previous + 0 < limit) limit = previous;
      printf "%.6f", limit;
    }')
  printf -v "$variable" '%s' "$deadline"
  export "$variable"
}

flagcx_ci_limit_timeout() {
  local seconds
  seconds=$(flagcx_ci_seconds "$1") || return 2
  awk -v seconds="$seconds" -v now="${3:-$(flagcx_ci_now)}" -v details="${2:-}" \
    -v workload="${FLAGCX_CI_WORKLOAD_DEADLINE:-}" \
    -v suite="${FLAGCX_CI_TEST_DEADLINE:-}" \
    -v mode="${FLAGCX_CI_MODE_DEADLINE:-}" \
    'BEGIN {
      source = "invocation";
      split("workload suite mode", names, " ");
      limits[1] = workload;
      limits[2] = suite;
      limits[3] = mode;
      for (i = 1; i <= 3; i++) {
        if (limits[i] == "") continue;
        if (limits[i] !~ /^[0-9]+([.][0-9]+)?$/) exit 2;
        if (!first || limits[i] + 0 < limits[first] + 0) first = i;
      }
      # The launcher samples the clock after all duration parsing and setup.
      if (details == "bounds") {
        printf "%s %s %s", seconds, first ? names[first] : source, first ? limits[first] : "-";
        exit;
      }
      if (first && limits[first] - now < seconds) {
        seconds = limits[first] - now;
        source = names[first];
      }
      if (seconds <= 0) {
        if (details == "details") print source;
        exit 124;
      }
      printf "%.6fs", seconds;
      if (details == "details") printf " %s", source;
    }'
}

flagcx_ci_report_retry() {
  local test_label=$1 retry=$2 first_log=$3
  if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    {
      echo "### Flaky CI test"
      echo "- **Test:** $test_label"
      echo "- **Result:** passed on retry $retry"
      printf '%s\n' "- **First attempt log:** $first_log"
    } >> "$GITHUB_STEP_SUMMARY"
  fi
  echo "::warning title=Flaky CI test::$test_label passed on retry $retry"
  echo "$test_label passed on retry $retry; classify as flaky"
}

flagcx_ci_run() {
  local phase=$1 limit diagnostics=off
  shift
  case "$phase" in
    build) limit=$FLAGCX_CI_BUILD_TIMEOUT ;;
    build-tests) limit=$FLAGCX_CI_BUILD_TEST_TIMEOUT ;;
    preflight) limit=$FLAGCX_CI_PREFLIGHT_TIMEOUT ;;
    import) limit=$FLAGCX_CI_IMPORT_TIMEOUT ;;
    torch-build) limit=$FLAGCX_CI_TORCH_BUILD_TIMEOUT ;;
    torch-coverage) limit=$FLAGCX_CI_TORCH_COVERAGE_TIMEOUT; diagnostics=${FLAGCX_CI_TEST_DIAGNOSTICS_AFTER:-auto} ;;
    *) echo "Unknown CI timeout phase: $phase" >&2; return 2 ;;
  esac
  # Preparation phases need no process stack sampler; torch-coverage runs tests.
  # Platforms exporting FLAGCX_CI_REQUIRE_GTEST_PASS for test invocations (Ascend
  # rma/symmem) must not fail those phases for printing no GoogleTest PASS
  # line.
  FLAGCX_CI_TEST_TIMEOUT="$limit" FLAGCX_CI_TEST_MAX_ATTEMPTS=1 \
    FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="$diagnostics" \
    FLAGCX_CI_TEST_LABEL="${FLAGCX_CI_TEST_LABEL:-CI $phase}" \
    env -u FLAGCX_CI_REQUIRE_GTEST_PASS \
    bash "$(dirname "${BASH_SOURCE[0]}")/run_with_timeout.sh" "$@"
}
