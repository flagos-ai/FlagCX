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

# Bash defers traps while waiting for a foreground command. Callers that
# own a watchdog install flagcx_ci_cancel_child for INT/TERM and use wait
# so that even a signal sent only to the parent reaches the watchdog.
flagcx_ci_child_pid=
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
    # Async children may ignore INT. Always request TERM, preserving
    # the first signal's status in the parent, and reap before EXIT.
    kill -TERM "$flagcx_ci_child_pid" 2>/dev/null || true
    wait "$flagcx_ci_child_pid" 2>/dev/null || true
    flagcx_ci_child_pid=
  fi
  exit "$1"
}

flagcx_ci_wait_for_start() {
  local input_fd=$1 output_fd=$2 start
  shift 2
  echo ready
  read -r start && [[ "$start" == start ]] || exit 143
  exec "$@" <&"$input_fd" >&"$output_fd" {input_fd}<&- {output_fd}>&-
}

flagcx_ci_run_interruptible() {
  local child_status=0 ready input_fd output_fd
  exec {input_fd}<&0 {output_fd}>&1
  coproc flagcx_ci_wait_for_start "$input_fd" "$output_fd" "$@"
  flagcx_ci_child_pid=$!
  exec {input_fd}<&- {output_fd}>&-
  if read -r ready <&"${COPROC[0]}" && [[ "$ready" == ready ]]; then
    echo start >&"${COPROC[1]}"
  else
    flagcx_ci_cancel_child 1
  fi
  wait "$flagcx_ci_child_pid" || child_status=$?
  flagcx_ci_child_pid=
  return "$child_status"
}

flagcx_ci_workload_limit() {
  local limit=60m
  case "$1" in
    unittest) if [[ "${FLAGCX_CI_COVERAGE:-0}" != 1 ]]; then limit=45m; fi ;;
    perf)
      case "$2" in
        ascend|kunlunxin) limit=155m ;;
        *) limit=130m ;;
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

flagcx_ci_now() {
  python3 -c 'import time; print(time.time())'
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
  echo "::warning title=Flaky CI test::$test_label passed on retry $retry"
  echo "$test_label passed on retry $retry; classify as flaky"
  if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    {
      echo "### Flaky CI test"
      echo "- **Test:** $test_label"
      echo "- **Result:** passed on retry $retry"
      printf '%s\n' "- **First attempt log:** $first_log"
    } >> "$GITHUB_STEP_SUMMARY"
  fi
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
