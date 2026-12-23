#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/timeouts.sh"
perf_bin=${1:?Expected host perf binary directory}
# Capture first so a planning error cannot look like an empty, successful loop.
setup_limit=$(flagcx_ci_limit_timeout "$FLAGCX_CI_PERF_MODE_BUDGET")
setup_deadline=
flagcx_ci_start_budget setup_deadline "$setup_limit"
trap 'flagcx_ci_cancel_child 130' INT
trap 'flagcx_ci_cancel_child 143' TERM
flagcx_ci_setup groups "$setup_deadline" python3 -B "$script_dir/perf_plan.py" --groups "$FLAGCX_CI_PLATFORM"
export FLAGCX_CI_MPI_TIMEOUT=$FLAGCX_CI_PERF_TIMEOUT
grace=$(flagcx_ci_seconds "$FLAGCX_CI_TEST_KILL_AFTER") || exit 2
status=0
[[ "$grace" != 0.000000 ]] || exit 2
flagcx_ci_setup channels "$setup_deadline" mktemp -d
remove_channels() {
  timeout --signal=KILL "${grace}s" bash -ec '
    rm -f -- "$1/pipe" "$1/pipe.start"
    if [[ "$2" == final ]]; then rmdir "$1"; fi
  ' bash "$channels" "$1"
}
trap 'remove_channels final || echo "[PERF ERROR] cannot remove control pipes" >&2' EXIT
registering=0
pending_cancel=
authorized=0
cancel_mode() {
  pending_cancel=${pending_cancel:-$1}
  if ((registering)); then return; fi
  if [[ "${in_setup:-}" == 1 ]]; then flagcx_ci_cancel_child "$pending_cancel"; fi
  trap '' INT TERM
  if [[ -n "$flagcx_ci_child_pid" ]]; then
    if ((authorized)); then
      flagcx_ci_terminate_child "$flagcx_ci_child_pid"
      # A cancelled read can be partway through the protocol. Wait only
      # for the remaining cleanup time, without depending on another message.
      local left
      left=$(flagcx_ci_wait_seconds "${cleanup_started:-$(flagcx_ci_now)}" "$grace")
      timeout --signal=KILL "${left}s" bash -c \
        'while kill -0 "$1" 2>/dev/null; do sleep 0.02; done' bash "$flagcx_ci_child_pid" 2>/dev/null || true
    fi
    kill -KILL "$flagcx_ci_child_pid" 2>/dev/null || true
    wait "$flagcx_ci_child_pid" 2>/dev/null || true
  fi
  exit "$pending_cancel"
}
trap 'cancel_mode 130' INT
trap 'cancel_mode 143' TERM

inherited_deadline=${FLAGCX_CI_MODE_DEADLINE:-}
while read -r mode variant; do
  # Each group gets a fresh budget, capped by all enclosing deadlines.
  FLAGCX_CI_MODE_DEADLINE=$inherited_deadline
  flagcx_ci_start_budget FLAGCX_CI_MODE_DEADLINE "$FLAGCX_CI_PERF_MODE_BUDGET"
  bounds=$(flagcx_ci_limit_timeout "$FLAGCX_CI_PERF_MODE_BUDGET" details) || exit "$?"
  read -r limit source <<< "$bounds"
  [[ "$limit" != 0.000000s ]] || exit 124
  rc=0
  # Include imports, plan loading, final evidence validation and reporting.
  # Keep the group list private and leave per-operation logs with the MPI wrapper.
  # The mode owns the entire driver tree even if the driver dies abruptly.
  authorized=0
  cleanup_started=
  deadline=$(awk -v now="$(flagcx_ci_now)" -v limit="${limit%s}" 'BEGIN {printf "%.6f", now + limit}')
  if flagcx_ci_open_control "$channels/pipe" "$deadline"; then
    registering=1
    python3 -B "$script_dir/timeout_helper.py" mode "${limit%s}" "$grace" \
      python3 -B "$script_dir/run_perf.py" "$mode" "$variant" "$perf_bin" \
      </dev/null 3>&"$control" 4<&"$permit_in" \
      {permit}>&- {permit_in}<&- {control}>&- {sample_fd}<&- &
    flagcx_ci_child_pid=$!
    registering=0
    if [[ -n "$pending_cancel" ]]; then cancel_mode "$pending_cancel"; fi
    if flagcx_ci_ready "$(flagcx_ci_wait_seconds "$deadline" 0)" &&
       flagcx_ci_limit_timeout "$FLAGCX_CI_PERF_MODE_BUDGET" >/dev/null &&
       flagcx_ci_authorize; then
      if flagcx_ci_read_completion "$deadline" "$grace"; then
        wait "$flagcx_ci_child_pid" || rc=$?
        flagcx_ci_child_pid=
        [[ "$reported" == "$rc" ]] || rc=125
      else
        rc=125
      fi
    else
      # No permit was issued, so a startup stall cannot have created MPI.
      rc=$?
      exec {permit}>&-
      if ((rc == 124 || rc > 128)); then rc=124; else rc=125; fi
    fi
    if [[ -n "$flagcx_ci_child_pid" ]]; then
      kill -KILL "$flagcx_ci_child_pid" 2>/dev/null || true
      wait "$flagcx_ci_child_pid" 2>/dev/null || true
    fi
    flagcx_ci_child_pid=
    exec {sample_fd}<&-
  else
    rc=$?
    remove_channels retry || exit 125
    # Only a local deadline can be recovered. No helper has been forked.
    if ((rc != 124)) || flagcx_ci_limit_timeout "$FLAGCX_CI_PERF_MODE_BUDGET" >/dev/null; then
      exit "$rc"
    fi
  fi
  marker_end=$(awk -v start="${cleanup_started:-}" -v now="$(flagcx_ci_now)" -v grace="$grace" \
    'BEGIN {printf "%.6f", (start != "" && start < now ? start : now) + grace}')
  if ((rc == 125)); then
    echo "[PERF ERROR] $mode/$variant supervisor failure, stopping platform" >&2
    flagcx_ci_marker "$marker_end" "$FLAGCX_CI_LOG_DIR/perf/$FLAGCX_CI_PLATFORM/cleanup-failed" "$mode/$variant" || true
  fi
  if ((rc == 78 || rc == 125 || rc == 130 || rc == 143)); then exit "$rc"; fi
  # A driver can also exit just as the timer fires. Never accept a late PASS.
  if ! flagcx_ci_limit_timeout "$FLAGCX_CI_PERF_MODE_BUDGET" >/dev/null; then
    message="[PERF TIMEOUT] $mode/$variant source=$source limit=$limit exit=$rc checked_at=$(flagcx_ci_now)"
    echo "$message" >&2
    flagcx_ci_marker "$marker_end" "$FLAGCX_CI_LOG_DIR/perf/$FLAGCX_CI_PLATFORM/mode-timeouts.log" "$message" append || exit 125
    rc=124
  fi
  if ((status == 0)); then status=$rc; fi
done <<< "$groups"
exit "$status"
