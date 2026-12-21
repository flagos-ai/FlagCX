#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/timeouts.sh"
perf_bin=${1:?Expected host perf binary directory}
# Capture first so a planning error cannot look like an empty, successful loop.
groups=$(python3 -B "$script_dir/perf_plan.py" --groups "$FLAGCX_CI_PLATFORM")
export FLAGCX_CI_MPI_TIMEOUT=$FLAGCX_CI_PERF_TIMEOUT
status=0
unset MODE MODE_PID
mode_pid=
cancel_modes() {
  trap '' INT TERM
  # Bash publishes MODE_PID as part of coproc, before mode_pid=$!.
  mode_pid=${mode_pid:-${MODE_PID:-}}
  if [[ -n "${MODE[1]:-}" ]]; then
    local input=${MODE[1]}
    exec {input}>&-
  fi
  if [[ -n "$mode_pid" ]]; then
    kill -TERM "$mode_pid" 2>/dev/null || true
    wait "$mode_pid" 2>/dev/null || true
  fi
  exit "$1"
}
trap 'cancel_modes 130' INT
trap 'cancel_modes 143' TERM

exec {mode_output}>&1
while read -r mode variant; do
  rc=0
  # A just-forked shell can miss TERM before it resets inherited traps.
  # Require the parent's go-ahead before it can start any MPI work.
  coproc MODE {
    echo ready
    read -r start && [[ "$start" == start ]] || exit 143
    exec </dev/null >&"$mode_output" {mode_output}>&-
    # Start a fresh deadline without leaking it into the next mode.
    flagcx_ci_start_budget FLAGCX_CI_MODE_DEADLINE "$FLAGCX_CI_PERF_MODE_BUDGET"
    exec python3 -B "$script_dir/run_perf.py" "$mode" "$variant" "$perf_bin"
  }
  mode_pid=$!
  read -r ready <&"${MODE[0]}" && [[ "$ready" == ready ]] || exit 1
  echo start >&"${MODE[1]}"
  wait "$mode_pid" || rc=$?
  mode_pid=
  # Reserved by run_perf.py for invalid plans and driver cancellation.
  if ((rc == 78 || rc == 130 || rc == 143)); then exit "$rc"; fi
  if ((status == 0)); then status=$rc; fi
done <<< "$groups"
exit "$status"
