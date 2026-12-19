#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/timeouts.sh"
perf_bin=${1:?Expected host perf binary directory}
# Capture first so a planning error cannot look like an empty, successful loop.
groups=$(python3 -B "$script_dir/perf_plan.py" --groups "$FLAGCX_CI_PLATFORM")
export FLAGCX_CI_MPI_TIMEOUT=$FLAGCX_CI_PERF_TIMEOUT
status=0
mode_pid=
cancel_modes() {
  trap '' INT TERM
  if [[ -n "$mode_pid" ]]; then
    kill -TERM "$mode_pid" 2>/dev/null || true
    wait "$mode_pid" 2>/dev/null || true
  fi
  exit "$1"
}
trap 'cancel_modes 130' INT
trap 'cancel_modes 143' TERM

while read -r mode variant; do
  rc=0
  # A trapped signal can interrupt wait even when only this shell was notified.
  (
    # Start a fresh deadline without leaking it into the next mode.
    flagcx_ci_start_budget FLAGCX_CI_MODE_DEADLINE "$FLAGCX_CI_PERF_MODE_BUDGET"
    exec python3 -B "$script_dir/run_perf.py" "$mode" "$variant" "$perf_bin"
  ) &
  mode_pid=$!
  wait "$mode_pid" || rc=$?
  mode_pid=
  # Reserved by run_perf.py for invalid plans and driver cancellation.
  if ((rc == 78 || rc == 130 || rc == 143)); then exit "$rc"; fi
  if ((status == 0)); then status=$rc; fi
done <<< "$groups"
exit "$status"
