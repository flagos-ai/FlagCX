#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/timeouts.sh"
perf_bin=${1:?Expected host perf binary directory}
# Capture first so a planning error cannot look like an empty, successful loop.
groups=$(python3 -B "$script_dir/perf_plan.py" --groups "$FLAGCX_CI_PLATFORM")
export FLAGCX_CI_MPI_TIMEOUT=$FLAGCX_CI_PERF_TIMEOUT
status=0
trap 'flagcx_ci_cancel_child 130' INT
trap 'flagcx_ci_cancel_child 143' TERM

while read -r mode variant; do
  rc=0
  # Keep the deadline local to this child and the group list private to the driver.
  flagcx_ci_run_interruptible "$BASH" -euc '
    source "$1/timeouts.sh"
    flagcx_ci_start_budget FLAGCX_CI_MODE_DEADLINE "$FLAGCX_CI_PERF_MODE_BUDGET"
    exec python3 -B "$1/run_perf.py" "$2" "$3" "$4"
  ' bash "$script_dir" "$mode" "$variant" "$perf_bin" </dev/null || rc=$?
  # Reserved by run_perf.py for invalid plans and driver cancellation.
  if ((rc == 78 || rc == 130 || rc == 143)); then exit "$rc"; fi
  if ((status == 0)); then status=$rc; fi
done <<< "$groups"
exit "$status"
