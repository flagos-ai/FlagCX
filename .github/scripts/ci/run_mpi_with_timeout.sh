#!/usr/bin/env bash

set -euo pipefail
umask 022

script_dir=$(cd "$(dirname "$0")" && pwd)
source "$script_dir/timeouts.sh"
mpi_timeout="$FLAGCX_CI_MPI_TIMEOUT"
mpi_kill_after="${FLAGCX_CI_MPI_KILL_AFTER:-30s}"
mpi_launcher="${FLAGCX_CI_MPIRUN:-mpirun}"
mpi_label="${FLAGCX_CI_MPI_LABEL:-MPI invocation}"
test_runner="$script_dir/run_with_timeout.sh"
export FLAGCX_CI_LIFECYCLE_CASE="${FLAGCX_CI_LIFECYCLE_CASE:-$mpi_label}"

if ! command -v "$mpi_launcher" >/dev/null 2>&1; then
  echo "MPI launcher not found: $mpi_launcher" >&2
  exit 1
fi

# Keep this build prefix out of UCX's runtime option parser in MPI and workers.
unset UCX_HOME

# Require per-rank XML for mandatory lifecycle and experimental cases only.
args=("$@")
runner_index=-1
experimental_index=-1
filter=${GTEST_FILTER:-*}
required_filter=
np=0
for ((i=0; i<${#args[@]}; ++i)); do
  if [[ "${args[i]##*/}" == runner_mpi_tests ]]; then
    runner_index=$i
  elif [[ "${args[i]##*/}" == runner_unirunner_experimental_mpi_tests ]]; then
    experimental_index=$i
  elif [[ "${args[i]}" == --gtest_filter=* ]]; then
    filter=${args[i]#--gtest_filter=}
    # Exclusions affect execution only. Every requested experimental test
    # still needs a passing XML record on each rank.
    required_filter=${filter%%-*}
    if [[ "${GTEST_FILTER:-*}" == *-* ]]; then
      if [[ "$filter" == *-* ]]; then
        filter+=":${GTEST_FILTER#*-}"
      else
        filter+="-${GTEST_FILTER#*-}"
      fi
    fi
    args[i]="--gtest_filter=$filter"
  elif [[ "${args[i]}" == -np || "${args[i]}" == -n ]]; then
    np=${args[i+1]}
  fi
done
require_lifecycle=0
if ((runner_index >= 0)); then
  require_lifecycle=$(python3 - "$filter" <<'PYFILTER'
import fnmatch, sys
case = "FlagCXCollTest.FinalizeThenDestroy"
positive, _, negative = sys.argv[1].partition("-")
print(int(any(fnmatch.fnmatchcase(case, p) for p in (positive or "*").split(":"))
          and not any(fnmatch.fnmatchcase(case, p) for p in negative.split(":"))))
PYFILTER
  )
fi
if ((require_lifecycle || experimental_index >= 0)); then
  required_cases=(--case FlagCXCollTest.FinalizeThenDestroy)
  report_type=runner-lifecycle
  if ((experimental_index >= 0)); then
    runner_index=$experimental_index
    report_type=runner-experimental
    required_cases=()
    [[ -n "$required_filter" ]] || exit 2
    IFS=: read -ra requested <<< "$required_filter"
    for test_case in "${requested[@]}"; do
      [[ "$test_case" =~ ^FlagCXCollTest\.[a-zA-Z0-9_]+$ ]] || exit 2
      required_cases+=(--case "$test_case")
    done
    (( np == 4 && ${#required_cases[@]} > 0 )) || exit 2
  fi
  lifecycle_log_root="${FLAGCX_CI_LOG_DIR:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}/flagcx-ci-attempts}"
  result_root="$lifecycle_log_root/$report_type"
  mkdir -p "$result_root"
  result_dir=$(mktemp -d "$result_root/results.XXXXXX")
  # The container runs as root, while upload-artifact runs as the host user.
  # mktemp -d always starts at 0700, independently of the caller's umask.
  chmod 0755 "$lifecycle_log_root" "$result_root" "$result_dir"
  retry_report="$result_dir/retry.txt"
  publish_lifecycle_xml() {
    local original_status=$? permission_status=0 report
    trap - EXIT
    for report in "$result_dir"/attempt-*/rank-*.xml; do
      [[ -f "$report" ]] || continue
      chmod 0644 "$report" || permission_status=$?
    done
    if ((original_status != 0)); then
      exit "$original_status"
    fi
    # A zero MPI exit alone does not prove the required cases ran.
    if ((permission_status == 0)) && [[ -f "$retry_report" ]]; then
      local retry first_log
      read -r retry first_log <"$retry_report"
      flagcx_ci_report_retry "$mpi_label" "$retry" "$first_log"
    fi
    exit "$permission_status"
  }
  trap publish_lifecycle_xml EXIT
  trap 'flagcx_ci_cancel_child 130' INT
  trap 'flagcx_ci_cancel_child 143' TERM
  status=0
  FLAGCX_CI_TEST_TIMEOUT="$mpi_timeout" \
    FLAGCX_CI_TEST_KILL_AFTER="$mpi_kill_after" \
    FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="${FLAGCX_CI_MPI_DIAGNOSTICS_AFTER:-${FLAGCX_CI_TEST_DIAGNOSTICS_AFTER:-}}" \
    FLAGCX_CI_TEST_LABEL="$mpi_label" \
    flagcx_ci_run_interruptible "$test_runner" --defer-retry-report "$retry_report" \
      bash "$script_dir/run_gtest_rank_xml.sh" --launch \
      "$result_dir" "$runner_index" "$mpi_launcher" "${args[@]}" || status=$?
  # run_with_timeout.sh allows at most one retry. Select by launch, never by
  # the presence or completeness of the rank reports.
  attempt_dir="$result_dir/attempt-1"
  if [[ -d "$result_dir/attempt-2" ]]; then
    attempt_dir="$result_dir/attempt-2"
  fi
  xml=()
  for ((rank=0; rank<np; ++rank)); do
    xml+=("$attempt_dir/rank-$rank.xml")
  done
  found=("$attempt_dir"/rank-*.xml)
  if [[ "$np" == 0 || ! -f "${xml[0]}" || ${#found[@]} -ne $np ]]; then
    echo "$mpi_label: expected $np $report_type XML reports in $attempt_dir" >&2
    if ((status == 0)); then status=1; fi
  else
    flagcx_ci_run_interruptible python3 "$script_dir/check_required_gtests.py" \
      "${required_cases[@]}" "${xml[@]}" || {
        if ((status == 0)); then status=1; fi
      }
  fi
  exit "$status"
fi

FLAGCX_CI_TEST_TIMEOUT="$mpi_timeout" \
  FLAGCX_CI_TEST_KILL_AFTER="$mpi_kill_after" \
  FLAGCX_CI_TEST_DIAGNOSTICS_AFTER="${FLAGCX_CI_MPI_DIAGNOSTICS_AFTER:-${FLAGCX_CI_TEST_DIAGNOSTICS_AFTER:-}}" \
  FLAGCX_CI_TEST_LABEL="$mpi_label" \
  exec "$test_runner" "$mpi_launcher" "${args[@]}"
