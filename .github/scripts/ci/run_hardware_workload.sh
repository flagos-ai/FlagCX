#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: $0 <platform> <unittest|device-library-build|torch-api|perf|perf-test-experimental> <set-env-script> <suite>" >&2
  exit 2
fi

platform=$1
workload=$2
set_env=$3
suite=$4
project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
export FLAGCX_CI_PLATFORM="$platform"
source "$project_root/.github/scripts/ci/timeouts.sh"
workload_timeout=$(flagcx_ci_workload_limit "$workload" "$platform")
flagcx_ci_start_budget FLAGCX_CI_WORKLOAD_DEADLINE "$workload_timeout"
export FLAGCX_CI_WORKLOAD_BOUNDED=1
export FLAGCX_CI_TEST_MAX_ATTEMPTS=1

if [[ "$workload" == perf ]]; then
  trap 'flagcx_ci_cancel_child 130' INT
  trap 'flagcx_ci_cancel_child 143' TERM
  if [[ -z "${FLAGCX_CI_LOG_DIR:-}" ]]; then
    flagcx_ci_setup FLAGCX_CI_LOG_DIR "$FLAGCX_CI_WORKLOAD_DEADLINE" mktemp -d
  fi
  export FLAGCX_CI_LOG_DIR
  plan_script="$project_root/.github/scripts/ci/perf_plan.py"
  # Docker jobs already received the host IP. KunlunXin has now entered
  # the host network and Enflame has the workflow's runner mapping.
  if [[ "$platform" == kunlunxin || "$platform" == enflame ]]; then
    flagcx_ci_setup address "$FLAGCX_CI_WORKLOAD_DEADLINE" python3 -B "$plan_script" --runner-ip "$platform"
    read -r FLAGCX_CI_RUNNER_IP FLAGCX_CI_IP_SOURCE <<< "$address"
    export FLAGCX_CI_RUNNER_IP FLAGCX_CI_IP_SOURCE
  fi
  flagcx_ci_setup plan_id "$FLAGCX_CI_WORKLOAD_DEADLINE" python3 -B "$plan_script" --workload "$platform"
fi

case "$workload" in
  device-library-build)
    FLAGCX_CI_TEST_TIMEOUT="$workload_timeout" FLAGCX_CI_TEST_LABEL="$platform $workload" \
      exec bash "$project_root/.github/scripts/ci/run_with_timeout.sh" \
      env -u FLAGCX_CI_TEST_LABEL -u FLAGCX_CI_REQUIRE_GTEST_PASS \
      FLAGCX_CI_TEST_TIMEOUT="$FLAGCX_CI_TEST_TIMEOUT" \
      bash "$project_root/.github/scripts/ci/run_device_library_build.sh" "$set_env"
    ;;
  unittest)
    FLAGCX_CI_TEST_TIMEOUT="$workload_timeout" FLAGCX_CI_TEST_LABEL="$platform $workload" \
      exec bash "$project_root/.github/scripts/ci/run_with_timeout.sh" \
      env -u FLAGCX_CI_TEST_LABEL FLAGCX_CI_TEST_TIMEOUT="$FLAGCX_CI_TEST_TIMEOUT" bash "$project_root/.github/scripts/ci/run_unit_test.sh" \
      "$set_env" "$suite"
    ;;
  torch-api|perf|perf-test-experimental)
    if [[ "$workload" == torch-api && -n "${FLAGCX_EXPECT_TORCH:-}" ]]; then
      # Kunlunxin uses an Actions job container, outside the Docker launcher.
      if [[ "$platform" == kunlunxin ]]; then
        source "$project_root/.github/scripts/ci/prepare_torch_runtime.sh"
      fi
      candidates=(/flagos/bin/python3)
      if [[ -n "${VIRTUAL_ENV:-}" ]]; then candidates+=("$VIRTUAL_ENV/bin/python3"); fi
      if command -v python3 >/dev/null; then candidates+=("$(command -v python3)"); fi
      if [[ -n "${PYTHON_BIN:-}" ]]; then
        candidate=$(command -v "$PYTHON_BIN") || { echo "Cannot execute configured Python $PYTHON_BIN" >&2; exit 1; }
        candidates=("$candidate")
      fi
      unset PYTHON_BIN
      for candidate in "${candidates[@]}"; do
        [[ -x "$candidate" ]] || continue
        if "$candidate" "$project_root/.github/scripts/ci/torch_runtime_preflight.py" --verify-packages; then
          export PYTHON_BIN="$candidate"
          export PATH="${candidate%/*}:$PATH"
          break
        fi
      done
      if [[ -z "${PYTHON_BIN:-}" ]]; then
        echo "No release Python matches torch==$FLAGCX_EXPECT_TORCH ${FLAGCX_EXPECT_PROVIDERS:-} on $platform (checked: ${candidates[*]})" >&2
        exit 1
      fi
    fi
    handler="$project_root/.github/scripts/ci/run_${platform}_workload.sh"
    if [[ ! -f "$handler" ]]; then
      echo "No $platform handler is available for the $workload workload: $handler" >&2
      exit 2
    fi
    export FLAGCX_CI_SET_ENV="$set_env"
    if [[ "$workload" == perf ]]; then
      rc=0
      FLAGCX_CI_PERF_WORKLOAD_ID="$plan_id" \
      FLAGCX_CI_TEST_TIMEOUT="$workload_timeout" FLAGCX_CI_TEST_LABEL="$platform $workload" \
        flagcx_ci_run_interruptible bash "$project_root/.github/scripts/ci/run_with_timeout.sh" \
        env -u FLAGCX_CI_TEST_LABEL FLAGCX_CI_TEST_TIMEOUT="$FLAGCX_CI_TEST_TIMEOUT" bash "$handler" "$workload" || rc=$?
      # Commit only after the watchdog, its children and the log writer exited.
      # Cancellation before this point leaves the plan incomplete.
      trap '' INT TERM
      handoff=$FLAGCX_CI_WORKLOAD_DEADLINE
      flagcx_ci_start_budget handoff "$FLAGCX_CI_TEST_KILL_AFTER"
      if ! flagcx_ci_bounded "$handoff" python3 -B "$plan_script" --finish "$platform" "$plan_id" "$rc"; then
        echo "Could not publish perf workload outcome" >&2
        if ((rc == 0)); then rc=125; fi
      fi
      exit "$rc"
    fi
    FLAGCX_CI_TEST_TIMEOUT="$workload_timeout" FLAGCX_CI_TEST_LABEL="$platform $workload" \
      exec bash "$project_root/.github/scripts/ci/run_with_timeout.sh" \
      env -u FLAGCX_CI_TEST_LABEL FLAGCX_CI_TEST_TIMEOUT="$FLAGCX_CI_TEST_TIMEOUT" bash "$handler" "$workload"
    ;;
  *)
    echo "Unknown hardware workload: $workload" >&2
    exit 2
    ;;
esac
