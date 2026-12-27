#!/usr/bin/env bash
set -euo pipefail

project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
python_bin=${PYTHON_BIN:-python3}
source "$(dirname "${BASH_SOURCE[0]}")/local_torchrun.sh"
cd "$project_root"
runner="$project_root/.github/scripts/ci/run_with_timeout.sh"
script="$project_root/plugin/torch/tests/distributed_lifecycle.py"
mode_env=(
  env -u FLAGCX_USE_HETERO_COMM -u FLAGCX_CLUSTER_SPLIT_LIST
  -u FLAGCX_USE_HOST_COMM -u FLAGCX_UNIRUNNER_ALGO -u FLAGCX_MEM_ENABLE -u FLAGCX_VMM_ENABLE
  -u FLAGCX_P2P_TRANSPORT -u FLAGCX_P2P_DISABLE -u FLAGCX_TORCH_SKIP_OPS
)
adaptor=${FLAGCX_ADAPTOR:-auto}
if [[ "$adaptor" == ascend && "${FLAGCX_TORCH_BACKEND:-vendor}" == vendor ]]; then
  # Set before torch_npu initializes in the homogeneous workers.
  mode_env+=(TASK_QUEUE_ENABLE=1 ASCEND_LAUNCH_BLOCKING=0 FLAGCX_BLOCKING_WAIT=0)
fi
export FLAGCX_CI_TEST_TIMEOUT="${FLAGCX_CI_LIFECYCLE_TIMEOUT:-10m}"
count_output=$("$python_bin" "$project_root/plugin/torch/tests/runtime_contract_probe.py" \
  --adaptor "$adaptor" --device-count)
devices=$(sed -n 's/^FLAGCX_DEVICE_COUNT=//p' <<<"$count_output")
[[ "$devices" =~ ^[0-9]+$ ]] || { echo "Invalid device count: $count_output" >&2; exit 1; }
if (( devices < 4 )); then
  echo "[ERROR] Torch lifecycle tests need four visible devices, found $devices" >&2
  exit 1
fi

log_root=${FLAGCX_CI_LOG_DIR:-${TMPDIR:-/tmp}}
mkdir -p "$log_root"
log_dir=$(mktemp -d "$log_root/torch-lifecycle.XXXXXX")
cleanup_logs() {
  if (( $? == 0 )); then
    rm -rf "$log_dir"
  else
    echo "[ERROR] Native runner logs retained at $log_dir" >&2
  fi
}
trap cleanup_logs EXIT
export FLAGCX_DEBUG=INFO FLAGCX_DEBUG_SUBSYS=INIT,COLL,UNIRUNNER
export FLAGCX_DEBUG_FILE="$log_dir/rank-%p.log"
excluded_ops=

run_lifecycle() {
  local name=$1 expected_runner=$1
  shift
  local -a torchrun options
  options=(--exclude-ops="$excluded_ops")
  case "$name" in
    homo) options+=(--ddp) ;;
    scatter-[ABCD])
      expected_runner=homo
      options+=(--klx-scatter-case "${name#scatter-}")
      ;;
    hybrid)
      # Retain collective checks when the full suite needs an excluded op.
      case ",$excluded_ops," in
        *,scatter,*|*,sendrecv,*|*,p2p,*|*,send,*|*,recv,*|*,broadcast,*|*,barrier,*|*,allreduce_coalesced,*)
          options+=(--collectives-only) ;;
        *) options+=(--ddp) ;;
      esac
      ;;
  esac
  local_torchrun "$python_bin" 4 || return
  if [[ "$adaptor" == klx ]]; then
    # Retain each worker's stderr and Elastic error.json alongside native logs.
    torchrun+=(--log-dir "$log_dir/$name" --tee 3)
    export PYTHONFAULTHANDLER=1 FLAGCX_DEBUG=TRACE
    export FLAGCX_DEBUG_FILE="$log_dir/$name-rank-%p.log"
  fi
  FLAGCX_CI_TEST_LABEL="Torch lifecycle ${name}" \
    "$runner" "$@" "${torchrun[@]}" "$script" --adaptor "$adaptor" \
    --submission-mode coordinated "${options[@]}" --expect-runner "$expected_runner"
}

if [[ "$adaptor" == klx && "${FLAGCX_TORCH_BACKEND:-vendor}" == vendor ]]; then
  # Keep the full suite and isolate each Scatter case in a fresh process group.
  # A worker can exit inside BKCL. Collect all results before failing the job.
  status=0
  run_lifecycle homo "${mode_env[@]}" || status=$?
  summary="homo=$status"
  for case_id in A B C D; do
    sleep "${FLAGCX_TORCH_TEST_INTER_MODE_DELAY:-5}"
    rc=0
    FLAGCX_CI_TEST_TIMEOUT=2m run_lifecycle "scatter-$case_id" "${mode_env[@]}" || rc=$?
    summary+=" scatter-$case_id=$rc"
    if (( status == 0 )); then status=$rc; fi
  done
  echo "[KLX] Scatter comparison exit codes: $summary"
  if (( status != 0 )); then exit "$status"; fi
else
  run_lifecycle homo "${mode_env[@]}"
fi

reason=$("$python_bin" "$project_root/.github/scripts/ci/ignore_test.py" \
  phase torch-api heterogeneous)
if [[ -n "$reason" ]]; then
  echo "[INFO] Heterogeneous lifecycle not validated: $reason"
  exit 0
fi
if [[ "${FLAGCX_SKIP_HETERO:-0}" == 1 ]]; then
  echo "[INFO] Heterogeneous lifecycle not validated: FLAGCX_SKIP_HETERO=1"
  exit 0
fi
# torch-api-test passes its resolved CSV, including an empty list.
excluded_ops=${1-$("$python_bin" "$project_root/.github/scripts/ci/ignore_test.py" torch-hetero-skip-ops)}
hetero_env=(env -u UCX_HOME -u FLAGCX_CLUSTER_SPLIT_LIST -u FLAGCX_UNIRUNNER_ALGO)
export FLAGCX_MEM_ENABLE="${FLAGCX_MEM_ENABLE:-1}"

# UniRunner exercises only collectives composed of direct hetero P2P calls.
run_lifecycle uni "${hetero_env[@]}" FLAGCX_USE_HETERO_COMM=1 FLAGCX_USE_HOST_COMM=0

# Both remaining suites identify their route with a native AllReduce.
if [[ ",$excluded_ops," == *,allreduce,* ]]; then
  echo "[INFO] HostRunner and HybridRunner not validated: configured operation exclusions ($excluded_ops)"
  exit 0
fi
run_lifecycle host "${hetero_env[@]}" FLAGCX_USE_HETERO_COMM=0 \
  FLAGCX_USE_HOST_COMM=1 FLAGCX_CLUSTER_SPLIT_LIST=2

if [[ ",$excluded_ops," == *,allgather,* || ",$excluded_ops," == *,reducescatter,* ]]; then
  echo "[INFO] HybridRunner not validated: configured operation exclusions ($excluded_ops)"
  exit 0
fi
run_lifecycle hybrid "${hetero_env[@]}" FLAGCX_USE_HETERO_COMM=0 \
  FLAGCX_USE_HOST_COMM=0 FLAGCX_CLUSTER_SPLIT_LIST=2
