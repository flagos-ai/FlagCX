#!/usr/bin/env bash
set -euo pipefail

project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
python_bin=${PYTHON_BIN:-python3}
cd "$project_root"
runner="$project_root/.github/scripts/ci/run_with_timeout.sh"
script="$project_root/plugin/torch/tests/distributed_lifecycle.py"
mode_env=(
  env -u FLAGCX_USE_HETERO_COMM -u FLAGCX_CLUSTER_SPLIT_LIST
  -u FLAGCX_USE_HOST_COMM -u FLAGCX_MEM_ENABLE -u FLAGCX_VMM_ENABLE
  -u FLAGCX_P2P_TRANSPORT -u FLAGCX_P2P_DISABLE -u FLAGCX_TORCH_SKIP_OPS
)
adaptor=${FLAGCX_ADAPTOR:-auto}
export FLAGCX_CI_TEST_TIMEOUT="${FLAGCX_CI_LIFECYCLE_TIMEOUT:-10m}"
export FLAGCX_CI_TEST_LABEL="Torch lifecycle homogeneous"
"$runner" "${mode_env[@]}" "$python_bin" -m torch.distributed.run \
  --standalone --nproc_per_node=2 "$script" --adaptor "$adaptor" --ddp --submission-mode coordinated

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
run_two_ranks=1
if [[ -n "$excluded_ops" ]]; then
  IFS=, read -r -a excluded_operations <<< "$excluded_ops"
  for operation in "${excluded_operations[@]}"; do
    case "$operation" in
      allreduce|reducescatter|allgather)
        echo "[INFO] Heterogeneous lifecycle not validated: configured operation exclusions ($excluded_ops)"
        exit 0
        ;;
      scatter|sendrecv|p2p|broadcast|barrier|allreduce_coalesced)
        run_two_ranks=0
        ;;
    esac
  done
fi
export FLAGCX_CI_TEST_LABEL="Torch lifecycle heterogeneous"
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
export FLAGCX_DEBUG=INFO FLAGCX_DEBUG_SUBSYS=COLL,UNIRUNNER
export FLAGCX_DEBUG_FILE="$log_dir/rank-%p.log"
if (( run_two_ranks )); then
  expected=host
  if [[ "${FLAGCX_USE_HETERO_COMM:-0}" == 1 ]]; then expected=uni; fi
  "$runner" env -u FLAGCX_USE_HOST_COMM -u UCX_HOME \
    FLAGCX_CLUSTER_SPLIT_LIST="${FLAGCX_CLUSTER_SPLIT_LIST:-2}" \
    FLAGCX_MEM_ENABLE="${FLAGCX_MEM_ENABLE:-1}" "$python_bin" -m torch.distributed.run \
    --standalone --nproc_per_node=2 "$script" --adaptor "$adaptor" --ddp \
    --submission-mode coordinated --expect-runner "$expected"
else
  echo "[INFO] Two-rank heterogeneous lifecycle not validated: configured operation exclusions ($excluded_ops)"
fi

count_output=$("$python_bin" "$project_root/plugin/torch/tests/runtime_contract_probe.py" \
  --adaptor "$adaptor" --device-count)
devices=${count_output##*$'\n'}
[[ "$devices" =~ ^[0-9]+$ ]] || { echo "Invalid device count: $count_output" >&2; exit 1; }
if (( devices < 4 )); then
  echo "[INFO] HybridRunner not validated: need four visible devices, found $devices"
  exit 0
fi
export FLAGCX_CI_TEST_LABEL="Torch lifecycle four-rank HybridRunner"
"$runner" env -u UCX_HOME FLAGCX_USE_HOST_COMM=0 FLAGCX_USE_HETERO_COMM=0 \
  FLAGCX_CLUSTER_SPLIT_LIST=2 FLAGCX_MEM_ENABLE="${FLAGCX_MEM_ENABLE:-1}" \
  "$python_bin" -m torch.distributed.run --standalone --nproc_per_node=4 \
  "$script" --adaptor "$adaptor" --submission-mode coordinated --expect-runner hybrid
