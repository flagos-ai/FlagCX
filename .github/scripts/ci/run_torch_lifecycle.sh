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
excluded_ops=$("$python_bin" "$project_root/.github/scripts/ci/ignore_test.py" \
  torch heterogeneous)
if [[ -n "$excluded_ops" ]]; then
  read -r -a excluded_operations <<< "$excluded_ops"
  for operation in "${excluded_operations[@]}"; do
    case "$operation" in
      allreduce|reducescatter|allgather|scatter|sendrecv|p2p|broadcast|barrier|allreduce_coalesced)
        echo "[INFO] Heterogeneous lifecycle not validated: configured operation exclusions ($excluded_ops)"
        exit 0
        ;;
    esac
  done
fi
export FLAGCX_CI_TEST_LABEL="Torch lifecycle heterogeneous"
# Preserve the configured platform transport and runner for this phase.
# Merely splitting the cluster exercises heterogeneity on non-UniRunner builds.
"$runner" env -u FLAGCX_USE_HOST_COMM -u UCX_HOME \
  FLAGCX_CLUSTER_SPLIT_LIST="${FLAGCX_CLUSTER_SPLIT_LIST:-2}" \
  FLAGCX_MEM_ENABLE="${FLAGCX_MEM_ENABLE:-1}" "$python_bin" -m torch.distributed.run \
  --standalone --nproc_per_node=2 "$script" --adaptor "$adaptor" --ddp --submission-mode coordinated

