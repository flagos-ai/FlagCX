#!/usr/bin/env bash

# Iluvatar CoreX environment shared by unit, perf and Torch tests.

FLAGCX_CI_ENV_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
source "$FLAGCX_CI_ENV_DIR/../ci/rdma_static_preflight.sh"

export MPI_HOME=${MPI_HOME:-/usr/local/openmpi}
export FLAGCX_ADAPTOR=iluvatar
export COREX_VISIBLE_DEVICES=all
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}

export PATH="$MPI_HOME/bin:/usr/local/corex/bin:$PATH"
export LD_LIBRARY_PATH="/usr/local/corex/lib:$MPI_HOME/lib:${LD_LIBRARY_PATH:-}"


FLAGCX_CI_PROJECT_MAKE_ARGS=(USE_ILUVATAR=1)
FLAGCX_CI_TEST_MAKE_ARGS=(USE_ILUVATAR=1)
FLAGCX_CI_ENABLE_SHARED_P2P_ENGINE=1
FLAGCX_CI_INTRA_NP=4
FLAGCX_CI_NODE_NP=2
FLAGCX_CI_RUNNER_NP=4
FLAGCX_CI_PXN_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
export NP=4

FLAGCX_CI_NODE1_MPI_ARGS=(
  -x COREX_VISIBLE_DEVICES=all
  -x CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
  -x FLAGCX_HOSTID=node0
  -x NCCL_HOSTID=node0
)
FLAGCX_CI_NODE2_MPI_ARGS=(
  -x COREX_VISIBLE_DEVICES=all
  -x CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
  -x FLAGCX_HOSTID=node1
  -x NCCL_HOSTID=node1
)

flagcx_ci_configure_suite() {
  local suite=$1

  case "$suite" in
    adaptor)
      export FLAGCX_VMM_ENABLE=0
      ;;
    symmem)
      export FLAGCX_DMABUF_ENABLE=0
      FLAGCX_CI_SYMMEM_MPI_ARGS=(
        -x FLAGCX_CI_SYMMEM_VA_ONLY=1
        -x FLAGCX_CI_EXPECT_VMM_MR_ROUTE=va
      )
      ;;
    runner)
      FLAGCX_CI_PROJECT_MAKE_ARGS+=(COMPILE_KERNEL=1)
      export FLAGCX_CI_SENDRECV_SYNC_BEFORE_D2H=1
      ;;
    perf|torch-api)
      if [[ "$suite" == torch-api ]]; then
        export CUDA_DEVICE_MAX_CONNECTIONS=1
        export TORCH_DEVICE_BACKEND_AUTOLOAD=0
      fi
      export COMPILE_KERNEL=1
      export FORCE_DEFAULT_PATH=1
      export FLAGCX_VMM_ENABLE=0
      FLAGCX_CI_PROJECT_MAKE_ARGS+=(COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1)
      FLAGCX_CI_TEST_MAKE_ARGS+=(COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1)
      ;;
    device_api_host)
      FLAGCX_CI_PROJECT_MAKE_ARGS+=(FORCE_DEFAULT_PATH=1)
      FLAGCX_CI_TEST_MAKE_ARGS+=(FORCE_DEFAULT_PATH=1)
      ;;
    device_api|device_api_unified_ir)
      FLAGCX_CI_PROJECT_MAKE_ARGS+=(COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1)
      FLAGCX_CI_TEST_MAKE_ARGS+=(COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1)
      ;;
  esac
}

flagcx_ci_select_devices() {
  local report=$1 csv
  if [[ "$CUDA_VISIBLE_DEVICES" != all && ! "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "Iluvatar CUDA_VISIBLE_DEVICES must be all or comma-separated physical indices." >&2
    return 1
  fi
  csv=$(printf '%s\n' "$report" | python3 "$FLAGCX_CI_ENV_DIR/../ci/check_iluvatar_device.py" --report) || return $?
  local -a selected=()
  IFS=, read -r -a selected <<< "$csv"
  if (( ${#selected[@]} != 4 )); then
    echo "Device health selector returned invalid selection: $csv" >&2
    return 1
  fi
  export COREX_VISIBLE_DEVICES=all CUDA_VISIBLE_DEVICES="$csv"
  FLAGCX_CI_PXN_VISIBLE_DEVICES="$csv"
  FLAGCX_CI_NODE1_MPI_ARGS=(-x COREX_VISIBLE_DEVICES=all -x CUDA_VISIBLE_DEVICES="${selected[0]},${selected[1]}" -x FLAGCX_HOSTID=node0 -x NCCL_HOSTID=node0)
  FLAGCX_CI_NODE2_MPI_ARGS=(-x COREX_VISIBLE_DEVICES=all -x CUDA_VISIBLE_DEVICES="${selected[2]},${selected[3]}" -x FLAGCX_HOSTID=node1 -x NCCL_HOSTID=node1)
  echo "Selected idle Iluvatar physical devices: $csv"
}

flagcx_ci_prepare() {
  local suite=$1
  echo "Preparing Iluvatar CoreX environment for CI workload: $suite"
  echo "Iluvatar $suite runner IP addresses:"
  if command -v ip >/dev/null 2>&1; then
    ip -o -4 addr show scope global || true
  else
    hostname -I || true
  fi
  echo "COREX_VISIBLE_DEVICES=${COREX_VISIBLE_DEVICES:-<unset>}"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
  if [[ "$suite" == torch-api ]]; then
    echo "CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-<unset>}"
    echo "TORCH_DEVICE_BACKEND_AUTOLOAD=${TORCH_DEVICE_BACKEND_AUTOLOAD:-<unset>}"
  fi
  command -v mpirun
  command -v clang
  command -v ixsmi
  mpirun --version
  clang --version
  local ixsmi_output
  ixsmi_output=$(timeout --signal=TERM --kill-after=5s 30s ixsmi) || return $?
  echo "$ixsmi_output"
  python3 "$FLAGCX_CI_ENV_DIR/../ci/check_iluvatar_driver.py" <<< "$ixsmi_output" || return $?
  flagcx_ci_select_devices "$ixsmi_output" || return $?
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  local library
  for library in libcuda.so.1 libixml.so libcudart.so libnccl.so; do
    if [[ -e "/usr/local/corex/lib/$library" ]]; then
      echo "CoreX $library: $(readlink -f "/usr/local/corex/lib/$library")"
    fi
  done
}

flagcx_ci_validate_rdma() {
  local suite=$1
  flagcx_ci_validate_rdma_static Iluvatar "$suite" \
    "/sys/class/infiniband/mlx5_*"
}
