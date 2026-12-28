#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <torch-api|perf|perf-test-experimental>" >&2
  exit 2
fi

workload=$1
project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
source "$project_root/.github/scripts/ci/timeouts.sh"
perf_runner="$project_root/.github/scripts/ci/run_host_perf_suite.sh"
: "${FLAGCX_CI_SET_ENV:?The platform configuration must provide set_env}"

# shellcheck source=/dev/null
source "$project_root/$FLAGCX_CI_SET_ENV"
flagcx_ci_configure_suite "$workload"
flagcx_ci_prepare "$workload"
flagcx_ci_validate_rdma "$workload"

export PATH="$MPI_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$project_root/build/lib:$MPI_HOME/lib:${LD_LIBRARY_PATH:-}"
export FLAGCX_IB_DISABLE=0
export FLAGCX_DEBUG=${FLAGCX_DEBUG:-INFO}
export FLAGCX_DEBUG_SUBSYS=${FLAGCX_DEBUG_SUBSYS:-INIT,NET,P2P,PROXY}
export CUDA_VISIBLE_DEVICES=0,1,2,3

build_flagcx() {
  flagcx_ci_run build make -C "$project_root" --jobs="$(nproc)" USE_PPU=1 USE_ACCL_BAREX=1
}

case "$workload" in
  torch-api)
    export PYTHON_BIN=${PYTHON_BIN:-python3}
    command -v "$PYTHON_BIN"
    flagcx_ci_run preflight "$PYTHON_BIN" "$project_root/.github/scripts/ci/torch_runtime_preflight.py" --adaptor ppu
    build_flagcx
    flagcx_ci_run torch-build "$PYTHON_BIN" -m pip install 'setuptools_scm>=8'
    (
      # The build script is the repo root's; plugin/torch holds only the native
      # backend sources now, and the Python package lives in src/.
      cd "$project_root"
      export TORCH_DEVICE_BACKEND_AUTOLOAD=0
      export FLAGCX_ADAPTOR=ppu
      export USE_PPU=1
      flagcx_ci_run torch-build "$PYTHON_BIN" setup.py build_ext --inplace
    )

    # The package moved out of plugin/torch, so the tests import it from src/ the
    # same way the other backends' jobs do.
    export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
    export FLAGCX_ADAPTOR=ppu
    unset FLAGCX_USE_HETERO_COMM
    export FLAGCX_CLUSTER_SPLIT_LIST=2
    export FLAGCX_MEM_ENABLE=1
    export FLAGCX_VMM_ENABLE=0
    export FLAGCX_P2P_TRANSPORT=accl
    if [[ -z "${FLAGCX_EXPECT_TORCH:-}" ]]; then
      flagcx_ci_run preflight "$PYTHON_BIN" "$project_root/.github/scripts/ci/torch_runtime_preflight.py" --adaptor ppu --extension --devices-already-checked
    fi
    bash "$project_root/test/script/torch_api_test.sh"
    if [[ "${FLAGCX_CI_TORCH_COVERAGE:-0}" == 1 ]]; then
      flagcx_ci_run torch-build "$PYTHON_BIN" -m pip install --quiet coverage==7.10.7 pytest-cov==7.1.0
      bash "$project_root/.github/scripts/ci/run_torch_coverage.sh"
    fi
    ;;
  perf)
    build_flagcx
    flagcx_ci_run build-tests make -C "$project_root/test/perf" --jobs="$(nproc)" \
      USE_PPU=1 USE_ACCL_BAREX=1

    export FLAGCX_CI_PERF_PLATFORM=PPU
    perf_bin="$project_root/test/perf/host_api/build/bin"
    "$perf_runner" homogeneous "$perf_bin" \
      -x LD_LIBRARY_PATH -x LD_PRELOAD -x FLAGCX_DEBUG \
      -x FLAGCX_DEBUG_SUBSYS
    "$perf_runner" heterogeneous "$perf_bin" \
      -x LD_LIBRARY_PATH -x LD_PRELOAD -x FLAGCX_DEBUG \
      -x FLAGCX_DEBUG_SUBSYS -x FLAGCX_VMM_ENABLE=0 \
      -x FLAGCX_P2P_TRANSPORT=accl -x FLAGCX_IB_DISABLE=0
    ;;
  perf-test-experimental)
    source "$project_root/.github/scripts/ci/run_ppu_perf_experimental.sh"
    ;;
  *)
    echo "Unknown PPU workload: $workload" >&2
    exit 2
    ;;
esac
