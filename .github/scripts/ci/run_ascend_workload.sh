#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <torch-api|perf>" >&2
  exit 2
fi

workload=$1
if [[ "$workload" == torch-api ]]; then
  export FLAGCX_TORCH_BACKEND=${FLAGCX_TORCH_BACKEND:-vendor}
  case "$FLAGCX_TORCH_BACKEND" in
    vendor|flagos) ;;
    *) echo "Invalid FLAGCX_TORCH_BACKEND=$FLAGCX_TORCH_BACKEND" >&2; exit 2 ;;
  esac
  echo "[INFO] Ascend Torch backend: $FLAGCX_TORCH_BACKEND"
fi
project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
source "$project_root/.github/scripts/ci/timeouts.sh"
perf_runner="$project_root/.github/scripts/ci/run_host_perf_suite.sh"
: "${FLAGCX_CI_SET_ENV:?The platform configuration must provide set_env}"

# shellcheck source=/dev/null
source "$project_root/$FLAGCX_CI_SET_ENV"
flagcx_ci_configure_suite "$workload"
flagcx_ci_prepare "$workload"
flagcx_ci_validate_rdma "$workload"

if [[ "$workload" == torch-api ]]; then
  # MPI_HOME=/usr must not shadow the Runtime's Python and vendor torch.
  export PYTHON_BIN
  PYTHON_BIN=$(command -v "${PYTHON_BIN:-python3}")
fi

export PATH="$MPI_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$project_root/build/lib:$MPI_HOME/lib:${LD_LIBRARY_PATH:-}"
export FLAGCX_DEBUG=${FLAGCX_DEBUG:-INFO}
export FLAGCX_DEBUG_SUBSYS=${FLAGCX_DEBUG_SUBSYS:-INIT,NET,P2P,PROXY}

build_flagcx() {
  flagcx_ci_run build make -C "$project_root" --jobs="$(nproc)" \
    "${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}"
}

case "$workload" in
  perf)
    build_flagcx
    flagcx_ci_run build-tests make -C "$project_root/test/perf" --jobs="$(nproc)" \
      "${FLAGCX_CI_TEST_MAKE_ARGS[@]}" MPI_HOME="$MPI_HOME"

    export FLAGCX_CI_PERF_PLATFORM=Ascend
    perf_bin="$project_root/test/perf/host_api/build/bin"
    "$perf_runner" homogeneous "$perf_bin"
    # Exercise local IPC as well as the already validated forced NET route.
    "$perf_runner" heterogeneous "$perf_bin"
    # Force the relaxed-ordering MR path validated for Ascend NPU memory.
    FLAGCX_CI_ATTEMPT_FAILURE_HOOK="$project_root/.github/scripts/ci/ascend_rdma_attempt_inventory.sh" \
      "$perf_runner" heterogeneous "$perf_bin" \
      -x FLAGCX_P2P_DISABLE=1 -x FLAGCX_IB_PCI_RELAXED_ORDERING=1
    ;;
  torch-api)
    export FLAGCX_ADAPTOR=ascend
    # PyTorch's broadcast path requires a CUDA-compatible capability tuple;
    # torch_npu returns None unless its compatibility capability is configured.
    export TORCH_NPU_DEVICE_CAPABILITY=${TORCH_NPU_DEVICE_CAPABILITY:-9.0}
    # Use the plugin built from this checkout, not the CI image's wheel.
    "$PYTHON_BIN" -m pip uninstall --yes flagcx
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    flagcx_ci_run preflight "$PYTHON_BIN" \
      "$project_root/.github/scripts/ci/torch_runtime_preflight.py" --adaptor ascend

    build_flagcx
    flagcx_ci_run torch-build "$PYTHON_BIN" -m pip install 'setuptools_scm>=8' wheel
    (
      cd "$project_root"
      flagcx_ci_run torch-build "$PYTHON_BIN" -m pip install --force-reinstall --no-build-isolation --no-deps .
    )

    export FLAGCX_TORCH_USE_INSTALLED_PACKAGE=1
    if [[ -z "${FLAGCX_EXPECT_TORCH:-}" ]]; then
      flagcx_ci_run import "$PYTHON_BIN" \
        "$project_root/.github/scripts/ci/torch_runtime_preflight.py" --adaptor ascend --extension --devices-already-checked
    fi
    unset FLAGCX_SKIP_HETERO
    # Per-operation heterogeneous exclusions come from the platform YAML.
    bash "$project_root/test/script/torch_api_test.sh"
    ;;
  *)
    echo "Unknown Ascend workload: $workload" >&2
    exit 2
    ;;
esac
