#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 || ( "$1" != perf && "$1" != torch-api ) ]]; then
  echo "Usage: $0 <perf|torch-api>" >&2
  exit 2
fi

workload=$1
if [[ "$workload" == torch-api ]]; then
  export FLAGCX_TORCH_BACKEND=${FLAGCX_TORCH_BACKEND:-vendor}
  case "$FLAGCX_TORCH_BACKEND" in
    vendor|flagos) ;;
    *) echo "Invalid FLAGCX_TORCH_BACKEND=$FLAGCX_TORCH_BACKEND" >&2; exit 2 ;;
  esac
  echo "[INFO] Iluvatar Torch backend: $FLAGCX_TORCH_BACKEND"
fi
project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
source "$project_root/.github/scripts/ci/timeouts.sh"
: "${FLAGCX_CI_SET_ENV:?The platform configuration must provide set_env}"
source "$project_root/$FLAGCX_CI_SET_ENV"
flagcx_ci_configure_suite "$workload"
flagcx_ci_prepare "$workload"
flagcx_ci_validate_rdma "$workload"

export LD_LIBRARY_PATH="$project_root/build/lib:${LD_LIBRARY_PATH:-}"
export FLAGCX_DEBUG=${FLAGCX_DEBUG:-INFO}
export FLAGCX_DEBUG_SUBSYS=${FLAGCX_DEBUG_SUBSYS:-INIT,NET,P2P,PROXY}

if [[ "$workload" == torch-api ]]; then
  export PYTHON_BIN=${PYTHON_BIN:-python3}
  export TORCH_DEVICE_BACKEND_AUTOLOAD=0
  FLAGCX_CI_TEST_LABEL="Iluvatar Torch preflight" \
    flagcx_ci_run preflight "$PYTHON_BIN" \
      "$project_root/.github/scripts/ci/torch_runtime_preflight.py" --adaptor iluvatar
  proxy_case=${FLAGCX_CI_ILUVATAR_PROXY_CASE:-}
  if [[ -n "$proxy_case" ]]; then
    case "$proxy_case" in
      sendrecv|alltoall|all) ;;
      *) echo "Unknown Iluvatar proxy case: $proxy_case" >&2; exit 2 ;;
    esac
    # Instrument only the disposable build copy made by run_hardware_container.sh.
    [[ "$project_root" == /workspace && -d /workspace-src ]] || exit 2
    # Keep the original Python example intact for the baseline and manual runs.
    patch_args=()
    if [[ "$proxy_case" != sendrecv || "${FLAGCX_CI_SENDRECV_VARIANT:-baseline}" == baseline ]]; then
      patch_args+=(--exclude=plugin/torch/example/example.py)
    fi
    git -C "$project_root" apply "${patch_args[@]}" .github/scripts/ci/iluvatar_proxy_trace.patch
  fi
fi

# Build failures are deterministic; retain logs without rebuilding on retry.
FLAGCX_CI_TEST_LABEL="Iluvatar build FlagCX" \
  flagcx_ci_run build make -C "$project_root" --jobs="$(nproc)" \
    "${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}"

case "$workload" in
  perf)
    FLAGCX_CI_TEST_LABEL="Iluvatar build host perf" \
      flagcx_ci_run build-tests make -C "$project_root/test/perf" host_api --jobs="$(nproc)" \
        "${FLAGCX_CI_TEST_MAKE_ARGS[@]}"
    bash "$project_root/.github/scripts/ci/run_perf_modes.sh" \
      "$project_root/test/perf/host_api/build/bin"
    ;;
  torch-api)
    export PIP_BREAK_SYSTEM_PACKAGES=1
    flagcx_ci_run torch-build "$PYTHON_BIN" -m pip install 'setuptools_scm>=8'
    if [[ "${FLAGCX_CI_TORCH_COVERAGE:-0}" == 1 ]]; then
      flagcx_ci_run torch-build "$PYTHON_BIN" -m pip install coverage==7.10.7
    fi
    (
      cd "$project_root"
      FLAGCX_CI_TEST_LABEL="Iluvatar build Torch extension" \
        flagcx_ci_run torch-build "$PYTHON_BIN" setup.py build_ext --inplace
    )

    export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
    if [[ -z "${FLAGCX_EXPECT_TORCH:-}" ]]; then
      FLAGCX_CI_TEST_LABEL="Iluvatar import Torch extension" \
        flagcx_ci_run import "$PYTHON_BIN" \
        "$project_root/.github/scripts/ci/torch_runtime_preflight.py" --adaptor iluvatar --extension --devices-already-checked
    fi
    if [[ -n "$proxy_case" ]]; then
      source "$project_root/.github/scripts/ci/local_torchrun.sh"
      local_torchrun "$PYTHON_BIN" 4
      echo "Tracing Iluvatar Hybrid $proxy_case on four ranks (2+2)"
      FLAGCX_CI_TEST_LABEL="Iluvatar Hybrid proxy $proxy_case" \
      FLAGCX_CI_TEST_TIMEOUT="$FLAGCX_CI_TORCH_MODE_TIMEOUT" \
      FLAGCX_CI_TEST_DIAGNOSTICS_AFTER=90 \
        exec bash "$project_root/.github/scripts/ci/run_with_timeout.sh" \
        env -u UCX_HOME -u FLAGCX_P2P_DISABLE -u FLAGCX_P2P_TRANSPORT -u FLAGCX_TORCH_SKIP_OPS \
        FLAGCX_USE_HOST_COMM=0 FLAGCX_USE_HETERO_COMM=0 FLAGCX_CLUSTER_SPLIT_LIST=2 \
        FLAGCX_MEM_ENABLE=1 FLAGCX_BLOCKING_WAIT=0 PYTHONUNBUFFERED=1 \
        FLAGCX_DEBUG=TRACE FLAGCX_DEBUG_SUBSYS=INIT,P2P,PROXY \
        FLAGCX_DEBUG_FILE="$FLAGCX_CI_LOG_DIR/proxy-%p.log" \
        "${torchrun[@]}" "$project_root/plugin/torch/example/example.py" -o "$proxy_case"
    fi
    result=0
    bash "$project_root/test/script/torch_api_test.sh" || result=$?
    if [[ "${FLAGCX_CI_TORCH_COVERAGE:-0}" == 1 ]]; then
      coverage_result=0
      bash "$project_root/.github/scripts/ci/run_torch_coverage.sh" || coverage_result=$?
      if ((result == 0)); then
        result=$coverage_result
      fi
    fi
    exit "$result"
    ;;
esac
