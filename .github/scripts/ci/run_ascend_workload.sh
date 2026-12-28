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

configure_torch_hccl() {
  # HcclCommInitRootInfo uses separate listeners from torchrun's TCPStore.
  # CANN 9 can ask the OS for a free port at bind time for each launch.
  # An explicit range takes precedence over a base port, including "auto".
  if [[ -z "${HCCL_HOST_SOCKET_PORT_RANGE:-}" && -z "${HCCL_IF_BASE_PORT:-}" ]]; then
    export HCCL_HOST_SOCKET_PORT_RANGE=auto
  fi
  echo "[INFO] HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-unset} HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-unset}"
  "$PYTHON_BIN" - <<'PY'
import os
import re

ports = os.getenv("HCCL_HOST_SOCKET_PORT_RANGE")
if not ports:
    base = os.environ["HCCL_IF_BASE_PORT"]
    if not re.fullmatch(r"[0-9]{1,5}", base) or not 1024 <= int(base) <= 65520:
        raise SystemExit(f"Invalid HCCL_IF_BASE_PORT={base!r}")
elif ports != "auto":
    ranges = []
    for item in ports.split(","):
        if not re.fullmatch(r"[0-9]{1,5}(-[0-9]{1,5})?", item):
            raise SystemExit(f"Invalid HCCL_HOST_SOCKET_PORT_RANGE={ports!r}")
        lo, _, hi = item.partition("-")
        bounds = int(lo), int(hi or lo)
        if not 1 <= bounds[0] <= bounds[1] <= 65535:
            raise SystemExit(f"Invalid HCCL port interval {item!r}")
        ranges.append(bounds)
    ranges.sort()
    if any(a[1] >= b[0] for a, b in zip(ranges, ranges[1:])):
        raise SystemExit(f"Overlapping HCCL_HOST_SOCKET_PORT_RANGE={ports!r}")
PY

  # Keep only this job's CANN logs in the existing attempt artifact, even
  # when the timeout wrapper terminates torchrun before it can print errors.
  local log_root=${FLAGCX_CI_LOG_DIR:-${TMPDIR:-/tmp}}
  mkdir -p "$log_root"
  ASCEND_PROCESS_LOG_PATH=$(mktemp -d "$log_root/ascend-torch.XXXXXX")
  export ASCEND_PROCESS_LOG_PATH
  export ASCEND_SLOG_PRINT_TO_STDOUT=0
  echo "[INFO] CANN process logs: $ASCEND_PROCESS_LOG_PATH"
  local info
  for info in "${DEVICE_HOME:+$DEVICE_HOME/version.info}" \
              "${CCL_HOME:+$CCL_HOME/hccl/version.info}"; do
    if [[ -f "$info" && -r "$info" ]]; then
      echo "[INFO] $info"
      head -n 5 "$info" || echo "[WARN] Cannot read $info" >&2
    fi
  done
}

report_torch_hccl_failure() {
  # Leave the full per-process logs in the artifact. Bound diagnostics so
  # a failed device cannot hold up job cleanup or hide the test exit code.
  timeout 10s grep -rIHm 3 -E 'EI0019|507018|\[ERROR\].*(HCCL|AICPU|aicpu|[Bb]roadcast)' \
    "$ASCEND_PROCESS_LOG_PATH" | head -n 24 | cut -c1-500 >&2 || true
  timeout -k 2s 10s npu-smi info >&2 || true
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
    configure_torch_hccl
    # Per-operation heterogeneous exclusions come from the platform YAML.
    bash "$project_root/test/script/torch_api_test.sh" || {
      status=$?
      report_torch_hccl_failure
      exit "$status"
    }
    if [[ "${FLAGCX_CI_TORCH_COVERAGE:-0}" == 1 ]]; then
      flagcx_ci_run torch-build "$PYTHON_BIN" -m pip install --quiet coverage==7.10.7 pytest-cov==7.1.0
      bash "$project_root/.github/scripts/ci/run_torch_coverage.sh"
    fi
    ;;
  *)
    echo "Unknown Ascend workload: $workload" >&2
    exit 2
    ;;
esac
