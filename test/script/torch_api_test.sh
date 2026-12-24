#!/usr/bin/env bash
set -euo pipefail

export FLAGCX_DEBUG="${FLAGCX_DEBUG:-INFO}"
export FLAGCX_DEBUG_SUBSYS="${FLAGCX_DEBUG_SUBSYS:-INIT}"

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
TEST_RUNNER=${FLAGCX_TORCH_TEST_RUNNER:-$REPO_ROOT/.github/scripts/ci/run_with_timeout.sh}
if [[ "${FLAGCX_TORCH_USE_INSTALLED_PACKAGE:-0}" != "1" ]]; then
    export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
fi

if [[ "${FLAGCX_ADAPTOR:-}" == "sunrise" ]]; then
    python3 "$REPO_ROOT/test/script/test_adaptor_contracts.py" SdkCompileTest.test_sunrise_async_error
fi

torch_ignored_operations=$(python3 "$REPO_ROOT/.github/scripts/ci/ignore_test.py" torch homogeneous)
if [[ " $torch_ignored_operations " == *" gather "* ]]; then
    export FLAGCX_TORCH_SKIP_GATHER=1
fi
heterogeneous_skip_reason=$(python3 "$REPO_ROOT/.github/scripts/ci/ignore_test.py" \
    phase torch-api heterogeneous)
if [[ -n "$heterogeneous_skip_reason" ]]; then
    export FLAGCX_SKIP_HETERO=1
    echo "[INFO] Skipping heterogeneous PyTorch API tests: $heterogeneous_skip_reason"
fi

hash -r

PYTHON_BIN=${PYTHON_BIN:-}
if [[ -z "$PYTHON_BIN" ]]; then
    for candidate in python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 &&
            "$candidate" -c 'import torch' >/dev/null 2>&1; then
            PYTHON_BIN=$candidate
            break
        fi
    done
fi

if [[ -z "$PYTHON_BIN" ]]; then
    if [[ -x /root/miniconda3/envs/flagscale-train/bin/python ]]; then
        PYTHON_BIN=/root/miniconda3/envs/flagscale-train/bin/python
    else
        echo "[ERROR] Could not find a Python interpreter with torch installed"
        exit 1
    fi
fi

if [[ -n "${FLAGCX_EXPECT_TORCH:-}" ]]; then
    source "$REPO_ROOT/.github/scripts/ci/timeouts.sh"
    flagcx_ci_run import "$PYTHON_BIN" "$REPO_ROOT/.github/scripts/ci/torch_runtime_preflight.py" --verify-matrix
fi

readonly HETERO_USE_HETERO_COMM=${FLAGCX_USE_HETERO_COMM-}
readonly HETERO_CLUSTER_SPLIT_LIST=${FLAGCX_CLUSTER_SPLIT_LIST:-2}
readonly HETERO_MEM_ENABLE=${FLAGCX_MEM_ENABLE:-1}
readonly HETERO_VMM_ENABLE=${FLAGCX_VMM_ENABLE-}
readonly HETERO_P2P_TRANSPORT=${FLAGCX_P2P_TRANSPORT-}
readonly HETERO_P2P_DISABLE=${FLAGCX_P2P_DISABLE-}
HETERO_SKIP_OPS=$(python3 "$REPO_ROOT/.github/scripts/ci/ignore_test.py" torch-hetero-skip-ops)
readonly HETERO_SKIP_OPS

# Always remove mode-selecting variables before constructing either child
# environment. This prevents a platform setup script (PPU in particular) from
# turning the first, homogeneous invocation into a heterogeneous one.
MODE_ENV=(
    env
    -u UCX_HOME
    -u FLAGCX_USE_HOST_COMM
    -u FLAGCX_USE_HETERO_COMM
    -u FLAGCX_CLUSTER_SPLIT_LIST
    -u FLAGCX_MEM_ENABLE
    -u FLAGCX_VMM_ENABLE
    -u FLAGCX_P2P_TRANSPORT
    -u FLAGCX_P2P_DISABLE
    -u FLAGCX_TORCH_SKIP_OPS
    -u FLAGCX_TORCH_P2P_DEBUG
)

HETERO_ENV=(
    "FLAGCX_CLUSTER_SPLIT_LIST=$HETERO_CLUSTER_SPLIT_LIST"
    "FLAGCX_MEM_ENABLE=$HETERO_MEM_ENABLE"
)
[[ -z "$HETERO_USE_HETERO_COMM" ]] || \
    HETERO_ENV+=("FLAGCX_USE_HETERO_COMM=$HETERO_USE_HETERO_COMM")
[[ -z "$HETERO_VMM_ENABLE" ]] || \
    HETERO_ENV+=("FLAGCX_VMM_ENABLE=$HETERO_VMM_ENABLE")
[[ -z "$HETERO_P2P_TRANSPORT" ]] || \
    HETERO_ENV+=("FLAGCX_P2P_TRANSPORT=$HETERO_P2P_TRANSPORT")
[[ -z "$HETERO_P2P_DISABLE" ]] || \
    HETERO_ENV+=("FLAGCX_P2P_DISABLE=$HETERO_P2P_DISABLE")
[[ -z "$HETERO_SKIP_OPS" ]] || \
    HETERO_ENV+=("FLAGCX_TORCH_SKIP_OPS=$HETERO_SKIP_OPS")

source "$REPO_ROOT/.github/scripts/ci/local_torchrun.sh"

run_torch_api_test() {
    local mode=$1
    shift
    local -a torchrun
    local_torchrun "$PYTHON_BIN" 4
    local -a command=("${torchrun[@]}" "$REPO_ROOT/plugin/torch/example/example.py")

    echo "[INFO] Launching PyTorch API tests in $mode mode"
    printf '[INFO] Command:'
    printf ' %q' "${command[@]}"
    printf '\n'
    FLAGCX_CI_TEST_TIMEOUT="${FLAGCX_CI_TORCH_MODE_TIMEOUT:-20m}" \
      FLAGCX_CI_TEST_LABEL="PyTorch API tests ($mode)" \
        "$TEST_RUNNER" "${MODE_ENV[@]}" "$@" "${command[@]}"
    echo "[INFO] Completed PyTorch API tests in $mode mode"
    echo "--------------------------------------------------------"
}

run_torch_api_test homogeneous

if [[ "${FLAGCX_SKIP_HETERO:-0}" == "1" ]]; then
    echo "[INFO] Skipping heterogeneous PyTorch API tests for this backend"
else
    # Compare bounded host waits against MUSA's Future-first ring. Keep the
    # native traces in the existing attempt artifacts, including passing runs.
    default_debug=
    if [[ ${FLAGCX_CI_TORCH_LIFECYCLE:-0} == 1 && ${FLAGCX_TORCH_BACKEND:-vendor} == vendor ]]; then
        case "${FLAGCX_ADAPTOR:-}" in
            nvidia|ppu) default_debug=C ;;
            musa) default_debug=A ;;
        esac
    fi
    # An explicit empty mode restores the normal Future check without tracing.
    p2p_debug=${FLAGCX_TORCH_P2P_DEBUG-$default_debug}
    if [[ -n "$p2p_debug" ]]; then
        HETERO_ENV+=("FLAGCX_TORCH_P2P_DEBUG=$p2p_debug")
        if [[ -n "$default_debug" ]]; then
            log_root=${FLAGCX_CI_LOG_DIR:-${TMPDIR:-/tmp}}
            mkdir -p "$log_root"
            trace_dir=$(mktemp -d "$log_root/torch-p2p-$FLAGCX_ADAPTOR.XXXXXX")
            HETERO_ENV+=(FLAGCX_DEBUG=TRACE FLAGCX_DEBUG_SUBSYS=INIT,COLL,P2P,PROXY
                         "FLAGCX_DEBUG_FILE=$trace_dir/worker-%p.log")
            echo "[INFO] Heterogeneous P2P mode=$p2p_debug, native traces in $trace_dir"
        fi
    fi
    # Give the first torchrun time to release process-group state.
    sleep "${FLAGCX_TORCH_TEST_INTER_MODE_DELAY:-5}"
    run_torch_api_test heterogeneous "${HETERO_ENV[@]}"
fi

if [[ "${FLAGCX_CI_TORCH_LIFECYCLE:-0}" == 1 ]]; then
    PYTHON_BIN="$PYTHON_BIN" bash "$REPO_ROOT/.github/scripts/ci/run_torch_lifecycle.sh" "$HETERO_SKIP_OPS"
fi
