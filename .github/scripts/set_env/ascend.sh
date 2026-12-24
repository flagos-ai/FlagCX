#!/usr/bin/env bash
FLAGCX_CI_ENV_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
source "$FLAGCX_CI_ENV_DIR/../ci/rdma_static_preflight.sh"

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  # shellcheck source=/dev/null
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

export DEVICE_HOME=${DEVICE_HOME:-/usr/local/Ascend/ascend-toolkit/latest}
export CCL_HOME=${CCL_HOME:-$DEVICE_HOME}
export FLAGCX_ADAPTOR=ascend
export FLAGCX_CI_RMA_GDR_VISIBILITY_CONSUMER_SUPPORTED=0
export MPI_HOME=${MPI_HOME:-/usr/local/mpi}
export PATH="$DEVICE_HOME/bin:${PATH:-}"
export LD_LIBRARY_PATH="$DEVICE_HOME/lib64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"


FLAGCX_CI_PROJECT_MAKE_ARGS=(USE_ASCEND=1)
FLAGCX_CI_TEST_MAKE_ARGS=(USE_ASCEND=1)
FLAGCX_CI_ENABLE_IBUC=1
FLAGCX_CI_ENABLE_SHARED_P2P_ENGINE=1
FLAGCX_CI_ENABLE_PXN=${FLAGCX_CI_ENABLE_PXN:-0}
# NPU memory registration is part of the Ascend IBRC contract. Require the
# four one-sided GPU cases to transfer and verify data.
FLAGCX_CI_INTRA_NP=4
FLAGCX_CI_NODE_NP=2
FLAGCX_CI_RUNNER_NP=4
export NP=4

# One Ascend host provides enough devices to run two logical host contexts
# through MPI MPMD for inter-mode transport coverage.
FLAGCX_CI_NODE1_MPI_ARGS=(
  -x FLAGCX_HOSTID=node0
  -x NCCL_HOSTID=node0
)
FLAGCX_CI_NODE2_MPI_ARGS=(
  -x FLAGCX_HOSTID=node1
  -x NCCL_HOSTID=node1
)

# The C++ inter suite (test_device_api_inter, two logical nodes via MPMD) is
# built with the cann-shmem backend and is part of the device_api matrix.  The
# legacy scalar-IR binaries (test_device_ir_intra/test_device_ir_inter) are not
# built on Ascend (SKIPPED_TARGETS); the unified IR suite has its own matrix
# entry, so only the scalar-IR inter arm stays off (MC952 review P1).
FLAGCX_CI_DEVICE_API_IR=0
FLAGCX_CI_DEVICE_API_INTER=1
FLAGCX_CI_DEVICE_IR_INTER=0

# Match the shared unified IR matrix: intra, inter, and both FORCE_NET runs.
# These suites require cann-shmem, which builds the inter executable and
# supplies the device NET path. Inter uses two logical nodes via MPI MPMD.
FLAGCX_CI_UNIFIED_IR_INTER=1
FLAGCX_CI_UNIFIED_IR_FALLBACK_INTRA=1

# The two device suites require cann-shmem for cross-rank communication.
# Keep other suites on the default backend even when the SDK is available.
UNIFIED_IR_NP=1
export UNIFIED_IR_NP

if [[ "${FLAGCX_CI_ASCEND_SHMEM:-1}" == 1 ]]; then
  if ASCEND_SHMEM_HOME=$("$FLAGCX_CI_ENV_DIR/../ci/check_shmem.sh"); then
    export SHMEM_HOME=$ASCEND_SHMEM_HOME
    export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-$DEVICE_HOME}
    export LD_LIBRARY_PATH="$SHMEM_HOME/lib:$SHMEM_HOME:${LD_LIBRARY_PATH:-}"
    # Do not flip FLAGCX_CI_DEVICE_API_IR here: that gate launches the legacy
    # build/bin/test_device_ir_intra, which the Ascend Makefile never builds
    # (SKIPPED_TARGETS).  The unified IR suite has its own matrix entry
    # (device_api_unified_ir) and its own runner path (MC952 review P1).
    UNIFIED_IR_NP=$FLAGCX_CI_INTRA_NP
    export UNIFIED_IR_NP
    # The two cross-rank Device API suites require this (flagcx_ci_configure_suite).
    FLAGCX_CI_ASCEND_SHMEM_READY=1
    # Informational only: keep stdout clean, consumers capture it as the
    # FLAGCX_CI_IGNORE_TEST JSON (test/script/test_platform_ci.py).
    echo "cann-shmem backend enabled: SHMEM_HOME=$SHMEM_HOME" >&2
  else
    echo "::warning title=Ascend shmem backend not exercised::cann-shmem runtime not found in the CI image; only the IPC-gated build is available, and device_api and device_api_unified_ir will fail" >&2
    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
      printf -- '- **Ascend shmem backend not exercised:** cann-shmem runtime not found in the CI image\n' \
        >> "$GITHUB_STEP_SUMMARY"
    fi
  fi
fi

flagcx_ci_configure_suite() {
  case "$1" in
    device_api_traits)
      # Single-device AICore tests use local GM and need no SHMEM runtime.
      FLAGCX_CI_DEVICE_API_BACKEND=default
      FLAGCX_CI_PROJECT_MAKE_ARGS+=(COMPILE_KERNEL=1)
      FLAGCX_CI_TEST_MAKE_ARGS+=(COMPILE_KERNEL=1)
      ;;
    device_api|device_api_unified_ir)
      # MC952 review P2: these suites exist to certify the cann-shmem backend.
      # Without it the IPC-gated build grades only partial cases and the
      # cross-rank certification silently disappears, so fail before the build
      # instead of producing a green job with NO CASES GRADED.
      if [[ "${FLAGCX_CI_ASCEND_SHMEM_READY:-0}" != 1 ]]; then
        echo "::error title=Ascend shmem required::$1 requires cann-shmem; check_shmem.sh found none or FLAGCX_CI_ASCEND_SHMEM=0" >&2
        return 1
      fi
      FLAGCX_CI_DEVICE_API_BACKEND=shmem
      # The intra device kernels live in test/kernel/ascend and the library's
      # device-API helpers (flagcxDevNetLaunchConstruct et al.) are only
      # emitted with COMPILE_KERNEL=1; same contract as cuda/hygon.
      FLAGCX_CI_PROJECT_MAKE_ARGS+=(COMPILE_KERNEL=1)
      FLAGCX_CI_TEST_MAKE_ARGS+=(COMPILE_KERNEL=1)
      ;;
    core|adaptor|device_api_host|p2p|rma|runner|service|symmem|perf|torch-api) ;;
    *) echo "Ascend CI does not enable suite: $1" >&2; return 1 ;;
  esac
}

flagcx_ci_configure_device_library_build() {
  # The device suite also checks the default backend in an isolated build.
  FLAGCX_CI_PROJECT_MAKE_ARGS+=(DEVICE_API_BACKEND=default COMPILE_KERNEL=1)
  FLAGCX_CI_DEVICE_LIBRARY_SOURCES=(flagcx/adaptor/kernel/ascend/device_api_host_helpers.asc)
}

flagcx_ci_before_build_project() {
  # Run once in the device_api matrix entry; the normal library/test build
  # below still uses DEVICE_API_BACKEND=shmem. Keep the former compile-only coverage without
  # another CI job or allowing its objects to satisfy the SHMEM build.
  if [[ "$1" == device_api && "${FLAGCX_CI_COVERAGE:-0}" != 1 ]]; then
    env -u FLAGCX_CI_REQUIRE_GTEST_PASS -u FLAGCX_CI_TEST_LABEL \
      bash "$PROJECT_ROOT/.github/scripts/ci/run_device_library_build.sh" "$2"
  fi
}

flagcx_ci_prepare() {
  local suite=$1
  if [[ "$suite" == rma || "$suite" == symmem ]]; then
    export FLAGCX_CI_REQUIRE_GTEST_PASS=1
  fi
  echo "Preparing Ascend environment for CI workload: $suite"
  test -d "$DEVICE_HOME/include"
  test -e /dev/davinci_manager
  test -e /dev/devmm_svm
  test -e /dev/hisi_hdc
  test -x /usr/local/sbin/npu-smi
  test -e /dev/infiniband/rdma_cm
  echo "Ascend host and container device inventory:"
  npu-smi info
  ls -l /dev/davinci* /dev/infiniband
  command -v g++
  command -v python3
  # Device-toolchain inventory (reviewer ask of 2026-11-18): the qualifier
  # selection in device_utils.h keys on the makefile macro now, but the
  # exact bisheng a job ran belongs in the log so a future build failure
  # can be attributed without a re-run.
  command -v bisheng || true
  bisheng --version 2>&1 | sed -n '1,3p' || true
  python3 "$FLAGCX_CI_ENV_DIR/../ci/check_ascend_pci_runtime.py"
  if [[ "$suite" == core ]]; then
    flagcx_ci_validate_rdma core
  fi
}

flagcx_ci_validate_rdma() {
  local suite=$1
  flagcx_ci_validate_rdma_static Ascend "$suite" "/sys/class/infiniband/*"
}
