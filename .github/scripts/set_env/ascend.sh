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

# The legacy standalone test_device_ir_intra target is not built on Ascend.
# Keep the existing intra-only Device API CI matrix; unified IR has its own
# suite entry and does not use the legacy IR gate.
FLAGCX_CI_DEVICE_API_IR=0
FLAGCX_CI_DEVICE_API_INTER=0

# Unified IR CI also keeps the existing INTRA matrix. USE_SHMEM=1 builds
# the inter executables, but enabling those and the FORCE_NET matrix is a
# separate coverage change.
FLAGCX_CI_UNIFIED_IR_INTER=0
# Ascend launches one AI core; the multi-CTA skew regression is unsupported.
FLAGCX_CI_DEVICE_SIGNAL_REGRESSION=0
FLAGCX_CI_UNIFIED_IR_FALLBACK_INTRA=0

# The IPC peer-VA backend cannot run cross-rank S16-S25 on 910C. Keep
# metadata queries and unrelated suites usable without cann-shmem, but
# require the SHMEM transport when configuring either Device API suite.
UNIFIED_IR_NP=1
export UNIFIED_IR_NP
FLAGCX_CI_ASCEND_SHMEM_ENABLED=0

# Probe the headers, device headers and runtime before selecting USE_SHMEM=1
# for both the library and tests. Device API configuration below rejects a
# missing or explicitly disabled backend instead of grading an all-SKIP run.
if [[ "${FLAGCX_CI_ASCEND_SHMEM:-1}" == 1 ]]; then
  if ASCEND_SHMEM_HOME=$("$FLAGCX_CI_ENV_DIR/../ci/check_shmem.sh"); then
    export SHMEM_HOME=$ASCEND_SHMEM_HOME
    export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-$DEVICE_HOME}
    export LD_LIBRARY_PATH="$SHMEM_HOME/lib:${LD_LIBRARY_PATH:-}"
    FLAGCX_CI_PROJECT_MAKE_ARGS+=(USE_SHMEM=1)
    FLAGCX_CI_TEST_MAKE_ARGS+=(USE_SHMEM=1)
    FLAGCX_CI_ASCEND_SHMEM_ENABLED=1
    # Do not flip FLAGCX_CI_DEVICE_API_IR here: that gate launches the legacy
    # build/bin/test_device_ir_intra, which the Ascend Makefile never builds
    # (SKIPPED_TARGETS).  The unified IR suite has its own matrix entry
    # (device_api_unified_ir) and its own runner path (MC952 review P1).
    UNIFIED_IR_NP=$FLAGCX_CI_INTRA_NP
    export UNIFIED_IR_NP
    # Informational only: keep stdout clean, consumers capture it as the
    # FLAGCX_CI_IGNORE_TEST JSON (test/script/test_platform_ci.py).
    echo "cann-shmem backend enabled: SHMEM_HOME=$SHMEM_HOME" >&2
  else
    echo "cann-shmem runtime not found; Ascend Device API suites require USE_SHMEM=1 and will fail configuration" >&2
  fi
fi

flagcx_ci_configure_suite() {
  case "$1" in
    device_api|device_api_unified_ir)
      if [[ "$FLAGCX_CI_ASCEND_SHMEM_ENABLED" != 1 ]]; then
        echo "::error title=Ascend Device API requires cann-shmem::$1 requires USE_SHMEM=1 for the library and tests. Install cann-shmem in the CI image or set SHMEM_HOME to an installation containing include/shmem.h, include/device and lib/libshmem.so; FLAGCX_CI_ASCEND_SHMEM must be 1." >&2
        return 1
      fi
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
