#!/usr/bin/env bash

# MetaX-specific unit-test environment setup.

FLAGCX_CI_ENV_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
source "$FLAGCX_CI_ENV_DIR/../ci/rdma_static_preflight.sh"

export FLAGCX_ADAPTOR=metax
# Select one GPU per presumed GPU/NIC branch; confirm the physical mapping
# from the runtime PCI bus IDs recorded by each suite.
export MACA_VISIBLE_DEVICES=0,2,4,6

# Use the runner's inbond1 interface for FlagCX bootstrap traffic.
export FLAGCX_SOCKET_IFNAME=inbond1
# Match the MPI transport selection used by the MCCL cluster tests.
export OMPI_MCA_pml='^ucx'
export OMPI_MCA_osc='^ucx'
export OMPI_MCA_btl='^openib'

FLAGCX_CI_MPI_BASE_HOME=${MPI_HOME:-/usr/local/mpi}

# Use the real OpenMPI launcher if the image provides a wrapper.
if [[ -x "$FLAGCX_CI_MPI_BASE_HOME/bin/mpirun.real" ]]; then
  FLAGCX_CI_MPI_HOME=$(mktemp -d)
  mkdir -p "$FLAGCX_CI_MPI_HOME/bin"
  ln -s "$FLAGCX_CI_MPI_BASE_HOME/bin/mpirun.real" \
    "$FLAGCX_CI_MPI_HOME/bin/mpirun"
  ln -s "$FLAGCX_CI_MPI_BASE_HOME/include" "$FLAGCX_CI_MPI_HOME/include"
  ln -s "$FLAGCX_CI_MPI_BASE_HOME/lib" "$FLAGCX_CI_MPI_HOME/lib"
  export MPI_HOME=$FLAGCX_CI_MPI_HOME
else
  export MPI_HOME=$FLAGCX_CI_MPI_BASE_HOME
fi

export PATH="/opt/maca/mxgpu_llvm/bin:$PATH"
export LD_LIBRARY_PATH="/opt/mxdriver/lib:/opt/maca/lib:/usr/local/lib:${LD_LIBRARY_PATH:-}"

FLAGCX_CI_PROJECT_MAKE_ARGS=(USE_METAX=1)
FLAGCX_CI_TEST_MAKE_ARGS=(USE_METAX=1)
FLAGCX_CI_ENABLE_SHARED_P2P_ENGINE=1
FLAGCX_CI_INTRA_NP=4
FLAGCX_CI_NODE_NP=2
FLAGCX_CI_RUNNER_NP=4
export NP=4
# Each logical node has a presumed NIC-local GPU and a source GPU: [0,1], [4,5].
# Expect GPU 1 to relay through GPU 0 / bnxt_roce0, and GPU 5 through
# GPU 4 / bnxt_roce2, subject to actual CCI and GPU/NIC topology eligibility.
FLAGCX_CI_PXN_VISIBLE_DEVICES=0,1,4,5
FLAGCX_CI_PXN_HCAS=bnxt_roce0,bnxt_roce2

FLAGCX_CI_NODE1_MPI_ARGS=(
  -x FLAGCX_HOSTID=node0
  -x NCCL_HOSTID=node0
)
FLAGCX_CI_NODE2_MPI_ARGS=(
  -x FLAGCX_HOSTID=node1
  -x NCCL_HOSTID=node1
)

flagcx_ci_configure_suite() {
  local suite=$1

  case "$suite" in
    device_api|device_api_unified_ir)
      # MACA GPU signal MRs fail IPut on this runner. Use the native
      # host-mapped completion plane while retaining one-sided RoCE coverage.
      export FLAGCX_SIGNAL_HOST_ENABLE=1
      ;;
  esac

  case "$suite" in
    device_api_host)
      FLAGCX_CI_PROJECT_MAKE_ARGS+=(FORCE_DEFAULT_PATH=1)
      FLAGCX_CI_TEST_MAKE_ARGS+=(FORCE_DEFAULT_PATH=1)
      ;;
    device_api|device_api_unified_ir|perf-test-experimental)
      FLAGCX_CI_PROJECT_MAKE_ARGS+=(COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1)
      FLAGCX_CI_TEST_MAKE_ARGS+=(COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1)
      ;;
    symmem)
      # Restore the GPU set used by the previously passing IPC + NET tests.
      export MACA_VISIBLE_DEVICES=0,1,2,3
      ;;
    rma)
      export RMA_PLATFORM_ENV="-x FLAGCX_USE_TUNER=1 -x TUNNING_WITH_SINGLE_COMM=1 -x FLAGCX_USE_HOST_COMM=1"
      FLAGCX_CI_TEST_MAKE_ARGS+=(
        "RMA_PLATFORM_ENV=$RMA_PLATFORM_ENV"
      )
      ;;
  esac
}

flagcx_ci_prepare() {
  local suite=$1
  echo "Preparing MetaX environment for CI workload: $suite"
  echo "MACA_VISIBLE_DEVICES=$MACA_VISIBLE_DEVICES"
  if [[ "$suite" == adaptor || "$suite" == rma ]]; then
    echo "MetaX CI temporary exclusions: native stream wait/write value operations failed on the tested finegrained allocation path; see ignore_test.gtest in .github/configs/metax.yml."
  fi
  command -v mpirun
  command -v mxcc

  if [[ "$suite" == "adaptor" || "$suite" == "p2p" ||
        "$suite" == "rma" || "$suite" == "runner" ||
        "$suite" == "symmem" || "$suite" == "perf" ||
        "$suite" == "device_api" || "$suite" == "device_api_unified_ir" ||
        "$suite" == "torch-api" || "$suite" == "perf-test-experimental" ]]; then
    export FLAGCX_DEBUG=${FLAGCX_DEBUG:-INFO}
    export FLAGCX_DEBUG_SUBSYS=${FLAGCX_DEBUG_SUBSYS:-INIT,NET,P2P,ENV}

    echo "MetaX network diagnostics:"
    echo "FLAGCX_IB_HCA=${FLAGCX_IB_HCA:-<unset>}"
    echo "FLAGCX_IB_GID_INDEX=${FLAGCX_IB_GID_INDEX:-<unset>}"
    echo "FLAGCX_SOCKET_IFNAME=${FLAGCX_SOCKET_IFNAME-<unset>}"
    echo "OMPI_MCA_pml=$OMPI_MCA_pml"
    echo "OMPI_MCA_osc=$OMPI_MCA_osc"
    echo "OMPI_MCA_btl=$OMPI_MCA_btl"
    echo "Network interfaces visible inside the CI container:"
    ls /sys/class/net 2>/dev/null || true
    echo "RDMA devices visible inside the CI container:"
    ls /sys/class/infiniband 2>/dev/null || true
    ls /dev/infiniband 2>/dev/null || true
    ip -o addr show 2>/dev/null || true
  fi
}

flagcx_ci_select_rdma() {
  local suite=$1
  local -a hca_paths=()

  shopt -s nullglob
  # Discover the native or bonded RDMA inventory for static preflight.
  # The runtime HCA filter below is configured separately.
  hca_paths=(/sys/class/infiniband/bnxt_roce*)
  FLAGCX_CI_METAX_RDMA_PATTERN="/sys/class/infiniband/bnxt_roce*"
  if [[ ${#hca_paths[@]} -eq 0 ]]; then
    hca_paths=(/sys/class/infiniband/bnxt_re_bond*)
    FLAGCX_CI_METAX_RDMA_PATTERN="/sys/class/infiniband/bnxt_re_bond*"
  fi
  shopt -u nullglob

  if [[ ${#hca_paths[@]} -eq 0 ]]; then
    echo "MetaX $suite tests require bnxt_roce* or bnxt_re_bond* RDMA devices." >&2
    return 1
  fi

  if [[ -z "${FLAGCX_IB_HCA:-}" ]]; then
    case "$suite" in
      device_api|device_api_unified_ir|symmem)
        # bnxt_roce1 (0000:4b:00.0) fails a standalone ibv_create_cq
        # probe with ETIMEDOUT. Restore it after driver/firmware recovery.
        export FLAGCX_IB_HCA=bnxt_roce0,bnxt_roce2,bnxt_roce3
        ;;
      *)
        export FLAGCX_IB_HCA=bnxt_roce0,bnxt_roce1,bnxt_roce2,bnxt_roce3,bond0,bond1,bond2,bond3
        ;;
    esac
  fi
}

flagcx_ci_validate_rdma() {
  local suite=$1
  flagcx_ci_select_rdma "$suite" || return
  flagcx_ci_validate_rdma_static MetaX "$suite" \
    "$FLAGCX_CI_METAX_RDMA_PATTERN" || return
  echo "MetaX RDMA selection: FLAGCX_IB_HCA=$FLAGCX_IB_HCA"
}

flagcx_ci_build_suite_override() {
  local suite=$1
  local suite_dir=$2
  shift 2
  local -a args=("$@")

  if [[ "$suite" == "symmem" ]]; then
    FLAGCX_CI_BUILD_SUITE_OVERRIDE_HANDLED=1
    cmake -S "$PROJECT_ROOT/third-party/googletest" \
      -B "$PROJECT_ROOT/third-party/googletest/build"
    cmake --build "$PROJECT_ROOT/third-party/googletest/build" --parallel "$(nproc)"
    make -C "$suite_dir" --jobs="$(nproc)" "${args[@]}"
    return
  fi

  FLAGCX_CI_BUILD_SUITE_OVERRIDE_HANDLED=0
}
