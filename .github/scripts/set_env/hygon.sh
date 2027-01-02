#!/usr/bin/env bash

# Hygon DCU-specific unit-test environment setup.

FLAGCX_CI_ENV_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=/dev/null
source "$FLAGCX_CI_ENV_DIR/../ci/rdma_static_preflight.sh"

export HIP_PATH="${HIP_PATH:-/opt/dtk}"

if [[ -f /opt/dtk/env.sh ]]; then
  # shellcheck source=/dev/null
  source /opt/dtk/env.sh
fi

# SHCA can register DU VMM addresses successfully while transferring incorrect
# data through those MRs. Use the non-VMM GDR allocation route for Hygon CI.
# The SymMem VMM capability tests pass FLAGCX_VMM_ENABLE=1 explicitly.
export FLAGCX_VMM_ENABLE=0

# DTK's bundled HYHAL puts libhydmi.so in this nested directory, which is not
# added to LD_LIBRARY_PATH by /opt/dtk/env.sh.
if [[ -d "${DTKROOT:-/opt/dtk}/.hyhal/hydm/lib" ]]; then
  export LD_LIBRARY_PATH="${DTKROOT:-/opt/dtk}/.hyhal/hydm/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

FLAGCX_CI_MPI_BASE_HOME=${MPI_HOME:-/opt/mpi}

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

export FLAGCX_ADAPTOR=du
export USE_DU=1
export USE_SHCA=1
export FLAGCX_CI_RMA_GDR_VISIBILITY_CONSUMER_SUPPORTED=0

# Only opt in on a standard verbs image. On multi-subnet RoCE hosts the
# nearest NIC for each logical node may not be reachable from the other.
# Pin both FlagCX and RCCL to one verified port and its local GID.
FLAGCX_CI_HYGON_HOME=$HIP_PATH
FLAGCX_CI_HYGON_CONNECTED_HCAS=shca_0,shca_3
if [[ ${SUITE:-} == device_api || ${SUITE:-} == device_api_unified_ir ]] &&
   [[ -n ${FLAGCX_CI_HYGON_MLX5_HCA:-} ]]; then
  if [[ ! $FLAGCX_CI_HYGON_MLX5_HCA =~ ^mlx5_[[:alnum:]_]+$ ||
        ! ${FLAGCX_IB_GID_INDEX:-} =~ ^[0-9]+$ ]]; then
    echo "Specify one mlx5 HCA and a numeric FLAGCX_IB_GID_INDEX." >&2
    return 1
  fi
  export USE_SHCA=0
  FLAGCX_CI_HYGON_HOME=${DTKROOT:-/opt/dtk}
  FLAGCX_CI_HYGON_CONNECTED_HCAS="=$FLAGCX_CI_HYGON_MLX5_HCA:1"
  unset NCCL_NET_PLUGIN NCCL_TOPO_FILE
  export NCCL_IB_HCA="$FLAGCX_CI_HYGON_CONNECTED_HCAS"
  export NCCL_IB_GID_INDEX="$FLAGCX_IB_GID_INDEX"
fi

FLAGCX_CI_COMMON_MAKE_ARGS=(
  USE_DU=1
  USE_SHCA="$USE_SHCA"
  DEVICE_HOME="$FLAGCX_CI_HYGON_HOME"
  CCL_HOME="$FLAGCX_CI_HYGON_HOME"
)

FLAGCX_CI_PROJECT_MAKE_ARGS=("${FLAGCX_CI_COMMON_MAKE_ARGS[@]}")
FLAGCX_CI_TEST_MAKE_ARGS=("${FLAGCX_CI_COMMON_MAKE_ARGS[@]}")
FLAGCX_CI_TEST_BOTH_P2P_ENGINES=1

FLAGCX_CI_INTRA_NP=4
FLAGCX_CI_NODE_NP=2
FLAGCX_CI_RUNNER_NP=4
export NP=4

# The Hygon CI host exposes two mutually reachable SHCA pairs. Keep the RDMA
# integration suites on the verified shca_0 <-> shca_3 fabric until runtime
# peer-compatible rail selection is available. Physical GPUs 0/7 are directly
# adjacent to those HCAs; runner also uses the next-nearest GPU on each side.
FLAGCX_CI_HYGON_TWO_GPU_DEVICES=0,7
FLAGCX_CI_HYGON_FOUR_GPU_DEVICES=0,1,6,7
# Put the NIC-distant GPUs at ranks 0 and 2, with their local relay GPUs at
# ranks 1 and 3. Both PXN sends then use the verified shca_0/shca_3 fabric.
FLAGCX_CI_PXN_VISIBLE_DEVICES=2,0,6,7
FLAGCX_CI_PXN_HCAS=shca_0,shca_3

FLAGCX_CI_NODE1_MPI_ARGS=(
  -x HIP_VISIBLE_DEVICES=0,1
  -x FLAGCX_HOSTID=node0
  -x NCCL_HOSTID=node0
  -x FLAGCX_IB_HCA="${FLAGCX_CI_HYGON_CONNECTED_HCAS%,*}"
)
FLAGCX_CI_NODE2_MPI_ARGS=(
  -x HIP_VISIBLE_DEVICES=6,7
  -x FLAGCX_HOSTID=node1
  -x NCCL_HOSTID=node1
  -x FLAGCX_IB_HCA="${FLAGCX_CI_HYGON_CONNECTED_HCAS#*,}"
)

flagcx_ci_configure_suite() {
  local suite=$1

  case "$suite" in
    p2p|rma)
      export HIP_VISIBLE_DEVICES="$FLAGCX_CI_HYGON_TWO_GPU_DEVICES"
      export FLAGCX_IB_HCA="$FLAGCX_CI_HYGON_CONNECTED_HCAS"
      ;;
    runner|symmem|perf)
      export HIP_VISIBLE_DEVICES="$FLAGCX_CI_HYGON_FOUR_GPU_DEVICES"
      export FLAGCX_IB_HCA="$FLAGCX_CI_HYGON_CONNECTED_HCAS"
      ;;
    device_api|device_api_unified_ir|device_api_traits|perf-test-experimental)
      export HIP_VISIBLE_DEVICES="$FLAGCX_CI_HYGON_FOUR_GPU_DEVICES"
      export FLAGCX_IB_HCA="$FLAGCX_CI_HYGON_CONNECTED_HCAS"
      FLAGCX_CI_PROJECT_MAKE_ARGS+=(COMPILE_KERNEL=1)
      FLAGCX_CI_TEST_MAKE_ARGS+=(COMPILE_KERNEL=1)
      if [[ "$suite" != perf-test-experimental ]]; then
        FLAGCX_CI_DEVICE_API_BACKEND=default
      fi
      FLAGCX_CI_INTRA_NP=4
      # Each logical node sees two GPUs.
      FLAGCX_CI_NODE_NP=2
      ;;
    device_api_shmem|device_api_unified_ir_shmem)
      # Manual runs only. Keep the same topology as the default suites.
      export HIP_VISIBLE_DEVICES="$FLAGCX_CI_HYGON_FOUR_GPU_DEVICES"
      export FLAGCX_IB_HCA="$FLAGCX_CI_HYGON_CONNECTED_HCAS"
      FLAGCX_CI_DEVICE_API_BACKEND=shmem
      FLAGCX_CI_PROJECT_MAKE_ARGS+=(COMPILE_KERNEL=1)
      FLAGCX_CI_TEST_MAKE_ARGS+=(COMPILE_KERNEL=1)
      FLAGCX_CI_INTRA_NP=4
      FLAGCX_CI_NODE_NP=2
      ;;
  esac
}

flagcx_ci_prepare() {
  local suite=$1
  echo "Preparing Hygon DCU environment for CI workload: $suite"
  command -v mpirun
  command -v hipcc
  mpirun --version
  hipcc --version
  hy-smi --showproductname || true

  if [[ "$suite" == "adaptor" || "$suite" == "p2p" ||
        "$suite" == "rma" || "$suite" == "runner" ||
        "$suite" == "symmem" || "$suite" == "device_api" ||
        "$suite" == "device_api_shmem" ||
        "$suite" == "device_api_unified_ir_shmem" ||
        "$suite" == "device_api_unified_ir" ||
        "$suite" == "perf-test-experimental" ]]; then
    echo "Network interfaces visible inside the CI container:"
    ls /sys/class/net 2>/dev/null || true
    echo "RDMA devices visible inside the CI container:"
    ls /sys/class/infiniband 2>/dev/null || true
    ls /sys/class/infiniband_verbs 2>/dev/null || true
    ls /dev/infiniband 2>/dev/null || true
  fi
}

flagcx_ci_validate_rdma() {
  local suite=$1
  if [[ $USE_SHCA == 0 ]]; then
    local hca=$FLAGCX_CI_HYGON_MLX5_HCA
    local port="/sys/class/infiniband/$hca/ports/1"
    flagcx_ci_validate_rdma_static Hygon "$suite" "/sys/class/infiniband/$hca" || return
    # sysfs can report ACTIVE even if the image has an incompatible provider.
    if ! ibv_devinfo -d "$hca" -i 1 | grep -E 'state:[[:space:]]+PORT_ACTIVE' >/dev/null; then
      echo "Hygon $suite requires an active verbs port on $hca:1." >&2
      return 1
    fi
    local gid
    if ! read -r gid < "$port/gids/$FLAGCX_IB_GID_INDEX" || [[ -z ${gid//[0:]/} ]]; then
      echo "Hygon $suite requires a populated GID $FLAGCX_IB_GID_INDEX on $hca:1." >&2
      return 1
    fi
    return 0
  fi
  flagcx_ci_validate_rdma_static Hygon "$suite" \
    "/sys/class/infiniband/shca_*" || return
  if [[ ! -e /dev/shca-ioctl ]]; then
    echo "Hygon $suite tests require /dev/shca-ioctl." >&2
    return 1
  fi
  if [[ ! -d /var/log/shca ]]; then
    echo "Hygon $suite tests require /var/log/shca for the SHCA provider." >&2
    return 1
  fi
}

flagcx_ci_build_suite_override() {
  local suite=$1
  local suite_dir=${2:-}
  shift 2 || true
  local -a args=("$@")

  # Each HIP executable links the relocatable device code separately.
  if [[ "$suite" == device_api || "$suite" == device_api_unified_ir ]]; then
    local target=mpi-api
    if [[ "$suite" == device_api_unified_ir ]]; then
      target=mpi-unified-ir
    fi
    FLAGCX_CI_BUILD_SUITE_OVERRIDE_HANDLED=1
    flagcx_ci_run build-tests make -C "$suite_dir" --jobs="$(nproc)" "$target" "${args[@]}"
    return
  fi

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

flagcx_ci_run_suite_override() {
  local suite=$1
  local suite_dir=$2
  shift 2
  local -a args=("$@")

  FLAGCX_CI_RUN_SUITE_OVERRIDE_HANDLED=0
}
