#!/usr/bin/env bash

set -euo pipefail
umask 022

project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
script_dir="$project_root/.github/scripts/common"
source "$script_dir/timeouts.sh"
export FLAGCX_CI_MPI_TIMEOUT=$FLAGCX_CI_PERF_TIMEOUT
export FLAGCX_CI_TEST_MAX_ATTEMPTS=1
export FLAGCX_DEBUG=INFO
export FLAGCX_DEBUG_SUBSYS=INIT,NET,P2P,ENV,UNIRUNNER
export FLAGCX_SIGNAL_HOST_ENABLE=0
perf_bin="$project_root/test/perf/host_api/build/bin"
runner_bin="$project_root/test/unittest/runner/build/bin/runner_unirunner_experimental_mpi_tests"
mpi_runner="$script_dir/run_mpi_with_timeout.sh"
flagcx_ci_run preflight mxcc --version
flagcx_ci_run build make -C "$project_root" --jobs="$(nproc)" \
  "${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}"
flagcx_ci_run build-tests make -C "$project_root/test/perf" --jobs="$(nproc)" \
  "${FLAGCX_CI_TEST_MAKE_ARGS[@]}" MPI_HOME="$MPI_HOME" CCL_HOME=/opt/maca host_api
flagcx_ci_run build-tests cmake -S "$project_root/third-party/googletest" \
  -B "$project_root/third-party/googletest/build"
flagcx_ci_run build-tests cmake --build "$project_root/third-party/googletest/build" --parallel "$(nproc)"
flagcx_ci_run build-tests make -C "$project_root/test/unittest/runner" --jobs="$(nproc)" \
  "${FLAGCX_CI_TEST_MAKE_ARGS[@]}" unirunner-experimental

common_env=(
  -x PATH -x LD_LIBRARY_PATH -x FLAGCX_DEBUG -x FLAGCX_DEBUG_SUBSYS
  -x MACA_VISIBLE_DEVICES -x FLAGCX_IB_HCA -x FLAGCX_IB_GID_INDEX
  -x FLAGCX_SOCKET_IFNAME -x FLAGCX_SIGNAL_HOST_ENABLE
  -x FLAGCX_USE_HETERO_COMM=1 -x FLAGCX_MEM_ENABLE=1 -x FLAGCX_VMM_ENABLE=0
  -x FLAGCX_CLUSTER_SPLIT_LIST=2 -x FLAGCX_P2P_DISABLE=0 -x FLAGCX_CUSTOM_OP_ENABLE=0
  -x FLAGCX_CI_EXPECT_RUNNER_MODE=HYBRID
  -x FLAGCX_CI_EXPECT_UNIRUNNER_KERNEL=1
  -x FLAGCX_CI_EXPECT_STREAM_VALUE=1
  -x FLAGCX_CI_EXPECT_LOCAL_P2P=1
)

unirunner_platform=MetaX
unirunner_sliced_ar_max_bytes=${FLAGCX_CI_METAX_SLICED_AR_MAX_BYTES:-64M}
# This 200-iteration, 64 MiB sliced all-reduce can exceed the common 15-minute
# MPI limit on MetaX. Give this measured workload 30 minutes; all other steps
# retain their existing timeout.
unirunner_sliced_ar_mpi_timeout=${FLAGCX_CI_METAX_SLICED_AR_MPI_TIMEOUT:-30m}
source "$project_root/.github/scripts/common/run_unirunner_perf_experimental.sh" || exit $?
