#!/usr/bin/env bash

set -euo pipefail

project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
source "$project_root/.github/scripts/common/timeouts.sh"
export FLAGCX_CI_MPI_TIMEOUT=$FLAGCX_CI_PERF_TIMEOUT
perf_bin="$project_root/test/perf/host_api/build/bin"
runner_bin="$project_root/test/unittest/runner/build/bin/runner_unirunner_experimental_mpi_tests"
mpi_runner="$project_root/.github/scripts/common/run_mpi_with_timeout.sh"

flagcx_ci_run build make -C "$project_root" --jobs="$(nproc)" \
  "${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}"
# Build the native HGGC kernel library, host API benchmarks, and runner tests.
flagcx_ci_run build-tests make -C "$project_root/test/perf" host_api --jobs="$(nproc)" \
  "${FLAGCX_CI_TEST_MAKE_ARGS[@]}"
flagcx_ci_run build-tests cmake -S "$project_root/third-party/googletest" \
  -B "$project_root/third-party/googletest/build"
flagcx_ci_run build-tests cmake --build "$project_root/third-party/googletest/build" --parallel "$(nproc)"
flagcx_ci_run build-tests make -C "$project_root/test/unittest/runner" --jobs="$(nproc)" \
  "${FLAGCX_CI_TEST_MAKE_ARGS[@]}" unirunner-experimental

common_env=(
  -x PATH
  -x LD_LIBRARY_PATH
  -x LD_PRELOAD
  -x CUDA_VISIBLE_DEVICES="$FLAGCX_CI_PPU_FOUR_GPU_DEVICES"
  -x FLAGCX_USE_HETERO_COMM=1
  -x FLAGCX_MEM_ENABLE=1
  -x FLAGCX_VMM_ENABLE=0
  -x FLAGCX_CLUSTER_SPLIT_LIST=2
  -x FLAGCX_P2P_TRANSPORT=accl
  -x FLAGCX_P2P_DISABLE=0
  -x FLAGCX_IB_DISABLE=0
  -x FLAGCX_CUSTOM_OP_ENABLE=0
  -x PCCL_ENABLE_EXT_KERNEL=0
  -x FLAGCX_CI_EXPECT_RUNNER_MODE=HYBRID
  -x FLAGCX_CI_EXPECT_UNIRUNNER_KERNEL=1
  -x FLAGCX_CI_EXPECT_STREAM_VALUE=1
  -x FLAGCX_CI_EXPECT_LOCAL_P2P=1
  -x FLAGCX_CI_EXPECT_NET_ADAPTOR=BAREX
)

unirunner_platform=PPU
unirunner_sliced_ar_max_bytes=${FLAGCX_CI_PPU_SLICED_AR_MAX_BYTES:-64M}
source "$project_root/.github/scripts/common/run_unirunner_perf_experimental.sh" || exit $?
