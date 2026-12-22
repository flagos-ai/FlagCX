#!/usr/bin/env bash

set -euo pipefail

project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
source "$project_root/.github/scripts/ci/timeouts.sh"
export FLAGCX_CI_MPI_TIMEOUT=$FLAGCX_CI_PERF_TIMEOUT
export PATH="$MPI_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$project_root/build/lib:$MPI_HOME/lib:${LD_LIBRARY_PATH:-}"
perf_bin="$project_root/test/perf/host_api/build/bin"
device_api_bin="$project_root/test/perf/device_api/build/bin"
runner_bin="$project_root/test/unittest/runner/build/bin/runner_unirunner_experimental_mpi_tests"
mpi_runner="$project_root/.github/scripts/ci/run_mpi_with_timeout.sh"

flagcx_ci_run build make -C "$project_root" --jobs="$(nproc)" \
  USE_NVIDIA=1 COMPILE_KERNEL=1 DEVICE_API_BACKEND=default USE_SHARED_P2P_ENGINE=1
flagcx_ci_run build-tests make -C "$project_root/test/perf" --jobs="$(nproc)" \
  USE_NVIDIA=1 COMPILE_KERNEL=1 DEVICE_API_BACKEND=default USE_SHARED_P2P_ENGINE=1
flagcx_ci_run build-tests cmake -S "$project_root/third-party/googletest" \
  -B "$project_root/third-party/googletest/build"
flagcx_ci_run build-tests cmake --build "$project_root/third-party/googletest/build" --parallel "$(nproc)"
flagcx_ci_run build-tests make -C "$project_root/test/unittest/runner" --jobs="$(nproc)" \
  USE_NVIDIA=1 COMPILE_KERNEL=1 DEVICE_API_BACKEND=default USE_SHARED_P2P_ENGINE=1 unirunner-experimental

source "$project_root/test/script/_gpu_check.sh"
wait_for_gpu

# Run UniRunner-only GPU tests here, outside the cross-platform runner suite.
common_env=(
  -x PATH
  -x LD_LIBRARY_PATH
  -x CUDA_VISIBLE_DEVICES=0,1,2,3
  -x FLAGCX_USE_HETERO_COMM=1
  -x FLAGCX_MEM_ENABLE=1
  -x FLAGCX_CLUSTER_SPLIT_LIST=2
  -x FLAGCX_P2P_DISABLE=0
  -x FLAGCX_CUSTOM_OP_ENABLE=0
  -x FLAGCX_CI_EXPECT_RUNNER_MODE=HYBRID
  -x FLAGCX_CI_EXPECT_UNIRUNNER_KERNEL=1
  -x FLAGCX_CI_EXPECT_STREAM_VALUE=1
  -x FLAGCX_CI_EXPECT_LOCAL_P2P=1
)
unirunner_platform=CUDA
unirunner_sliced_ar_max_bytes=${FLAGCX_CI_CUDA_SLICED_AR_MAX_BYTES:-64M}
# Preserve the CUDA SlicedAR communication environment.
unirunner_sliced_env=(
  -x NCCL_NVLS_ENABLE=0 -x FLAGCX_IB_HCA=mlx5
  -x FLAGCX_ENABLE_TOPO_DETECT=TRUE -x FLAGCX_DEBUG= -x FLAGCX_DEBUG_SUBSYS=
)
source "$project_root/.github/scripts/ci/run_unirunner_perf_experimental.sh" || exit $?

# The regular CUDA perf job owns the homogeneous and heterogeneous API suites.
# Keep only parameter variants and APIs that it does not run.
"$mpi_runner" -np 4 --allow-run-as-root "$perf_bin/perf_allreduce" \
  -b 128M -e 1G -f 2 -p 1 -R 1

for operation in sendrecv alltoall; do
  "$mpi_runner" -np 4 --allow-run-as-root \
    -x FLAGCX_MEM_ENABLE=1 -x FLAGCX_VMM_ENABLE=0 \
    -x FLAGCX_USE_HETERO_COMM=1 \
    "$perf_bin/perf_$operation" -b 128M -e 1G -f 2 -p 1 -R 1

  "$mpi_runner" -np 4 --allow-run-as-root \
    -x FLAGCX_MEM_ENABLE=1 -x FLAGCX_VMM_ENABLE=0 \
    -x FLAGCX_USE_HETERO_COMM=1 -x FLAGCX_P2P_DISABLE=1 \
    "$perf_bin/perf_$operation" -b 128M -e 1G -f 2 -p 1 -R 1
done

for operation in put get; do
  "$mpi_runner" -np 2 --allow-run-as-root \
    -x FLAGCX_MEM_ENABLE=1 -x FLAGCX_VMM_ENABLE=0 \
    -x FLAGCX_USE_HETERO_COMM=1 \
    "$perf_bin/perf_$operation" -b 8 -e 1M -f 2 -R 2
done

"$mpi_runner" -np 4 --allow-run-as-root \
  -x FLAGCX_USE_HETERO_COMM=1 -x FLAGCX_MEM_ENABLE=1 \
  -x FLAGCX_VMM_ENABLE=0 -x FLAGCX_P2P_DISABLE=1 \
  -x FLAGCX_TEST_WIN_MODE=asymmetric \
  -x FLAGCX_DEBUG=INFO -x FLAGCX_DEBUG_SUBSYS=ALL -x LD_LIBRARY_PATH \
  "$device_api_bin/perf_allreduce_intranode" -b 1M -e 64M -f 2 -R 2

common_env=(
  -x FLAGCX_USE_HETERO_COMM=1
  -x FLAGCX_MEM_ENABLE=1
  -x FLAGCX_VMM_ENABLE=0
  -x FLAGCX_TEST_WIN_MODE=asymmetric
  -x FLAGCX_P2P_DISABLE=1
  -x LD_LIBRARY_PATH
)
"$mpi_runner" --allow-run-as-root \
  -np 2 "${common_env[@]}" "${FLAGCX_CI_NODE1_MPI_ARGS[@]}" \
  "$device_api_bin/perf_internode_onesided" -b 1M -e 64M -f 2 -R 2 \
  : -np 2 "${common_env[@]}" "${FLAGCX_CI_NODE2_MPI_ARGS[@]}" \
  "$device_api_bin/perf_internode_onesided" -b 1M -e 64M -f 2 -R 2

FLAGCX_P2P_PERF_OP=write \
  "$mpi_runner" -np 2 --allow-run-as-root "$perf_bin/perf_p2p_engine" \
    -b 4K -e 64M -f 2 -n 10

FLAGCX_P2P_PERF_OP=read \
  "$mpi_runner" -np 2 --allow-run-as-root "$perf_bin/perf_p2p_engine" \
    -b 4K -e 64M -f 2 -n 10

legacy_project_build="$project_root/build-p2p-legacy"
legacy_test_build="$project_root/test/perf/host_api/build-p2p-legacy"
flagcx_ci_run build make -C "$project_root" --jobs="$(nproc)" \
  USE_NVIDIA=1 COMPILE_KERNEL=1 DEVICE_API_BACKEND=default \
  USE_SHARED_P2P_ENGINE=0 BUILDDIR="$legacy_project_build"
flagcx_ci_run build-tests make -C "$project_root/test/perf/host_api" \
  USE_NVIDIA=1 COMPILE_KERNEL=1 DEVICE_API_BACKEND=default \
  USE_SHARED_P2P_ENGINE=0 BUILDDIR="$legacy_test_build" \
  FLAGCX_LIB="$legacy_project_build/lib" \
  "$legacy_test_build/bin/perf_p2p_engine"

LD_LIBRARY_PATH="$legacy_project_build/lib:$LD_LIBRARY_PATH" \
  FLAGCX_P2P_PERF_OP=write \
  "$mpi_runner" -np 2 --allow-run-as-root \
    "$legacy_test_build/bin/perf_p2p_engine" \
    -b 4K -e 64M -f 2 -n 10
