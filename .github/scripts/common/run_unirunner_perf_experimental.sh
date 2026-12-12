#!/usr/bin/env bash

# Sourced after platform build/environment preparation. Required inputs:
# unirunner_platform, common_env[], runner_bin, perf_bin and mpi_runner.
# Optional inputs: unirunner_sliced_env[] and unirunner_sliced_ar_max_bytes.
set -euo pipefail

: "${unirunner_platform:?The platform script must identify the UniRunner suite}"
: "${runner_bin:?The platform script must build the experimental runner}"
: "${perf_bin:?The platform script must build the host API benchmarks}"
: "${mpi_runner:?The platform script must select the existing MPI timeout wrapper}"

flagcx_ci_unirunner_gtest() {
  local label=$1 algorithm=$2 filter=$3
  local -a algorithm_env=()
  if [[ "$algorithm" != default ]]; then
    algorithm_env=(-x FLAGCX_UNIRUNNER_ALGO="$algorithm")
  fi
  FLAGCX_CI_MPI_LABEL="$unirunner_platform experimental $label" \
    env -u FLAGCX_UNIRUNNER_ALGO "$mpi_runner" -np 4 --allow-run-as-root \
      "${common_env[@]}" ${algorithm_env[@]+"${algorithm_env[@]}"} \
      "$runner_bin" --gtest_filter="$filter"
}

flagcx_ci_unirunner_perf() {
  local label=$1 algorithm=$2 binary=$3
  shift 3
  local mpi_timeout_args=()
  if [[ "$label" == SlicedAR && -n "${unirunner_sliced_ar_mpi_timeout:-}" ]]; then
    mpi_timeout_args+=(FLAGCX_CI_MPI_TIMEOUT="$unirunner_sliced_ar_mpi_timeout")
  fi
  FLAGCX_CI_MPI_LABEL="$unirunner_platform experimental $label" \
    env -u FLAGCX_UNIRUNNER_ALGO "${mpi_timeout_args[@]}" \
      "$mpi_runner" -np 4 --allow-run-as-root \
      "${common_env[@]}" -x FLAGCX_UNIRUNNER_ALGO="$algorithm" "$@" \
      "$perf_bin/$binary" "${unirunner_perf_args[@]}"
}

# Seven FP32 GTest cases in four invocations. Use exact filters so new type or
# contract tests do not implicitly extend this common hardware acceptance list.
flagcx_ci_unirunner_gtest AllGatherGemm 9 \
  'FlagCXCollTest.AllGatherGemm:FlagCXCollTest.AllGatherGemmConvergesRankLocalSizeFailure' || return $?
flagcx_ci_unirunner_gtest GemmReduceScatter 11 \
  'FlagCXCollTest.GemmReduceScatter:FlagCXCollTest.GemmReduceScatterConvergesRankLocalSizeFailure' || return $?
flagcx_ci_unirunner_gtest 'group and IPC errors' default \
  'FlagCXCollTest.UniRunnerDagAlgorithmsRejectOuterGroup:FlagCXCollTest.UniRunnerIpcPreparationErrorConverges' || return $?
flagcx_ci_unirunner_gtest 'P2pAG outer group' 8 \
  FlagCXCollTest.AllGatherInsideGroup || return $?

unirunner_perf_args=(-v 1 -d float32 -o sum -b 64K -e 4M -f 2 -w 2 -n 5)
flagcx_ci_unirunner_perf IpcRingAR 2 perf_allreduce || return $?
unirunner_perf_args=(-v 1 -d float32 -o sum -b 4K -e 4K -R 0 -w 0 -n 1)
flagcx_ci_unirunner_perf 'IPC buffer rebinding' 2 perf_ipc_rebind || return $?
unirunner_perf_args=(-v 1 -d float32 -o sum -b 40 -e 40 -f 2 -w 1 -n 1)
flagcx_ci_unirunner_perf 'RingAG uneven count' 4 perf_allreduce || return $?
unirunner_perf_args=(-v 1 -d float32 -b 64K -e 4M -f 2 -w 2 -n 5)
flagcx_ci_unirunner_perf GroupedAG 7 perf_allgather \
  -x FLAGCX_UNIRUNNER_GROUPSIZE=1 || return $?

unirunner_perf_args=(
  -v 1 -d float32 -o sum -b 64K
  -e "${FLAGCX_CI_UNIRUNNER_SLICED_AR_MAX_BYTES:-${unirunner_sliced_ar_max_bytes:-64M}}"
  -f 2 -w 20 -n 200
)
flagcx_ci_unirunner_perf SlicedAR 6 perf_allreduce \
  ${unirunner_sliced_env[@]+"${unirunner_sliced_env[@]}"} \
  -x FLAGCX_UNIRUNNER_GROUPSIZE=4 -x FLAGCX_UNIRUNNER_NSLICES=4 \
  -x FLAGCX_UNIRUNNER_LOCAL_NSLICES=2 -x FLAGCX_UNIRUNNER_NREDSLICES=0 \
  -x FLAGCX_UNIRUNNER_REDSLICESIZE=1048576 \
  -x FLAGCX_UNIRUNNER_MAX_BLOCKS=64 -x FLAGCX_UNIRUNNER_MAX_THREADS=512 || return $?
