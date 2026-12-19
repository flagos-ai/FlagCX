#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || $1 != perf ]]; then
  echo "Usage: $0 perf" >&2
  exit 2
fi
project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
source "$project_root/.github/scripts/ci/timeouts.sh"
source "$project_root/${FLAGCX_CI_SET_ENV:?missing Enflame set_env}"
flagcx_ci_configure_suite perf
flagcx_ci_prepare perf
echo "[PERF] Enflame FLAGCX_CI_HAS_RDMA=$FLAGCX_CI_HAS_RDMA"
export LD_LIBRARY_PATH="$project_root/build/lib:$LD_LIBRARY_PATH"
flagcx_ci_run build make -C "$project_root" --jobs="$(nproc)" "${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}"
flagcx_ci_run build-tests make -C "$project_root/test/perf" host_api --jobs="$(nproc)" \
  "${FLAGCX_CI_TEST_MAKE_ARGS[@]}" MPI_HOME="$MPI_HOME"
bash "$project_root/.github/scripts/ci/run_perf_modes.sh" \
  "$project_root/test/perf/host_api/build/bin"
