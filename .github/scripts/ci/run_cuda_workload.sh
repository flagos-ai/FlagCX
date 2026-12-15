#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <torch-api|perf|perf-test-experimental>" >&2
  exit 2
fi

workload=$1
project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
source "$project_root/.github/scripts/ci/timeouts.sh"
: "${FLAGCX_CI_SET_ENV:?The platform configuration must provide set_env}"
source "$project_root/$FLAGCX_CI_SET_ENV"

if [[ "$workload" == perf-test-experimental ]]; then
  # The experimental perf job keeps its own test selection and shares the CUDA
  # runner and image with the regular perf job.
  source "$project_root/.github/scripts/ci/run_cuda_perf_experimental.sh"
  exit 0
fi

flagcx_ci_configure_suite "$workload"
flagcx_ci_prepare "$workload"
flagcx_ci_validate_rdma "$workload"

export PATH="$MPI_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$project_root/build/lib:$MPI_HOME/lib:${LD_LIBRARY_PATH:-}"

case "$workload" in
  perf)
    flagcx_ci_run build make -C "$project_root" --jobs="$(nproc)" \
      USE_NVIDIA=1 COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1
    flagcx_ci_run build-tests make -C "$project_root/test/perf" --jobs="$(nproc)" \
      USE_NVIDIA=1 COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1

    export FLAGCX_CI_PERF_PLATFORM=CUDA
    perf_bin="$project_root/test/perf/host_api/build/bin"
    "$project_root/.github/scripts/ci/run_host_perf_suite.sh" homogeneous "$perf_bin"
    "$project_root/.github/scripts/ci/run_host_perf_suite.sh" heterogeneous "$perf_bin"
    ;;
  torch-api)
    export FLAGCX_ADAPTOR=nvidia
    export CUDA_VISIBLE_DEVICES=0,1,2,3
    export FLAGCX_DEBUG=INFO
    export FLAGCX_DEBUG_SUBSYS=ALL

    flagcx_ci_run build make -C "$project_root" --jobs="$(nproc)" USE_NVIDIA=1
    if [[ -n "${FLAGCX_EXPECT_TORCH:-}" ]]; then
      # Give this wheel its own Python environment in the disposable container.
      python3 -m venv /tmp/flagcx-torch-api
      export PATH="/tmp/flagcx-torch-api/bin:$PATH"
      export PYTHON_BIN=/tmp/flagcx-torch-api/bin/python
      flagcx_ci_run torch-build "$PYTHON_BIN" -m pip install "torch==$FLAGCX_EXPECT_TORCH" \
        --index-url "https://download.pytorch.org/whl/${FLAGCX_EXPECT_TORCH##*+}"
    else
      export PATH="/root/miniconda3/bin:$PATH"
      eval "$(/root/miniconda3/bin/conda shell.bash hook)"
      conda activate flagscale-train
      export PYTHON_BIN=/root/miniconda3/envs/flagscale-train/bin/python
    fi
    flagcx_ci_run torch-build "$PYTHON_BIN" -m pip install setuptools wheel packaging pyyaml 'setuptools_scm>=8'
    (
      cd "$project_root"
      export TORCH_DEVICE_BACKEND_AUTOLOAD=0
      flagcx_ci_run torch-build "$PYTHON_BIN" setup.py build_ext --inplace
    )

    export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
    bash "$project_root/test/script/torch_api_test.sh"
    if [[ "${FLAGCX_CI_TORCH_COVERAGE:-0}" == 1 ]]; then
      flagcx_ci_run torch-build "$PYTHON_BIN" -m pip install --quiet coverage==7.10.7
      bash "$project_root/.github/scripts/ci/run_torch_coverage.sh"
    fi
    ;;
  *)
    echo "Unknown CUDA workload: $workload" >&2
    exit 2
    ;;
esac
