#!/usr/bin/env bash
set -euo pipefail

project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
python_bin=${PYTHON_BIN:-python3}
report_path=${FLAGCX_CI_COVERAGE_REPORT:-coverage-${FLAGCX_CI_PLATFORM:-cuda}-gpu-torch.json}
cd "$project_root"
export PYTHONPATH="$project_root/src:$project_root/plugin/torch${PYTHONPATH:+:$PYTHONPATH}"
export COVERAGE_RCFILE="$project_root/.github/configs/coverage.ini"
export COVERAGE_FILE="${COVERAGE_FILE:-$project_root/.coverage}"

# These CPU tests import Torch after unittest discovery. Autoloading the MUSA
# profiler here reimports distutils through setuptools during Torch startup.
if [[ "${FLAGCX_ADAPTOR:-}" == musa && "${FLAGCX_TORCH_BACKEND:-vendor}" == vendor ]]; then
  export TORCH_DEVICE_BACKEND_AUTOLOAD=0
fi

tests=(discover -s plugin/torch/tests -p 'test_*.py')
if [[ "${FLAGCX_CI_TORCH_LIFECYCLE:-0}" == 1 || -n "${FLAGCX_EXPECT_TORCH:-}" ]]; then
  # Keep simulated DeviceGuards out of hardware coverage.
  tests=()
  export PYTHONPATH="$project_root/plugin/torch/tests:$PYTHONPATH"
  for module in plugin/torch/tests/test_*.py; do
    module=${module##*/}
    case "$module" in test_lifecycle_cpp.py) continue ;; esac
    tests+=("${module%.py}")
  done
fi

status=0
if [[ "${FLAGCX_CI_TORCH_LIFECYCLE:-0}" == 1 || -n "${FLAGCX_EXPECT_TORCH:-}" ]]; then
  cd "$project_root/plugin/torch/tests"
fi
FLAGCX_CI_TEST_TIMEOUT="${FLAGCX_CI_TORCH_COVERAGE_TIMEOUT:-20m}" \
  FLAGCX_CI_TEST_LABEL="Python Torch unit tests" \
  bash "$project_root/.github/scripts/ci/run_with_timeout.sh" \
  "$python_bin" -m coverage run -m unittest "${tests[@]}" || status=$?
cd "$project_root"

# The focused coverage tests live outside unittest's default discovery tree.
if ((status == 0)) && [[ -d plugin/torch/tests/coverage ]]; then
  export PYTHONPATH="$project_root/plugin/torch/tests/coverage:$PYTHONPATH"
  (
    cd "$project_root/plugin/torch/tests/coverage"
    FLAGCX_CI_TEST_TIMEOUT="${FLAGCX_CI_TORCH_COVERAGE_TIMEOUT:-20m}" \
      FLAGCX_CI_TEST_LABEL="FlagCX Python coverage unit tests" \
      bash "$project_root/.github/scripts/ci/run_with_timeout.sh" \
      "$python_bin" -m coverage run --append -m unittest \
      test_api_coverage test_api_runtime_coverage test_platform_build_config_coverage
  ) || status=$?
fi

# Preserve failure coverage without changing the test's exit status.
report_status=0
"$python_bin" -m coverage json -o "$report_path" || report_status=$?
if ((status != 0)); then
  exit "$status"
fi
exit "$report_status"
