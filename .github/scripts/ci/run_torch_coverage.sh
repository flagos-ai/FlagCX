#!/usr/bin/env bash
set -euo pipefail

project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
python_bin=${PYTHON_BIN:-python3}
report_path=${FLAGCX_CI_COVERAGE_REPORT:-coverage-${FLAGCX_CI_PLATFORM:-cuda}-gpu-torch.json}
cd "$project_root"
export PYTHONPATH="$project_root/src:$project_root/plugin/torch${PYTHONPATH:+:$PYTHONPATH}"
export COVERAGE_RCFILE="$project_root/.github/configs/coverage.ini"
coverage_file="${COVERAGE_FILE:-$project_root/.coverage.${FLAGCX_CI_PLATFORM:-local}}"
unit_coverage_file="${coverage_file}.unit"
focused_coverage_file="${coverage_file}.focused"

# Each pytest invocation writes a separate data file for coverage combine.
rm -f "$coverage_file" "$unit_coverage_file" "$focused_coverage_file"

# These CPU tests import Torch after unittest discovery. Autoloading the MUSA
# profiler here reimports distutils through setuptools during Torch startup.
if [[ "${FLAGCX_ADAPTOR:-}" == musa && "${FLAGCX_TORCH_BACKEND:-vendor}" == vendor ]]; then
  export TORCH_DEVICE_BACKEND_AUTOLOAD=0
fi

tests=(plugin/torch/tests/test_*.py)
if [[ "${FLAGCX_CI_TORCH_LIFECYCLE:-0}" == 1 || -n "${FLAGCX_EXPECT_TORCH:-}" ]]; then
  # Keep simulated DeviceGuards out of hardware coverage.
  tests=()
  for module in plugin/torch/tests/test_*.py; do
    module=${module##*/}
    case "$module" in test_lifecycle_cpp.py) continue ;; esac
    tests+=("plugin/torch/tests/$module")
  done
fi

coverage_args=(--cov=src/flagcx --cov=plugin/torch --cov-report=)

status=0
COVERAGE_FILE="$unit_coverage_file" \
FLAGCX_CI_TEST_TIMEOUT="${FLAGCX_CI_TORCH_COVERAGE_TIMEOUT:-20m}" \
  FLAGCX_CI_TEST_LABEL="Python Torch unit tests" \
  bash "$project_root/.github/scripts/ci/run_with_timeout.sh" \
  "$python_bin" -m pytest "${coverage_args[@]}" "${tests[@]}" || status=$?

# The focused coverage tests live outside unittest's default discovery tree.
if ((status == 0)) && [[ -d plugin/torch/tests/coverage ]]; then
  COVERAGE_FILE="$focused_coverage_file" \
    FLAGCX_CI_TEST_TIMEOUT="${FLAGCX_CI_TORCH_COVERAGE_TIMEOUT:-20m}" \
    FLAGCX_CI_TEST_LABEL="FlagCX Python coverage unit tests" \
    bash "$project_root/.github/scripts/ci/run_with_timeout.sh" \
    "$python_bin" -m pytest "${coverage_args[@]}" \
    plugin/torch/tests/coverage/test_api_coverage.py \
    plugin/torch/tests/coverage/test_api_runtime_coverage.py \
    plugin/torch/tests/coverage/test_platform_build_config_coverage.py || status=$?
fi

# Each pytest-cov batch has its own COVERAGE_FILE. Merge the resulting shards
# into the platform data file before generating the report.
report_status=0
COVERAGE_FILE="$coverage_file" "$python_bin" -m coverage combine "$project_root" || report_status=$?
# Preserve failure coverage without changing the test's exit status.
if ((report_status == 0)); then
  COVERAGE_FILE="$coverage_file" \
    "$python_bin" -m coverage json -o "$report_path" || report_status=$?
fi
if ((status != 0)); then
  exit "$status"
fi
exit "$report_status"
