#!/usr/bin/env bash
set -euo pipefail

project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
python_bin=${PYTHON_BIN:-python3}
report_path=${FLAGCX_CI_COVERAGE_REPORT:-coverage-${FLAGCX_CI_PLATFORM:-cuda}-gpu-torch.json}
cd "$project_root"
export PYTHONPATH="$project_root/src:$project_root/plugin/torch${PYTHONPATH:+:$PYTHONPATH}"
export COVERAGE_RCFILE="$project_root/.github/configs/coverage.ini"
# These tests measure Python API code and do not need the platform extension.
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

status=0
FLAGCX_CI_TEST_TIMEOUT="${FLAGCX_CI_TORCH_COVERAGE_TIMEOUT:-20m}" \
  FLAGCX_CI_TEST_LABEL="Python Torch unit tests" \
  bash .github/scripts/ci/run_with_timeout.sh \
  "$python_bin" -m coverage run -m unittest discover \
  -s plugin/torch/tests -p 'test_*.py' || status=$?

if ((status == 0)) && [[ -d plugin/torch/tests/coverage ]]; then
  FLAGCX_CI_TEST_TIMEOUT="${FLAGCX_CI_TORCH_COVERAGE_TIMEOUT:-20m}" \
    FLAGCX_CI_TEST_LABEL="FlagCX Python coverage unit tests" \
    bash .github/scripts/ci/run_with_timeout.sh \
    "$python_bin" -m coverage run --append -m unittest discover \
    -s plugin/torch/tests/coverage -t plugin/torch/tests/coverage \
    -p 'test_*.py' || status=$?
fi

# Preserve failure coverage without changing the test's exit status.
report_status=0
"$python_bin" -m coverage json -o "$report_path" || report_status=$?
if ((status != 0)); then
  exit "$status"
fi
exit "$report_status"
