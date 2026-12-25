#!/usr/bin/env bash
set -euo pipefail

project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
python_bin=${PYTHON_BIN:-python3}
report_path=${FLAGCX_CI_COVERAGE_REPORT:-coverage-${FLAGCX_CI_PLATFORM:-cuda}-gpu-torch.json}
coverage_file=${COVERAGE_FILE:-}
cd "$project_root"
coverage_file=${coverage_file:-$project_root/.coverage-${FLAGCX_CI_PLATFORM:-cuda}-gpu-torch}
export PYTHONPATH="$project_root/src:$project_root/plugin/torch${PYTHONPATH:+:$PYTHONPATH}"
export COVERAGE_RCFILE="$project_root/.github/configs/coverage.ini"
# These tests measure Python API code and do not need the platform extension.
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

# The hardware images do not all ship pytest-cov. Install the same pinned
# collector in each image, next to the coverage.py version installed by the
# platform workload.
"$python_bin" -m pip install --quiet pytest-cov==7.1.0

status=0
COVERAGE_FILE="${coverage_file}.torch" \
  FLAGCX_CI_TEST_TIMEOUT="${FLAGCX_CI_TORCH_COVERAGE_TIMEOUT:-20m}" \
  FLAGCX_CI_TEST_LABEL="Python Torch unit tests" \
  bash .github/scripts/ci/run_with_timeout.sh \
  "$python_bin" -m pytest -q \
  --cov=src/flagcx --cov=plugin/torch --cov-append \
  --cov-config="$COVERAGE_RCFILE" --cov-report= \
  --ignore=plugin/torch/tests/coverage \
  plugin/torch/tests || status=$?

if ((status == 0)) && [[ -d plugin/torch/tests/coverage ]]; then
  COVERAGE_FILE="${coverage_file}.coverage-tests" \
    FLAGCX_CI_TEST_TIMEOUT="${FLAGCX_CI_TORCH_COVERAGE_TIMEOUT:-20m}" \
    FLAGCX_CI_TEST_LABEL="FlagCX Python coverage unit tests" \
    bash .github/scripts/ci/run_with_timeout.sh \
    "$python_bin" -m pytest -q \
    --cov=src/flagcx --cov=plugin/torch --cov-append \
    --cov-config="$COVERAGE_RCFILE" --cov-report= \
    plugin/torch/tests/coverage || status=$?
fi

# Preserve failure coverage without changing the test's exit status.
report_status=0
"$python_bin" -m coverage combine --data-file="$coverage_file" || report_status=$?
if ((report_status == 0)); then
  "$python_bin" -m coverage json --data-file="$coverage_file" \
    -o "$report_path" || report_status=$?
fi
if ((status != 0)); then
  exit "$status"
fi
exit "$report_status"
