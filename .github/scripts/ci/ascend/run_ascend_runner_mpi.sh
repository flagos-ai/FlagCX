#!/usr/bin/env bash
set -euo pipefail
export GTEST_FILTER=${GTEST_FILTER:-FlagCXCollTest.*}
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
runner="$script_dir/../../common/run_runner_mpi.sh"
[[ -f "$runner" ]] || runner="$script_dir/run_runner_mpi.sh"
exec bash "$runner" "$@"
