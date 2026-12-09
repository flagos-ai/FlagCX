#!/usr/bin/env bash
set -euo pipefail
export FLAGCX_CI_PLATFORM=${FLAGCX_CI_PLATFORM:-iluvatar}
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
runner="$script_dir/../../common/run_runner_mpi.sh"
[[ -f "$runner" ]] || runner="$script_dir/run_runner_mpi.sh"
exec bash "$runner" "$@"
