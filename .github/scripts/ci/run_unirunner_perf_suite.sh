#!/usr/bin/env bash
set -euo pipefail
umask 022
project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
script_dir="$project_root/.github/scripts/ci"
source "$script_dir/timeouts.sh"
export FLAGCX_CI_WORKLOAD=unirunner-perf
flagcx_ci_start_budget FLAGCX_CI_WORKLOAD_DEADLINE "${FLAGCX_CI_WORKLOAD_TIMEOUT:-90m}"
: "${FLAGCX_CI_PLATFORM:?A configured platform is required}"
: "${FLAGCX_CI_SET_ENV:?A platform environment script is required}"
: "${FLAGCX_CI_UNIRUNNER_CONFIG:?Export the platform unirunner_perf object first}"
profile=${FLAGCX_CI_UNIRUNNER_PROFILE:-full}
topology=${FLAGCX_CI_UNIRUNNER_TOPOLOGY:-both}
orchestration=${FLAGCX_CI_UNIRUNNER_ORCHESTRATION:-auto}
output="${FLAGCX_CI_LOG_DIR:-$project_root/.ci-logs}/unirunner-perf/$FLAGCX_CI_PLATFORM/$topology"
mkdir -p "$output"
exec > >(tee -a "$output/suite.log") 2>&1
# Validate the exact manifest before preparing hardware or allocating memory.
python3 "$script_dir/unirunner_perf_matrix.py" --platform "$FLAGCX_CI_PLATFORM" \
  --profile "$profile" --topology "$topology" --orchestration "$orchestration" > "$output/planned.json"
if [[ "$FLAGCX_CI_PLATFORM" == mthreads ]]; then
  export FLAGCX_CI_MUSA_DEVICES
  FLAGCX_CI_MUSA_DEVICES=$(python3 -c 'import json,os; print(",".join(map(str,json.loads(os.environ["FLAGCX_CI_UNIRUNNER_CONFIG"])["devices"])))')
fi
source "$project_root/$FLAGCX_CI_SET_ENV"
flagcx_ci_configure_suite unirunner-perf
# Platform setup keeps the old four-card defaults for all other workloads.
python3 - "$output/suite-env.txt" <<'PY'
import json, os, sys
config = json.loads(os.environ['FLAGCX_CI_UNIRUNNER_CONFIG'])
values = dict(config.get('environment', {}))
values[config['visible_env']] = ','.join(map(str, config['devices']))
with open(sys.argv[1], 'w') as handle:
    for key, value in values.items():
        if '\n' in value or '\r' in value:
            raise ValueError('Environment values must be single-line')
        handle.write(f'{key}={value}\n')
PY
while IFS='=' read -r key value; do
  export "$key=$value"
done < "$output/suite-env.txt"
export FLAGCX_CI_INTRA_NP=8 FLAGCX_CI_NODE_NP=4 NP=8
export PATH="$MPI_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$project_root/build/lib:$MPI_HOME/lib:${LD_LIBRARY_PATH:-}"
flagcx_ci_prepare unirunner-perf
if [[ "$topology" != intra ]]; then
  flagcx_ci_validate_rdma unirunner-perf
  # Fail before the build if the image/container cannot create logical nodes.
  flagcx_ci_run preflight unshare --uts -- bash -ec 'hostname flagcx-perf-preflight'
fi
flagcx_ci_run build make -C "$project_root" --jobs="$(nproc)" \
  "${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}" COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1
perf_dir="$project_root/test/perf/host_api"
flagcx_ci_run build-tests make -C "$perf_dir" --jobs="$(nproc)" \
  "${FLAGCX_CI_TEST_MAKE_ARGS[@]}" COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1 \
  "$perf_dir/build/bin/perf_allreduce" "$perf_dir/build/bin/perf_allgather" "$perf_dir/build/bin/perf_topology" \
  "$perf_dir/build/bin/perf_net_pair"
if [[ "$FLAGCX_CI_PLATFORM" == hygon ]]; then
  flagcx_ci_run build-tests make -C "$perf_dir" --jobs="$(nproc)" \
    "${FLAGCX_CI_TEST_MAKE_ARGS[@]}" COMPILE_KERNEL=1 FORCE_DEFAULT_PATH=1 \
    "$perf_dir/build/bin/perf_native_graph"
fi
# Capture the device/native library versions printed by platform preparation,
# plus linked CCL/runtime identities and kernel/driver details.
{ uname -a; ldd "$project_root/build/lib/libflagcx.so"; } > "$output/runtime.txt" 2>&1
python3 "$script_dir/run_unirunner_perf.py" --platform "$FLAGCX_CI_PLATFORM" \
  --profile "$profile" --topology "$topology" --orchestration "$orchestration" --output "$output"
