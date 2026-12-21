#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 <platform> <unittest|device-library-build|torch-api|perf|perf-test-experimental> [unit-test-suite]" >&2
  exit 2
fi

platform=$1
workload=$2
suite=${3:-}

case "$workload" in
  unittest)
    if [[ -z "$suite" ]]; then
      echo "A unit-test suite is required for the unittest workload." >&2
      exit 2
    fi
    ;;
  device-library-build|torch-api|perf|perf-test-experimental)
    if [[ -n "$suite" ]]; then
      echo "The $workload workload does not accept a unit-test suite." >&2
      exit 2
    fi
    ;;
  *)
    echo "Unknown hardware workload: $workload" >&2
    exit 2
    ;;
esac

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
project_root=$(cd "$script_dir/../../.." && pwd -P)
source "$script_dir/timeouts.sh"
workload_timeout=$(flagcx_ci_workload_limit "$workload" "$platform")
flagcx_ci_start_budget FLAGCX_CI_WORKLOAD_DEADLINE "$workload_timeout"

# Parse platform YAML on a standard GitHub-hosted runner and pass these values
# into the hardware job. Perf jobs also use Python on the host to check the evidence.
: "${FLAGCX_CI_IMAGE:?FLAGCX_CI_IMAGE must be provided by the workflow}"
: "${FLAGCX_CI_DOCKER_ARGS:?FLAGCX_CI_DOCKER_ARGS must be provided by the workflow}"
: "${FLAGCX_CI_SET_ENV:?FLAGCX_CI_SET_ENV must be provided by the workflow}"

image=$FLAGCX_CI_IMAGE
docker_args_text=$FLAGCX_CI_DOCKER_ARGS
set_env=$FLAGCX_CI_SET_ENV
container_name=${FLAGCX_CI_CONTAINER_NAME:-flagcx-${platform}-${workload//-/_}-${suite:-job}-$$}

docker_args=()
container_actions=true
while IFS= read -r argument; do
  if [[ -n "$argument" ]]; then
    docker_args+=("$argument")
  fi
done <<<"$docker_args_text"

for proxy_var in HTTP_PROXY HTTPS_PROXY NO_PROXY http_proxy https_proxy no_proxy; do
  if [[ -n "${!proxy_var:-}" ]]; then
    docker_args+=(--env "$proxy_var")
  fi
done

if [[ "$platform" == ascend && "$workload" == torch-api ]]; then
  for port_var in HCCL_HOST_SOCKET_PORT_RANGE HCCL_IF_BASE_PORT; do
    if [[ -n "${!port_var:-}" ]]; then
      docker_args+=(--env "$port_var")
    fi
  done
fi

if [[ "$workload" == torch-api && -n "${FLAGCX_EXPECT_TORCH:-}" ]]; then
  if [[ "$platform" == ascend ]]; then
    docker_args+=(--mount type=bind,src=/etc/resolv.conf,dst=/etc/resolv.conf,readonly)
  elif [[ "$platform" == hygon ]]; then
    if [[ -n "${FLAGCX_CI_SHCA_DEB:-}" ]]; then
      [[ -f "$FLAGCX_CI_SHCA_DEB" ]] || { echo "Missing Hygon SDK package: $FLAGCX_CI_SHCA_DEB" >&2; exit 1; }
      docker_args+=(--mount "type=bind,src=$FLAGCX_CI_SHCA_DEB,dst=/tmp/shca-tools.deb,readonly")
    fi
    # Match the userspace ABI to the runner's installed driver tools, when packaged.
    shca_version=$(dpkg-query -W -f='${db:Status-Abbrev} ${Version}' shca-tools 2>/dev/null) || shca_version=
    if [[ "$shca_version" == ii* ]]; then
      docker_args+=(--env "FLAGCX_CI_SHCA_VERSION=${shca_version##* }")
    fi
  fi
fi

if [[ "$workload" == perf ]]; then
  # A local Docker launch has no Actions checkout step or event metadata.
  container_actions=${GITHUB_ACTIONS:-false}
  # Resolve local YAML overrides where the path exists. Explicit JSON wins,
  # including an empty object. Do not expose host configuration paths to Docker.
  FLAGCX_CI_IGNORE_TEST=$(python3 -B "$script_dir/ignore_test.py" export "$platform")
  export FLAGCX_CI_IGNORE_TEST
  # Publish the host IP to the validation step before entering Docker.
  address=$(python3 -B "$script_dir/perf_plan.py" --runner-ip "$platform")
  read -r FLAGCX_CI_RUNNER_IP FLAGCX_CI_IP_SOURCE <<< "$address"
  export FLAGCX_CI_RUNNER_IP FLAGCX_CI_IP_SOURCE
  docker_args+=(--env FLAGCX_CI_RUNNER_IP --env FLAGCX_CI_IP_SOURCE --env RUNNER_NAME --env GITHUB_SHA
    --env FLAGCX_CI_CHECKOUT_SHA --env FLAGCX_CI_REQUESTED_REF
    --env GITHUB_RUN_ID --env GITHUB_RUN_ATTEMPT --env FLAGCX_CI_HETERO_SENDRECV_MAX_BYTES
    --env FLAGCX_CI_WORKLOAD_TIMEOUT="$workload_timeout"
    --env FLAGCX_CI_PERF_TIMEOUT="$FLAGCX_CI_PERF_TIMEOUT"
    --env FLAGCX_CI_MPI_KILL_AFTER="$FLAGCX_CI_MPI_KILL_AFTER"
    --env FLAGCX_CI_TEST_KILL_AFTER="$FLAGCX_CI_TEST_KILL_AFTER"
    --env FLAGCX_CI_PERF_MODE_BUDGET="$FLAGCX_CI_PERF_MODE_BUDGET")
fi

# These controls affect the shared UniRunner sweep inside the managed container.
if [[ "$workload" == perf-test-experimental ]]; then
  for sweep_var in FLAGCX_CI_UNIRUNNER_SLICED_AR_MAX_BYTES \
      FLAGCX_CI_CUDA_SLICED_AR_MAX_BYTES FLAGCX_CI_HYGON_SLICED_AR_MAX_BYTES \
      FLAGCX_CI_PPU_SLICED_AR_MAX_BYTES FLAGCX_CI_MUSA_SLICED_AR_MAX_BYTES \
      FLAGCX_CI_METAX_SLICED_AR_MAX_BYTES; do
    if [[ -n "${!sweep_var:-}" ]]; then
      docker_args+=(--env "$sweep_var")
    fi
  done
fi

cleanup() {
  local remaining
  if docker container rm --force "$container_name" >/dev/null 2>&1; then
    return 0
  fi
  # --rm may already have removed a completed container. A remaining container
  # must be stopped before handing its logs back to the host.
  if ! remaining=$(docker container ls --all --quiet \
      --filter "name=^/${container_name}$"); then
    echo "Cannot determine whether CI container $container_name stopped" >&2
    return 1
  fi
  if [[ -n "$remaining" ]]; then
    echo "Could not remove CI container $container_name" >&2
    return 1
  fi
}
log_owner_uid=$(id -u)
log_owner_gid=$(id -g)
workload_attempted=0
log_dir=${FLAGCX_CI_LOG_DIR:-${RUNNER_TEMP:-/tmp}/flagcx-ci-attempts}
if [[ "$workload" == perf && -z "${FLAGCX_CI_LOG_DIR:-}" ]]; then
  mkdir -p "$log_dir"
  log_dir=$(mktemp -d "$log_dir/${platform}-perf.XXXXXX")
fi
mkdir -p "$log_dir"
log_dir=$(cd "$log_dir" && pwd -P)
if [[ "$log_dir" == / || "$log_dir" == "$project_root" ||
      "$project_root" == "$log_dir/"* ]]; then
  echo "CI logs must use a dedicated directory, not the workspace or its ancestors" >&2
  exit 2
fi
if [[ "$workload" == perf ]]; then
  export FLAGCX_CI_LOG_DIR="$log_dir"
  echo "Perf results directory: $log_dir"
fi
summary_file=$(mktemp "$log_dir/summary.XXXXXX.md")
summary_path="/ci-logs/$(basename "$summary_file")"
container_command=(docker container run --rm --volume "$log_dir:/ci-logs")
if [[ "$workload" == perf ]]; then
  attempts_dir="$log_dir/$platform-perf-attempts"
  if [[ -e "$attempts_dir" || -L "$attempts_dir" ]]; then
    echo "Refusing to reuse existing perf attempts: $attempts_dir" >&2
    exit 1
  fi
  if [[ "${FLAGCX_CI_TEST_MAX_ATTEMPTS:-1}" == 2 ]]; then
    if [[ -e "$log_dir/perf/$platform" || -L "$log_dir/perf/$platform" ]]; then
      echo "Refusing to reuse existing perf evidence: $log_dir/perf/$platform" >&2
      exit 1
    fi
    # Expand the bind mount inside each attempt. Keep the shared summary
    # outside the per-attempt mounts so finish() can publish both runs.
    summary_path=/ci-summary.md
    docker_args+=(--volume "$summary_file:$summary_path")
    container_command=(--isolate-attempts "$attempts_dir" bash -c '
      exec docker container run --rm --volume "$FLAGCX_CI_LOG_DIR:/ci-logs" "$@"
    ' bash)
  fi
fi
restore_log_owner() {
  # Use the image already pulled for this workload, with no hardware runtime.
  docker run --rm --pull=never --runtime=runc --network=none --user=root \
    --volume "$log_dir:/ci-logs" \
    --volume "$script_dir/restore_ci_log_owner.sh:/restore_ci_log_owner.sh:ro" \
    --entrypoint /bin/sh "$image" \
    /restore_ci_log_owner.sh /ci-logs "$log_owner_uid" "$log_owner_gid"
}
finish() {
  local status=$? cleanup_status=0 owner_status=0
  trap - EXIT
  trap '' INT TERM
  if [[ "$platform" == ascend && "$workload" == perf ]]; then
    bash "$script_dir/ascend_rdma_host_inventory.sh" \
      >"$log_dir/ascend-rdma-host-inventory-after.log" 2>&1 || true
  fi
  cleanup || cleanup_status=$?
  if ((workload_attempted && cleanup_status == 0)); then
    restore_log_owner || owner_status=$?
    if ((owner_status != 0)); then
      echo "CI log ownership restoration failed (exit=$owner_status); workload exit=$status" >&2
    else
      echo "CI logs returned to host uid=$log_owner_uid gid=$log_owner_gid: $log_dir"
    fi
  elif ((workload_attempted)); then
    echo "CI log ownership restoration skipped: workload container may still be running" >&2
  fi
  if ((status == 0 && (cleanup_status != 0 || owner_status != 0))); then
    status=1
  fi
  if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    if ! cat "$summary_file" >> "$GITHUB_STEP_SUMMARY"; then
      echo "Failed to append CI step summary" >&2
      if ((status == 0)); then status=1; fi
    fi
  fi
  exit "$status"
}
trap finish EXIT
trap 'flagcx_ci_cancel_child 130' INT
trap 'flagcx_ci_cancel_child 143' TERM

pull_image() {
  local attempt pull_log pull_timeout status
  for attempt in 1 2 3; do
    pull_log="$log_dir/image-pull-attempt-$attempt.log"
    # A cold pull of the CUDA runtime can exceed five minutes on CI runners.
    # Keep the per-attempt limit bounded by the remaining workload budget.
    if pull_timeout=$(flagcx_ci_limit_timeout "${FLAGCX_CI_IMAGE_PULL_TIMEOUT:-15m}"); then
      :
    else
      status=$?
      printf -- '- **Image pull:** could not start attempt %s/3 (exit=%s, budget exhausted or invalid timeout)\n' \
        "$attempt" "$status" >> "$summary_file"
      return "$status"
    fi
    if flagcx_ci_run_interruptible timeout --signal=TERM --kill-after=10s "$pull_timeout" \
        docker pull "$image" >"$pull_log" 2>&1; then
      cat "$pull_log"
      printf -- '- **Image pull:** succeeded on attempt %s/3\n' "$attempt" >> "$summary_file"
      return 0
    else
      status=$?
    fi
    cat "$pull_log" >&2
    # Retry registry/network outages only; authentication, missing manifests and
    # unknown errors still fail immediately. Never substitute a cached image.
    if [[ "$attempt" == 3 ]] || grep -Eiq \
        'unauthorized|authentication required|no basic auth credentials|pull access denied|manifest unknown|invalid reference format' \
        "$pull_log" || { [[ "$status" != 124 ]] && ! grep -Eiq \
        'timeout|timed out|connection reset|connection refused|temporary failure|no such host|network is unreachable|unexpected (HTTP )?status.*50[0-9]|service unavailable|bad gateway|internal server error' \
        "$pull_log"; }; then
      printf -- '- **Image pull:** failed on attempt %s/3 (exit=%s)\n' "$attempt" "$status" >> "$summary_file"
      return "$status"
    fi
    local retry_delay=$((attempt * 5))
    if ! pull_timeout=$(flagcx_ci_limit_timeout "${FLAGCX_CI_IMAGE_PULL_TIMEOUT:-15m}"); then
      printf -- '- **Image pull:** workload budget exhausted after attempt %s/3 (exit=%s)\n' \
        "$attempt" "$status" >> "$summary_file"
      return 124
    fi
    local retry_budget
    retry_budget=$(flagcx_ci_seconds "$pull_timeout") || return $?
    if ! awk -v remaining="$retry_budget" -v delay="$retry_delay" \
        'BEGIN { exit !(remaining > delay) }'; then
      printf -- '- **Image pull:** workload budget too short to retry after attempt %s/3 (exit=%s)\n' \
        "$attempt" "$status" >> "$summary_file"
      return 124
    fi
    echo "::warning::Image pull attempt $attempt/3 failed; retrying in $retry_delay seconds. Log: $pull_log" >&2
    flagcx_ci_run_interruptible sleep "$retry_delay"
  done
}

cleanup
pull_image

# Ascend devices are host-global and cannot be safely shared by concurrent
# containers. Serialize Ascend jobs even when they come from different
# workflows or manual runs on the same self-hosted runner. Take the lock
# after pulling so the image retries above never hold it.
if [[ "$platform" == "ascend" ]]; then
  exec 9>/var/lock/flagcx-ascend-ci.lock
  lock_timeout=$(flagcx_ci_limit_timeout "$workload_timeout")
  flagcx_ci_run_interruptible flock --exclusive --wait "${lock_timeout%s}" 9
  if [[ "$workload" == "perf" ]]; then
    bash "$script_dir/ascend_rdma_host_inventory.sh" | \
      tee "$log_dir/ascend-rdma-host-inventory.log"
  fi
fi

workload_attempted=1
FLAGCX_CI_TEST_TIMEOUT="$workload_timeout" FLAGCX_CI_TEST_LABEL="$platform container" \
  flagcx_ci_run_interruptible bash "$script_dir/run_with_timeout.sh" "${container_command[@]}" \
  --name "$container_name" \
  "${docker_args[@]}" \
  --user=root \
  --volume "$project_root:/workspace-src:ro" \
  --workdir /workspace \
  --env HOME=/tmp/flagcx-ci-home \
  --env GITHUB_WORKSPACE=/workspace \
  --env GITHUB_ACTIONS="$container_actions" \
  --env CI=true \
  --env FLAGCX_CI_TEST_TIMEOUT="$FLAGCX_CI_TEST_TIMEOUT" \
  --env FLAGCX_CI_MPI_TIMEOUT="$FLAGCX_CI_MPI_TIMEOUT" \
  --env FLAGCX_CI_LOG_DIR=/ci-logs \
  --env FLAGCX_CI_WORKLOAD_DEADLINE="$FLAGCX_CI_WORKLOAD_DEADLINE" \
  --env FLAGCX_CI_TEST_MAX_ATTEMPTS=1 \
  --env FLAGCX_CI_TORCH_COVERAGE="${FLAGCX_CI_TORCH_COVERAGE:-0}" \
  --env FLAGCX_CI_TORCH_LIFECYCLE="${FLAGCX_CI_TORCH_LIFECYCLE:-0}" \
  --env FLAGCX_TORCH_BACKEND="${FLAGCX_TORCH_BACKEND:-vendor}" \
  --env FLAGCX_CI_COVERAGE_REPORT="/ci-logs/coverage-${platform}-gpu-torch.json" \
  --env FLAGCX_CI_COVERAGE="${FLAGCX_CI_COVERAGE:-0}" \
  --env FLAGCX_CI_CPP_COVERAGE_REPORT="${FLAGCX_CI_CPP_COVERAGE_REPORT:-/ci-logs/cpp-coverage}" \
  --env GITHUB_STEP_SUMMARY="$summary_path" \
  --env FLAGCX_CI_PLATFORM="$platform" \
  --env FLAGCX_TORCH_RUNTIME \
  --env FLAGCX_EXPECT_TORCH \
  --env FLAGCX_EXPECT_PROVIDERS \
  --env FLAGCX_CI_IGNORE_TEST \
  --env FLAGCX_CI_WORKLOAD="$workload" \
  --env FLAGCX_CI_SUITE="$suite" \
  --env FLAGCX_CI_SET_ENV="$set_env" \
  --entrypoint=/bin/bash \
  "$image" -lc '
    set -euo pipefail
    mkdir -p "$HOME" /workspace
    cp -a /workspace-src/. /workspace/
    if [[ "$FLAGCX_CI_WORKLOAD" == torch-api && -n "${FLAGCX_EXPECT_TORCH:-}" ]]; then
      source .github/scripts/ci/prepare_torch_runtime.sh
    fi
    git config --global --add safe.directory /workspace
    git config --global --add safe.directory /workspace/third-party/googletest
    git config --global --add safe.directory /workspace/third-party/json
    # Local checkouts and development images can carry objects compiled with
    # older headers. The test Makefiles do not track all header dependencies.
    # Clean ignored artifacts in the writable copy before compiling this ref.
    git clean -ffdX
    bash .github/scripts/ci/run_hardware_workload.sh \
      "$FLAGCX_CI_PLATFORM" "$FLAGCX_CI_WORKLOAD" \
      "$FLAGCX_CI_SET_ENV" "$FLAGCX_CI_SUITE"
  '
