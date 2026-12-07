#!/usr/bin/env bash

set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 <platform> <unittest|torch-api|perf|perf-test-experimental|unirunner-perf> [unit-test-suite]" >&2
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
  torch-api|perf|perf-test-experimental|unirunner-perf)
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
python3 "$project_root/.github/scripts/ci/hardware_policy.py" check "$workload" "$platform"
source "$script_dir/timeouts.sh"
default_workload_timeout=60m
if [[ "$workload" == unirunner-perf ]]; then
  default_workload_timeout=90m
fi
workload_timeout=${FLAGCX_CI_WORKLOAD_TIMEOUT:-$default_workload_timeout}
if [[ "$workload" == unittest && "${FLAGCX_CI_COVERAGE:-0}" != 1 ]]; then
  workload_timeout=${FLAGCX_CI_WORKLOAD_TIMEOUT:-45m}
fi
flagcx_ci_start_budget FLAGCX_CI_WORKLOAD_DEADLINE "$workload_timeout"

# Parse platform YAML on a standard GitHub-hosted runner and pass these values
# into the hardware job. Accelerator hosts only need Bash and Docker.
: "${FLAGCX_CI_IMAGE:?FLAGCX_CI_IMAGE must be provided by the workflow}"
: "${FLAGCX_CI_DOCKER_ARGS:?FLAGCX_CI_DOCKER_ARGS must be provided by the workflow}"
: "${FLAGCX_CI_SET_ENV:?FLAGCX_CI_SET_ENV must be provided by the workflow}"

image=$FLAGCX_CI_IMAGE
docker_args_text=$FLAGCX_CI_DOCKER_ARGS
set_env=$FLAGCX_CI_SET_ENV
container_name=${FLAGCX_CI_CONTAINER_NAME:-flagcx-${platform}-${workload//-/_}-${suite:-job}-$$}

docker_args=()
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


# The performance suite needs all eight runtime devices and, for 4+4,
# permission to isolate UTS hostnames. Existing workloads keep their settings.
if [[ "$workload" == unirunner-perf ]]; then
  : "${FLAGCX_CI_UNIRUNNER_CONFIG:?Export the platform suite configuration}"
  for suite_var in FLAGCX_CI_UNIRUNNER_CONFIG FLAGCX_CI_UNIRUNNER_PROFILE FLAGCX_CI_UNIRUNNER_TOPOLOGY FLAGCX_CI_UNIRUNNER_ORCHESTRATION; do
    if [[ -n "${!suite_var:-}" ]]; then
      docker_args+=(--env "$suite_var")
    fi
  done
  if [[ "${FLAGCX_CI_UNIRUNNER_TOPOLOGY:-both}" != intra ]]; then
    docker_args+=(--cap-add=SYS_ADMIN)
  fi
  if [[ "$platform" == mthreads ]]; then
    suite_devices=$(python3 -c 'import json,os; print(",".join(map(str,json.loads(os.environ["FLAGCX_CI_UNIRUNNER_CONFIG"])["devices"])))')
    docker_args+=(--env "MTHREADS_VISIBLE_DEVICES=$suite_devices")
  fi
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
mkdir -p "$log_dir"
log_dir=$(cd "$log_dir" && pwd -P)
if [[ "$log_dir" == / || "$log_dir" == "$project_root" ||
      "$project_root" == "$log_dir/"* ]]; then
  echo "CI logs must use a dedicated directory, not the workspace or its ancestors" >&2
  exit 2
fi
summary_file=$(mktemp "$log_dir/summary.XXXXXX.md")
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
trap 'exit 130' INT
trap 'exit 143' TERM

pull_image() {
  local attempt pull_log pull_timeout status
  for attempt in 1 2 3; do
    pull_log="$log_dir/image-pull-attempt-$attempt.log"
    pull_timeout=$(flagcx_ci_limit_timeout 5m) || return $?
    if timeout --signal=TERM --kill-after=10s "$pull_timeout" docker pull "$image" >"$pull_log" 2>&1; then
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
        "$pull_log" || ! grep -Eiq \
        'timeout|timed out|connection reset|connection refused|temporary failure|no such host|network is unreachable|unexpected (HTTP )?status.*50[0-9]|service unavailable|bad gateway|internal server error' \
        "$pull_log"; then
      printf -- '- **Image pull:** failed on attempt %s/3 (exit=%s)\n' "$attempt" "$status" >> "$summary_file"
      return "$status"
    fi
    echo "::warning::Image pull attempt $attempt/3 failed; retrying in $((attempt * 5)) seconds. Log: $pull_log" >&2
    sleep "$((attempt * 5))"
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
  flock --exclusive --wait "${lock_timeout%s}" 9
  if [[ "$workload" == "perf" ]]; then
    bash "$script_dir/ascend_rdma_host_inventory.sh" | \
      tee "$log_dir/ascend-rdma-host-inventory.log"
  fi
fi

# Performance jobs on multiple runner registrations of the same physical host
# must not measure each other. The lock also covers legacy perf workloads.
if [[ "$workload" == perf || "$workload" == perf-test-experimental || "$workload" == unirunner-perf ]]; then
  exec 8>/var/lock/flagcx-performance.lock
  lock_timeout=$(flagcx_ci_limit_timeout "$workload_timeout")
  flock --exclusive --wait "${lock_timeout%s}" 8
fi

workload_attempted=1
FLAGCX_CI_TEST_TIMEOUT="$workload_timeout" FLAGCX_CI_TEST_LABEL="$platform container" \
  bash "$script_dir/run_with_timeout.sh" docker container run --rm \
  --name "$container_name" \
  "${docker_args[@]}" \
  --user=root \
  --volume "$project_root:/workspace-src:ro" \
  --volume "$log_dir:/ci-logs" \
  --workdir /workspace \
  --env HOME=/tmp/flagcx-ci-home \
  --env GITHUB_WORKSPACE=/workspace \
  --env GITHUB_ACTIONS=true \
  --env CI=true \
  --env FLAGCX_CI_TEST_TIMEOUT="$FLAGCX_CI_TEST_TIMEOUT" \
  --env FLAGCX_CI_MPI_TIMEOUT="$FLAGCX_CI_MPI_TIMEOUT" \
  --env FLAGCX_CI_LOG_DIR=/ci-logs \
  --env FLAGCX_CI_WORKLOAD_TIMEOUT="$workload_timeout" \
  --env FLAGCX_CI_WORKLOAD_DEADLINE="$FLAGCX_CI_WORKLOAD_DEADLINE" \
  --env FLAGCX_CI_TEST_MAX_ATTEMPTS=1 \
  --env FLAGCX_CI_TORCH_COVERAGE="${FLAGCX_CI_TORCH_COVERAGE:-0}" \
  --env FLAGCX_CI_COVERAGE_REPORT="/ci-logs/coverage-${platform}-gpu-torch.json" \
  --env FLAGCX_CI_COVERAGE="${FLAGCX_CI_COVERAGE:-0}" \
  --env FLAGCX_CI_CPP_COVERAGE_REPORT="${FLAGCX_CI_CPP_COVERAGE_REPORT:-/ci-logs/cpp-coverage}" \
  --env GITHUB_STEP_SUMMARY="/ci-logs/$(basename "$summary_file")" \
  --env FLAGCX_CI_PLATFORM="$platform" \
  --env FLAGCX_CI_IGNORE_TEST \
  --env FLAGCX_CI_WORKLOAD="$workload" \
  --env FLAGCX_CI_SUITE="$suite" \
  --env FLAGCX_CI_SET_ENV="$set_env" \
  --entrypoint=/bin/bash \
  "$image" -lc '
    set -euo pipefail
    mkdir -p "$HOME" /workspace
    cp -a /workspace-src/. /workspace/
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
