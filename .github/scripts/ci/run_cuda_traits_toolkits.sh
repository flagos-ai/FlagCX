#!/usr/bin/env bash
set -euo pipefail

toolkits=(
  11.7.1-devel-ubuntu22.04
  11.8.0-devel-ubuntu22.04
  12.8.1-devel-ubuntu24.04
  13.2.0-devel-ubuntu24.04
)
prefix="flagcx-traits-${GITHUB_RUN_ID:?}-${GITHUB_RUN_ATTEMPT:?}"

remove_container() {
  local name=$1 remaining
  if timeout --kill-after=2s 10s docker container rm --force "$name" >/dev/null 2>&1; then
    return 0
  fi
  # --rm may already have removed it. A failed lookup is a cleanup error.
  if ! remaining=$(timeout --kill-after=2s 10s docker container ls --all --quiet \
      --filter "name=^/${name}$"); then
    echo "Could not check toolkit container $name" >&2
    return 1
  fi
  if [[ -n "$remaining" ]]; then
    echo "Could not remove toolkit container $name" >&2
    return 1
  fi
}

if [[ ${1:-} == cleanup ]]; then
  status=0
  for toolkit in "${toolkits[@]}"; do
    remove_container "$prefix-${toolkit//./-}" || status=1
  done
  exit "$status"
fi

docker_args=(--rm --init --runtime=runc --network=host)
# APT reads lowercase proxy variables, including the bypass list.
export http_proxy="${http_proxy:-${HTTP_PROXY:-}}"
export https_proxy="${https_proxy:-${HTTPS_PROXY:-}}"
export no_proxy="${no_proxy:-${NO_PROXY:-}}"
for var in HTTP_PROXY HTTPS_PROXY NO_PROXY http_proxy https_proxy no_proxy; do
  if [[ -n ${!var:-} ]]; then
    docker_args+=(--env "$var")
  fi
done

active_container=
monitor_pid=
launching_monitor=0
pending_signal=0
cancel() {
  if ((launching_monitor)); then
    pending_signal=$1
  else
    exit "$1"
  fi
}
finish() {
  local rc=$1
  trap - EXIT
  trap '' INT TERM
  if [[ -n "$monitor_pid" ]]; then
    # GNU timeout leads its own process group. Stop the client before checking
    # Docker so a pending pull cannot launch a container after cleanup.
    kill -KILL -- "-$monitor_pid" 2>/dev/null || kill -KILL "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
  fi
  if [[ -n "$active_container" ]]; then
    remove_container "$active_container" || rc=1
  fi
  exit "$rc"
}
trap 'finish "$?"' EXIT
trap 'cancel 130' INT
trap 'cancel 143' TERM

log_dir="$FLAGCX_CI_LOG_DIR/cuda-toolkits"
mkdir -p "$log_dir"
printf '### CUDA toolkit compilation\n\n| Toolkit | Result |\n| --- | --- |\n' >> "$GITHUB_STEP_SUMMARY"
status=0
for toolkit in "${toolkits[@]}"; do
  standard=c++17
  if [[ "$toolkit" == 12.8.1-* ]]; then standard=c++11; fi
  active_container="$prefix-${toolkit//./-}"
  echo "::group::CUDA $toolkit"
  # Keep tee separate so wait returns the timeout/Docker exit status.
  exec 3> >(tee "$log_dir/$toolkit.log")
  log_pid=$!
  # Waiting on a background command lets Bash handle cancellation immediately.
  launching_monitor=1
  timeout --kill-after=30s 30m docker run "${docker_args[@]}" --name "$active_container" \
    --env TRAITS_CXX_STD="$standard" -v "$GITHUB_WORKSPACE:/src:ro" "nvidia/cuda:$toolkit" \
    bash -ec 'apt-get update -qq
      DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends make python3
      make -C /src/test/kernel/nvidia device_api_public_header device_api_traits_build USE_NVIDIA=1 DEVICE_API_BACKEND=default DEVICE_HOME=/usr/local/cuda BUILDDIR="/tmp/traits-$TRAITS_CXX_STD"' \
    >&3 2>&1 3>&- &
  monitor_pid=$!
  launching_monitor=0
  if ((pending_signal)); then cancel "$pending_signal"; fi
  exec 3>&-
  rc=0
  wait "$monitor_pid" || rc=$?
  monitor_pid=
  if ! wait "$log_pid"; then
    echo "Failed to write the log for CUDA $toolkit" >&2
    if ((rc == 0)); then rc=1; fi
  fi
  echo "::endgroup::"
  if ((rc == 0)); then
    result=PASS
  else
    result="FAIL (exit $rc)"
    status=1
  fi
  echo "| $toolkit | $result |" >> "$GITHUB_STEP_SUMMARY"
  if ((rc != 0)); then
    remove_container "$active_container"
  fi
  active_container=
done
finish "$status"
