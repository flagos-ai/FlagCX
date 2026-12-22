#!/usr/bin/env bash

set -euo pipefail

project_root=${GITHUB_WORKSPACE:-$PWD}
cd "$project_root"

# Multiple self-hosted jobs can share this checkout and its .git/modules tree.
# Use the common Git directory so all linked worktrees sharing .git/modules
# also share this lock. The lock stays outside the worktree cleanup path.
git_common_dir=$(git -c "safe.directory=$project_root" rev-parse --git-common-dir)
if [[ "$git_common_dir" != /* ]]; then
  git_common_dir="$project_root/$git_common_dir"
fi
lock_file="$git_common_dir/flagcx-submodule-checkout.lock"
exec 9>"$lock_file"
echo "Waiting for shared submodule checkout lock: $lock_file"
flock --exclusive --wait 900 9
echo "Acquired shared submodule checkout lock"

safe_git=(git -c "safe.directory=$project_root"
  -c "safe.directory=$project_root/third-party/googletest"
  -c "safe.directory=$project_root/third-party/json")
"${safe_git[@]}" submodule sync --recursive

network_git=("${safe_git[@]}" -c http.version=HTTP/1.1
  -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=60)

recover_stale_submodule_locks() {
  local stale_lock modified now process_status
  [[ -d "$git_common_dir/modules" ]] || return 0
  while IFS= read -r -d '' stale_lock; do
    # A previous cancellation can leave lock files behind indefinitely. Only
    # recover old locks while holding our shared checkout lock; never touch
    # recent locks or locks while Git may still be using them.
    modified=$(stat -c %Y "$stale_lock") || return 1
    now=$(date +%s)
    if ((now - modified < 300)); then
      echo "Submodule lock is recent; leaving it intact: $stale_lock" >&2
      return 1
    fi
    if ! command -v pgrep >/dev/null 2>&1; then
      echo "Cannot check for active Git processes; leaving lock intact: $stale_lock" >&2
      return 1
    fi
    if pgrep -x 'git|git-.*' >/dev/null; then
      echo "Git processes are still running; leaving lock intact: $stale_lock" >&2
      return 1
    else
      process_status=$?
      if [[ "$process_status" != 1 ]]; then
        echo "Git process check failed; leaving lock intact: $stale_lock" >&2
        return 1
      fi
    fi
    echo "Recovering stale submodule lock: $stale_lock"
    rm -- "$stale_lock" || return 1
  done < <(find "$git_common_dir/modules" -type f \
    \( -name shallow.lock -o -name HEAD.lock \) -print0)
}

recover_incomplete_checkouts() {
  local entry path commit
  while IFS=$'\t' read -r -d '' entry path; do
    [[ "$entry" == "160000 "* ]] || continue
    [[ -e "$path/.git" ]] || continue
    if "${safe_git[@]}" -C "$path" rev-parse --verify HEAD >/dev/null 2>&1; then
      continue
    fi
    commit=${entry#160000 }
    commit=${commit%% *}
    echo "Recovering interrupted checkout of $path at $commit"
    timeout --signal=TERM --kill-after=10s 2m \
      "${network_git[@]}" -C "$path" fetch --depth=1 origin "$commit" || return $?
    "${safe_git[@]}" -C "$path" checkout --detach "$commit" || return $?
  done < <("${safe_git[@]}" ls-files --stage -z)
}

# A recent lock may belong to an active Git process. Fail before entering the
# retry loop so we do not repeat the same unsafe condition without waiting.
recover_stale_submodule_locks

# Apply HTTP/1.1 to the update and its child fetches, including inside job
# containers whose Git configuration is separate from the runner host.
# Explicit depth also limits the fetch of a pinned commit outside remote HEAD.
for attempt in 1 2 3; do
  echo "Checking out submodules (attempt $attempt/3, HTTP/1.1, depth=1)"
  if recover_incomplete_checkouts && \
      timeout --signal=TERM --kill-after=10s 5m \
      "${network_git[@]}" submodule update \
      --init --force --recursive --checkout --depth=1 --jobs=1; then
    "${safe_git[@]}" submodule status --recursive
    exit 0
  else
    status=$?
  fi
  if [[ "$attempt" == 3 ]]; then
    echo "Submodule checkout failed after 3 attempts (exit=$status)." >&2
    exit "$status"
  fi
  echo "Submodule checkout failed; retrying in $((attempt * 5)) seconds." >&2
  sleep "$((attempt * 5))"
done
