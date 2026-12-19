#!/usr/bin/env bash

set -euo pipefail
# Root-run tests publish XML to a volume read by the host artifact uploader.
umask 022

# The timeout wrapper invokes this branch once per attempt. Allocate the
# directory before mpirun so a retry with zero ranks cannot reuse old XML.
if [[ "${1:-}" == --launch ]]; then
  root=$2
  index=$3
  launcher=$4
  shift 4
  args=("$@")
  attempt_dir="$root/attempt-1"
  if [[ -d "$attempt_dir" ]]; then
    attempt_dir="$root/attempt-2"
  fi
  mkdir "$attempt_dir"
  exec "$launcher" "${args[@]:0:index}" bash "$0" "$attempt_dir" "${args[@]:index}"
fi

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <result-dir> <test-binary> [args...]" >&2
  exit 2
fi

result_dir=$1
shift
rank=${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-}}
if [[ -z "$rank" || ! "$rank" =~ ^[0-9]+$ ]]; then
  echo "Cannot identify MPI rank for GoogleTest XML output" >&2
  exit 1
fi
export GTEST_OUTPUT="xml:$result_dir/rank-$rank.xml"
exec "$@"
