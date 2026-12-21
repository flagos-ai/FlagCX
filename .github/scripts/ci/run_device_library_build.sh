#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <set-env-script>" >&2
  exit 2
fi

project_root=${GITHUB_WORKSPACE:-$(git rev-parse --show-toplevel)}
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/timeouts.sh"
# Platform preparation hooks check hardware/MPI/RDMA for runtime tests. A
# library build only needs the compiler and SDK selected by the Makefile.
source "$1"
if ! declare -F flagcx_ci_configure_device_library_build >/dev/null; then
  echo "No device library build configuration in $1" >&2
  exit 2
fi
flagcx_ci_configure_device_library_build
if [[ -z "${FLAGCX_CI_DEVICE_LIBRARY_SOURCES[*]:-}" ]]; then
  echo "The device library build must name its required device sources" >&2
  exit 1
fi

# Fresh objects prove this job compiled device sources, even if another suite
# or a previous checkout left a usable library in the ordinary build directory.
mkdir -p "$project_root/build"
build_dir=$(mktemp -d "$project_root/build/device-library.XXXXXX")
args=("${FLAGCX_CI_PROJECT_MAKE_ARGS[@]}" "BUILDDIR=$build_dir")
configuration=$(flagcx_ci_run build make -s -C "$project_root" print_var "${args[@]}")
printf '%s\n' "$configuration"
device_sources=
kernel_enabled=0
while IFS= read -r line; do
  case "$line" in
    'COMPILE_KERNEL: 1') kernel_enabled=1 ;;
    'DEVSRCFILES: '*) device_sources=${line#DEVSRCFILES: } ;;
  esac
done <<< "$configuration"
if [[ "$kernel_enabled" != 1 || -z "${device_sources//[[:space:]]/}" ]]; then
  echo "The device library build requires COMPILE_KERNEL=1 and nonempty DEVSRCFILES" >&2
  exit 1
fi
read -r -a selected_sources <<< "$device_sources"
for required_source in "${FLAGCX_CI_DEVICE_LIBRARY_SOURCES[@]}"; do
  selected=0
  for source_file in "${selected_sources[@]}"; do
    if [[ "$source_file" == "$required_source" ]]; then
      selected=1
      break
    fi
  done
  if [[ "$selected" != 1 ]]; then
    echo "Required device source is not selected: $required_source" >&2
    exit 1
  fi
done

flagcx_ci_run build make -C "$project_root" --jobs="$(nproc)" all "${args[@]}"
for source_file in "${selected_sources[@]}"; do
  device_object="$build_dir/obj/${source_file%.*}.o"
  if [[ ! -s "$device_object" ]]; then
    echo "Missing compiled device object: $device_object" >&2
    exit 1
  fi
done
if [[ ! -s "$build_dir/lib/libflagcx.so" ]]; then
  echo "Missing linked device-enabled library: $build_dir/lib/libflagcx.so" >&2
  exit 1
fi
echo "Device library build passed: $build_dir/lib/libflagcx.so"
