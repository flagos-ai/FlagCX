#!/usr/bin/env bash

# Locate a cann-shmem (aclshmem) install for the Ascend shmem leg (F4).
#
# Prints the usable SHMEM_HOME on stdout and exits 0, or prints the paths it
# checked to stderr and exits 1.  A candidate must carry <shmem.h> (what the
# adaptor and the test kernels compile against), libshmem (the link + rpath
# target), must compile a device translation unit, and must link an executable
# consumer: the 1.6.0 pip wheel carries shmem.h/include/device/libshmem.so yet
# cannot compile <shmem.h> as device code, so the file checks alone are not a
# usable signal, and a device compile alone cannot see the wheel's second-level
# libshmem_utils.so, which only an executable link exercises.
#
# The flagos runtime images install cann-shmem as a Python wheel: the headers
# and libshmem.so sit in site-packages/shmem, and libshmem.so is at the package
# root rather than under lib/.  Ask the image's python3 where its packages live
# instead of pinning one layout.

set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/../../.." && pwd)
# The wheel ships include/ and src/device only, but the shipped
# src/device/gm2gm/engine/shmem_device_udma.hpp includes
# "../host_device/shmemi_host_device_constant.h". The compat tree supplies that
# one header; its root goes LAST so a source install's own copy still wins.
shmem_compat_root=$repo_root/flagcx/adaptor/shmem/shmem_compat/src/device

strict=${FLAGCX_SHMEM_STRICT:-0}
if [[ "$strict" == 1 ]]; then
  # New images must prove that the selected wheel works on its own.
  shmem_compat_root=
  if [[ -z "${SHMEM_HOME:-}" ]]; then
    SHMEM_HOME=$(/flagos/bin/python3 -c 'from importlib.metadata import distribution; print(distribution("cann-shmem").locate_file("shmem"))')
  fi
  candidates=("$SHMEM_HOME")
else
  candidates=("${SHMEM_HOME:-}" /usr/local/Ascend/shmem/latest /data/shmem/install/shmem
              /flagos/lib/python3.12/site-packages/shmem)

  python_sites=$(python3 -c 'import site; print("\n".join(site.getsitepackages()))' 2>/dev/null) || python_sites=
  while IFS= read -r site_dir; do
    if [[ -n "$site_dir" ]]; then
      candidates+=("$site_dir/shmem")
    fi
  done <<<"$python_sites"

  # The venv and plain-interpreter layouts both live under the flagos runtime
  # root; cover images whose python3 is not the interpreter carrying the wheel.
  for site_dir in /opt/flagos-runtime/*/lib/python3.*/site-packages; do
    if [[ -d "$site_dir" ]]; then
      candidates+=("$site_dir/shmem")
    fi
  done
fi

# Device-compilation probe on the vendor tree the build will use. bisheng is
# resolved the way makefiles/ascend.mk resolves it, so this runs wherever the
# device build runs; with no device compiler there is nothing to prove, and the
# build itself fails later if one is really missing.
shmem_device_probe() {
  local dir=$1 bisheng= c
  if [[ -n "${DEVICE_HOME:-}" ]]; then
    for c in "$DEVICE_HOME"/aarch64-linux/bin/bisheng \
             "$DEVICE_HOME"/x86_64-linux/bin/bisheng \
             "$DEVICE_HOME"/compiler/bin/bisheng; do
      if [[ -x "$c" ]]; then bisheng=$c; break; fi
    done
  fi
  if [[ -z "$bisheng" ]]; then
    bisheng=$(command -v bisheng || true)
  fi
  if [[ -z "$bisheng" ]]; then
    echo "no bisheng found; skipping the shmem device compile probe" >&2
    if [[ "$strict" == 1 ]]; then return 1; fi
    return 0
  fi

  local probe_dir probe_rc=0
  probe_dir=$(mktemp -d) || return 1
  cat > "$probe_dir/probe.asc" <<'EOF'
#include <shmem.h>
#include "gm2gm/engine/shmem_device_mte.hpp"
#include "gm2gm/shmem_device_cc.h"
EOF
  local -a includes=(-I"$dir/include" -I"$dir/include/device"
                     -I"$dir/src/device" -I"$dir/src")
  if [[ -d "$shmem_compat_root" ]]; then
    includes+=(-I"$shmem_compat_root")
  fi
  if [[ -d "${DEVICE_HOME:-}/include" ]]; then
    includes+=(-I"$DEVICE_HOME/include")
  fi
  # Ascend C headers, same candidates makefiles/ascend.mk adds.
  for c in "${DEVICE_HOME:-}/aarch64-linux/include/ascendc" \
           "${DEVICE_HOME:-}/include/ascendc" \
           "${DEVICE_HOME:-}/compiler/include/ascendc"; do
    if [[ -d "$c" ]]; then includes+=(-I"$c"); fi
  done
  local soc=${ASCEND_SOC:-${DEVICE_BITCODE_ARCH:-Ascend910_9382}}
  "$bisheng" -x asc --npu-soc="$soc" --cce-auto-infer-kernel-type=false \
    -std=c++17 -O2 -c "${includes[@]}" "$probe_dir/probe.asc" \
    -o "$probe_dir/probe.o" || probe_rc=$?
  rm -rf "$probe_dir"
  return "$probe_rc"
}

# Check what the loader actually selected, including transitive dependencies.
# ldd prints either "soname => /path (address)" or "/path (address)".
check_shmem_dependencies() {
  local dir=$1 lib=$2 root line name path resolved kind main_seen=0 utils_seen=0
  root=$(readlink -e -- "$dir") || return 1
  while read -r line; do
    line=${line% \(*}
    name=${line%% => *}
    path=${line#* => }
    case "${name##*/}" in
      libshmem.so|libshmem.so.*) kind=main ;;
      libshmem_utils.so|libshmem_utils.so.*) kind=utils ;;
      *) continue ;;
    esac
    if [[ "$path" != /* || ! -f "$path" ]] || ! resolved=$(readlink -e -- "$path"); then
      echo "unresolved SHMEM dependency: $line" >&2
      return 1
    fi
    if [[ "$resolved" != "$root"/* ]]; then
      echo "SHMEM dependency outside $dir: $path" >&2
      return 1
    fi
    if [[ "$kind" == utils ]]; then
      utils_seen=1
    elif [[ "$resolved" -ef "$lib" ]]; then
      main_seen=1
    else
      echo "loaded $path instead of selected $lib" >&2
      return 1
    fi
  done
  if [[ "$main_seen" != 1 ]]; then
    echo "missing loaded libshmem.so under $dir" >&2
    return 1
  fi
  # The 1.6.0 wheel ships its runtime at the package root. A source
  # installation under lib/ can build the helpers into the main library.
  if [[ "$lib" == "$dir/libshmem.so" && "$utils_seen" != 1 ]]; then
    echo "missing loaded libshmem_utils.so for wheel under $dir" >&2
    return 1
  fi
}

# Executable-link probe on the same tree.  The ordinary unit suites link only
# FLAGCX_LINK (-L build/lib -lflagcx); libflagcx's DT_NEEDED libshmem.so is
# found through libflagcx's own DT_RPATH, but ld must also resolve libshmem.so's
# undefined symbols, which the wheel answers from libshmem_utils.so -- only
# reachable through the rpath/rpath-link pair FLAGCX_LINK carries.  libflagcx
# does not exist yet when detection runs, so this probe links libshmem directly
# with exactly the SHMEM flags FLAGCX_LINK contributes; the second-level
# resolution being proven is the same one the suites need.
shmem_link_probe() {
  local dir=$1 lib= sym= probe_dir rc=0
  if [[ -e "$dir/lib/libshmem.so" ]]; then
    lib=$dir/lib/libshmem.so
  else
    lib=$dir/libshmem.so
  fi
  sym=$(nm -D --defined-only "$lib" 2>/dev/null |
        awk '$2 ~ /^[TW]$/ && $3 ~ /^aclshmem/ {
               name = $3; sub(/@.*/, "", name); print name; exit }') || true
  if [[ -z "$sym" ]]; then
    echo "no host aclshmem symbol in $lib; skipping the executable-link probe" >&2
    if [[ "$strict" == 1 ]]; then return 1; fi
    return 0
  fi
  if ! command -v g++ >/dev/null || ! command -v ldd >/dev/null; then
    echo "g++/ldd missing; skipping the executable-link probe" >&2
    if [[ "$strict" == 1 ]]; then return 1; fi
    return 0
  fi
  probe_dir=$(mktemp -d) || return 1
  printf 'extern "C" void %s(void);\nint main(void) { %s(); return 0; }\n' \
    "$sym" "$sym" > "$probe_dir/probe.cc"
  g++ -o "$probe_dir/probe" "$probe_dir/probe.cc" \
    -L"$dir/lib" -L"$dir" -lshmem \
    -Wl,--no-as-needed -Wl,--disable-new-dtags \
    -Wl,-rpath-link,"$dir/lib" -Wl,-rpath-link,"$dir" \
    -Wl,-rpath,"$dir/lib:$dir" || rc=$?
  if [[ $rc -eq 0 ]]; then
    local ldd_out
    ldd_out=$(env -u LD_LIBRARY_PATH ldd "$probe_dir/probe" 2>&1) || rc=1
    if [[ -n "$ldd_out" ]] && grep -q 'not found' <<<"$ldd_out"; then
      rc=1
    fi
    if [[ "$strict" == 1 && $rc -eq 0 ]]; then
      check_shmem_dependencies "$dir" "$lib" <<<"$ldd_out" || rc=1
    fi
    if [[ $rc -ne 0 ]]; then
      grep 'not found' <<<"$ldd_out" >&2 || true
    fi
  fi
  rm -rf "$probe_dir"
  return "$rc"
}

for dir in "${candidates[@]}"; do
  [[ -n "$dir" && -d "$dir" ]] || continue
  [[ -r "$dir/include/shmem.h" ]] || continue
  # The device headers (gm2gm/...) are what the test kernels compile
  # against; a host-only tree cannot build the shmem leg.
  [[ -d "$dir/include/device" ]] || continue
  if [[ "$strict" == 1 && -f "$dir/src/device/gm2gm/engine/shmem_device_udma.hpp" &&
        ! -r "$dir/src/host_device/shmemi_host_device_constant.h" ]]; then
    echo "missing shmemi_host_device_constant.h under $dir" >&2
    continue
  fi
  if [[ -e "$dir/lib/libshmem.so" || -e "$dir/libshmem.so" ]]; then
    if ! shmem_device_probe "$dir"; then
      echo "cann-shmem candidate $dir cannot compile a device translation unit" >&2
      continue
    fi
    if ! shmem_link_probe "$dir"; then
      echo "cann-shmem candidate $dir cannot link an executable consumer" \
        "(FLAGCX_LINK rpath contract)" >&2
      continue
    fi
    if [[ -r "$dir/VERSION" ]]; then
      echo "cann-shmem VERSION: $(head -n 1 "$dir/VERSION")" >&2
    elif [[ -r "$dir/version.info" ]]; then
      grep -E '^(SHMEM Version|CANN Version)' "$dir/version.info" >&2 || true
    fi
    header=$(find "$dir" -name shmemi_host_device_constant.h -print -quit 2>/dev/null || true)
    if [[ -n "$header" ]]; then
      echo "shmemi_host_device_constant.h: $header" >&2
    elif [[ -d "$shmem_compat_root" ]]; then
      echo "shmemi_host_device_constant.h: absent under $dir; compiled through the FlagCX shmem_compat fallback" >&2
    fi
    echo "$dir"
    exit 0
  fi
done

printf 'cann-shmem not found; checked:\n' >&2
printf '  %s\n' "${candidates[@]}" >&2
exit 1
