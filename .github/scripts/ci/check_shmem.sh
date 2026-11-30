#!/usr/bin/env bash

# Locate a cann-shmem (aclshmem) install for the Ascend shmem leg (F4).
#
# Prints the usable SHMEM_HOME on stdout and exits 0, or prints the paths it
# checked to stderr and exits 1.  A candidate must carry <shmem.h> (what the
# adaptor and the test kernels compile against) and libshmem (the link + rpath
# target).  The version file, when present, goes to stderr so a CI log pins
# what actually ran without polluting the stdout contract.
#
# The flagos runtime images install cann-shmem as a Python wheel: the headers
# and libshmem.so sit in site-packages/shmem, and libshmem.so is at the package
# root rather than under lib/.  Ask the image's python3 where its packages live
# instead of pinning one layout.

set -euo pipefail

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

for dir in "${candidates[@]}"; do
  [[ -n "$dir" && -d "$dir" ]] || continue
  [[ -r "$dir/include/shmem.h" ]] || continue
  # The device headers (gm2gm/...) are what the test kernels compile
  # against; a host-only tree cannot build the shmem leg.
  [[ -d "$dir/include/device" ]] || continue
  if [[ -e "$dir/lib/libshmem.so" || -e "$dir/libshmem.so" ]]; then
    if [[ -r "$dir/VERSION" ]]; then
      echo "cann-shmem VERSION: $(head -n 1 "$dir/VERSION")" >&2
    elif [[ -r "$dir/version.info" ]]; then
      grep -E '^(SHMEM Version|CANN Version)' "$dir/version.info" >&2 || true
    fi
    echo "$dir"
    exit 0
  fi
done

printf 'cann-shmem not found; checked:\n' >&2
printf '  %s\n' "${candidates[@]}" >&2
exit 1
