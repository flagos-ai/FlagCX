#!/usr/bin/env bash

# Sourced after DTK setup, in the disposable Hygon Torch matrix container.
# Prefer the SDK in the image. SHCA_HOME/SHCA_INCLUDE may point outside /usr.
export SHCA_INCLUDE=${SHCA_INCLUDE:-${SHCA_HOME:-/usr}/include}
if [[ -r /tmp/shca-tools.deb || ! -r "$SHCA_INCLUDE/infiniband/shca_17b_types.h" ]]; then
  if [[ ! -r /tmp/shca-tools.deb && -r "$HIP_PATH/include/infiniband/shca_17b_types.h" ]]; then
    export SHCA_INCLUDE="$HIP_PATH/include"
  else
    shca_package=/tmp/shca-tools.deb
    if [[ ! -r "$shca_package" ]]; then
      # Use the package from the image's configured repository when available.
      shca_download=$(mktemp -d)
      (cd "$shca_download" && apt-get -o Acquire::Retries=2 download "shca-tools${FLAGCX_CI_SHCA_VERSION:+=$FLAGCX_CI_SHCA_VERSION}") || {
        echo "Supply the runner's matching shca-tools .deb via FLAGCX_CI_HYGON_SHCA_DEB." >&2
        exit 1
      }
      shca_packages=("$shca_download"/shca-tools_*.deb)
      shca_package=${shca_packages[0]}
    fi
    [[ $(dpkg-deb -f "$shca_package" Package) == shca-tools ]]
    [[ $(dpkg-deb -f "$shca_package" Architecture) == "$(dpkg --print-architecture)" ]]
    if [[ -n "${FLAGCX_CI_SHCA_VERSION:-}" && $(dpkg-deb -f "$shca_package" Version) != "$FLAGCX_CI_SHCA_VERSION" ]]; then
      echo "SHCA SDK version differs from runner shca-tools $FLAGCX_CI_SHCA_VERSION" >&2
      exit 1
    fi
    dpkg-deb -W "$shca_package"
    # Install the matching userspace ABI together, as in docker/dockerfile.hygon.
    # Leave kernel modules and package maintainer scripts on the runner.
    shca_stage=$(mktemp -d)
    dpkg-deb -x "$shca_package" "$shca_stage"
    export SHCA_INCLUDE="$shca_stage/usr/include"
    export SHCA_LIB="$shca_stage/usr/lib/$(gcc -print-multiarch)"
    export PATH="$shca_stage/usr/bin:$PATH"
    # The vendor verbs library discovers its driver through this descriptor.
    install -D -m 644 "$shca_stage/usr/etc/libibverbs.d/shca.driver" /usr/etc/libibverbs.d/shca.driver
    [[ -r "$SHCA_LIB/libibverbs.so.1" && -r "$SHCA_LIB/libshca.so" ]]
    ln -sfn libibverbs.so.1 "$SHCA_LIB/libibverbs.so"
    ln -sfn libshca.so "$SHCA_LIB/libshca-rdmav34.so"
    ln -sfn "$SHCA_LIB/libshca.so" "/usr/lib/$(gcc -print-multiarch)/libshca-rdmav34.so"
  fi
fi

shca_probe=$(mktemp)
shca_link=()
if [[ -n "${SHCA_LIB:-}" ]]; then
  export LD_LIBRARY_PATH="$SHCA_LIB:${LD_LIBRARY_PATH:-}"
  shca_link=(-L"$SHCA_LIB")
fi
"${HOST_COMPILER:-g++}" -std=c++17 -DUSE_SHCA -I"$HIP_PATH/include" -I"$SHCA_INCLUDE" \
  -I"$project_root/flagcx/service/include" -x c++ - -o "$shca_probe" "${shca_link[@]}" -libverbs <<'CPP'
#include "ibv_compat.h"
#include <cstring>
int main() {
  ibv_ah_attr address{};
  address.dlid = u32_to_17(0x10000);
  int count = 0;
  ibv_device **devices = ibv_get_device_list(&count);
  if (!devices) return 1;
  bool found = false;
  for (int i = 0; i < count; ++i)
    found |= std::strncmp(ibv_get_device_name(devices[i]), "shca_", 5) == 0;
  ibv_free_device_list(devices);
  return found && u17_to_32(address.dlid) == 0x10000 ? 0 : 1;
}
CPP
"$shca_probe" || { echo "SHCA verbs preflight could not use the runner's SHCA device and 17-bit ABI" >&2; exit 1; }
