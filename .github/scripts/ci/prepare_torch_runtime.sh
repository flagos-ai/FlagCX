#!/usr/bin/env bash

# Sourced inside the disposable release-image container before building FlagCX.
packages=(build-essential ca-certificates cmake git iproute2
          libnuma-dev libopenmpi-dev
          nlohmann-json3-dev openmpi-bin pkg-config)
# An installed shca-tools provides Hygon's verbs ABI. Distro headers and
# providers can conflict with its package and must not displace it.
if [[ "$FLAGCX_CI_PLATFORM" != hygon || $(dpkg-query -W -f='${db:Status-Abbrev}' shca-tools 2>/dev/null) != ii* ]]; then
  packages+=(ibverbs-providers libibverbs-dev librdmacm-dev)
fi
if [[ "$FLAGCX_CI_PLATFORM" == cuda ]]; then
  case "$FLAGCX_TORCH_RUNTIME" in
    nvidia-cuda13.0.3) packages+=(cuda-toolkit-13-0) ;;
    nvidia-cuda13.3) packages+=(cuda-toolkit-13-3) ;;
    *) echo "Unknown CUDA runtime: $FLAGCX_TORCH_RUNTIME" >&2; exit 2 ;;
  esac
  nccl_version=$(dpkg-query -W -f='${Version}' libnccl2)
  packages+=("libnccl-dev=$nccl_version")
  export CCL_HOME=/usr
fi
# A fully provisioned runner image can build without contacting an apt mirror.
missing=()
for requirement in "${packages[@]}"; do
  installed=$(dpkg-query -W -f='${db:Status-Abbrev} ${Version}' "${requirement%%=*}" 2>/dev/null) || installed=
  if [[ "$installed" != ii* || ( "$requirement" == *=* && "${installed##* }" != "${requirement#*=}" ) ]]; then
    missing+=("$requirement")
  fi
done
if ((${#missing[@]})); then
  echo "Preparing $FLAGCX_CI_PLATFORM release build dependencies: ${missing[*]}"
  apt-get -o APT::Update::Error-Mode=any -o Acquire::Retries=2 update
  apt_install_options=(-y --no-install-recommends)
  if [[ "$FLAGCX_CI_PLATFORM" == hygon ]]; then apt_install_options+=(--no-remove); fi
  DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=2 install "${apt_install_options[@]}" "${missing[@]}"
fi
export MPI_HOME=/opt/flagcx-ci-mpi
mkdir -p "$MPI_HOME/bin"
# Some vendor images also ship MPICH earlier on PATH.
for tool in mpirun mpicc mpicxx mpiexec; do
  ln -sfnT "/usr/bin/$tool.openmpi" "$MPI_HOME/bin/$tool"
done
mpi_libdirs=$(/usr/bin/mpicxx.openmpi --showme:libdirs)
mpi_incdirs=$(/usr/bin/mpicxx.openmpi --showme:incdirs)
ln -sfnT "${mpi_libdirs%% *}" "$MPI_HOME/lib"
ln -sfnT "${mpi_incdirs%% *}" "$MPI_HOME/include"
if [[ "$FLAGCX_CI_PLATFORM" == mthreads ]]; then
  install -m 755 "$GITHUB_WORKSPACE/docker/vendor/mtml/usr/lib/libmtml.so" /usr/lib/libmtml.so
  ldconfig
fi
