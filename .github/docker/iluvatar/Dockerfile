ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-iluvatar-corex5.0.1@sha256:fb0280be3f2b1c7feba3b1b933dce9e6ae85690c0b7edb615d7577c1c632777c
FROM ${BUILD_BASE_IMAGE} AS base
ENV PYTHONPATH=/opt/triton

ENV DEBIAN_FRONTEND=noninteractive
ENV MPI_HOME=/usr/local/openmpi

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      cmake \
      gdb \
      git \
      libgoogle-perftools-dev \
      libibumad-dev \
      libibverbs-dev \
      libnuma-dev \
      librdmacm-dev \
      libunwind-dev \
      nlohmann-json3-dev \
      openmpi-bin \
      libopenmpi-dev \
      pkg-config \
      python3-pip \
      ruby \
    && rm -rf /var/lib/apt/lists/*

# Pin the C++ coverage toolchain in the image. run_unit_test.sh falls back to a
# runtime pip install when gcovr is absent; that fallback needs outbound network
# from a hardware runner, so keep this version in sync with it.
RUN python3 -m pip install --no-cache-dir --break-system-packages gcovr==8.2 \
    || python3 -m pip install --no-cache-dir gcovr==8.2

RUN multiarch="$(dpkg-architecture -qDEB_HOST_MULTIARCH)"; \
    mkdir -p "$MPI_HOME/bin"; \
    for tool in mpicc mpicxx mpirun; do \
      ln -s "$(command -v "$tool.openmpi")" "$MPI_HOME/bin/$tool"; \
    done; \
    ln -s "/usr/lib/$multiarch/openmpi/include" "$MPI_HOME/include"; \
    ln -s "/usr/lib/$multiarch/openmpi/lib" "$MPI_HOME/lib"

ENV PATH=/usr/local/openmpi/bin:/usr/local/corex/bin:$PATH
ENV LD_LIBRARY_PATH=/usr/local/corex/lib:/usr/local/openmpi/lib:$LD_LIBRARY_PATH

WORKDIR /workspace
CMD ["bash", "-lc", "sleep infinity"]

FROM base AS dev
ENV PYTHONPATH=/opt/triton
RUN python3 -m pip install --no-cache-dir pytest pytest-xdist pytest-cov pytest-timeout pytest-json-report ruff pre-commit

FROM base AS test
