# Build from the repository root:
#   docker build -f .github/docker/enflame/Dockerfile -t flagcx-enflame-ci:tops1.9.10 .
# Keep TOPS 1.9.10 for the S60 runner (host driver 1.10.6). TOPS 4.1.6
# cannot enumerate its GCUs; do not replace the SDK with host bind mounts.
FROM harbor.baai.ac.cn/flagos-runtime/flagos-runtime-enflame-tops1.9.10:2.3.0@sha256:ab1e1df58106ab26bcf7125bf7733ccab0cb0a62227bfc7a937e8009658c17d8 AS base
ENV PYTHONPATH=/opt/triton

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    coreutils \
    git \
    libgtest-dev \
    libibverbs-dev \
    libnuma-dev \
    libpciaccess-dev \
    librdmacm-dev \
    libxml2-dev \
    nlohmann-json3-dev \
    openmpi-bin \
    libopenmpi-dev \
    pkg-config \
    procps \
    python3 \
    python3-yaml \
    ruby \
    util-linux \
    && rm -rf /var/lib/apt/lists/*

ENV MPI_HOME=/usr
ENV PATH=/opt/tops/bin:/usr/bin:${PATH}
ENV LD_LIBRARY_PATH=/opt/tops/lib:/usr/local/lib:${LD_LIBRARY_PATH}

# Validate tools and headers without requiring accelerator access during build.
# GoogleTest and JSON submodules are checked out by the CI checkout step.
RUN command -v topscc timeout ps setsid \
    && cmake --version \
    && g++ --version \
    && python3 -c "import yaml" \
    && test -x "$MPI_HOME/bin/mpirun" \
    && test -x "$MPI_HOME/bin/mpicxx" \
    && "$MPI_HOME/bin/mpicxx" --showme:version \
    && test -r /opt/tops/include/tops/tops_runtime.h \
    && test -r /usr/include/eccl.h

FROM base AS dev
ENV PYTHONPATH=/opt/triton
RUN python3 -m pip install --no-cache-dir pytest pytest-xdist pytest-cov pytest-timeout pytest-json-report ruff pre-commit

FROM base AS test
CMD ["bash"]
