# Build from the repository root:
#   docker build --target dev -f .github/docker/enflame/Dockerfile -t flagcx-enflame-ci:tops1.9.29 .
# Optional mirror: --build-arg UBUNTU_MIRROR=https://mirrors.ustc.edu.cn/ubuntu
# Optional Python index: --build-arg PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-enflame-tops1.9.29@sha256:f350fe88f6ca2295a242fdd67b8a7cdbfa8ede3c63a5db4ba9dbe0146464ad79
FROM ${BUILD_BASE_IMAGE} AS base
ENV PYTHONPATH=/opt/triton

ENV DEBIAN_FRONTEND=noninteractive
ARG UBUNTU_MIRROR

RUN if [ -n "$UBUNTU_MIRROR" ]; then \
      sed -i "s|http://archive.ubuntu.com/ubuntu|$UBUNTU_MIRROR|g; s|http://security.ubuntu.com/ubuntu|$UBUNTU_MIRROR|g" /etc/apt/sources.list.d/ubuntu.sources; \
    fi \
    && apt-get update && apt-get install -y --no-install-recommends \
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

RUN python3 -m pip install --no-cache-dir \
    --index-url https://resource.flagos.net/repository/flagos-pypi-enflame/simple/ \
    'flagcx==0.14.1+tops1.9.29' \
    && python3 -c "from importlib.metadata import version; assert version('flagcx') == '0.14.1+tops1.9.29'"

ENV MPI_HOME=/usr
ENV PATH=/opt/tops/bin:${PATH}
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
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN python3 -m pip install --no-cache-dir pytest pytest-xdist pytest-cov pytest-timeout pytest-json-report ruff pre-commit

FROM base AS test
CMD ["bash"]
