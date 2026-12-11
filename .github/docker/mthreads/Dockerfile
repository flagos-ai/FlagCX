ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-mthreads-musa5.2.0@sha256:1870e059f98d95465009f55db78d723cf77640b211ff1c5f1378d59b8e200c27
FROM ${BUILD_BASE_IMAGE} AS base
ENV PYTHONPATH=/opt/triton

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH=/usr/local/musa/bin:/usr/local/mpi/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/musa/lib:/usr/local/musa/lib64:/usr/local/mpi/lib:/usr/local/lib:${LD_LIBRARY_PATH}

COPY docker/vendor/mtml/usr/lib/libmtml.so /usr/lib/libmtml.so

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    git \
    gdb \
    iproute2 \
    libgtest-dev \
    libibverbs-dev \
    libnuma-dev \
    libopenmpi-dev \
    librdmacm-dev \
    libssl-dev \
    libtool \
    make \
    openmpi-bin \
    openmpi-common \
    python3 \
    python3-dev \
    python3-pip \
    python3-pytest \
    python3-yaml \
    pkg-config \
    procps \
    ruby \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir gcovr==8.2

RUN python3 -m pip install --no-cache-dir \
    --index-url https://resource.flagos.net/repository/flagos-pypi-mthreads/simple/ \
    'flagcx==0.14.1+musa5.2.0'

RUN ldconfig

WORKDIR /workspace

FROM base AS dev
ENV PYTHONPATH=/opt/triton
RUN python3 -m pip install --no-cache-dir pytest pytest-xdist pytest-cov pytest-timeout pytest-json-report ruff pre-commit

FROM base AS test
