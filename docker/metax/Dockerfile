ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-metax-maca3.10.1.11@sha256:4b4dae74dacdabf275fd3ea01b48770de30377d3f05dcb875bcfa9f0e867475a
FROM ${BUILD_BASE_IMAGE} AS base

ENV PYTHONPATH=/opt/triton

FROM base AS dev

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    git \
    gdb \
    libibverbs-dev \
    libnuma-dev \
    libopenmpi-dev \
    librdmacm-dev \
    libtool \
    make \
    openmpi-bin \
    pkg-config \
    procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

FROM base AS test

WORKDIR /workspace
