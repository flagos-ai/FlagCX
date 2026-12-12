ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-ascend-cann9.0.0-910c:2.3.0
FROM ${BUILD_BASE_IMAGE} AS base
ENV PYTHONPATH=/opt/triton

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ibverbs-providers \
        gdb \
        libc6-dbg \
        libibverbs-dev \
        libibverbs1 \
        libopenmpi-dev \
        openmpi-bin && \
    rm -rf /var/lib/apt/lists/*

FROM base AS dev
ENV PYTHONPATH=/opt/triton
RUN python3 -m pip install --no-cache-dir pytest pytest-xdist pytest-cov pytest-timeout pytest-json-report ruff pre-commit

FROM base AS test
CMD ["bash"]
