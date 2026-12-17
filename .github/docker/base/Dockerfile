ARG BUILD_BASE_IMAGE_VERSION=55c5c6f-cuda-dev
ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-dev/flagcx
FROM ${BUILD_BASE_IMAGE}:${BUILD_BASE_IMAGE_VERSION} AS base
#
ARG VENDOR=USE_NVIDIA
# workdir
WORKDIR /workspace
COPY . /workspace/FlagCX
WORKDIR /workspace/FlagCX

# build
RUN make ${VENDOR}=1

FROM base AS dev
ENV PYTHONPATH=/opt/triton
RUN python3 -m pip install --no-cache-dir pytest pytest-xdist pytest-cov pytest-timeout pytest-json-report ruff pre-commit

FROM base AS test
