ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-dev/flagcx-thead-ppu2.2.1:2.3.0-20261202-unicm-ea7ad245@sha256:ea7ad245e2e7c4f9dd2f1bfaedaec910b5a033691b0b73cbbe55255aeda2dc34
FROM ${BUILD_BASE_IMAGE} AS base
ENV PYTHONPATH=/opt/triton
ARG FLAGCX_REVISION=unknown
ARG FLAGCX_VERSION=0.0.0+ppu2.2.1
ARG BUILD_JOBS=16
LABEL org.opencontainers.image.source="https://github.com/BrianPei/FlagCX" org.opencontainers.image.revision="$FLAGCX_REVISION" org.opencontainers.image.description="FlagCX on PPU 2.2.1 / FlagOS runtime 2.3.0"
ENV DEVICE_HOME=/usr/local/PPU_SDK CCL_HOME=/usr/local/pccl MPI_HOME=/usr/local/mpi FLAGCX_ADAPTOR=ppu FLAGCX_P2P_TRANSPORT=accl FLAGCX_MEM_ENABLE=1 FLAGCX_VMM_ENABLE=0
ENV PATH=/usr/local/mpi/bin:$PATH
ENV LD_LIBRARY_PATH=/usr/local/lib:/usr/local/mpi/lib:$LD_LIBRARY_PATH
# The base already supplies compilers, CMake, OpenMPI, PyYAML and setuptools-scm.
RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config libibverbs-dev libnuma-dev \
    && rm -rf /var/lib/apt/lists/*
# Require a complete native SDK from the runtime release. Do not import and
# rewrite libraries from an older release to hide missing BAREX support.
RUN test -r /usr/include/accl/barex/barex.h \
    && test -r /usr/local/pccl/include/pccl.h \
    && ldconfig -p | grep -q libaccl_barex
RUN mkdir -p /usr/local/mpi \
    && ln -s /usr/bin /usr/local/mpi/bin \
    && ln -s /usr/lib/x86_64-linux-gnu/openmpi/include /usr/local/mpi/include \
    && ln -s /usr/lib/x86_64-linux-gnu /usr/local/mpi/lib
WORKDIR /workspace/FlagCX
COPY . .
RUN cmake -S third-party/googletest -B /tmp/flagcx-gtest -DCMAKE_INSTALL_PREFIX=/usr/local && cmake --build /tmp/flagcx-gtest --parallel "$BUILD_JOBS" && cmake --install /tmp/flagcx-gtest && rm -rf /tmp/flagcx-gtest
RUN make -j"$BUILD_JOBS" USE_PPU=1 USE_ACCL_BAREX=1 COMPILE_KERNEL=1 && make install USE_PPU=1 USE_ACCL_BAREX=1 COMPILE_KERNEL=1
# .git is deliberately excluded from the context; identify the local wheel.
RUN SETUPTOOLS_SCM_PRETEND_VERSION="$FLAGCX_VERSION" TORCH_DEVICE_BACKEND_AUTOLOAD=0 USE_PPU=1 USE_ACCL_BAREX=1 COMPILE_KERNEL=1 MAX_JOBS="$BUILD_JOBS" python3 -m pip install --no-build-isolation --no-deps --no-cache-dir . && ldconfig && python3 -c "import flagcx; import torch; print('torch', torch.__version__, 'flagcx', flagcx.__file__)"
CMD ["bash"]

FROM base AS dev
ENV PYTHONPATH=/opt/triton
RUN python3 -m pip install --no-cache-dir pytest pytest-xdist pytest-cov pytest-timeout pytest-json-report ruff pre-commit

FROM base AS test
