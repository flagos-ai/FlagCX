# makefiles/platforms/nvidia.mk
# NVIDIA CUDA platform configuration.

DEVICE_HOME  ?= /usr/local/cuda

include $(dir $(lastword $(MAKEFILE_LIST)))nvidia_gencode.mk
DEVICE_LIB   := $(DEVICE_HOME)/lib64
DEVICE_INCLUDE := $(DEVICE_HOME)/include $(DEVICE_HOME)/include/cccl
DEVICE_LINK  := -lcudart -lcuda
DEVICE_PLATFORM := CUDA
DEVICE_COMPILER := $(DEVICE_HOME)/bin/nvcc
DEVICE_COMPILE_FLAG := -c --cudart=shared -Xcompiler -fPIC -MMD -MP -rdc=true -g $(DEVICE_COMPILER_GENCODE)
DEVICE_LINK_FLAG := --cudart=shared -Xcompiler -fPIC $(DEVICE_COMPILER_GENCODE)
DEVICE_FILE_EXTENSION := cu
ifeq ($(FLAGCX_COVERAGE), 1)
# Instrument NVCC's GCC-compiled host stubs. CUDA device instructions remain
# outside the gcov report and are listed as device-source gaps.
DEVICE_COMPILE_FLAG += -Xcompiler --coverage
endif

CCL_HOME    ?= /usr/local/nccl/build
CCL_LIB     := $(CCL_HOME)/lib
CCL_INCLUDE := $(CCL_HOME)/include
CCL_LINK    := -lnccl
ADAPTOR_FLAG := -DUSE_NVIDIA_ADAPTOR

ifeq ($(NVCC_GENCODE_MULTICAST_UNSUPPORTED), 1)
  ADAPTOR_FLAG += -DNVCC_GENCODE_MULTICAST_UNSUPPORTED
endif

# --- Device API backend selection ---
ifeq ($(DEVICE_API_BACKEND),shmem)
  DEVICE_LINK  += -L$(SHMEM_HOME)/lib -lnvshmem_device -lnvshmem_host
  # Keep this list explicit because shmem/ contains mutually exclusive
  # backends. Add future NVIDIA/NVSHMEM sources here deliberately.
  PLATFORM_EXTRA_SRCS := flagcx/adaptor/shmem/nvshmem_adaptor.cc \
                         flagcx/adaptor/device_api/nvshmem_dev_api_backend.cc
else ifeq ($(DEVICE_API_BACKEND),ccl)
  ifeq ($(wildcard $(CCL_INCLUDE)/nccl_device.h),)
    $(error DEVICE_API_BACKEND=ccl requires $(CCL_INCLUDE)/nccl_device.h and NCCL >= 2.29)
  endif
  NCCL_VERSION_OK := $(shell awk '/^ *\#define NCCL_MAJOR / {major=$$3} /^ *\#define NCCL_MINOR / {minor=$$3} END {if (major>2 || (major==2 && minor>=29)) print 1}' $(CCL_INCLUDE)/nccl.h)
  ifneq ($(NCCL_VERSION_OK),1)
    $(error DEVICE_API_BACKEND=ccl requires NCCL >= 2.29 in $(CCL_INCLUDE))
  endif
  PLATFORM_EXTRA_SRCS := flagcx/adaptor/device_api/nccl_dev_api_backend.cc
else
  PLATFORM_EXTRA_SRCS := flagcx/adaptor/device_api/default_dev_api_backend.cc
endif

# --- Kernel sources ---
PLATFORM_KERNEL_DIR  := flagcx/adaptor/kernel/nvidia
PLATFORM_KERNEL_SRCS := $(wildcard $(PLATFORM_KERNEL_DIR)/*.$(DEVICE_FILE_EXTENSION))

ifeq ($(USE_XPUNETIO), 1)
  GDA_PROVIDER_HOME ?= /usr/local
  DEVICE_INCLUDE += $(GDA_PROVIDER_HOME)/include
  DEVICE_LINK += -L$(GDA_PROVIDER_HOME)/lib -L$(GDA_PROVIDER_HOME)/lib64 -lxpu_netio
  DEVICE_COMPILE_FLAG += -std=c++17
  HOST_CXX_STANDARD += -std=c++17
  PLATFORM_EXTRA_SRCS += flagcx/adaptor/device_api/devnet/xpu_netio_gda_host.cc \
                         flagcx/adaptor/device_api/devnet/nvidia_xpu_netio_runtime.cc
endif
