# Native T-Head PPU SDK/PCCL configuration for flat and targets directory layouts.
PPU_SDK_ROOT ?= /usr/local/PPU_SDK
DEVICE_HOME ?= $(PPU_SDK_ROOT)
HGGC_INCLUDE ?= $(if $(wildcard $(DEVICE_HOME)/targets/x86_64-linux/include/hggc.h),$(DEVICE_HOME)/targets/x86_64-linux/include,$(DEVICE_HOME)/include)
HGGC_LIB ?= $(if $(wildcard $(DEVICE_HOME)/targets/x86_64-linux/lib/libhggc_wrapper.so),$(DEVICE_HOME)/targets/x86_64-linux/lib,$(DEVICE_HOME)/lib)
DEVICE_LIB := $(HGGC_LIB)
DEVICE_INCLUDE := $(HGGC_INCLUDE) $(HGGC_INCLUDE)/cccl
DEVICE_LINK := -lhggc_wrapper -lhg_wrapper
DEVICE_PLATFORM := PPU
HGGC_BIN ?= $(DEVICE_HOME)/bin/hgcc
DEVICE_COMPILER := $(HGGC_BIN)
DEVICE_COMPILE_FLAG := -x hg -std=c++17 -c -Xcompiler -fPIC -MMD -MP -rdc=true -g
DEVICE_LINK_FLAG := -Xcompiler -fPIC
# Leave ordinary builds on the SDK default unless architectures are specified.
# DEVICE_BITCODE_ARCH takes precedence over the comma-separated list.
PPU_HGCC_ARCH ?=
ppu_comma := ,
PPU_HGCC_ARCH_LIST := $(subst $(ppu_comma), ,$(PPU_HGCC_ARCH))
ifneq ($(strip $(DEVICE_BITCODE_ARCH)),)
DEVICE_COMPILER_GENCODE := -arch=$(DEVICE_BITCODE_ARCH)
else
DEVICE_COMPILER_GENCODE := $(foreach arch,$(PPU_HGCC_ARCH_LIST),-arch=$(arch))
endif
DEVICE_COMPILE_FLAG += $(DEVICE_COMPILER_GENCODE)
DEVICE_LINK_FLAG += $(DEVICE_COMPILER_GENCODE)
DEVICE_FILE_EXTENSION := cu
ifeq ($(FLAGCX_COVERAGE), 1)
DEVICE_COMPILE_FLAG += -Xcompiler --coverage
endif

PCCL_HOME ?= /usr/local/pccl
CCL_HOME ?= $(PCCL_HOME)
CCL_LIB := $(CCL_HOME)/lib
CCL_INCLUDE := $(CCL_HOME)/include
# PCCL is opened locally by the adaptor. A DT_NEEDED dependency would expose
# its private U2MM pointer symbols to BAREX's function relocations.
CCL_LINK :=
ADAPTOR_FLAG := -DUSE_PPU_ADAPTOR
PPU_VENDOR_DEVICE_API ?= 0
ifeq ($(PPU_VENDOR_DEVICE_API),1)
ifeq ($(wildcard $(CCL_INCLUDE)/pccl_device.h),)
$(error PPU_VENDOR_DEVICE_API=1 requires $(CCL_INCLUDE)/pccl_device.h)
endif
ADAPTOR_FLAG += -DFLAGCX_COMM_TRAITS_CCL
PLATFORM_EXTRA_SRCS := flagcx/adaptor/device_api/ppu_pccl_dev_api_backend.cc
else ifeq ($(PPU_VENDOR_DEVICE_API),0)
ADAPTOR_FLAG += -DFLAGCX_COMM_TRAITS_DEFAULT
PLATFORM_EXTRA_SRCS := flagcx/adaptor/device_api/default_dev_api_backend.cc
else
$(error PPU_VENDOR_DEVICE_API must be 0 or 1)
endif

PLATFORM_KERNEL_DIR := flagcx/adaptor/kernel/ppu
PLATFORM_KERNEL_SRCS := $(PLATFORM_KERNEL_DIR)/device_api_host_helpers.cu \
                        $(PLATFORM_KERNEL_DIR)/flagcx_reduce_kernel_device.cu
