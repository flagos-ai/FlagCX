# Copyright (c) 2026 BAAI. All rights reserved.
# Modified by 2025 MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved
# Modified by 2025 DU. All Rights Reserved.
BUILDDIR ?= $(abspath ./build)
.DEFAULT_GOAL := all
.DELETE_ON_ERROR:

# USE_ILUVATAR_COREX is the pre-0.13 spelling of USE_ILUVATAR. It is honored
# only when it comes from the command line or the environment, so the defaults
# below cannot mask it, and it never overrides an explicit USE_ILUVATAR.
ifneq ($(origin USE_ILUVATAR_COREX), undefined)
  ifeq ($(origin USE_ILUVATAR), undefined)
    USE_ILUVATAR := $(USE_ILUVATAR_COREX)
  endif
  $(warning USE_ILUVATAR_COREX is deprecated, use USE_ILUVATAR instead)
endif

# set to 0 if not provided
USE_NVIDIA ?= 0
USE_ASCEND ?= 0
USE_ILUVATAR ?= 0
USE_CAMBRICON ?= 0
USE_GLOO ?= 0
USE_BOOTSTRAP ?= 0
USE_METAX ?= 0
USE_MUSA ?= 0
USE_KUNLUNXIN ?=0
USE_AMD ?= 0
USE_DU ?= 0
USE_TSM ?= 0
USE_MPI ?= 0
USE_UCX ?= 0
USE_IBUC ?= 0
USE_SHCA ?= 0
USE_ACCL_BAREX ?= 0
# Both peers must use the same control protocol. Set 0 for legacy v3 peers.
USE_SHARED_P2P_ENGINE ?= 1
USE_ENFLAME ?= 0
USE_SUNRISE ?= 0
USE_PPU ?= 0
# Device bitcode needs the host library's device-side Net constructors. Set
# this before the platform and object lists are evaluated below.
ifneq ($(filter device_bitcode,$(MAKECMDGOALS)),)
  ifneq ($(origin COMPILE_KERNEL),undefined)
    ifneq ($(COMPILE_KERNEL),1)
      $(error device_bitcode requires COMPILE_KERNEL=1)
    endif
  endif
  override COMPILE_KERNEL := 1
else
  COMPILE_KERNEL ?= 0
endif

# Device API backend selection
include makefiles/device_api_backend_compat.mk
SHMEM_HOME ?= /usr/local/nvshmem

# set to empty if not provided
DEVICE_HOME ?=
CCL_HOME ?=
HOST_CCL_HOME ?=
MPI_HOME ?=
UCX_HOME ?=
SHCA_HOME ?= /usr

ifeq ($(strip $(DEVICE_HOME)),)
	ifeq ($(USE_NVIDIA), 1)
		DEVICE_HOME = /usr/local/cuda
	else ifeq ($(USE_ASCEND), 1)
		DEVICE_HOME = /usr/local/Ascend/ascend-toolkit/latest
	else ifeq ($(USE_ILUVATAR), 1)
		DEVICE_HOME = /usr/local/corex
	else ifeq ($(USE_CAMBRICON), 1)
		DEVICE_HOME = $(NEUWARE_HOME)
	else ifeq ($(USE_METAX), 1)
		DEVICE_HOME = /opt/maca
	else ifeq ($(USE_MUSA), 1)
		DEVICE_HOME = /usr/local/musa
	else ifeq ($(USE_KUNLUNXIN), 1)
		DEVICE_HOME = /usr/local/xpu
	else ifeq ($(USE_DU), 1)
		DEVICE_HOME = ${HIP_PATH}
	else ifeq ($(USE_AMD), 1)
		DEVICE_HOME = /opt/rocm
	else ifeq ($(USE_TSM), 1)
		DEVICE_HOME = /usr/local/kuiper
	else ifeq ($(USE_ENFLAME), 1)
		DEVICE_HOME = /opt/tops/
	else ifeq ($(USE_SUNRISE), 1)
		DEVICE_HOME = /usr/local/tangrt
	else ifeq ($(USE_PPU), 1)
		PPU_SDK_ROOT ?= /usr/local/PPU_SDK
		DEVICE_HOME = $(PPU_SDK_ROOT)
	else
		DEVICE_HOME = /usr/local/cuda
	endif
endif

ifeq ($(strip $(CCL_HOME)),)
	ifeq ($(USE_NVIDIA), 1)
		CCL_HOME = /usr/local/nccl/build
	else ifeq ($(USE_ASCEND), 1)
		CCL_HOME = /usr/local/Ascend/ascend-toolkit/latest
	else ifeq ($(USE_ILUVATAR), 1)
		CCL_HOME = /usr/local/corex
	else ifeq ($(USE_CAMBRICON), 1)
		CCL_HOME = $(NEUWARE_HOME)
	else ifeq ($(USE_METAX), 1)
		CCL_HOME = /opt/maca
	else ifeq ($(USE_MUSA), 1)
		CCL_HOME = /usr/local/musa
	else ifeq ($(USE_KUNLUNXIN), 1)
		CCL_HOME = /usr/local/xccl
	else ifeq ($(USE_DU), 1)
		CCL_HOME = ${HIP_PATH}
	else ifeq ($(USE_AMD), 1)
		CCL_HOME = /opt/rocm
	else ifeq ($(USE_TSM), 1)
		CCL_HOME = /usr/local/kuiper
	else ifeq ($(USE_ENFLAME), 1)
		CCL_HOME = /usr
	else ifeq ($(USE_SUNRISE), 1)
		CCL_HOME = /usr/local/pccl
	else ifeq ($(USE_PPU), 1)
		PCCL_HOME ?= /usr/local/pccl
		CCL_HOME = $(PCCL_HOME)
	else
		CCL_HOME = /usr/local/nccl/build
	endif
endif

ifeq ($(strip $(HOST_CCL_HOME)),)
	ifeq ($(USE_GLOO), 1)
		HOST_CCL_HOME = /usr/local
	else ifeq ($(USE_MPI), 1)
		HOST_CCL_HOME = $(MPI_HOME)
	else
		HOST_CCL_HOME = 
	endif
endif

ifeq ($(strip $(MPI_HOME)),)
	ifeq ($(USE_MPI), 1)
		MPI_HOME = /usr/local
	endif
endif

ifeq ($(strip $(UCX_HOME)),)
	ifeq ($(USE_UCX), 1)
		UCX_HOME = /usr/local/ucx
	endif
endif

DEVICE_LIB =
DEVICE_INCLUDE =
DEVICE_LINK =
DEVICE_PLATFORM =
DEVICE_COMPILER =
DEVICE_COMPILE_FLAG =
DEVICE_LINK_FLAG =
DEVICE_FILE_EXTENSION =
CCL_LIB =
CCL_INCLUDE =
CCL_LINK =
HOST_CCL_LIB = 
HOST_CCL_INCLUDE =
HOST_CCL_LINK =
ADAPTOR_FLAG =
HOST_CCL_ADAPTOR_FLAG =
UCX_LIB =
UCX_INCLUDE =
UCX_LINK =
NET_ADAPTOR_FLAG =
SHCA_INCLUDE_FLAG =
SHCA_LINK_FLAG =
SHCA_LINK =
COMPILE_KERNEL_HOST_FLAG=
COMPILE_KERNEL_FLAG =
HOST_COMPILER ?= g++
HOST_CXX_STANDARD ?=
HOST_CXXFLAGS ?=
FLAGCX_COVERAGE ?= 0
ifeq ($(FLAGCX_COVERAGE), 1)
  HOST_CXXFLAGS += --coverage -O0
  COVERAGE_LINK_FLAG := --coverage
endif
ifeq ($(USE_NVIDIA), 1)
  include makefiles/nvidia.mk
else ifeq ($(USE_ASCEND), 1)
  include makefiles/ascend.mk
else ifeq ($(USE_ILUVATAR), 1)
  include makefiles/iluvatar.mk
else ifeq ($(USE_CAMBRICON), 1)
  include makefiles/cambricon.mk
else ifeq ($(USE_METAX), 1)
  include makefiles/metax.mk
else ifeq ($(USE_MUSA), 1)
  include makefiles/musa.mk
else ifeq ($(USE_KUNLUNXIN), 1)
  include makefiles/kunlunxin.mk
else ifeq ($(USE_DU), 1)
  include makefiles/du.mk
else ifeq ($(USE_AMD), 1)
  include makefiles/amd.mk
else ifeq ($(USE_TSM), 1)
  include makefiles/tsm.mk
else ifeq ($(USE_ENFLAME), 1)
  include makefiles/enflame.mk
else ifeq ($(USE_SUNRISE), 1)
  include makefiles/sunrise.mk
else ifeq ($(USE_PPU), 1)
  include makefiles/ppu.mk
else
  include makefiles/nvidia.mk
  USE_NVIDIA := 1
endif

override DEVICE_API_IR :=
include makefiles/device_api_backend.mk

ifeq ($(USE_GLOO), 1)
	HOST_CCL_LIB = $(HOST_CCL_HOME)/lib
	HOST_CCL_INCLUDE = $(HOST_CCL_HOME)/include
	HOST_CCL_LINK = -lgloo -libverbs
	HOST_CCL_ADAPTOR_FLAG = -DUSE_GLOO_ADAPTOR
else ifeq ($(USE_MPI), 1)
	HOST_CCL_LIB = $(MPI_HOME)/lib
	HOST_CCL_INCLUDE = $(MPI_HOME)/include
	HOST_CCL_LINK = -lmpi
	HOST_CCL_ADAPTOR_FLAG = -DUSE_MPI_ADAPTOR
else ifeq ($(USE_BOOTSTRAP), 1)
	HOST_CCL_LIB = /usr/local/lib
	HOST_CCL_INCLUDE = /usr/local/include
	HOST_CCL_LINK = 
	HOST_CCL_ADAPTOR_FLAG = -DUSE_BOOTSTRAP_ADAPTOR
else
	HOST_CCL_LIB = /usr/local/lib
	HOST_CCL_INCLUDE = /usr/local/include
	HOST_CCL_LINK = 
	HOST_CCL_ADAPTOR_FLAG = -DUSE_BOOTSTRAP_ADAPTOR
endif

# UCX network adaptor configuration
ifeq ($(USE_UCX), 1)
	UCX_LIB = $(UCX_HOME)/lib
	UCX_INCLUDE = $(UCX_HOME)/include
	UCX_LINK = -lucp -lucs -luct
	NET_ADAPTOR_FLAG = -DUSE_UCX
else
	UCX_LIB = $(UCX_HOME)/lib
	UCX_INCLUDE = $(UCX_HOME)/include
	UCX_LINK = 
	NET_ADAPTOR_FLAG = 
endif

# IBUC network adaptor configuration
ifeq ($(USE_IBUC), 1)
	NET_ADAPTOR_FLAG += -DUSE_IBUC
endif

# ScaleFabric SHCA is a compile-time ABI variant of the existing verbs
# adaptors. Its vendor verbs headers use an extended 17-bit LID layout, so all
# RDMA translation units must be compiled against those headers consistently.
ifeq ($(USE_SHCA), 1)
ifeq ($(USE_UCX), 1)
$(error USE_SHCA=1 cannot be combined with USE_UCX=1 because UCX may load a different verbs ABI)
endif
	SHCA_INCLUDE ?= $(SHCA_HOME)/include
	SHCA_LIB ?=
	SHCA_INCLUDE_FLAG = -I$(SHCA_INCLUDE)
	ifneq ($(strip $(SHCA_LIB)),)
		SHCA_LINK_FLAG = -L$(SHCA_LIB) -Wl,-rpath,$(SHCA_LIB)
	endif
	SHCA_LINK = -libverbs
	NET_ADAPTOR_FLAG += -DUSE_SHCA
endif

# ACCL (accl::barex) transport for PPU + vsolar hosts lacking peer-mem/DMA-BUF.
# Devel package installs under /usr; select at runtime with FLAGCX_P2P_TRANSPORT=accl.
ifeq ($(USE_ACCL_BAREX), 1)
	ACCL_BAREX_HOME ?= /usr
	ACCL_BAREX_INCLUDE_FLAG = -I$(ACCL_BAREX_HOME)/include
	ACCL_BAREX_LINK_FLAG = -L$(ACCL_BAREX_HOME)/lib \
		-Wl,-rpath,$(ACCL_BAREX_HOME)/lib
	ACCL_BAREX_LINK = -laccl_barex
	NET_ADAPTOR_FLAG += -DUSE_ACCL_BAREX -DCMAKE_INCLUDE=1
else
	ACCL_BAREX_INCLUDE_FLAG =
	ACCL_BAREX_LINK_FLAG =
	ACCL_BAREX_LINK =
endif

ifeq ($(COMPILE_KERNEL), 1)
	COMPILE_KERNEL_FLAG = -DCOMPILE_KERNEL
	COMPILE_KERNEL_HOST_FLAG = -DCOMPILE_KERNEL_HOST
endif

LIBDIR := $(BUILDDIR)/lib
OBJDIR := $(BUILDDIR)/obj
BUILD_INCDIR := $(BUILDDIR)/include
PREFIX ?= /usr/local
DESTDIR  ?= $(PREFIX)/lib
INC_DESTDIR ?= $(PREFIX)/include
# Source builds use the submodule; distro builds override this with /usr/include.
JSON_INCLUDE_DIR ?= $(abspath third-party/json/single_include)

# Public headers exported alongside libflagcx.so
PUBLIC_HEADERS := \
	flagcx/include/flagcx.h \
	flagcx/include/flagcx_device_api.h \
	flagcx/include/flagcx_kernel.h \
	flagcx/include/flagcx_kernel_core.h \
	flagcx/adaptor/include/device_utils.h \
	flagcx/include/flagcx_p2p.h
ifeq ($(USE_ASCEND),1)
PUBLIC_HEADERS += flagcx/include/flagcx_ascend_counter.h
endif
BUILD_PUBLIC_HEADERS := $(addprefix $(BUILD_INCDIR)/,$(notdir $(PUBLIC_HEADERS)))

INCLUDEDIR := \
	$(abspath flagcx/include) \
	$(abspath flagcx/adaptor/include) \
	$(abspath flagcx/adaptor/device_api) \
	$(abspath flagcx/adaptor/shmem) \
	$(abspath flagcx/runner/include) \
	$(abspath flagcx/core/include) \
	$(abspath flagcx/service/include) \
	$(JSON_INCLUDE_DIR)

# Append NVSHMEM include path (must come after INCLUDEDIR := assignment)
ifeq ($(DEVICE_API_BACKEND),shmem)
INCLUDEDIR += $(SHMEM_HOME)/include
ifeq ($(USE_ASCEND), 1)
# cann-shmem's headers include each other from two source roots (see
# test/make.inc); the installed tree keeps them under device/ and src/.
INCLUDEDIR += $(SHMEM_HOME)/include/device $(SHMEM_HOME)/src/device \
	$(SHMEM_HOME)/src
ifneq ($(FLAGCX_SHMEM_STRICT),1)
# The 1.6.0 pip wheel omits src/host_device, which the shipped udma .hpp
# includes through ../host_device/; the compat tree supplies that one header.
# After the vendor roots, so a source install's own copy still wins.
INCLUDEDIR += $(abspath flagcx/adaptor/shmem/shmem_compat/src/device)
endif
endif
endif

LIBSRCFILES:= \
	$(wildcard flagcx/*.cc) \
	$(wildcard flagcx/adaptor/*.cc) \
	$(wildcard flagcx/adaptor/device/*.cc) \
	$(wildcard flagcx/adaptor/ccl/*.cc) \
	$(wildcard flagcx/adaptor/net/*.cc) \
	$(wildcard flagcx/adaptor/tuner/*.cc) \
	$(wildcard flagcx/runner/*.cc) \
	$(wildcard flagcx/core/*.cc) \
	$(wildcard flagcx/service/*.cc)

# Platform .mk provides extra sources (device_api backend, shmem adaptor)
LIBSRCFILES += $(PLATFORM_EXTRA_SRCS)
LIBSRCFILES += flagcx/adaptor/device_api/devnet/dev_net.cc
ifeq ($(USE_XPUNETIO),1)
ifneq ($(USE_NVIDIA),1)
$(error USE_XPUNETIO=1 currently requires USE_NVIDIA=1)
endif
else
LIBSRCFILES += flagcx/adaptor/device_api/devnet/dev_net_none.cc
endif

# The legacy and shared implementations export the same public flagcx_p2p.h
# symbols and therefore must never be linked into one library together.
ifeq ($(USE_SHARED_P2P_ENGINE), 1)
NET_ADAPTOR_FLAG += -DUSE_SHARED_P2P_ENGINE=1
LIBSRCFILES := $(filter-out \
	flagcx/core/flagcx_p2p_drain_stub.cc \
	flagcx/core/flagcx_p2p.cc \
	flagcx/core/flagcx_p2p_accl.cc \
	flagcx/adaptor/net/ibrc_p2p_adaptor.cc,$(LIBSRCFILES))
else ifeq ($(USE_SHARED_P2P_ENGINE), 0)
LIBSRCFILES := $(filter-out \
	flagcx/core/flagcx_p2p_shared.cc,$(LIBSRCFILES))
else
$(error USE_SHARED_P2P_ENGINE must be 0 or 1)
endif

ifeq ($(COMPILE_KERNEL), 1)
DEVSRCFILES := $(PLATFORM_KERNEL_SRCS)
DEVOBJ := $(DEVSRCFILES:%.$(DEVICE_FILE_EXTENSION)=$(OBJDIR)/%.o)
endif
LIBOBJ := $(LIBSRCFILES:%.cc=$(OBJDIR)/%.o)
P2P_ENGINE_MODE_FILE := $(BUILDDIR)/.p2p-engine-mode
BUILD_CONFIG_FILE := $(BUILDDIR)/.build-config

.PHONY: p2p_engine_mode_force
p2p_engine_mode_force:

.PHONY: build_config_force
build_config_force:

# Object filenames are shared by ordinary and bitcode-enabled builds. Compare
# the current configuration before make checks object timestamps; a changed
# configuration adds a phony prerequisite to force those objects to rebuild.
build_state_quote = '$(subst ','"'"',$(1))'
ifneq ($(filter-out clean print_var,$(or $(MAKECMDGOALS),all)),)
NATIVE_TOOLCHAIN_SIGNATURE := $(shell sh tools/device_ir_build_state.sh signature \
  --tool $(call build_state_quote,host=$(HOST_COMPILER)) \
  --tool $(call build_state_quote,device=$(DEVICE_COMPILER)) \
  --sdk $(call build_state_quote,device=$(DEVICE_HOME)) \
  --sdk $(call build_state_quote,ccl=$(CCL_HOME)) \
  --sdk $(call build_state_quote,shmem=$(SHMEM_HOME)) \
  --field $(call build_state_quote,sdk_revision=$(DEVICE_IR_SDK_REVISION)))
ifeq ($(strip $(NATIVE_TOOLCHAIN_SIGNATURE)),)
$(error Failed to fingerprint the native toolchain)
endif
endif
BUILD_CONFIG_SIGNATURE = \
  TOOLCHAIN_SIGNATURE=$(NATIVE_TOOLCHAIN_SIGNATURE) \
  DEVICE_API_BACKEND=$(DEVICE_API_BACKEND) \
  SHMEM_HOME=$(SHMEM_HOME) \
  PLATFORM_EXTRA_SRCS=$(PLATFORM_EXTRA_SRCS) \
  COMPILE_KERNEL=$(COMPILE_KERNEL) \
  DEVICE_PLATFORM=$(DEVICE_PLATFORM) \
  DEVICE_BITCODE_ARCH=$(DEVICE_BITCODE_ARCH) \
  HOST_COMPILER=$(HOST_COMPILER) \
  HOST_CXX_STANDARD=$(HOST_CXX_STANDARD) \
  HOST_CXXFLAGS=$(HOST_CXXFLAGS) \
  DEVICE_COMPILER=$(DEVICE_COMPILER) \
  DEVICE_COMPILE_FLAG=$(DEVICE_COMPILE_FLAG) \
  DEVICE_LINK_FLAG=$(DEVICE_LINK_FLAG) \
  ADAPTOR_FLAG=$(ADAPTOR_FLAG) \
  HOST_CCL_ADAPTOR_FLAG=$(HOST_CCL_ADAPTOR_FLAG) \
  NET_ADAPTOR_FLAG=$(NET_ADAPTOR_FLAG) \
  INCLUDEDIR=$(INCLUDEDIR) \
  DEVICE_INCLUDE=$(DEVICE_INCLUDE) \
  CCL_INCLUDE=$(CCL_INCLUDE) \
  HOST_CCL_INCLUDE=$(HOST_CCL_INCLUDE) \
  UCX_INCLUDE=$(UCX_INCLUDE) \
  ACCL_BAREX_INCLUDE_FLAG=$(ACCL_BAREX_INCLUDE_FLAG) \
  SHCA_INCLUDE_FLAG=$(SHCA_INCLUDE_FLAG) \
  LINKER=$(LINKER) \
  LINKER_FLAGS=$(LINKER_FLAGS) \
  DEVICE_LINKER=$(DEVICE_LINKER) \
  DEVICE_NEEDS_DLINK=$(DEVICE_NEEDS_DLINK) \
  DEVICE_LIB=$(DEVICE_LIB) \
  CCL_LIB=$(CCL_LIB) \
  HOST_CCL_LIB=$(HOST_CCL_LIB) \
  UCX_LIB=$(UCX_LIB) \
  ACCL_BAREX_LINK_FLAG=$(ACCL_BAREX_LINK_FLAG) \
  DEVICE_LINK=$(DEVICE_LINK) \
  CCL_LINK=$(CCL_LINK) \
  HOST_CCL_LINK=$(HOST_CCL_LINK) \
  UCX_LINK=$(UCX_LINK) \
  ACCL_BAREX_LINK=$(ACCL_BAREX_LINK) \
  SHCA_LINK=$(SHCA_LINK) \
  SHCA_LINK_FLAG=$(SHCA_LINK_FLAG)

$(BUILD_CONFIG_FILE):
	@mkdir -p $(BUILDDIR)
	@printf '%s\n' '$(BUILD_CONFIG_SIGNATURE)' > $@

$(LIBOBJ) $(DEVOBJ): $(BUILD_CONFIG_FILE)

ifeq ($(USE_PPU), 1)
HGGC_FEATURE_HEADER := $(BUILD_INCDIR)/hggc_sdk_features.h
HGGC_SDK_PROBE_INPUTS := $(wildcard $(HGGC_INCLUDE)/hggc*.h \
    $(DEVICE_LIB)/libhggc_wrapper.so* $(DEVICE_LIB)/libhg_wrapper.so* \
    $(CCL_INCLUDE)/pccl.h $(CCL_LIB)/libpccl.so*)
$(HGGC_FEATURE_HEADER): tools/probe_hggc_sdk.py $(BUILD_CONFIG_FILE) $(HGGC_SDK_PROBE_INPUTS)
	@mkdir -p $(BUILD_INCDIR)
	@python3 $< --cxx "$(HOST_COMPILER)" \
		$(foreach dir,$(DEVICE_INCLUDE),--include "$(dir)") \
		--include "$(CCL_INCLUDE)" --library "$(DEVICE_LIB)" \
		--library "$(CCL_LIB)" --output "$@"
PPU_NATIVE_HOST_OBJECTS := $(OBJDIR)/flagcx/adaptor/device/ppu_adaptor.o \
    $(OBJDIR)/flagcx/core/flagcx_p2p_accl.o
$(PPU_NATIVE_HOST_OBJECTS): $(HGGC_FEATURE_HEADER)
INCLUDEDIR += $(BUILD_INCDIR)
endif

TARGET = libflagcx.so
all: $(LIBDIR)/$(TARGET) $(BUILD_PUBLIC_HEADERS)

# Opt-in host comparison, e.g. make -j8 USE_NVIDIA=1 p2p-host-compare.
# Build both engines with the same host optimization in separate directories.
.PHONY: p2p-host-compare
p2p-host-compare:
ifeq ($(FLAGCX_COVERAGE),1)
	$(error p2p-host-compare requires FLAGCX_COVERAGE=0)
endif
	@$(HOST_COMPILER) --version | head -n 1
	@echo $(call build_state_quote,P2P host comparison: $(HOST_COMPILER) $(HOST_CXX_STANDARD) $(strip $(HOST_CXXFLAGS) -O2))
	$(MAKE) all USE_SHARED_P2P_ENGINE=0 \
		BUILDDIR="$(BUILDDIR)/p2p-compare/legacy" \
		HOST_CXXFLAGS=$(call build_state_quote,$(strip $(HOST_CXXFLAGS) -O2))
	$(MAKE) all USE_SHARED_P2P_ENGINE=1 \
		BUILDDIR="$(BUILDDIR)/p2p-compare/shared" \
		HOST_CXXFLAGS=$(call build_state_quote,$(strip $(HOST_CXXFLAGS) -O2))

ifeq ($(USE_ILUVATAR), 1)
ILUVATAR_VMM_DIAGNOSTICS_DIR ?= $(BUILDDIR)/iluvatar-vmm-sdk
.PHONY: iluvatar-vmm-diagnostics
iluvatar-vmm-diagnostics:
	@echo "Build FLAGCX_ILUVATAR_HAS_VMM=$(ILUVATAR_VMM_HEADER_SUPPORT)"
	@bash "$(ILUVATAR_VMM_CHECK_DIR)/check_iluvatar_vmm.sh" \
	  diagnose "$(DEVICE_HOME)" "$(ILUVATAR_VMM_DIAGNOSTICS_DIR)" -- \
	  $(ILUVATAR_VMM_CHECK_COMPILER) $(CPPFLAGS) $(HOST_CXX_STANDARD) $(HOST_CXXFLAGS)
endif

# Resolve the bitcode route from the same platform configuration that sets
# ADAPTOR_FLAG for libflagcx.so. DEVICE_BITCODE_ARCH is the single public arch
# input and is translated to each bitcode Makefile's internal variable.
ifeq ($(USE_NVIDIA),1)
  DEVICE_BITCODE_DIR := nvidia
  DEVICE_BITCODE_ARCH_ARG := BITCODE_LIB_ARCH=$(DEVICE_BITCODE_ARCH)
  DEVICE_BITCODE_EXTRA_ARG := BITCODE_CXX_STD=gnu++17
else ifeq ($(USE_ILUVATAR),1)
  DEVICE_BITCODE_DIR := iluvatar
  DEVICE_BITCODE_ARCH_ARG := BITCODE_LIB_ARCH=$(DEVICE_BITCODE_ARCH)
else ifeq ($(USE_DU),1)
  DEVICE_BITCODE_DIR := du
  DEVICE_BITCODE_ARCH_ARG := BITCODE_LIB_ARCH=$(DEVICE_BITCODE_ARCH)
else ifeq ($(USE_MUSA),1)
  DEVICE_BITCODE_DIR := musa
  DEVICE_BITCODE_ARCH_ARG := MUSA_ARCH=$(DEVICE_BITCODE_ARCH)
else ifeq ($(USE_PPU),1)
  DEVICE_BITCODE_DIR := ppu
  DEVICE_BITCODE_ARCH_ARG := BITCODE_LIB_ARCH=$(DEVICE_BITCODE_ARCH)
else ifeq ($(USE_METAX),1)
  DEVICE_BITCODE_DIR := metax
  DEVICE_BITCODE_ARCH_ARG := BITCODE_LIB_ARCH=$(DEVICE_BITCODE_ARCH)
else ifeq ($(USE_ASCEND),1)
  DEVICE_BITCODE_DIR := ascend
  DEVICE_BITCODE_ARCH_ARG := ASCEND_SOC=$(DEVICE_BITCODE_ARCH)
else ifeq ($(USE_ENFLAME),1)
  DEVICE_BITCODE_DIR := enflame
  DEVICE_BITCODE_ARCH_ARG := BITCODE_LIB_ARCH=$(DEVICE_BITCODE_ARCH)
else ifeq ($(USE_KUNLUNXIN),1)
  DEVICE_BITCODE_DIR := kunlunxin
  DEVICE_BITCODE_ARCH_ARG := XPU_ARCH=$(DEVICE_BITCODE_ARCH)
endif

ifneq ($(filter device_bitcode,$(MAKECMDGOALS)),)
  ifeq ($(strip $(DEVICE_BITCODE_DIR)),)
    $(error Device bitcode is unsupported for $(DEVICE_PLATFORM))
  endif
  ifeq ($(strip $(DEVICE_BITCODE_ARCH)),)
    $(error DEVICE_BITCODE_ARCH is required)
  endif
endif

.PHONY: device_bitcode
device_bitcode: all
	$(MAKE) -C bindings/ir/$(DEVICE_BITCODE_DIR) BUILDDIR=$(abspath $(BUILDDIR)) $(DEVICE_BITCODE_ARCH_ARG) DEVICE_API_BACKEND=$(DEVICE_API_BACKEND) ADAPTOR_FLAG='$(ADAPTOR_FLAG)' DEVICE_HOME=$(DEVICE_HOME) CCL_HOME=$(CCL_HOME) SHMEM_HOME=$(SHMEM_HOME) GDA_PROVIDER_HOME=$(GDA_PROVIDER_HOME) $(if $(XTDK_HOME),XTDK_HOME='$(XTDK_HOME)') IR_NATIVE_CONFIG=$(abspath $(BUILD_CONFIG_FILE)) EMIT_LLVM_IR=1 $(DEVICE_BITCODE_EXTRA_ARG) llvm_ir

print_var:
	@echo "USE_KUNLUNXIN : $(USE_KUNLUNXIN)"
	@echo "DEVICE_API_BACKEND: $(DEVICE_API_BACKEND)"
	@echo "SHMEM_HOME: $(SHMEM_HOME)"
	@echo "PLATFORM_EXTRA_SRCS: $(PLATFORM_EXTRA_SRCS)"
	@echo "DEVICE_HOME: $(DEVICE_HOME)"
	@echo "CCL_HOME: $(CCL_HOME)"
	@echo "HOST_CCL_HOME: $(HOST_CCL_HOME)"
	@echo "MPI_HOME: $(MPI_HOME)"
	@echo "USE_NVIDIA: $(USE_NVIDIA)"
	@echo "USE_ASCEND: $(USE_ASCEND)"
	@echo "USE_ILUVATAR: $(USE_ILUVATAR)"
	@echo "USE_CAMBRICON: $(USE_CAMBRICON)"
	@echo "USE_KUNLUNXIN: $(USE_KUNLUNXIN)"
	@echo "USE_GLOO: $(USE_GLOO)"
	@echo "USE_MPI: $(USE_MPI)"
	@echo "USE_MUSA: $(USE_MUSA)"
	@echo "USE_DU: $(USE_DU)"
	@echo "USE_AMD: $(USE_AMD)"
	@echo "USE_TSM: $(USE_TSM)"
	@echo "USE_ENFLAME: $(USE_ENFLAME)"
	@echo "COMPILE_KERNEL: $(COMPILE_KERNEL)"
	@echo "DEVICE_LIB: $(DEVICE_LIB)"
	@echo "DEVICE_INCLUDE: $(DEVICE_INCLUDE)"
	@echo "CCL_LIB: $(CCL_LIB)"
	@echo "CCL_INCLUDE: $(CCL_INCLUDE)"
	@echo "HOST_CCL_LIB: $(HOST_CCL_LIB)"
	@echo "HOST_CCL_INCLUDE: $(HOST_CCL_INCLUDE)"
	@echo "ADAPTOR_FLAG: $(ADAPTOR_FLAG)"
	@echo "HOST_CCL_ADAPTOR_FLAG: $(HOST_CCL_ADAPTOR_FLAG)"
	@echo "USE_UCX: $(USE_UCX)"
	@echo "UCX_HOME: $(UCX_HOME)"
	@echo "UCX_LIB: $(UCX_LIB)"
	@echo "UCX_INCLUDE: $(UCX_INCLUDE)"
	@echo "USE_IBUC: $(USE_IBUC)"
	@echo "USE_SHCA: $(USE_SHCA)"
	@echo "USE_SHARED_P2P_ENGINE: $(USE_SHARED_P2P_ENGINE)"
	@echo "NET_ADAPTOR_FLAG: $(NET_ADAPTOR_FLAG)"
	@echo "DEVSRCFILES: $(DEVSRCFILES)"
	@echo "DEVICE_NEEDS_DLINK: $(DEVICE_NEEDS_DLINK)"

# Platforms whose device compiler has no nvcc-style separate device-link step
# (e.g. KLX/XTDK clang) set DEVICE_NEEDS_DLINK := 0 in their makefiles/*.mk;
# their .xpu objects already carry a complete device image.
DEVICE_NEEDS_DLINK ?= 1
DEVOBJS :=
ifeq ($(COMPILE_KERNEL), 1)
DEVOBJS += $(DEVOBJ)
ifeq ($(DEVICE_NEEDS_DLINK), 1)
DEVOBJS += $(OBJDIR)/kernel_dlink.o
endif
endif

HOST_LINKER   ?= $(HOST_COMPILER)
DEVICE_LINKER := $(DEVICE_COMPILER)
LINKER        := $(HOST_LINKER)
LINKER_FLAGS  :=
LIB_LINK_INPUTS = $(LIBOBJ)
ifeq ($(USE_DU),1)
  LINKER := $(DEVICE_LINKER)
  LINKER_FLAGS := $(DEVICE_LINK_FLAG)
endif
ifeq ($(USE_XPUNETIO),1)
  LINKER_FLAGS += -Wl,-rpath,$(GDA_PROVIDER_HOME)/lib -Wl,-rpath,$(GDA_PROVIDER_HOME)/lib64
endif

# Native MACA relocatable objects are finalized by mxcc. Mark ordinary C++
# objects as host input so mxcc does not try to unbundle their device code.
ifeq ($(USE_METAX)$(COMPILE_KERNEL),11)
  LINKER := $(DEVICE_LINKER)
  LINKER_FLAGS := $(DEVICE_LINK_FLAG)
  LIB_LINK_INPUTS = $(foreach obj,$(LIBOBJ),-maca-host-input $(obj))
endif

# MUSA's generated image symbol is WEAK DEFAULT. Without local binding, a
# device-enabled executable can preempt it and make this library register the
# executable's image instead of its own. Keep public FlagCX APIs exported.
MUSA_FATBIN_EXPORT_MAP :=
ifeq ($(USE_MUSA),1)
ifeq ($(COMPILE_KERNEL),1)
MUSA_FATBIN_EXPORT_MAP := makefiles/musa_fatbin.map
LINKER_FLAGS += -Wl,--version-script=$(abspath $(MUSA_FATBIN_EXPORT_MAP))
endif
endif

BUILD_CONFIG_CHANGED := $(shell printf '%s\n' '$(BUILD_CONFIG_SIGNATURE)' | cmp -s - '$(BUILD_CONFIG_FILE)' || echo 1)
ifneq ($(BUILD_CONFIG_CHANGED),)
$(BUILD_CONFIG_FILE): build_config_force
$(LIBOBJ) $(DEVOBJ): build_config_force
endif

$(LIBDIR)/$(TARGET): $(LIBOBJ) $(DEVOBJS) $(MUSA_FATBIN_EXPORT_MAP) p2p_engine_mode_force
	@mkdir -p `dirname $@`
	@mode=$$(test -f $(P2P_ENGINE_MODE_FILE) && sed -n '1p' $(P2P_ENGINE_MODE_FILE)); \
	  if [ ! -f $@ ] || [ "$$mode" != "$(USE_SHARED_P2P_ENGINE)" ] || \
	     [ -n "$(filter-out p2p_engine_mode_force,$?)" ]; then \
	    echo "Linking   $@"; \
	    $(LINKER) $(LINKER_FLAGS) $(COVERAGE_LINK_FLAG) $(LIB_LINK_INPUTS) $(DEVOBJS) -o $@ -L$(CCL_LIB) -L$(DEVICE_LIB) -L$(HOST_CCL_LIB) -L$(UCX_LIB) $(ACCL_BAREX_LINK_FLAG) $(SHCA_LINK_FLAG) -shared -fvisibility=default -Wl,--no-as-needed -Wl,-rpath,$(LIBDIR) -Wl,-rpath,$(CCL_LIB) -Wl,-rpath,$(HOST_CCL_LIB) -Wl,-rpath,$(UCX_LIB) -lpthread -lrt -ldl $(CCL_LINK) $(DEVICE_LINK) $(HOST_CCL_LINK) $(UCX_LINK) $(ACCL_BAREX_LINK) $(SHCA_LINK) -g && \
	    printf '%s\n' '$(USE_SHARED_P2P_ENGINE)' > $(P2P_ENGINE_MODE_FILE); \
	  fi

# Copy public headers from flagcx/include/ into the build output tree so they
# sit next to the shared libraries (build/include + build/lib).
$(BUILD_INCDIR)/%.h: flagcx/include/%.h
	@mkdir -p `dirname $@`
	@echo "Copying   $@"
	@cp $< $@

$(BUILD_INCDIR)/device_utils.h: flagcx/adaptor/include/device_utils.h
	@mkdir -p `dirname $@`
	@echo "Copying   $@"
	@cp $< $@

$(OBJDIR)/%.o: %.cc
	@mkdir -p `dirname $@`
	@echo "Compiling $@"
	@$(HOST_COMPILER) $(HOST_CXX_STANDARD) $(HOST_CXXFLAGS) $< -o $@ $(foreach dir,$(INCLUDEDIR),-I$(dir)) -I$(CCL_INCLUDE) $(addprefix -I,$(DEVICE_INCLUDE)) -I$(HOST_CCL_INCLUDE) -I$(UCX_INCLUDE) $(ACCL_BAREX_INCLUDE_FLAG) $(SHCA_INCLUDE_FLAG) $(ADAPTOR_FLAG) $(HOST_CCL_ADAPTOR_FLAG) $(NET_ADAPTOR_FLAG) $(COMPILE_KERNEL_HOST_FLAG) -c -fPIC -fvisibility=default -Wvla -Wno-unused-function -Wno-sign-compare -Wall -MMD -MP -g

ifeq ($(COMPILE_KERNEL), 1)
ifeq ($(DEVICE_NEEDS_DLINK), 1)
$(OBJDIR)/kernel_dlink.o: $(DEVOBJ)
	@$(DEVICE_LINKER) -dlink $^ -o $@ $(DEVICE_LINK) $(DEVICE_LINK_FLAG)
endif

ifeq ($(USE_MUSA), 1)
include makefiles/musa_kernel_rules.mk
else
$(OBJDIR)/%.o: %.$(DEVICE_FILE_EXTENSION)
	@mkdir -p `dirname $@`
	@echo "Compiling $@ ($(DEVICE_PLATFORM))"
	@$(DEVICE_COMPILER) $(DEVICE_COMPILE_FLAG) $(COMPILE_KERNEL_FLAG) $(foreach dir,$(INCLUDEDIR),-I$(dir)) -I$(CCL_INCLUDE) $(addprefix -I,$(DEVICE_INCLUDE)) -I$(HOST_CCL_INCLUDE) -I$(UCX_INCLUDE) $(SHCA_INCLUDE_FLAG) $(ADAPTOR_FLAG) $(HOST_CCL_ADAPTOR_FLAG) $(NET_ADAPTOR_FLAG) -g $< -o $@
endif
endif

ifeq ($(COMPILE_KERNEL), 1)
-include $(LIBOBJ:.o=.d) $(DEVOBJ:.o=.d)
else
-include $(LIBOBJ:.o=.d)
endif

INSTALLDIR := /usr/local/lib
install:
	@mkdir -p $(DESTDIR)
	@cp $(LIBDIR)/$(TARGET) $(DESTDIR)/$(TARGET)
	@mkdir -p $(INC_DESTDIR)
	@cp $(PUBLIC_HEADERS) $(INC_DESTDIR)/

clean:
	@rm -rf $(LIBDIR)/$(TARGET) $(DESTDIR)/$(TARGET) $(BUILD_INCDIR) $(OBJDIR)
