# Shared test configuration — included by all test Makefiles.
# Provides common paths, compiler flags, GoogleTest, FlagCX library,
# MPI, and fixture include settings.

# Resolve relative to this shared file immediately. A recursive ?= expression
# would use the last included generated .d file on a later incremental build.
ifeq ($(origin PROJECT_ROOT),undefined)
PROJECT_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
endif

# Build directories
BUILDDIR ?= $(abspath ./build)
BINDIR   := $(BUILDDIR)/bin
OBJDIR   := $(BUILDDIR)/obj

# Compiler
CXX      := g++
CXXFLAGS := -std=c++17 -Wall -Wvla -Wno-unused-function -Wno-sign-compare -g
CXXFLAGS += -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX

# FlagCX includes (mirrors main Makefile)
FLAGCX_INCLUDES := \
    -I$(PROJECT_ROOT)/flagcx/include \
    -I$(PROJECT_ROOT)/flagcx/adaptor/include \
    -I$(PROJECT_ROOT)/flagcx/adaptor/device_api \
    -I$(PROJECT_ROOT)/flagcx/core/include \
    -I$(PROJECT_ROOT)/flagcx/runner/include \
    -I$(PROJECT_ROOT)/flagcx/service/include \
    -I$(PROJECT_ROOT)/third-party/json/single_include

# FlagCX library
FLAGCX_LIB  := $(PROJECT_ROOT)/build/lib
FLAGCX_LINK := -L$(FLAGCX_LIB) -Wl,--no-as-needed -Wl,-rpath,$(FLAGCX_LIB) -lflagcx

# GoogleTest. Prefer the vendored copy when its static lib is actually built
# (submodule checked out AND compiled), fall back to distro packages in the
# Docker image when only the headers (or nothing) are present.
GTEST_DIR ?= $(PROJECT_ROOT)/third-party/googletest
ifneq ($(wildcard $(GTEST_DIR)/build/lib/libgtest.a),)
GTEST_INCLUDE := -I$(GTEST_DIR)/googletest/include
GTEST_LIB     := $(GTEST_DIR)/build/lib
GTEST_SRC_ROOT := $(GTEST_DIR)/googletest
else ifneq ($(wildcard $(GTEST_DIR)/build/lib64/libgtest.a),)
GTEST_INCLUDE := -I$(GTEST_DIR)/googletest/include
GTEST_LIB     := $(GTEST_DIR)/build/lib64
GTEST_SRC_ROOT := $(GTEST_DIR)/googletest
else
GTEST_DIR     := /usr/src/googletest
GTEST_INCLUDE := -I$(GTEST_DIR)/googletest/include
GTEST_LIB     := /usr/lib/x86_64-linux-gnu
GTEST_SRC_ROOT := $(GTEST_DIR)/googletest
endif
GTEST_BASE_LINK := -L$(GTEST_LIB) -lgtest -lpthread
GTEST_LINK      := $(GTEST_BASE_LINK) -lgtest_main

# Shared test fixtures
FIXTURE_INCLUDE := -I$(PROJECT_ROOT)/test/fixtures

# Shared unittest base fixtures (flagcx_test.hpp, etc.)
UNITTEST_INCLUDE := -I$(PROJECT_ROOT)/test/unittest/include -I$(PROJECT_ROOT)/test/include

# MPI (used by _mpi_tests targets)
MPI_HOME ?= /usr/local/mpi
ifeq ($(wildcard $(MPI_HOME)/include/mpi.h),)
  ifneq ($(wildcard /usr/include/x86_64-linux-gnu/mpi/mpi.h),)
    MPI_HOME := /usr
    MPI_INCLUDE := -I/usr/include/x86_64-linux-gnu/mpi
    MPI_LINK := -L/usr/lib/x86_64-linux-gnu/openmpi/lib -lmpi
  else ifneq ($(wildcard /usr/include/aarch64-linux-gnu/mpi/mpi.h),)
    MPI_HOME := /usr
    MPI_INCLUDE := -I/usr/include/aarch64-linux-gnu/mpi
    MPI_LINK := -L/usr/lib/aarch64-linux-gnu/openmpi/lib -lmpi
  else
    MPI_INCLUDE := -I$(MPI_HOME)/include
    MPI_LINK := -L$(MPI_HOME)/lib -lmpi
  endif
else
  MPI_INCLUDE := -I$(MPI_HOME)/include
  MPI_LINK := -L$(MPI_HOME)/lib -lmpi
endif

# Perf test common infrastructure
PERF_INCLUDE := -I$(PROJECT_ROOT)/test/include

# Vendor flags (pass through from environment)
USE_NVIDIA         ?= 0
USE_ASCEND         ?= 0
USE_ILUVATAR ?= 0
USE_CAMBRICON      ?= 0
USE_METAX          ?= 0
USE_MUSA           ?= 0
USE_KUNLUNXIN      ?= 0
USE_DU             ?= 0
USE_SHCA           ?= 0
USE_IBUC           ?= 0
USE_ACCL_BAREX     ?= 0
USE_SHARED_P2P_ENGINE ?= 1
ifneq ($(USE_SHARED_P2P_ENGINE),1)
ifneq ($(USE_SHARED_P2P_ENGINE),0)
$(error USE_SHARED_P2P_ENGINE must be 0 or 1)
endif
endif
USE_AMD            ?= 0
USE_ENFLAME        ?= 0
USE_PPU            ?= 0

# ---------------------------------------------------------------------------
# Device platform resolution — include platform .mk from library build.
# ---------------------------------------------------------------------------
include $(PROJECT_ROOT)/makefiles/device_api_backend_compat.mk
SHMEM_HOME ?= /usr/local/nvshmem

ifeq ($(USE_NVIDIA), 1)
  include $(PROJECT_ROOT)/makefiles/nvidia.mk
else ifeq ($(USE_ILUVATAR), 1)
  include $(PROJECT_ROOT)/makefiles/iluvatar.mk
else ifeq ($(USE_KUNLUNXIN), 1)
  include $(PROJECT_ROOT)/makefiles/kunlunxin.mk
else ifeq ($(USE_DU), 1)
  include $(PROJECT_ROOT)/makefiles/du.mk
else ifeq ($(USE_ASCEND), 1)
  include $(PROJECT_ROOT)/makefiles/ascend.mk
else ifeq ($(USE_ENFLAME), 1)
  include $(PROJECT_ROOT)/makefiles/enflame.mk
else ifeq ($(USE_METAX), 1)
  include $(PROJECT_ROOT)/makefiles/metax.mk
else ifeq ($(USE_MUSA), 1)
  include $(PROJECT_ROOT)/makefiles/musa.mk
else ifeq ($(USE_PPU), 1)
  include $(PROJECT_ROOT)/makefiles/ppu.mk
else ifeq ($(USE_AMD), 1)
  include $(PROJECT_ROOT)/makefiles/amd.mk
else
  ifneq ($(MAKECMDGOALS),clean)
    $(error No platform selected. Set one of USE_NVIDIA=1, USE_DU=1, USE_ASCEND=1, USE_METAX=1, USE_ENFLAME=1, etc.)
  endif
endif

override DEVICE_API_IR :=
include $(PROJECT_ROOT)/makefiles/device_api_backend.mk

ifeq ($(USE_SHCA), 1)
SHCA_HOME ?= /usr
SHCA_INCLUDE ?= $(SHCA_HOME)/include
CXXFLAGS += -DUSE_SHCA
FLAGCX_INCLUDES += -I$(SHCA_INCLUDE)
endif

ifeq ($(USE_IBUC), 1)
CXXFLAGS += -DUSE_IBUC
endif

ifeq ($(USE_ACCL_BAREX), 1)
CXXFLAGS += -DUSE_ACCL_BAREX
endif

ifeq ($(USE_SHARED_P2P_ENGINE), 1)
CXXFLAGS += -DUSE_SHARED_P2P_ENGINE
endif

# Test-specific overrides (format for compiler flags)
DEVICE_INCLUDE := $(addprefix -I,$(DEVICE_INCLUDE))
CCL_INCLUDE    := -I$(CCL_INCLUDE)
DEVICE_LINK    := -L$(DEVICE_LIB) -L$(DEVICE_HOME)/lib64/stubs $(DEVICE_LINK)

# Keep host tests backend-aware even when they do not include a device SDK.
TEST_DEFAULT_NO_NET_DEFINE :=
ifeq ($(DEVICE_API_BACKEND),default)
  ifneq ($(filter ASCEND KUNLUNXIN ENFLAME,$(DEVICE_API_PLATFORM)),)
    TEST_DEFAULT_NO_NET_DEFINE := -DFLAGCX_TEST_DEFAULT_NO_NET
  endif
endif

# Command-line definitions supplement the validated platform flags. Accept
# redundant selections once, but reject conflicting -D and -U (also split).
override test_selection_flags := -DUSE_%_ADAPTOR -DFLAGCX_COMM_TRAITS_% \
    -DFLAGCX_USE_XPU_NETIO -DFLAGCX_ENFLAME_DEVICE_API \
    -DFLAGCX_FORCE_DEFAULT_PATH -DFLAGCX_TEST_ALLOCATOR_SHMEM
override test_define_name = $(firstword $(subst =, ,$(patsubst -U%,-D%,$(1))))
# Ordinary assignments discard inherited values but preserve command-line
# options and explicit environment overrides (make -e) for validation.
ADAPTOR_DEFINE :=
HOST_ADAPTOR_DEFINE :=
override test_define_args = $(subst -U ,-U,$(subst -D ,-D,$(strip $($(1)))))
# $(1) is the caller's variable name and $(2) the required compiler flags.
override test_merge_defines = $(strip $(2) $(foreach opt,$(call test_define_args,$(1)),\
    $(if $(filter $(test_selection_flags),$(call test_define_name,$(opt))),\
        $(if $(filter $(2) $(addsuffix =1,$(2)),$(opt)),,\
            $(error $(1) cannot override $(DEVICE_API_PLATFORM)/$(DEVICE_API_BACKEND) with $(opt))),\
        $(opt))))
override ADAPTOR_DEFINE := $(call test_merge_defines,ADAPTOR_DEFINE,$(ADAPTOR_FLAG))
# Host-only test translation units must not select SHMEM CommTraits.  In
# particular, a normal g++ compilation cannot consume the XPU implementation;
# the platform device compiler selects those traits for the kernel object.
override HOST_ADAPTOR_DEFINE := $(call test_merge_defines,HOST_ADAPTOR_DEFINE,\
    $(filter-out -DFLAGCX_COMM_TRAITS_SHMEM,$(ADAPTOR_DEFINE)))
ifeq ($(USE_ILUVATAR), 1)
# Define USE_ILUVATAR_ADAPTOR for every host translation unit and expose the
# CoreX headers, so host tests see the same adaptor layout and control-word
# widths as the library. Other platforms pass HOST_ADAPTOR_DEFINE per target.
CXXFLAGS += $(HOST_ADAPTOR_DEFINE) -I$(DEVICE_HOME)/include
endif
ifeq ($(USE_ENFLAME), 1)
# Define USE_ENFLAME_ADAPTOR for every host translation unit so host tests
# see the same adaptor layout and dual-buffer kernel signatures as the library.
# Also expose the TOPS headers so device_utils.h can find tops/tops_runtime.h.
CXXFLAGS += $(HOST_ADAPTOR_DEFINE) -I$(DEVICE_HOME)/include
endif
# PLATFORM_IR_DIR is derived from KERNEL_PLATFORM further down, once
# DEVICE_PLATFORM is known to be non-empty. Do not define it twice.

# SHMEM include path and host-test allocator selection. Device CommTraits are
# selected separately by each platform's ADAPTOR_DEFINE/device compiler flags;
# host launchers use HOST_ADAPTOR_DEFINE.
# This keeps generic g++ test translation units backend-neutral.
ifeq ($(DEVICE_API_BACKEND),shmem)
SHMEM_INCLUDE := -I$(SHMEM_HOME)/include
ifeq ($(USE_ASCEND),1)
# cann-shmem's device headers live one level down and include each other as
# "gm2gm/engine/..." (rooted at src/device) and "host_device/..." (rooted at
# src), so both source roots go on the search path on the installed tree.
SHMEM_INCLUDE += -I$(SHMEM_HOME)/include/device \
	-I$(SHMEM_HOME)/src/device -I$(SHMEM_HOME)/src
ifneq ($(FLAGCX_SHMEM_STRICT),1)
# Wheel fallback for the host-device constants, after the vendor roots (see
# flagcx/adaptor/shmem/shmem_compat). Source installs keep their own copy.
SHMEM_INCLUDE += -I$(PROJECT_ROOT)/flagcx/adaptor/shmem/shmem_compat/src/device
endif
endif
CXXFLAGS += -DFLAGCX_TEST_ALLOCATOR_SHMEM
else
SHMEM_INCLUDE :=
endif

# Test kernel build directory (platform-specific device code)
KERNEL_DIR := $(PROJECT_ROOT)/test/kernel
KERNEL_INCLUDE := -I$(KERNEL_DIR)/include

# Host-only tests do not need a device platform, matching the main build, which
# uses DEVICE_PLATFORM only with COMPILE_KERNEL=1. The paths are still derived
# whenever the platform declares one: some host suites build a standalone test
# kernel without COMPILE_KERNEL (rma's GDR visibility consumer, NVSHMEM tests).
ifneq ($(strip $(DEVICE_PLATFORM)),)
  KERNEL_PLATFORM := $(shell echo $(DEVICE_PLATFORM) | tr 'A-Z' 'a-z')
  ifeq ($(KERNEL_PLATFORM), cuda)
    KERNEL_PLATFORM := nvidia
  endif
  ifeq ($(KERNEL_PLATFORM),maca)
    PLATFORM_IR_DIR := $(PROJECT_ROOT)/bindings/ir/metax
  else
    PLATFORM_IR_DIR := $(PROJECT_ROOT)/bindings/ir/$(KERNEL_PLATFORM)
  endif
  KERNEL_OBJ_DIR := $(KERNEL_DIR)/$(KERNEL_PLATFORM)/build/obj
endif

# Kernel and Device API tests (COMPILE_KERNEL=1) need the platform's device
# compiler and test kernels; fail clearly where the platform provides neither.
ifeq ($(COMPILE_KERNEL), 1)
ifeq ($(filter clean help info,$(MAKECMDGOALS)),)
  ifeq ($(strip $(DEVICE_PLATFORM)),)
    $(error COMPILE_KERNEL=1: the selected makefiles/<platform>.mk sets no DEVICE_PLATFORM, so kernel and Device API tests are not supported on this platform)
  endif
  ifeq ($(strip $(DEVICE_COMPILER)),)
    $(error COMPILE_KERNEL=1: DEVICE_PLATFORM=$(DEVICE_PLATFORM) has no DEVICE_COMPILER in its makefiles/<platform>.mk)
  endif
  ifeq ($(wildcard $(KERNEL_DIR)/$(KERNEL_PLATFORM)/Makefile),)
    $(error COMPILE_KERNEL=1: no test kernels for DEVICE_PLATFORM=$(DEVICE_PLATFORM) (missing test/kernel/$(KERNEL_PLATFORM)))
  endif
endif
endif

# Compare each output with the arguments of its last successful build.
# A shared stamp can hide a partial build or two switches in the same second.
test_config_quote = '$(subst ','"'"',$(1))'
test_config_changed = $(strip $(shell for out in $(1); do \
    { test -f "$$out" && test -f "$$out.config" && \
      IFS= read -r saved < "$$out.config" && test "$$saved" = $(call test_config_quote,$(2)); } \
    || printf '%s\n' "$$out"; done))

# Publish only after success. The temporary file's unique suffix identifies
# this generation even when a rebuilt object has exactly the old timestamp.
test_config_save = test -f "$@" && tmp=$$(mktemp "$@.config.XXXXXXXX") && \
    printf '%s\n%s\n' $(call test_config_quote,$(1)) "$$tmp" > "$$tmp" && \
    mv -f "$$tmp" "$@.config"

# Evaluate in the consumer recipe, after any recursive builds. Read only
# small sidecars, never the (potentially very large) device objects.
test_generations = $(shell for obj in $(1); do \
    if test -f "$$obj.config"; then tail -n 1 "$$obj.config"; fi; done)
define test_cached_step
$(if $(strip $(filter-out config_check,$?) $(call test_config_changed,$@,$(1))),@$(RM) "$@.config"
$(2)
@$(call test_config_save,$(1)))
endef

# Debug helper — use 'make print-config' to verify paths.
# NOTE: Do NOT define targets in make.inc (would override default target
# in leaf Makefiles). This is just a variable definition.
PRINT_CONFIG = \
	echo "PROJECT_ROOT:    $(PROJECT_ROOT)"; \
	echo "BUILDDIR:        $(BUILDDIR)"; \
	echo "FLAGCX_INCLUDES: $(FLAGCX_INCLUDES)"; \
	echo "FLAGCX_LIB:      $(FLAGCX_LIB)"; \
	echo "GTEST_DIR:       $(GTEST_DIR)"; \
	echo "MPI_HOME:        $(MPI_HOME)"

# Device targets use this as an order-only prerequisite so the check also
# runs when a device binary is already up to date.
REQUIRE_COMPILE_KERNEL = @test "$(COMPILE_KERNEL)" = "1" || { \
	echo "Device tests require COMPILE_KERNEL=1" >&2; exit 1; }
