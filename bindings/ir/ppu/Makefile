# Copyright (c) 2026 BAAI. All rights reserved.
#
# LLVM bitcode build pipeline shared by the PPU Default and vendor Device APIs.

EMIT_LLVM_IR ?= 1

FLAGCX_ROOT := $(abspath ../../..)
BUILDDIR ?= $(FLAGCX_ROOT)/build
PPU_SDK_ROOT ?= /usr/local/PPU_SDK
DEVICE_HOME ?= $(PPU_SDK_ROOT)
PCCL_HOME ?= /usr/local/pccl
CCL_HOME ?= $(PCCL_HOME)
BITCODE_LIB_ARCH ?= ppu001
PPU_BITCODE_ARCH := $(if $(filter ppu_10,$(BITCODE_LIB_ARCH)),ppu001,$(if $(filter ppu_15,$(BITCODE_LIB_ARCH)),ppu0015,$(BITCODE_LIB_ARCH)))
HGGC_ARCH := $(if $(filter ppu001,$(PPU_BITCODE_ARCH)),ppu_10,$(if $(filter ppu0015,$(PPU_BITCODE_ARCH)),ppu_15,$(BITCODE_LIB_ARCH)))
BITCODE_CXX_STD ?= c++17

OBJDIR := $(BUILDDIR)/obj/llvm_ir
LIBDIR := $(BUILDDIR)/lib
INCLUDEDIR := $(BUILDDIR)/include

# The common wrapper includes Scalar IR, Unified IR and compatibility entries.
LLVM_SRC := ../flagcx_device_wrapper_impl.h
LLVM_COMPAT_IMPL := ../flagcx_device_compat_ir_impl.h
SYMBOLS_FILE := $(abspath ../public_symbols.txt)

UNOPTIMIZED_BC := $(OBJDIR)/libflagcx_device.bc.unoptimized
STRIPPED_LL := $(OBJDIR)/libflagcx_device.stripped.ll
STRIPPED_BC := $(OBJDIR)/libflagcx_device.stripped.bc
OPTIMIZED_BC := $(OBJDIR)/libflagcx_device.bc.optimized
LLVM_IR_FILE := $(OBJDIR)/libflagcx_device.ll
FINAL_BC := $(LIBDIR)/libflagcx_device.bc

IR_PLATFORM_HEADERS := ppu_platform_traits.h ppu_comm_traits.h ppu_pccl_comm_traits.h
include ../device_ir_headers.mk

# Use the SDK's HGGC Clang frontend and matching LLVM tools. Override the
# directory or individual tools when the SDK installs them elsewhere.
PPU_LLVM_BIN ?= $(DEVICE_HOME)/bin
HGGC_BIN ?= $(PPU_LLVM_BIN)/hgcc
PPU_CLANG ?= $(PPU_LLVM_BIN)/clang
# Some SDKs mix LLVM 13/18 in unversioned tools; prefer the frontend's version.
PPU_LLVM_MAJOR := $(shell $(PPU_CLANG) --version 2>/dev/null | sed -n 's/.*clang version \([0-9]*\).*/\1/p')
OPT ?= $(if $(wildcard $(PPU_LLVM_BIN)/opt-$(PPU_LLVM_MAJOR)),$(PPU_LLVM_BIN)/opt-$(PPU_LLVM_MAJOR),$(PPU_LLVM_BIN)/opt)
LLVM_DIS ?= $(if $(wildcard $(PPU_LLVM_BIN)/llvm-dis-$(PPU_LLVM_MAJOR)),$(PPU_LLVM_BIN)/llvm-dis-$(PPU_LLVM_MAJOR),$(PPU_LLVM_BIN)/llvm-dis)
LLVM_AS ?= $(if $(wildcard $(PPU_LLVM_BIN)/llvm-as-$(PPU_LLVM_MAJOR)),$(PPU_LLVM_BIN)/llvm-as-$(PPU_LLVM_MAJOR),$(PPU_LLVM_BIN)/llvm-as)

FLAGCX_INCLUDES := \
	-I.. \
	-I. \
	-I$(FLAGCX_ROOT)/flagcx/include \
	-I$(FLAGCX_ROOT)/flagcx/adaptor/include \
	-I$(FLAGCX_ROOT)/flagcx/adaptor/include/device_api \
	-I$(FLAGCX_ROOT)/flagcx/core/include \
	-I$(FLAGCX_ROOT)/flagcx/runner/include
HGGC_INCLUDE ?= $(if $(wildcard $(DEVICE_HOME)/targets/x86_64-linux/include/hggc.h),$(DEVICE_HOME)/targets/x86_64-linux/include,$(DEVICE_HOME)/include)
PPU_SDK_INCLUDES := \
	-I$(HGGC_INCLUDE) \
	-I$(HGGC_INCLUDE)/cccl \
	-I$(CCL_HOME)/include

ADAPTOR_FLAG ?= -DUSE_PPU_ADAPTOR
override DEVICE_API_PLATFORM := PPU
override DEVICE_API_IR := 1
include $(FLAGCX_ROOT)/makefiles/device_api_backend.mk
HGGC_FLAGS := -x hg -arch=$(HGGC_ARCH) -std=$(BITCODE_CXX_STD) -rdc=true -c \
	-D__clang_llvm_bitcode_lib__ $(ADAPTOR_FLAG) $(FLAGCX_INCLUDES) $(PPU_SDK_INCLUDES)
OPT_PASSES := --passes=internalize,inline,globaldce \
	-internalize-public-api-file=$(SYMBOLS_FILE)
IR_INPUT_BC := $(UNOPTIMIZED_BC)

all: llvm_ir

ifneq ($(EMIT_LLVM_IR),0)

PPU_IR_CONFIG_FILE := $(OBJDIR)/.ppu-ir-config
PPU_IR_CONFIG_SIGNATURE = \
	DEVICE_API_BACKEND=$(DEVICE_API_BACKEND) \
	PPU_BITCODE_ARCH=$(PPU_BITCODE_ARCH) \
	HGGC_BIN=$(HGGC_BIN) \
	HGGC_FLAGS=$(HGGC_FLAGS) \
	OPT=$(OPT) \
	OPT_PASSES=$(OPT_PASSES) \
	LLVM_DIS=$(LLVM_DIS) \
	LLVM_AS=$(LLVM_AS)

.PHONY: ppu_ir_config_force
ppu_ir_config_force:

$(PPU_IR_CONFIG_FILE):
	@mkdir -p $(OBJDIR)
	@printf '%s\n' '$(PPU_IR_CONFIG_SIGNATURE)' > $@

# Compare configuration before checking shared output timestamps. A changed
# backend or toolchain must rebuild the compilation target, not only llvm_ir.
PPU_IR_CONFIG_CHANGED := $(shell printf '%s\n' '$(PPU_IR_CONFIG_SIGNATURE)' | cmp -s - '$(PPU_IR_CONFIG_FILE)' || echo 1)
ifneq ($(PPU_IR_CONFIG_CHANGED),)
$(PPU_IR_CONFIG_FILE): ppu_ir_config_force
$(UNOPTIMIZED_BC): ppu_ir_config_force
endif

# The driver resolves the device builtins before writing the optimized module.
$(OBJDIR)/device.cu: Makefile
	@mkdir -p $(OBJDIR)
	@printf '%s\n' '#if defined(__HGGC_ARCH__)' '#include "flagcx_device_wrapper_impl.h"' '#endif' > $@

$(UNOPTIMIZED_BC): $(OBJDIR)/device.cu $(LLVM_SRC) $(LLVM_COMPAT_IMPL) $(PPU_IR_CONFIG_FILE)
	@set -e; tmp=$$(mktemp -d "$(OBJDIR)/.hggc.XXXXXXXX"); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(HGGC_BIN) $(HGGC_FLAGS) $(IR_DEPFLAGS) $< -keep -keep-dir "$$tmp" -o "$$tmp/device.o"; \
	mv "$$tmp"/*-opt-$(PPU_BITCODE_ARCH).bc "$@"

# Match the other platforms: release compiler retention lists before
# internalizing, while preserving every entry in the common public API list.
$(STRIPPED_LL): $(UNOPTIMIZED_BC)
	$(LLVM_DIS) $< -o $@.tmp
	sed -e '/@llvm\.used/d' -e '/@llvm\.compiler\.used/d' $@.tmp > $@.new
	mv -f $@.new $@
	rm -f $@.tmp

$(STRIPPED_BC): $(STRIPPED_LL)
	$(IR_RUN) $(LLVM_AS) $< -o $@

$(OPTIMIZED_BC): $(STRIPPED_BC) $(SYMBOLS_FILE)
	$(IR_RUN) $(OPT) $(OPT_PASSES) $< -o $@

$(LLVM_IR_FILE): $(OPTIMIZED_BC)
	$(IR_RUN) $(LLVM_DIS) $< -o $@

$(FINAL_BC): $(LLVM_IR_FILE)
	@mkdir -p $(LIBDIR)
	$(IR_RUN) $(LLVM_AS) $< -o $@

check_ir: $(FINAL_BC)
	$(OPT) --passes=verify $(FINAL_BC) -disable-output
	@grep -Eq '^target triple = "(alippu[^\"]*|ppu)"$$' $(FINAL_LL) || { \
		echo "PPU Device IR does not target ALIPPU/PPU"; exit 1; \
	}
	@grep -Fq '"target-cpu"="$(PPU_BITCODE_ARCH)"' $(FINAL_LL) || { \
		echo "PPU Device IR architecture mismatch: $(PPU_BITCODE_ARCH)"; exit 1; \
	}

llvm_ir: $(FINAL_BC) headers check_public_symbols check_ir
	@echo "PPU Device API bitcode ready: $(FINAL_BC)"

else

llvm_ir:
	@echo "LLVM IR generation disabled (EMIT_LLVM_IR=0)"

endif

build: llvm_ir

clean:
	rm -rf $(OBJDIR)
	rm -f $(FINAL_BC) $(INCLUDEDIR)/flagcx_device_wrapper.h \
		$(addprefix $(INCLUDEDIR)/,$(IR_PLATFORM_HEADERS))

.PHONY: all build llvm_ir check_public_symbols check_ir clean
IR_PLATFORM := ppu
IR_ARCH := $(BITCODE_LIB_ARCH)
IR_COMPILER := $(HGGC_BIN)
IR_COMPILE_FLAGS := $(HGGC_FLAGS)
IR_CHECK_TARGETS := check_ir
include ../device_ir_dependencies.mk
