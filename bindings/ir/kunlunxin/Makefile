# Copyright (c) 2026 BAAI. All rights reserved.
#
# LLVM IR generation for the FlagCX Device API — KunlunXin/XPU (P800) platform.
#
# Usage:
#   make EMIT_LLVM_IR=1 \
#        XTDK_HOME=/path/to/xtdk-llvm15 \
#        CCL_HOME=/path/to/xccl \
#        DEVICE_HOME=/path/to/xre
#
# The three SDK roots are taken from the environment / command line (see the
# ?= assignments below); they are NOT hard-coded to any one machine.
#
# Produces:
#   $(BUILDDIR)/lib/libflagcx_device.bc    — final bitcode for Triton/FlagTree linking
#   $(BUILDDIR)/include/flagcx_device_wrapper.h — consumer header
#
# Notes:
#   - The XTDK clang does not emit a plain bitcode file from -c -emit-llvm; it
#     emits a __CLANG_OFFLOAD_BUNDLE__ containing the xpu device module and the
#     host stub. clang-offload-bundler extracts the device module.
#   - KunlunXin has no cluster barrier outside XSHMEM, so the Device IR is
#     always built against the XSHMEM CommTraits (FLAGCX_COMM_TRAITS_SHMEM).
#     The external xshmem/xpu-printf symbols stay unresolved and are provided
#     by the consumer (libxshmem_device) at final link time, mirroring how the
#     NVIDIA bitcode leaves its CCL/NCCL references unresolved.

EMIT_LLVM_IR ?= 1

ifneq ($(EMIT_LLVM_IR), 0)

# Source (one level up — shared wrapper)
LLVM_SRC := ../flagcx_device_wrapper_impl.h
SHARED_SYMBOLS_FILE := $(abspath ../public_symbols.txt)
SPECIAL_SYMBOLS_FILE := $(abspath special_symbols.txt)
KLX_PUBLIC_SYMBOLS := \
	flagcxDevInit \
	flagcxDevCommGetIntraRank \
	flagcxDevCommGetIntraSize \
	flagcxGetIntraPointerC \
	flagcxGetIntraPointerWithAccessC \
	flagcxIntraBarrierArriveS \
	flagcxIntraBarrierWaitS \
	flagcxIntraRendezvousArriveS \
	flagcxIntraRendezvousS \
	flagcxIntraBarrierRemoteSyncS \
	flagcxIntraPeerExchangeS \
	flagcxIntraBarrierSyncS \
	flagcxDevBarrierArrive \
	flagcxDevBarrierWait \
	flagcxDevSignalInc \
	flagcxDevSignalAdd \
	flagcxDevWaitSignal \
	flagcxDevWaitSignalMeetShadow \
	flagcxDevWaitCounter

FLAGCX_ROOT := $(abspath ../../..)
BUILDDIR ?= $(FLAGCX_ROOT)/build

XTDK_HOME   ?= /usr/local/xtdk
CCL_HOME    ?= /usr/local/xccl
DEVICE_HOME ?= /usr/local/xpu

# XPU architecture. xpu3 selects the P800 device pass.
XPU_ARCH ?= xpu3

XPU_CLANG ?= $(XTDK_HOME)/bin/clang++
BUNDLER   ?= $(XTDK_HOME)/bin/clang-offload-bundler
OPT       ?= $(XTDK_HOME)/bin/opt
LLVM_DIS  ?= $(XTDK_HOME)/bin/llvm-dis
LLVM_AS   ?= $(XTDK_HOME)/bin/llvm-as

OBJDIR := $(BUILDDIR)/obj/llvm_ir
LIBDIR := $(BUILDDIR)/lib
INCLUDEDIR := $(BUILDDIR)/include

# Output files
MERGED_SYMBOLS_FILE := $(OBJDIR)/public_symbols.txt
BUNDLE_BC       := $(OBJDIR)/libflagcx_device.bundle.bc
UNOPTIMIZED_BC  := $(OBJDIR)/libflagcx_device.bc.unoptimized
OPTIMIZED_BC    := $(OBJDIR)/libflagcx_device.bc.optimized
LLVM_IR_FILE    := $(OBJDIR)/libflagcx_device.ll
FINAL_BC        := $(LIBDIR)/libflagcx_device.bc
WRAPPER_HEADER  := $(INCLUDEDIR)/flagcx_device_wrapper.h

IR_PLATFORM_HEADERS := kunlunxin_platform_traits.h kunlunxin_comm_traits.h \
	xshmem_comm_traits.h xshmem_state_layout.h
include ../device_ir_headers.mk

# Offload bundle triples emitted by the XTDK clang for this target.
XPU_TRIPLE  := xpu-$(XPU_ARCH)-baidu-none-gnu
HOST_TRIPLE := host-x86_64-unknown-linux-gnu

# Include paths
FLAGCX_INCLUDES := \
	-I.. \
	-I. \
	-I$(FLAGCX_ROOT)/flagcx/include \
	-I$(FLAGCX_ROOT)/flagcx/adaptor/include \
	-I$(FLAGCX_ROOT)/flagcx/adaptor/include/device_api \
	-I$(FLAGCX_ROOT)/flagcx/core/include \
	-I$(FLAGCX_ROOT)/flagcx/runner/include \
	-I$(CCL_HOME)/include \
	-I$(DEVICE_HOME)/include

# Adaptor flag. XSHMEM is the only backend with a usable cluster barrier on
# KunlunXin; the DefaultBackend maps FLAGCX_DEVICE_SYNC_THREADS() to a trap.
ADAPTOR_FLAG ?= -DUSE_KUNLUNXIN_ADAPTOR
override DEVICE_API_PLATFORM := KUNLUNXIN
override DEVICE_API_IR := 1
include $(FLAGCX_ROOT)/makefiles/device_api_backend.mk

COMMON_CLANG_FLAGS := \
	-std=c++17 -x xpu \
	--xpu-arch=$(XPU_ARCH) \
	-fno-builtin \
	$(FLAGCX_INCLUDES) \
	-D__clang_llvm_bitcode_lib__ \
	$(ADAPTOR_FLAG) \
	-Wno-deprecated-declarations \
	-DNDEBUG

CLANG_FLAGS := -c -emit-llvm --xpu-device-only -O1 $(COMMON_CLANG_FLAGS)

# Optimization passes — keep only the public Device IR symbols.
OPT_PASSES := --passes=internalize,inline,globaldce \
	-internalize-public-api-file=$(MERGED_SYMBOLS_FILE)
IR_INPUT_BC := $(BUNDLE_BC)

# ---- Build rules ----

all: llvm_ir

$(BUNDLE_BC): $(LLVM_SRC) ir_views.h
	@mkdir -p $(OBJDIR)
	@echo "Generating KunlunXin Device IR bundle..."
	$(IR_RUN) $(XPU_CLANG) $(CLANG_FLAGS) $(IR_DEPFLAGS) $(LLVM_SRC) -o $@

# LLVM 19 emits a plain xpu-device-only bitcode (not an offload bundle), so the
# unbundle step is a no-op copy that keeps the rule graph intact.
$(UNOPTIMIZED_BC): $(BUNDLE_BC)
	@echo "Copying xpu-device-only bitcode..."
	cp -f $< $@

$(OPTIMIZED_BC): $(UNOPTIMIZED_BC) $(MERGED_SYMBOLS_FILE)
	@echo "Optimizing KunlunXin Device IR..."
	$(IR_RUN) $(OPT) $(OPT_PASSES) $< -o $@

$(LLVM_IR_FILE): $(OPTIMIZED_BC)
	$(IR_RUN) $(OPT) -S $< -o $@

$(FINAL_BC): $(LLVM_IR_FILE)
	@mkdir -p $(LIBDIR)
	@echo "Generating final bitcode..."
	$(IR_RUN) $(LLVM_AS) $< -o $@

check_public_symbols:
	@echo "Checking KunlunXin Device IR ABI..."
	@missing=0; \
	for symbol in $(KLX_PUBLIC_SYMBOLS); do \
		if ! grep -Eq "^[[:space:]]*define .*@$$symbol\\(ptr addrspace\\(1\\)" $(FINAL_LL); then \
			echo "Missing AS1 descriptor parameter: $$symbol"; \
			missing=1; \
		fi; \
	done; \
	if ! grep -Eq "^[[:space:]]*define (hidden )?ptr addrspace\\(1\\) @flagcxGetIntraPointerC\\(ptr addrspace\\(1\\)[^,]*, i64[^,]*, i32[^,)]*\\)" $(FINAL_LL); then \
		echo "Invalid FlagCX Device IR ABI: flagcxGetIntraPointerC"; \
		missing=1; \
	fi; \
	if ! grep -Eq "^[[:space:]]*define (hidden )?ptr addrspace\\(1\\) @flagcxGetIntraPointerWithAccessC\\(ptr addrspace\\(1\\)[^,]*, i64[^,]*, i32[^,]*, i32[^)]*\\)" $(FINAL_LL); then \
		echo "Invalid FlagCX Device IR ABI: flagcxGetIntraPointerWithAccessC"; \
		missing=1; \
	fi; \
	test $$missing -eq 0

llvm_ir: $(FINAL_BC) $(OPTIMIZED_BC) $(WRAPPER_HEADER) check_public_symbols
	@echo "LLVM IR and bitcode generated successfully:"
	@echo "  XPU Architecture: $(XPU_ARCH)"
	@echo "  Adaptor:          $(ADAPTOR_FLAG)"
	@echo "  Optimized:        $(OPTIMIZED_BC)"
	@echo "  LLVM IR:          $(LLVM_IR_FILE)"
	@echo "  Final BC:         $(FINAL_BC)"
	@echo "  Wrapper Header:   $(WRAPPER_HEADER)"

IR_PLATFORM := kunlunxin
IR_DISASSEMBLE := $(OPT) -S
IR_ARCH := $(XPU_ARCH)
IR_COMPILER := $(XPU_CLANG)
IR_COMPILE_FLAGS := $(CLANG_FLAGS)
include ../device_ir_dependencies.mk

ifneq ($(IR_SKIP_CONFIG),1)
# A restored list and its optimized outputs can all be newer than the
# sources. Decide which stages to force before Make compares timestamps.
# Read both text files before cmp so a failed cat cannot look like a
# matching prefix. The sentinel preserves trailing newlines in the shell.
KLX_SYMBOL_INPUTS := $(call ir_quote,$(SHARED_SYMBOLS_FILE)) $(call ir_quote,$(SPECIAL_SYMBOLS_FILE))
KLX_SYMBOLS_STATUS := $(shell \
	if ! symbols=$$(cat $(KLX_SYMBOL_INPUTS) && printf .); then \
	    echo 2; \
	elif test ! -f "$(MERGED_SYMBOLS_FILE)" || test -L "$(MERGED_SYMBOLS_FILE)"; then \
	    echo 1; \
	else \
	    printf '%s' "$${symbols%.}" | cmp -s - "$(MERGED_SYMBOLS_FILE)" && echo 0 || echo $$?; \
	fi)

ifneq ($(KLX_SYMBOLS_STATUS),0)
$(MERGED_SYMBOLS_FILE) $(OPTIMIZED_BC) $(LLVM_IR_FILE) $(FINAL_BC): ir_config_force
$(MERGED_SYMBOLS_FILE): | ir_prepare
	@set -e; \
	    test "$(KLX_SYMBOLS_STATUS)" = 1 && test ! -d "$@" || \
	        { echo "Cannot refresh KunlunXin exports: $@" >&2; exit 1; }; \
	    $(call ir_write_export,cat $(KLX_SYMBOL_INPUTS) >)
endif
endif

else
llvm_ir:
	@echo "LLVM IR generation disabled (EMIT_LLVM_IR=0)"
endif

build: llvm_ir

clean:
	rm -rf $(OBJDIR) $(FINAL_BC) $(WRAPPER_HEADER)

.PHONY: all llvm_ir check_public_symbols build clean

