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

PPU_VENDOR_DEVICE_API ?= 0
ifeq ($(PPU_VENDOR_DEVICE_API),1)
ADAPTOR_FLAG ?= -DUSE_PPU_ADAPTOR -DFLAGCX_COMM_TRAITS_CCL
else ifeq ($(PPU_VENDOR_DEVICE_API),0)
ADAPTOR_FLAG ?= -DUSE_PPU_ADAPTOR -DFLAGCX_COMM_TRAITS_DEFAULT
else
$(error PPU_VENDOR_DEVICE_API must be 0 or 1)
endif
COMMON_CLANG_FLAGS := \
	-std=$(BITCODE_CXX_STD) -x hggc --hggc-device-only \
	--ppu-arch=$(PPU_BITCODE_ARCH) -fgpu-rdc \
	-D__clang_llvm_bitcode_lib__ $(ADAPTOR_FLAG)
CLANG_FLAGS := -c -emit-llvm -O1 $(COMMON_CLANG_FLAGS) \
	$(FLAGCX_INCLUDES) $(PPU_SDK_INCLUDES)
OPT_PASSES := --passes=internalize,inline,globaldce \
	-internalize-public-api-file=$(SYMBOLS_FILE)
IR_INPUT_BC := $(UNOPTIMIZED_BC)

all: llvm_ir

ifneq ($(EMIT_LLVM_IR),0)

PPU_IR_CONFIG_FILE := $(OBJDIR)/.ppu-ir-config
PPU_IR_CONFIG_SIGNATURE = \
	PPU_VENDOR_DEVICE_API=$(PPU_VENDOR_DEVICE_API) \
	PPU_BITCODE_ARCH=$(PPU_BITCODE_ARCH) \
	PPU_CLANG=$(PPU_CLANG) \
	CLANG_FLAGS=$(CLANG_FLAGS) \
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

$(UNOPTIMIZED_BC): $(LLVM_SRC) $(LLVM_COMPAT_IMPL) $(PPU_IR_CONFIG_FILE)
	@mkdir -p $(OBJDIR)
	$(IR_RUN) $(PPU_CLANG) $(CLANG_FLAGS) $(IR_DEPFLAGS) $(LLVM_SRC) -o $@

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

check_public_symbols: $(LLVM_IR_FILE)
	@missing=0; \
	while IFS= read -r symbol; do \
		case "$$symbol" in ''|'#'*) continue ;; esac; \
		if ! grep -Eq "^[[:space:]]*define .*@$$symbol[(]" $(LLVM_IR_FILE); then \
			echo "Missing public Device IR symbol: $$symbol"; missing=1; \
		fi; \
	done < $(SYMBOLS_FILE); \
	test $$missing -eq 0

check_ir: $(FINAL_BC)
	$(OPT) --passes=verify $(FINAL_BC) -disable-output
	@grep -Eq '^target triple = "(alippu[^\"]*|ppu)"$$' $(LLVM_IR_FILE) || { \
		echo "PPU Device IR does not target ALIPPU/PPU"; exit 1; \
	}
	@grep -Fq '"target-cpu"="$(PPU_BITCODE_ARCH)"' $(LLVM_IR_FILE) || { \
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
IR_COMPILER := $(PPU_CLANG)
IR_COMPILE_FLAGS := $(CLANG_FLAGS)
IR_CHECK_TARGETS := check_ir
include ../device_ir_dependencies.mk

# The SDK driver resolves __ppukernel_* builtins before emitting optimized BC.
# The plain clang -emit-llvm path used by the generic library does not.
.PHONY: ppu_bulk
ppu_bulk: bulk.cu bulk_ir.h bulk_symbols.txt
	@test '$(PPU_BITCODE_ARCH)' = ppu001 || { echo 'ppu_bulk requires ppu_10'; exit 1; }
	@mkdir -p $(LIBDIR)
	@tmp=$$(mktemp -d $(LIBDIR)/.ppu-bulk.XXXXXXXX); \
	trap 'rm -rf "$$tmp"' EXIT; \
	$(PPU_LLVM_BIN)/hgcc -x hg -arch=ppu_10 -std=c++17 -rdc=true -c bulk.cu \
	  -D__clang_llvm_bitcode_lib__ $(ADAPTOR_FLAG) $(FLAGCX_INCLUDES) $(PPU_SDK_INCLUDES) \
	  -keep -keep-dir "$$tmp" -o "$$tmp/bulk.o"; \
	$(LLVM_DIS) "$$tmp"/*-opt-ppu001.bc -o "$$tmp/bulk.ll"; \
	sed -E 's/ "target-(cpu|features)"="[^"]*"//g' "$$tmp/bulk.ll" > "$$tmp/inline.ll"; \
	while read -r sym; do grep -Eq "^define .*@$$sym\\(" "$$tmp/inline.ll" || exit 1; done < bulk_symbols.txt; \
	grep -Fq '@llvm.ppu.remote.store.bulk.ncp.b32x4' "$$tmp/inline.ll"; \
	$(LLVM_AS) "$$tmp/inline.ll" -o "$$tmp/bulk.bc"; \
	$(OPT) --passes=verify "$$tmp/bulk.bc" -disable-output; \
	mv "$$tmp/bulk.bc" $(LIBDIR)/libflagcx_ppu_bulk.bc
