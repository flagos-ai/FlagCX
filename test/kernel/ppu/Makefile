# HGGC Device API and RMA visibility test kernels.

include ../../make.inc

ALL_INCLUDES := $(FLAGCX_INCLUDES) \
    -I$(PROJECT_ROOT)/flagcx/adaptor/include/device_api \
    -I$(PROJECT_ROOT)/bindings/ir \
    -I$(PROJECT_ROOT)/test/kernel/include \
    $(CCL_INCLUDE) \
    $(DEVICE_INCLUDE)

HGGC_COMPILE_FLAGS := -x hg -std=c++17 -c -Xcompiler -fPIC $(DEVICE_COMPILER_GENCODE)
PPU_TRAITS_HEADERS := $(wildcard $(PROJECT_ROOT)/flagcx/adaptor/include/device_api/*.h) \
    $(PROJECT_ROOT)/flagcx/adaptor/include/device_utils.h

.PHONY: all clean device_api.o device_ir.o gdr_visibility.o device_traits stream_compat

all: $(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o

# 每个成功产物保存自己的配置，避免失败后将旧对象误记为新配置。
PPU_KERNEL_OBJECTS := $(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o $(OBJDIR)/gdr_visibility.o
PPU_KERNEL_CONFIG = $(DEVICE_API_BACKEND) $(DEVICE_COMPILER) $(HGGC_COMPILE_FLAGS) \
    $(ALL_INCLUDES) $(ADAPTOR_DEFINE)
PPU_TRAITS_CONFIG = $(DEVICE_API_BACKEND) $(DEVICE_COMPILER) -x hg -std=c++17 \
    $(DEVICE_COMPILER_GENCODE) $(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE) \
    -L$(DEVICE_LIB) $(DEVICE_LINK)
ppu_config_quote = '$(subst ','"'"',$(1))'
PPU_KERNEL_CONFIG_CHANGED := $(foreach output,$(PPU_KERNEL_OBJECTS),$(shell \
    printf '%s\n' $(call ppu_config_quote,$(PPU_KERNEL_CONFIG)) | cmp -s - \
    $(call ppu_config_quote,$(output).config) || printf '%s\n' $(call ppu_config_quote,$(output))))
PPU_TRAITS_CONFIG_CHANGED := $(shell printf '%s\n' \
    $(call ppu_config_quote,$(PPU_TRAITS_CONFIG)) | cmp -s - \
    $(call ppu_config_quote,$(BINDIR)/test_device_api_traits.config) || echo 1)

device_api.o: $(OBJDIR)/device_api.o
device_ir.o: $(OBJDIR)/device_ir.o
gdr_visibility.o: $(OBJDIR)/gdr_visibility.o

$(OBJDIR)/device_api.o: device_api.cu ../include/device_coop_test.h $(PPU_TRAITS_HEADERS)
	@mkdir -p $(OBJDIR)
	@printf '\n' > $@.config
	@$(DEVICE_COMPILER) $(HGGC_COMPILE_FLAGS) -o $@ $< $(ALL_INCLUDES) \
		-DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
	@printf '%s\n' $(call ppu_config_quote,$(PPU_KERNEL_CONFIG)) > $@.config

$(OBJDIR)/device_ir.o: device_ir.cu $(PPU_TRAITS_HEADERS)
	@mkdir -p $(OBJDIR)
	@printf '\n' > $@.config
	@$(DEVICE_COMPILER) $(HGGC_COMPILE_FLAGS) -o $@ $< $(ALL_INCLUDES) \
		-DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
	@printf '%s\n' $(call ppu_config_quote,$(PPU_KERNEL_CONFIG)) > $@.config

$(OBJDIR)/gdr_visibility.o: gdr_visibility.cu \
    ../include/gdr_visibility_test.h \
    ../include/gdr_visibility_test_kernel.cuh
	@mkdir -p $(OBJDIR)
	@printf '\n' > $@.config
	@$(DEVICE_COMPILER) $(HGGC_COMPILE_FLAGS) -o $@ $< $(ALL_INCLUDES) \
		$(ADAPTOR_DEFINE)
	@printf '%s\n' $(call ppu_config_quote,$(PPU_KERNEL_CONFIG)) > $@.config

$(BINDIR)/test_device_api_traits: device_api_traits.cu ../include/device_atomic_probe.h $(PPU_TRAITS_HEADERS)
	@mkdir -p $(BINDIR)
	@printf '\n' > $@.config
	@$(DEVICE_COMPILER) -x hg -std=c++17 $(DEVICE_COMPILER_GENCODE) -o $@ $< \
		$(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE) -L$(DEVICE_LIB) $(DEVICE_LINK)
	@printf '%s\n' $(call ppu_config_quote,$(PPU_TRAITS_CONFIG)) > $@.config

ifneq ($(filter device_api_traits_build device_api_traits_run,$(MAKECMDGOALS)),)
ifneq ($(DEVICE_API_BACKEND),default)
$(error PPU traits tests require DEVICE_API_BACKEND=default)
endif
endif

.PHONY: device_api_traits_build device_api_traits_run
device_api_traits_build: $(BINDIR)/test_device_api_traits
device_api_traits_run: device_traits

device_traits: $(BINDIR)/test_device_api_traits
	@echo "Running PPU SDK traits with $<"
	@set -eu; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	printf '%s\n' '#include "device_api/flagcx_device.h"' \
	  'static_assert(sizeof(flagcxCoopTile<TEST_WIDTH>) > 0, "tile");' > "$$dir/tile.cu"; \
	for width in 8 0 3 64; do \
	  if $(DEVICE_COMPILER) $(HGGC_COMPILE_FLAGS) $(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE) -DTEST_WIDTH=$$width \
	      "$$dir/tile.cu" -o "$$dir/tile.o" > "$$dir/log" 2>&1; then \
	    [ "$$width" = 8 ] || { echo "Unexpected success for Tile<$$width>"; exit 1; }; \
	  elif [ "$$width" = 8 ] || ! grep -Fq 'N must be power of 2 and <= simtWidth' "$$dir/log"; then \
	    cat "$$dir/log" >&2; exit 1; \
	  fi; \
	done
	@status=0; \
	for memory in device host; do \
	  for bits in 32 64; do \
	    for op in load store add sub cas exchange max or and; do \
	      $(BINDIR)/test_device_api_traits --atomic $$memory $$bits $$op || status=1; \
	    done; \
	  done; \
	done; \
	$(BINDIR)/test_device_api_traits || status=1; \
	exit $$status
	@set -e; trap_code=$$(timeout -k 10s 60s $< --reject-broadcast trap); \
	case "$$trap_code" in ''|0|*[!0-9]*) echo "Invalid HGGC trap status: $$trap_code"; exit 1;; esac; \
	for op in broadcast reduce; do \
	  groups="block span any external"; \
	  if [ "$$op" = broadcast ]; then groups="mask low high $$groups"; fi; \
	  for group in $$groups; do \
	    code=$$(timeout -k 10s 60s $< --reject-$$op $$group); \
	    if [ "$$code" != "$$trap_code" ]; then \
	      echo "Expected HGGC trap $$trap_code, got $$code for $$op $$group"; exit 1; \
	    fi; \
	  done; \
	done

# Compatibility APIs are limited to the Torch boundary. No CUDA libraries are
# linked into libflagcx or the native Device API kernels.
$(BINDIR)/test_ppu_stream_compat: stream_compat.cc \
    $(PROJECT_ROOT)/plugin/torch/flagcx/include/ppu_stream_compat.hpp \
    $(PROJECT_ROOT)/flagcx/adaptor/include/ppu_adaptor.h
	@mkdir -p $(BINDIR)
	@$(CXX) $(CXXFLAGS) -o $@ $< $(ALL_INCLUDES) $(ADAPTOR_DEFINE) \
		-I$(PROJECT_ROOT)/plugin/torch/flagcx/include \
		-I$(DEVICE_HOME)/CUDA_SDK/include -L$(DEVICE_HOME)/CUDA_SDK/lib64 \
		-L$(DEVICE_LIB) $(DEVICE_LINK) -lcudart -lcuda

stream_compat: $(BINDIR)/test_ppu_stream_compat
	@$(BINDIR)/test_ppu_stream_compat

clean:
	@rm -rf $(BUILDDIR)

$(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o: \
    ../include/device_signal_test_layout.h ../include/device_api.h ../include/device_ir.h

$(PPU_KERNEL_OBJECTS) $(BINDIR)/test_device_api_traits: $(MAKEFILE_LIST)
.PHONY: ppu_config_force
ifneq ($(strip $(PPU_KERNEL_CONFIG_CHANGED)),)
$(PPU_KERNEL_CONFIG_CHANGED): ppu_config_force
endif
ifneq ($(PPU_TRAITS_CONFIG_CHANGED),)
$(BINDIR)/test_device_api_traits: ppu_config_force
endif

$(OBJDIR)/device_api.o: $(PROJECT_ROOT)/flagcx/include/flagcx_kernel_core.h
include ../include/device_kernel_dependencies.mk
