# MUSA test kernels: device compile -> device link -> host image embedding.
# Final objects implement the public test/kernel/include launcher ABI.
include ../../make.inc

.DEFAULT_GOAL := all
.DELETE_ON_ERROR:

ALL_INCLUDES := $(FLAGCX_INCLUDES) \
	-I$(PROJECT_ROOT)/flagcx/adaptor/include/device_api \
	-I$(PROJECT_ROOT)/bindings/ir \
	-I$(PROJECT_ROOT)/test/kernel/include \
	$(CCL_INCLUDE) $(DEVICE_INCLUDE)

MUSA_TOOLCHAIN_ROOT ?= $(abspath $(dir $(realpath $(DEVICE_COMPILER)))/..)
MUSA_DEVICE_LD ?= $(MUSA_TOOLCHAIN_ROOT)/bin/lld
# This is an argument emitted by mcc, not a mandatory installed file.
MUSA_LTO_PLUGIN ?= $(MUSA_TOOLCHAIN_ROOT)/lib/LLVMgold.so
MUSA_RESOURCE_DIR ?= $(shell $(DEVICE_COMPILER) -print-resource-dir)
MUSA_TRAP_HANDLER ?= $(MUSA_RESOURCE_DIR)/lib/linux/trap_handler.o

MUSA_KERNEL_FLAGS := $(DEVICE_COMPILE_FLAG) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
KERNEL_NAMES := device_api device_ir device_atomic_traits
KERNEL_OBJECTS := $(addprefix $(OBJDIR)/,$(addsuffix .o,$(KERNEL_NAMES)))
DEVICE_OBJECTS := $(addprefix $(OBJDIR)/,$(addsuffix .device.o,$(KERNEL_NAMES)))
DEVICE_IMAGES := $(addprefix $(OBJDIR)/,$(addsuffix .mubin,$(KERNEL_NAMES)))
MUSA_TEST_CXX_ISYSTEM ?= $(shell $(CXX) -E -x c++ -v /dev/null 2>&1 >/dev/null | \
	sed -n 's|^ \(/[^ ]*include/[^ ]*c++[^ ]*\)$$|-isystem \1|p')
# Match the library kernels: older mcc installations do not discover the
# image's host C++ standard-library headers automatically.
MUSA_DEVICE_CXX_INCLUDES := -isystem $(MUSA_RESOURCE_DIR)/include/cuda_wrappers $(MUSA_TEST_CXX_ISYSTEM)
MUSA_KERNEL_FLAGS += $(MUSA_DEVICE_CXX_INCLUDES)

.PHONY: all clean device_api.o device_ir.o dlink.o dlink_api.o dlink_ir.o \
	gdr_visibility.o

all: device_api.o device_ir.o

device_api.o: $(OBJDIR)/device_api.o
device_ir.o: $(OBJDIR)/device_ir.o

# A missing probe image must be rebuilt even if the host object still exists.
.SECONDARY: $(filter-out %/device_atomic_traits.device.o,$(DEVICE_OBJECTS)) \
	$(filter-out %/device_atomic_traits.mubin,$(DEVICE_IMAGES))

MUSA_COMPILE := $(DEVICE_COMPILER) $(MUSA_KERNEL_FLAGS) $(ALL_INCLUDES)
MUSA_LINK_IMAGE := $(MUSA_DEVICE_LD) -flavor gnu --no-undefined \
	-plugin $(MUSA_LTO_PLUGIN) -plugin-opt=mcpu=$(MUSA_ARCH) -plugin-opt=O2
MUSA_PROBE := $(OBJDIR)/device_atomic_traits
MUSA_PROBE_OUTPUTS := $(MUSA_PROBE).device.o $(MUSA_PROBE).mubin $(MUSA_PROBE).o
# Both compiler passes use MUSA_COMPILE. The embedded image also depends on
# the device linker, plugin, target architecture and trap handler.
ATOMIC_COMPILE := $(MUSA_COMPILE) $(MUSA_LINK_IMAGE) $(MUSA_TRAP_HANDLER)
include ../include/device_atomic_traits.mk

# Propagate changes explicitly even if the stages share a timestamp.
ifneq ($(call atomic_changed,$(MUSA_PROBE).device.o,$(MUSA_COMPILE)),)
$(MUSA_PROBE_OUTPUTS) $(ATOMIC_PROBE): atomic_config_force
else ifneq ($(call atomic_changed,$(MUSA_PROBE).mubin,$(ATOMIC_COMPILE)),)
$(MUSA_PROBE).mubin $(ATOMIC_OBJ) $(ATOMIC_PROBE): atomic_config_force
else ifneq ($(call atomic_changed,$(ATOMIC_OBJ),$(ATOMIC_COMPILE)),)
$(ATOMIC_OBJ) $(ATOMIC_PROBE): atomic_config_force
endif

probe_config_begin = $(if $(filter $(MUSA_PROBE_OUTPUTS),$@),$(RM) $@.config)
probe_config_end = $(if $(filter $(MUSA_PROBE_OUTPUTS),$@),$(call test_config_save,$(1)))

$(DEVICE_OBJECTS): $(OBJDIR)/%.device.o: %.$(DEVICE_FILE_EXTENSION) Makefile $(PROJECT_ROOT)/makefiles/musa.mk
	@mkdir -p $(OBJDIR)
	@$(probe_config_begin)
	$(MUSA_COMPILE) \
		--cuda-device-only -Wno-deprecated-declarations -o $@ $<
	@$(call probe_config_end,$(MUSA_COMPILE))

$(DEVICE_IMAGES): $(OBJDIR)/%.mubin: $(OBJDIR)/%.device.o $(MUSA_TRAP_HANDLER) Makefile
	@$(probe_config_begin)
	$(MUSA_LINK_IMAGE) $< $(MUSA_TRAP_HANDLER) -o $@
	@$(call probe_config_end,$(ATOMIC_COMPILE))

$(KERNEL_OBJECTS): $(OBJDIR)/%.o: %.$(DEVICE_FILE_EXTENSION) $(OBJDIR)/%.mubin Makefile $(PROJECT_ROOT)/makefiles/musa.mk
	@$(probe_config_begin)
	$(MUSA_COMPILE) \
		--cuda-host-only -Wno-deprecated-declarations \
		-Xclang -fcuda-include-gpubinary -Xclang $(OBJDIR)/$*.mubin \
		-o $@ $<
	@$(call probe_config_end,$(ATOMIC_COMPILE))

# Each final host object embeds its explicitly linked device image.
# The public test driver therefore needs no additional nvcc-style dlink object.
dlink.o dlink_api.o dlink_ir.o: all
	@echo "MUSA device images are linked and embedded in device_api.o/device_ir.o"

gdr_visibility.o: $(OBJDIR)/gdr_visibility.o

$(OBJDIR)/gdr_visibility.o: gdr_visibility.mu \
	../include/gdr_visibility_test.h ../include/gdr_visibility_test_kernel.cuh
	@mkdir -p $(OBJDIR)
	@echo "Compiling gdr_visibility.mu (MUSA)"
	@$(DEVICE_COMPILER) -std=c++17 -O2 -c -fPIC $< -o $@ \
		$(MUSA_DEVICE_CXX_INCLUDES) \
		$(FLAGCX_INCLUDES) -I$(PROJECT_ROOT)/test/kernel/include \
		$(CCL_INCLUDE) $(DEVICE_INCLUDE) $(ADAPTOR_DEFINE)

clean:
	$(RM) $(KERNEL_OBJECTS) $(DEVICE_OBJECTS) $(DEVICE_IMAGES) \
		$(KERNEL_OBJECTS:.o=.d) $(DEVICE_OBJECTS:.o=.d) \
		$(OBJDIR)/gdr_visibility.o $(ATOMIC_PROBE) \
		$(addsuffix .config,$(MUSA_PROBE_OUTPUTS) $(ATOMIC_PROBE))

-include $(KERNEL_OBJECTS:.o=.d) $(DEVICE_OBJECTS:.o=.d)

$(DEVICE_OBJECTS) $(KERNEL_OBJECTS): ../include/device_signal_test_layout.h

include ../include/device_kernel_dependencies.mk
