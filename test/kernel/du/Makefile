# test/kernel/du/Makefile
# DU platform kernel compilation for test binaries.

include ../../make.inc

# Propagate FORCE_DEFAULT_PATH
ifeq ($(FORCE_DEFAULT_PATH), 1)
ADAPTOR_DEFINE += -DFLAGCX_FORCE_DEFAULT_PATH
endif

PLATFORM_INCLUDES := -I$(PLATFORM_IR_DIR)

ALL_INCLUDES := $(FLAGCX_INCLUDES) \
    -I$(PROJECT_ROOT)/flagcx/adaptor/include/device_api \
    -I$(PROJECT_ROOT)/bindings/ir \
    -I$(PROJECT_ROOT)/test/kernel/include \
    $(PLATFORM_INCLUDES) \
    $(CCL_INCLUDE) \
    $(DEVICE_INCLUDE) \
    $(SHMEM_INCLUDE)

DU_HIP_COMPILE_FLAGS := -c -fgpu-rdc -fPIC -MMD -MP $(DU_SHMEM_CODE_OBJECT_FLAG)

KERNEL_BUILD_DEPS := Makefile ../../make.inc $(PROJECT_ROOT)/makefiles/du.mk

# Default and DUSHMEM share the same kernel object filenames. When USE_SHMEM
# flips (0<->1) the outer device_api Makefile rebuilds libflagcx via its own
# config stamp, but the timestamp-based deps below do not change, so make can
# reuse a Default-flavoured device_api.o/.d for a DUSHMEM build (and vice
# versa). Track the effective backend configuration in a stamp so switching
# configurations recompiles the kernels. Include everything that changes the
# generated device code: the adaptor defines, all include paths (SHMEM_HOME),
# and the device compiler itself.
KERNEL_CONFIG_STAMP := $(OBJDIR)/.du_kernel_config
KERNEL_CONFIG = $(DEVICE_COMPILER) -std=c++17 $(DU_HIP_COMPILE_FLAGS) \
    $(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
.PHONY: kernel_config_force
kernel_config_force:

.PHONY: all clean device_api.o device_ir.o

all: $(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o

device_api.o: $(OBJDIR)/device_api.o
device_ir.o: $(OBJDIR)/device_ir.o
$(OBJDIR)/device_api.o: device_api.hip $(KERNEL_BUILD_DEPS) $(KERNEL_CONFIG_STAMP)
	@mkdir -p $(OBJDIR)
	@echo "Compiling device_api.hip (DU)"
	@$(DEVICE_COMPILER) -std=c++17 $(DU_HIP_COMPILE_FLAGS) -o $@ $(abspath $<) \
		$(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)

$(OBJDIR)/device_ir.o: device_ir.hip $(KERNEL_BUILD_DEPS) $(KERNEL_CONFIG_STAMP)
	@mkdir -p $(OBJDIR)
	@echo "Compiling device_ir.hip (DU)"
	@$(DEVICE_COMPILER) -std=c++17 $(DU_HIP_COMPILE_FLAGS) -o $@ $(abspath $<) \
		$(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)

$(KERNEL_CONFIG_STAMP): kernel_config_force
	@mkdir -p $(OBJDIR)
	@printf '%s\n' '$(KERNEL_CONFIG)' | cmp -s - $@ || \
	  printf '%s\n' '$(KERNEL_CONFIG)' > $@

# DU has no separate device-link step. DUSHMEM ships device code in
# libdushmem_device.a, which DEVICE_LINK passes to the final link as a plain
# input file so amdgcn-link can resolve dushmemi_* symbols. The device_api
# unittest Makefile still lists dlink_*.o as prerequisites when USE_SHMEM=1,
# so emit empty placeholder objects to satisfy those build dependencies.
.PHONY: dlink.o dlink_api.o dlink_ir.o
dlink.o: $(OBJDIR)/dlink.o
dlink_api.o: $(OBJDIR)/dlink_api.o
dlink_ir.o: $(OBJDIR)/dlink_ir.o
$(OBJDIR)/dlink.o $(OBJDIR)/dlink_api.o $(OBJDIR)/dlink_ir.o:
	@mkdir -p $(OBJDIR)
	@echo "Compiling empty dlink placeholder (DU, no device-link step)"
	@echo "" | $(DEVICE_COMPILER) -x c -c - -o $@

clean:
	@rm -rf $(BUILDDIR)


# Absolute source paths let consumer Makefiles include these dependencies too.
-include $(OBJDIR)/device_api.d $(OBJDIR)/device_ir.d

$(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o: \
    ../include/device_signal_test_layout.h ../include/device_api.h ../include/device_ir.h
