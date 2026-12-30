# test/kernel/du/Makefile
# DU platform kernel compilation for test binaries.

include ../../make.inc
.DELETE_ON_ERROR:

PLATFORM_INCLUDES := -I$(PLATFORM_IR_DIR)

ALL_INCLUDES := $(FLAGCX_INCLUDES) \
    -I$(PROJECT_ROOT)/flagcx/adaptor/include/device_api \
    -I$(PROJECT_ROOT)/bindings/ir \
    -I$(PROJECT_ROOT)/test/kernel/include \
    $(PLATFORM_INCLUDES) \
    $(CCL_INCLUDE) \
    $(DEVICE_INCLUDE) \
    $(SHMEM_INCLUDE)

DU_HIP_COMPILE_FLAGS := -c -fgpu-rdc -fPIC -MMD -MP

KERNEL_BUILD_DEPS := Makefile ../../make.inc $(PROJECT_ROOT)/makefiles/du.mk

# Default and DUSHMEM share filenames, but the two objects can be
# requested separately. Record each object's successful configuration.
KERNEL_CONFIG = $(DEVICE_COMPILER) -std=c++17 $(DU_HIP_COMPILE_FLAGS) \
    $(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
.PHONY: kernel_config_force
DU_CHANGED := $(call test_config_changed,$(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o,$(KERNEL_CONFIG))

.PHONY: all clean device_api.o device_ir.o

all: $(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o

device_api.o: $(OBJDIR)/device_api.o
device_ir.o: $(OBJDIR)/device_ir.o
$(OBJDIR)/device_api.o: device_api.hip $(KERNEL_BUILD_DEPS)
	@mkdir -p $(OBJDIR)
	@$(RM) $@.config
	@echo "Compiling device_api.hip (DU)"
	@$(DEVICE_COMPILER) -std=c++17 $(DU_HIP_COMPILE_FLAGS) -o $@ $(abspath $<) \
		$(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
	@$(call test_config_save,$(KERNEL_CONFIG))

$(OBJDIR)/device_ir.o: device_ir.hip $(KERNEL_BUILD_DEPS)
	@mkdir -p $(OBJDIR)
	@$(RM) $@.config
	@echo "Compiling device_ir.hip (DU)"
	@$(DEVICE_COMPILER) -std=c++17 $(DU_HIP_COMPILE_FLAGS) -o $@ $(abspath $<) \
		$(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
	@$(call test_config_save,$(KERNEL_CONFIG))

ifneq ($(DU_CHANGED),)
$(DU_CHANGED): kernel_config_force
endif

# DU has no separate device-link step. DUSHMEM ships device code in
# libdushmem_device.a, which DEVICE_LINK passes to the final link as a plain
# input file so amdgcn-link can resolve dushmemi_* symbols. The device_api
# unittest Makefile still lists dlink_*.o as prerequisites when DEVICE_API_BACKEND=shmem,
# so emit empty placeholder objects to satisfy those build dependencies.
.PHONY: dlink.o dlink_api.o dlink_ir.o
dlink.o: $(OBJDIR)/dlink.o
dlink_api.o: $(OBJDIR)/dlink_api.o
dlink_ir.o: $(OBJDIR)/dlink_ir.o
DU_PLACEHOLDERS := $(OBJDIR)/dlink.o $(OBJDIR)/dlink_api.o $(OBJDIR)/dlink_ir.o
DU_LINK_CHANGED := $(call test_config_changed,$(DU_PLACEHOLDERS),$(DEVICE_COMPILER))
ifneq ($(DU_LINK_CHANGED),)
$(DU_LINK_CHANGED): kernel_config_force
endif
$(DU_PLACEHOLDERS):
	@$(RM) $@.config
	@mkdir -p $(OBJDIR)
	@echo "Compiling empty dlink placeholder (DU, no device-link step)"
	@echo "" | $(DEVICE_COMPILER) -x c -c - -o $@
	@$(call test_config_save,$(DEVICE_COMPILER))

clean:
	@rm -rf $(BUILDDIR)


# Absolute source paths let consumer Makefiles include these dependencies too.
-include $(OBJDIR)/device_api.d $(OBJDIR)/device_ir.d

$(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o: \
    ../include/device_signal_test_layout.h ../include/device_api.h ../include/device_ir.h

include ../include/device_kernel_dependencies.mk

include ../include/device_atomic_traits.mk
