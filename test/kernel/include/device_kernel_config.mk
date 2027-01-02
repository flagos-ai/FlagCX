# Include after the source prerequisites so $< remains the source file.
# Each kernel may be requested independently by a recursive build.
.DELETE_ON_ERROR:
native_objects := $(addprefix $(OBJDIR)/,device_api.o device_ir.o)
native_changed := $(call test_config_changed,$(native_objects),$(KERNEL_CONFIG))
$(native_objects): $(filter-out %.d,$(MAKEFILE_LIST))
.PHONY: native_config_force
ifneq ($(native_changed),)
$(native_changed): native_config_force
endif
