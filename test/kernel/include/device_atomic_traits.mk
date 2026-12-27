# Standalone, single-device probe. No FlagCX/CCL library or MPI required.
ATOMIC_PROBE := $(BINDIR)/test_device_api_traits
ATOMIC_OBJ := $(OBJDIR)/device_atomic_traits.o
.PHONY: device_api_traits_build device_api_traits_run atomic_config_force
device_api_traits_build: $(ATOMIC_PROBE)
device_api_traits_run: device_api_traits_build
	@$(ATOMIC_PROBE)

# A missing intermediate may still have a config left by a previous build.
atomic_changed = $(if $(wildcard $(1)),$(call test_config_changed,$(1),$(2)),$(1))

# MUSA tracks its separate device image and host embedding in its Makefile.
ifneq ($(KERNEL_PLATFORM),musa)
ATOMIC_COMPILE := $(DEVICE_COMPILER) $(filter-out -fgpu-rdc,$(DEVICE_COMPILE_FLAG)) \
    $(if $(filter du,$(KERNEL_PLATFORM)),-x hip) $(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
ifneq ($(call atomic_changed,$(ATOMIC_OBJ),$(ATOMIC_COMPILE)),)
$(ATOMIC_OBJ) $(ATOMIC_PROBE): atomic_config_force
endif
$(ATOMIC_OBJ): ../include/device_atomic_traits.cu Makefile ../include/device_atomic_traits.mk
	@mkdir -p $(OBJDIR)
	@$(RM) $@.config
	$(ATOMIC_COMPILE) -o $@ $<
	@$(call test_config_save,$(ATOMIC_COMPILE))
-include $(ATOMIC_OBJ:.o=.d)
endif

ATOMIC_LINK_FLAGS := -L$(DEVICE_LIB) -Wl,-rpath,$(DEVICE_LIB) $(filter-out -lcuda -lmusa,$(DEVICE_LINK))
# Include the input configuration for separate make invocations that rebuild
# the object and link within the same filesystem timestamp.
ATOMIC_LINK_CONFIG := $(ATOMIC_COMPILE) $(CXX) $(ATOMIC_LINK_FLAGS)
ifneq ($(call test_config_changed,$(ATOMIC_PROBE),$(ATOMIC_LINK_CONFIG)),)
$(ATOMIC_PROBE): atomic_config_force
endif
$(ATOMIC_PROBE): $(ATOMIC_OBJ) ../include/device_atomic_traits.mk
	@mkdir -p $(BINDIR)
	@$(RM) $@.config
	$(CXX) -o $@ $< $(ATOMIC_LINK_FLAGS)
	@$(call test_config_save,$(ATOMIC_LINK_CONFIG))
