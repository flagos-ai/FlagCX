# Standalone, single-device probe. No FlagCX/CCL library or MPI required.
ATOMIC_PROBE := $(BINDIR)/test_device_api_traits
ATOMIC_OBJ := $(OBJDIR)/device_atomic_traits.o
.PHONY: device_api_traits_build device_api_traits_run atomic_config_force
device_api_traits_build: $(ATOMIC_PROBE)
device_api_traits_run: device_api_traits_build
	@$(ATOMIC_PROBE)

# MUSA tracks its separate device image and host embedding in its Makefile.
ifneq ($(KERNEL_PLATFORM),musa)
ATOMIC_COMPILE := $(DEVICE_COMPILER) $(filter-out -fgpu-rdc,$(DEVICE_COMPILE_FLAG)) \
    $(if $(filter du,$(KERNEL_PLATFORM)),-x hip) $(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
ifneq ($(call test_config_changed,$(ATOMIC_OBJ),$(ATOMIC_COMPILE)),)
$(ATOMIC_OBJ): atomic_config_force
endif
$(ATOMIC_OBJ): ../include/device_atomic_traits.cu Makefile ../include/device_atomic_traits.mk
	@mkdir -p $(OBJDIR)
	@$(RM) $@.config
	$(ATOMIC_COMPILE) -o $@ $<
	@$(call test_config_save,$(ATOMIC_COMPILE))
-include $(ATOMIC_OBJ:.o=.d)
endif

ATOMIC_LINK_FLAGS := -L$(DEVICE_LIB) -Wl,-rpath,$(DEVICE_LIB) $(filter-out -lcuda -lmusa,$(DEVICE_LINK))
.PHONY: config_check
atomic_link = $(CXX) -o $@ $< $(ATOMIC_LINK_FLAGS)
$(ATOMIC_PROBE): $(ATOMIC_OBJ) ../include/device_atomic_traits.mk config_check
	@mkdir -p $(BINDIR)
	$(call test_cached_step,$(atomic_link) $(call test_generations,$<),$(atomic_link))
