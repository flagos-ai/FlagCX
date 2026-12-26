# Standalone, single-device probe. No FlagCX/CCL library or MPI required.
ATOMIC_PROBE := $(BINDIR)/test_device_api_traits
ATOMIC_OBJ := $(OBJDIR)/device_atomic_traits.o
.PHONY: device_api_traits_build device_api_traits_run
device_api_traits_build: $(ATOMIC_PROBE)
device_api_traits_run: device_api_traits_build
	@$(ATOMIC_PROBE)

# MUSA uses the platform's normal separate device image and embedding rules.
ifneq ($(KERNEL_PLATFORM),musa)
$(ATOMIC_OBJ): ../include/device_atomic_traits.cu Makefile ../include/device_atomic_traits.mk
	@mkdir -p $(OBJDIR)
	$(DEVICE_COMPILER) $(filter-out -fgpu-rdc,$(DEVICE_COMPILE_FLAG)) $(if $(filter du,$(KERNEL_PLATFORM)),-x hip) \
	    $(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE) -o $@ $<
endif
-include $(ATOMIC_OBJ:.o=.d)
$(ATOMIC_PROBE): $(ATOMIC_OBJ) ../include/device_atomic_traits.mk
	@mkdir -p $(BINDIR)
	$(CXX) -o $@ $< -L$(DEVICE_LIB) -Wl,-rpath,$(DEVICE_LIB) $(filter-out -lcuda -lmusa,$(DEVICE_LINK))
