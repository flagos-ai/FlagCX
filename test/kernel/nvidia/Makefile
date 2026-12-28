# test/kernel/nvidia/Makefile
# NVIDIA CUDA kernel compilation for test binaries.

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

# NVSHMEM requires relocatable device code (-dc) + device-link step
ifeq ($(DEVICE_API_BACKEND),shmem)
NVCC_RDC_FLAG := -dc
else
NVCC_RDC_FLAG := -c
endif

.PHONY: all clean device_api.o device_ir.o gdr_visibility.o nvshmem_adaptor_kernel.o dlink.o dlink_api.o dlink_ir.o device_api_traits

all: $(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o

device_api.o: $(OBJDIR)/device_api.o
device_ir.o: $(OBJDIR)/device_ir.o
gdr_visibility.o: $(OBJDIR)/gdr_visibility.o
nvshmem_adaptor_kernel.o: $(OBJDIR)/nvshmem_adaptor_kernel.o

ifneq ($(filter device_api_traits% device_api_public_header %/test_device_api_traits,$(MAKECMDGOALS)),)
ifneq ($(DEVICE_API_BACKEND),default)
$(error NVIDIA traits tests require DEVICE_API_BACKEND=default)
endif
endif
TRAITS_CXX_STD ?= c++17
TRAITS_FLAGS := -std=$(TRAITS_CXX_STD) -rdc=false $(DEVICE_COMPILER_GENCODE) \
    $(ALL_INCLUDES) $(ADAPTOR_DEFINE) -DCOMPILE_KERNEL
ifeq ($(TRAITS_CXX_STD),c++11)
TRAITS_FLAGS += --diag-error 2912 -Xcompiler=-Werror -DFLAGCX_CHECK_CXX11
endif

.PHONY: device_api_public_header
device_api_public_header:
	@mkdir -p $(OBJDIR)
	@$(DEVICE_COMPILER) $(TRAITS_FLAGS) -c device_api_public_header.cu -o $(OBJDIR)/device_api_public_header.o

# Rapid provider switches can share a timestamp. Compare the flags of the
# last successful link directly, as for the device objects below.
TRAITS_CONFIG := $(DEVICE_COMPILER) $(TRAITS_FLAGS)
ifneq ($(call test_config_changed,$(BINDIR)/test_device_api_traits,$(TRAITS_CONFIG)),)
$(BINDIR)/test_device_api_traits: device_config_force
endif

# One translation unit; embed the requested PTX for driver JIT as well as cubins.
$(BINDIR)/test_device_api_traits: device_api_traits.cu Makefile
	@mkdir -p $(BINDIR)
	@rm -f $@.config
	@$(DEVICE_COMPILER) $(TRAITS_FLAGS) -o $@ $< -MMD -MP -MF $@.d -MT $@
	@$(call test_config_save,$(TRAITS_CONFIG))

-include $(BINDIR)/test_device_api_traits.d

.PHONY: device_api_traits_build device_api_traits_run
device_api_traits_build: $(BINDIR)/test_device_api_traits
	@set -eu; dir=$$(mktemp -d); trap 'rm -rf "$$dir"' EXIT; \
	printf '%s\n' '#include "device_api/flagcx_device.h"' \
	  'static_assert(sizeof(flagcxCoopTile<TEST_WIDTH>) > 0, "tile");' > "$$dir/tile.cu"; \
	for width in 8 0 3 64; do \
	  if $(DEVICE_COMPILER) $(TRAITS_FLAGS) -c -DTEST_WIDTH=$$width \
	      "$$dir/tile.cu" -o "$$dir/tile.o" > "$$dir/log" 2>&1; then \
	    [ "$$width" = 8 ] || { echo "Unexpected success for Tile<$$width>"; exit 1; }; \
	  elif [ "$$width" = 8 ] || ! grep -Fq 'N must be power of 2 and <= simtWidth' "$$dir/log"; then \
	    cat "$$dir/log" >&2; exit 1; \
	  fi; \
	done
	@python3 check_async_copy.py --compiler "$(DEVICE_COMPILER)" --gencode="$(DEVICE_COMPILER_GENCODE)" -- $(ALL_INCLUDES)

device_api_traits: device_api_traits_build
	@$(BINDIR)/test_device_api_traits
	@$(MAKE) --no-print-directory device_api_traits_local_rejection

# A device trap invalidates its CUDA context. Test each entry in a new process.
.PHONY: device_api_traits_local_rejection
device_api_traits_local_rejection: $(BINDIR)/test_device_api_traits
	@$< --reject-local-bytes
	@$< --reject-local-shaped
	@set -e; for group in mask low high block span any external $(if $(filter 1,$(USE_XPUNETIO)),missing negative past); do \
	  timeout -k 10s 60s $< --reject-broadcast $$group; \
	done; \
	for group in block span any external; do \
	  timeout -k 10s 60s $< --reject-reduce $$group; \
	done

device_api_traits_run: $(BINDIR)/test_device_api_traits
ifeq ($(TRAITS_FORCE_JIT),1)
	@$(DEVICE_HOME)/bin/cuobjdump -lptx $< | grep -q '^PTX file'
	@CUDA_FORCE_PTX_JIT=1 $< $(EXPECT_ARCH)
else
	@$< $(EXPECT_ARCH)
endif

# Exercise both kernel images on the same Hopper GPU. An explicit expected
# __CUDA_ARCH__ detects accidental reuse of a binary built for another target.
.PHONY: device_api_traits_gpu_ci
device_api_traits_gpu_ci: device_api_traits_run device_api_traits_local_rejection
	@set -e; cc=$$($(BINDIR)/test_device_api_traits --device-cc); \
	if [ "$$cc" = 90 ]; then \
	  if $(DEVICE_COMPILER) --list-gpu-code | grep -qx sm_90; then \
	    $(MAKE) device_api_traits_run BUILDDIR=$(BUILDDIR)/native90 \
	      DEVICE_COMPILER_GENCODE='-gencode=arch=compute_90,code=sm_90' EXPECT_ARCH=900; \
	  fi; \
	  if $(DEVICE_COMPILER) --list-gpu-arch | grep -qx compute_80; then \
	    $(MAKE) device_api_traits_run BUILDDIR=$(BUILDDIR)/jit80 \
	      DEVICE_COMPILER_GENCODE='-gencode=arch=compute_80,code=compute_80' TRAITS_FORCE_JIT=1 EXPECT_ARCH=800; \
	  else echo "SKIP compute_80 JIT: unavailable in this toolkit"; fi; \
	fi

# The independent GDA program owns both synthetic GPU and MPI/NIC tests.
ifeq ($(USE_XPUNETIO),1)
.PHONY: device_api_gda.o gda_device_tests gda_proxy_benchmark.o
gda_proxy_benchmark.o: $(OBJDIR)/gda_proxy_benchmark.o
$(OBJDIR)/gda_proxy_benchmark.o: gda_proxy_benchmark.cu ../include/gda_proxy_benchmark.h
	@mkdir -p $(OBJDIR)
	@$(DEVICE_COMPILER) -std=c++17 $(DEVICE_COMPILER_GENCODE) -c -o $@ $(abspath $<) \
	    -MMD -MP -MF $@.d -MT $@ \
	    $(ALL_INCLUDES) $(ADAPTOR_DEFINE) -DCOMPILE_KERNEL
	@$(call test_config_save,$(DEVICE_CONFIG))
device_api_gda.o: $(OBJDIR)/device_api_gda.o
$(OBJDIR)/device_api_gda.o: device_api_gda.cu ../include/net_gda_test.h
	@mkdir -p $(OBJDIR)
	@$(DEVICE_COMPILER) -std=c++17 $(DEVICE_COMPILER_GENCODE) -c -o $@ $(abspath $<) \
	    -MMD -MP -MF $@.d -MT $@ \
	    $(ALL_INCLUDES) $(ADAPTOR_DEFINE) -DCOMPILE_KERNEL
	@$(call test_config_save,$(DEVICE_CONFIG))

# Keep the existing entry point, delegating to the single GDA executable.
gda_device_tests:
	@$(MAKE) -C ../../unittest/device_api gda-device-tests
endif

$(OBJDIR)/gdr_visibility.o: gdr_visibility.cu \
	../include/gdr_visibility_test.h \
	../include/gdr_visibility_test_kernel.cuh
	@mkdir -p $(OBJDIR)
	@echo "Compiling gdr_visibility.cu (CUDA-compatible)"
	@$(DEVICE_COMPILER) -std=c++17 $(DEVICE_COMPILER_GENCODE) -c -o $@ $< \
		$(ALL_INCLUDES) $(ADAPTOR_DEFINE)

$(OBJDIR)/device_api.o: device_api.cu
	@mkdir -p $(OBJDIR)
	@echo "Compiling device_api.cu (CUDA)"
	@rm -f $@.d $@.d.tmp
	@$(DEVICE_COMPILER) -std=c++17 $(DEVICE_COMPILER_GENCODE) $(NVCC_RDC_FLAG) \
		-MMD -MP -MF $@.d.tmp -MT $@ -o $@ $< \
		$(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
	@mv -f $@.d.tmp $@.d
	@$(call test_config_save,$(DEVICE_CONFIG))

# Also upgrade objects built before depfile tracking. Failed compiles leave
# the depfile absent, so the next invocation retries the producer.
ifeq ($(wildcard $(OBJDIR)/device_api.o.d),)
.PHONY: device_api_dep_force
$(OBJDIR)/device_api.o: device_api_dep_force
endif
-include $(OBJDIR)/device_api.o.d

$(OBJDIR)/device_ir.o: device_ir.cu
	@mkdir -p $(OBJDIR)
	@echo "Compiling device_ir.cu (CUDA)"
	@$(DEVICE_COMPILER) -std=c++17 $(DEVICE_COMPILER_GENCODE) $(NVCC_RDC_FLAG) -o $@ $< \
		$(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
	@$(call test_config_save,$(DEVICE_CONFIG))

# Each target may be rebuilt independently by a performance or unit test.
.PHONY: device_config_force
DEVICE_CONFIG := $(DEVICE_COMPILER) $(DEVICE_COMPILER_GENCODE) $(NVCC_RDC_FLAG) $(ALL_INCLUDES) $(ADAPTOR_DEFINE)
DEVICE_OBJECTS := $(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o
ifeq ($(USE_XPUNETIO),1)
DEVICE_OBJECTS += $(OBJDIR)/device_api_gda.o $(OBJDIR)/gda_proxy_benchmark.o
endif
DEVICE_CHANGED := $(call test_config_changed,$(DEVICE_OBJECTS),$(DEVICE_CONFIG))
ifneq ($(DEVICE_CHANGED),)
$(DEVICE_CHANGED): device_config_force
endif

$(OBJDIR)/nvshmem_adaptor_kernel.o: nvshmem_adaptor_kernel.cu
	@mkdir -p $(OBJDIR)
	@echo "Compiling nvshmem_adaptor_kernel.cu (CUDA)"
	@$(DEVICE_COMPILER) -std=c++17 $(DEVICE_COMPILER_GENCODE) -dc -o $@ $< \
		$(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)

# Device-link targets (NVSHMEM only)
ifeq ($(DEVICE_API_BACKEND),shmem)
SHMEM_DEVICE_LIB := $(SHMEM_HOME)/lib/libnvshmem_device.a

DLINK_CONFIG := $(DEVICE_CONFIG) $(SHMEM_DEVICE_LIB)
DLINK_OBJECTS := $(OBJDIR)/dlink_api.o $(OBJDIR)/dlink_ir.o $(OBJDIR)/dlink.o
DLINK_CHANGED := $(call test_config_changed,$(DLINK_OBJECTS),$(DLINK_CONFIG))
ifneq ($(DLINK_CHANGED),)
$(DLINK_CHANGED): device_config_force
endif
ifneq ($(filter $(OBJDIR)/device_api.o,$(DEVICE_CHANGED)),)
$(OBJDIR)/dlink_api.o $(OBJDIR)/dlink.o: device_config_force
endif
ifneq ($(filter $(OBJDIR)/device_ir.o,$(DEVICE_CHANGED)),)
$(OBJDIR)/dlink_ir.o $(OBJDIR)/dlink.o: device_config_force
endif
$(OBJDIR)/dlink_api.o: $(OBJDIR)/device_api.o
$(OBJDIR)/dlink_ir.o: $(OBJDIR)/device_ir.o
$(OBJDIR)/dlink.o: $(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o
$(DLINK_OBJECTS):
	@echo "Device-linking $(@F) (NVSHMEM)"
	@$(DEVICE_COMPILER) $(DEVICE_COMPILER_GENCODE) -dlink -o $@ $(filter-out device_config_force,$^) \
		$(SHMEM_DEVICE_LIB) -lcudart -lcudadevrt
	@$(call test_config_save,$(DLINK_CONFIG))

$(OBJDIR)/dlink_shmem_test.o: $(OBJDIR)/nvshmem_adaptor_kernel.o
	@echo "Device-linking nvshmem_adaptor_kernel (NVSHMEM)"
	@$(DEVICE_COMPILER) $(DEVICE_COMPILER_GENCODE) -dlink -o $@ $^ \
		$(SHMEM_DEVICE_LIB) -lcudart -lcudadevrt

dlink.o: $(OBJDIR)/dlink.o
dlink_api.o: $(OBJDIR)/dlink_api.o
dlink_ir.o: $(OBJDIR)/dlink_ir.o
dlink_shmem_test.o: $(OBJDIR)/dlink_shmem_test.o

all: $(OBJDIR)/dlink.o
endif

clean:
	@rm -rf $(BUILDDIR)

ifeq ($(USE_XPUNETIO),1)
-include $(OBJDIR)/device_api_gda.o.d
-include $(OBJDIR)/gda_proxy_benchmark.o.d
endif
$(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o: \
    ../include/device_signal_test_layout.h ../include/device_api.h ../include/device_ir.h

include ../include/device_kernel_dependencies.mk
