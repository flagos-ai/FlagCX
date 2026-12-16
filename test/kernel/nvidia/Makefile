# test/kernel/nvidia/Makefile
# NVIDIA CUDA kernel compilation for test binaries.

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

# NVSHMEM requires relocatable device code (-dc) + device-link step
ifeq ($(USE_SHMEM), 1)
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

# One translation unit; embed the requested PTX for driver JIT as well as cubins.
$(BINDIR)/test_device_api_traits: device_api_traits.cu Makefile
	@mkdir -p $(BINDIR)
	@$(DEVICE_COMPILER) -std=c++17 -rdc=false $(DEVICE_COMPILER_GENCODE) -o $@ $< \
		-MMD -MP -MF $@.d -MT $@ \
		$(ALL_INCLUDES) -DUSE_NVIDIA_ADAPTOR -DFLAGCX_FORCE_DEFAULT_PATH \
		-DFLAGCX_COMM_TRAITS_DEFAULT -DCOMPILE_KERNEL

-include $(BINDIR)/test_device_api_traits.d

.PHONY: device_api_traits_build device_api_traits_run
device_api_traits_build: $(BINDIR)/test_device_api_traits
	@python3 check_async_copy.py --compiler "$(DEVICE_COMPILER)" --gencode="$(DEVICE_COMPILER_GENCODE)" -- $(ALL_INCLUDES)

device_api_traits: device_api_traits_build
	@$(BINDIR)/test_device_api_traits
	@$(MAKE) --no-print-directory device_api_traits_local_rejection

# A device trap invalidates its CUDA context. Test each entry in a new process.
.PHONY: device_api_traits_local_rejection
device_api_traits_local_rejection: $(BINDIR)/test_device_api_traits
	@$< --reject-local-bytes
	@$< --reject-local-shaped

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
device_api_gda.o: $(OBJDIR)/device_api_gda.o
$(OBJDIR)/device_api_gda.o: device_api_gda.cu ../include/net_gda_test.h
	@mkdir -p $(OBJDIR)
	@$(DEVICE_COMPILER) -std=c++17 $(DEVICE_COMPILER_GENCODE) -c -o $@ $(abspath $<) \
	    -MMD -MP -MF $@.d -MT $@ \
	    $(ALL_INCLUDES) $(ADAPTOR_DEFINE) -DCOMPILE_KERNEL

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
	@$(DEVICE_COMPILER) -std=c++17 $(DEVICE_COMPILER_GENCODE) $(NVCC_RDC_FLAG) -o $@ $< \
		$(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)

$(OBJDIR)/device_ir.o: device_ir.cu
	@mkdir -p $(OBJDIR)
	@echo "Compiling device_ir.cu (CUDA)"
	@$(DEVICE_COMPILER) -std=c++17 $(DEVICE_COMPILER_GENCODE) $(NVCC_RDC_FLAG) -o $@ $< \
		$(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)

# The same objects serve Proxy, NCCL and GDA builds. Invalidate them when
# compiler flags, SDK paths or the selected backend change.
DEVICE_CONFIG_STAMP := $(OBJDIR)/.device_config
.PHONY: device_config_force
$(DEVICE_CONFIG_STAMP): device_config_force
	@mkdir -p $(OBJDIR)
	@printf '%s\n' '$(DEVICE_COMPILER) $(DEVICE_COMPILER_GENCODE) $(NVCC_RDC_FLAG) $(ALL_INCLUDES) $(ADAPTOR_DEFINE)' | cmp -s - $@ || \
	  printf '%s\n' '$(DEVICE_COMPILER) $(DEVICE_COMPILER_GENCODE) $(NVCC_RDC_FLAG) $(ALL_INCLUDES) $(ADAPTOR_DEFINE)' > $@

$(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o: $(DEVICE_CONFIG_STAMP)

$(OBJDIR)/nvshmem_adaptor_kernel.o: nvshmem_adaptor_kernel.cu
	@mkdir -p $(OBJDIR)
	@echo "Compiling nvshmem_adaptor_kernel.cu (CUDA)"
	@$(DEVICE_COMPILER) -std=c++17 $(DEVICE_COMPILER_GENCODE) -dc -o $@ $< \
		$(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE) \
		-DFLAGCX_COMM_TRAITS_SHMEM -DUSE_NVIDIA_ADAPTOR

# Device-link targets (NVSHMEM only)
ifeq ($(USE_SHMEM), 1)
SHMEM_DEVICE_LIB := $(SHMEM_HOME)/lib/libnvshmem_device.a

$(OBJDIR)/dlink_api.o: $(OBJDIR)/device_api.o
	@echo "Device-linking device_api (NVSHMEM)"
	@$(DEVICE_COMPILER) $(DEVICE_COMPILER_GENCODE) -dlink -o $@ $^ \
		$(SHMEM_DEVICE_LIB) -lcudart -lcudadevrt

$(OBJDIR)/dlink_ir.o: $(OBJDIR)/device_ir.o
	@echo "Device-linking device_ir (NVSHMEM)"
	@$(DEVICE_COMPILER) $(DEVICE_COMPILER_GENCODE) -dlink -o $@ $^ \
		$(SHMEM_DEVICE_LIB) -lcudart -lcudadevrt

$(OBJDIR)/dlink.o: $(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o
	@echo "Device-linking all (NVSHMEM)"
	@$(DEVICE_COMPILER) $(DEVICE_COMPILER_GENCODE) -dlink -o $@ $^ \
		$(SHMEM_DEVICE_LIB) -lcudart -lcudadevrt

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
$(OBJDIR)/device_api_gda.o $(OBJDIR)/gda_proxy_benchmark.o: $(DEVICE_CONFIG_STAMP)
-include $(OBJDIR)/device_api_gda.o.d
-include $(OBJDIR)/gda_proxy_benchmark.o.d
endif
$(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o: \
    ../include/device_signal_test_layout.h ../include/device_api.h ../include/device_ir.h
