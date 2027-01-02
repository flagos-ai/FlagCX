# test/kernel/enflame/Makefile
# Enflame GCU/TOPS kernel compilation for test binaries.
#
# Mirrors test/kernel/nvidia/Makefile. The differences are all consequences of
# topscc replacing nvcc:
#   * sources are .tops (makefiles/enflame.mk: DEVICE_FILE_EXTENSION := tops)
#   * there is no DEVICE_COMPILER_GENCODE — the arch flags live in
#     DEVICE_COMPILE_FLAG (`-arch gcu400 -arch gcu410`)
#   * there is no device-link step, so the dlink* targets stay unimplemented

include ../../make.inc

ifneq ($(MAKECMDGOALS),clean)
ifneq ($(DEVICE_API_BACKEND),ccl)
$(error Enflame device kernels require DEVICE_API_BACKEND=ccl)
endif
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

.PHONY: all clean device_api.o device_ir.o dlink.o dlink_api.o dlink_ir.o \
        dlink_shmem_test.o nvshmem_adaptor_kernel.o

all: $(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o

device_api.o: $(OBJDIR)/device_api.o
device_ir.o: $(OBJDIR)/device_ir.o

# A plain (non-rdc) topscc object already carries a self-contained
# .tops_fatbin, so no separate device-link pass is required — that is exactly
# what makefiles/enflame.mk records with DEVICE_NEEDS_DLINK := 0. The flags
# therefore come straight from DEVICE_COMPILE_FLAG
# (-c -std=c++17 -O3 -fPIC -MMD -MP -arch gcu400 -arch gcu410) rather than
# being spelled out per rule as on CUDA.
$(OBJDIR)/device_api.o: device_api.tops
	@mkdir -p $(OBJDIR)
	@$(RM) $@.config
	@echo "Compiling device_api.tops (Enflame/TOPS)"
	@$(DEVICE_COMPILER) $(DEVICE_COMPILE_FLAG) -Wno-deprecated-declarations -o $@ $< \
		$(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
	@$(call test_config_save,$(KERNEL_CONFIG))

$(OBJDIR)/device_ir.o: device_ir.tops
	@mkdir -p $(OBJDIR)
	@$(RM) $@.config
	@echo "Compiling device_ir.tops (Enflame/TOPS)"
	@$(DEVICE_COMPILER) $(DEVICE_COMPILE_FLAG) -Wno-deprecated-declarations -o $@ $< \
		$(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
	@$(call test_config_save,$(KERNEL_CONFIG))

# Not available on Enflame:
#   * dlink*      — device code is self-contained in device_api.o / device_ir.o
#                   (see above). Running topscc -dlink would also be wrong: it
#                   is an alias for --tops-device-lib and consumes the next
#                   argument, which is why enflame.mk sets DEVICE_NEEDS_DLINK
#                   to 0. KLX refuses the same targets for the same reason.
#   * nvshmem_*   — the ECCL backend does not provide NVSHMEM.
dlink.o dlink_api.o dlink_ir.o dlink_shmem_test.o nvshmem_adaptor_kernel.o:
	@echo "Enflame: '$@' is not available (device code is self-contained in device_api.o / device_ir.o; shmem is unsupported)." >&2
	@false

-include $(OBJDIR)/device_api.d
-include $(OBJDIR)/device_ir.d

clean:
	@rm -rf $(BUILDDIR)

$(OBJDIR)/device_ir.o: ../include/device_ir_barrier.cuh

KERNEL_CONFIG := $(DEVICE_COMPILER) $(DEVICE_COMPILE_FLAG) $(ALL_INCLUDES) $(ADAPTOR_DEFINE)
include ../include/device_kernel_config.mk
