# Ascend (CANN) Device API kernel compilation.
#
# Flags mirror makefiles/ascend.mk's DEVICE_COMPILE_FLAG, which was validated on
# Ascend 910C (CANN 9.1.0-beta.3):
#   bisheng -x asc --npu-soc=Ascend910_9382 --cce-auto-infer-kernel-type=false
#       -c f.asc -o f.o                                   -> rc=0
# --npu-soc takes the runtime-reported soc name (aclrtGetSocName()); the
# --npu-arch and --cce-soc-version spellings are rejected by this toolchain.

include ../../make.inc
.DELETE_ON_ERROR:

ALL_INCLUDES := $(FLAGCX_INCLUDES) \
	-I$(PROJECT_ROOT)/flagcx/adaptor/include/device_api \
	-I$(PROJECT_ROOT)/bindings/ir \
	-I$(PROJECT_ROOT)/test/kernel/include \
	$(CCL_INCLUDE) \
	$(DEVICE_INCLUDE) \
	$(SHMEM_INCLUDE)

# -DNDEBUG is load-bearing on this pass, not hygiene: probe r141 measured
# that assert() in the instantiated shared templates (default_comm_traits.h
# :1525/:1621, the barrier index checks) lowers to a __assert_fail call that
# has no matching declaration on the bisheng aicore pass - four
# "no matching function for call to '__assert_fail'" errors, one per assert
# site per compilation pass, with everything else about the include chain
# clean. Other vendor passes bind their libc's assert normally, so the flag
# lives in this file only, and the checks these asserts encode stay enforced
# by the host side of every test that reads the results buffers back.
ASCEND_TEST_FLAGS := -x asc --npu-soc=$(ASCEND_SOC) \
	--cce-auto-infer-kernel-type=false -std=c++17 -O2 -c -fPIC \
	-DFLAGCX_ASCEND_DEVICE_COMPILE=1 -DNDEBUG

.PHONY: all clean device_api.o device_ir.o gdr_visibility.o dlink.o \
	dlink_api.o dlink_ir.o

ASCEND_OBJECTS := $(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o
all: $(ASCEND_OBJECTS)

ifeq ($(DEVICE_API_BACKEND),shmem)
$(ASCEND_OBJECTS): ../include/flush_completion.h ../include/shmem_flush_completion.h
endif

device_api.o: $(OBJDIR)/device_api.o
device_ir.o: $(OBJDIR)/device_ir.o

# The probe has its own host entry point. Keep it out of the MPI test objects.
ifneq ($(filter device_api_traits% %/test_device_api_traits,$(MAKECMDGOALS)),)
ifneq ($(DEVICE_API_BACKEND),shmem)
$(error Ascend traits tests require DEVICE_API_BACKEND=shmem)
endif
endif

.PHONY: device_api_traits_build device_api_traits_run
device_api_traits_build: $(BINDIR)/test_device_api_traits
device_api_traits_run: $(BINDIR)/test_device_api_traits
	$<

ASCEND_CONFIG := $(DEVICE_COMPILER) $(ASCEND_TEST_FLAGS) $(ALL_INCLUDES) \
	-DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
TRAITS_OBJ := $(OBJDIR)/device_api_traits.o
# A rapid SoC switch can give the rebuilt object and old binary the same mtime.
TRAITS_CONFIG := $(ASCEND_CONFIG) $(CXX) $(CXXFLAGS) $(DEVICE_LINK)
TRAITS_HEADERS := $(wildcard $(PROJECT_ROOT)/flagcx/adaptor/include/device_api/*.h) \
    $(PROJECT_ROOT)/flagcx/adaptor/include/device_utils.h \
    $(PROJECT_ROOT)/flagcx/core/include/mem_alloc_provenance.h \
    $(PROJECT_ROOT)/flagcx/service/include/shmutils.h \
    $(wildcard $(PROJECT_ROOT)/flagcx/include/flagcx*.h)
ifneq ($(call test_config_changed,$(BINDIR)/test_device_api_traits,$(TRAITS_CONFIG)),)
$(BINDIR)/test_device_api_traits: ascend_config_force
endif
$(TRAITS_OBJ): $(TRAITS_HEADERS)
$(BINDIR)/test_device_api_traits: $(TRAITS_OBJ) $(MAKEFILE_LIST)
	@mkdir -p $(BINDIR)
	@rm -f $@.config
	@$(CXX) $(CXXFLAGS) $< -o $@ $(DEVICE_LINK)
	@$(call test_config_save,$(TRAITS_CONFIG))

# The IPC and SHMEM passes share filenames. Each object can be requested
# independently, so compare it against its own last successful build.
ASCEND_CHANGED := $(call test_config_changed,$(ASCEND_OBJECTS) $(TRAITS_OBJ),$(ASCEND_CONFIG))
.PHONY: ascend_config_force
ifneq ($(ASCEND_CHANGED),)
$(ASCEND_CHANGED): ascend_config_force
endif

# Device IR launchers for test_device_ir_unified_intra (S16-S25 under the
# cann-shmem build; the file itself records why S19-S25 stay undefined on
# the IPC pass). Same flags as the device_api
# object: the bisheng pass links the device image inside -c, so an
# undefined trap reference fails HERE, not at test link.
$(OBJDIR)/device_ir.o: ../include/device_signal_test_layout.h
ifeq ($(DEVICE_API_BACKEND),shmem)
$(ASCEND_OBJECTS): $(PROJECT_ROOT)/flagcx/adaptor/include/device_api/aclshmem_state_layout.h \
    $(PROJECT_ROOT)/flagcx/adaptor/include/device_api/aclshmem_comm_traits.h \
    $(PROJECT_ROOT)/flagcx/include/flagcx_ascend_counter.h
endif

$(ASCEND_OBJECTS) $(TRAITS_OBJ): $(OBJDIR)/%.o: %.asc Makefile ../../make.inc $(PROJECT_ROOT)/makefiles/ascend.mk
	@mkdir -p $(OBJDIR)
	@echo "Compiling $< (Ascend/CANN)"
	@rm -f $@.config
	@$(DEVICE_COMPILER) $(ASCEND_TEST_FLAGS) -o $@ $< $(ALL_INCLUDES) \
		-DCOMPILE_KERNEL $(ADAPTOR_DEFINE) || { status=$$?; rm -f $@; exit $$status; }
	@$(call test_config_save,$(ASCEND_CONFIG))

# Not implemented on Ascend yet, and requested only by suites that this
# platform does not run. Fail loudly instead of producing an empty object.
gdr_visibility.o:
	@echo "Ascend: $@ is not implemented (GDR visibility belongs to the" \
		"peer-memory stage)" && false

# bisheng embeds the device image in each object (.aicore_binary section), so
# there is no separate device-link product.
dlink.o dlink_api.o dlink_ir.o:
	@echo "Ascend/CANN embeds the device image in each object; no dlink object is needed"

clean:
	@rm -rf $(BUILDDIR)
