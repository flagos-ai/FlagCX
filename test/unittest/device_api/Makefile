include ../../make.inc

# The host-only unit target must use the host compiler even when the Device
# API MPI targets use HIPCC for their device objects.
HOST_CXX := $(CXX)
ifeq ($(USE_DU), 1)
CXX := $(DEVICE_COMPILER)
CXXFLAGS += -fgpu-rdc
endif

# MPI launcher configuration. Open MPI remains the default used by CI.
# Use `MPI_FLAVOR=mpich` for MPICH/Hydra (`--genv`, no root-only option).
MPI_FLAVOR ?= openmpi
MPIRUN ?= mpirun
MPI_EXTRA_ARGS ?=
ifeq ($(MPI_FLAVOR),openmpi)
MPI_ENV_FLAG := -x
MPI_ROOT_ARGS ?= --allow-run-as-root
else ifeq ($(MPI_FLAVOR),mpich)
MPI_ENV_FLAG := --genv
MPI_ROOT_ARGS ?=
else
$(error Unsupported MPI_FLAVOR '$(MPI_FLAVOR)'; use openmpi or mpich)
endif

# Shared device kernel objects (built in test/kernel/[platform]/)
DEVICE_API_OBJ := $(KERNEL_OBJ_DIR)/device_api.o
DEVICE_IR_OBJ  := $(KERNEL_OBJ_DIR)/device_ir.o

# Device-link objects (only needed for NVSHMEM). KLX selects xccl xshmem with the
# same DEVICE_API_BACKEND switch, but its device code is linked into device_api.o; on
# Ascend bisheng embeds the device image inside -c (makefiles/ascend.mk:179),
# so there is no device-link product either.
ifneq ($(filter shmemklx shmemascend,$(DEVICE_API_BACKEND)$(KERNEL_PLATFORM)),)
DLINK_API_OBJ :=
DLINK_IR_OBJ  :=
else ifeq ($(DEVICE_API_BACKEND),shmem)
DLINK_API_OBJ := $(KERNEL_OBJ_DIR)/dlink_api.o
DLINK_IR_OBJ  := $(KERNEL_OBJ_DIR)/dlink_ir.o
else
DLINK_API_OBJ :=
DLINK_IR_OBJ  :=
endif

# Shared tools object
TOOLS_SRC := $(PROJECT_ROOT)/test/tools.cc
TOOLS_OBJ := $(OBJDIR)/tools.o

# A SHMEM consumer executable owns a device-state symbol in its final device
# image. Register that state after libflagcx has initialized the host runtime.
SHMEM_SYNC_OBJ :=
ifeq ($(DEVICE_API_BACKEND)$(KERNEL_PLATFORM), shmemnvidia)
SHMEM_SYNC_SRC := $(PROJECT_ROOT)/test/unittest/shmem_adaptor/nvshmem_state_sync.cc
SHMEM_SYNC_OBJ := $(OBJDIR)/nvshmem_state_sync.o
else ifeq ($(DEVICE_API_BACKEND)$(KERNEL_PLATFORM), shmemdu)
SHMEM_SYNC_SRC := $(PROJECT_ROOT)/test/unittest/shmem_adaptor/dushmem_state_sync.cc
SHMEM_SYNC_OBJ := $(OBJDIR)/dushmem_state_sync.o
endif

# IR wrapper headers
IR_INCLUDE := -I$(PROJECT_ROOT)/bindings/ir
PLATFORM_INCLUDES := -I$(PLATFORM_IR_DIR)

# All includes. SHMEM_INCLUDE must precede any platform-bundled SHMEM headers:
# DTK ships an older DUSHMEM under $(DEVICE_HOME)/include/dushmem with a
# different (pre-qp_handle) dushmemi_transfer_* device ABI, and compiling
# against it produces symbols the static libdushmem_device.a cannot resolve.
ALL_INCLUDES := $(FLAGCX_INCLUDES) $(FIXTURE_INCLUDE) $(SHMEM_INCLUDE) \
    $(IR_INCLUDE) $(PLATFORM_INCLUDES) \
    $(KERNEL_INCLUDE) $(PERF_INCLUDE) $(MPI_INCLUDE) $(DEVICE_INCLUDE) $(CCL_INCLUDE)

ALL_LINK := $(FLAGCX_LINK) $(MPI_LINK) $(DEVICE_LINK)
DEVICE_TEST_CONFIG_STAMP := $(OBJDIR)/.device_test_config
DEVICE_TEST_CONFIG = $(DEVICE_API_BACKEND) $(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) $(ALL_INCLUDES) $(ALL_LINK) $(DEVICE_COMPILER) $(DEVICE_COMPILER_GENCODE)

# TEST_LINK_DEPS (Makefiles + the SHMEM archive) are rebuild prerequisites
# only. Keep them out of the linker input list: Makefiles are text, not ELF,
# and the SHMEM archive is already carried by DEVICE_LINK below. This mirrors
# the filter-out used by the unit-test link recipe.
DEVICE_TEST_LINKER = $(CXX)
DEVICE_TEST_LINK_FLAGS = $(CXXFLAGS)
# $^ = rebuild prerequisites + link inputs; strip the rebuild-only deps.
DEVICE_TEST_LINK_PREREQS = $^
ifeq ($(USE_METAX),1)
# Keep host translation units on the host compiler. Only mxcc's final link
# consumes the relocatable MACA kernels; all other objects are host inputs.
DEVICE_TEST_LINKER = $(DEVICE_COMPILER)
DEVICE_TEST_LINK_FLAGS = $(DEVICE_LINK_FLAG)
endif
DEVICE_TEST_LINK_INPUTS_BASE = $(filter-out $(TEST_LINK_DEPS),$(DEVICE_TEST_LINK_PREREQS))
DEVICE_TEST_LINK_INPUTS = $(DEVICE_TEST_LINK_INPUTS_BASE)
ifeq ($(USE_METAX),1)
# Iterate the same filtered list so rebuild-only deps never reach mxcc;
# the device/host object classification below is otherwise unchanged.
DEVICE_TEST_LINK_INPUTS = $(foreach obj,$(DEVICE_TEST_LINK_INPUTS_BASE),$(if $(filter $(DEVICE_API_OBJ) $(DEVICE_IR_OBJ),$(obj)),$(obj),-maca-host-input $(obj)))
endif

# DUSHMEM device code is embedded in the executable at the final HIP link.
# Re-link when the archive or the Makefiles selecting link flags change.
TEST_LINK_DEPS := $(MAKEFILE_LIST)
ifeq ($(USE_DU)$(DEVICE_API_BACKEND), 1shmem)
TEST_LINK_DEPS += $(SHMEM_HOME)/lib/libdushmem_device.a
endif

# DU kernel objects contain absolute host relocations. Link their test
# executables without PIE so the host linker accepts those relocations.
ifeq ($(USE_DU), 1)
ALL_LINK += -no-pie
endif

# Kunlunxin: device_api.o (xshmem Device API kernel) references xshmem host symbols
# that live in libbkcl, and the XRE runtime libs. libflagcx.so imports (not
# exports) these, so the executable must link them explicitly. Add rpaths so the
# binary finds libbkcl / libxpurt* at runtime.
UNIT_RPATH :=
ifeq ($(USE_KUNLUNXIN), 1)
ALL_LINK += -L$(CCL_LIB) -Wl,-rpath,$(CCL_LIB) $(CCL_LINK) \
            -Wl,-rpath,$(DEVICE_LIB)
# The host-only lifecycle test links no kernel object, but it still loads
# libflagcx.so, which pulls in the XRE runtime at process start.
UNIT_RPATH := -Wl,-rpath,$(DEVICE_LIB) -Wl,-rpath,$(CCL_LIB)
endif

# Kernel flag
ifeq ($(COMPILE_KERNEL),1)
CXXFLAGS += -DCOMPILE_KERNEL
endif

# Host-only lifecycle/provenance tests.
UNIT_SRC := test_dev_comm_cleanup.cpp
UNIT_OBJ := $(UNIT_SRC:%.cpp=$(OBJDIR)/%.o)
UNIT_TARGET := $(BINDIR)/test_dev_comm_cleanup

# Completion ownership is testable without MPI, a device SDK or libflagcx.
SIGNAL_LAYOUT_TARGET := $(BINDIR)/test_signal_layout
SIGNAL_LAYOUT_ASCEND_TARGET := $(BINDIR)/test_signal_layout_ascend
$(SIGNAL_LAYOUT_TARGET): test_signal_layout.cpp device_api_test_buffer.h $(KERNEL_DIR)/include/device_signal_test_layout.h
	@mkdir -p $(BINDIR)
	@$(HOST_CXX) -std=c++11 -Wall -Wextra -Werror -I$(KERNEL_DIR)/include -o $@ $<

$(SIGNAL_LAYOUT_ASCEND_TARGET): test_signal_layout.cpp device_api_test_buffer.h $(KERNEL_DIR)/include/device_signal_test_layout.h \
    $(PROJECT_ROOT)/flagcx/adaptor/include/device_api/aclshmem_state_layout.h
	@mkdir -p $(BINDIR)
	@$(HOST_CXX) -std=c++11 -Wall -Wextra -Werror -DUSE_ASCEND_ADAPTOR \
		-DFLAGCX_TEST_ALLOCATOR_SHMEM -I$(PROJECT_ROOT)/flagcx/adaptor/include \
		-DFLAGCX_ASCEND_PUTVALUE_LINE_STRIDE -I$(KERNEL_DIR)/include -o $@ $<

.PHONY: signal-layout-test signal-kernel-test fifo-completion-test flush-completion-test
signal-layout-test: $(SIGNAL_LAYOUT_TARGET) $(SIGNAL_LAYOUT_ASCEND_TARGET)
	@$(SIGNAL_LAYOUT_TARGET)
	@$(SIGNAL_LAYOUT_ASCEND_TARGET)

signal-kernel-test:
	@python3 check_signal_kernels.py --cxx "$(HOST_CXX)"

flush-completion-test:
	@python3 check_flush_completion.py --cxx "$(HOST_CXX)"

fifo-completion-test:
	@python3 check_fifo_completion.py --cxx "$(HOST_CXX)"

.PHONY: barrier-contract-test
barrier-contract-test: test_barrier_contract.cpp
	@mkdir -p $(BINDIR)
	@$(HOST_CXX) -std=c++14 -pthread -DFLAGCX_DEVICE_COMPILE=1 $(FLAGCX_INCLUDES) \
		-I$(KERNEL_DIR)/include $< -o $(BINDIR)/test_barrier_contract
	@$(BINDIR)/test_barrier_contract

# Provider dispatch is host-testable without a GPU or a FlagCX library link.
PROVIDER_TEST_TARGET := $(BINDIR)/test_default_net_provider
.PHONY: provider_test
$(PROVIDER_TEST_TARGET): test_default_net_provider.cpp
	@mkdir -p $(BINDIR)
	@$(HOST_CXX) -std=c++11 -o $@ $< $(FLAGCX_INCLUDES)

provider_test: $(PROVIDER_TEST_TARGET)
	@$(PROVIDER_TEST_TARGET)

# Only NVIDIA's host suite runs the NVIDIA Provider test automatically.
PROVIDER_UNIT_TARGET :=
ifeq ($(KERNEL_PLATFORM),nvidia)
PROVIDER_UNIT_TARGET := $(PROVIDER_TEST_TARGET)
endif

GDA_HOST_TARGET :=
ifeq ($(USE_XPUNETIO)$(KERNEL_PLATFORM),1nvidia)
GDA_HOST_TARGET := $(BINDIR)/test_net_gda_host_control
$(GDA_HOST_TARGET): test_net_gda_host_control.cpp \
    $(PROJECT_ROOT)/flagcx/adaptor/device_api/devnet/xpu_netio_gda_host.cc \
    $(DEVICE_TEST_CONFIG_STAMP)
	@mkdir -p $(BINDIR) $(OBJDIR)
	@$(HOST_CXX) -std=c++17 $(HOST_ADAPTOR_DEFINE) $(FLAGCX_INCLUDES) \
	    $(GTEST_INCLUDE) $(DEVICE_INCLUDE) -I$(PROJECT_ROOT)/flagcx/adaptor/device_api \
	    -MMD -MP -MF $(OBJDIR)/test_net_gda_host_control.d -MT $@ \
	    $< -o $@ -Wl,--export-dynamic $(FLAGCX_LINK) $(DEVICE_LINK) $(GTEST_LINK)
-include $(OBJDIR)/test_net_gda_host_control.d
endif

# This host-only test must not select device CommTraits: KLX's SHMEM traits are
# compiled by xpu-clang, not g++. Pass only the allocator choice needed by the
# provenance assertions.
UNIT_CXXFLAGS := $(filter-out -DCOMPILE_KERNEL -fgpu-rdc,$(CXXFLAGS))
UNIT_CXXFLAGS += $(filter -DFLAGCX_USE_XPU_NETIO,$(HOST_ADAPTOR_DEFINE))
UNIT_INCLUDES := $(FLAGCX_INCLUDES) $(GTEST_INCLUDE) \
                 -I$(PROJECT_ROOT)/flagcx/adaptor/device_api
ifneq ($(filter -DFLAGCX_USE_XPU_NETIO,$(HOST_ADAPTOR_DEFINE)),)
UNIT_INCLUDES += $(DEVICE_INCLUDE)
endif
UNIT_CONFIG_STAMP := $(OBJDIR)/.test_dev_comm_cleanup_config

# Device API tests link test/kernel/<platform>/device_api.o. IR tests need a
# device_ir.<ext> kernel. KLX exercises the backend through the two unified IR
# suites; its legacy Device API launchers intentionally remain incomplete.
# NVIDIA/DU retain both regular and unified suites.
IR_TARGETS  := $(BINDIR)/test_device_ir_intra \
               $(BINDIR)/test_device_ir_inter \
               $(BINDIR)/test_device_ir_unified_intra \
               $(BINDIR)/test_device_ir_unified_inter
API_TARGETS := $(BINDIR)/test_device_api_intra \
               $(BINDIR)/test_device_api_inter
ALL_DEVICE_TEST_TARGETS := $(IR_TARGETS) $(API_TARGETS)

SKIPPED_TARGETS :=
ifeq ($(KERNEL_PLATFORM), klx)
  KLX_IR_TARGETS  := $(BINDIR)/test_device_ir_unified_intra \
                     $(BINDIR)/test_device_ir_unified_inter
  SKIPPED_TARGETS := $(notdir $(filter-out $(KLX_IR_TARGETS),\
                       $(IR_TARGETS) $(API_TARGETS)))
  IR_TARGETS      := $(KLX_IR_TARGETS)
  API_TARGETS     :=
  # S19 (DevGet) is compiled out of both unified suites: reading a peer's
  # memory traps on P800, so there is no implementation to exercise.
  # Cross-node data puts additionally require a full XPU cluster.  The unified
  # inter suite therefore excludes only its two THREAD put slots; WARP and
  # BLOCK remain required cases.
  CXXFLAGS += -DFLAGCX_TEST_NO_REMOTE_READ \
              -DFLAGCX_TEST_NO_REMOTE_THREAD_PUT
endif

# Enflame: use platform-specific test files with dual-buffer pattern
ifeq ($(KERNEL_PLATFORM), enflame)
   ENFLAME_IR_TARGETS  := $(BINDIR)/test_device_ir_intra_enflame \
                          $(BINDIR)/test_device_ir_inter_enflame \
                          $(BINDIR)/test_device_ir_unified_intra_enflame \
                          $(BINDIR)/test_device_ir_unified_inter_enflame
   ENFLAME_API_TARGETS := $(BINDIR)/test_device_api_intra_enflame \
                          $(BINDIR)/test_device_api_inter_enflame
  SKIPPED_TARGETS := $(notdir $(filter-out $(ENFLAME_IR_TARGETS) $(ENFLAME_API_TARGETS),\
                       $(IR_TARGETS) $(API_TARGETS)))
  IR_TARGETS      := $(ENFLAME_IR_TARGETS)
  API_TARGETS     := $(ENFLAME_API_TARGETS)
  ALL_DEVICE_TEST_TARGETS += $(ENFLAME_IR_TARGETS) $(ENFLAME_API_TARGETS)
  # Skip host-only test: Enflame doesn't implement CommTraits/DefaultCompletionStorage
  UNIT_TARGET :=
  # Enflame doesn't support remote read or atomic completion operations
  CXXFLAGS += -DFLAGCX_TEST_NO_REMOTE_READ \
              -DFLAGCX_TEST_NO_ATOMIC_COMPLETION
endif

# Ascend/CANN.  Two suites build.  test_device_api_intra keeps its launchers
# in test/kernel/ascend/device_api.asc and the switches that compile out the
# cases the selected backend cannot satisfy: the legacy peer pointers on both
# passes (their Window overloads stay null; the access-aware read-only cases
# are compiled in only under DEVICE_API_BACKEND=shmem), the intra barrier only on the IPC
# build (cann-shmem has the transport for it).  K2 runs on both passes as the
# platform's one-lane contract (device_api.asc).
# test_device_ir_unified_intra is the Device IR suite: its
# launchers live in test/kernel/ascend/device_ir.asc (S16-S25; the net half
# only under DEVICE_API_BACKEND=shmem), which is
# build-gated by the in--c device link - an undefined trap reference fails
# the object, not the test.  The two leg-across suites (test_device_api_inter
# and test_device_ir_unified_inter) build only under DEVICE_API_BACKEND=shmem, where the
# net transport exists; the IPC build declares their launchers absent.
# NO_REMOTE_READ compiles the S19 call sites out in the IPC build (read-back
# of peer GM is not a measured path there; the reference file itself states
# the same rule for P800); the shmem build keeps S19, whose transport is
# cann-shmem's MTE get.  NO_ATOMIC_COMPLETION compiles S20-S25 out of the
# IPC build: 2201 exposes no global-memory RMW that survives this pass (u32
# fetchAdd is refused even under a target-feature spelling, and the
# plain-u64 loads/stores bound first are the dcci pair, not an add), so the
# completion-based cases have no implementation to exercise - and their
# launchers remain declared-but-not-defined, which turns any resurrected
# call site into a link failure instead of a reportable pass.  The shmem
# backend needs no RMW (per-source tickets + a single-writer local counter;
# aclshmem_comm_traits.h), so S20-S25 are graded there.  Each switch names
# its reason at the site it guards; the point is that a skipped case never
# reaches the report as a pass.
ifeq ($(KERNEL_PLATFORM), ascend)
  ASCEND_IR_TARGETS  := $(BINDIR)/test_device_ir_unified_intra
  ASCEND_API_TARGETS := $(BINDIR)/test_device_api_intra
  # The leg-across suites build only on the cann-shmem backend: they need the
  # net transport (aclshmem MTE puts + signal tickets) that the IPC build
  # declares absent.  Must be added before SKIPPED_TARGETS is computed.
  ifeq ($(DEVICE_API_BACKEND),shmem)
    ASCEND_API_TARGETS += $(BINDIR)/test_device_api_inter
    ASCEND_IR_TARGETS  += $(BINDIR)/test_device_ir_unified_inter
  endif
  # The skip list is the original universe minus everything this platform
  # actually builds.  Ascend keeps ONE IR suite (unified_intra) AND the
  # legacy api_intra suite, so filter out both - not just the IR target -
  # or the report falsely names api_intra as skipped while `mpi` builds it.
  SKIPPED_TARGETS := $(notdir $(filter-out $(ASCEND_IR_TARGETS) $(ASCEND_API_TARGETS),\
                       $(IR_TARGETS) $(API_TARGETS)))
  IR_TARGETS      := $(ASCEND_IR_TARGETS)
  API_TARGETS     := $(ASCEND_API_TARGETS)
  CXXFLAGS += -DFLAGCX_TEST_NO_PEER_POINTER \
              -DFLAGCX_ASCEND_PUTVALUE_LINE_STRIDE
  # NO_CROSS_RANK_COMM skips S16-S18 outright: the measured peer-store
  # fault freeze (ascend.sh) makes cross-rank rendezvous inoperable, and
  # at world size 1 those cases degenerate to zero-iteration peer loops /
  # self copies whose PASS would be a fake certification (MC952 review
  # P1).  PUTVALUE_LINE_STRIDE keeps the S18 oracle aligned with the
  # 910C kernel's 128-byte line-isolated slots (the stride the shmem
  # kernel writes; every other platform keeps the packed 8-byte default).
  ifeq ($(DEVICE_API_BACKEND),shmem)
    # cann-shmem supplies the cross-rank transport (MTE puts, MTE gets and
    # local polling) that the peer-VA path cannot: S16-S25 are runnable,
    # and so are K8/K9/K10 (device_api.asc: the INTRA barrier plus peer
    # reads through aclshmem_ptr, both proven on this backend).
    # Everything else this platform lacks is unchanged.
    # PUTVALUE_TAIL adds S18 sub-block C: 1/2-byte putValue destinations
    # whose last byte is the last byte of their registered allocation
    # (MC952 review P2).  PEER_ACCESS_READONLY adds the read-only peer
    # pointer cases: the GM-typed accessors publish the read direction via
    # aclshmem_ptr, while WriteOnly/ReadWrite still return null
    # (aclshmem_comm_traits.h).
    CXXFLAGS += -DFLAGCX_ASCEND_PUTVALUE_TAIL \
                -DFLAGCX_TEST_PEER_ACCESS_READONLY
  else
    CXXFLAGS += -DFLAGCX_TEST_NO_CROSS_RANK_COMM \
                -DFLAGCX_TEST_NO_REMOTE_READ \
                -DFLAGCX_TEST_NO_ATOMIC_COMPLETION \
                -DFLAGCX_TEST_NO_INTRA_BARRIER
  endif
endif

MPI_TARGETS := $(IR_TARGETS) $(API_TARGETS)

.PHONY: all unit unit-build mpi clean require-compile-kernel run-unit run-mpi run-mpi-intra run-mpi-inter \
        run-mpi-unified-intra run-mpi-unified-inter run

all: require-compile-kernel unit mpi

$(OBJDIR)/test_device_api_inter.o $(OBJDIR)/test_device_ir_unified_inter.o: flush_completion.hpp $(KERNEL_DIR)/include/flush_completion.h
ifeq ($(KERNEL_PLATFORM),ppu)
$(OBJDIR)/test_device_ir_unified_intra.o: flush_completion.hpp $(KERNEL_DIR)/include/flush_completion.h
endif

unit: unit-build fifo-completion-test barrier-contract-test

unit-build: $(UNIT_TARGET) $(PROVIDER_UNIT_TARGET) $(GDA_HOST_TARGET) $(SIGNAL_LAYOUT_TARGET) \
      $(SIGNAL_LAYOUT_ASCEND_TARGET)

require-compile-kernel:
	$(REQUIRE_COMPILE_KERNEL)

mpi: require-compile-kernel $(MPI_TARGETS)

# Standalone, single-device test. CI requests this alongside mpi only for
# the six Default Proxy backends. Never inherit its one-slot FIFO in MPI.
.PHONY: fifo-publish-build fifo-publish-test
FIFO_PUBLISH_TARGET := $(BINDIR)/test_device_api_fifo_publish
FIFO_PUBLISH_OBJ := $(OBJDIR)/test_device_api_fifo_publish.o
# Reject explicit vendor requests even if a Default executable still exists.
ifneq ($(DEVICE_API_BACKEND),default)
ifneq ($(filter fifo-publish-build fifo-publish-test $(notdir $(FIFO_PUBLISH_TARGET)),$(notdir $(MAKECMDGOALS))),)
$(error FIFO publication requires DEVICE_API_BACKEND=default, selected $(DEVICE_API_BACKEND))
endif
endif

fifo-publish-build: require-compile-kernel $(FIFO_PUBLISH_TARGET)

fifo-publish-test: fifo-publish-build
	FLAGCX_GDA_ENABLE=0 FLAGCX_KERNEL_FIFO_CAPACITY=1 $(FIFO_PUBLISH_TARGET)

# Track the same FIFO layout and control-word types as the device producer.
# An old object or an interrupted compilation may have no usable depfile.
ifeq ($(wildcard $(FIFO_PUBLISH_OBJ).d),)
.PHONY: fifo_consumer_dep_force
$(FIFO_PUBLISH_OBJ): fifo_consumer_dep_force
endif

$(FIFO_PUBLISH_OBJ): test_device_api_fifo_publish.cpp fifo_publish_consumer.h \
    $(KERNEL_DIR)/include/device_fifo_publish.h \
    $(PROJECT_ROOT)/flagcx/adaptor/include/device_api/completion_word.h \
    $(DEVICE_TEST_CONFIG_STAMP) | require-compile-kernel
	@mkdir -p $(OBJDIR)
	@echo "Compiling $<"
	@set -e; rm -f $@.d $@.d.tmp; \
	    trap 'rm -f $@.d.tmp $@' 0; \
	    trap 'exit 1' 1 2 3 15; \
	    $(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -c -o $@ $< $(ALL_INCLUDES) \
	        -MMD -MP -MF $@.d.tmp -MT $@; \
	    mv -f $@.d.tmp $@.d; \
	    trap - 0

$(FIFO_PUBLISH_TARGET): $(FIFO_PUBLISH_OBJ) $(DEVICE_API_OBJ) $(TEST_LINK_DEPS)
	@mkdir -p $(BINDIR)
	$(DEVICE_TEST_LINKER) $(DEVICE_TEST_LINK_FLAGS) -o $@ $(DEVICE_TEST_LINK_INPUTS) $(ALL_LINK) -lpthread

$(ALL_DEVICE_TEST_TARGETS) $(DEVICE_API_OBJ) $(DEVICE_IR_OBJ) \
    $(DLINK_API_OBJ) $(DLINK_IR_OBJ) $(TOOLS_OBJ): | require-compile-kernel

run-mpi run-mpi-intra run-mpi-inter run-mpi-unified-intra \
    run-mpi-unified-inter: | require-compile-kernel

$(UNIT_TARGET) $(MPI_TARGETS): $(TEST_LINK_DEPS)

KERNEL_API_SRCS := $(KERNEL_DIR)/$(KERNEL_PLATFORM)/device_api.$(DEVICE_FILE_EXTENSION)
KERNEL_IR_SRCS  := $(KERNEL_DIR)/$(KERNEL_PLATFORM)/device_ir.$(DEVICE_FILE_EXTENSION)

# Build device kernel objects via dispatcher
KERNEL_API_TARGETS := device_api.o
KERNEL_IR_TARGETS  := device_ir.o
ifneq ($(DLINK_API_OBJ),)
KERNEL_API_TARGETS += dlink_api.o
KERNEL_IR_TARGETS  += dlink_ir.o
endif

# Always enter the kernel submake so generated header dependencies are
# evaluated even when the top-level .mu source has not changed. One coordinator
# per API/IR pair prevents parallel parent makes from launching duplicate
# recursive builds for the kernel and its optional device-link object.
ifeq ($(KERNEL_PLATFORM),ppu)
# Check leaf configurations together to support standalone builds and avoid
# concurrent updates to the same objects.
.PHONY: ppu_kernel_check
ppu_kernel_check: | require-compile-kernel
	@$(MAKE) -C $(KERNEL_DIR)/ppu BUILDDIR=$(abspath $(KERNEL_OBJ_DIR)/..) all

$(DEVICE_API_OBJ) $(DEVICE_IR_OBJ): ppu_kernel_check
	@test -f $@

PPU_HOST_OBJECTS := $(TOOLS_OBJ) $(FIFO_PUBLISH_OBJ) $(MPI_TARGETS:$(BINDIR)/%=$(OBJDIR)/%.o)
DEVICE_TEST_LINK_INPUTS = $(filter-out $(TEST_LINK_DEPS) ppu_test_config_force,$^)
device_test_config_quote = '$(subst ','"'"',$(1))'
PPU_TEST_CONFIG_CHANGED := $(shell printf '%s\n' \
    $(call device_test_config_quote,$(DEVICE_TEST_CONFIG)) | cmp -s - \
    $(call device_test_config_quote,$(DEVICE_TEST_CONFIG_STAMP)) || echo 1)
else
.PHONY: kernel-api-check kernel-ir-check
kernel-api-check: $(KERNEL_API_SRCS) $(DEVICE_TEST_CONFIG_STAMP) | require-compile-kernel
	@$(MAKE) -C $(KERNEL_DIR) device_api.o
ifneq ($(DLINK_API_OBJ),)
	@$(MAKE) -C $(KERNEL_DIR) dlink_api.o
endif

kernel-ir-check: $(KERNEL_IR_SRCS) $(DEVICE_TEST_CONFIG_STAMP) | require-compile-kernel
	@$(MAKE) -C $(KERNEL_DIR) device_ir.o
ifneq ($(DLINK_IR_OBJ),)
	@$(MAKE) -C $(KERNEL_DIR) dlink_ir.o
endif

$(DEVICE_API_OBJ) $(DLINK_API_OBJ): kernel-api-check
$(DEVICE_IR_OBJ) $(DLINK_IR_OBJ): kernel-ir-check
# Give Make a recipe so it re-stats the submake's outputs before deciding
# whether to relink consumers, including when only the IR device link ran.
$(DEVICE_API_OBJ) $(DEVICE_IR_OBJ) $(DLINK_IR_OBJ):
	@test -f $@
endif

ifeq ($(USE_DU), 1)
# Check kernel headers here as well: an existing object otherwise prevents the
# recursive kernel build from running when only a CommTraits header changes.
$(DEVICE_API_OBJ) $(DEVICE_IR_OBJ): $(KERNEL_DIR)/du/Makefile \
    $(PROJECT_ROOT)/test/make.inc $(PROJECT_ROOT)/makefiles/du.mk
-include $(DEVICE_API_OBJ:.o=.d) $(DEVICE_IR_OBJ:.o=.d)
endif

$(TOOLS_OBJ): $(TOOLS_SRC) $(DEVICE_TEST_CONFIG_STAMP)
	@mkdir -p $(OBJDIR)
	@echo "Compiling tools.cc"
	@$(CXX) $< -o $@ -c $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) $(ALL_INCLUDES)

ifneq ($(SHMEM_SYNC_OBJ),)
$(SHMEM_SYNC_OBJ): $(SHMEM_SYNC_SRC)
	@mkdir -p $(OBJDIR)
	@echo "Compiling $(notdir $<)"
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -c -o $@ $< $(SHMEM_INCLUDE) $(DEVICE_INCLUDE)
endif

.PHONY: unit_config_force
$(DEVICE_TEST_CONFIG_STAMP): unit_config_force
	@mkdir -p $(OBJDIR)
ifeq ($(KERNEL_PLATFORM),ppu)
	@printf '%s\n' $(call device_test_config_quote,$(DEVICE_TEST_CONFIG)) | cmp -s - $@ || \
	  printf '%s\n' $(call device_test_config_quote,$(DEVICE_TEST_CONFIG)) > $@
else
	@printf '%s\n' '$(DEVICE_TEST_CONFIG)' | cmp -s - $@ || \
	  printf '%s\n' '$(DEVICE_TEST_CONFIG)' > $@
endif

$(UNIT_CONFIG_STAMP): unit_config_force
	@mkdir -p $(OBJDIR)
	@printf '%s\n' '$(UNIT_CXXFLAGS) $(UNIT_INCLUDES)' | cmp -s - $@ || \
	  printf '%s\n' '$(UNIT_CXXFLAGS) $(UNIT_INCLUDES)' > $@

$(UNIT_OBJ): $(OBJDIR)/%.o: %.cpp $(UNIT_CONFIG_STAMP)
	@mkdir -p $(OBJDIR)
	@echo "Compiling $<"
	@$(HOST_CXX) $< -o $@ -c $(UNIT_CXXFLAGS) $(UNIT_INCLUDES)

$(UNIT_TARGET): $(UNIT_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(HOST_CXX) $(filter-out $(TEST_LINK_DEPS),$^) -o $@ $(FLAGCX_LINK) $(DEVICE_LINK) $(UNIT_RPATH) $(GTEST_LINK)

$(OBJDIR)/test_device_api_inter.o $(OBJDIR)/test_device_ir_inter.o \
    $(OBJDIR)/test_device_ir_unified_inter.o $(OBJDIR)/test_device_api_inter_enflame.o \
    $(OBJDIR)/test_device_ir_inter_enflame.o $(OBJDIR)/test_device_ir_unified_inter_enflame.o: \
    device_api_inter_topology.h

$(OBJDIR)/test_device_api_intra.o $(OBJDIR)/test_device_ir_inter.o \
    $(OBJDIR)/test_device_ir_unified_intra.o $(OBJDIR)/test_device_ir_unified_inter.o \
    $(OBJDIR)/test_device_ir_unified_intra_enflame.o $(OBJDIR)/test_device_ir_unified_inter_enflame.o: \
    device_api_barrier.h $(KERNEL_DIR)/include/device_ir.h

# HIPCC treats object files as HIP source when a .cpp input is present in the
# same link invocation. Compile each test entry point first so links receive
# object files only. This also keeps the host sources out of device linking.
$(OBJDIR)/test_device_%.o: test_device_%.cpp device_api_report.h ../../fixtures/device_api_test_session.hpp $(DEVICE_TEST_CONFIG_STAMP) | require-compile-kernel
	@mkdir -p $(OBJDIR)
	@echo "Compiling $<"
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -c -o $@ $< $(ALL_INCLUDES)

$(BINDIR)/test_device_ir_intra: $(OBJDIR)/test_device_ir_intra.o $(DEVICE_IR_OBJ) $(DLINK_IR_OBJ) $(TOOLS_OBJ) $(SHMEM_SYNC_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(DEVICE_TEST_LINKER) $(DEVICE_TEST_LINK_FLAGS) -o $@ $(DEVICE_TEST_LINK_INPUTS) $(ALL_LINK)

$(BINDIR)/test_device_ir_inter: $(OBJDIR)/test_device_ir_inter.o $(DEVICE_IR_OBJ) $(DLINK_IR_OBJ) $(TOOLS_OBJ) $(SHMEM_SYNC_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(DEVICE_TEST_LINKER) $(DEVICE_TEST_LINK_FLAGS) -o $@ $(DEVICE_TEST_LINK_INPUTS) $(ALL_LINK)

$(BINDIR)/test_device_ir_unified_intra: $(OBJDIR)/test_device_ir_unified_intra.o $(DEVICE_IR_OBJ) $(DLINK_IR_OBJ) $(TOOLS_OBJ) $(SHMEM_SYNC_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(DEVICE_TEST_LINKER) $(DEVICE_TEST_LINK_FLAGS) -o $@ $(DEVICE_TEST_LINK_INPUTS) $(ALL_LINK)

$(BINDIR)/test_device_ir_unified_inter: $(OBJDIR)/test_device_ir_unified_inter.o $(DEVICE_IR_OBJ) $(DLINK_IR_OBJ) $(TOOLS_OBJ) $(SHMEM_SYNC_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(DEVICE_TEST_LINKER) $(DEVICE_TEST_LINK_FLAGS) -o $@ $(DEVICE_TEST_LINK_INPUTS) $(ALL_LINK)

$(BINDIR)/test_device_api_intra: $(OBJDIR)/test_device_api_intra.o $(DEVICE_API_OBJ) $(DLINK_API_OBJ) $(TOOLS_OBJ) $(SHMEM_SYNC_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(DEVICE_TEST_LINKER) $(DEVICE_TEST_LINK_FLAGS) -o $@ $(DEVICE_TEST_LINK_INPUTS) $(ALL_LINK)

$(BINDIR)/test_device_api_inter: $(OBJDIR)/test_device_api_inter.o $(DEVICE_API_OBJ) $(DLINK_API_OBJ) $(TOOLS_OBJ) $(SHMEM_SYNC_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(DEVICE_TEST_LINKER) $(DEVICE_TEST_LINK_FLAGS) -o $@ $(DEVICE_TEST_LINK_INPUTS) $(ALL_LINK)

# Enflame-specific test targets (dual-buffer pattern)
$(OBJDIR)/test_device_api_intra_enflame.o: enflame/test_device_api_intra.cpp device_api_report.h | require-compile-kernel
	@mkdir -p $(OBJDIR)
	@echo "Compiling $<"
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -I. -c -o $@ $< $(ALL_INCLUDES)

$(OBJDIR)/test_device_ir_intra_enflame.o: enflame/test_device_ir_intra.cpp device_api_report.h | require-compile-kernel
	@mkdir -p $(OBJDIR)
	@echo "Compiling $<"
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -I. -c -o $@ $< $(ALL_INCLUDES)

$(BINDIR)/test_device_api_intra_enflame: $(OBJDIR)/test_device_api_intra_enflame.o $(DEVICE_API_OBJ) $(DLINK_API_OBJ) $(TOOLS_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(DEVICE_TEST_LINKER) $(DEVICE_TEST_LINK_FLAGS) -o $@ $(DEVICE_TEST_LINK_INPUTS) $(ALL_LINK)

$(BINDIR)/test_device_ir_intra_enflame: $(OBJDIR)/test_device_ir_intra_enflame.o $(DEVICE_IR_OBJ) $(DLINK_IR_OBJ) $(TOOLS_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(DEVICE_TEST_LINKER) $(DEVICE_TEST_LINK_FLAGS) -o $@ $(DEVICE_TEST_LINK_INPUTS) $(ALL_LINK)

$(OBJDIR)/test_device_api_inter_enflame.o: enflame/test_device_api_inter.cpp device_api_report.h | require-compile-kernel
	@mkdir -p $(OBJDIR)
	@echo "Compiling $<"
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -I. -c -o $@ $< $(ALL_INCLUDES)

$(OBJDIR)/test_device_ir_inter_enflame.o: enflame/test_device_ir_inter.cpp \
    device_api_report.h $(KERNEL_DIR)/include/device_ir.h | require-compile-kernel
	@mkdir -p $(OBJDIR)
	@echo "Compiling $<"
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -I. -c -o $@ $< $(ALL_INCLUDES)

$(BINDIR)/test_device_api_inter_enflame: $(OBJDIR)/test_device_api_inter_enflame.o $(DEVICE_API_OBJ) $(DLINK_API_OBJ) $(TOOLS_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(CXX) $(CXXFLAGS) -o $@ $(filter-out $(TEST_LINK_DEPS),$^) $(ALL_LINK)

$(BINDIR)/test_device_ir_inter_enflame: $(OBJDIR)/test_device_ir_inter_enflame.o $(DEVICE_IR_OBJ) $(DLINK_IR_OBJ) $(TOOLS_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(CXX) $(CXXFLAGS) -o $@ $(filter-out $(TEST_LINK_DEPS),$^) $(ALL_LINK)

$(OBJDIR)/test_device_ir_unified_intra_enflame.o: enflame/test_device_ir_unified_intra.cpp device_api_report.h | require-compile-kernel
	@mkdir -p $(OBJDIR)
	@echo "Compiling $<"
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -I. -c -o $@ $< $(ALL_INCLUDES)

$(OBJDIR)/test_device_ir_unified_inter_enflame.o: enflame/test_device_ir_unified_inter.cpp device_api_report.h | require-compile-kernel
	@mkdir -p $(OBJDIR)
	@echo "Compiling $<"
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -I. -c -o $@ $< $(ALL_INCLUDES)

$(BINDIR)/test_device_ir_unified_intra_enflame: $(OBJDIR)/test_device_ir_unified_intra_enflame.o $(DEVICE_IR_OBJ) $(DLINK_IR_OBJ) $(TOOLS_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(CXX) $(CXXFLAGS) -o $@ $(filter-out $(TEST_LINK_DEPS),$^) $(ALL_LINK)

$(BINDIR)/test_device_ir_unified_inter_enflame: $(OBJDIR)/test_device_ir_unified_inter_enflame.o $(DEVICE_IR_OBJ) $(DLINK_IR_OBJ) $(TOOLS_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(CXX) $(CXXFLAGS) -o $@ $(filter-out $(TEST_LINK_DEPS),$^) $(ALL_LINK)

clean:
	@rm -rf $(BUILDDIR)

run-unit: unit
	@$(SIGNAL_LAYOUT_TARGET)
	@$(SIGNAL_LAYOUT_ASCEND_TARGET)
	@GTEST_DEATH_TEST_STYLE=threadsafe $(UNIT_TARGET)
	@$(DEVICEPTR_ARGS_TARGET)
ifneq ($(PROVIDER_UNIT_TARGET),)
	@$(PROVIDER_UNIT_TARGET)
endif
ifneq ($(GDA_HOST_TARGET),)
	@$(GDA_HOST_TARGET)
endif

# Use the same backend selection as the library and device kernels. Default
# tests retain their IPC configuration; vendor tests require homo/SYMMETRIC.
ifneq ($(filter -DFLAGCX_COMM_TRAITS_CCL -DFLAGCX_COMM_TRAITS_SHMEM,$(ADAPTOR_DEFINE)),)
DEVICE_TEST_PATH_ENV := $(MPI_ENV_FLAG) FLAGCX_USE_HETERO_COMM=0
FLAGCX_TEST_WIN_MODE ?= symmetric
FLAGCX_VMM_ENABLE ?= 1
else
DEVICE_TEST_PATH_ENV := $(MPI_ENV_FLAG) FLAGCX_USE_HETERO_COMM=1
FLAGCX_TEST_WIN_MODE ?= asymmetric
FLAGCX_VMM_ENABLE ?= 0
endif
DEVICE_TEST_ALLOC_ENV := $(MPI_ENV_FLAG) FLAGCX_VMM_ENABLE=$(FLAGCX_VMM_ENABLE)

DEVICE_TEST_ENV := $(DEVICE_TEST_PATH_ENV) $(DEVICE_TEST_ALLOC_ENV) \
                   $(MPI_ENV_FLAG) FLAGCX_TEST_WIN_MODE=$(FLAGCX_TEST_WIN_MODE) \
                   $(MPI_ENV_FLAG) FLAGCX_MEM_ENABLE=1 \
                   $(MPI_ENV_FLAG) LD_LIBRARY_PATH=$(LD_LIBRARY_PATH)
PROXY_TEST_ENV := $(DEVICE_TEST_ENV) $(MPI_ENV_FLAG) FLAGCX_GDA_ENABLE=0
INTRA_ENV := $(PROXY_TEST_ENV) $(MPI_ENV_FLAG) FLAGCX_P2P_DISABLE=0
INTER_ENV := $(PROXY_TEST_ENV) \
             $(MPI_ENV_FLAG) FLAGCX_P2P_DISABLE=1 \
             $(MPI_ENV_FLAG) FLAGCX_DEBUG=TRACE \
             $(MPI_ENV_FLAG) FLAGCX_DEBUG_SUBSYS=ALL

# Unified IR keeps P2P enabled. Inter-node runs create two logical nodes with
# MPI MPMD app contexts and distinct host IDs.
UNIFIED_COMMON_ENV := $(PROXY_TEST_ENV) $(MPI_ENV_FLAG) FLAGCX_P2P_DISABLE=0
INTER_NODE0_ENV := $(MPI_ENV_FLAG) FLAGCX_HOSTID=node0 \
                   $(MPI_ENV_FLAG) NCCL_HOSTID=node0
INTER_NODE1_ENV := $(MPI_ENV_FLAG) FLAGCX_HOSTID=node1 \
                   $(MPI_ENV_FLAG) NCCL_HOSTID=node1
UNIFIED_TEST_ARGS := -b 1K -e 16M -f 2
# Intra-node rank count (default 4).
INTRA_NP ?= 4
# Unified-intra world size.  Platforms whose device-side cross-rank
# rendezvous is not a supported hardware capability narrow this to 1
# (see set_env/ascend.sh); everywhere else keeps the historical -n 4.
UNIFIED_IR_NP ?= 4
# Unified-inter ranks per logical node (the asc 2x4 leg overrides to 4).
UNIFIED_IR_INTER_NP ?= 2

# Legacy intra-node tests. Platforms only run targets selected in MPI_TARGETS;
# this prevents a stale executable from bypassing a platform capability filter.
run-mpi-intra: $(filter $(BINDIR)/test_device_ir_intra,$(MPI_TARGETS)) \
               $(filter $(BINDIR)/test_device_api_intra,$(MPI_TARGETS)) \
               $(filter $(BINDIR)/test_device_ir_intra_enflame,$(MPI_TARGETS)) \
               $(filter $(BINDIR)/test_device_api_intra_enflame,$(MPI_TARGETS)) \
               $(filter $(BINDIR)/test_device_ir_unified_intra_enflame,$(MPI_TARGETS))

ifneq ($(filter $(BINDIR)/test_device_ir_intra,$(MPI_TARGETS)),)
	@echo "Running intra-node tests..."
	$(MPIRUN) $(MPI_ROOT_ARGS) $(MPI_EXTRA_ARGS) -n $(INTRA_NP) $(INTRA_ENV) $(BINDIR)/test_device_ir_intra
endif
ifneq ($(filter $(BINDIR)/test_device_api_intra,$(MPI_TARGETS)),)
	$(MPIRUN) $(MPI_ROOT_ARGS) $(MPI_EXTRA_ARGS) -n $(INTRA_NP) $(INTRA_ENV) $(BINDIR)/test_device_api_intra
endif
ifneq ($(filter $(BINDIR)/test_device_ir_intra_enflame,$(MPI_TARGETS)),)
	@echo "Running Enflame intra-node IR tests..."
	$(MPIRUN) $(MPI_ROOT_ARGS) $(MPI_EXTRA_ARGS) -n $(INTRA_NP) $(BINDIR)/test_device_ir_intra_enflame
endif
ifneq ($(filter $(BINDIR)/test_device_api_intra_enflame,$(MPI_TARGETS)),)
	@echo "Running Enflame intra-node API tests..."
	$(MPIRUN) $(MPI_ROOT_ARGS) $(MPI_EXTRA_ARGS) -n $(INTRA_NP) $(BINDIR)/test_device_api_intra_enflame
endif
ifeq ($(filter $(BINDIR)/test_device_ir_intra $(BINDIR)/test_device_api_intra $(BINDIR)/test_device_ir_intra_enflame $(BINDIR)/test_device_api_intra_enflame,$(MPI_TARGETS)),)
	@echo "Skipped legacy intra Device API/IR tests on $(KERNEL_PLATFORM)"
endif

# Inter-node tests use two logical nodes of INTER_NP ranks each (default 2).
# This exercises inter-node discovery even on a single physical host; the
# Ascend shmem run overrides it to 4 (-n 4 : -n 4, the delivery's 2x4).
INTER_NP ?= 2

run-mpi-inter: $(filter $(BINDIR)/test_device_ir_inter,$(MPI_TARGETS)) \
               $(filter $(BINDIR)/test_device_api_inter,$(MPI_TARGETS)) \
               $(filter $(BINDIR)/test_device_ir_inter_enflame,$(MPI_TARGETS)) \
               $(filter $(BINDIR)/test_device_api_inter_enflame,$(MPI_TARGETS))
ifneq ($(filter $(BINDIR)/test_device_ir_inter,$(MPI_TARGETS)),)
	@echo "Running inter-node Device IR tests..."
	$(MPIRUN) $(MPI_ROOT_ARGS) $(MPI_EXTRA_ARGS) \
		-n $(INTER_NP) $(INTER_ENV) $(INTER_NODE0_ENV) $(BINDIR)/test_device_ir_inter \
		: -n $(INTER_NP) $(INTER_ENV) $(INTER_NODE1_ENV) $(BINDIR)/test_device_ir_inter
endif
ifneq ($(filter $(BINDIR)/test_device_api_inter,$(MPI_TARGETS)),)
	@echo "Running inter-node Device API tests..."
	$(MPIRUN) $(MPI_ROOT_ARGS) $(MPI_EXTRA_ARGS) \
		-n $(INTER_NP) $(INTER_ENV) $(INTER_NODE0_ENV) \
		$(BINDIR)/test_device_api_inter -b 1M -e 4M -f 2 -R 2 \
		: -n $(INTER_NP) $(INTER_ENV) $(INTER_NODE1_ENV) \
		$(BINDIR)/test_device_api_inter -b 1M -e 4M -f 2 -R 2
endif
ifneq ($(filter $(BINDIR)/test_device_ir_inter_enflame,$(MPI_TARGETS)),)
	@echo "Running Enflame inter-node IR tests..."
	$(MPIRUN) $(MPI_ROOT_ARGS) $(MPI_EXTRA_ARGS) \
		-n $(INTER_NP) $(INTER_ENV) $(INTER_NODE0_ENV) \
		$(BINDIR)/test_device_ir_inter_enflame -b 1M -e 4M -f 2 -R 2 \
		: -n $(INTER_NP) $(INTER_ENV) $(INTER_NODE1_ENV) \
		$(BINDIR)/test_device_ir_inter_enflame -b 1M -e 4M -f 2 -R 2
endif
ifneq ($(filter $(BINDIR)/test_device_api_inter_enflame,$(MPI_TARGETS)),)
	@echo "Running Enflame inter-node API tests..."
	$(MPIRUN) $(MPI_ROOT_ARGS) $(MPI_EXTRA_ARGS) \
		-n $(INTER_NP) $(INTER_ENV) $(INTER_NODE0_ENV) \
		$(BINDIR)/test_device_api_inter_enflame -b 1M -e 4M -f 2 -R 2 \
		: -n $(INTER_NP) $(INTER_ENV) $(INTER_NODE1_ENV) \
		$(BINDIR)/test_device_api_inter_enflame -b 1M -e 4M -f 2 -R 2
endif
ifeq ($(filter $(BINDIR)/test_device_ir_inter $(BINDIR)/test_device_api_inter $(BINDIR)/test_device_ir_inter_enflame $(BINDIR)/test_device_api_inter_enflame,$(MPI_TARGETS)),)
	@echo "Skipped legacy inter Device API/IR tests on $(KERNEL_PLATFORM)"
endif

ifneq ($(filter $(BINDIR)/test_device_ir_unified_intra $(BINDIR)/test_device_ir_unified_intra_enflame,$(MPI_TARGETS)),)
run-mpi-unified-intra: $(filter $(BINDIR)/test_device_ir_unified_intra $(BINDIR)/test_device_ir_unified_intra_enflame,$(MPI_TARGETS))
ifneq ($(filter $(BINDIR)/test_device_ir_unified_intra,$(MPI_TARGETS)),)
	@echo "Running unified intra suite tests (INTRA + WORLD, full coop matrices)..."
	$(MPIRUN) $(MPI_ROOT_ARGS) $(MPI_EXTRA_ARGS) -n $(UNIFIED_IR_NP) $(UNIFIED_COMMON_ENV) \
		$(BINDIR)/test_device_ir_unified_intra $(UNIFIED_TEST_ARGS)
endif
ifneq ($(filter $(BINDIR)/test_device_ir_unified_intra_enflame,$(MPI_TARGETS)),)
	@echo "Running Enflame unified intra suite tests (INTRA + WORLD)..."
	$(MPIRUN) $(MPI_ROOT_ARGS) $(MPI_EXTRA_ARGS) -n $(UNIFIED_IR_NP) $(UNIFIED_COMMON_ENV) \
		$(BINDIR)/test_device_ir_unified_intra_enflame $(UNIFIED_TEST_ARGS)
endif
else
run-mpi-unified-intra:
	@echo "Skipped unified intra IR test on $(KERNEL_PLATFORM)"
endif

ifneq ($(filter $(BINDIR)/test_device_ir_unified_inter $(BINDIR)/test_device_ir_unified_inter_enflame,$(MPI_TARGETS)),)
run-mpi-unified-inter: $(filter $(BINDIR)/test_device_ir_unified_inter $(BINDIR)/test_device_ir_unified_inter_enflame,$(MPI_TARGETS))
ifneq ($(filter $(BINDIR)/test_device_ir_unified_inter,$(MPI_TARGETS)),)
	@echo "Running unified inter suite tests (INTER + WORLD, full coop matrices)..."
	$(MPIRUN) $(MPI_ROOT_ARGS) $(MPI_EXTRA_ARGS) \
		-n $(UNIFIED_IR_INTER_NP) $(UNIFIED_COMMON_ENV) $(INTER_NODE0_ENV) \
		$(BINDIR)/test_device_ir_unified_inter $(UNIFIED_TEST_ARGS) \
		: -n $(UNIFIED_IR_INTER_NP) $(UNIFIED_COMMON_ENV) $(INTER_NODE1_ENV) \
		$(BINDIR)/test_device_ir_unified_inter $(UNIFIED_TEST_ARGS)
endif
ifneq ($(filter $(BINDIR)/test_device_ir_unified_inter_enflame,$(MPI_TARGETS)),)
	@echo "Running Enflame unified inter suite tests (INTER + WORLD)..."
	$(MPIRUN) $(MPI_ROOT_ARGS) $(MPI_EXTRA_ARGS) \
		-n $(UNIFIED_IR_INTER_NP) $(UNIFIED_COMMON_ENV) $(INTER_NODE0_ENV) \
		$(BINDIR)/test_device_ir_unified_inter_enflame $(UNIFIED_TEST_ARGS) \
		: -n $(UNIFIED_IR_INTER_NP) $(UNIFIED_COMMON_ENV) $(INTER_NODE1_ENV) \
		$(BINDIR)/test_device_ir_unified_inter_enflame $(UNIFIED_TEST_ARGS)
endif
else
run-mpi-unified-inter:
	@echo "Skipped unified inter IR test on $(KERNEL_PLATFORM)"
endif

run-mpi: run-mpi-intra run-mpi-inter run-mpi-unified-intra \
         run-mpi-unified-inter

# GDA integration is separate from ordinary Device API and unified IR tests.
.PHONY: gda gda-device-tests run-mpi-gda
GDA_RANKS_PER_NODE ?= 1
GDA_NODE0_ENV ?= $(INTER_NODE0_ENV) $(MPI_ENV_FLAG) CUDA_VISIBLE_DEVICES=0
GDA_NODE1_ENV ?= $(INTER_NODE1_ENV) $(MPI_ENV_FLAG) CUDA_VISIBLE_DEVICES=1
GDA_TEST_ARGS ?= -b 16K -e 1M -f 2 -R 2
ifeq ($(USE_XPUNETIO)$(KERNEL_PLATFORM),1nvidia)
GDA_DEVICE_OBJ := $(KERNEL_OBJ_DIR)/device_api_gda.o
GDA_TARGET := $(BINDIR)/test_device_api_gda
.PHONY: kernel-gda-check
kernel-gda-check: $(DEVICE_TEST_CONFIG_STAMP) | require-compile-kernel
	@$(MAKE) -C $(KERNEL_DIR)/nvidia device_api_gda.o

$(GDA_DEVICE_OBJ): kernel-gda-check
	@test -f $@

$(OBJDIR)/test_device_api_gda.o: test_device_api_gda.cpp \
    $(KERNEL_DIR)/include/net_gda_test.h $(DEVICE_TEST_CONFIG_STAMP) | require-compile-kernel
	@mkdir -p $(OBJDIR)
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -c -o $@ $< \
	    -MMD -MP -MF $@.d -MT $@ $(ALL_INCLUDES)
-include $(OBJDIR)/test_device_api_gda.o.d
$(GDA_TARGET): $(OBJDIR)/test_device_api_gda.o $(GDA_DEVICE_OBJ) $(TOOLS_OBJ)
	@mkdir -p $(BINDIR)
	@$(CXX) $(CXXFLAGS) -o $@ $^ $(ALL_LINK)

gda: require-compile-kernel $(GDA_TARGET) $(GDA_HOST_TARGET)
gda-device-tests: gda
	@$(GDA_TARGET) --synthetic
	@$(GDA_HOST_TARGET)

# GDA_ENV uses the common settings directly: it must not inherit Proxy=0.
GDA_ENV := $(DEVICE_TEST_ENV) $(MPI_ENV_FLAG) FLAGCX_P2P_DISABLE=1 \
           $(MPI_ENV_FLAG) FLAGCX_GDA_ENABLE=1
run-mpi-gda: $(GDA_TARGET)
	$(MPIRUN) $(MPI_ROOT_ARGS) $(MPI_EXTRA_ARGS) \
		-n $(GDA_RANKS_PER_NODE) $(GDA_ENV) $(GDA_NODE0_ENV) \
		$(GDA_TARGET) $(GDA_TEST_ARGS) \
		: -n $(GDA_RANKS_PER_NODE) $(GDA_ENV) $(GDA_NODE1_ENV) \
		$(GDA_TARGET) $(GDA_TEST_ARGS)
else
gda gda-device-tests run-mpi-gda:
	@echo "Net GDA test requires USE_NVIDIA=1 USE_XPUNETIO=1"
endif

run: require-compile-kernel run-unit run-mpi

$(OBJDIR)/test_device_api_inter.o $(OBJDIR)/test_device_ir_inter.o \
$(OBJDIR)/test_device_ir_unified_intra.o $(OBJDIR)/test_device_ir_unified_inter.o: \
    $(KERNEL_DIR)/include/device_signal_test_layout.h \
    $(PROJECT_ROOT)/test/include/device_signal_test.h

$(OBJDIR)/test_device_ir_unified_intra.o $(OBJDIR)/test_device_ir_unified_inter.o: \
    device_api_test_buffer.h

ifeq ($(DEVICE_API_BACKEND)$(KERNEL_PLATFORM),shmemascend)
$(OBJDIR)/test_device_ir_unified_intra.o $(OBJDIR)/test_device_ir_unified_inter.o: \
    $(PROJECT_ROOT)/flagcx/adaptor/include/device_api/aclshmem_state_layout.h
endif

ifeq ($(KERNEL_PLATFORM),ppu)
$(PPU_HOST_OBJECTS): $(MAKEFILE_LIST)
.PHONY: ppu_test_config_force
ifneq ($(PPU_TEST_CONFIG_CHANGED),)
# 显式重编译和重链接，避免快速配置切换被低精度时间戳遗漏。
$(PPU_HOST_OBJECTS) $(MPI_TARGETS) $(FIFO_PUBLISH_TARGET): ppu_test_config_force
endif
endif

# Keep the consumer's generated dependencies out of PPU's MAKEFILE_LIST above.
-include $(FIFO_PUBLISH_OBJ).d
