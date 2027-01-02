include ../../make.inc
.DEFAULT_GOAL := all
.DELETE_ON_ERROR:

# Each test_*.cpp becomes its own binary: $(BINDIR)/perf_<name>
SRCS := $(wildcard test_*.cpp)
ifneq ($(USE_XPUNETIO)$(USE_NVIDIA),11)
SRCS := $(filter-out test_internode_gda_proxy.cpp,$(SRCS))
endif
BINS := $(SRCS:test_%.cpp=$(BINDIR)/perf_%)

# Shared source files
TOOLS_SRC   := $(PROJECT_ROOT)/test/tools.cc
COMMON_SRCS := $(TOOLS_SRC)
TOOLS_OBJ   := $(OBJDIR)/tools.o

# Shared device kernel object (built in test/kernel/[platform]/)
DEVICE_API_OBJ := $(KERNEL_OBJ_DIR)/device_api.o
PERF_KERNEL_BUILD := $(abspath $(KERNEL_OBJ_DIR)/..)

# Only NVSHMEM needs the extra device link and host state synchronization.
ifeq ($(DEVICE_API_BACKEND)/$(KERNEL_PLATFORM),shmem/nvidia)
DLINK_OBJ := $(KERNEL_OBJ_DIR)/dlink_api.o
SHMEM_ADAPTOR_DIR := $(PROJECT_ROOT)/test/unittest/shmem_adaptor
SHMEM_SYNC_OBJ := $(OBJDIR)/nvshmem_state_sync.o
else
DLINK_OBJ :=
SHMEM_SYNC_OBJ :=
endif

# Includes
ALL_INCLUDES := $(FLAGCX_INCLUDES) $(PERF_INCLUDE) $(MPI_INCLUDE) \
    -I$(PROJECT_ROOT)/flagcx/core -I$(PROJECT_ROOT)/flagcx/service \
    $(KERNEL_INCLUDE) $(DEVICE_INCLUDE) $(SHMEM_INCLUDE)

ALL_LINK := $(FLAGCX_LINK) $(MPI_LINK) $(DEVICE_LINK)

# Kunlunxin: device_api.o (native xshmem kernel) references xshmem host symbols
# that live in libbkcl, and the XRE runtime libs. libflagcx.so imports (not
# exports) these, so the executable must link them explicitly. Add rpaths so the
# binary finds libbkcl / libxpurt* at runtime.
ifeq ($(USE_KUNLUNXIN), 1)
ALL_LINK += -L$(CCL_LIB) -Wl,-rpath,$(CCL_LIB) $(CCL_LINK) \
            -Wl,-rpath,$(DEVICE_LIB)
endif

ifeq ($(COMPILE_KERNEL),1)
CXXFLAGS += -DCOMPILE_KERNEL
endif

.PHONY: all clean require-compile-kernel gda_proxy

ifeq ($(USE_XPUNETIO)$(USE_NVIDIA),11)
GDA_PROXY_OBJ := $(KERNEL_OBJ_DIR)/gda_proxy_benchmark.o
# Run the recursive build as the object's recipe. Make then rechecks its
# timestamp before deciding whether the benchmark needs to be relinked.
$(GDA_PROXY_OBJ): perf-config-force | require-compile-kernel
	@$(MAKE) -C $(KERNEL_DIR)/nvidia BUILDDIR=$(PERF_KERNEL_BUILD) gda_proxy_benchmark.o

$(BINDIR)/perf_internode_gda_proxy: test_internode_gda_proxy.cpp $(COMMON_SRCS) $(GDA_PROXY_OBJ) \
    $(KERNEL_DIR)/include/gda_proxy_benchmark.h \
    $(PROJECT_ROOT)/test/fixtures/device_api_test_session.hpp \
    $(PROJECT_ROOT)/test/include/device_api_window.h
	@mkdir -p $(BINDIR)
	@$(call test_cached_step,$(perf_link_key),$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -o $@ \
	    $< $(COMMON_SRCS) $(GDA_PROXY_OBJ) $(ALL_INCLUDES) $(FIXTURE_INCLUDE) $(ALL_LINK))

gda_proxy: require-compile-kernel $(BINDIR)/perf_internode_gda_proxy
else
gda_proxy:
	$(error gda_proxy requires USE_NVIDIA=1 USE_XPUNETIO=1 COMPILE_KERNEL=1)
endif

all: require-compile-kernel $(BINS)

require-compile-kernel:
	$(REQUIRE_COMPILE_KERNEL)

$(BINS) $(DEVICE_API_OBJ) $(DLINK_OBJ) $(SHMEM_SYNC_OBJ): | require-compile-kernel

# Recheck the leaf's configuration even if another target has already
# built these files. NVIDIA dlink_api.o depends on device_api.o, so one
# dispatch is sufficient even with parallel consumers.
.PHONY: perf-kernel-check perf-config-force
perf-kernel-check: | require-compile-kernel
	@$(MAKE) -C $(KERNEL_DIR) BUILDDIR=$(PERF_KERNEL_BUILD) $(if $(DLINK_OBJ),dlink_api.o,device_api.o)

$(DEVICE_API_OBJ) $(DLINK_OBJ): perf-kernel-check
	@test -f $@

.PHONY: config_check
$(BINS): config_check
perf_link_key = $(PERF_LINK_CONFIG) $(call test_generations,$(filter %.o,$^))

# Command changes do not affect source timestamps. Keep link-only changes
# separate so that DU host objects and the NVSHMEM helper can be reused.
PERF_COMPILE_CONFIG := $(DEVICE_API_BACKEND) $(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) $(ALL_INCLUDES) $(FIXTURE_INCLUDE)
PERF_LINK_CONFIG := $(PERF_COMPILE_CONFIG) $(DEVICE_COMPILER) $(DEVICE_COMPILER_GENCODE) \
    $(ADAPTOR_DEFINE) $(CCL_INCLUDE) $(SHMEM_HOME) \
    $(DEVICE_API_OBJ) $(DLINK_OBJ) $(SHMEM_SYNC_OBJ) $(ALL_LINK)

# Build nvshmem_state_sync.o only for NVSHMEM. XSHMEM passes its device state
# through the DevComm value and has no consumer-binary constant to synchronize.
ifneq ($(SHMEM_SYNC_OBJ),)
$(SHMEM_SYNC_OBJ): $(SHMEM_ADAPTOR_DIR)/nvshmem_state_sync.cc
	@mkdir -p $(OBJDIR)
	@echo "Compiling nvshmem_state_sync.cc"
	@$(RM) $@.config
	@$(CXX) -std=c++17 -c -o $@ $< \
		$(SHMEM_INCLUDE) $(FLAGCX_INCLUDES) \
		-I$(PROJECT_ROOT)/flagcx/adaptor/include/device_api $(DEVICE_INCLUDE)
	@$(call test_config_save,$(PERF_COMPILE_CONFIG))
endif

ifeq ($(USE_DU), 1)
# Compile host sources separately. DU's HIP linker needs object-only inputs
# when it performs the final device link for the relocatable kernel object.
PERF_HOST_OBJS := $(SRCS:test_%.cpp=$(OBJDIR)/perf_%.o) $(TOOLS_OBJ)
.SECONDARY: $(PERF_HOST_OBJS)

$(TOOLS_OBJ): $(TOOLS_SRC)
	@mkdir -p $(OBJDIR)
	@$(RM) $@.config
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -c -o $@ $< $(ALL_INCLUDES)
	@$(call test_config_save,$(PERF_COMPILE_CONFIG))

$(OBJDIR)/perf_%.o: test_%.cpp | require-compile-kernel
	@mkdir -p $(OBJDIR)
	@$(RM) $@.config
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -c -o $@ $< $(ALL_INCLUDES)
	@$(call test_config_save,$(PERF_COMPILE_CONFIG))

perf_inputs = $(OBJDIR)/perf_$*.o $(TOOLS_OBJ) $(DEVICE_API_OBJ) $(DLINK_OBJ) $(SHMEM_SYNC_OBJ)
perf_command = $(DEVICE_COMPILER) -fgpu-rdc -no-pie -o $@ $(perf_inputs) $(ALL_LINK)
$(BINDIR)/perf_%: $(OBJDIR)/perf_%.o $(TOOLS_OBJ) $(DEVICE_API_OBJ) $(DLINK_OBJ) $(SHMEM_SYNC_OBJ)
else
perf_command = $(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -o $@ test_$*.cpp $(COMMON_SRCS) \
    $(DEVICE_API_OBJ) $(SHMEM_SYNC_OBJ) $(DLINK_OBJ) $(ALL_INCLUDES) $(ALL_LINK)
$(BINDIR)/perf_%: test_%.cpp $(COMMON_SRCS) $(DEVICE_API_OBJ) $(DLINK_OBJ) $(SHMEM_SYNC_OBJ)
endif
	@mkdir -p $(BINDIR)
	@$(call test_cached_step,$(perf_link_key),$(perf_command))

PERF_CHANGED := $(call test_config_changed,$(PERF_HOST_OBJS) $(SHMEM_SYNC_OBJ),$(PERF_COMPILE_CONFIG))
ifneq ($(PERF_CHANGED),)
$(PERF_CHANGED): perf-config-force
endif

clean:
	@rm -rf $(BUILDDIR)
