include ../../make.inc
.DEFAULT_GOAL := all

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

# Device-link object (only needed for NVSHMEM). KLX selects xccl xshmem with the
# same USE_SHMEM switch, but its device code is linked into device_api.o and it
# needs no nvshmem_state_sync.o (device state is passed as a kernel argument).
ifeq ($(USE_SHMEM)$(KERNEL_PLATFORM), 1klx)
DLINK_OBJ :=
SHMEM_SYNC_OBJ :=
else ifeq ($(USE_SHMEM), 1)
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
$(GDA_PROXY_OBJ): $(KERNEL_DIR)/nvidia/gda_proxy_benchmark.cu $(KERNEL_DIR)/include/gda_proxy_benchmark.h
	@$(MAKE) -C $(KERNEL_DIR)/nvidia gda_proxy_benchmark.o

$(BINDIR)/perf_internode_gda_proxy: test_internode_gda_proxy.cpp $(COMMON_SRCS) $(GDA_PROXY_OBJ) \
    $(KERNEL_DIR)/include/gda_proxy_benchmark.h \
    $(PROJECT_ROOT)/test/fixtures/device_api_test_session.hpp \
    $(PROJECT_ROOT)/test/include/device_api_window.h
	@mkdir -p $(BINDIR)
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -o $@ \
	    $< $(COMMON_SRCS) $(GDA_PROXY_OBJ) \
	    $(ALL_INCLUDES) $(FIXTURE_INCLUDE) $(ALL_LINK)

-include $(GDA_PROXY_OBJ).d

gda_proxy: require-compile-kernel $(BINDIR)/perf_internode_gda_proxy
else
gda_proxy:
	$(error gda_proxy requires USE_NVIDIA=1 USE_XPUNETIO=1 COMPILE_KERNEL=1)
endif

all: require-compile-kernel $(BINS)

require-compile-kernel:
	$(REQUIRE_COMPILE_KERNEL)

$(BINS) $(DEVICE_API_OBJ) $(DLINK_OBJ) $(SHMEM_SYNC_OBJ): | require-compile-kernel

# Build kernel objects via dispatcher
KERNEL_TARGETS := device_api.o
ifneq ($(DLINK_OBJ),)
KERNEL_TARGETS += dlink_api.o
endif

$(DEVICE_API_OBJ) $(DLINK_OBJ):
	@$(MAKE) -C $(KERNEL_DIR) $(KERNEL_TARGETS)

# Build nvshmem_state_sync.o only for NVSHMEM. XSHMEM passes its device state
# through the DevComm value and has no consumer-binary constant to synchronize.
ifneq ($(SHMEM_SYNC_OBJ),)
$(SHMEM_SYNC_OBJ): $(SHMEM_ADAPTOR_DIR)/nvshmem_state_sync.cc
	@mkdir -p $(OBJDIR)
	@echo "Compiling nvshmem_state_sync.cc"
	@$(CXX) -std=c++17 -c -o $@ $< \
		$(SHMEM_INCLUDE) $(FLAGCX_INCLUDES) \
		-I$(PROJECT_ROOT)/flagcx/adaptor/include/device_api $(DEVICE_INCLUDE)
endif

ifeq ($(USE_DU), 1)
# Compile host sources separately. DU's HIP linker needs object-only inputs
# when it performs the final device link for the relocatable kernel object.
PERF_HOST_OBJS := $(SRCS:test_%.cpp=$(OBJDIR)/perf_%.o)
.SECONDARY: $(PERF_HOST_OBJS)

$(TOOLS_OBJ): $(TOOLS_SRC)
	@mkdir -p $(OBJDIR)
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -c -o $@ $< $(ALL_INCLUDES)

$(OBJDIR)/perf_%.o: test_%.cpp | require-compile-kernel
	@mkdir -p $(OBJDIR)
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -c -o $@ $< $(ALL_INCLUDES)

$(BINDIR)/perf_%: $(OBJDIR)/perf_%.o $(TOOLS_OBJ) $(DEVICE_API_OBJ) $(DLINK_OBJ) $(SHMEM_SYNC_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Linking $@"
	@$(DEVICE_COMPILER) -fgpu-rdc -no-pie -o $@ $^ $(ALL_LINK)
else
$(BINDIR)/perf_%: test_%.cpp $(COMMON_SRCS) $(DEVICE_API_OBJ) $(DLINK_OBJ) $(SHMEM_SYNC_OBJ)
	@mkdir -p $(BINDIR)
	@echo "Compiling $@"
	@$(CXX) $(CXXFLAGS) $(HOST_ADAPTOR_DEFINE) -o $@ $< $(COMMON_SRCS) $(DEVICE_API_OBJ) $(SHMEM_SYNC_OBJ) $(DLINK_OBJ) $(ALL_INCLUDES) $(ALL_LINK)
endif

clean:
	@rm -rf $(BUILDDIR)

.PHONY: musa-moe-ll
ifeq ($(USE_MUSA),1)
MUSA_MOE_LL_DIR := $(BINDIR)/musa_moe_ll
musa-moe-ll: require-compile-kernel $(MUSA_MOE_LL_DIR)/libflagcx_moe_ll_endpoint.so \
                           $(MUSA_MOE_LL_DIR)/libflagcx_moe_ll.so

$(MUSA_MOE_LL_DIR)/libflagcx_moe_ll_endpoint.so: musa_moe_ll/endpoint.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -O2 -fPIC -shared $(FLAGCX_INCLUDES) -o $@ $< $(FLAGCX_LINK)

$(MUSA_MOE_LL_DIR)/libflagcx_moe_ll.so: musa_moe_ll/transport.mu
	@mkdir -p $(@D)
	$(DEVICE_COMPILER) -std=c++17 -O2 -mtgpu --musa-path=$(DEVICE_HOME) \
	    --offload-arch=$(MUSA_ARCH) -DFLAGCX_MUSA_DEVICE_COMPILE=1 \
	    -DFLAGCX_MUSA_PROXY_COMPLETION_SYNC=0 -fPIC -shared $(ADAPTOR_DEFINE) \
	    $(ALL_INCLUDES) -o $@ $< $(FLAGCX_LINK) $(DEVICE_LINK)
else
musa-moe-ll:
	$(error musa-moe-ll requires USE_MUSA=1 COMPILE_KERNEL=1)
endif
