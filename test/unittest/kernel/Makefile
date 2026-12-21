include ../../make.inc

# Local include directories for test fixtures
LOCAL_INCLUDE := -I$(abspath include)

# device_api.cu object (compiled in test/kernel/[platform]/)
DEVICE_API_OBJ := $(KERNEL_OBJ_DIR)/device_api.o
DEVICE_API_INCLUDE := $(KERNEL_INCLUDE)

# Device-link object (only needed for NVSHMEM). KLX XSHMEM device code is
# linked directly into device_api.o.
ifeq ($(DEVICE_API_BACKEND)$(KERNEL_PLATFORM), shmemklx)
DLINK_OBJ :=
else ifeq ($(DEVICE_API_BACKEND),shmem)
DLINK_OBJ := $(KERNEL_OBJ_DIR)/dlink_api.o
else
DLINK_OBJ :=
endif

# Device linking provided by make.inc (DEVICE_LINK, DEVICE_HOME, etc.)
MPI_LINKER := $(CXX)
MPI_LINK_FLAGS :=
ifeq ($(USE_DU), 1)
# DU kernel objects use relocatable HIP device code; only the MPI binary
# links them, so keep host-only unit tests on g++.
MPI_LINKER := $(DEVICE_COMPILER)
MPI_LINK_FLAGS := -fgpu-rdc -no-pie
endif

# Environment variables to force hetero mode on single node
HETERO_ENV := FLAGCX_USE_HETERO_COMM=1 FLAGCX_MEM_ENABLE=1 FLAGCX_VMM_ENABLE=0 FLAGCX_P2P_DISABLE=1

# [unit] tests: test_*.cpp — no MPI, no GPU required
UNIT_SRCS   := $(wildcard test_*.cpp)
UNIT_OBJS   := $(UNIT_SRCS:%.cpp=$(OBJDIR)/%.o)
UNIT_TARGET := $(BINDIR)/kernel_unit_tests

# [mpi] tests: coll_*.cpp + fixture sources + main_mpi.cpp — requires MPI + GPUs
MPI_SRCS   := $(wildcard coll_*.cpp) flagcx_kernel_test.cpp deviceapi_test.cpp main_mpi.cpp
MPI_OBJS   := $(MPI_SRCS:%.cpp=$(OBJDIR)/%.o)
MPI_TARGET := $(BINDIR)/kernel_mpi_tests

.PHONY: all clean require-compile-kernel run-unit run-mpi run device-api-obj

# Only build targets that have sources
ALL_TARGETS :=
ifeq ($(COMPILE_KERNEL),1)
ifneq ($(MPI_SRCS),)
ALL_TARGETS += $(MPI_TARGET)
endif
endif
ifneq ($(UNIT_SRCS),)
ALL_TARGETS += $(UNIT_TARGET)
endif

all: $(ALL_TARGETS)

require-compile-kernel:
	$(REQUIRE_COMPILE_KERNEL)

$(MPI_TARGET) $(MPI_OBJS) device-api-obj run-mpi: | require-compile-kernel

# Build device_api.o (and dlink_api.o if DEVICE_API_BACKEND=shmem) from test/kernel/
DEVICE_API_TARGETS := device_api.o
ifneq ($(DLINK_OBJ),)
DEVICE_API_TARGETS += dlink_api.o
endif

device-api-obj:
	@$(MAKE) -C $(KERNEL_DIR) $(DEVICE_API_TARGETS)

ifneq ($(UNIT_SRCS),)
$(UNIT_TARGET): $(UNIT_OBJS)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(CXX) $^ -o $@ $(FLAGCX_LINK) $(GTEST_LINK)
endif

$(MPI_TARGET): device-api-obj $(MPI_OBJS)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(MPI_LINKER) $(MPI_LINK_FLAGS) $(MPI_OBJS) $(DEVICE_API_OBJ) $(DLINK_OBJ) -o $@ $(FLAGCX_LINK) $(GTEST_LINK) $(MPI_LINK) $(DEVICE_LINK)

$(OBJDIR)/test_%.o: test_%.cpp
	@mkdir -p $(OBJDIR)
	@echo "Compiling $<"
	@$(CXX) $< -o $@ -c $(CXXFLAGS) $(FLAGCX_INCLUDES) $(GTEST_INCLUDE) $(FIXTURE_INCLUDE) $(LOCAL_INCLUDE)

$(OBJDIR)/%.o: %.cpp
	@mkdir -p $(OBJDIR)
	@echo "Compiling $<"
	@$(CXX) $< -o $@ -c $(CXXFLAGS) $(FLAGCX_INCLUDES) $(GTEST_INCLUDE) $(FIXTURE_INCLUDE) $(UNITTEST_INCLUDE) $(LOCAL_INCLUDE) $(DEVICE_API_INCLUDE) $(MPI_INCLUDE)

clean:
	@rm -rf $(BUILDDIR)

ifneq ($(UNIT_SRCS),)
run-unit: $(UNIT_TARGET)
	@$(UNIT_TARGET)
else
run-unit:
	@echo "No unit tests found in kernel"
endif

run-mpi: $(MPI_TARGET)
	@$(HETERO_ENV) mpirun --allow-run-as-root -np 4 $(MPI_TARGET)

ifeq ($(COMPILE_KERNEL),1)
run: run-unit run-mpi
else
run: run-unit
endif
