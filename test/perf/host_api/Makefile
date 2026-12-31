include ../../make.inc

# Each test_*.cpp becomes its own binary: $(BINDIR)/perf_<name>
SRCS := $(wildcard test_*.cpp)
BINS := $(SRCS:test_%.cpp=$(BINDIR)/perf_%)

# Shared source files compiled into every binary
TOOLS_SRC      := $(PROJECT_ROOT)/test/tools.cc
PERF_COMMON_SRC := $(PROJECT_ROOT)/test/perf_common.cc
COMMON_SRCS    := $(TOOLS_SRC) $(PERF_COMMON_SRC)

# Includes: flagcx (all subdirs), perf common headers, MPI, JSON
# Some tests (core_sendrecv, ipc_sendrecv, put) include internal headers
# from flagcx/core and flagcx/service directly, so we add those too.
ALL_INCLUDES := $(FLAGCX_INCLUDES) $(PERF_INCLUDE) $(MPI_INCLUDE) \
    -I$(PROJECT_ROOT)/flagcx/core -I$(PROJECT_ROOT)/flagcx/service \
    -I$(PROJECT_ROOT)

ALL_LINK := $(FLAGCX_LINK) $(MPI_LINK) $(DEVICE_LINK)

ifeq ($(USE_KUNLUNXIN), 1)
$(BINDIR)/perf_p2p_engine: CXXFLAGS += $(HOST_ADAPTOR_DEFINE)
ALL_LINK += -L$(CCL_LIB) -Wl,-rpath,$(CCL_LIB) $(CCL_LINK) \
            -Wl,-rpath,$(DEVICE_LIB)
endif

.PHONY: all clean

all: $(BINS)

PERF_DATA_CHECK_BINS := $(addprefix $(BINDIR)/perf_,\
    alltoall alltoallv sendrecv allgather broadcast gather scatter)
$(PERF_DATA_CHECK_BINS): perf_alltoall_check.h

PERF_REDUCE_CHECK_BINS := $(addprefix $(BINDIR)/perf_,\
    allreduce reduce reducescatter)
$(PERF_REDUCE_CHECK_BINS): perf_reduce_check.h

$(BINDIR)/perf_%: test_%.cpp $(COMMON_SRCS) $(PROJECT_ROOT)/test/include/perf_ci.h $(PROJECT_ROOT)/test/include/perf_common.h
	@mkdir -p $(BINDIR)
	@echo "Compiling $@"
	@$(CXX) $(CXXFLAGS) -o $@ $< $(COMMON_SRCS) $(ALL_INCLUDES) $(ALL_LINK)

include ../../p2p_mode.mk
$(BINDIR)/perf_p2p_engine: $(P2P_MODE_FILE)
$(BINDIR)/perf_p2p_engine: ALL_LINK += -ldl

clean:
	@rm -rf $(BUILDDIR)

# Separate process with stub callbacks. Never substitute callbacks in a timed run.
.PHONY: check-dispatch
check-dispatch:
	@mkdir -p $(BINDIR)
	$(CXX) $(CXXFLAGS) -o $(BINDIR)/check_dispatch check_dispatch.cpp $(ALL_INCLUDES) $(ALL_LINK)
	$(BINDIR)/check_dispatch
