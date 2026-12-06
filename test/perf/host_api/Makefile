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

ALL_LINK := $(FLAGCX_LINK) $(MPI_LINK) $(DEVICE_LINK) -ldl

ifeq ($(USE_KUNLUNXIN), 1)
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

$(BINDIR)/perf_%: test_%.cpp $(COMMON_SRCS) $(PROJECT_ROOT)/test/include/perf_suite.h $(PROJECT_ROOT)/test/include/perf_suite_stats.h $(PROJECT_ROOT)/test/include/perf_suite_probe.h
	@mkdir -p $(BINDIR)
	@echo "Compiling $@"
	@$(CXX) $(CXXFLAGS) -o $@ $< $(COMMON_SRCS) $(ALL_INCLUDES) $(ALL_LINK)

# CI preflight helper is deliberately excluded from the legacy perf sweep.
$(BINDIR)/perf_topology: unirunner_perf_topology.cpp
	@mkdir -p $(BINDIR)
	$(CXX) $(CXXFLAGS) -o $@ $< $(ALL_INCLUDES) $(ALL_LINK)

$(BINDIR)/perf_net_pair: unirunner_perf_net_pair.cpp
	@mkdir -p $(BINDIR)
	$(CXX) $(CXXFLAGS) -o $@ $< $(ALL_INCLUDES) $(ALL_LINK)

$(BINDIR)/perf_native_graph: unirunner_perf_native_graph.cpp
	@mkdir -p $(BINDIR)
	$(CXX) $(CXXFLAGS) -o $@ $< $(ALL_INCLUDES) $(ALL_LINK)

clean:
	@rm -rf $(BUILDDIR)
