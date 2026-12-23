include ../../make.inc

UNIT_SRCS   := $(filter-out test_p2p_engine_read.cpp test_p2p_gpu_read.cpp test_p2p_visibility_policy.cpp test_p2p_batch.cpp,$(wildcard test_*.cpp))
# IB_P2P remains the legacy Engine's private net adaptor. Keep its original
# direct adaptor tests in the legacy build; the shared build does not link it.
ifeq ($(USE_SHARED_P2P_ENGINE),1)
UNIT_SRCS := $(filter-out test_p2p_adaptor.cpp,$(UNIT_SRCS))
UNIT_SRCS += test_p2p_engine_read.cpp test_p2p_visibility_policy.cpp
else
UNIT_SRCS := $(filter-out test_p2p_engine_isolation.cpp,$(UNIT_SRCS))
endif
UNIT_OBJS   := $(UNIT_SRCS:%.cpp=$(OBJDIR)/%.o)
MPI_SRCS    := coll_p2p_engine_write.cpp
MPI_OBJS    := $(MPI_SRCS:%.cpp=$(OBJDIR)/%.o)
GTEST_SRC_DIR := $(GTEST_SRC_ROOT)/src
GTEST_OBJS := $(OBJDIR)/gtest/gtest-all.o $(OBJDIR)/gtest/gtest_main.o
UNIT_TARGET := $(BINDIR)/p2p_unit_tests
MPI_TARGET  := $(BINDIR)/p2p_mpi_tests
MPIRUN      ?= mpirun

.PHONY: all clean run-unit run-mpi run

ALL_TARGETS :=
ifneq ($(UNIT_SRCS),)
ALL_TARGETS += $(UNIT_TARGET)
endif
ALL_TARGETS += $(MPI_TARGET)

all: $(ALL_TARGETS)

$(UNIT_TARGET): $(UNIT_OBJS) $(GTEST_OBJS)
	@mkdir -p $(BINDIR)
	@echo "Linking   $@"
	@$(CXX) $^ -o $@ $(FLAGCX_LINK) -lpthread

$(MPI_TARGET): $(MPI_OBJS)
	@mkdir -p $(BINDIR)
	@$(CXX) $^ -o $@ $(FLAGCX_LINK) $(MPI_LINK) -lpthread

$(OBJDIR)/test_%.o: test_%.cpp
	@mkdir -p $(OBJDIR)
	@echo "Compiling $<"
	@$(CXX) $< -o $@ -c $(CXXFLAGS) $(FLAGCX_INCLUDES) $(GTEST_INCLUDE) $(FIXTURE_INCLUDE)

$(OBJDIR)/coll_%.o: coll_%.cpp
	@mkdir -p $(OBJDIR)
	@$(CXX) $< -o $@ -c $(CXXFLAGS) $(FLAGCX_INCLUDES) $(MPI_INCLUDE)

$(OBJDIR)/gtest/%.o: $(GTEST_SRC_DIR)/%.cc
	@mkdir -p $(dir $@)
	@echo "Compiling $<"
	@$(CXX) $< -o $@ -c $(CXXFLAGS) $(GTEST_INCLUDE) -I$(GTEST_SRC_ROOT)

include ../../p2p_mode.mk

ifeq ($(USE_SHARED_P2P_ENGINE),1)
# Linux host-only provider interposition. Never link these stubs into GTest.
.PHONY: run-lifecycle
LIFECYCLE_TARGET := $(BINDIR)/mock_engine_lifecycle$(if $(filter 1,$(USE_IBUC)),_ibuc)
$(LIFECYCLE_TARGET): mock_engine_lifecycle.cpp $(P2P_MODE_FILE)
	@mkdir -p $(BINDIR)
	@$(CXX) $(CXXFLAGS) -UNDEBUG $(FLAGCX_INCLUDES) $< -o $@ -rdynamic $(FLAGCX_LINK) -lpthread -ldl

TOPOLOGY_TARGET := $(BINDIR)/mock_p2p_topology
$(TOPOLOGY_TARGET): mock_p2p_topology.cpp $(P2P_MODE_FILE)
	@mkdir -p $(BINDIR)
	@$(CXX) $(CXXFLAGS) -UNDEBUG $(FLAGCX_INCLUDES) $< -o $@ -rdynamic $(FLAGCX_LINK) -lpthread -ldl

run-lifecycle: $(LIFECYCLE_TARGET) $(TOPOLOGY_TARGET)
	@timeout 30s "$(TOPOLOGY_TARGET)"
	@timeout 30s "$<" --empty-ib
	@timeout 30s "$<" --failed-ib
	@FLAGCX_MR_SORTED_LOOKUP=0 timeout 30s "$<" --handshake
	@FLAGCX_MR_SORTED_LOOKUP=1 timeout 30s "$<" --handshake
	@FLAGCX_MR_SORTED_LOOKUP=0 timeout 30s "$<" --merged-ports
	@FLAGCX_MR_SORTED_LOOKUP=1 timeout 30s "$<" --merged-ports
	@timeout 30s "$<" --ib-port
ifeq ($(USE_IBUC),1)
	@timeout 30s "$<" --ibuc-first
endif
	@repeat=$${FLAGCX_LIFECYCLE_REPEAT:-1}; \
	case "$$repeat" in *[!0-9]*|0*) echo "Invalid FLAGCX_LIFECYCLE_REPEAT" >&2; exit 2;; esac; \
	for sorted in 0 1; do \
	  i=1; while [ "$$i" -le "$$repeat" ]; do \
	    seed=$${FLAGCX_TEST_SEED:-$$i}; \
	    echo "P2P lifecycle shared=$(USE_SHARED_P2P_ENGINE) sorted=$$sorted run=$$i/$$repeat seed=$$seed"; \
	    FLAGCX_TEST_SEED=$$seed FLAGCX_TEST_MR_FAILURES=1 FLAGCX_MR_SORTED_LOOKUP=$$sorted \
	      timeout --kill-after=5s 30s "$<" || exit $$?; \
	    i=$$((i + 1)); \
	  done; \
	done

endif

$(UNIT_OBJS) $(MPI_OBJS): $(P2P_MODE_FILE)

clean:
	@rm -rf $(BUILDDIR)

run-unit: $(UNIT_TARGET)
	@$(UNIT_TARGET)

run-mpi: $(MPI_TARGET)
	@$(MPIRUN) --allow-run-as-root -np 2 \
		-x FLAGCX_USE_HETERO_COMM=1 -x FLAGCX_MEM_ENABLE=1 \
		-x FLAGCX_VMM_ENABLE=0 -x LD_LIBRARY_PATH $(MPI_ENV) $(MPI_TARGET)

run: run-unit run-mpi
