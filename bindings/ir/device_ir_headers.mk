# Headers needed by a standalone Device API bitcode consumer, plus the six
# public headers the wheel already exports. Keep the source tree out of the
# consumer compile path so missing exports fail during consumer builds.
.DEFAULT_GOAL := all
ifeq ($(filter-out headers clean,$(MAKECMDGOALS)),)
ifneq ($(strip $(MAKECMDGOALS)),)
IR_HEADERS_ONLY := 1
endif
endif

IR_COMMON_HEADERS := \
	flagcx_device_wrapper.h \
	flagcx_device_scalar_ir.h \
	flagcx_device_unified_ir.h \
	flagcx_device_api.h \
	flagcx_device_core.h \
	flagcx_device_enums.h \
	comm_traits.h \
	notification.h \
	platform_traits.h \
	atomic_traits.h \
	atomic_ops.h \
	default_comm_traits.h \
	default_completion.h \
	completion_sequence.h \
	fifo_producer_gate.h \
	device_utils.h \
	flagcx.h \
	flagcx_kernel.h \
	flagcx_kernel_core.h \
	flagcx_p2p.h

IR_HEADER_NAMES := $(IR_COMMON_HEADERS) $(IR_PLATFORM_HEADERS)
IR_HEADER_TARGETS := $(addprefix $(INCLUDEDIR)/,$(IR_HEADER_NAMES))
IR_HEADER_MANIFEST := $(INCLUDEDIR)/.flagcx_device_headers

IR_HEADER_ROOTS := \
	$(FLAGCX_ROOT)/bindings/ir \
	$(FLAGCX_ROOT)/flagcx/include \
	$(FLAGCX_ROOT)/flagcx/adaptor/include \
	$(FLAGCX_ROOT)/flagcx/adaptor/include/device_api

# Use explicit sources so relative subdirectories and .cuh files retain their
# layout. The same basename can also be exported through an SDK include alias.
ir_header_source = $(firstword $(wildcard $(addsuffix /$(1),$(IR_HEADER_ROOTS))))
$(foreach header,$(IR_HEADER_NAMES),$(if $(call ir_header_source,$(header)),,$(error Missing Device IR header: $(header))))
$(foreach header,$(IR_HEADER_NAMES),$(eval $(INCLUDEDIR)/$(header): $(call ir_header_source,$(header)) ir_header_force))

# Stage next to the destination for atomic replacement. A temporary directory
# lets cp and printf create files with their normal permissions.
define ir_write_export
mkdir -p "$(@D)"; \
tmp=$$(mktemp -d "$(@D)/.device-ir.XXXXXXXX"); \
trap 'rm -rf "$$tmp"' 0; \
trap 'exit 1' 1 2 3 15; \
$(1) "$$tmp/export"; \
mv -f "$$tmp/export" "$@"
endef

# A restored header may be as new as its source but belong to a different ABI.
# Only cmp status 1 means different contents. Fail on comparison errors.
$(IR_HEADER_TARGETS):
	@set -e; \
	if [ -f "$@" ] && [ ! -L "$@" ]; then \
		cmp -s "$<" "$@" && exit 0; \
		test $$? -eq 1 || { echo "Cannot compare $< and $@" >&2; exit 1; }; \
	fi; \
	test ! -d "$@"; \
	$(call ir_write_export,cp "$<")

$(IR_HEADER_MANIFEST): $(IR_HEADER_TARGETS) ir_header_force
	@set -e; test ! -d "$@"; \
	$(call ir_write_export,printf '%s\n' $(IR_HEADER_NAMES) >)

headers: $(IR_HEADER_MANIFEST)

.PHONY: headers ir_header_force
ir_header_force:
