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
	platform_traits.h \
	default_comm_traits.h \
	default_completion.h \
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
define ir_header_rule
$(INCLUDEDIR)/$(1): $(call ir_header_source,$(1))
	@mkdir -p $$(@D)
	cp -f $$< $$@
endef
$(foreach header,$(IR_HEADER_NAMES),$(if $(call ir_header_source,$(header)),,$(error Missing Device IR header: $(header))))
$(foreach header,$(IR_HEADER_NAMES),$(eval $(call ir_header_rule,$(header))))

headers: $(IR_HEADER_TARGETS)
	@printf '%s\n' $(IR_HEADER_NAMES) > $(IR_HEADER_MANIFEST)

.PHONY: headers
