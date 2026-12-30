# These native compiler invocations do not produce dependency files.
# Track the shared facade and the inline IR implementation independently.
native_api_headers := $(wildcard $(PROJECT_ROOT)/flagcx/adaptor/include/device_api/*.h) \
    $(PROJECT_ROOT)/flagcx/adaptor/include/device_utils.h
native_ir_headers := $(wildcard $(PROJECT_ROOT)/bindings/ir/flagcx_device*.h)
ifeq ($(USE_KUNLUNXIN),1)
native_ir_headers += $(wildcard $(PROJECT_ROOT)/bindings/ir/kunlunxin/*.h)
endif
$(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o: $(native_api_headers)
$(OBJDIR)/device_ir.o: $(native_ir_headers)
