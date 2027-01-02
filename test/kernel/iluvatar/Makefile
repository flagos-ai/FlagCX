# Iluvatar/CoreX Device API kernel compilation.

include ../../make.inc

ALL_INCLUDES := $(FLAGCX_INCLUDES) \
	-I$(PROJECT_ROOT)/flagcx/adaptor/include/device_api \
	-I$(PROJECT_ROOT)/bindings/ir \
	-I$(PROJECT_ROOT)/test/kernel/include \
	$(CCL_INCLUDE) \
	$(DEVICE_INCLUDE)

COREX_TEST_FLAGS := $(DEVICE_COMPILE_FLAG)

.PHONY: all clean device_api.o device_ir.o gdr_visibility.o dlink.o dlink_api.o dlink_ir.o

all: $(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o

device_api.o: $(OBJDIR)/device_api.o
device_ir.o: $(OBJDIR)/device_ir.o
gdr_visibility.o: $(OBJDIR)/gdr_visibility.o

$(OBJDIR)/gdr_visibility.o: gdr_visibility.cu \
	../include/gdr_visibility_test.h \
	../include/gdr_visibility_test_kernel.cuh
	@mkdir -p $(OBJDIR)
	@echo "Compiling gdr_visibility.cu (Iluvatar/CoreX)"
	@$(DEVICE_COMPILER) $(COREX_TEST_FLAGS) -o $@ $< $(ALL_INCLUDES) \
		$(ADAPTOR_DEFINE)

$(OBJDIR)/device_api.o: device_api.cu
	@mkdir -p $(OBJDIR)
	@$(RM) $@.config
	@echo "Compiling device_api.cu (Iluvatar/CoreX)"
	@rm -f $@.d $@.d.tmp
	@$(DEVICE_COMPILER) $(COREX_TEST_FLAGS) \
		-MF $@.d.tmp -MT $@ -o $@ $< $(ALL_INCLUDES) \
		-DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
	@mv -f $@.d.tmp $@.d
	@$(call test_config_save,$(KERNEL_CONFIG))

# Also upgrade objects built before depfile tracking. Failed compiles leave
# the depfile absent, so the next invocation retries the producer.
ifeq ($(wildcard $(OBJDIR)/device_api.o.d),)
.PHONY: device_api_dep_force
$(OBJDIR)/device_api.o: device_api_dep_force
endif
-include $(OBJDIR)/device_api.o.d

-include $(OBJDIR)/device_ir.d
$(OBJDIR)/device_ir.o: device_ir.cu
	@mkdir -p $(OBJDIR)
	@$(RM) $@.config
	@echo "Compiling device_ir.cu (Iluvatar/CoreX)"
	@$(DEVICE_COMPILER) $(COREX_TEST_FLAGS) -Wno-deprecated-declarations \
		-o $@ $< $(ALL_INCLUDES) -DCOMPILE_KERNEL $(ADAPTOR_DEFINE)
	@$(call test_config_save,$(KERNEL_CONFIG))

dlink.o dlink_api.o dlink_ir.o:
	@echo "Iluvatar/CoreX embeds the device image in each object; no dlink object is needed"

clean:
	@rm -rf $(BUILDDIR)

$(OBJDIR)/device_api.o $(OBJDIR)/device_ir.o: \
    ../include/device_signal_test_layout.h ../include/device_api.h ../include/device_ir.h

include ../include/device_kernel_dependencies.mk

include ../include/device_atomic_traits.mk

KERNEL_CONFIG := $(DEVICE_COMPILER) $(COREX_TEST_FLAGS) $(ALL_INCLUDES) $(ADAPTOR_DEFINE)
include ../include/device_kernel_config.mk
