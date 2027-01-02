# test/kernel/Makefile
# Dispatches kernel compilation to the active platform subdirectory.

include ../make.inc

KERNEL_PLATFORM_DIR := $(CURDIR)/$(KERNEL_PLATFORM)

# Known targets that consumers request
FORWARD_TARGETS := device_api.o device_ir.o nvshmem_adaptor_kernel.o \
    gdr_visibility.o dlink.o dlink_api.o dlink_ir.o dlink_shmem_test.o

# Forward a multi-goal request once. Separate submakes cannot see that
# device_api.o and dlink_api.o share a producer and can race under -j.
.DEFAULT_GOAL := all
.PHONY: all clean $(FORWARD_TARGETS) dispatch
requested := $(filter all $(FORWARD_TARGETS),$(MAKECMDGOALS))
all $(FORWARD_TARGETS): dispatch
dispatch:
	@$(MAKE) -C $(KERNEL_PLATFORM_DIR) $(if $(requested),$(requested),all) \
		DEVICE_API_BACKEND=$(DEVICE_API_BACKEND) SHMEM_HOME=$(SHMEM_HOME)

ifeq ($(strip $(KERNEL_PLATFORM)),)
clean:
	@$(MAKE) -C $(CURDIR)/nvidia clean
	@$(MAKE) -C $(CURDIR)/du clean
else
clean:
	@$(MAKE) -C $(KERNEL_PLATFORM_DIR) clean
endif
