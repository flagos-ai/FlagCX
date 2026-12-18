# Temporary compatibility for downstream builds. Remove these aliases after
# callers migrate to DEVICE_API_BACKEND. Resolve them before platform .mk
# files choose sources and libraries, including in standalone Device IR.
override legacy_device_options := $(foreach opt,USE_SHMEM PPU_VENDOR_DEVICE_API ENFLAME_DEVICE_API,  $(if $(filter-out undefined,$(origin $(opt))),$(opt)))
$(foreach opt,$(legacy_device_options),  $(if $(and $(filter 1,$(words $($(opt)))),$(filter 0 1,$($(opt)))),,    $(error $(opt) must be 0 or 1))  $(warning $(opt) deprecated. $(if $(filter 0,$($(opt))),Remove $(opt)=0,    Use DEVICE_API_BACKEND=$(if $(filter USE_SHMEM,$(opt)),shmem,ccl))))

ifeq ($(strip $(USE_SHMEM)),1)
DEVICE_API_BACKEND ?= shmem
ifneq ($(DEVICE_API_BACKEND),shmem)
$(error USE_SHMEM=1 requires DEVICE_API_BACKEND=shmem)
endif
else ifeq ($(strip $(USE_SHMEM)),0)
ifeq ($(DEVICE_API_BACKEND),shmem)
$(error USE_SHMEM=0 conflicts with DEVICE_API_BACKEND=shmem)
endif
endif

ifneq ($(filter 1,$(PPU_VENDOR_DEVICE_API) $(ENFLAME_DEVICE_API)),)
DEVICE_API_BACKEND ?= ccl
ifneq ($(DEVICE_API_BACKEND),ccl)
$(error PPU_VENDOR_DEVICE_API=1 or ENFLAME_DEVICE_API=1 requires DEVICE_API_BACKEND=ccl)
endif
endif
DEVICE_API_BACKEND ?= default
