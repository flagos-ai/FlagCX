# Shared contract for native, test and standalone Device IR builds.
# Platform makefiles select their source lists before including this file.
# Keep the build mode, platform and derived selection internal. Command-line
# assignments and make -e must not change them after sources were selected.
ifeq ($(DEVICE_API_IR),1)
include $(FLAGCX_ROOT)/makefiles/device_api_backend_compat.mk
endif

ifneq ($(origin FORCE_DEFAULT_PATH),undefined)
ifeq ($(strip $(FORCE_DEFAULT_PATH)),1)
ifneq ($(DEVICE_API_BACKEND),default)
$(error FORCE_DEFAULT_PATH=1 requires DEVICE_API_BACKEND=default)
endif
$(warning FORCE_DEFAULT_PATH deprecated. Use DEVICE_API_BACKEND=default)
else ifeq ($(strip $(FORCE_DEFAULT_PATH)),0)
$(warning FORCE_DEFAULT_PATH deprecated. Remove FORCE_DEFAULT_PATH=0 to keep the selected DEVICE_API_BACKEND)
else
$(error FORCE_DEFAULT_PATH must be 0 or 1)
endif
endif

ifneq ($(origin FLAGCX_FORCE_DEFAULT_PATH),undefined)
$(error FLAGCX_FORCE_DEFAULT_PATH was removed. Set DEVICE_API_BACKEND=default)
endif

ifneq ($(DEVICE_API_IR),1)
ifeq ($(origin ADAPTOR_FLAG),command line)
$(error Set DEVICE_API_BACKEND instead of overriding ADAPTOR_FLAG)
else ifeq ($(origin ADAPTOR_FLAG),environment override)
$(error Set DEVICE_API_BACKEND instead of overriding ADAPTOR_FLAG)
endif
override DEVICE_API_PLATFORM := $(patsubst -DUSE_%_ADAPTOR,%,$(filter -DUSE_%_ADAPTOR,$(ADAPTOR_FLAG)))
endif
# Check deprecated vendor options against the actual selected platform.
ifeq ($(strip $(PPU_VENDOR_DEVICE_API)),1)
ifneq ($(DEVICE_API_PLATFORM),PPU)
$(error PPU_VENDOR_DEVICE_API=1 requires PPU)
endif
else ifeq ($(strip $(PPU_VENDOR_DEVICE_API))/$(DEVICE_API_PLATFORM)/$(DEVICE_API_BACKEND),0/PPU/ccl)
$(error PPU_VENDOR_DEVICE_API=0 conflicts with DEVICE_API_BACKEND=ccl)
endif
ifeq ($(strip $(ENFLAME_DEVICE_API)),1)
ifneq ($(DEVICE_API_PLATFORM),ENFLAME)
$(error ENFLAME_DEVICE_API=1 requires Enflame)
endif
else ifeq ($(strip $(ENFLAME_DEVICE_API))/$(DEVICE_API_PLATFORM)/$(DEVICE_API_BACKEND),0/ENFLAME/ccl)
$(error ENFLAME_DEVICE_API=0 conflicts with DEVICE_API_BACKEND=ccl)
endif

override device_backends := default
ifeq ($(strip $(DEVICE_API_PLATFORM))/$(MAKECMDGOALS),/clean)
# The platform-free kernel dispatcher cleans several vendors. No device
# code is built, but keep rejecting malformed and unknown selectors.
override device_backends += ccl shmem
else
ifneq ($(filter NVIDIA PPU ENFLAME,$(DEVICE_API_PLATFORM)),)
override device_backends += ccl
endif
ifneq ($(filter NVIDIA DU ASCEND KUNLUNXIN,$(DEVICE_API_PLATFORM)),)
override device_backends += shmem
endif
endif
ifneq ($(words $(DEVICE_API_BACKEND)),1)
$(error Expected exactly one DEVICE_API_BACKEND for $(DEVICE_API_PLATFORM): $(device_backends))
endif
ifeq ($(filter $(device_backends),$(DEVICE_API_BACKEND)),)
$(error Unsupported DEVICE_API_BACKEND='$(DEVICE_API_BACKEND)' for $(DEVICE_API_PLATFORM). Choose $(device_backends))
endif
ifneq ("$(DEVICE_API_BACKEND)","$(strip $(DEVICE_API_BACKEND))")
$(error Invalid whitespace in DEVICE_API_BACKEND)
endif
ifeq ($(USE_XPUNETIO),1)
ifneq ($(DEVICE_API_PLATFORM)/$(DEVICE_API_BACKEND),NVIDIA/default)
$(error USE_XPUNETIO=1 requires USE_NVIDIA=1 DEVICE_API_BACKEND=default)
endif
endif

ifneq ($(MAKECMDGOALS),clean)
ifneq ($(filter device_bitcode,$(MAKECMDGOALS))$(DEVICE_API_IR),)
ifeq ($(DEVICE_API_PLATFORM),KUNLUNXIN)
ifneq ($(DEVICE_API_BACKEND),shmem)
$(error KunlunXin device_bitcode requires DEVICE_API_BACKEND=shmem)
endif
endif
ifeq ($(DEVICE_API_PLATFORM),ENFLAME)
ifneq ($(DEVICE_API_BACKEND),ccl)
$(error Enflame device_bitcode requires DEVICE_API_BACKEND=ccl)
endif
endif
endif
endif

override device_trait_default := -DFLAGCX_COMM_TRAITS_DEFAULT
override device_trait_ccl := -DFLAGCX_COMM_TRAITS_CCL
override device_trait_shmem := -DFLAGCX_COMM_TRAITS_SHMEM
override device_trait := $(device_trait_$(DEVICE_API_BACKEND))
# Standalone IR accepts extra compiler arguments. A later -U must not
# cancel the selection used to choose headers, including the split form.
override device_undefines := $(filter -U%,$(subst -U ,-U,$(strip $(ADAPTOR_FLAG))))
override device_reserved_undefines := $(filter -UFLAGCX_COMM_TRAITS_% -UUSE_%_ADAPTOR \
    -UFLAGCX_USE_XPU_NETIO -UFLAGCX_ENFLAME_DEVICE_API,$(device_undefines))
ifneq ($(device_reserved_undefines),)
$(error ADAPTOR_FLAG cannot undefine Device API selection macros: $(device_reserved_undefines))
endif
# Keep -D NAME consistent with -DNAME for downstream IR header selection.
ifneq ($(filter -D,$(ADAPTOR_FLAG)),)
override ADAPTOR_FLAG := $(subst -D ,-D,$(strip $(ADAPTOR_FLAG)))
endif
ifeq ($(DEVICE_API_IR),1)
# Emit the selected trait once below. Only -DNAME and -DNAME=1 are
# equivalent, so leave other values and backends for the conflict check.
override ADAPTOR_FLAG := $(filter-out $(device_trait) $(device_trait)=1,$(ADAPTOR_FLAG))
endif
# defined(NAME) also sees -DNAME=0. Compare names without rewriting values.
override device_define_names := $(foreach flag,$(filter -D%,$(ADAPTOR_FLAG)),$(firstword $(subst =, ,$(flag))))
ifneq ($(filter-out $(device_trait),$(filter -DFLAGCX_COMM_TRAITS_%,$(ADAPTOR_FLAG))),)
$(error ADAPTOR_FLAG conflicts with DEVICE_API_BACKEND=$(DEVICE_API_BACKEND))
endif
ifneq ($(filter -DFLAGCX_FORCE_DEFAULT_PATH%,$(ADAPTOR_FLAG)),)
$(error FLAGCX_FORCE_DEFAULT_PATH was removed. Set DEVICE_API_BACKEND=default)
endif
ifeq ($(filter $(device_trait),$(ADAPTOR_FLAG)),)
override ADAPTOR_FLAG += $(device_trait)
endif
ifeq ($(DEVICE_API_PLATFORM)/$(DEVICE_API_BACKEND),ENFLAME/ccl)
ifeq ($(filter -DFLAGCX_ENFLAME_DEVICE_API,$(device_define_names)),)
override ADAPTOR_FLAG += -DFLAGCX_ENFLAME_DEVICE_API
endif
endif
ifeq ($(USE_XPUNETIO),1)
ifeq ($(filter -DFLAGCX_USE_XPU_NETIO,$(device_define_names)),)
override ADAPTOR_FLAG += -DFLAGCX_USE_XPU_NETIO
endif
else ifneq ($(filter -DFLAGCX_USE_XPU_NETIO,$(device_define_names)),)
$(error FLAGCX_USE_XPU_NETIO requires USE_XPUNETIO=1)
endif
ifneq ($(filter -DFLAGCX_ENFLAME_DEVICE_API,$(device_define_names)),)
ifneq ($(DEVICE_API_PLATFORM)/$(DEVICE_API_BACKEND),ENFLAME/ccl)
$(error FLAGCX_ENFLAME_DEVICE_API requires Enflame DEVICE_API_BACKEND=ccl)
endif
endif
ifeq ($(DEVICE_API_IR),1)
override ir_adaptor := -DUSE_$(DEVICE_API_PLATFORM)_ADAPTOR
override ir_adaptors := $(filter -DUSE_%_ADAPTOR,$(device_define_names))
ifneq ($(filter-out $(ir_adaptor),$(ir_adaptors)),)
$(error ADAPTOR_FLAG conflicts with $(DEVICE_API_PLATFORM) Device IR)
endif
ifeq ($(ir_adaptors),)
override ADAPTOR_FLAG += $(ir_adaptor)
endif
endif
export DEVICE_API_BACKEND
