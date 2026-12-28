# Shared dependencies and configuration identity for Device IR. Include last,
# after defining the effective compiler, flags, architecture and output rules.
.DEFAULT_GOAL := all
.DELETE_ON_ERROR:
SHELL := /bin/sh
.SHELLFLAGS := -ec
IR_STATE_TOOL := $(FLAGCX_ROOT)/tools/device_ir_build_state.sh
ir_quote = '$(subst ','"'"',$(1))'
IR_STATE := sh $(call ir_quote,$(IR_STATE_TOOL))
IR_RUN = $(IR_STATE) run --output $(call ir_quote,$@) --
IR_CONFIG_FILE := $(abspath $(BUILDDIR))/obj/llvm_ir/.config
IR_BUILD_MANIFEST := $(LIBDIR)/.flagcx_device_build
IR_ARTIFACTS := $(strip $(FINAL_BC) $(FINAL_VEC_BC) $(FINAL_CUBE_BC))
IR_DEPFILE := $(OBJDIR)/libflagcx_device.d
IR_DEPFLAGS := -MMD -MP -MF $(IR_DEPFILE) -MT $(IR_INPUT_BC)

ifneq ($(EMIT_LLVM_IR),0)
ifeq ($(filter-out headers clean,$(MAKECMDGOALS)),)
ifneq ($(strip $(MAKECMDGOALS)),)
IR_SKIP_CONFIG := 1
endif
endif
ifneq ($(IR_SKIP_CONFIG),1)
IR_CONFIG_ARGS = \
  --field $(call ir_quote,platform=$(IR_PLATFORM)) \
  --field $(call ir_quote,arch=$(IR_ARCH)) \
  --field $(call ir_quote,backend=$(ADAPTOR_FLAG)) \
  --field $(call ir_quote,source=$(abspath $(LLVM_SRC))) \
  --field $(call ir_quote,compile_flags=$(IR_COMPILE_FLAGS)) \
  --field $(call ir_quote,opt_passes=$(OPT_PASSES)) \
  --field $(call ir_quote,sdk_revision=$(DEVICE_IR_SDK_REVISION)) \
  --field $(call ir_quote,header_names=$(IR_HEADER_NAMES)) \
  --tool $(call ir_quote,compiler=$(IR_COMPILER)) \
  --tool $(call ir_quote,opt=$(OPT)) \
  --tool $(call ir_quote,llvm_as=$(LLVM_AS)) \
  --tool $(call ir_quote,llvm_dis=$(LLVM_DIS)) \
  --tool $(call ir_quote,llvm_nm=$(LLVM_NM)) \
  --sdk $(call ir_quote,device=$(DEVICE_HOME)) \
  --sdk $(call ir_quote,ccl=$(CCL_HOME)) \
  --sdk $(call ir_quote,shmem=$(SHMEM_HOME)) \
  --sdk $(call ir_quote,gda=$(GDA_PROVIDER_HOME)) \
  --sdk $(call ir_quote,xtdk=$(XTDK_HOME))
IR_CONFIG_SIGNATURE := $(shell $(IR_STATE) signature $(IR_CONFIG_ARGS))
ifeq ($(strip $(IR_CONFIG_SIGNATURE)),)
$(error Failed to fingerprint the Device IR configuration)
endif
IR_CONFIG_CHANGED := $(shell $(IR_STATE) matches --state $(call ir_quote,$(IR_CONFIG_FILE)) --expected $(IR_CONFIG_SIGNATURE) || echo 1)
IR_PIPELINE_TARGETS := $(sort $(IR_INPUT_BC) $(UNOPTIMIZED_BC) $(STRIPPED_LL) \
  $(STRIPPED_BC) $(OPTIMIZED_BC) $(LLVM_IR_FILE) $(IR_ARTIFACTS) \
  $(COMPILE_STAMP) $(FINAL_LL) $(FINAL_CUBE_LL))

.PHONY: ir_config_force ir_prepare ir_publish
ir_config_force:

$(IR_CONFIG_FILE): | ir_prepare
	@$(IR_STATE) configure --state $(call ir_quote,$@) --expected $(IR_CONFIG_SIGNATURE) $(IR_CONFIG_ARGS)

ifneq ($(IR_CONFIG_CHANGED),)
$(IR_CONFIG_FILE): ir_config_force
endif
# A failed validation may leave syntactically generated but unusable modules.
# Retry the pipeline rather than repeatedly validating the same failed output.
ifneq ($(strip $(IR_CONFIG_CHANGED) $(if $(wildcard $(IR_BUILD_MANIFEST)),,1)),)
$(IR_PIPELINE_TARGETS): ir_config_force
endif

# Invalidate success before either mutation or validation. A low-level file
# target alone does not certify a payload; llvm_ir publishes it after checks.
ir_prepare:
	@$(IR_STATE) invalidate --manifest $(call ir_quote,$(IR_BUILD_MANIFEST))
	$(if $(IR_OBSOLETE_ARTIFACTS),@rm -f $(foreach file,$(IR_OBSOLETE_ARTIFACTS),$(call ir_quote,$(file))))

$(IR_PIPELINE_TARGETS): $(IR_CONFIG_FILE) | ir_prepare
# Under -j, ordering only the aggregate headers target would let its individual
# exports change while the previous success manifest was still present.
$(IR_HEADER_TARGETS): | ir_prepare

# Validate the published images, even if a cache restored them with their
# original timestamps. Force only disassembly, never compilation or assembly.
# Ascend already disassembles the final vector and cube images separately.
ifeq ($(strip $(FINAL_VEC_BC)),)
FINAL_LL := $(OBJDIR)/libflagcx_device.verify.ll
IR_DISASSEMBLE ?= $(LLVM_DIS)
$(FINAL_LL): $(FINAL_BC)
	$(IR_RUN) $(IR_DISASSEMBLE) $< -o $@
endif
.PHONY: ir_validation_force
ir_validation_force:
$(FINAL_LL) $(FINAL_CUBE_LL): ir_validation_force
$(IR_CHECK_TARGETS) check_public_symbols: $(FINAL_LL) $(FINAL_CUBE_LL)

# Validate each published image against its own required names. Keep the
# platform's ABI checks in check_public_symbols or check_ir.
ir_check_exports = LC_ALL=C awk -v platform=$(IR_PLATFORM) -v image=$(notdir $(1)) \
  -v suffix=$(2) -f ../check_public_symbols.awk

.PHONY: ir_check_public_exports
check_public_symbols: ir_check_public_exports
ir_check_public_exports: $(FINAL_LL) $(FINAL_CUBE_LL)
ifneq ($(strip $(FINAL_VEC_BC)),)
	@$(call ir_check_exports,$(FINAL_VEC_BC),.vector) $(SYMBOLS_FILE) $(FINAL_LL)
	@$(call ir_check_exports,$(FINAL_CUBE_BC),.cube) $(SYMBOLS_FILE) $(FINAL_CUBE_LL)
else ifeq ($(IR_PLATFORM),kunlunxin)
	@printf '%s\n' $(KLX_PUBLIC_SYMBOLS) | $(call ir_check_exports,$(FINAL_BC)) - $(FINAL_LL)
else
	@$(call ir_check_exports,$(FINAL_BC)) $(SYMBOLS_FILE) $(FINAL_LL)
endif

ir_publish: $(IR_ARTIFACTS) headers check_public_symbols $(IR_CHECK_TARGETS)
	@$(IR_STATE) publish --state $(call ir_quote,$(IR_CONFIG_FILE)) \
	  --expected $(IR_CONFIG_SIGNATURE) --manifest $(call ir_quote,$(IR_BUILD_MANIFEST)) \
	  --build-dir $(call ir_quote,$(abspath $(BUILDDIR))) \
	  --headers $(call ir_quote,$(IR_HEADER_MANIFEST)) \
	  --native-config $(call ir_quote,$(IR_NATIVE_CONFIG)) \
	  $(foreach file,$(IR_ARTIFACTS),--artifact $(call ir_quote,$(file)))

llvm_ir: ir_publish
endif
endif

-include $(IR_DEPFILE)

ifneq ($(strip $(IR_INPUT_BC)),)
$(IR_INPUT_BC): Makefile ../device_ir_dependencies.mk $(IR_STATE_TOOL)
endif
