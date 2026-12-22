# Recompile mode-dependent consumers when reusing a build directory.
P2P_MODE_FILE := $(BUILDDIR)/.p2p-engine-mode
.PHONY: p2p_mode_force
$(P2P_MODE_FILE): p2p_mode_force
	@mkdir -p $(BUILDDIR)
	@if [ "$$(cat $@ 2>/dev/null)" != "$(USE_SHARED_P2P_ENGINE)" ]; then \
	  echo "$(USE_SHARED_P2P_ENGINE)" > $@; \
	fi
