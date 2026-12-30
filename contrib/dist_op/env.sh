#!/usr/bin/env bash

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export USE_FLAGCX="ON"
export FLAGCX_USE_HETERO_COMM="1"
export FLAGCX_MEM_ENABLE="1"
export FLAGCX_LIB_PATH="$root/build/lib/libflagcx.so"
export FLAGCX_BITCODE_PATH="$root/build/lib/libflagcx_device.bc"
export FLAGCX_INCLUDE_PATH="$root/build/include"
export LD_LIBRARY_PATH="$root/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$root/contrib${PYTHONPATH:+:$PYTHONPATH}"
# TLE selects an asymmetric IPC window on PPU and a symmetric VMM window on HCU.
backend="$(python3 -c 'from triton._flagtree_backend import FLAGTREE_BACKEND; print(FLAGTREE_BACKEND)')"
if [[ "$backend" == ppu ]]; then
    export FLAGCX_VMM_ENABLE="0"
    export FLAGCX_PPU_WINDOW_FLAGS="0"
    if [[ -z "${FLAGCX_PPU_IR_FORMATTER-}" ]]; then
        formatter="$(python3 -c 'from triton.backends.ppu.compiler import get_irformatter; print(get_irformatter())')" || return 1
        export FLAGCX_PPU_IR_FORMATTER="$formatter"
    fi
    export TRITON_IR_FORMATTER_PATH="$root/bindings/ir/ppu/irformatter.py"
else
    export FLAGCX_VMM_ENABLE="1"
fi
