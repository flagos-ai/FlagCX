#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
case "${1-}" in
    hcu)
        export FLAGTREE_BACKEND="hcu"
        export HIP_PATH="/opt/dtk/hip"
        export ROCM_PATH="/opt/dtk"
        export DTK_LLVM_BIN="/opt/dtk/aillvm/bin"
        platform=USE_DU=1
        arch=gfx938:xnack-
        ;;
    ppu)
        export FLAGTREE_BACKEND="ppu"
        platform=USE_PPU=1
        arch=ppu_10
        ;;
    *)
        printf 'Usage: bash contrib/dist_op/install.sh hcu|ppu\n' >&2
        exit 2
        ;;
esac

python3 -c 'import torch'
git submodule update --init --depth 1 -- third-party/json third-party/FlagTree
make "$platform" DEVICE_BITCODE_ARCH="$arch" device_bitcode -j "$(nproc)"

# Package this checkout's Python ABI instead of fetching a second FlagCX revision.
stage="$(mktemp -d "$PWD/build/flagtree.XXXXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
git -C third-party/FlagTree archive HEAD | tar -x -C "$stage"
cp src/flagcx/api.py "$stage/python/triton/experimental/tle/language/flagcx_wrapper.py"
cp src/flagcx/api.py "$stage/third_party/$FLAGTREE_BACKEND/backend/flagcx_wrapper.py"
python3 -m pip install -r "$stage/python/requirements.txt" PyYAML
USE_FLAGCX=OFF python3 -m pip install "$stage" --no-build-isolation -v

# shellcheck source=contrib/dist_op/env.sh
source contrib/dist_op/env.sh
python3 - <<'PY'
import os
from triton._flagtree_backend import FLAGTREE_BACKEND
from triton.experimental.tle import language as tle, require_tle
from dist_op import fused_rs_add_rms_norm_ag, fused_rs_mhc_prenorm_ag

if FLAGTREE_BACKEND != os.environ['FLAGTREE_BACKEND']:
    raise RuntimeError(f'Expected {os.environ["FLAGTREE_BACKEND"]} FlagTree, got {FLAGTREE_BACKEND}')
require_tle(['remote', 'shard_id'])
if not tle.communication.enabled:
    raise RuntimeError('FlagTree TLE did not find the local FlagCX runtime')
if FLAGTREE_BACKEND == 'hcu':
    from aiter.ops.tilelang.mhc.pre_big_fuse import get_block_info
    from aiter.ops.tilelang.mhc.pre_norm_fn_splitk_kernel import mhc_pre_gemm_sqrsum_splitk_kernel
PY
