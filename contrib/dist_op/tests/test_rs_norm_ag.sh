#!/usr/bin/env bash
set -euo pipefail

# Run from the FlagCX root on one node with at least two GPUs:
#
# CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
# NPROC_PER_NODE=8 \
# MASTER_PORT=29581 \
# bash contrib/dist_op/tests/test_rs_norm_ag.sh 2>&1
#
# MASTER_ADDR defaults to localhost; MASTER_PORT defaults to 29501.

# FlagCX's Default Device API reaches peers through IPC of ordinary device memory. A
# heterogeneous communicator and non-VMM memory are both selected when the first FlagCX
# communicator of the process is created, so they are exported before torchrun starts.
export FLAGCX_USE_HETERO_COMM=1
export FLAGCX_VMM_ENABLE=0

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec torchrun \
    --nproc-per-node="${NPROC_PER_NODE:-4}" \
    --nnodes=1 \
    --node-rank=0 \
    --master-addr="${MASTER_ADDR:-localhost}" \
    --master-port="${MASTER_PORT:-29501}" \
    "$script_dir/test_rs_norm_ag.py" "$@"
