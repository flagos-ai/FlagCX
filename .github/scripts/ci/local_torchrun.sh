#!/usr/bin/env bash

# Let TCPStore bind port 0 itself so no port is released before torchrun starts.
# Keep both the rendezvous endpoint and the workers' MASTER_ADDR on loopback.
local_torchrun() {
  local python=$1 ranks=$2
  torchrun=("$python" -m torch.distributed.run "--nproc_per_node=$ranks"
            --nnodes=1 --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0
            --local-addr=127.0.0.1)
}
