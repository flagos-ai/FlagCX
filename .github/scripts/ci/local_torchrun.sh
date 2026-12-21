#!/usr/bin/env bash

# Build a fresh static rendezvous command for ranks in one network namespace.
local_torchrun() {
  local python=$1 ranks=$2 port
  port=$("$python" -c 'import socket
with socket.socket() as listener:
    listener.bind(("127.0.0.1", 0))
    print(listener.getsockname()[1])') || return
  torchrun=("$python" -m torch.distributed.run "--nproc_per_node=$ranks"
            --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 "--master_port=$port")
}
