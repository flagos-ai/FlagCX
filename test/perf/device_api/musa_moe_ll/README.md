# Experimental low-latency MoE transport for MUSA

This is an opt-in round-trip benchmark for two S5000 nodes with eight ranks each. It is built from a GPU-owned transport with a tunable FP8 dispatch packer in Triton and registered FlagCX windows. One FP8 activation is written per remote node. Local route packing runs while the remote packet is in flight. The receiving ranks restore expert-local slots and write BF16 responses into the window of the rail serving the source token owner. The consumer combines individual expert results in the original Top8 order using FP32 accumulation.

The workspace owns one set of mutually disjoint windows on one stream. It is used for serial dispatch/consume/combine generations with a fixed per-rank capacity. The intervening reverse phase attests consumption of the previous forward window. Header-only packets participate in both phases. Graph addresses stay stable across changes to tokens and routes. The benchmark uses 16 contiguous ranks, eight per node, 1–16 physical token rows per rank, hidden widths divisible by 512 up to 8192, and an equal expert allocation. Logical IDs are valid expert indices or -1, with zero weight for inactive slots.

Build FlagCX with the MUSA Device API. Compile the extension with the headers from the same checkout as the loaded FlagCX library. Use that library and the same extension build on both nodes.

~~~sh
make -C test/perf/device_api USE_MUSA=1 COMPILE_KERNEL=1 musa-moe-ll
~~~

Launch once on each node in the same source tree with the MUSA-enabled PyTorch, Triton from FlagTree, and the same FlagCX runtime in both processes. For performance, also install MUSA DeepEP and the SGLang MUSA group128 FP8 quantization operator. Set your existing collective socket interfaces and use the same shell environment on both nodes.

~~~sh
FLAGCX_USE_HETERO_COMM=1 FLAGCX_VMM_ENABLE=0 \
  torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
    test/perf/device_api/musa_moe_ll/benchmark.py \
    --libs test/perf/device_api/build/bin/musa_moe_ll --verify-only
~~~

Remove the verification flag to include the native low-latency comparison with precomputed BF16 expert results. The timer covers quantization, dispatch, return and combine. It takes the maximum over ranks in each replay, then reports percentiles. Supply optional route fixtures as a JSON map from global batch size to a list of eight expert IDs per token. Timing without fixtures uses deterministic generated inputs.
