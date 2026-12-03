# Common UniRunner hardware acceptance

CUDA, Hygon/DU, PPU, MUSA and MetaX use
`.github/scripts/ci/run_unirunner_perf_experimental.sh` for the public
UniRunner acceptance list. Each platform script builds its native executor
with `COMPILE_KERNEL=1`, prepares its device, network and runtime environment,
then sources the common script. HYBRID, compiled-kernel, stream-value and
local-P2P expectations remain enabled. Other platforms can reuse the list
after implementing the executor and its capability initialization.

The common list has four MPI/GTest invocations selecting seven cases, followed
by five perf invocations. Every invocation uses four MPI ranks. Numerical
acceptance uses FP32; reductions use Sum. This list does not select FP16/BF16
success or rejection tests.

| Invocation | Algorithm | Acceptance |
|---|---|---|
| GTest 1 | 9 | AllGatherGemm correctness and rank-local size-error convergence |
| GTest 2 | 11 | GemmReduceScatter correctness and rank-local size-error convergence |
| GTest 3 | default | Outer-group rejection and IPC preparation-error convergence |
| GTest 4 | 8 | AllGatherInsideGroup |
| perf 1 | 2 | IpcRingAR, 64 KiB–4 MiB, warmup 2, iterations 5 |
| perf 2 | 2 | IPC buffer rebinding, 4 KiB, warmup 0, iterations 1 |
| perf 3 | 4 | RingAG uneven split, 40 bytes, warmup 1, iterations 1 |
| perf 4 | 7 | GroupedAG, group size 1, 64 KiB–4 MiB, warmup 2, iterations 5 |
| perf 5 | 6 | SlicedAR, 64 KiB–64 MiB, warmup 20, iterations 200 |

Perf explicitly uses `-v 1 -d float32`; reduction calls also specify `-o sum`.
The SlicedAR sweep uses:

```text
-b 64K -e 64M -f 2 -w 20 -n 200
FLAGCX_UNIRUNNER_GROUPSIZE=4
FLAGCX_UNIRUNNER_NSLICES=4
FLAGCX_UNIRUNNER_LOCAL_NSLICES=2
FLAGCX_UNIRUNNER_NREDSLICES=0
FLAGCX_UNIRUNNER_REDSLICESIZE=1048576
FLAGCX_UNIRUNNER_MAX_BLOCKS=64
FLAGCX_UNIRUNNER_MAX_THREADS=512
```

This covers 11 message sizes by default. Set
`FLAGCX_CI_UNIRUNNER_SLICED_AR_MAX_BYTES` to override the upper bound. It takes
precedence over the platform variable, then the default `64M`:

| Platform | Platform upper-bound variable |
|---|---|
| CUDA | `FLAGCX_CI_CUDA_SLICED_AR_MAX_BYTES` |
| Hygon | `FLAGCX_CI_HYGON_SLICED_AR_MAX_BYTES` |
| PPU | `FLAGCX_CI_PPU_SLICED_AR_MAX_BYTES` |
| MUSA | `FLAGCX_CI_MUSA_SLICED_AR_MAX_BYTES` |
| MetaX | `FLAGCX_CI_METAX_SLICED_AR_MAX_BYTES` |

The existing managed-container wrapper forwards these controls for experimental
jobs. The Hygon, PPU, MUSA and MetaX variable names remain compatible with their
previous scripts. CUDA's default SlicedAR upper bound changes from 4 GiB to
64 MiB; MetaX's warmup/iterations change from 2/5 to 20/200.

GTests use the MPI/GTest exit status; perf uses numerical verification and exit
status. The first failed invocation stops the list. There are no per-rank XML,
required-case, algorithm-log or launcher-log gates, and no custom per-invocation
result table. Existing timeouts, process cleanup, invocation logs, artifact
uploads and platform completion gates remain in use.

CUDA keeps its additional host/Device API, P2P/forced-NET, put/get and P2P engine
coverage in the same experimental job with the same acceptance parameters.
PPU's separate experimental SendRecv route check is removed. MetaX's separate
half-precision rejection case is not part of this common list.

`UniRunnerAllReduceStreamsAndInPlace` remains outside platform acceptance until
the common RingAR/SlicedAR input-aliasing issue is fixed. It is retained as a
shared test for that work.
