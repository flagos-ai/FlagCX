# MUSA UniRunner kernels

MUSA uses the public Device API's DefaultBackend and the common UniRunner
executor. Build the native device code with:

```bash
make -j USE_MUSA=1 COMPILE_KERNEL=1
make -C test/perf host_api -j USE_MUSA=1 COMPILE_KERNEL=1
```

`DEVICE_HOME` and `CCL_HOME` default to `/usr/local/musa`. The default target
architecture is `MUSA_ARCH=mp_31`. When set, `DEVICE_BITCODE_ARCH` takes
precedence over `MUSA_ARCH` so the native kernels and exported Device API
bitcode use the same architecture. The library retains compiler-managed
kernel image registration and the MUSA fatbin export map.

## Supported execution paths

The port enables dynamic RED/IPC, static RED, combined RED/IPC and Ring DAG
execution. These implement the existing UniRunner AllReduce algorithms,
Reduce, ReduceScatter, AllGather, and float32 AllGatherGemm/GemmReduceScatter.
Algorithm selectors and DAG formats match the other UniRunner platforms.

Reduction supports int8, uint8, int32, uint32, int64, uint64, float32 and
float64, with Sum, Prod, Min, Max and Avg. Float16 and bfloat16 reductions
return `flagcxNotSupported` before publishing work; this executor does not
instantiate MUSA half/bfloat16 reduction specializations. Byte-copy operations
such as AllGather do not have that reduction restriction.

Static execution checks cooperative-launch support, concurrent-kernel support
and per-kernel occupancy. It retains the common residency budget, including
the SM reserved for communication progress. The runtime also probes native
64-bit stream memory operations. Unsupported capabilities are not overridden.
The existing MUSA system release fences and proxy completion policy retain
their Device API defaults.

The launch adaptation follows the native
[MUSA Runtime API](https://docs.mthreads.com/musa-sdk/version-5.1.0/libraries/core_api/runtime_api_reference/)
for cooperative launch, occupancy and kernel launch. Native compilation and
execution remain necessary to validate the installed SDK and driver.

## Device API CI

Automatic MUSA unit-test jobs are temporarily disabled while validation focuses
on the UniRunner experimental matrix. All ten suite definitions, including
`device_api`, `device_api_host`, and `device_api_unified_ir`, remain available
for manual execution. The commands and acceptance below describe those suites.

Both `device_api` and `device_api_unified_ir` build the library and tests with
`USE_MUSA=1 COMPILE_KERNEL=1` in the existing shared Mthreads image. The
`device_api_host` suite uses its host-only configuration. The native suites
print the installed mcc version and fail on build errors instead of returning
a successful capability skip.

The shared unit runner executes all six public programs: the regular Device
API and legacy IR intra/inter programs, plus the unified IR intra/inter
programs. The MUSA configuration enables local P2P with VMM disabled; unified
IR additionally runs the existing forced-NET intra/inter phases. Full sweeps
cover 1 KiB–16 MiB with factor 2; forced-NET sweeps cover 1–2 KiB.

Both native Device API suites temporarily use ordinary GPU MR with
`FLAGCX_DMABUF_ENABLE=0`, including forced-NET runs. DMA-BUF import currently
fails with ENOMEM on the MUSA runner (PR #738, run 45783547817). The NET phases
and required result checks remain enabled.

`run_device_api_checked.py` delegates each invocation to the shared MPI timeout
and diagnostic wrapper, then checks its output. K10/K14, legacy IR S10/S14,
and unified IR S16–S25 must pass on every rank for every size. Missing, skipped,
duplicate or failed required results, incomplete size sweeps and missing
summaries fail the invocation. Other reported case failures also fail it.
Each acceptance round saves a transcript and JSON report under the CI log
directory and must pass without an automatic retry.

Inside the configured MUSA container, run the normal four-GPU configuration:

```bash
export GITHUB_WORKSPACE="$PWD"
for suite in device_api device_api_unified_ir; do
  bash .github/scripts/ci/run_hardware_workload.sh mthreads unittest \
    .github/scripts/set_env/mthreads.sh "$suite"
done
```

Manual acceptance uses exactly four visible GPUs: four intra ranks and two per
logical node, matching the other platforms. Both native Device API suites must
execute for that acceptance. Native SDK/compiler failures,
missing required test results and unexpected skips fail their jobs.

The MUSA host suite requires both communicator isolation
cases to pass in its GoogleTest XML: Finalize must complete without draining independent work on a
second communicator. Native MCCL Finalize retains the communicator; rank-local
Destroy releases it only after completed finalization, preserving ownership
when cleanup needs a retry.

## Experimental CI

MUSA hardware CI temporarily runs only the `perf-test-experimental (musa)`
matrix with two independent four-rank controls. GroupedAG, the full UniRunner
suite, all ten ordinary unit suites, ordinary perf, and Torch are deferred.
The previously observed AllGatherGemm stream-value
completion stall remains under investigation; enabling the job does not establish
that the workload passes. Existing DMA-BUF and SymMem VMM exclusions remain
in effect.

The performance jobs are named `perf-test (musa)` and
`perf-test-experimental (musa)`. Both use the single platform configuration
`.github/configs/mthreads.yml`, the shared `set_env/mthreads.sh` environment,
and `run_mthreads_workload.sh`. The internal platform key is `mthreads`;
`platform:musa` and `/test musa` are existing aliases that select that same
configuration. The runner label is `mt-8g-cicd-flagcx`.

The shared CI image is the pinned FlagOS MUSA 5.2.0 runtime (tag 2.3.0).
Its SDK provides native `musa::atomic_ref`, `mcclCommFinalize`, and asynchronous
completion queries. The CI Dockerfile uses the same pinned runtime and adds
build/diagnostic dependencies for local reproduction.

The container starts with `MTHREADS_VISIBLE_DEVICES=0,1,2,3` and
`MTHREADS_DRIVER_CAPABILITIES=compute,utility` so the Mthreads runtime can
inject the host MTML management library. Workloads that initialize native
MCCL load `libmtml.so` before building; a missing library or dependency fails
with loader diagnostics. The host must have a compatible MTML installation
and a runtime utility mapping that includes the library.

Run the same workload inside the configured MUSA environment:

```bash
export GITHUB_WORKSPACE="$PWD"
export FLAGCX_CI_SET_ENV=.github/scripts/set_env/mthreads.sh
bash .github/scripts/ci/run_hardware_workload.sh \
  mthreads perf-test-experimental "$FLAGCX_CI_SET_ENV" ''
```

The workload builds the library and experimental test binaries, then runs
the four-rank collective tests, including cross-process IPC imports and
rebinding.

The experimental job uses two matrix profiles, each in a separate container.
`fail-fast: false` lets the remaining profiles run after a failure;
`max-parallel: 1` keeps their use of the four-device group serial.

| Profile | Workload | Execution path |
| --- | --- | --- |
| `ring-ar` | RingAR, algorithm 0 | Resident reduction executor without GEMM |
| `allgather-gemm` | `FlagCXCollTest.AllGatherGemm`, algorithm 9 | Resident executor with GEMM |

The two CI control profiles use four ranks, a three-minute MPI timeout and one
attempt. RingAR verifies two 64 KiB iterations; AllGatherGemm
requires a passing XML result from every rank. Container names and artifact
names include the profile so each result remains independently available.
Both matrix profiles must pass the experimental completion gate.

The `grouped-ag` and `full` profiles are temporarily excluded from CI.
GroupedAG remains available manually as the successful host-only baseline
(algorithm 7, group size 1, four ranks, two verified 64 KiB iterations, three
minutes, one attempt). The manual `full` profile retains its fifteen-minute
MPI limit and all existing checks.

For a single control, set `FLAGCX_CI_MUSA_EXPERIMENTAL_PROFILE=grouped-ag`,
`ring-ar`, or `allgather-gemm` before the command above. The default is `full`.
`FLAGCX_CI_MUSA_CONTROL_TIMEOUT` overrides the control timeout for manual
reproduction; inherited workload deadlines still cap the effective timeout.

The MUSA workload enables `FLAGCX_STREAM_VALUE_DIAGNOSTICS=1`. The actual
stream-value semaphore enqueues a native `after_wait` write after its end wait,
then records the original completion event, then enqueues an `after_event`
write. Both markers use separate mapped storage reserved before the resident
executor starts. A separate tail event protects this storage from reuse while
the diagnostic writes are outstanding; `pollEnd()` still uses the original
completion event, never the marker values. Allocation or submission failures
fail the invocation rather than silently disabling diagnostics.

TRACE snapshots include `diagnostic_id`, `stream`, `after_wait`, `after_event`,
and the host/device marker addresses alongside the original semaphore state.
Correlate them with the proxy's rank/semaphore and the DAG node's stream/flag
logs. Snapshots remain limited to state changes or once every five seconds.

| Observed state | What it establishes |
| --- | --- |
| `start_signal=1`, `after_wait=0` | The start write progressed; end-wait progress, subsequent execution and marker visibility still need separation |
| `after_wait=1`, `after_event=0` | Execution crossed the end wait; inspect the event record and subsequent execution |
| Both markers are 1, original event remains pending | Inspect event completion/query and context handling |
| Original event completes, later DAG nodes stall | Inspect semaphore retirement and DAG DONE publication/observation |

Positive markers show that execution reached their positions. Zero is not
proof of a particular stalled instruction because marker visibility also
matters. For a baseline comparison, pass `FLAGCX_STREAM_VALUE_DIAGNOSTICS=0`
to the same workload; it submits the original sequence without diagnostic
allocations, writes or events. No extra GPU kernel or host callback is used.
If instrumentation changes whether the hang reproduces, retain both results
as a timing-sensitive observation rather than treating it as a fix.

The follow-up diagnostics independently query the recorded tail event in the
rate-limited semaphore snapshots (`tail_event`, `tail_query`, `tail_result`).
This observation does not set notification errors, mark the tail drained, or
override the original completion event. Native MUSA object logs correlate
wrapper/native event handles and streams with the current device/context and
raw SDK results on create, record, query and destroy. Query logs are bounded
and repeated unchanged results are limited to once every five seconds per
thread/object; logging never changes the calling thread's device or context.
Native `streamWaitEvent` enter/return logs identify the waited event and
waiting stream; correlate the event handle with `event-record` logs to find
its recording stream. The common group readiness path records each ready
event but skips a wait when the operation and launch stream wrappers are
identical, since their stream order already provides readiness. Distinct
stream wrappers retain the existing event dependencies. This controlled
change still requires four-GPU validation; it does not establish the cause
of the previous stalls.

Each host DAG node also submits a native mapped `after_done` marker after its
actual device DONE flag write. Its separate storage is reserved before launch
and follows the existing stream flags' drain-before-reuse lifetime. Periodic
`DAG diagnostic` logs include rank/node/flag addresses and the observed marker.
Static MUSA RED triggers publish their current phase and last observed parent
state in reserved word 11, retaining the 96-byte trigger layout. Only thread 0
publishes, on phase or observed-state changes, with no extra parent-flag loads
inside the wait loop. `RED diagnostic` snapshots report the trigger ordinal,
parent/output addresses, phase and observed value. Periodic logs emphasize
waiting/computing/aborted triggers; initial/final logs include all enabled
trigger phases. Diagnostic state does not participate in compute or abort
decisions. This executor instrumentation applies to the RED-only static path
used by RingAR and AllGatherGemm, not the combined RED/IPC executor.

When `after_event=1` but the original event stays pending, correlate these
additional observations:

| Observation | Next area to inspect |
| --- | --- |
| `after_done=0` | Execution between the semaphore's after-event write and DAG DONE/marker publication |
| `after_done=1`, RED remains waiting on that flag | Device flag visibility and executor observation |
| RED advances/completes, original and tail events stay pending | Native event completion, captured dependencies and context identity |

An unchanged RED snapshot records the last value that the executor observed;
it is not a fresh host read of the device flag. No marker or diagnostic phase
replaces the original completion proof.

The four-rank suite forces UniRunner, disables custom operations, and asserts
the expected kernel, stream-value and local P2P capabilities. It covers:

- IpcRingAR, SlicedAR, uneven-count RingAG and GroupedAG.
- Eight reduction data types and five operations, plus Reduce/ReduceScatter.
- AllGatherGemm/GemmReduceScatter and rank-local error convergence.
- IPC buffer rebinding, outer-group behavior, unsupported reduction types,
  repeated calls, alternating streams, and in-place/out-of-place AllReduce.
- IPC Finalize followed by rank-local Destroy, and finalizing grouped
  communicators whose work runs on another communicator's stream.

Perf invocations enable numerical verification. Required GTests must execute
and pass in every rank's XML report; missing or skipped cases fail the job.
The SlicedAR sweep defaults to 64 KiB–64 MiB and can be adjusted through
`FLAGCX_CI_MUSA_SLICED_AR_MAX_BYTES` when running the workload directly.
Performance numbers establish a baseline; CI has no bandwidth threshold.

When MUSA is selected, the experimental matrix must succeed and the deferred
ordinary perf and Torch jobs must be skipped. The experimental completion
gate rejects missing, skipped, failed, or cancelled results.

## Local checks without the SDK

```bash
python3 -m unittest discover -s test/script -p 'test_musa_*.py'
```

These checks compile real reduction dispatch and host launcher functions with
SDK shims, exercise the experimental script with mock builds/launchers, and
validate workflow gates. They do not establish mcc compatibility, device
memory ordering, hardware correctness or performance. Run the native job and
existing MUSA Device API/IR suites before treating the port as hardware-verified.
