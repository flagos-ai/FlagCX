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

MUSA unit-test CI enables all ten configured suites, including `device_api`,
`device_api_host`, and `device_api_unified_ir`.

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

MUSA hardware CI enables all ten configured unit suites, including both native
Device API suites and the ordinary runner suite, as well as ordinary perf and
Torch. The `perf-test-experimental (musa)` job is enabled to validate the configured
four-rank UniRunner workload. The earlier four-rank RingAR and AllGatherGemm
controls passed after separating transport queue progress from notification
resource retirement. The complete workload and all restored suites must pass
their own CI gates. Existing DMA-BUF and SymMem VMM exclusions remain in effect.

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

The single job builds the library and experimental test binaries, then runs
the four-rank UniRunner coverage shared by CUDA and Hygon, including
cross-process IPC imports and rebinding. It uses the normal performance timeout
and saves separate
per-invocation logs and per-rank GoogleTest reports.

Transport completion advances the proxy queue after all accepted native copies
and requests retire. Notification owners remain deferred until the original
completion event and resource cleanup finish. A shared semaphore's terminal
error propagates to every participating communicator, including those already
in deferred retirement. Group readiness records each ready event and avoids
redundant waits on the exact same stream wrapper; distinct streams retain their
event dependencies.

FlagCX and MCCL logging default to INFO with INIT, NET and ENV subsystems.
Existing environment overrides can enable more detailed logging when needed.

The four-rank suite forces UniRunner, disables custom operations, and asserts
the expected kernel, stream-value and local P2P capabilities. It covers:

- IpcRingAR, SlicedAR, uneven-count RingAG and GroupedAG.
- AllGatherGemm/GemmReduceScatter and rank-local error convergence.
- IPC buffer rebinding, outer-group behavior, and IPC preparation error
  convergence.

This is four GoogleTest invocations and five verified perf invocations.
Additional reduction-type, operation, lifecycle and alternating-stream/in-place
validation remains available through the shared tests and perf binaries.
It is outside this platform CI acceptance scope.

TODO: fix the common RingAR/SlicedAR DAG's in-place input aliasing before
adding that validation to platform CI. A receive can overwrite the original
local input when send and receive buffers are the same. The existing shared
`UniRunnerAllReduceStreamsAndInPlace` test is retained for that work.

Perf invocations enable numerical verification. Runner GTests use the MPI/GTest
exit status, matching CUDA, Hygon, PPU and MetaX. No per-rank XML or required-case
validation is added.
The SlicedAR sweep defaults to 64 KiB–64 MiB and can be adjusted through
`FLAGCX_CI_MUSA_SLICED_AR_MAX_BYTES` when running the workload directly.
Performance numbers establish a baseline; CI has no bandwidth threshold.

Ordinary MUSA perf, experimental UniRunner, and Torch jobs must succeed when
MUSA is selected. The experimental completion gate rejects missing, skipped,
failed, or cancelled job results.

## Local checks without the SDK

```bash
python3 -m unittest discover -s test/script -p 'test_musa_*.py'
```

These checks compile real reduction dispatch and host launcher functions with
SDK shims, exercise the experimental script with mock builds/launchers, and
validate workflow gates. They do not establish mcc compatibility, device
memory ordering, hardware correctness or performance. Run the native job and
existing MUSA Device API/IR suites before treating the port as hardware-verified.
