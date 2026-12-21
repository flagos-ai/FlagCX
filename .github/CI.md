# FlagCX CI

The hardware CI matrix enables nine platforms: CUDA, Hygon, Iluvatar,
MetaX, KunlunXin, Mthreads, PPU, Ascend, and Enflame. PR runs select platforms from changed paths
and PR labels; push and scheduled runs select all enabled platforms. Unit,
performance, and Torch API jobs run for the selected platforms alongside
common checks. See `configs/platforms.yml` for the active registry.

The P2P suite runs the shared v5 engine in the default build. Platforms with
`FLAGCX_CI_TEST_BOTH_P2P_ENGINES=1` also build the v3 library and tests in
separate `build-p2p-legacy` directories with `USE_SHARED_P2P_ENGINE=0`.
The `p2p-legacy-unit` exclusion applies only to the v3 unit tests.
The regular P2P suite runs `perf_p2p_engine` with two
MPI ranks for shared WRITE, shared READ and legacy WRITE (4 KiB to 64 MiB).
CUDA uses `make p2p-host-compare` for both timed libraries with the same
host `-O2` flags. The unit builds stay unchanged. Set
`FLAGCX_CI_P2P_HOST_COMPARE=0` to reproduce timings with the unit libraries.
Compare runs with matching build flags. Check the compiler line and the
benchmark's loaded library path in the logs.
KunlunXin skips `p2p-engine-perf` until P800 device memory registration
is validated. Both engine unit tests remain enabled.
Look for `p2p <engine>-engine perf <op>` in the suite log. Coverage builds
omit timing runs. Enflame reports a skip when no RDMA HCA is active.

Platform-specific test exclusions are defined under `ignore_test` in each
platform's `configs/*.yml` file. The same configuration drives test filtering
and the plan Summary, where exclusions remain visible as skipped coverage.

`unit-test.yml` is the automatic controller for PRs to `main`/`devops`, pushes
to those branches, and the daily schedule. It runs the selected platforms'
unit, performance, and Torch API tests, plus common checks. Platform-specific
changes use `paths_watch`; any shared or unknown changed path selects every
enabled platform. Renames include both their old and new paths.

PR labels `platform:cuda`, `platform:hygon`, `platform:iluvatar`,
`platform:metax`, `platform:kunlunxin`, `platform:mthreads`, `platform:ppu`,
`platform:ascend`, and `platform:enflame`
override path selection. Multiple platform labels select their union;
`platform:musa` is an alias for `platform:mthreads`; `musa` also works in
workflow dispatch selection and `/test musa` commands.
`platform:all` selects every enabled platform. Invalid platform labels fail
matrix generation. Add/remove label events rerun the controller.

Maintainers with `write`, `maintain`, or `admin` repository permission can post
one of these exact commands on a PR:

```text
/test
/test cuda
/test hygon
/test iluvatar
/test metax
/test kunlunxin
/test ppu
/test ascend
/test enflame
/test all
```

`/test` uses the PR's labels and changed paths. An explicit platform overrides
that selection. Manual dispatch accepts `all` or comma-separated platform names.
Each request tests the resolved PR head repository and immutable commit SHA.
Comment requests have separate concurrency groups and cannot cancel PR checks.
GitHub only enables `issue_comment` workflows present on the default branch;
comment-triggered runs belong to that branch's check suite, so the automatic
PR run remains the merge gate.

## Test Levels

PRs default to L2. Add a `level:L0` through `level:L3` label to choose a level;
when several level labels are present, the highest level wins. Manual dispatch
accepts the same level input. Pushes and the nightly schedule always use L3.

| Level | Workloads | Typical use |
| --- | --- | --- |
| L0 | Common checks and CI plan only | Workflow/configuration-only validation |
| L1 | Selected platforms' unit suites | Fast PR feedback |
| L2 | Unit, performance, and Torch API tests on selected platforms | Default PR coverage |
| L3 | Same test groups as L2 on all enabled platforms | Push and nightly coverage |

The prepare job writes the selected platforms, level, configured suites,
`ignore_test` entries, routing reasons, and blocked-work policy to the GitHub
Summary and archives the machine-readable plan. An unmapped changed path selects
the full platform matrix. If a workload is unavailable, it should be recorded
as blocked while other runnable jobs continue; an unknown path or a partial
plan does not stop test execution. Actual selected test failures still fail
`ci-complete`.

## Required Check

After the first successful run, configure the repository's branch protection
or ruleset to require only **ci-complete** for these test workflows. YAML adds
the check but cannot change repository protection settings. Packaging workflows
keep their existing independent triggers.

The gate fails on matrix/configuration errors, failed or cancelled tests, or
unexpected skips of selected platforms. Empty selections skip hardware jobs
while still running common checks.

Ascend backend limitations, required follow-up, and local verification results
are tracked in [ASCEND_CI_ISSUES.md](ASCEND_CI_ISSUES.md). Ascend uses standard
unit, perf, and Torch API jobs. Its runner launches collectives in separate MPI
processes so one asynchronous failure cannot skip subsequent collectives.
Ascend's `device_api` and `device_api_unified_ir` suites enable cann-shmem
when its host headers, device headers and runtime are detected. Both the
library and tests then build with `DEVICE_API_BACKEND=shmem COMPILE_KERNEL=1`, and unified
IR uses `FLAGCX_CI_INTRA_NP` ranks (normally four). `SHMEM_HOME` can select
an installation inside the container. Without SHMEM, these two device suites
fail before building; other suites retain their default backend.
`FLAGCX_CI_ASCEND_SHMEM=0` explicitly disables automatic SHMEM detection.
Ordinary SymMem IPC and NET/MR invocations record independent statuses; VMM and
RMA visibility coverage still require the backend contracts listed there.
The first-device selector is restricted to local adaptor/P2P test fixtures;
it does not replace production topology selection or validate APU/NIC proximity.
P2P/RMA/SymMem failures containing SIGSEGV trigger bounded, per-rank GDB
reproduction stored with the attempt artifacts, preserving the suite failure.

Enflame runner tests retain the full host unit suite and the default MPI
collectives except the known S60 Gather/Scatter failures. The platform's
`FLAGCX_CI_RUNNER_MPI_FILTER` is applied alongside existing GTest exclusions.
`FLAGCX_CI_SKIP_RUNNER_HYBRID=1` skips the heterogeneous P2P invocation that
hangs in ECCL. When Enflame preflight reports `FLAGCX_CI_HAS_RDMA=0`, forced
IB NET, multi-QP striping, and PXN invocations are skipped with explicit reasons;
they run when RDMA is available (and PXN is enabled). Host/default MPI failures
still fail the job. Without an active RDMA HCA, Enflame also skips adaptor
IB/GDR loopback cases, the P2P `DevicesReturnsPositive` device probe and WRITE MPI, RMA network/GDR visibility,
and SymMem's local-IPC-to-NET fallback, cross-node IPC+NET, and VMM+NET route
union phases. The Socket fallback cannot register the network MRs these tests
require. Adaptor non-network tests, P2P/RMA unit tests and RMA IPC tests, SymMem
unit/IPC-local tests, and runner default tests remain enabled. P2P, RMA and SymMem
phase exclusions emit workflow warnings and summary entries. With an active
RDMA HCA these tests run normally. Other platforms retain their required RDMA
preflight.

## Device API Build Modes

On all nine platforms, `device_api_host` explicitly passes `COMPILE_KERNEL=0`
to both the library and test Makefiles, including test execution through make.
The common runner rejects conflicting platform arguments and overrides an
inherited `COMPILE_KERNEL=1`. CUDA, Iluvatar, and MetaX retain
`DEVICE_API_BACKEND=default`. Existing device suites continue to use
`COMPILE_KERNEL=1` with their platform backend settings.

CUDA, PPU, Ascend, Hygon, MThreads, MetaX and Iluvatar run `device_api_traits`
as standalone hardware jobs with `DEVICE_API_BACKEND=default COMPILE_KERNEL=1`. The common runner builds
`device_api_traits_build` in the platform kernel directory. CUDA runs
`device_api_traits_gpu_ci` including PTX JIT and rejection tests. The other platforms
run `device_api_traits_run` without MPI. The PPU job runs the full
HGGC traits, tile, atomic and rejection checks. The stream compatibility
check stays in `device_api`. Ascend runs a single-device AICore GM read/write
probe with guard checks and has no cann-shmem dependency in this suite.
The six SIMT jobs check atomic return values, contention, CAS failure and
publication on a single device. Iluvatar runs 32-bit RMW only. The remaining
five jobs run both 32-bit and 64-bit RMW. These probes do not establish
peer or CPU/GPU atomic interoperability.

Ascend's ordinary `device_api` suite first compiles the default-backend library
with `USE_ASCEND=1 DEVICE_API_BACKEND=default COMPILE_KERNEL=1` in a fresh output directory.
The helper requires `device_api_host_helpers.asc`, its compiled object, and the
linked library; a failure stops the suite. The normal library and device tests
then build with `DEVICE_API_BACKEND=shmem COMPILE_KERNEL=1` in their usual directories. This
preserves both backend checks within the device-suite job, with no separate
library-build job. Coverage runs omit the extra default build, as before.
Enflame's device-source compilation gate remains deferred to a later PR that
supplies the complete ECCL device SDK; its host suite still uses `0`, with its
existing lifecycle-test exclusion.

## Retry Logs

KunlunXin job containers retain the Actions-managed bridge for checkout and
artifact steps. RDMA hardware workloads use `run_in_host_network.sh` to enter
the Docker host's network namespace, using the read-only
`/proc:/run/flagcx-host-proc:ro` job-container mount. Only networking changes;
the workload keeps the container filesystem, SDK, environment and working
directory. If the container uses Docker's embedded bridge DNS, a private mount
namespace provides the host resolver for this workload; checkout and artifact
steps retain their original DNS settings. Unit, perf and Torch jobs use the
same entry point and do not launch another container. The image needs util-linux
(`nsenter`, `unshare`, `mount`) and the existing privileged container option.

The entry point verifies the namespace identity and checks that every ACTIVE
mlx5 RoCE port has a GID-associated interface visible through the socket API
before starting the workload. It fails instead of skipping RDMA tests when
the mount, permissions or interfaces are missing. On DinD deployments the
mounted namespace must expose the physical RDMA interfaces; an isolated DinD
network still needs runner-side network provisioning. This check establishes
visibility only; the adaptor Host MR and SendRecv tests verify connectivity.

Mthreads CI uses `mt-8g-cicd-flagcx` and the image configured in
`.github/configs/mthreads.yml`. MUSA hardware CI runs all ten configured unit
suites, `perf-test (musa)`, `perf-test-experimental (musa)` and Torch on four GPUs
with a logical 2+2 split where applicable. The single experimental job runs
the common CUDA/Hygon UniRunner coverage. Existing DMA-BUF and SymMem VMM exclusions
remain in the platform configuration.
Other platforms retain their existing selection.
Build its CI image with
`docker build -f .github/docker/Dockerfile.mthreads-ci .`.

Iluvatar CI uses the CoreX 5.0.1 runtime pinned in
`docker/iluvatar-ci.Dockerfile`, with MPI, RDMA and debugging dependencies added
by that Dockerfile. Build the configured CI image with
`docker build --platform linux/amd64 -f docker/iluvatar-ci.Dockerfile -t harbor.baai.ac.cn/flagos-dev/flagcx:iluvatar-corex5.0.1-ci-20261130 .`
and publish it before using the updated platform configuration. The container
uses its own SDK and driver userspace from `/usr/local/corex/lib`; no host CoreX
libraries are mounted. The image's documented host-driver version is 5.0.1;
compatibility with a host running 5.0.0 must be confirmed before rollout.
Workload logs include the full `ixsmi` report and resolved CoreX library paths.
Iluvatar CI currently selects physical devices `4,5,14,15` to investigate the
context-initialization stalls observed with the previous device selection.
Tests retain logical device indices `0..3`; simulated node groups select physical
devices `4,5` and `14,15`.
All Iluvatar workloads set `COREX_VISIBLE_DEVICES=all` and select GPUs through
`CUDA_VISIBLE_DEVICES`, including simulated node groups and PXN.
Perf, Torch and PXN use the same four-device selection. Torch also sets
`CUDA_DEVICE_MAX_CONNECTIONS=1` and
`TORCH_DEVICE_BACKEND_AUTOLOAD=0`. Its four processes still use logical devices
`0..3`.

## Regular host API performance tests

At L2 and L3, each selected platform builds once and reports all three
modes. Each required operation starts a separate four-rank MPI job.
The common list is
AlltoAll, AlltoAllv, SendRecv, AllGather, Broadcast, Gather and Scatter.
Homo and Hybrid also run AllReduce, ReduceScatter and Reduce.

| Mode | FLAGCX_USE_HETERO_COMM | FLAGCX_CLUSTER_SPLIT_LIST | Group sizes | Configured runner | Cases before exclusions |
|---|---|---|---|---|---:|
| homo | 0 | unset | 4 | HomoRunner | 10 |
| hybrid | 0 | 2 | 2 + 2 | HybridRunner | 10 |
| unirunner | 1 | 2 | 2 + 2 | UniRunner | 7 |

The full inventory has 243 baseline cases across nine platforms. Ascend
also runs the seven UniRunner operations with forced NET. KunlunXin retains
two documented Homo sweeps starting at 1 MiB. Default sweeps use 128 MiB
through 1 GiB, doubling at each step, FP32, five warmups, 20 timed calls and
data verification. Rooted collectives use rank zero. The optional
`FLAGCX_CI_HETERO_SENDRECV_MAX_BYTES` sets the UniRunner SendRecv upper
bound between 128 MiB and 1 GiB. The plan records the chosen sizes.

KunlunXin runs nine Homo operations and the two documented sweeps.
XCCL Gather is UNSUPPORTED in Homo. Both Hybrid and UniRunner are BLOCKED
because the four-rank cross-cluster paths require cudaLaunchHostFunc on
the current XRE build. Each blocked operation gets a result without an MPI
launch. MetaX temporarily skips Homo AllReduce and ReduceScatter pending
FP32 SUM verification fixes.

Ascend temporarily skips Hybrid AllReduce, ReduceScatter and Reduce because
the heterogeneous runner and Torch suites report C2C refresh deviceMemset
failures. Restore each operation after four ranks in two groups pass FP32
SUM verification through HybridRunner at every baseline size on the CI image.
The other seven Hybrid operations, all ten Homo operations and both sets
of seven UniRunner operations remain required.

Enflame runs eight Homo operations on S60. They are AllReduce,
ReduceScatter, Reduce, AllGather, AlltoAll, AlltoAllv, Broadcast and
SendRecv. Gather and Scatter are TEMP_SKIP until each passes four-rank
FP32 verification at all baseline sizes. Hybrid and UniRunner are BLOCKED
for this rollout. Hybrid needs a check of the reported initialization hang.
UniRunner needs independent four-rank validation. RDMA availability is
logged for diagnostics. Neither deferred mode launches MPI, including
initialization or small-message probes. The job requires all eight Homo
results and 19 explicit exception records. Coverage remains PARTIAL.

| Mode | Baseline | Required | BLOCKED | TEMP_SKIP | UNSUPPORTED |
|---|---:|---:|---:|---:|---:|
| Homo | 90 | 85 | 0 | 4 | 1 |
| Hybrid | 90 | 67 | 20 | 3 | 0 |
| UniRunner | 63 | 49 | 14 | 0 | 0 |
| Total | 243 | 201 | 34 | 7 | 1 |

The nine extra sweeps bring the total to 210 required runs.

Regular perf uses the standard library build. The launcher removes inherited
runner selectors and transport overrides, including `FLAGCX_C2C_*`,
`FLAGCX_UNIRUNNER_*`, `FLAGCX_CI_EXPECT_*`, `FLAGCX_CI_PXN_RANKS_PER_NODE`,
`FLAGCX_PXN_DISABLE`, `FLAGCX_FORCE_NET_SOCKET`, `FLAGCX_IB_DISABLE`,
`FLAGCX_IB_QPS_PER_CONNECTION` and `FLAGCX_IB_SPLIT_DATA_ON_QPS`.
It also clears `FLAGCX_DEVICE_ADAPTOR_PLUGIN`, `FLAGCX_CCL_ADAPTOR_PLUGIN`
and `FLAGCX_NET_ADAPTOR_PLUGIN`. Each MPI rank repeats the
cleanup in `run_perf_rank.py` and applies its planned settings. PPU sets
`FLAGCX_IB_DISABLE=0` in all three modes and `FLAGCX_P2P_TRANSPORT=accl`
only in Hybrid and UniRunner. The benchmark loads the normal FlagCX
configuration and rejects controlled keys that were meant to stay unset.
Before and after communicator initialization, regular perf allows only
`FLAGCX_CI_EXPECT_API_RUNNER` and `FLAGCX_CI_EXPECT_ASYNC_POLICY` among
the `FLAGCX_CI_EXPECT_*` keys. Ascend `forced-net` also requires
`FLAGCX_CI_EXPECT_PEER_TRANSPORT=NET`. Any other expectation key fails
the run even if its value is empty or zero. Unrelated settings such as
the socket interface still apply.

Each regular host benchmark supplies a fixed operation name from its source.
Before initialization the rank checks that name against the planned operation,
operation key and executable basename. Samples use the compiled operation.

Each rank checks the effective selectors before and after communicator
initialization, then validates its logical device, communicator type and
cluster membership. The report records `configured_runner`, `use_hetero_comm`,
`cluster_split` and `p2p_disabled`. This verifies configuration and topology.
There is no per-call tracing in the benchmark. The experimental suite
retains its own algorithm settings.

To check API dispatch separately, build the standard library and run
`make -C test/perf/host_api check-dispatch` with the same platform options.
This standalone process replaces runner callbacks with test doubles and
calls the public APIs with synthetic communicators. It checks selection
and fallback rules without performing device communication.

Plan version 7 requires a unique plan ID and a timeout policy. Each sample
describes the benchmark's logical payload and iteration count. SendRecv
reports GroupStart, Send, Recv and GroupEnd using one timing measurement.
For AlltoAllv the benchmark records all four send and receive counts and
displacements in elements, including the reserved slot for self. The
validator independently recomputes counts, bytes and peer layout from
the operation, size, rank and planned root.

After timing and data verification, each rank calls
`flagcxCommGetAsyncError` for each size and root.
The four SendRecv API rows share one check. Pending queries and operations
retry under the MPI watchdog. All ranks synchronize before writing samples.
An error aborts the invocation. The validator requires `async_check=PASS`,
`async_query_result=0` and `async_error=0` across ranks, sizes and APIs.

Only KunlunXin Homo (including documented sweeps) may report the XCCL
query itself as unsupported. These samples record `NOT_SUPPORTED`, query
code 9 and a null async error. They still require data and configuration
verification. A successful query reporting an error always fails.

For Ascend's `unirunner/forced-net` cases, each rank checks
`FLAGCX_P2P_DISABLE=1`, `FLAGCX_IB_PCI_RELAXED_ORDERING=1` and
`FLAGCX_CI_EXPECT_PEER_TRANSPORT=NET` before and after communicator
initialization. A mismatch stops the benchmark before it writes samples.
These checks do not observe which connector carries each transfer.

The mode driver uses the same ordered groups as the inventory via
`perf_plan.py --groups <platform>`. Each group runs in a separate process
with its own deadline. The final validator requires a single mode deadline
per mode and variant. Workload and suite deadlines must be consistent across
the entire platform run, including whether either deadline was set.
Before each group, the launcher reads `perf/<platform>/plan.json`
and rebuilds the complete inventory from the selected platform configuration.
It checks every operation and exclusion, including later modes, together with
the timeout policy, runner IP, checkout and workflow run and attempt IDs.
A mismatch stops the driver with exit code 78 before it creates operation
directories or starts MPI for that mode. This also applies if a local YAML
policy becomes unreadable, malformed or has a non-mapping root. Both PyYAML
and the Ruby fallback require a mapping for `ignore_test` when present.
The final validator independently reloads the plan, reports the failure
in the step summary and preserves existing evidence if verification fails.
A failed benchmark keeps its exit code in `result.json`. Even child exits
78, 130 and 143 allow later operations and modes to run. The driver reserves
those codes for plan rejection and cancellation by SIGINT or SIGTERM.

Regular Perf jobs publish the resolved runner IP and its source before
starting the workload. Docker jobs resolve the address on the host,
KunlunXin resolves it after entering the host network, and Enflame uses
a configured address, the runner mapping or an IP-valued runner name.
The final validator consumes these step outputs and rejects a missing or
mismatched address before recovering any results. It runs after workload
failures only when checkout and HEAD verification both succeeded. Log upload
remains unconditional. Local runs validate the address before creating
the platform directory. If resolution fails, correct the address and retry
with the same log root. An existing plan is never overwritten.

Plan format v7 includes a fresh 128-bit `nonce` on every initialization,
including local runs. The `plan_id` is the SHA-256 digest of the complete
plan excluding `plan_id` itself, serialized as compact JSON with sorted keys.
This binds evidence to the checkout, workflow run and attempt, host,
inventory and time limits. The driver and final validator recompute it.
Older formats require a fresh run. This check detects accidental reuse of
artifacts and provides no authentication against deliberate rewriting.

Evidence format v2 adds an `invocation_id` for each planned operation.
It is the SHA-256 digest of a compact, sorted JSON object containing
`plan_id`, `platform` and `key`. The key includes the mode, variant and
operation. The driver passes `FLAGCX_CI_PERF_PLAN_ID`,
`FLAGCX_CI_PERF_INVOCATION_ID` and `FLAGCX_CI_PERF_OPERATION_KEY` to each
rank after clearing inherited settings. Both IDs must match the arguments,
launch and result records, MPI timeout records and every API sample.
The wrapper writes the platform, key and both IDs in the first line of
`attempt-1.log` before launching MPI. This prevents reuse of another
operation's log even when its deadlines and message sizes match.

The launcher and validator check `evidence_version` in `launch.json` and
`result.json`. The validator includes this version, plan ID, run ID and
attempt in `summary.json` and publishes only coverage as a step output.
Evidence predating v3 requires a fresh run.

The recorded `checkout_sha` comes from HEAD after checkout and must match
the full commit ID requested by the caller. A PR's `event_sha` can differ
from the tested head commit. The artifact includes `summary.json` and a
directory for each `<mode>/<variant>/<operation>` with its `result.json`.
The validator rejects unplanned operation directories, even if empty or
left behind by an interrupted launch. Every `result.json` must be in a
planned operation directory.

The launcher and final job validator use `perf_evidence.py` to check the
command, attempt logs and rank samples independently. A passing case
requires the following evidence.

- A `PASS` record must match the planned key, runner IP and runner
  (both `expected` and `configured_runner`). It requires an integer exit code of zero,
  an empty `reason`, and an absent or boolean-false `recovered` field.
  The launcher checks the candidate record and all evidence before saving
  the successful result. The final gate repeats these checks and compares
  `last_stage` and integer `last_bytes` with the final stage in `attempt-1.log`.
  Zero bytes is valid when the log reports zero. After verifying all four rank
  reports, the gate requires `rank_reports_present` to be the integer list
  `[0, 1, 2, 3]`.
- `argv.json` must identify the four-rank MPI wrapper, rank entry point,
  variant, runner settings, benchmark and arguments specified by the plan.
- `launch.json` records the key, runner IP, expected runner, deadlines and start time
  after the launcher process has been created. Rank reports verify the
  effective configuration, topology, payload and measurements.
- A single attempt directory must contain `timeout.log`, `attempt-1.log`
  and an empty `watchdog-attempt-1.log`. The wrapper records its check time
  and active deadlines. The validator matches these deadlines to the launch,
  recomputes the effective timeout and limiting source, and checks that
  `result.json` agrees with the wrapper. The attempt log must start with
  its only invocation header and contain exactly one measurement stage
  per planned size. Stack traces are optional.
- Four rank JSONL reports must agree on elapsed time and both bandwidths
  for each size and root, including all four API records of SendRecv.
  The relative tolerance is `1e-8`.

For `BLOCKED`, `TEMP_SKIP` and `UNSUPPORTED`, the operation directory must
contain only `result.json`. The allowed fields are the evidence version,
plan ID, invocation ID, planned key, runner IP, expected runner, status
and reason. Missing exceptions fail the gate.

When an executable case lacks a final result, validation always fails.
The validator saves a diagnostic result marked `recovered=true` when the
available evidence can be attributed to the planned operation. A conflicting
plan or invocation ID prevents recovery and leaves the files intact.
An unconfirmed launch with only arguments or no evidence is `NOT_RUN`.
An interrupted launcher, partial rank reports or even complete reports
without a final result yield `FAIL`. The last observed phase, byte count
and ranks with report files are retained when available.

During recovery and saved timeout validation, a rank report can end with
an incomplete JSON object without a newline. The validator checks every
complete record and the visible prefix of the final record's IDs. It leaves
the raw file intact and reports the rank, line number and count of complete
records in `truncated_rank_reports`. This allows independent watchdog evidence
to establish `TIMEOUT`. A malformed interior line, a terminated invalid line
or conflicting IDs prevent recovery. A truncated sample can never pass.

For a pass or a confirmed MPI timeout, the recorded launcher start must
precede the effective MPI expiry, including all active budget limits.
The parent records the start after process creation, so the wrapper may
already have checked its budget by then. An interrupted attempt can
retain partial measurement logs for diagnostics.

If a cumulative deadline expires after the driver's preflight and before MPI
starts, the regular Perf wrapper atomically writes `budget-exhausted-1.log`.
For this case, the driver records `NOT_RUN` when the wrapper returns 124 and the
marker matches both IDs, platform, key, launch deadlines, check time and limiting
budget, with no evidence of MPI execution. A recovered marker does not
imply an observed exit code. A benchmark returning 124 or 137 on its own
is a failure. Both `NOT_RUN` and `FAIL` block the gate.

For both saved and recovered `TIMEOUT` results, the validator requires a
watchdog signal log and the wrapper's `timeout-expired-1.log` confirmation
after the watchdog exits with 124 or 137. The MPI confirmation must match
`timeout.log` and the plan and launch settings. If the scope, logs or
deadline details disagree, the gate reports a validation error and
preserves the original result. A manual cancellation can also produce a signal log.
An outer workload or container timeout applies only to the active
`[PERF START]` with matching plan and invocation IDs, key, IP and launch timestamp.
The launch must fall between the watchdog check (inclusive) and expiry
(exclusive). Both wrappers must match the launch's workload deadline.
The perf wrapper also shares the suite deadline with MPI. A host suite
deadline can apply only to the container, so the validator compares it
when the launch includes a suite deadline. A workload or container can
inherit a mode deadline before a mode starts. The outer watchdog uses that
original deadline. The mode driver then caps the remaining time at the
per-mode budget, which the validator enforces on MPI records. If outer evidence fails these
checks, recovery uses confirmed MPI evidence or reports an interruption.
Completed and subsequent cases retain their own outcomes.
The summary and result record show which wrapper expired in
`watchdog_scope` (`mpi`, `perf` or `container`) and which limit set its
deadline in `timeout_source` (`invocation`, `mode`, `suite` or `workload`).
For example, an outer container watchdog can expire on an inherited suite
deadline. Recovery preserves both values.

Sample byte sizes describe the logical benchmark payload.
Input and output bytes describe each rank's buffers per call, including the
actual nonzero counts for AlltoAllv. These values exclude protocol overhead.
Validation checks the logical ordinal read from the device adaptor on each
rank, FP32 counts, input and output sizes, positive elapsed time and bandwidth
derived from logical size and time. SendRecv group markers have zero payload.
There is no minimum throughput requirement.

For four-rank AlltoAllv, the nominal rates in GB/s are
`alg_bw = bytes / elapsed / 1e9` and `bus_bw = 0.75 * alg_bw`.
Each rank sends half the logical buffer to the other rank of the same parity
and receives the same amount. Its effective send rate is
`input_bytes / elapsed / 1e9` GB/s, half of `alg_bw`. These rates do not
measure physical link throughput.

Host-managed containers receive the runner address from the host. KunlunXin
resolves it inside the host network namespace. For Enflame's bridge-network
job container inject the host address as `FLAGCX_CI_RUNNER_IP` through the
runner setup, or configure the Actions variable `FLAGCX_RUNNER_IPS` as a JSON
object mapping runner names to their host IPs. The injected address takes
precedence over the map. Missing host identity,
missing rank reports, invalid results, unexpected skips, timeouts and
unstarted operations fail validation.

For local `run_hardware_container.sh <platform> perf` runs without a log
override, the wrapper prints a fresh directory under
`${RUNNER_TEMP:-/tmp}/flagcx-ci-attempts` for each invocation. Explicit
`FLAGCX_CI_LOG_DIR` paths are preserved. The planner rejects an existing
`perf/<platform>` directory to keep previous evidence intact.
For a manual run use the platform
environment in its CI image, set a fresh `FLAGCX_CI_LOG_DIR`, then run

```bash
export FLAGCX_CI_LOG_DIR="$(mktemp -d)"
bash .github/scripts/ci/run_hardware_workload.sh cuda perf .github/scripts/set_env/cuda.sh ''
python3 .github/scripts/ci/check_perf_results.py cuda
```

The planner and validator first use `FLAGCX_CI_IGNORE_TEST` when supplied,
including an explicit `{}`. Invalid JSON fails the command. Otherwise both
read the YAML for the platform specified on the command line and fail if
that file is missing. `FLAGCX_CI_CONFIG_DIR` overrides the config directory.
For local Docker Perf runs the host calls `ignore_test.py export <platform>`
to load and validate the policy before pulling the image. It passes the
resolved JSON to Docker, so custom YAML paths only need to exist on the host.
With no injected JSON the host needs PyYAML or Ruby for YAML parsing.
Callers that omit the platform argument to the shared configuration helper
still fall back to `FLAGCX_CI_PLATFORM` and then `FLAGCX_ADAPTOR`.

Configure exceptions under `ignore_test.perf` in the platform YAML. Each
entry specifies `mode`, `operations`, `status`, `reason`, `evidence` and
`restore_when`. Use UNSUPPORTED for missing capability, BLOCKED for a
prerequisite failure, and TEMP_SKIP for a temporary regression. TEMP_SKIP
requires a nonblank string `owner` and a quoted ISO expiry date.
Only BLOCKED can specify `operations: ["*"]`.
A registered exception produces PARTIAL coverage. An entire blocked mode
has zero measured cases. The completion gate requires successful jobs and
complete evidence for all executable cases.

CUDA, Hygon, MetaX, MUSA and PPU retain separate required experimental jobs,
including UniRunner reductions and fused operations. Each selected GTest
case must complete on all four ranks. The exact positive selection defines
the required XML records even when GTEST_FILTER excludes some cases.
The MPI wrapper creates a separate `results.*/attempt-N/` directory
before each launch of a required runner lifecycle or experimental test.
Only the last attempt's rank reports count, even when it produces no XML.
The console and Step Summary report a successful retry only after the MPI
command succeeds, all required rank reports pass validation and their file
permissions are set for upload. Earlier attempts remain available in the logs.
Both `run_gtest_rank_xml.sh` and `check_required_gtests.py` are shared CI
paths. Changing either helper selects all enabled platforms under default
L2 routing. Experimental runs contribute no regular host API coverage.

## Time limits and diagnostics

CI runs each build and test once by default. Individual commands are bounded
by phase limits in `.github/scripts/ci/timeouts.sh`, and their timeout is capped
by the remaining suite, mode, and workload budgets. The default single MPI
invocation limit is eight minutes across platforms, or fifteen minutes with C++
coverage. Perf workloads use a fifteen-minute MPI limit.

Unit-test suites have a 20-minute aggregate test budget (30 with coverage).
Runner stages allow ten minutes (fifteen with coverage), perf modes allow
25 minutes, and Torch modes and coverage collection allow 20 minutes each.
Ordinary unit tests have a 45-minute workload and a 50-minute job limit.
Coverage, Torch and experimental perf use 60 and 65 minutes respectively.
Regular perf uses 130 and 140 minutes, increased to 155 and 165 minutes for
Ascend and KunlunXin to cover the extra variant. Each variant has its own
25-minute budget. Nested deadlines can only shorten a workload. The remaining
job time covers cleanup and artifact upload.
Image pulls retain their existing three attempts.

Regular perf records `timeout_policy` in seconds in the plan. Both the
launcher and final validator resolve the policy from `timeouts.sh` and
the job environment. The default MPI limit is 15 minutes. The MPI and
workload watchdogs each allow 30 seconds between TERM and KILL.
Overrides use `FLAGCX_CI_PERF_TIMEOUT`, `FLAGCX_CI_PERF_MODE_BUDGET`,
`FLAGCX_CI_WORKLOAD_TIMEOUT`, `FLAGCX_CI_MPI_KILL_AFTER` and
`FLAGCX_CI_TEST_KILL_AFTER`. Equivalent duration units are accepted.
Each MPI expiry marker must match the invocation's timeout log.

When copying `run_with_timeout.sh` into a test workspace, keep
`timeouts.sh` and `timeout_helper.py` in the same directory. The Python
helper monitors the watchdog log, launches GNU timeout and identifies
process groups for cancellation.

Each attempt prepares its logs and waits for the monitor to open the
watchdog log. After parsing the limits and preparing the pipes, the launcher
samples the wall and monotonic clocks together immediately before executing
GNU timeout. The monitor and evidence use that same sample. If the budget
has expired, the wrapper discards the unlaunched attempt logs and
returns 124 without advancing the retry directory. For regular MPI perf, the attempt directory
then contains only `budget-exhausted-N.log` so live reporting and recovery
both classify the operation as `NOT_RUN`.

Regular MPI perf rejects artifacts from additional attempts during both
validation and recovery. A reserved, empty attempt log can accompany an
independently confirmed outer timeout. A successful result or an MPI timeout
requires the matching invocation header.

Invocation logs report the effective timeout and its limiting source:
`invocation`, `mode`, `suite`, or `workload`. Each attempt saves the local GNU
watchdog output in `watchdog-attempt-N.log`. The wrapper writes
`timeout-expired-N.log` only for exit 124 or 137 when it first observes TERM
from this watchdog at or after the effective deadline on a monotonic clock.
An earlier forwarded TERM remains unconfirmed even if KILL arrives after the
deadline. Regular perf reports such interruptions as failures both live and
during recovery. Unit jobs upload the existing attempt, watchdog, suite, and
stack logs even when tests fail.

The host container launcher, MPI XML checks and failure diagnostics forward
cancellation to their active child and wait for it before cleanup. The parent
preserves the first cancellation status (130 for INT, 143 for TERM). Failure
diagnostics share the remaining cumulative budgets. If another process keeps
stdout open after the command exits, the wrapper bounds log draining by the
kill grace period. An incomplete log prevents success and retry, preserves
an existing command failure, and cannot establish watchdog expiry.

A manual invocation may set `FLAGCX_CI_TEST_MAX_ATTEMPTS=2` to retry a test once.
Cancellation and missing/non-executable commands do not retry. Recovered tests
emit a flaky warning and Step Summary entry. The `attempts-*` artifacts preserve
invocation logs for seven days, including tests in managed Docker containers.

For manual regular Perf Docker runs with two attempts enabled, the host creates
`<platform>-perf-attempts/attempt-1/` and, only on retry, `attempt-2/` under
the log root. Each container sees its own directory at `/ci-logs`. Each
directory holds one container watchdog log (`attempt-1.log`), the workload
logs and an independent `perf/<platform>/plan.json`. Both attempts share the
original workload deadline. Keep `FLAGCX_CI_LOG_DIR` set to the original root
when running `check_perf_results.py`. The validator reads `last-attempt` in
`<platform>-perf-attempts/` and checks only that attempt. Missing or conflicting
markers and incomplete final results fail validation. Use a fresh log root for
each new invocation. Single-attempt runs retain their usual directory layout.

After a host-managed workload container stops, the wrapper returns the log
tree to the invoking runner's UID/GID so artifact upload and workspace cleanup
can access root-created reports. This uses the already pulled image in a
short-lived utility container with the ordinary runc runtime and only the log
mount writable. Test failures retain their exit status; a failed log handoff
also fails an otherwise successful job.

## Python Coverage

The CUDA, Hygon, MetaX, and PPU Torch jobs run `plugin/torch/tests/test_*.py`
and measure Python code in `src/flagcx` and the Torch build helpers. The suite
currently contains 17 tests. It does not measure C++ or MPI code, or the Torch
API example that runs before coverage starts. Each platform produces a separate
`coverage-<platform>-gpu-torch.json` report and artifact. Coverage runs inside
the configured hardware container, using the built plugin. The report is
persisted through the attempt-log mount and copied to the runner for upload.
Python test failure still fails CI, even when a partial coverage report is generated.

Repository configuration:

- Secret `FLAGCICD_API_TOKEN`: bearer token for the metrics endpoint.
- Endpoint: `https://flagcicd.flagos.net/flagcicd/api/v1/cicd/metrics/`.

The token is explicitly forwarded only for source in the same repository.
Fork PRs, including comment-triggered runs, generate/archive reports but skip
FlagCICD uploads. Missing reports or tokens also skip uploading. Upload errors
and the two-minute upload timeout do not change test conclusions.

The upload action is pinned to verified commit
`5bd0e138a6ae482b1a1cc809ea6705ecfd6eb410`, which removes `user_id` and requires
`api_token`.

Verify an authorized manual run on a runner with access to FlagCICD: the upload
log must show HTTP 2xx and the FlagCICD UI must display that run's Python
coverage. HTTP 401/403 indicates a token issue; curl exit 6 indicates DNS
failure; exit 7/28 indicates connectivity or timeout. Green CI alone does not
prove upload success.

## C++ Coverage

`cpp-coverage.yml` runs the full platform unit-test suite on Saturday UTC and
can be dispatched for selected platforms. It builds FlagCX host sources with
GCC gcov instrumentation and archives per-platform/suite JSON and HTML reports
with line, function, and branch metrics. The matrix summary keeps platforms
separate; the cross-platform denominator is intentionally unset until the
coverage policy is approved. Coverage is informational and does not add a 90%
merge gate.

Reports list production files that did not produce gcov data. This includes
device-code sources until their vendor toolchains have a verified collection
backend; skipped suites include an explicit reason rather than a fabricated
zero-percent result. New supplemental GoogleTest cases use the
`CoverageSupplemental.` suite-name prefix: ordinary PR jobs exclude these
cases, while the weekly coverage workflow runs them.

The Mthreads performance jobs display as `perf-test (musa)` and
`perf-test-experimental (musa)`. Both select the same `mthreads` configuration
and runner; the experimental workload adds `COMPILE_KERNEL=1` and runs the
four-rank UniRunner correctness suite on the pinned MUSA 5.2.0 image.
Its UniRunner invocation list follows the existing CUDA/Hygon common coverage;
additional in-place, lifecycle and reduction-type/operation sweeps are outside
the MUSA experimental gate.
Ordinary MUSA perf, experimental UniRunner, and Torch are enabled and required
to succeed. The experimental completion gate rejects missing, skipped, failed,
or cancelled results.
See [MUSA UniRunner kernels](../docs/musa_unirunner.md) for validation details.

## Device API checks

Each platform sets `FLAGCX_CI_DEVICE_API_BACKEND` once per device suite
to `default`, `ccl` or `shmem`. The runner passes `DEVICE_API_BACKEND` to
both library and test builds. It rejects missing or invalid choices and
extra backend assignments in either Make argument list. Explicit Make
arguments take precedence over the environment and inherited `MAKEFLAGS`. The same selection configures
MPI for C++ and Unified IR. The default backend uses
heterogeneous communication and asymmetric windows. CCL and SHMEM use
homogeneous communication, symmetric windows and VMM. Hygon schedules the
default backend. Its DUSHMEM entry points `device_api_shmem` and
`device_api_unified_ir_shmem` remain available for manual runs.

CUDA 12.8.1 compiles the public header and links the complete traits test
with C++11. CUDA 13.2 uses C++17 for CCCL. The shared Python regression in
`format-check` runs the
[Flush model and controls](../test/unittest/device_api/README.md#flush-coverage).
The MUSA checker requires exactly one K16 result in the C++ inter binary
and one S26 result in the Unified IR inter binary per rank and message size.
These two cases may report SKIP when the common Proxy test cannot establish
independent completion after four attempts in a trial. All other required
cases must pass. Missing, duplicate or failed records still fail the job.

In manual Hygon DUSHMEM runs and Ascend SHMEM inter tests, K16 and S26 use a
four-byte transfer and a separate bypass trial when a peer read is possible.
PPU intra and Kunlunxin cluster delivery checks cannot independently prove
NET completion. See the coverage table for the meaning of SKIP on each path.

### Ascend image rollout

The strict link probe clears `LD_LIBRARY_PATH` before running `ldd`. It
checks that the loader selects the same `libshmem.so` used for linking and
that both SHMEM runtime paths resolve inside `SHMEM_HOME`. The wheel layout
with `libshmem.so` at the package root must load `libshmem_utils.so`.
Installations under `lib/` may provide the helpers in the main library.

Build `.github/docker/Dockerfile.ascend-ci` from the repository root.
The final dependency layer verifies the wheel consumer header and the
upstream source revision before restoring the missing file. Run the strict
device compilation and executable link probes inside the resulting image.
Set `FLAGCX_SHMEM_STRICT=1` for the probe and clean builds of the library,
test kernels and standalone Ascend IR. This excludes the repository fallback
from all four include paths while retaining the SDK headers and libraries.

After publishing the image, set `ci_image` in `configs/ascend.yml` to its
pullable digest and run both `device_api` and `device_api_unified_ir` on
910C. Keep the fallback until those suites pass with the verified image.
