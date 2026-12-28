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

## Iluvatar Torch Hybrid proxy diagnostics

For PRs matching the repository and branch in
`platforms.iluvatar.proxy_diagnostics_source` in `configs/platforms.yml`,
FlagCX CI automatically runs `iluvatar-proxy.yml` whenever routing selects
Iluvatar at L1–L3. It omits Iluvatar from the regular unit, performance and
Torch API jobs. Other platforms, L0, main pushes and nightly runs keep their
usual coverage. Remove the key to restore regular Iluvatar jobs for the PR.

The automatic job runs four SendRecv comparisons and the original baseline
on one runner. Each uses four ranks split 2+2, a 16-byte FP32 tensor and a
fresh container. Standalone calls follow the example's even/odd order.

| Case | Sequence |
| --- | --- |
| A | Standalone Send/Recv only |
| B | Two consecutive batches with Future and Work waits |
| C | Original batch, explicit device synchronization, standalone Send/Recv |
| D | Batch with Work waits only, then standalone Send/Recv. No intermediate tensor formatting or CPU read. |
| baseline | Unmodified Python SendRecv example, batch then standalone Send/Recv |

The workflow continues after a case failure. All five cases must succeed.
AlltoAll is paused for automatic diagnostics. Manual dispatch with
`full_sequence` still runs the original `-o all` sequence.

For local reproduction, use a standalone
checkout with submodules on the Iluvatar runner. Run this Bash snippet from
the repository root. Set `variant` to a case above for `op=sendrecv`.
The standalone launcher also accepts `op=alltoall` or `op=all`.

```bash
op=sendrecv
variant=A
cfg=$(ruby .github/scripts/ci/load_platform_config.rb iluvatar)
export FLAGCX_CI_IMAGE=$(jq -r .ci_image <<<"$cfg")
export FLAGCX_CI_SET_ENV=$(jq -r .set_env <<<"$cfg")
export FLAGCX_CI_DOCKER_ARGS="$(jq -r .docker_args <<<"$cfg")
--env=FLAGCX_CI_ILUVATAR_PROXY_CASE=$op
--env=FLAGCX_CI_SENDRECV_VARIANT=$variant"
export FLAGCX_CI_LOG_DIR=$(mktemp -d)
echo "$FLAGCX_CI_LOG_DIR"
rc=0
bash .github/scripts/ci/run_hardware_container.sh iluvatar torch-api || rc=$?
python3 .github/scripts/ci/summarize_iluvatar_proxy.py "$FLAGCX_CI_LOG_DIR" && test "$rc" = 0
```

The build applies `iluvatar_proxy_trace.patch` only in the disposable container.
The Python changes apply to A–D only. The automatic job allows 10 minutes per
container including build and 3 minutes per torchrun. Stack sampling starts
after 90 seconds. Manual full runs retain the usual 20-minute mode timeout.

Open the job summary and the `iluvatar-proxy-<operation>-<attempt>` artifact.
Each case has its own directory with `result.log`, worker output and traces.
Each `proxy-<pid>.log` contains P2P progress and `IPROXY` records. Follow one
operation from `queued` to `retired` within a process. Addresses can be reused.

- **P0** Check `ready` and `retire-enter`. For pending operations the summary
  also shows the last stage of the preceding operation on the same connection.
- **P1** Compare `release-enter` and `release-return` with `unlinked`.
  A successful return releases the operation's semaphore reference. Other
  owners can still hold the semaphore.
- **P2** Check `deferred` and sampled `retry` records. The `check` stage
  reports `notification`, `gpuDone`, `retired` (transport), and `cleanup`.
  A field set to -1 was not sampled at that stage. A healthy run can have
  zero deferred operations.

The diagnostic job fails on a workload failure, missing four-rank evidence
or incomplete retirement. Tracing can affect timing. Confirm suspected hangs
against the original Torch job logs before drawing conclusions.

## Regular host API performance tests

At L2 and L3, each selected platform builds once and reports five groups.
Each required operation starts a separate four-rank MPI job. Both split
runners use two clusters of two ranks on one host. Each group covers
AlltoAll, AlltoAllv, SendRecv, AllGather, Broadcast, Gather and Scatter.
Homo and both Hybrid groups also run AllReduce, ReduceScatter and Reduce.

| Group | Log path | FLAGCX_USE_HETERO_COMM | FLAGCX_CLUSTER_SPLIT_LIST | FLAGCX_P2P_DISABLE | Cases before exclusions |
|---|---|---:|---|---|---:|
| Homo | `homo/default` | 0 | unset | unset | 10 |
| Hybrid P2P | `hybrid/default` | 0 | 2 | 0 | 10 |
| Hybrid NET | `hybrid/forced-net` | 0 | 2 | 1 | 10 |
| UniRunner P2P | `unirunner/default` | 1 | 2 | 0 | 7 |
| UniRunner NET | `unirunner/forced-net` | 1 | 2 | 1 | 7 |

Each of the nine platforms plans 44 cases. Sweeps double the FP32 payload
from 128 MiB through 1 GiB. Each size uses five warmups, 20 timed calls and
data verification. Rooted collectives use rank zero. The optional
`FLAGCX_CI_HETERO_SENDRECV_MAX_BYTES` sets the UniRunner SendRecv upper
bound between 128 MiB and 1 GiB. The plan records the chosen sizes.

KunlunXin runs nine Homo operations. XCCL Gather is UNSUPPORTED in Homo.
Both Hybrid and UniRunner are BLOCKED
because the four-rank cross-cluster paths require cudaLaunchHostFunc on
the current XRE build. Each blocked operation gets a result without an MPI
launch. MetaX temporarily skips Homo AllReduce and ReduceScatter pending
FP32 SUM verification fixes.

Ascend temporarily skips Hybrid AllReduce, ReduceScatter and Reduce because
the heterogeneous runner and Torch suites report C2C refresh deviceMemset
failures. Restore each operation after four ranks in two groups pass FP32
SUM verification through HybridRunner at every baseline size on the CI image.
Each platform's mode and operation exclusions apply to both transports.
Ascend therefore requires seven Hybrid and seven UniRunner operations per
transport, plus ten Homo operations.

Enflame runs eight Homo operations on S60. They are AllReduce,
ReduceScatter, Reduce, AllGather, AlltoAll, AlltoAllv, Broadcast and
SendRecv. Gather and Scatter are TEMP_SKIP until each passes four-rank
FP32 verification at all baseline sizes. Hybrid and UniRunner are BLOCKED
for this rollout. Hybrid needs a check of the reported initialization hang.
UniRunner needs independent four-rank validation. RDMA availability is
logged for diagnostics. Neither deferred mode launches MPI, including
initialization or small-message probes. The job requires all eight Homo
results and 36 explicit exception records. Coverage remains PARTIAL.

| Group | Planned | Required | BLOCKED | TEMP_SKIP | UNSUPPORTED |
|---|---:|---:|---:|---:|---:|
| Homo | 90 | 85 | 0 | 4 | 1 |
| Hybrid P2P | 90 | 67 | 20 | 3 | 0 |
| Hybrid NET | 90 | 67 | 20 | 3 | 0 |
| UniRunner P2P | 63 | 49 | 14 | 0 | 0 |
| UniRunner NET | 63 | 49 | 14 | 0 | 0 |
| Total | 396 | 317 | 68 | 10 | 1 |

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
Regular perf requires `FLAGCX_CI_EXPECT_API_RUNNER` and
`FLAGCX_CI_EXPECT_ASYNC_POLICY`. Both split runners also require
`FLAGCX_CI_EXPECT_PEER_TRANSPORT` set to `P2P` or `NET` according to
the group. Any other `FLAGCX_CI_EXPECT_*` key fails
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

Plan version 8 binds the plan ID to its timeout policy, entry point
(`direct`, `docker` or standalone `modes`) and container attempt. Regenerate
older plans in a fresh log directory. Standalone mode tests cannot supply
the Actions workload outcome. Samples and PASS records reject old dispatch
probe fields, including `actual`. Coverage counts must be nonnegative
integers, with absent zero counters allowed.

Each sample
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

Only KunlunXin Homo may report the XCCL query itself as unsupported.
These samples record `NOT_SUPPORTED`, query code 9 and a null async error. They still require data and configuration
verification. A successful query reporting an error always fails.

Both NET groups on Ascend additionally require
`FLAGCX_IB_PCI_RELAXED_ORDERING=1` and use the Ascend RDMA failure hook.
NET selects the platform network transport and does not require a specific
network adaptor.

After timing SendRecv, each rank checks channel zero on its ring send and
receive edges. Hybrid checks the two cross-cluster edges (1 → 2 and 3 → 0).
The vendor CCL handles its other two edges. UniRunner checks all four edges.
Each checked send or receive row records the connected proxy's
`peer_transport`. Missing or mismatched connectors fail the benchmark.
Other operations validate configuration, topology and data without tracing
individual transfers.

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
An Enflame runner with a nonempty name and no address mapping reports
`unknown` with source `runner-name-only`. In that case Actions checks the
runner name against the plan. Invalid configured addresses still fail.
The final validator requires the published address and checks it against the plan. It runs after workload
failures only when checkout and HEAD verification both succeeded. Log upload
remains unconditional. Local runs validate the address before creating
the platform directory. If resolution fails, correct the address and retry
with the same log root. An existing plan is never overwritten.

Plan format v8 includes a fresh 128-bit `nonce` on every initialization,
including local runs. The `plan_id` is the SHA-256 digest of the complete
plan excluding `plan_id` itself, serialized as compact JSON with sorted keys.
This binds evidence to the checkout, workflow run and attempt, host,
inventory and time limits. The driver and final validator recompute it.
Older formats require a fresh run. This check detects accidental reuse of
artifacts and provides no authentication against deliberate rewriting.

Evidence format v3 includes an `invocation_id` for each planned operation.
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

The launcher checks attempt logs and rank samples against the in-memory
launch. The final validator also checks the saved command and launch record. A passing case
requires the following evidence.

- A `PASS` record must match the planned key, runner IP and runner
  (both `expected` and `configured_runner`). It requires an integer exit code of zero,
  an empty `reason`, and an absent or boolean-false `recovered` field.
  Passing records must omit `watchdog_scope`, `budget_checked_at` and
  `truncated_rank_reports`, even when the value would be null.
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

The platform and final summaries show passed / required counts and separate
exclusions. The final summary shows each group in a separate column and
marks fully blocked groups as `BLOCKED`.

Only the driver writes operation results. A missing `result.json` fails the
gate as `INCOMPLETE` even if all four rank reports are present. The summary
includes available stage, byte count and report file diagnostics. Raw files
remain intact. The validator does not reconstruct outcomes from partial
rank data or attribute a platform timeout to an individual operation.

The driver records MPI `TIMEOUT` for exit 124 or 137 only with a matching
watchdog signal and expiry marker. A confirmed budget expiry before MPI
starts produces `NOT_RUN`. Standalone benchmark failures, including an
unconfirmed exit 124 or 137, produce `FAIL`. Each of these outcomes blocks
the gate. Mode, workload and container timeouts fail the platform separately.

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
precedence over the map. A dynamic Enflame runner without a mapping uses
its runner name only. The container IP is never presented as the host IP.
Missing rank reports, invalid results, unexpected skips, timeouts and
unstarted operations fail validation.

For local `run_hardware_container.sh <platform> perf` runs without a log
override, the wrapper prints a fresh directory under
`${RUNNER_TEMP:-/tmp}/flagcx-ci-attempts` for each invocation. Explicit
`FLAGCX_CI_LOG_DIR` paths are preserved. The planner rejects an existing
`perf/<platform>` directory to keep previous evidence intact.
For direct and managed Docker workloads, validation requires a matching
`perf/<platform>/workload.json`. The launcher publishes it atomically after
the outer watchdog confirms cleanup and log draining and the wrapper exits.
A running, cancelled or failed workload cannot pass validation, even when
all operations have written PASS. The Docker host receipt and Actions step
outcome are checked separately. For a manual run use the platform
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
The wrapper holds suite readiness through validation and retry reporting.
Both steps use the final MPI attempt's remaining budget. Each rank must
produce one regular XML file. The checker rejects links and special files.
The console and Step Summary report a successful retry only after the MPI
command succeeds, all required rank reports pass validation and their file
permissions are set for upload. Earlier attempts remain available in the logs.
If log draining exhausts the validation budget, the wrapper uses the
remaining cleanup time to publish file permissions. Validation still
times out and the attempt cannot pass.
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
Regular perf allows 180 minutes per workload and 190 minutes per job.
KunlunXin and Enflame run only Homo and retain limits of 130 and 140
minutes respectively. Each group has its own 25-minute budget.
A dedicated supervisor owns the mode driver through plan loading, MPI
execution, validation and summary publication. On Linux,
each mode and invocation supervisor has a separate cleanup guard. Both
processes act as child subreapers. If a supervisor dies, the guard adopts
and terminates surviving local workers, including detached ranks. If the
guard dies, Linux signals the supervisor to cancel its command. Losing
supervision after launch permission stops scheduling with exit 125 even
when the fallback finishes cleanup. If a driver
or launcher dies, its surviving local descendants are adopted and reaped
even when they started their own process groups or sessions. The next mode
requires confirmed cleanup. If supervision is lost after launch permission,
the wrapper attempts to save `cleanup-failed` for diagnostics. The Perf driver
requires a completion message over a private pipe and stops with exit 125 if
that message is missing, even when logs cannot be written.
The unit suite holds a private readiness file across all phases, including
PPU overrides and XML checks. Each wrapper consumes it before authorizing a
launch and restores it after confirmed cleanup. Missing readiness prevents
subsequent phases and Ascend diagnostic replay. Cancellation propagates
as 130 or 143. A command returning 125 or 143 on its own retains the normal
failure policy of its caller. On non-Linux
development hosts, cleanup covers the dedicated workload process group.
Failure diagnostics use the same supervisor, so cancellation and timeout
also stop workers that outlive the diagnostic shell. If the supervisor
pipe closes early, cleanup starts immediately within the configured grace.
A late mode fails the platform even if every operation has already written a
passing result. The platform validator includes `mode-timeouts.log` in its
failure summary. The same rule applies if control pipe setup exhausts the
mode budget before the driver starts. Later variants can still run while the enclosing budgets
allow it. Nested deadlines can only shorten a workload. The remaining job
time covers cleanup and artifact upload.
Image pulls retain their existing three attempts. If cancellation escalates
to KILL, the launcher terminates the GNU timeout process group so that a
Docker client ignoring TERM cannot outlive the watchdog.

Regular perf records `timeout_policy` in seconds in the plan. Both the
launcher and final validator resolve the policy from `timeouts.sh` and
the job environment. The default MPI limit is 15 minutes. The MPI and
workload watchdogs each allow 30 seconds for termination and cleanup.
Overrides use `FLAGCX_CI_PERF_TIMEOUT`, `FLAGCX_CI_PERF_MODE_BUDGET`,
`FLAGCX_CI_WORKLOAD_TIMEOUT`, `FLAGCX_CI_MPI_KILL_AFTER` and
`FLAGCX_CI_TEST_KILL_AFTER`. Equivalent duration units are accepted.
Each MPI expiry marker must match the invocation's timeout log.

When copying `run_with_timeout.sh` into a test workspace, keep
`timeouts.sh` and `timeout_helper.py` in the same directory. The Python
helper owns the timer and the command. GNU timeout bounds shell cleanup waits.

Regular Perf clears `FLAGCX_COMM_ID` before MPI and again at rank startup
to prevent a foreign bootstrap endpoint from overriding the local job.
Host address resolution and plan generation share the workload deadline.
Setup commands use one absolute deadline for the readiness handshake,
execution and reading the response through EOF. An inherited pipe held open
past the deadline causes the launcher to discard the response and stop the
setup process group. Only successful commands publish their captured output.
The shell bounds setup through log creation, FIFO setup, retry directory selection and
command startup by the invocation limit and the earliest inherited deadline.
Mode and command supervisors install signal handlers and establish process
ownership before reporting readiness. The shell bounds this wait and grants
permission over a private pipe. Publishing an isolated attempt, removing FIFO
paths and consuming readiness and launch markers share this startup deadline.
The shell checks it immediately before permission and the supervisor checks
again after receiving permission. Confirmed startup expiry returns 124 without
retry or an MPI expiry marker. Rollback uses the remaining cleanup grace to
restore the previous attempt selection. Unconfirmed rollback
returns 125 and withholds the completion acknowledgement. The command
supervisor samples the wall and monotonic clocks and reports the sample
once the command has started. The timer and evidence
use the same sample. A missing sample after permission leaves launch uncertain
and stops scheduling. Confirmed budget exhaustion before launch
preserves the previous attempt selection. Regular MPI perf records this case
in `budget-exhausted-N.log`. If directory setup times out, the marker
lives at the operation root. A missing post-permission sample stops the platform.

Regular MPI perf uses one attempt directory per operation. The checker
rejects extra attempt directories and retry logs inside the attempt directory.
Loose log files at the operation root do not count as additional attempts.
A successful result or an MPI timeout requires the matching invocation header.

Invocation logs report the effective timeout and identify the limiting
source as `invocation`, `mode`, `suite`, or `workload`. Each attempt saves its
watchdog output separately in `watchdog-attempt-N.log`. The timer owner
checks for a completed command before declaring local expiry. A completed
command retains its exit code even when the wait returns after the deadline.
The supervisor reports the start of cleanup, then the cause and exit status
after reaping. Reaping, supervisor exit, sampler shutdown and log draining
share a single grace period. An external INT or TERM returns 130 or 143 and
prevents retry even when the command handles the signal and exits successfully.
If cancellation arrives during timeout cleanup, the log retains the initial
expiry and command status. After confirmed cleanup the first cancellation
determines the exit status. The wrapper writes
`timeout-expired-N.log` only for exit 124 or 137 with confirmed local
expiry and no observed early completion. A forwarded TERM remains
unconfirmed even if KILL arrives after the deadline. Regular perf reports
such interruptions as failures. Unit jobs
upload attempt, watchdog, suite and stack logs even when tests fail.

During termination, the supervisor sends TERM and CONT to foreground workers
even if their launcher is waiting to run a shell trap. Nested supervisors
manage their own workers within the enclosing cleanup deadline.
On Linux, cancellation sends TERM and CONT to the authorized guard so
that even a stopped guard can forward the request to the timer.
The guard receives monotonic deadlines over a private pipe. If
the timer stops responding, the guard kills it and reaps adopted workers,
including detached ranks, within the original grace period. Marker writes
open their targets inside a bounded process. Missing cleanup confirmation
prevents retry, even if the diagnostic marker could not be written.

The host container launcher, MPI XML checks and failure diagnostics forward
cancellation to their active child. The parent sends TERM and CONT, bounds
the wait, and escalates to KILL with time reserved to reap the child. It
preserves the first cancellation status (130 for INT, 143 for TERM). Failure
diagnostics share the remaining cumulative budgets. Stack sampling uses
the supervisor PID only to discover descendants and excludes nested timeout
helpers. The supervisor reserves part of the kill grace period for reaping
and log draining. The wrapper closes its log writer before waiting
for tee. A log drain failure prevents success and retry while preserving
an existing command failure. A unit suite withholds its readiness marker
through retries and log draining. After cancellation a missing readiness
marker stops later phases even if the cancellation marker could not be
written. The suite keeps this state through supplemental tests and Ascend
crash diagnostics. A cancelled or unconfirmed replay stops subsequent
replays. An ordinary replay failure still allows further diagnostics.
Unit suites also wait for both transcript writers after collecting coverage. Watchdog expiry requires independent confirmation.

A manual invocation may set `FLAGCX_CI_TEST_MAX_ATTEMPTS=2` to retry a test once.
Cancellation and missing/non-executable commands do not retry. Recovered tests
emit a flaky warning and Step Summary entry. Reporting uses the final attempt's
remaining time, including when no XML validation is required. A report timeout
returns 124 without another retry. The `attempts-*` artifacts preserve
invocation logs for seven days, including tests in managed Docker containers.

For manual regular Perf Docker runs with two attempts enabled, the host creates
`<platform>-perf-attempts/attempt-1/` and, only on retry, `attempt-2/` under
the log root. Each container sees its own directory at `/ci-logs`. Each
directory holds one container watchdog log (`attempt-1.log`), the workload
logs and an independent `perf/<platform>/plan.json`. Both attempts share the
original workload deadline. Before retrying, the host removes the first
container or confirms its absence. A retry also requires a matching
workload receipt confirming cleanup and the observed exit code. An intact
`workload.pending` token with no plan proves that the container never
entered the workload. The container consumes this token before starting
the workload. A `cleanup-failed` marker always vetoes retry. Uncertain
container state or missing handoff evidence prevents a retry.
Keep `FLAGCX_CI_LOG_DIR` set to the original root
when running `check_perf_results.py`. The validator reads `last-attempt` in
`<platform>-perf-attempts/` and checks only that attempt. Missing or conflicting
markers and incomplete final results fail validation. An outer workload
or container timeout, unconfirmed cleanup or an unsuccessful `perf_run`
step fails the platform and suppresses coverage even after all operations pass.
Initial container removal uses the remaining workload budget. Final cleanup
and log handoff share a single kill grace period. On cancellation the host
allows up to half this period for the child wrapper and reserves the rest
for container removal and log handoff. For regular Perf the host spends at most
half the remaining grace appending the summary, leaving time to record the
host outcome even if the summary is blocked. A failed pre-retry cleanup
cannot restart that grace period. Use a fresh log root for
each new invocation. Retry preparation uses a private directory until the
attempt logs are ready. Single-attempt runs retain their usual directory layout.

For regular Perf managed by the host Docker launcher, keep
`<platform>-perf-host` in the original log root when copying results.
The launcher reserves it before starting a container and atomically records the
final status after cleanup, log handoff and summary publication. The validator
requires success for the selected attempt and the host run identifier bound
into its plan, even when no Actions step outcome is available. Missing, pending
or failed host results suppress coverage. Direct job-container workloads retain
their own validation path. Ascend's optional post-run RDMA inventory can use
only the time left after container removal and log handoff.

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
