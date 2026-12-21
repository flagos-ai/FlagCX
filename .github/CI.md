# FlagCX CI

The hardware CI matrix enables nine platforms: CUDA, Hygon, Iluvatar,
MetaX, KunlunXin, Mthreads, PPU, Ascend, and Enflame. PR and push runs select
platforms from changed paths and labels; scheduled runs select all enabled
platforms. The selected level controls whether unit, performance, and Torch API
jobs run alongside common checks. See `configs/platforms.yml` for the active
registry.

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

PRs and manual dispatch default to L1 so daytime runs execute unit suites only;
pushes default to L2 and include performance and Torch API tests because both
stay short. Add a
`level:L0` through `level:L3` label to choose a PR level;
when several level labels are present, the highest level wins. Manual dispatch
accepts the same level input. The nightly schedule runs L3 on all enabled
platforms. Manual dispatch without a level uses L1.
Performance and Torch API tests run at L2 in any window and at L3 only in the
night window, so a daytime L3 PR request plans them but skips execution.

| Level | Workloads | Typical use |
| --- | --- | --- |
| L0 | Common checks and CI plan only | Workflow/configuration-only validation |
| L1 | Selected platforms' unit suites | Fast PR feedback |
| L2 | Unit, performance, and Torch API tests on selected platforms | Push and opt-in PR/manual coverage |
| L3 | Same test groups as L2 on all enabled platforms | Explicit PR/manual run and nightly coverage |

The prepare job writes the selected platforms, level, configured suites,
`ignore_test` entries, routing reasons, and blocked-work policy to the GitHub
Summary and archives the machine-readable plan. The plan also records the
execution window and scheduling contract for each workload: resource class,
GPU count, allowed window, long-running threshold, historical timeout policy,
grace period, and hard timeout. An unmapped changed path selects
the full platform matrix. If a workload is unavailable, it should be recorded
as blocked while other runnable jobs continue; an unknown path or a partial
plan does not stop test execution. Actual selected test failures still fail
`ci-complete`.

## GPU Scheduling Plan

The platform matrix routes CI work by platform and test suite; it does not yet
provide a shared GPU scheduler across repositories. The current workflow cannot
preempt a running job. GPU scheduling should therefore be introduced as queue
admission, with jobs starting only when their complete GPU requirement is
available.

The first enforceable stage is active: PRs and pushes default to L1, which runs
unit suites only, while the scheduled nightly run selects L3 across all enabled
platforms. Performance and Torch API jobs start at L2 in any window or at L3
only in the night window; a daytime L3 request plans them but the workflow
skips those jobs, so the gate treats the daytime L3 skips as intentional and
not failures.
The rollout should proceed in these stages:

1. Inventory tests across repositories and record repository, suite, required
   GPU count, test type, and start/end time. Keep unit tests separate from
   end-to-end tests, and identify end-to-end tests expected to run longer than
   one hour.
2. During daytime hours, admit unit-test jobs only. The current PR/dispatch
   default is L1; pushes also run the short performance and Torch API tests. A
   future shared dispatcher should use a single-GPU queue where
   applicable and dispatch a job when a GPU is free. Jobs from all repositories
   must use the same resource pool and admission rules.
3. During the configured night window, admit long-running multi-GPU end-to-end
   jobs. A job starts only when all requested GPUs are available together; do
   not occupy a partial allocation while waiting. Give aged multi-GPU jobs
   priority over newly submitted single-GPU work so they cannot starve.
4. Track runtime and queue-wait metrics by test. Use historical high-percentile
   runtime plus a grace period for the soft timeout, and a separately configured
   hard timeout for termination. The resolver publishes this contract in the
   plan artifact; the dispatcher should enforce it when it owns the runner.
   Do not use the average runtime as the kill threshold. Preserve logs and
   report timeout as a test failure.
5. Review queue wait, GPU utilization, timeout frequency, and nightly backlog
   before expanding the policy to shorter integration or performance tests.

The initial policy does not interrupt running tests. If the night window ends
before a multi-GPU job can start or finish, keep it queued for the next window
and report the backlog; do not silently spill long jobs into daytime unit-test
capacity. Until a shared dispatcher and runner resource reporting are in place,
the day/night policy is a rollout target rather than behavior enforced by this
workflow.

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

CI runs each build and test once by default. Individual commands are bounded
by phase limits in `.github/scripts/ci/timeouts.sh`, and their timeout is capped
by the remaining suite, mode, and workload budgets. The default single MPI
invocation limit is eight minutes across platforms, or fifteen minutes with C++
coverage. Perf workloads use a fifteen-minute MPI limit.

Unit-test suites have a 20-minute aggregate test budget (30 with coverage).
Runner stages allow ten minutes (fifteen with coverage), perf modes allow
25 minutes, and Torch modes and coverage collection allow 20 minutes each.
The complete workload budget is 45 minutes for ordinary unit tests and
60 minutes for coverage, perf and Torch. Unit jobs allow 50 minutes (65 with
coverage); perf and Torch jobs, including MUSA Torch, allow 65 minutes. The
workload deadline leaves time for cleanup and artifacts, and inherited deadlines
cannot be extended by nested wrappers.
Image pulls retain their existing three attempts.

Invocation logs report the effective timeout and its limiting source:
`invocation`, `mode`, `suite`, or `workload`. Each attempt saves the local GNU
watchdog output in `watchdog-attempt-N.log`; a child returning 124 or 137 does
not by itself mean the enclosing watchdog expired. Unit jobs upload the existing
attempt, watchdog, suite, and stack logs even when tests fail.

A manual invocation may set `FLAGCX_CI_TEST_MAX_ATTEMPTS=2` to retry a test once.
Cancellation and missing/non-executable commands do not retry. Recovered tests
emit a flaky warning and Step Summary entry. The `attempts-*` artifacts preserve
invocation logs for seven days, including tests in managed Docker containers.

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
