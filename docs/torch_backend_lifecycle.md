# Torch backend lifecycle

All vendor Torch and FlagOS integrations use one lifecycle. Torch owns the
communication streams. Within each single-device PG, the world communicator
uses the device index as its cache key. A dedicated P2P communicator uses the
ordered pair of PG ranks. Each key caches a Torch pool stream and its input-ready
event. Pool streams can be reused across keys. FlagCX uses streamCopy/streamFree
for the native-handle wrapper only. It never creates or
destroys the underlying stream and never substitutes the caller/default stream
when a pool or native export API is unavailable.

Ordinary synchronous collectives use the caller's current Torch stream C when
its handle can be passed to the native CCL. If Torch exports zero for the
default stream and the plugin disallows passing zero to that CCL, the operation
uses the communicator's cached Torch pool stream S. Torch events order both sides.

```text
caller C   produce input -> record R                    wait E -> consume output
                               |                           ^
pool S                         v                           |
                            wait R -> collective -> record E
```

In this fallback the backend queues the wait on C before returning from an
ordinary synchronous call. For a synchronous group, the manager waits on the
aggregate Work after group closure and deferred copies. A synchronous barrier
waits for device completion.
The c10d graph-input registration context also receives the Work used by
`wait_tensor`. Asynchronous collectives and P2P use the corresponding pool
stream and leave consumer ordering to Work or Future.

For multi-storage results, `wait_tensor` consumes the registrations for the
selected storage.
While the event is pending, other results can still order their own streams.
A direct wait also leaves the remaining registrations in place until the
caller drains the completed shelf or a subsequent wait observes completion.
Standalone functional `isend` registers the same Work on the send buffer and
the returned placeholder even outside the graph-input context. Waiting on
either tensor preserves the other registration while the send is pending.
Once a wait observes success or the caller drains the completed shelf, the
backend removes any remaining registration for that Work, even if neither
submission nor wait used the graph-input context. Shutdown also retires
terminal registrations for unconsumed functional and graph-input results
by Work identity. For a batched send,
[wait on the returned placeholder](#waiting-for-p2p).

When a group is abandoned before results are published, the owner removes
the abandoned children by Work identity. Other Works on the same storage
and previously published results keep their normal wait semantics.

FP8 tensors use byte transport for data movement. FlagCX rejects FP8
reductions before submission to prevent integer arithmetic on encoded values.

The backend validates buffer sizes, device, dtype and split sizes before
submitting a collective. Writable views must have provably disjoint elements.
For output lists the check also covers overlap between entries. The backend
folds adjacent inner dimensions into contiguous runs before comparing their
spacing. This supports transposes, interleaved columns and disjoint slices
such as `list(backing.chunk(2, dim=1))` for a (2, 4, 4) buffer. Unusual layouts
may be rejected if the stride and span checks cannot prove disjointness.

The backend allocates staging buffers before packing. It packs strided inputs
on the selected stream and copies staged results back to the submitted views
after native group closure, before recording the completion event. P2P requires
contiguous buffers with no pending conjugate or negative view transformations.

Producer events order the caller stream before communication. Completion fences
cover group submission and all post-copies. The backend records device Future events on
the submission stream at that boundary, including for empty aggregate results.
For [heterogeneous P2P](#waiting-for-p2p), the Work waits for
device completion before returning this Future to its caller.

Work and the in-flight tracker share execution state. A result Future can
complete before the device finishes. Errors and deadlines terminate the logical operation but
do not prove that device accesses have stopped. Uncertain owners remain retained
for explicit cleanup/retry.

Work and the tracker share a TensorShelf that pins each submitted Storage even
when the caller rebinds its Tensor. Deferred P2P operations retain the original
view pointer and count. Ordinary nonblocking waits insert a consumer-stream
dependency. A live or dropped Work remains
tracked. Completed shelves are transferred to a caller-thread release queue.
P2P registers the actual use stream with the allocator and retains deferred
submission tensors through device completion. Future WeakStorage
entries perform event/allocator bookkeeping and do not replace strong references.

Torch-FL/vendor Tensor reference behavior and allocator registration are assumed
correct. No runtime source changes are made. Pool/native/event interfaces still
must be real, supported APIs. Hardware conformance and capture support are
reported separately from CPU/mock tests.

## Object ownership and operation boundaries

```text
Torch pool -> original c10::Stream S (Torch lifetime)
                  |
             StreamSlot -----> DeviceContext -> SDK handle
                  |                (shared leases)
                  +-> streamCopy wrapper -> streamFree only
                  ^
Work -------- ExecutionState -------- in-flight tracker
 |            |   |     |
outputs       E   shelf result Future (0=success, 1=timeout, 2=error)
 |                |
 +-> Tensor       +-> strong input/output/temporary Tensors

result Future F -> TensorList value + WeakStorage + Torch Future events FE
```

Work and the tracker share an ExecutionState that owns its completion event E
directly. The stream slot outlives E, even if Work outlives the PG.
ExecutionState has three independent properties: whether submission has a
recorded fence, the sticky logical result, and whether resource completion is
known. Timeout/error never authorize resource release. The result Future F is
usually published on the host after submission and may already be completed while the
device is still running. `getFutureResult()` carries the separate execution
result on Torch versions exposing that Work API.

The logical result, exception and device-complete/uncertain flags are committed
under one state mutex. `finish()` returns whether its terminal transition won;
a losing timeout/error does not change safety flags. Readers use one snapshot.
Each execution state creates its status Future during construction. Work and
the PG watchdog share it. A PG starts one watchdog on first tracked submission.
Subscribing to pending Work only returns its existing Future. The winning
poller, normally the watchdog, publishes the terminal status outside the state
and watchdog locks. Registered callbacks run on the publishing thread. Keep
watchdog callbacks short: a blocking wait on a pending Future whose progress
requires this watchdog can deadlock. Chain a continuation or wait on an
application thread.

Python shutdown releases the GIL. An ordinary caller waits for the native
drain. On its own watchdog (including destruction of the last backend owner in
a callback), shutdown transfers the thread and resources to a close owner and
returns after requesting close. A helper joins that watchdog after its callback
returns, then drains native resources. Shelves completed on this helper transfer
to a process-wide caller queue. The next PG entry, application-thread shutdown
or explicit cleanup retry releases those Tensors. An external shutdown shares
the same drain.
Failures retain the close owner for retry.
A winning uncertain transition closes PG admission before publishing the
status Future. Native error queries try the core mutex without blocking.
Device event and deadline checks continue while another PG holds it.
When the owner shuts down a healthy open collective batch, it finishes the
group and deferred copies, records the fence and publishes the child Futures
before draining the backend. Shutdown discards queued pair and
world P2P operations that have not reached native submission.
If a Tensor deleter reenters shutdown during that handoff, the outer caller
finishes transferring ownership before anyone drains the watchdog queues.
Each watchdog scan covers the batches present at its start. Batches appended
during polling trigger another scan so earlier deadlines get checked again.
During shutdown the watchdog polls every accepted Work to a terminal outcome.
A timeout leaves its communicator, stream wrapper and tensors owned by cleanup.
If watchdog creation or device setup fails after the completion event was
recorded, shutdown checks that event and all available communicator health
queries before releasing the batch. A later successful drain preserves the
original Work error. If recording the event failed, cleanup retains the
batch because it cannot verify completion.

```text
caller C: produce -> record(R)
                             \-> S wait(R)
S: pre-copy -> native operation(s) -> actual GroupEnd -> post-copy -> record(E)
                                                                     |
                                            guard(original S): publish F/FE

Work.wait/synchronize: consumer D waits(E) -> host may return
Future.wait/then:      Torch waits(FE) and registers storage on consumer stream
isCompleted:          event/error/deadline checks, never F.completed()
tracker:              poll state -> transfer completed shelf to caller queue
blocking caller wait: release this shelf after confirmed success
caller PG entry:      drain remaining completed shelves
```

The batch registers input, output and temporary DataPtrs on the selected Torch
stream before use. Packing and unpacking on that stream reuse the registrations
of the original tensors and flat buffers. Future consumers register their own
streams separately. A post-copy belonging to a native collective group
is deferred until GroupEnd succeeds. Its tensors remain on the shared shelf.
Heterogeneous DAG/C2C collectives, which reject native collective grouping,
use the same logical batch with individual submits and one final fence.
Grouped P2P captures the original address, count, peer and stream for each
operation. The shelf retains the corresponding storage. No native group opens
until `endCoalescing()`. Validation failure or cancellation during collection
fails the children and releases the shelf without a native close or fence.
A world batch submits in caller order within one native group. Pair P2P keeps
communicator initialization local to its participants. A batch spanning several pairs
submits each peer group on its own cached stream. After all groups close, the
first peer's stream waits on the other participating streams before recording
the aggregate Work and Future events. GroupEnd returning InProgress
must resolve before a completion fence or result Future is published.

If a later peer fails to initialize or the Core lock times out before its
GroupStart, shutdown joins only the streams of successfully closed groups.
It records a cleanup fence and verifies completion before releasing their
shelf. It never replays GroupEnd or submits the remaining peers. Work keeps
its original error or timeout.

The plugin uses `flagcxGroupEnd` and `flagcxCommGetAsyncError`. A device
group consumes its boundary even when submission is pending. The plugin polls
the communicator until the SDK confirms submission. A cancelled heterogeneous
launch returns a terminal error even if the proxy has seen no work. Once
submission succeeds, the watchdog can rely on events and deadlines for a
transport that lacks error queries. It keeps polling hybrid communicators
for errors reported by other transports.

The plugin and core share the internal group routing rules. A nested close
leaves an outer group open and cannot authorize a completion event.

The plugin reads the result, the thread's open-group state and the internal
`groupDetached` flag together on every outer Host close. Submission passes
the remaining Work budget to Core. Shutdown and `retry_pending_cleanup()`
give a pending close one bounded attempt on its original thread.

| Native outcome | How the plugin proceeds |
| --- | --- |
| Open group with a pending transfer or copy | Keep the owner, streams and shelf. Retry on the submitting thread. |
| Detached failed transport | Never repeat the close. Quarantine the failed owner's resources until process exit. Other PGs can submit again. |
| Confirmed close after a previous failure | Verify a cleanup fence and available health checks before releasing a fully submitted batch. Preserve the original Work error. |

HostRunner tracks accepted receive reservations and the original copy
streams. A retry drains pending copies before checking whether a failed
transport can detach. After transport success it resumes the ordered receive
queue without posting the messages or enqueuing accepted copies again.
A pending DMA can therefore keep a failed group open. The same native error
can also accompany an already detached group.

Gloo keeps staging buffers, network registrations and peer tags on each
communicator. A group tracks its participating communicators. Senders and
receivers may batch differently. If a post might have reached the transport
or a managed wait throws, isolation requires an authorized outer close and
safe copy state. Core keeps uncertain staging alive and reports detachment
through the existing internal wait scope.

## Submission and cleanup across process groups

Bind one device per process. Serialize host submissions on that device across
PGs, keeping each native group on one application thread from `GroupStart`
through `GroupEnd` or rollback. Participating ranks must agree on operation
order. The per-PG submission lock protects one PG. The core lock serializes
individual calls and can be released between calls in an open group. HCCL
keeps grouping state local to the submitting thread. The watchdog checks
completion without submitting communication groups. Device execution can
overlap where the native runtime and stream dependencies permit it.

Close any external FlagCX group on the calling thread with `flagcxGroupEnd`
before submitting a Torch collective, barrier or P2P operation. The plugin
rejects these operations before submission and leaves the external group
open. It checks again before submitting a deferred P2P batch. Collectives
can join the current PG's own native group because
the PG defers output copies and completion events until after `GroupEnd`.
Opening an external group inside a PG-owned native group is unsupported.
The Core reports whether a group is open, but the plugin cannot identify
an extra nesting level.

Each member advances its own Store counter before exchanging a communicator
ID. The PG Store prefix, world size or sorted peer pair, and generation identify
the ID and its shutdown decisions. Only the local root generates the ID. An
early peer waits for that generation even when `FLAGCX_COMM_ID` is fixed.
Pair initialization involves only the two peers. Single-rank communicators
and direct native API calls skip this Store protocol.

All peers must use the same plugin protocol and a Store with atomic `add`
and `compareSet`. Within a given scope, initialize communicators in the same
order. A failed initialization closes the PG to further submissions and any
partial handle remains with shutdown. If any member might have missed the
exchange, create the replacement PG with a fresh Store prefix so unmatched
counters or old IDs cannot be reused.

Before native finalization, ranks exchange readiness on the Bootstrap ring.
A rank that completes the exchange can propose commit. A rank whose budget
expires during the exchange proposes cancellation, even if its outgoing
message was only partially sent. Both proposals use the same Store key for
the communicator generation, phase and round. The first decision wins.

- After cancellation, drain any remaining frames of that round on retry and
  start a new vote. No rank may run native finalization for the cancelled round.
- After commit, keep advancing until the device calls that peers may depend
  on have been issued, even past the local deadline. Polling that can safely
  pause still respects the deadline. A completed owner is never finalized twice.
- If a Store reply is lost, retry the same key immediately. If the outcome
  remains unknown, retain the owner and retry with the same Store and peers.

The plugin releases the process-wide Core lock between ring polls and during
Store arbitration. Native destruction still runs under that lock. Store calls
have their own timeout. The PG deadline cannot interrupt a blocking SDK call,
and loss of a peer after commit can still stall other PGs. Coordinate shutdown
across participating ranks and keep the Store available through cleanup.

Inside a device coalescing region, ordinary synchronous collectives return
no child Work to the Python wrapper. The manager waits on the aggregate at
the end of a synchronous region. Asynchronous calls and c10d graph-input
registration still receive a child Work.

The owner can wait on a collective child Work before leaving the region.
This commits the operations accepted so far, including post-copies, and
resumes batching. A stream change also closes the previous prefix. If the
remaining region is empty its final Work represents the last submitted prefix.

Native group closure and rollback of an open collective select the PG's
bound device. If rollback cannot select that device, the PG rejects new
submissions and saves the open group for shutdown or a cleanup retry on its
original thread. Once
the SDK consumes the group boundary, retries poll any pending submission
without repeating `GroupEnd`. If the owner thread exits before closing the
group, the remaining resources cannot be safely reclaimed by another thread.

If only local packing was attempted, a fence on the packing stream protects
the buffers through the last queued copy, including when a copy throws.
If a later child fails validation, allocation or packing before entering the
native collective, the owner closes the accepted prefix and skips deferred
result copies. After a successful close it records a rollback event on the
original submission stream.
The child Works report failure and the PG rejects new submissions. Shutdown or
a cleanup retry can reclaim the retained inputs once the event is ready and
the available communicator health checks pass. A partial native submission,
failed group close or failed event record leaves the affected resources
retained when completion cannot be verified.

Ordinary `Work.wait()` orders the consumer stream without waiting on the host.
A positive wait timeout, a barrier, a heterogeneous P2P operation or
`FLAGCX_BLOCKING_WAIT=1` enables host polling in `Work.wait()`.
The option is sampled when the Work is created. Setting it to 1 also enables
host polling in `get_future()` for every Work. A barrier or an explicit
`wait(timeout)` alone does not enable this behavior in `get_future()`.
Ordinary synchronous collectives returning no Work do not call `Work.wait()`.
They preserve ordering on the caller stream by submitting there directly or
by inserting a wait for the pool stream's completion event. In a synchronous
coalescing region the manager calls `wait()` on the aggregate, so the option
applies there. Each collective uses the operation timeout passed by c10d,
falling back to the PG timeout when unset. Operations sharing a batch use
the earliest absolute deadline in that batch.
If earlier parts of the group were submitted separately, an ordinary wait
checks pending predecessors once in submission order before inserting a
consumer-stream wait. A blocking wait repeats these checks until completion
or timeout.
The caller's wait budget limits polling without shortening a predecessor's
deadline. A failed predecessor propagates its error to the waiting Work.
Exceptions remain available through `Work.exception()`/`wait()`.
An already published output Future is not completed a second time on failure.

Explicit shutdown and final backend release use the same drain procedure.
Shutdown stops new submissions and joins the watchdog before destroying
communicators in a consistent rank order.
A grouped child holds a weak reference so it can request early submission.
When the last strong backend reference goes away, `release_resources()` runs
if weak references remain. Otherwise the destructor starts cleanup directly.
A completed child can still use `wait()`, `result()` and `getFuture()` after
the PG closes. Its stream wrapper and device context live through their last
leases. Cleanup failures preserve owners for caller-thread
`flagcx.retry_pending_cleanup()`. Known device completion still publishes Work
status if communicator destruction needs another attempt. If even registering
a cleanup retry fails, the backend retains the remaining resources until
process exit.

## Waiting for P2P

For heterogeneous P2P using the world communicator, a default-stream host
read can stall communication progress. Both `wait()` and `get_future()` wait
on the host for device completion, even with `FLAGCX_BLOCKING_WAIT=0`.
This applies to standalone sends and receives, batch aggregates and their
children. Homogeneous pair communication retains the ordinary wait policy.

Submit all matching operations before calling either method. For example,
if both peers call `isend(...).get_future()` before posting their receives,
each can block waiting for the other peer to post its receive.

The aggregate Future contains an empty TensorList. Each child Future carries
its submitted views. The backend prepares these Futures when the group closes.
A late `get_future()` reuses the original events, so no later receive on a
reused pool stream can extend the wait.

When host polling is enabled, `get_future()` releases the Python GIL while
polling and raises any execution error or timeout directly. It leaves the
shelf and graph registrations for the normal Work lifecycle. The separate
execution status Future remains available through `get_future_result()`.

With `torch.distributed.batch_isend_irecv`, wait on the aggregate Work
returned by the FlagCX wrapper before reusing the buffers on the current
stream. This wait unregisters the batch's own children from the caller's
c10d work registry. Other batches on the same storage keep their registrations.

With `torch.ops._c10d_functional.batch_p2p_ops` (Torch 2.12–2.15), each
returned tensor carries the aggregate Work. The send result is an empty
placeholder. Before overwriting the send buffer, wait on the placeholder
using the stream that will perform the write. Wait on the receive result
using the stream that will read it. If several streams need the same result,
order them after the first wait. Repeating `wait_tensor` on the same storage
does not replay a consumed registration.

```python
ops = torch.ops._c10d_functional
sent, received = ops.batch_p2p_ops(
    ["isend", "irecv"], [peer, peer], [0, 0], [source, dest], group_name
)
ops.wait_tensor(sent)
source.zero_()
ops.wait_tensor(received)
consume(received)
```

Grouped sends and receives always return child Works sharing the batch fence.
Direct functional `isend` and `irecv` register those children even outside
`allow_inflight_collective_as_graph_input_ctx()`. For `batch_p2p_ops`,
Torch 2.12 through 2.14.1 register both children and the aggregate. Torch
2.15 registers only the aggregate on the returned tensors when coalescing.
Calling `wait_tensor(source)` can therefore return immediately on 2.15.
The TensorShelf keeps storage alive but cannot prevent an in-place write.

Inside the graph-input context, c10d also registers a child Work for each
grouped P2P operation on its input or destination. Each child retains its
submitted view and shares the aggregate completion state. Wait on children
only after `endCoalescing()` so all matching operations can join the batch.
While completion is pending, waiting on one result leaves the other storage
registrations available to order their own consumer streams.

Two limitations apply to direct functional calls in the upstream dispatcher.

- In Torch 2.12–2.15, validate operation names before dispatch. An exception
  between backend calls can leave the logical region open even though no
  native group has opened. The dispatcher needs exception-safe rollback.
- In Torch 2.15, keep CPU and device operations in separate batches. A mixed
  batch starting on the device can associate a CPU receive with the device
  aggregate, which cannot establish completion of the CPU receive.

## Runtime adapter and compatibility

The common runtime uses DeviceGuard's pool, current-stream, event and allocator
interfaces. Native export uses `getStreamNativeHandle` when provided. Older
Torch ABIs use the following existing public bridge, under the exact saved
stream's guard:

| Build | Device type | Older-ABI native export |
|---|---|---|
| FlagOS, any of the 13 adaptors | PrivateUse1/flagos | `GetCurrentStreamForDevice` from flagos.h |
| NVIDIA, Iluvatar, Kunlunxin, PPU vendor | CUDA | current CUDA stream's native handle |
| Ascend vendor | PrivateUse1/npu | current NPU stream with `stream(true)` |
| Cambricon vendor | PrivateUse1/mlu | current MLU stream's native handle |
| MUSA vendor | PrivateUse1/musa | current MUSA stream's native handle |
| DU, AMD vendor | CUDA-compatible HIP | version-appropriate current HIP stream |
| TSM vendor | PrivateUse1/txda | current TXDA stream's native handle |
| Enflame vendor | PrivateUse1/gcu | current GCU stream's native handle |
| MetaX vendor | CUDA | MACA cu-bridge `c10::cuda::getCurrentCUDAStream` |
| Sunrise vendor | PrivateUse1/ptpu | installed PTPUStream wrapper with a typed TANG handle accessor |

These two vendor builds check the installed header capabilities. An older ABI
needs a native bridge to compile. When the generic method exists but the provider
does not implement it, the plugin tries the bridge. Run
`torch_runtime_preflight.py --adaptor sunrise --devices 2 --extension` (or
`--adaptor metax`) and the four-rank lifecycle driver on each deployed wheel. No raw pointer is fabricated from a pool
StreamId. When acquiring a pool stream, the plugin rejects a device mismatch,
a zero ID, the runtime's default stream even with a nonzero ID, and a null
native handle. A non-default caller stream must also export a nonzero handle
for direct submission.

| Synchronous caller stream | Selection |
|---|---|
| Any supported build, valid nonzero handle | Wrap the caller stream |
| Default stream, zero handle, NVIDIA, Iluvatar, AMD or DU vendor | Wrap the caller stream with its native zero encoding |
| Default stream, zero handle, other vendors or any FlagOS build | Use the cached Torch pool stream with both event dependencies |
| Side stream, zero handle | Reject the invalid export |

The probe compares the current stream with the device guard's default stream.
The default stream can have a nonzero ID. A guard reporting PyTorch's standard
unsupported-operation error falls back to the legacy zero-ID convention.
Other query errors propagate. The vendor rules for passing a zero native
handle apply independently. Device CI checks synchronous communication on
default and side streams. Before enabling direct zero-handle submission for another vendor,
verify the native CCL with a two-rank test on the target runtime. Wrap the
measured handle with `streamCopy`, all-reduce the rank values 1 and 2, synchronize
the wrapped stream, and check that both ranks read 3. Free the wrapper with
`streamFree`. Record the Torch, runtime and CCL versions alongside the result.
A successful test with a nonzero default validates only that encoding.

Ascend vendor software queues are flushed at producer and completion event
boundaries, between Torch copies and native submission, and after inserting
a wait on the consumer stream. The last flush submits the wait to CANN
before a native consumer can bypass the Torch queue. It can add host latency
while the queue drains. It does not synchronize the device.

FlagOS builds link flagos.h/libflagos and do not import/link a vendor Torch
package. Vendor headers and version compatibility are confined to the runtime
adapter. Native FlagCX adaptor selection remains independent of the Torch
integration selection (`FLAGCX_TORCH_BACKEND=vendor|flagos`).

Asynchronous native error queries returning NotSupported produce a warning and
leave event/deadline monitoring active. They do not provide full native error
diagnostics. This capability must be recorded for each deployed CCL. This
refactor does not add CUDA Graph/capture support; capture and performance
measurements remain separate acceptance work.

## Validation and reproducible entry points

From the repository root:

```bash
FLAGCX_TORCH_BACKEND=vendor python3 -m unittest discover -s plugin/torch/tests -p 'test_*.py' -v
PYTHONPATH=test/script:src:plugin/torch python3 -m unittest \
  test_torch_lifecycle test_torch_api_test test_ci_routing.CiWorkflowWiringTest -v
```

`test_lifecycle_cpp.py` compiles the actual backend against libtorch and runs it
with controlled CUDA and PrivateUse1 DeviceGuards. The Torch plugin requires
PyTorch 2.9 or later. Both the build and package import check the installed
Torch release before using the extension. Install the matching vendor Torch
wheel separately. Passing the minimum version check alone does not establish
binary compatibility with a prebuilt extension.
The ten-version CPU host contract matrix is temporarily disabled in CI.
The local commands above remain available.
The hardware workflow runs one job per selected platform using the same
prebuilt `ci_image` as the main branch. Each job runs the four-rank homogeneous
API example, then the four-rank heterogeneous example where enabled, before
starting the four-rank lifecycle suites. The release catalog does not select
the CI images or trigger runtime dependency installation. Request its
validated rows explicitly with
`ruby .github/scripts/ci/load_platform_config.rb cuda --torch-matrix`.
Hardware coverage includes the source checks and excludes the simulated
DeviceGuard fixture.
For local FlagOS fixture coverage (MetaX and Enflame), run the same discovery
command with `FLAGCX_TORCH_BACKEND=flagos`. The MetaX, Sunrise, Kunlunxin and
MUSA vendor fixtures and both FlagOS fixtures compile the production runtime adapter
against test SDK headers. Device CI is required to qualify actual SDKs and
wheel ABIs.
The fixture has no device/network; fake tensor allocation/copy only checks
ownership, ordering and callback behavior. Native stream create/destroy abort
the test. It covers cached wrappers, caller restoration, dropped Work, shelf
destruction on the caller, post-copy/group order, empty barrier Future, real
execution state, concurrent queries, late Work, InProgress, partial failure,
blocking wait, timeout, errors, destroy/free failure and cleanup retries. It
also forces stale pending observations to arrive after successful completion,
checks one-shot callbacks, continued submissions and shutdown, and covers
timeout/error winners and shutdown drain proofs without clearing saved errors.
Grouped tests inject invalid devices, pool placeholders and missing side-stream
handles after an accepted operation. They check retention while its event is
pending and reclamation after verified completion. Other tests retain a child
Work across explicit shutdown, final PG release on the caller or watchdog,
and a failed communicator destroy followed by cleanup retry.

On each actual target image, after building the selected plugin:

```bash
python3 plugin/torch/tests/runtime_contract_probe.py --backend flagos --adaptor ascend
python3 -m torch.distributed.run --standalone --nproc_per_node=4 \
  plugin/torch/tests/distributed_lifecycle.py --backend flagos --adaptor ascend --ddp \
  --submission-mode coordinated
# Repeat with the target adaptor and backend=vendor, then with supported
# heterogeneous configuration. Existing distributed_smoke.py accepts all adaptors.
```

The hardware driver defaults to coordinated submission. All four ranks may
enter the collective even when the core blocks the host before returning. It records
`submission_mode`, `pending_observed` and `delayed_peer_check`; completion before
return is allowed and does not establish coverage of a genuinely pending device
operation. Explicit `--submission-mode delayed-peer` is reserved for a verified
host-asynchronous path and is rejected for forced UniRunner. CI explicitly uses
coordinated mode in both homogeneous and heterogeneous jobs. The driver consumes
outputs via Future.then/wait on a separate stream without Work.wait/device-wide sync first,
churns the allocator after dropping references, and checks batching, P2P, DDP
comm hooks and barrier. CI invokes this driver from Torch API workloads
in homogeneous and supported heterogeneous modes. The reusable Torch API
workflow takes `platforms`, `repository` and `ref`. It sets
`FLAGCX_TORCH_BACKEND=vendor` for hardware jobs. Each hardware image must
provide its platform's vendor runtime.
Skipped modes are logged as unvalidated.

The default PG registers only the device FlagCX backend, so the tested barrier
routes to FlagCX. A separate Gloo group handles every CPU control rendezvous;
barrier device routing is checked with the real public Torch API and backend
config parser for CUDA and renamed PrivateUse1 device names.

The homogeneous Ascend vendor job sets `TASK_QUEUE_ENABLE=1`,
`ASCEND_LAUNCH_BLOCKING=0` and `FLAGCX_BLOCKING_WAIT=0` before importing
Torch. It caches the default stream handle, issues an asynchronous
all-reduce on the PG pool stream,
then calls `aclrtMemcpyAsync` on the cached stream immediately after
`Work.wait()`. It checks the copied data after consumer synchronization.
If `ascend_native_wait.pending_observed` is false, the numerical check
still ran but the pending-operation ordering case remains unverified.

In the Ascend, Iluvatar, PPU and Mthreads hardware jobs, the shared preflight
loads the vendor provider and checks the visible devices and a small computation.
After the build it verifies that the extension reports
`_torch_backend == "vendor"`.
The API example allocates on the accelerator registered by the compiled plugin.
The lifecycle launcher requires four visible devices and respects the
platform exclusions resolved by the Torch API script. It starts a separate
four-rank job for each enabled runner.

- HomoRunner uses the vendor communicator with no cluster split.
- UniRunner sets `FLAGCX_USE_HETERO_COMM=1` with no split. It runs only
  Broadcast, Gather, Scatter, AllToAll and AllToAllv. These collectives issue
  grouped hetero sends and receives directly. The driver calls the device
  Backend to avoid vendor rewrites of Gather into AllGather. It consumes
  each result through a Future on another stream before waiting on the Work.
  It omits reductions, AllGather, standalone P2P, DDP and device barriers.
  Enflame FlagOS also omits Gather because its backend calls AllGather.
- HostRunner sets `FLAGCX_USE_HOST_COMM=1` with a 2+2 split. It checks native
  operation logs, accounts for Gloo's unsupported ReduceScatter and exercises
  asymmetric grouped and standalone Gloo P2P.
- HybridRunner uses a 2+2 split with both overrides off. It runs the full
  heterogeneous suite including DDP and grouped barriers when supported.
  If a platform excludes an operation needed only by the full suite, the
  collective subset still checks AllReduce, AllGather and ReduceScatter.

Each rank checks native initialization logs for HomoRunner and UniRunner.
Only the forced UniRunner initializes a hetero communicator on a single
cluster. The five direct collectives have no per-operation algorithm log.
An unexpected UniRunner algorithm entry fails the check. HostRunner and
HybridRunner use native AllReduce logs for route verification. P2P checks
pair ranks 0 and 1, and ranks 2 and 3.

The coalesced all-reduce check consumes the public API's returned Future
directly. Grouped scatter is covered by the device driver and controlled
Enflame tests: non-root temporaries use the full output shape, post-copies run
after successful group submission, and both Work/Future fences follow them.
Failed GroupEnd performs no post-copy and publishes no completion fence.

### PyTorch release compatibility

The plugin implements the Backend virtuals `allgather_into_tensor_coalesced`
and `reduce_scatter_tensor_coalesced` for all ten releases. PyTorch 2.13 uses
new Python names and dispatches to those two virtuals. Starting in 2.14 the
Backend provides forwarding between the names. The embedded Python regression
uses the public collective wrappers and the installed coalescing manager for
synchronous and asynchronous AG/RS. Native counters check both operations.

In 2.9.0, 2.9.1, 2.10.0 and 2.11.0, the Python manager prepares AllgatherOptions
but omits it from its coalesced AG call. FlagCX receives the default async flag,
submits on the cached pool stream and returns Work. In a synchronous region
the manager waits on Work to order consumption. Starting in 2.12 the manager
passes the options. The same FlagCX virtual handles both cases.

The following table records a local macOS arm64 run with CPython 3.12,
Apple Clang and separately installed release wheels. The SHA in the build log
comes from the wheel itself.
The tag column identifies the checkout used for source comparison. The ten release
wheels each passed all 37 plugin tests. Each wheel built and ran the native
fixture with NVIDIA, Iluvatar, MetaX and Sunrise vendor configurations and
MetaX and Enflame FlagOS configurations.

| PyTorch | Wheel SHA | Local release tag | C++ standard |
|---|---|---|---|
| 2.9.0 | `0fabc3ba44` | `0fabc3ba44` | C++17 |
| 2.9.1 | `5811a8d7da` | `d38164a545` | C++17 |
| 2.10.0 | `449b176841` | `449b176841` | C++17 |
| 2.11.0 | `70d99e998b` | `70d99e998b` | C++17 |
| 2.12.0 | `7661cd9c6b` | `0d62256a2b` | C++20 |
| 2.12.1 | `7269437d65` | `7269437d65` | C++20 |
| 2.13.0 | `cf30153c4c` | `cf30153c4c` | C++20 |
| 2.14.0 | `08187d9e0f` | `2b3ec34829` | C++20 |
| 2.14.1 | `5c48869085` | `5c48869085` | C++20 |
| 2.15.0 | `d0f2af8b66` | `31a77fc9c0` | C++20 |

The controlled device implements allocation, streams, events, registration of
storage and native submission. On wheels that delegate AutogradPrivateUse1
registration to the provider, the test device supplies a fallthrough. Real
vendor and Torch-FL validation still requires device ordering, allocator reuse
and cross-rank progress on the deployed runtime. Each CI version builds with
the ABI, standard and headers of its own wheel.

Collectives, P2P and barriers check the selected device against both the
c10d process group binding and any device already in use by the backend.
A conflicting tensor is rejected before lazy communicator creation.
A barrier uses an explicit `device_ids` entry first, then the c10d binding,
then the backend's device. If none is set, it uses the caller's current device.

Standalone and coalesced Torch barriers use a one-element FP32 SUM all-reduce.
When the selected Torch stream differs from the producer stream, the plugin
orders it after the producer. It allocates, registers and initializes the marker
on the selected stream and flushes vendor software queues before submission.
The shared TensorShelf retains the marker. Aggregate Work and Future fences
follow successful GroupEnd and post-copies.
Barrier Futures return an empty TensorList. A standalone barrier uses its
marker to supply the device for the Future event. For an empty result the
plugin pins a live storage through publication, using a temporary byte tensor
only when no supplied or retained storage survives an earlier wait.
Barrier's host-wait flag propagates to the aggregate. A standalone barrier
uses its own Work fence.
In graph-input mode, c10d can register the Work on a temporary dispatch
tensor despite the empty result. The backend keeps a weak reference so
shutdown can unregister a terminal Work even if the caller never waited.

Controlled C++ tests exercise barrier-only and both collective/barrier orders,
using native groups and heterogeneous logical batches, pool/native handle
identity, allocator registration before initialization, marker lifetime, aggregate
host wait, subsequent submission and shutdown, and uncertain retention after
failed GroupEnd. The device driver includes all three batch orders. A test using
the real Python coalescing manager, barrier and all-gather wrappers checks those
orders and aggregate Future consumption on CPU; it does not validate hardware.

A ready event with a temporarily unavailable communicator query stays pending. A blocking caller (including barrier) uses the earlier of the Work's PG deadline
and any explicit wait deadline. A ready event with deferred health may outlive
the caller's budget; the watchdog retains the query owner. A successful blocking
barrier also reclaims earlier verified shelves from its own PG on the caller.
If a query is busy, the send buffer stays pinned until verification and a
later caller drain. The shutdown deadline covers plugin completion polling. Returning from a native
SDK call that already blocks its caller still depends on the SDK. The FlagCX
Python wrapper aborts an abandoned device coalescing region on its owning
thread and removes that region's capture entry. The controlled regression
raises an exception inside the manager and verifies that a new PG can submit
on the same thread. The batched P2P wrapper also rolls back on exceptions
and uses group-relative peers on runtimes exposing them.
