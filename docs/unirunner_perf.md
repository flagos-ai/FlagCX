# UniRunner algorithm performance CI

The `unirunner-perf` suite compares five UniRunner algorithms with homoRunner's
native AllReduce or AllGather. Every applicable algorithm runs a performance
scan, including P2pAG. CUDA, Hygon, PPU, MUSA and MetaX hardware CI runs only this suite.
Their old unit, ordinary/experimental perf, Torch API and GPU coverage jobs are
disabled by the shared `.github/configs/hardware_workloads.json` policy. The
other platforms and common CPU checks retain their existing CI.

Reusable perf/Torch workflows filter the caller's original platform selection.
Completion independently recomputes that selection from the shared policy and
rejects missing, extra or invalid loader outputs before checking job results.
An empty request or an intentionally empty legacy selection remains valid.

| Selector | Algorithm | Benchmark | Native comparison | Topologies |
| --- | --- | --- | --- | --- |
| 2 | IpcRingAR | perf_allreduce | AllReduce | intra |
| 4 | RingAG | perf_allreduce | AllGather | intra, simulated-2x4 |
| 6 | SlicedAR | perf_allreduce | AllReduce | intra, simulated-2x4 |
| 8 | P2pAG | perf_allgather | AllGather | intra, simulated-2x4 |
| 7 | GroupedAG | perf_allgather | AllGather | intra, simulated-2x4 |

RingAG is selected through the AllReduce API but performs an AllGather.
Its bandwidth factor and baseline follow AllGather semantics. CUDA, Hygon and
MetaX keep the experimental GroupedAG `FLAGCX_UNIRUNNER_GROUPSIZE=1` variant.
MUSA and PPU use the topology variants below. SlicedAR retains four communication
slices, automatic reduction slices, 1048576 reduction elements per slice,
64 maximum blocks, and 512 maximum threads. Selector 6 does not consume legacy
GROUPSIZE or LOCAL_NSLICES; topology cases remove those settings and use the plan.

## MUSA and PPU topology variants

`topology_profiles` selects devices independently for each topology and algorithm.
`--orchestration auto` uses those profiles when configured; `--orchestration legacy`
reproduces the old device list and DAG layout in a fresh results directory. The
suite wrapper accepts `FLAGCX_CI_UNIRUNNER_ORCHESTRATION` with the same values.
Every applicable selector belongs to exactly one profile. Native baselines are
generated per collective **and device profile**; speedup never crosses GPU sets.
Case IDs and comparisons retain `device_profile`; UniRunner cases are labeled
`topology-v1` rather than claiming the legacy DAG ran.

| Platform / profile | Physical GPUs | Purpose |
| --- | --- | --- |
| MUSA intra / mtlink | 0,1,2,3,4,5,6,7 | Different MTLink neighbor rings |
| MUSA simulated / network | 0,1,2,3 / 4,5,6,7 | Four network lanes |
| PPU intra / icn-ring | 0,1,2,3,4,5,6,7 | Selectors 2,4,6,7; all-ICN2 primary ring |
| PPU intra / numa-direct | 0,1,2,3,8,9,10,11 | P2pAG; same-NUMA candidate without SYS |
| PPU simulated / network | 2,6,15,11 / 3,7,14,10 | Selectors 4,6,7; four near HCAs per group |
| PPU simulated / network-direct | 2,3,10,11 / 6,7,14,15 | P2pAG and its native AG; disjoint two-HCA pools |

PPU's simulated `network-direct` profile keeps the same eight physical GPUs but
regroups them within NUMA. Node0 uses `vsolar_2,vsolar_3`; node1 uses
`vsolar_0,vsolar_1`. The fixture has an ICN1 ring per group, PHB diagonals and no
local SYS paths. Live preparation rejects local SYS paths or a nearest-HCA set
that differs from these pools. Every one of the 32 directed cross-group GPU
paths must pass a GPU/GDR probe using both endpoints' nearest HCA; no non-near
fallback is accepted for this profile. Failed routes still fail preparation.
FlagCX and native PCCL/ACCL receive the same node pools (`ACCL_USE_NICS` contains
the exact expanded names). Native AG is measured independently for this device
profile; its baseline cannot be reused from the four-HCA `network` profile.
Each logical node has two HCAs serving four GPUs, so potential peak bandwidth
differs from the other profile. These topology candidates still need GPU CI.
The four-HCA `network` profile retains its existing all-pair GDR preparation;
a failure there still stops the suite before measurement, including this new
profile. Adding a direct profile does not qualify or bypass the old routes.

These ordinals describe the current runners. Preparation queries SDK PCI identities
for every profile and reads live PPU SMI topology, or a separate native MCCL INFO
process's MTLink records. Missing link evidence or a disconnected fast-link ring
fails preparation. PPU's direct profile rejects SYS paths. Old machine mappings
are not silently accepted.

The planner balances local link, endpoint and physical HCA load. The recorded PPU
matrix gives primary intra ring `0→1→2→6→5→4→7→3→0`, entirely ICN2. Other channels
use additional ICN links; MUSA rings cover different MTLink neighbors. Simulated
rings have exactly two NET edges and fast local segments, with rotating boundary
ranks. Candidate pools retain the `mlx5` / `vsolar` prefixes.

Before publishing simulated plans, independent two-process probes register 64 KiB
GPU allocations, transfer/check their contents, and record GPU PCI, HCA, port and
GUID identities. For every directed cross-group GPU pair, PCI-near HCA pairs are
tried until one passes. Endpoints must use different physical HCA/port identities;
this also handles direct P2pAG pairs sharing the nearest PPU HCA. Shared PPU ports
are budgeted once. Failed candidates remain in the artifact; no route fails setup.

`topology/<topology>/<profile>/plan.json` contains a fingerprint, rank PCI identities,
logical nodes, link matrix, rings, groups, lane peers and verified NET routes. The
library checks it against actual communicator peers. RingSimple consumes its
rings; NET listen/connect consumes its peer-specific HCA/port/GUID routes.

| Selector | topology-v1 execution |
| --- | --- |
| 2 | Plan-selected channel rings; remains intra-only |
| 4 | Stripes on different full rings, with an independent stream per ring; each step groups send/recv |
| 6 | Independent stripe streams for fast-ring intra RS/AG; simulated local RS → four NET AR lanes → local AG |
| 7 | Local gather, one cross-group transmission per contribution, local fast-ring dissemination; MUSA intra uses a grouped all-to-all |
| 8 | Original direct all-to-all, with profile-specific devices and NET routes |

Lane permutations preserve reduced segment identity and global-rank output order.
Concurrent stripes use separate internal P2P channels. Matching counters are scoped
to connections and cleared on release, so other channels' submission order cannot
change a peer's counter. SlicedAR additionally allocates one message-sized scratch
buffer, included in the memory precheck.

RingAG and SlicedAR keep mixed local/NET send and receive operations in the same
P2P group. Explicit channels map to independent ring/stripe streams; the actual
peer's logical node and verified route still select IPC or NET transport.
Splitting a step across IPC/NET streams and joining it can invert channel order
across ranks and deadlock IPC handshakes. Generation and offline replay reject
cycles in DAG dependencies, lane FIFO order and cross-rank IPC rendezvous.
SlicedAR models individual RED completion flags, rather than waiting for its
entire persistent kernel. This check uses real node identities, models neither
NET buffering nor RED CTA residency, and does not replace GPU CI.

The executor manages `FLAGCX_UNIRUNNER_TOPOLOGY_FILE` and the generated
`FLAGCX_UNIRUNNER_ALGO_PATH`. The plan fingerprint salts cache identity. Missing or
invalid required RingAG/SlicedAR/GroupedAG DAGs fail instead of falling back to
legacy rings. This check uses the resolved DAG algorithm, so hexadecimal/octal
selector spellings and AllGather's default GroupedAG follow the same rule. DSL/cache
format **9** requires regenerating format-8 files: old readers must not silently
ignore explicit P2P channels.

Online and offline validation use relative artifacts to check fingerprints, rank
PCI identities, raw GPU/GDR evidence, per-rank plan initialization and actual NET
connectors. Native retains its own topology selection within the same device/HCA
pool. Shared-HCA simulation does not prove identical external-wire traffic.
NIC counters remain auxiliary diagnostics. No parameter sweep is performed;
GPU correctness, actual stream overlap and throughput require CI validation.

## Profiles and platform capabilities

`full` scans 65536 through 4294967296 bytes, doubling the size at each step
(17 sizes). `smoke` scans 64 KiB, 1 MiB, and 4 MiB. Both profiles use the
same sampling conditions for every algorithm and native baseline, for both
intra and simulated-2x4:

| Profile | Warmup iterations per size | Measured iterations per size | Independent repetitions |
| --- | --- | --- | --- |
| full | 20 | 5 | 1 |
| smoke | 20 | 5 | 1 |

All runs use eight processes, float32, separate input/output buffers, no local
registration, and Sum for AllReduce. Each MPI invocation measures one size and
frees its resources before the next invocation. Within each topology, each native
baseline completes its entire size scan first (AllGather, then AllReduce), followed
by complete UniRunner scans in order 2, 4, 6, 8, 7, skipping unsupported selectors.
Each scan advances from 64 KiB through 4 GiB in full; smoke uses the same ordering
with its three sizes. P2pAG therefore runs before GroupedAG. Full retains smoke's
sampling and process/buffer lifecycle. A failed MPI invocation still stops further
GPU work; missing later cases remain explicit failures.
When all applicable algorithms are enabled, full contains 119 intra cases and
102 simulated-2x4 cases, including native baselines (221 total). PPU adds a
17-size native AG scan for each direct profile: 136 intra and 119 simulated cases
(255 total).

CUDA, Hygon, PPU, MUSA (`mthreads`) and MetaX have explicit `unirunner_perf`
sections in their platform YAML files. All five selectors and both topologies
must be declared. `candidate` means the existing implementation/experimental
coverage nominates the combination for validation by this suite; it does not
claim that eight-card, 4 GiB, or simulated network tests have already passed.
`supported` entries are also measured and checked on every run. `unsupported`
and `not_applicable` entries require a reason and are listed in the report.
IpcRingAR's simulated topology is always `not_applicable`.

All five platforms enable every intra selector: each full intra job runs 119
cases, including native AllReduce/AllGather baselines, from 64 KiB through 4 GiB.
The default `both` topology schedules intra and simulated-2x4 as separate jobs,
for 221 full cases per platform. PPU uses all eight configured GPUs
`0,1,2,3,4,5,6,7` for ring-oriented intra and a separate same-NUMA P2pAG profile;
simulated-2x4 uses `2,6,15,11` / `3,7,14,10` for selectors 4,6,7 and
`2,3,10,11` / `6,7,14,15` for P2pAG. Hygon and MUSA use `0,1,2,3,4,5,6,7` for intra
and `0,1,2,3` / `4,5,6,7` for simulated nodes. IpcRingAR remains intra-only.
Hygon's route, native rail and graph preflight artifacts are required only
when simulated-2x4 cases are present; an intra-only report validates its local
measurements without requiring those network artifacts.

Edit the platform's eight distinct physical `devices` IDs and network settings
to match its hardware. PPU, MUSA and MetaX use the same platform NIC prefix for
both simulated nodes. Hygon uses disjoint two-HCA pools and verifies their
interconnect routes.
PPU retains ACCL/BAREX and disables external PCCL kernels. MetaX keeps its
interface/GID/HCA selection and `FLAGCX_SIGNAL_HOST_ENABLE=0`. MUSA's new
workload exposes eight devices at both the container runtime and SDK levels;
other MUSA workloads retain four-device defaults.

## Topology and path verification

`intra` has one eight-process MPI app context. `simulated-2x4` has two
four-process app contexts in one MPI world. Each app sees its own disjoint GPU
set and receives a distinct FlagCX/native-library HOSTID. The rank wrapper also
creates a UTS namespace with a distinct hostname for each logical node. This
requires Linux `unshare` and permission to create UTS namespaces; the managed
container adds `CAP_SYS_ADMIN` for this topology.
Local P2P stays enabled (`FLAGCX_P2P_DISABLE=0`); group-local traffic can use
intra-node transports while distinct node identities select inter-group NET.
The suite does not force every peer connection over NET by globally disabling
P2P. Native collectives use their own library's node and HCA settings.

Both runners must have the requested local-rank mapping and eight distinct
physical PCI IDs. UniRunner checks actual initialized data connectors against
the peer host hashes after warmup. Network runs require both local and NET
connectors. IpcRingAR uses its own intra-node IPC ring. The native intra result
reports the scope `node_mapping`; it does not claim per-edge transport inspection.
For simulated nodes, the suite builds `perf_topology` and queries the native
GPU SDK for the eight visible ordinals and physical PCI IDs without MPI or a
collective communicator. It inventories PCI paths and ACTIVE HCA ports from
sysfs. All four platforms use `strategy: topology`. PPU, MUSA and MetaX give
both app contexts the same family prefix. Hygon configures `node_hcas` as
`[shca_0, shca_1]` and `[shca_2, shca_3]`; each node selects within its pool.
CI does not reduce these platforms to a single HCA per node.

| Platform | FLAGCX_IB_HCA in both contexts | Native HCA filter |
| --- | --- | --- |
| PPU | vsolar | PCCL_IB_HCA=vsolar; NCCL compatibility filter also set |
| MUSA | mlx5 | MCCL_IB_HCA=mlx5 |
| Hygon | node0: =shca_0,shca_1; node1: =shca_2,shca_3 | NCCL_IB_HCA uses the same per-node pool |
| MetaX | bnxt_roce | MCCL_IB_HCA=bnxt_roce |

Shared family filters use prefix matching, with no leading `=`. Hygon node
pools use exact names to exclude similarly named devices such as shca_10.
Both native and UniRunner receive the same per-node filter. PPU additionally expands matching ACTIVE
NICs to the same full device-name list in `ACCL_USE_NICS` for both contexts,
so BAREX can select through its topology without relying on ACCL prefix syntax.
The inventory describes visible candidates, not a claim that every candidate
is used or that a specific rank selected one. Missing GPU PCI topology or no
matching ACTIVE HCA fails before measurement. The native preflights validate
collective execution and correctness; link ACTIVE alone does not prove peer
reachability. CUDA retains the legacy per-node single-HCA policy. Existing
`explicit` and `pci_distance` policies and archived single-HCA artifacts remain
supported.

### Hygon verified routes and native plugin

Before native preflights or measured cases, Hygon runs the standalone
`perf_net_pair` helper for each of the four cross-pool HCA combinations in both
directions. Each independent two-rank process group transfers and checks 64 KiB
of host memory through the build-selected RDMA adaptor. Its deadline is 45 seconds
with a five-second kill bound. This establishes NIC reachability, not GPU MR
visibility or a performance baseline. The helper does not start a collective or
persistent GPU kernel. Probe commands/logs and `network-pairs.json` are retained.

Only pairs with successful data verification in both directions enter
`verified-routes.xml`, keyed by actual HCA GUIDs rather than process-local device
indexes. Every configured HCA must have a verified route. Failures on other pairs
are retained as diagnostics. The XML has no inferred switch-bandwidth measurements.
The offline checker reconstructs the route set from pair records and original logs.

An explicit route file applies to direct NET sends even with PXN disabled. The
sender selects a reachable NIC from its local pool using the receiver's advertised
GUID. Missing routes fail instead of falling back to an incompatible default NIC.
This mode uses direct registration; it does not enable GPU relays or certify that
all GPU/HCA memory-registration paths work. The regular PXN path keeps its existing
selection behavior when no explicit route file is supplied.

`prepare_hygon_native_net.py` searches `/opt/shca`, `/opt/hyhal`, `/opt/dtk`,
`/usr/local/lib` and `/usr/lib` for a loadable `librccl-net-shca.so`, checks its net
plugin ABI and dependencies in a bounded subprocess, and prepends its directory to
`LD_LIBRARY_PATH`. `FLAGCX_CI_SHCA_PLUGIN_PATH` can identify another installed path.
The image must contain the vendor plugin and its unversioned loader soname; CI does
not substitute another provider. Missing/broken dependencies produce
`native-net-plugin.json` and stop before measurement. Native INFO preflights also
require non-Socket cross-node NET data edges. Port counters remain auxiliary.

### Hygon native rail alignment

Hygon enables `align_native_rails`. CI derives a complete one-to-one rail mapping
from the bidirectional pair probes rather than relying on HCA filter order. For
example, verified pairs shca_0/shca_3 and shca_1/shca_2 produce logical device
orders `shca_0,shca_1` / `shca_3,shca_2`, with the existing GPU groups and HCA
pools preserved. A mapping that drops an HCA is rejected.

The perf-only `hygon_native_rail_plugin.cpp` is built by the host C++ compiler
into `native-rail-plugin/`. It loads the original SHCA library by absolute path
and forwards the NET v8 ABI, translating device indices in `getProperties`,
`listen` and `connect`. NIC names, GUIDs, ports, PCI paths, memory registration,
data operations and optional callbacks retain their vendor implementation.
The selected vendor library must export NET v8. Missing ABI, mismatched NIC
identities or build failures stop the suite. Native app contexts explicitly
select this adapter; UniRunner retains the original native SHCA plugin and its
independent FlagCX verified route file.

The adapter publishes its static name/init entry first. It loads the vendor
library and calls the vendor's init before inspecting or copying operational
callbacks: compatibility plugins may populate those callbacks during init.
After successful initialization it validates callbacks and device identities,
then publishes the complete remapped table. INFO diagnostics emit
`FLAGCX_NATIVE_INIT` stages for load, symbol ownership, vendor initialization,
callback validation, device properties and mapping. Errors include the failing
stage/return code or missing callback name. Repeated init calls reuse the cached
result; failed initialization never publishes a partially usable table.

Before the normal dual-HCA native preflight, each verified pair runs independent
eight-rank native AllReduce and AllGather correctness checks at 64 KiB in
`native-single-rail-N/`. These INFO diagnostics are not comparison samples. CI
then prepares the native graphs described below, checks both dual-HCA operations
and requires matching send/receive channel
endpoints to use the verified rail pairs. Enumeration alone does not qualify a
route: if RCCL still selects incompatible endpoints after remapping, preflight
fails. The next hardware CI run must validate the mapping and GPU/GDR paths.
The GroupedAG 64 KiB qualification is taken from that case's separate INFO
diagnostic when the GroupedAG scan is reached, after earlier algorithm scans
including P2pAG. `groupedag-preflight/diagnostic.json` references the case's
diagnostic artifacts. It does not launch GroupedAG ahead of the preceding scans.
Any failed preflight or MPI case stops further GPU work.

`native-rail-mapping.json` retains the expected mapping. INFO runs emit
`FLAGCX_NATIVE_RAIL` records for every rank/device; preflight retains joined
endpoints and source line numbers in `network-preflight-*.rails.json`, including
when MPI times out. These records distinguish logical and vendor device indices;
the vendor's own `NET/IB : Using` enumeration still uses its original order and
must not be used to interpret remapped channel device numbers.
The checker replays both single-pair and dual-HCA preflights
and each native case's separate INFO log from relative artifact paths. Formal
measurements suppress these records and continue to use the same adapter.

### Hygon native graph endpoint alignment

Device enumeration alone cannot constrain RCCL's channel endpoints: the vendor
graph can still select logical rail 0 on one node and rail 1 on the other.
Hygon therefore enables `align_native_graphs` in addition to rail alignment.
After the single-pair GPU/GDR preflights, three bounded, init-only MPI probes
run with the same eight GPUs, two app contexts and native NET adapter:

1. **Export:** initialize and destroy the native communicator, exporting each
   node's real ring/tree graphs with `NCCL_GRAPH_DUMP_FILE`. Global ranks 0 and 4
   dump to different files. The helper runs no GPU collective or benchmark.
2. **Round trip:** import those original files unchanged via `NCCL_GRAPH_FILE`
   and re-export them. Each of the eight processes must report loading both
   graphs, and the re-exported trees must equal the originals. This checks the
   installed SDK's interfaces instead of assuming reference RCCL support.
3. **Correct and verify:** preserve node0's graphs and change only node1's two
   NET endpoints per channel to the corresponding node0 logical rail. GPU IDs
   and order, channel count, speeds and all other attributes remain intact.
   Re-import and re-export, then join actual send/receive channel logs. Every
   cross-node channel must use a verified HCA pair, and both rails must appear.

For the verified shca_0/shca_3 and shca_1/shca_2 pairs, both nodes consequently
need matching logical endpoints (0/0 or 1/1). NIC PCI paths, GUIDs and the
vendor's data path are unchanged. The correction does not force a collective
algorithm or protocol. Each probe has a two-minute MPI timeout and no retry;
failure stops subsequent GPU work.

This implementation accepts SDK XML version 1 with active graph IDs 0 (ring)
and 1 (tree), `crossnic=0`, four distinct GPUs per channel, and NET IDs in the
local logical rail range. Both graphs must cover all configured rails. Inactive
graphs with `nchannels=0` and no child nodes may share an ID when their numeric
patterns differ, as in the vendor's two inactive CollNet variants. Their
attributes and order are preserved through export, correction and replay.
Duplicate `(id, pattern)` identities, repeated active IDs, active/inactive ID
collisions and inconsistent channel counts remain errors. Other
encodings/layouts, missing exports, ignored imports, changed re-exports and
unreachable actual channel pairs fail explicitly, with the phase and reason in
`native-graphs/manifest.json`. They do not fall back to a fabricated graph,
single HCA or Socket.

Each phase retains `command.json`, `init.log`, `result.json`, a joined endpoint
diagnosis in `rails.json` (including on timeout), and two XML files
under `native-graphs/{export,roundtrip,verify}/`; approved inputs live under
`native-graphs/corrected/`. After verification, every dual-HCA native preflight
and performance case imports its node's corrected file. Separate INFO logs
must confirm all-rank imports and reachable channel pairs; formal timing keeps
logging disabled. UniRunner, bootstrap and single-pair diagnostics receive no
managed graph files. Inherited graph overrides are cleared, and conflicting
platform configuration is rejected.

The offline checker replays the three graph phases, recomputes the permitted
endpoint changes, and checks each native INFO import from relative artifact
paths. It needs no SDK, plugin binary or original CI directory. Real vendor
graph compatibility and GPU/GDR performance still require hardware CI.

### Prepared groups and execution commands

Topology RingAG, SlicedAR and GroupedAG compile every nonempty DAG P2P group
before launching RED. Preparation uses the existing group scheduler to preserve
peer/channel order and operation/step matching, but records no GPU work and
publishes no proxy operations. Each compiled group owns its semaphore, mapped
signals, ready/completion events, operation descriptors and stable registration
bindings. Self copies and empty dependency joins preserve their original
semantics. Direct P2pAG has a separate prepared all-to-all group and does not
require RED kernel support.

DAG and prepared P2pAG calls share a communicator-owned host invocation guard.
The guard remains held through host submission and final cleanup, even when GPU
streams are temporarily idle. A competing call cannot inspect, replace or destroy
the active plan. P2pAG reports a busy owner through its existing preparation
agreement; internal cleanup requires the current guard, while external cleanup
must acquire its own guard. Failed drains retain their resources for retry.
This preserves the existing collective ordering requirement; it does not add
support for concurrent or differently ordered collectives on one communicator.

Stable calls replay a compiled list of flag writes/waits, event waits/records,
copies and groups. They bypass GroupStart/Send/Recv/GroupEnd construction.
Each group publishes its operations in scheduler order under one proxy mutex
acquisition; the existing single progress worker asynchronously advances the
separate channel/peer connections. Rings, streams, GPU/HCA routing and QP counts
are unchanged. Posting, polling, data transfer, descriptor reset and completion
waiting remain inside the measured operation.

A slot becomes reusable only after GPU notifications **and** all accepted
transport requests retire. The proxy returns prepared descriptors to their owner
instead of deleting them; ordinary descriptors still use their original deletion
path. Resource-only preparation seeds both IPC matching keys without advancing
their counters and does not advance NET generations. Replay claims one fresh
IPC hash/slot pair and NET generation for each invocation and initializes the
embedded NET scoreboard in place. Rank-local address/registration changes and
repeated or failed preparations therefore do not shift the peer's next match. Ready/completion events are re-recorded,
not recreated. Relay streams/events remain owned by their prepared descriptor
until plan destruction. Cancellation retains unsafe resources for cleanup retry.
Prepared groups are released before registrations, relay imports and proxy connections during
communicator shutdown; partially destroyed plans cannot be replayed.
Group retirement must return strict success before cache rebinding, rebuilding
or runtime deletion. `InProgress` retains the old owner and unfinished resources;
a partially retired plan is excluded from cache hits and host replay. The next
invocation completes its pending cleanup before creating a new plan. Retrying
event destruction preserves an existing completion proof, including groups that
were prepared but never submitted.
Prepared execution permits one in-flight collective per communicator and waits
for local completion/retirement before returning.

Buffer A→B→A, shape/settings changes, registration lifecycle changes and replaced
connectors invalidate the appropriate plan. A caller-stream change rebinds the
compiled commands without retaining an old borrowed stream wrapper. A default
stream wrapper is prepared ahead of replay where the adaptor supports it.
Registration invalidation uses a conservative process-wide epoch; an unrelated
registration change may rebuild a plan on the next warmup.

P2pAG first agrees on a stack-only status and global preparation decision before
any rank enters peer-dependent setup. Allocation or ownership errors converge
on every rank, and only the active flag acquired by that invocation is released.
Stable replay keeps one control agreement per call. A global cold decision adds
cleanup, connection and final group-preparation agreements; cache hits participate
in the same cold phases without rebuilding their groups. Connections are ready
before task/group construction. Asymmetric half-connections fail before transport
waits; partial proxy/transport initialization errors are latched on all ranks,
preventing a one-sided bootstrap retry. A new state owner remains private until
preparation succeeds, or until retained resources require communicator cleanup.
IPC registration retries reuse the existing metadata and only count/allocate a
record when none exists.

New suite manifests require `prepared_groups` evidence for topology DAGs and
MUSA/PPU P2pAG. Version 1 records group/operation counts, all-rank readiness and
12 before/after construction counters, in this order:

1. Group builders, P2P tasks, proxy descriptors and semaphores.
2. Ready events, completion events and event destruction.
3. Relay resources, transport connections and registrations.
4. Semaphore pool growth and IBRC QP creation.

Every rank must observe equal before/after counters and fully retired groups;
otherwise the suite fails. The offline checker validates the same evidence and
continues accepting older schema-v2 artifacts that did not require it. Counters
cover FlagCX-controlled resources, including proxy retirement threads; vendor
internal allocations and active asynchronous request handles are outside this
claim.

Independent INFO diagnostics add `PREPARED_OP`, `NET_ENDPOINT`, `IBRC_QP` and
`IBRC_QP_DATA` records. Together they associate rank/channel/peer/direction with
connector/netComm, local HCA/port, QP index/count and local/remote QPN, including
first data-lane use. Interpret QPNs within their HCA/port and process identity;
BAREX/vendor transports may not expose IBRC QP details. Formal timing keeps
library logs disabled. Actual overlap, correctness and performance changes must
be verified on MUSA/PPU hardware, using the same machine and full 64 KiB–4 GiB
configuration as the baseline.

CPU regression (requires the repository's nlohmann JSON headers):

```bash
FLAGCX_TEST_JSON_INCLUDE=/path/to/json/single_include \
  python3 -m unittest discover -s test/script -p 'test_unirunner_prepared*.py'
```

The production-code harness runs 20 warmups plus 100 stable replays without
CPU/event allocation or registration growth, and covers delayed GPU/request
retirement, stale notifications, cancelled prefixes, legacy deletion, P2pAG
A→B→A/shape/registration changes, compiled copy/RED/join dependencies and caller
stream rebinding. The matching tests execute production preparation on both
endpoints, including single-end rebuild/failure, multiple peers/channels and
legacy/prepared interleaving. A separate two-rank bootstrap simulation tests
root/non-root OOM, busy owners, global cold decisions, setup failures, retries
and the single steady-state control agreement. `FLAGCX_TEST_ASAN=1` enables
AddressSanitizer for these harnesses.

### UniRunner connection preparation

Topology RingAG, SlicedAR and GroupedAG retain one prepared runtime per
communicator. Stable keys, runtime settings and buffer addresses reuse the DAG
instance, streams, completion events, RED FIFO and scratch capacity. A changed
key or binding rebuilds the instance and prepares registrations for the new
addresses. Only one synchronous invocation may be active per communicator.
Communicator teardown drains owned streams before release; a failed drain retains
resources for retry. IpcRingAR keeps its existing lifecycle. Direct P2pAG also
retains a prepared group when stream-value notifications are supported; outer
public groups and devices without that capability use the legacy P2pAG path.

RingAG and SlicedAR allocate a communication stream and final completion event
per explicit nonzero channel. An input-ready event orders caller work before
copy/communication/RED work. Reusable cross-stream parent events order copies
and P2P groups; same-lane steps use stream FIFO. RED dependencies keep their
individual completion flags. The caller waits for every active lane's done
event. Actual overlap still requires a device trace. Other DAGs create a
dedicated NET stream when they contain NET-domain P2P nodes. All stream/event
creation and connection preparation precede persistent RED launch.

Cached topology DAGs may retain NET-domain P2P nodes. In lane mode their explicit
channels select execution streams regardless of domain; connection preflight
checks those actual lane streams. Invalid channels never fall back to the caller
or dedicated NET stream. Non-lane NET nodes still require the dedicated NET
stream, and empty join nodes keep their existing domain behavior.

Host DAG execution prebuilds connections whenever the actual DAG contains P2P
nodes. Missing required execution streams fail preparation through the existing
collective status convergence before connection setup or RED launch.
Connection preparation deduplicates edges
through the transport's channel/direction masks, waits for asynchronous NET
connection/registration and IPC import completion, verifies connectors, and
warms cached user-buffer registrations before launching persistent RED work.
Existing transport connections and registration handles are reused. AllReduce
and GroupedAG use the collective preparation-status convergence; generic P2P
entry points do not gain a collective barrier. Preparation errors prevent RED
launch. This adds required control-plane convergence to the collective call,
which remains part of its measured execution cost.

Independent INFO diagnostics print `Comm setup` begin/end records for streams,
events, GDR allocation, listen/connect/accept and memory registration, including
rank, peer, channel, direction and result. Connect/accept retries emit a single
begin and the terminal completion/error to avoid flooding the log. Formal perf
runs keep INFO disabled. The next PPU CI run must confirm whether eager setup
resolves the observed SlicedAR hang; the exact prior blocked API is not known.
NET proxy stage records take their rank from the resource's communicator. They
do not use proxyState.tpRank as a world-rank fallback. Resources without a local
communicator report rank=-1; a separate identity record gives request_rank,
proxy_device and relay_or_unknown context without conflating device and rank IDs.

### PPU ICN evidence

PPU preparation additionally captures bounded `ppu-smi topo -m` output outside
measurement. The complete matrix from CI run `47624654590` supports the ordered
physical groups `2,6,15,11` and `3,7,14,10`: adjacent GPUs, including the closing
edge, have ICN links. In each group the nearest HCAs are respectively
`vsolar_3`, `vsolar_1`, `vsolar_0`, `vsolar_2`, all at PIX distance. Preserve this
GPU order in both MPI app contexts; sorting the IDs breaks the ICN ring.
Both groups retain the `vsolar` prefix for topology-based NIC selection.

These are ICN rings, not ICN cliques: the opposite pairs 2/15, 6/11, 3/14 and
7/10 have SYS paths. Actual interprocess P2P/IPC correctness and paths still
require hardware validation, especially for GroupedAG and P2pAG. Covering four
nearest HCAs does not imply that every algorithm uses all four. The alternative
groups 0/4/8/12 and 2/6/10/14 each contain two disconnected ICN pairs in this
matrix. Changing groups does not fix or validate SlicedAR connection setup.

`gpu-inventory.json` and `network-binding.json` retain the physical identities,
per-group GPU mappings, configured candidate pools, PCI distances, counter paths
and read failures.
The manifest and every network case retain the resolved mapping; the checker
matches the measured rank PCI IDs against it. MetaX simulated nodes use
`OMPI_MCA_pml=ob1` and `OMPI_MCA_btl=self,tcp` at the launcher and both app
contexts. These settings affect MPI control communication. UniRunner data
connectors are checked independently; native NIC activity is auxiliary diagnostic
information, not a required per-edge path proof.

A bounded 60-second MPI hello/barrier preflight checks all eight ranks and both
logical hostnames. Two separate native preflights then check 64 KiB AllReduce
and AllGather with a two-minute invocation bound. Their logs and structured
verdicts are separate from the full benchmark results. A timeout, process error,
incorrect result, invalid timing, or wrong rank/GPU mapping stops the full scan.
Unavailable or inconclusive NIC counters do not fail the preflight. These
preflights do not change the default full profile or its expected measurements.

For native simulated nodes, a dedicated collective probe after warmup samples
standard IB `port_xmit_data` / `port_rcv_data` counters (4-octet units). Rank zero
samples the union of visible candidate ports through `FLAGCX_PERF_PROBE_HCAS`,
independently of its own data-path HCA. If the initial counter read is unavailable,
rank zero broadcasts this to every rank and all ranks skip the extra probe
collectives and idle windows. When readable, at least 64 MiB of collective
payload is probed between two 100 ms idle windows, outside timing. Raw snapshots,
units, iterations and durations are saved; byte deltas, port coverage and noise
thresholds are recomputed offline.

These counters are auxiliary diagnostics and never determine benchmark
PASS/FAIL. Missing/unreadable counters yield `UNAVAILABLE`; reset counters,
incomplete coverage of the configured port pool, insufficient traffic or idle noise
yield `NOT_VERIFIED`. `VERIFIED` means the recorded aggregate port activity met
the diagnostic checks; it does not prove each collective edge used that port.
Malformed measurement/diagnostic records still fail validation. Results preserve
the raw `native_probe` and a recomputed `network_diagnostic` with its status and
reason. The CI log, preflight JSON and Markdown summary expose this separately
from benchmark success, including when counters are unavailable.

The checked-in capability status remains `candidate` until hardware validation.
In particular, the observed PPU vsolar devices expose no usable standard port
data counters in the current logs. The inventory records available
`counters` / `hw_counters` paths and read errors. A vendor counter adapter is not
a prerequisite for running PPU performance tests. Validate the configured
native library's node/NIC behavior on hardware through CI; a successful
benchmark with unavailable counters does not claim verified network activity.

Native AllReduce/AllGather runs use a homogeneous communicator spanning all
eight ranks, with UniRunner selectors, cluster splitting, tuner and custom
operations disabled. UniRunner runs set the selector explicitly and check the
actual selected algorithm. Native forced algorithm/protocol/transport settings
inherited from the launching shell are cleared. Each case runs in a fresh MPI
process group. New managed performance jobs share a host lock across runner
registrations and workflow runs. Legacy GPU jobs for these five platforms are
filtered at the main/reusable/coverage workflows and rejected by runtime guards.

The simulated nodes share one physical host and its network fabric. Reports
label this topology explicitly; these results are not measurements between two
physical servers.

## Measurement and memory

Formal measurements use `FLAGCX_DEBUG=NONE` from initialization to exit.
Inherited `FLAGCX_DEBUG*`, `NCCL_DEBUG*`, `MCCL_DEBUG*`, `PCCL_DEBUG*` and suite
metadata are removed; native libraries use `DEBUG=WARN`. No debug-file
configuration is inherited. Actual UniRunner selector and homoRunner operation
are captured during warmup, checked by every rank, then capture is disabled
before measurement. Statistics and structured results are printed after timing.

### Separate INFO diagnostics

Formal performance configurations only accept `debug_level: NONE` (the default).
Both workflow planning and manifest validation reject TRACE or other logging
levels before GPU work starts. Use `info_diagnostics: true` to collect library
logs in the separate process groups described below.

Hygon, PPU and MUSA set `info_diagnostics: true`. Before each formal case, a
separate MPI process group runs the same algorithm, collective, size, GPU/NIC
visibility and warmup, with one measured iteration. It sets:

```bash
FLAGCX_DEBUG=INFO
FLAGCX_DEBUG_SUBSYS=INIT,NET,GRAPH,P2P,UNIRUNNER
# Native libraries independently log their own initialization/NET decisions:
NCCL_DEBUG=INFO
MCCL_DEBUG=INFO
PCCL_DEBUG=INFO
```

Native debug subsystem filters are `INIT,NET,GRAPH`. The diagnostic saves
`diagnostic.log`, `diagnostic.command.json` and `diagnostic.json` beside each
case's formal `mpi.log` / `command.json`. Relative references are retained in
`results.jsonl`, so downloaded artifacts can be rechecked from another directory.
Diagnostic timings never enter `comparison.csv`, bandwidth tables or speedup.
After the diagnostic exits successfully, the 20-warmup/5-measurement
formal case starts in a fresh MPI process group with logging disabled.

UniRunner diagnostics print the complete local topology tree and paths on both
logical-node leaders. After warmup, `FLAGCX_PERF_NIC` records rank, GPU PCI,
process-local default netDev and initialized NET connector selections, including
HCA name, PCI path, port and GUID. These records precede correctness checks and
timing, which preserves evidence when verification fails. Native HCA evidence
comes from the native library's own INFO output, rather than FlagCX's topology.
SDK-specific INFO detail can vary; candidate visibility and port counters are
not substituted for missing native per-rank NIC evidence.

The bounded native network preflights also use INFO on these three platforms;
their timing is diagnostic and is not a baseline sample. Both online execution
and offline rechecking validate diagnostic correctness, runner/algorithm, GPU
mapping and timing records. Only these explicit diagnostic paths accept library
INFO/TRACE lines; formal logs remain subject to the logging-disabled check.
An MPI error, timeout or invalid diagnostic result stops the scan before the
formal case and any further GPU submission. Missing NIC counters remain advisory.

Timing covers repeated public API calls and final stream completion. Input
initialization, per-size warmup, topology checks, result verification and MPI
statistics are outside the timed interval. The reported elapsed time is the
maximum of the eight ranks' average per-call times. JSON also retains all rank
times and their mean/minimum.

Results also record rank 0's `first_call_seconds` (first API call plus stream
completion) and `warmup_seconds` (the whole warmup phase). They are diagnostic
wall times, excluded from performance comparisons. Prepared topology selectors
4/6/7 additionally require every rank to report ready resources and unchanged
allocation counters across measurement. `resource_reuse` saves rank 0's before
and after counters in order: DAG instances, streams, events, device scratch,
RED FIFO. Online and offline checking reject missing or inconsistent evidence;
lane counts must match the generated plan. These counters cover managed runtime
resources, rather than every allocation in the public API or transport.

Each rank's float32 input varies by rank and element index. The suite checks
every output element before and after timing. Verification uses a 4 MiB host
staging buffer, independent of the maximum message size. Allocation failures
abort MPI and fail the suite; a failed invocation stops further GPU submissions.
Available device memory is queried from the loaded native runtime when its
memory-info symbol is available, with a 512 MiB reserve; otherwise the log
explicitly reports that the query is unavailable and allocation remains checked.
Host available memory is also checked. No failure reduces the requested range.

At 4 GiB, an out-of-place AllReduce needs 8 GiB of device buffers per rank,
plus communicator/executor resources. AllGather sends 0.5 GiB per rank and
receives 4 GiB per rank. RingAG's current AllReduce test program allocates two
4 GiB buffers even though only one rank-owned input segment is communicated.

`Comm size` is per-rank input size for AllReduce and total per-rank gathered
output size for AllGather. Bandwidth uses decimal GB/s:

- Algorithm bandwidth = bytes / elapsed seconds / 1e9.
- AllReduce bus bandwidth = algorithm bandwidth × 1.75 for eight ranks.
- AllGather bus bandwidth = algorithm bandwidth × 0.875 for eight ranks.

Bus bandwidth is a collective normalization, not NIC counter throughput.
The existing text row is preserved:

```text
Comm size: 262144 bytes; Elapsed time: 0.002677 sec; Algo bandwidth: 0.097907 GB/s; Bus bandwidth: 0.171337 GB/s
```

This is an output-format example. `FLAGCX_PERF_RESULT` lines contain the
unrounded values and verification/path evidence. The checker requires both
representations to agree. `speedup` is median native elapsed time divided by
median UniRunner elapsed time. Native baselines are reused only for matching
operation, size, topology and iteration settings. Every run declared by the
manifest is required. Current profiles use one independent repetition;
historical artifacts are checked against their saved manifest's repetition
count. The reported repetition spread is zero with one sample.
Correctness, rank/GPU topology, actual runner/algorithm, UniRunner connector
routes, valid timing and completeness are required; speedup has no initial pass
threshold. Native NIC counter diagnostics are reported separately.

## Running the suite

The `UniRunner Performance` workflow supports manual platform, profile and
topology selection. Main CI runs full at both L2 and L3, including PRs and the
existing nightly L3 route. Manual workflows and CLI entry points also default
to full. Smoke runs require an explicit profile selection for diagnostics.
Only the five supported platforms are selected.
The required CI completion check includes this workload. Each topology has a
90-minute workload deadline and a 100-minute job limit, with a 15-minute bound
on an individual MPI invocation and no automatic test retries.

To inspect the planned matrix without hardware, export the platform object
using the existing Ruby configuration loader:

```bash
ruby .github/scripts/ci/load_platform_config.rb cuda > /tmp/flagcx-cuda-config.json
export FLAGCX_CI_UNIRUNNER_CONFIG="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["unirunner_perf"])' /tmp/flagcx-cuda-config.json)"
python3 .github/scripts/ci/unirunner_perf_matrix.py --platform cuda --profile full --topology both
```

To run directly inside a suitable eight-device Linux development container:

```bash
export FLAGCX_CI_PLATFORM=cuda
export FLAGCX_CI_SET_ENV=.github/scripts/set_env/cuda.sh
export FLAGCX_CI_UNIRUNNER_PROFILE=full
export FLAGCX_CI_UNIRUNNER_TOPOLOGY=both
export FLAGCX_CI_LOG_DIR=/tmp/flagcx-unirunner-results
bash .github/scripts/ci/run_unirunner_perf_suite.sh
```

The container needs its platform SDK/native CCL, MPI, a C++ toolchain, Python 3,
GNU timeout, the checked-out build submodules, and the required devices/HCA.
An eight-card visibility or UTS/RDMA preflight failure is a failure, not a skip.
Use a fresh results directory when rerunning; stale records are rejected.

Artifacts under `unirunner-perf/<platform>/<topology>/` include the requested
manifest, validated JSONL results, CSV comparisons, Markdown summary, suite and
per-case stdout/stderr, commands, and linked runtime inventory.
They are uploaded even on failure. Unsupported/not-applicable combinations
are listed explicitly. A missing result from the platform's expected manifest
fails completion, including a missing P2pAG performance result.

The standalone checker can rebuild the comparisons and validate raw logs:

```bash
python3 .github/scripts/ci/check_unirunner_perf_results.py \
  --manifest /path/to/manifest.json --results /path/to/results.jsonl \
  --output /path/to/rechecked
```

Hardware-free validation:

```bash
python3 -B test/script/test_unirunner_perf_ci.py
python3 -B test/script/test_unirunner_perf_measurement.py
python3 -B test/script/test_hygon_native_rails.py
python3 -B test/script/test_unirunner_perf_graphs.py
python3 -B test/script/test_metax_unirunner_ci.py
```


## Rechecking downloaded artifacts

Manifest and results use schema v2. Every `log` reference is relative to the
parent of `results.jsonl`, independent of the current directory or report output.
Move/download the complete topology result directory and run:

```bash
python3 .github/scripts/ci/check_unirunner_perf_results.py \
  --manifest "/path with spaces/artifact/manifest.json" \
  --results "/path with spaces/artifact/results.jsonl" \
  --output /tmp/rechecked-report
```

Absolute references, parent traversal, and symlinks escaping the result tree are
rejected. Missing files fail validation. Old v1 artifacts require regeneration
or explicit migration; the checker never reads an old container absolute path.
