# Device API completion and barriers

## Notification delivery

Choose a protocol per operation. `DeviceAPI::Net::Completion::Signal` describes
remote Signal delivery and `DeviceAPI::BarrierNotification` describes PE
barrier arrivals. A local Counter has only a `localCounter` mechanism.

- `Push` updates the receiver's inbox. `Pull` publishes a local word that
  the receiver reads through a peer mapping.
- `Atomic` uses an atomic primitive for the update. `SingleWriter` requires
  one owner for each physical publication slot. Both still require the
  caller to respect the channel and lifecycle rules below.
- `VendorNotification` delegates delivery to the SDK. It has no FlagCX
  direction and cannot enter the managed ticket dispatch.

Default pushes atomic Signals and barrier arrivals. DUSHMEM uses vendor
Signals and pushes barrier arrivals with atomic add. NVSHMEM delegates
both to its SDK. Both SHMEM backends increment local Counters atomically.
NCCL, PCCL and ECCL keep their native Signal, Counter and barrier operations.

XSHMEM pushes single-writer tickets for Signals and barriers. ACLSHMEM
pushes Signal tickets and pulls barrier tickets. Reading a peer to confirm
an MTE Signal write is part of the sender's retry protocol. The receiver
still observes a pushed Signal in its own memory. Both backends use
single-writer local Counters.

`NotificationOps` selects the SHMEM publication code at compile time.
`TicketOps` handles sequence arithmetic independently of delivery. Backends
retain their cache operations, fences, quiet calls and retry rules.
There is no Pull + Atomic implementation.

## Which value does a wait compare?

The Signal and Counter `bits` arguments describe the request to a backend.
They do not select a new allocation or uniformly mask the stored value.

- Default with 64-bit completion words uses numeric comparison. The default
  arguments are 64 for Signal and 56 for Counter. Passing 32, 56 or 64 does
  not truncate the word. The proxy FIFO has its own circular sequence.
- Iluvatar Default combines its 32-bit device contribution and the low
  32 bits of the 64-bit proxy contribution modulo 2^32. Both defaults are 32.
- ACLSHMEM uses 32-bit tickets and a separate local 32-bit Counter. Its
  default and required width for both operations is 32. Counter rows and
  barrier channels start on line boundaries.
- XSHMEM uses 64-bit per-source tickets and a local contribution. NVSHMEM
  and DUSHMEM use 64-bit completion slots. These backends compare full
  numeric values even with the default Counter argument of 56.
- NVIDIA XPU NetIO GDA validates 64-bit Signal requests in the provider.
  Its barrier reservations are outside the user Signal range.
- NCCL, PCCL and ECCL forward native GIN operations to their SDKs. The
  wrapper defaults of 64 and 56 do not guarantee a particular native mask
  or physical width. ECCL callers must use a single-writer value protocol
  with separate slots per sender. Do not depend on cumulative Inc or Add.

For a 32-bit sequence, keep the total unconsumed advance from **all** senders
at most 2^31 − 1. A target may be in either half of the domain. At exactly
half a turn the order is ambiguous. A larger difference can look like an old
target, so the producer needs credits or a bounded phase. For numeric 64-bit
waits, retire the sequence before it rolls over. Do not cross a rollover in a
live wait.

## Signal value and local consumption

Each receiving rank tracks a Signal value and a local Shadow for the same
communicator, effective context and Signal ID. The value records arrivals
from all senders. One consumer group owns the Shadow, which can be ahead
of the value when the group sets a target before the data arrives.

- SignalInc and SignalAdd affect only the value, subject to the backend's
  publication protocol. ReadSignal and WaitSignal leave both states intact.
- IncreaseSignalShadow advances the target. WaitSignalMeetShadow waits for
  that target and leaves it unchanged.
- WaitSignalFollowShadow waits for the previous Shadow plus `leastDelta`
  and advances the Shadow to the observed value, including excess arrivals.
  With a Shadow of 5 and `leastDelta = 2`, observing 10 returns `before = 5`
  and `delta = 5`. The new Shadow is 10. Use thread-private output pointers
  or null on FlagCX-managed paths. Do not count these arrivals again.
  In C++, use the same unsigned integer type for the minimum increment
  and both outputs. It must hold the entire sequence even when the wait
  requests fewer bits. Use uint64_t on all managed paths. Iluvatar Default
  and ACLSHMEM also accept uint32_t.
- ResetSignal resets the logical value and the Shadow together under
  exclusive ownership. ResetCounter has no effect on either.

Default, NVSHMEM and DUSHMEM keep local Shadow arrays. KunlunXin uses
one local 64-bit word per effective context and Signal ID. Its C++ and IR
views share the same state. The symmetric XSHMEM tickets retain each
sender's history independently of this local word. GIN backends delegate
supported operations to the vendor, including the SDK's participation
and output requirements.

On Ascend, words 512 and 513 of each 528-word Signal block hold the local
Shadow and reset baseline. The consumer owns their entire 64-byte line.
The receive and send ticket ranges end before that line. Different Signal
IDs can have different consumers without padding the IDs. The reserved
descriptor pointer stays null. Rebuild the host library and device code
together when moving from a separate Shadow allocation.

## Ownership and reuse

Use the effective context after wrapping by the granted context count.
Two logical contexts that wrap to the same value share their Signal, Counter
and Shadow slots. For each SET ticket, serialize writers for the same
context, slot, source and destination. A replay must publish the same absolute
ticket. A delayed older SET can overwrite a newer value. The sender must
finish its previous publication before issuing the next one.

ACLSHMEM and XSHMEM advance one absolute Signal ticket per destination.
A receiver sums the tickets from all sources and subtracts its reset
baseline in the backend's sequence width. XSHMEM then adds its local
contribution. ACLSHMEM retries the same MTE value until the peer copy is
visible. XSHMEM drains each SET before reusing the slot. Vendor-managed
Signals retain their native protocol.

Before resetting a reusable slot, stop submissions, drain the old transfers,
observe completion with the required acquire semantics and finish consuming
the payload. Return ownership with an acknowledgement, credit or a phase
barrier after consumption. The owner may then reset locally and release the
next generation. A local Counter or flush alone does not establish remote
consumption. Ticket reset snapshots the received sum and preserves sender
history. There is no implicit cross-rank reset or wire generation tag.

### Sharing an ACLSHMEM Signal context

On each sending PE, give each 64-byte line of sent tickets to one AI core
at a time. A writeback can overwrite another core's word in the same line.
Ownership covers the local increment, all MTE retries and confirmation at
the peer. Before handing a line to another core, drain pending writes,
synchronize the cores and invalidate stale copies on the new owner.

The simplest allocation gives concurrent cores distinct Signal IDs in
each effective context. Different logical contexts can wrap to the same
physical context. Each Signal block starts on a cache line, so consecutive
IDs are sufficient without padding.

If cores share one Signal ID, partition the physical destinations by
`destinationPE / FLAGCX_ACLSHMEM_LINE_WORDS`. The current layout packs
16 destinations per line. For example, destinations 1 and 2 must have
the same writer during a phase. Destinations 15 and 16 can have different
writers. This restriction applies to local sent tickets. A receiver can
still aggregate contributions from multiple source PEs to one Signal.

### SHMEM initialization failures

NVSHMEM, DUSHMEM and ACLSHMEM check the PE mapping after all ranks have
acquired a runtime reference. A mapping error releases that reference
through common rollback. Existing communicators keep their references.

If only some ranks acquire the runtime on first use, the successful ranks
cannot safely call collective finalize alone. FlagCX blocks further use of
that incomplete runtime until the worker group restarts. The same rule
applies if the first initialization vote fails or DUSHMEM cannot complete
its device initialization. XSHMEM releases only a local reference.

### Closing a multi-rank SHMEM communicator

All ranks must participate in communicator teardown, including ranks with
no local windows. Stop kernels and finish transfers before closing. During
automatic cleanup, ranks agree on local window cleanup before entering a
collective DevComm destroy. They also agree after each DevComm so a local
cache release can be retried before the next collective. Retry the close on
all ranks after a recoverable error. Ranks that already finished the current
step retain their progress.

During Torch shutdown, each SHMEM drain round requires a shared decision
before destroying a DevComm or retrying creation rollback. A rank with a
partially sent or received vote can request cancellation at its deadline.
If cancellation wins, retry with a new round. If the round was committed,
all ranks must finish the authorized collective even past their deadlines.
The decision applies only to that communicator, phase and round.

### Sharing an ACLSHMEM Counter context

ACLSHMEM supports CounterInc as a local completion only. A remote
CounterInc is rejected before Put, PutValue or Signal can modify data,
staging memory or local completion state.

Each effective context has a compact array of 32-bit Counters. A single AI
core must own all increments and resets in each 64-byte cache line during
a phase. Concurrent writers to different IDs in the same line can lose
updates during cache writeback. Other cores may read or wait on those IDs.
Before transferring ownership, quiesce the old writer, finish its writeback,
synchronize the participants and invalidate stale copies on the new writer.

Use `flagcx_ascend_counter.h` when assigning IDs. For example, four writers
with 18 Counters each use `FLAGCX_ACLSHMEM_COUNTER_STRIDE(18)` (32 IDs)
per writer. Reserve 128 IDs per context in `interCounterCount` and use
`writer * 32 + slot` for both writers and readers. Readers use the producer's
ID even when they run on a different block. Include padding in the request
and check that the total fits in `int`. The runtime checks the ID range,
but cannot infer which cores will update a line. Keep Signal IDs independent.

## Barrier participation

Callers must agree on team membership, channel, phase and participating
groups. A channel has one owning group per participating rank. Context
selection alone does not create another channel. Use split arrival and wait
only for supported INTRA teams. INTER and WORLD require sync. A forward
INTER team starts at the world rank modulo the intra-node size. For an
explicit subteam, the first member is the caller's rank minus its team rank
times the signed stride. XSHMEM computes INTRA positions in node-local
coordinates before mapping them to world PEs.

ACLSHMEM, XSHMEM and DUSHMEM track barrier progress by physical peer,
team kind and channel. After a matched arrival and wait, a different
supported subteam can reuse the same channel. Each wait consumes one
arrival from each participating peer. Other peers retain their progress,
and early arrivals remain available for later rounds. Rebuild the host
library and device code together when upgrading the barrier layouts.

- ACLSHMEM stores two cache-line-aligned arrays per channel. Each PE
  increments a local 32-bit ticket for each destination. A waiting PE
  reads the ticket addressed to it from each peer and advances its own
  consumption count for that source. Neither array uses team-relative
  ranks. The same half-range bound applies to each pair of PEs.
- XSHMEM issues one ticket per destination. The owner stores its self
  ticket locally and signals every remote member. Barrier and public
  signals share the transport and polling logic. XPU3 can write an aligned
  mapped inbox directly and falls back to XSHMEM SET when unavailable.
  Both paths drain the notification before reuse. Public waits observe
  the cumulative signal value. A barrier uses separate storage and
  consumes one ticket per source, so extra arrivals from a faster peer
  cannot replace a missing member.
  All members of the selected group must enter. An unrelated cluster
  need not enter the channel. Release orders work before publication.
  Acquire orders subsequent reads. Channel state still needs publication
  and consumption fences even with relaxed ordering.
  Ordinary barriers retain the full team quiet for every memory order.
  On XPU3, combined INTRA cluster sync can use three cores per team
  member. After all writers join, one core drains each destination
  including self while another resolves its inbox. A second group sync
  ensures every drain has completed before publication. A third core
  waits for that source. The final group sync joins publication and
  consumption before reuse. Smaller clusters use ordinary arrive and wait.
  TLE AllGather uses a full team barrier before and after stores on
  every active channel, including channels used for local copies.
  The XPU scalar IR additionally supports three explicit INTRA operations
  for callers that can restrict the set of pending transfers.

  | TLE kind | Required caller guarantee | Completion before arrival |
  | --- | --- | --- |
  | `rendezvous` | No outstanding transfers from this group | Arrival exchange and wait only |
  | `rendezvous_arrive` | Same, with a matching `wait` on the same channel | Arrival only |
  | `sync_remote` | No outstanding self transfer from this group | Quiet all remote team members, then exchange arrivals and wait |

  All three retain ticket ordering and cooperative synchronization.
  The legacy scalar sync and wait wrappers conservatively strengthen
  ambiguous order codes from older XPU compilers. New TLE code must
  translate orders 0 through 3 to FlagCX orders 1 through 4.

  **Directed XPU exchanges (compatibility).** These operations do not
  provide the team arrival required by TLE AllGather. Existing callers
  that only need a cyclic permutation can use a matched
  `peer_ready` and `peer_done` pair when a group writes to exactly one
  destination. Each rank r uses the same distance d in [1, team size)
  and the same channel for that permutation. Compute ranks modulo the
  INTRA size before translating through the PE map.

  | Phase | Notify | Wait for | Transfers to drain |
  | --- | --- | --- | --- |
  | `peer_ready` | r − d | r + d | None outstanding |
  | `peer_done` | r + d | r − d | All writes to r + d |

  These exchanges provide acquire-release ordering along the two edges.
  They do not synchronize unrelated ranks. A receiver must finish consuming
  the previous buffer before sending Ready. A sender may write only after
  receiving Ready and must finish its stores before Done. The sender core
  drains each remote ticket store while the last core polls its incoming ticket.
  A singleton performs both actions in sequence. The group synchronizes
  before reusing cursors. Each directed pair advances matching per-PE
  counters, including when source and target are the same PE. Complete
  the pair before changing the distance or reusing the channel for a
  full barrier. Other outstanding transfers require separate completion.

  On P800, the leader resolves the write-only remote inbox and reserves
  a ticket in its private sent cursor before the first group sync of each
  phase. The mapping must exist and the inbox must be 8-byte aligned.
  The reservation has no remote effect. All writers fence and join before
  the leader issues the target PE system fence for Done. Only then does
  the leader publish the 64-bit ticket and drain that notification.
  The final sync joins publication with consumption. This uses the two
  existing group syncs around the leader's work instead of a second pair
  inside cluster quiet. Ready and Done each resolve their own destination.

- DUSHMEM increments remote arrival counters with atomic add. Each barrier
  kind uses two `uint64_t` arrays indexed by source PE and channel. INTRA
  supports signed strides within a node. An INTER team must cover its
  entire column in either direction. For eight PEs with two PEs per node,
  both [0, 2, 4, 6] and [6, 4, 2, 0] are valid.
- NVSHMEM supports a resident, whole-grid sync with all blocks participating.
  A block index does not provide an independent PE barrier. Standalone split
  calls are unsupported. A single-node INTER team still synchronizes all
  local blocks, with no native PE barrier.
- Unified IR uses a relaxed **network** fence. Memory order and scope do not
  imply that all outstanding Put or Get operations have completed. Use a
  provider with the requested fence support or explicitly complete transfers
  before the rendezvous. SHMEM barriers do not accept a strong network fence.
