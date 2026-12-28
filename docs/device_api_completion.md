# Device API completion and barriers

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

Before resetting a reusable slot, stop submissions, drain the old transfers,
observe completion with the required acquire semantics and finish consuming
the payload. Return ownership with an acknowledgement, credit or a phase
barrier after consumption. The owner may then reset locally and release the
next generation. A local Counter or flush alone does not establish remote
consumption. Ticket reset snapshots the received sum and preserves sender
history. There is no implicit cross-rank reset or wire generation tag.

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

- DUSHMEM supports signed strides within a node. An INTER team must cover
  its entire column, in forward or reverse order. For eight PEs with two
  PEs per node, both [0, 2, 4, 6] and [6, 4, 2, 0] are valid.
- XSHMEM uses separate planes for team kind and index. All members of the
  selected group must enter. An unrelated cluster need not enter the channel.
- NVSHMEM supports a resident, whole-grid sync with all blocks participating.
  A block index does not provide an independent PE barrier. Standalone split
  calls are unsupported. A single-node INTER team still synchronizes all
  local blocks, with no native PE barrier.
- Unified IR uses a relaxed **network** fence. Memory order and scope do not
  imply that all outstanding Put or Get operations have completed. Use a
  provider with the requested fence support or explicitly complete transfers
  before the rendezvous. SHMEM barriers do not accept a strong network fence.
