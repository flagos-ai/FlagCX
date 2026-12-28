/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Shared host/device layout constants for ACLSHMEM DevComm-owned state.
 * Every slot below is one 32-bit word: the ordered read/write channel
 * measured on this soc is asc_dcci plus __gm__ uint32_t, so no wider word
 * is assumed.  Host allocations use the same 4-byte element size.
 *
 * Different AI cores may share a context. A core writing back a 64-byte
 * cache line can overwrite another core's words (bip3/bip4). Concurrent writers
 * must own disjoint cache lines.
 *
 *   signal:  per (context, signal), 2*MAX_PES+2 words padded to whole lines
 *              [0, nRanks)            received tickets, one per source PE
 *              [MAX_PES, MAX_PES+n)   tickets already sent, one per dest PE
 *              [2*MAX_PES]            local Signal shadow
 *              [2*MAX_PES+1]          reset baseline (received snapshot)
 *            The cann-shmem signal API is int32-only; this backend keeps the
 *            proven XSHMEM ticket scheme instead and writes tickets with MTE
 *            puts, so neither 64-bit signals nor ADD-atomicity is assumed.
 *
 *   Shadow and reset baseline share the final line, owned by the same
 *   local consumer. Remote publications never write this line.
 *   local counter: one word per ID in a line-aligned context row.
 *   All words in a line belong to one writer, including during reset.
 *
 *   barrier: per (kind, index), 1 local generation + one arrival slot per
 *            source PE (the same single-writer ticket idea).  The index is
 *            the channel dimension, so concurrent indices never share a
 *            generation plane.
 ************************************************************************/

#ifndef FLAGCX_ACLSHMEM_STATE_LAYOUT_H_
#define FLAGCX_ACLSHMEM_STATE_LAYOUT_H_

// Upper bound on PEs.  Sizes every per-source slot array at compile time.
#define FLAGCX_ACLSHMEM_MAX_PES 256

// One cache line on this soc, in 32-bit words (bip3/bip4).
#define FLAGCX_ACLSHMEM_LINE_WORDS 16
#define FLAGCX_ACLSHMEM_PAD_LINE(words)                                        \
  (((words) + FLAGCX_ACLSHMEM_LINE_WORDS - 1) / FLAGCX_ACLSHMEM_LINE_WORDS *   \
   FLAGCX_ACLSHMEM_LINE_WORDS)

// Per (context, signal).  The stride uses MAX_PES, not the runtime nRanks,
// so device indexing never needs a runtime-dependent stride; it is padded
// to whole lines so adjacent (context, signal) blocks never share one.
#define FLAGCX_ACLSHMEM_SIGNAL_SLOTS                                           \
  FLAGCX_ACLSHMEM_PAD_LINE(2 * FLAGCX_ACLSHMEM_MAX_PES + 2)
#define FLAGCX_ACLSHMEM_SIGNAL_SHADOW (2 * FLAGCX_ACLSHMEM_MAX_PES)
#define FLAGCX_ACLSHMEM_SIGNAL_RESET_BASELINE (2 * FLAGCX_ACLSHMEM_MAX_PES + 1)

// Per barrier (kind, index): [0] local generation, [1, MAX_PES] arrival
// slots.  The index names an independent channel - concurrent Coop groups
// use different indices (flagcx_device_core.h, flagcxDevBarrier) - so every
// index owns its own block instead of sharing one generation plane.  The
// plane width per kind is granted at communicator creation from the largest
// requested barrier count, with FLAGCX_ACLSHMEM_BARRIER_INDICES as the floor
// (it covers the unified IR's per-block indices, S16 runs b = 0..3); an index
// beyond the granted capacity has no state and cannot alias another channel.
// Keep the last PE ticket separate from the next channel's epoch.
#define FLAGCX_ACLSHMEM_BARRIER_SLOTS                                          \
  FLAGCX_ACLSHMEM_PAD_LINE(1 + FLAGCX_ACLSHMEM_MAX_PES)
#define FLAGCX_ACLSHMEM_BARRIER_KINDS 3
#define FLAGCX_ACLSHMEM_BARRIER_INDICES 4

#endif // FLAGCX_ACLSHMEM_STATE_LAYOUT_H_
