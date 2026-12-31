/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Shared host/device layout constants for XSHMEM DevComm-owned state.
 ************************************************************************/

#ifndef FLAGCX_XSHMEM_STATE_LAYOUT_H_
#define FLAGCX_XSHMEM_STATE_LAYOUT_H_

// P800 has no C2C atomic: xshmemi_signal_op only implements XSHMEM_SIGNAL_SET
// and traps on SIGNAL_ADD. A remote increment is therefore emulated the way
// xshmem's own barrier does it — every source owns a private slot in the
// destination and SETs it to a monotonically increasing ticket, and the
// receiver aggregates by summing the slots.
//
// Each (context, signal) owns FLAGCX_XSHMEM_SIGNAL_SLOTS(nRanks) words:
//   [0, nRanks)         received tickets, one per source PE (written remotely)
//   [nRanks, 2*nRanks)  tickets already sent, one per destination PE (local)
//   [2*nRanks]          local-action counter (never written remotely)
//   [2*nRanks + 1]      reset baseline (received-ticket snapshot)
// Counters use the identical layout.
//
// Sender tickets must remain monotonic across a receiver-side reset: the
// receiver cannot clear ticket state stored on every remote sender. Reset is
// therefore represented by snapshotting the received-ticket aggregate. The
// local-action slot can still be cleared because this PE is its only writer.
#define FLAGCX_XSHMEM_SIGNAL_SLOTS(nRanks) (2 * (nRanks) + 2)
#define FLAGCX_XSHMEM_RESET_BASELINE_INDEX(nRanks) (2 * (nRanks) + 1)

// Upper bound on PEs, used only to size the barrier state at compile time so
// the device pass can fold the per-barrier-kind stride into a constant.
#define FLAGCX_XSHMEM_MAX_PES 256

// One owning group per (kind, channel). Index by physical PE so changing
// the order or membership of a subteam cannot reassign another PE's slot.
// Each row holds sent[destination], arrived[source] and consumed[source].
#define FLAGCX_XSHMEM_BARRIER_ARRIVED FLAGCX_XSHMEM_MAX_PES
#define FLAGCX_XSHMEM_BARRIER_CONSUMED (2 * FLAGCX_XSHMEM_MAX_PES)
#define FLAGCX_XSHMEM_BARRIER_SLOTS (3 * FLAGCX_XSHMEM_MAX_PES)
#define FLAGCX_XSHMEM_BARRIER_STATE_STRIDE                                     \
  (FLAGCX_DEVICE_CTA_COUNT * FLAGCX_XSHMEM_BARRIER_SLOTS)
#define FLAGCX_XSHMEM_BARRIER_STATE_WORDS                                      \
  (3 * FLAGCX_XSHMEM_BARRIER_STATE_STRIDE)

#endif // FLAGCX_XSHMEM_STATE_LAYOUT_H_
