/*************************************************************************
 * Copyright (c) 2025 BAAI. All rights reserved.
 ************************************************************************/

#ifndef FLAGCX_NET_ADAPTOR_H_
#define FLAGCX_NET_ADAPTOR_H_

#include "flagcx.h"
#include "string.h"

#ifdef __cplusplus
extern "C" {
#endif

// MR registration flags for one-sided strong ordering
typedef enum {
  FLAGCX_NET_MR_FLAG_NONE = 0,
  FLAGCX_NET_MR_FLAG_FORCE_SO =
      (1 << 0), // Force strong ordering (disable relaxed ordering)
} flagcxNetMrFlag_t;

// Transport-neutral memory registration metadata used by the one-sided
// layer. A registered region may have a different key for each NIC.
#define FLAGCX_NET_MAX_MR_KEYS 8
struct flagcxNetMrInfo {
  uint32_t nKeys;
  uint32_t lkeys[FLAGCX_NET_MAX_MR_KEYS];
  uint32_t rkeys[FLAGCX_NET_MAX_MR_KEYS];
};

// Internal metadata attached only to the latest in-process representation.
// The frozen v1 plugin ABI does not contain or consume these bits.
typedef enum {
  FLAGCX_NET_ADAPTOR_INTERNAL_NONE = 0,
  FLAGCX_NET_ADAPTOR_INTERNAL_LEGACY_V1 = 1 << 0,
} flagcxNetAdaptorInternalFlags_t;

// Visibility operations a net adaptor can actually perform. These capability
// bits are separate from device requirements: a non-NULL iflush callback may be
// a compatibility no-op and must not by itself be interpreted as a guarantee.
typedef enum {
  FLAGCX_NET_GDR_FLUSH_NONE = 0,
  FLAGCX_NET_GDR_FLUSH_READ = 1 << 0,
  FLAGCX_NET_GDR_FLUSH_WRITE = 1 << 1,
} flagcxNetGdrFlushCaps_t;

// Version history:
//   v1 — 22 function pointers: name, init, devices, getProperties,
//         listen, connect, accept, closeSend, closeRecv, closeListen,
//         regMr, regMrDmaBuf, deregMr, isend, irecv, iflush, test,
//         iput, iget, iputSignal, getDevFromName
//   latest — adds optional batch helpers, transport-neutral MR metadata, and
//            in-process GDR visibility capabilities

struct flagcxNetAdaptor_v1 {
  // Basic functions
  const char *name;
  flagcxResult_t (*init)();
  flagcxResult_t (*devices)(int *ndev);
  flagcxResult_t (*getProperties)(int dev, void *props);

  // Setup functions
  flagcxResult_t (*listen)(int dev, void *handle, void **listenComm);
  flagcxResult_t (*connect)(int dev, void *handle, void **sendComm);
  flagcxResult_t (*accept)(void *listenComm, void **recvComm);
  flagcxResult_t (*closeSend)(void *sendComm);
  flagcxResult_t (*closeRecv)(void *recvComm);
  flagcxResult_t (*closeListen)(void *listenComm);

  // Memory region functions
  flagcxResult_t (*regMr)(void *comm, void *data, size_t size, int type,
                          int mrFlags, void **mhandle);
  flagcxResult_t (*regMrDmaBuf)(void *comm, void *data, size_t size, int type,
                                uint64_t offset, int fd, int mrFlags,
                                void **mhandle);
  flagcxResult_t (*deregMr)(void *comm, void *mhandle);

  // Two-sided functions
  flagcxResult_t (*isend)(void *sendComm, void *data, size_t size, int tag,
                          void *mhandle, void *phandle, void **request);
  flagcxResult_t (*irecv)(void *recvComm, int n, void **data, size_t *sizes,
                          int *tags, void **mhandles, void **phandles,
                          void **request);
  flagcxResult_t (*iflush)(void *recvComm, int n, void **data, int *sizes,
                           void **mhandles, void **request);
  flagcxResult_t (*test)(void *request, int *done, int *sizes);

  // One-sided (per-window MR: separate src/dst handles for independent buffers)
  flagcxResult_t (*iput)(void *sendComm, uint64_t srcOff, uint64_t dstOff,
                         size_t size, int srcRank, int dstRank,
                         void **srcHandles, void **dstHandles, void **request);
  // RDMA READ: pull data from remote srcRank into local dstRank buffer
  flagcxResult_t (*iget)(void *sendComm, uint64_t srcOff, uint64_t dstOff,
                         size_t size, int srcRank, int dstRank,
                         void **srcHandles, void **dstHandles, void **request);
  // Data + signal combined (NCCL GIN-aligned: enables chained WRITE + ATOMIC)
  // When size == 0, only signal ATOMIC is posted (signal-only mode)
  flagcxResult_t (*iputSignal)(void *sendComm, uint64_t srcOff, uint64_t dstOff,
                               size_t size, int srcRank, int dstRank,
                               void **srcHandles, void **dstHandles,
                               uint64_t signalOff, void **signalHandles,
                               uint64_t signalValue, void **request);
  // Device name lookup
  flagcxResult_t (*getDevFromName)(char *name, int *dev);
};

struct flagcxNetAdaptor_latest {
  // Basic functions
  const char *name;
  flagcxResult_t (*init)();
  flagcxResult_t (*devices)(int *ndev);
  flagcxResult_t (*getProperties)(int dev, void *props);

  // Setup functions
  flagcxResult_t (*listen)(int dev, void *handle, void **listenComm);
  flagcxResult_t (*connect)(int dev, void *handle, void **sendComm);
  flagcxResult_t (*accept)(void *listenComm, void **recvComm);
  // On flagcxInProgress the caller retains the comm, buffers and MRs
  // and must retry close. A successful close consumes remaining requests.
  flagcxResult_t (*closeSend)(void *sendComm);
  flagcxResult_t (*closeRecv)(void *recvComm);
  flagcxResult_t (*closeListen)(void *listenComm);

  // Memory region functions
  flagcxResult_t (*regMr)(void *comm, void *data, size_t size, int type,
                          int mrFlags, void **mhandle);
  flagcxResult_t (*regMrDmaBuf)(void *comm, void *data, size_t size, int type,
                                uint64_t offset, int fd, int mrFlags,
                                void **mhandle);
  flagcxResult_t (*deregMr)(void *comm, void *mhandle);

  // Two-sided functions
  flagcxResult_t (*isend)(void *sendComm, void *data, size_t size, int tag,
                          void *mhandle, void *phandle, void **request);
  // A partial post can return an error with a non-null request. Keep the
  // buffers and MRs alive and poll test until done, even after the error.
  flagcxResult_t (*irecv)(void *recvComm, int n, void **data, size_t *sizes,
                          int *tags, void **mhandles, void **phandles,
                          void **request);
  flagcxResult_t (*iflush)(void *recvComm, int n, void **data, int *sizes,
                           void **mhandles, void **request);
  flagcxResult_t (*test)(void *request, int *done, int *sizes);

  // One-sided (per-window MR: separate src/dst handles for independent buffers)
  flagcxResult_t (*iput)(void *sendComm, uint64_t srcOff, uint64_t dstOff,
                         size_t size, int srcRank, int dstRank,
                         void **srcHandles, void **dstHandles, void **request);
  // RDMA READ: pull data from remote srcRank into local dstRank buffer
  flagcxResult_t (*iget)(void *sendComm, uint64_t srcOff, uint64_t dstOff,
                         size_t size, int srcRank, int dstRank,
                         void **srcHandles, void **dstHandles, void **request);
  // Data + signal combined (NCCL GIN-aligned: enables chained WRITE + ATOMIC)
  // When size == 0, only signal ATOMIC is posted (signal-only mode)
  flagcxResult_t (*iputSignal)(void *sendComm, uint64_t srcOff, uint64_t dstOff,
                               size_t size, int srcRank, int dstRank,
                               void **srcHandles, void **dstHandles,
                               uint64_t signalOff, void **signalHandles,
                               uint64_t signalValue, void **request);

  // Device name lookup
  flagcxResult_t (*getDevFromName)(char *name, int *dev);
  // Optional one-side batch WRITE. `posted` reports the accepted prefix. A
  // zero-post flagcxInProgress result is transient request-pool backpressure.
  flagcxResult_t (*iputBatch)(void *sendComm, int count,
                              const uint64_t *srcOffs, const uint64_t *dstOffs,
                              const size_t *sizes, int srcRank, int dstRank,
                              void **srcHandles, void **dstHandles,
                              void **requests, int *posted);
  // Optional batch completion test. If NULL, callers fall back to test().
  flagcxResult_t (*testBatch)(void **requests, int nRequests, int *doneFlags,
                              int *doneCount);
  // Optional one-side batch READ. Success returns one logical request for the
  // full batch. On a partial post, an error is returned with a non-NULL request
  // that owns the accepted prefix and must still be polled to completion.
  flagcxResult_t (*igetBatch)(void *sendComm, int count,
                              const uint64_t *srcOffs, const uint64_t *dstOffs,
                              const size_t *sizes, int srcRank, int dstRank,
                              void *const *srcHandles, void *const *dstHandles,
                              void **request);

  // Export transport-neutral keys from an opaque regMr handle. Required by
  // adaptors that implement one-sided operations; optional for legacy plugins.
  flagcxResult_t (*getMrInfo)(void *mhandle, struct flagcxNetMrInfo *info);

  // VMM-backed allocation routes explicitly supported by this provider.
  // Ordinary FLAGCX_PTR_CUDA support is not sufficient to claim VMM VA MR.
  uint32_t vmmMrCaps;
  uint32_t internalFlags;

  // Latest-only GPUDirect visibility capabilities. Legacy v1 plugins retain
  // their established collective WRITE flush contract when they implement a
  // real iflush. Callers must check these bits before relying on iflush for a
  // required device-visibility boundary.
  uint32_t gdrFlushCaps;

  // Provider policy, separate from capability. A provider may require a
  // visibility boundary even when device/topology policy would omit it.
  // This latest-only field is directional and defaults to NONE.
  uint32_t gdrFlushForceRequirements;

  // Latest-only rollback hooks for an incomplete connection handshake.
  // A completed send/recv comm is owned by closeSend/closeRecv instead.
  flagcxResult_t (*resetConnect)(void *handle);
  flagcxResult_t (*resetListenAccept)(void *listenComm);
};

#define flagcxNetAdaptor flagcxNetAdaptor_latest

static inline void
flagcxNetAdaptorUpgrade(const struct flagcxNetAdaptor_v1 *src,
                        struct flagcxNetAdaptor_latest *dst) {
  memset(dst, 0, sizeof(*dst));
  memcpy(dst, src, sizeof(struct flagcxNetAdaptor_v1));
  dst->internalFlags = FLAGCX_NET_ADAPTOR_INTERNAL_LEGACY_V1;
  // v1 plugins could not advertise visibility capabilities, but their iflush
  // callback was the established collective receive boundary. Preserve that
  // WRITE behavior for compatibility. Do not infer READ: post-GET visibility
  // is a new contract and requires a latest/v2 provider declaration.
  // The shipped BAREX v1 plugin is the known exception: its callback is a
  // documented compatibility sentinel, not a visibility operation.
  if (src->iflush != NULL &&
      (src->name == NULL || strcmp(src->name, "BAREX") != 0))
    dst->gdrFlushCaps = FLAGCX_NET_GDR_FLUSH_WRITE;
}

// Versioned export symbol name
#define FLAGCX_NET_ADAPTOR_PLUGIN_SYMBOL_V1 flagcxNetAdaptorPlugin_v1

#ifdef __cplusplus
} // end extern "C"
#endif

#endif // FLAGCX_NET_ADAPTOR_H_
