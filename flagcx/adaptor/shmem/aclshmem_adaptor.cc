/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * ACLSHMEM Adaptor — implementation of flagcxShmemAdaptor_t for cann-shmem
 * on Ascend (910B/910C).  Manages the aclshmem lifecycle, the symmetric
 * heap used by flagcxMemAlloc(..., flagcxMemSHMEM), and device comm state
 * (symmetric signals and barrier tickets, local counters and shadows).
 ************************************************************************/

#include "aclshmem_adaptor.h"
#include "device_api/aclshmem_state_layout.h"
#include "flagcx_ascend_counter.h"
#include "shmem_adaptor.h"

#include "device_api/shmem_init.h"
#include "flagcx_kernel_internal.h"
#include "global_comm.h"

#include "debug.h"

#include <acl/acl.h>
#include <shmem.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

// ============================================================
// Lifecycle: reference-counted init/finalize
// ============================================================
static int shmemInitRefCount = 0;
static bool shmemInitialized = false;

static void aclshmemDefaultIpPort(char *out, size_t capacity) {
  const char *env = getenv("FLAGCX_ASCEND_SHMEM_IP_PORT");
  snprintf(out, capacity, "%s",
           (env != nullptr && env[0] != '\0') ? env : "tcp://127.0.0.1:8765");
}

// SHMEM_UID_SESSION_ID takes the bootstrap address without the transport
// prefix ("ip:port"), while aclshmemx_init_attr_t.ip_port takes it with one.
static void aclshmemSetSessionId(const char *ipPort) {
  const char *value = ipPort;
  if (strncmp(value, "tcp://", 6) == 0)
    value += 6;
  setenv("SHMEM_UID_SESSION_ID", value, 0);
}

static uint64_t aclshmemLocalHeapBytes() {
  const char *env = getenv("FLAGCX_ASCEND_SHMEM_HEAP");
  if (env != nullptr && env[0] != '\0') {
    unsigned long long parsed = strtoull(env, nullptr, 0);
    if (parsed > 0)
      return (uint64_t)parsed;
  }
  // The unified-IR suite allocates two 18*maxBytes windows (-e 16M gives
  // 288 MiB each) plus the DevComm state; 4 GiB leaves headroom.
  return (uint64_t)4 << 30;
}

static flagcxResult_t aclshmemAdaptorInit(int rank, int nranks, void *handle) {
  (void)handle;
  if (shmemInitialized) {
    if (aclshmem_my_pe() != rank || aclshmem_n_pes() != nranks) {
      WARN("aclshmem is already initialized for a different rank layout "
           "(my_pe=%d n_pes=%d, requested %d/%d)",
           aclshmem_my_pe(), aclshmem_n_pes(), rank, nranks);
      return flagcxInternalError;
    }
    shmemInitRefCount++;
    return flagcxSuccess;
  }

  // A bare declaration leaves the option fields the library validates
  // (timeouts, data-op engine) as stack garbage; the library warns when the
  // attr version is stale, so value-init and keep the header's defaults.
  // Mirror the vendor's cross-host example with the MTE engine and a zeroed
  // uniqueid in comm_args (DEFAULT mode still prefers ip_port).
  aclshmemx_init_attr_t attr{};
  attr.my_pe = rank;
  attr.n_pes = nranks;
  aclshmemDefaultIpPort(attr.ip_port, sizeof(attr.ip_port));
  attr.local_mem_size = aclshmemLocalHeapBytes();
  attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
  static aclshmemx_uniqueid_t uid;
  uid.my_pe = rank;
  uid.n_pes = nranks;
  attr.comm_args = &uid;
  aclshmemSetSessionId(attr.ip_port);

  int ret = aclshmemx_init_attr(ACLSHMEMX_INIT_WITH_DEFAULT, &attr);
  if (ret != 0) {
    WARN("aclshmemx_init_attr failed: rc=%d ip_port=%s local_mem_size=%llu",
         ret, attr.ip_port, (unsigned long long)attr.local_mem_size);
    return flagcxSystemError;
  }
  if (aclshmem_my_pe() != rank || aclshmem_n_pes() != nranks) {
    WARN("aclshmem PE layout mismatch: my_pe=%d n_pes=%d expected %d/%d",
         aclshmem_my_pe(), aclshmem_n_pes(), rank, nranks);
    aclshmem_finalize();
    return flagcxInternalError;
  }
  shmemInitialized = true;
  shmemInitRefCount++;
  return flagcxSuccess;
}

static flagcxResult_t aclshmemAdaptorFinalize() {
  if (shmemInitRefCount > 0 && --shmemInitRefCount == 0) {
    aclshmem_finalize();
    shmemInitialized = false;
  }
  return flagcxSuccess;
}

// ============================================================
// Symmetric memory management
// ============================================================
static flagcxResult_t aclshmemAdaptorMalloc(void **ptr, size_t size) {
  if (!shmemInitialized)
    return flagcxInternalError;
  *ptr = aclshmem_malloc(size);
  if (*ptr == nullptr)
    return flagcxSystemError;
  if (aclrtMemset(*ptr, size, 0, size) != ACL_SUCCESS)
    return flagcxUnhandledDeviceError;
  return flagcxSuccess;
}

static flagcxResult_t aclshmemAdaptorFree(void *ptr) {
  aclshmem_free(ptr);
  return flagcxSuccess;
}

// ============================================================
// Device Comm Create
// ============================================================
static flagcxResult_t
aclshmemAdaptorDevCommCreate(flagcxComm_t comm,
                             const struct flagcxDevCommRequirements *reqs,
                             size_t reqsSize, flagcxShmemComm_t *shmemComm) {
  if (comm == nullptr || reqs == nullptr || shmemComm == nullptr ||
      reqsSize < FLAGCX_DEV_COMM_REQUIREMENTS_LEGACY_SIZE)
    return flagcxInvalidArgument;
  *shmemComm = nullptr;

  // Barrier channels: each count is the channel count of its kind
  // (barrierCount = World, intraBarrierCount = Intra, interBarrierCount =
  // Inter).  The device-side (kind, index) planes are sized from the largest
  // request at creation and the device rejects indices beyond that capacity,
  // so the reservation is honored rather than silently over-allocated; the
  // unified IR's four indices are the floor (MC952 review P1).
  if (reqs->barrierCount < 0 || reqs->intraBarrierCount < 0 ||
      reqs->interBarrierCount < 0)
    return flagcxInvalidArgument;

  auto *sc = new (std::nothrow) flagcxShmemCommInternal();
  auto status = flagcxShmemStatus(comm, sc ? flagcxSuccess : flagcxSystemError);
  if (status != flagcxSuccess) {
    delete sc;
    return status;
  }
  memset(sc, 0, sizeof(*sc));
  sc->rank = comm->rank;
  sc->nRanks = comm->nranks;
  sc->intraRank = comm->localRank;
  sc->intraSize = comm->localRanks;

  sc->signalCount = reqs->interSignalCount;
  sc->counterCount = reqs->interCounterCount;
  int contextCount = reqs->interContextCount > 0 ? reqs->interContextCount : 1;

  int barrierChannels = reqs->barrierCount;
  if (reqs->intraBarrierCount > barrierChannels)
    barrierChannels = reqs->intraBarrierCount;
  if (reqs->interBarrierCount > barrierChannels)
    barrierChannels = reqs->interBarrierCount;
  if (barrierChannels < FLAGCX_ACLSHMEM_BARRIER_INDICES)
    barrierChannels = FLAGCX_ACLSHMEM_BARRIER_INDICES;
  sc->barrierCapacity = barrierChannels;

  // All state words are 32-bit: that is the only ordered read/write channel
  // measured on this soc (asc_dcci + __gm__ uint32), so no 64-bit word is
  // assumed anywhere below.
  status = flagcxShmemStatus(comm, [&]() -> flagcxResult_t {
    if (sc->signalCount > 0) {
      // The ticket block is larger than its local shadow. Check the larger
      // allocation before forming either product.
      static_assert(FLAGCX_ACLSHMEM_SIGNAL_SLOTS >= FLAGCX_ACLSHMEM_LINE_WORDS,
                    "shadow must fit within the allocation bound");
      if ((size_t)contextCount > SIZE_MAX / sizeof(uint32_t) /
                                     FLAGCX_ACLSHMEM_SIGNAL_SLOTS /
                                     sc->signalCount)
        return flagcxInvalidArgument;
      const size_t slots = (size_t)contextCount * sc->signalCount;
      const size_t signalBytes =
          slots * FLAGCX_ACLSHMEM_SIGNAL_SLOTS * sizeof(uint32_t);
      sc->signalBuffer = (uint64_t *)aclshmem_malloc(signalBytes);
      if (sc->signalBuffer == nullptr)
        return flagcxSystemError;
      if (aclrtMemset(sc->signalBuffer, signalBytes, 0, signalBytes) !=
          ACL_SUCCESS)
        return flagcxSystemError;

      const size_t shadowBytes =
          slots * FLAGCX_ACLSHMEM_LINE_WORDS * sizeof(uint32_t);
      void *shadow = nullptr;
      if (aclrtMalloc(&shadow, shadowBytes, ACL_MEM_MALLOC_HUGE_FIRST) !=
          ACL_SUCCESS)
        return flagcxSystemError;
      sc->shadowBuffer = (uint64_t *)shadow;
      if (aclrtMemset(shadow, shadowBytes, 0, shadowBytes) != ACL_SUCCESS)
        return flagcxSystemError;
    }

    if (sc->counterCount > 0) {
      static_assert(FLAGCX_ACLSHMEM_COUNTER_ALIGNMENT ==
                        FLAGCX_ACLSHMEM_LINE_WORDS,
                    "Counter partitions must match the cache line size");
      const uint64_t stride = FLAGCX_ACLSHMEM_COUNTER_STRIDE(sc->counterCount);
      if (stride > SIZE_MAX / sizeof(uint32_t) / (size_t)contextCount)
        return flagcxInvalidArgument;
      const size_t counterBytes =
          (size_t)contextCount * (size_t)stride * sizeof(uint32_t);
      void *counter = nullptr;
      if (aclrtMalloc(&counter, counterBytes, ACL_MEM_MALLOC_HUGE_FIRST) !=
          ACL_SUCCESS)
        return flagcxSystemError;
      sc->counterBuffer = (uint64_t *)counter;
      // Register the allocation before validation so rollback can free it.
      if (reinterpret_cast<uintptr_t>(counter) %
          (FLAGCX_ACLSHMEM_LINE_WORDS * sizeof(uint32_t)))
        return flagcxSystemError;
      if (aclrtMemset(counter, counterBytes, 0, counterBytes) != ACL_SUCCESS)
        return flagcxSystemError;
    }
    return flagcxSuccess;
  }());
  if (status != flagcxSuccess)
    goto fail;

  status = flagcxShmemStatus(comm, [&]() -> flagcxResult_t {
    // Barrier tickets are written into each peer's copy of this state, so it
    // must live in the symmetric heap.
    {
      size_t gridWords = (size_t)FLAGCX_ACLSHMEM_BARRIER_KINDS *
                         (size_t)sc->barrierCapacity *
                         (size_t)FLAGCX_ACLSHMEM_BARRIER_SLOTS;
      size_t gridBytes = gridWords * sizeof(uint32_t);
      sc->gridSyncState = (uint64_t *)aclshmem_malloc(gridBytes);
      if (sc->gridSyncState == nullptr)
        return flagcxSystemError;
      if (aclrtMemset(sc->gridSyncState, gridBytes, 0, gridBytes) !=
          ACL_SUCCESS)
        return flagcxSystemError;
    }
    return flagcxSuccess;
  }());
  if (status != flagcxSuccess)
    goto fail;

  status = flagcxShmemStatus(comm, [&]() -> flagcxResult_t {
    // putValue staging: MTE sources sit in GM, never on the stack, and the
    // engine translates a symmetric address, so every calling block gets its
    // own line-padded slot in the symmetric heap. A peer core's writeback can
    // drop a neighbouring core's words in a shared line (bip3/bip4), so blocks
    // sharing a context must not share a staging line (MC952 review P1). The
    // pool is the wider of the barrier channels and the requested contexts -
    // the two caller dimensions granted at creation - and the device traps
    // beyond it instead of aliasing another block's in-flight value.
    {
      int stagingChannels = barrierChannels;
      if (contextCount > stagingChannels)
        stagingChannels = contextCount;
      sc->stagingCapacity = stagingChannels;
      size_t scratchBytes = (size_t)sc->stagingCapacity *
                            FLAGCX_ACLSHMEM_LINE_WORDS * sizeof(uint32_t);
      sc->scratchBuffer = (uint64_t *)aclshmem_malloc(scratchBytes);
      if (sc->scratchBuffer == nullptr)
        return flagcxSystemError;
      if (aclrtMemset(sc->scratchBuffer, scratchBytes, 0, scratchBytes) !=
          ACL_SUCCESS)
        return flagcxSystemError;
    }

    if (sc->intraSize > 0 && sc->nRanks % sc->intraSize != 0) {
      WARN(
          "aclshmem devCommCreate: nRanks (%d) not divisible by intraSize (%d)",
          sc->nRanks, sc->intraSize);
      return flagcxSystemError;
    }
    return flagcxSuccess;
  }());
  if (status != flagcxSuccess)
    goto fail;

  *shmemComm = sc;
  return flagcxSuccess;

fail:
  // Return ownership only to the internal backend. Common creation rolls
  // back on every rank and retains incomplete cleanup for a later retry.
  *shmemComm = sc;
  return status;
}

static flagcxResult_t aclshmemAdaptorDevCommDestroy(flagcxShmemComm_t comm) {
  if (comm == nullptr)
    return flagcxSuccess;

  // Finish collective releases before any retryable local free.
  if (comm->scratchBuffer) {
    aclshmem_free(comm->scratchBuffer);
    comm->scratchBuffer = nullptr;
  }
  if (comm->gridSyncState) {
    aclshmem_free(comm->gridSyncState);
    comm->gridSyncState = nullptr;
  }
  if (comm->signalBuffer) {
    aclshmem_free(comm->signalBuffer);
    comm->signalBuffer = nullptr;
  }
  if (comm->shadowBuffer) {
    if (aclrtFree(comm->shadowBuffer) != ACL_SUCCESS)
      return flagcxUnhandledDeviceError;
    comm->shadowBuffer = nullptr;
  }
  if (comm->counterBuffer) {
    if (aclrtFree(comm->counterBuffer) != ACL_SUCCESS)
      return flagcxUnhandledDeviceError;
    comm->counterBuffer = nullptr;
  }
  delete comm;
  return flagcxSuccess;
}

// ============================================================
// Global adaptor instance
// ============================================================
static flagcxShmemAdaptor_t aclshmemAdaptorInstance = {
    .name = "aclshmem",
    .init = aclshmemAdaptorInit,
    .finalize = aclshmemAdaptorFinalize,
    .malloc = aclshmemAdaptorMalloc,
    .free = aclshmemAdaptorFree,
    .devCommCreate = aclshmemAdaptorDevCommCreate,
    .devCommDestroy = aclshmemAdaptorDevCommDestroy,
};

flagcxShmemAdaptor_t *shmemAdaptor = &aclshmemAdaptorInstance;
