// Included by the existing DU and Ascend API and Unified IR kernel objects.
#pragma once
#include "flush_completion.h"

// A single word is the entire transfer. A head/tail sample of a larger
// payload would not establish completion of the intervening bytes.
static FLAGCX_DEVICE_INLINE_FUNC void
checkShmemFlushWord(const ShmemFlushArgs &a) {
  if (!a.comm || !a.dst || !a.src) {
    *a.result = FlushInvalid;
    return;
  }
  const auto &dc = *static_cast<const flagcxDevComm *>(a.comm);
  const auto &dst = *static_cast<const flagcxDevMem *>(a.dst);
  const auto &src = *static_cast<const flagcxDevMem *>(a.src);
  const int base = dc.getRank() - dc.getIntraRank();
  if (!flagcxDevCommHasNetContexts(dc) ||
      !dc._commBase.isOneSidedTransportReady() || a.peer < 0 ||
      a.peer >= dc.getSize() ||
      (a.peer >= base && a.peer < base + dc.getIntraSize()) ||
      !dst._winBase.symBase || !src._winBase.rawPtr) {
    *a.result = FlushInvalid;
    return;
  }
  flagcxDevNet net(dc, 0);
#if defined(USE_ASCEND_ADAPTOR)
  // The regular ACLSHMEM Put drains internally. Submit only its NBI step
  // and use the read-only GM mapping for both observations.
  auto *out = (FLAGCX_DEVICE_GLOBAL_PTR uint32_t *)dst._winBase.symBase;
  auto *in = (FLAGCX_DEVICE_GLOBAL_PTR uint32_t *)src._winBase.rawPtr;
  auto *remote = aclshmemPeerWord(out, a.peer);
  const uint32_t marker = aclshmemGmLoad32(in);
  aclshmemPutMemNbi(out, in, sizeof(marker), a.peer);
  const bool pending = remote && aclshmemGmLoad32(remote) != marker;
#else
  // putValue sends an inline scalar without a signal or an implicit quiet.
  const auto world = flagcxTeamWorld(dc);
  const auto *remote =
      static_cast<const volatile uint32_t *>(flagcxGetPeerPointerWithAccess(
          dst, 0, world, a.peer, flagcxDeviceMemoryAccessIntentReadOnly));
  const uint32_t marker = *static_cast<const uint32_t *>(src._winBase.rawPtr);
  net.putValue(world, a.peer, dst, 0, marker, flagcxDevNet_None{},
               flagcxCoopThread{});
  const bool pending = remote && *remote != marker;
#endif
  if (!a.bypass) {
    const auto order = a.acquire ? flagcxDeviceMemoryOrderAcquire
                                 : flagcxDeviceMemoryOrderAcqRel;
#ifdef FLAGCX_TEST_FLUSH_IR
    flagcxDevFlush(a.comm, 0, FLAGCX_COOP_THREAD, order);
#else
    net.flush(flagcxCoopThread{}, order);
#endif
  }
#if defined(USE_ASCEND_ADAPTOR)
  const bool behind = remote && aclshmemGmLoad32(remote) != marker;
#else
  const bool behind = remote && *remote != marker;
#endif
  // Without a readable mapping the host can check delivery only. Never
  // infer completion from the cleanup flush or the subsequent MPI barrier.
  *static_cast<volatile int *>(a.result) = !remote ? FlushUnobservable
                                           : !pending && behind ? FlushInvalid
                                           : !pending           ? FlushTooEarly
                                           : behind ? FlushStillPending
                                                    : FlushCompleted;
  if (a.bypass || behind)
    net.flush(flagcxCoopThread{}, flagcxDeviceMemoryOrderAcqRel);
}

#ifdef FLAGCX_DEVICE_COMPILE
#ifdef FLAGCX_TEST_FLUSH_IR
#define FLAGCX_WORD_KERNEL flagcxDevShmemFlushKernel
#define FLAGCX_WORD_LAUNCH launchDevShmemFlush
#else
#define FLAGCX_WORD_KERNEL flagcxNetShmemFlushKernel
#define FLAGCX_WORD_LAUNCH launchNetShmemFlush
#endif

#if defined(USE_ASCEND_ADAPTOR)
extern "C" [[bisheng::core_ratio(0, 1)]] __global__ __aicore__ void
FLAGCX_WORD_KERNEL(ShmemFlushArgs a) {
  aclshmemSetFftsConfig(a.fftsAddr);
  checkShmemFlushWord(a);
}
void FLAGCX_WORD_LAUNCH(ShmemFlushArgs a, flagcxStream_t stream) {
  a.fftsAddr = aclshmemHostFftsConfig();
  FLAGCX_WORD_KERNEL<<<1, (void *)0, ascendNativeStream(stream)>>>(a);
}
#else
static __global__ void FLAGCX_WORD_KERNEL(ShmemFlushArgs a) {
  checkShmemFlushWord(a);
}
void FLAGCX_WORD_LAUNCH(ShmemFlushArgs a, flagcxStream_t stream) {
  FLAGCX_WORD_KERNEL<<<1, 1, 0, stream->base>>>(a);
}
#endif
#undef FLAGCX_WORD_KERNEL
#undef FLAGCX_WORD_LAUNCH
#endif // FLAGCX_DEVICE_COMPILE
