// K16/S26 use the Proxy FIFO or a single observable SHMEM word.
#pragma once
#include <stdint.h>
#if defined(FLAGCX_COMM_TRAITS_DEFAULT) &&                                     \
    (defined(USE_NVIDIA_ADAPTOR) || defined(USE_MUSA_ADAPTOR) ||               \
     defined(USE_DU_ADAPTOR) || defined(USE_PPU_ADAPTOR) ||                    \
     defined(USE_METAX_ADAPTOR) || defined(USE_ILUVATAR_ADAPTOR))
#define FLAGCX_TEST_PROXY_FLUSH 1
#elif (defined(FLAGCX_COMM_TRAITS_SHMEM) ||                                    \
       defined(FLAGCX_TEST_ALLOCATOR_SHMEM)) &&                                \
    (defined(USE_DU_ADAPTOR) || defined(USE_ASCEND_ADAPTOR))
#define FLAGCX_TEST_SHMEM_FLUSH 1
#endif

#if defined(FLAGCX_TEST_PROXY_FLUSH) || defined(FLAGCX_TEST_SHMEM_FLUSH)
enum FlushObservation {
  FlushInvalid = 0,
  FlushCompleted,
  FlushStillPending,
  FlushTooEarly,
  FlushOtherProvider,
  FlushUnobservable
};
#endif

#ifdef FLAGCX_TEST_SHMEM_FLUSH
struct ShmemFlushArgs {
  const void *comm;
  const void *dst;
  const void *src;
  int *result;
  int peer;
  int bypass;
  int acquire;
  uint64_t fftsAddr;
};
void launchNetShmemFlush(ShmemFlushArgs args, flagcxStream_t stream);
void launchDevShmemFlush(ShmemFlushArgs args, flagcxStream_t stream);
#endif

#if defined(FLAGCX_TEST_PROXY_FLUSH) && defined(USE_PPU_ADAPTOR)
void launchPpuIpcFlushDelivery(const void *comm, const void *dst,
                               const void *src, int peer, int *result,
                               flagcxStream_t stream);
#endif

#ifdef FLAGCX_TEST_PROXY_FLUSH
void launchNetFlushCompletion(flagcxDevComm_t dc, flagcxDevMem_t dst,
                              flagcxDevMem_t src, size_t bytes, int peer,
                              bool bypass, int *result, flagcxStream_t stream);
void launchDevFlushCompletion(const void *dc, const void *dst, const void *src,
                              size_t bytes, int peer, bool bypass, int *result,
                              flagcxStream_t stream);
#endif
