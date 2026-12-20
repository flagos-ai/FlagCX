/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

// Included by the six native Device API launchers after their SDK headers.
#if !defined(FLAGCX_COMM_TRAITS_SHMEM) && !defined(FLAGCX_COMM_TRAITS_CCL)
#include "device_fifo_publish.h"
#include "device_launch_status.h"
#include <type_traits>

static_assert(
    std::is_same<DeviceAPI,
                 CommTraits<DefaultBackend<DeviceAPI::Platform>>>::value,
    "FIFO publication requires DefaultBackend");

static FLAGCX_GLOBAL_DECORATOR void
fifoPublishKernel(void *fifo, FifoPublishResult *result) {
  fifoPublishEntries<DeviceAPI>(fifo, result);
}

flagcxResult_t launchFifoPublish(void *fifo, FifoPublishResult *result,
                                 flagcxStream_t stream) {
  fifoPublishKernel<<<1, 1, 0, stream->base>>>(fifo, result);
  return flagcxTestLaunchStatus();
}
#endif
