// Compiled in the existing device_api and device_ir translation units.
#include "flush_completion.h"
#ifdef FLAGCX_TEST_PROXY_FLUSH
using FlushWord = DeviceAPI::CompletionWord;
static FLAGCX_DEVICE_INLINE_DECORATOR FlushWord
flushSequence(const flagcxDevNet &net, int slot) {
  auto *fifo = static_cast<uint64_t *>(net.fifoBuffer);
  return DeviceAPI::Atomic::load(reinterpret_cast<FlushWord *>(fifo + slot),
                                 flagcxDeviceMemoryOrderAcquire);
}

#ifdef FLAGCX_TEST_FLUSH_IR
static __global__ void devFlushCompletion(const void *comm, const void *dst,
                                          const void *src, size_t bytes,
                                          int peer, bool bypass, int *result) {
  const auto &dc = *static_cast<const flagcxDevComm *>(comm);
#else
static __global__ void netFlushCompletion(flagcxDevComm dc, flagcxDevMem dst,
                                          flagcxDevMem src, size_t bytes,
                                          int peer, bool bypass, int *result) {
#endif
  flagcxDevNet net(dc, 0);
  if (net.context().useGda) {
    *result = FlushOtherProvider;
    return;
  }
  if (!bytes || !net.isValid() || !net.fifoBuffer || net.getContextId() != 0 ||
      peer < 0 || peer >= dc.getSize() || net.isIntraPeer(peer)) {
    *result = FlushInvalid;
    return;
  }
  const FlushWord before = flushSequence(net, flagcxFifoIdxProduced);
#ifdef FLAGCX_TEST_FLUSH_IR
  // CoreX requires global pointers at the IR boundary only.
  flagcxDevPut(FLAGCX_IR_GLOBAL_PTR_CAST(const void, comm),
               FLAGCX_IR_GLOBAL_PTR_CAST(const void, dst), 0,
               FLAGCX_IR_GLOBAL_PTR_CAST(const void, src), 0, bytes,
               FLAGCX_TEAM_WORLD, peer, 0, FLAGCX_COOP_THREAD,
               flagcxDeviceScopeSystem, flagcxDeviceMemoryOrderRelease);
#else
  net.put(flagcxTeamWorld(dc), peer, dst, 0, src, 0, bytes, flagcxDevNet_None{},
          flagcxDevNet_None{}, flagcxCoopThread{});
#endif
  const FlushWord target = flushSequence(net, flagcxFifoIdxProduced);
  const bool pending = DeviceAPI::ProxyProvider::fifoWordBefore(
      flushSequence(net, flagcxFifoIdxCompleted), target);
  if (!bypass) {
#ifdef FLAGCX_TEST_FLUSH_IR
    flagcxDevFlush(FLAGCX_IR_GLOBAL_PTR_CAST(const void, comm), 0,
                   FLAGCX_COOP_THREAD, flagcxDeviceMemoryOrderAcqRel);
#else
    net.flush(flagcxCoopThread{}, flagcxDeviceMemoryOrderAcqRel);
#endif
  }
  // Freeze the first observation before any cleanup, signal or barrier.
  const bool behind = DeviceAPI::ProxyProvider::fifoWordBefore(
      flushSequence(net, flagcxFifoIdxCompleted), target);
  const bool posted = DeviceAPI::ProxyProvider::fifoWordBefore(before, target);
  *static_cast<volatile int *>(result) = !posted    ? FlushInvalid
                                         : !pending ? FlushTooEarly
                                         : behind   ? FlushStillPending
                                                    : FlushCompleted;
  if (bypass || behind)
    net.flush(flagcxCoopThread{}, flagcxDeviceMemoryOrderAcqRel);
}

#ifdef FLAGCX_TEST_FLUSH_IR
void launchDevFlushCompletion(const void *dc, const void *dst, const void *src,
                              size_t bytes, int peer, bool bypass, int *result,
                              flagcxStream_t stream) {
  devFlushCompletion<<<1, 1, 0, stream->base>>>(dc, dst, src, bytes, peer,
                                                bypass, result);
}
#else
void launchNetFlushCompletion(flagcxDevComm_t dc, flagcxDevMem_t dst,
                              flagcxDevMem_t src, size_t bytes, int peer,
                              bool bypass, int *result, flagcxStream_t stream) {
  netFlushCompletion<<<1, 1, 0, *(FlushStream *)stream>>>(
      flagcxDevComm(*dc), flagcxDevMem(*dst), flagcxDevMem(*src), bytes, peer,
      bypass, result);
}
#endif
#endif
