/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#ifndef FLAGCX_TEST_DEVICE_FIFO_PUBLISH_H_
#define FLAGCX_TEST_DEVICE_FIFO_PUBLISH_H_

#include "flagcx_kernel_core.h"

constexpr uint32_t kFifoPublishRounds = 65536;

// q is nonzero. Both products are odd multiples, so neither half repeats
// between adjacent publications. Only fifoEnqueue sets bit 63.
FLAGCX_HOST_DEVICE_INLINE flagcxDeviceTrigger fifoPublishPattern(uint32_t i) {
  const uint32_t q = i + 1;
  const uint32_t lo = q * 0x9e3779b1u;
  const uint32_t hi = (q * 0x45d9f3bu) & 0x7fffffffu;
  return {(uint64_t(q) << 32) | uint32_t(~q),
          ((uint64_t(lo) << 32) | hi) ^ 0xd6e8feb86659fd93ULL,
          (uint64_t(hi) << 32) | lo};
}

struct FifoPublishResult {
  uint32_t published;
  flagcxResult_t status;
  int useGda;
  int controlBits;
};

template <typename Api>
FLAGCX_DEVICE_INLINE_DECORATOR void
fifoPublishEntries(void *fifo, FifoPublishResult *result) {
  // Only bind our private FIFO. Starting a communicator would also start
  // another consumer, which must never process these synthetic triggers.
  typename Api::Comm comm{};
  comm.contextCount = 1;
  comm.fifoBuffers[0] = fifo;
  typename Api::Net net(comm, 0);
  const auto ctx = net.context();
  flagcxResult_t status = net.requireProxyFifo();
  if (ctx.useGda || ctx.handle != fifo)
    status = flagcxInvalidUsage;
  uint32_t i = 0;
  while (status == flagcxSuccess && i < kFifoPublishRounds) {
    const auto entry = fifoPublishPattern(i);
    status = Api::ProxyProvider::fifoEnqueue(ctx.handle, entry.fst, entry.snd,
                                             entry.trd);
    if (status == flagcxSuccess)
      ++i;
  }
  *result = {i, status, int(ctx.useGda), int(Api::completionBits)};
}

flagcxResult_t launchFifoPublish(void *fifo, FifoPublishResult *result,
                                 flagcxStream_t stream);

#endif
