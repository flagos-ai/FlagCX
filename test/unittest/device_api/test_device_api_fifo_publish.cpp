/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#include "fifo_publish_consumer.h"
#include "flagcx_kernel_internal.h"
#include "utils.h"
#include <cstdlib>
#include <thread>

using fifo_test::check;
namespace {
using fifo_test::Clock;
using fifo_test::control;

bool run(flagcxDeviceHandle_t device, flagcxStream_t stream, uint64_t *fifo,
         FifoPublishResult *result) {
  void *mapped = nullptr;
  if (!device->hostGetDevicePointer ||
      !check(device->hostGetDevicePointer(&mapped, fifo), "map FIFO") ||
      mapped == nullptr || fifo[flagcxFifoIdxCapacity] != 1) {
    fprintf(stderr,
            "Expected mapped FIFO with capacity=1, got capacity=%" PRIu64 "\n",
            fifo[flagcxFifoIdxCapacity]);
    return false;
  }

  // Start polling even if the runtime uses blocking kernel launches.
  std::atomic<bool> launchFailed{false};
  bool received = false;
  std::thread consumer([&] {
    received = fifo_test::consume(fifo, launchFailed, dequeue);
    if (!received) {
      // A producer waiting for space on a corrupt slot must be able to exit.
      __atomic_store_n(fifo + flagcxFifoIdxTerminalStatus,
                       uint64_t(flagcxInternalError), __ATOMIC_RELEASE);
    }
  });
  const bool launched =
      check(launchFifoPublish(mapped, result, stream), "launch");
  launchFailed.store(!launched, std::memory_order_relaxed);
  consumer.join();

  const auto deadline = Clock::now() + std::chrono::seconds(10);
  flagcxResult_t status;
  do {
    status = device->streamQuery(stream);
    if (status != flagcxInProgress)
      break;
    std::this_thread::yield();
  } while (Clock::now() < deadline);
  if (!check(status, "kernel completion") ||
      !check(device->streamSynchronize(stream), "stream synchronize")) {
    // Never free the mapped slot while the producer may still access it.
    std::fflush(stderr);
    std::_Exit(EXIT_FAILURE);
  }
  FifoPublishResult host{};
  if (!launched ||
      !check(device->deviceMemcpy(&host, result, sizeof(host),
                                  flagcxMemcpyDeviceToHost, nullptr),
             "copy result"))
    return false;

  flagcxDeviceTrigger extra{};
  const auto produced = control(fifo, flagcxFifoIdxProduced);
  const auto consumed = control(fifo, flagcxFifoIdxConsumed);
  const bool ok = received && host.status == flagcxSuccess && !host.useGda &&
                  host.controlBits == int(sizeof(flagcxCompletionWord_t) * 8) &&
                  host.published == kFifoPublishRounds &&
                  produced == kFifoPublishRounds && consumed == produced &&
                  control(fifo, flagcxFifoIdxProducerState) == 0 &&
                  fifo[flagcxFifoIdxTerminalStatus] == flagcxSuccess &&
                  fifo[flagcxFifoIdxData + 2] == 0 &&
                  dequeue(fifo, &extra) == flagcxInProgress;
  printf(
      "FIFO backend=Default provider=%s device=0 capacity=1 bits=%d rounds=%u "
      "published=%u produced=%" PRIu64 " received=%" PRIu64
      " enqueue_status=%d\n",
      host.useGda ? "GDA" : "Proxy", host.controlBits, kFifoPublishRounds,
      host.published, produced, consumed, int(host.status));
  return ok;
}
} // namespace

int main() {
  int gda = 1;
  if (!check(flagcxReadGdaConfig(&gda), "read GDA configuration") || gda) {
    fprintf(stderr, "FIFO publication requires FLAGCX_GDA_ENABLE=0\n");
    return EXIT_FAILURE;
  }
  flagcxDeviceHandle_t device = nullptr;
  flagcxStream_t stream = nullptr;
  flagcxFifo fifo;
  void *result = nullptr;
  bool ok = check(flagcxDeviceHandleInit(&device), "device init") &&
            check(device->setDevice(0), "set device") &&
            check(device->streamCreate(&stream), "create stream") &&
            check(fifo.flagcxFifoInit(), "allocate FIFO") &&
            check(device->deviceMalloc(&result, sizeof(FifoPublishResult),
                                       flagcxMemDevice, nullptr),
                  "allocate result") &&
            run(device, stream, fifo.buffer,
                static_cast<FifoPublishResult *>(result));
  if (result)
    ok &= check(device->deviceFree(result, flagcxMemDevice, nullptr),
                "free result");
  ok &= check(fifo.flagcxFifoDestroy(), "free FIFO");
  if (stream)
    ok &= check(device->streamDestroy(stream), "destroy stream");
  ok &= check(flagcxDeviceHandleFree(device), "device cleanup");
  printf("Default Proxy FIFO publication: %s\n", ok ? "PASS" : "FAIL");
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
