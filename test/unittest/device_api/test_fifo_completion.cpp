/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#include "device_api/platform_traits.h"
#ifdef FLAGCX_FIFO_TEST_WORD32
template <>
struct PlatformCompletionWord<DefaultPlatform> {
  using type = uint32_t;
};
#endif
// Model the physical thread index used by the shared-memory fallback.
static thread_local int testThread = 0;
#undef FLAGCX_THREAD_IDX_X
#define FLAGCX_THREAD_IDX_X testThread
#undef FLAGCX_BLOCK_DIM_X
#define FLAGCX_BLOCK_DIM_X 128
#define FLAGCX_SCRATCHPAD_MEMORY static
#include "device_api/completion_word.h"
#include "device_api/flagcx_device_internal.h"
#include "kernel_proxy_completion.h"
#include "trigger_accessors.inc"
#include <cassert>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <sys/resource.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define TRACE(...) ((void)0)
#include "fifo_dequeue.inc"
#undef TRACE

using API = DeviceAPI;

struct flagcxHeteroComm {
  int rank;
  flagcxDevComm_t devCommHandle;
  void *signalHandle;
};

struct PostedSignal {
  int peer, context, srcMr, dstMr;
  size_t src, dst, bytes;
  uint64_t signalOffset, value;
  bool posted = false;
} postedSignal;

static constexpr int FLAGCX_RMA_PUT_SIGNAL = 1;
static constexpr int FLAGCX_RMA_PUT_VALUE = 2;

// Run the real staging copy and iput call with a single mocked MR.
static uint64_t targetWords[3];
static int valuePosts;
static flagcxResult_t postValue(int peer, int dstMrIdx, size_t dstOff,
                                uint64_t putValue) {
  uint64_t stagingWord = 0;
  uintptr_t base = reinterpret_cast<uintptr_t>(&stagingWord);
  struct Handle {
    uintptr_t *baseVas;
  } registration{&base};
  auto *stagingH = &registration;
  struct Mesh {
    int rank;
    void *oneSideHandles[1];
  } mesh{0, {targetWords}};
  auto *comm = &mesh;
  struct MockNet {
    flagcxResult_t iput(void *, size_t src, size_t dst, size_t bytes, int rank,
                        int peer, void **from, void **to, void **) {
      assert(peer == 1 && rank == 0 && src == 0 && dst == 8 && bytes == 8);
      auto *mr = reinterpret_cast<Handle *>(from);
      std::memcpy(reinterpret_cast<char *>(to) + dst,
                  reinterpret_cast<char *>(mr->baseVas[rank]) + src, bytes);
      ++valuePosts;
      return flagcxSuccess;
    }
  } adaptor;
  auto *net = &adaptor;
  assert(dstMrIdx == 0);
  void *sendComm = nullptr, *request = nullptr;
  size_t stagingOffset = 0;
  flagcxResult_t res;
#include "put_value_post.inc"
  return res;
}
static flagcxResult_t flagcxKernelProxyValidatePeer(flagcxHeteroComm *, int,
                                                    int) {
  return flagcxSuccess;
}
static flagcxResult_t
flagcxKernelProxyPost(void *, flagcxHeteroComm *, int *, int peer, int op,
                      int context, size_t src, size_t dst, size_t bytes,
                      int srcMr, int dstMr, uint64_t signalOffset,
                      uint64_t value, uint64_t putValue, bool *posted) {
  if (op == FLAGCX_RMA_PUT_VALUE) {
    *posted = true;
    return postValue(peer, dstMr, dst, putValue);
  }
  assert(op == FLAGCX_RMA_PUT_SIGNAL);
  postedSignal.peer = peer;
  postedSignal.context = context;
  postedSignal.src = src;
  postedSignal.dst = dst;
  postedSignal.bytes = bytes;
  postedSignal.srcMr = srcMr;
  postedSignal.dstMr = dstMr;
  postedSignal.signalOffset = signalOffset;
  postedSignal.value = value;
  postedSignal.posted = true;
  *posted = true;
  return flagcxSuccess;
}

// Actual Signal/SignalValue/PutSignal worker bodies. Logging and the RMA
// submission are replaced; index validation and local counter updates are real.
static flagcxResult_t consume(flagcxDeviceTrigger pending,
                              flagcxDevCommInternal *dc, int contextId) {
  flagcxHeteroComm outer = {0, dc, reinterpret_cast<void *>(1)};
  flagcxHeteroComm *comm = &outer;
  const int ctx = contextId + 1;
  void *kproxyState = nullptr;
  int submit = 0;
  bool postedIB = false, retryPending = false;
  postedSignal = PostedSignal{};
  flagcxResult_t res = flagcxSuccess;
#define WARN(...) ((void)0)
#define TRACE(...) ((void)0)
#include "completion_consumer.inc"
#undef TRACE
#undef WARN
  (void)postedIB;
  (void)retryPending;
  return res;
}

// One real FIFO slot. The producer still reserves/publishes it with the real
// producer gate and atomics; the host consumer captures the three wire words.
struct Fixture {
  std::vector<uint64_t> fifo;
  API::Comm comm;
  Fixture(int count = 65537) : fifo(flagcxFifoIdxData + 3, 0), comm{} {
    fifo[flagcxFifoIdxCapacity] = 1;
    comm.contextCount = 36;
    comm.signalCount = count;
    comm.counterCount = count;
    for (int i = 0; i < 36; ++i)
      comm.fifoBuffers[i] = fifo.data();
  }
  flagcxDeviceTrigger take() {
    assert(fifo[flagcxFifoIdxProduced] == fifo[flagcxFifoIdxConsumed] + 1);
    flagcxDeviceTrigger trigger{};
    assert(dequeue(fifo.data(), &trigger) == flagcxSuccess);
    assert((trigger.trd & flagcxDeviceTriggerValidMask) == 0);
    assert(fifo[flagcxFifoIdxData + 2] == 0);
    flagcxFifoReleaseConsumed(fifo.data());
    ++fifo[flagcxFifoIdxCompleted];
    return trigger;
  }
};

template <typename F>
void rejectsProducer(F call) {
  pid_t child = fork();
  assert(child >= 0);
  if (child == 0) {
    struct rlimit limit = {0, 0};
    setrlimit(RLIMIT_CORE, &limit);
    // Sanitizers may intercept the trap; either a signal or nonzero exit must
    // occur before the operation can return and publish a truncated ID.
    call();
    _exit(0);
  }
  int status = 0;
  assert(waitpid(child, &status, 0) == child);
  assert(WIFSIGNALED(status) ||
         (WIFEXITED(status) && WEXITSTATUS(status) != 0));
}

void testWireAndContextIsolation() {
  Fixture f;
  f.comm.counterCount = 65539; // A different stride catches buffer mixups.
  const int ids[] = {0, 288, 4095, 4096, 65535, 65536};
  const int contexts[] = {0, 12, 35};
  std::vector<uint64_t> signals(36 * f.comm.signalCount, 0);
  std::vector<uint64_t> counters(36 * f.comm.counterCount, 0);
  flagcxDevCommInternal dc = {};
  dc.contextCount = 36;
  dc.signalCount = f.comm.signalCount;
  dc.counterCount = f.comm.counterCount;
  dc.counterBuffer = counters.data();
  for (int context : contexts) {
    API::Net net(f.comm, context);
    for (int id : ids) {
      const uint64_t values[] = {1, 65535, 65536, UINT64_C(0xfedcba9876543210)};
      for (uint64_t value : values) {
        for (int type = 0; type < 2; ++type) {
          if (value <= 65535)
            assert(net.enqueueFifoSignal(id, uint32_t(value), 17, type) ==
                   flagcxSuccess);
          else
            assert(net.enqueueFifoSignalValue(id, value, 17, type) ==
                   flagcxSuccess);
          auto trigger = f.take();
          assert(trigger.getPrim() ==
                 uint64_t(value <= 65535 ? flagcxDevicePrimSignal
                                         : flagcxDevicePrimSignalValue));
          assert(trigger.getFormatVersion() == 1);
          assert(trigger.getPeerRank() == 17);
          assert(trigger.getSlotIdx() == 0);
          assert(trigger.getBufferType() == uint64_t(type));
          assert(trigger.getSignalIdx() == uint64_t(id));
          assert(trigger.getSignalValue() == value);
          assert(trigger.fst == 0 && trigger.snd == value);
          size_t offset = 0;
          assert(flagcxKernelProxyCompletionOffset(
                     trigger, context, 36, f.comm.signalCount,
                     f.comm.counterCount, &offset) == flagcxSuccess);
          int stride = type == 0 ? f.comm.signalCount : f.comm.counterCount;
          assert(offset == (size_t(context) * stride + id) * 8);
          assert(consume(trigger, &dc, context) == flagcxSuccess);
          if (type == 0) {
            assert(postedSignal.posted && postedSignal.context == context);
            assert(postedSignal.peer == 17 && postedSignal.value == value);
            assert(postedSignal.signalOffset == offset);
            signals[postedSignal.signalOffset / 8] += postedSignal.value;
          } else {
            assert(!postedSignal.posted); // actual branch updates counters
          }
        }
      }
      assert(signals[context * f.comm.signalCount + id] ==
             counters[context * f.comm.counterCount + id]);
      assert(signals[context * f.comm.signalCount + id] ==
             UINT64_C(0xfedcba9876543210) + 1 + 65535 + 65536);
    }
  }
  for (int context = 0; context < 36; ++context)
    for (int id : ids)
      if (context != 0 && context != 12 && context != 35)
        assert(signals[context * f.comm.signalCount + id] == 0 &&
               counters[context * f.comm.counterCount + id] == 0);

  // Original failure: 12 * 361 + 288 = 4620 is legal in memory. Only 288 is
  // on the wire, so the adjacent bufferType remains zero.
  Fixture legacy(361);
  API::Net net(legacy.comm, 12);
  assert(net.enqueueFifoSignalRaw(288, 1) == flagcxSuccess);
  auto trigger = legacy.take();
  size_t offset = 0;
  assert(trigger.getSignalIdx() == 288 && trigger.getBufferType() == 0);
  assert(flagcxKernelProxyCompletionOffset(trigger, 12, 36, 361, 36, &offset) ==
         flagcxSuccess);
  assert(offset == 4620 * 8);
  dc.signalCount = 361;
  assert(consume(trigger, &dc, 12) == flagcxSuccess);
  assert(postedSignal.signalOffset == 4620 * 8);
}

void testEmptyProxyTransfers() {
  Fixture f(2);
  f.fifo.resize(flagcxFifoIdxData + 3 * 8);
  f.fifo[flagcxFifoIdxCapacity] = 8;
  f.comm.fifoBuffers[0] = f.fifo.data();
  f.comm.nRanks = 2;
  API::Net net(f.comm, 0);
  API::Window win{};
  win.mrBase = reinterpret_cast<uintptr_t>(&win);
  win.rawPtr = &win;
  win.mrIndex = 0;
  API::Team team{2, 0, 1};
  API::CoopThread coop{};
  flagcxDevNet_None none{};
  auto submit = [&](size_t bytes, flagcxDevNet_SignalAdd signal) {
    net.proxyPut(team, 1, win, 0, win, 0, bytes, signal,
                 flagcxDevNet_CounterInc{0}, coop, none,
                 flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
  };
  assert(net.enqueueFifoPut(0, 0, 8, 1, 0, 0) == flagcxSuccess);
  submit(0, {1, 1});
  submit(0, {1, 65536});
  net.proxyGet(team, 1, win, 0, win, 0, 0, coop);
  net.proxyGet(team, 1, win, 0, win, 0, 8, coop);
  assert(f.fifo[flagcxFifoIdxProduced] == 6);
  auto next = [&] {
    flagcxDeviceTrigger trigger{};
    assert(dequeue(f.fifo.data(), &trigger) == flagcxSuccess);
    flagcxFifoReleaseConsumed(f.fifo.data());
    ++f.fifo[flagcxFifoIdxCompleted];
    return trigger;
  };
  uint64_t counter = 41;
  flagcxDevCommInternal dc{};
  dc.contextCount = 1;
  dc.signalCount = dc.counterCount = 2;
  dc.counterBuffer = &counter;
  assert(next().getPrim() == flagcxDevicePrimPut);
  for (uint64_t value : {1u, 65536u}) {
    auto signal = next();
    assert(signal.getPrim() == uint64_t(value == 1
                                            ? flagcxDevicePrimSignal
                                            : flagcxDevicePrimSignalValue));
    assert(consume(signal, &dc, 0) == flagcxSuccess);
    assert(postedSignal.posted && postedSignal.peer == 1 &&
           postedSignal.signalOffset == 8 && postedSignal.value == value);
    assert(consume(next(), &dc, 0) == flagcxSuccess && !postedSignal.posted);
  }
  assert(counter == 43);
  auto get = next();
  assert(get.getPrim() == flagcxDevicePrimGet && get.getSize() == 8);
  net.proxyFlush(coop, flagcxDeviceMemoryOrderRelaxed);
  assert(counter == 43);
}

void testTransfersAndUnchangedPrimitives() {
  Fixture f;
  API::Net net(f.comm, 35);
  for (int prim :
       {flagcxDevicePrimPut, flagcxDevicePrimGet, flagcxDevicePrimPutSignal}) {
    for (int mr : {0, 1, 127}) {
      const uint32_t src = 0x89abcdef, dst = 0xfedcba98, bytes = UINT32_MAX;
      flagcxResult_t result =
          prim == flagcxDevicePrimPut
              ? net.enqueueFifoPut(src, dst, bytes, 1048575, mr, 127 - mr)
          : prim == flagcxDevicePrimGet
              ? net.enqueueFifoGet(src, dst, bytes, 1048575, mr, 127 - mr)
              : net.enqueueFifoPutSignal(src, dst, bytes, 65536, 65535, 1048575,
                                         mr, 127 - mr);
      assert(result == flagcxSuccess);
      auto trigger = f.take();
      assert(trigger.getPrim() == uint64_t(prim));
      assert(flagcxKernelProxyValidateFormat(trigger) == flagcxSuccess);
      assert(trigger.getPeerRank() == 1048575);
      assert(trigger.getSrcOffset() == src && trigger.getDstOffset() == dst);
      assert(trigger.getSize() == bytes);
      assert(trigger.getSrcMrIdx() == uint64_t(mr));
      assert(trigger.getDstMrIdx() == uint64_t(127 - mr));
      assert((trigger.snd & (UINT64_C(3) << 16)) == 0);
      assert(trigger.getBufferType() == 0);
      if (prim == flagcxDevicePrimPutSignal) {
        assert(trigger.getSignalIdx() == 65536);
        assert(trigger.getSignalValue() == 65535);
        size_t offset = 0;
        assert(flagcxKernelProxyCompletionOffset(trigger, 35, 36, 65537, 65537,
                                                 &offset) == flagcxSuccess);
        assert(offset == (size_t(35) * 65537 + 65536) * 8);
        flagcxDevCommInternal dc = {};
        dc.contextCount = 36;
        dc.signalCount = 65537;
        assert(consume(trigger, &dc, 35) == flagcxSuccess);
        assert(postedSignal.signalOffset == offset);
        assert(postedSignal.src == src && postedSignal.dst == dst);
        assert(postedSignal.bytes == bytes && postedSignal.value == 65535);
        assert(postedSignal.srcMr == mr && postedSignal.dstMr == 127 - mr);
      } else {
        assert(trigger.getSignalIdx() == 0);
        assert((trigger.snd & 0xffff) == 0);
      }
    }
  }
  assert(net.enqueueFifoPutValue(0xfedcba98, UINT64_MAX, 23, 127) ==
         flagcxSuccess);
  auto putValue = f.take();
  assert(putValue.getPrim() == flagcxDevicePrimPutValue);
  assert(putValue.getDstOffset() == 0xfedcba98 &&
         putValue.getDstMrIdx() == 127);
  assert(putValue.getValue() == UINT64_MAX);
  assert(flagcxKernelProxyValidateFormat(putValue) == flagcxSuccess);
  assert(net.enqueueFifoTerm(36) == flagcxSuccess);
  auto term = f.take();
  assert(term.getTotalCoops() == 36);
  assert(flagcxKernelProxyValidateFormat(term) == flagcxSuccess);
}

void testPutValueWidth() {
  Fixture f(0);
  f.comm.nRanks = 2;
  f.comm.netOneSidedReady = f.comm.netPutValueReady = 1;
  API::Net net(f.comm, 0);
  API::Window view{};
  view.rawPtr = targetWords + 1;
  view.viewSize = sizeof(uint64_t);
  view.mrBase = reinterpret_cast<uintptr_t>(targetWords);
  view.mrIndex = 0;
  targetWords[0] = 11;
  targetWords[1] = 22;
  targetWords[2] = 33;
  const API::Team world{2, 0, 1};
  const auto none = flagcxDevNet_None{};
  net.putValue(world, 1, view, 0, UINT64_MAX, none, API::CoopThread{}, none,
               flagcxDeviceScopeThread, flagcxDeviceScopeDevice);
  assert(f.fifo[flagcxFifoIdxProduced] == 1);
  flagcxDevCommInternal dc{};
  dc.contextCount = 1;
  assert(consume(f.take(), &dc, 0) == flagcxSuccess);
  assert(valuePosts == 1 && targetWords[0] == 11 &&
         targetWords[1] == UINT64_MAX && targetWords[2] == 33);
}

void testCapacityAndRejections() {
  int count = 0;
  size_t signalBytes = 0, counterBytes = 0;
  for (int nodes : {2, 128, 1024, 8192}) {
    assert(flagcxKernelCompletionLayout(289, 36, nodes, 36, 36, &count,
                                        &signalBytes, &counterBytes));
    assert(count == 289 + 36 * nodes);
    assert(signalBytes == size_t(36) * count * 8);
    assert(counterBytes == size_t(36) * 36 * 8);
  }
  assert(flagcxKernelCompletionLayout(1 << 24, 0, 1, 1 << 24, 36, &count,
                                      &signalBytes, &counterBytes));
  assert(!flagcxKernelCompletionLayout(1 << 24, 1, 1, 1, 36, &count,
                                       &signalBytes, &counterBytes));
  assert(!flagcxKernelCompletionLayout(1, 0, 1, (1 << 24) + 1, 36, &count,
                                       &signalBytes, &counterBytes));
  assert(!flagcxKernelCompletionLayout(-1, 0, 1, 1, 36, &count, &signalBytes,
                                       &counterBytes));
  assert(!flagcxKernelCompletionLayout(1, 1, 0, 1, 36, &count, &signalBytes,
                                       &counterBytes));
  assert(!flagcxKernelCompletionBytes(SIZE_MAX / 8 + 1, 1, &signalBytes));
  assert(!flagcxKernelCompletionBytes(SIZE_MAX / 16, 3, &signalBytes));

  Fixture f(1 << 24); // Counts only; the FIFO itself still occupies one slot.
  API::Net net(f.comm, 35);
  assert(net.enqueueFifoSignal((1 << 24) - 1, 1, 1, 0) == flagcxSuccess);
  auto trigger = f.take();
  assert(trigger.getSignalIdx() == (1 << 24) - 1);
  size_t offset = 0;
  assert(flagcxKernelProxyCompletionOffset(trigger, 35, 36, 1 << 24, 1 << 24,
                                           &offset) == flagcxSuccess);
  assert(offset == (size_t(36) * (1 << 24) - 1) * 8);
  flagcxDevCommInternal dc = {};
  dc.contextCount = 36;
  dc.signalCount = 1 << 24;
  dc.counterCount = 1 << 24;
  assert(net.enqueueFifoPutSignal(0, 4, 4, (1 << 24) - 1, 65535, 1, 127, 127) ==
         flagcxSuccess);
  auto maxFused = f.take();
  assert(maxFused.getSignalIdx() == (1 << 24) - 1);
  assert(consume(maxFused, &dc, 35) == flagcxSuccess);
  assert(postedSignal.signalOffset == offset && postedSignal.value == 65535);
  assert(consume(trigger, nullptr, 0) == flagcxInternalError);
  for (int context : {-1, 36})
    assert(flagcxKernelProxyCompletionOffset(trigger, context, 36, 1 << 24,
                                             1 << 24,
                                             &offset) != flagcxSuccess);
  assert(flagcxKernelProxyCompletionOffset(trigger, 0, 36, 1, 1, &offset) !=
         flagcxSuccess);
  for (int version : {0, 2, 15}) {
    auto bad = trigger;
    bad.trd &= ~(UINT64_C(15) << 32);
    bad.trd |= uint64_t(version) << 32;
    assert(flagcxKernelProxyValidateFormat(bad) != flagcxSuccess);
    assert(consume(bad, &dc, 0) == flagcxInvalidArgument);
    assert(!postedSignal.posted);
    assert(flagcxKernelProxyCompletionOffset(bad, 0, 36, 1 << 24, 1 << 24,
                                             &offset) != flagcxSuccess);
  }
  for (int type : {2, 3}) {
    auto bad = trigger;
    bad.trd |= uint64_t(type) << 24;
    assert(consume(bad, &dc, 0) == flagcxInvalidArgument);
    assert(!postedSignal.posted);
    assert(flagcxKernelProxyCompletionOffset(bad, 0, 36, 1 << 24, 1 << 24,
                                             &offset) != flagcxSuccess);
  }
  auto fusedCounter = trigger;
  fusedCounter.trd &= ~(UINT64_C(15) << flagcxDeviceTriggerOffPrim);
  fusedCounter.trd |= uint64_t(flagcxDevicePrimPutSignal)
                      << flagcxDeviceTriggerOffPrim;
  fusedCounter.trd |= UINT64_C(1) << flagcxDeviceTriggerOffBufferType;
  assert(consume(fusedCounter, &dc, 0) == flagcxInvalidArgument);
  assert(!postedSignal.posted);
  rejectsProducer([&] { net.enqueueFifoSignal(1 << 24, 1, 1, 0); });
  rejectsProducer([&] { net.enqueueFifoSignalValue(-1, UINT64_MAX, 1, 0); });
  rejectsProducer([&] { net.enqueueFifoSignal(0, 1, 1, 2); });
  rejectsProducer(
      [&] { net.enqueueFifoPutSignal(0, 0, 4, 1 << 24, 1, 1, 0, 0); });
  rejectsProducer(
      [&] { net.enqueueFifoPutSignal(0, 0, 4, 0, 65536, 1, 0, 0); });
  rejectsProducer([&] { net.enqueueFifoPut(0, 0, 4, 1, 128, 0); });
}

// Use the production host atomics. Only the platform's device sleep
// instruction needs a CPU equivalent while the single slot is occupied.
struct ThreadPlatform {};
template <>
struct PlatformTraits<ThreadPlatform> : PlatformTraits<DefaultPlatform> {
  struct Intrin : PlatformTraits<DefaultPlatform>::Intrin {
    static constexpr int simtWidth = 64;
    static void spinBackoff(int) { std::this_thread::yield(); }
  };
};
template <>
struct PlatformCompletionWord<ThreadPlatform>
    : PlatformCompletionWord<DefaultPlatform> {};
using ThreadApi = CommTraits<DefaultBackend<ThreadPlatform>>;

// A reusable barrier for two disjoint groups in a single simulated block.
struct Rendezvous {
  std::mutex mutex;
  std::condition_variable cv;
  int arrived = 0, generation = 0;
  void sync(int count) {
    std::unique_lock<std::mutex> lock(mutex);
    int round = generation;
    if (++arrived == count) {
      arrived = 0;
      ++generation;
      cv.notify_all();
    } else {
      cv.wait(lock, [&] { return generation != round; });
    }
  }
};

struct TestGroup {
  Rendezvous *barrier;
  int rank, count;
  int threadRank() const { return rank; }
  int size() const { return count; }
  void sync() { barrier->sync(count); }
};
// Iluvatar exposes a full wave mask even for a multi-wave CoopBlock.
struct MultiWaveBlock {
  Rendezvous *barrier;
  flagcxLaneMask_t laneMask() const { return ~flagcxLaneMask_t{0}; }
  int threadRank() const { return testThread; }
  int size() const { return FLAGCX_BLOCK_DIM_X; }
  void sync() { barrier->sync(size()); }
};

struct SparseGroup {
  Rendezvous *barrier;
  flagcxLaneMask_t laneMask() const { return (testThread & 1) ? 0xaa : 0x55; }
  int threadRank() const { return testThread / 2; }
  int size() const { return 4; }
  void sync() { barrier->sync(size()); }
};

template <class Coop>
void checkTwoSided(Coop coop, const ThreadApi::Net &net,
                   ThreadApi::Window window, flagcxResult_t expected) {
  assert(net.send(coop, window, 0, 1, flagcxUint8, 1) == expected);
  assert(net.recv(coop, window, 0, 1, flagcxUint8, 1) == expected);
  assert(net.term(coop) == expected);
  assert(net.wait(coop) == expected);
  assert(net.send(coop, window, 1, 1, flagcxUint8, 1) == flagcxInvalidArgument);
}

void testMultiWaveBlock() {
  Fixture f;
  ThreadApi::Comm dc{};
  dc.nRanks = 2;
  dc.contextCount = 1;
  dc.fifoBuffers[0] = f.fifo.data();
  f.fifo[flagcxFifoIdxTerminalStatus] = flagcxRemoteError;
  f.fifo[flagcxFifoIdxProducerState] =
      flagcxFifoProducerClosedMask<ThreadApi::CompletionWord>();
  ThreadApi::Net net(dc, 0);
  ThreadApi::Window w{};
  w.rawPtr = targetWords;
  w.viewSize = 1;
  Rendezvous barrier;
  std::vector<std::thread> workers;
  for (int tid = 0; tid < FLAGCX_BLOCK_DIM_X; ++tid) {
    workers.emplace_back([&, tid] {
      testThread = tid;
      MultiWaveBlock block{&barrier};
      checkTwoSided(block, net, w, flagcxRemoteError);
      checkTwoSided(PlatformCoop(block), net, w, flagcxRemoteError);
    });
  }
  for (auto &thread : workers)
    thread.join();
  assert(f.fifo[flagcxFifoIdxProduced] == 0);
}

void testTwoSidedGroups() {
  for (int mode = 0; mode < 4; ++mode) {
    uint64_t queues[2][flagcxFifoIdxData + 3 * 3] = {};
    Rendezvous groups[2];
    for (int i = 0; i < 2; ++i) {
      queues[i][flagcxFifoIdxCapacity] = 3;
      queues[i][flagcxFifoIdxTerminalStatus] =
          i ? flagcxRemoteError : flagcxSystemError;
      queues[i][flagcxFifoIdxProducerState] =
          flagcxFifoProducerClosedMask<ThreadApi::CompletionWord>();
    }
    std::vector<std::thread> workers;
    for (int tid = 0; tid < 8; ++tid) {
      workers.emplace_back([&, tid] {
        testThread = tid;
        const int id = mode == 0 ? 0 : mode == 1 ? tid / 4 : tid % 2;
        ThreadApi::Comm comm{};
        comm.nRanks = 2;
        comm.contextCount = 1;
        comm.fifoBuffers[0] = queues[id];
        ThreadApi::Net net(comm, 0);
        ThreadApi::Window w{};
        w.rawPtr = targetWords;
        w.viewSize = 1;
        auto error = id ? flagcxRemoteError : flagcxSystemError;
        if (mode < 2) {
          int width = mode ? 4 : 8;
          TestGroup group{&groups[id], tid % width, width};
          checkTwoSided(group, net, w, error);
          group.sync();
          if (group.threadRank() == 0) {
            queues[id][flagcxFifoIdxTerminalStatus] = 0;
            queues[id][flagcxFifoIdxProducerState] = 0;
          }
          group.sync();
          assert(net.send(group, w, 0, 1, flagcxUint8, 1) == flagcxSuccess);
          assert(net.recv(group, w, 0, 1, flagcxUint8, 1) == flagcxSuccess);
          assert(net.term(group) == flagcxSuccess);
        } else {
          SparseGroup group{&groups[id]};
          if (mode == 2)
            checkTwoSided(group, net, w, error);
          else
            checkTwoSided(PlatformCoop(group), net, w, error);
        }
      });
    }
    for (auto &thread : workers)
      thread.join();
    for (int i = 0; i < 2; ++i) {
      assert(queues[i][flagcxFifoIdxProduced] ==
             ((mode == 0 && i == 0) || mode == 1 ? 3u : 0u));
    }
  }
}

// Force a terminal transition between the last terminal check and the
// completion load, or after a producer has already reserved a sequence.
static uint64_t *failedQueue;
static bool failOnCompletion;
struct FailingPlatform {};
template <>
struct PlatformTraits<FailingPlatform> : PlatformTraits<DefaultPlatform> {
  struct Atomic : PlatformTraits<DefaultPlatform>::Atomic {
    template <typename T>
    static T load(T *ptr, flagcxDeviceMemoryOrder_t order) {
      const auto index =
          failOnCompletion ? flagcxFifoIdxCompleted : flagcxFifoIdxConsumed;
      if (static_cast<void *>(ptr) == failedQueue + index) {
        failedQueue[flagcxFifoIdxTerminalStatus] = flagcxRemoteError;
        if (failOnCompletion)
          failedQueue[flagcxFifoIdxCompleted] =
              failedQueue[flagcxFifoIdxProduced];
      }
      return PlatformTraits<DefaultPlatform>::Atomic::load(ptr, order);
    }
  };
};
template <>
struct PlatformCompletionWord<FailingPlatform>
    : PlatformCompletionWord<DefaultPlatform> {};

void testTwoSidedTerminal() {
  using A = CommTraits<DefaultBackend<FailingPlatform>>;
  uint64_t fifo[flagcxFifoIdxData + 3] = {};
  failedQueue = fifo;
  fifo[flagcxFifoIdxCapacity] = 1;
  A::Comm dc{};
  dc.contextCount = 1;
  dc.fifoBuffers[0] = fifo;
  A::Net net(dc, 0);
  failOnCompletion = false;
  assert(net.term(A::CoopThread{}) == flagcxRemoteError);
  assert(fifo[flagcxFifoIdxProduced] == 1 && !fifo[flagcxFifoIdxProducerState]);
  assert(!fifo[flagcxFifoIdxData + 2]);
  fifo[flagcxFifoIdxTerminalStatus] = 0;
  failOnCompletion = true;
  assert(net.wait(A::CoopThread{}) == flagcxRemoteError);
  assert(fifo[flagcxFifoIdxCompleted] == 1);
}

// Four ranks model two nodes with two rails. Only the transport is simulated:
// the Default barriers publish real FIFO requests and wait on real signal and
// shadow buffers. The proxy must send each signal to the same rail.
void testProxyBarriers() {
  constexpr int ranks = 4, rounds = 16;
  uint64_t fifo[ranks][2][flagcxFifoIdxData + 3] = {};
  uint64_t signals[ranks][8] = {}, shadows[ranks][8] = {};
  uint64_t inbox[ranks][4] = {}, epochs[ranks][2] = {};
  uint64_t *peers[ranks] = {inbox[0], inbox[1], inbox[2], inbox[3]};
  uint64_t tickets[rounds][ranks] = {};
  int entered[rounds] = {};
  std::thread workers[ranks];
  using Coop = ThreadApi::CoopThread;
  using Inter = ThreadApi::Barrier<flagcxTeamTagInter, Coop>;
  using World = ThreadApi::Barrier<flagcxTeamTagWorld, Coop>;
  for (auto &pair : fifo)
    for (auto &queue : pair)
      queue[flagcxFifoIdxCapacity] = 1;

  for (int rank = 0; rank < ranks; ++rank) {
    workers[rank] = std::thread([&, rank] {
      ThreadApi::Comm dc{};
      dc.nRanks = ranks;
      dc.rank = rank;
      dc.intraSize = dc.nTeamRanks = dc.nBarriers = dc.interBarrierCount = 2;
      dc.intraRank = rank % 2;
      dc.teamRank = rank / 2;
      dc.nInterPeers = 1;
      dc.barrierPeers = peers + (rank / 2) * 2;
      dc.epochBuffer = epochs[rank];
      dc.signalBuffer = signals[rank];
      dc.shadowBuffer = shadows[rank];
      dc.signalCount = 4;
      dc.contextCount = 2;
      for (int c = 0; c < 2; ++c)
        dc.fifoBuffers[c] = fifo[rank][c];
      for (int r = 0; r < rounds; ++r) {
        const int index = r % 2, context = (r / 2) % 2;
        const bool world = (r / 4) % 2;
        const int late = (r + r / 4) % ranks;
        if (rank == late) {
          while (__atomic_load_n(&entered[r], __ATOMIC_ACQUIRE) < ranks - 1)
            std::this_thread::yield();
        }
        const uint64_t tag = uint64_t(r + 1) << 32;
        __atomic_store_n(&tickets[r][rank], tag + rank, __ATOMIC_RELEASE);
        __atomic_fetch_add(&entered[r], 1, __ATOMIC_RELEASE);
        ThreadApi::Net net(dc, context);
        if (world) {
          World(Coop{}, flagcxTeamTagWorld{}, net, dc, index, false, 1).sync();
        } else {
          Inter(Coop{}, net, dc, ThreadApi::Team{2, rank / 2, 2}, index, 1)
              .sync();
        }
        for (int peer = 0; peer < ranks; ++peer) {
          if (!world && peer % 2 != rank % 2)
            continue;
          auto actual = __atomic_load_n(&tickets[r][peer], __ATOMIC_ACQUIRE);
          if (actual != tag + peer)
            fprintf(stderr,
                    "rank=%d peer=%d world=%d round=%d index=%d context=%d "
                    "expected=%" PRIu64 " actual=%" PRIu64 "\n",
                    rank, peer, world, r, index, context, tag + peer, actual);
          assert(actual == tag + peer);
        }
      }
    });
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  for (int posted = 0; posted < ranks * rounds;) {
    assert(std::chrono::steady_clock::now() < deadline);
    for (int rank = 0; rank < ranks; ++rank) {
      for (int c = 0; c < 2; ++c) {
        auto *queue = fifo[rank][c];
        flagcxDeviceTrigger msg{};
        auto status = dequeue(queue, &msg);
        if (status == flagcxInProgress)
          continue;
        assert(status == flagcxSuccess &&
               msg.getPrim() == flagcxDevicePrimSignal);
        assert(msg.getPeerRank() == unsigned(rank ^ 2));
        assert(msg.getSignalIdx() < 4 && msg.getSignalValue() == 1);
        __atomic_fetch_add(&signals[rank ^ 2][4 * c + msg.getSignalIdx()], 1,
                           __ATOMIC_RELEASE);
        flagcxFifoReleaseConsumed(queue);
        __atomic_fetch_add(flagcxFifoControlPtr(queue, flagcxFifoIdxCompleted),
                           1, __ATOMIC_RELEASE);
        ++posted;
      }
    }
  }
  for (auto &worker : workers)
    worker.join();
  for (int rank = 0; rank < ranks; ++rank) {
    for (int slot = 0; slot < 8; ++slot)
      assert(shadows[rank][slot] == (slot % 2 == rank / 2 ? 0u : 4u));
    assert(epochs[rank][0] == 4 && epochs[rank][1] == 4);
  }
}

// Exercise the same logical slot through the Direct and FIFO completion
// paths. Only the CPU proxy owns proxy[], including on 64-bit platforms.
static void testMixedCompletions() {
  Fixture f(2);
  f.comm.contextCount = 2;
  // The routing decision must gate both word widths even while IPC remains
  // mapped for cleanup. A local counter is independent of this choice.
  f.comm.intraSize = 1;
  API::CompletionWord signal = 0;
  API::CompletionWord *peers[] = {&signal};
#ifdef FLAGCX_FIFO_TEST_WORD32
  f.comm.directSignalPeerPtrs = peers;
#else
  f.comm.signalPeerPtrs = peers;
#endif
  f.comm.useP2pSignals = 1;
  assert(f.comm.p2pSignalSupport(0));
  f.comm.useP2pSignals = 0;
  assert(!f.comm.p2pSignalSupport(0));
  API::CompletionWord direct[] = {77, 77, 77, 9};
  uint64_t proxy[] = {51, 51, 51, 4};
  f.comm.directCounterBuffer = direct;
  f.comm.counterBuffer = proxy;
  API::Net net(f.comm, 3); // wraps to context 1
  flagcxDevCommInternal dc{};
  dc.counterCount = dc.contextCount = 2;
  dc.counterBuffer = proxy;
  assert(net.getCounterPtr(1) == direct + 3);
  assert(!net.getCounterPtr(2) && !net.getCounterPtr(UINT32_MAX));
  for (int i = 0; i < 7; ++i) {
    applyPutActions(net, 0, flagcxDevNet_None{}, flagcxDevNet_CounterInc{1});
    assert(net.enqueueFifoSignal(1, 1, 0, 1) == flagcxSuccess);
    assert(consume(f.take(), &dc, 1) == flagcxSuccess);
    assert(net.proxyReadCounter(1, API::completionBits,
                                flagcxDeviceMemoryOrderAcquire) ==
           uint64_t(13 + 2 * (i + 1)));
  }
  API::CoopThread coop{};
  net.proxyFlush(coop, flagcxDeviceMemoryOrderRelaxed);
  assert(direct[3] == 16 && proxy[3] == 11);
  net.proxyResetCounter(1);
  assert(!direct[3] && !proxy[3]);
  for (int i = 0; i < 3; ++i)
    assert(direct[i] == 77 && proxy[i] == 51);
}

int main() {
  static_assert(sizeof(flagcxDeviceTrigger) == 24,
                "FIFO entry must stay 24 bytes");
  testMixedCompletions();
  testWireAndContextIsolation();
  testEmptyProxyTransfers();
  testTransfersAndUnchangedPrimitives();
  testPutValueWidth();
  testCapacityAndRejections();
  testTwoSidedTerminal();
  testTwoSidedGroups();
  testMultiWaveBlock();
  testProxyBarriers();
  std::printf("FIFO v1: 24-bit IDs, 36 contexts, bounds/isolation, %zu-bit "
              "controls and 2x2 barriers PASS\n",
              sizeof(API::CompletionWord) * 8);
}
