#pragma once

#include "fixture.hpp"

// Exercise normal P2P first, then the same keys inside a multi-peer batch.
void testCommunicationKeys(bool aliasStreams) {
  using namespace c10d;
  ready = false;
  auto pg = c10::make_intrusive<flagcxBackend>(c10::make_intrusive<HashStore>(),
                                               0, 3);
  std::vector<at::Tensor> values{tensor()};
  std::vector<EventUse> trace;
  eventTrace = &trace;
  pg->send(values, 1, 0);
  auto peer1Native = lastSendStream;
  auto input1 = trace.at(0);
  auto peer1 = trace.at(1);
  assert(input1.record && input1.stream == currentStream);
  assert(!peer1.record && peer1.event == input1.event);
  trace.clear();
  pg->recv(values, 1, 0);
  assert(lastRecvStream == peer1Native && trace.at(0).event == input1.event);

  // The mock pool cycles through four streams. Exercise pool wraparound
  // while both communicator entries are live.
  if (aliasStreams)
    poolIndex += 3;
  trace.clear();
  pg->recv(values, 2, 0);
  auto peer2Native = lastRecvStream;
  auto peer2 = trace.at(1);
  assert(!peer2.record && peer2.event != input1.event);
  assert((peer2.stream == peer1.stream) == aliasStreams);
  assert((peer2Native == peer1Native) == aliasStreams);

  auto before = initCalls.load();
  pg->startCoalescing();
  pg->recv(values, 2, 0);
  pg->send(values, 1, 0);
  trace.clear();
  auto batch = pg->endCoalescing();
  assert(initCalls == before && lastSendStream == peer1Native &&
         lastRecvStream == peer2Native);
  if (!aliasStreams) {
    assert(trace.at(0).record && trace[0].stream == peer2.stream);
    assert(!trace.at(1).record && trace[1].event == trace[0].event &&
           trace[1].stream == peer1.stream);
  }
  for (size_t i = aliasStreams ? 0 : 2; i < trace.size(); ++i)
    assert(trace[i].record && trace[i].stream == peer1.stream);
  assert(trace.size() >= (aliasStreams ? 2 : 4)); // Work and Future fences
  auto workEvent = trace[trace.size() - 2].event;
  auto futureEvent = trace.back().event;
  trace.clear();
  batch->wait();
  assert(!trace.at(0).record && trace[0].event == workEvent &&
         trace[0].stream == currentStream);
  trace.clear();
  batch->getFuture()->wait();
  assert(!trace.at(0).record && trace[0].event == futureEvent &&
         trace[0].stream == currentStream);
  ready = true;
  eventTrace = nullptr;

  assert(pg->getSequenceNumberForGroup() == 0); // P2P is rank-local.
  pg->allreduce(values);
  assert(pg->getSequenceNumberForGroup() == 1);
  assert(lastAllreduceStream != peer1Native &&
         lastAllreduceStream != peer2Native);
  pg->shutdown();
}

static void testBlockingSyncCollective() {
  using namespace c10d;
  auto pg = c10::make_intrusive<flagcxBackend>(c10::make_intrusive<HashStore>(),
                                               0, 1);
  std::vector<at::Tensor> values{tensor()};
  AllreduceOptions sync;
  sync.asyncOp = false;
  const auto previous = currentStream;
  exportNullDefault = true;
  setenv("FLAGCX_BLOCKING_WAIT", "1", 1);
  for (int caller : {31, 0}) {
    currentStream = caller;
    ready = false;
    // A mistaken host wait would make the second caller query complete
    // the operation, so the regression fails without hanging the test.
    BarrierProbe probe;
    barrierProbe = &probe;
    std::vector<EventUse> trace;
    eventTrace = &trace;
    assert(!pg->allreduce(values, sync));
    eventTrace = nullptr;
    barrierProbe = nullptr;
    assert(!ready && currentStream == caller);
    auto stream = flagcxTorchRuntime::current(values[0].device());
    if (caller || flagcxTorchRuntime::nullDefaultHandle(stream)) {
      assert(probe.callerQueries == 0);
      assert(trace.size() == 1 && trace[0].record && trace[0].stream == caller);
    } else {
      // The pool fallback polls once before ordering the caller.
      assert(probe.callerQueries == 1);
      assert(trace.size() == 4 && trace[2].record && trace[2].stream != caller);
      assert(!trace[3].record && trace[3].stream == caller &&
             trace[3].event == trace[2].event);
    }
    ready = true;
  }
  unsetenv("FLAGCX_BLOCKING_WAIT");
  exportNullDefault = false;
  currentStream = previous;
  pg->shutdown();
}

static void testDefaultStreamFallback() {
  using namespace c10d;
  auto pg = c10::make_intrusive<flagcxBackend>(c10::make_intrusive<HashStore>(),
                                               0, 1);
  std::vector<at::Tensor> values{tensor()};
  AllreduceOptions sync;
  sync.asyncOp = false;
  // Never substitute a pool stream for an invalid side stream, or wrap a
  // null pool handle when the default stream itself cannot be wrapped.
  exportNullHandle = true;
  const int before = copies;
  for (int caller : {31, 0}) {
    currentStream = caller;
    bool rejected = false;
    try {
      pg->allreduce(values, sync);
    } catch (const c10::Error &error) {
      rejected = std::string(error.what_without_backtrace())
                     .find(caller ? "requested current" : "requested pool") !=
                 std::string::npos;
    }
    assert(rejected && copies == before);
  }
  exportNullHandle = false;
  currentStream = 0;
  exportNullDefault = true;
  ready = false;
  std::vector<EventUse> trace;
  eventTrace = &trace;
  void *inputEvent = nullptr;
  for (int i = 0; i < 2; ++i) {
    trace.clear();
    assert(!pg->allreduce(values, sync));
    assert(!ready && currentStream == 0 && copies == before + 1);
    assert(trace.size() == 4 && lastAllreduceStream);
    const auto pool = trace[1].stream;
    assert(pool != 0 &&
           lastAllreduceStream == reinterpret_cast<void *>(4096 + pool));
    assert(trace[0].record && trace[0].stream == 0);
    assert(!trace[1].record && trace[1].event == trace[0].event);
    assert(trace[2].record && trace[2].stream == pool);
    assert(!trace[3].record && trace[3].stream == 0 &&
           trace[3].event == trace[2].event);
    if (i == 0)
      inputEvent = trace[0].event;
    assert(inputEvent == trace[0].event && inputEvent != trace[2].event);
  }
  const auto pool = trace[1].stream;
  trace.clear();
  AllreduceCoalescedOptions coalesced;
  coalesced.asyncOp = false;
  assert(!pg->allreduce_coalesced(values, coalesced));
  assert(trace.size() == 4 && trace[0].event == inputEvent);
  assert(trace[2].record && trace[2].stream == pool && !trace[3].record &&
         trace[3].stream == 0 && trace[2].event == trace[3].event);

  // Async uses the same channel without making the caller wait on return.
  trace.clear();
  auto async = pg->allreduce(values);
  assert(async && copies == before + 1 && trace.at(0).event == inputEvent);
  for (const auto &use : trace)
    assert(use.record || use.stream == pool);
  async->blockCurrentStream();
  assert(!trace.back().record && trace.back().stream == 0);

  // Grouped children defer the reverse edge until the batch is consumed.
  const auto sequence = pg->getSequenceNumberForGroup();
  trace.clear();
  pg->startCoalescing();
  auto first = pg->allreduce(values, sync);
  auto second = pg->allreduce(values);
  assert(trace.size() == 4 && trace[0].event == inputEvent &&
         trace[2].event == inputEvent && groupDepth == 1);
  auto batch = pg->endCoalescing();
  assert(pg->getSequenceNumberForGroup() == sequence + 1);
  assert(groupDepth == 0 && !first && second->getFuture() &&
         batch->getFuture());
  assert(trace.at(4).record && trace[4].stream == pool);
  for (const auto &use : trace)
    assert(use.record || use.stream == pool);
  assert(batch->wait());
  assert(!trace.back().record && trace.back().stream == 0 &&
         trace.back().event == trace[4].event && !ready);

  // Switching from the fallback to a direct caller closes the prefix.
  trace.clear();
  pg->startCoalescing();
  auto prefix = pg->allreduce(values, sync);
  currentStream = 31;
  auto suffix = pg->allreduce(values, sync);
  assert(trace.at(2).record && trace[2].stream == pool);
  assert(!trace.back().record && trace.back().stream == 31 &&
         trace.back().event == trace[2].event);
  batch = pg->endCoalescing();
  assert(!prefix && !suffix && batch->getFuture() && batch->wait());
  assert(pg->getSequenceNumberForGroup() == sequence + 2);
  assert(currentStream == 31 && !ready);
  ready = true;
  eventTrace = nullptr;
  pg->shutdown();
  exportNullDefault = false;
  currentStream = 31;
}
