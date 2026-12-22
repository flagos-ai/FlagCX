#include "adaptor.h"
#include "proxy.h"
#include "transport.h"
#include <gtest/gtest.h>
#include <map>
#include <memory>

namespace {
struct CompletionState {
  bool start = true;
  bool original = false;
  bool cleanupReady = false;
  int counter = 1;
  int subtractions = 0;
  int progress = 0;
  int releases = 0;
  flagcxResult_t eventResult = flagcxSuccess;
};

struct PendingNotification final : flagcxSemaphore {
  CompletionState &state;
  explicit PendingNotification(CompletionState &state) : state(state) {}
  flagcxEvent_t getEvent() override { return nullptr; }
  void signalStart() override { state.start = true; }
  void *getSignals() override { return nullptr; }
  void addCounter(int = 0) override { ++state.counter; }
  void subCounter(int = 0) override {
    --state.counter;
    ++state.subtractions;
  }
  int getCounter() override { return state.counter; }
  int pollStart(int = 0, int = 0) override { return state.start; }
  int pollEnd() override {
    recordNotificationError(state.eventResult);
    return state.counter == 0 && state.original &&
           state.eventResult == flagcxSuccess;
  }
  void wait() override {}
  flagcxResult_t release() override {
    if (!pollEnd() || !state.cleanupReady)
      return flagcxInProgress;
    ++state.releases;
    return flagcxSuccess;
  }
};

class ProxyRetirement : public ::testing::TestWithParam<bool> {
protected:
  inline static ProxyRetirement *active;
  flagcxDeviceAdaptor fake = {};
  flagcxDeviceAdaptor *saved = nullptr;
  std::unique_ptr<flagcxProxyState> state;
  flagcxProxyOps::consPeer peer = {};
  flagcxProxyConnection connection = {};
  flagcxTransportComm transport = {};
  uint32_t abort = 0;
  CompletionState first, second;
  std::map<flagcxEvent_t, flagcxResult_t> copyResults;
  int copyToken = 0;
  struct Request {
    int done = 0;
    int queries = 0;
    flagcxResult_t result = flagcxSuccess;
  } request;
  flagcxNetAdaptor net = {};
  sendNetResources sendResources = {};
  recvNetResources recvResources = {};

  void SetUp() override {
    active = this;
    saved = deviceAdaptor;
    deviceAdaptor = &fake;
    fake.eventQuery = [](flagcxEvent_t event) {
      return active->copyResults[event];
    };
    state.reset(new flagcxProxyState{});
    state->abortFlag = &abort;
    connection.send = GetParam();
    connection.tcomm = &transport;
    net.test = [](void *opaque, int *done, int *) {
      auto *request = static_cast<Request *>(opaque);
      ++request->queries;
      *done = request->done;
      return request->result;
    };
    sendResources.netAdaptor = recvResources.netAdaptor = &net;
    transport.progressProxyOp = [](flagcxProxyConnection *, flagcxProxyOp *op) {
      if (op->args.done)
        return flagcxSuccess;
      auto *sem = static_cast<PendingNotification *>(op->args.semaphore.get());
      if (sem->pollStart(op->args.opId, op->args.step)) {
        ++sem->state.progress;
        sem->subCounter(op->args.opId);
        op->args.done = 1;
      }
      return flagcxSuccess;
    };
  }

  auto &queue() { return GetParam() ? peer.sendQueue : peer.recvQueue; }

  flagcxProxyOp *enqueue(CompletionState &completion) {
    auto *op = new flagcxProxyOp{};
    op->connection = &connection;
    op->args.semaphore = std::make_shared<PendingNotification>(completion);
    op->retirementCounted = true;
    ++state->pendingTransportOps;
    flagcxIntruQueueEnqueue(&queue(), op);
    state->consProgChannelHead = &state->proxyOps[0];
    state->proxyOps[0].consProgPeerHead = &peer;
    return op;
  }

  void progress() {
    int idle = 1;
    EXPECT_EQ(flagcxProxyProgressOps(state.get(), &idle), flagcxSuccess);
    if (state->pendingTransportOps != 0) {
      EXPECT_EQ(idle, 0);
    }
  }

  void checkSharedCancellation(bool preserveErrors) {
    // B finishes its transport before A cancels their shared notification.
    auto *completed = enqueue(first);
    enqueue(second);
    auto failed = std::make_unique<flagcxProxyState>();
    uint32_t failedAbort = 0;
    failed->abortFlag = &failedAbort;
    flagcxIntruQueue<flagcxProxyOp, &flagcxProxyOp::next> failedQueue = {};
    auto *op = new flagcxProxyOp{};
    op->connection = &connection;
    op->args.semaphore = completed->args.semaphore;
    op->args.semaphore->addCounter();
    op->retirementCounted = true;
    failed->pendingTransportOps = 1;
    flagcxIntruQueueEnqueue(&failedQueue, op);
    std::weak_ptr<flagcxSemaphore> owner = completed->args.semaphore;

    progress();
    EXPECT_EQ(state->deferredRelayOps, completed);
    EXPECT_EQ(state->asyncResult, flagcxSuccess);
    EXPECT_EQ(flagcxProxyFailProgressQueue(failed.get(), &failedQueue,
                                           flagcxRemoteError),
              flagcxRemoteError);
    EXPECT_EQ(failed->asyncResult, flagcxRemoteError);
    EXPECT_EQ(failedAbort, 1u);
    EXPECT_TRUE(completed->args.semaphore->isCancelled());
    EXPECT_EQ(first.counter, 0);
    EXPECT_EQ(first.subtractions, 2);

    if (preserveErrors) {
      flagcxProxyRecordAsyncError(state.get(), flagcxSystemError);
      state->workerCleanupResult = flagcxInternalError;
    }
    for (int i = 0; i < 3; ++i)
      progress();
    EXPECT_EQ(state->asyncResult,
              preserveErrors ? flagcxSystemError : flagcxRemoteError);
    EXPECT_EQ(state->workerCleanupResult,
              preserveErrors ? flagcxInternalError : flagcxRemoteError);
    EXPECT_EQ(abort, 1u);
    EXPECT_EQ(second.progress, 0);
    EXPECT_EQ(second.subtractions, 1);
    EXPECT_FALSE(owner.expired());
    EXPECT_EQ(first.releases, 0);
    EXPECT_EQ(state->pendingTransportOps, 2u);

    // Draining A drops its reference; B retains the shared notification until
    // its resource cleanup succeeds.
    first.original = true;
    second.original = second.cleanupReady = true;
    int idle = 1;
    EXPECT_EQ(flagcxProxyProgressOps(failed.get(), &idle), flagcxSuccess);
    EXPECT_EQ(failed->pendingTransportOps, 0u);
    EXPECT_EQ(failed->deferredRelayOps, nullptr);
    progress();
    EXPECT_FALSE(owner.expired());
    EXPECT_EQ(first.releases, 0);
    EXPECT_EQ(state->pendingTransportOps, 1u);
    first.cleanupReady = true;
    progress();
    progress();
    EXPECT_TRUE(owner.expired());
    EXPECT_EQ(first.releases, 1);
    EXPECT_EQ(first.subtractions, 2);
    EXPECT_EQ(second.releases, 1);
    EXPECT_EQ(state->pendingTransportOps, 0u);
    EXPECT_EQ(state->asyncResult,
              preserveErrors ? flagcxSystemError : flagcxRemoteError);
  }

  void TearDown() override {
    for (auto &entry : copyResults)
      entry.second = flagcxSuccess;
    request.done = 1;
    request.result = flagcxSuccess;
    first.eventResult = second.eventResult = flagcxSuccess;
    first.start = first.original = first.cleanupReady = true;
    second.start = second.original = second.cleanupReady = true;
    flagcxProxyFailProgressQueue(state.get(), &queue(), flagcxRemoteError);
    progress();
    EXPECT_EQ(state->deferredRelayOps, nullptr);
    EXPECT_EQ(state->pendingTransportOps, 0u);
    deviceAdaptor = saved;
  }
};

TEST_P(ProxyRetirement, PendingNotificationDoesNotBlockStartedSuccessor) {
  auto *old = enqueue(first);
  second.start = false;
  auto *next = enqueue(second);
  std::weak_ptr<flagcxSemaphore> owner = old->args.semaphore;
  progress();
  EXPECT_EQ(flagcxIntruQueueHead(&queue()), next);
  EXPECT_EQ(state->deferredRelayOps, old);
  EXPECT_FALSE(owner.expired());
  EXPECT_EQ(first.subtractions, 1);
  EXPECT_EQ(first.releases, 0);
  EXPECT_EQ(state->pendingTransportOps, 2u);

  progress();
  EXPECT_EQ(second.progress, 0);
  second.start = true;
  progress();
  EXPECT_EQ(second.progress, 1);
  EXPECT_TRUE(flagcxIntruQueueEmpty(&queue()));
  EXPECT_EQ(first.releases, 0);
  EXPECT_EQ(state->pendingTransportOps, 2u);

  first.original = true;
  progress();
  EXPECT_FALSE(owner.expired());
  EXPECT_EQ(first.releases, 0);
  first.cleanupReady = true;
  progress();
  EXPECT_TRUE(owner.expired());
  EXPECT_EQ(first.releases, 1);
  EXPECT_EQ(first.subtractions, 1);
  EXPECT_EQ(state->pendingTransportOps, 1u);
  second.original = second.cleanupReady = true;
  progress();
  EXPECT_EQ(state->pendingTransportOps, 0u);
  EXPECT_EQ(second.releases, 1);
}

TEST_P(ProxyRetirement, NativeCopyMustRetireBeforeItsPooledEventIsReused) {
  auto *old = enqueue(first);
  auto *next = enqueue(second);
  auto event = reinterpret_cast<flagcxEvent_t>(&copyToken);
  old->args.pendingCopyEvents[0] = event;
  copyResults[event] = flagcxInProgress;
  progress();
  EXPECT_EQ(flagcxIntruQueueHead(&queue()), old);
  EXPECT_EQ(state->deferredRelayOps, nullptr);
  EXPECT_EQ(second.progress, 0);

  copyResults[event] = flagcxSuccess;
  progress();
  EXPECT_EQ(flagcxIntruQueueHead(&queue()), next);
  EXPECT_EQ(old->args.pendingCopyEvents[0], nullptr);
  // A subsequent transport can now rerecord this connection-owned event.
  copyResults[event] = flagcxInProgress;
  progress();
  EXPECT_EQ(second.progress, 1);
  EXPECT_EQ(state->asyncResult, flagcxSuccess);
  first.original = first.cleanupReady = true;
  progress();
  EXPECT_EQ(first.releases, 1);
}

TEST_P(ProxyRetirement, NativeRequestMustRetireBeforeSuccessorCanProgress) {
  connection.transport = TRANSPORT_NET;
  connection.transportResources = GetParam()
                                      ? static_cast<void *>(&sendResources)
                                      : static_cast<void *>(&recvResources);
  auto *old = enqueue(first);
  auto *next = enqueue(second);
  old->args.subs[0].requests[0] = &request;
  progress();
  EXPECT_EQ(flagcxIntruQueueHead(&queue()), old);
  EXPECT_EQ(second.progress, 0);
  EXPECT_GT(request.queries, 0);
  request.done = 1;
  progress();
  EXPECT_EQ(flagcxIntruQueueHead(&queue()), next);
  EXPECT_EQ(old->args.subs[0].requests[0], nullptr);
  int queries = request.queries;
  progress();
  EXPECT_EQ(second.progress, 1);
  EXPECT_EQ(request.queries, queries);
}

TEST_P(ProxyRetirement, PendingSlotDoesNotHideLaterErrorOrCompletion) {
  connection.transport = TRANSPORT_NET;
  connection.transportResources = GetParam()
                                      ? static_cast<void *>(&sendResources)
                                      : static_cast<void *>(&recvResources);
  auto *op = enqueue(first);
  Request failed{1, 0, flagcxRemoteError};
  Request completed{1, 0, flagcxSuccess};
  op->args.subs[0].requests[0] = &request;
  op->args.subs[1].requests[0] = &failed;
  op->args.subs[2].requests[0] = &completed;
  progress();
  EXPECT_EQ(state->asyncResult, flagcxRemoteError);
  EXPECT_GT(request.queries, 0);
  EXPECT_EQ(failed.queries, 1);
  EXPECT_EQ(completed.queries, 1);
  EXPECT_EQ(op->args.subs[1].requests[0], nullptr);
  EXPECT_EQ(op->args.subs[2].requests[0], nullptr);
  request.done = 1;
  first.original = first.cleanupReady = true;
  progress();
  EXPECT_EQ(failed.queries, 1);
  EXPECT_EQ(completed.queries, 1);
  EXPECT_EQ(state->pendingTransportOps, 0u);
}

TEST_P(ProxyRetirement, NativeCopyErrorAbortsSuccessorsAndRetainsOwner) {
  auto *old = enqueue(first);
  enqueue(second);
  auto event = reinterpret_cast<flagcxEvent_t>(&copyToken);
  old->args.pendingCopyEvents[0] = event;
  copyResults[event] = flagcxUnhandledDeviceError;
  progress();
  EXPECT_EQ(state->asyncResult, flagcxUnhandledDeviceError);
  EXPECT_EQ(abort, 1u);
  EXPECT_EQ(second.progress, 0);
  EXPECT_NE(state->deferredRelayOps, nullptr);
  EXPECT_EQ(first.releases, 0);
}

TEST_P(ProxyRetirement, NativeRequestErrorIsNotHiddenByDone) {
  connection.transport = TRANSPORT_NET;
  connection.transportResources = GetParam()
                                      ? static_cast<void *>(&sendResources)
                                      : static_cast<void *>(&recvResources);
  auto *old = enqueue(first);
  enqueue(second);
  old->args.subs[0].requests[0] = &request;
  request.done = 1;
  request.result = flagcxRemoteError;
  progress();
  EXPECT_EQ(state->asyncResult, flagcxRemoteError);
  EXPECT_EQ(abort, 1u);
  EXPECT_EQ(second.progress, 0);
}

TEST_P(ProxyRetirement, UncertainCopyCannotAdmitSuccessor) {
  auto *old = enqueue(first);
  enqueue(second);
  old->args.copyUncertain = true;
  progress();
  EXPECT_EQ(state->asyncResult, flagcxUnhandledDeviceError);
  EXPECT_EQ(second.progress, 0);
  EXPECT_EQ(first.releases, 0);
  old->args.copyUncertain = false; // Later device drain establishes safety.
}

TEST_P(ProxyRetirement, UncertainRequestCannotAdmitSuccessor) {
  auto *old = enqueue(first);
  enqueue(second);
  old->args.nativeUncertain = true;
  progress();
  EXPECT_EQ(state->asyncResult, flagcxUnhandledDeviceError);
  EXPECT_EQ(second.progress, 0);
  EXPECT_EQ(first.releases, 0);
  old->args.nativeUncertain = false;
}

TEST_P(ProxyRetirement, DeferredNotificationFailureAbortsActiveSuccessor) {
  auto *old = enqueue(first);
  enqueue(second);
  std::weak_ptr<flagcxSemaphore> owner = old->args.semaphore;
  progress();
  first.eventResult = flagcxUnhandledDeviceError;
  progress();
  EXPECT_EQ(state->asyncResult, flagcxUnhandledDeviceError);
  EXPECT_EQ(state->workerCleanupResult, flagcxUnhandledDeviceError);
  EXPECT_EQ(abort, 1u);
  EXPECT_EQ(second.progress, 0);
  EXPECT_FALSE(owner.expired());
  EXPECT_EQ(first.releases, 0);
}

TEST_P(ProxyRetirement, FailureAlsoCancelsPreviouslyDeferredNotifications) {
  auto *old = enqueue(first);
  second.start = false;
  enqueue(second);
  progress();
  EXPECT_EQ(state->deferredRelayOps, old);
  flagcxProxyFailProgressQueue(state.get(), &queue(), flagcxRemoteError);
  progress();
  EXPECT_TRUE(old->args.semaphore->isCancelled());
  EXPECT_EQ(state->asyncResult, flagcxRemoteError);
  EXPECT_EQ(second.progress, 0);
  EXPECT_EQ(first.releases, 0);
  EXPECT_EQ(first.subtractions, 1);
  EXPECT_EQ(second.subtractions, 1);
}

TEST_P(ProxyRetirement,
       CancelledSharedNotificationReachesDeferredCommunicator) {
  checkSharedCancellation(false);
}

TEST_P(ProxyRetirement, SharedCancellationPreservesExistingErrors) {
  checkSharedCancellation(true);
}

TEST_P(ProxyRetirement, SharedSemaphoreLivesUntilLastOwnerAndCleanupComplete) {
  auto *old = enqueue(first);
  auto *next = enqueue(second);
  next->args.semaphore = old->args.semaphore;
  old->args.semaphore->addCounter();
  std::weak_ptr<flagcxSemaphore> owner = old->args.semaphore;
  progress();
  progress();
  EXPECT_TRUE(flagcxIntruQueueEmpty(&queue()));
  EXPECT_EQ(first.subtractions, 2);
  EXPECT_EQ(first.counter, 0);
  EXPECT_FALSE(owner.expired());
  first.original = true;
  progress();
  EXPECT_FALSE(owner.expired());
  EXPECT_EQ(first.releases, 0);
  EXPECT_EQ(state->pendingTransportOps, 1u);
  first.cleanupReady = true;
  progress();
  EXPECT_TRUE(owner.expired());
  EXPECT_EQ(first.releases, 1);
  EXPECT_EQ(state->pendingTransportOps, 0u);
  progress();
  EXPECT_EQ(first.releases, 1);
}

TEST_P(ProxyRetirement, DeferredOwnersPreventPrematureTransportReadiness) {
  flagcxHeteroComm comm = {};
  comm.proxyState = state.get();
  enqueue(first);
  progress();
  EXPECT_TRUE(flagcxIntruQueueEmpty(&queue()));
  EXPECT_EQ(flagcxProxyTransportReady(&comm), flagcxInProgress);
  first.original = true;
  progress();
  EXPECT_EQ(flagcxProxyTransportReady(&comm), flagcxInProgress);
  first.cleanupReady = true;
  progress();
  EXPECT_EQ(flagcxProxyTransportReady(&comm), flagcxSuccess);
}

INSTANTIATE_TEST_SUITE_P(Directions, ProxyRetirement, ::testing::Bool());
} // namespace
