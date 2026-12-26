#include "p2p_activity.h"
#include "p2p_listener.h"
#include "p2p_mr_owners.h"
#include "p2p_scheduler.h"
#include "p2p_worker_affinity.h"
#include <chrono>
#include <future>
#include <gtest/gtest.h>
#include <thread>

namespace {

#ifdef __linux__
TEST(P2pIsolation, WorkerLocalCpusRejectsInvalidOrOversizedMasks) {
  cpu_set_t mask;
  ASSERT_TRUE(flagcxP2pAffinity::parseLocalCpus("2,00000005\n", &mask));
  EXPECT_EQ(CPU_COUNT(&mask), 3);
  EXPECT_TRUE(CPU_ISSET(0, &mask));
  EXPECT_TRUE(CPU_ISSET(2, &mask));
  EXPECT_TRUE(CPU_ISSET(33, &mask));
  for (const char *invalid : {"", "0", "1,", "1,,1", "100000000", "zz"}) {
    EXPECT_FALSE(flagcxP2pAffinity::parseLocalCpus(invalid, &mask));
  }
  std::string overflow = "1";
  for (size_t i = 0; i < CPU_SET_N_U32; ++i)
    overflow += ",1";
  EXPECT_FALSE(flagcxP2pAffinity::parseLocalCpus(overflow.c_str(), &mask));
}

TEST(P2pIsolation, WorkerAffinityUsesAllAllowedNicLocalCpus) {
  using namespace flagcxP2pAffinity;
  cpu_set_t inherited, local;
  ASSERT_TRUE(parseLocalCpus("5c", &inherited)); // 2, 3, 4, 6
  ASSERT_TRUE(parseLocalCpus("79", &local));     // 0, 3, 4, 5, 6
  auto pool = workerMask(local, inherited);
  EXPECT_EQ(CPU_COUNT(&pool), 3);
  EXPECT_TRUE(CPU_ISSET(3, &pool));
  EXPECT_TRUE(CPU_ISSET(4, &pool));
  EXPECT_TRUE(CPU_ISSET(6, &pool));

  ASSERT_TRUE(parseLocalCpus("ff", &local));
  auto unchanged = workerMask(local, inherited);
  EXPECT_TRUE(CPU_EQUAL(&unchanged, &inherited));

  ASSERT_TRUE(parseLocalCpus("3", &local));
  auto disjoint = workerMask(local, inherited);
  EXPECT_EQ(CPU_COUNT(&disjoint), 0);
}
#endif

TEST(P2pIsolation, RetiredStorageHasExactlyOneOwner) {
  flagcxP2pScheduling::RetiredSlot<int> slot;
  std::unique_ptr<int> item(new int(17)), second(new int(42));
  slot.offer(item);
  EXPECT_FALSE(item);
  slot.offer(second);
  ASSERT_TRUE(second);
  EXPECT_EQ(*second, 42);

  std::unique_ptr<int> left, right;
  std::thread concurrent([&] { left = slot.take(); });
  right = slot.take();
  concurrent.join();
  ASSERT_NE(bool(left), bool(right));
  EXPECT_EQ(*(left ? left : right), 17);
  EXPECT_FALSE(slot.take());
  slot.offer(second);
  EXPECT_FALSE(second);
}

TEST(P2pIsolation, LateWriteCompletionPreservesNewerPendingHint) {
  flagcxP2pScheduling::PendingWrite slot;
  EXPECT_FALSE(slot.matches(0));
  slot.publish(1);
  EXPECT_TRUE(slot.matches(1));
  slot.publish(257);
  EXPECT_FALSE(slot.matches(1));
  slot.retire(1);
  EXPECT_TRUE(slot.matches(257));
  slot.retire(257);
  EXPECT_FALSE(slot.matches(257));
}

TEST(P2pIsolation, ConcurrentDrainRollsBackRejectedSubmission) {
  struct Engine {
    flagcxP2pActivity transfers;
  } a, b;
  struct Conn {
    Engine *engine;
    flagcxP2pActivity transfers;
  } first{&a, {}}, second{&a, {}}, other{&b, {}};

  flagcxP2pTransferGuard active(&first);
  ASSERT_TRUE(active);
  auto drain =
      std::async(std::launch::async, [&] { return a.transfers.tryClose(); });
  EXPECT_FALSE(first.transfers.tryClose());
  EXPECT_FALSE(drain.get());
  EXPECT_FALSE(first.transfers.isDraining());
  EXPECT_FALSE(a.transfers.isDraining());

  // Engine A refuses the submission after the connection admitted it.
  flagcxP2pTransferGuard rejected(&second);
  EXPECT_FALSE(rejected);
  EXPECT_TRUE(second.transfers.tryClose());
  flagcxP2pTransferGuard healthy(&other);
  EXPECT_TRUE(healthy);

  active.beginWait();
  // The final publication must wake progress even without a second Drain.
  EXPECT_TRUE(first.transfers.isDraining());
  EXPECT_TRUE(a.transfers.isDraining());
  EXPECT_FALSE(b.transfers.isDraining());
  EXPECT_TRUE(first.transfers.tryClose());
  EXPECT_TRUE(a.transfers.tryClose());
  EXPECT_FALSE(b.transfers.tryClose());
}

TEST(P2pIsolation, DrainWaitsForSubmittersButNotSynchronousWaiters) {
  flagcxP2pActivity transfers;
  ASSERT_TRUE(transfers.enter());
  ASSERT_TRUE(transfers.enter());
  transfers.beginWait();
  EXPECT_FALSE(transfers.tryClose());
  EXPECT_FALSE(transfers.isDraining());
  transfers.leave();
  EXPECT_TRUE(transfers.isDraining());
  EXPECT_FALSE(transfers.enter());
  transfers.leave(true);
  EXPECT_TRUE(transfers.tryClose());
}

TEST(P2pIsolation, DestroySignalsProgressBeforeWaitingForSynchronousUsers) {
  flagcxP2pActivity transfers;
  ASSERT_TRUE(transfers.enter());
  transfers.beginWait();
  EXPECT_FALSE(transfers.isDraining());
  auto destroy = std::async(std::launch::async, [&] { transfers.close(); });
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!transfers.isDraining() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  EXPECT_TRUE(transfers.isDraining());
  EXPECT_EQ(destroy.wait_for(std::chrono::seconds(0)),
            std::future_status::timeout);
  transfers.leave(true);
  destroy.get();
}

TEST(P2pIsolation, LastOwnerRetiresOnlyAfterTransferCompletes) {
  int identities[3] = {};
  auto *a = reinterpret_cast<FlagcxP2pEngine *>(&identities[0]);
  auto *b = reinterpret_cast<FlagcxP2pEngine *>(&identities[1]);
  auto *c = reinterpret_cast<FlagcxP2pEngine *>(&identities[2]);
  flagcxP2pMrContext context;
  context.device = 1;
  for (int round = 0; round < 100; ++round) {
    int released = 0;
    const FlagcxP2pMr id = 123;
    publishMrOwner(
        id, a, 0, 1, FLAGCX_PTR_CUDA,
        std::shared_ptr<void>(identities, [&](void *) { ++released; }),
        context);
    EXPECT_TRUE(retainMrOwner(id, a, 0, 1, 0, context));
    EXPECT_TRUE(retainMrOwner(id, b, 0, 1, FLAGCX_PTR_CUDA, context));
    EXPECT_FALSE(retainMrOwner(id, c, 0, 2, FLAGCX_PTR_CUDA, context));
    EXPECT_FALSE(retainMrOwner(id, c, 1, 1, FLAGCX_PTR_CUDA, context));
    EXPECT_FALSE(retainMrOwner(id, c, 0, 1, FLAGCX_PTR_HOST, context));
    EXPECT_FALSE(pinMr(c, id));
    bool last = false;
    EXPECT_FALSE(releaseMrOwner(id, c, &last));
    auto transfer = pinMr(a, id);
    ASSERT_TRUE(transfer);
    auto closeB = std::async(std::launch::async, [=] {
      bool final = false;
      return releaseMrOwner(id, b, &final) && !final;
    });
    EXPECT_TRUE(releaseMrOwner(id, a, &last));
    EXPECT_FALSE(last);
    EXPECT_TRUE(closeB.get());
    flagcxP2pMrRef ref{};
    EXPECT_EQ(engineOwnedMrs(b, &ref, 1), 0u);
    EXPECT_TRUE(engineOwnsMr(a, id));
    EXPECT_TRUE(releaseMrOwner(id, a, &last));
    ASSERT_TRUE(last);
    EXPECT_EQ(engineOwnedMrs(a, &ref, 1), 0u);
    restoreMrOwner(id, a);
    ASSERT_EQ(engineOwnedMrs(a, &ref, 1), 1u);
    EXPECT_EQ(ref.id, id);
    EXPECT_EQ(ref.count, 1u);
    EXPECT_TRUE(releaseMrOwner(id, a, &last));
    ASSERT_TRUE(last);
    retireMr(id);
    EXPECT_FALSE(pinMr(a, id));
    EXPECT_EQ(released, 0);
    transfer.reset();
    EXPECT_EQ(released, 1);
  }
}

TEST(P2pIsolation, SharedMrBatchesOnlyVisitRemainingOwners) {
  int identities[2] = {};
  auto *a = reinterpret_cast<FlagcxP2pEngine *>(&identities[0]);
  auto *b = reinterpret_cast<FlagcxP2pEngine *>(&identities[1]);
  for (size_t total : {1024u, 8192u}) {
    for (size_t id = 1; id <= total; ++id) {
      ASSERT_TRUE(publishMrOwner(id, a, 0, 0, FLAGCX_PTR_HOST, {}));
      ASSERT_TRUE(retainMrOwner(id, a, 0, 0, FLAGCX_PTR_HOST));
      ASSERT_TRUE(retainMrOwner(id, b, 0, 0, FLAGCX_PTR_HOST));
    }
    flagcxP2pMrRef batch[32];
    size_t remaining = total;
    while (remaining) {
      // The global table stays full, but each released membership must
      // disappear from the next scan, including across batch boundaries.
      ASSERT_EQ(engineMrs().at(a).size(), remaining);
      ASSERT_EQ(engineOwnedMrs(a, batch, 32), 32u);
      for (const auto &ref : batch) {
        ASSERT_EQ(ref.count, 2u);
        bool last = false;
        ASSERT_TRUE(releaseMrOwner(ref.id, a, &last) && !last);
        ASSERT_TRUE(releaseMrOwner(ref.id, a, &last) && !last);
        ASSERT_FALSE(engineOwnsMr(a, ref.id));
        ASSERT_TRUE(engineOwnsMr(b, ref.id));
        --remaining;
      }
    }
    EXPECT_EQ(engineOwnedMrs(a, batch, 32), 0u);
    EXPECT_EQ(engineMrs().count(a), 0u);
    EXPECT_EQ(engineMrs().at(b).size(), total);
    for (size_t id = 1; id <= total; ++id) {
      bool last = false;
      ASSERT_TRUE(releaseMrOwner(id, b, &last) && last);
      retireMr(id);
    }
    EXPECT_EQ(engineMrs().count(b), 0u);
    EXPECT_TRUE(mrOwners().empty());
  }
}

TEST(P2pIsolation,
     RegistrationContextIncludesPhysicalDeviceOrderAndAllocation) {
  flagcxP2pMrContext initial;
  initial.ndevs = 2;
  initial.devs[1] = 1;
  initial.allocationId = 42;
  initial.device = 3;
  auto changed = initial;
  EXPECT_TRUE(initial.matches(changed));
  changed.devs[1] = 2;
  EXPECT_FALSE(initial.matches(changed));
  changed = initial;
  std::swap(changed.devs[0], changed.devs[1]);
  EXPECT_FALSE(initial.matches(changed));
  changed = initial;
  ++changed.allocationId;
  EXPECT_FALSE(initial.matches(changed));
  changed = initial;
  changed.device = 1;
  EXPECT_FALSE(initial.matches(changed));
}

TEST(P2pIsolation, RpcBackoffResetsAndInvalidListenerStops) {
  int delay = 1;
  std::atomic<bool> stop{false};
  flagcxP2pRpcBackoff(flagcxP2pAcceptStatus::retry, delay, stop);
  EXPECT_EQ(delay, 2);
  flagcxP2pRpcBackoff(flagcxP2pAcceptStatus::accepted, delay, stop);
  EXPECT_EQ(delay, 1);
  EXPECT_FALSE(stop);
  EXPECT_FALSE(flagcxP2pListening(-1));
  flagcxP2pRpcBackoff(flagcxP2pAcceptStatus::invalid, delay, stop);
  EXPECT_TRUE(stop);
}

} // namespace
