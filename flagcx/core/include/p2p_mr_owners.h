/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_P2P_MR_OWNERS_H_
#define FLAGCX_P2P_MR_OWNERS_H_

#include "flagcx_mr_registry.h"
#include "flagcx_net.h"
#include "flagcx_net_adaptor.h"
#include "flagcx_p2p.h"
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Building a descriptor snapshot can throw while growing its segment table.
class flagcxMrRegistryReadGuard {
public:
  explicit flagcxMrRegistryReadGuard(flagcxMrRegistry *registry)
      : registry_(flagcxMrRegistryRdLock(registry) == flagcxSuccess ? registry
                                                                    : nullptr) {
  }
  ~flagcxMrRegistryReadGuard() {
    if (registry_)
      flagcxMrRegistryRdUnlock(registry_);
  }
  flagcxMrRegistryReadGuard(const flagcxMrRegistryReadGuard &) = delete;
  flagcxMrRegistryReadGuard &
  operator=(const flagcxMrRegistryReadGuard &) = delete;
  bool locked() const { return registry_ != nullptr; }

private:
  flagcxMrRegistry *const registry_;
};

struct flagcxP2pMrContext {
  const void *provider = nullptr;
  uint64_t allocationId = 0;
  uintptr_t allocationBase = 0;
  size_t allocationSize = 0;
  int device = -1;
  int ndevs = 0;
  int devs[FLAGCX_NET_MAX_MR_KEYS] = {};

  bool matches(const flagcxP2pMrContext &other) const {
    if (provider != other.provider || allocationId != other.allocationId ||
        allocationBase != other.allocationBase ||
        allocationSize != other.allocationSize || device != other.device ||
        ndevs != other.ndevs)
      return false;
    for (int i = 0; i < ndevs; ++i)
      if (devs[i] != other.devs[i])
        return false;
    return true;
  }
};

// The shared engine serializes registration and removal under the MR index
// lock. In-flight work retains a provider reference independently of the index.
struct flagcxP2pMrOwners {
  std::unordered_map<FlagcxP2pEngine *, size_t> refs;
  flagcxP2pMrContext context;
  int netDev = -1;
  int gpu = -1;
  int ptrType = 0;
  std::shared_ptr<void> handle;

  bool hasOwner(FlagcxP2pEngine *engine) const {
    const auto it = refs.find(engine);
    return it != refs.end() && it->second != 0;
  }
};

static std::unordered_map<FlagcxP2pMr, flagcxP2pMrOwners> &mrOwners() {
  static std::unordered_map<FlagcxP2pMr, flagcxP2pMrOwners> owners;
  return owners;
}
static std::mutex &mrOwnerMutex() {
  static std::mutex mu;
  return mu;
}

// A lookup pin can be reused at submission until an Engine loses its last
// reference to any MR. Unrelated removals only force a fresh owner check.
static std::atomic<uint64_t> &mrOwnerReleaseEpoch() {
  static std::atomic<uint64_t> epoch{0};
  return epoch;
}

// Membership only. Reference counts stay in mrOwners(). Both indexes are
// updated under mrOwnerMutex, including rollback on allocation failure.
using flagcxP2pEngineMrs =
    std::unordered_map<FlagcxP2pEngine *, std::unordered_set<FlagcxP2pMr>>;
static flagcxP2pEngineMrs &engineMrs() {
  static flagcxP2pEngineMrs index;
  return index;
}

static bool indexMrLocked(FlagcxP2pEngine *engine, FlagcxP2pMr mr) {
  auto &index = engineMrs();
  auto it = index.find(engine);
  if (it != index.end())
    return it->second.insert(mr).second;
  // Build the first membership privately so a failed insert leaves no
  // empty engine entry.
  return index.emplace(engine, std::unordered_set<FlagcxP2pMr>{mr}).second;
}

static void unindexMrLocked(FlagcxP2pEngine *engine, FlagcxP2pMr mr) {
  auto &index = engineMrs();
  auto it = index.find(engine);
  if (it != index.end() && it->second.erase(mr) && it->second.empty())
    index.erase(it);
}

static bool publishMrOwner(FlagcxP2pMr mr, FlagcxP2pEngine *engine, int netDev,
                           int gpu, int ptrType,
                           const std::shared_ptr<void> &handle,
                           const flagcxP2pMrContext &context = {}) {
  // Construct privately. A failed nested allocation must leave no visible ID.
  flagcxP2pMrOwners entry;
  entry.context = context;
  entry.netDev = netDev;
  entry.gpu = gpu;
  entry.ptrType = ptrType;
  entry.handle = handle;
  entry.refs.emplace(engine, 1);
  std::lock_guard<std::mutex> lock(mrOwnerMutex());
  if (!indexMrLocked(engine, mr))
    return false;
  try {
    if (mrOwners().emplace(mr, std::move(entry)).second)
      return true;
  } catch (...) {
    unindexMrLocked(engine, mr);
    throw;
  }
  unindexMrLocked(engine, mr);
  return false;
}

static bool retainMrOwner(FlagcxP2pMr mr, FlagcxP2pEngine *engine, int netDev,
                          int gpu, int hintType,
                          const flagcxP2pMrContext &context = {}) {
  std::lock_guard<std::mutex> lock(mrOwnerMutex());
  auto it = mrOwners().find(mr);
  if (it == mrOwners().end())
    return false;
  auto &entry = it->second;
  if (!entry.context.matches(context) || entry.netDev != netDev ||
      (entry.ptrType == FLAGCX_PTR_CUDA && entry.gpu != gpu) ||
      ((hintType == FLAGCX_PTR_CUDA || hintType == FLAGCX_PTR_HOST) &&
       entry.ptrType != hintType))
    return false;
  // A device ordinal selected by the caller alone cannot establish the
  // identity of an external device allocation across independent Engines.
  if (entry.ptrType == FLAGCX_PTR_CUDA && !entry.refs.count(engine) &&
      !context.allocationId && !context.allocationBase && context.device < 0)
    return false;
  auto owner = entry.refs.find(engine);
  if (owner != entry.refs.end()) {
    if (!owner->second || owner->second == SIZE_MAX)
      return false;
    ++owner->second;
    return true;
  }
  auto inserted = entry.refs.emplace(engine, 1);
  try {
    if (indexMrLocked(engine, mr))
      return true;
  } catch (...) {
    entry.refs.erase(inserted.first);
    throw;
  }
  entry.refs.erase(inserted.first);
  return false;
}

static std::shared_ptr<void> pinMr(FlagcxP2pEngine *engine, FlagcxP2pMr mr) {
  std::lock_guard<std::mutex> lock(mrOwnerMutex());
  auto it = mrOwners().find(mr);
  if (it == mrOwners().end() || !it->second.hasOwner(engine))
    return {};
  return it->second.handle;
}

static void restoreMrOwner(FlagcxP2pMr mr, FlagcxP2pEngine *engine) {
  std::lock_guard<std::mutex> lock(mrOwnerMutex());
  mrOwners().at(mr).refs.at(engine)++;
}

static bool engineOwnsMr(FlagcxP2pEngine *engine, FlagcxP2pMr mr) {
  std::lock_guard<std::mutex> lock(mrOwnerMutex());
  auto mrIt = mrOwners().find(mr);
  return mrIt != mrOwners().end() && mrIt->second.hasOwner(engine);
}

// Drop one registration reference. The provider MR remains live until the
// last reference held by every Engine has gone away.
static bool releaseMrOwner(FlagcxP2pMr mr, FlagcxP2pEngine *engine,
                           bool *lastOwner) {
  if (lastOwner == NULL)
    return false;
  *lastOwner = false;
  std::lock_guard<std::mutex> lock(mrOwnerMutex());
  auto mrIt = mrOwners().find(mr);
  if (mrIt == mrOwners().end())
    return false;
  auto ownerIt = mrIt->second.refs.find(engine);
  if (ownerIt == mrIt->second.refs.end() || ownerIt->second == 0)
    return false;
  if (--ownerIt->second != 0)
    return true;
  mrOwnerReleaseEpoch().fetch_add(1, std::memory_order_release);
  if (mrIt->second.refs.size() > 1) {
    unindexMrLocked(engine, mr);
    mrIt->second.refs.erase(ownerIt);
    return true;
  }
  // Keep both index entries so a failed removal can roll back without
  // allocating. Keep the provider reference until the registry removal commits.
  *lastOwner = true;
  return true;
}

static void retireMr(FlagcxP2pMr mr) {
  std::shared_ptr<void> handle;
  {
    std::lock_guard<std::mutex> lock(mrOwnerMutex());
    auto it = mrOwners().find(mr);
    if (it == mrOwners().end() || it->second.refs.size() != 1 ||
        it->second.refs.begin()->second != 0)
      return;
    unindexMrLocked(it->second.refs.begin()->first, mr);
    handle = std::move(it->second.handle);
    mrOwners().erase(it);
  }
  // Never invoke provider teardown while holding the owner lock.
}

// Destruction must not allocate a snapshot. Drain a bounded batch per scan.
struct flagcxP2pMrRef {
  FlagcxP2pMr id;
  size_t count;
};
static size_t engineOwnedMrs(FlagcxP2pEngine *engine, flagcxP2pMrRef *out,
                             size_t limit) {
  size_t n = 0;
  std::lock_guard<std::mutex> lock(mrOwnerMutex());
  auto owner = engineMrs().find(engine);
  if (!limit || owner == engineMrs().end())
    return 0;
  for (auto id : owner->second) {
    const auto count = mrOwners().at(id).refs.at(engine);
    if (!count)
      continue; // Last-owner removal is awaiting commit or rollback.
    out[n++] = {id, count};
    if (n == limit)
      break;
  }
  return n;
}

#endif
