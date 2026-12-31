/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Comm Traits — Unified compile-time dispatch for device APIs.
 *
 * Architecture:
 *   PlatformTraits<P>         — platform-level: Intrin, Atomic, CoopOps, Clock
 *   CommTraits<D>             — backend-level:  Window, Comm, Team, ...
 *   DefaultBackend<PlatformTag> — common IPC fallback (partial specialization)
 *
 * CommTraits pulls in platform capabilities via using-aliases (not
 * inheritance). Vendor specializations wrap vendor types with member
 * functions. The DefaultBackend partial specialization provides IPC-based
 * types that work with any platform.
 *
 * DEVICE_API_BACKEND selects one backend at build time.
 *
 * Kernel code uses DeviceAPI::* exclusively, no #ifdef branches.
 ************************************************************************/

#ifndef FLAGCX_COMM_TRAITS_H_
#define FLAGCX_COMM_TRAITS_H_

#if defined(FLAGCX_FORCE_DEFAULT_PATH)
#error "FLAGCX_FORCE_DEFAULT_PATH was removed. Set DEVICE_API_BACKEND=default"
#endif
#if (defined(FLAGCX_COMM_TRAITS_DEFAULT) + defined(FLAGCX_COMM_TRAITS_CCL) +   \
     defined(FLAGCX_COMM_TRAITS_SHMEM)) > 1
#error "Conflicting Device API backend macros"
#endif

#include "flagcx_device_enums.h"
#include "notification.h"
#include "platform_traits.h"
#include <cstddef>
#include <cstdint>

FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool
flagcxDevNetResourceSharingModeValid(flagcxDevNetResourceSharingMode_t mode) {
  return mode == flagcxDevNetResourceSharingDevice ||
         mode == flagcxDevNetResourceSharingBlock ||
         mode == flagcxDevNetResourceSharingThread;
}

// Keep CTA synchronization inline. CoreX 5.0.1 can stall a barrier after
// an out-of-line device call, but also fails CFG annotation if it folds the
// preflight branches into the synchronization loops. Materialize only the
// per-thread predicate in native CoreX kernels. This is not a memory fence.
static FLAGCX_DEVICE_INLINE_FUNC bool flagcxBarrierCheck(bool valid) {
#if defined(FLAGCX_ILUVATAR_DEVICE_COMPILE) &&                                 \
    !defined(__clang_llvm_bitcode_lib__)
  const volatile bool result = valid;
  return result;
#else
  return valid;
#endif
}

static FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool
flagcxValidBarrierSyncOrder(flagcxMemoryOrder_t order) {
  return unsigned(order) >= FLAGCX_MEMORY_ORDER_RELAXED &&
         unsigned(order) <= FLAGCX_MEMORY_ORDER_ACQ_REL;
}

static FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool
flagcxValidBarrierArriveOrder(flagcxMemoryOrder_t order) {
  return flagcxValidBarrierSyncOrder(order) &&
         order != FLAGCX_MEMORY_ORDER_ACQUIRE;
}

static FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool
flagcxValidBarrierWaitOrder(flagcxMemoryOrder_t order) {
  return flagcxValidBarrierSyncOrder(order) &&
         order != FLAGCX_MEMORY_ORDER_RELEASE;
}

// CCE and MUSA define their trap as unreachable. Invalid input is
// reachable, so callers must explicitly return on these targets.
static FLAGCX_HOST_DEVICE_INLINE_FUNC void flagcxRejectDeviceOperation() {
#if FLAGCX_CHECK_DEVICE_CC && !defined(__CCE_IS_AICORE__) &&                   \
    !defined(USE_MUSA_ADAPTOR)
  FLAGCX_DEVICE_TRAP();
#endif
}

// By-value handles use ordinary pointers on Ascend (including the host
// constructor and IR context array). XPU requires 64-bit AS1 pointers in
// both passes even though a generic device pointer is only 32 bits.
template <typename T>
#if defined(USE_KUNLUNXIN_ADAPTOR)
using flagcxDevObjectPtr = FLAGCX_DEVICE_GLOBAL_PTR T *;
#else
using flagcxDevObjectPtr = T *;
#endif

// Window queries must validate the request before indexing a peer table.
static FLAGCX_HOST_DEVICE_INLINE_FUNC bool
flagcxValidAccessIntent(flagcxDeviceMemoryAccessIntent_t intent) {
  return intent == flagcxDeviceMemoryAccessIntentReadOnly ||
         intent == flagcxDeviceMemoryAccessIntentWriteOnly ||
         intent == flagcxDeviceMemoryAccessIntentReadWrite;
}

template <typename Team>
FLAGCX_HOST_DEVICE_INLINE_FUNC bool flagcxValidTeamPeer(const Team &team,
                                                        int peer) {
  return team.stride != 0 && team.rank >= 0 && team.rank < team.nRanks &&
         peer >= 0 && peer < team.nRanks;
}

// Translate relative to the caller's rank in the destination namespace.
// A world peer can be outside the local mapping even for a valid team.
template <typename Team>
FLAGCX_HOST_DEVICE_INLINE_FUNC int
flagcxResolvePeer(const Team &team, int peer, int rank, int size = INT32_MAX) {
  if (!flagcxValidTeamPeer(team, peer) || rank < 0 || rank >= size)
    return -1;
  int64_t index = int64_t(rank) + int64_t(peer - team.rank) * team.stride;
  return index >= 0 && index < size ? static_cast<int>(index) : -1;
}

static FLAGCX_HOST_DEVICE_INLINE_FUNC bool
flagcxValidRange(uint64_t offset, uint64_t bytes, uint64_t limit) {
  return offset <= limit && bytes <= limit - offset;
}

static FLAGCX_HOST_DEVICE_INLINE_FUNC bool
flagcxValidViewRange(size_t offset, size_t bytes, size_t viewOffset,
                     size_t viewSize) {
  return flagcxValidRange(offset, bytes, viewSize) &&
         flagcxValidRange(offset, bytes, SIZE_MAX - viewOffset);
}

static FLAGCX_HOST_DEVICE_INLINE_FUNC void *flagcxOffsetPointer(void *base,
                                                                size_t offset) {
  if (!base || offset > UINTPTR_MAX - reinterpret_cast<uintptr_t>(base))
    return nullptr;
  return static_cast<char *>(base) + offset;
}

// Primary template — each backend provides a specialization.  Unified IR uses
// only this backend-neutral contract:
//   Comm: getRank(), getIntraRank(), getIntraSize(),
//         isOneSidedTransportReady().
//   Net:  signal/wait/read/reset completion semantics plus the transport
//         operations, an optional resource sharing constructor argument and
//         getResourceSharingMode(). Internal completion word width belongs
//         to the backend.
// The IR layer must not inspect backend storage fields or derive slot offsets.
template <typename Impl>
struct CommTraits;

// Backend-neutral defaults for the public C++ wrapper. Vendor backends keep
// the established 64-bit signal / 56-bit counter defaults. A backend may
// expose compile-time constants to narrow those defaults without changing the
// public ABI or adding a runtime capability branch.
template <typename...>
using flagcxCommVoidT = void;

template <typename API, typename = void>
struct flagcxBackendCompletionBits {
  static constexpr int value = 64;
};

template <typename API>
struct flagcxBackendCompletionBits<
    API, flagcxCommVoidT<decltype(API::completionBits)>> {
  static constexpr int value = API::completionBits;
};

template <typename API, typename = void>
struct flagcxBackendDefaultCounterBits {
  static constexpr int value = 56;
};

template <typename API>
struct flagcxBackendDefaultCounterBits<
    API, flagcxCommVoidT<decltype(API::defaultCounterBits)>> {
  static constexpr int value = API::defaultCounterBits;
};

// DefaultBackend tag — parameterized by platform for the partial specialization
template <typename PlatformTag>
struct DefaultBackend {};

// ============================================================
// Action types for one-sided operations (needed by traits Net types).
// Pure POD structs with no device builtins.
// ============================================================

struct flagcxDevNet_None {};
struct flagcxDevNet_SignalInc {
  flagcxDevSignal_t signal;
};
struct flagcxDevNet_SignalAdd {
  flagcxDevSignal_t signal;
  uint64_t value;
};
struct flagcxDevNet_CounterInc {
  flagcxDevCounter_t counter;
};

// Counts here are user slots, excluding any transport-private storage.
static FLAGCX_HOST_DEVICE_INLINE_FUNC bool validPutAction(int, int, int,
                                                          flagcxDevNet_None) {
  return true;
}
static FLAGCX_HOST_DEVICE_INLINE_FUNC bool
validPutAction(int, int counters, int, flagcxDevNet_CounterInc action) {
  return counters > 0 && action.counter < unsigned(counters);
}
static FLAGCX_HOST_DEVICE_INLINE_FUNC bool
validPutAction(int signals, int, int, flagcxDevNet_SignalInc action) {
  return signals > 0 && action.signal < unsigned(signals);
}
static FLAGCX_HOST_DEVICE_INLINE_FUNC bool
validPutAction(int signals, int counters, int bits,
               flagcxDevNet_SignalAdd action) {
  return validPutAction(signals, counters, bits,
                        flagcxDevNet_SignalInc{action.signal}) &&
         (bits > 32 || action.value <= UINT32_MAX);
}

// Called once at the backend's publication point, after the required
// collective/quiet. Fused actions are passed as None, which never references
// the corresponding primitive. Never retry the transfer from here.
struct flagcxPutActions {
  template <class B>
  static FLAGCX_HOST_DEVICE_INLINE_FUNC void publish(const B &, int,
                                                     flagcxDevNet_None) {}
  template <class B, class RA>
  static FLAGCX_HOST_DEVICE_INLINE_FUNC void publish(const B &b, int peer,
                                                     RA ra) {
    b.publishSignal(peer, ra);
  }
  template <class B>
  static FLAGCX_HOST_DEVICE_INLINE_FUNC void complete(const B &,
                                                      flagcxDevNet_None) {}
  template <class B>
  static FLAGCX_HOST_DEVICE_INLINE_FUNC void
  complete(const B &b, flagcxDevNet_CounterInc la) {
    b.completeCounter(la.counter, uint64_t{1});
  }
  template <class B, class LA>
  static FLAGCX_HOST_DEVICE_INLINE_FUNC void complete(const B &b, LA la) {
    b.localActionImpl(la);
  }
};

template <class B, class RA, class LA>
FLAGCX_HOST_DEVICE_INLINE_FUNC void applyPutActions(const B &backend, int peer,
                                                    RA ra, LA la) {
  flagcxPutActions::publish(backend, peer, ra);
  flagcxPutActions::complete(backend, la);
}

// Shared memory descriptor for NIC descriptor optimization.
// Uses void* on all paths; vendor Net casts to native type in toNccl().
struct flagcxDescriptorSmem {
  void *_impl = nullptr;
};

struct flagcxDevNet_DescriptorSmem {
  flagcxDescriptorSmem smem;
};

// Inter and World expose only sync(), which accepts a Net fence.
// Intra also offers split arrival and wait, without a Net fence.
// The fence covers one Net context supplied to the barrier. Team tags select
// the participating ranks; they do not expand the fence to other contexts.
// Put makes prior puts from participating ranks visible at this rank, while
// Get completes this rank's prior gets into local memory. Both apply only to
// requests submitted through that context before the barrier.
// TODO: Introduce an explicit all-context barrier if callers need one fence
// for requests issued through multiple Net contexts.
enum class flagcxDevNetFenceLevel : uint32_t {
  Relaxed = 0,
  Put = 1u << 0,
  Get = 1u << 1,
};

FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr flagcxDevNetFenceLevel
operator|(flagcxDevNetFenceLevel a, flagcxDevNetFenceLevel b) {
  return static_cast<flagcxDevNetFenceLevel>(static_cast<uint32_t>(a) |
                                             static_cast<uint32_t>(b));
}

FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr flagcxDevNetFenceLevel
operator&(flagcxDevNetFenceLevel a, flagcxDevNetFenceLevel b) {
  return static_cast<flagcxDevNetFenceLevel>(static_cast<uint32_t>(a) &
                                             static_cast<uint32_t>(b));
}

FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool
flagcxDevNetFenceHas(flagcxDevNetFenceLevel fence, flagcxDevNetFenceLevel bit) {
  return static_cast<uint32_t>(fence & bit) != 0;
}

FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool
flagcxDevNetFenceValid(flagcxDevNetFenceLevel fence) {
  return (static_cast<uint32_t>(fence) & ~uint32_t(3)) == 0;
}

// ============================================================
// Unified team/barrier tag types.
// Used as both Barrier<Backend, Tag> template parameter
// and as ctor dispatch tags — eliminating the old two-tag redundancy.
// ============================================================
struct flagcxTeamTagIntra {};
struct flagcxTeamTagInter {};
struct flagcxTeamTagWorld {};

// Primary template — each backend provides specializations
template <typename Backend, typename Tag, typename Coop>
struct Barrier;

// Vendor specializations + DeviceAPI selection
#if defined(USE_NVIDIA_ADAPTOR)
#include "nvidia_comm_traits.h"
#elif defined(USE_PPU_ADAPTOR)
#include "ppu_comm_traits.h"
#elif defined(USE_DU_ADAPTOR)
#include "du_comm_traits.h"
#elif defined(USE_SUNRISE_ADAPTOR)
#include "sunrise_comm_traits.h"
#elif defined(USE_KUNLUNXIN_ADAPTOR)
#include "kunlunxin_comm_traits.h"
#elif defined(USE_ILUVATAR_ADAPTOR)
#include "iluvatar_comm_traits.h"
#elif defined(USE_ENFLAME_ADAPTOR)
#ifdef FLAGCX_ENFLAME_DEVICE_API
#include "enflame_comm_traits.h"
#else
#include "default_comm_traits.h"
using DeviceAPI = CommTraits<DefaultBackend<EnflamePlatform>>;
#endif
#elif defined(USE_MUSA_ADAPTOR)
#include "musa_comm_traits.h"
#elif defined(USE_METAX_ADAPTOR)
#include "metax_comm_traits.h"
#elif defined(USE_ASCEND_ADAPTOR)
#include "ascend_comm_traits.h"
#else
#include "default_comm_traits.h"
using DeviceAPI = CommTraits<DefaultBackend<DefaultPlatform>>;
#endif

#endif // FLAGCX_COMM_TRAITS_H_
