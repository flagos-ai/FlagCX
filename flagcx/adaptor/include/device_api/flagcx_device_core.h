/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * FlagCX Device API Core — Device-side types and inline functions only.
 *
 * This header is safe to include from LLVM bitcode compilation
 * (clang -x cuda --cuda-device-only). It does NOT pull in host-side
 * infrastructure headers (adaptor.h, shmutils.h, bootstrap.h, etc.).
 *
 * Host-side internal structs (flagcxDevCommInternal, flagcxDevMemInternal)
 * are in flagcx_device_internal.h, included by the umbrella flagcx_device.h.
 ************************************************************************/

#ifndef FLAGCX_DEVICE_API_CORE_H_
#define FLAGCX_DEVICE_API_CORE_H_

#include <stddef.h> // ptrdiff_t, size_t

#include "device_utils.h"
#include "flagcx.h"

// Scalar enum types for IR/Triton integration (shared with native path).
#include "flagcx_device_enums.h"

// Device traits — provides DeviceAPI with all type/function dispatch.
#include "comm_traits.h"

// Every selected backend must expose the platform capability types, even when
// that platform has not implemented their methods yet. This compile-only gate
// covers vendor selectors when their existing device code is built.
static_assert(sizeof(DeviceAPI::CoopOps) > 0 && sizeof(DeviceAPI::Clock) > 0,
              "DeviceAPI must forward CoopOps and Clock");

// Forward declarations for host-side internal structs (defined in
// flagcx_device_internal.h). The flagcxDevComm/flagcxDevMem constructors
// that take these references are guarded so bitcode never instantiates them.
struct flagcxDevCommInternal;
struct flagcxDevMemInternal;

// Forward declaration for typed vendor device comm handle
struct flagcxInnerDevComm;
typedef struct flagcxInnerDevComm *flagcxInnerDevComm_t;

// Minimal typedef (avoids pulling in host-side shmutils.h)
#ifndef FLAGCX_SHM_HANDLE_T_DEFINED
#define FLAGCX_SHM_HANDLE_T_DEFINED
typedef void *flagcxShmHandle_t;
#endif

// Forward declaration for flagcxDevComm_t (full struct in
// flagcx_device_internal.h)
#ifndef FLAGCX_DEV_COMM_T_DEFINED
#define FLAGCX_DEV_COMM_T_DEFINED
typedef struct flagcxDevCommInternal *flagcxDevComm_t;
#endif

#ifndef FLAGCX_DEV_MEM_T_DEFINED
#define FLAGCX_DEV_MEM_T_DEFINED
typedef struct flagcxDevMemInternal *flagcxDevMem_t;
#endif

// ============================================================
// Section 3: flagcxDevComm — Device Communicator (kernel-facing)
//
// Value type passed to kernels by value.
// Pure wrapper around DeviceAPI::Comm which contains all fields.
// On Vendor: Comm = vendor Comm
// On default: Comm = {rank, nRanks, fifoBuffer, barrierPeers, ...}
// ============================================================
struct flagcxDevComm {
  typename DeviceAPI::Comm _commBase;

  // Wrapper-level fields needed by FIFO encoding on all paths.
  // Populated from flagcxDevCommInternal; safe to be 0 when unused.
  int _signalCount;
  int _counterCount;
  int _contextCount;
  int _nInterPeers;

  // Pre-allocated net contexts (one per _contextCount, device memory).
  // Set by flagcxDevCommGetDevicePtr; nullptr when contextCount == 0.
  // Actually flagcxDevNet[] but kept as void* for C/opaque linkage.
  flagcxDevObjectPtr<void> _netContexts;

  // Grid-wide barrier state for NCCL destructor ordering.
  // [0] = arrive counter, [1] = sense. Allocated by NCCL backend only.
  flagcxDevObjectPtr<unsigned int> _gridBarrierState;

  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxDevComm()
      : _commBase(), _signalCount(0), _counterCount(0), _contextCount(0),
        _nInterPeers(0), _netContexts(nullptr), _gridBarrierState(nullptr) {}

// The host-side internal constructor reads flagcxDevCommInternal, whose plain
// pointers are not address-space 1. Only the host pass ever builds a value
// object from a handle (the launcher does it before the launch), so keep this
// out of the xpu3 device pass and out of LLVM bitcode mode.
#if !defined(__clang_llvm_bitcode_lib__) &&                                    \
    (!defined(__xpu__) || defined(__xpu_on_host__))
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxDevComm(const flagcxDevCommInternal &di)
      : _signalCount(di.interBarrierCount > 0 ? di.barrierSignalBase
                                              : di.signalCount),
        _counterCount(di.counterCount), _contextCount(di.contextCount),
        _nInterPeers(di.nInterPeers), _netContexts(nullptr),
        _gridBarrierState(nullptr) {
    if (di.devComm) {
      _commBase = *(typename DeviceAPI::Comm *)di.devComm;
    } else {
      // Default: populate _commBase directly from handle fields.
      // Vendor path: no-op (devComm pointer always set).
      // Dispatch resolved at compile time via DeviceAPI::Comm.
      DeviceAPI::Comm::populateFromInternal(_commBase, di);
    }
  }
#endif

  // Accessors delegate to _commBase member functions
  FLAGCX_DEVICE_INLINE_FUNC int getIntraRank() const {
    return _commBase.getIntraRank();
  }
  FLAGCX_DEVICE_INLINE_FUNC int getIntraSize() const {
    return _commBase.getIntraSize();
  }
  FLAGCX_DEVICE_INLINE_FUNC int getRank() const { return _commBase.getRank(); }
  FLAGCX_DEVICE_INLINE_FUNC int getSize() const { return _commBase.getSize(); }
  FLAGCX_DEVICE_INLINE_FUNC int getContextCount() const {
    return _contextCount;
  }
  FLAGCX_DEVICE_INLINE_FUNC void *getFifoBuffer(int contextId) const {
    return _commBase.getFifoBuffer(contextId);
  }
  FLAGCX_DEVICE_INLINE_FUNC typename DeviceAPI::Multimem
  getMulticastHandle() const {
    return _commBase.getMulticastHandle();
  }
};

// ============================================================
// Section 4: flagcxDevMem — Device-Side Memory Handle
//
// Value type passed to kernels by value.
// Pure wrapper around DeviceAPI::Window which contains all fields.
// On Vendor: Window = vendor Window
// On default: Window = {mode, flatBasePtr, allocSize, mcBasePtr, ipcBasePtrs,
// ...}
// ============================================================
struct flagcxDevMem {
  typename DeviceAPI::Window _winBase;
  flagcxDevObjectPtr<void> _rawPtr;

  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxDevMem()
      : _winBase(), _rawPtr(nullptr) {}

// Host-side internal constructor — see flagcxDevComm for why it is excluded
// from the xpu3 device pass.
#if !defined(__clang_llvm_bitcode_lib__) &&                                    \
    (!defined(__xpu__) || defined(__xpu_on_host__))
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxDevMem(const flagcxDevMemInternal &di)
      : _rawPtr(di.rawPtr) {
    if (di.window)
      _winBase = *(typename DeviceAPI::Window *)di.window;
  }
#endif

  FLAGCX_HOST_DEVICE_INLINE_FUNC bool hasWindow() const {
    return _winBase.hasAccess();
  }
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxDevObjectPtr<void> getRawPtr() const {
    return _rawPtr;
  }
  FLAGCX_HOST_DEVICE_INLINE_FUNC void **getDevPeerPtrs() const {
    return _winBase.getDevPeerPtrs();
  }
  FLAGCX_HOST_DEVICE_INLINE_FUNC int getMrIndex() const {
    return _winBase.getMrIndex();
  }
};

// ============================================================
// Section 4b: flagcxTeam — Team Descriptor
//
// Represents a subset of ranks (intra-node, inter-node, etc.).
// Pure wrapper around DeviceAPI::Team.
// ============================================================
struct flagcxTeam {
  typename DeviceAPI::Team _teamBase;

  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxTeam() : _teamBase() {}
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxTeam(int nr, int r, int s) {
    _teamBase.nRanks = nr;
    _teamBase.rank = r;
    _teamBase.stride = s;
  }

  FLAGCX_HOST_DEVICE_INLINE_FUNC int nRanks() const { return _teamBase.nRanks; }
  FLAGCX_HOST_DEVICE_INLINE_FUNC int rank() const { return _teamBase.rank; }
  FLAGCX_HOST_DEVICE_INLINE_FUNC int stride() const { return _teamBase.stride; }
};
typedef struct flagcxTeam flagcxTeam_t;

// ============================================================
// Section 4c: flagcxMulticastHandle — Multicast Memory Handle
//
// Pure wrapper around DeviceAPI::Multimem.
// On Vendor: Multimem = vendor MultimemHandle
// On default: Multimem = {mcBasePtr}
// ============================================================
struct flagcxMulticastHandle {
  typename DeviceAPI::Multimem _multimemBase;

  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxMulticastHandle() : _multimemBase() {}
};
typedef struct flagcxMulticastHandle flagcxMulticastHandle_t;

// ============================================================
// Section 4d: Barrier Handle Types
//
// flagcxIntraBarrierHandle → vendor intra-barrier handle (Vendor)
// flagcxInterBarrierHandle → vendor inter-barrier handle (Vendor)
// Default: placeholder structs (no resource-handle model yet).
// ============================================================
struct flagcxIntraBarrierHandle {
  typename DeviceAPI::IntraBarrierHandle _base;
};
typedef struct flagcxIntraBarrierHandle flagcxIntraBarrierHandle_t;

struct flagcxInterBarrierHandle {
  typename DeviceAPI::InterBarrierHandle _base;
};
typedef struct flagcxInterBarrierHandle flagcxInterBarrierHandle_t;

// Team tag types for barrier session constructors are defined in comm_traits.h

// ============================================================
// Sections 5-8: Device-only functions
//
// These sections use device builtins (threadIdx, __syncthreads, atomics)
// and are only safe under a device compiler (nvcc, hipcc, etc.).
// FLAGCX_DEVICE_COMPILE is defined in device_utils.h.
// ============================================================
#ifdef FLAGCX_DEVICE_COMPILE

// ============================================================
// Section 5: Team Accessor Functions (Inline Wrappers)
//
// On Vendor: forwards to vendor team functions via _commBase.
// On default: computes from baseline fields in _commBase.
// ============================================================
FLAGCX_DEVICE_INLINE_FUNC
flagcxTeam flagcxTeamIntra(const flagcxDevComm &devComm) {
  flagcxTeam team;
  team._teamBase.nRanks = devComm.getIntraSize();
  team._teamBase.rank = devComm.getIntraRank();
  team._teamBase.stride = 1;
  return team;
}
FLAGCX_DEVICE_INLINE_FUNC
flagcxTeam flagcxTeamWorld(const flagcxDevComm &devComm) {
  flagcxTeam team;
  team._teamBase.nRanks = devComm.getSize();
  team._teamBase.rank = devComm.getRank();
  team._teamBase.stride = 1;
  return team;
}
static FLAGCX_DEVICE_INLINE_FUNC flagcxTeam
flagcxInterTeamFromComm(const DeviceAPI::Comm &comm) {
  const int stride = comm.getIntraSize();
#ifndef FLAGCX_DEVICE_API_VENDOR
  // Default reserves a negative teamRank for unequal node sizes.
  if (comm.teamRank < 0)
    return flagcxTeam(0, -1, 1);
#endif
  if (stride <= 0)
    return flagcxTeam(0, -1, 1);
  return flagcxTeam(comm.getSize() / stride, comm.getRank() / stride, stride);
}

FLAGCX_DEVICE_INLINE_FUNC
flagcxTeam flagcxTeamInter(const flagcxDevComm &devComm) {
  return flagcxInterTeamFromComm(devComm._commBase);
}

// ---- Team Algebra (pure arithmetic on {nRanks, rank, stride}) ----
// These 5 functions are identical on all tiers — no vendor delegation needed.

// Is team b's bPeer also a member of team a?
FLAGCX_HOST_DEVICE_INLINE_FUNC bool
flagcxTeamRankIsMember(flagcxTeam a, flagcxTeam b, int bPeer) {
  int wrank = (bPeer - b._teamBase.rank) * b._teamBase.stride;
  int adelta = wrank / a._teamBase.stride;
  int amod = wrank % a._teamBase.stride;
  int arank = a._teamBase.rank + adelta;
  return 0 <= arank && arank < a._teamBase.nRanks && amod == 0;
}

// Convert team b's bPeer to team a's rank.
FLAGCX_HOST_DEVICE_INLINE_FUNC int
flagcxTeamRankToTeam(flagcxTeam a, flagcxTeam b, int bPeer) {
  int wrank = (bPeer - b._teamBase.rank) * b._teamBase.stride;
  int adelta = wrank / a._teamBase.stride;
  int arank = a._teamBase.rank + adelta;
  return arank;
}

// Extract inner sub-team (first innerSize ranks per stride group).
FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxTeam
flagcxTeamInnerFactor(flagcxTeam parent, int innerSize) {
  flagcxTeam ans;
  ans._teamBase.nRanks = innerSize;
  ans._teamBase.rank = parent._teamBase.rank % innerSize;
  ans._teamBase.stride = parent._teamBase.stride;
  return ans;
}

// Extract outer sub-team (stride groups).
FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxTeam
flagcxTeamOuterFactor(flagcxTeam parent, int innerSize) {
  flagcxTeam ans;
  ans._teamBase.nRanks = parent._teamBase.nRanks / innerSize;
  ans._teamBase.rank = parent._teamBase.rank / innerSize;
  ans._teamBase.stride = parent._teamBase.stride * innerSize;
  return ans;
}

// Return the index'th element of parent minus subset (set difference).
FLAGCX_HOST_DEVICE_INLINE_FUNC int
flagcxTeamRankInDifference(flagcxTeam parent, flagcxTeam subset, int index) {
  int stride = subset._teamBase.stride / parent._teamBase.stride;
  int below = parent._teamBase.rank - subset._teamBase.rank * stride;
  if (stride < 0) {
    stride = -stride;
    below -= (subset._teamBase.nRanks - 1) * stride;
  }
  if (index < below) {
    return index;
  } else if (index - below < (subset._teamBase.nRanks - 1) * (stride - 1)) {
    return below + 1 + ((index - below) / (stride - 1)) * stride +
           (index - below) % (stride - 1);
  } else {
    return below + 1 + (subset._teamBase.nRanks - 1) * stride +
           (index - below - (subset._teamBase.nRanks - 1) * (stride - 1));
  }
}

// ---- Comm-dependent team conversions ----

// Convert team rank to world rank.
FLAGCX_DEVICE_INLINE_FUNC int
flagcxTeamRankToWorld(const flagcxDevComm &devComm, flagcxTeam team, int rank) {
  return flagcxResolvePeer(team._teamBase, rank, devComm.getRank(),
                           devComm.getSize());
}

// Convert team rank to intra-node rank.
FLAGCX_DEVICE_INLINE_FUNC int
flagcxTeamRankToIntra(const flagcxDevComm &devComm, flagcxTeam team, int rank) {
  return flagcxResolvePeer(team._teamBase, rank, devComm.getIntraRank(),
                           devComm.getIntraSize());
}

// ============================================================
// Section 6: Cooperative Group Types
//
// Platform-neutral cooperative groups for device-side synchronization.
// Naming: "Tile" = N PEs cooperating (avoids vendor-specific
//         Warp/Wave/Subgroup terms).
//
// All implementations live in CommTraits; these are thin wrappers.
// ============================================================

// ---- 6a. flagcxCoopBlock — CTA-level cooperative group ----
struct flagcxCoopBlock {
  typename DeviceAPI::CoopBlock _base;

  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxCoopBlock() : _base() {}

  FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
    return _base.threadRank();
  }
  FLAGCX_DEVICE_INLINE_FUNC int size() const { return _base.size(); }
  FLAGCX_DEVICE_INLINE_FUNC void sync() { _base.sync(); }
};

// ---- 6b. flagcxCoopTile<N> — Tile of N threads within a warp ----
template <int N>
struct flagcxCoopTile {
  typename DeviceAPI::template CoopTile<N> _base;

#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_PPU_ADAPTOR)
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxCoopTile() : _base() {
#if defined(__CUDA_ARCH__) || defined(FLAGCX_PPU_DEVICE_COMPILE)
    // A fixed-width tile cannot silently shrink at the end of the block.
    if (N > 1 && (FLAGCX_THREAD_IDX_X / N + 1) * N > FLAGCX_BLOCK_DIM_X)
      FLAGCX_DEVICE_TRAP();
#endif
  }
#endif

  FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
    return _base.threadRank();
  }
  FLAGCX_DEVICE_INLINE_FUNC int size() const { return N; }
  FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t laneMask() const {
    return _base.laneMask();
  }
  FLAGCX_DEVICE_INLINE_FUNC void sync() { _base.sync(); }
};

template <int N>
struct PlatformTileWidth<flagcxCoopTile<N>> {
  static constexpr int value = N;
};

// ---- 6c. flagcxCoopThread — single-thread alias ----
typedef flagcxCoopTile<1> flagcxCoopThread;

// ---- 6d. flagcxCoopWarp — full-warp alias ----
typedef flagcxCoopTile<DeviceAPI::Intrin::simtWidth> flagcxCoopWarp;

// ---- 6e. flagcxCoopTileSpan — consecutive tiles with named barrier ----
struct flagcxCoopTileSpan {
  typename DeviceAPI::CoopTileSpan _base;

  FLAGCX_DEVICE_INLINE_FUNC flagcxCoopTileSpan(int t0, int nTiles, int id)
      : _base(t0, nTiles, id) {
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_PPU_ADAPTOR)
    // The underlying constructor has already validated the span bounds.
    const int tile = FLAGCX_THREAD_IDX_X / DeviceAPI::Intrin::simtWidth;
    if (tile < t0 || tile - t0 >= nTiles)
      FLAGCX_DEVICE_TRAP();
#endif
  }

  FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
    return _base.threadRank();
  }
  FLAGCX_DEVICE_INLINE_FUNC int size() const { return _base.size(); }
  FLAGCX_DEVICE_INLINE_FUNC void sync() { _base.sync(); }
};

// ---- 6f. flagcxCoopLanes — arbitrary lane bitmask ----
struct flagcxCoopLanes {
  typename DeviceAPI::CoopLanes _base;

  FLAGCX_DEVICE_INLINE_FUNC
  flagcxCoopLanes(flagcxLaneMask_t lmask = DeviceAPI::Intrin::fullMask())
      : _base(lmask) {
#if defined(USE_NVIDIA_ADAPTOR) || defined(USE_PPU_ADAPTOR)
    if (!(lmask & (flagcxLaneMask_t{1} << DeviceAPI::Intrin::lane())))
      FLAGCX_DEVICE_TRAP();
#endif
  }

  FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
    return _base.threadRank();
  }
  FLAGCX_DEVICE_INLINE_FUNC int size() const { return _base.size(); }
  FLAGCX_DEVICE_INLINE_FUNC void sync() { _base.sync(); }
  FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t laneMask() const {
    return platformLaneMask(_base, 0);
  }
  FLAGCX_DEVICE_API_DEPRECATED("use laneMask()")
  FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t getLmask() const {
    return laneMask();
  }
};

// ---- 6h. flagcxCoopAny — type-erased cooperative group ----
// Compatibility facade for existing C++ consumers and opaque IR storage.
// Prefer concrete groups in new C++ calls so dispatch retains their type.
struct flagcxCoopAny {
  typename DeviceAPI::CoopAny _base;

  flagcxCoopAny() = default;
  flagcxCoopAny(flagcxCoopAny const &) = default;

  FLAGCX_DEVICE_INLINE_FUNC flagcxCoopAny(flagcxCoopBlock b) : _base(b._base) {}
  template <int N>
  FLAGCX_DEVICE_INLINE_FUNC flagcxCoopAny(flagcxCoopTile<N> t)
      : _base(t._base) {}
  FLAGCX_DEVICE_INLINE_FUNC flagcxCoopAny(flagcxCoopTileSpan s)
      : _base(s._base) {}
  FLAGCX_DEVICE_INLINE_FUNC flagcxCoopAny(flagcxCoopLanes l) : _base(l._base) {}

  FLAGCX_DEVICE_INLINE_FUNC int threadRank() const {
    return _base.threadRank();
  }
  FLAGCX_DEVICE_INLINE_FUNC int size() const { return _base.size(); }
  FLAGCX_DEVICE_INLINE_FUNC void sync() { _base.sync(); }
};

// ---- 6h. Free functions ----

// flagcxCoopGetLaneMask: get the active lane bitmask for a cooperative group
template <int N>
FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t
flagcxCoopGetLaneMask(flagcxCoopTile<N> coop) {
  return coop.laneMask();
}
FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t
flagcxCoopGetLaneMask(flagcxCoopBlock) {
  return DeviceAPI::Intrin::fullMask();
}
FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t
flagcxCoopGetLaneMask(flagcxCoopLanes coop) {
  return coop.laneMask();
}
FLAGCX_DEVICE_INLINE_FUNC flagcxLaneMask_t
flagcxCoopGetLaneMask(flagcxCoopTileSpan) {
  return DeviceAPI::Intrin::fullMask();
}

// flagcxCoopIsThread: compile-time check if group is a single thread
template <int N>
FLAGCX_DEVICE_INLINE_FUNC bool flagcxCoopIsThread(flagcxCoopTile<N>) {
  return N == 1;
}
FLAGCX_DEVICE_INLINE_FUNC bool flagcxCoopIsThread(flagcxCoopBlock) {
  return false;
}
FLAGCX_DEVICE_INLINE_FUNC bool flagcxCoopIsThread(flagcxCoopLanes) {
  return false;
}
FLAGCX_DEVICE_INLINE_FUNC bool flagcxCoopIsThread(flagcxCoopTileSpan) {
  return false;
}

// flagcxCoopWithinTile: compile-time check if group fits within a single tile
template <int N>
FLAGCX_DEVICE_INLINE_FUNC bool flagcxCoopWithinTile(flagcxCoopTile<N>) {
  return true;
}
FLAGCX_DEVICE_INLINE_FUNC bool flagcxCoopWithinTile(flagcxCoopBlock) {
  return false;
}
FLAGCX_DEVICE_INLINE_FUNC bool flagcxCoopWithinTile(flagcxCoopLanes) {
  return true;
}
FLAGCX_DEVICE_INLINE_FUNC bool flagcxCoopWithinTile(flagcxCoopTileSpan) {
  return false;
}

// flagcxCoopCoalesced: get a cooperative group of active/safe threads
FLAGCX_DEVICE_INLINE_FUNC flagcxCoopLanes flagcxCoopCoalesced() {
  return flagcxCoopLanes{DeviceAPI::Intrin::activemask()};
}
template <typename Coop>
FLAGCX_DEVICE_INLINE_FUNC flagcxCoopWarp flagcxCoopCoalesced(Coop) {
  return flagcxCoopWarp();
}
FLAGCX_DEVICE_INLINE_FUNC flagcxCoopLanes
flagcxCoopCoalesced(flagcxCoopLanes coop) {
  return coop;
}
template <int N>
FLAGCX_DEVICE_INLINE_FUNC flagcxCoopTile<N>
flagcxCoopCoalesced(flagcxCoopTile<N> coop) {
  return coop;
}

// ============================================================
// Section 7: flagcxDevBarrier — Barrier Session Wrappers
//
// Thin wrappers delegating to DeviceAPI::Barrier<Tag>.
// No #ifdef FLAGCX_DEVICE_API_VENDOR — dispatch resolved by CommTraits.
// ============================================================

// Primary template
template <typename Tag, typename Coop>
struct flagcxDevBarrier;

// ---- Intra ----
template <typename Coop>
struct flagcxDevBarrier<flagcxTeamTagIntra, Coop> {
  typename DeviceAPI::template Barrier<flagcxTeamTagIntra, Coop> _impl;

  FLAGCX_DEVICE_INLINE_FUNC
  flagcxDevBarrier() : _impl() {}

  FLAGCX_DEVICE_INLINE_FUNC
  flagcxDevBarrier(Coop coop, const flagcxDevComm &devComm, flagcxTeam team,
                   uint32_t index, bool multimem = false,
                   flagcxMulticastHandle mcHandle = {})
      : _impl(coop, devComm._commBase, team._teamBase, index, multimem,
              mcHandle._multimemBase) {}

  FLAGCX_DEVICE_INLINE_FUNC void
  arrive(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    if (!flagcxValidBarrierArriveOrder(order))
      return flagcxRejectDeviceOperation();
    _impl.arrive(order);
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  wait(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    if (!flagcxValidBarrierWaitOrder(order))
      return flagcxRejectDeviceOperation();
    _impl.wait(order);
  }

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel) {
    if (!flagcxValidBarrierSyncOrder(order))
      return flagcxRejectDeviceOperation();
    _impl.sync(order);
  }
};

// ============================================================
// Section 8: Pointer Access Functions (Inline Wrappers)
//
// Peer access delegates to Window, which owns any IPC peer mapping. Local
// access retains a raw-pointer fallback for non-XPU backends without a window.
//
// Return type is deduced so the xpu3 device pass keeps the vendor's
// __global_ptr__ (address-space 1) pointer type instead of forcing a
// lossy conversion into a generic void* (which is 32-bit on that pass).
// ============================================================
FLAGCX_DEVICE_INLINE_FUNC auto flagcxGetPeerPointer(const flagcxDevMem &mem,
                                                    size_t offset,
                                                    flagcxTeam team, int peer)
    -> decltype(mem._winBase.getPeerPointer(offset, team._teamBase, peer)) {
  return mem._winBase.getPeerPointer(offset, team._teamBase, peer);
}

FLAGCX_DEVICE_INLINE_FUNC auto
flagcxGetPeerPointerWithAccess(const flagcxDevMem &mem, size_t offset,
                               flagcxTeam team, int peer,
                               flagcxDeviceMemoryAccessIntent_t intent)
    -> decltype(mem._winBase.getPeerPointer(offset, team._teamBase, peer,
                                            intent)) {
  return mem._winBase.getPeerPointer(offset, team._teamBase, peer, intent);
}

// Legacy RW must still call the no-intent API (XSHMEM rejects it).
// Only directional modes are forwarded to the intent overloads.
static FLAGCX_DEVICE_INLINE_FUNC bool
flagcxLegacyDirectionalIntent(flagcxDevPeerAccess_t access,
                              flagcxDeviceMemoryAccessIntent_t &intent) {
  if (access != flagcxDevPeerAccessReadOnly &&
      access != flagcxDevPeerAccessWriteOnly)
    return false;
  intent = static_cast<flagcxDeviceMemoryAccessIntent_t>(access);
  return true;
}

FLAGCX_DEVICE_API_DEPRECATED("use flagcxDeviceMemoryAccessIntent_t")
FLAGCX_DEVICE_INLINE_FUNC auto
flagcxGetPeerPointerWithAccess(const flagcxDevMem &mem, size_t offset,
                               flagcxTeam team, int peer,
                               flagcxDevPeerAccess_t access)
    -> decltype(mem._winBase.getPeerPointer(offset, team._teamBase, peer)) {
  if (access == flagcxDevPeerAccessReadWrite)
    return flagcxGetPeerPointer(mem, offset, team, peer);
  flagcxDeviceMemoryAccessIntent_t intent;
  if (!flagcxLegacyDirectionalIntent(access, intent))
    return nullptr;
  return flagcxGetPeerPointerWithAccess(mem, offset, team, peer, intent);
}

FLAGCX_DEVICE_INLINE_FUNC auto flagcxGetLocalPointer(const flagcxDevMem &mem,
                                                     size_t offset)
    -> decltype(mem._winBase.getLocalPointer(offset)) {
// Default and CCL windows also bound unregistered local views.
#if defined(FLAGCX_DEVICE_API_VENDOR) && !defined(__xpu__) &&                  \
    !defined(FLAGCX_COMM_TRAITS_CCL)
  if (!mem._winBase.hasAccess())
    return flagcxOffsetPointer(mem._rawPtr, offset);
#endif
  return mem._winBase.getLocalPointer(offset);
}

FLAGCX_DEVICE_INLINE_FUNC auto
flagcxGetMulticastPointer(const flagcxDevMem &mem, size_t offset,
                          const flagcxDevComm &devComm)
    -> decltype(mem._winBase.getMulticastPointer(
        offset, devComm.getMulticastHandle())) {
  return mem._winBase.getMulticastPointer(offset, devComm.getMulticastHandle());
}

// ---- Additional pointer functions ----

FLAGCX_DEVICE_INLINE_FUNC auto flagcxGetIntraPointer(const flagcxDevMem &mem,
                                                     size_t offset, int peer)
    -> decltype(mem._winBase.getIntraPointer(offset, peer)) {
  return mem._winBase.getIntraPointer(offset, peer);
}

FLAGCX_DEVICE_INLINE_FUNC auto
flagcxGetIntraPointerWithAccess(const flagcxDevMem &mem, size_t offset,
                                int peer,
                                flagcxDeviceMemoryAccessIntent_t intent)
    -> decltype(mem._winBase.getIntraPointer(offset, peer, intent)) {
  return mem._winBase.getIntraPointer(offset, peer, intent);
}

FLAGCX_DEVICE_API_DEPRECATED("use flagcxDeviceMemoryAccessIntent_t")
FLAGCX_DEVICE_INLINE_FUNC auto
flagcxGetIntraPointerWithAccess(const flagcxDevMem &mem, size_t offset,
                                int peer, flagcxDevPeerAccess_t access)
    -> decltype(mem._winBase.getIntraPointer(offset, peer)) {
  if (access == flagcxDevPeerAccessReadWrite)
    return flagcxGetIntraPointer(mem, offset, peer);
  flagcxDeviceMemoryAccessIntent_t intent;
  if (!flagcxLegacyDirectionalIntent(access, intent))
    return nullptr;
  return flagcxGetIntraPointerWithAccess(mem, offset, peer, intent);
}

// Without a team, peer is an intra-node rank.
FLAGCX_DEVICE_INLINE_FUNC auto flagcxGetPeerPointer(const flagcxDevMem &mem,
                                                    size_t offset, int peer)
    -> decltype(flagcxGetIntraPointer(mem, offset, peer)) {
  return flagcxGetIntraPointer(mem, offset, peer);
}

FLAGCX_DEVICE_INLINE_FUNC auto
flagcxGetPeerPointerWithAccess(const flagcxDevMem &mem, size_t offset, int peer,
                               flagcxDeviceMemoryAccessIntent_t intent)
    -> decltype(flagcxGetIntraPointerWithAccess(mem, offset, peer, intent)) {
  return flagcxGetIntraPointerWithAccess(mem, offset, peer, intent);
}

FLAGCX_DEVICE_API_DEPRECATED("use flagcxDeviceMemoryAccessIntent_t")
FLAGCX_DEVICE_INLINE_FUNC auto
flagcxGetPeerPointerWithAccess(const flagcxDevMem &mem, size_t offset, int peer,
                               flagcxDevPeerAccess_t access)
    -> decltype(mem._winBase.getIntraPointer(offset, peer)) {
  return flagcxGetIntraPointerWithAccess(mem, offset, peer, access);
}

// Multicast pointer with explicit MulticastHandle.
FLAGCX_DEVICE_INLINE_FUNC auto
flagcxGetMulticastPointer(const flagcxDevMem &mem, size_t offset,
                          flagcxMulticastHandle_t mmHandle)
    -> decltype(mem._winBase.getMulticastPointer(offset,
                                                 mmHandle._multimemBase)) {
  return mem._winBase.getMulticastPointer(offset, mmHandle._multimemBase);
}

// Reverse lookup: raw pointer → flagcxDevMem.
// Vendor: cooperative search through vendor window table.
// Default: not supported (returns empty flagcxDevMem).
template <typename Coop>
FLAGCX_DEVICE_INLINE_FUNC flagcxDevMem
flagcxFindMem(Coop coop, const flagcxDevComm &devComm, void const *ptr) {
  flagcxDevMem result;
  (void)coop;
  (void)devComm;
  (void)ptr;
  return result;
}

// ============================================================
// Section 8b: flagcxSymPtr<T> — Typed Symmetric Pointer
//
// Value type storing {flagcxDevMem, offset}. Provides typed
// pointer methods and type-aware arithmetic.
// Mirrors vendor's SymPtr<T>.
// ============================================================
template <typename T>
struct flagcxSymPtr {
  flagcxDevMem mem;
  size_t offset;

  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr() : mem(), offset(0) {}
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr(flagcxDevMem m, size_t off)
      : mem(m), offset(off) {}

  // Type conversion (e.g. flagcxSymPtr<float> → flagcxSymPtr<char>)
  template <typename U>
  FLAGCX_HOST_DEVICE_INLINE_FUNC operator flagcxSymPtr<U>() const {
    return {mem, offset};
  }

  // Typed pointer methods (delegate to free functions)
  FLAGCX_DEVICE_INLINE_FUNC T *localPtr() const {
    return (T *)flagcxGetLocalPointer(mem, offset);
  }
  FLAGCX_DEVICE_INLINE_FUNC T *peerPtr(flagcxTeam team, int peer) const {
    return (T *)flagcxGetPeerPointer(mem, offset, team, peer);
  }
  FLAGCX_DEVICE_INLINE_FUNC T *peerPtr(int peer) const {
    return (T *)flagcxGetPeerPointer(mem, offset, peer);
  }
  FLAGCX_DEVICE_INLINE_FUNC T *intraPtr(int peer) const {
    return (T *)flagcxGetIntraPointer(mem, offset, peer);
  }
  FLAGCX_DEVICE_INLINE_FUNC T *
  multicastPtr(const flagcxDevComm &devComm) const {
    return (T *)flagcxGetMulticastPointer(mem, offset, devComm);
  }
  FLAGCX_DEVICE_INLINE_FUNC T *
  multicastPtr(flagcxMulticastHandle_t mmHandle) const {
    return (T *)flagcxGetMulticastPointer(mem, offset, mmHandle);
  }

  // Type-aware pointer arithmetic (integer math, no UB)
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr<T> &operator+=(int d) {
    offset += d * sizeof(T);
    return *this;
  }
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr<T> &operator+=(unsigned int d) {
    offset += d * sizeof(T);
    return *this;
  }
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr<T> &operator+=(long d) {
    offset += d * sizeof(T);
    return *this;
  }
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr<T> &operator+=(unsigned long d) {
    offset += d * sizeof(T);
    return *this;
  }
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr<T> &operator+=(long long d) {
    offset += d * sizeof(T);
    return *this;
  }
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr<T> &
  operator+=(unsigned long long d) {
    offset += d * sizeof(T);
    return *this;
  }

  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr<T> &operator-=(int d) {
    offset -= d * sizeof(T);
    return *this;
  }
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr<T> &operator-=(unsigned int d) {
    offset -= d * sizeof(T);
    return *this;
  }
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr<T> &operator-=(long d) {
    offset -= d * sizeof(T);
    return *this;
  }
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr<T> &operator-=(unsigned long d) {
    offset -= d * sizeof(T);
    return *this;
  }
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr<T> &operator-=(long long d) {
    offset -= d * sizeof(T);
    return *this;
  }
  FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr<T> &
  operator-=(unsigned long long d) {
    offset -= d * sizeof(T);
    return *this;
  }
};

// Free operators for flagcxSymPtr<T>
template <typename T, typename Int>
FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr<T> operator+(flagcxSymPtr<T> p,
                                                         Int d) {
  return p += d;
}
template <typename T, typename Int>
FLAGCX_HOST_DEVICE_INLINE_FUNC flagcxSymPtr<T> operator-(flagcxSymPtr<T> p,
                                                         Int d) {
  return p -= d;
}
template <typename T>
FLAGCX_HOST_DEVICE_INLINE_FUNC ptrdiff_t operator-(flagcxSymPtr<T> a,
                                                   flagcxSymPtr<T> b) {
  return ((ptrdiff_t)a.offset - (ptrdiff_t)b.offset) / (ptrdiff_t)sizeof(T);
}
template <typename T>
FLAGCX_HOST_DEVICE_INLINE_FUNC bool operator==(flagcxSymPtr<T> a,
                                               flagcxSymPtr<T> b) {
  return a.mem._winBase == b.mem._winBase && a.offset == b.offset;
}
template <typename T>
FLAGCX_HOST_DEVICE_INLINE_FUNC bool operator!=(flagcxSymPtr<T> a,
                                               flagcxSymPtr<T> b) {
  return !(a == b);
}

#endif // FLAGCX_DEVICE_COMPILE

// ============================================================
// Section 9: Constants
// ============================================================
#ifndef FLAGCX_DEVICE_CTA_COUNT
#define FLAGCX_DEVICE_CTA_COUNT 36
#endif
#ifndef FLAGCX_DEVICE_THREADS_PER_CTA
#define FLAGCX_DEVICE_THREADS_PER_CTA 512
#endif

// ============================================================
// Sections 9b-12: flagcxDevNet + Barriers (device-only)
// ============================================================
#ifdef FLAGCX_DEVICE_COMPILE

// Explicit Net and auto-routed transfers use the same rank coordinates.
// A negative intra rank may require transport. A negative world rank is
// invalid.
struct flagcxTransferPeers {
  int worldPeer;
  int intraPeer;

  template <class Comm>
  FLAGCX_DEVICE_INLINE_FUNC bool resolve(const Comm &comm, flagcxTeam team,
                                         int peer, const flagcxDevMem *local,
                                         size_t offset, size_t bytes) {
    const int rank = comm.getIntraRank();
    const int size = comm.getIntraSize();
    if (rank < 0 || rank >= size)
      return false;
    worldPeer =
        flagcxResolvePeer(team._teamBase, peer, comm.getRank(), comm.getSize());
    intraPeer = flagcxResolvePeer(team._teamBase, peer, rank, size);
    return worldPeer >= 0 &&
           (!local || local->_winBase.validRange(offset, bytes, rank));
  }
};

// ============================================================
// Section 10: flagcxDevNet — Device Net
//
// Thin wrapper around DeviceAPI::Net. Adds flagcxDevComm-accepting
// ctor, defined here after flagcxDevComm and flagcxDevMem are fully defined.
// ============================================================
struct flagcxDevNet : DeviceAPI::Net {
  int _nInterPeers;
  flagcxDevObjectPtr<unsigned int> _gridBarrierState;

  // The default allows all callers on this device to share the Net resources.
  // Block/Thread are caller ownership promises and do not select an owner.
  // Logical IDs wrapping to the same physical context share all slots.
  // A SET ticket has one ordered writer per (context, slot, source, target).
  // ACLSHMEM also requires a single AI core to own each 64-byte line of
  // sent tickets, even for different targets. Use distinct Signal IDs for
  // concurrent writers sharing an effective context.
  // Only one consumer group advances a shadow. Before resetting, stop and
  // drain old submissions and wait for consumption (ACK, returned credit or
  // a phase barrier after consumption). Local completion alone is insufficient.
  // Only the owner resets. Release the next generation after that reset.
  FLAGCX_DEVICE_INLINE_FUNC
  flagcxDevNet(const flagcxDevComm &devComm, int idx,
               flagcxDevNetResourceSharingMode_t sharingMode =
                   flagcxDevNetResourceSharingDevice)
      : DeviceAPI::Net(devComm._commBase,
                       devComm._contextCount > 0 ? idx % devComm._contextCount
                                                 : 0,
                       sharingMode),
        _nInterPeers(devComm._nInterPeers),
        _gridBarrierState(devComm._gridBarrierState) {
    // Guard against division by zero if contextCount is 0
  }

  FLAGCX_DEVICE_INLINE_FUNC bool isValid() const {
    return DeviceAPI::Net::isValid();
  }

  // SHMEM backends expose their own symmetric user slots. Default validates
  // the selected provider, and GIN owns the native descriptor and slot IDs.
  template <class Action>
  FLAGCX_DEVICE_INLINE_FUNC bool validAction(Action action) const {
#if defined(FLAGCX_COMM_TRAITS_SHMEM)
    return validPutAction(this->_dc.signalCount, this->_dc.counterCount,
                          flagcxBackendCompletionBits<DeviceAPI>::value,
                          action);
#else
    (void)action;
    return true;
#endif
  }

  // A cached Net and the current communicator must both describe valid
  // storage before a direct write. A local counter alone needs no FIFO.
  FLAGCX_DEVICE_INLINE_FUNC bool validAction(const flagcxDevComm &,
                                             flagcxDevNet_None) const {
    return true;
  }
  FLAGCX_DEVICE_INLINE_FUNC bool validAction(const flagcxDevComm &comm,
                                             flagcxDevNet_CounterInc la) const {
#if defined(FLAGCX_COMM_TRAITS_SHMEM)
    return comm._commBase.counterBuffer && isValid() && validAction(la) &&
           getContextId() >= 0 && getContextId() < comm._contextCount;
#elif defined(FLAGCX_DEVICE_API_VENDOR)
    (void)comm;
    (void)la;
    return isValid();
#else
    return comm._commBase.validCounterStorage() &&
           this->getCounterPtr(la.counter) != nullptr;
#endif
  }

  static FLAGCX_DEVICE_INLINE_FUNC bool
  validCompletionRead(int bits, flagcxDeviceMemoryOrder_t order,
                      bool providerChecksWidth = false) {
    constexpr int width = flagcxBackendCompletionBits<DeviceAPI>::value;
    return flagcxAtomic::validOrder(AtomicOp::Load, order) &&
           (providerChecksWidth ||
            (bits > 0 && bits <= width && (width != 32 || bits == 32)));
  }

  template <class Action>
  FLAGCX_DEVICE_INLINE_FUNC bool
  validCompletionRead(Action action, int bits, flagcxDeviceMemoryOrder_t order,
                      bool providerChecksWidth = false) const {
    return validAction(action) &&
           validCompletionRead(bits, order, providerChecksWidth);
  }

  FLAGCX_DEVICE_INLINE_FUNC uint64_t readSignal(
      flagcxDevSignal_t signalId,
      int bits = flagcxBackendCompletionBits<DeviceAPI>::value,
      flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcquire) const {
    if (!validCompletionRead(flagcxDevNet_SignalInc{signalId}, bits, order,
                             usesGda())) {
      flagcxRejectDeviceOperation();
      return 0;
    }
    return DeviceAPI::Net::readSignal(signalId, bits, order);
  }

  template <typename Coop>
  FLAGCX_DEVICE_INLINE_FUNC void flush(
      Coop coop,
      flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcquire) const {
    DeviceAPI::Net::flush(coop._base, order);
  }

  template <typename Coop>
  FLAGCX_DEVICE_INLINE_FUNC void waitSignal(
      Coop coop, flagcxDevSignal_t signalId, uint64_t least,
      int bits = flagcxBackendCompletionBits<DeviceAPI>::value,
      flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcquire) const {
    if (!validCompletionRead(flagcxDevNet_SignalInc{signalId}, bits, order,
                             usesGda()))
      return flagcxRejectDeviceOperation();
    DeviceAPI::Net::waitSignal(coop._base, signalId, least, bits, order);
  }

  template <typename Coop>
  FLAGCX_DEVICE_INLINE_FUNC void waitSignalMeetShadow(
      Coop coop, flagcxDevSignal_t signalId,
      int bits = flagcxBackendCompletionBits<DeviceAPI>::value,
      flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcquire) const {
    if (!validCompletionRead(flagcxDevNet_SignalInc{signalId}, bits, order))
      return flagcxRejectDeviceOperation();
    DeviceAPI::Net::waitSignalMeetShadow(coop._base, signalId, bits, order);
  }

  // One cooperative group owns (effective context, signal) until return.
  // Follow advances to the observed value, including excess arrivals. Each
  // participant can request its own copy of the old shadow and actual delta.
  template <typename Coop, typename Uint>
  FLAGCX_DEVICE_INLINE_FUNC void waitSignalFollowShadow(
      Coop coop, flagcxDevSignal_t signalId, Uint leastDelta, Uint *before,
      Uint *delta, int bits = flagcxBackendCompletionBits<DeviceAPI>::value,
      flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcquire) const {
    if (!validCompletionRead(flagcxDevNet_SignalInc{signalId}, bits, order))
      return flagcxRejectDeviceOperation();
    DeviceAPI::Net::waitSignalFollowShadow(coop._base, signalId, leastDelta,
                                           before, delta, bits, order);
  }

  template <typename Coop>
  FLAGCX_DEVICE_INLINE_FUNC void waitCounter(
      Coop coop, flagcxDevCounter_t counterId, uint64_t least,
      int bits = flagcxBackendDefaultCounterBits<DeviceAPI>::value,
      flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcquire) const {
    if (!validCompletionRead(flagcxDevNet_CounterInc{counterId}, bits, order))
      return flagcxRejectDeviceOperation();
    DeviceAPI::Net::waitCounter(coop._base, counterId, least, bits, order);
  }

  FLAGCX_DEVICE_INLINE_FUNC uint64_t readCounter(
      flagcxDevCounter_t counterId,
      int bits = flagcxBackendDefaultCounterBits<DeviceAPI>::value,
      flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcquire) const {
    if (!validCompletionRead(flagcxDevNet_CounterInc{counterId}, bits, order)) {
      flagcxRejectDeviceOperation();
      return 0;
    }
    return DeviceAPI::Net::readCounter(counterId, bits, order);
  }

  // ---- Two-sided ----
  // All members issue the same operation in the same order with identical
  // transport, window, offset, count, datatype and peer. Default Proxy
  // submits once and returns the leader's result to the entire group.
  template <typename Coop>
  FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t send(Coop coop,
                                                const flagcxDevMem &mem,
                                                size_t offset, size_t count,
                                                flagcxDataType_t datatype,
                                                int peer) const {
    return DeviceAPI::Net::send(coop._base, mem._winBase, offset, count,
                                datatype, peer);
  }

  template <typename Coop>
  FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t recv(Coop coop,
                                                const flagcxDevMem &mem,
                                                size_t offset, size_t count,
                                                flagcxDataType_t datatype,
                                                int peer) const {
    return DeviceAPI::Net::recv(coop._base, mem._winBase, offset, count,
                                datatype, peer);
  }

  template <typename Coop>
  FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t term(Coop coop) const {
    return DeviceAPI::Net::term(coop._base);
  }

  template <typename Coop>
  FLAGCX_DEVICE_INLINE_FUNC flagcxResult_t wait(Coop coop) const {
    return DeviceAPI::Net::wait(coop._base);
  }

  // Used by plain data operations and Flush on the selected context.
  FLAGCX_DEVICE_INLINE_FUNC bool isDataTransportReady() const {
#ifdef FLAGCX_DEVICE_API_VENDOR
    return this->_dc.isOneSidedTransportReady() && isValid();
#else
    return DeviceAPI::Net::isDataTransportReady();
#endif
  }

  // GDA validates each caller's request in the provider, where the whole
  // cooperative group can vote before any lane reserves queue space.
  FLAGCX_DEVICE_INLINE_FUNC bool usesGda() const {
#if defined(FLAGCX_USE_XPU_NETIO)
    return this->context().useGda;
#else
    return false;
#endif
  }

  // GDA writes validate all lanes together before reserving queue space.
  FLAGCX_DEVICE_INLINE_FUNC bool
  validNetTransfer(flagcxTeam team, int peer, const flagcxDevMem &remote,
                   size_t remoteOffset, size_t bytes,
                   const flagcxDevMem *local = nullptr,
                   size_t localOffset = 0) const {
    flagcxTransferPeers peers;
    return remote.hasWindow() && (!local || local->hasWindow()) &&
           peers.resolve(this->_dc, team, peer, local, localOffset, bytes) &&
           remote._winBase.validRange(remoteOffset, bytes, peers.intraPeer);
  }

  // ---- One-sided: put ----
  template <typename RemoteAction = flagcxDevNet_None,
            typename LocalAction = flagcxDevNet_None,
            typename Coop = flagcxCoopBlock, typename Desc = flagcxDevNet_None>
  FLAGCX_DEVICE_INLINE_FUNC void
  put(flagcxTeam team, int peer, const flagcxDevMem &dst, size_t dstOffset,
      const flagcxDevMem &src, size_t srcOffset, size_t bytes,
      RemoteAction ra = flagcxDevNet_None{},
      LocalAction la = flagcxDevNet_None{}, Coop coop = flagcxCoopBlock{},
      Desc desc = flagcxDevNet_None{},
      flagcxDeviceScope_t ar = flagcxDeviceScopeThread,
      flagcxDeviceScope_t es = flagcxDeviceScopeDevice) const {
    if (!isDataTransportReady() || !validAction(ra) || !validAction(la))
      return flagcxRejectDeviceOperation();
    if (!usesGda() &&
        !validNetTransfer(team, peer, dst, dstOffset, bytes, &src, srcOffset))
      return flagcxRejectDeviceOperation();
    DeviceAPI::Net::put(team._teamBase, peer, dst._winBase, dstOffset,
                        src._winBase, srcOffset, bytes, ra, la, coop._base,
                        desc, ar, es);
  }

  // ---- One-sided: signal ----
  template <typename RemoteAction, typename Coop = flagcxCoopBlock,
            typename Desc = flagcxDevNet_None>
  FLAGCX_DEVICE_INLINE_FUNC void
  signal(flagcxTeam team, int peer, RemoteAction ra,
         Coop coop = flagcxCoopBlock{}, Desc desc = flagcxDevNet_None{},
         flagcxDeviceScope_t ar = flagcxDeviceScopeThread,
         flagcxDeviceScope_t es = flagcxDeviceScopeDevice) const {
    if (!validAction(ra))
      return flagcxRejectDeviceOperation();
    DeviceAPI::Net::signal(team._teamBase, peer, ra, coop._base, desc, ar, es);
  }

  // ---- One-sided: putValue ----
  template <typename T, typename RemoteAction = flagcxDevNet_None,
            typename Coop = flagcxCoopBlock, typename Desc = flagcxDevNet_None>
  FLAGCX_DEVICE_INLINE_FUNC void
  putValue(flagcxTeam team, int peer, const flagcxDevMem &dst, size_t dstOffset,
           T value, RemoteAction ra = flagcxDevNet_None{},
           Coop coop = flagcxCoopBlock{}, Desc desc = flagcxDevNet_None{},
           flagcxDeviceScope_t ar = flagcxDeviceScopeThread,
           flagcxDeviceScope_t es = flagcxDeviceScopeDevice) const {
    if (!isValid() || !this->_dc.isOneSidedTransportReady() || !validAction(ra))
      return flagcxRejectDeviceOperation();
    if (!usesGda() && !validNetTransfer(team, peer, dst, dstOffset, sizeof(T)))
      return flagcxRejectDeviceOperation();
    DeviceAPI::Net::putValue(team._teamBase, peer, dst._winBase, dstOffset,
                             value, ra, coop._base, desc, ar, es);
  }

  // ---- One-sided: get ----
  template <typename Coop = flagcxCoopBlock>
  FLAGCX_DEVICE_INLINE_FUNC void
  get(flagcxTeam team, int peer, const flagcxDevMem &src, size_t srcOffset,
      const flagcxDevMem &dst, size_t dstOffset, size_t bytes,
      Coop coop = flagcxCoopBlock{}) const {
    if (!isDataTransportReady() ||
        !validNetTransfer(team, peer, src, srcOffset, bytes, &dst, dstOffset) ||
        !this->supportsGet(team._teamBase, peer))
      return flagcxRejectDeviceOperation();
    DeviceAPI::Net::get(team._teamBase, peer, src._winBase, srcOffset,
                        dst._winBase, dstOffset, bytes, coop._base);
  }
};

// Typed view of the comm-owned array of pre-built contexts. The array lives in
// device memory, so its element pointer needs the platform's address-space tag;
// keeping the cast here lets callers write `auto nets = ...` and stay free of
// platform spellings. Defined after flagcxDevNet because it names it.
FLAGCX_DEVICE_INLINE_FUNC flagcxDevObjectPtr<const flagcxDevNet>
flagcxDevCommNetContexts(const flagcxDevComm &comm) {
  return static_cast<flagcxDevObjectPtr<const flagcxDevNet>>(comm._netContexts);
}

// Whether the comm actually carries pre-built contexts. Same condition
// flagcxDevNetGetFromCommS uses to decide it has nothing to hand out.
FLAGCX_DEVICE_INLINE_FUNC bool
flagcxDevCommHasNetContexts(const flagcxDevComm &comm) {
  return comm._contextCount > 0 && comm._netContexts != nullptr;
}

// ============================================================
// Section 11: flagcxDevBarrier<flagcxTeamTagInter> — Inter-Node Barrier
// ============================================================
// Each simultaneous Coop group needs a distinct barrier index. Corresponding
// groups on peer ranks use the same index; blockIdx.x is suitable when one
// Coop group per CTA participates.
// ---- Inter ----
template <typename Coop>
struct flagcxDevBarrier<flagcxTeamTagInter, Coop> {
  typename DeviceAPI::template Barrier<flagcxTeamTagInter, Coop> _impl;

  FLAGCX_DEVICE_INLINE_FUNC
  flagcxDevBarrier() : _impl() {}

  FLAGCX_DEVICE_INLINE_FUNC
  flagcxDevBarrier(Coop coop, const flagcxDevNet &net, flagcxTeam team,
                   uint32_t index)
      : _impl(coop, net, net._dc, team._teamBase, index, net._nInterPeers) {}

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    if (!flagcxValidBarrierSyncOrder(order))
      return flagcxRejectDeviceOperation();
    _impl.sync(order, fence);
  }
};

// ---- World ----
template <typename Coop>
struct flagcxDevBarrier<flagcxTeamTagWorld, Coop> {
  typename DeviceAPI::template Barrier<flagcxTeamTagWorld, Coop> _impl;

  // World barrier (intra + inter)
  FLAGCX_DEVICE_INLINE_FUNC
  flagcxDevBarrier(Coop coop, flagcxTeamTagWorld, const flagcxDevNet &net,
                   uint32_t index, bool multimem = false)
      : _impl(coop, flagcxTeamTagWorld{}, net, net._dc, index, multimem,
              net._nInterPeers) {}

  // Intra-only barrier
  FLAGCX_DEVICE_INLINE_FUNC
  flagcxDevBarrier(Coop coop, flagcxTeamTagIntra, const flagcxDevNet &net,
                   uint32_t index, bool multimem = false)
      : _impl(coop, flagcxTeamTagIntra{}, net, net._dc, index, multimem, 0) {}

  // Inter-only barrier
  FLAGCX_DEVICE_INLINE_FUNC
  flagcxDevBarrier(Coop coop, flagcxTeamTagInter, const flagcxDevNet &net,
                   uint32_t index, bool multimem = false)
      : _impl(coop, flagcxTeamTagInter{}, net, net._dc, index, multimem,
              net._nInterPeers) {}

  FLAGCX_DEVICE_INLINE_FUNC void
  sync(flagcxDeviceMemoryOrder_t order = flagcxDeviceMemoryOrderAcqRel,
       flagcxDevNetFenceLevel fence = flagcxDevNetFenceLevel::Relaxed) {
    if (!flagcxValidBarrierSyncOrder(order))
      return flagcxRejectDeviceOperation();
    _impl.sync(order, fence);
  }
};

// Backward-compatible aliases
template <typename Coop>
using flagcxIntraBarrierSession = flagcxDevBarrier<flagcxTeamTagIntra, Coop>;
template <typename Coop>
using flagcxInterBarrierSession = flagcxDevBarrier<flagcxTeamTagInter, Coop>;
template <typename Coop>
using flagcxBarrierSession = flagcxDevBarrier<flagcxTeamTagWorld, Coop>;

#endif // FLAGCX_DEVICE_COMPILE (Sections 9b-12)

#endif // FLAGCX_DEVICE_API_CORE_H_
