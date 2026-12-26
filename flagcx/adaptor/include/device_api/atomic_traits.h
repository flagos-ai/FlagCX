/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_ATOMIC_TRAITS_H_
#define FLAGCX_ATOMIC_TRAITS_H_

#include "device_utils.h"
#include "flagcx_device_enums.h"
#include <stddef.h>
#include <type_traits>

// Device capabilities are independent of the compiler pass. In particular,
// host builtins in a device stub never grant a device capability.
struct NvidiaPlatform;
struct PpuPlatform;
struct MusaPlatform;
struct DuPlatform;
struct MetaxPlatform;
struct IluvatarPlatform;
struct AscendPlatform;
struct KunlunxinPlatform;
struct EnflamePlatform;

enum class AtomicOp {
  Load,
  Store,
  Exchange,
  CompareExchange,
  FetchAdd,
  FetchSub,
  FetchOr,
  FetchAnd,
  FetchMax
};

namespace flagcxAtomic {
// Accept integers here so a dynamic IR value can be checked before casting.
FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool validOrder(AtomicOp op,
                                                         int order) {
  return op >= AtomicOp::Load && op <= AtomicOp::FetchMax &&
         (order == flagcxDeviceMemoryOrderRelaxed ||
          order == flagcxDeviceMemoryOrderSeqCst ||
          (order == flagcxDeviceMemoryOrderAcquire && op != AtomicOp::Store) ||
          (order == flagcxDeviceMemoryOrderRelease && op != AtomicOp::Load) ||
          (order == flagcxDeviceMemoryOrderAcqRel && op > AtomicOp::Store));
}

FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool validScope(int scope) {
  return scope >= flagcxDeviceScopeSystem && scope <= flagcxDeviceScopeThread;
}

FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool permits(AtomicOp op, int intent) {
  return op >= AtomicOp::Load && op <= AtomicOp::FetchMax &&
         (intent == flagcxDeviceMemoryAccessIntentReadWrite ||
          (op == AtomicOp::Load &&
           intent == flagcxDeviceMemoryAccessIntentReadOnly) ||
          (op == AtomicOp::Store &&
           intent == flagcxDeviceMemoryAccessIntentWriteOnly));
}

// This checks the address and permissions while the mapping metadata is
// still available. A valid slot does not imply atomicity across participants.
template <class Word>
FLAGCX_HOST_DEVICE_INLINE_FUNC bool
validSlot(const Word *base, size_t available, AtomicOp op,
          flagcxDeviceMemoryAccessIntent_t intent) {
  return base && available >= sizeof(Word) &&
         reinterpret_cast<uintptr_t>(base) % sizeof(Word) == 0 &&
         permits(op, intent);
}

// Ordered control-word I/O (e.g. volatile + a fence) is not a general
// atomic load/store. It is usable only under the backend's writer protocol.
template <class Platform>
struct Capabilities {
  static FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool supports(AtomicOp, int,
                                                                int) {
    return false;
  }
  static FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool ordered(int) {
    return false;
  }
};

template <bool Max>
struct ScopedIntegers {
  static FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool
  supports(AtomicOp op, int bytes, int scope) {
    return (bytes == 4 || bytes == 8) && validScope(scope) &&
           op >= AtomicOp::Load &&
           op <= (Max ? AtomicOp::FetchMax : AtomicOp::FetchAnd);
  }
  static FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool ordered(int) {
    return false;
  }
};
template <>
struct Capabilities<NvidiaPlatform> : ScopedIntegers<true> {};
template <>
struct Capabilities<PpuPlatform> : ScopedIntegers<true> {};
template <>
struct Capabilities<MusaPlatform> : ScopedIntegers<true> {};
template <>
struct Capabilities<DuPlatform> : ScopedIntegers<false> {};
template <>
struct Capabilities<MetaxPlatform> : ScopedIntegers<false> {
  // A system fence does not prove system-wide RMW for a mapped allocation.
  static FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool
  supports(AtomicOp op, int bytes, int scope) {
    return scope != flagcxDeviceScopeSystem &&
           ScopedIntegers<false>::supports(op, bytes, scope);
  }
};
template <>
struct Capabilities<IluvatarPlatform> {
  static FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool
  supports(AtomicOp op, int bytes, int scope) {
    return bytes == 4 && scope != flagcxDeviceScopeSystem &&
           op > AtomicOp::Store &&
           ScopedIntegers<false>::supports(op, bytes, scope);
  }
  static FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool ordered(int bytes) {
    return bytes == 4 || bytes == 8;
  }
};
template <>
struct Capabilities<AscendPlatform> : Capabilities<void> {
  // u32 uses __gm__ overloads. The plain channel only admits u64.
  static FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool ordered(int bytes) {
    return bytes == 4 || bytes == 8;
  }
};
template <>
struct Capabilities<KunlunxinPlatform> : Capabilities<void> {
  static FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool ordered(int bytes) {
    return bytes == 8;
  }
};

// Global names the instruction address space, not the allocation owner.
// Peer and host participation require a separate per-mapping check.
template <class P, AtomicOp Op, class T, flagcxDeviceMemorySpace_t Space,
          flagcxDeviceScope_t Scope, flagcxDeviceMemoryOrder_t Order>
struct Supported {
  static constexpr bool value =
      Space == flagcxDeviceMemoryGlobal && std::is_integral<T>::value &&
      !std::is_const<T>::value && !std::is_volatile<T>::value &&
      Capabilities<P>::supports(Op, sizeof(T), Scope) && validOrder(Op, Order);

  static FLAGCX_HOST_DEVICE_INLINE_FUNC void require() {
    static_assert(
        value,
        "unsupported device atomic operation, type, space, scope or order");
  }
};
} // namespace flagcxAtomic
#endif
