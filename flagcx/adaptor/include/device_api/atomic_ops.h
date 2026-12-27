/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_ATOMIC_OPS_H_
#define FLAGCX_ATOMIC_OPS_H_

#include "atomic_traits.h"

namespace flagcxAtomic {
template <AtomicOp Op, flagcxDeviceScope_t Scope>
FLAGCX_DEVICE_INLINE_FUNC bool check(flagcxDeviceMemoryOrder_t order) {
  static_assert(validScope(Scope), "invalid atomic scope");
  if (validOrder(Op, order))
    return true;
#if !defined(USE_MUSA_ADAPTOR)
  FLAGCX_DEVICE_TRAP();
#endif
  return false;
}

// Signed minimum has no positive counterpart. Form the additive inverse
// modulo the operand width, just like an integer atomic subtraction.
template <class T>
FLAGCX_DEVICE_INLINE_FUNC T additiveInverse(T value) {
  using U = typename std::make_unsigned<T>::type;
  return static_cast<T>(U(0) - static_cast<U>(value));
}

// A failed compare_exchange refreshes old. Even an unchanged value must
// complete an RMW to carry the requested ordering.
template <AtomicOp Op, class Ref, class T, class Order>
FLAGCX_DEVICE_INLINE_FUNC T fetchUpdate(Ref &ref, T value, Order order,
                                        Order relaxed) {
  static_assert(Op == AtomicOp::FetchMax || Op == AtomicOp::FetchOr ||
                    Op == AtomicOp::FetchAnd,
                "unsupported CAS operation");
  T old = ref.load(relaxed);
  for (;;) {
    const T desired = Op == AtomicOp::FetchMax  ? (old < value ? value : old)
                      : Op == AtomicOp::FetchOr ? T(old | value)
                                                : T(old & value);
    if (ref.compare_exchange_weak(old, desired, order, relaxed))
      return old;
  }
}

struct RefDefaults {
  static constexpr bool systemBitwiseCAS = false;
  template <flagcxDeviceScope_t Scope>
  static FLAGCX_DEVICE_INLINE_FUNC void beforeStore(flagcxDeviceMemoryOrder_t) {
  }
};

template <class Platform, class Native>
struct RefOps : Native {
  template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
  static FLAGCX_DEVICE_INLINE_FUNC T load(T *ptr,
                                          flagcxDeviceMemoryOrder_t order) {
    if (!check<AtomicOp::Load, Scope>(order))
      return T{};
    return Ref<T, Scope>{*ptr}.load(Native::toNativeOrder(order));
  }
  template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
  static FLAGCX_DEVICE_INLINE_FUNC void store(T *ptr, const T &value,
                                              flagcxDeviceMemoryOrder_t order) {
    if (!check<AtomicOp::Store, Scope>(order))
      return;
    Native::template beforeStore<Scope>(order);
    Ref<T, Scope>{*ptr}.store(value, Native::toNativeOrder(order));
  }

  template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
  static FLAGCX_DEVICE_INLINE_FUNC T fetchAdd(T *ptr, const T &value,
                                              flagcxDeviceMemoryOrder_t order) {
    if (!check<AtomicOp::FetchAdd, Scope>(order))
      return T{};
    return Ref<T, Scope>{*ptr}.fetch_add(value, Native::toNativeOrder(order));
  }

  template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
  static FLAGCX_DEVICE_INLINE_FUNC T fetchSub(T *ptr, const T &value,
                                              flagcxDeviceMemoryOrder_t order) {
    if (!check<AtomicOp::FetchSub, Scope>(order))
      return T{};
    return Ref<T, Scope>{*ptr}.fetch_sub(value, Native::toNativeOrder(order));
  }

  template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
  static FLAGCX_DEVICE_INLINE_FUNC T exchange(T *ptr, const T &value,
                                              flagcxDeviceMemoryOrder_t order) {
    if (!check<AtomicOp::Exchange, Scope>(order))
      return T{};
    return Ref<T, Scope>{*ptr}.exchange(value, Native::toNativeOrder(order));
  }

  template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
  static FLAGCX_DEVICE_INLINE_FUNC T fetchOr(T *ptr, const T &value,
                                             flagcxDeviceMemoryOrder_t order) {
    if (!check<AtomicOp::FetchOr, Scope>(order))
      return T{};
    Ref<T, Scope> ref{*ptr};
    return bitwise<AtomicOp::FetchOr>(ref, value, order, UseCAS<Scope>{});
  }

  template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
  static FLAGCX_DEVICE_INLINE_FUNC T fetchAnd(T *ptr, const T &value,
                                              flagcxDeviceMemoryOrder_t order) {
    if (!check<AtomicOp::FetchAnd, Scope>(order))
      return T{};
    Ref<T, Scope> ref{*ptr};
    return bitwise<AtomicOp::FetchAnd>(ref, value, order, UseCAS<Scope>{});
  }

  template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
  static FLAGCX_DEVICE_INLINE_FUNC T fetchMax(T *ptr, T value,
                                              flagcxDeviceMemoryOrder_t order) {
    Supported<Platform, AtomicOp::FetchMax, T, flagcxDeviceMemoryGlobal, Scope,
              flagcxDeviceMemoryOrderRelaxed>::require();
    if (!check<AtomicOp::FetchMax, Scope>(order))
      return T{};
    Ref<T, Scope> ref{*ptr};
    return fetchUpdate<AtomicOp::FetchMax>(
        ref, value, Native::toNativeOrder(order),
        Native::toNativeOrder(flagcxDeviceMemoryOrderRelaxed));
  }
  template <typename T, flagcxDeviceScope_t Scope = flagcxDeviceScopeSystem>
  static FLAGCX_DEVICE_INLINE_FUNC bool
  compareExchange(T *ptr, T &expected, const T &desired,
                  flagcxDeviceMemoryOrder_t order) {
    if (!check<AtomicOp::CompareExchange, Scope>(order))
      return false;
    return Ref<T, Scope>{*ptr}.compare_exchange_strong(
        expected, desired, Native::toNativeOrder(order));
  }

private:
  template <class T, flagcxDeviceScope_t Scope>
  using Ref = typename Native::template Ref<T, Scope>;
  template <flagcxDeviceScope_t Scope>
  using UseCAS =
      std::integral_constant<bool, Native::systemBitwiseCAS &&
                                       Scope == flagcxDeviceScopeSystem>;

  template <AtomicOp Op, class R, class T>
  static FLAGCX_DEVICE_INLINE_FUNC T bitwise(R &ref, T value,
                                             flagcxDeviceMemoryOrder_t order,
                                             std::true_type) {
    static_assert(std::is_integral<T>::value &&
                      (sizeof(T) == 4 || sizeof(T) == 8),
                  "bitwise CAS requires a 32/64-bit integer");
    return fetchUpdate<Op>(
        ref, value, Native::toNativeOrder(order),
        Native::toNativeOrder(flagcxDeviceMemoryOrderRelaxed));
  }
  template <AtomicOp Op, class R, class T>
  static FLAGCX_DEVICE_INLINE_FUNC T bitwise(R &ref, T value,
                                             flagcxDeviceMemoryOrder_t order,
                                             std::false_type) {
    return Op == AtomicOp::FetchOr
               ? ref.fetch_or(value, Native::toNativeOrder(order))
               : ref.fetch_and(value, Native::toNativeOrder(order));
  }
};
} // namespace flagcxAtomic
#endif
