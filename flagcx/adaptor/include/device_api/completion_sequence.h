/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_COMPLETION_SEQUENCE_H_
#define FLAGCX_COMPLETION_SEQUENCE_H_

#include "flagcx_kernel_core.h"
#include "notification.h"
#include <cstdint>
#include <type_traits>

// The sequence domain belongs to a protocol, not to its API parameter.
// A 64-bit Default counter still has a 56-bit default argument. Its wait
// uses numeric ordering and must not straddle a uint64_t rollover.
namespace flagcxCompletion {
constexpr uint32_t half32 = uint32_t{1} << 31;
constexpr uint32_t maxOutstanding32 = half32 - 1;

FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool ambiguous32(uint32_t a,
                                                          uint32_t b) {
  return a - b == half32;
}

// Distances greater than a half turn cannot be disambiguated from old
// observations. Producers must bound the *aggregate* outstanding distance.
FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool before32(uint32_t a, uint32_t b) {
  return b - a != 0 && b - a <= maxOutstanding32;
}

template <class Word>
FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr Word advance(Word current,
                                                      Word delta) {
  return static_cast<Word>(current + delta);
}

template <class Word>
FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr Word distance(Word now,
                                                       Word previous) {
  return static_cast<Word>(now - previous);
}

template <class Word>
FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr bool reached(Word observed,
                                                      Word target) {
  return sizeof(Word) == 4 ? distance(observed, target) <= maxOutstanding32
                           : observed >= target;
}

// Form the product in the GM address domain even on xpu3 (32-bit size_t).
FLAGCX_HOST_DEVICE_INLINE_FUNC constexpr uint64_t
offset(int context, uint64_t stride, unsigned slot, unsigned words = 1) {
  return (uint64_t(context) * stride + slot) * words;
}

// The access policy preserves the backend address space and cache operations.
template <class T, class P = volatile T *>
struct VolatileTicketAccess {
  using Word = T;
  using Ptr = P;
  static FLAGCX_DEVICE_INLINE_FUNC Word load(Ptr p) { return Word(*p); }
  static FLAGCX_DEVICE_INLINE_FUNC void store(Ptr p, Word value) { *p = value; }
  static FLAGCX_DEVICE_INLINE_FUNC void backoff(int &) {}
};

template <class Access>
struct TicketOps {
  using Word = typename Access::Word;
  using Ptr = typename Access::Ptr;

  // Only the owner advances a local slot. Transport retries reuse this value.
  static FLAGCX_DEVICE_INLINE_FUNC Word issue(Ptr sent, Word delta) {
    const Word next = advance(Access::load(sent), delta);
    Access::store(sent, next);
    return next;
  }

  // A public Signal may aggregate sources. A barrier polls one source at
  // a time. Reading the target never consumes or resets a Signal.
  template <class Read>
  static FLAGCX_DEVICE_INLINE_FUNC Word waitSignal(Read read, Word target) {
    int iter = 0;
    Word observed = read();
    while (!reached(observed, target)) {
      Access::backoff(iter);
      observed = read();
    }
    return observed;
  }

  // Consume exactly one arrival from one physical source, even when a
  // subsequent round is already visible. Only 32-bit sequences wrap.
  static FLAGCX_DEVICE_INLINE_FUNC void consume(Ptr arrival, Ptr consumed) {
    const Word target = advance(Access::load(consumed), Word(1));
    waitSignal([&]() { return Access::load(arrival); }, target);
    Access::store(consumed, target);
  }

  // A receiver resets only its baseline. Sender-owned slots keep their
  // absolute tickets across resets, including self-directed publications.
  static FLAGCX_DEVICE_INLINE_FUNC Word snapshot(Ptr received, int sources) {
    Word sum = 0;
    for (int src = 0; src < sources; ++src)
      sum = advance(sum, Access::load(received + src));
    return sum;
  }

  static FLAGCX_DEVICE_INLINE_FUNC Word value(Ptr received, int sources,
                                              Ptr baseline) {
    return distance(snapshot(received, sources), Access::load(baseline));
  }

  static FLAGCX_DEVICE_INLINE_FUNC void reset(Ptr received, int sources,
                                              Ptr baseline) {
    Access::store(baseline, snapshot(received, sources));
  }
};

// A symmetric slot denotes the same offset on every PE. Push targets the
// peer's inbox. Pull publishes locally and translates the address once on
// the waiting PE. Leave unsupported protocols (including Vendor) undefined.
template <class Protocol, class Transport>
struct NotificationOps;

template <class Transport>
struct NotificationOps<PushAtomic, Transport> {
  using Word = typename Transport::Word;
  using Ptr = typename Transport::Ptr;
  static FLAGCX_DEVICE_INLINE_FUNC void publish(Ptr inbox, Word delta, int pe) {
    Transport::add(inbox, delta, pe);
  }
};

template <class Transport>
struct NotificationOps<PushSingleWriter, Transport> {
  using Tickets = typename Transport::Tickets;
  using Word = typename Tickets::Word;
  using Ptr = typename Transport::Ptr;
  static FLAGCX_DEVICE_INLINE_FUNC void publish(Ptr sent, Ptr inbox, Word delta,
                                                int pe) {
    const Word ticket = Tickets::issue(sent, delta);
    // A transport may replay this ticket but must never reissue the delta.
    Transport::set(inbox, sent, ticket, pe);
  }
};

template <class Transport>
struct NotificationOps<PullSingleWriter, Transport> {
  using Tickets = typename Transport::Tickets;
  using Ptr = typename Transport::Ptr;
  static FLAGCX_DEVICE_INLINE_FUNC void publish(Ptr sent) {
    Tickets::issue(sent, 1);
  }
  static FLAGCX_DEVICE_INLINE_FUNC void consume(Ptr published, Ptr consumed,
                                                int pe) {
    Tickets::consume(Transport::peer(published, pe), consumed);
  }
};

// Receiver-local progress for one effective context and Signal ID. Keep the
// address space of the backend and the sequence width of the logical value.
template <class Word, class Ptr = volatile uint64_t *,
          class Access = VolatileTicketAccess<Word, Ptr>>
struct SignalShadow {
  Ptr ptr;
  FLAGCX_DEVICE_INLINE_FUNC Word loadShadow() const {
    return Access::load(ptr);
  }
  FLAGCX_DEVICE_INLINE_FUNC void storeShadow(Word value) const {
    Access::store(ptr, value);
  }
  FLAGCX_DEVICE_INLINE_FUNC void increase(Word delta) const {
    storeShadow(advance(loadShadow(), delta));
  }
};

// Leader-only waits must load the target after the group's entry sync.
template <class Coop, class Shadow, class Wait>
FLAGCX_DEVICE_INLINE_FUNC void meet(Coop coop, Shadow shadow, Wait wait) {
  coop.sync();
  if (coop.threadRank() == 0)
    wait(shadow.loadShadow());
  coop.sync();
}

template <class Word, class Uint>
FLAGCX_DEVICE_INLINE_FUNC void reportFollow(Word old, Word now, Uint *before,
                                            Uint *delta) {
  // The wait's bits argument does not narrow the consumed sequence.
  static_assert(std::is_integral<Uint>::value &&
                    std::is_unsigned<Uint>::value &&
                    sizeof(Uint) >= sizeof(Word),
                "FollowShadow requires an unsigned integer at least as wide as "
                "the signal sequence");
  if (before)
    *before = static_cast<Uint>(old);
  if (delta)
    *delta = static_cast<Uint>(distance(now, old));
}

// One cooperative group owns the shadow for the duration of the call.
// Snapshot before the wait's entry sync. Publish once and use the existing
// shadow as a broadcast slot, including for per-thread output pointers.
template <class Word, class Net, class Coop, class Shadow, class Uint,
          class Order>
FLAGCX_DEVICE_INLINE_FUNC void
follow(const Net &net, Coop coop, unsigned id, Shadow shadow, Uint leastDelta,
       Uint *before, Uint *delta, int bits, Order order) {
  coop.sync();
  const Word old = shadow.loadShadow();
  const Word target = advance(old, Word(leastDelta));
  coop.sync();
  net.waitSignal(coop, id, target, bits, order);
  if (coop.threadRank() == 0) {
    const Word observed = static_cast<Word>(net.readSignal(id, bits, order));
    // A provider can terminate the wait on error. Do not publish a target
    // it never observed.
    if (reached(observed, target))
      shadow.storeShadow(observed);
  }
  coop.sync();
  reportFollow(old, shadow.loadShadow(), before, delta);
  coop.sync();
}
} // namespace flagcxCompletion
#endif
