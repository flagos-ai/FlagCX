/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_NOTIFICATION_H_
#define FLAGCX_NOTIFICATION_H_

#include <type_traits>

// A mechanism describes one action, independently of the agent (e.g. CPU
// proxy) that executes it. SingleWriter requires exclusive ownership of the
// physical slot across all concurrent groups, including groups on one rank.
enum class CompletionMechanism { Atomic, SingleWriter, Vendor };

enum class NotificationDirection { Push, Pull };

namespace flagcxCompletion {
// Push updates the receiver's inbox. Pull exposes a sender-owned word for
// the receiver to read. Vendor operations have no FlagCX-visible direction.
template <CompletionMechanism Mechanism, NotificationDirection Direction>
struct Notification {
  static_assert(Mechanism != CompletionMechanism::Vendor,
                "Vendor owns notification delivery");
  static constexpr CompletionMechanism mechanism = Mechanism;
  static constexpr NotificationDirection direction = Direction;
};

struct VendorNotification {
  static constexpr CompletionMechanism mechanism = CompletionMechanism::Vendor;
};

using PushAtomic =
    Notification<CompletionMechanism::Atomic, NotificationDirection::Push>;
using PushSingleWriter = Notification<CompletionMechanism::SingleWriter,
                                      NotificationDirection::Push>;
using PullSingleWriter = Notification<CompletionMechanism::SingleWriter,
                                      NotificationDirection::Pull>;
} // namespace flagcxCompletion

// All current FlagCX-managed remote Signals are pushed. A local Counter
// has an update mechanism only, even when the transfer uses a peer mapping.
template <CompletionMechanism RemoteSignal, CompletionMechanism LocalCounter>
struct PutCompletion {
  using Signal = typename std::conditional<
      RemoteSignal == CompletionMechanism::Vendor,
      flagcxCompletion::VendorNotification,
      flagcxCompletion::Notification<RemoteSignal,
                                     NotificationDirection::Push>>::type;
  static constexpr CompletionMechanism remoteSignal = Signal::mechanism;
  static constexpr CompletionMechanism localCounter = LocalCounter;
};

#endif
