#ifndef FLAGCX_SETUP_TRACE_H_
#define FLAGCX_SETUP_TRACE_H_

#include "debug.h"

// Only control-plane preparation uses this helper. Formal perf runs disable
// INFO; diagnostic logs identify a blocked call even when it never returns.
template <class Call>
inline flagcxResult_t flagcxSetupCall(int rank, int peer, int channel,
                                      const char *direction,
                                      const char *operation, Call call) {
  INFO(FLAGCX_NET | FLAGCX_P2P,
       "Comm setup rank=%d peer=%d channel=%d direction=%s operation=%s begin",
       rank, peer, channel, direction, operation);
  const flagcxResult_t result = call();
  INFO(FLAGCX_NET | FLAGCX_P2P,
       "Comm setup rank=%d peer=%d channel=%d direction=%s operation=%s end "
       "result=%d",
       rank, peer, channel, direction, operation, result);
  return result;
}

// NET connect/accept may require many progress polls. Emit one begin and the
// eventual completion/error instead of logging every successful empty poll.
template <class Call>
inline flagcxResult_t flagcxSetupPollCall(int rank, int peer, int channel,
                                          const char *direction,
                                          const char *operation, bool *started,
                                          void **connection, Call call) {
  if (!*started) {
    INFO(
        FLAGCX_NET | FLAGCX_P2P,
        "Comm setup rank=%d peer=%d channel=%d direction=%s operation=%s begin",
        rank, peer, channel, direction, operation);
    *started = true;
  }
  const flagcxResult_t result = call();
  if (result != flagcxSuccess || *connection != nullptr)
    INFO(FLAGCX_NET | FLAGCX_P2P,
         "Comm setup rank=%d peer=%d channel=%d direction=%s operation=%s end "
         "result=%d",
         rank, peer, channel, direction, operation, result);
  return result;
}

#endif
