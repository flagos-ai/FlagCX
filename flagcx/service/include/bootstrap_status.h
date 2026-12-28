#pragma once

#include "bootstrap.h"
#include "check.h"

// The participants agree in rank order. This must also work before a host
// communicator exists or when allocation of its local context has failed.
static inline flagcxResult_t bootstrapConvergeStatus(bootstrapState *state,
                                                     int rank, int nranks,
                                                     flagcxResult_t local,
                                                     flagcxResult_t *common) {
  constexpr int root = 0;
  constexpr int gatherTag = 0x5960;
  constexpr int broadcastTag = 0x5961;
  int value = static_cast<int>(local);
  int result = value;
  if (rank == root) {
    for (int peer = 1; peer < nranks; peer++) {
      int peerValue = static_cast<int>(flagcxSuccess);
      FLAGCXCHECK(
          bootstrapRecv(state, peer, gatherTag, &peerValue, sizeof(peerValue)));
      if (result == flagcxSuccess && peerValue != flagcxSuccess)
        result = peerValue;
    }
    for (int peer = 1; peer < nranks; peer++)
      FLAGCXCHECK(
          bootstrapSend(state, peer, broadcastTag, &result, sizeof(result)));
  } else {
    FLAGCXCHECK(bootstrapSend(state, root, gatherTag, &value, sizeof(value)));
    FLAGCXCHECK(
        bootstrapRecv(state, root, broadcastTag, &result, sizeof(result)));
  }
  *common = static_cast<flagcxResult_t>(result);
  return flagcxSuccess;
}
