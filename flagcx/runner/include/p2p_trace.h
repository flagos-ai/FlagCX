/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_P2P_TRACE_H_
#define FLAGCX_P2P_TRACE_H_

#include <stdio.h>
#include <stdlib.h>

// Temporary diagnostics scoped to example.py's batch_isend_irecv call.
static inline char flagcxP2PTraceMode() {
  const char *mode = getenv("FLAGCX_TORCH_P2P_TRACE");
  return mode && *mode >= 'A' && *mode <= 'G' && !mode[1] ? *mode : 0;
}

static inline void flagcxP2PTrace(const char *phase, int peer = -1,
                                  int result = -1) {
  const char mode = flagcxP2PTraceMode();
  if (!mode)
    return;
  const char *rank = getenv("RANK");
  char detail[48] = {};
  if (peer >= 0)
    snprintf(detail, sizeof(detail), " peer=%d", peer);
  else if (result >= 0)
    snprintf(detail, sizeof(detail), " rc=%d", result);
  fprintf(stderr, "[P2P rank=%s mode=%c] %s%s\n", rank ? rank : "?", mode,
          phase, detail);
  fflush(stderr);
}

#endif
