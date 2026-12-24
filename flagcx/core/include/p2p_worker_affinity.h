/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#ifndef FLAGCX_P2P_WORKER_AFFINITY_H_
#define FLAGCX_P2P_WORKER_AFFINITY_H_

#ifdef __linux__
#include <sched.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "flagcx.h"

#include "cpuset.h"

namespace flagcxP2pAffinity {

// Bound the number and width of sysfs words before using the common parser.
inline bool parseLocalCpus(const char *line, cpu_set_t *mask) {
  size_t words = 1, digits = 0;
  for (const char *p = line; *p && *p != '\n'; ++p) {
    if (*p == ',') {
      if (!digits || ++words > CPU_SET_N_U32)
        return false;
      digits = 0;
    } else if (++digits > 8 || !strchr("0123456789abcdef", *p)) {
      return false;
    }
  }
  CPU_ZERO(mask);
  return digits && flagcxStrToCpuset(line, mask) == flagcxSuccess &&
         CPU_COUNT(mask) != 0;
}

inline cpu_set_t workerMask(const cpu_set_t &local, const cpu_set_t &inherited,
                            int index, int workers, bool pinOne) {
  cpu_set_t target;
  CPU_AND(&target, &local, &inherited);
  // Leave room for the submitter. Never wrap workers onto the same CPU.
  if (pinOne && CPU_COUNT(&target) > workers) {
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (CPU_ISSET(cpu, &target) && index-- == 0) {
        CPU_ZERO(&target);
        CPU_SET(cpu, &target);
        break;
      }
    }
  }
  return target;
}

} // namespace flagcxP2pAffinity
#endif
#endif
