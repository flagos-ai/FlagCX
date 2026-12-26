/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#ifndef FLAGCX_P2P_NIC_AFFINITY_H_
#define FLAGCX_P2P_NIC_AFFINITY_H_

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

inline cpu_set_t workerMask(const cpu_set_t &local,
                            const cpu_set_t &inherited) {
  cpu_set_t target;
  CPU_AND(&target, &local, &inherited);
  return target;
}

} // namespace flagcxP2pAffinity
#endif
#endif
