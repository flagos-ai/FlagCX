/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/
#ifndef FLAGCX_ASCEND_COUNTER_H_
#define FLAGCX_ASCEND_COUNTER_H_

#include <stdint.h>

// ACLSHMEM Counter IDs are relative to the effective context. Concurrent
// writers (including reset) must own disjoint 64-byte lines. Reserve one
// aligned range per writer and include the padding in interCounterCount.
// count is a nonnegative int. Check the total capacity before narrowing.
#define FLAGCX_ACLSHMEM_COUNTER_ALIGNMENT 16
#define FLAGCX_ACLSHMEM_COUNTER_STRIDE(count)                                  \
  ((((uint64_t)(count) + FLAGCX_ACLSHMEM_COUNTER_ALIGNMENT - 1) /              \
    FLAGCX_ACLSHMEM_COUNTER_ALIGNMENT) *                                       \
   FLAGCX_ACLSHMEM_COUNTER_ALIGNMENT)

#endif // FLAGCX_ASCEND_COUNTER_H_
