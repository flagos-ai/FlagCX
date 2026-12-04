/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * MUSA platform binding for the Default backend selected by musa.mk.
 ************************************************************************/

#ifndef FLAGCX_MUSA_COMM_TRAITS_H_
#define FLAGCX_MUSA_COMM_TRAITS_H_

#include "default_comm_traits.h"

// Normal Net operations enqueue asynchronously; explicit flushes and barriers
// provide completion. The conservative per-operation completion wrapper is
// diagnostic-only: enabling it changes the concurrent producer schedule.
// Keep it opt-in rather than imposing implicit flushes on every operation.
#ifndef FLAGCX_MUSA_PROXY_COMPLETION_SYNC
#define FLAGCX_MUSA_PROXY_COMPLETION_SYNC 0
#endif
#if FLAGCX_MUSA_PROXY_COMPLETION_SYNC
// Must be included before the DeviceAPI alias below: the header carries the
// DefaultNetDispatch<MusaPlatform> specialization, which has to be declared
// before the first instantiation of the MUSA Default backend.
#include "musa_proxy_sync.h"
#endif

using DeviceAPI = CommTraits<DefaultBackend<MusaPlatform>>;

#endif // FLAGCX_MUSA_COMM_TRAITS_H_
