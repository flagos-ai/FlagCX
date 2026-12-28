/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#pragma once

static inline flagcxResult_t flagcxTestLaunchStatus() {
#if defined(USE_PPU_ADAPTOR)
  const bool ok = hggcGetLastError() == hggcSuccess;
#elif defined(USE_DU_ADAPTOR)
  const bool ok = hipGetLastError() == hipSuccess;
#elif defined(USE_METAX_ADAPTOR)
  const bool ok = mcGetLastError() == mcSuccess;
#elif defined(USE_MUSA_ADAPTOR)
  const bool ok = musaGetLastError() == musaSuccess;
#else
  const bool ok = cudaGetLastError() == cudaSuccess;
#endif
  return ok ? flagcxSuccess : flagcxUnhandledDeviceError;
}
