// Link-only probe. Build separately with the installed headers and SDK, then
// llvm-link with the packaged module. Never launch it with a real window.
#include "flagcx_device_scalar_ir.h"
#include "flagcx_device_unified_ir.h"

static_assert(FLAGCX_DEVICE_IR_ABI_VERSION == 2, "v2 device IR required");

extern "C" FLAGCX_DEVICE_FUNC void
probeDeviceV2(const void FLAGCX_IR_GLOBAL_PTR *comm,
              const void FLAGCX_IR_GLOBAL_PTR *dst,
              const void FLAGCX_IR_GLOBAL_PTR *src, int peer) {
  constexpr uint64_t offset = (1ULL << 32) + 17;
  flagcxDevPut(comm, dst, offset, src, offset, 0, FLAGCX_TEAM_WORLD, peer, 0,
               FLAGCX_COOP_THREAD, flagcxDeviceScopeDevice,
               flagcxDeviceMemoryOrderRelaxed);
  flagcxDevGet(comm, dst, offset, src, offset, 0, FLAGCX_TEAM_WORLD, peer, 0,
               FLAGCX_COOP_THREAD, flagcxDeviceScopeDevice,
               flagcxDeviceMemoryOrderRelaxed);
}
