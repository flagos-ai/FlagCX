// Exercise the public entry point without the private IR wrapper.
#include "device_api/flagcx_device.h"
#include <type_traits>

#ifdef FLAGCX_CHECK_CXX11
static_assert(__cplusplus == 201103L, "expected strict C++11");
#endif

FLAGCX_DEVICE_INLINE_FUNC void
checkPointerTypes(const flagcxDevMem &mem, const flagcxDevComm &comm,
                  const flagcxTeam &team,
                  const flagcxMulticastHandle_t &handle) {
  static_assert(std::is_same<decltype(flagcxGetPeerPointer(mem, 0, team, 0)),
                             decltype(mem._winBase.getPeerPointer(
                                 0, team._teamBase, 0))>::value,
                "peer pointer type");
  static_assert(
      std::is_same<decltype(flagcxGetPeerPointerWithAccess(
                       mem, 0, team, 0, flagcxDeviceMemoryAccessIntentWriteOnly)),
                   decltype(flagcxGetPeerPointer(mem, 0, team, 0))>::value,
      "peer access intent preserves pointer type");
  static_assert(
      std::is_same<decltype(flagcxGetIntraPointer(mem, 0, 0)),
                   decltype(mem._winBase.getIntraPointer(0, 0))>::value,
      "intra pointer type");
  static_assert(std::is_same<decltype(flagcxGetLocalPointer(mem, 0)),
                             decltype(mem._winBase.getLocalPointer(0))>::value,
                "local pointer type");
  static_assert(
      std::is_same<decltype(flagcxGetMulticastPointer(mem, 0, handle)),
                   decltype(mem._winBase.getMulticastPointer(
                       0, handle._multimemBase))>::value,
      "multicast pointer type");
  static_assert(
      std::is_same<decltype(flagcxDevCommNetContexts(comm)),
                   FLAGCX_DEVICE_GLOBAL_PTR const flagcxDevNet *>::value,
      "net context pointer type");
}
