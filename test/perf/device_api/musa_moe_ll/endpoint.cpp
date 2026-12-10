/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#include "flagcx.h"

#include <cstddef>
#include <cstring>
#include <memory>

namespace {
struct Endpoint {
  flagcxDeviceHandle_t device = nullptr;
  flagcxComm_t comm = nullptr;
  ~Endpoint() {
    if (comm)
      flagcxCommDestroy(comm);
    if (device)
      flagcxDeviceHandleFree(device);
  }
};
} // namespace

extern "C" const char *ep_error(int status) {
  return flagcxGetErrorString(static_cast<flagcxResult_t>(status));
}

extern "C" int ep_prepare(int local_rank, Endpoint **result) {
  auto ep = std::make_unique<Endpoint>();
  auto status = flagcxDeviceHandleInit(&ep->device);
  if (status != flagcxSuccess)
    return status;
  status = ep->device->setDevice(local_rank);
  if (status != flagcxSuccess)
    return status;
  *result = ep.release();
  return flagcxSuccess;
}

extern "C" int ep_id(void *bytes, size_t count) {
  if (count != sizeof(flagcxUniqueId))
    return flagcxInvalidArgument;
  flagcxUniqueId id{};
  auto status = flagcxGetUniqueId(&id);
  if (status == flagcxSuccess)
    std::memcpy(bytes, &id, count);
  return status;
}

extern "C" int ep_connect(Endpoint *ep, int ranks, int rank, const void *bytes,
                          size_t count) {
  if (count != sizeof(flagcxUniqueId))
    return flagcxInvalidArgument;
  flagcxUniqueId id{};
  std::memcpy(&id, bytes, count);
  return flagcxCommInitRank(&ep->comm, ranks, &id, rank);
}

extern "C" void ep_close(Endpoint *ep) { delete ep; }

extern "C" flagcxComm_t ep_comm(Endpoint *ep) { return ep->comm; }
