/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 *
 * Host lifecycle of a DevMem view over an NCCL, ECCL or PCCL registration.
 ************************************************************************/

#ifndef FLAGCX_VENDOR_DEV_MEM_H_
#define FLAGCX_VENDOR_DEV_MEM_H_

#include "dev_api_backend.h"
#include "sym_heap.h"
#include <new>

static flagcxResult_t flagcxVendorDevMemCreate(flagcxComm_t comm, void *buff,
                                               size_t size, flagcxWindow_t win,
                                               flagcxDevMem_t devMem) {
  if (!buff || !size || !devMem)
    return flagcxInvalidArgument;

  // flagcxDevMemCreateImpl checked the complete view against userSize before
  // taking references. A vendor view also needs a native registration.
  if (win && (win->isSymmetricDefault || !win->vendorBase ||
              !win->vendorBase->base || !win->userBase))
    return flagcxInvalidUsage;

  auto *view = new (std::nothrow) DeviceAPI::Window{};
  if (!view)
    return flagcxSystemError;

  // The SDK's winHost refers to metadata. Keep the caller's local address
  // even for an unregistered buffer, which has no remote mapping.
  view->_rawPtr = buff;
  view->_viewSize = size;
  if (win) {
    view->_impl = static_cast<decltype(view->_impl)>(win->vendorBase->base);
    view->_viewOffset = reinterpret_cast<uintptr_t>(buff) -
                        reinterpret_cast<uintptr_t>(win->userBase);
    devMem->isSymmetric = (win->winFlags & FLAGCX_WIN_SYMMETRIC) != 0;
    devMem->winHandle = win;
  }
  if (comm)
    devMem->intraRank = comm->localRank;
  devMem->window = view;
  devMem->hasWindow = view->hasAccess();
  return flagcxSuccess;
}

static flagcxResult_t flagcxVendorDevMemDestroy(flagcxComm_t,
                                                flagcxDevMem_t devMem) {
  if (devMem) {
    delete static_cast<DeviceAPI::Window *>(devMem->window);
    devMem->window = nullptr;
  }
  return flagcxSuccess;
}

#endif // FLAGCX_VENDOR_DEV_MEM_H_
