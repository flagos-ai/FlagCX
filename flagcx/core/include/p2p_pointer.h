/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#ifndef FLAGCX_P2P_POINTER_H_
#define FLAGCX_P2P_POINTER_H_

#include "flagcx.h"
#include "flagcx_net.h"

#include <stdint.h>

#define FLAGCX_P2P_IPC_HANDLE_BYTES 72

// A zero input type requests classification. Legacy adaptors need an
// immediate export to infer the type. Other callers can defer it until a
// cache miss. A zero range size means no authoritative range was returned.
struct flagcxP2pPointerProbe {
  void *exportBase = nullptr;
  uintptr_t allocationBase = 0;
  size_t allocationSize = 0;
  bool inferFromIpc = false;
  bool invalidRange = false;
};

flagcxResult_t flagcxP2pProbePointer(void *ptr, size_t size, int *ptrType,
                                     flagcxP2pPointerProbe &probe,
                                     bool requireRange);
bool flagcxP2pExportPointer(void *exportBase, char *ipcHandleBuf,
                            uint32_t *ipcHandleSize,
                            uintptr_t *ipcAllocationBase);

// Internal P2P registration helper. Pointer classification is authoritative
// for upgraded adaptors; only loader-upgraded v1 plugins and built-ins carrying
// the explicit transitional flag may retain legacy IPC-export inference. IPC
// data is optional sharing metadata and is cleared when it cannot be exported.
// IPC export uses the allocation base; ipcAllocationBase is set only when a
// handle is returned. The registered [ptr, ptr + size) must fit the allocation.
flagcxResult_t flagcxP2pDetectPointerType(void *ptr, size_t size, int *ptrType,
                                          char *ipcHandleBuf,
                                          uint32_t *ipcHandleSize,
                                          uintptr_t *ipcAllocationBase);

#endif // FLAGCX_P2P_POINTER_H_
