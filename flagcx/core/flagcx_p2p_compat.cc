/*************************************************************************
 * Copyright (c) 2026 BAAI. All rights reserved.
 ************************************************************************/

#include "flagcx_p2p.h"

// Bind the public reference signature before declaring the old overload.
// Only this translation unit sees both, so calls and address-taking in
// consumers of the public header remain unambiguous.
static constexpr auto readVectorByRef = &flagcxP2pEngineReadVector;

// Preserve the C++ symbol used by existing Mooncake and NIXL binaries.
int flagcxP2pEngineReadVector(FlagcxP2pConn *conn,
                              std::vector<FlagcxP2pMr> mrIds,
                              std::vector<void *> dstVec,
                              std::vector<size_t> sizeVec,
                              std::vector<FlagcxP2pRdmaDesc> descs, int numIovs,
                              uint64_t *transferId,
                              std::vector<char *> ipcBufs) {
  return readVectorByRef(conn, mrIds, dstVec, sizeVec, descs, numIovs,
                         transferId, ipcBufs);
}
