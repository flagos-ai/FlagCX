// Legacy engines retain their original submission and destruction semantics.
#include "flagcx_p2p.h"

flagcxResult_t flagcxP2pEngineDrain(FlagcxP2pEngine *) {
  return flagcxNotSupported;
}

flagcxResult_t flagcxP2pEngineConnDrain(FlagcxP2pConn *) {
  return flagcxNotSupported;
}
