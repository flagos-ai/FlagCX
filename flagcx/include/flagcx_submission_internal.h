#pragma once

#include "flagcx.h"

flagcxResult_t flagcxCommGetNameForAdaptor(flagcxComm_t comm,
                                           const char *required, char *name,
                                           size_t capacity);
