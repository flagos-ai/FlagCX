/*************************************************************************
 * Copyright (c) 2025 by MetaX Integrated Circuits (Shanghai) Co., Ltd.
   All Rights Reserved.
 * Copyright (c) 2025 by DU. All Rights Reserved.
 ************************************************************************/

#ifndef FLAGCX_ADAPTOR_H_
#define FLAGCX_ADAPTOR_H_

#include "bootstrap.h"
#include "device_utils.h"
#include "flagcx.h"
#include "global_comm.h"
#include "topo.h"
#include "utils.h"

// Struct definitions are now in per-type public headers
#include "flagcx_ccl_adaptor.h"
#include "flagcx_device_adaptor.h"
#include "flagcx_net_adaptor.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NCCLADAPTORS 2
#define flagcxCCLAdaptorHost 0
#define flagcxCCLAdaptorDevice 1

extern struct flagcxCCLAdaptor bootstrapAdaptor;
extern struct flagcxCCLAdaptor glooAdaptor;
extern struct flagcxCCLAdaptor mpiAdaptor;
extern struct flagcxCCLAdaptor ncclAdaptor;
extern struct flagcxCCLAdaptor hcclAdaptor;
extern struct flagcxCCLAdaptor ixncclAdaptor;
extern struct flagcxCCLAdaptor cnclAdaptor;
extern struct flagcxCCLAdaptor mcclAdaptor;
extern struct flagcxCCLAdaptor musa_mcclAdaptor;
extern struct flagcxCCLAdaptor xcclAdaptor;
extern struct flagcxCCLAdaptor durcclAdaptor;
extern struct flagcxCCLAdaptor rcclAdaptor;
extern struct flagcxCCLAdaptor tcclAdaptor;
extern struct flagcxCCLAdaptor ecclAdaptor;
extern struct flagcxCCLAdaptor pcclAdaptor;
extern struct flagcxCCLAdaptor ppuPcclAdaptor;
extern struct flagcxCCLAdaptor *cclAdaptors[];

extern struct flagcxDeviceAdaptor cudaAdaptor;
extern struct flagcxDeviceAdaptor cannAdaptor;
extern struct flagcxDeviceAdaptor ixcudaAdaptor;
extern struct flagcxDeviceAdaptor mluAdaptor;
extern struct flagcxDeviceAdaptor macaAdaptor;
extern struct flagcxDeviceAdaptor musaAdaptor;
extern struct flagcxDeviceAdaptor kunlunAdaptor;
extern struct flagcxDeviceAdaptor duhipAdaptor;
extern struct flagcxDeviceAdaptor hipAdaptor;
extern struct flagcxDeviceAdaptor tsmicroAdaptor;
extern struct flagcxDeviceAdaptor topsAdaptor;
extern struct flagcxDeviceAdaptor ptpuAdaptor;
extern struct flagcxDeviceAdaptor ppuAdaptor;
extern struct flagcxDeviceAdaptor *deviceAdaptor;
extern struct flagcxDeviceAdaptor *const flagcxBuiltinDeviceAdaptor;

extern struct flagcxNetAdaptor *netAdaptor;

// Network type enumeration
enum NetType {
  RDMA = 1,   // Build-selected RDMA-class network adaptor
  SOCKET = 2, // Socket
#ifdef USE_IBUC
  IBUC = 3, // InfiniBand UC
#endif
};

// Build-selected network adaptor function declaration
struct flagcxNetAdaptor *getNetAdaptor(int netType);

/* Compatibility name retained for existing deployments.  The setting
 * disables the build-selected RDMA-class adaptor, not only the IBRC backend. */
int64_t flagcxParamIbDisable(void);

// Apply the tri-state FLAGCX_GDR_{READ,WRITE}_REQUIRES_FLUSH overrides to a
// device adaptor's defaults. The explicit-argument form is kept pure for unit
// tests; the no-argument override values are read by the resolver.
uint32_t flagcxApplyGdrFlushRequirementOverrides(uint32_t defaults,
                                                 int64_t readOverride,
                                                 int64_t writeOverride);
uint32_t flagcxResolveGdrFlushRequirements(uint32_t defaults);
flagcxResult_t flagcxValidateGdrFlushCapability(uint32_t requirements,
                                                uint32_t capabilities,
                                                uint32_t direction);

inline bool flagcxCCLAdaptorNeedSendrecv(size_t value) { return value != 0; }

const int MAX_VENDOR_LEN = 128;
typedef struct {
  char internal[MAX_VENDOR_LEN];
} flagcxVendor;

#ifdef __cplusplus
} // end extern "C"
#endif

#endif // end include guard
