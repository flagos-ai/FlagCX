#include "ppu_adaptor.h"

#ifdef USE_PPU_ADAPTOR

#include "adaptor.h"
#include "comm.h"
#include "dlsymbols.h"
#include "flagcx_device_api.h"
#include "flagcx_kernel_core.h"
#include <algorithm>
#include <cstddef>
#include <pthread.h>
#include <type_traits>

#if defined(__has_include)
#if __has_include("pccl_device.h")
#define FLAGCX_PPU_HAS_PCCL_DEVICE_API 1
#define PCCL_HOSTLIB_ONLY
#include "pccl_device.h"
#endif
#endif
#ifndef FLAGCX_PPU_HAS_PCCL_DEVICE_API
#define FLAGCX_PPU_HAS_PCCL_DEVICE_API 0
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define PPU_PCCL_SYMBOLS(M)                                                    \
  M(pcclGetVersion, ppupcclGetVersionFn)                                       \
  M(pcclGetUniqueId, ppupcclGetUniqueIdFn)                                     \
  M(pcclGetErrorString, ppupcclGetErrorStringFn)                               \
  M(pcclGetLastError, ppupcclGetLastErrorFn)                                   \
  M(pcclCommInitRank, ppupcclCommInitRankFn)                                   \
  M(pcclCommFinalize, ppupcclCommFinalizeFn)                                   \
  M(pcclCommDestroy, ppupcclCommDestroyFn)                                     \
  M(pcclCommAbort, ppupcclCommAbortFn)                                         \
  M(pcclCommCount, ppupcclCommCountFn)                                         \
  M(pcclCommCuDevice, ppupcclCommCuDeviceFn)                                   \
  M(pcclCommUserRank, ppupcclCommUserRankFn)                                   \
  M(pcclCommGetAsyncError, ppupcclCommGetAsyncErrorFn)                         \
  M(pcclReduce, ppupcclReduceFn)                                               \
  M(pcclBroadcast, ppupcclBroadcastFn)                                         \
  M(pcclAllReduce, ppupcclAllReduceFn)                                         \
  M(pcclReduceScatter, ppupcclReduceScatterFn)                                 \
  M(pcclAllGather, ppupcclAllGatherFn)                                         \
  M(pcclSend, ppupcclSendFn)                                                   \
  M(pcclRecv, ppupcclRecvFn)                                                   \
  M(pcclGroupStart, ppupcclGroupStartFn)                                       \
  M(pcclGroupEnd, ppupcclGroupEndFn)

typedef pcclResult_t (*ppupcclGetVersionFn)(int *);
typedef pcclResult_t (*ppupcclGetUniqueIdFn)(pcclUniqueId *);
typedef pcclResult_t (*ppupcclCommInitRankFn)(pcclComm_t *, int, pcclUniqueId,
                                              int);
typedef pcclResult_t (*ppupcclCommFinalizeFn)(pcclComm_t);
typedef pcclResult_t (*ppupcclCommDestroyFn)(pcclComm_t);
typedef pcclResult_t (*ppupcclCommAbortFn)(pcclComm_t);
typedef pcclResult_t (*ppupcclCommCountFn)(pcclComm_t, int *);
typedef pcclResult_t (*ppupcclCommCuDeviceFn)(pcclComm_t, int *);
typedef pcclResult_t (*ppupcclCommUserRankFn)(pcclComm_t, int *);
typedef pcclResult_t (*ppupcclReduceFn)(const void *, void *, size_t,
                                        pcclDataType_t, pcclRedOp_t, int,
                                        pcclComm_t, hggcStream_t);
typedef pcclResult_t (*ppupcclBroadcastFn)(const void *, void *, size_t,
                                           pcclDataType_t, int, pcclComm_t,
                                           hggcStream_t);
typedef pcclResult_t (*ppupcclReduceScatterFn)(const void *, void *, size_t,
                                               pcclDataType_t, pcclRedOp_t,
                                               pcclComm_t, hggcStream_t);
typedef pcclResult_t (*ppupcclAllGatherFn)(const void *, void *, size_t,
                                           pcclDataType_t, pcclComm_t,
                                           hggcStream_t);
typedef pcclResult_t (*ppupcclSendFn)(const void *, size_t, pcclDataType_t, int,
                                      pcclComm_t, hggcStream_t);
typedef pcclResult_t (*ppupcclRecvFn)(void *, size_t, pcclDataType_t, int,
                                      pcclComm_t, hggcStream_t);
typedef pcclResult_t (*ppupcclGroupStartFn)(void);
typedef pcclResult_t (*ppupcclGroupEndFn)(void);
typedef const char *(*ppupcclGetErrorStringFn)(pcclResult_t);
typedef const char *(*ppupcclGetLastErrorFn)(pcclComm_t);
typedef pcclResult_t (*ppupcclCommGetAsyncErrorFn)(pcclComm_t, pcclResult_t *);
typedef pcclResult_t (*ppupcclAllReduceFn)(const void *, void *, size_t,
                                           pcclDataType_t, pcclRedOp_t,
                                           pcclComm_t, hggcStream_t);

struct ppupcclSymbols {
#define PPU_PCCL_DECLARE(name, type) type name;
  PPU_PCCL_SYMBOLS(PPU_PCCL_DECLARE)
#undef PPU_PCCL_DECLARE
};

static pthread_once_t ppupcclApiOnce = PTHREAD_ONCE_INIT;
static struct ppupcclSymbols ppupcclApi;
static flagcxResult_t ppupcclApiResult = flagcxSystemError;
static void *ppupcclLibraryHandle;
static pthread_once_t ppupcclPluginOnce = PTHREAD_ONCE_INIT;
static void *ppupcclPluginHandle;

static void ppupcclLoadError(const char *path, int flags, const char *message) {
  INFO(FLAGCX_INIT, "PPU/PCCL: cannot load %s: %s", path, message);
}

static void ppupcclIgnoreLoadError(const char *path, int flags,
                                   const char *message) {}

static int ppupcclLoadFlags() {
  int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_DEEPBIND
  flags |= RTLD_DEEPBIND;
#endif
  return flags;
}

static void ppupcclInitApi(void) {
  const char *enabled = getenv("PCCL_ENABLE_EXT_KERNEL");
  const char *paths[] = {"libpccl.so.2", "libpccl.so"};
  struct ppupcclSymbols loaded;
  memset(&loaded, 0, sizeof(loaded));
  int flags = ppupcclLoadFlags();
  // PCCL can cache this setting in its library initializer.
  if (enabled == NULL)
    enabled = getenv("NCCL_ENABLE_EXT_KERNEL");
  if (enabled == NULL || *enabled == '\0') {
    if (setenv("PCCL_ENABLE_EXT_KERNEL", "0", 1) != 0) {
      WARN("PPU/PCCL: could not disable optional extension kernels");
      return;
    }
  }
  // Use CCL_HOME's rpath and keep PCCL alive for asynchronous work/threads.
  for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); i++) {
    ppupcclLibraryHandle = flagcxOpenLib(paths[i], flags, ppupcclLoadError);
    if (ppupcclLibraryHandle != NULL)
      break;
  }
  if (ppupcclLibraryHandle == NULL) {
    WARN("PPU/PCCL: failed to load the configured PCCL library");
    return;
  }
#define PPU_PCCL_LOAD(name, type)                                              \
  do {                                                                         \
    dlerror();                                                                 \
    (void)sizeof(1 ? loaded.name : &name);                                     \
    loaded.name = (type)dlsym(ppupcclLibraryHandle, #name);                    \
    const char *error = dlerror();                                             \
    if (error != NULL || loaded.name == NULL) {                                \
      WARN("PPU/PCCL: cannot resolve %s: %s", #name,                           \
           error != NULL ? error : "null symbol");                             \
      return;                                                                  \
    }                                                                          \
  } while (0);
  PPU_PCCL_SYMBOLS(PPU_PCCL_LOAD)
#undef PPU_PCCL_LOAD
  ppupcclApi = loaded;
  ppupcclApiResult = flagcxSuccess;
}

static flagcxResult_t ppupcclLoadApi(const struct ppupcclSymbols **api) {
  if (pthread_once(&ppupcclApiOnce, ppupcclInitApi) != 0)
    return flagcxSystemError;
  *api = ppupcclApiResult == flagcxSuccess ? &ppupcclApi : NULL;
  return ppupcclApiResult;
}

static const char *ppupcclPluginSetting(const char *name,
                                        const char *compatName) {
  const char *value = getenv(name);
  return value != NULL ? value : getenv(compatName);
}

static void *ppupcclOpenKernelPlugin(const char *path) {
#ifdef RTLD_NOLOAD
  void *resident = flagcxOpenLib(path, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD,
                                 ppupcclIgnoreLoadError);
  if (resident != NULL) {
    INFO(FLAGCX_INIT,
         "PPU/PCCL: kernel plugin %s was already loaded; retaining its "
         "existing symbol bindings",
         path);
    return resident;
  }
#endif
  INFO(FLAGCX_INIT, "PPU/PCCL: preloading kernel plugin %s with flags %#x",
       path, ppupcclLoadFlags());
  return flagcxOpenLib(path, ppupcclLoadFlags(), ppupcclLoadError);
}

static void ppupcclInitKernelPlugin(void) {
  const char *enabled =
      ppupcclPluginSetting("PCCL_ENABLE_EXT_KERNEL", "NCCL_ENABLE_EXT_KERNEL");
  if (enabled != NULL && *enabled != '\0' && strtoll(enabled, NULL, 0) == 0)
    return;
  if (ppupcclPluginSetting("PCCL_ALGO", "NCCL_ALGO") != NULL ||
      ppupcclPluginSetting("PCCL_PROTO", "NCCL_PROTO") != NULL)
    return;
  const char *configured =
      ppupcclPluginSetting("PCCL_EXT_KERNEL_PLUGIN", "NCCL_EXT_KERNEL_PLUGIN");
  if (configured != NULL && strncasecmp(configured, "STATIC_PLUGIN",
                                        sizeof("STATIC_PLUGIN") - 1) == 0)
    return;
  const char *name = configured != NULL && *configured != '\0'
                         ? configured
                         : "libpccl-ext-kernel.so";
  // Load before PCCL's ordinary dlopen so registration and queries bind to
  // the same HGGC runtime. Prefer the selected PCCL installation.
  if (configured == NULL || *configured == '\0') {
    Dl_info info = {};
    if (dladdr((const void *)ppupcclApi.pcclGetVersion, &info) &&
        info.dli_fname != NULL) {
      const char *slash = strrchr(info.dli_fname, '/');
      size_t nameBytes = strlen(name) + 1;
      size_t directoryBytes =
          slash == NULL ? 0 : (size_t)(slash - info.dli_fname) + 1;
      if (directoryBytes != 0 && directoryBytes <= SIZE_MAX - nameBytes) {
        char *path = (char *)malloc(directoryBytes + nameBytes);
        if (path != NULL) {
          memcpy(path, info.dli_fname, directoryBytes);
          memcpy(path + directoryBytes, name, nameBytes);
          ppupcclPluginHandle = ppupcclOpenKernelPlugin(path);
          free(path);
        }
      }
    }
  }
  if (ppupcclPluginHandle == NULL)
    ppupcclPluginHandle = ppupcclOpenKernelPlugin(name);
  if (ppupcclPluginHandle != NULL)
    INFO(FLAGCX_INIT, "PPU/PCCL: retained kernel plugin %s", name);
  // Missing optional plugins let PCCL select built-in kernels. Retain the
  // reference for process lifetime: HGGC keeps registered host entry points.
}

static void ppupcclPreloadKernelPlugin(const struct ppupcclSymbols *api) {
  pthread_once(&ppupcclPluginOnce, ppupcclInitKernelPlugin);
}

#undef PPU_PCCL_SYMBOLS

// Native PCCL enums are not a FlagCX ABI: use explicit conversions, including
// errors introduced by newer SDKs (e.g. timeout) and unknown future values.
static flagcxResult_t ppupcclResultToFlagcx(pcclResult_t result) {
  switch (result) {
    case pcclSuccess:
      return flagcxSuccess;
    case pcclUnhandledHggcError:
      return flagcxUnhandledDeviceError;
    case pcclSystemError:
      return flagcxSystemError;
    case pcclInternalError:
      return flagcxInternalError;
    case pcclInvalidArgument:
      return flagcxInvalidArgument;
    case pcclInvalidUsage:
      return flagcxInvalidUsage;
    case pcclRemoteError:
      return flagcxRemoteError;
    case pcclInProgress:
      return flagcxInProgress;
    default:
      return flagcxUnhandledCCLError;
  }
}

static const char *ppupcclErrorString(pcclResult_t result) {
  const ppupcclSymbols *api = NULL;
  if (ppupcclLoadApi(&api) != flagcxSuccess)
    return "PPU PCCL library could not be loaded; consult the initialization "
           "log";
  return api->pcclGetErrorString(result);
}

static flagcxResult_t ppupcclDataTypeToNative(flagcxDataType_t type,
                                              pcclDataType_t *native) {
  switch (type) {
    case flagcxInt8:
      *native = pcclInt8;
      break;
    case flagcxUint8:
      *native = pcclUint8;
      break;
    case flagcxInt32:
      *native = pcclInt32;
      break;
    case flagcxUint32:
      *native = pcclUint32;
      break;
    case flagcxInt64:
      *native = pcclInt64;
      break;
    case flagcxUint64:
      *native = pcclUint64;
      break;
    case flagcxFloat16:
      *native = pcclFloat16;
      break;
    case flagcxFloat32:
      *native = pcclFloat32;
      break;
    case flagcxFloat64:
      *native = pcclFloat64;
      break;
    case flagcxBfloat16:
      *native = pcclBfloat16;
      break;
    default:
      return flagcxInvalidArgument;
  }
  return flagcxSuccess;
}

static flagcxResult_t ppupcclRedOpToNative(flagcxRedOp_t op,
                                           pcclRedOp_t *native) {
  switch (op) {
    case flagcxSum:
      *native = pcclSum;
      break;
    case flagcxProd:
      *native = pcclProd;
      break;
    case flagcxMax:
      *native = pcclMax;
      break;
    case flagcxMin:
      *native = pcclMin;
      break;
    case flagcxAvg:
      *native = pcclAvg;
      break;
    default:
      return flagcxInvalidArgument;
  }
  return flagcxSuccess;
}

static_assert(sizeof(pcclUniqueId) <= sizeof(flagcxInnerUniqueId),
              "pcclUniqueId does not fit inside flagcxInnerUniqueId");

// Optional Device API and collectives share the resident RTLD_LOCAL PCCL
// handle.
template <typename Fn>
static Fn ppupcclResolveOptional(const char *name) {
  const ppupcclSymbols *api = nullptr;
  if (ppupcclLoadApi(&api) != flagcxSuccess)
    return nullptr;
  return reinterpret_cast<Fn>(dlsym(ppupcclLibraryHandle, name));
}

static bool ppupcclVendorMemorySupported() {
#if FLAGCX_PPU_HAS_PCCL_DEVICE_API && defined(FLAGCX_COMM_TRAITS_CCL)
  return ppupcclResolveOptional<decltype(&pcclMemAlloc)>("pcclMemAlloc") &&
         ppupcclResolveOptional<decltype(&pcclMemFree)>("pcclMemFree") &&
         ppupcclResolveOptional<decltype(&pcclCommWindowRegister)>(
             "pcclCommWindowRegister") &&
         ppupcclResolveOptional<decltype(&pcclCommWindowDeregister)>(
             "pcclCommWindowDeregister");
#else
  // Gate Default allocation and Window support together to preserve the
  // NotSupported-to-IPC fallback.
  return false;
#endif
}

#if FLAGCX_PPU_HAS_PCCL_DEVICE_API
static_assert(std::is_same<decltype(pcclDevCommRequirements_t::ginContextCount),
                           int>::value,
              "PCCL GIN context field changed type");
static_assert(sizeof(pcclWindow_t) == sizeof(void *),
              "PCCL window must remain a pointer handle");
static_assert(PCCL_WIN_COLL_SYMMETRIC == FLAGCX_WIN_SYMMETRIC,
              "PCCL and FlagCX symmetric window flags differ");

static pcclDevCommRequirements_t
ppupcclRequirements(const flagcxDevCommRequirements *reqs) {
  pcclDevCommRequirements_t native = PCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
  native.lsaMultimem = false;
  native.lsaBarrierCount = reqs->intraBarrierCount;
  native.lsaLLA2ABlockCount = reqs->intraLLA2ABlockCount;
  native.lsaLLA2ASlotCount = reqs->intraLLA2ASlotCount;
  native.barrierCount = reqs->barrierCount;
  if (reqs->interBarrierCount > 0)
    native.barrierCount = std::max(
        {reqs->barrierCount, reqs->intraBarrierCount, reqs->interBarrierCount});
  native.railGinBarrierCount = reqs->interBarrierCount;
  native.ginContextCount = reqs->interContextCount;
  native.ginSignalCount = reqs->interSignalCount;
  native.ginCounterCount = reqs->interCounterCount;
  native.ginForceEnable = reqs->interForceEnable;
  const bool full = reqs->interForceEnable || reqs->interSignalCount > 0 ||
                    reqs->interCounterCount > 0;
  const bool rail = reqs->barrierCount > 0 || reqs->interBarrierCount > 0;
  native.ginConnectionType = full   ? PCCL_GIN_CONNECTION_FULL
                             : rail ? PCCL_GIN_CONNECTION_RAIL
                                    : PCCL_GIN_CONNECTION_NONE;
  return native;
}
#endif

flagcxResult_t ppuPcclAdaptorGetVersion(int *version) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  return ppupcclResultToFlagcx(api->pcclGetVersion(version));
}

flagcxResult_t ppuPcclAdaptorGetUniqueId(flagcxInnerUniqueId_t *uniqueId) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  if (*uniqueId == NULL) {
    *uniqueId = (flagcxInnerUniqueId_t)calloc(1, sizeof(**uniqueId));
    if (*uniqueId == NULL)
      return flagcxSystemError;
  }
  return ppupcclResultToFlagcx(
      api->pcclGetUniqueId((pcclUniqueId *)(*uniqueId)));
}

flagcxResult_t ppuPcclAdaptorGetStagedBuffer(const flagcxInnerComm_t comm,
                                             void **buff, size_t size,
                                             int isRecv) {
  return flagcxNotSupported;
}

const char *ppuPcclAdaptorGetErrorString(flagcxResult_t result) {
  switch (result) {
    case flagcxSuccess:
      return ppupcclErrorString(pcclSuccess);
    case flagcxUnhandledDeviceError:
      return ppupcclErrorString(pcclUnhandledHggcError);
    case flagcxSystemError:
      return ppupcclErrorString(pcclSystemError);
    case flagcxInternalError:
      return ppupcclErrorString(pcclInternalError);
    case flagcxInvalidArgument:
      return ppupcclErrorString(pcclInvalidArgument);
    case flagcxInvalidUsage:
      return ppupcclErrorString(pcclInvalidUsage);
    case flagcxRemoteError:
      return ppupcclErrorString(pcclRemoteError);
    case flagcxInProgress:
      return ppupcclErrorString(pcclInProgress);
    case flagcxNotSupported:
      return "PPU PCCL adaptor operation is not supported";
    default:
      return "PPU PCCL operation failed; consult pcclGetLastError";
  }
}

const char *ppuPcclAdaptorGetLastError(flagcxInnerComm_t comm) {
  const ppupcclSymbols *api = NULL;
  if (ppupcclLoadApi(&api) != flagcxSuccess)
    return "PPU PCCL library could not be loaded; consult the initialization "
           "log";
  return api->pcclGetLastError(comm->base);
}

flagcxResult_t
ppuPcclAdaptorCommInitRank(flagcxInnerComm_t *comm, int nranks,
                           flagcxInnerUniqueId_t commId, int rank,
                           struct bootstrapState * /*bootstrap*/) {
  const ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  ppupcclPreloadKernelPlugin(api);
  if (*comm == NULL) {
    *comm = (flagcxInnerComm_t)calloc(1, sizeof(**comm));
    if (*comm == NULL)
      return flagcxSystemError;
  }
  return ppupcclResultToFlagcx(api->pcclCommInitRank(
      &(*comm)->base, nranks, *(pcclUniqueId *)commId, rank));
}

flagcxResult_t ppuPcclAdaptorCommFinalize(flagcxInnerComm_t comm) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  return ppupcclResultToFlagcx(api->pcclCommFinalize(comm->base));
}

flagcxResult_t ppuPcclAdaptorCommDestroy(flagcxInnerComm_t comm) {
  if (comm == NULL)
    return flagcxInvalidArgument;
  if (comm->base == NULL) {
    free(comm);
    return flagcxSuccess;
  }

  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  flagcxResult_t result =
      ppupcclResultToFlagcx(api->pcclCommDestroy(comm->base));
  if (result != flagcxSuccess)
    return result;
  free(comm);
  return flagcxSuccess;
}

flagcxResult_t ppuPcclAdaptorCommAbort(flagcxInnerComm_t comm) {
  if (comm == NULL)
    return flagcxInvalidArgument;
  if (comm->base == NULL)
    return flagcxSuccess;
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  flagcxResult_t result = ppupcclResultToFlagcx(api->pcclCommAbort(comm->base));
  if (result != flagcxSuccess)
    return result;
  // Native Abort consumes the SDK context. Keep the wrapper for owner cleanup.
  comm->base = NULL;
  return flagcxSuccess;
}

flagcxResult_t ppuPcclAdaptorCommResume(flagcxInnerComm_t comm) {
  return flagcxNotSupported;
}

flagcxResult_t ppuPcclAdaptorCommSuspend(flagcxInnerComm_t comm) {
  return flagcxNotSupported;
}

flagcxResult_t ppuPcclAdaptorCommCount(const flagcxInnerComm_t comm,
                                       int *count) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  return ppupcclResultToFlagcx(api->pcclCommCount(comm->base, count));
}

flagcxResult_t ppuPcclAdaptorCommCuDevice(const flagcxInnerComm_t comm,
                                          int *device) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  return ppupcclResultToFlagcx(api->pcclCommCuDevice(comm->base, device));
}

flagcxResult_t ppuPcclAdaptorCommUserRank(const flagcxInnerComm_t comm,
                                          int *rank) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  return ppupcclResultToFlagcx(api->pcclCommUserRank(comm->base, rank));
}

flagcxResult_t ppuPcclAdaptorCommGetAsyncError(flagcxInnerComm_t comm,
                                               flagcxResult_t *asyncError) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  if (comm == NULL || asyncError == NULL)
    return flagcxInvalidArgument;
  pcclResult_t nativeError = pcclSuccess;
  const flagcxResult_t result = ppupcclResultToFlagcx(
      api->pcclCommGetAsyncError(comm->base, &nativeError));
  if (result == flagcxSuccess)
    *asyncError = ppupcclResultToFlagcx(nativeError);
  return result;
}

flagcxResult_t ppuPcclAdaptorMemAlloc(void **ptr, size_t size) {
  if (ptr == nullptr || size == 0)
    return flagcxInvalidArgument;
  *ptr = nullptr;
  if (!ppupcclVendorMemorySupported())
    return flagcxNotSupported;
#if FLAGCX_PPU_HAS_PCCL_DEVICE_API
  auto fn = ppupcclResolveOptional<decltype(&pcclMemAlloc)>("pcclMemAlloc");
  return ppupcclResultToFlagcx(fn(ptr, size));
#else
  return flagcxNotSupported;
#endif
}

flagcxResult_t ppuPcclAdaptorMemFree(void *ptr) {
  if (ptr == nullptr)
    return flagcxSuccess;
#if FLAGCX_PPU_HAS_PCCL_DEVICE_API
  auto fn = ppupcclResolveOptional<decltype(&pcclMemFree)>("pcclMemFree");
  return fn == nullptr ? flagcxNotSupported : ppupcclResultToFlagcx(fn(ptr));
#else
  return flagcxNotSupported;
#endif
}

flagcxResult_t ppuPcclAdaptorCommRegister(flagcxInnerComm_t comm, void *buff,
                                          size_t size, void **handle) {
  if (comm == nullptr || comm->base == nullptr || handle == nullptr)
    return flagcxInvalidArgument;
  *handle = nullptr;
#if FLAGCX_PPU_HAS_PCCL_DEVICE_API && defined(FLAGCX_COMM_TRAITS_CCL)
  auto fn =
      ppupcclResolveOptional<decltype(&pcclCommRegister)>("pcclCommRegister");
  return fn == nullptr
             ? flagcxNotSupported
             : ppupcclResultToFlagcx(fn(comm->base, buff, size, handle));
#else
  return flagcxNotSupported;
#endif
}

flagcxResult_t ppuPcclAdaptorCommDeregister(flagcxInnerComm_t comm,
                                            void *handle) {
  if (comm == nullptr || comm->base == nullptr)
    return flagcxInvalidArgument;
#if FLAGCX_PPU_HAS_PCCL_DEVICE_API && defined(FLAGCX_COMM_TRAITS_CCL)
  auto fn = ppupcclResolveOptional<decltype(&pcclCommDeregister)>(
      "pcclCommDeregister");
  return fn == nullptr ? flagcxNotSupported
                       : ppupcclResultToFlagcx(fn(comm->base, handle));
#else
  return flagcxNotSupported;
#endif
}

flagcxResult_t ppuPcclAdaptorCommWindowRegister(flagcxInnerComm_t comm,
                                                void *buff, size_t size,
                                                flagcxInnerWindow_t *win,
                                                int winFlags) {
  if (comm == nullptr || comm->base == nullptr || win == nullptr)
    return flagcxInvalidArgument;
  *win = nullptr;
  if (!ppupcclVendorMemorySupported())
    return flagcxNotSupported;
#if FLAGCX_PPU_HAS_PCCL_DEVICE_API
  auto *wrapper =
      static_cast<flagcxInnerWindow *>(calloc(1, sizeof(flagcxInnerWindow)));
  if (wrapper == nullptr)
    return flagcxSystemError;
  pcclWindow_t native = nullptr;
  auto fn = ppupcclResolveOptional<decltype(&pcclCommWindowRegister)>(
      "pcclCommWindowRegister");
  flagcxResult_t result =
      ppupcclResultToFlagcx(fn(comm->base, buff, size, &native, winFlags));
  if (native != nullptr) {
    wrapper->base = native;
    *win = wrapper;
  } else {
    free(wrapper);
    if (result == flagcxSuccess)
      result = flagcxInternalError;
  }
  return result;
#else
  return flagcxNotSupported;
#endif
}

flagcxResult_t ppuPcclAdaptorCommWindowDeregister(flagcxInnerComm_t comm,
                                                  flagcxInnerWindow_t win) {
  if (win == nullptr)
    return flagcxSuccess;
  if (comm == nullptr || comm->base == nullptr)
    return flagcxInvalidArgument;
#if FLAGCX_PPU_HAS_PCCL_DEVICE_API
  auto fn = ppupcclResolveOptional<decltype(&pcclCommWindowDeregister)>(
      "pcclCommWindowDeregister");
  if (fn == nullptr)
    return flagcxNotSupported;
  flagcxResult_t result = ppupcclResultToFlagcx(
      fn(comm->base, static_cast<pcclWindow_t>(win->base)));
  if (result != flagcxSuccess)
    return result;
  free(win);
  return flagcxSuccess;
#else
  return flagcxNotSupported;
#endif
}

flagcxResult_t ppuPcclAdaptorReduce(const void *sendbuff, void *recvbuff,
                                    size_t count, flagcxDataType_t datatype,
                                    flagcxRedOp_t op, int root,
                                    flagcxInnerComm_t comm,
                                    flagcxStream_t stream) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  pcclDataType_t nativeDatatype;
  FLAGCXCHECK(ppupcclDataTypeToNative(datatype, &nativeDatatype));
  pcclRedOp_t nativeOp;
  FLAGCXCHECK(ppupcclRedOpToNative(op, &nativeOp));
  return ppupcclResultToFlagcx(api->pcclReduce(sendbuff, recvbuff, count,
                                               nativeDatatype, nativeOp, root,
                                               comm->base, stream->base));
}

flagcxResult_t ppuPcclAdaptorGather(const void *sendbuff, void *recvbuff,
                                    size_t count, flagcxDataType_t datatype,
                                    int root, flagcxInnerComm_t comm,
                                    flagcxStream_t stream) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  pcclDataType_t nativeDatatype;
  FLAGCXCHECK(ppupcclDataTypeToNative(datatype, &nativeDatatype));
  int rank, nranks;
  FLAGCXCHECK(ppupcclResultToFlagcx(api->pcclCommUserRank(comm->base, &rank)));
  FLAGCXCHECK(ppupcclResultToFlagcx(api->pcclCommCount(comm->base, &nranks)));

  size_t size = count * getFlagcxDataTypeSize(datatype);
  char *buffer = (char *)(recvbuff);

  flagcxResult_t res = flagcxSuccess;
  FLAGCXCHECK(ppupcclResultToFlagcx(api->pcclGroupStart()));
  if (rank == root) {
    for (int r = 0; r < nranks; r++) {
      FLAGCXCHECKGOTO(ppupcclResultToFlagcx(
                          api->pcclRecv((void *)(buffer + r * size), size,
                                        pcclChar, r, comm->base, stream->base)),
                      res, group_exit);
    }
  }
  FLAGCXCHECKGOTO(
      ppupcclResultToFlagcx(api->pcclSend(sendbuff, size, pcclChar, root,
                                          comm->base, stream->base)),
      res, group_exit);
group_exit:
  FLAGCXCHECK(ppupcclResultToFlagcx(api->pcclGroupEnd()));
  return res;
}

flagcxResult_t ppuPcclAdaptorScatter(const void *sendbuff, void *recvbuff,
                                     size_t count, flagcxDataType_t datatype,
                                     int root, flagcxInnerComm_t comm,
                                     flagcxStream_t stream) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  pcclDataType_t nativeDatatype;
  FLAGCXCHECK(ppupcclDataTypeToNative(datatype, &nativeDatatype));
  int rank, nranks;
  FLAGCXCHECK(ppupcclResultToFlagcx(api->pcclCommUserRank(comm->base, &rank)));
  FLAGCXCHECK(ppupcclResultToFlagcx(api->pcclCommCount(comm->base, &nranks)));

  size_t size = count * getFlagcxDataTypeSize(datatype);
  const char *buffer = (const char *)(sendbuff);

  flagcxResult_t res = flagcxSuccess;
  FLAGCXCHECK(ppupcclResultToFlagcx(api->pcclGroupStart()));
  if (rank == root) {
    for (int r = 0; r < nranks; r++) {
      FLAGCXCHECKGOTO(ppupcclResultToFlagcx(
                          api->pcclSend((const void *)(buffer + r * size), size,
                                        pcclChar, r, comm->base, stream->base)),
                      res, group_exit);
    }
  }
  FLAGCXCHECKGOTO(
      ppupcclResultToFlagcx(api->pcclRecv(recvbuff, size, pcclChar, root,
                                          comm->base, stream->base)),
      res, group_exit);
group_exit:
  FLAGCXCHECK(ppupcclResultToFlagcx(api->pcclGroupEnd()));
  return res;
}

flagcxResult_t ppuPcclAdaptorBroadcast(const void *sendbuff, void *recvbuff,
                                       size_t count, flagcxDataType_t datatype,
                                       int root, flagcxInnerComm_t comm,
                                       flagcxStream_t stream) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  pcclDataType_t nativeDatatype;
  FLAGCXCHECK(ppupcclDataTypeToNative(datatype, &nativeDatatype));
  return ppupcclResultToFlagcx(api->pcclBroadcast(sendbuff, recvbuff, count,
                                                  nativeDatatype, root,
                                                  comm->base, stream->base));
}

flagcxResult_t ppuPcclAdaptorAllReduce(const void *sendbuff, void *recvbuff,
                                       size_t count, flagcxDataType_t datatype,
                                       flagcxRedOp_t op, flagcxInnerComm_t comm,
                                       flagcxStream_t stream) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  pcclDataType_t nativeDatatype;
  FLAGCXCHECK(ppupcclDataTypeToNative(datatype, &nativeDatatype));
  pcclRedOp_t nativeOp;
  FLAGCXCHECK(ppupcclRedOpToNative(op, &nativeOp));
  return ppupcclResultToFlagcx(api->pcclAllReduce(sendbuff, recvbuff, count,
                                                  nativeDatatype, nativeOp,
                                                  comm->base, stream->base));
}

flagcxResult_t
ppuPcclAdaptorReduceScatter(const void *sendbuff, void *recvbuff, size_t count,
                            flagcxDataType_t datatype, flagcxRedOp_t op,
                            flagcxInnerComm_t comm, flagcxStream_t stream) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  pcclDataType_t nativeDatatype;
  FLAGCXCHECK(ppupcclDataTypeToNative(datatype, &nativeDatatype));
  pcclRedOp_t nativeOp;
  FLAGCXCHECK(ppupcclRedOpToNative(op, &nativeOp));
  return ppupcclResultToFlagcx(
      api->pcclReduceScatter(sendbuff, recvbuff, count, nativeDatatype,
                             nativeOp, comm->base, stream->base));
}

flagcxResult_t ppuPcclAdaptorAllGather(const void *sendbuff, void *recvbuff,
                                       size_t count, flagcxDataType_t datatype,
                                       flagcxInnerComm_t comm,
                                       flagcxStream_t stream) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  pcclDataType_t nativeDatatype;
  FLAGCXCHECK(ppupcclDataTypeToNative(datatype, &nativeDatatype));
  return ppupcclResultToFlagcx(api->pcclAllGather(
      sendbuff, recvbuff, count, nativeDatatype, comm->base, stream->base));
}

flagcxResult_t ppuPcclAdaptorAlltoAll(const void *sendbuff, void *recvbuff,
                                      size_t count, flagcxDataType_t datatype,
                                      flagcxInnerComm_t comm,
                                      flagcxStream_t stream) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  pcclDataType_t nativeDatatype;
  FLAGCXCHECK(ppupcclDataTypeToNative(datatype, &nativeDatatype));
  int nranks;
  FLAGCXCHECK(ppupcclResultToFlagcx(api->pcclCommCount(comm->base, &nranks)));

  size_t size = count * getFlagcxDataTypeSize(datatype);
  const char *sendBuffer = (const char *)(sendbuff);
  char *recvBuffer = (char *)(recvbuff);

  flagcxResult_t res = flagcxSuccess;
  FLAGCXCHECK(ppupcclResultToFlagcx(api->pcclGroupStart()));
  for (int r = 0; r < nranks; r++) {
    FLAGCXCHECKGOTO(ppupcclResultToFlagcx(api->pcclSend(
                        (const void *)(sendBuffer + r * size), size, pcclChar,
                        r, comm->base, stream->base)),
                    res, group_exit);
    FLAGCXCHECKGOTO(ppupcclResultToFlagcx(
                        api->pcclRecv((void *)(recvBuffer + r * size), size,
                                      pcclChar, r, comm->base, stream->base)),
                    res, group_exit);
  }
group_exit:
  FLAGCXCHECK(ppupcclResultToFlagcx(api->pcclGroupEnd()));
  return res;
}

flagcxResult_t ppuPcclAdaptorAlltoAllv(const void *sendbuff, size_t *sendcounts,
                                       size_t *sdispls, void *recvbuff,
                                       size_t *recvcounts, size_t *rdispls,
                                       flagcxDataType_t datatype,
                                       flagcxInnerComm_t comm,
                                       flagcxStream_t stream) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  pcclDataType_t nativeDatatype;
  FLAGCXCHECK(ppupcclDataTypeToNative(datatype, &nativeDatatype));
  int nranks;
  FLAGCXCHECK(ppupcclResultToFlagcx(api->pcclCommCount(comm->base, &nranks)));

  size_t typeSize = getFlagcxDataTypeSize(datatype);
  const char *sendBuffer = (const char *)(sendbuff);
  char *recvBuffer = (char *)(recvbuff);

  flagcxResult_t res = flagcxSuccess;
  FLAGCXCHECK(ppupcclResultToFlagcx(api->pcclGroupStart()));
  for (int r = 0; r < nranks; r++) {
    if (flagcxCCLAdaptorNeedSendrecv(sendcounts[r])) {
      FLAGCXCHECKGOTO(
          ppupcclResultToFlagcx(api->pcclSend(
              (const void *)(sendBuffer + sdispls[r] * typeSize),
              sendcounts[r] * typeSize, pcclChar, r, comm->base, stream->base)),
          res, group_exit);
    }
    if (flagcxCCLAdaptorNeedSendrecv(recvcounts[r])) {
      FLAGCXCHECKGOTO(
          ppupcclResultToFlagcx(api->pcclRecv(
              (void *)(recvBuffer + rdispls[r] * typeSize),
              recvcounts[r] * typeSize, pcclChar, r, comm->base, stream->base)),
          res, group_exit);
    }
  }
group_exit:
  FLAGCXCHECK(ppupcclResultToFlagcx(api->pcclGroupEnd()));
  return res;
}

flagcxResult_t ppuPcclAdaptorSend(const void *sendbuff, size_t count,
                                  flagcxDataType_t datatype, int peer,
                                  flagcxInnerComm_t comm,
                                  flagcxStream_t stream) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  pcclDataType_t nativeDatatype;
  FLAGCXCHECK(ppupcclDataTypeToNative(datatype, &nativeDatatype));
  return ppupcclResultToFlagcx(api->pcclSend(sendbuff, count, nativeDatatype,
                                             peer, comm->base, stream->base));
}

flagcxResult_t ppuPcclAdaptorRecv(void *recvbuff, size_t count,
                                  flagcxDataType_t datatype, int peer,
                                  flagcxInnerComm_t comm,
                                  flagcxStream_t stream) {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  pcclDataType_t nativeDatatype;
  FLAGCXCHECK(ppupcclDataTypeToNative(datatype, &nativeDatatype));
  return ppupcclResultToFlagcx(api->pcclRecv(recvbuff, count, nativeDatatype,
                                             peer, comm->base, stream->base));
}

flagcxResult_t ppuPcclAdaptorGroupStart() {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  return ppupcclResultToFlagcx(api->pcclGroupStart());
}

flagcxResult_t ppuPcclAdaptorGroupEnd() {
  const struct ppupcclSymbols *api = NULL;
  FLAGCXCHECK(ppupcclLoadApi(&api));
  return ppupcclResultToFlagcx(api->pcclGroupEnd());
}

flagcxResult_t ppuPcclAdaptorDevCommReqsInit(flagcxInnerComm_t comm,
                                             flagcxDevCommRequirements *reqs) {
  if (comm == nullptr || comm->base == nullptr || reqs == nullptr)
    return flagcxInvalidArgument;
#if FLAGCX_PPU_HAS_PCCL_DEVICE_API
  auto fn = ppupcclResolveOptional<decltype(&pcclCommQueryProperties)>(
      "pcclCommQueryProperties");
  if (fn == nullptr)
    return flagcxNotSupported;
  pcclCommProperties_t props = PCCL_COMM_PROPERTIES_INITIALIZER;
  flagcxResult_t result = ppupcclResultToFlagcx(fn(comm->base, &props));
  if (result != flagcxSuccess)
    return result;
  if (!props.deviceApiSupport)
    return flagcxNotSupported;
  *reqs = FLAGCX_DEV_COMM_REQUIREMENTS_INITIALIZER;
  reqs->intraBarrierCount = FLAGCX_DEVICE_CTA_COUNT;
  return flagcxSuccess;
#else
  return flagcxNotSupported;
#endif
}

flagcxResult_t
ppuPcclAdaptorDevCommCreate(flagcxInnerComm_t comm,
                            const flagcxDevCommRequirements *reqs,
                            flagcxInnerDevComm_t *devComm) {
  if (comm == nullptr || comm->base == nullptr || reqs == nullptr ||
      devComm == nullptr)
    return flagcxInvalidArgument;
  *devComm = nullptr;
#if FLAGCX_PPU_HAS_PCCL_DEVICE_API
  auto create =
      ppupcclResolveOptional<decltype(&pcclDevCommCreate)>("pcclDevCommCreate");
  auto destroy = ppupcclResolveOptional<decltype(&pcclDevCommDestroy)>(
      "pcclDevCommDestroy");
  if (create == nullptr || destroy == nullptr)
    return flagcxNotSupported;
  auto *native = static_cast<pcclDevComm_t *>(calloc(1, sizeof(pcclDevComm_t)));
  if (native == nullptr)
    return flagcxSystemError;
  const auto nativeReqs = ppupcclRequirements(reqs);
  flagcxResult_t result =
      ppupcclResultToFlagcx(create(comm->base, &nativeReqs, native));
  if (result != flagcxSuccess) {
    free(native);
    return result;
  }
  *devComm = reinterpret_cast<flagcxInnerDevComm_t>(native);
  return flagcxSuccess;
#else
  return flagcxNotSupported;
#endif
}

flagcxResult_t ppuPcclAdaptorDevCommDestroy(flagcxInnerComm_t comm,
                                            flagcxInnerDevComm_t devComm) {
  if (devComm == nullptr)
    return flagcxSuccess;
  if (comm == nullptr || comm->base == nullptr)
    return flagcxInvalidUsage;
#if FLAGCX_PPU_HAS_PCCL_DEVICE_API
  auto fn = ppupcclResolveOptional<decltype(&pcclDevCommDestroy)>(
      "pcclDevCommDestroy");
  if (fn == nullptr)
    return flagcxNotSupported;
  flagcxResult_t result = ppupcclResultToFlagcx(
      fn(comm->base, reinterpret_cast<const pcclDevComm_t *>(devComm)));
  if (result != flagcxSuccess)
    return result;
  free(devComm);
  return flagcxSuccess;
#else
  return flagcxNotSupported;
#endif
}

struct flagcxCCLAdaptor ppuPcclAdaptor = {
    "PPU_PCCL",
    // Basic functions
    ppuPcclAdaptorGetVersion, ppuPcclAdaptorGetUniqueId,
    ppuPcclAdaptorGetErrorString, ppuPcclAdaptorGetLastError,
    ppuPcclAdaptorGetStagedBuffer,
    // Communicator functions
    ppuPcclAdaptorCommInitRank, ppuPcclAdaptorCommFinalize,
    ppuPcclAdaptorCommDestroy, ppuPcclAdaptorCommAbort,
    ppuPcclAdaptorCommResume, ppuPcclAdaptorCommSuspend,
    ppuPcclAdaptorCommCount, ppuPcclAdaptorCommCuDevice,
    ppuPcclAdaptorCommUserRank, ppuPcclAdaptorCommGetAsyncError,
    ppuPcclAdaptorMemAlloc, ppuPcclAdaptorMemFree, ppuPcclAdaptorCommRegister,
    ppuPcclAdaptorCommDeregister,
    // Symmetric functions
    ppuPcclAdaptorCommWindowRegister, ppuPcclAdaptorCommWindowDeregister,
    // Communication functions
    ppuPcclAdaptorReduce, ppuPcclAdaptorGather, ppuPcclAdaptorScatter,
    ppuPcclAdaptorBroadcast, ppuPcclAdaptorAllReduce,
    ppuPcclAdaptorReduceScatter, ppuPcclAdaptorAllGather,
    ppuPcclAdaptorAlltoAll, ppuPcclAdaptorAlltoAllv, ppuPcclAdaptorSend,
    ppuPcclAdaptorRecv,
    // Group semantics
    ppuPcclAdaptorGroupStart, ppuPcclAdaptorGroupEnd,
    // Device API
    ppuPcclAdaptorDevCommReqsInit, ppuPcclAdaptorDevCommCreate,
    ppuPcclAdaptorDevCommDestroy,
    // Native communicator name
    flagcxCCLAdaptorUnsupportedCommGetName};

#endif // USE_PPU_ADAPTOR
